"""Fine-tune the scouting writer and encode its three-section reports."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
import shutil


FORBIDDEN_INPUT_KEYS = {'home_win', 'outcome', 'label', 'target', 'postmortem', 'recap', 'gold_report'}
_WORKER_DEADLINE = None


def checkpoint_helper_hash():
    import writer_checkpoint
    return file_hash(writer_checkpoint.__file__)


def _deadline_near():
    return _WORKER_DEADLINE is not None and time.monotonic() >= _WORKER_DEADLINE - 120


def _adapter_state(model):
    from peft import get_peft_model_state_dict
    return get_peft_model_state_dict(model)


def _apply_adapter(model, state):
    from peft import set_peft_model_state_dict
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys:
        raise ValueError('Unexpected adapter checkpoint tensors')


def _checkpoint_identity(config, rows, encoded, tokenizer, optimizer, named_parameters, accumulation):
    import writer_checkpoint
    tokenizer_spec = {'vocab': tokenizer.get_vocab(), 'chat_template': tokenizer.chat_template,
                      'special_tokens': tokenizer.special_tokens_map}
    return {'model': _model_config(config), 'config_sha256': value_hash(config),
            'rows_sha256': value_hash(rows), 'tokenized_sha256': value_hash(encoded),
            'worker_sha256': file_hash(__file__), 'tokenizer_sha256': value_hash(tokenizer_spec),
            'row_count': len(rows), 'gradient_accumulation_steps': accumulation,
            'parameter_names': writer_checkpoint.optimizer_parameter_names(optimizer, named_parameters)}


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))
    temporary.replace(path)


def _identity(row):
    if not isinstance(row.get('game_id'), str) or not row['game_id']:
        raise ValueError('Missing game_id')
    if date.fromisoformat(row['game_date_et']).isoformat() != row['game_date_et']:
        raise ValueError('Noncanonical date')
    if row['split'] not in ('train', 'dev', 'test'):
        raise ValueError('Unknown split')


def _messages(messages, completion=False):
    roles = ['system', 'user', 'assistant'] if completion else ['system', 'user']
    if [m['role'] for m in messages] != roles:
        raise ValueError('Expected exactly ' + ','.join(roles))
    if any(not isinstance(m['content'], str) or not m['content'].strip() for m in messages):
        raise ValueError('Empty/nontext message')


def validate_groups(rows):
    """All modules/augmentations stay with their game; date blocks never cross splits."""
    games = {}
    dates = defaultdict(set)
    for row in rows:
        _identity(row)
        identity = (row['game_date_et'], row['split'])
        if games.setdefault(row['game_id'], identity) != identity:
            raise ValueError('Game crossed dates/splits')
        dates[row['split']].add(row['game_date_et'])
    ordered = [dates[s] for s in ('train', 'dev', 'test') if dates[s]]
    if any(max(left) >= min(right) for left, right in zip(ordered, ordered[1:])):
        raise ValueError('Splits are not strictly chronological date groups')
    return games


def validate_research_rows(rows, *, targets):
    validate_groups(rows)
    keys = set()
    for row in rows:
        key = (row['game_id'], row['module'], row.get('unit_id', ''))
        if key in keys:
            raise ValueError('Duplicate research module/unit')
        keys.add(key)
        _messages(row['messages'], completion=targets)
        if not row.get('source_hashes'):
            raise ValueError('Missing source provenance')
        if FORBIDDEN_INPUT_KEYS & row.keys():
            raise ValueError('Postgame fields in research record')
        if targets and (row['split'] != 'train' or row.get('review_status') != 'accepted'
                        or not row.get('teacher_hash')):
            raise ValueError('Research fitting requires accepted, train-only gold with teacher hash')
    return rows


def validate_prediction_rows(rows, minimum_eval_date=None):
    validate_groups(rows)
    if len({r['game_id'] for r in rows}) != len(rows):
        raise ValueError('Forecasting must have one row per independent game')
    for row in rows:
        _messages(row['messages'])
        if FORBIDDEN_INPUT_KEYS & row.keys():
            raise ValueError('Outcome/gold fields in predictor inputs')
        if row.get('forecast_eligible', True) is not True:
            raise ValueError('Research-only game entered forecast cohort')
        if not 0 < row['p_boost'] < 1:
            raise ValueError('Invalid original booster probability')
        booster = row['booster_provenance']
        if not booster.get('training_max_date') or booster['training_max_date'] >= row['game_date_et']:
            raise ValueError('Booster was not fit strictly before target date')
        provenance = row['research_provenance']
        components = provenance if isinstance(provenance, list) else [provenance]
        if not components:
            raise ValueError('Missing research provenance')
        for item in components:
            if row['game_id'] in item['training_game_ids']:
                raise ValueError('Student saw target-game gold')
            latest = item['training_max_date']
            if latest is not None and latest >= row['game_date_et']:
                raise ValueError('Student saw future or same-date gold')
            if item['mode'] == 'cold_prompted':
                if item['training_game_ids'] or latest is not None:
                    raise ValueError('Cold student contains training games')
            elif (item['mode'] not in ('expanding_fold', 'final_train')
                  or not item['training_game_ids'] or latest is None or not item.get('adapter_sha256')):
                raise ValueError('Invalid student training provenance')
            if row['split'] == 'train' and item['mode'] == 'final_train':
                raise ValueError('Final researcher used to predict training game')
        if minimum_eval_date and row['split'] != 'train' and row['game_date_et'] < minimum_eval_date:
            raise ValueError('Heldout game predates prediction-model eligibility cutoff')
    return rows


def chat_token_ids(tokenizer, messages, *, generation_prompt):
    """An explicit flat list is required across Transformers 4.x and 5.x."""
    ids = tokenizer.apply_chat_template(messages, tokenize=True,
                                       add_generation_prompt=generation_prompt, return_dict=False)
    if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError('Chat tokenizer must return a nonempty flat list of integer token IDs')
    return ids


def completion_tokens(tokenizer, messages, max_length):
    """Mask every pregame prompt token, preserving all complete source/target tokens."""
    _messages(messages, completion=True)
    prefix = chat_token_ids(tokenizer, messages[:-1], generation_prompt=True)
    full = chat_token_ids(tokenizer, messages, generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError('Chat template is not prefix-stable; cannot safely mask completion')
    if len(full) > max_length:
        raise ValueError(f'Complete example has {len(full)} tokens, limit {max_length}; chunk upstream')
    if len(full) <= len(prefix):
        raise ValueError('Empty completion')
    return {'input_ids': full, 'labels': [-100] * len(prefix) + full[len(prefix):],
            'prefix_index': len(prefix) - 1}


def prompt_tokens(tokenizer, messages, max_length):
    _messages(messages)
    ids = chat_token_ids(tokenizer, messages, generation_prompt=True)
    if not ids or len(ids) > max_length:
        raise ValueError('Complete input exceeds token budget; chunk upstream, never silently truncate')
    return ids


def _model_config(config):
    if not re.fullmatch('[0-9a-f]{40}', config.get('model_revision', '')):
        raise ValueError('An immutable 40-character HF revision is required')
    if not config.get('model_id') or not config.get('minimum_eval_date'):
        raise ValueError('Require model_id and minimum_eval_date')
    return {k: config[k] for k in ('model_id', 'model_revision', 'minimum_eval_date')}


def _load_model(config, *, training=False, adapter=None, stage='research'):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    _model_config(config)
    if not torch.cuda.is_available():
        raise RuntimeError('These workers require CUDA; use pure validation functions locally')
    torch.manual_seed(config.get('seed', 230))
    torch.cuda.manual_seed_all(config.get('seed', 230))
    kwargs = {'revision': config['model_revision'], 'cache_dir': config.get('cache_dir'),
              'trust_remote_code': False}
    tokenizer = AutoTokenizer.from_pretrained(config['model_id'], **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config['model_id'], **kwargs, torch_dtype=torch.bfloat16, device_map={'': 0},
        attn_implementation='sdpa', quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
    model.config.use_cache = not training
    if training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                        gradient_checkpointing_kwargs={'use_reentrant': False})
        stage_options = config.get(stage, {})
        options = config.get('lora', {}) | {
            'rank': stage_options.get('lora_rank', config.get('lora', {}).get('rank', 16)),
            'alpha': stage_options.get('lora_alpha', config.get('lora', {}).get('alpha', 32)),
            'dropout': stage_options.get('lora_dropout', config.get('lora', {}).get('dropout', .05)),
        }
        model = get_peft_model(model, LoraConfig(
            r=options.get('rank', 16), lora_alpha=options.get('alpha', 32),
            lora_dropout=options.get('dropout', .05), bias='none', task_type='CAUSAL_LM',
            target_modules=options.get('target_modules', ['q_proj', 'k_proj', 'v_proj', 'o_proj'])))
    elif adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    if not training:
        model.eval()
    return model, tokenizer


def _release():
    # Caller must drop its own reference before empty_cache can reclaim model storage.
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def _lock(directory, specification):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'request.json'
    if path.exists() and json.loads(path.read_text()) != specification:
        raise ValueError('Existing run belongs to different config/data; choose a new run directory')
    write_json(path, specification)


def _adapter_hash(directory):
    return value_hash({p.name: file_hash(p) for p in sorted(Path(directory).glob('*')) if p.is_file()})


def _research_steps(model, tokenizer, rows, encoded, destination, config, *, stop_after_steps=None):
    """Unchanged research objective with resumable optimizer-group boundaries."""
    import torch
    import writer_checkpoint
    options = config.get('research', {})
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=options.get('learning_rate', 1e-4), weight_decay=.01)
    accumulation = int(options.get('gradient_accumulation_steps', 8))
    epochs = int(options.get('epochs', 1))
    if accumulation < 1 or epochs < 1:
        raise ValueError('Positive accumulation/epochs required')
    identity = _checkpoint_identity(config, rows, encoded, tokenizer, optimizer, model.named_parameters(), accumulation)
    checkpoint_root = Path(destination) / 'checkpoints'
    rng = random.Random(config.get('seed', 230))
    resumed = writer_checkpoint.restore_checkpoint(checkpoint_root, identity=identity, adapter_state=_adapter_state(model),
        optimizer=optimizer, named_parameters=model.named_parameters(), shuffle_rng=rng,
        apply_adapter=lambda state: _apply_adapter(model, state))
    cursor = resumed['cursor'] if resumed else None
    history = list(cursor['history']) if cursor else []
    global_step = cursor['global_step'] if cursor else 0
    starting_epoch = cursor['epoch'] if cursor else 0
    last_saved = time.monotonic()
    device = trainable[0].device
    model.train()
    for epoch in range(starting_epoch, epochs):
        continuing = cursor is not None and epoch == starting_epoch
        order = list(cursor['order']) if continuing else list(range(len(encoded)))
        if not continuing: rng.shuffle(order)
        total = cursor['epoch_loss_sum'] if continuing else 0.
        offset = cursor['next_group_start'] if continuing else 0
        for start in range(offset, len(order), accumulation):
            group = order[start:start + accumulation]
            optimizer.zero_grad(set_to_none=True)
            for index in group:
                item = encoded[index]
                ids = torch.tensor([item['input_ids']], device=device)
                labels = torch.tensor([item['labels']], device=device)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False).loss
                if not torch.isfinite(loss): raise ValueError('Nonfinite research loss')
                (loss / len(group)).backward()
                total += loss.detach().float().item()
            torch.nn.utils.clip_grad_norm_(trainable, 1.)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            global_step += 1
            following = start + len(group)
            interrupted = stop_after_steps is not None and global_step >= stop_after_steps
            budget_stop = _deadline_near()
            if following == len(order) or interrupted or budget_stop or writer_checkpoint.checkpoint_due(last_saved):
                state = {'epoch': epoch, 'next_group_start': following, 'global_step': global_step,
                         'order': order, 'epoch_seen': following, 'epoch_loss_sum': total, 'history': history}
                writer_checkpoint.save_checkpoint(checkpoint_root, identity=identity, cursor=state,
                    adapter_state=_adapter_state(model), optimizer=optimizer,
                    named_parameters=model.named_parameters(), shuffle_rng=rng)
                last_saved = time.monotonic()
            if interrupted or budget_stop:
                raise RuntimeError('Research optimizer checkpointed; resume the same immutable fold')
        history.append({'epoch': epoch + 1, 'mean_completion_ce': total / len(encoded)})
        print(json.dumps(history[-1]), flush=True)
    return {'history': history, 'optimizer_steps': global_step,
            'trainable_parameters': sum(p.numel() for p in trainable), 'checkpoint_identity': identity}


def _fit_research(rows, destination, config):
    """Small explicit optimizer loop avoids Trainer/API coupling and prompt loss."""
    validate_research_rows(rows, targets=True)
    if not rows:
        raise ValueError('No accepted research targets')
    options = config.get('research', {})
    specification = {'model': _model_config(config), 'config': config, 'rows_sha256': value_hash(rows),
                     'worker_sha256': file_hash(__file__), 'checkpoint_helper_sha256': checkpoint_helper_hash()}
    _lock(destination, specification)
    done = Path(destination) / 'training.json'
    if done.exists():
        result = json.loads(done.read_text())
        if result['adapter_files_sha256'] != _adapter_hash(Path(destination) / 'adapter'):
            raise ValueError('Saved research adapter changed')
        return result
    model, tokenizer = _load_model(config, training=True)
    encoded = [completion_tokens(tokenizer, r['messages'], options.get('max_seq_length', 8192)) for r in rows]
    fitted = _research_steps(model, tokenizer, rows, encoded, destination, config)
    adapter_path = Path(destination) / 'adapter'
    model.save_pretrained(adapter_path, safe_serialization=True)
    tokenizer.save_pretrained(adapter_path)
    result = {'rows': len(rows), 'training_game_ids': sorted({r['game_id'] for r in rows}),
              'training_max_date': max(r['game_date_et'] for r in rows), 'history': fitted['history'],
              'adapter_files_sha256': _adapter_hash(adapter_path), 'base_model': _model_config(config),
              'trainable_parameters': fitted['trainable_parameters'], 'optimizer_steps': fitted['optimizer_steps'],
              'checkpoint_helper_sha256': checkpoint_helper_hash(),
              'loss': 'completion-only token cross entropy; no outcome labels'}
    write_json(done, result)
    print(json.dumps({'research_fit_complete': str(done), 'adapter_sha256': result['adapter_files_sha256']}), flush=True)
    del model
    _release()
    return result


def train_research(run_dir, config):
    """Fit final researcher only on accepted train targets, including research-only games."""
    root = Path(run_dir)
    return _fit_research(read_rows(root / 'research_examples.jsonl'), root / 'research/final', config)


def encode_report_vectors(root, config, rows):
    import numpy as np
    import torch
    if config.get("report_encoder") is not None:
        raise ValueError("The final report reader uses the pinned base Qwen model")
    model, tokenizer = _load_model(config)
    reader = model.base_model
    vectors = []
    for row in rows:
        report_path = root / 'output' / row['game_id'].replace(':', '_') / 'research-report.md'
        trace = json.loads(report_path.with_name('trace.json').read_bytes())
        if trace['config'].get('writer_adapter_sha256') != config['writer_adapter_sha256']:
            raise ValueError('Report writer checkpoint differs from approved checkpoint')
        report = report_path.read_text()
        ids = tokenizer.encode(report, add_special_tokens=False)
        if not ids or len(ids) > model.config.max_position_embeddings:
            raise ValueError('Empty or oversized report')
        with torch.inference_mode():
            tokens = torch.tensor([ids], device=model.device)
            state = reader(input_ids=tokens, use_cache=False).last_hidden_state[0, -1].float()
            vectors.append(torch.nn.functional.normalize(state, dim=0).cpu().numpy())
    del reader, model
    _release()
    np.savez_compressed(root / 'report_vectors.npz', game_ids=[r['game_id'] for r in rows], embeddings=vectors,
                        writer_sha256=config['writer_adapter_sha256'],
                        encoder=config['model_id'],
                        encoder_revision=config['model_revision'])
    return np.stack(vectors)


def main():
    global _WORKER_DEADLINE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--budget-seconds', type=int)
    parser.add_argument('--encode-with-adapter', type=Path, metavar='ADAPTER',
                        help='Encode the completed reports in --run-dir and verify their writer adapter')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.encode_with_adapter is not None:
        games = json.loads((args.run_dir / 'request.json').read_bytes())['games']
        rows = [g for split in ('train', 'dev', 'test') for g in games if g['split'] == split]
        if not rows or len(rows) != len(games) or len({g['game_id'] for g in rows}) != len(rows):
            raise ValueError('Encoding requires one pregame packet per game with a known split')
        config['writer_adapter_sha256'] = _adapter_hash(args.encode_with_adapter)
        vectors = encode_report_vectors(args.run_dir, config, rows)
        print(f"Encoded {vectors.shape[0]} reports with {vectors.shape[1]} components")
        return
    if args.budget_seconds is not None:
        if not 180 <= args.budget_seconds <= 21300:
            parser.error('Invalid bounded worker runtime')
        _WORKER_DEADLINE = time.monotonic() + args.budget_seconds
    print(json.dumps(train_research(args.run_dir, config), indent=2), flush=True)


if __name__ == "__main__":
    main()
