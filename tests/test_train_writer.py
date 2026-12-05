"""CPU tests for independent-game, chronology, completion and heldout boundaries."""
import copy
import json
import sys
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

import train_writer as writer


def research(gid, day, split='train', target=False, module='availability', **extra):
    messages = [{'role':'system','content':'Use pregame sources.'},{'role':'user','content':'Source quotation.'}]
    if target:
        messages.append({'role':'assistant','content':'Reviewed report.'})
    return {'game_id':gid,'game_date_et':day,'split':split,'module':module,
            'messages':messages,'source_hashes':['source'],
            **({'teacher_hash':'teacher','review_status':'accepted'} if target else {}),**extra}


class ToyTokenizer:
    chat_template = 'fixture-chat'
    special_tokens_map = {'eos_token': 'fixture-eos'}
    def get_vocab(self): return {'fixture': 1}
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, return_dict=False):
        result = [1]
        for m in messages:
            result += [{'system':2,'user':3,'assistant':4}[m['role']]]
            result += [ord(c)+10 for c in m['content']]
            result += [5]
        if add_generation_prompt:
            result += [4]
        return result


class ResearchBoundaries(unittest.TestCase):
    def test_chat_tokenizer_rejects_mapping_or_nested_output(self):
        class BadTokenizer:
            def __init__(self, output): self.output=output
            def apply_chat_template(self, *args, **kwargs):
                self.return_dict=kwargs['return_dict']
                return self.output
        for value in ({'input_ids':[1,2]}, [[1,2]], [], [True,2], ['1',2]):
            tokenizer=BadTokenizer(value)
            with self.assertRaises(ValueError): writer.chat_token_ids(tokenizer,[],generation_prompt=True)
            self.assertFalse(tokenizer.return_dict)

    def test_real_pinned_local_qwen_tokenizer(self):
        path=Path(__file__).resolve().parents[1]/'data/models/qwen2.5-14b-instruct-4bit-20240918'
        if not (path/'tokenizer.json').exists():
            self.skipTest('Pinned local Qwen tokenizer is not present in this checkout')
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        messages=research('synthetic','2024-01-01',target=True)['messages']
        ids=writer.prompt_tokens(tokenizer,messages[:-1],1024)
        completion=writer.completion_tokens(tokenizer,messages,1024)
        self.assertTrue(ids and all(type(token) is int for token in ids))
        self.assertEqual(completion['input_ids'][:completion['prefix_index']+1],ids)


    def test_game_group_and_date_split(self):
        rows = [research('a','2024-01-01'),research('a','2024-01-01',module='matchup')]
        writer.validate_groups(rows)
        rows[1]['split']='dev'
        with self.assertRaises(ValueError): writer.validate_groups(rows)
        with self.assertRaises(ValueError):
            writer.validate_groups([research('a','2024-01-01'),research('b','2024-01-01','dev')])


    def test_unreviewed_and_heldout_gold_rejected(self):
        row = research('a','2024-01-01',target=True)
        for changes in ({'review_status':'pending'},{'split':'dev'},{'teacher_hash':''}):
            with self.assertRaises(ValueError):
                writer.validate_research_rows([row | changes],targets=True)

    def test_duplicate_module_and_raw_outcome_rejected(self):
        row = research('a','2024-01-01')
        with self.assertRaises(ValueError): writer.validate_research_rows([row,row],targets=False)
        with self.assertRaises(ValueError): writer.validate_research_rows([row | {'home_win':1}],targets=False)

    def test_completion_mask_and_prefix_position(self):
        tokenizer = ToyTokenizer()
        messages = research('a','2024-01-01',target=True)['messages']
        encoded = writer.completion_tokens(tokenizer,messages,1000)
        n = encoded['prefix_index']+1
        self.assertTrue(all(v==-100 for v in encoded['labels'][:n]))
        self.assertEqual(encoded['labels'][n:],encoded['input_ids'][n:])
        self.assertEqual(encoded['input_ids'][:n],writer.prompt_tokens(tokenizer,messages[:-1],1000))
        modified = copy.deepcopy(messages)
        modified[-1]['content']='Completely different outcome-revealing teacher explanation.'
        changed = writer.completion_tokens(tokenizer,modified,1000)
        self.assertEqual(changed['input_ids'][:n],encoded['input_ids'][:n])

    def test_no_silent_truncation(self):
        with self.assertRaises(ValueError):
            writer.completion_tokens(ToyTokenizer(),research('a','2024-01-01',target=True)['messages'],10)


class WriterEncoding(unittest.TestCase):
    def test_immutable_revision_required(self):
        with self.assertRaises(ValueError):
            writer._model_config({'model_id': 'model', 'model_revision': 'main', 'minimum_eval_date': '2024-10-01'})

    def test_last_report_token_is_normalized_and_bound_to_adapter(self):
        from types import SimpleNamespace
        import torch

        states = torch.tensor([[[10., 0.], [0., 2.]]])
        def read(input_ids, use_cache):
            self.assertEqual(input_ids.tolist(), [[8, 9]])
            self.assertFalse(use_cache)
            return SimpleNamespace(last_hidden_state=states)
        model = SimpleNamespace(base_model=read, device='cpu', config=SimpleNamespace(max_position_embeddings=4))
        tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [8, 9])
        config = {'writer_adapter_sha256': 'published', 'model_id': 'fixture', 'model_revision': 'a' * 40}
        rows = [{'game_id': 'espn:123'}]
        with tempfile.TemporaryDirectory() as directory, patch.object(writer, '_load_model', return_value=(model, tokenizer)):
            root = Path(directory)
            game = root / 'output/espn_123'
            game.mkdir(parents=True)
            (game / 'research-report.md').write_text('Three report sections')
            trace = game / 'trace.json'
            trace.write_text(json.dumps({'config': {'writer_adapter_sha256': 'published'}}))
            writer.encode_report_vectors(root, config, rows)
            with np.load(root / 'report_vectors.npz') as result:
                np.testing.assert_array_equal(result['embeddings'], [[0., 1.]])
                self.assertEqual(result['game_ids'].tolist(), ['espn:123'])
                self.assertEqual(result['writer_sha256'].item(), 'published')
            trace.write_text(json.dumps({'config': {'writer_adapter_sha256': 'different'}}))
            with self.assertRaisesRegex(ValueError, 'checkpoint differs'):
                writer.encode_report_vectors(root, config, rows)


class OptimizerResumeIntegration(unittest.TestCase):
    def setUp(self):
        import torch
        from types import SimpleNamespace
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__();self.embedding=torch.nn.Embedding(256,4);self.dropout=torch.nn.Dropout(.2)
                self.output=torch.nn.Linear(4,256)
            def encode(self,ids):return self.dropout(self.embedding(ids))
            def forward(self,input_ids,attention_mask,labels,use_cache):
                logits=self.output(self.encode(input_ids))
                return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits.reshape(-1,256),labels.reshape(-1),ignore_index=-100))
            def save_pretrained(self,path,**kwargs):
                Path(path).mkdir(parents=True,exist_ok=True);torch.save(self.state_dict(),Path(path)/'weights.pt')
        self.Model=TinyModel;self.tokenizer=ToyTokenizer()
        self.config={'model_id':'fixture/model','model_revision':'a'*40,'minimum_eval_date':'2024-01-01','seed':230,
                     'research':{'epochs':2,'gradient_accumulation_steps':2,'learning_rate':.01},
                     'forecast':{'epochs':2,'gradient_accumulation_steps':2,'learning_rate':.01,'head_learning_rate':.01,
                                 'brier_loss_weight':1.,'explanation_loss_weight':.3,'max_seq_length':1024}}
        self.patches=contextlib.ExitStack()
        self.patches.enter_context(patch.object(writer,'_adapter_state',side_effect=lambda model:model.state_dict()))
        self.patches.enter_context(patch.object(writer,'_apply_adapter',side_effect=lambda model,state:model.load_state_dict(state,strict=True)))
        self.patches.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.addCleanup(self.patches.close)

    def new(self,seed=23):
        import torch
        torch.manual_seed(seed);model=self.Model();head=torch.nn.Linear(4,1)
        torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
        return model,head

    def test_research_actual_loop_resumes_exact_data_dropout_and_optimizer(self):
        import torch
        rows=[research(str(i),'2024-01-01',target=True) for i in range(5)]
        encoded=[writer.completion_tokens(self.tokenizer,row['messages'],1024) for row in rows]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);model,_=self.new()
            complete=writer._research_steps(model,self.tokenizer,rows,encoded,root/'full',self.config)
            expected=copy.deepcopy(model.state_dict());model,_=self.new()
            with self.assertRaisesRegex(RuntimeError,'checkpointed'):
                writer._research_steps(model,self.tokenizer,rows,encoded,root/'resume',self.config,stop_after_steps=2)
            restored,_=self.new(99)
            resumed=writer._research_steps(restored,self.tokenizer,rows,encoded,root/'resume',self.config)
            self.assertEqual(complete,resumed)
            for key,value in expected.items():self.assertTrue(torch.equal(value,restored.state_dict()[key]),key)


if __name__=='__main__':
    unittest.main()
