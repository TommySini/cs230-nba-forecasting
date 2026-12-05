# Reproducing the scouting reports

The forecasting comparison uses cached Qwen report vectors. The optional GPU stages below rebuild the writer and reports when an experiment needs new text. The maintainer’s frozen writer inputs and outputs live under `runs/writer`. The public dataset release covers earlier source data. Reproducing the published writer requires the project’s saved cohort, opponent supplement and teacher targets. [Forecast reproduction](reproduction.md)

## Pregame evidence and teacher targets

The writer cohort contains 396 games with a packet from each team. The published split has 277 writer TRAIN games. Each contributes one home, one away and one matchup target. The teacher saw a TRAIN-only postmortem and used it to choose which pregame evidence to emphasize. The student prompt contains only the pregame evidence. The forecasting experiment defines its own chronological partitions. [Methods and results](../reports/text_experiments.md)

Run these commands from the repository root. The first checks the published game assignments and team source identities. The second reconstructs the inference request from the source snapshot, the opponent supplement, the frozen OCR pages and the stored pregame boosting priors. The original 225 PDF packets retained their line endings and original extraction quality. The remaining packets used the later extractor with whitespace cleanup and targeted OCR. Across all 396 games, the reconstructed request matched the archived request field for field. For ordinary replay, the exact assembled request already exists at `runs/writer/reports/request.json`.

```sh
.venv/bin/python scripts/scouting.py report-cohort
.venv/bin/python scripts/scouting.py prepare-reports --round runs/replay/reports
```

The published corpus in `runs/writer/research_examples.jsonl` preserves the 507 targets reused from the first 169 training games and 324 targets for the 108 additional games. Those targets reproduce the writer’s training data exactly. To generate fresh targets for all 277 games, the commands below prepare TRAIN evidence in a new directory and invoke Sonnet. The postgame preparation requires the project’s original raw sports data. This path uses the later direct-teacher prompt throughout and restores the OCR used for teacher evidence. It reproduces the pregame training prompt for 783 of the 831 published targets. The first 16 games contributed 48 targets from the earlier writer-draft workflow. Use the saved corpus to retain their original prompts and targets. Fresh generation incurs usage on the selected teacher account and can produce different prose. Omit `--stanford` to use the configured Bedrock teacher in an authorized environment.

```sh
.venv/bin/python scripts/scouting.py prepare-teacher --run runs/replay/teacher
.venv/bin/python scripts/scouting.py direct-teacher --run runs/replay/teacher --stanford
```

## Fit, generate and encode

The frozen recipe uses Qwen2.5-14B-Instruct at revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`, LoRA rank 8, alpha 16, dropout 0.05 and one epoch. The archived fit completed 416 optimizer steps on 831 examples. The student optimizes cross-entropy on the teacher’s prose. The base Qwen checkpoint stays fixed.

On a CUDA worker, install the `training` dependencies for fitting and encoding and the `research` dependencies in a separate environment for vLLM inference. In the commands below, `FIT_PYTHON` and `INFERENCE_PYTHON` name those interpreters and `QWEN_SNAPSHOT` names the local directory containing the pinned base checkpoint.

```sh
mkdir -p runs/replay/fit
cp runs/writer/research_examples.jsonl runs/replay/fit/
"$FIT_PYTHON" scripts/train_writer.py --run-dir runs/replay/fit --config runs/writer/reports/config.json
"$INFERENCE_PYTHON" scripts/scouting.py infer --round runs/replay/reports \
  --snapshot-path "$QWEN_SNAPSHOT" --adapted-only --writer-adapter runs/replay/fit/research/final/adapter
"$FIT_PYTHON" scripts/train_writer.py --run-dir runs/replay/reports \
  --config runs/writer/reports/config.json --encode-with-adapter runs/replay/fit/research/final/adapter
```

Each GPU inference game writes `output/<game>/research-report.md` and its prompt and completion trace. Encoding takes the frozen base model’s final hidden state at the last report token and normalizes it to unit length. The output archive contains one 5,120-component vector per game keyed by game ID. The saved writer adapter at `runs/writer/fit/adapter` can be used directly in both inference and encoding. [Forecast input reconstruction](reproduction.md)
