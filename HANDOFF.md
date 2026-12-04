# Reproducing the final comparison

The primary [project report](results/train_dev.html) covers statistics, statistics plus reports, and gradient boosting. The result record stores architecture selection, expanded DEV controls and the final TEST run under `report_conditioned_network`. The `halfseason_test` entry contains the build ID, split-level scores, per-game raw forecasts and date-bootstrap intervals. Git revision `5ffaf49` preserves the earlier investigations.

## Frozen inputs

The completed worker’s archive is `runs/final_forecast/test-bundle.tgz` in the maintainer worktree. Its SHA-256 is `7ac5e25bb52696ffd08c749620d93f90908d8ef77ba1200262122e7e98c9bbee`. Its project S3 key is `s3://cs230-nba-543587017290-us-west-2/forecast/cs230-transfer/halfseason-dev-chosen33/test-bundle.tgz`. The public dataset release predates these derived inputs. Reproduction from a fresh clone requires access to the final archive.

On the CPU worker, extract `initial.npz`, `final.npz` and `params.json` into one directory and run the repository entry point. The published worker used Python 3.12, PyTorch 2.6.0 CPU, NumPy 2.2.5, SciPy 1.15.2 and scikit-learn 1.9.1 with two BLAS and PyTorch threads.

```sh
mkdir -p runs/final_forecast/inputs
tar -xzf runs/final_forecast/test-bundle.tgz -C runs/final_forecast/inputs initial.npz final.npz params.json
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/train_report_conditioned_network.py runs/final_forecast/inputs runs/final_forecast/predictions.npz
```

The initial archive fits TRAIN and forecasts DEV. The final archive fits TRAIN + DEV and forecasts TEST. The evaluation feature arrays inside both worker archives carry the internal prefix `test_`. The output names distinguish the actual partitions: `train_`, `dev_` and `test_`, each followed by `off` (statistics), `on` (optional reports) or `gb` (boosting). The target and mixed-format weights are already materialized in each fitting archive.

The frozen writer adapter digest is `363285a70d20259c98f6708ed31569d436ffcd012848e037666293a4fcaf6c92`. Its 831 teacher targets are in `runs/full_forecast/mixed/research_examples.jsonl`. The original paired-report embeddings are in `runs/full_forecast/mixed/reports/report_vectors.npz`, SHA-256 `fee9ea255e22bbb0ee5f5dd8538c20a084bae170cbdab8cb649fbe908fdfa35c`. Keep source packets, teacher receipts, raw reports, vectors, dated odds and release records for provenance.

## Verifying predictions

The original AWS predictions for all three partitions are alongside the input archive under `test-pred.npz` (SHA-256 `d6ba7cb42c63175ca4e1de58e6008d1c29efaf896639d51cf6fda4f47cd713ce`). The tracked result record includes all 1,819 raw TEST predictions. On the maintainer Mac with PyTorch 2.15.0, the simplified and archived neural trainers produced identical predictions on both full fits. The Mac neural predictions differed from the published Linux/PyTorch 2.6.0 run. Gradient boosting reproduced the archived probabilities exactly across hosts. The paper uses the original AWS predictions.
