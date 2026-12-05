# Reproduce the forecasting results

## Verify the paper from a fresh clone

Run the following command from the repository root with Python and NumPy. It verifies the reference checksum and recomputes Brier for each partition, the two TEST seasons and the three paired date-bootstrap intervals. The inputs are the published game IDs, dates, outcomes, report-availability flags and model probabilities. No AWS account, model download or API call is needed to score them.

```sh
uv run --no-project --python 3.12 --with numpy==2.2.5 python scripts/score_forecasts.py
```

[Project report](../results/report.html) · [Per-game predictions](../results/game_forecasts.csv.gz) · [Metrics and run records](../results/report_forecasts.json)

## Retrain from frozen inputs

The private 29 MB worker archive provides the inputs for a CPU rerun, including the fitted writer’s report vectors and materialized supervision targets. The project S3 key is `s3://cs230-nba-543587017290-us-west-2/forecast/cs230-transfer/halfseason-dev-chosen33/test-bundle.tgz`. Maintainers also have it locally. The original public Parquet release predates the final vectors. Distribution rights for the complete derived-input bundle have not been established.

The published environment used Linux x86-64, Python 3.12, CPU PyTorch 2.6.0 and two compute threads. From the repository root:

```sh
uv venv --python 3.12 .venv-forecast
uv pip install --python .venv-forecast/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-forecast/bin/python --group forecast
.venv-forecast/bin/python scripts/prepare_forecast_inputs.py runs/final_forecast/inputs --archive runs/final_forecast/test-bundle.tgz
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv-forecast/bin/python scripts/train_report_conditioned_network.py runs/final_forecast/inputs runs/final_forecast/predictions.npz
.venv-forecast/bin/python scripts/score_forecasts.py --predictions runs/final_forecast/predictions.npz
```

The initial fit trains on 13,208 games and scores 1,794 DEV games. The final fit trains on 15,002 games and scores 1,819 TEST games. The writer stays frozen. Predictions are keyed by partition and model: `off` for statistics, `on` for optional reports and `gb` for gradient boosting. The published prediction archive SHA-256 is `d6ba7cb42c63175ca4e1de58e6008d1c29efaf896639d51cf6fda4f47cd713ce`. The cleaned trainer reproduced all nine reference arrays exactly in the original Linux CPU environment (CodeBuild run `a82fc9fa-ab96-42e6-b956-2c07b2061459`). A Mac using PyTorch 2.15.0 reproduced the boosting probabilities exactly but gave slightly different neural probabilities.

## Rebuild the inputs and writer

1. Install the local dependencies and obtain the historical Parquet release following the [data guide](data_reconstruction.md). Keep the timestamped historical odds CSV and the game-note sources with their provenance.
2. Follow the [writer workflow](writer.md) to turn paired pregame evidence into home, away and matchup reports and frozen vectors. For the published run the adapter digest is `363285a70d20259c98f6708ed31569d436ffcd012848e037666293a4fcaf6c92`. The teacher targets are in `runs/writer/research_examples.jsonl`. The published embedding archive is `runs/writer/reports/report_vectors.npz`, SHA-256 `fee9ea255e22bbb0ee5f5dd8538c20a084bae170cbdab8cb649fbe908fdfa35c`.
3. Run the command below with the release, paired-report cohort, embeddings and historical odds available. It joins by game ID, applies the published split, computes market targets and writes the two fitting archives and boosting parameters. Use these as the input directory for the training command above.

```sh
.venv/bin/python scripts/prepare_forecast_inputs.py runs/final_forecast/inputs
```

The input builder verifies the published archive SHA-256, `7ac5e25bb52696ffd08c749620d93f90908d8ef77ba1200262122e7e98c9bbee`, before extraction. Source assembly and archive extraction are alternative ways to populate a new input directory.

The public release and raw-source stores are separate from the local runs. Earlier pilot artifacts are recoverable from the maintainer’s private archive and the pre-cleanup Git history.
