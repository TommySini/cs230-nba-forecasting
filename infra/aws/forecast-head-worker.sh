#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd /tmp
aws s3 cp "$BUNDLE" input.tgz --only-show-errors
echo "$BUNDLE_SHA  input.tgz" | sha256sum -c -
tar xzf input.tgz
python3 -m venv /tmp/forecast-env
source /tmp/forecast-env/bin/activate
if [[ "$STAGE" = fit ]]; then
    aws s3 cp "$VECTOR_URI" batch/report_vectors.npz --only-show-errors
    pip install --disable-pip-version-check torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
    pip install --disable-pip-version-check numpy==2.2.5 scipy==1.15.2 scikit-learn==1.9.1 joblib==1.6.0
    for stage in dev-heads score-dev-heads refit-head; do
        python bam_training.py --stage "$stage" --run-dir batch --config batch/config.json
    done
    tar czf frozen.tgz batch
    aws s3api put-object --bucket "$BUCKET" --key "$PREFIX/frozen.tgz" --body frozen.tgz --if-none-match '*'
else
    aws s3 cp "s3://$BUCKET/$PREFIX/frozen.tgz" frozen.tgz --only-show-errors
    tar xzf frozen.tgz
    pip install --disable-pip-version-check pyarrow
    python - <<'PY'
from pathlib import Path
import json
import pyarrow.parquet as pq
root = Path('batch')
cohort = json.loads((root/'report_cohort.json').read_bytes())
games = [g for g in cohort if g['split'] == 'test']
assert len(games) == 60 and (root/'final_fit.json').is_file()
labels = []
for split in sorted({g['season_split'] for g in games}):
    ids = [g['game_id'] for g in games if g['season_split'] == split]
    labels.extend(pq.read_table(f'labels_{split}.parquet', columns=['game_id','home_win'],
                                filters=[('game_id','in',ids)]).to_pylist())
assert len(labels) == len(games) and {r['game_id'] for r in labels} == {r['game_id'] for r in games}
(root/'labels_test.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in labels))
PY
    python bam_training.py --stage score-holdout --run-dir batch --config batch/config.json
    for file in dev_comparison head_selection final_fit test_predictions stats_test_predictions holdout_metrics; do
        aws s3api put-object --bucket "$BUCKET" --key "$PREFIX/$file.json" --body "batch/$file.json" --if-none-match '*'
    done
fi
