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
    python - <<'BASELINE'
import json
from pathlib import Path
from bam_training import metrics, paired_date_bootstrap, read_rows, write_json
root = Path('batch')
probs = json.loads(Path('tabpfn.json').read_bytes())
cohort = json.loads((root/'report_cohort.json').read_bytes())
assert set(probs) == {r['game_id'] for r in cohort if r['split'] in ('dev','test')}
for split, output in [('dev', 'dev_comparison.json'), ('test', 'holdout_metrics.json')]:
    games = [r for r in cohort if r['split'] == split]
    labels = {r['game_id']: r['home_win'] for r in read_rows(root/f'labels_{split}.jsonl')}
    ids = [r['game_id'] for r in games]
    assert set(ids) == set(labels)
    result = json.loads((root/output).read_bytes())
    result['tabpfn'] = metrics([probs[g] for g in ids], [labels[g] for g in ids])
    if split == 'test':
        hybrid = json.loads((root/'test_predictions.json').read_bytes())
        pairs = [dict(game_id=g['game_id'], game_date_et=g['date'], p_boost=probs[g['game_id']]) for g in games]
        delta = paired_date_bootstrap(pairs, [hybrid[g] for g in ids], labels)
        delta['hybrid_minus_tabpfn_brier'] = delta.pop('hybrid_minus_boost_brier')
        result['paired_hybrid_vs_tabpfn'] = delta
    write_json(root/output, result)
BASELINE
    for file in dev_comparison head_selection final_fit test_predictions stats_test_predictions holdout_metrics; do
        aws s3api put-object --bucket "$BUCKET" --key "$PREFIX/$file.json" --body "batch/$file.json" --if-none-match '*'
    done
fi
