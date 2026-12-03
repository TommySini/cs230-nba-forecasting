#!/bin/bash
set -euo pipefail
shutdown -h +350
export PATH=/root/.local/bin:$PATH HF_HOME=/opt/hf AWS_DEFAULT_REGION="$DATA_REGION"
mkdir -p /opt/repo /opt/batch/output
cd /opt/repo
exec > >(tee /var/log/scout-reports.log) 2>&1
sync_progress() {
    aws s3 sync /opt/batch/output "$REPORTS/output/" --exclude '*.tmp' --only-show-errors &&
        aws s3 cp /var/log/scout-reports.log "$METRICS/worker.log" --only-show-errors
}
trap 'if test -n "${backup:-}"; then kill "$backup" || true; wait "$backup" || true; fi; sync_progress || true; shutdown -h now' EXIT
aws s3 cp "$CODE_URI" /tmp/code.tgz --only-show-errors
echo "$CODE_SHA  /tmp/code.tgz" | sha256sum -c -
tar xzf /tmp/code.tgz
test -s config/gradient_boosting.json
aws s3 cp "$REQUEST_URI" /tmp/request.json.gz --only-show-errors
echo "$REQUEST_SHA  /tmp/request.json.gz" | sha256sum -c -
gzip -dc /tmp/request.json.gz > /opt/batch/request.json
aws s3 sync "$ADAPTER/" /opt/adapter --only-show-errors
aws s3 cp "$INPUTS/input.json" /tmp/writer.json --only-show-errors
aws s3 sync "$REPORTS/output/" /opt/batch/output --only-show-errors
(while sleep 60; do sync_progress || true; done) &
backup=$!
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.13 .inference
uv pip install --python .inference/bin/python --group research
export PATH=/opt/repo/.inference/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=/opt/repo/scripts
python -c 'from bam_pilot import load_config; load_config()'
model=$(python - <<'PY'
import json
from bam_training import _adapter_hash
from huggingface_hub import snapshot_download
from pathlib import Path
if _adapter_hash('/opt/adapter') != json.loads(Path('/tmp/writer.json').read_bytes())['sha256']:
    raise ValueError('Downloaded adapter differs from the completed full fit')
model = json.loads(Path('/opt/batch/request.json').read_bytes())['model']
print(snapshot_download(model['model_id'], revision=model['model_revision']))
PY
)
python scripts/bam_pilot.py infer --round /opt/batch --snapshot-path "$model" --writer-adapter /opt/adapter --adapted-only
sync_progress
# This bundle contains only pregame rows and configuration. Heads run separately.
aws s3 cp "$HEAD_URI" /tmp/head.tgz --only-show-errors
echo "$HEAD_SHA  /tmp/head.tgz" | sha256sum -c -
tar xzf /tmp/head.tgz -C /opt/batch
python - <<'PY'
import json
from pathlib import Path
path = Path('/opt/batch/config.json')
from bam_training import REPORT_ENCODER
config = json.loads(path.read_bytes())
config['report_encoder'] = REPORT_ENCODER
config['writer_adapter_sha256'] = json.loads(Path('/tmp/writer.json').read_bytes())['sha256']
path.write_text(json.dumps(config))
PY
uv venv --python 3.12 .fit
uv pip install --python .fit/bin/python --group training
.fit/bin/python - <<'PY'
import json
from pathlib import Path
from bam_training import encode_report_vectors, read_rows
root = Path('/opt/batch')
rows = [row for name in ('head_inputs', 'head_dev', 'head_test') for row in read_rows(root / (name + '.jsonl'))]
manifest = json.loads((root / 'report_cohort.json').read_bytes())
if len(rows) != 396 or {(r['game_id'], r['split']) for r in rows} != {(r['game_id'], r['split']) for r in manifest}:
    raise ValueError('Report encoding differs from locked 396-game cohort')
encode_report_vectors(root, json.loads((root / 'config.json').read_bytes()), rows)
PY
for file in report_vectors.npz config.json; do
    aws s3 cp "/opt/batch/$file" "$REPORTS/$file" --only-show-errors
done
echo complete | aws s3 cp - "$METRICS/complete.txt"
