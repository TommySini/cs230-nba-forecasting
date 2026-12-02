#!/bin/bash
set -euo pipefail
shutdown -h +350
export PATH=/root/.local/bin:$PATH HF_HOME=/opt/hf AWS_DEFAULT_REGION="$DATA_REGION"
mkdir -p /opt/run/research/final/checkpoints /opt/repo
cd /opt/repo
exec > >(tee /var/log/scout-fit.log) 2>&1
checkpoints=/opt/run/research/final/checkpoints
sync_progress() {
    aws s3 cp /var/log/scout-fit.log "$METRICS/worker.log" --only-show-errors
    if test -s "$checkpoints/latest.json"; then
        cp "$checkpoints/latest.json" /tmp/fit-pointer.json
        dir=$(python3 -c 'import json;print(json.load(open("/tmp/fit-pointer.json"))["checkpoint"])')
        if test "$dir" != "$(cat /tmp/last-saved 2>/dev/null || true)"; then
            aws s3 sync "$checkpoints/$dir/" "$ARTIFACTS/checkpoints/$dir/" --only-show-errors || return 1
            aws s3 cp /tmp/fit-pointer.json "$ARTIFACTS/checkpoints/latest.json" --only-show-errors || return 1
            echo "$dir" > /tmp/last-saved
        fi
    fi
}
trap 'if test -n "${backup:-}"; then kill "$backup" || true; wait "$backup" || true; fi; sync_progress || true; shutdown -h now' EXIT
aws s3 cp "$CODE_URI" /tmp/code.tar.gz --only-show-errors
echo "$CODE_SHA  /tmp/code.tar.gz" | sha256sum -c -
tar xzf /tmp/code.tar.gz
aws s3 cp "$TEACHER/research_examples.jsonl" /opt/run/research_examples.jsonl --only-show-errors
aws s3 cp "$INPUTS/input.json" /tmp/fit-input.json --only-show-errors
digest=$(python3 -c 'import json;print(json.load(open("/tmp/fit-input.json"))["sha256"])')
echo "$digest  /opt/run/research_examples.jsonl" | sha256sum -c -
aws s3 cp "$INPUTS/config.json" /opt/run/config.json --only-show-errors
echo "$CONFIG_SHA  /opt/run/config.json" | sha256sum -c -
aws s3api list-objects-v2 --bucket "$ARTIFACT_BUCKET" --prefix "$CHECKPOINT_KEY/latest.json" --output json >/tmp/checkpoint-keys.json
if python3 -c 'import json,sys;sys.exit(not json.load(open("/tmp/checkpoint-keys.json")).get("KeyCount"))'; then
    aws s3 cp "$ARTIFACTS/checkpoints/latest.json" "$checkpoints/latest.json" --only-show-errors
    dir=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint"])' "$checkpoints/latest.json")
    aws s3 sync "$ARTIFACTS/checkpoints/$dir/" "$checkpoints/$dir/" --only-show-errors
fi
(while sleep 60; do sync_progress || true; done) &
backup=$!
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .fit
uv pip install --python .fit/bin/python --group training
.fit/bin/python scripts/bam_training.py --stage research-train --run-dir /opt/run --config /opt/run/config.json --budget-seconds 20000
aws s3 sync /opt/run/research/final/adapter "$ARTIFACTS/adapter/" --only-show-errors
aws s3 cp /opt/run/research/final/training.json "$METRICS/training.json" --only-show-errors
echo complete | aws s3 cp - "$METRICS/complete.txt" --only-show-errors
