"""Launch bounded GPU jobs for the concept pilot on EC2 (Oregon IAM stack cs230-train-pilot-20261108).

Jobs (config/bam_aws.json):
  smoke     forecaster role: synthetic concept-head run on the real model (bam_train_only --smoke)
  research  researcher role: one bam_pilot research round with vLLM (pregame/ in, research/ out)
  train     forecaster role: the admitted TRAIN pilot (targets/ in, checkpoints/ and metrics/ out)

Every instance arms `shutdown -h +max_minutes` before any setup and is launched with
InstanceInitiatedShutdownBehavior=terminate, so it terminates even if the job hangs.
Code comes from a content-addressed worker archive uploaded to code/; no credentials are placed on
the instance (it uses its /cs230/ instance profile).

Commands: check | upload-code | plan | admit | launch. `plan` and `admit` make no AWS calls.
For an asynchronous research request, `plan --fleet-spec PATH` renders its CloudFormation template;
`launch --dry-run` asks EC2 to check permissions without starting anything.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/bam_aws.json"
FORECASTER_CONFIG = "config/bam_train_only_concept_pilot.json"
STACK_PROFILES = {"researcher": "ResearchProfile", "forecaster": "TrainingProfile", "controller": "ControllerProfile"}
GROUPS = {"researcher": ("research", "3.13"), "forecaster": ("training", "3.12"), "controller": ("controller", "3.13")}
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_config(path=CONFIG_PATH):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(config.get("schema_version") == 1 and {"smoke", "research", "train"} <= set(config["jobs"])
             <= {"smoke", "research", "train", "teacher"}, "Unknown AWS config")
    for job in config["jobs"].values():
        _require(job["role"] in GROUPS and 10 <= job["max_minutes"] <= 24 * 60, "Each job needs a GPU role and 10 min-24 h limit")
    return config


def readiness(config):
    blockers = []
    if not config.get("bucket"):
        blockers.append("bucket: create the stack's ArtifactBucketName bucket in Oregon and enter it in config/bam_aws.json")
    if config.get("stack_region", config["region"]) != "us-west-2":
        blockers.append("stack_region: the scoped IAM stack and artifact bucket are in us-west-2")
    return blockers


def s3_uri(config, *parts):
    return f"s3://{config['bucket']}/{config['prefix']}/" + "/".join(parts)


def _safe(value, name):
    _require(isinstance(value, str) and SAFE.fullmatch(value), f"{name} must be a simple identifier")
    return value


def user_data(config, job, *, code_key, run_id, round_name=None, manifest_sha256=None):
    """Bash for the instance: termination armed first, then code, environment, job, upload."""
    spec = config["jobs"][job]
    group, python = GROUPS[spec["role"]]
    run_id = _safe(run_id, "run_id")
    content_addressed = isinstance(code_key, str) and re.fullmatch(r"([0-9a-f]{64})\.tar\.gz", code_key)
    code = s3_uri(config, "code", code_key if content_addressed else _safe(code_key, "code_key"))
    log_target = s3_uri(config, "research" if spec["role"] == "researcher" else "metrics", run_id, "logs", f"{job}.log")
    lines = ["#!/bin/bash", "set -euo pipefail",
             f"shutdown -h +{int(spec['max_minutes'])}  # armed before any work; instance terminates on shutdown",
             "exec > >(tee /var/log/bam-job.log) 2>&1",
             f"trap 'aws s3 cp /var/log/bam-job.log {shlex.quote(log_target)} || true; shutdown -h now' EXIT",
             "export HOME=/root PATH=/root/.local/bin:$PATH HF_HOME=/opt/hf AWS_DEFAULT_REGION=us-west-2",
             "mkdir -p /opt/repo /opt/out && cd /opt/repo",
             f"aws s3 cp {shlex.quote(code)} /opt/code.tar.gz",
             *([f"echo '{content_addressed[1]}  /opt/code.tar.gz' | sha256sum -c -"] if content_addressed else []),
             "tar -xzf /opt/code.tar.gz -C /opt/repo",
             "curl -LsSf https://astral.sh/uv/install.sh | sh",
             f"uv venv --python {python} .venv && uv pip install --python .venv/bin/python --group {group}"]
    if job == "smoke":
        lines += [f".venv/bin/python scripts/bam_train_only.py --smoke --config {FORECASTER_CONFIG} --output /opt/out",
                  f"aws s3 cp --recursive /opt/out {shlex.quote(s3_uri(config, 'metrics', run_id, 'smoke'))}"]
    elif job == "research":
        round_name = _safe(round_name, "round")
        local = f"runs/{run_id}/research/rounds/{round_name}"
        output_uri = shlex.quote(s3_uri(config, "research", run_id, "rounds", round_name, "output"))
        request_uri = s3_uri(config, "pregame", run_id, "rounds", round_name, "request.json")
        lines += ['export PATH="/opt/repo/.venv/bin:$PATH"',
                  "ninja --version",
                  # Greedy decoding uses the native sampler; FlashInfer otherwise compiles
                  # a random-sampling kernel at startup even for temperature-zero requests.
                  "export VLLM_USE_FLASHINFER_SAMPLER=0",
                  f"mkdir -p {local}/output",
                  f"if aws s3 cp {shlex.quote(request_uri + '.gz')} {local}/request.json.gz; then",
                  f"  gzip -dc {local}/request.json.gz > {local}/request.json",
                  f"else aws s3 cp {shlex.quote(request_uri)} {local}/request.json; fi",
                  ".venv/bin/python - <<'PY'",
                  "import json; from huggingface_hub import snapshot_download",
                  f"model = json.load(open('{local}/request.json'))['model']",
                  "snapshot_download(model['model_id'], revision=model['model_revision'], local_dir='/opt/model')",
                  "PY",
                  f"(while sleep 60; do aws s3 sync {local}/output {output_uri} --only-show-errors || true; "
                  f"aws s3 cp /var/log/bam-job.log {shlex.quote(log_target)} --only-show-errors || true; done) &",
                  "sync_pid=$!",
                  "scout_exit=0",
                  f".venv/bin/python scripts/bam_pilot.py infer --run runs/{run_id} --round {local} --snapshot-path /opt/model "
                  f"--cpu-offload-gb {int(spec.get('cpu_offload_gb', 0))} || scout_exit=$?",
                  "kill $sync_pid || true",
                  f"aws s3 cp --recursive {local}/output {output_uri}",
                  'exit "$scout_exit"']
    elif job == "teacher":
        round_name = _safe(round_name, "round")
        target = s3_uri(config, "targets", run_id)
        local = f"runs/{run_id}"
        lines += [f"mkdir -p {local}/teacher",
                  f"aws s3 cp {target}/{round_name}/input.tar.gz /opt/controller-input.tar.gz",
                  f"tar -xzf /opt/controller-input.tar.gz -C {local}",
                  f"aws s3 sync {target}/teacher/ {local}/teacher/ --only-show-errors"]
        if round_name == "after-scouting":
            research = "research/rounds/000-researcher"
            sources = s3_uri(config, "research", run_id, "rounds", "000-researcher", "output")
            lines += [f"aws s3 sync {sources}/ {local}/{research}/output/ --only-show-errors",
                      f"aws s3 sync {target}/rows/ {local}/rows/ --only-show-errors",
                      f".venv/bin/python scripts/bam_pilot.py rows --run {local}",
                      f"aws s3 sync {local}/rows/ {target}/rows/ --only-show-errors"]
        lines += [
                  f"(while sleep 30; do aws s3 sync {local}/teacher/ {target}/teacher/ --only-show-errors || true; done) &",
                  "sync_pid=$!", "teacher_exit=0",
                  f".venv/bin/python scripts/bam_pilot.py teacher --run {local} --retry-throttled | tee /opt/teacher-result.json || teacher_exit=$?",
                  "kill $sync_pid || true",
                  f"aws s3 sync {local}/teacher/ {target}/teacher/ --only-show-errors"]
        if round_name == "after-scouting":
            lines += ['test "$teacher_exit" -eq 0',
                      f".venv/bin/python -c 'import json; "
                      f'ids=json.load(open("{local}/games.json"))["game_ids"]; '
                      'result=json.load(open("/opt/teacher-result.json")); '
                      'assert result.get("games", {}).get("ready_for_manual_review") == len(ids) and len(ids) > 0' + "'",
                      f"aws s3 cp /opt/teacher-result.json {target}/{round_name}/complete.json"]
        lines.append('exit "$teacher_exit"')
    elif job == "train":
        _require(isinstance(manifest_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", manifest_sha256), "Train job needs the bundle manifest SHA256")
        targets = s3_uri(config, "targets", run_id)
        lines += [f"aws s3 cp --recursive {shlex.quote(targets + '/bundle')} /opt/bundle",
                  f"aws s3 cp {shlex.quote(targets + '/admission.json')} /opt/admission.json",
                  f"aws s3 cp {shlex.quote(targets + '/preflight.json')} /opt/preflight.json",
                  f".venv/bin/python scripts/bam_train_only.py --config {FORECASTER_CONFIG} --bundle /opt/bundle "
                  f"--manifest-sha256 {manifest_sha256} --output /opt/out --admission /opt/admission.json "
                  f"--preflight-report /opt/preflight.json --job-id {run_id}",
                  f"aws s3 cp --recursive /opt/out {shlex.quote(s3_uri(config, 'checkpoints', run_id))}",
                  "for f in result_train.json learning_curve_train.json baseline_train.json model_files.json head_config.json; do "
                  f"aws s3 cp /opt/out/$f {shlex.quote(s3_uri(config, 'metrics', run_id))}/$f; done"]
    else:
        raise ValueError("Unknown job")
    return "\n".join(lines) + "\n"


def run_instances_params(config, job, script, *, ami_id, instance_profile_arn, run_id):
    spec = config["jobs"][job]
    params = {"ImageId": ami_id, "InstanceType": spec["instance_type"], "MinCount": 1, "MaxCount": 1,
              "IamInstanceProfile": {"Arn": instance_profile_arn}, "UserData": script,
              "InstanceInitiatedShutdownBehavior": "terminate",
              "MetadataOptions": {"HttpTokens": "required", "HttpEndpoint": "enabled"},
              "BlockDeviceMappings": [{"DeviceName": spec.get("root_device", "/dev/sda1"), "Ebs": {"VolumeSize": spec["volume_gb"], "VolumeType": "gp3",
                                                                          "DeleteOnTermination": True, "Encrypted": True}}],
              "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                  {"Key": "Project", "Value": "cs230"}, {"Key": "Job", "Value": job}, {"Key": "RunId", "Value": run_id},
                  {"Key": "MaxMinutes", "Value": str(spec["max_minutes"])}]}]}
    if config.get("subnet_id"):
        params["SubnetId"] = config["subnet_id"]
    if config.get("security_group_ids"):
        params["SecurityGroupIds"] = list(config["security_group_ids"])
    return params


def research_fleet_template(config, *, run_id, round_name, code_key, ami_id, root_device, profile_arn,
                            pools, expires_at, max_hourly_usd, attempt=1):
    """One asynchronous On-Demand request across eligible GPU/subnet pairs; never replace a completed worker."""
    _require(pools and len({(p["type"], p["subnet"]) for p in pools}) == len(pools), "Expected unique GPU pools")
    _require(type(attempt) is int and attempt >= 1, "Fleet attempt must be a positive integer")
    # A fulfilled request never launches again. Give an explicit retry its own request
    # and pinned template versions within the existing stack.
    suffix = "" if attempt == 1 else f"Attempt{attempt}"
    groups = {}
    for pool in pools:
        groups.setdefault(pool["cpu_offload_gb"], []).append(pool)
    resources, templates = {}, []
    for offload, choices in sorted(groups.items()):
        job = dict(config["jobs"]["research"], cpu_offload_gb=offload, root_device=root_device)
        worker = dict(config, subnet_id=None, jobs={**config["jobs"], "research": job})
        script = user_data(worker, "research", run_id=run_id, round_name=round_name, code_key=code_key)
        data = run_instances_params(worker, "research", script, ami_id=ami_id, instance_profile_arn=profile_arn,
                                    run_id=run_id)
        for key in ("MinCount", "MaxCount", "InstanceType"):
            del data[key]
        data["UserData"] = base64.b64encode(script.encode()).decode()
        key = f"ScoutTemplate{offload}{suffix}"
        resources[key] = {"Type": "AWS::EC2::LaunchTemplate", "Properties": {"LaunchTemplateData": data}}
        templates.append({"LaunchTemplateSpecification": {"LaunchTemplateId": {"Ref": key}, "Version": "1"},
                          "Overrides": [{"InstanceType": p["type"], "SubnetId": p["subnet"],
                                         "Priority": p["priority"]} for p in choices]})
    fleet_key = "ScoutFleet" + suffix
    resources[fleet_key] = {"Type": "AWS::EC2::EC2Fleet", "Properties": {
        "Type": "request", "ValidUntil": expires_at, "TerminateInstancesWithExpiration": True,
        "TargetCapacitySpecification": {"TotalTargetCapacity": 1, "OnDemandTargetCapacity": 1,
                                        "SpotTargetCapacity": 0, "DefaultTargetCapacityType": "on-demand"},
        "OnDemandOptions": {"AllocationStrategy": "prioritized", "MaxTotalPrice": str(max_hourly_usd)},
        "LaunchTemplateConfigs": templates,
        "TagSpecifications": [{"ResourceType": "fleet", "Tags": [
            {"Key": "Project", "Value": "cs230"}, {"Key": "RunId", "Value": run_id}]}]}}
    return {"AWSTemplateFormatVersion": "2010-09-09", "Resources": resources,
            "Outputs": {"FleetId": {"Value": {"Ref": fleet_key}}}}


def admission_receipt(preflight_path, forecaster_config, *, manifest_sha256, job_id, reservation_id, reserved_cents, region, now=None):
    """Launcher receipt bam_train_only checks before loading anything (see _read_execution_admission)."""
    from bam_training import value_hash
    raw = Path(preflight_path).read_bytes()
    preflight = json.loads(raw)
    _require(preflight.get("prerequisites_satisfied") is True and preflight.get("blockers") == [],
             "Preflight has blockers; resolve them before admission")
    binding = preflight.get("binding", {})
    model = {key: forecaster_config[key] for key in ("model_id", "model_revision")}
    _require(binding == {"job_id": job_id, "manifest_sha256": manifest_sha256, "config_sha256": value_hash(forecaster_config),
                         "model": model, "region": region}, "Preflight binding differs from this job, bundle, config or region")
    _require(type(reserved_cents) is int and reserved_cents > 0 and isinstance(reservation_id, str) and reservation_id.strip(),
             "A positive ledger reservation is required")
    checked = datetime.fromisoformat(preflight["checked_at"].replace("Z", "+00:00"))
    now = now or datetime.now(timezone.utc)
    expires = min(checked + timedelta(hours=23), now + timedelta(hours=12))
    _require(expires > now, "Preflight is too old; run it again")
    return {"platform": "aws_ec2", "status": "admitted", "reservation_id": reservation_id, "job_id": job_id,
            "config_sha256": value_hash(forecaster_config), "model": model, "manifest_sha256": manifest_sha256,
            "region": region, "max_runtime_seconds": forecaster_config["train_only"]["max_runtime_seconds"],
            "external_termination_armed": True, "reserved_cents": reserved_cents,
            "preflight_report_sha256": hashlib.sha256(raw).hexdigest(), "expires_at_utc": expires.isoformat()}


def code_archive(output):
    """Package the actual worker source and settings; record exactly which bytes the GPU runs."""
    tracked = subprocess.check_output(["git", "ls-files", "--", "scripts/*.py", "config/*.json"], cwd=ROOT, text=True)
    names = set(tracked.splitlines()) | {"pyproject.toml", "scripts/local_research.py"}
    with Path(output).open("wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name in sorted(names):
                data = (ROOT / name).read_bytes()
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
    return hashlib.sha256(Path(output).read_bytes()).hexdigest()


def aws_json(command, *args, allow_dry_run=False):
    result = subprocess.run([*command, *args], capture_output=True, text=True)
    if result.returncode:
        if allow_dry_run and "(DryRunOperation)" in result.stderr:
            return {"dry_run": "DryRunOperation", "would_succeed": True}
        raise RuntimeError(result.stderr.strip() or f"AWS CLI returned {result.returncode}")
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "upload-code", "plan", "admit", "launch"])
    parser.add_argument("--job", choices=["smoke", "research", "train", "teacher"])
    parser.add_argument("--run-id")
    parser.add_argument("--round")
    parser.add_argument("--code-key")
    parser.add_argument("--fleet-spec", type=Path, help="plan: verified GPU pools, AMI, root device, profile ARN, expiry and price bound")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--preflight")
    parser.add_argument("--reservation-id")
    parser.add_argument("--reserved-cents", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "check":
        print(json.dumps({"blockers": readiness(config)}, indent=2))
        return
    if args.command == "admit":
        forecaster = json.loads((ROOT / FORECASTER_CONFIG).read_text())
        receipt = admission_receipt(args.preflight, forecaster, manifest_sha256=args.manifest_sha256, job_id=args.run_id,
                                    reservation_id=args.reservation_id, reserved_cents=args.reserved_cents, region=config["region"])
        args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return
    blockers = readiness(config)
    _require(not blockers, "AWS config not ready: " + " | ".join(blockers))
    if args.command == "plan":
        if args.fleet_spec:
            _require(args.job == "research", "Only the research job uses a capacity fleet")
            spec = json.loads(args.fleet_spec.read_text())
            template = research_fleet_template(config, run_id=args.run_id, round_name=args.round,
                                               code_key=args.code_key, **spec.get("template_inputs", spec))
            print(json.dumps(template, indent=2))
        else:
            print(user_data(config, args.job, code_key=args.code_key, run_id=args.run_id, round_name=args.round,
                            manifest_sha256=args.manifest_sha256))
        return
    cli = ["aws", "--region", config["region"], "--output", "json", "--no-cli-pager"]
    if args.command == "upload-code":
        archive = ROOT / "runs" / "code.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        digest = code_archive(archive)
        key = f"{digest}.tar.gz"
        subprocess.run([*cli, "s3", "cp", str(archive), s3_uri(config, "code", key)], check=True)
        print(json.dumps({"code_key": key, "sha256": digest}))
        return
    role = config["jobs"][args.job]["role"]
    stack_cli = ["aws", "--region", config.get("stack_region", config["region"]), "--output", "json", "--no-cli-pager"]
    profile = aws_json(stack_cli, "cloudformation", "describe-stack-resource", "--stack-name", config["stack_name"],
                       "--logical-resource-id", STACK_PROFILES[role])
    profile_name = profile["StackResourceDetail"]["PhysicalResourceId"]
    account = aws_json(cli, "sts", "get-caller-identity")["Account"]
    profile_arn = f"arn:aws:iam::{account}:instance-profile/cs230/{profile_name}"
    ami_parameter = config["jobs"][args.job].get("ami_ssm_parameter", config["ami_ssm_parameter"])
    ami_id = aws_json(cli, "ssm", "get-parameter", "--name", ami_parameter)["Parameter"]["Value"]
    script = user_data(config, args.job, code_key=args.code_key, run_id=args.run_id, round_name=args.round,
                       manifest_sha256=args.manifest_sha256)
    params = run_instances_params(config, args.job, script, ami_id=ami_id, instance_profile_arn=profile_arn, run_id=args.run_id)
    params["ClientToken"] = hashlib.sha256(f"{args.run_id}/{args.job}/{args.round}".encode()).hexdigest()
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "bootstrap.sh"
        path.write_text(params.pop("UserData"))
        options = ["ec2", "run-instances", "--cli-input-json", json.dumps(params), "--user-data", "file://" + str(path)]
        if args.dry_run:
            result = aws_json(cli, *options, "--dry-run", allow_dry_run=True)
            print(json.dumps(result))
            return
        instance = aws_json(cli, *options)["Instances"][0]
    print(json.dumps({"instance_id": instance["InstanceId"], "job": args.job, "run_id": args.run_id,
                      "max_minutes": config["jobs"][args.job]["max_minutes"], "region": config["region"]}))


if __name__ == "__main__":
    main()
