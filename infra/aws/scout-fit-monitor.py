"""One Step Functions polling step. All durable launch receipts are in the run's S3 prefix."""
import hashlib
import json
import math
import os
import time

import boto3
from botocore.exceptions import ClientError

s3 = boto3.client("s3", region_name=os.environ["DATA_REGION"])
ec2 = boto3.client("ec2")
bucket = os.environ["BUCKET"]
teacher = os.environ["TEACHER"]
fit = os.environ["FIT"]


def read(key):
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "NoSuchKey":
            return None
        raise


def put(key, obj):
    s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(obj).encode())


def handler(event, context):
    # The state machine carries the same immutable deadline across polls.
    deadline = int(event["deadline"])
    receipt_key = fit + "/launch.json"
    old = json.loads(read(receipt_key) or "null")
    if old and old.get("instance"):
        instance = ec2.describe_instances(InstanceIds=[old["instance"]])["Reservations"][0]["Instances"][0]
        state = instance["State"]["Name"]
        if state != "terminated":
            if time.time() >= min(deadline, old["started"] + 6 * 3600):
                ec2.terminate_instances(InstanceIds=[old["instance"]])
            return {"status": "training", "instance":old["instance"], "state":state}
    if read(fit + "/complete.txt"):
        return {"status":"complete"}
    if time.time() >= deadline:
        return {"status":"expired"}
    expected = set(json.loads(read(fit + "/expected.json")))
    upstream = os.environ.get("UPSTREAM_FIT")
    if upstream:
        if not read(upstream + "/complete.txt"):
            return {"status": "waiting_for_fitted_writer"}
        training = json.loads(read(upstream + "/training.json"))
        digest = training["adapter_files_sha256"]
        if (len(expected) != int(os.environ.get("EXPECTED_GAMES", "209")) or set(training["training_game_ids"]) != expected
                or training["rows"] != 3 * len(expected) or len(digest) != 64):
            raise ValueError("Writer fit receipt differs from requested TRAIN games")
        if "EXPECTED_OPTIMIZER_STEPS" in os.environ:
            history = training.get("history", [])
            if (training.get("optimizer_steps") != int(os.environ["EXPECTED_OPTIMIZER_STEPS"])
                    or training.get("trainable_parameters", 0) <= 0 or not history
                    or any(not math.isfinite(row["mean_completion_ce"]) for row in history)
                    or training.get("base_model") != json.loads(os.environ["EXPECTED_BASE_MODEL"])):
                raise ValueError("Writer fit receipt differs from the locked training recipe")
    else:
        if not read(teacher + "/complete.txt"):
            return {"status":"waiting_for_teacher"}
        raw = read(teacher + "/research_examples.jsonl")
        if not raw:
            raise ValueError("Teacher marker has no training dataset")
        rows = [json.loads(line) for line in raw.splitlines()]
        pairs = {(r["game_id"],r["module"]) for r in rows}
        required = {(gid,role) for gid in expected for role in ("Home team","Away team","Matchup")}
        if (pairs != required or len(rows) != len(required) or len(expected) != int(os.environ.get("EXPECTED_GAMES", "209")) or
            any(r["split"] != "train" or [m["role"] for m in r["messages"]] != ["system","user","assistant"] for r in rows)):
            raise ValueError("Teacher examples differ from the selected TRAIN games and roles")
        digest = hashlib.sha256(raw).hexdigest()
    if old and old["digest"] != digest:
        raise ValueError("Training data changed between attempts")
    pending = old and "pool" in old
    attempt = old["attempt"] if pending else (old["attempt"] + 1 if old else 1)
    if attempt > int(os.environ.get("MAX_ATTEMPTS", "2")):
        return {"status":"needs_repair"}
    put(os.environ["INPUTS"] + "/input.json", {"sha256":digest})
    pools = json.loads(os.environ["POOLS"])
    if pending:
        pools = [old["pool"]] + [pool for pool in pools if pool != old["pool"]]
    for subnet, size in pools:
        # On a timeout retry this exact pool and token before trying any other pool.
        put(receipt_key, {"pool":[subnet, size], "attempt":attempt, "digest":digest})
        token = hashlib.sha256(f"{fit}/{digest}/{attempt}/{subnet}/{size}".encode()).hexdigest()
        try:
            launched = ec2.run_instances(LaunchTemplate={"LaunchTemplateId":os.environ["TEMPLATE"],
                                                       "Version":os.environ.get("TEMPLATE_VERSION", "1")},
                                         MinCount=1, MaxCount=1, InstanceType=size, SubnetId=subnet, ClientToken=token)
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("InsufficientInstanceCapacity","InsufficientHostCapacity","InstanceLimitExceeded","VcpuLimitExceeded"):
                continue
            raise
        instance = launched["Instances"][0]["InstanceId"]
        put(receipt_key, {"instance":instance,"attempt":attempt,"digest":digest,"started":int(time.time())})
        return {"status":"launched","instance":instance,"attempt":attempt}
    return {"status":"waiting_for_gpu","attempt":attempt}
