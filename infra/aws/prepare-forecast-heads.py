"""Prepare the locked NBA head comparison and its two independently scoped AWS builds."""

import tarfile, tempfile, hashlib, json, shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "destination",
    type=Path,
    help="Empty directory for the fit/scoring bundles and CloudFormation template",
)
root = parser.parse_args().destination
root.mkdir(parents=True, exist_ok=True)
if any(root.iterdir()):
    parser.error("Choose an empty destination to preserve existing immutable bundles")
mixed = Path("runs/full_forecast/mixed")
base = mixed / "reports"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


c = read(base / "report_cohort.json")
data = Path("data/processed")
manifest = read(data / "manifest.json")
markets = pq.read_table(
    data / "market_prices.parquet",
    columns=["game_id", "home_probability", "price_time_utc", "cutoff_utc"],
    filters=[("record_kind", "=", "cutoff")],
).to_pylist()
assert all(r["price_time_utc"] <= r["cutoff_utc"] for r in markets)
pm = {r["game_id"]: float(r["home_probability"]) for r in markets}
assert len(pm) == len(markets)
for r in c:
    r["polymarket_cutoff"] = pm.get(r["game_id"])
stats = np.load(mixed / "boosting/inputs.npz", allow_pickle=False)
X = dict(zip(stats["target_ids"], stats["target_x"], strict=True))
assert set(X) == {r["game_id"] for r in c}
result = {}
for stage in ("fit", "score"):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        shutil.copy("scripts/bam_training.py", d)
        if stage == "fit":
            batch = d / "batch"
            batch.mkdir()
            config = read(base / "config.json")
            config["writer_adapter_sha256"] = read(mixed / "fit/training.json")[
                "adapter_files_sha256"
            ]
            (batch / "config.json").write_text(json.dumps(config))
            (batch / "report_cohort.json").write_text(json.dumps(c))
            for split, filename in [
                ("train", "head_inputs"),
                ("dev", "head_dev"),
                ("test", "head_test"),
            ]:
                rows = [
                    json.loads(l)
                    for l in (base / (filename + ".jsonl")).read_text().splitlines()
                ]
                for r in rows:
                    r["statistics"] = [
                        float(v) if np.isfinite(v) else None for v in X[r["game_id"]]
                    ]
                (batch / (filename + ".jsonl")).write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )
                if split == "test":
                    continue
                gs = [r for r in c if r["split"] == split]
                labels = []
                for season in sorted({r["season_split"] for r in gs}):
                    assert season in ("train", "dev")
                    ids = [r["game_id"] for r in gs if r["season_split"] == season]
                    label_file = data / f"labels_{season}.parquet"
                    assert (
                        sha(label_file)
                        == manifest["tables"]["labels_" + season]["sha256"]
                    )
                    labels.extend(
                        pq.read_table(
                            label_file,
                            columns=["game_id", "home_win"],
                            filters=[("game_id", "in", ids)],
                        ).to_pylist()
                    )
                assert len(labels) == len(gs)
                (batch / f"labels_{split}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in labels)
                )
        else:
            shutil.copy(mixed / "heads/tabpfn.json", d)
            for split in {r["season_split"] for r in c if r["split"] == "test"}:
                src = data / f"labels_{split}.parquet"
                assert sha(src) == manifest["tables"]["labels_" + split]["sha256"]
                shutil.copy(src, d)
        with tarfile.open(root / (stage + ".tgz"), "w:gz") as tf:
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    tf.add(f, arcname=f.relative_to(d))
        result[stage] = sha(root / (stage + ".tgz"))
(root / "package.json").write_text(json.dumps(result))
print(
    result,
    {
        split: sum(
            r["split"] == split and r["polymarket_cutoff"] is not None for r in c
        )
        for split in ["train", "dev", "test"]
    },
)

package = result
bucket = "cs230-nba-543587017290-us-west-2"
region = "us-west-2"
name = "cs230-mixed-heads"
account = "543587017290"
prefix = "forecast/" + name
vectors = "forecast/cs230-mixed-report-vectors/outputs/report_vectors.npz"
marker = "forecast/cs230-mixed-report-vectors/metrics/complete.txt"
bucketarn = "arn:aws:s3:::" + bucket


def arn(object_key):
    return bucketarn + "/" + object_key


def allow(action, resources, **extra):
    return dict(Effect="Allow", Action=action, Resource=resources, **extra)


def role(service, policy):
    return {
        "Type": "AWS::IAM::Role",
        "Properties": {
            "AssumeRolePolicyDocument": {
                "Version": "2012-10-17",
                "Statement": [
                    {
                        "Effect": "Allow",
                        "Action": "sts:AssumeRole",
                        "Principal": {"Service": service + ".amazonaws.com"},
                    }
                ],
            },
            "Policies": [
                {
                    "PolicyName": "ScopedAccess",
                    "PolicyDocument": {"Version": "2012-10-17", "Statement": policy},
                }
            ],
        },
    }


def attribute(ref, key):
    return {"Fn::GetAtt": [ref, key]}


resources = {}
log = "/aws/codebuild/" + name
resources["BuildLog"] = {
    "Type": "AWS::Logs::LogGroup",
    "Properties": {"LogGroupName": log, "RetentionInDays": 14},
}
script = Path("infra/aws/forecast-head-worker.sh").read_text()
for stage in ("fit", "score"):
    key = prefix + "/inputs/" + package[stage] + ".tgz"
    get = [key, vectors] if stage == "fit" else [key, prefix + "/outputs/frozen.tgz"]
    put = (
        [prefix + "/outputs/frozen.tgz"]
        if stage == "fit"
        else [
            prefix + "/outputs/" + f + ".json"
            for f in (
                "dev_comparison",
                "head_selection",
                "final_fit",
                "test_predictions",
                "stats_test_predictions",
                "holdout_metrics",
            )
        ]
    )
    cap = stage.title()
    resources[cap + "Role"] = role(
        "codebuild",
        [
            allow("s3:GetObject", list(map(arn, get))),
            allow("s3:PutObject", list(map(arn, put))),
            allow(
                ["logs:CreateLogStream", "logs:PutLogEvents"],
                f"arn:aws:logs:{region}:{account}:log-group:{log}:*",
            ),
        ],
    )
    env = {
        "BUNDLE": "s3://" + bucket + "/" + key,
        "BUNDLE_SHA": package[stage],
        "VECTOR_URI": "s3://" + bucket + "/" + vectors,
        "BUCKET": bucket,
        "PREFIX": prefix + "/outputs",
        "STAGE": stage,
    }
    buildspec = {
        "version": 0.2,
        "phases": {
            "install": {"runtime-versions": {"python": "3.12"}},
            "build": {
                "commands": [
                    "cat > /tmp/forecast-worker.sh <<'CS230_SCRIPT'\n"
                    + script
                    + "\nCS230_SCRIPT\nbash /tmp/forecast-worker.sh"
                ]
            },
        },
    }
    resources[cap] = {
        "Type": "AWS::CodeBuild::Project",
        "Properties": {
            "Name": name + "-" + stage,
            "ServiceRole": attribute(cap + "Role", "Arn"),
            "TimeoutInMinutes": 35,
            "QueuedTimeoutInMinutes": 30,
            "ConcurrentBuildLimit": 1,
            "Artifacts": {"Type": "NO_ARTIFACTS"},
            "Source": {"Type": "NO_SOURCE", "BuildSpec": json.dumps(buildspec)},
            "Environment": {
                "Type": "LINUX_CONTAINER",
                "ComputeType": "BUILD_GENERAL1_SMALL",
                "Image": "aws/codebuild/standard:7.0",
                "EnvironmentVariables": [
                    {"Name": k, "Value": v} for k, v in env.items()
                ],
            },
            "LogsConfig": {
                "CloudWatchLogs": {
                    "Status": "ENABLED",
                    "GroupName": {"Ref": "BuildLog"},
                    "StreamName": stage,
                }
            },
        },
    }
resources["FlowRole"] = role(
    "states",
    [
        allow(
            "s3:ListBucket",
            bucketarn,
            Condition={"StringEquals": {"s3:prefix": marker}},
        ),
        allow(
            "codebuild:StartBuild", [attribute("Fit", "Arn"), attribute("Score", "Arn")]
        ),
        allow(
            "codebuild:BatchGetBuilds",
            [
                f"arn:aws:codebuild:{region}:{account}:build/{name}-{s}:*"
                for s in ("fit", "score")
            ]
            + [attribute("Fit", "Arn"), attribute("Score", "Arn")],
        ),
    ],
)
states = {
    "Vectors": {
        "Type": "Task",
        "Resource": "arn:aws:states:::aws-sdk:s3:listObjectsV2",
        "Parameters": {"Bucket": bucket, "Prefix": marker, "MaxKeys": 1},
        "Next": "Ready",
    },
    "Ready": {
        "Type": "Choice",
        "Choices": [{"Variable": "$.KeyCount", "NumericGreaterThan": 0, "Next": "Fit"}],
        "Default": "WaitForVectors",
    },
    "WaitForVectors": {"Type": "Wait", "Seconds": 120, "Next": "Vectors"},
    "Failed": {"Type": "Fail", "Cause": "Read CodeBuild worker log before restarting"},
    "Finished": {"Type": "Succeed"},
}
for s, nextstage in [("Fit", "Score"), ("Score", "Finished")]:
    states[s] = {
        "Type": "Task",
        "Resource": "arn:aws:states:::aws-sdk:codebuild:startBuild",
        "Parameters": {"ProjectName": {"Ref": s}},
        "Next": "Wait" + s,
    }
    states["Wait" + s] = {"Type": "Wait", "Seconds": 30, "Next": "Poll" + s}
    states["Poll" + s] = {
        "Type": "Task",
        "Resource": "arn:aws:states:::aws-sdk:codebuild:batchGetBuilds",
        "Parameters": {"Ids.$": "States.Array($.Build.Id)"},
        "ResultSelector": {"Build.$": "$.Builds[0]"},
        "Next": "Check" + s,
    }
    states["Check" + s] = {
        "Type": "Choice",
        "Choices": [
            {
                "Variable": "$.Build.BuildStatus",
                "StringEquals": "SUCCEEDED",
                "Next": nextstage,
            },
            {
                "Variable": "$.Build.BuildStatus",
                "StringEquals": "IN_PROGRESS",
                "Next": "Wait" + s,
            },
        ],
        "Default": "Failed",
    }
resources["Workflow"] = {
    "Type": "AWS::StepFunctions::StateMachine",
    "Properties": {
        "StateMachineName": name,
        "RoleArn": attribute("FlowRole", "Arn"),
        "Definition": {"StartAt": "Vectors", "TimeoutSeconds": 86400, "States": states},
    },
}
(root / "workflow.json").write_text(
    json.dumps(
        {
            "Description": "CS230 queued CPU head selection, frozen refits and separate holdout scoring",
            "Resources": resources,
        },
        indent=2,
    )
)
