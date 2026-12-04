"""Launcher: termination armed first, role-scoped S3 paths, and receipts the TRAIN worker accepts."""
from datetime import datetime, timedelta, timezone
import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from subprocess import CompletedProcess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bam_aws_launch as launch
from bam_training import value_hash

ROOT = Path(__file__).resolve().parents[1]


def config():
    value = launch.load_config()
    value["bucket"] = "cs230-artifacts-example"
    return value


class UserDataTests(unittest.TestCase):
    def test_scout_queue_waits_for_one_worker_and_expires(self):
        pools = [{"type": "g6e.2xlarge", "subnet": "a", "cpu_offload_gb": 0, "priority": 1},
                 {"type": "g5.2xlarge", "subnet": "b", "cpu_offload_gb": 17, "priority": 2}]
        template = launch.research_fleet_template(config(), run_id="pilot", round_name="000-researcher",
            code_key="c.tar.gz", ami_id="ami-pilot", root_device="/dev/xvda", profile_arn="scoped-role",
            pools=pools, expires_at="2030-01-01T00:00:00Z", max_hourly_usd="2.25")
        resources = template["Resources"]
        fleet = resources["ScoutFleet"]["Properties"]
        self.assertEqual(fleet["Type"], "request")
        self.assertTrue(fleet["TerminateInstancesWithExpiration"])
        self.assertEqual(fleet["TargetCapacitySpecification"]["TotalTargetCapacity"], 1)
        for group in fleet["LaunchTemplateConfigs"]:
            key = group["LaunchTemplateSpecification"]["LaunchTemplateId"]["Ref"]
            data = resources[key]["Properties"]["LaunchTemplateData"]
            script = base64.b64decode(data["UserData"]).decode()
            self.assertIn("--cpu-offload-gb " + key.removeprefix("ScoutTemplate"), script)
            self.assertNotIn("SubnetId", data)
            self.assertEqual(data["InstanceInitiatedShutdownBehavior"], "terminate")

    def test_dry_run_reports_permission_only_for_ec2_dry_run_response(self):
        with patch.object(launch.subprocess, "run") as call:
            call.return_value = CompletedProcess([], 254, "", "(DryRunOperation) Request would have succeeded")
            result = launch.aws_json(["aws"], "ec2", "run-instances", "--dry-run", allow_dry_run=True)
            self.assertTrue(result["would_succeed"])
            call.return_value = CompletedProcess([], 254, "", "(UnauthorizedOperation) Access denied")
            with self.assertRaisesRegex(RuntimeError, "UnauthorizedOperation"):
                launch.aws_json(["aws"], "ec2", "run-instances", "--dry-run", allow_dry_run=True)

    def test_shutdown_is_armed_before_any_work_and_instances_terminate(self):
        for job, extra in (("smoke", {}), ("research", {"round_name": "000-researcher"}), ("train", {"manifest_sha256": "a" * 64})):
            script = launch.user_data(config(), job, code_key="abc123.tar.gz", run_id="pilot-1", **extra)
            lines = script.splitlines()
            self.assertEqual(lines[:2], ["#!/bin/bash", "set -euo pipefail"])
            self.assertTrue(lines[2].startswith(f"shutdown -h +{config()['jobs'][job]['max_minutes']}"), job)
            self.assertIn("trap '", script)
            params = launch.run_instances_params(config(), job, script, ami_id="ami-1",
                                                 instance_profile_arn="arn:aws:iam::123456789012:instance-profile/cs230/p", run_id="pilot-1")
            self.assertEqual(params["InstanceInitiatedShutdownBehavior"], "terminate")
            self.assertEqual(params["MetadataOptions"]["HttpTokens"], "required")
            self.assertTrue(params["BlockDeviceMappings"][0]["Ebs"]["Encrypted"])
            self.assertNotIn("AWS_SECRET", script); self.assertNotIn("aws_access_key", script.lower())

    def test_jobs_only_touch_prefixes_their_iam_role_allows(self):
        prefix = "s3://cs230-artifacts-example/train/pilot-20261108/"
        research = launch.user_data(config(), "research", code_key="c.tar.gz", run_id="r1", round_name="000-researcher")
        self.assertIn(prefix + "pregame/r1/rounds/000-researcher/request.json", research)
        self.assertIn(prefix + "research/r1/rounds/000-researcher/output", research)
        self.assertNotIn("targets/", research); self.assertNotIn("metrics/", research)
        self.assertIn("--group research", research); self.assertIn("--python 3.13", research)
        self.assertLess(research.index('export PATH="/opt/repo/.venv/bin:$PATH"'), research.index("ninja --version"))
        self.assertLess(research.index("VLLM_USE_FLASHINFER_SAMPLER=0"), research.index("bam_pilot.py infer"))
        train = launch.user_data(config(), "train", code_key="c.tar.gz", run_id="r1", manifest_sha256="b" * 64)
        for part in ("targets/r1/bundle", "targets/r1/admission.json", "checkpoints/r1", "metrics/r1"):
            self.assertIn(prefix + part, train)
        self.assertNotIn("research/", train.replace("--group research", ""))
        self.assertIn("--manifest-sha256 " + "b" * 64, train)

    def test_unsafe_identifiers_and_missing_manifest_are_rejected(self):
        with self.assertRaises(ValueError):
            launch.user_data(config(), "smoke", code_key="c.tar.gz", run_id="x; rm -rf /")
        with self.assertRaises(ValueError):
            launch.user_data(config(), "train", code_key="c.tar.gz", run_id="r1")
        self.assertTrue(launch.readiness(dict(config(), bucket=None)))
        self.assertEqual(launch.readiness(config()), [])


class AdmissionTests(unittest.TestCase):
    def test_receipt_passes_the_train_worker_admission_check(self):
        import bam_train_only as worker
        forecaster = json.loads((ROOT / launch.FORECASTER_CONFIG).read_text())
        binding = {"job_id": "pilot-1", "manifest_sha256": "a" * 64, "config_sha256": value_hash(forecaster),
                   "model": {k: forecaster[k] for k in ("model_id", "model_revision")}, "region": "us-west-2"}
        report = {"schema_version": 1, "checked_at": datetime.now(timezone.utc).isoformat(), "binding": binding,
                  "prerequisites_satisfied": True, "blockers": [], "reservation_created": False, "launch_authorized": False,
                  "financials": {"cost_bounds_complete": True, "bounded_reservation_cents": 500,
                                 "verified_credit_available_cents": 9500, "ledger_available_cents": 18000}}
        with tempfile.TemporaryDirectory() as directory:
            preflight = Path(directory) / "preflight.json"; preflight.write_text(json.dumps(report))
            receipt = launch.admission_receipt(preflight, forecaster, manifest_sha256="a" * 64, job_id="pilot-1",
                                               reservation_id="ledger-7", reserved_cents=600, region="us-west-2")
            admission = Path(directory) / "admission.json"; admission.write_text(json.dumps(receipt))
            self.assertEqual(worker._read_execution_admission(admission, preflight, "a" * 64, forecaster, "pilot-1"), receipt)
            with self.assertRaisesRegex(ValueError, "binding"):
                launch.admission_receipt(preflight, forecaster, manifest_sha256="c" * 64, job_id="pilot-1",
                                         reservation_id="ledger-7", reserved_cents=600, region="us-west-2")
            blocked = dict(report, prerequisites_satisfied=False, blockers=["gpu_quota: below 8 vCPUs"])
            preflight.write_text(json.dumps(blocked))
            with self.assertRaisesRegex(ValueError, "blockers"):
                launch.admission_receipt(preflight, forecaster, manifest_sha256="a" * 64, job_id="pilot-1",
                                         reservation_id="ledger-7", reserved_cents=600, region="us-west-2")
            stale = dict(report, checked_at=(datetime.now(timezone.utc) - timedelta(hours=30)).isoformat())
            preflight.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, "too old"):
                launch.admission_receipt(preflight, forecaster, manifest_sha256="a" * 64, job_id="pilot-1",
                                         reservation_id="ledger-7", reserved_cents=600, region="us-west-2")


class ScoutMonitorTests(unittest.TestCase):
    def test_reports_wait_for_writer_and_reject_incomplete_training(self):
        import types
        from unittest.mock import Mock
        env = dict(DATA_REGION='us-west-2', BUCKET='test', TEACHER='teacher', FIT='reports',
                   UPSTREAM_FIT='fit', EXPECTED_GAMES='2', EXPECTED_OPTIMIZER_STEPS='3',
                   EXPECTED_BASE_MODEL='{"model_id":"pinned"}')
        fake = types.SimpleNamespace(client=Mock(return_value=Mock()))
        namespace = {}
        with patch.dict('os.environ', env, clear=True), patch.dict(sys.modules, {'boto3': fake}):
            exec(compile((ROOT / 'infra/aws/scout-fit-monitor.py').read_text(), 'monitor', 'exec'), namespace)
            records = {'reports/expected.json': b'["a","b"]'}
            namespace['read'] = lambda key: records.get(key)
            event = {'deadline': 9999999999}
            self.assertEqual(namespace['handler'](event, None)['status'], 'waiting_for_fitted_writer')
            training = dict(adapter_files_sha256='a'*64, training_game_ids=['a', 'b'], rows=6,
                            optimizer_steps=2, trainable_parameters=20,
                            history=[{'mean_completion_ce': 1.0}], base_model={'model_id': 'pinned'})
            records.update({'fit/complete.txt': b'complete', 'fit/training.json': json.dumps(training).encode()})
            with self.assertRaisesRegex(ValueError, 'locked training recipe'):
                namespace['handler'](event, None)
            fake.client.return_value.run_instances.assert_not_called()
            training['optimizer_steps'] = 3
            records['fit/training.json'] = json.dumps(training).encode()
            # A completed second attempt proves recipe validation without spawning a third worker.
            records['reports/launch.json'] = json.dumps({'attempt': 2, 'digest': 'a'*64}).encode()
            self.assertEqual(namespace['handler'](event, None)['status'], 'needs_repair')
            fake.client.return_value.run_instances.assert_not_called()
            # A repair must use the explicitly deployed version, retaining the existing attempt limit.
            records['reports/launch.json'] = json.dumps({'attempt': 1, 'digest': 'a'*64}).encode()
            namespace['put'] = Mock()
            fake.client.return_value.run_instances.return_value = {'Instances': [{'InstanceId': 'replacement'}]}
            with patch.dict('os.environ', {'POOLS': '[["subnet", "g6e.2xlarge"]]',
                                          'INPUTS': 'inputs', 'TEMPLATE': 'template', 'TEMPLATE_VERSION': '2'}):
                result = namespace['handler'](event, None)
            self.assertEqual(result, {'status': 'launched', 'instance': 'replacement', 'attempt': 2})
            self.assertEqual(fake.client.return_value.run_instances.call_args.kwargs['LaunchTemplate'],
                             {'LaunchTemplateId': 'template', 'Version': '2'})


if __name__ == "__main__":
    unittest.main()
