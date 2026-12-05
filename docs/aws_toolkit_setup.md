# GPU workers

The optional writer build has two GPU jobs. The fitted adapter and the teacher target corpus are inputs to the report pipeline described in the [writer guide](writer.md).

| File under `infra/aws/` | Responsibility |
| --- | --- |
| `scout-fit-worker.sh` | Verify the source archive, corpus and recipe, resume LoRA training from a durable checkpoint, and upload the adapter and its fit receipt. |
| `scout-report-worker.sh` | Check the adapter digest, resume per-game Qwen generation, encode the completed reports and upload the vectors. |
| `scout-fit-monitor.py` | Check upstream completion, match training games and roles, poll GPU capacity, and enforce the job deadline. |
| `worker-roles.json`, `worker-roles.guard`, `artifact-storage.yaml` | Original scoped TRAIN worker role and storage templates and their IAM policy checks. |

The private `runs/writer/fit` and `runs/writer/reports` directories retain the rendered workflows, launch records, worker logs and completion markers from the published run. Those rendered workflows bind the original account, buckets, immutable code bundles and regional resources. For a new deployment, package the current scripts and configuration, supply current object URIs and hashes to the worker and bind scoped worker roles. The original launch records provide the exact settings used. The dated resource identifiers are provenance.

The local `cs230` sign-in is authorized for Codex only. Use execution roles on workers. Before a new paid launch, check the selected region’s capacity quota, provider prices and available credits, then reserve the bounded cost against the project’s ledger. The historical experiment cap was $200. The read-only `scripts/compute_preflight.py` accepts an evidence file, a launch plan and `--budget-config config/writer_budget.json`. Both workers save progress to S3 and shut down at the job deadline. For the CPU forecasting replay, see the [reproduction guide](reproduction.md).
