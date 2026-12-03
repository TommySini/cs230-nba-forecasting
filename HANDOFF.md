# CS230 NBA forecasting handoff

## Current work as of December 3, 2026

The active experiment uses the locked **277 TRAIN / 59 DEV / 60 TEST** cohort in
`runs/full_forecast/report_cohort.json`. The Stanford subscription teacher finished
at 04:32 UTC. All 108 website games are complete, with 432 Sonnet 4.6
response/request receipts, natural stops and null fallback credits. The gold file
has exactly **831 rows and three distinct roles per exact TRAIN ID**: 507 unchanged
PDF targets and 324 website targets matching their receipts. Its SHA-256 is
`bd6c60331a9367df18896de2f464aa192d552846b36bc06926ed9f5b40810e2f`.
The local audit passed again at 05:32 UTC; the teacher lock is free and the original
queue exited after launching the existing fit. Initial spot-review limitations
remain in `mixed/monitor-status.json`; no critic or human approval is claimed.

The clean writer completed at **05:54 UTC**. Its downloaded adapter and final
checkpoint metadata passed verification at 05:55 UTC: **416 optimizer updates**,
831 examples from the exact 277 TRAIN games, mean completion cross-entropy
**1.285831**, matching frozen rows/config, pinned Qwen revision and deployed source.
All 384 adapter tensors are finite (12,582,912 trainable parameters). The adapter
SHA-256 is `363285a70d20259c98f6708ed31569d436ffcd012848e037666293a4fcaf6c92`.
Artifacts and verification are under `runs/full_forecast/mixed/fit/`.
Do not run `launch_fit.py` again. The original `g6e.2xlarge` worker
`i-0136e76c1dce7dd21` in `us-east-1c` is still `shutting-down`; its encrypted
`vol-086ccfa3c88aef144` has delete-on-termination enabled. Verify both are gone
before reconciling the existing $34.50 reservation. The console confirms all
filesystems unmounted and Power down. A termination request with `Force=True`
and `SkipOsShutdown=True` was accepted at 05:57:58 UTC; the 05:59:33 UTC poll
still shows `shutting-down`, so keep the reservation and monitor the same instance.

The existing report execution accepted the completed writer and reports
`waiting_for_gpu`. CloudTrail records `Client.VcpuLimitExceeded` for all four
approved pools at 05:55 UTC while the original writer is shutting down; the live
regional GPU quota is eight vCPUs. Keep the original workflow and reservation;
do not create another execution. Final reports, vectors and forecasting scores
remain pending. Both deployed templates and scoped runtime role policies passed
inspection. The complete us-east-1 inventory contains only the departing writer
and its disk. The old DEV fleet remains deleted with zero active workers and
its $2.20 estimate reconciled.

The ledger remains $70.29 completed estimates, $70.83 reserved, a $5 buffer and
$53.88 available. No new reservation was added. The 05:37 UTC AWS check reports
$117.86 in account-plan credits, eight GPU vCPUs and 16 standard vCPUs; the planned
`c7i.xlarge` head worker costs $0.1785/hour. These are estimates and launch evidence,
not provider invoices. Refresh inventory and permissions before the head launch.

The CPU head input bundle and bounded CloudFormation template are prepared under
`mixed/heads/`; no head worker or reservation exists yet. Exact 277 TRAIN and
59 DEV labels were selected at the Parquet reader, excluding every report TEST
ID. Archive hashes, source parity, membership, shell syntax and CloudFormation
validation passed. The template requires verified clean-writer and 396×5120
vector hashes at launch, uses a scoped S3 role, and runs DEV prediction, lowest-Brier
selection and the 336-game refit. It saves final predictions and reload evidence
without TEST labels. Inspect and save these before the separate holdout-scoring
stage. Refresh permissions/inventory and reserve the planned $1.15 once at launch;
set the fleet expiry at most one hour ahead. `mixed/heads/preparation.json` pins
the payload, regional price/quota evidence and remaining launch requirements.

The split-safe booster completed on AWS as `cs230-mixed-report-priors`.
Its 13,400 permissible fitting rows exclude all 57 season-TRAIN games assigned
to report DEV/TEST. All 396 probabilities reproduced from 12 saved chronological
models, including exact fitting membership and TRAIN-only imputation checks.
The worker terminated, the stack is `DELETE_COMPLETE`, and its instance and
EBS volume are gone. The fleet also reached
`deleted`, verified at 00:19 UTC. The ledger reconciles
the job to a conservative $0.29 estimate, including ancillary allowance. Inputs,
models, predictions, receipt and template are under
`runs/full_forecast/mixed/boosting/`. Revalidate with `validate_gradient_boosting.py
--report-priors runs/full_forecast/mixed/boosting`; no held-out outcomes are opened.

All 396 pregame report packets passed frozen-source, cutoff and readability
checks using existing extraction/OCR. `mixed/reports/request.json` and the three
head input files now contain verified split-safe priors, with no outcome labels.
`mixed/reports/preparation.json` pins their provenance. The prepared code archive
matches the worktree and all bundle hashes match the launch plan. The report worker
writes one full-vector archive without outcome labels. The head stages freeze DEV
selection and require final saved-head reload before single holdout scoring.
The [locked protocol](docs/bam_training_first.md#forecast-cohort-and-writer-supervision-decision-december-2)
contains the stage contract. The AWS execution
`cs230-mixed-report-vectors/mixed-writer-to-report-vectors` owns report generation.
Its deployed monitor checks exact 277 TRAIN IDs,
831 rows, 416 optimizer steps, finite loss and the pinned base model. The worker
verifies the downloaded adapter digest before inference. Its scoped role reads
only prepared pregame inputs, the clean adapter and its own report outputs.
The $34.50 ledger reservation bounds two six-hour attempts. See
`mixed/reports/{workflow-receipt,launch-plan,preflight}.json`; do not start a
duplicate execution. The writer has passed this gate; its first launch is pending.

The superseded DEV pilot is verified and reconciled at $2.20: 25 reports, 75
natural-stop sections, normalized 25×5120 vectors, terminated worker and deleted
fleet. No disk remains attached to that pilot worker. Its artifacts remain in
`runs/full_forecast/dev/`. Keep this experiment's automation active until final
verification. No second teacher or duplicate paid jobs.

The earlier 209-game scout and report-network diagnostic is complete, with
saved-head reload reproducing TRAIN Brier **0.123993**, log loss **0.411148** and
accuracy **84.69%**. These are in-sample results. Both workflows succeeded, workers
terminated, root volumes were deleted and usage estimates were reconciled.
Artifacts and verification remain under `runs/full_forecast/{fit,reports}/`.
The [text report](reports/text_experiments.md#scout-and-report-network-fit-2026-12-02)
records its methods and preserved prose defects. The prior
[blind pilot](runs/scout_learning_pilot/blind/review.html) records Tommaso's
preference for the tuned reports. Pregame-note collection and the GitHub checkpoint
remain enabled.

The full-PDF corpus has 257 historical pairs (224 TRAIN, 25 DEV, 8 TEST).
As of the December 1 morning collection, 16 further completed 2026–27 games
have both packets and a final, giving 273 unique completed games. Eight more
December 1–2 games have both packets and await final scores. Recent counts
track source coverage. Verify the cutoff-safe numeric features before scoring.

## Completed comparisons

- **Statistics and market.** Boosting scores 0.2058 Brier on 1,137 TEST games.
  On the 1,132 games with an eligible one-hour price, the market scores 0.1941
  and boosting scores 0.2059. TabPFN’s full DEV Brier is 0.20783 versus
  boosting’s 0.21033. Synthetic augmentation and fine-tuning did not improve
  on TabPFN. [Statistical baselines](reports/baselines.md)
- **Game notes.** On 182 note-covered DEV games, TabPFN scores 0.195814 with
  stats alone, 0.195356 with coverage flags and 0.196601 with lexical features.
  The paired interval for adding text spans zero. The original small text pilots
  also found no demonstrated gain. [Text experiments](reports/text_experiments.md)
- **Evaluation boundary.** TRAIN covers 2012–13 through 2023–24, DEV is 2024–25,
  and TEST is 2025–26. Earlier pilots inspected TEST. Prospective 2026–27 notes
  and outcomes are collected separately from the fixed splits. [Data coverage](reports/data.md)

## Workspace and reproducibility

Use the worktree’s `.venv`. The [README](README.md#verify-the-existing-datasets-and-results)
lists dependency groups and verification commands. The repository root contains
the code and configurations. Local worktrees link `data/` to
`/Users/tommasosini/Desktop/Repos/cs230-nba-forecasting/data`.

Fresh clones use the checksum-pinned `nba-data-4e5ba4eb0554` release. The optional
raw archives enable source-level validation. Keep the release-pinned records at
their installed paths. Keep legacy raw and processed files in the canonical checkout
until other worktree consumers have switched. [Dataset layout and migration](docs/data_reconstruction.md)

The adaptation checkpoints and derived note features live under local
`data/processed/tabpfn/`. The release contains the original baseline. Saved-run
validators use Git history to verify the code used by the later experiments.

Use the existing AWS budget ledger and $200 cumulative cap for BAM. Review
the scoped execution role, credits and region evidence before launching work.
Local TabPFN compute is authorized. [Project rules](AGENTS.md) · [AWS setup](docs/aws_toolkit_setup.md)

Retired experiments are available at Git tag `pre-cleanup`. The earlier report
collection is at revision `67596558a188014803724bd60a158ce6f205ec3e`.
