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
The writer worker terminated and its volume was deleted. Its reconciled
estimate is $3.49. The report workflow in us-east-1 owns all 396 ordinary
reports and vectors. The downstream Oregon Step Functions execution
`cs230-mixed-heads/overnight` is deployed and waiting for the vector completion
marker. It owns the two CPU CodeBuild projects and their $1.35 reservation.
The first build compares eight heads on DEV and freezes predictions after
refitting both family winners. Only the second build can read holdout labels.
The matched Polymarket comparisons cover 40 DEV and 22 TEST games. See the
local receipt in `runs/full_forecast/mixed/heads/workflow-receipt.json`.
The December 2 ledger check showed $73.78 estimated completed, $37.68 reserved,
a $5 buffer, and $83.54 available under the $200 cap.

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
The report stage retains its single **$34.50 reservation**. Two workers failed
before inference: attempt 1 lacked `config/gradient_boosting.json`; attempt 2
passed import and adapter checks but the CLI then lacked `config/bam_pilot.json`.
Both workers and their disks are gone, verified at **06:58:55 UTC**.
Their conservative estimates total **$2.96**, retained within the report
reservation until the stage finishes. The writer's $3.49 estimate is reconciled.

The project session deployed the repair to the same stack: `UPDATE_COMPLETE`,
launch-template version **3**, and one additional recovery attempt within the
existing reservation. The six-hour worker limit and approved four pools remain.
The archive preserves the original source files and adds both frozen configs;
its downloaded SHA-256 is `9fab2957356f77aa05b9d019cbda775bbc4146f644b69c39b6ceb94fc3904dd8`.
An independent isolated check reached the inference entry point with the real
CLI arguments and loaded configuration. The worker now validates that config
before downloading the model. At **07:07 UTC**, the same execution was waiting
for GPU capacity on attempt 3; CloudTrail records insufficient capacity in all
four approved zones with template version 3. No third worker has started, and
the last uploaded worker log still belongs to attempt 2. Both head/scoring
CodeBuild projects still have zero builds.
Reports, vectors and final metrics remain pending. See
`mixed/reports/{workflow-receipt,launch-plan,preflight}.json`; do not start a
duplicate execution or reserve another job.

The head-fitting bundle has the exact locked membership, clean-writer digest and
no TEST labels; its only cohort additions are 40 DEV and 22 TEST cutoff prices.
The pinned TabPFN v2.5 local run completed all **119 probabilities** (59 DEV,
60 TEST), with exact membership, finite values, checkpoint/package pins and
chronological fitting pools verified without opening evaluation labels. The
uploader completed the existing head stack update (`UPDATE_COMPLETE`). The live
scorer buildspec includes TabPFN, and its S3 score-bundle SHA-256 matches
`3c8a6df0dbc789a60ab5e49671c3d290291f84ff6d7a75e5ecb6ed79cf47c580`.
The prediction SHA-256 is `ee9bcb9a2ab5f029e112ea3d9cc8019dece4e6ceee3c636f56e74f5c3341310f`.
It will add the matched DEV and all-60 holdout baseline during the sole scoring
pass. No Polymarket collection is running; existing coverage is retained.
Both CPU jobs remain pending. Four variants per family and the sole
`cs230-mixed-heads/overnight` execution are explicitly authorized; the old EC2
preparation is superseded. Keep scheduling until final artifacts, shutdown and
usage estimates are verified.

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
