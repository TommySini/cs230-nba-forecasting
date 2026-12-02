# CS230 NBA forecasting handoff

## Current work as of December 2, 2026

The active experiment uses the locked **277 TRAIN / 59 DEV / 60 TEST** cohort in
`runs/full_forecast/report_cohort.json`. The Stanford subscription teacher resumed
under `runs/full_forecast/mixed/` at 23:18 UTC after the five-hour limit reset.
The 23:39 UTC check verified 62 of 108 website TRAIN games with three completed
sections each, 252 saved `claude-sonnet-4-6` responses, and the unchanged 507
sections from 169 PDF TRAIN games. Writer PID 94971 holds `.writer.lock`; do not
start another writer. Completion requires 831 rows with three distinct roles
for every exact TRAIN ID; the gold file is still absent. The original
`/tmp/mixed-queue.sh` is waiting for complete gold before invoking the idempotent
`launch_fit.py`. Both local `cs230` and connected AWS MCP authentication now work.
See `runs/full_forecast/mixed/monitor-status.json` for timestamped local checks
and the initial two-game spot review. Citation, player-attribution and availability
errors remain in the preserved targets; the spot review is not human approval.

Follow the [locked protocol](docs/bam_training_first.md#forecast-cohort-and-writer-supervision-decision-december-2):
verify the clean writer, exclude reassigned DEV/TEST games from supervised
boosting, generate ordinary reports and full vectors, select the head on DEV,
then refit on 336 and evaluate the 60-game holdout once. The old
`cs230-dev-report-vectors` pilot is verified and reconciled: 25 reports, 75
naturally completed sections and finite normalized 25×5120 vectors. Its sole
worker terminated at 20:11:32 UTC, the fleet is deleted and no EBS volumes remain
in `us-east-1`. The $2.20 estimate includes a $1 ancillary allowance; the ledger
has $123.17 available under the $200 cap, not an invoice balance. Pilot artifacts
and checks are under `runs/full_forecast/dev/`; do not reuse its old-writer vectors
for the mixed cohort. Keep this experiment's automation active until
final verification. Do not start another local writer or duplicate paid jobs.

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
