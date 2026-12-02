# CS230 NBA forecasting handoff

## Current work as of December 2, 2026

The full scout fit and report-network artifacts are complete. Qwen2.5-14B learned
from exactly 627 teacher targets for 209 TRAIN games, retaining the 48 approved
pilot targets. The fitted adapter generated three direct pregame sections for
every game; the frozen reader encoded all 209 reports and the forecast head
completed 60 training epochs. Reloading its saved preprocessing and weights
reproduced TRAIN Brier **0.123993**, log loss **0.411148** and accuracy **84.69%**
within `1e-6`. These are in-sample diagnostics, with no DEV, TEST or prospective
evaluation. [Methods and limitations](reports/text_experiments.md#scout-and-report-network-fit-2026-12-02)

Artifacts are under `runs/full_forecast/{fit,reports}/`; each workflow receipt
pins its AWS execution and S3 prefixes. The verification and operating record is
[monitor-status.json](runs/full_forecast/fit/monitor-status.json).
Both workflows succeeded, both GPU workers terminated and their root volumes
were deleted. Usage estimates are reconciled; only the training babysitter is
disabled. Pregame-note collection and the GitHub checkpoint remain enabled.
Review the preserved prose defects before planning a held-out comparison:
one matchup section repeats to the token cap (`espn:401469090`), and a spot
review flagged a team-record attribution error (`espn:400489136`). The prior
[blind pilot comparison](runs/scout_learning_pilot/blind/review.html) records
Tommaso's preference for the fine-tuned reports. Follow the existing
[evaluation protocol](docs/bam_training_first.md); do not rerun teachers or
score an unseen split as part of completion verification.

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
