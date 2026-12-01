# CS230 NBA forecasting handoff

## Current work as of December 1, 2026

Review the Detroit–Milwaukee prose trial (TRAIN game `espn:401468268`). Compare
the home, away and matchup scouts’ original sections with their proposed rewrites
and the passages each scout saw. Only a naturally completed draft can become a
training target. [Local Detroit–Milwaukee review](runs/aws_teacher_pilot/Detroit-Milwaukee-scouting-review.html)

The earlier six-game inspection pilot produced all 18 scouting sections. Of the
18 Sonnet responses, the output limit cut off all six postmortems, all six target
drafts and five concept-label drafts. The Philadelphia–Cleveland concept-label
draft finished. Estimated teacher cost was $4.61. The raw prompts, responses and
source PDFs are in the [local review](runs/aws_teacher_pilot/review.html).
See the [pilot runbook](docs/bam/aws_pilot_runbook.md) to retrieve local artifacts.

The scout-learning trial fine-tuned Qwen2.5-14B on 48 teacher rewrites from 16
TRAIN games. It completed 24 optimizer steps using completion-only training.
Tommaso reviewed original and fine-tuned sections on four other TRAIN games and
preferred the fine-tuned reports. The [local comparison](runs/scout_learning_pilot/blind/review.html)
labels each version. Next, compare forecasts with and without the scout reports
on the same games. [Training and evaluation protocol](docs/bam_training_first.md)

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
