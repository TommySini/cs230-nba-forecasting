# NBA forecasting with pregame scouting reports

Stanford CS230 · Tommaso Sini and Anthony Viverito

Does text from team game notes improve a statistics-based probability of a home win? Our primary comparison is **Statistics**, **Stats + Reports Raw**, and **Gradient boosting** on identical games. The HTML report is self-contained and can be sent as an attachment. [Read the project report](results/train_dev.html)

| Retrospective TEST | Games | Statistics | Stats + Reports Raw | Gradient boosting |
|---|---:|---:|---:|---:|
| All games | 1,819 | 0.20454 | **0.20451** | 0.20632 |
| Games with paired reports | 43 | 0.21576 | **0.21419** | 0.21723 |

Lower Brier is better. On paired games, adding reports changed Brier by −0.00158. The paired game-date bootstrap 95% interval was −0.01253 to +0.00980. Most of the gain came from the second half of 2024–25. The corpus has selective team coverage, and earlier experiments examined these seasons.

## Model and split

A five-seed network learns from 252 pregame statistics. On games with both teams’ notes, a frozen Qwen writer produces home, away and matchup analyses. An adapter uses 128 training-fitted principal components of the 5,120-dimensional report embedding to adjust the final hidden layer. Without notes, both neural forecasts are identical. Neural training uses 30% pregame market target smoothing on eligible games. Raw inference uses the averaged model probabilities directly. Boosting trains on game outcomes. [Methods](reports/text_experiments.md)

| Partition | Eligible seasons | All games | With reports |
|---|---|---:|---:|
| TRAIN | 2012–13 through 2022–23 | 13,208 | 248 |
| DEV | 2023–24 through January 15, 2025 | 1,794 | 105 |
| TEST | January 16, 2025 through 2025–26 | 1,819 | 43 |

The final TEST fit used 15,002 TRAIN + DEV games, including 353 with reports. The historical dataset-release configuration has its own season boundaries. The final forecasting experiment uses the chronological partitions above.

## Files and reproduction

- [Scorecard](results/train_dev.html) and [numerical results](results/report_forecasts.json), including the per-game raw TEST forecasts.
- [Reproduction instructions](HANDOFF.md) for the exact final model inputs and CPU training entry point.
- [Data provenance](reports/data.md), [baseline definitions](reports/baselines.md) and [release download and validation instructions](docs/data_reconstruction.md).
- [Project proposal](docs/proposal.pdf) and [research report index](reports/README.md).
