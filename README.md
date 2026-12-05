# Forecasting NBA games with pregame scouting reports

Tommaso Sini and Anthony Viverito · Stanford CS230

Do language-model scouting reports add predictive information to team statistics? We compare a statistics network with the same network conditioned on reports, and with gradient boosting fitted on the same games. Our primary measure is Brier score, the mean squared error of the predicted home-win probability. Lower is better. [Full report](results/report.html)

## Methodology

A fine-tuned Qwen writer generates three scouting sections from pregame team notes: home team, away team, and matchup. Hindsight-guided teacher targets are used in writer training. At prediction time the writer receives pregame evidence. We encode the three sections into one 5,120-dimensional vector and fit PCA on training reports to retain 128 components.

The statistics network learns from 252 pregame variables with hidden layers of 64 and 16 units. We freeze that network, then fit a small adapter that uses the report components to scale and shift the 16 hidden activations. A game without paired notes receives the statistics-only forecast. Both neural models average five seeds and use 30% pregame market target smoothing on eligible training games. **Raw** means the model outputs its own probability directly, with zero market blend or temperature adjustment at prediction time. Gradient boosting trains on the game outcomes. [Model design and references](reports/text_experiments.md)

## Results

| Split | Games | Statistics | Stats + Reports Raw | Gradient boosting |
|---|---:|---:|---:|---:|
| TRAIN | 13,208 | 0.21140 | 0.21081 | 0.20646 |
| TRAIN with reports | 248 | 0.21827 | 0.18682 | 0.21238 |
| DEV | 1,794 | 0.21619 | 0.21596 | 0.22120 |
| DEV with reports | 105 | 0.19372 | 0.18993 | 0.19975 |
| TEST | 1,819 | 0.20454 | 0.20451 | 0.20632 |
| TEST with reports | 43 | 0.21576 | 0.21419 | 0.21723 |

Initial fitting ends with 2022–23. DEV covers 2023–24 through January 15, 2025. For TEST, we refit on 15,002 TRAIN + DEV games and evaluate from January 16, 2025 through the end of 2025–26. Qwen stays frozen.

On the 43 paired TEST games, adding reports lowered Brier by 0.00158. The paired game-date bootstrap 95% interval for reports minus statistics was −0.01253 to +0.00980. Most of the observed gain came from the second half of 2024–25. Team coverage is selective, and earlier experiments examined these seasons, making this a retrospective evaluation.

[Reproduce the results](docs/reproduction.md) · [Numerical findings](results/report_forecasts.json) · [Data and provenance](reports/data.md)
