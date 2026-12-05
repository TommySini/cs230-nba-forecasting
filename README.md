# Forecasting NBA Games with Deep Learning

Anthony Viverito and Tommaso Sini · Stanford CS230

Can pregame scouting reports improve NBA win probabilities beyond what box scores tell us? Across 1,819 held-out games, both neural forecasts outperformed gradient boosting. On the 43 games with pregame notes from both teams, adding reports lowered Brier score from **0.21576 to 0.21419**. Brier measures the squared error of a predicted probability, so lower is better. [Detailed results](results/report.html)

## Methodology

We forecast the probability of a home win one hour before tipoff. A teacher uses postgame evidence to identify relevant details in the pregame notes for 277 training games. We fine-tune Qwen2.5-14B-Instruct on its 831 home-team, away-team and matchup analyses. At prediction time, the writer receives pregame evidence. A frozen Qwen encoder converts each game's report into a 5,120-dimensional vector. PCA fitted on training reports retains 128 components.

A neural network maps 252 pregame statistics through hidden layers of 64 and 16 units. We freeze the network and train an adapter that uses the report to scale and shift the final 16 activations. Games without notes from both teams keep the statistics-only forecast. On eligible training games, the neural target combines 70% actual outcome and 30% pregame market probability. At inference, we directly average five neural predictions. Gradient boosting fits the same games using the observed outcomes. [Model design and references](reports/text_experiments.md)

## Results

| Split | Games | Statistics | Stats + reports | Gradient boosting |
|---|---:|---:|---:|---:|
| TRAIN | 13,208 | 0.21140 | 0.21081 | 0.20646 |
| TRAIN with reports | 248 | 0.21827 | 0.18682 | 0.21238 |
| DEV | 1,794 | 0.21619 | 0.21596 | 0.22120 |
| DEV with reports | 105 | 0.19372 | 0.18993 | 0.19975 |
| TEST | 1,819 | 0.20454 | 0.20451 | 0.20632 |
| TEST with reports | 43 | 0.21576 | 0.21419 | 0.21723 |

Initial fitting ends with 2022–23. DEV covers 2023–24 through January 15, 2025. For TEST, we refit on 15,002 TRAIN + DEV games and evaluate from January 16, 2025 through the end of 2025–26. Qwen stays frozen.

On the 43 TEST games with reports, adding reports lowered Brier by 0.00158. The paired game-date bootstrap 95% interval for reports minus statistics was −0.01253 to +0.00980. Most of the observed gain came from the second half of 2024–25. Team coverage is selective, and earlier experiments examined these seasons, making this a retrospective evaluation.

Polymarket had the lowest Brier score on the 1,814 TEST games with a price at the forecast cutoff (0.1951 versus 0.2045 for the report model on those same games). On the 43 games with reports, Polymarket scored 0.2346 versus 0.2142 for the report model.

[Reproduce the results](docs/reproduction.md) · [Numerical findings](results/report_forecasts.json) · [Data and provenance](reports/data.md)
