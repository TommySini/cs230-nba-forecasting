# Forecast baselines

**Statistics** uses 252 pregame inputs, two hidden layers of 64 and 16 units, and an average of five home-win probabilities. Its training target blends the outcome with a 30% pregame market probability on eligible games. The statistics arm scores the same frozen weights used when reports are enabled.

**Gradient boosting** uses the same statistics, training cutoff and evaluation games. It fits realized outcomes with median imputation, 200 depth-two trees, learning rate 0.05 and minimum leaf size 20. TRAIN scores are in-sample. DEV uses a TRAIN fit. TEST uses a fresh TRAIN + DEV fit. The headline forecasts have zero inference-time market weight.

The same-game TEST comparison and season breakdown are in the [project report](../results/train_dev.html). Historical boosting release metrics used different eligibility criteria and splits and are documented in the [release record](gradient_boosting/metrics.json).
