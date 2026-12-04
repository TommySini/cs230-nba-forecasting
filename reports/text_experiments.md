# Report-conditioned forecasting

The frozen Qwen writer generates home, away and matchup sections from pregame team notes. It learned from 831 teacher targets for 277 games. Postmortem evidence was available to the teacher during target construction. Pregame inference uses pregame evidence only. The forecasting network receives a 5,120-number game embedding. No direct Qwen outcome forecast is used.

After two statistics-pretraining epochs, we freeze the statistics network and output layer. An eight-unit adapter uses 128 standardized, training-fitted principal components to scale and shift the 16 hidden statistics activations. Its initial adjustment is zero. We train it for 33 updates at learning rate 0.001 and give mixed-format pairs a 1.25× loss weight. For the final refit, preprocessing and both forecasting stages use TRAIN + DEV. The writer stays frozen.

The architecture search compared 32 → 8 and 64 → 16 statistics widths with 32 and 128 report components on 86 paired 2023–24 games. Selection originally used calibrated, market-blended DEV probabilities. The winning architecture also ranked first on the 49 games unseen by the writer. On the expanded 105-game paired DEV set, 68 were unseen by the writer. Zero paired TEST games appeared in writer training.

The paper emphasizes raw probabilities, 30% training-target smoothing and the reports-on versus reports-off comparison. On paired TEST games the observed change was −0.00158 Brier, with an interval spanning zero. Phase calibration slightly improved paired TEST performance and worsened overall TEST performance. Earlier reviews of these seasons make this a retrospective analysis. [Full results and sensitivity checks](../results/train_dev.html)

## Design references

The teacher’s postmortem-guided supervision and the use of market information in training adapt ideas from merger-arbitrage forecasting. Our NBA experiment uses a single pregame horizon and a fixed target weight. [Jajal et al.](https://proceedings.mlr.press/v306/jajal26a.html)

Decoder-based embeddings motivate testing a frozen reader. Whether this specific Qwen representation carries predictive information is an empirical question answered by the matched reports-on and reports-off comparison. [LLM2Vec](https://arxiv.org/abs/2404.05961)

PCA compresses correlated embedding coordinates using the fitting sample. Brier measures squared probability error on the realized outcome. [Jolliffe and Cadima](https://doi.org/10.1098/rsta.2015.0202) · [Brier](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml)
