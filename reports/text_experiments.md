# Text experiments and lessons

## Current forecasting comparison

The selected corpus contains 396 games with paired pregame notes. The Qwen writer learned from 831 teacher sections for 277 TRAIN games. We selected neural checkpoints on 59 DEV games and scored 60 retrospective holdout games. The final refit adds DEV to the forecasting head and its preprocessing, bringing that fit to 336 games.

| Forecast and training data | DEV Brier | Holdout Brier, TRAIN fit | Holdout Brier, TRAIN + DEV refit |
|---|---:|---:|---:|
| Boosting on report-cohort games only | 0.2318 | 0.2390 | 0.2117 |
| Statistics head, 30% smoothing | 0.1862 | 0.1855 | 0.1852 |
| Statistics + reports head, 30% smoothing | 0.1729 | 0.1899 | 0.1812 |
| Historical gradient boosting | 0.1953 | 0.1787 | Same frozen forecast |
| Historical TabPFN v2.5 | 0.1964 | 0.1740 | Same frozen forecast |

**Efficiency with paired game notes.** At 336 games the combined model improved on same-cohort boosting by 0.0305 Brier. Its gap to historical boosting was 0.0025 and to TabPFN was 0.0072. Those historical baselines had 11,191–13,400 earlier games available per holdout forecast. The comparison measures how far a limited paired-notes corpus goes given pretrained models and historical supervision. Boosting supplies 30% of each neural training target. The remaining 70% comes from the realized outcome. The small boosting control reuses the historical hyperparameter choice. We have no matched 336-game TabPFN result.

**Evidence for reports.** At the 277-game fit, the smoothed statistics head led the combined head on holdout. After refitting, reports improved Brier by 0.0040 relative to statistics alone. The paired 95% interval for combined minus statistics was −0.0253 to +0.0167. The cohort was selected for note availability, four pairs of games were exchanged between DEV and TEST after outcome inspection, and the holdout was examined repeatedly. These limits matter when extrapolating to future NBA games.

**Dropout sensitivity at 30% smoothing.** For the combined head, 20% dropout selected 480 updates and scored 0.1718 on DEV versus 0.1729 at 200 updates without dropout. On pooled predictions from 15 date-grouped TRAIN folds the corresponding scores were 0.2520 and 0.2396, with 20% dropout improving four folds. Historical boosting scored 0.2287 on those games. Each fold refitted PCA, scaling and heads at the DEV-selected update. The writer was fixed after training on all 277 games. Retain the original combined model as the primary comparison.

**Baseline overlap.** The historical fitting pool excludes all 119 report DEV and TEST games. Three holdout games fell in the historical season used to select boosting hyperparameters. Across the other 57, the 30% combined refit scored 0.1865 and historical boosting scored 0.1818.

**Method attribution.** Jajal et al. use hindsight-guided teacher reasoning and blend market probabilities into outcome targets, starting with a 30% market weight at deal announcement and reducing it toward resolution. We adapted those ideas to home, away and matchup writers and used a fixed pregame boosting weight. Our PCA dimension, head widths, ensemble, stopping rule and 70/30 basketball target are project choices. The 21-weight DEV sweep is a sensitivity analysis. The primary comparison retains the initial 30% setting. [BAM paper, §§4.2.1–4.2.2](https://arxiv.org/html/2607.09921v1#S4.SS2.SSS2)

The [HTML scorecard](../results/train_dev.html) contains the learning curves and ablations. The [machine-readable results](../results/report_forecasts.json) include split assignments, holdout outcomes, forecasts and experiment records. The [training protocol](../docs/bam_training_first.md#primary-matched-input-experiment) describes preprocessing and selection.

## TabPFN plus game notes (2026-11-10)

This local experiment asks whether lexical features from admitted pregame notes
improve the frozen stats-only TabPFN-2.5 forecast. All arms use the same 13,457
TRAIN context games (2012–13 through 2023–24), four estimators, seed 230 and the
original checkpoint. The comparison covers the same 182 note-covered DEV games
(2024–25), across 104 ET calendar dates. TEST is excluded from inference and
scoring; the saved stats-only probabilities are reused on this exact subset.

| TabPFN input | Features | Brier | Log loss | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Statistics only | 252 | 0.195814 | 0.574322 | 68.68% |
| Statistics + home/away note-presence flags | 254 | 0.195356 | 0.574029 | 68.68% |
| Statistics + note text + presence flags | 318 | 0.196601 | 0.576533 | 68.68% |

Text minus stats-only Brier is **+0.000787**, paired ET-day bootstrap 95%
interval **[-0.000652, +0.002334]**. Text minus the presence-only control is
**+0.001245**, interval **[-0.000458, +0.003203]**. Neither comparison establishes
a gain or a loss. All arms correctly classify 125 of 182 games. The stats-only
Brier differs from the full 1,123-game DEV result because this is a selected
182-game cohort, not a new baseline fit.

The representation is fixed before scoring: English-stop-word-filtered unigram
and bigram TF-IDF, at most 20,000 terms, `min_df=3`, `max_df=0.98`, sublinear term
frequency, then 32 SVD components. Vocabulary, IDF and SVD are fitted only on
nonempty TRAIN-side texts. The same transform produces separate 32-dimensional
home and away vectors, plus two availability indicators. All admitted extracted
pages are considered, with each document assigned by its publishing team;
source timestamps are checked against tipoff minus 60 minutes. There is no
LLM summary, teacher output, postgame input or text-model weight update.

There are 1,472 TRAIN games with both notes and statistical features, including
16 first-season games without prior-season boosting forecasts; TabPFN can use
their ordinary TRAIN labels. Every other TRAIN row remains in context with zero
text vectors and absent-note flags. DEV includes 78 home-note-only games, 88
away-note-only and 16 with both. The corpus is selected and uneven: Cleveland
and Portland supply 68 and 52 of the 198 DEV documents. It is not league-wide
coverage. Compressed lexical features can emphasize publisher templates and
historical tables rather than current basketball meaning. One representation
and seed do not evaluate semantic embeddings or the planned BAM concepts.

The two new arms took 80.8 and 98.9 seconds on Apple MPS, excluding text
preprocessing. The comparison uses 2,000 paired ET-day bootstrap replicates,
conditional on these fitted models; it does not include seed uncertainty or
dependence across dates. DEV is exploratory and has already been used for
model development. No representation was tuned to these DEV results.

Configuration: `config/tabpfn_notes.json`. The existing `run_tabpfn.py` handles
`notes-prepare` and `notes-dev`; it preserves completed runs. Frozen-source hashes,
cohort IDs, provenance and predictions are in [`tabpfn/notes/`](tabpfn/notes/).
The fitted text transform and numeric text features are in local
`data/processed/tabpfn/notes/`, outside the published frozen dataset release.
Validate the saved experiment with:

```bash
.venv/bin/python scripts/validate_tabpfn.py --notes
```

All 490 repository tests pass (one optional skip). Existing baseline artifacts
and shared input tables remain unchanged.

## Historical pilots: what was compared

| Pilot | TRAIN / DEV / TEST games | Control | Text treatment |
| --- | --- | --- | --- |
| Injury excerpts | 108 / 14 / 18 | Qwen2.5-0.5B + LoRA receiving prior-game statistics | Same initialization, training budget and model, with verified injury text added |
| First-page notes | 80 / 13 / 14 | Earlier statistical booster | Qwen2.5-0.5B + LoRA learns a correction from the booster probability and a 2,700-token front-page selection |
| Full-packet research | 80 / 13 / 14 | Same earlier booster on the same games | Frozen Qwen2.5-14B encodes selected source quotations and code-derived table facts; a small linear head learns the correction |

The injury pilot trained through November 5, 2025, used November 7–January 16
for DEV, and tested January 17–April 10, 2026. The notes pilots trained on games
from November 4, 2024 through December 1, 2025, used December 4–January 31 for
DEV, and tested February 1–April 10, 2026. These are the actual old experimental
partitions, not the project's current fixed whole-season split. They must not
be reused as the current TRAIN/DEV/TEST definition.

## Results on each pilot's identical test games

| Pilot | Games | Control Brier | With-text Brier | Text minus control | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| Injury excerpts | 18 | 0.2370 | 0.2390 | +0.0020 | [-0.0353, +0.0376] |
| First-page notes | 14 | 0.1863 | 0.2632 | +0.0769 | [-0.0362, +0.1866] |
| Full-packet research | 14 | 0.1863 | 0.1932 | +0.0069 | [-0.0118, +0.0292] |

Lower Brier is better; a negative difference would favor text. All three point
estimates are worse with text, but all intervals include zero. The intervals
resample game dates and condition on the fitted models; they exclude training
and selection uncertainty. Exact results and selection/prediction hashes are in
the [injury](../results/injury_text_ablation.json),
[first-page](../results/boosting_first_page_notes.json) and
[full-packet](../results/researched_forecaster_14b.json) metrics files.

The injury experiment is the most direct text ablation: the two arms share
initial trainable weights, game ordering and optimization settings. A common
epoch was selected using mean DEV Brier across both arms. Epoch 1 won. Its text
arm had higher accuracy, 66.7% versus 55.6%, despite slightly worse Brier; on
18 games, that does not establish better probability forecasts. The separate
boosting reference used much more training data and is not the matched ablation
control.

The first-page pilot selected epoch 2 using DEV Brier. The zero-correction
starting point was eligible, and there was no DEV refit. Its restricted context
means that failure cannot be attributed to the complete packet. The full-packet
pilot instead kept the 14B weights frozen and fitted a 5,121-parameter correction
head; DEV selected regularization `l2_0.001`. Neither trained the current BAM
joint probability/explanation objective.

The two notes pilots include extra numerical facts and potential recalibration
as well as prose. Their comparisons therefore measure the whole text-conditioned
system, not the isolated value of narrative language. Eleven of the 14 full-packet
test sources came from Cleveland, further limiting generalization.

## Source interpretation was a substantive failure mode

The research-quality trials revealed errors that an apparently grounded summary
could hide: old game-log rows described as the latest game, past DNP entries
treated as current absences, conditional scoring splits presented as current
facts, and field goals made read as points. A larger 32B trial still made table
errors. More model capacity alone did not resolve the issue.

On twelve targeted semantic challenges for a TRAIN packet, the selected 14B
checker passed ten. It accepted a three-point streak assigned to the wrong player
and a claim that confused five made field goals with five points. Thus a second
pass by the same model could not certify its generated summaries. These were
targeted challenges on a small reference case, not an estimate of corpus-wide
error rates.

The revised historical pilot fed the forecaster exact cited source passages with
nearby context and code-derived table facts instead of generated paraphrases.
Known table formats were decoded with date, column and scoring/rebound checks;
unrecognized formats remained unresolved. Citation copying establishes what the
source said, but not that a model understood it or selected all relevant evidence.
Likewise, arithmetic checks cannot establish player identity or temporal scope.

The full historical research run processed 107 packets and all 3,783 physical
pages. That establishes source-processing coverage, not that every fact reached
the forecast input or that the checker was correct. The resulting full-packet
forecast still showed no measured gain. The detailed audit is preserved at Git
revision `67596558a188014803724bd60a158ce6f205ec3e`, path
`reports/past/research_quality_audit/findings.md`. Current safeguards and their
remaining semantic limits belong in [the gold design](../docs/bam/gold_design.md),
not in a second implementation log here.

## The memorization probe does not clear contamination

A separate Qwen2.5-14B diagnostic stopped after the earliest 400 games of 2023–24
and 92 games of 2024–25. It asked for winners and final scores. Its limited recall
under those prompts cannot prove the absence of game-level information in the
weights, especially with different cues or prompts. Its hindsight-strength
comparator was diagnostic only and must not enter forecasting features.
The exact prompts and preliminary outputs remain at the same Git revision,
path `reports/memorization_probe/qwen2.5-14b.json`.

Model identity, documented temporal eligibility and prior test exposure must
therefore remain explicit. A small recall probe does not make an inspected
historical season untouched.

## What the next experiment must establish

The report-network pipeline now passes an in-sample fitting and reload check.
The unanswered question is whether its reports improve forecasts beyond matched
statistical controls on games outside scout and head training. The separate
joint probability/explanation objective remains untested. Follow the
[TRAIN-first plan](../docs/bam_training_first.md), review the preserved prose
defects, and apply the authorized mixed-source protocol above. DEV selection
must finish before the final refit and single holdout evaluation.

TRAIN-only postgame information may guide target explanations, while the actual
forecast input remains the ordinary pregame brief. Reviewed gold is supervision,
not an extra source at prediction time. Learning checks must keep the uncorrected
booster as a control; later evaluation must compare models on identical games.

Historical pilot code was retired. The retained metrics preserve exact results,
but their former local data locations are absent in this checkout; full replay
requires recovering the original artifacts and code. Read a historical record
without recreating old folders using, for example:

```bash
git show 67596558a188014803724bd60a158ce6f205ec3e:reports/past/injury_text_ablation/findings.md
```

The historical reports record each method's protocol; the `pre-cleanup` tag
retains retired experiment code. Today's scripts are not interchangeable with
those implementations.
