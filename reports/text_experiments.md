# Text experiments and lessons

The mixed-source Qwen report comparison, TabPFN notes comparison and three
historical small pilots found
**no demonstrated improvement from adding pregame text**. These results concern
the tested representations, not whether text can ever add predictive value.
The TabPFN comparison uses the fixed season splits and 182 DEV games. The older
pilots used different splits and only 14–18 TEST games each. The full BAM
forecaster with joint probability and explanation training has not yet run.

## Primary matched-input DEV comparison

All heads fit the same 277 TRAIN games and forecast the same 59 DEV games. Brier scores are averaged across three training seeds. The report-only head reads 256 PCA scores from the original frozen Qwen reader. TRAIN-fitted PCA retained 99.70% of TRAIN variance and 84.49% of DEV squared distance from the TRAIN mean. Each head predicts the home-win probability directly.

| Inputs | Widths | Parameters | Mean TRAIN Brier | Mean DEV Brier | DEV by seed (230 / 231 / 232) |
|---|---|---:|---:|---:|---|
| Statistics only | 252 → 8 → 4 → 1 | 2,065 | 0.2130 | 0.1884 | 0.1862 / 0.1906 / 0.1884 |
| Reports only | 256 → 8 → 4 → 1 | 2,097 | 0.2287 | 0.2404 | 0.2391 / 0.2396 / 0.2425 |
| Statistics + reports | 508 → 4 → 4 → 1 | 2,061 | 0.2108 | 0.2153 | 0.2113 / 0.2027 / 0.2319 |

The combined-minus-statistics paired Brier difference averaged across seeds was +0.0269 (95% game-date bootstrap interval +0.0139 to +0.0398). The earlier boosting-offset networks use a different starting forecast. [Design rationale and paper references](../docs/bam_training_first.md#primary-matched-input-experiment)

### Why report-only forecasts scored poorly on DEV

At every seed, the report-only head assigned the home team over 50% in all 59 games. Its 64.4% accuracy equals the observed home-win rate (38/59). Across games and seeds the average forecast was 53.2% for eventual home wins and 52.8% for away wins. The statistics head separated them at 65.9% and 54.0%. The report head’s DEV ranking AUC ranged from 0.530 to 0.632 across seeds, versus 0.823 to 0.833 for statistics. A constant forecast equal to the TRAIN home-win rate of 58.1% would score 0.2332 DEV Brier, versus 0.2404 for reports. Report-only Brier was 0.2401 on 36 dual-PDF games and 0.2407 on 23 website-note games.

For Detroit at Boston on December 28, 2023, the scouting report explicitly favored 23–6 Boston over 2–28 Detroit. Boston won. The report head gave Boston 54.0% on average across seeds and the statistics head gave it 89.5%. As a descriptive check, we read the first nonblank line of the matchup section on every DEV game, matched the two teams by nickname and extracted parenthesized win–loss records where both appeared and their winning percentages differed. On the 28 qualifying games, ranking by the reported home-minus-away winning percentage gave AUC 0.802 versus 0.545–0.626 for the report-only head on the same games. The rule uses records as written; this subset is selected by formatting, and this diagnostic was devised after viewing DEV. It suggests that the prose contains some directional evidence the end-to-end pipeline uses weakly. It cannot isolate the respective roles of the frozen encoder, PCA, component scaling or neural head.

The scaling diagnostic reproduced every original DEV probability at all three seeds. Mean ranking AUC fell from 0.987 on TRAIN to 0.575 on DEV. Mean within-seed probability standard deviation fell from 2.30 to 1.28 percentage points. Input variation on DEV was 67% of TRAIN variation (sum of component variances). The first and second hidden layers retained 41% and 33%, respectively, comparing traces averaged across seeds. For seeds 230 and 231, the final output bias and all four output weights were positive. The preceding ReLU outputs are nonnegative, giving both fitted networks a mathematical home-win probability floor of 51.4% on any input. Seed 232 had one negative output weight but also favored home in all 59 DEV games. All four final hidden units activated for at least one DEV game at every seed. Rescaling all PCA scores by a single TRAIN scalar to preserve their relative variance changed mean DEV Brier from 0.2404 to 0.2415.

To check whether a home-versus-away fact survives encoding, a ridge regression predicted the signed difference in the teams’ winning percentages as printed in the matchup title. It fit 143 TRAIN titles and evaluated 28 DEV titles with two parseable, unequal records. The ridge penalty equaled mean squared centered TRAIN row norm for each representation. DEV correlations were 0.319 for native vectors, 0.316 for unscaled PCA scores and 0.542 for standardized PCA scores. Mean absolute errors were 0.274, 0.274 and 0.250, versus 0.281 for the TRAIN-mean predictor. These probe results apply to this fact and subset.

Two exploratory report-only checks reused the same DEV games. An L2 logistic head on the same standardized 256 PCA scores (C = 1/256) scored 0.2201 Brier. A logistic model using just the signed difference in the two printed winning percentages (C = 1) scored 0.2076 on all 59. For the 31 games missing parseable unequal records this model predicted the home-win frequency of the corresponding TRAIN subgroup. Both models fit on TRAIN. The title heuristic was motivated by inspecting DEV, making this a diagnostic comparison.

### Output initialization and training-set home advantage

Home teams won 161 of 277 neural-network TRAIN games (58.12%), 7,686 of 13,400 games in the full eligible comparison-booster training pool (57.36%), and 8,261 of 14,405 in the original boosting TRAIN release (57.35%). Historical comparison boosters used strictly earlier seasons. Matching the full eligible pool gives each home win weight 1 and each away win weight 1.03183. Evaluation always uses ordinary unweighted Brier.

Each probability averages ten independently fitted heads (seeds 230–239). We crossed zero versus normal output weights (mean 0, standard deviation 0.05) with equal versus prevalence-matched weights. Output bias started at zero. Each fit used the same hidden-layer initialization as its paired control. The 60, 120 and 240 updates are checkpoints of the same fit. All comparisons reuse 277 TRAIN and 59 DEV games.

| Inputs | Output init | TRAIN loss weights | DEV at 60 | DEV at 120 | DEV at 240 |
| --- | --- | --- | --- | --- | --- |
| Statistics | Zero | Equal | 0.1977 | 0.1761 | 0.1854 |
| Statistics | Zero | Matched | 0.1979 | 0.1757 | 0.1858 |
| Statistics | Random | Equal | 0.1983 | 0.1743 | 0.1832 |
| Statistics | Random | Matched | 0.1986 | 0.1753 | 0.1817 |
| Reports | Zero | Equal | 0.2390 | 0.2194 | 0.2278 |
| Reports | Zero | Matched | 0.2390 | 0.2174 | 0.2220 |
| Reports | Random | Equal | 0.2411 | 0.2234 | 0.2174 |
| Reports | Random | Matched | 0.2413 | 0.2233 | 0.2156 |
| Statistics + reports | Zero | Equal | 0.2069 | 0.1722 | 0.1715 |
| Statistics + reports | Zero | Matched | 0.2070 | 0.1725 | 0.1752 |
| Statistics + reports | Random | Equal | 0.2064 | 0.1668 | 0.1625 |
| Statistics + reports | Random | Matched | 0.2067 | 0.1672 | 0.1641 |

The lowest observed DEV Brier was 0.1625 for statistics + reports, random output initialization, equal example weights and 240 steps. Its TRAIN Brier was 0.0331. Against boosting, the paired DEV Brier difference was −0.0121 (descriptive 95% game-date bootstrap interval −0.0501 to +0.0246, 2,000 resamples). Selection used these same games. Across seeds the mean per-game standard deviation for this setting was 15.8 probability points. Per-seed forecasts are retained in the local initialization-comparison.json run record.

## Scout and report-network fit (2026-12-02)

The separate report-network pipeline completed a TRAIN-only fitting diagnostic on
209 forecast-eligible games with both teams' packets. Qwen2.5-14B was fine-tuned
for one epoch on 627 teacher targets: three roles per game, including the 48
approved targets from the 16-game pilot. The completion-only fit took 314
optimizer steps and recorded mean token cross entropy 1.115443.

The full adapter then generated home, away and matchup sections from the direct
pregame prompts for these same 209 games. A frozen base reader produced 209
finite, normalized 5,120-dimensional report vectors. TRAIN-fitted PCA retained
16 components; these joined the 252 pregame numeric features after imputation
and standardization. A 16-unit neural head learned a correction to the boosting
logit for 60 epochs with Brier loss.

The saved head scored **TRAIN Brier 0.123993**, log loss **0.411148** and accuracy
**84.69%**. Reloading the saved vectors, preprocessing and head on the local CPU
without refitting reproduced every recorded metric within `1e-6`. Exact game
IDs, all 627 role prompts and report formatting, adapter identity, vector shape
and artifact hashes passed validation. Run inputs and results are under local
`runs/full_forecast/{fit,reports}/`; the validation record is
`runs/full_forecast/fit/monitor-status.json`, and each workflow receipt identifies
its S3 source.

These are in-sample diagnostics: the scout and head both learned from these
TRAIN games. No DEV, TEST or prospective games were evaluated, and no matched
stats-only head comparison was made. This run does not establish forecasting
improvement. Provenance checks also do not certify prose quality: 626 sections
stopped naturally, while the matchup section for `espn:401469090` repeated text
until its 4,096-token limit. A spot review also flagged a team-record attribution
error for `espn:400489136`. Both original outputs are preserved for review.

## Mixed-source full-vector comparison (2026-12-03)

The [locked protocol](../docs/bam_training_first.md#forecast-cohort-and-writer-supervision-decision-december-2)
uses 277 TRAIN, 59 DEV and 60 TEST games. The clean writer trained on 507
retained PDF targets and 324 Stanford Sonnet 4.6 website targets. All 831 rows
passed exact TRAIN-ID, role and receipt checks. The December 3 fit completed
416 optimizer updates with mean completion cross-entropy 1.285831. The downloaded
adapter digest, all 384 finite adapter tensors, exact TRAIN membership, pinned
base model and deployed training source passed verification. Its full
5,120-dimensional report vectors join 252 pregame statistics in four heads:
20→8, 12→4, 32→12 and 20→8 with 30% dropout. Four matched stats-only heads
use the same boosting offset and fitting procedure. DEV Brier selects each
family's winner before both are refitted on 336 games and scored once on the
60-game holdout. Cutoff Polymarket comparisons cover 40 DEV and 22 TEST games.
The earlier 209-game writer saw some reassigned held-out games and cannot be
used for this comparison.

The upstream booster was refitted on AWS after excluding all 57 historical
season-TRAIN games assigned to this experiment's DEV/TEST, leaving 13,400 fitting
rows. It retains the published 200-tree, depth-2 settings and uses strictly earlier
seasons for each historical target. All 396 probabilities reproduced from the
12 saved models with exact fit-membership and imputation checks; the worker
terminated and its $0.29 usage estimate was reconciled. The earlier season-DEV model selection and
prior TEST inspection still make the comparison exploratory. All 396 pregame
report inputs passed frozen-source, cutoff and readability checks. Head selection
and refit freeze artifact hashes and require saved-head reload verification.
The writer workflow succeeded at 06:01 UTC on December 3; its worker terminated,
its disk was deleted, and the ledger records a $3.49 usage estimate. The report
workflow accepted the clean adapter. Its first two workers failed before
inference because the package omitted the fixed split config and then the CLI's
pilot config. The repaired archive preserves the original source and adds both
configs; its downloaded checksum and isolated inference entry point check pass.
The third worker obtained capacity in us-east-1c at 07:23 UTC and generated
396 reports, all 1,188 sections ending naturally, and normalized 396×5,120 vectors.
All report bytes match S3, with exact cohort membership and writer digest verified.
Both AWS workflows succeeded. The two CPU builds froze model selection on
59 DEV games, refit each
family winner on all 336 TRAIN+DEV games and scored 60 held-out games once.
The smaller 12→4 architecture won in both families; the stats-only family won
overall on DEV. Reloading both saved heads reproduced every holdout probability
within `1e-6`, without opening TEST labels locally or repeating scoring.

| Model | DEV Brier | Holdout Brier | Holdout accuracy |
|---|---:|---:|---:|
| TabPFN | 0.1714 | 0.1986 | 71.7% |
| Gradient boosting | 0.1746 | 0.1991 | 73.3% |
| Statistics-only network | 0.1685 | 0.2070 | 71.7% |
| Statistics + Qwen reports | 0.1924 | 0.2346 | 65.0% |

The report network assigned an average home-win probability of 69.5% on
holdout games, of which 51.7% were home wins. Its paired Brier difference
was +0.0355 versus boosting (95% date-bootstrap interval −0.0163 to +0.0892)
and +0.0360 versus TabPFN (−0.0163 to +0.0887). Neither comparison showed
a forecasting improvement from the report network. Full per-game forecasts and
the AWS scorecards are under `runs/full_forecast/mixed/heads/`.

On the 22 holdout games with eligible cutoff prices, Brier was 0.2321 for
boosting, 0.2363 for Polymarket, 0.2469 for the stats-only head and 0.3185 for
the report head. This small subset differs from the all-60 comparison above.
The pinned TabPFN v2.5 baseline supplied exactly 59 DEV and 60 TEST probabilities
to the original separate scorer; its checkpoint, package and score-bundle hashes
were verified. No additional Polymarket collection was needed.

GPU termination was confirmed at 13:00 UTC, and no EBS volumes remain in either
execution region. Both CloudFormation stacks are `UPDATE_COMPLETE`; each CPU
project has exactly one successful build. The shared ledger reconciles the
writer to $3.49, all three report attempts to $16.58, and both CPU jobs together
to $0.27, including ancillary allowances. These are estimates, not invoices.
Final artifact and cost verification completed at 18:21 UTC, after which the
experiment's monitor was disabled. Its receipts remain under
`mixed/{monitor-status.json,reports/workflow-receipt.json,heads/workflow-receipt.json}`.

The superseded 25-game DEV pilot completed report generation and encoding with
that earlier writer. All 75 sections stopped naturally; the 25×5120 vectors are
finite and normalized. Exact source-request hashes, report rendering and writer
identity passed verification. The legacy vector archive contains no writer hash;
its provenance is established by the saved traces and checksum-pinned worker
inputs. Its worker terminated, the fleet expired, and usage was reconciled to a
$2.20 estimate including ancillary costs. These are pilot artifacts only, saved
under `runs/full_forecast/dev/`; no outcomes were scored.

An initial assistant spot review of all three targets for `espn:400489436` and
`espn:400579267` found source-grounding errors. The Indiana target converts two
consecutive series wins into two home wins, which its supplied excerpt does not
establish. The Sacramento target attributes an 8-of-12 three-point game to Isaiah
Thomas earlier that season; the saved packet's page 9 places it under Marcus
Thornton's 2012–13 record. The excerpt pairs a page-opening Thomas heading with
Thornton's passage, obscuring that boundary. The Detroit target infers current
unavailability from Joel Anthony's prior DNP/inactive entries, without a game-day
designation. Portland's target also invokes matchup film absent from its inputs.
These findings are not a systematic quality estimate or human approval. Original
requests, responses and targets remain preserved under `runs/full_forecast/mixed/`;
its `monitor-status.json` pins the reviewed receipts. No automatic critic was added.

A follow-up on TRAIN and DEV narrowed both heads to 8→4. DEV Brier reached 0.1681 for statistics only and 0.1877 for the full hybrid. A fixed random projection to 128 report coordinates gave the hybrid 3,089 trainable parameters and DEV Brier 0.1714. The original 3,093-parameter statistics-only head scored 0.1685. These single-seed comparisons reused DEV for model development. Sharing a learned 80→8 layer across 64 report blocks kept all 5,120 inputs and gave DEV Brier 0.1698 at 2,181 parameters and 0.1721 at 2,947 parameters. [TRAIN and DEV comparison](../results/train_dev.html)

The shared-weight heads and the narrow statistics-only control were then refitted on all 336 TRAIN and DEV games using seed 230 and the frozen DEV recipes. A separate AWS scorer evaluated their frozen predictions on the same 60 previously inspected holdout games.

| Forecast | DEV Brier | Holdout Brier | Holdout accuracy |
|---|---:|---:|---:|
| Shared Qwen head · 2,181 parameters | 0.1698 | 0.2307 | 63.3% |
| Shared Qwen head · 2,947 parameters | 0.1721 | 0.2338 | 63.3% |
| Statistics only · 2,065 parameters | 0.1681 | 0.2062 | 73.3% |
| Gradient boosting | 0.1746 | 0.1991 | 73.3% |
| TabPFN | 0.1714 | 0.1986 | 71.7% |

The paired date-bootstrap 95% interval for the DEV-preferred Qwen head minus the statistics-only control was [+0.0067, +0.0435] Brier. These architecture follow-ups are exploratory because earlier experiments had already scored this holdout.


### Dedicated Qwen3 report encoder

The same 336 ordinary scouting reports were encoded with frozen
Qwen3-Embedding-0.6B. All normalized vectors have 1,024 coordinates and match
the exact TRAIN and DEV IDs. Both dense hybrid runs used the same 252 statistics,
boosting offset, scaling recipe, hard outcome targets and 8→4 hidden widths.

| Dense head inputs | Parameters | TRAIN Brier (277) | DEV Brier (59) |
|---|---:|---:|---:|
| Statistics | 2,065 | 0.2044 | 0.1681 |
| Statistics + earlier 5,120-coordinate reader | 43,025 | 0.1078 | 0.1877 |
| Statistics + Qwen3-Embedding-0.6B | 10,257 | 0.1557 | 0.1953 |

The new encoder increased DEV Brier by 0.0076 against the comparable dense
hybrid. Its smaller native dimension reduced first-layer capacity. This
single-seed experiment measures the practical encoder swap. The 0.1698 shared
head uses a different architecture and is a separate experiment.

PCA on centered, unscaled TRAIN embeddings retained 81.33%, 90.38%, 96.86% and
99.90% of TRAIN variance at 32, 64, 128 and 256 components, respectively.
The TRAIN-fitted 256-component subspace captured 88.15% of squared DEV
distance from the TRAIN mean. The reported forecast uses all 1,024 coordinates.
The scoring code reproduced DEV Brier from the saved predictions. Vectors,
per-game probabilities and checkpoint/build provenance are under
`runs/full_forecast/mixed/qwen3_embedding/`. The sole AWS build finished in
145 seconds at an estimated $0.17. Follow-ups are specified in the
[experimental protocol](../docs/bam_training_first.md#primary-matched-input-experiment).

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
