# BAM training-first pilot

Use six TRAIN games with full notes from both teams for the AWS inspection pilot. Review the original scouting sections, a shared postmortem, the three proposed rewrites, runtime and cost before the 16–32-game learning diagnostic.
Use the fixed splits and frozen inputs. Defer DEV and exclude TEST from this phase.

## Earlier PDF-only teacher run

The earlier PDF-only supervision pool contained 209 forecast-eligible TRAIN games. Keep
the 48 approved targets from the 16-game pilot. For each remaining game, use
`bam_pilot.py direct-teacher` to produce one normalized postmortem and three
pregame report targets directly. Pregame page excerpts come from the relevant
team packet for each team role and from both packets for the matchup role.
The teacher can read the postmortem. Each student example contains the
pregame messages and the target prose. Fit Qwen from the base checkpoint on
the combined 627 examples. Use `teacher_first: true` in the scouting request
configuration to reproduce the direct-target prompt at inference.

The full run hands off to Qwen through the AWS Step Functions execution
`cs230-full-scout-fit/teacher-to-fit-209` in `us-east-1`. It polls the Oregon
teacher completion receipt every two minutes, verifies the 209 game IDs and
all three roles, then requests one GPU across the eligible subnets. The GPU
checks the training file digest, saves optimizer checkpoints, and uploads the
fitted adapter and training receipt. The workflow allows one replacement
worker to resume after an interruption. Each attempt has a six-hour external
shutdown limit. The local execution ARN, storage prefixes, and deployed stack
specification are under `runs/full_forecast/fit/`. The December 2 run completed
both workflows, artifact validation and worker termination. Its Paradev
babysitter is disabled; `monitor-status.json` records the checks and reconciled
usage estimates. Other recurring tasks retain their existing settings.

The independent AWS workflow `cs230-full-scout-reports/fit-to-reports-and-head-209`
waits for the 209-game fit receipt. It passes the fitted adapter digest to the report
worker, which verifies the downloaded weights and writes the three pregame sections
using the direct-target prompts. It restores completed reports from S3 on replacement.
After report generation, the same worker loads the 209 matched TRAIN feature rows and
labels, freezes the base encoder, and fits the report network. The output prefix in
`runs/full_forecast/reports/workflow-receipt.json` contains the reports, vectors,
preprocessor, trained head and training metrics. Scores from this job describe the
training sample. AWS owns polling, capacity retries and worker timeouts across both stages.

## Forecast cohort and writer supervision decision (December 2)

For the 396-game report experiment, freeze 277 TRAIN, 59 DEV and 60 TEST.
Website notes appear in 155 of 396 games. Allocate them in proportion to
split size by largest remainder: 108 TRAIN, 23 DEV and 24 TEST; the complementary
full-PDF counts are 169, 36 and 36. Preserve season-based DEV and TEST assignments.
Relative to the previous report split, exchange 40 historical TRAIN PDF games
for 40 website pairs (11 swaps with DEV, 29 with TEST). Keep reviewed pilot
games in TRAIN and use date then game ID for reproducible, outcome-blind choices.
The original statistical baseline season labels remain available as season_split.
Reproduce the manifest with
`.venv/bin/python scripts/bam_pilot.py report-cohort --run runs/full_forecast`.
The ordered space-separated game ID and split lines, each newline-terminated,
hash to `90c38fdc4a09fc6280ec102519fbd792c1ae82cb69edfbeef24d9c4d90ba15fc` (SHA-256).

The selected experiment fits one mixed-source writer from the pinned Qwen base.
The earlier 209-game adapter saw 11 new DEV and 29 new TEST games. Reuse the
507 existing teacher sections for the 169 retained PDF games; generate 108
TRAIN postmortems and 324 new sections for website games, giving 831 targets.
Generate the new targets with `bam_pilot.py direct-teacher --stanford`,
using the verified Stanford first-party Claude Code seat, exact Sonnet 4.6
model ID, isolated sessions, and the direct teacher prompts. Preserve the
provider and per-request receipts. The three matched TRAIN comparisons cover
home, away and matchup roles. Brooklyn's Stanford section inverted the meaning
of the 33–45 series record; the Philadelphia Bedrock section inferred Embiid's
absence from inadequate pregame evidence. Both Detroit–Charlotte sections
emphasized the documented Cunningham absence. Their differences do not
establish a systematic provider effect. Keep the prompts and the 507 retained
targets. Review the first mixed-source outputs manually.

Use the clean 277-game adapter for the full-vector head experiment.
Train four architectures for each of two input sets: 252 pregame stats, and
those same stats plus the 5,120 report coordinates. Each uses the split-safe
boosting offset. Compare 20→8, 12→4, 32→12 and 20→8 with 30% dropout.
Choose the lowest DEV Brier in each family, record the overall DEV winner,
then refit both family winners on TRAIN+DEV. Freeze predictions before the
separate holdout scorer reads labels. Score boosting, TabPFN and both family
winners on all 60 games. TabPFN v2.5 uses the same 252 cutoff features and
chronological fitting pools as boosting. Produce its 119 DEV/TEST predictions
with `run_tabpfn.py --stage report-cohort` on the authorized local MPS device.
Package these frozen probabilities with the scoring job. Report the paired
hybrid-minus-baseline Brier difference and date-bootstrap interval for each baseline. Compare Polymarket on the same 22 games with cutoff prices.

Before evaluating a hybrid head, exclude reassigned DEV/TEST games from
all supervised upstream fits, including the booster used for prior probabilities.
Audit hyperparameter selection and prior inspection when interpreting the holdout.
The report-prior bundle excludes all 57 report DEV/TEST games that still have
season-TRAIN labels, leaving 13,400 eligible fitting rows. It reuses the published
baseline's selected settings (200 depth-2 trees, learning rate 0.05, minimum leaf
20, seed 230), without selecting another candidate. Each historical target uses
strictly earlier TRAIN seasons; targets after 2023–24 use the complete permissible
TRAIN pool. The previous season-DEV choice and earlier TEST inspection remain
limitations. The frozen shared dataset and baseline model are unchanged.

Prepare the isolated inputs with `run_gradient_boosting.py --prepare-report-run
runs/full_forecast`, fit the prepared `mixed/boosting` directory on AWS with
`--fit-report-priors`, and validate the downloaded result with
`validate_gradient_boosting.py --report-priors runs/full_forecast/mixed/boosting`.
The validator reproduces the probabilities, fit membership and imputation
without opening report DEV/TEST labels.

Select architecture and training settings on DEV, lock them, then refit the
head and its preprocessing on the combined 336 TRAIN+DEV games and score
the 60 TEST games once. Keep the selected writer frozen for this final refit.
The report worker has no outcome labels and writes one `report_vectors.npz` for
all 396 ordinary reports. The head stages reuse its full coordinates and verify
the exact cohort and writer digest. DEV selection freezes the prediction,
input, vector, head and training-code hashes. The final head and preprocessing
must reproduce the saved holdout probabilities after reload before its separate
scoring stage can open TEST labels. Completed selection, refit and scoring
artifacts are reused rather than overwritten.

The AWS execution `cs230-mixed-report-vectors/mixed-writer-to-report-vectors`
waits for the clean writer receipt, including 831 rows and 416 optimizer updates
on the exact 277 TRAIN IDs. Its role can read only the prepared pregame bundle,
clean adapter and report outputs. It verifies the adapter digest before inference.
It initially allowed two six-hour worker attempts. Both failed before inference
because of missing packaged configs; the December 3 recovery permits one third
attempt within the same $34.50 reservation, after the failed worker terminates.
It retains the six-hour per-worker limit and saves its receipt under
`runs/full_forecast/mixed/reports/`. Head fitting and outcome scoring remain
separate stages.

The locked run completed on December 3. Attempt 3 generated all 396 reports
and normalized vectors; both family winners were 12→4 and the stats-only head
won overall on DEV. Both 336-game refits passed saved-head reload verification,
and the sole holdout scoring build included TabPFN. Results, shutdown and usage
estimates are verified in the [text report](../reports/text_experiments.md#mixed-source-full-vector-comparison-2026-12-03).
The monitor is disabled; completed selection and holdout scoring stay frozen.

## Model and review

1. Select individual games across all TRAIN seasons from the [verified two-team index](../data/supplements/opponent_notes/pairs.csv).
   The primary pilot requires a full PDF packet from each team. Run the frozen
   researcher in three roles. The home researcher reads the home notes, the away
   researcher reads the away notes, and the matchup researcher reads both.
   Final sections have no target word count. Develop each distinct, supported basketball implication
   and stop when the analysis is complete. Report relevant game-day availability from the notes.
   Concatenate home, away and matchup sections in that order for manual review
   and as the ordinary report for the forecaster. Run the local pilot with
   `.venv/bin/python scripts/local_research.py <selected-run-directory>`.
   The team and matchup researchers read the same source tokens under different
   instructions. The local runner processes their common prefix once and discards
   the first role's generated answer before starting the second. The timing file
   beside the report records input, reused and generated tokens for each request,
   loading time, and total scouting time. `research-requests.json` contains the
   exact prompts and output limits for a GPU replay. Time source reading first
   and then final writing to preserve their dependency. Measure warm wall time
   and peak memory before testing throughput on three different packet lengths.
   Use `--redraft` on the local runner to revise writing instructions while
   reusing reading outputs for identical prompts, budgets and model revision.
   Each reading selects a passage from its original chunk by vocabulary overlap.
   The writer receives those source passages and labeled roster and lineup
   excerpts. Tommaso inspects the original draft alongside both PDFs. The writers may cite
   pages for his convenience. The code preserves their wording and records the
   finish reason, including a draft that reaches its token limit.
   The saved final prompts use the local reading outputs. Measure the complete
   GPU pipeline separately with its own reading outputs feeding the final prompts.
   A check of the current 209 forecast-eligible two-PDF TRAIN games found 46
   where at least half of one team's pages had fewer than 40 non-whitespace
   characters (33 Philadelphia packets and 13 Milwaukee packets). Review or
   OCR those sources before running inference. Keep the raw PDF and verify the
   page-aligned text against it. The local runner checks for this failure.
   Reuse the existing extraction wherever it is legible. Check table alignment
   and the printed matchup heading when text disagrees with the cover. Once
   both packets for a TRAIN game pass review, its three researchers can start
   while other packets are being prepared.
2. On TRAIN only, the teacher writes one postmortem from normalized postgame records.
   It then writes three prose targets. Each target uses the original section, the passages its
   scout actually saw and the postmortem as a guide to salience. Home and away scouts draw on
   their own teams’ evidence; matchup draws on both. Tommaso compares each target with the
   original before deciding which examples to use for a later scout fine-tuning experiment.
   The student receives only its pregame input. This review stage does not fit a model.
3. The next experiment measures what the three student reports add to a game forecast.
   Freeze the approved scout. For each training game, use a scout whose fine-tuning
   excluded that game's teacher target and future games. For the report-only representation,
   pass the three labeled sections to the frozen reader and cache one 5,120-dimensional
   vector per game. The current encoder reads the whole prepared forecast prompt, so
   isolate the prose before interpreting a difference as the contribution of the reports.
   Use the same 252 pregame statistics, boosting prior, games and fitting procedure for
   both forecast heads. Give one head the additional report vector. Start with a
   regularized linear correction. A small nonlinear head is a follow-up if warranted
   by TRAIN. Compare saved home-win probabilities using paired Brier scores. A direct
   Qwen probability is an optional benchmark.
4. For game one, inspect the inputs and target, confirm parameter updates in
   each stage, and reproduce the forecast after checkpoint reload. Three games
   exercise batching and alignment. The 16–32-game run tests small-sample
   learning. Held-out forecast quality is a later question.

## Validation and prospective evaluation

The prior 25-game DEV vector job used the 209-game writer. Its outputs are
pilot artifacts under the source-balanced split. Use full 5,120-dimensional
vectors from a split-clean writer for the two-hidden-layer forecast experiment.

Keep the researcher frozen for the timing trial. Fix the pilot settings before
examining DEV. If later training needs model selection, predeclare a small set
of learning rates or stopping epochs and compare paired Brier scores against a
stats-only model on the same games. The historical comparison fits on TRAIN.
After all choices are locked, a separate final model and its stats-only control
may both be refit on TRAIN plus DEV for a prospective evaluation. DEV then
belongs to the fit and its previous scores describe the earlier model. Record
the training cutoff and the frozen models before evaluating the new holdout.

The 2025–26 season was inspected during earlier experiments. Collect later
games prospectively for an additional holdout, keeping the original splits
and released data intact. Run `.venv/bin/python scripts/capture_pregame_notes.py`
before games reach tipoff minus 60 minutes. The capture stages team PDFs and
schedule evidence in `data/supplements/prospective_notes/YYYY-MM-DD/`. Its
manifest records the URL, receipt time, checksum, page count and header check.
For Clippers games, capture also checks the named team PDFs in the public game folder when the rolling links fail to match. The local Paradev job runs the same script with `--scheduled-pass` at 10:10 a.m.,
2:10 p.m., 5:10 p.m., and 8:10 p.m. Eastern each day while the Mac and workspace
are available. It retries the current slate and collects final scores for unfinished
prior slates.
Review flagged mastheads against the pregame schedule, then run the same
command with `--date YYYY-MM-DD --validate` to verify the files offline. The schedule is raw
provenance. Only reviewed game notes and cutoff-safe historical features may
enter research or forecasting. Count forecast-ready games after verifying
numeric inputs and a locked stats-only comparison. Choose the collection
window or sample-size target in advance using uncertainty in the paired Brier
difference estimated on development data. Evaluate the holdout once.

After the slate finishes, use `--date YYYY-MM-DD --outcomes` to match the
final scoreboard to the captured game IDs and save `outcomes.jsonl`. For
November 23, [the page text](../data/supplements/prospective_notes/2026-11-23/pages.jsonl)
records each page's publisher, original PDF checksum, page number and extraction
method. The final scoreboard and outcomes are scoring inputs only. Forecasts
first generated after the games count as retrospective.

For completed 2026–27 games the local supplement keeps paired retrospective PDFs in
`recent_notes/manifest.json`, single-team PDFs in `pending.jsonl`, and official team-site
articles in `articles.jsonl`. Paths are under `data/supplements/`. The season-wide
`outcomes.jsonl` contains the final scores separately. Match records by ESPN game ID.
The [coverage index](../data/supplements/recent_notes/coverage.csv) combines reviewed
prospective captures and retrospective sources. Each CSV row is a completed game,
including games with no text. PDF paths are relative to `data/supplements/`.
Article URLs select the corresponding clean text in `articles.jsonl`. If a team
has several articles, the CSV prefers dedicated notes, then notes sections, then a preview.

Extend the scoreboards through a completed Eastern date and search all 30 team sites
with the first two commands. The last two commands validate the selected sources
offline and regenerate the game index. For prospective slate checks use the dated
validation command above. The PDF search also used the Clippers’ public game folders,
archived rolling PDFs, direct team files and cover review. The team search audit lists
those sources and unresolved access limits. [Coverage and provenance](../reports/data.md#202627-game-notes-through-december-3)

```bash
.venv/bin/python scripts/capture_pregame_notes.py --recent-finals-through 2026-12-03
.venv/bin/python scripts/collect_recent_articles.py
.venv/bin/python scripts/capture_pregame_notes.py --validate-recent
.venv/bin/python scripts/capture_pregame_notes.py --write-coverage
```

## Execution status and spending

The local exception covers the one-game pilot on Apple silicon. Use Bedrock
for the teacher. The report pilot uses the completion-only research trainer in `bam_training.py`.
The forecasting head has a separate training objective.

The cumulative experiment cap is $200, including earlier estimates and
reservations in the existing budget ledger. For AWS work, check eligible
credits, current regional rates and quota, reserve a bounded amount, and
verify worker termination after saving outputs. Follow the Stanford AWS guide
for billing alerts, private networking and checking GPU access in the model
environment. See [AWS setup](aws_toolkit_setup.md) for infrastructure history.

## First scout-learning trial and direct forecast comparison

The report-learning pilot in `runs/scout_learning_pilot/` uses 16 TRAIN games for target generation
and four other TRAIN games for report comparison. Both groups have readable home and away PDFs.
Keep the four reserved games out of teacher supervision and adapter fitting. For each
training role, record the game ID, role, response_ids from its teacher review receipt,
and decision (accept, edit or skip). An edit also supplies the replacement text.
`bam_pilot.py export-scouts --run <training-run> --decisions <decisions.json>` exports
the accepted completions with the exact pregame student messages to `research_examples.jsonl`.
The December 1 batch approval covers all 48 rewrites after the one-game quality review.
Use `bam_training.py --stage research-train` with the saved fit configuration. One shuffled pass
uses rank-8 LoRA, a learning rate of 0.00005 and two examples per optimizer update.
For the four-game reading, `bam_pilot.py infer --writer-adapter` reuses the original
writers’ exact pregame prompts and decoding settings. Run `bam_pilot.py inspect` on
the blind directory after collecting the outputs. The page labels both writers directly.

Report quality is the primary pilot outcome. On each reserved game, give the original
and tuned scouts the same packets. Display original Qwen first and fine-tuned Qwen second. For home, away and matchup,
record a preference (including a tie) and a passage explaining it. Look for accurate
use of the notes, specific basketball reasoning and useful treatment of availability.
Summarize by game as well as by role because the three sections share evidence.
Use the first four games to identify recurring strengths and regressions. If the
comparison warrants expansion, freeze the prompts and adapter and draw additional
unseen games before making a broader quality claim.

For evaluation, ask the report-tuned Qwen checkpoint for a home-win probability with
`bam_inference.direct_forecast_request`. Freeze this prompt before model comparisons.
For each game, the direct forecast and fitted head must use the same ordinary report,
252 feature values and statistical prior. Include that prior in the head's inputs if it
is supplied to the direct forecaster. Fit the head only on training games, using out-of-fold
scout reports for a generalization estimate. Score on identical games using paired Brier
differences. Include an untuned direct-Qwen forecast on identical inputs to isolate the
effect of the adapter, and a stats-only control to isolate the contribution of the text.

## Primary matched-input experiment

The consolidated comparison uses 252 numeric pregame statistics and 252 PCA scores from the frozen Qwen reader's 5,120-coordinate report vector. Statistics and reports use first-layer widths 4, 8, 12, 16 and 32. The combined model uses widths 4, 6, 8 and 16. The grid requires a first hidden layer at least as wide as the four-unit second layer. The unsmoothed six-unit combined model was selected at 150 updates on DEV for retrospective holdout scoring. Every network has a four-unit second hidden layer, ReLU activations and one sigmoid output.

Fit PCA and scalers on the 277 TRAIN games for DEV selection. For each architecture, average ten probabilities from seeds 230–239, using normal output weights (standard deviation 0.05), zero output bias and default PyTorch hidden-layer initialization. Train on equally weighted Brier with full-batch AdamW, learning rate 0.001, weight decay 0.01 and no dropout. Evaluate every ten updates with 80 updates of patience, a 0.0005 Brier improvement threshold and a 1,200-update ceiling. Select the lowest recorded DEV Brier within each family. Score TEST with both the TRAIN-only fit and a fresh fit of all preprocessing and heads on 336 TRAIN + DEV games at the selected update. All results use the retrospective home-rate-balanced assignment, with 59 DEV and 60 TEST games. The [consolidated scorecard](../results/train_dev.html) reports selected and width-matched comparisons.

**Design decisions and citations for the paper**

- **Writer supervision.** We adapted the use of specialized research and hindsight-guided training targets to pregame scouting. Jajal and colleagues evaluated their method on merger deals. The forecasting architecture and sports experiment are our adaptation. [Jajal et al., ICML 2026](https://proceedings.mlr.press/v306/jajal26a.html)
- **Frozen report representations.** BehnamGhader and colleagues showed that decoder language models adapted for embedding can produce effective text representations on language benchmarks. This motivates testing report embeddings. The frozen, unadapted Qwen2.5 final-token readout and its value for game forecasts are our empirical choices. [LLM2Vec, COLM 2024](https://arxiv.org/abs/2404.05961)
- **Dedicated encoder comparison.** Qwen's embedding models are trained specifically for representation learning. Their published native widths are 1,024 (0.6B), 2,560 (4B) and 4,096 (8B). The earlier 0.6B experiment used a dense hybrid of a different input width and parameter count, so its result alone cannot rank the encoders under a common 252-input protocol. [Qwen3 Embedding technical report](https://arxiv.org/abs/2506.05176)
- **PCA.** Principal components maximize retained sample variance subject to orthogonality. The 252-component budget exactly matches the number of statistical features. Evaluate forecasting utility separately from reconstruction. [Jolliffe and Cadima, 2016](https://doi.org/10.1098/rsta.2015.0202)
- **Metric and ablation.** Our binary Brier is mean squared error of the home-win probability. Comparable head budgets, fixed games, identical optimization and paired seeds are our experimental controls. The narrower combined head changes its bottleneck, so this comparison measures performance at a similar budget. [Brier, 1950](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml)

The previous encoder and architecture experiments are recorded in the [research report](../reports/text_experiments.md). Future encoder comparisons should replace only the reader, fit a new TRAIN-only PCA basis for each reader, and reuse the same 252-input and 504-input recipes.

The primary NBA target is 0.70 × outcome + 0.30 × chronological pregame boosting probability. Model selection and scoring use realized outcomes. The 30% statistics and combined heads use 120 and 200 updates respectively. The smoothing experiment adapts the market-target method of Jajal et al. to a single pregame forecast. [Gold outcome supervision, §4.2.2](https://arxiv.org/html/2607.09921v1#S4.SS2.SSS2)
