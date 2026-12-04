# CS230 NBA forecasting handoff

## Current work as of December 4, 2026

TRAIN-only phase calibration and pregame market blending are in report_conditioned_network.representation_study.train_season_calibration. The latest scorecard covers all TRAIN, DEV and TEST games and paired-report subsets. Source snapshots and verified time-stamped moneylines for the 325 early-season TEST games are in data/supplements/historical_moneylines/season_2026_odds.zip.

The representation study compares 11 paired-head and eight frozen-backbone configurations on TRAIN and DEV. The scorecard and report_conditioned_network.representation_study also give all-game and report-subset TEST scores at the frozen DEV-selected checkpoints.

The PDF-only adapter experiment is in report_conditioned_network.pdf_only and the TRAIN/DEV scorecard. It uses 209 paired TRAIN games, 32 paired DEV games and 51 paired TEST games. Comparators use the same PDF-only inference rule.

The chronological training cohort now includes all 334 historical report pairs and 14,404 statistics games. The current scorecard compares uniform and 1.25× mixed-format weighting. For holdout predictions and the matched boosting baseline see report_conditioned_network.chronological_mixed_weighting in the results record.

Mixed-format weighting is recorded in report_conditioned_network.mixed_format_weighting. At 1.25×, paired DEV Brier improved from 0.19104 to 0.19004 overall and worsened from 0.19674 to 0.19804 on the 25 mixed-format games. Keep uniform weighting as the default.

Historical market supervision is complete. The raw market-supervised ensemble scored 0.20816 on all DEV games and 0.19104 with reports. See report_conditioned_network.historical_market_supervision and the TRAIN/DEV scorecard.

The fixed two-epoch width comparison selected (64, 16) on paired DEV Brier (0.19161). See the TRAIN/DEV scorecard and report_conditioned_network.width_comparison.

The one-setting-at-a-time report adapter comparison selected 128 components (paired DEV Brier 0.19269, 46/62 winners). Details and forecasts are in report_conditioned_network.adapter_variations.

On the 62 DEV games with paired reports the epoch-2 statistics ensemble scored 0.19569, a fresh adapter scored 0.19445 at update 145, and boosting scored 0.19836. The scorecard includes this matched comparison.

The current TRAIN/DEV scorecard covers statistics pretraining and temperature scaling. Epoch 2 of 16 had the lowest all-DEV Brier (0.20929), versus historical boosting at 0.21036. Separately, fitting T=1.520 on 2024–25 softened the original epoch-16 forecasts and improved 2025–26 Brier from 0.22018 to 0.21871. The existing report adapter still uses the epoch-16 backbone. See the statistics_diagnostics field of results/report_forecasts.json.

The frozen-adapter run selected 14 updates at learning rate 0.001 across five seeds. On 277 paired TRAIN games Brier improved from 0.16554 to 0.14358, and on 62 paired DEV games from 0.20766 to 0.20601. DEV first rose at update 15. At 0.0001 the best checkpoint was update 107, with the first rise at 108. The original statistics and output weights matched exactly. The result record preserves both adapter curves. This run evaluated TRAIN and DEV only.

The two-stage experiment is complete. On the 59 paired TEST games, reports on minus off Brier was -0.0001. The archived JSON record preserves the joint fine-tuning results. The 14,347-game pretraining pool includes 947 additional early-season games. Use `scripts/train_report_conditioned_network.py prepare <directory>` to rebuild inputs. The `fit` subcommand takes the input archive, DEV labels, predictions destination and checkpoint destination.

The two-stage forecaster uses 325 pregame statistics rows through December 3 in `data/supplements/recent_notes/pregame_features.json.gz` (SHA-256 `fa576418268fb04ab248068230c2ebe9aca5fc258a346300b01aa8812815464e`). All 59 report IDs join. The archive preserves the 245 previously eligible rows and uses zero minimum history to include 80 early-season games. Of these, 16 have at least one team with no prior game. The 252 numeric fields retain nulls for undefined rates and explicit coverage and missingness indicators. Earlier ET dates supply the historical statistics. One prior box (ESPN 401909850) failed validation and is reflected in coverage. Outcomes live separately. This is an input extension for the proposed experiment; the earlier published scores still use the original eligibility rules.

The selected 320-update head refitted on 363 TRAIN + DEV games scored 0.2080 on the 86 eligible TEST games, versus 0.1793 for historical boosting. Per-game probabilities and the date-bootstrap comparisons are in the result record.

The archived result record includes the 24-model expanded DEV comparison. On 86 scorable games the combined 6 → 4 head with zero dropout and AdamW weight decay 0.01 ranked first (0.2094, 320 updates). The best statistics-only head used 8 → 4 and 10% dropout (0.2191). Historical boosting scored 0.2268. All configurations used the same 277 TRAIN games and 30% target smoothing.

The 2026–27 evaluation adds 30 DEV and 29 TEST games to the existing assignments. The published 30% smoothing model and historical booster scored 27 and 26 respectively after the five-prior-game requirement. Fresh TEST Brier was 0.2038 versus 0.1807 for boosting, a paired difference of +0.0231 (95% game-date bootstrap interval −0.0438 to +0.1257). The archived record includes expanded DEV and TEST, Cleveland subgroups and the individual new-game forecasts. Membership was locked in commit 004dfc1 before scoring.

Historical metrics remain in the JSON result record. Statistics and reports each have 252 inputs. With 30% boosting target smoothing, the 504 → 6 → 4 → 1 combined model scored 0.1729 DEV Brier at 200 updates, 0.1899 on TEST and 0.1812 after TRAIN + DEV refit. At the DEV-selected 45% weight, the combined head scored 0.1723 on DEV at 240 updates, 0.1868 on TEST and 0.1807 after refit. Smoothed statistics alone at 30% scored 0.1852 after refit. Gradient boosting scored 0.1787 and TabPFN 0.1740 on the same 60 retrospective holdout games. The shared result record `runs/full_forecast/mixed/heads/home-rate-sensitivity.json` holds the assignment, per-game predictions and the prior 256-component run for comparison. The [published results](results/report_forecasts.json) include the matched-data controls and per-game evaluation records.

### Historical workflow records

The locked mixed-source experiment is complete: **277 TRAIN / 59 DEV / 60 TEST**
games in `runs/full_forecast/report_cohort.json`. Both AWS workflows succeeded.
Report worker termination was confirmed at 13:00 UTC, and neither execution region has
remaining project workers or EBS volumes. Both CloudFormation stacks are
`UPDATE_COMPLETE`. The experiment monitor
`ebddfa3f-dc16-4399-85a4-bb523af1bb07` was disabled after final verification at
18:21 UTC. Other automations retain their settings. Do not restart selection,
holdout scoring or Polymarket collection.

| Model | DEV Brier (59 games) | Holdout Brier (60 games) | Holdout accuracy |
| --- | ---: | ---: | ---: |
| TabPFN v2.5 | 0.1714 | 0.1986 | 71.7% |
| Gradient boosting | 0.1746 | 0.1991 | 73.3% |
| Stats-only head | 0.1685 | 0.2070 | 71.7% |
| Stats + Qwen reports | 0.1924 | 0.2346 | 65.0% |

The 12→4 architecture won both four-variant families; stats-only won overall
on DEV. Both family winners were refitted on the exact 336 TRAIN+DEV games.
Saved-head reloads reproduced the frozen 60-game predictions within `1e-6`.
AWS records exactly one fit build and one separate scoring build, with no
redrives. No TEST labels were opened locally. The report head did not improve
on boosting or TabPFN: paired Brier differences were +0.0355 (95% date-bootstrap
interval −0.0163 to +0.0892) and +0.0360 (−0.0163 to +0.0887), respectively.
The selected corpus, prior season-DEV selection and earlier TEST inspection
make this an exploratory backtest, not league-wide or prospective evidence.
Cutoff Polymarket coverage remains 40 DEV and 22 TEST games; on those 22 TEST
games, market Brier is 0.2363 versus boosting's 0.2321 and the report head's 0.3185.

The clean writer trained for 416 updates on 831 exact TRAIN targets, with
mean completion cross-entropy 1.285831. Its adapter SHA-256 is
`363285a70d20259c98f6708ed31569d436ffcd012848e037666293a4fcaf6c92`.
The gold SHA-256 is `bd6c60331a9367df18896de2f464aa192d552846b36bc06926ed9f5b40810e2f`:
507 unchanged PDF targets plus 324 website targets with 432 Stanford Sonnet 4.6
request/response receipts. Initial source-grounding concerns remain documented
in `mixed/monitor-status.json`; provenance verification does not certify prose quality.

Report attempts 1 and 2 failed before inference because packaged configs were
missing. Both workers and disks were deleted. The repaired archive
`9fab2957356f77aa05b9d019cbda775bbc4146f644b69c39b6ceb94fc3904dd8`
obtained capacity in us-east-1c at 07:23 UTC on attempt 3. It produced 396 exact
report sets, all 1,188 sections ending naturally, and finite normalized 396×5,120
vectors. Every report and trace matches S3. The vector SHA-256 is
`fee9ea255e22bbb0ee5f5dd8538c20a084bae170cbdab8cb649fbe908fdfa35c`.

The split-safe booster excludes all 57 reassigned historical DEV/TEST games,
leaving 13,400 eligible fitting rows. All 396 probabilities reproduced from
12 chronological models without opening held-out outcomes. TabPFN v2.5 used
the same 252 features and fitting pools, producing exactly 119 probabilities.
Its prediction SHA-256 is `ee9bcb9a2ab5f029e112ea3d9cc8019dece4e6ceee3c636f56e74f5c3341310f`;
the completed scorer used bundle
`3c8a6df0dbc789a60ab5e49671c3d290291f84ff6d7a75e5ecb6ed79cf47c580`.
Live and completed buildspecs, bundle bytes, frozen inputs and memberships passed checks.

The shared ledger reconciles the writer to **$3.49**, all report attempts to
**$16.58**, and both CPU jobs to **$0.27**, including ancillary allowances.
Totals are **$90.63 completed estimates**, **$1.83 other reservations**, a **$5
buffer**, and **$102.54 available** under the $200 cap. These are local estimates,
not provider invoices. The prior booster ($0.29) and superseded DEV pilot ($2.20)
were already reconciled.

Artifacts remain under `runs/full_forecast/mixed/`. The three requested AWS
scorecards are `heads/{dev_comparison,head_selection,holdout_metrics}.json`;
`heads/final_fit.json` and `heads/frozen.tgz` preserve refit and reload evidence.
The existing report/head workflow receipts and `monitor-status.json` record
final verification and costs. Relevant checks: 31 training tests and seven launch
tests passed, with one expected skip, plus the complete artifact audit.
See the [text report](reports/text_experiments.md#mixed-source-full-vector-comparison-2026-12-03)
and [locked protocol](docs/bam_training_first.md#forecast-cohort-and-writer-supervision-decision-december-2).

The earlier 209-game scout diagnostic remains an in-sample result (TRAIN Brier
0.123993); its saved head, shutdown and costs were verified. Artifacts remain in
`runs/full_forecast/{fit,reports}/`. The full-PDF corpus includes 257 historical
pairs and separately collected prospective notes; verify cutoff-safe numeric
features before any future scoring. Existing datasets remain frozen.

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
