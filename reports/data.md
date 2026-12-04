# Data coverage, provenance and eligibility

The statistical history is broad; the text corpus is selective. The frozen BAM
snapshot contains **1,922 games with pregame notes**, of which **1,768 have an
eligible statistical forecast**. These games support an exploratory comparison
of statistics with text, but they do not represent league-wide availability of
game notes. The distinction matters: a strong result on this corpus would not
automatically transfer to every NBA game.

## 2026–27 game notes through December 3

The season supplement covers the first **325 completed regular-season games**. The 30-team source search increased full-PDF coverage from 102 to **167 team packets** and from 29 to **51 games with both packets**. Every franchise appears as a PDF publisher. The Clippers have all 21 of their games covered on their own side. Collection dates and evidence vary across teams. [Game-by-game source index](../data/supplements/recent_notes/coverage.csv) · [Search results for all 30 teams](../data/supplements/recent_notes/team_search.json)

| Eligible sources | Games with at least one side | Games with both sides |
| --- | ---: | ---: |
| Full team PDFs | 116 | 51 |
| Full PDFs, team-site game notes or labeled notes sections | 160 | 59 |
| Including team-site matchup previews | 207 | 74 |

The website search recovered **185 articles from 12 team sites**. One is a dedicated game-notes article, 83 supply labeled sections such as Orlando’s *Key Stats* and LA’s *Five Things to Know*, and 101 are matchup previews. Boston’s 11 previews credit Field Level Media. The article index stores only selected article text alongside its game ID, publication and revision times, source URL and checksum. Some games have both a PDF and an article from the same publisher. Each side counts once per game. [Article index](../data/supplements/recent_notes/articles.jsonl) · [Clippers example](https://www.nba.com/clippers/news/clippers-vs-timberwolves-preview-2026-12-02)

The Clippers’ public media archive provided the largest PDF gain. Its 21 game folders contained 39 individually named packets. Comparing covers to the schedule and checking Drive file and folder timestamps yielded 38 eligible packets, including both teams for 17 games. Thirty filled previously uncovered team/game combinations. One Memphis file filed under November 25 covered a November 23 game whose cutoff preceded the upload. The archive is accessible anonymously today. Historical sharing-permission changes are unavailable, so these files carry publisher-timestamp evidence. [Clippers media hub](https://www.nba.com/clippers/media) · [Public game folders](https://drive.google.com/drive/folders/1omK7D6gMxgZR3UKKCIY9UoCfVz-rfPAz)

The retrospective manifest gained **61 team/game sources**. Reviewing previously captured PDFs confirmed four further team/game sources for completed games. The season index combines these sources with earlier pregame captures. The 26 outstanding PDF replays were resolved. Some fresh archive index searches encountered connection failures, and several teams direct media to credentialed portals. The 2026–27 supplement sits outside the fixed model splits. The table measures document coverage. [Collection and verification commands](../docs/bam_training_first.md#validation-and-prospective-evaluation)

## From collected material to usable forecasts

The project preserves three different populations. Collection approval identifies
candidate documents under the collector's timestamp and content rules. Snapshot
construction applies stricter revision checks and binds extracted pages to their
sources. Forecast eligibility additionally requires enough prior-game statistics
and a prediction from a model that did not fit that game.

| Stage | Documents | Games | Meaning |
| --- | ---: | ---: | --- |
| Approved notes collection | 2,144 | 1,997 | Archived PDFs, dated PDFs and publisher-timestamped HTML passing collection checks |
| Frozen `bam_notes_v2` snapshot | 2,064 | 1,922 | Excludes 80 HTML revisions modified after their prediction cutoff |
| Forecast-eligible snapshot games | — | 1,768 | Have both accepted notes and an eligible boosting probability |

The [two-team notes index](../data/supplements/opponent_notes/pairs.csv) covers **427 of 1,922 games**. Of these, **398** have an eligible statistical forecast. The frozen snapshot supplies both teams’ notes for 142 games, and the [opponent supplement](../data/supplements/opponent_notes/approved.jsonl) adds the second publisher for 285 games.

| Sources available for both teams | Games |
| --- | ---: |
| Full PDF packets from both teams | 257 |
| Full PDF and website notes, or website notes from both teams | 168 |
| A first-page excerpt on one side | 2 |

The index gives the date, split, both publishers, source formats, raw file paths and SHA-256 checksums. Its `new_pair` column marks games completed by the supplement across all collection passes. Two full-PDF pairs share one file, with each team’s pages identified in the index. Website coverage ranges from dedicated game-notes articles to shorter sections such as Indiana’s *Noteworthy* and Orlando’s *Key Stats* and *In and Out*. Use the selected text identified in the supplement when reading website notes. Raw pages and API responses can contain unrelated stories or later material.

Each supplemental record identifies the exact source and the evidence it was available by tipoff minus 60 minutes. Accepted evidence includes a pre-cutoff capture, the original file’s modification time or the publisher’s article revision time. The recovery search screened 571 archived versions of the NBA’s rolling notes URLs and 40,592 pages in 1,549 PDFs for embedded opponent packets. A subsequent pass checked 975 selected archive versions and [resolved all 33 outstanding directory searches](../data/supplements/opponent_notes/archive_searches.jsonl). The directory searches yielded 1,274 PDF index rows and no new pairs. Of the 975 versions, 24 were checked for Brooklyn and 42 for Golden State. Neither search recovered a missing packet from that publisher. A further check of 710 Dallas and Cleveland URLs retrieved four control PDFs and completed no additional game. Some dated sources still returned HTTP 403.

Validate the sources and index with `.venv/bin/python scripts/validate_notes_v2.py --dataset data/supplements/opponent_notes --history-dataset data/processed`. Add `--rebuild-pairs` to regenerate the index from the verified supplement and frozen snapshot.

Removing 80 document versions removes 75 games entirely; some games still have
another eligible document. Of the 154 snapshot games without a forecast, 138
lack sufficient earlier games and 16 belong to the first TRAIN season, for which
no earlier-season model exists. Their notes remain available for research.
The shared dataset's [note audit](../data/processed/note_audit.json) (collection
`review_summary`) and [BAM manifest](../data/processed/bam_manifest.json) contain the
counts and provenance. No report-side copy of either is needed.

| Current role | Seasons | Snapshot games | Forecast-eligible games |
| --- | --- | ---: | ---: |
| TRAIN | 2012–13 through 2023–24 | 1,592 | 1,456 |
| DEV | 2024–25 | 193 | 182 |
| TEST | 2025–26 | 137 | 130 |
| Total | | 1,922 | 1,768 |

The split is defined once in [the baseline configuration](../config/gradient_boosting.json).
The earlier proposed union of 1,980 games was a provisional audit population;
it was not the snapshot ultimately frozen. Historical candidate counts should
not be added to the current cohort.

## Statistical history and its limits

The schedule cache contains 16,829 historical records. Eight non-franchise
exhibitions are excluded, leaving 16,821 candidate games for box scores. Valid
team box scores exist for 16,810, including 2,104 repaired from NBA.com; 16,123
also have complete player statistics. Eleven games remain missing with recorded
reasons. These counts describe the cached periods, not a guarantee of every game
in every season: the recent collection ends April 10. See the
[box-score audit](../data/processed/box_score_audit.json) (`failures`, `source_repairs`).

Features use earlier Eastern-calendar dates within the same season. The target
game and other games on its date cannot enter its rolling statistics. Eligibility
requires both teams to have at least five prior games and five valid prior box
scores. Missing team observations reduce window coverage; incomplete player
windows stay missing rather than implying zero workload. The baseline report
explains the resulting modeling cohort.

The source bytes were retrieved retrospectively. Their checksums establish which
records were used, but cannot establish when every historical correction first
became public. Known completion/availability timestamps are enforced where
present. Possessions and ratings are estimates from box scores, not official
advanced statistics. A small known rebound inconsistency remains in seven 2020–21
ESPN team rows; the frozen dataset has not been silently repaired again.

## What “pregame” establishes

Every game's prediction cutoff is scheduled tipoff minus 60 minutes. Evidence has
two distinct strengths:

- **Archive-proven:** an archived capture of the source predates the cutoff.
- **Publisher-timestamped:** the publisher's timestamp supports pre-cutoff
  availability, without the same independent capture evidence.

The snapshot contains 1,634 archive-proven and 430 publisher-timestamped
documents. An early article publication date does not prove that a later-edited
body was available then; this is why the snapshot excludes the 80 explicitly late
HTML revisions even though the collector had approved their publication times.

Snapshot construction reconstructs selected content from exact raw bytes and
records hashes for sources and extracted pages. PDFs retain physical-page
coordinates; HTML uses article sections. The source header and result screen
reduce obvious mismatches and postgame contamination. They do not certify every
sentence, decoded table or model interpretation. Outcomes and teacher postmortems
stay separate from pregame inputs. Raw ESPN responses, which can contain recaps
and current news, are never model inputs.

## Coverage is selected, not representative

Discovery depends on surviving archive captures, readable packets and publisher
practices. In the collected corpus before the stricter snapshot filter, Cleveland
supplies 271 documents, Boston 229, Detroit 201, Denver 197 and Memphis 171: almost
half of all documents come from these five publishers. Coverage varies across
seasons and shifts from older archived PDFs toward recent publisher-timestamped
sources. A missing packet means no accepted source was recovered, not that a team
published nothing or that no injury existed.

The initial 100-game feasibility audit established usable injury excerpts but
also showed that an ESPN “preview” route could return postgame material. Later
archive research expanded discovery through rolling PDFs, URL variants and dated
articles. Those searches established collection routes and candidate leads;
index matches were not automatically accepted documents. Their detailed records
remain at Git revision `67596558a188014803724bd60a158ce6f205ec3e`, under
`reports/archive_coverage/`, `reports/past/dataset_pilot/` and
`reports/bam_pipeline/notes_v2_review_20261103/`.

The 2025–26 season has already been inspected in earlier experiments. Its current
TEST label identifies the fixed partition, not a newly untouched benchmark.
Future text comparisons must use identical eligible games across models and
report source/publisher coverage alongside performance.

## Verify without rebuilding

With the canonical `data/` available, these commands read and validate the frozen
sources and snapshot; they do not collect data or fit models:

```bash
.venv/bin/python scripts/validate_notes_v2.py
.venv/bin/python scripts/bam_data.py validate data/processed
```

The first checks the collection's policy; the second checks the stricter frozen
snapshot. A pass is an integrity check within those policies, not a claim of
complete historical availability or perfect semantic interpretation.

### Historical moneylines for training supervision

The separate supplement in `data/supplements/historical_moneylines/` uses the timestamped movements in `csv/game_odds.csv` from the [public NBA Stats Dataset](https://www.kaggle.com/datasets/chevronronson/nba-stats-dataset). Keep the downloaded CSV gzip-compressed as `game_odds.csv.gz`. Its uncompressed SHA-256 is `e91eef1c143a347eeeddb2a3446cc4e4bd1e65d824f6bd94d9401e594f829a75`. Each selected row retains its TeamRankings page URL, both American moneylines, the quote timestamp, and the ESPN cutoff. For example, the October 30, 2012 Washington–Cleveland line at 5:18 p.m. Eastern was +210 away and −250 home. Normalizing the two implied probabilities gives Cleveland 68.89%. [Original line history](https://www.teamrankings.com/nba/matchup/wizards-cavaliers-2012-10-30/money-line-movement)

From the repository root, rebuild the supplement and run the matched comparison with:

```sh
.venv/bin/python scripts/prepare_market_supervision.py data/supplements/historical_moneylines/game_odds.csv.gz runs/season_2026_27/transfer/inputs.npz data/supplements/historical_moneylines
.venv/bin/python scripts/train_report_conditioned_network.py compare-market-targets runs/season_2026_27/transfer/inputs.npz runs/season_2026_27/transfer/dev_labels.json data/supplements/historical_moneylines/priors.npz scores.json winner.pt
```

Each arm uses the same games. The market and boosting arms apply a fixed 30% target weight to the intersection of eligible historical priors. For the backbone, boosting probabilities come from earlier-season fits, with the established report-cohort priors used on paired TRAIN games. The fixed weight reflects a single pregame forecast horizon. Balyasny varied the training-target weight with time to resolution. [Balyasny et al., §4.2.2](https://arxiv.org/html/2607.09921v1#S4.SS2.SSS2)
