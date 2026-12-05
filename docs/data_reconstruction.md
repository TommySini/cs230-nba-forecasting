# NBA data guide

The repository uses shared Parquet tables for statistics,
notes and market observations. Model-specific copies are replaced by one dataset,
separate saved models, and compact run records.

## Downloading data after a clone

Install the `local` dependency group from `pyproject.toml` into the repo `.venv`, then run:

```bash
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/nba_dataset.py validate
```

The default bundle contains all shared tables, audit metadata, saved boosting model
and required run records. The [release manifest](../config/dataset_release.json)
pins the dataset identity and every archive's URL, byte size and SHA-256 checksum.
Files are hosted on the versioned GitHub Release, outside Git history. No account
or token is needed for this public release.

Current release sizes (decimal units):

| Bundle | Download | Installed files | Archive parts |
| --- | ---: | ---: | ---: |
| Processed | 0.522 GB | 0.571 GB | 1 |
| Raw | 8.145 GB | 21.182 GB | 15 |

The installer temporarily holds extracted files before publication and keeps the
compressed cache for retries. Allow space for both during installation.

Add `--include-raw` for the original sources needed by the full boosting, notes,
market and scouting-source validators. Raw bodies and sidecars are installed directly in
the grouped `data/raw/{espn,nba,notes,polymarket}` layout. Their bytes remain
unchanged; the source resolver handles historical paths inside the sidecars.
Neural-network checkpoints and unrelated experiments are not in either bundle.

Downloads are verified before extraction. The installer rejects unsafe archive
paths, reuses matching files, and stops on conflicts instead of overwriting them.
Verified archives are cached under `data/.downloads/<release>/` for retries.
`--assets-dir <directory>` installs the same verified archives offline. `--root`
selects an isolated checkout root for testing; it is not a data-format conversion.

The distribution manifest describes the grouped target layout even when raw files
have not been downloaded. `nba_dataset.py validate` verifies the processed files;
source-level validators require `--include-raw`. Fresh downloads already use the released layout.

## From source collection to final inputs

1. **Schedules and statistics.** `collect_pilot.py` collected historical schedules and summaries; `collect_rich_stats.py` collected box scores. The frozen release stores game IDs, dates, team/player box-score rows, coverage and source provenance in shared Parquet tables. Final forecasting inputs use earlier games' statistics and retain early-season games with limited prior history. The dated feature builder keeps outcomes separate.
2. **Pregame sources.** `collect_notes_v2.py` indexed archived rolling PDFs, dated team packets and team-site notes. Source validation checks the matchup identity, content hashes, source time at or before tipoff minus one hour, and postgame contamination. A later *curated supplement* supplies 285 opponent documents. With the supplement and its raw files installed, run `.venv/bin/python scripts/validate_notes_v2.py --dataset data/supplements/opponent_notes --history-dataset data/processed` to check the documents and the 427-game pair index. These supplementary source decisions postdate the public historical-data release. Live recollection depends on third-party archive availability.
3. **Reports.** The frozen writer cohort identifies 396 eligible PDF/website pairs by ESPN game ID and both source hashes. Its original 277-game writer-training membership is separate from the forecasting split. The maintainer artifacts include 831 teacher targets, the fitted writer, 396 generated reports, and 396 report vectors of width 5,120. The retrospective collection includes manually reviewed candidate sources and OCR. Reuse the accepted source records, saved page text and receipts to replay that evidence selection.
4. **Forecasting dataset.** The feature-preparation stage joins statistics, the frozen report vectors, source formats and eligible dated moneylines by game ID. The final forecasting split is TRAIN through 2022–23, DEV through January 15, 2025 and TEST through the end of 2025–26. For the training-input archive, score verification and rerun instructions, see the [reproduction guide](reproduction.md).

## Building a release

The maintainer builds from an already validated shared dataset:

```bash
.venv/bin/python scripts/nba_dataset.py validate
.venv/bin/python scripts/package_data.py --output data/releases/<new-release-tag> --release <new-release-tag>
```

The packager writes deterministic archives and rewrites the checked-in download
manifest only after every source checksum passes. It packages only the published
inventory, preserving source files and excluding unrelated work. Raw parts are
bounded below GitHub's per-asset limit. Portable manifest copies describe the
fresh-clone layout; the maintainer's original manifest is untouched.

Commit the code and download manifest together. Upload the verified archives to a
draft GitHub Release targeting that commit, verify uploaded asset sizes/digests,
then publish and test the public downloader. Published release assets are fixed by
the checked-in checksums; use a new tag and manifest for a changed dataset. A
different release should use a separate checkout/data directory.

## What each table means

| Table | One row represents | Current scope |
| --- | --- | --- |
| `games` | A scheduled game, with identity, date, cutoff, split and eligibility | 16,829 source rows; `franchise_game` identifies the 16,821 NBA franchise games. The 8 exhibitions remain auditable but never enter model features. |
| `features` | An eligible game and its 252 numeric pregame features | 15,717 games; exactly the frozen values and missingness. |
| `labels_train/dev/test` | A game's result, including home-win label and final scores | All catalog outcomes, physically separated by split. Model loaders select eligible game IDs explicitly. |
| `feature_lineage` | A target game, home/away side, and earlier contributing game | 1,328,789 links; ordered histories and missing-box indicators. |
| `box_score_games` | Completed-game metadata such as duration and source identity | 16,810 games; kept outside the pregame catalog. |
| `team_box_scores` | One side's normalized completed-game statistics | 33,620 team-game rows. |
| `player_box_scores` | One player's normalized appearance | 356,205 rows. |
| `sources` | A normalized box score's provenance record | 16,810 entries; provider, original response reference, hash and retrieval evidence. Other source references live with notes and market observations. |
| `notes` | An admitted game/document link | 2,064 documents for 1,922 games; a selected corpus, not league-wide coverage. |
| `note_pages` | An admitted document page, including its exact citation lines | 53,294 pages; existing extracted text, without re-extracting PDFs. |
| `note_texts` | A review/extraction text record | Includes documents outside the admitted BAM corpus; preserves the original review evidence. |
| `market_prices` | A timestamped market observation or derived horizon observation | 9,640 rows across 2,410 games; `record_kind` distinguishes cutoff, tipoff and horizon records. |
| `market_audit` | A market-matching decision and its audit-only fields | 2,424 evaluated games, including unmatched decisions. |
| `predictions` | One model/run/stage's probability for one game | 16,850 initial rows: boosting plus TabPFN and its paired comparison forecasts. |

A scheduled game may lack features, a forecast or notes. These are different
coverage questions. The 1,104 feature exclusions are recorded in `games.exclusion`;
all have fewer than the required earlier games. The first TRAIN season has usable
features but no earlier-season boosting model, explaining another forecast gap.

The feature cohort is unchanged:

| Split | Seasons | Feature-eligible games |
| --- | --- | ---: |
| TRAIN | 2012–13 through 2023–24 | 13,457 |
| DEV | 2024–25 | 1,123 |
| TEST | 2025–26 | 1,137 |

## Maintainer storage

Worktrees share the canonical git-ignored data directory. The public processed release already uses Parquet for analytics. It keeps original source bytes separately with digests and a resolver for historical paths. Repacking PDFs or HTML into a table would lose their native audit workflow. Local migration snapshots and legacy directories can overlap the published tables; sizes alone do not establish that they are disposable.

Validate integrity from the repo environment:

```sh
.venv/bin/python scripts/nba_dataset.py validate
.venv/bin/python scripts/validate_gradient_boosting.py
.venv/bin/python scripts/validate_notes_v2.py
.venv/bin/python scripts/validate_polymarket.py
.venv/bin/python scripts/notes_snapshot.py validate data/processed
```

The 16 processed Parquet tables total about 503.5 MiB. The historical migration and field-preservation checks are recorded in the [validation evidence](../reports/data_reconstruction/validation.json).
