# Data coverage and provenance

## Final forecasting sample

The model fits on games from 2012–13 through 2022–23 and uses games through January 15, 2025 for validation. Later games through 2025–26 supply the retrospective evaluation. The initial fit contains 13,208 games with 248 paired reports. DEV contains 1,794 with 105 reports. TEST contains 1,819 with 43 reports. A paired report requires accepted evidence from both teams. Collection coverage depends on team publishing practices and the availability of historical captures.

## Statistics and outcomes

The 252 pregame statistics use prior box scores. Rolling aggregates use earlier Eastern-calendar dates within the same season. Missing observations retain coverage and missingness information. The final forecasting cohort includes early-season games. The five-prior-game rule in the historical release belongs to a separate baseline. Raw ESPN responses can contain recaps, results and later news. The pipeline keeps outcome labels separate from pregame inputs.

Historical records were retrieved retrospectively. Checksums identify the bytes used in the experiment. They do not establish when every correction to a historical box score first appeared.

## Notes and availability

The original collection approved 2,144 documents covering 1,997 games. Revision checks removed 80 HTML versions modified after cutoff, leaving 2,064 documents for 1,922 games in the frozen snapshot. Both-team searches yielded 427 candidate pairs across the snapshot and opponent supplement, including 257 full-PDF pairs. These figures describe source discovery. The final model uses the smaller populations above.

A pre-cutoff archive capture or a supported publisher timestamp establishes availability by one hour before tipoff. PDF records retain physical page coordinates. Website records identify the selected article sections. Each accepted source has a URL, timestamp evidence and a content digest. Sources, extracted text and game-level links are preserved separately. [Dataset layout and source lineage](../docs/data_reconstruction.md)

## Market supervision

During neural training, eligible pregame moneylines provide a no-vig home-win probability. The training target combines 70% realized outcome with 30% market probability. Inference uses the model’s own probability. The historical source CSV has SHA-256 `e91eef1c143a347eeeddb2a3446cc4e4bd1e65d824f6bd94d9401e594f829a75`. Its supplement retains each selected quote, timestamp, source URL and cutoff. [Historical odds source](https://www.kaggle.com/datasets/chevronronson/nba-stats-dataset)

## Storage

The shared processed tables already use Parquet for schedules, features, labels, notes, box scores and market observations. Original PDFs, HTML and source responses remain in raw storage for auditing. The historical dataset release and the final forecasting inputs are separately versioned. [Reproduction guide](../docs/reproduction.md)
