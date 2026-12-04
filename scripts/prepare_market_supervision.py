"""Build aligned TRAIN-only priors for the report-conditioned forecaster."""

import argparse
import csv
import gzip
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from nba_dataset import Dataset

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://www.kaggle.com/api/v1/datasets/download/chevronronson/nba-stats-dataset?filename=csv%2Fgame_odds.csv"


def slug(team):
    return (
        "trail-blazers" if team.endswith("Trail Blazers") else team.split()[-1].lower()
    )


def implied(american):
    odds = int(american)
    if abs(odds) < 100:
        raise ValueError("Invalid moneyline")
    return 100 / (100 + odds) if odds > 0 else -odds / (100 - odds)


def cutoff_quotes(raw, games):
    urls = {
        f"https://www.teamrankings.com/nba/matchup/{slug(g['away_team'])}-{slug(g['home_team'])}-{g['game_date_et']}/money-line-movement": g
        for g in games
    }
    assert len(urls) == len(games)
    latest = {}
    with gzip.open(raw, "rt") as stream:
        for row in csv.DictReader(stream):
            game = urls.get(row["source_url"])
            if (
                not game
                or not row["odds_date"].endswith("Z")
                or row["game_date"][:10] != game["game_date_et"]
            ):
                continue
            ts = datetime.fromisoformat(row["odds_date"].replace("Z", "+00:00"))
            cutoff = datetime.fromisoformat(
                game["scheduled_start_utc"].replace("Z", "+00:00")
            ) - timedelta(hours=1)
            if ts > cutoff:
                continue
            key = game["game_id"]
            if key in latest and latest[key]["time"] > ts:
                continue
            try:
                home, away = (
                    implied(row["moneyline_" + side]) for side in ("home", "away")
                )
            except ValueError:
                continue
            ml = [row["moneyline_home"], row["moneyline_away"]]
            if key in latest and latest[key]["time"] == ts:
                if latest[key]["moneylines"] != ml:
                    latest[key]["conflict"] = True
                continue
            latest[key] = dict(
                time=ts,
                cutoff=cutoff.isoformat(),
                game_id=key,
                source_url=row["source_url"],
                moneylines=ml,
                probability=home / (home + away),
                conflict=False,
            )
    latest = {k: v for k, v in latest.items() if not v["conflict"]}
    return latest


def prepare(raw, inputs_path, directory):
    directory.mkdir(parents=True, exist_ok=True)
    excluded = set(
        json.loads(
            (ROOT / "runs/full_forecast/mixed/boosting/inputs.json").read_bytes()
        )["excluded_season_train_ids"]
    )
    games = sorted(
        (
            g
            for g in Dataset(ROOT, ROOT / "data/processed").history(
                seasons=range(2012, 2024)
            )
            if g["game_id"] not in excluded
        ),
        key=lambda g: (g["scheduled_start_utc"], g["game_id"]),
    )
    latest = cutoff_quotes(raw, games)
    boost_path = ROOT / "data/processed/gradient_boosting/predictions.jsonl"
    with boost_path.open() as stream:
        prior = {
            r["game_id"]: r["p_boost"]
            for r in map(json.loads, stream)
            if r["split"] == "train" and r["produced_by"] == "prior_seasons"
        }
    ids = [g["game_id"] for g in games]
    assignment = json.loads((ROOT / "results/report_forecasts.json").read_bytes())[
        "assignment"
    ]
    with np.load(inputs_path) as a:
        np.testing.assert_array_equal(
            a["train_mask"], [assignment.get(i) == "train" for i in ids]
        )
        np.testing.assert_array_equal(
            a["train_y"], [g["home_score"] > g["away_score"] for g in games]
        )
        mask = a["train_mask"]
        paired_prior = a["train_prior"]
    market = np.array(
        [latest[i]["probability"] if i in latest else np.nan for i in ids],
        dtype=np.float32,
    )
    boosting = np.array([prior.get(i, np.nan) for i in ids], dtype=np.float32)
    boosting[mask] = paired_prior
    common = np.isfinite(market) & np.isfinite(boosting)
    np.savez_compressed(
        directory / "priors.npz",
        inputs_sha256=hashlib.sha256(inputs_path.read_bytes()).hexdigest(),
        game_ids=ids,
        market=market,
        boosting=boosting,
    )
    meta = dict(
        source=SOURCE,
        raw_csv_sha256=hashlib.sha256(gzip.open(raw, "rb").read()).hexdigest(),
        inputs_sha256=hashlib.sha256(inputs_path.read_bytes()).hexdigest(),
        games=len(ids),
        paired=int(mask.sum()),
        priced=int(np.isfinite(market).sum()),
        paired_priced=int(np.isfinite(market[mask]).sum()),
        matched=int(common.sum()),
        paired_matched=int(common[mask].sum()),
    )
    with gzip.open(directory / "quotes.jsonl.gz", "wt") as f:
        for i in ids:
            if i in latest:
                f.write(json.dumps(latest[i], default=lambda dt: dt.isoformat()) + "\n")
    (directory / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def prepare_refit_prices(raw, scoring, output):
    games = sorted(
        Dataset(ROOT, ROOT / "data/processed").history(seasons=[2024, 2025]),
        key=lambda g: (g["scheduled_start_utc"], g["game_id"]),
    )
    ids = [g["game_id"] for g in games]
    if ids != [g["id"] for g in json.loads(scoring.read_bytes())["dev"]]:
        raise ValueError("DEV schedule ordering differs from the forecasting inputs")
    quotes = cutoff_quotes(raw, games)
    np.save(output, np.array([quotes[i]["probability"] if i in quotes else np.nan for i in ids], dtype=np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "inputs", "directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--refit-scoring", type=Path, help="Also align DEV markets for the final refit")
    args = parser.parse_args()
    print(prepare(args.raw, args.inputs, args.directory))
    if args.refit_scoring:
        prepare_refit_prices(args.raw, args.refit_scoring, args.directory / "dev_market.npy")
