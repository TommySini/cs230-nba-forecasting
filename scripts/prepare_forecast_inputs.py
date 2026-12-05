"""Rebuild the two paper training inputs from frozen statistics, report vectors and odds."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import tarfile
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKER_SHA256 = "7ac5e25bb52696ffd08c749620d93f90908d8ef77ba1200262122e7e98c9bbee"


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
    if len(urls) != len(games):
        raise ValueError("Duplicate market URL for different games")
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


def extract_worker(archive, directory):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WORKER_SHA256:
            raise ValueError("Input archive differs from the published worker")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:gz") as tar:
            for name in ("initial.npz", "final.npz", "params.json"):
                with tar.extractfile(name) as source, (directory / name).open("wb") as dest:
                    shutil.copyfileobj(source, dest)


def prepare(output, writer, odds):
    from nba_dataset import Dataset
    from run_gradient_boosting import FEATURE_NAMES, arrays, prepare_examples

    config = json.loads((ROOT / "config/gradient_boosting.json").read_text())
    dataset = Dataset(ROOT, ROOT / config["dataset_dir"])
    history = dataset.history(seasons=range(2012, 2026))
    games, labels, exclusions = prepare_examples(
        history, dataset.box_scores(), dict(config, min_previous_games=0, min_box_score_games=0)
    )
    if exclusions:
        raise ValueError("Unexpected exclusions from the full-game forecast cohort")
    x, y = arrays(games, labels)
    x, y = x.astype(np.float32), y.astype(np.float32)
    ids = np.array([game["game_id"] for game in games])
    seasons = np.array([game["season"] for game in games])
    dates = np.array([game["game_date_et"] for game in games])
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated game ID")
    with np.load(writer / "reports/report_vectors.npz") as archive:
        vectors = dict(zip(archive["game_ids"], archive["embeddings"], strict=True))
        if len(vectors) != len(archive["game_ids"]):
            raise ValueError("Duplicate report embeddings")
    formats = {r["game_id"]: r for r in json.loads((writer / "report_cohort.json").read_bytes())}
    paired = np.isin(ids, list(vectors))
    if set(vectors) != set(ids[paired]) or set(vectors) != set(formats):
        raise ValueError("Unmatched report, format or game identifier")
    v = np.array([vectors[k] for k in ids[paired]], dtype=np.float32)
    weights = np.array([1.25 if formats[k]["home_format"] != formats[k]["away_format"] else 1.0
                        for k in ids[paired]])
    quotes = cutoff_quotes(odds, history)
    market = np.array([quotes[k]["probability"] if k in quotes else np.nan for k in ids], dtype=np.float32)
    prior_ids = {r["game_id"] for r in dataset.predictions()
                 if r["split"] == "train" and r["produced_by"] == "prior_seasons"}
    # The original pre-2024 comparison required a matched boosting prior, with
    # additional matched priors for every paired game. Later seasons used all quotes.
    eligible = np.isfinite(market) & ((seasons >= 2024) | paired | np.isin(ids, list(prior_ids)))
    target = np.where(eligible, .7 * y + .3 * market, y).astype(np.float32)
    first = seasons < 2023
    later = dates > "2025-01-15"
    dev = ~first & ~later
    phase = np.digitize(x[:, [FEATURE_NAMES.index(side + "_previous_games")
                               for side in ("home", "away")]].mean(axis=1), [27, 54])
    counts = [(int(g.sum()), int(paired[g].sum())) for g in (first, dev, later)]
    if counts != [(13208, 248), (1794, 105), (1819, 43)]:
        raise ValueError(f"Published split membership changed: {counts}")
    for name, fit, evaluate in [("initial", first, dev), ("final", ~later, later)]:
        bundle = dict(train_y=y[fit], target=target[fit], weights=weights[fit[paired]])
        for key, group in [("train", fit), ("test", evaluate)]:
            bundle[key + "_x"] = x[group]
            bundle[key + "_mask"] = paired[group]
            bundle[key + "_v"] = v[group[paired]]
        np.savez_compressed(output / (name + ".npz"), **bundle)
    params = dict(**config["model_parameters"], max_depth=2, n_estimators=200, random_state=config["seed"])
    (output / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    with (output / "games.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "date", "season", "split", "home_win", "with_reports", "phase"])
        splits = np.select([first, dev], ["train", "dev"], default="test")
        w.writerows(zip(ids, dates, seasons, splits, y.astype(int), paired.astype(int), phase, strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--writer", type=Path, default=ROOT / "runs/writer")
    parser.add_argument("--odds", type=Path, default=ROOT / "data/supplements/historical_moneylines/game_odds.csv.gz")
    parser.add_argument("--archive", type=Path, help="Install the three hash-verified worker inputs from a local archive")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "inputs"
        staged.mkdir()
        if args.archive:
            extract_worker(args.archive, staged)
        else:
            prepare(staged, args.writer, args.odds)
        staged.rename(args.output)
