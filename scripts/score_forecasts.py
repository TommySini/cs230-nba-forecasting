"""Score the published NBA forecasts or replacement probabilities from the CPU runner."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/report_forecasts.json"
GAMES = ROOT / "results/game_forecasts.csv.gz"
SPLITS = ("train", "dev", "test")


def forecast_row(label, group, y, forecasts):
    return [label, int(group.sum()), *(((forecasts[group] - y[group, None]) ** 2).mean(axis=0).tolist())]


def score(games, temperatures, replacement=None):
    ids = {g["game_id"] for g in games}
    splits = np.array([g["split"] for g in games])
    if len(games) != len(ids) or set(splits) != set(SPLITS):
        raise ValueError("Duplicate game IDs or invalid splits")
    rows, by_season, intervals = [], [], {}
    for split in SPLITS:
        records = [g for g in games if g["split"] == split]
        y = np.array([int(g["home_win"]) for g in records])
        phase = np.array([int(g["phase"]) for g in records])
        paired = np.array([int(g["with_reports"]) for g in records])
        if not (np.isin(y, [0, 1]).all() and np.isin(paired, [0, 1]).all() and np.isin(phase, [0, 1, 2]).all()):
            raise ValueError(f"Invalid outcome, report mask or phase in {split}")
        paired = paired.astype(bool)
        raw = (np.column_stack([replacement[f"{split}_{name}"] for name in ("off", "on", "gb")])
               if replacement is not None else
               np.array([[float(g[k]) for k in ("statistics", "statistics_reports", "boosting")] for g in records]))
        if raw.shape != (len(y), 3) or not np.all((raw >= 0) & (raw <= 1)):
            raise ValueError(f"Expected three bounded forecasts per {split} game")
        if not np.array_equal(raw[~paired, 0], raw[~paired, 1]):
            raise ValueError("Unpaired games must have identical neural forecasts")
        off, on, boost = raw.T
        # This form of temperature scaling also handles exact zero and one.
        exponent = 1 / np.array(temperatures)[phase, None]
        powers = raw[:, :2] ** exponent
        phase_off, phase_on = (powers / (powers + (1 - raw[:, :2]) ** exponent)).T
        forecasts = np.stack([off, phase_off, on, phase_on, boost], axis=1)
        rows.extend([forecast_row(split.upper() + " all", np.ones(len(y), bool), y, forecasts),
                     forecast_row(split.upper() + " with reports", paired, y, forecasts)])
        if split == "test":
            seasons = np.array([int(g["season"]) for g in records])
            for season in np.unique(seasons[paired]):
                by_season.append(forecast_row(f"{season}–{str(season + 1)[-2:]}",
                                               paired & (seasons == season), y, forecasts))
            dates = np.array([r["date"] for r in records])[paired]
            _, ix = np.unique(dates, return_inverse=True)
            counts = np.bincount(ix)
            draws = np.random.default_rng(230).integers(len(counts), size=(10000, len(counts)))
            for label, a, b in [("reports_minus_statistics_raw", on, off),
                                ("reports_minus_statistics_phase", phase_on, phase_off),
                                ("phase_minus_raw_reports", phase_on, on)]:
                delta = ((a - y) ** 2 - (b - y) ** 2)[paired]
                totals = np.bincount(ix, weights=delta)
                boot = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
                intervals[label] = np.quantile(boot, [.025, .975]).tolist()
    return dict(rows=rows, report_games_by_test_season=by_season, paired_date_bootstrap95=intervals)


def verify_reference(scores, published):
    for key in ("rows", "report_games_by_test_season"):
        for actual, expected in zip(scores[key], published[key], strict=True):
            if actual[:2] != expected[:2]:
                raise ValueError(f"Published cohort differs: {actual[:2]}")
            np.testing.assert_allclose(actual[2:], expected[2:], rtol=0, atol=1e-12)
    for key, actual in scores["paired_date_bootstrap95"].items():
        np.testing.assert_allclose(actual, published["paired_date_bootstrap95"][key], rtol=0, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Optional replacement NPZ in published game order")
    args = parser.parse_args()
    published = json.loads(RESULTS.read_bytes())["report_conditioned_network"]["halfseason_test"]
    if hashlib.sha256(GAMES.read_bytes()).hexdigest() != published["per_game_reference"]["sha256"]:
        raise ValueError("Forecast reference checksum differs from the result record")
    with gzip.open(GAMES, "rt", newline="") as f:
        games = list(csv.DictReader(f))
    if args.predictions:
        with np.load(args.predictions) as p:
            scores = score(games, published["temperatures"], p)
    else:
        scores = score(games, published["temperatures"])
        verify_reference(scores, published)
    print(json.dumps({"columns": published["columns"], **scores}, indent=2))


if __name__ == "__main__":
    main()
