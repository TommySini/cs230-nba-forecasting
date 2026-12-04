"""Rebuild the boosting inputs from sources; verify splits, prior-only lineage, models, predictions and metrics."""
import argparse
import json
from pathlib import Path
import warnings

import joblib
import numpy as np

from run_gradient_boosting import (CONFIG_PATH, FEATURE_NAMES, REPORT_DIR, ROOT, SIDES, SPLITS, arrays,
                                   evaluate, load_box_scores, load_verified_history, predict, prepare_examples,
                                   score_predictions, season_splits, sha256)


def validate_report_priors(directory):
    """Check the separate report fit without opening any held-out outcomes."""
    import pyarrow.parquet as pq
    directory = Path(directory)
    metadata = json.loads((directory / "inputs.json").read_text())
    result = json.loads((directory / "predictions.json").read_text())
    config = json.loads(CONFIG_PATH.read_text())
    assert metadata["config"] == config, "Boosting config changed"
    assert result["inputs_sha256"] == metadata["inputs_sha256"] == sha256(directory / "inputs.npz")
    assert result["models_sha256"] == sha256(directory / "models.joblib")
    assert metadata["baseline_metrics_sha256"] == sha256(REPORT_DIR / "metrics.json")
    baseline = json.loads((REPORT_DIR / "metrics.json").read_text())
    assert metadata["candidate"] == config["candidates"][baseline["selected_candidate_index"]]
    cohort = metadata["cohort"]
    import hashlib
    digest = hashlib.sha256("".join(f"{r['game_id']} {r['split']}\n" for r in cohort).encode()).hexdigest()
    assert digest == metadata["cohort_sha256"] == result["cohort_sha256"] == \
        "90c38fdc4a09fc6280ec102519fbd792c1ae82cb69edfbeef24d9c4d90ba15fc"
    data = ROOT / config["dataset_dir"]
    manifest = json.loads((data / "manifest.json").read_text())
    for name, digest in metadata["source_table_sha256"].items():
        assert digest == sha256(data / manifest["tables"][name]["file"])
    games = pq.read_table(data / manifest["tables"]["games"]["file"],
                          columns=["game_id", "split", "season", "feature_eligible"]).to_pylist()
    catalog = {r["game_id"]: r for r in games}
    heldout = {r["game_id"] for r in cohort if r["split"] != "train"}
    expected_train = {r["game_id"] for r in games
                      if r["split"] == "train" and r["feature_eligible"] and r["game_id"] not in heldout}
    with np.load(directory / "inputs.npz", allow_pickle=False) as saved:
        ids, seasons = saved["train_ids"], saved["train_seasons"]
        assert set(ids) == expected_train and len(ids) == len(expected_train)
        assert seasons.tolist() == [catalog[g]["season"] for g in ids]
        labels = pq.read_table(data / manifest["tables"]["labels_train"]["file"],
                              columns=["game_id", "home_win"], filters=[("game_id", "in", ids.tolist())]).to_pylist()
        labels = {r["game_id"]: r["home_win"] for r in labels}
        np.testing.assert_array_equal(saved["train_y"], [labels[g] for g in ids])
        features = {r["game_id"]: r for r in pq.read_table(
            data / manifest["tables"]["features"]["file"]).to_pylist()}
        for group in ("train", "target"):
            expected = np.array([[features[g][name] for name in FEATURE_NAMES] for g in saved[group + "_ids"]], dtype=float)
            np.testing.assert_array_equal(saved[group + "_x"], expected)
        target_ids = saved["target_ids"].tolist()
        assert target_ids == [r["game_id"] for r in cohort] == [r["game_id"] for r in result["predictions"]]
        assert [r['split'] for r in result['predictions']] == [r['split'] for r in cohort]
        assert saved["target_seasons"].tolist() == [catalog[g]["season"] for g in target_ids]
        cutoffs = np.minimum(saved["target_seasons"], seasons.max() + 1)
        assert [r['fit_before_season'] for r in result['predictions']] == cutoffs.tolist()
        models = joblib.load(directory / "models.joblib")
        assert set(models) == set(cutoffs.tolist())
        settings = {**config["model_parameters"], **metadata["candidate"], "random_state": config["seed"]}
        for cutoff, entry in models.items():
            train, target = seasons < cutoff, cutoffs == cutoff
            assert entry["fit_game_ids"] == ids[train].tolist()
            model = entry["model"]
            assert all(model.named_steps["model"].get_params()[k] == v for k, v in settings.items())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                medians = np.nan_to_num(np.nanmedian(saved["train_x"][train], axis=0), nan=0)
            np.testing.assert_array_equal(model.named_steps["imputer"].statistics_, medians)
            np.testing.assert_allclose(model.predict_proba(saved["target_x"][target])[:, 1],
                [r["p_boost"] for r, keep in zip(result["predictions"], target) if keep], rtol=0, atol=1e-14)
    print(f"PASS: {len(ids)} permissible TRAIN rows; {len(models)} chronological fits; "
          f"{len(target_ids)} report priors reproduce; no held-out outcomes opened.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--report-priors", type=Path, help="validate the isolated report-cohort booster")
    args = parser.parse_args()
    if args.report_priors:
        validate_report_priors(args.report_priors)
        return
    from nba_dataset import Dataset
    dataset = Dataset(ROOT, args.dataset)
    dataset.verify()
    config = json.loads(CONFIG_PATH.read_text())
    config["dataset_dir"] = str(args.dataset.resolve())
    results = json.loads((REPORT_DIR / "metrics.json").read_text())
    imported = "dataset_id" not in results
    if imported:
        original = dataset.manifest["legacy_records"]["reports/gradient_boosting/metrics.json"]
        assert results == original, "Preserved boosting result changed"
    else:
        assert results["dataset_id"] == dataset.manifest["dataset_id"], "Training dataset changed"
        for name, expected in results["source_sha256"].items():
            assert sha256(ROOT / name) == expected, f"Training source changed: {name}"
    for name in ("seed", "split_seasons", "cutoff_minutes", "min_previous_games", "min_box_score_games",
                 "selection_metric", "model_parameters", "candidates"):
        assert results["config"][name] == config[name], f"Model protocol changed: {name}"
    history = load_verified_history(config)
    box_records, box_manifest = load_box_scores(config)
    inputs, labels, excluded = dataset.inputs(), dataset.labels(SPLITS), dataset.excluded()
    assert (inputs, labels, excluded) == prepare_examples(history, box_records, config), "Saved rows do not rebuild from sources"
    by_id, season_split = {g["game_id"]: g for g in history}, season_splits(config)
    for row in inputs:
        assert row["split"] == season_split[row["season"]] and set(row["features"]) == set(FEATURE_NAMES)
        assert not {"home_win", "home_score", "away_score"} & set(row)
        for side in SIDES:
            assert set(row["missing_box_score_game_ids"][side]) <= set(row["prior_game_ids"][side])
            for prior in row["prior_game_ids"][side]:
                assert by_id[prior]["season"] == row["season"] and by_id[prior]["game_date_et"] < row["game_date_et"]
    dates = {name: [r["game_date_et"] for r in inputs if r["split"] == name] for name in SPLITS}
    assert max(dates["train"]) < min(dates["dev"]) and max(dates["dev"]) < min(dates["test"])

    x, y = arrays(inputs, labels)
    splits, seasons = np.array([r["split"] for r in inputs]), np.array([r["season"] for r in inputs])
    ids, train = np.array([r["game_id"] for r in inputs]), splits == "train"
    model_path = args.dataset / "exports/data/models/gradient_boosting/model.joblib"
    if not model_path.exists():
        model_path = ROOT / "data/models/gradient_boosting/model.joblib"
    model_key = "data/processed/gradient_boosting/model.joblib" if imported else "data/models/gradient_boosting/model.joblib"
    assert sha256(model_path) == results["artifact_sha256"][model_key], "Saved model hash changed"
    bundle = joblib.load(model_path)  # Only this locally generated, hash-checked artifact.
    best = min(results["dev_candidates"], key=lambda r: (r["brier"], r["candidate_index"]))["candidate_index"]
    settings = {**config["model_parameters"], **config["candidates"][best], "random_state": config["seed"]}
    assert bundle["candidate_index"] == results["selected_candidate_index"] == best
    assert bundle["settings"] == results["selected_parameters"] == settings
    assert bundle["feature_names"] == list(FEATURE_NAMES) == results["feature_names"]
    dev = splits == "dev"
    dev_score = score_predictions(y[dev], bundle["final"]["model"].predict_proba(x[dev])[:, 1])
    assert dev_score == {k: results["dev_candidates"][best][k] for k in dev_score}, "Selected model's DEV score differs"
    assert bundle["final"]["fit_game_ids"] == ids[train].tolist()
    assert bundle["final"]["selection_game_ids"] == ids[splits == "dev"].tolist()
    assert sorted(bundle["prior_seasons"]) == sorted(set(seasons[train].tolist()))[1:]
    fits = [(bundle["final"], train)]
    for season, entry in bundle["prior_seasons"].items():
        assert entry["fit_game_ids"] == ids[train & (seasons < season)].tolist(), f"Season {season} fit membership"
        fits.append((entry, train & (seasons < season)))
    for entry, mask in fits:
        model = entry["model"]
        assert all(model.named_steps["model"].get_params()[k] == v for k, v in settings.items())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.nan_to_num(np.nanmedian(x[mask], axis=0), nan=0)
        np.testing.assert_array_equal(model.named_steps["imputer"].statistics_, medians)

    p, produced = predict(bundle["final"]["model"], {s: e["model"] for s, e in bundle["prior_seasons"].items()}, x, splits, seasons)
    saved = dataset.predictions("gradient_boosting")
    kept = [i for i in range(len(inputs)) if produced[i] is not None]
    assert [r["game_id"] for r in saved] == ids[kept].tolist(), "Every eligible game needs one prediction row"
    for i, row in zip(kept, saved):
        assert set(row) == {"game_id", "season", "game_date_et", "split", "p_boost", "produced_by"}
        assert (row["season"], row["game_date_et"], row["split"], row["produced_by"]) == (
            inputs[i]["season"], inputs[i]["game_date_et"], inputs[i]["split"], produced[i])
    np.testing.assert_allclose([r["p_boost"] for r in saved], p[kept], rtol=0, atol=1e-15)
    assert len(kept) == len(inputs) - results["train_games_without_forecast"]
    home_rate, evaluation, by_season = evaluate(p, y, splits, seasons, np.array([r["game_date_et"] for r in inputs]), config)
    assert home_rate == results["train_home_win_rate"] and evaluation == results["evaluation"] and by_season == results["train_forecasts"]
    print(f"PASS: {len(inputs)} rebuilt prior-only rows ({len(excluded)} exclusions); TRAIN/DEV/TEST chronological; "
          f"final model fitted on {train.sum()} TRAIN games only, {len(bundle['prior_seasons'])} TRAIN-season models fitted on "
          f"earlier seasons only; {len(saved)} predictions and all metrics reproduce.")


if __name__ == "__main__":
    main()
