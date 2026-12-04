"""Train the statistics forecaster, then fine-tune it to use optional report vectors."""

import argparse
import copy
import json
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn


class Forecaster(nn.Module):
    def __init__(self, widths=(128, 32)):
        super().__init__()
        first, second = widths
        self.statistics = nn.Sequential(
            nn.Linear(252, first),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(first, second),
            nn.ReLU(),
        )
        self.output = nn.Linear(second, 1)
        self.condition = nn.Sequential(nn.Linear(252, 8), nn.Tanh(), nn.Linear(8, 2 * second))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    def forward(self, stats, reports=None):
        hidden = self.statistics(stats)
        if reports is not None:
            scale, shift = self.condition(reports).chunk(2, dim=1)
            hidden = hidden * (1 + scale) + shift
        return self.output(hidden).flatten().sigmoid()


def predict(model, stats, reports=None):
    model.eval()
    with torch.no_grad():
        return model(stats, reports).numpy()


def statistics_epochs(model, stats, outcomes, epochs=16):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(outcomes)).split(256):
            optimizer.zero_grad()
            (model(stats[batch]) - outcomes[batch]).square().mean().backward()
            optimizer.step()
        yield epoch


def statistics_curve(inputs, dev_labels):
    scaler = StandardScaler().fit(inputs["train_x"])
    features = [
        torch.tensor(np.nan_to_num(scaler.transform(inputs[k + "_x"])), dtype=torch.float32)
        for k in ("train", "dev")
    ]
    labels = [inputs["train_y"], dev_labels]
    sums = [np.zeros((16, len(y)), dtype=np.float64) for y in labels]
    for seed in range(230, 235):
        torch.manual_seed(seed)
        model = Forecaster()
        for epoch in statistics_epochs(model, features[0], torch.from_numpy(labels[0])):
            for total, stats in zip(sums, features):
                total[epoch - 1] += predict(model, stats)
    return {
        k: np.mean((total / 5 - y) ** 2, axis=1).tolist()
        for k, total, y in zip(("train", "dev"), sums, labels)
    }


def fine_tune_reports(model, stats, reports, target, learning_rate, anchor_penalty=0.0, weights=None):
    model.statistics.requires_grad_(False)
    model.output.requires_grad_(False)
    model.eval()  # Keep dropout in the frozen statistics network disabled.
    optimizer = torch.optim.AdamW(
        model.condition.parameters(), lr=learning_rate, weight_decay=0.01
    )
    baseline = model(stats).detach() if anchor_penalty else None
    while True:
        optimizer.zero_grad()
        forecast = model(stats, reports)
        errors = (forecast - target).square()
        loss = errors.mean() if weights is None else (weights * errors).sum() / weights.sum()
        if baseline is not None:
            loss = loss + anchor_penalty * (forecast - baseline).square().mean()
        loss.backward()
        optimizer.step()
        yield model


def train(
    inputs, dev_labels, checkpoint_path, pretrained_checkpoint=None, dev_only=False, epochs=16,
    *, smoothing=0.3, report_components=252, anchor_penalty=0.0, widths=(128, 32), supervision=None, fixed_adapter=None, report_weights=None
):
    if not 0 <= smoothing <= 1 or not 1 <= report_components <= 252 or not anchor_penalty >= 0:
        raise ValueError("Invalid adapter training settings")
    ss = StandardScaler().fit(inputs["train_x"])
    pca_width = min(252, len(inputs["train_v"]) - 1)
    if report_components > pca_width:
        raise ValueError("Too few training reports for the requested PCA components")
    pca = PCA(n_components=pca_width, svd_solver="full").fit(inputs["train_v"].astype(float))
    rs = StandardScaler().fit(pca.transform(inputs["train_v"].astype(float)))
    x, v, mask = {}, {}, {}
    splits = ("train", "dev") if dev_only else ("train", "dev", "test")
    if fixed_adapter is not None:
        splits = ("train", "test")
    for k in splits:
        x[k] = torch.tensor(
            np.nan_to_num(ss.transform(inputs[k + "_x"])), dtype=torch.float32
        )
        v[k] = torch.tensor(
            rs.transform(pca.transform(inputs[k + "_v"].astype(float))),
            dtype=torch.float32,
        )
        v[k][:, report_components:] = 0
        if pca_width < 252:
            v[k] = nn.functional.pad(v[k], (0, 252 - pca_width))
        mask[k] = inputs[k + "_mask"]
    y = torch.from_numpy(inputs["train_y"])
    paired = x["train"][mask["train"]]
    statistics_target = y
    if supervision is not None:
        if pretrained_checkpoint is not None:
            raise ValueError("Both-stage supervision requires a new statistics fit")
        statistics_target = torch.as_tensor(supervision, dtype=y.dtype)
        if statistics_target.shape != y.shape or not torch.all((statistics_target >= 0) & (statistics_target <= 1)):
            raise ValueError("Expected one bounded training target per game")
        target = statistics_target[mask["train"]]
    else:
        target = (1 - smoothing) * y[mask["train"]] + smoothing * torch.from_numpy(inputs["train_prior"])
    weights = None
    if report_weights is not None:
        weights = torch.as_tensor(report_weights, dtype=target.dtype)
        if weights.shape != target.shape or not torch.all(torch.isfinite(weights) & (weights > 0)):
            raise ValueError("Expected a positive finite weight for every paired TRAIN game")
    originals = []
    saved = None
    if pretrained_checkpoint is not None:
        saved = torch.load(pretrained_checkpoint, weights_only=True, map_location="cpu")
        if saved["seeds"] != list(range(230, 235)):
            raise ValueError("Unexpected pretrained ensemble seeds")
        np.testing.assert_array_equal(saved["statistics_mean"].numpy(), ss.mean_)
        np.testing.assert_array_equal(saved["statistics_scale"].numpy(), ss.scale_)

    for index, seed in enumerate(range(230, 235)):
        torch.manual_seed(seed)
        model = Forecaster(widths)
        if saved is None:
            for _ in statistics_epochs(model, x["train"], statistics_target, epochs):
                pass
        else:
            model.load_state_dict(saved["pretrained"][index])
        originals.append(copy.deepcopy(model))

    def ensemble(models, stats, reports=None):
        return np.mean(
            [predict(m, stats, reports) for m in models], axis=0, dtype=np.float64
        )

    curves = {}
    if fixed_adapter is not None:
        selected, selected_rate = fixed_adapter
        winner = copy.deepcopy(originals)
        for model in winner:
            updates = fine_tune_reports(model, paired, v["train"], target, selected_rate, anchor_penalty, weights)
            for _ in range(selected):
                next(updates)
    else:
        best = float("inf")
        for rate in (0.0001, 0.001):
            models = copy.deepcopy(originals)
            updates = [
                fine_tune_reports(m, paired, v["train"], target, rate, anchor_penalty, weights) for m in models
            ]
            curve = []
            while True:
                train_probs = ensemble(models, paired, v["train"])
                dev_probs = ensemble(models, x["dev"][mask["dev"]], v["dev"])
                tr = float(np.mean((train_probs - y[mask["train"]].numpy()) ** 2))
                dv = float(np.mean((dev_probs - dev_labels[mask["dev"]]) ** 2))
                if not np.isfinite([tr, dv]).all():
                    raise ValueError("Nonfinite learning curve")
                curve.append([len(curve), tr, dv])
                if dv < best:
                    best, selected, selected_rate = dv, len(curve) - 1, rate
                    winner = copy.deepcopy(models)
                if len(curve) > 1 and dv > curve[-2][2]:
                    break
                for update in updates:
                    next(update)
            curves[rate] = curve
    results = {}
    for k in splits:
        off = ensemble(winner, x[k])
        on = off.copy()
        on[mask[k]] = ensemble(winner, x[k][mask[k]], v[k])
        pretrained = ensemble(originals, x[k])
        np.testing.assert_array_equal(off, pretrained)
        results[k] = {
            "pretrained": pretrained.tolist(),
            "reports_off": off.tolist(),
            "available_reports": on.tolist(),
        }
    # Persist both stages so report ablations can share the exact pretrained weights.
    torch.save(
        {
            "statistics_mean": torch.from_numpy(ss.mean_),
            "statistics_scale": torch.from_numpy(ss.scale_),
            "pca_mean": torch.from_numpy(pca.mean_),
            "pca_components": torch.from_numpy(pca.components_),
            "report_mean": torch.from_numpy(rs.mean_),
            "report_scale": torch.from_numpy(rs.scale_),
            "pretrained": [m.state_dict() for m in originals],
            "fine_tuned": [m.state_dict() for m in winner],
            "seeds": list(range(230, 235)),
            "widths": list(widths),
            "report_components": report_components,
            "smoothing": smoothing,
            "anchor_penalty": anchor_penalty,
            "updates": selected,
            "learning_rate": selected_rate,
        },
        checkpoint_path,
    )
    return {
        "selected_updates": selected,
        "selected_learning_rate": selected_rate,
        "paired_dev_curve": curves,
        "predictions": results,
    }


def refit_market(inputs, dev_labels, priors, dev_market, checkpoint, updates, rate):
    merged = {k: inputs[k] for k in ("test_x", "test_mask", "test_v")}
    for key in ("x", "mask", "v"):
        merged["train_" + key] = np.concatenate([inputs["train_" + key], inputs["dev_" + key]])
    outcomes = np.concatenate([inputs["train_y"], dev_labels.astype(np.float32)])
    merged["train_y"] = outcomes
    market = np.concatenate([priors["market"], dev_market])
    matched = np.isfinite(market) & np.r_[np.isfinite(priors["boosting"]), np.ones(len(dev_market), bool)]
    target = outcomes.copy()
    target[matched] = 0.7 * outcomes[matched] + 0.3 * market[matched]
    result = train(merged, None, checkpoint, epochs=2, widths=(64, 16), report_components=128,
                   supervision=target, fixed_adapter=(updates, rate))
    state = torch.load(checkpoint, weights_only=True)
    state["supervision"] = "market"
    torch.save(state, checkpoint)
    return result["predictions"]


def compare_market_targets(inputs, dev_labels, priors, checkpoint):
    outcomes = inputs["train_y"]
    matched = np.isfinite(priors["market"]) & np.isfinite(priors["boosting"])
    results = {}
    best = float("inf")
    with tempfile.TemporaryDirectory(dir=checkpoint.parent) as directory:
        candidate = Path(directory) / "candidate.pt"
        for name in ("outcome", "boosting", "market"):
            target = outcomes.copy()
            if name != "outcome":
                target[matched] = 0.7 * outcomes[matched] + 0.3 * priors[name][matched]
            run = train(inputs, dev_labels, candidate, dev_only=True, epochs=2,
                        widths=(64, 16), report_components=128, supervision=target,
                        smoothing=0.0 if name == "outcome" else 0.3)
            metrics = {}
            for split, labels in (("train", outcomes), ("dev", dev_labels)):
                predictions = run["predictions"][split]
                for group, mask in (("all", np.ones(len(labels), dtype=bool)), ("paired", inputs[split + "_mask"])):
                    metrics[split + "_" + group] = {
                        key: float(np.mean((np.asarray(predictions[key])[mask] - labels[mask]) ** 2))
                        for key in ("reports_off", "available_reports")
                    }
            results[name] = dict(metrics=metrics, updates=run["selected_updates"], rate=run["selected_learning_rate"],
                                 dev_probabilities=run["predictions"]["dev"]["available_reports"])
            score = metrics["dev_all"]["available_reports"]
            if score < best:
                best = score
                state = torch.load(candidate, weights_only=True)
                state["supervision"] = name
                torch.save(state, checkpoint)
    return results


def prepare(directory):
    """Build the outcome-scoped AWS inputs and a separate local scoring manifest."""
    import gzip

    import run_gradient_boosting as gb

    mixed = gb.ROOT / "runs/full_forecast/mixed"
    season = gb.ROOT / "runs/season_2026_27"
    supplement = gb.ROOT / "data/supplements/recent_notes"
    config = json.loads(gb.CONFIG_PATH.read_bytes())
    history = gb.load_verified_history(config)
    boxes, _ = gb.load_box_scores(config)
    rows, labels, excluded = gb.prepare_examples(
        history, boxes, dict(config, min_previous_games=0, min_box_score_games=0)
    )
    if excluded:
        raise ValueError("Unexpected exclusions with opener coverage enabled")
    meta = json.loads((mixed / "boosting/inputs.json").read_bytes())
    rows.extend(
        json.loads(
            gzip.decompress((supplement / "pregame_features.json.gz").read_bytes())
        )
    )
    outcomes = {r["game_id"]: r["home_win"] for r in labels}
    with (supplement / "outcomes.jsonl").open() as stream:
        outcomes.update({r["game_id"]: r["home_win"] for r in map(json.loads, stream)})
    vectors = {}
    for path in (
        mixed / "reports/report_vectors.npz",
        season / "reports/report_vectors.npz",
    ):
        with np.load(path, allow_pickle=False) as archive:
            vectors.update(zip(archive["game_ids"], archive["embeddings"], strict=True))
    priors = json.loads((mixed / "boosting/predictions.json").read_bytes())
    prior = {r["game_id"]: r["p_boost"] for r in priors["predictions"]}
    data, scoring = {}, {}
    for k, years in (
        ("train", range(2012, 2024)),
        ("dev", (2024, 2025)),
        ("test", (2026,)),
    ):
        group = [r for r in rows if r["season"] in years]
        ids = [r["game_id"] for r in group]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate game ID")
        mask = np.array([g in vectors for g in ids])
        data[k + "_mask"] = mask
        data[k + "_x"] = np.array(
            [[r["features"][f] for f in gb.FEATURE_NAMES] for r in group],
            dtype=np.float32,
        )
        data[k + "_v"] = np.stack(
            [vectors[g] for g, paired in zip(ids, mask) if paired]
        ).astype(np.float32)
        if k == "train":
            data["train_ids"] = np.array(ids)
            data["train_y"] = np.array([outcomes[g] for g in ids], dtype=np.float32)
            data["train_prior"] = np.array(
                [prior[g] for g, paired in zip(ids, mask) if paired], dtype=np.float32
            )
        else:
            scoring[k] = [
                {
                    "id": g,
                    "date": r["game_date_et"],
                    "year": r["season"],
                    "home_win": outcomes[g],
                    "reports": bool(paired),
                }
                for r, g, paired in zip(group, ids, mask)
            ]
    booster = gb.fit(config, meta["candidate"], data["train_x"], data["train_y"])
    data["train_boost"] = booster.predict_proba(data["train_x"])[:, 1]
    for k, games in scoring.items():
        for game, probability in zip(
            games, booster.predict_proba(data[k + "_x"])[:, 1], strict=True
        ):
            game["boost"] = float(probability)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "inputs.npz", **data)
    (directory / "dev_labels.json").write_text(
        json.dumps([r["home_win"] for r in scoring["dev"]])
    )
    (directory / "scoring.json").write_text(json.dumps(scoring))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("directory", type=Path)
    curve = commands.add_parser("statistics-curve")
    curve.add_argument("inputs", type=Path)
    curve.add_argument("dev_labels", type=Path)
    curve.add_argument("output", type=Path)
    comparison = commands.add_parser("compare-market-targets")
    for field in ("inputs", "dev_labels", "priors", "output", "checkpoint"):
        comparison.add_argument(field, type=Path)
    weighted = commands.add_parser("fit-market-weighted")
    for field in ("inputs", "dev_labels", "priors", "cohort", "output", "checkpoint"):
        weighted.add_argument(field, type=Path)
    weighted.add_argument("--report-selection", type=Path, help="Boolean selection within each split’s ordered report pairs")
    weighted.add_argument("--mixed-weight", type=float, required=True)
    refit = commands.add_parser("refit-market")
    for field in ("inputs", "dev_labels", "priors", "dev_market", "output", "checkpoint"):
        refit.add_argument(field, type=Path)
    refit.add_argument("--updates", type=int, required=True)
    refit.add_argument("--rate", type=float, required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("inputs", type=Path)
    fit.add_argument("dev_labels", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        help="Reuse the original statistics ensemble",
    )
    fit.add_argument("--widths", type=int, nargs=2, default=(128, 32), metavar=("FIRST", "SECOND"))
    fit.add_argument("--smoothing", type=float, default=0.3)
    fit.add_argument("--report-components", type=int, choices=range(1, 253), default=252)
    fit.add_argument("--anchor-penalty", type=float, default=0.0)
    fit.add_argument("--epochs", type=int, choices=range(1, 17), default=16)
    fit.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory)
        raise SystemExit(0)
    with np.load(args.inputs, allow_pickle=False) as data:
        dev_labels = np.array(json.loads(args.dev_labels.read_bytes()))
        if args.command in ("compare-market-targets", "refit-market", "fit-market-weighted"):
            with np.load(args.priors, allow_pickle=False) as priors:
                if str(priors["inputs_sha256"]) != hashlib.sha256(args.inputs.read_bytes()).hexdigest():
                    raise ValueError("Historical prices belong to a different input bundle")
                if args.command == "fit-market-weighted":
                    np.testing.assert_array_equal(priors["game_ids"], data["train_ids"])
                    if args.report_selection:
                        selection = json.loads(args.report_selection.read_bytes())
                        if selection["inputs_sha256"] != str(priors["inputs_sha256"]):
                            raise ValueError("Report selection belongs to different games")
                        data = dict(data)
                        for split in ("train", "dev", "test"):
                            mask = data[split + "_mask"].copy()
                            keep = np.asarray(selection[split])
                            if keep.dtype != bool or keep.shape != (int(mask.sum()),):
                                raise ValueError("Expected one selection flag per report pair")
                            data[split + "_v"] = data[split + "_v"][keep]
                            mask[mask] = keep
                            data[split + "_mask"] = mask
                            if split == "train":
                                data["train_prior"] = data["train_prior"][keep]
                    formats = {r["game_id"]: r["home_format"] != r["away_format"]
                               for r in json.loads(args.cohort.read_bytes())}
                    mixed = [formats[g] for g in data["train_ids"][data["train_mask"]]]
                    target = data["train_y"].copy()
                    matched = np.isfinite(priors["market"]) & np.isfinite(priors["boosting"])
                    target[matched] = 0.7 * target[matched] + 0.3 * priors["market"][matched]
                    result = train(data, dev_labels, args.checkpoint, epochs=2, widths=(64, 16),
                                   report_components=128, supervision=target,
                                   report_weights=np.where(mixed, args.mixed_weight, 1.0))
                elif args.command == "refit-market":
                    result = refit_market(data, dev_labels, priors, np.load(args.dev_market), args.checkpoint,
                                          args.updates, args.rate)
                else:
                    result = compare_market_targets(data, dev_labels, priors, args.checkpoint)
        elif args.command == "statistics-curve":
            result = statistics_curve(data, dev_labels)
        else:
            result = train(
                data, dev_labels, args.checkpoint, args.pretrained_checkpoint, args.dev_only, args.epochs,
                smoothing=args.smoothing, report_components=args.report_components,
                anchor_penalty=args.anchor_penalty, widths=args.widths,
            )
    args.output.write_text(json.dumps(result, allow_nan=False))
