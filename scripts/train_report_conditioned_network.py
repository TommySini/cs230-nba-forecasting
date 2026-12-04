"""Train the statistics forecaster, then fine-tune it to use optional report vectors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from torch import nn


class Forecaster(nn.Module):
    def __init__(self, widths=(64, 16)):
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


def statistics_epochs(model, stats, outcomes, epochs=2):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(outcomes)).split(256):
            optimizer.zero_grad()
            (model(stats[batch]) - outcomes[batch]).square().mean().backward()
            optimizer.step()
        yield epoch


def fine_tune_reports(model, stats, reports, target, learning_rate, weights=None):
    model.statistics.requires_grad_(False)
    model.output.requires_grad_(False)
    model.eval()  # Keep dropout in the frozen statistics network disabled.
    optimizer = torch.optim.AdamW(
        model.condition.parameters(), lr=learning_rate, weight_decay=0.01
    )
    while True:
        optimizer.zero_grad()
        forecast = model(stats, reports)
        errors = (forecast - target).square()
        loss = errors.mean() if weights is None else (weights * errors).sum() / weights.sum()
        loss.backward()
        optimizer.step()
        yield model


def fit_forecasts(inputs, boosting_params):
    """Fit the published architecture on one split of the frozen worker bundle."""
    scaler = StandardScaler().fit(inputs["train_x"])
    train_vectors = inputs["train_v"].astype(float)
    # Preserve the component basis and input layout used by the published worker.
    pca = PCA(n_components=min(252, len(train_vectors) - 1), svd_solver="full").fit(train_vectors)
    report_scaler = StandardScaler().fit(pca.transform(train_vectors))
    stats, reports, masks = {}, {}, {}
    for split in ("train", "test"):
        values = scaler.transform(inputs[split + "_x"])
        stats[split] = torch.tensor(np.nan_to_num(values), dtype=torch.float32)
        projected = report_scaler.transform(pca.transform(inputs[split + "_v"].astype(float)))
        projected[:, 128:] = 0
        reports[split] = torch.tensor(np.pad(projected, ((0, 0), (0, 252 - projected.shape[1]))), dtype=torch.float32)
        masks[split] = inputs[split + "_mask"]

    target = torch.as_tensor(inputs["target"], dtype=torch.float32)
    weights = torch.as_tensor(inputs["weights"], dtype=torch.float32)
    paired = masks["train"]
    models = []
    for seed in range(230, 235):
        torch.manual_seed(seed)
        model = Forecaster()
        for _ in statistics_epochs(model, stats["train"], target):
            pass
        updates = fine_tune_reports(model, stats["train"][paired], reports["train"],
                                    target[paired], 0.001, weights=weights)
        for _ in range(33):
            next(updates)
        models.append(model)

    booster = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                            GradientBoostingClassifier(**boosting_params))
    booster.fit(inputs["train_x"], inputs["train_y"])
    predictions = {}
    for split, x in stats.items():
        off = np.mean([predict(model, x) for model in models], axis=0, dtype=float)
        on = off.copy()
        mask = masks[split]
        on[mask] = np.mean([predict(model, x[mask], reports[split]) for model in models],
                           axis=0, dtype=float)
        predictions[split] = {"off": off, "on": on,
                              "gb": booster.predict_proba(inputs[split + "_x"])[:, 1]}
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Directory containing initial.npz, final.npz and params.json")
    parser.add_argument("output", type=Path, help="Destination for the raw TRAIN, DEV and TEST probabilities (.npz)")
    args = parser.parse_args()
    boosting_params = json.loads((args.bundle / "params.json").read_text())
    probabilities = {}
    for archive, splits in [("initial", {"train": "train", "test": "dev"}), ("final", {"test": "test"})]:
        with np.load(args.bundle / (archive + ".npz")) as inputs:
            forecasts = fit_forecasts(inputs, boosting_params)
        for source, destination in splits.items():
            for model, values in forecasts[source].items():
                probabilities[destination + "_" + model] = values
    np.savez_compressed(args.output, **probabilities)


if __name__ == "__main__":
    main()
