"""Does a shortcut survive a change of camera background? CPU only."""

import json
import statistics
from pathlib import Path

import torch
from torch import nn


def images(n, seed, mode):
    """Balanced disk/square classification with a controllable background cue."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.arange(n) % 2
    yy, xx = torch.meshgrid(torch.arange(24), torch.arange(24), indexing="ij")
    params = torch.randint(9, 15, (2, n, 1, 1), generator=g)
    x, y = xx - params[0], yy - params[1]
    radius = torch.randint(4, 8, (n, 1, 1), generator=g)
    disk = x**2 + y**2 <= radius**2
    # Roughly match foreground area across the two labels.
    square = torch.maximum(x.abs(), y.abs()) <= radius * 0.88
    shape = torch.where(labels[:, None, None].bool(), square, disk)
    cue = {
        "matched": labels,
        "reversed": 1 - labels,
        "randomised": torch.randint(2, (n,), generator=g),
    }[mode]
    background = 0.08 + 0.46 * cue[:, None, None].float()
    noise = torch.randn((n, 24, 24), generator=g) * 0.045
    X = torch.where(shape, 1.0, background) + noise
    return X.unsqueeze(1), labels


def network():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3),
        nn.ReLU(),
        nn.Conv2d(16, 16, 3),
        nn.ReLU(),
        nn.AdaptiveMaxPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 2),
    )


def trial(seed, mode):
    torch.manual_seed(seed)
    model = network()
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    X, y = images(1024, seed, mode)
    for _ in range(8):
        for idx in torch.randperm(len(y)).split(64):
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        out = {}
        for split in ("matched", "randomised", "reversed"):
            xx, yy = images(512, 1000 + seed, split)
            pred = model(xx).argmax(1)
            out[split] = {
                "accuracy": (pred == yy).float().mean().item(),
                "confusion": torch.bincount(2 * yy + pred, minlength=4)
                .view(2, 2)
                .tolist(),
            }
        return out


def experiment():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    results = {}
    for training in ("matched", "randomised"):
        runs = {str(seed): trial(seed, training) for seed in (17, 29, 53)}
        means = {
            split: round(
                statistics.mean(r[split]["accuracy"] for r in runs.values()), 5
            )
            for split in ("matched", "randomised", "reversed")
        }
        results[training] = {"runs": runs, "mean_accuracy": means}
        print(training, means, flush=True)
    return {"torch": str(torch.__version__), "training": results}


if __name__ == "__main__":
    Path("results.json").write_text(
        json.dumps(experiment(), indent=2) + "\n", encoding="utf8"
    )
