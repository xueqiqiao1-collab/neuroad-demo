"""Run NeuroAD's fitted Tutorial 1 SimpleCNN on the bundled synthetic example."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def load_model(weights_path):
    model = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        nn.Dropout(0.25), nn.Linear(128, 2),
    )
    values = np.fromfile(weights_path, dtype="<f4")
    expected = sum(param.numel() for param in model.parameters())
    if values.size != expected:
        raise ValueError(f"Expected {expected} model parameters, got {values.size}.")
    cursor = 0
    with torch.no_grad():
        for param in model.parameters():
            end = cursor + param.numel()
            param.copy_(torch.from_numpy(values[cursor:end]).reshape(param.shape))
            cursor = end
    return model.eval()


def main():
    directory = Path(__file__).resolve().parent
    model = load_model(directory / "cnn-weights.f32")
    slice_pixels = np.fromfile(directory / "synthetic-slice.f32", dtype="<f4")
    image = torch.from_numpy(slice_pixels.reshape(1, 1, 28, 28))
    threshold = json.loads((directory / "cnn-threshold.json").read_text())["threshold"]
    with torch.inference_mode():
        score = float(model(image).softmax(dim=1)[0, 1])
    print(json.dumps({"score": score, "threshold": threshold, "flagged": score >= threshold}, indent=2))


if __name__ == "__main__":
    main()
