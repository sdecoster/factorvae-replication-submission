"""Synthetic optimization check, runnable on Mac, CPU, or CUDA/Colab."""

import argparse
import torch
from .model import FactorVAE


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    torch.manual_seed(42)
    device = select_device(args.device)
    model = FactorVAE().to(device)
    x = torch.randn(48, 20, 20, device=device)
    y = 0.01 * torch.randn(48, device=device)
    y[0] = float("nan")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for step in range(5):
        optimizer.zero_grad()
        losses = model.loss(x, y)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(f"step={step} loss={losses['loss'].item():.6f}")
    model.eval()
    with torch.no_grad():
        predictions = model(x)
    assert torch.isfinite(predictions.loc).all()
    assert (predictions.scale > 0).all()
    print(f"Passed on {device}: {predictions.loc.shape[0]} stock predictions")


if __name__ == "__main__":
    main()
