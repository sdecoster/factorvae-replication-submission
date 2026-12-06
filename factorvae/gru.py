"""Point-forecast GRU baseline for cross-sectional return ranking."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GRUConfig:
    input_size: int = 20
    hidden_size: int = 64

    def __post_init__(self):
        if self.input_size < 1 or self.hidden_size < 1:
            raise ValueError("input_size and hidden_size must be positive")


class GRUBaseline(nn.Module):
    def __init__(self, config: GRUConfig | None = None):
        super().__init__()
        self.config = config or GRUConfig()
        self.gru = nn.GRU(self.config.input_size, self.config.hidden_size, batch_first=True)
        self.return_head = nn.Linear(self.config.hidden_size, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Predict each stock's raw return from its own historical features."""
        if x.ndim != 3 or min(x.shape[:2]) == 0 or x.shape[-1] != self.config.input_size:
            raise ValueError("Expected nonempty [stocks, time, input_size] tensor")
        if not torch.isfinite(x).all():
            raise ValueError("Features must be finite; fit preprocessing on training data")
        _, hidden = self.gru(x)
        return self.return_head(hidden[-1]).squeeze(-1)

    def loss(self, x: Tensor, returns: Tensor, label_mask: Tensor | None = None):
        """Mean squared error on observed raw returns in a training day."""
        prediction = self(x)
        if returns.shape != prediction.shape:
            raise ValueError("returns must have shape [stocks]")
        valid = torch.isfinite(returns)
        if label_mask is not None:
            if label_mask.shape != returns.shape or label_mask.dtype != torch.bool:
                raise ValueError("label_mask must be boolean with shape [stocks]")
            valid = valid & label_mask
        if not valid.any():
            raise ValueError("Cross-section has no observed labels; skip this training day")
        return {"loss": F.mse_loss(prediction[valid], returns[valid])}
