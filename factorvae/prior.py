"""FactorVAE-prior ablation from Duan et al. (AAAI 2022), Table 1."""

import torch
from torch import Tensor

from .model import FactorVAE, FactorVAEConfig


class FactorVAEPrior(FactorVAE):
    """Train the history-only predictor and decoder directly on returns."""

    def __init__(self, config: FactorVAEConfig | None = None):
        # Keep the shared weights identical to FactorVAE at a paired seed.
        super().__init__(config)
        del self.portfolio_logits
        del self.posterior_head

    def loss(self, x: Tensor, returns: Tensor, label_mask: Tensor | None = None):
        """Fit the marginal Gaussian with the same masked likelihood as FactorVAE."""
        e = self.encode_history(x)
        if returns.shape != (x.shape[0],):
            raise ValueError("returns must have shape [stocks]")
        valid = torch.isfinite(returns)
        if label_mask is not None:
            if label_mask.shape != returns.shape or label_mask.dtype != torch.bool:
                raise ValueError("label_mask must be boolean with shape [stocks]")
            valid = valid & label_mask
        if not valid.any():
            raise ValueError("Cross-section has no observed labels; skip this training day")

        prior = self.predictor(e)
        predicted = self.decode(e[valid], prior)
        nll = -predicted.log_prob(returns[valid]).mean()
        return {"loss": nll, "nll": nll, "kl": nll.new_zeros(())}
