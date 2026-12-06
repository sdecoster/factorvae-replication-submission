"""FactorVAE (Duan et al., AAAI 2022), equations 4–17.

One input is a whole daily cross-section [stocks, time, features].
Do not split the stock axis into independent mini-batches.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence


@dataclass(frozen=True)
class FactorVAEConfig:
    input_size: int = 20
    hidden_size: int = 64
    num_factors: int = 10
    num_portfolios: int = 20
    negative_slope: float = 0.01
    min_std: float = 1e-5
    kl_weight: float = 1.0

    def __post_init__(self):
        for name in ("input_size", "hidden_size", "num_factors", "num_portfolios"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.min_std <= 0 or self.kl_weight < 0:
            raise ValueError("min_std must be positive and kl_weight nonnegative")


class GaussianHead(nn.Module):
    def __init__(self, inputs, outputs, min_std):
        super().__init__()
        self.mean = nn.Linear(inputs, outputs)
        self.scale = nn.Linear(inputs, outputs)
        self.min_std = min_std

    def forward(self, x):
        return Normal(self.mean(x), F.softplus(self.scale(x)) + self.min_std)


class FactorPredictor(nn.Module):
    """Independent heads with rectified cosine attention (Eq. 14)."""

    def __init__(self, config):
        super().__init__()
        h, k = config.hidden_size, config.num_factors
        self.query = nn.Parameter(torch.randn(k, h))
        self.keys = nn.Parameter(torch.empty(k, h, h))
        self.values = nn.Parameter(torch.empty(k, h, h))
        for key, value in zip(self.keys, self.values):
            nn.init.xavier_uniform_(key)
            nn.init.xavier_uniform_(value)
        self.hidden = nn.Sequential(nn.Linear(h, h), nn.LeakyReLU(config.negative_slope))
        self.distribution = GaussianHead(h, 1, config.min_std)

    def forward(self, e):
        keys = torch.einsum("nh,khd->knd", e, self.keys)
        values = torch.einsum("nh,khd->knd", e, self.values)
        scores = F.relu(F.cosine_similarity(keys, self.query[:, None, :], dim=-1))
        total = scores.sum(dim=-1, keepdim=True)
        # Eq. 14 is undefined when every score is zero; use uniform attention.
        weights = torch.where(total > 0, scores / total.clamp_min(1e-12),
                              torch.full_like(scores, 1 / e.shape[0]))
        context = torch.einsum("kn,knh->kh", weights, values)
        dist = self.distribution(self.hidden(context))
        return Normal(dist.loc.squeeze(-1), dist.scale.squeeze(-1))


class FactorVAE(nn.Module):
    def __init__(self, config: FactorVAEConfig | None = None):
        super().__init__()
        self.config = config or FactorVAEConfig()
        c = self.config
        self.projection = nn.Sequential(nn.Linear(c.input_size, c.hidden_size),
                                        nn.LeakyReLU(c.negative_slope))
        self.gru = nn.GRU(c.hidden_size, c.hidden_size, batch_first=True)
        self.portfolio_logits = nn.Linear(c.hidden_size, c.num_portfolios)
        self.posterior_head = GaussianHead(c.num_portfolios, c.num_factors, c.min_std)
        self.predictor = FactorPredictor(c)
        self.alpha_hidden = nn.Sequential(nn.Linear(c.hidden_size, c.hidden_size),
                                          nn.LeakyReLU(c.negative_slope))
        self.alpha_head = GaussianHead(c.hidden_size, 1, c.min_std)
        self.beta = nn.Linear(c.hidden_size, c.num_factors)

    def encode_history(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or min(x.shape[:2]) == 0 or x.shape[-1] != self.config.input_size:
            raise ValueError("Expected nonempty [stocks, time, input_size] tensor")
        if not torch.isfinite(x).all():
            raise ValueError("Features must be finite; fit preprocessing on training data")
        _, hidden = self.gru(self.projection(x))
        return hidden[-1]

    def decode(self, e: Tensor, factors: Normal) -> Normal:
        alpha = self.alpha_head(self.alpha_hidden(e))
        beta = self.beta(e)
        mean = alpha.loc.squeeze(-1) + beta @ factors.loc
        variance = alpha.scale.squeeze(-1).square() + beta.square() @ factors.scale.square()
        return Normal(mean, variance.sqrt())

    def forward(self, x: Tensor) -> Normal:
        """History-only prediction: marginal return mean and standard deviation."""
        e = self.encode_history(x)
        return self.decode(e, self.predictor(e))

    def loss(self, x: Tensor, returns: Tensor, label_mask: Tensor | None = None):
        """Eq. 17: mean marginal Gaussian NLL + weighted, factor-summed KL.

        NaN labels are excluded from posterior portfolios and reconstruction.
        The prior always uses every stock in x, independent of label availability.
        """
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
        weights = self.portfolio_logits(e[valid]).softmax(dim=0)
        portfolio_returns = weights.T @ returns[valid]
        posterior = self.posterior_head(portfolio_returns)
        prior = self.predictor(e)
        reconstructed = self.decode(e[valid], posterior)
        nll = -reconstructed.log_prob(returns[valid]).mean()
        kl = kl_divergence(posterior, prior).sum()
        return {"loss": nll + self.config.kl_weight * kl, "nll": nll, "kl": kl}
