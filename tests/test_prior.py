import pytest
import torch
from torch.distributions import Normal

from factorvae.model import FactorVAE, FactorVAEConfig
from factorvae.prior import FactorVAEPrior


@pytest.fixture
def paired_models():
    config = FactorVAEConfig(input_size=3, hidden_size=8, num_factors=2, num_portfolios=4)
    torch.manual_seed(7)
    full = FactorVAE(config)
    torch.manual_seed(7)
    prior = FactorVAEPrior(config)
    return full, prior


def test_prior_starts_from_the_same_history_only_model(paired_models):
    full, prior = paired_models
    shared = {
        name: value for name, value in full.state_dict().items()
        if not name.startswith(("portfolio_logits.", "posterior_head."))
    }
    assert prior.state_dict().keys() == shared.keys()
    for name, value in prior.state_dict().items():
        torch.testing.assert_close(value, shared[name], rtol=0, atol=0)

    x = torch.randn(11, 5, 3)
    torch.testing.assert_close(prior(x).loc, full(x).loc)
    torch.testing.assert_close(prior(x).scale, full(x).scale)


def test_prior_uses_direct_masked_likelihood_with_gradients(paired_models):
    _, prior = paired_models
    x = torch.randn(11, 5, 3)
    y = torch.randn(11) * 0.01
    y[0] = float("nan")
    y[1] = 1e10
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[1] = False
    valid = mask & torch.isfinite(y)

    prediction = prior(x)
    expected = -Normal(prediction.loc[valid], prediction.scale[valid]).log_prob(y[valid]).mean()
    losses = prior.loss(x, y, mask)
    torch.testing.assert_close(losses["loss"], expected)
    torch.testing.assert_close(losses["nll"], expected)
    assert losses["kl"].item() == 0

    losses["loss"].backward()
    for name, parameter in prior.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_prior_rejects_unscorable_training_days(paired_models):
    _, prior = paired_models
    x = torch.randn(11, 5, 3)
    y = torch.full((11,), float("nan"))
    with pytest.raises(ValueError, match="no observed labels"):
        prior.loss(x, y)
