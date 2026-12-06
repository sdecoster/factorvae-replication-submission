import pytest
import torch
from torch.distributions import Normal
from factorvae import FactorVAE, FactorVAEConfig


@pytest.fixture
def case():
    torch.manual_seed(7)
    model = FactorVAE(FactorVAEConfig(input_size=3, hidden_size=8,
                                    num_factors=2, num_portfolios=4))
    return model, torch.randn(11, 5, 3), torch.randn(11) * 0.01


def test_gradients_and_missing_labels(case):
    model, x, y = case
    y[2] = float("nan")
    losses = model.loss(x, y)
    losses["loss"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


def test_permutation_equivariance(case):
    model, x, y = case
    order = torch.randperm(len(x))
    a, b = model(x), model(x[order])
    torch.testing.assert_close(a.loc[order], b.loc)
    torch.testing.assert_close(a.scale[order], b.scale)
    torch.testing.assert_close(model.loss(x, y)["loss"], model.loss(x[order], y[order])["loss"])


def test_masked_labels_do_not_affect_loss(case):
    model, x, y = case
    mask = torch.ones(len(y), dtype=torch.bool)
    mask[0] = False
    a = model.loss(x, y, mask)["loss"]
    y[0] = 1e10
    torch.testing.assert_close(a, model.loss(x, y, mask)["loss"])
    y[0] = float("nan")
    torch.testing.assert_close(a, model.loss(x, y)["loss"])


def test_prediction_does_not_call_posterior(case):
    model, x, _ = case
    def fail(*args):
        raise AssertionError("Posterior used in prediction")
    model.posterior_head.forward = fail
    assert model(x).loc.shape == (len(x),)


def test_decoder_matches_equation_12(case):
    model, x, _ = case
    e = model.encode_history(x)
    z = Normal(torch.tensor([0.2, -0.3]), torch.tensor([0.4, 0.8]))
    alpha = model.alpha_head(model.alpha_hidden(e))
    beta = model.beta(e)
    result = model.decode(e, z)
    torch.testing.assert_close(result.loc, alpha.loc[:, 0] + (beta * z.loc).sum(-1))
    torch.testing.assert_close(result.variance, alpha.variance[:, 0] + (beta.square() * z.variance).sum(-1))


def test_zero_attention_and_single_stock(case):
    model, x, _ = case
    with torch.no_grad():
        model.predictor.query.zero_()
    result = model(x[:1])
    assert torch.isfinite(result.loc).all()
    assert (result.scale > 0).all()


def test_no_labels_rejected(case):
    model, x, y = case
    with pytest.raises(ValueError, match="no observed labels"):
        model.loss(x, torch.full_like(y, float("nan")))
