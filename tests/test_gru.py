import pytest
import torch

from factorvae.gru import GRUBaseline, GRUConfig


@pytest.fixture
def case():
    torch.manual_seed(11)
    model = GRUBaseline(GRUConfig(input_size=3, hidden_size=8))
    return model, torch.randn(5, 4, 3), torch.randn(5) * 0.01


def test_point_predictions_use_only_each_stocks_history(case):
    model, features, _ = case
    prediction = model(features)
    assert prediction.shape == (len(features),)
    assert torch.isfinite(prediction).all()
    torch.testing.assert_close(prediction[0:1], model(features[0:1]))


def test_mse_uses_only_observed_selected_labels_and_produces_gradients(case):
    model, features, returns = case
    returns[0] = float("nan")
    returns[1] = float("inf")
    label_mask = torch.tensor([True, True, False, True, True])
    expected = (model(features)[3:] - returns[3:]).square().mean()
    loss = model.loss(features, returns, label_mask)["loss"]
    torch.testing.assert_close(loss, expected)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_no_labels_rejected(case):
    model, features, returns = case
    with pytest.raises(ValueError, match="no observed labels"):
        model.loss(features, torch.full_like(returns, float("nan")))
