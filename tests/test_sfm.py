import torch

from factorvae.sfm import SFMBaseline, SFMConfig


def test_sfm_keeps_each_stock_history_independent_and_resets_memory():
    torch.manual_seed(42)
    model = SFMBaseline(SFMConfig(input_size=3, hidden_size=5, frequencies=4))
    x = torch.randn(3, 7, 3)
    expected = model(x)
    reversed_stocks = torch.tensor([2, 1, 0])
    torch.testing.assert_close(model(x[reversed_stocks]), expected[reversed_stocks])
    torch.testing.assert_close(model(x[:1]), expected[:1])
    torch.testing.assert_close(model(x), expected)


def test_sfm_backpropagates_only_observed_label_errors():
    torch.manual_seed(42)
    model = SFMBaseline(SFMConfig(input_size=3, hidden_size=5, frequencies=4))
    x = torch.randn(3, 7, 3, requires_grad=True)
    model.loss(x, torch.tensor([.01, float('nan'), -.02]))['loss'].backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[1]) == 0
    assert torch.count_nonzero(x.grad[[0, 2]]) > 0
