"""State-frequency memory point forecasts, using the Qlib SFM recurrence."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SFMConfig:
    input_size: int = 20
    hidden_size: int = 64
    frequencies: int = 10

    def __post_init__(self):
        if min(self.input_size, self.hidden_size, self.frequencies) < 1:
            raise ValueError('SFM dimensions must be positive')


class SFMBaseline(nn.Module):
    def __init__(self, config: SFMConfig | None = None):
        super().__init__()
        self.config = config or SFMConfig()
        inputs, hidden, frequencies = (self.config.input_size, self.config.hidden_size,
                                       self.config.frequencies)
        self.gate_sizes = (hidden, hidden, frequencies, hidden, hidden)
        gate_count = sum(self.gate_sizes)
        self.input_gates = nn.Linear(inputs, gate_count)
        self.recurrent_gates = nn.Linear(hidden, gate_count, bias=False)
        self.amplitude_weights = nn.Linear(frequencies, 1, bias=False)
        self.amplitude_bias = nn.Parameter(torch.zeros(hidden))
        self.projection = nn.Linear(hidden, 1)
        self.return_head = nn.Linear(1, 1)
        self.register_buffer('angular_frequencies', torch.arange(frequencies) * (2 * torch.pi / frequencies))

        with torch.no_grad():
            for weight in self.input_gates.weight.split(self.gate_sizes):
                nn.init.xavier_uniform_(weight)
            for weight in self.recurrent_gates.weight.split(self.gate_sizes):
                nn.init.orthogonal_(weight)
            self.input_gates.bias.zero_()
            self.input_gates.bias[hidden:2 * hidden + frequencies].fill_(1.)
            nn.init.orthogonal_(self.amplitude_weights.weight)
            nn.init.xavier_uniform_(self.projection.weight)
            self.projection.bias.zero_()

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or min(x.shape[:2]) == 0 or x.shape[-1] != self.config.input_size:
            raise ValueError('Expected nonempty [stocks, time, input_size] tensor')
        if not torch.isfinite(x).all():
            raise ValueError('Features must be finite; fit preprocessing on training data')

        stocks, steps, _ = x.shape
        hidden = x.new_zeros((stocks, self.config.hidden_size))
        real = imaginary = x.new_zeros((stocks, self.config.hidden_size, self.config.frequencies))
        angles = torch.arange(1, steps + 1, device=x.device, dtype=x.dtype)[:, None] * self.angular_frequencies
        for inputs, cosine, sine in zip(self.input_gates(x).unbind(1), angles.cos(), angles.sin()):
            gates = inputs + self.recurrent_gates(hidden)
            write, state_forget, frequency_forget, content, read = gates.split(self.gate_sizes, dim=-1)
            forget = F.hardsigmoid(state_forget).unsqueeze(-1) * F.hardsigmoid(frequency_forget).unsqueeze(1)
            update = (F.hardsigmoid(write) * content.tanh()).unsqueeze(-1)
            real = forget * real + update * cosine
            imaginary = forget * imaginary + update * sine
            spectral_power = real.square() + imaginary.square()
            amplitude = self.amplitude_weights(spectral_power).squeeze(-1) + self.amplitude_bias
            hidden = F.hardsigmoid(read) * amplitude.tanh()

        return self.return_head(self.projection(hidden)).squeeze(-1)

    def loss(self, x: Tensor, returns: Tensor):
        if returns.shape != (x.shape[0],):
            raise ValueError('returns must have shape [stocks]')
        valid = torch.isfinite(returns)
        if not valid.any():
            raise ValueError('Cross-section has no observed labels; skip this training day')
        return {'loss': F.mse_loss(self(x)[valid], returns[valid])}
