import math

import torch
from torch import Tensor, nn


class ContinuousMuLaw(nn.Module):
    """Signed speed in km/h, with a continuous transition out of standstill."""

    def __init__(self, deadband: float, max_speed: float, mu: float) -> None:
        super().__init__()
        self.deadband = deadband
        self.max_speed = max_speed
        self.mu = mu

    def forward(self, speed: Tensor) -> Tensor:
        magnitude = (speed.abs() - self.deadband).clamp(min=0)
        x = (magnitude / (self.max_speed - self.deadband)).clamp(max=1)
        return (
            speed.sign() * torch.log1p(self.mu * x) / math.log1p(self.mu)
        ).unsqueeze(-1)


class SpeedMLP(nn.Sequential):
    def __init__(self, embedding_dim: int, hidden_dim: int) -> None:
        super().__init__(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, embedding_dim)
        )
