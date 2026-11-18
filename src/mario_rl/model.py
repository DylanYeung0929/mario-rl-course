"""CNN Q-network used by DQN / Double DQN.

Architecture (input 4x84x84 uint8 -> float/255):

    Conv2d(4, 32, kernel=8, stride=4)  -> 32x20x20   ReLU
    Conv2d(32, 64, kernel=4, stride=2) -> 64x9x9     ReLU
    Conv2d(64, 64, kernel=3, stride=1) -> 64x7x7     ReLU
    Flatten -> 3136 -> Linear(512) -> ReLU -> Linear(n_actions)

This is the classic DQN vision tower (Mnih et al., 2015) with a smaller input
resolution.  It is deliberately modest because the emulator is the CPU
bottleneck and the 1-1 level is a single deterministic stage.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        self.n_actions = n_actions
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, n_actions)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            nn.init.zeros_(module.bias)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return torch.flatten(x, start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
