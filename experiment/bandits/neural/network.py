"""Per-arm MLP and the training step shared by the neural bandits."""
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

#: The networks are retrained after every update until this many contexts have been collected.
TRAIN_LIMIT = 3000


class SingleArmNetwork(nn.Module):
    """Four hidden ReLU layers of width 64 mapping a context to one scalar (reward or cost)."""

    def __init__(self, context_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(context_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))
        return self.out(x)


def train_epoch(model: nn.Module, optimizer: optim.Optimizer, criterion: nn.Module,
                contexts: Sequence[np.ndarray], targets: Sequence[float]) -> None:
    """One shuffled mini-batch epoch (batch size ``min(n, 48)``) over all data of one arm.

    A fresh ``StepLR`` scheduler is created and stepped once per call, as in the thesis runs,
    so the learning rate effectively stays at its initial value.
    """
    batch_size = min(len(contexts), 48)
    dataset = TensorDataset(torch.tensor(np.array(contexts), dtype=torch.double),
                            torch.tensor(np.array(targets), dtype=torch.double))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    model.train()
    for batch, target in dataloader:
        optimizer.zero_grad()
        prediction = model(batch).squeeze()
        loss = criterion(prediction, target)
        loss.backward()
        optimizer.step()

    scheduler.step()


class NeuralBandit:
    """Base class with one reward network and one cost network per arm (double precision, Adam)."""

    def __init__(self, n_arms: int, context_dim: int):
        self.n_arms = n_arms
        self.context_dim = context_dim

        self.models = [SingleArmNetwork(context_dim).double() for _ in range(n_arms)]
        self.optimizer = [optim.Adam(model.parameters(), lr=0.01) for model in self.models]
        self.models_c = [SingleArmNetwork(context_dim).double() for _ in range(n_arms)]
        self.optimizer_c = [optim.Adam(model.parameters(), lr=0.01) for model in self.models_c]
        self.criterion = nn.MSELoss()

        self.contexts_seen = [[] for _ in range(n_arms)]
        self.rewards_seen = [[] for _ in range(n_arms)]
        self.costs_seen = [[] for _ in range(n_arms)]

    def _train_arm(self, arm: int) -> None:
        """Train the reward network, then the cost network of ``arm`` for one epoch."""
        train_epoch(self.models[arm], self.optimizer[arm], self.criterion,
                    self.contexts_seen[arm], self.rewards_seen[arm])
        train_epoch(self.models_c[arm], self.optimizer_c[arm], self.criterion,
                    self.contexts_seen[arm], self.costs_seen[arm])
