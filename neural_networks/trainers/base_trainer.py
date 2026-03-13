from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class BaseTrainer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        device: str = "cpu",
    ):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state)

    def train_epoch(self, loader):
        raise NotImplementedError

    def fit(self, loader, epochs: int):
        for epoch in range(epochs):
            metrics = self.train_epoch(loader)
            print(f"[{epoch+1}/{epochs}] loss={metrics['loss']:.6f}")