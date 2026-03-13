from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class BaseVAEConfig:
    input_dim: int = 7
    latent_dim: int = 7
    hidden_dim: int = 512
    use_classifier: bool = False


def denorm_tensor(
    x_norm: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    mean = mean.to(device=x_norm.device, dtype=x_norm.dtype)
    std = std.to(device=x_norm.device, dtype=x_norm.dtype)
    return x_norm * std + mean


class BaseVAE(nn.Module):
    """
    Generic VAE backbone.

    Conventions:
      - x is (B, input_dim)
      - encode(x) -> mu, logvar
      - decode(z) -> reconstruction in normalized space
      - forward(x) -> x_recon, mu, logvar, cls_logit
    """

    def __init__(self, cfg: BaseVAEConfig):
        super().__init__()
        self.cfg = cfg

        self.x_mean: Optional[torch.Tensor] = None
        self.x_std: Optional[torch.Tensor] = None

        self.encoder = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LeakyReLU(),
        )
        self.fc_mu = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        self.fc_logvar = nn.Linear(cfg.hidden_dim, cfg.latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(cfg.hidden_dim, cfg.input_dim),
        )

        self.cls: Optional[nn.Module] = None
        if cfg.use_classifier:
            self.cls = nn.Sequential(
                nn.Linear(cfg.latent_dim, cfg.latent_dim),
                nn.LeakyReLU(),
                nn.Linear(cfg.latent_dim, 1),
            )

    def set_x_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if mean.ndim != 1 or std.ndim != 1:
            raise ValueError(
                f"mean/std must be 1D tensors, got {tuple(mean.shape)} and {tuple(std.shape)}"
            )
        if mean.shape[0] != self.cfg.input_dim or std.shape[0] != self.cfg.input_dim:
            raise ValueError(
                f"mean/std must have length {self.cfg.input_dim}, "
                f"got {mean.shape[0]} and {std.shape[0]}"
            )

        self.x_mean = mean.detach().clone()
        self.x_std = std.detach().clone()

    def has_x_normalization(self) -> bool:
        return self.x_mean is not None and self.x_std is not None

    def denorm_x(self, x_norm: torch.Tensor) -> torch.Tensor:
        if self.x_mean is None or self.x_std is None:
            raise RuntimeError("x_mean/x_std not set.")
        return denorm_tensor(x_norm, self.x_mean, self.x_std)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def classify(self, latent: torch.Tensor) -> Optional[torch.Tensor]:
        if self.cls is None:
            return None
        return self.cls(latent).squeeze(-1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        cls_logit = self.classify(mu)
        return x_recon, mu, logvar, cls_logit