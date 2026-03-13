from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from neural_networks.models.base_VAE import BaseVAE, BaseVAEConfig
from constraints.base_constraint import BaseConstraint


@dataclass
class ConstraintContrastiveConfig(BaseVAEConfig):
    beta: float = 0.05
    w_recon: float = 7.0

    use_classifier: bool = True
    lambda_cls: float = 5.0

    use_contrastive: bool = True
    lambda_contrast: float = 6.0
    margin: float = 3.0

    feasible_tol: float = 1e-2
    softness_k: float = 200.0


def margin_contrastive_loss(mu: torch.Tensor, y_hard: torch.Tensor, margin: float = 2.0) -> torch.Tensor:
    dist = torch.cdist(mu, mu, p=2)
    b = mu.size(0)
    eye = torch.eye(b, device=mu.device, dtype=torch.bool)

    same = (y_hard[:, None] == y_hard[None, :]) & (~eye)
    diff = (y_hard[:, None] != y_hard[None, :]) & (~eye)

    loss_pos = (dist[same] ** 2).mean() if same.any() else torch.tensor(0.0, device=mu.device)
    loss_neg = torch.relu(margin - dist[diff]).mean() if diff.any() else torch.tensor(0.0, device=mu.device)
    return loss_pos + loss_neg


def soft_feasibility_target(score: torch.Tensor, tol: float, k: float) -> torch.Tensor:
    return torch.sigmoid(-k * (score - tol))


class ConstraintContrastiveVAE(BaseVAE):
    def __init__(self, cfg: ConstraintContrastiveConfig):
        super().__init__(cfg)
        self.cfg = cfg

    def compute_loss(
        self,
        x_batch_norm: torch.Tensor,
        constraint: BaseConstraint,
    ) -> Dict[str, torch.Tensor]:
        x_recon, mu, logvar, cls_logit = self(x_batch_norm)

        rec_loss = F.mse_loss(x_recon, x_batch_norm, reduction="mean") * self.cfg.w_recon

        logvar = torch.clamp(logvar, -20.0, 2.0)
        per_dim_kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = per_dim_kl.sum(dim=-1).mean()

        cls_loss = torch.tensor(0.0, device=x_batch_norm.device)
        con_loss = torch.tensor(0.0, device=x_batch_norm.device)

        with torch.no_grad():
            x_batch_real = self.denorm_x(x_batch_norm)
            score = constraint.constraint_loss(x_batch_real)
            p_soft = soft_feasibility_target(score, self.cfg.feasible_tol, self.cfg.softness_k)
            y_hard = (score <= self.cfg.feasible_tol).long()

        if self.cfg.use_classifier:
            if cls_logit is None:
                raise RuntimeError("cfg.use_classifier=True but cls_logit is None")
            cls_loss = F.binary_cross_entropy_with_logits(cls_logit, p_soft)

        if self.cfg.use_contrastive:
            con_loss = margin_contrastive_loss(mu, y_hard, margin=self.cfg.margin)

        loss = rec_loss + self.cfg.beta * kl_loss
        if self.cfg.use_classifier:
            loss = loss + self.cfg.lambda_cls * cls_loss
        if self.cfg.use_contrastive:
            loss = loss + self.cfg.lambda_contrast * con_loss

        return {
            "loss": loss,
            "rec_loss": rec_loss,
            "kl_loss": kl_loss,
            "cls_loss": cls_loss,
            "con_loss": con_loss,
        }