from __future__ import annotations

from typing import Optional
import torch
import pytorch_kinematics as pk


class BaseConstraint:
    """
    Base class:
      - loads URDF
      - builds pytorch_kinematics chain once
      - subclasses implement constraint_loss(q)

    Conventions:
      - q is (B, D) torch tensor
      - constraint_loss returns (B,) per-sample loss vector
    """

    def __init__(self, urdf_file_name: str, *, device: Optional[torch.device] = None):
        """
        :param urdf_file_name: URDF file name of the robot
        :param device: device to which to transfer torch data
        """
        self.urdf_file_name = urdf_file_name
        self._device = device

        # Build chain once
        with open(self.urdf_file_name, "rb") as f:
            urdf_bytes = f.read()
        self.chain = pk.build_chain_from_urdf(urdf_bytes)

    def to(self, device: torch.device) -> "BaseConstraint":
        """
        Store preferred device. Subclasses may enforce it inside constraint_loss.

        :param device: device which to transfer torch data
        :return: will return the class
        """
        self._device = device
        return self

    def constraint_loss(self, q: torch.Tensor) -> torch.Tensor:
        """
        Return per-sample loss vector (B,).
        Subclasses should override.

        :param q: input vector to compute loss from
        :return: tensor loss
        """
        if q.ndim != 2:
            raise ValueError(f"q must be (B,D). Got {tuple(q.shape)}")

        if self._device is not None and q.device != self._device:
            q = q.to(self._device)

        return torch.zeros(q.size(0), device=q.device, dtype=q.dtype)