import torch
from typing import Optional
from dataclasses import dataclass

from constraints.base_constraint import BaseConstraint

@dataclass
class SingleArmUprightWeights:
    w_upright: float = 1.0

class UprightConstraint(BaseConstraint):
    """
    Base class:
      - loads URDF
      - builds pytorch_kinematics chain once
      - subclasses implement constraint_loss(q)

    Upright Constraints:
      - computes constraint loss for an upright constraint

    Conventions:
      - q is (B, D) torch tensor
      - constraint_loss returns (B,) per-sample loss vector
    """

    def __init__(self,
                 urdf_file_name,
                 ee_name: str,
                 pose_w_robot: Optional[torch.Tensor] = None,
                 pose_ee_tool: Optional[torch.Tensor] = None,
                 up_axis: int = 1,
                 world_up: Optional[torch.Tensor] = None,
                 weights: SingleArmUprightWeights = SingleArmUprightWeights(),
                 device: Optional[torch.device] = None):
        """

        :param urdf_file_name: path to the URDF file of the robot
        :param ee_name: name of robots end effector from URDF file
        :param pose_w_robot: robot base pose wrt world
        :param pose_ee_tool: tool base pose wrt robot end effector
        :param up_axis: which axis points up in the world
        :param world_up: which axis is the up axis in the world, negative leads to upside down
        :param weights: weights nessessery for the loss computation
        :param device: torch device
        """
        super().__init__(urdf_file_name, device=device)
        self.ee_name = ee_name
        self.pose_w_robot = torch.eye(4, dtype=torch.float32) if pose_w_robot is None else pose_w_robot
        self.pose_ee_tool = torch.eye(4, dtype=torch.float32) if pose_ee_tool is None else pose_ee_tool
        self.up_axis = up_axis
        self.world_up = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32) if world_up is None else world_up
        self.weights = weights

        if device is not None:
            self.pose_w_robot = self.pose_w_robot.to(device)
            self.pose_ee_tool = self.pose_ee_tool.to(device)
            self.world_up = self.world_up.to(device)

    def constraint_loss(self, q: torch.Tensor) -> torch.Tensor:
        """
        computes constraint upright loss via comparing chosen axis with the world axis
        via dot product and thus gaining the upright violation.

        :param q: input vector to compute loss from
        :return: tensor per-sample loss vector (B,).
        """

        if q.ndim != 2:
            raise ValueError(f"q must be (b,d). got {tuple(q.shape)}")

        if self._device is not None and q.device != self._device:
            q = q.to(self._device)


        fk = self.chain.forward_kinematics(q)

        pose_robot_ee = fk[self.ee_name].get_matrix()  # (B,4,4)

        pose_w_tool = (
                self.pose_w_robot
                @ pose_robot_ee
                @ self.pose_ee_tool
        )

        rotation = pose_w_tool[:, :3, :3]

        tool_up = rotation[:, :, self.up_axis]

        tool_up = tool_up / (tool_up.norm(dim=1, keepdim=True) + 1e-9)

        world_up = self.world_up / (self.world_up.norm() + 1e-9)

        dot = (tool_up * world_up).sum(dim=1).clamp(-1.0, 1.0)

        loss = self.weights.w_upright * (1.0 - dot)

        return loss

