"""
GapONet corrector for VLA policy evaluation and real-robot deployment.

Loads the JIT model and applies delta correction
to VLA policy actions. Manages model and history internally; call step() every control cycle.
"""

import numpy as np
import torch


class GapONetCorrector:
    """
    Lightweight GapONet wrapper for real-time correction.

    Manages model and history internally. Call reset() at episode start, step() every control cycle.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        num_dofs: int = 6,
        num_sensor_positions: int = 12,
        sensor_dim: int = 6,
        model_history_length: int = 4,
        model_history_dim: int = 18,  # num_dofs * 3 (pos, vel, target)
        delta_scale: list[float] | None = None,
    ):
        self.device = torch.device(device)
        self.num_dofs = num_dofs
        self.branch_dim = num_sensor_positions * sensor_dim
        self.model_history_length = model_history_length
        self.model_history_dim = model_history_dim

        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()

        self.model_history = torch.zeros(1, model_history_length, model_history_dim, device=self.device)

        self._delta_scale = torch.tensor(
            delta_scale if delta_scale is not None else [1.0, 1.0, 1.0, 1.0, 0.2, 0.2],
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)

    def reset(self) -> None:
        """Call at the start of each episode."""
        self.model_history.zero_()

    @torch.no_grad()
    def step(
        self,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        target_action: np.ndarray,
        last_cmd: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute corrected action.

        Args:
            joint_pos: Current joint positions from robot encoders [num_dofs] (rad).
            joint_vel: Current joint velocities from robot encoders [num_dofs] (rad/s).
            target_action: Target joint positions from VLA model [num_dofs] (rad).
            last_cmd: Last command sent to robot [num_dofs] (rad). If None, uses target_action.

        Returns:
            final_cmd: Corrected command to send to robot [num_dofs] (rad) = target_action + delta.
        """
        jp = torch.tensor(joint_pos, dtype=torch.float32, device=self.device).unsqueeze(0)
        jv = torch.tensor(joint_vel, dtype=torch.float32, device=self.device).unsqueeze(0)
        ta = torch.tensor(target_action, dtype=torch.float32, device=self.device).unsqueeze(0)

        if last_cmd is None:
            jt = ta
        else:
            jt = torch.tensor(last_cmd, dtype=torch.float32, device=self.device).unsqueeze(0)

        model_obs = torch.cat([jp, self.model_history.flatten(1, 2)], dim=1)
        self.model_history = self.model_history.roll(1, dims=1)
        self.model_history[:, 0, :] = torch.cat([jp, jv, jt], dim=1)

        branch_input = torch.zeros(1, self.branch_dim, device=self.device)
        trunk_input = ta.clone()

        delta = self.model(model_obs, branch_input, trunk_input)
        final_cmd = ta + delta * self._delta_scale
        return final_cmd.squeeze(0).cpu().numpy()
