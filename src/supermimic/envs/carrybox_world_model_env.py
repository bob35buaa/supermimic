"""CarryBox reference and failure rules on the official imagination loop."""

from __future__ import annotations

import torch

from supermimic.envs.world_model_env import WorldModelEnv


class CarryBoxWorldModelEnv(WorldModelEnv):
  def _critic_observation(self) -> torch.Tensor:
    return torch.cat(
      [
        self.representation.critic_state(self.rep_state),
        self.representation.critic_goal(self._wm_goal_obs),
        self.sim_ctx,
      ],
      dim=-1,
    )

  def _update_goal(self) -> None:
    super()._update_goal()
    self._ref_body_state = self.representation.reference_state(
      self.motion, self.motion_times, self.aux_state, self.rep_state
    )

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    del ref_body_pos_w, ref_body_quat_w
    return self.representation.compute_term_prob(
      aux_state,
      self.rep_state,
      *self._ref_body_state,
      softness=self._termination_softness,
    )
