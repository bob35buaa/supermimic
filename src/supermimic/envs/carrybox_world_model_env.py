"""CarryBox reference and failure rules on the official imagination loop."""

from __future__ import annotations

import torch

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.tasks.carrybox.physics import contact_consistency, contact_reward_spec


class CarryBoxWorldModelEnv(WorldModelEnv):
  def __init__(
    self,
    dynamics,
    representation,
    env,
    task_specs,
    history_length,
    termination_softness,
  ) -> None:
    self._contact_reward = contact_reward_spec(env.cfg)
    if (
      self._contact_reward is not None
      and getattr(dynamics, "contact_head", None) is None
    ):
      raise ValueError("Imagined contact reward requires a C0 contact head")
    super().__init__(
      dynamics, representation, env, task_specs, history_length, termination_softness
    )

  def reset(self, batch):
    frames = batch["motion_time"]
    ends = self.motion.motion_ends
    self._reference_steps_left = (
      ends[torch.searchsorted(ends, frames, right=True)] - frames
    )
    return super().reset(batch)

  def step(self, actions):
    self.reference_step_valid = self._reference_steps_left > 0
    actions = torch.where(self.reference_step_valid.unsqueeze(-1), actions, 0.0)
    obs, reward, term_prob = super().step(actions)
    self._reference_steps_left = self._reference_steps_left - 1
    # The final PRE still earns its transition reward, as in the native episode.
    reward = torch.where(self.reference_step_valid, reward, 0.0)
    term_prob = torch.where(self._reference_steps_left <= 0, 1.0, term_prob)
    return obs, reward, term_prob

  def _transition(self, actions):
    if self._contact_reward is None:
      aux, rep, bonus = super()._transition(actions)
    else:
      mode, weight = self._contact_reward
      aux, rep, logits = self.dynamics.forward_with_contact(
        self.rep_state, actions, self.aux_state, self.sim_ctx
      )
      probability = logits.softmax(dim=-1)
      intent = self.motion.contact_intent[self.motion_times]
      score = contact_consistency(
        probability[..., 3], probability[..., 0], intent, mode
      )
      bonus = score * (self.representation.dt * weight)
    active = self.reference_step_valid.unsqueeze(-1)
    return (
      torch.where(active, aux, self.aux_state),
      torch.where(active, rep, self.rep_state),
      bonus,
    )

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
