"""Actual POST-state and substep contact capture before any automatic reset."""

import torch
from mjlab.managers import RecorderTerm
from mjlab.utils.lab_api.math import matrix_from_quat

from .observations import box_state
from .rewards import (
  carrybox_reward_terms,
  carrybox_termination_errors,
)


def physical_state(env):
  data = env.scene["robot"].data
  return torch.cat(
    [
      data.root_link_pos_w - env.scene.env_origins,
      data.root_link_quat_w,
      data.joint_pos,
      data.root_link_lin_vel_w,
      data.root_link_ang_vel_w,
      data.joint_vel,
      box_state(env),
    ],
    dim=-1,
  )


def contact_history(env):
  """Chronological (E,4,3): left/right force norm and box-ground normal force."""
  values = []
  for name in ("left_hand_box", "right_hand_box", "box_ground"):
    data = env.scene[name].data
    history = data.force_history
    if history is None or history.shape[1:3] != (1, env.cfg.decimation):
      raise ValueError(f"{name}: missing full control-period contact history")
    force = history[:, 0].flip(1)
    values.append(
      (-force[..., 2]).clamp_min(0) if name == "box_ground" else force.norm(dim=-1)
    )
  return torch.stack(values, dim=-1)


class CarryBoxTransitionRecorder(RecorderTerm):
  """Fixed-size latest transition; captured before terminations/rewards/reset."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.post_state = torch.zeros(self.num_envs, 84, device=self.device)
    self.contact_forces = torch.zeros(
      self.num_envs, env.cfg.decimation, 3, device=self.device
    )
    self.pre_frames = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)


def prepare_post(env):
  command = env.command_manager.get_term("motion")
  if command._post_step == env.common_step_counter:
    return command
  recorder = env.recorder_manager.get_term("carrybox_transition")
  # Preserve solver contact histories before forward refreshes derived state.
  recorder.contact_forces.copy_(contact_history(env))
  recorder.pre_frames.copy_(command.time_steps)
  env.sim.forward()
  recorder.post_state.copy_(physical_state(env))
  command._post_step = env.common_step_counter
  body_state = (
    command.robot_body_pos_w - env.scene.env_origins[:, None],
    matrix_from_quat(command.robot_body_quat_w),
    command.robot_body_lin_vel_w,
    command.robot_body_ang_vel_w,
  )
  reference = command.reference()
  command.post_reward_terms = carrybox_reward_terms(
    body_state,
    recorder.post_state[:, 71:],
    command.robot.data.joint_pos,
    env.action_manager.action,
    env.action_manager.prev_action,
    reference,
    command.robot.data.soft_joint_pos_limits,
    command.reward_anchor_index,
  )
  command.post_termination_errors = carrybox_termination_errors(
    body_state[0],
    body_state[1],
    recorder.post_state[:, 71:],
    reference,
    command.reward_anchor_index,
    command.ee_indices,
  )
  return command


def nonfinite_state(env):
  prepare_post(env)
  state = env.recorder_manager.get_term("carrybox_transition").post_state
  return ~torch.isfinite(state).all(-1)


def termination(env, name, threshold):
  command = prepare_post(env)
  return command.post_termination_errors[name] > threshold


def reward(env, name):
  return prepare_post(env).post_reward_terms[name]
