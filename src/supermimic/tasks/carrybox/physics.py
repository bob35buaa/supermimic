"""Actual POST-state and substep contact capture before any automatic reset."""

import math
from typing import Literal

import torch
from mjlab.managers import RecorderTerm, RewardTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from .observations import box_state
from .rewards import (
  HAND_BOX_REWARD_TERMS,
  HandBoxGeometry,
  carrybox_reward_terms,
  carrybox_termination_errors,
)

ContactRewardMode = Literal["off", "sugar", "strict"]
CONTACT_REWARD_TERM = "hand_contact_consistency"


def add_contact_reward(cfg, mode: ContactRewardMode, weight: float) -> None:
  if mode == "off" and weight == 0.0:
    return
  if mode not in ("sugar", "strict") or not math.isfinite(weight) or weight <= 0.0:
    raise ValueError(
      "Contact reward needs sugar or strict mode and a positive finite weight"
    )
  _check_contact_period(cfg)
  cfg.rewards[CONTACT_REWARD_TERM] = RewardTermCfg(
    func=measured_contact_reward, weight=weight, params={"mode": mode}
  )


def contact_reward_spec(cfg) -> tuple[Literal["sugar", "strict"], float] | None:
  term = cfg.rewards.get(CONTACT_REWARD_TERM)
  if term is None:
    return None
  mode = term.params.get("mode")
  if (
    term.func is not measured_contact_reward
    or mode not in ("sugar", "strict")
    or not math.isfinite(term.weight)
    or term.weight <= 0.0
  ):
    raise ValueError("Invalid CarryBox contact reward term")
  _check_contact_period(cfg)
  return mode, term.weight


def add_hand_box_rewards(cfg, pos_weight: float, ori_weight: float) -> None:
  weights = (pos_weight, ori_weight)
  if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
    raise ValueError("Hand-box reward weights must be finite and nonnegative")
  if any(weights) and not cfg.scale_rewards_by_dt:
    raise ValueError("CarryBox hand-box rewards need dt-scaled rewards")
  for name, weight in zip(HAND_BOX_REWARD_TERMS, weights, strict=True):
    if weight > 0.0:
      cfg.rewards[name] = RewardTermCfg(
        func=reward, weight=weight, params={"name": name}
      )


def hand_box_reward_weights(cfg) -> dict[str, float]:
  weights = {}
  for name in HAND_BOX_REWARD_TERMS:
    term = cfg.rewards.get(name)
    if term is None:
      continue
    if (
      term.func is not reward
      or term.params != {"name": name}
      or not cfg.scale_rewards_by_dt
      or not math.isfinite(term.weight)
      or term.weight <= 0.0
    ):
      raise ValueError(f"Invalid CarryBox reward term {name}")
    weights[name] = term.weight
  return weights


def _check_contact_period(cfg) -> None:
  if cfg.decimation != 4 or not math.isclose(cfg.sim.mujoco.timestep, 0.005):
    raise ValueError("Contact reward needs four 5 ms physics substeps per control")
  if not cfg.scale_rewards_by_dt:
    raise ValueError("CarryBox contact reward needs dt-scaled rewards")


def contact_consistency(
  p11: torch.Tensor,
  p00: torch.Tensor,
  intent: torch.Tensor,
  mode: Literal["sugar", "strict"],
) -> torch.Tensor:
  return torch.where(intent, p11, 1.0 - p11 if mode == "sugar" else p00)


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
    self.hand_geometry = (
      self._hand_geometry(env) if hand_box_reward_weights(env.cfg) else None
    )

  def _hand_geometry(self, env) -> HandBoxGeometry:
    model = env.sim.mj_model
    command = env.command_manager.get_term("motion")
    sides = ("left", "right")
    wrists = [f"{side}_wrist_yaw_link" for side in sides]
    geoms = [model.geom(f"robot/{side}_hand_collision").id for side in sides]
    if model.geom_bodyid[geoms].tolist() != [
      model.body(f"robot/{name}").id for name in wrists
    ]:
      raise ValueError(
        "CarryBox rubber-hand meshes must be attached to the wrist links"
      )
    rot = matrix_from_quat(self.post_state.new_tensor(model.geom_quat[geoms]))
    bounds_center = self.post_state.new_tensor(
      model.geom_aabb[geoms].reshape(2, 2, 3)[:, 0]
    )
    point = self.post_state.new_tensor(model.geom_pos[geoms]) + (
      rot @ bounds_center.unsqueeze(-1)
    ).squeeze(-1)
    return HandBoxGeometry(
      [command.cfg.body_names.index(name) for name in wrists], point, rot
    )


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
  hand_geometry = recorder.hand_geometry
  command.post_reward_terms = carrybox_reward_terms(
    body_state,
    recorder.post_state[:, 71:],
    command.robot.data.joint_pos,
    env.action_manager.action,
    env.action_manager.prev_action,
    reference,
    command.robot.data.soft_joint_pos_limits,
    command.reward_anchor_index,
    hand_geometry=hand_geometry,
    contact_intent=(
      command.motion.contact_intent[recorder.pre_frames]
      if hand_geometry is not None
      else None
    ),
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


def measured_contact_reward(env, mode: Literal["sugar", "strict"]) -> torch.Tensor:
  command = prepare_post(env)
  recorder = env.recorder_manager.get_term("carrybox_transition")
  forces = recorder.contact_forces
  if forces.shape[-2:] != (4, 3):
    raise ValueError("CarryBox contact reward needs a complete four-substep history")
  hand_forces = forces[..., :2]
  loaded = hand_forces.amax(dim=-2) > 0.1
  intent = command.motion.contact_intent[recorder.pre_frames]
  score = contact_consistency(
    loaded.all(dim=-1).to(forces.dtype),
    (~loaded.any(dim=-1)).to(forces.dtype),
    intent,
    mode,
  )
  return score.masked_fill(~torch.isfinite(hand_forces).all(dim=(-1, -2)), 0.0)
