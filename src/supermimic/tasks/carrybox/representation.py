"""Generalized robot coordinates plus a free rigid box, with analytic integration."""

from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

from supermimic.representations import (
  GOAL_REL_ORI_DIM,
  GOAL_REL_POS_DIM,
  GenCoordRepresentation,
)
from supermimic.tasks.carrybox.observations import (
  BoxReference,
  box_goal,
  future_box_goal_dim,
)
from supermimic.tasks.carrybox.rewards import (
  CARRYBOX_REWARD_WEIGHTS,
  CARRYBOX_TERMINATION_THRESHOLDS,
  HandBoxGeometry,
  align_reference_bodies,
  carrybox_reward_terms,
  carrybox_termination_errors,
)
from supermimic.utils.gencoord_helpers import compute_gencoord_state
from supermimic.utils.helpers import (
  matrix_to_quat,
  quat_integrate,
  quat_to_rot6d,
  rot6d_to_matrix,
)


class CarryBoxRepresentation(GenCoordRepresentation):
  """Full84 = robot71 + box13; representation83 = robot68 + box15.

  Box features are root-relative position/rotation and world velocities rotated
  into the root frame. Robot height plus relative box pose preserves ground
  geometry. The 41 predictions are velocity increments in the current root frame.
  """

  box_reference: BoxReference = "current"
  critic_uses_box_velocity = True

  LOSS_WEIGHT_CONFIG = {
    **GenCoordRepresentation.LOSS_WEIGHT_CONFIG,
    "box_pos": "nominal_error_box_pos",
    "box_ori": "nominal_error_box_ori",
    "box_lin_vel": "nominal_error_box_lin_vel",
    "box_ang_vel": "nominal_error_box_ang_vel",
  }

  def __init__(self, num_joints: int, default_joint_pos: torch.Tensor):
    if num_joints != 29 or default_joint_pos.shape != (29,):
      raise ValueError("CarryBox requires the 29-joint G1 layout")
    super().__init__(num_joints, default_joint_pos)
    self.full_state_dim = 84
    self.rep_state_dim = 83
    self.prediction_dim = 41
    self._reward_weights = CARRYBOX_REWARD_WEIGHTS
    self._hand_box_geometry: HandBoxGeometry | None = None

  def bind(self, env, sim_context) -> None:
    super().bind(env, sim_context)
    command = env.command_manager.get_term("motion")
    self.box_reference = command.cfg.box_reference
    self._anchor_index = command.reward_anchor_index
    names = command.cfg.body_names
    self._ee_indices = [
      names.index(name)
      for name in (
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
      )
    ]
    self._termination_thresholds = {
      name: env.cfg.terminations[name].params["threshold"]
      for name in CARRYBOX_TERMINATION_THRESHOLDS
    }
    if any(
      value <= 0 or not math.isfinite(value)
      for value in self._termination_thresholds.values()
    ):
      raise ValueError("CarryBox failure thresholds must be finite and positive")
    from .physics import (
      CONTACT_REWARD_TERM,
      CarryBoxTransitionRecorder,
      contact_history,
      contact_reward_spec,
      hand_box_reward_weights,
    )

    actual_weights = {name: term.weight for name, term in env.cfg.rewards.items()}
    if contact_reward_spec(env.cfg) is not None:
      contact_history(env)
      actual_weights.pop(CONTACT_REWARD_TERM)
    shaping_weights = hand_box_reward_weights(env.cfg)
    self._reward_weights = CARRYBOX_REWARD_WEIGHTS | shaping_weights
    if actual_weights != self._reward_weights:
      raise ValueError("CarryBox M0 physics and model reward weights differ")
    self._hand_box_geometry = None
    if shaping_weights:
      recorder = env.recorder_manager.get_term("carrybox_transition")
      if (
        not isinstance(recorder, CarryBoxTransitionRecorder)
        or recorder.hand_geometry is None
      ):
        raise ValueError("Hand-box reward terms need compiled CarryBox hand geometry")
      self._hand_box_geometry = recorder.hand_geometry

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    if full_state.shape[-1] != self.full_state_dim:
      raise ValueError("CarryBox full state must have 84 channels")
    robot, box = full_state[..., :71], full_state[..., 71:]
    root_quat = robot[..., 3:7]
    relative_quat = quat_mul(quat_inv(root_quat), box[..., 3:7])
    return torch.cat(
      [
        compute_gencoord_state(robot),
        quat_apply_inverse(root_quat, box[..., :3] - robot[..., :3]),
        quat_to_rot6d(relative_quat),
        quat_apply_inverse(root_quat, box[..., 7:10]),
        quat_apply_inverse(root_quat, box[..., 10:13]),
      ],
      dim=-1,
    )

  def box_state(self, aux_state: torch.Tensor, rep_state: torch.Tensor) -> torch.Tensor:
    box = rep_state[..., 68:]
    root_quat = aux_state[..., 3:7]
    relative_quat = matrix_to_quat(rot6d_to_matrix(box[..., 3:9]))
    return torch.cat(
      [
        aux_state[..., :3] + quat_apply(root_quat, box[..., :3]),
        quat_mul(root_quat, relative_quat),
        quat_apply(root_quat, box[..., 9:12]),
        quat_apply(root_quat, box[..., 12:15]),
      ],
      dim=-1,
    )

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    robot = super().reconstruct_full_state(aux_state, rep_state[..., :68])
    return torch.cat([robot, self.box_state(aux_state, rep_state)], dim=-1)

  def apply_prediction(self, aux_state, curr_rep_state, prediction, dt):
    next_aux, next_robot_rep = super().apply_prediction(
      aux_state, curr_rep_state[..., :68], prediction[..., :35], dt
    )
    box = self.box_state(aux_state, curr_rep_state)
    root_quat = aux_state[..., 3:7]
    dv = quat_apply(root_quat, prediction[..., 35:38])
    dw = quat_apply(root_quat, prediction[..., 38:41])
    next_box = torch.cat(
      [
        box[..., :3] + (box[..., 7:10] + self.substep_coeff * dv) * dt,
        quat_integrate(box[..., 3:7], box[..., 10:13] + self.substep_coeff * dw, dt),
        box[..., 7:10] + dv,
        box[..., 10:13] + dw,
      ],
      dim=-1,
    )
    next_robot = super().reconstruct_full_state(next_aux, next_robot_rep)
    return next_aux, self.represent(torch.cat([next_robot, next_box], dim=-1))

  def joint_state(self, rep_state):
    return super().joint_state(rep_state[..., :68])

  def world_frame_bodies(self, aux_state, rep_state):
    return super().world_frame_bodies(aux_state, rep_state[..., :68])

  def compute_wm_obs(self, rep_state, aux_state, joint_state, sim_ctx):
    return super().compute_wm_obs(rep_state[..., :68], aux_state, joint_state, sim_ctx)

  def proprio_term_widths(self, num_actions):
    return super().proprio_term_widths(num_actions) + [9]

  def proprio_noise_bounds(self, num_actions, device):
    return torch.cat(
      [
        torch.full((width,), half, device=device)
        for width, half in zip(
          super().proprio_term_widths(num_actions) + [3, 6],
          (0.05, 0.2, 0.01, 0.5, 0.0, 0.05, 0.1),
          strict=True,
        )
      ]
    )

  def compute_actor_sensor(
    self,
    rep_state,
    sim_ctx,
    aux_state=None,
    joint_state=None,
    last_action=None,
    sim_actor_obs=None,
    noisy=False,
  ):
    if self.actor_obs_mode == "rep_state":
      return rep_state
    if sim_actor_obs is None:
      robot_sensor = super().compute_actor_sensor(
        rep_state[..., :68], sim_ctx, aux_state, joint_state, last_action, noisy=False
      )
      obs = torch.cat([robot_sensor, rep_state[..., 68:77]], dim=-1)
    else:
      obs = sim_actor_obs
    return self.add_proprio_noise(obs) if noisy else obs

  def compute_wm_goal(self, motion, motion_times, aux_state):
    wm_goal, actor_goal = super().compute_wm_goal(motion, motion_times, aux_state)
    target = box_goal(
      motion,
      motion_times,
      aux_state[..., :3],
      aux_state[..., 3:7],
      self.box_reference,
      legacy_wm_position=True,
    )
    # Keep the anchor tail intact for shared actor_goal_dim/extract_actor_goal.
    tail = GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
    return (
      torch.cat([wm_goal[..., :-tail], target, wm_goal[..., -tail:]], dim=-1),
      torch.cat(
        [
          actor_goal[..., :-GOAL_REL_ORI_DIM],
          target,
          actor_goal[..., -GOAL_REL_ORI_DIM:],
        ],
        dim=-1,
      ),
    )

  def critic_goal_dim(self, num_goals: int) -> int:
    return num_goals - future_box_goal_dim(self.box_reference)

  def critic_goal(self, goal: torch.Tensor) -> torch.Tensor:
    extra = future_box_goal_dim(self.box_reference)
    if extra == 0:
      return goal
    tail = GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
    return torch.cat([goal[..., : -(tail + extra)], goal[..., -tail:]], dim=-1)

  @property
  def critic_state_dim(self) -> int:
    return (
      self.rep_state_dim if self.critic_uses_box_velocity else self.rep_state_dim - 6
    )

  def critic_state(self, state: torch.Tensor) -> torch.Tensor:
    return state[..., : self.critic_state_dim]

  def reference_state(self, motion, motion_times, aux_state, rep_state):
    bodies = motion.body_state(motion_times)
    ref_box = torch.cat(
      [
        getattr(motion, field)[motion_times]
        for field in (
          "box_pos_w",
          "box_quat_w",
          "box_lin_vel_w",
          "box_ang_vel_w",
        )
      ],
      dim=-1,
    )
    pre_pos, pre_rot, _, _ = self.world_frame_bodies(aux_state, rep_state)
    aligned = align_reference_bodies(
      bodies[0],
      bodies[1],
      pre_pos[..., self._anchor_index, :],
      matrix_to_quat(pre_rot[..., self._anchor_index, :, :]),
      self._anchor_index,
    )
    reference = (*bodies, ref_box, motion.joint_pos[motion_times], *aligned)
    # Keep PRE intent with the pose target until the POST step is scored.
    if self._hand_box_geometry is not None:
      return (*reference, motion.contact_intent[motion_times])
    return reference

  def compute_wm_reward_from_reference(
    self,
    next_rep_state,
    next_aux_state,
    next_joint_state,
    action,
    last_action,
    *reference,
  ):
    terms = carrybox_reward_terms(
      self.world_frame_bodies(next_aux_state, next_rep_state),
      self.box_state(next_aux_state, next_rep_state),
      next_joint_state[..., :29],
      action,
      last_action,
      reference[:8],
      self._soft_joint_pos_limits,
      self._anchor_index,
      hand_geometry=self._hand_box_geometry,
      contact_intent=reference[8] if self._hand_box_geometry is not None else None,
    )
    return self.dt * sum(
      weight * terms[name] for name, weight in self._reward_weights.items()
    )

  def compute_term_prob(self, aux_state, rep_state, *reference, softness):
    pos, rot, _, _ = self.world_frame_bodies(aux_state, rep_state)
    errors = carrybox_termination_errors(
      pos,
      rot,
      self.box_state(aux_state, rep_state),
      reference[:8],
      self._anchor_index,
      self._ee_indices,
    )
    normalized = torch.stack(
      [value / self._termination_thresholds[name] for name, value in errors.items()],
      dim=-1,
    ).amax(-1)
    return torch.sigmoid((normalized - 1) / softness)

  def loss_blocks(self, rep_state, aux_state):
    box = self.box_state(aux_state, rep_state)
    return {
      **super().loss_blocks(rep_state[..., :68], aux_state),
      "box_pos": box[..., :3],
      "box_ori": matrix_from_quat(box[..., 3:7]).flatten(-2, -1) * math.sqrt(0.5),
      "box_lin_vel": box[..., 7:10],
      "box_ang_vel": box[..., 10:13],
    }
