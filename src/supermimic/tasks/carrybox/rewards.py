"""Shared SUGAR CarryBox terms for physics and differentiable imagination.

Terms are unweighted and not dt-scaled. Sensor/history, torque and acceleration
terms are intentionally absent from both paths in the M0 baseline.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.utils.helpers import small_matmul

CARRYBOX_REWARD_WEIGHTS = {
  "motion_joint_pos": 0.125,
  "motion_global_anchor_pos": 0.25,
  "motion_global_anchor_ori": 0.25,
  "motion_body_pos": 0.25,
  "motion_body_ori": 0.25,
  "motion_body_lin_vel": 0.25,
  "motion_body_ang_vel": 0.25,
  "motion_obj_pos": 0.5,
  "motion_obj_ori": 0.5,
  "motion_obj_lin_vel": 0.5,
  "motion_obj_ang_vel": 0.5,
  "obj2body_pos": 0.25,
  "obj2body_ori": 0.25,
  "action_rate_l2": -0.1,
  "joint_limit": -10.0,
}
CARRYBOX_MAX_REWARD = sum(w for w in CARRYBOX_REWARD_WEIGHTS.values() if w > 0)
HAND_BOX_REWARD_TERMS = ("hand_box_pos", "hand_box_ori")
CARRYBOX_TERMINATION_THRESHOLDS = {
  "anchor_pos": 0.3,
  "anchor_ori": 0.8,
  "ee_body_pos": 0.3,
  "obj_pos": 0.3,
  "obj_ori": 0.8,
}


class HandBoxGeometry(NamedTuple):
  wrist_indices: list[int]
  point_wrist: torch.Tensor
  rot_wrist: torch.Tensor


def rotation_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  relative = small_matmul(a.transpose(-1, -2), b)
  skew = torch.stack(
    [
      relative[..., 2, 1] - relative[..., 1, 2],
      relative[..., 0, 2] - relative[..., 2, 0],
      relative[..., 1, 0] - relative[..., 0, 1],
    ],
    dim=-1,
  )
  sine = 0.5 * torch.linalg.vector_norm(skew, dim=-1)
  cosine = 0.5 * (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
  return torch.atan2(sine, cosine)


def _apply(rotation: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
  return small_matmul(rotation, vector.unsqueeze(-1)).squeeze(-1)


def carrybox_hand_box_terms(
  wrist_pos_w: torch.Tensor,
  wrist_rot_w: torch.Tensor,
  box_state: torch.Tensor,
  ref_wrist_pos_w: torch.Tensor,
  ref_wrist_quat_w: torch.Tensor,
  ref_box_state: torch.Tensor,
  *,
  hand_point_wrist: torch.Tensor,
  hand_rot_wrist: torch.Tensor,
  contact_intent: torch.Tensor,
) -> dict[str, torch.Tensor]:
  """Match POST hand geometry to the box-relative PRE reference geometry.

  Wrist arrays have a left/right axis before the position, matrix or wxyz
  quaternion dimensions. The reference wrists and box come from the same
  original target frame. The fixed wrist-local point (2, 3) and rotation
  (2, 3, 3) are from the compiled rubber-hand collision meshes. Use the
  mesh bounds center transformed by geom_quat and geom_pos as the point.
  Both box states start with the world position and wxyz quaternion.

  Each unweighted score is in [0, 1], with zero outside the boolean PRE
  contact intent. Prototype scales are 5 cm and 0.35 rad.
  """

  def in_box(wrist_pos, wrist_rot, box):
    world_to_box = matrix_from_quat(box[..., 3:7]).transpose(-1, -2).unsqueeze(-3)
    hand_pos = wrist_pos + _apply(wrist_rot, hand_point_wrist)
    hand_rot = small_matmul(wrist_rot, hand_rot_wrist)
    return (
      _apply(world_to_box, hand_pos - box[..., None, :3]),
      small_matmul(world_to_box, hand_rot),
    )

  point, rotation = in_box(wrist_pos_w, wrist_rot_w, box_state)
  ref_point, ref_rotation = in_box(
    ref_wrist_pos_w, matrix_from_quat(ref_wrist_quat_w), ref_box_state
  )
  pos_error = (point - ref_point).square().sum(-1).mean(-1)
  ori_error = rotation_angle(rotation, ref_rotation).square().mean(-1)
  return {
    "hand_box_pos": torch.where(contact_intent, torch.exp(-pos_error / 0.05**2), 0.0),
    "hand_box_ori": torch.where(contact_intent, torch.exp(-ori_error / 0.35**2), 0.0),
  }


def align_reference_bodies(
  reference_pos: torch.Tensor,
  reference_quat: torch.Tensor,
  pre_anchor_pos: torch.Tensor,
  pre_anchor_quat: torch.Tensor,
  anchor_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Cache SUGAR's XY/yaw body target using the PRE-step torso anchor."""
  ref_anchor = reference_pos[..., anchor_index, :]
  rotation = matrix_from_quat(
    yaw_quat(quat_mul(pre_anchor_quat, quat_inv(reference_quat[..., anchor_index, :])))
  ).unsqueeze(-3)
  origin = torch.cat([pre_anchor_pos[..., :2], ref_anchor[..., 2:3]], dim=-1)
  positions = origin.unsqueeze(-2) + _apply(
    rotation, reference_pos - ref_anchor.unsqueeze(-2)
  )
  return positions, small_matmul(rotation, matrix_from_quat(reference_quat))


def carrybox_reward_terms(
  body_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
  box_state: torch.Tensor,
  joint_pos: torch.Tensor,
  action: torch.Tensor,
  prev_action: torch.Tensor,
  reference: tuple[torch.Tensor, ...],
  soft_joint_pos_limits: torch.Tensor,
  anchor_index: int = 7,
  *,
  hand_geometry: HandBoxGeometry | None = None,
  contact_intent: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
  """Score POST state against PRE reference; body rotations are matrices.

  ``reference`` is (body_pos, body_quat, body_lin_vel, body_ang_vel,
  box_state, joint_pos, aligned_body_pos, aligned_body_rotmat).
  Box layout is world position, wxyz quaternion, linear/angular velocity.
  """
  pos, rot, lin, ang = body_state
  ref_pos, ref_quat, ref_lin, ref_ang, ref_box, ref_joint, aligned_pos, aligned_rot = (
    reference
  )
  ref_rot = matrix_from_quat(ref_quat)
  box_rot, ref_box_rot = (
    matrix_from_quat(box_state[..., 3:7]),
    matrix_from_quat(ref_box[..., 3:7]),
  )
  box_local = _apply(rot.transpose(-1, -2), box_state[..., None, :3] - pos)
  ref_box_local = _apply(ref_rot.transpose(-1, -2), ref_box[..., None, :3] - ref_pos)
  relative_box_rot = small_matmul(rot.transpose(-1, -2), box_rot.unsqueeze(-3))
  ref_relative_box_rot = small_matmul(
    ref_rot.transpose(-1, -2), ref_box_rot.unsqueeze(-3)
  )

  def squared(delta):
    return delta.square().sum(-1)

  errors_and_stds = {
    "motion_joint_pos": (squared(joint_pos - ref_joint), 0.6),
    "motion_global_anchor_pos": (
      squared(pos[..., anchor_index, :] - ref_pos[..., anchor_index, :]),
      0.3,
    ),
    "motion_global_anchor_ori": (
      rotation_angle(
        rot[..., anchor_index, :, :], ref_rot[..., anchor_index, :, :]
      ).square(),
      0.4,
    ),
    "motion_body_pos": (squared(pos - aligned_pos).mean(-1), 0.3),
    "motion_body_ori": (rotation_angle(rot, aligned_rot).square().mean(-1), 0.4),
    "motion_body_lin_vel": (squared(lin - ref_lin).mean(-1), 1.0),
    "motion_body_ang_vel": (squared(ang - ref_ang).mean(-1), 3.14),
    "motion_obj_pos": (squared(box_state[..., :3] - ref_box[..., :3]), 0.3),
    "motion_obj_ori": (rotation_angle(box_rot, ref_box_rot).square(), 0.4),
    "motion_obj_lin_vel": (squared(box_state[..., 7:10] - ref_box[..., 7:10]), 1.0),
    "motion_obj_ang_vel": (squared(box_state[..., 10:13] - ref_box[..., 10:13]), 3.14),
    "obj2body_pos": (squared(box_local - ref_box_local).mean(-1), 0.3),
    "obj2body_ori": (
      rotation_angle(relative_box_rot, ref_relative_box_rot).square().mean(-1),
      0.4,
    ),
  }
  terms = {
    name: torch.exp(-error / std**2) for name, (error, std) in errors_and_stds.items()
  }
  lo, hi = soft_joint_pos_limits.unbind(-1)
  terms["action_rate_l2"] = squared(action - prev_action)
  terms["joint_limit"] = (
    (lo - joint_pos).clamp_min(0) + (joint_pos - hi).clamp_min(0)
  ).sum(-1)
  if hand_geometry is not None:
    if contact_intent is None:
      raise ValueError("Hand-box rewards require PRE contact intent")
    wrists = hand_geometry.wrist_indices
    terms.update(
      carrybox_hand_box_terms(
        pos[..., wrists, :],
        rot[..., wrists, :, :],
        box_state,
        ref_pos[..., wrists, :],
        ref_quat[..., wrists, :],
        ref_box,
        hand_point_wrist=hand_geometry.point_wrist,
        hand_rot_wrist=hand_geometry.rot_wrist,
        contact_intent=contact_intent,
      )
    )
  return terms


def carrybox_termination_errors(
  body_pos: torch.Tensor,
  body_rot: torch.Tensor,
  box_state: torch.Tensor,
  reference: tuple[torch.Tensor, ...],
  anchor_index: int,
  ee_indices: list[int],
) -> dict[str, torch.Tensor]:
  ref_pos, ref_quat, _, _, ref_box, _, aligned_pos, _ = reference
  ref_rot = matrix_from_quat(ref_quat)
  return {
    "anchor_pos": (body_pos[..., anchor_index, :] - ref_pos[..., anchor_index, :]).norm(
      dim=-1
    ),
    "anchor_ori": (
      body_rot[..., anchor_index, 2, 2] - ref_rot[..., anchor_index, 2, 2]
    ).abs(),
    "ee_body_pos": (body_pos[..., ee_indices, :] - aligned_pos[..., ee_indices, :])
    .norm(dim=-1)
    .amax(-1),
    "obj_pos": (box_state[..., :3] - ref_box[..., :3]).norm(dim=-1),
    "obj_ori": rotation_angle(
      matrix_from_quat(box_state[..., 3:7]), matrix_from_quat(ref_box[..., 3:7])
    ),
  }
