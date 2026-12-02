"""CarryBox actor pose and privileged physical state observations."""

from typing import Literal

import torch
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
  subtract_frame_transforms,
)

from supermimic.representations import (
  NUM_GOAL_FRAMES,
  assemble_anchor_window,
  goal_window_indices,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.utils.helpers import quat_to_rot6d

type BoxReference = Literal[
  "current", "future_position", "future_pose", "future_pose_contiguous"
]


def future_box_goal_dim(box_reference: BoxReference) -> int:
  widths = {
    "current": 0,
    "future_position": 3,
    "future_pose": 9,
    "future_pose_contiguous": 9,
  }
  return (NUM_GOAL_FRAMES - 1) * widths[box_reference]


def box_goal(
  motion,
  frames,
  root_pos,
  root_quat,
  box_reference: BoxReference,
  *,
  legacy_wm_position: bool = False,
):
  root_inverse = quat_inv(root_quat)
  delta = motion.box_pos_w[frames] - root_pos
  # The original imagined and simulator goals use different FP32 formulas.
  box_pos = (
    quat_apply_inverse(root_quat, delta)
    if legacy_wm_position
    else quat_apply(root_inverse, delta)
  )
  box_quat = quat_mul(root_inverse, motion.box_quat_w[frames])
  current = torch.cat(
    [
      box_pos,
      quat_to_rot6d(box_quat),
      motion.contact_intent[frames, None].to(root_pos),
    ],
    dim=-1,
  )
  if box_reference == "current":
    return current

  indices = (
    goal_window_indices(motion, frames, stride=1)
    if box_reference == "future_pose_contiguous"
    else goal_window_indices(motion, frames)
  )[:, 1:]
  root_pos = root_pos[:, None, :]
  root_quat = root_quat[:, None, :].expand(-1, indices.shape[1], -1)
  future_pos = quat_apply_inverse(root_quat, motion.box_pos_w[indices] - root_pos)
  if box_reference == "future_position":
    return torch.cat([current, future_pos.flatten(start_dim=-2)], dim=-1)
  future_quat = quat_mul(quat_inv(root_quat), motion.box_quat_w[indices])
  return torch.cat(
    [
      current,
      future_pos.flatten(start_dim=-2),
      quat_to_rot6d(future_quat).flatten(start_dim=-2),
    ],
    dim=-1,
  )


def box_state(env):
  data = env.scene["box"].data
  return torch.cat(
    [
      data.root_link_pos_w - env.scene.env_origins,
      data.root_link_quat_w,
      data.root_link_lin_vel_w,
      data.root_link_ang_vel_w,
    ],
    dim=-1,
  )


def box_pose_b(env):
  robot, box = env.scene["robot"].data, env.scene["box"].data
  pos, quat = subtract_frame_transforms(
    robot.root_link_pos_w,
    robot.root_link_quat_w,
    box.root_link_pos_w,
    box.root_link_quat_w,
  )
  return torch.cat([pos, quat_to_rot6d(quat)], dim=-1)


def carrybox_goal(env):
  command = env.command_manager.get_term("motion")
  motion, frames = command.motion, command.time_steps
  origin = env.scene.env_origins
  root_pos = command.robot_anchor_pos_w - origin
  root_quat = command.robot_anchor_quat_w
  target_pos, target_quat = motion_anchor_window(motion, frames)
  rel_pos, rel_ori = assemble_anchor_window(
    root_pos, root_quat, target_pos, target_quat
  )
  # Keep anchor tails last so the existing actor-goal extraction remains valid.
  return torch.cat(
    [
      motion_goal_window(motion, frames),
      box_goal(motion, frames, root_pos, root_quat, command.cfg.box_reference),
      rel_pos,
      rel_ori,
    ],
    dim=-1,
  )
