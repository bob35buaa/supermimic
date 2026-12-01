"""CarryBox actor pose and privileged physical state observations."""

import torch
from mjlab.utils.lab_api.math import subtract_frame_transforms

from supermimic.representations import (
  assemble_anchor_window,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.utils.helpers import quat_to_rot6d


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
  box_pos, box_quat = subtract_frame_transforms(
    root_pos, root_quat, motion.box_pos_w[frames], motion.box_quat_w[frames]
  )
  target_pos, target_quat = motion_anchor_window(motion, frames)
  rel_pos, rel_ori = assemble_anchor_window(
    root_pos, root_quat, target_pos, target_quat
  )
  # Keep anchor tails last so the existing actor-goal extraction remains valid.
  return torch.cat(
    [
      motion_goal_window(motion, frames),
      box_pos,
      quat_to_rot6d(box_quat),
      motion.contact_intent[frames, None].float(),
      rel_pos,
      rel_ori,
    ],
    dim=-1,
  )
