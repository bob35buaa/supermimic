"""Joint robot/object reference clips and synchronized reference-state resets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import (
  MotionCommand,
  MotionCommandCfg,
  resolve_motion_file,
)

from .observations import BoxReference
from .rewards import align_reference_bodies

BOX_FIELDS = ("box_pos_w", "box_quat_w", "box_lin_vel_w", "box_ang_vel_w")


def load_box_fields(motion, source, device: str) -> None:
  """Append checked object arrays in exactly the robot loader's clip order."""
  fields = {name: [] for name in (*BOX_FIELDS, "contact_intent")}
  lengths = torch.diff(motion.motion_ends, prepend=motion.motion_ends.new_zeros(1))
  files = resolve_motion_file(source)
  if len(files) != len(lengths):
    raise ValueError("CarryBox requires individual NPZ clips, not packed directories")
  for path, length in zip(files, lengths.tolist(), strict=True):
    with np.load(path) as clip:
      for name, width in zip(BOX_FIELDS, (3, 4, 3, 3), strict=True):
        value = clip[name]
        if value.shape != (length, width) or not np.isfinite(value).all():
          raise ValueError(f"{path}: invalid {name} shape or finite values")
        fields[name].append(value)
      quat = fields["box_quat_w"][-1]
      if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-4):
        raise ValueError(f"{path}: box quaternion is not unit wxyz")
      intent = clip["contact_intent"]
      if intent.shape != (length,) or not np.isin(intent, (0, 1)).all():
        raise ValueError(f"{path}: invalid contact_intent")
      fields["contact_intent"].append(intent)
  for name, chunks in fields.items():
    dtype = torch.bool if name == "contact_intent" else torch.float32
    setattr(
      motion, name, torch.as_tensor(np.concatenate(chunks), dtype=dtype, device=device)
    )
  motion.box_state = torch.cat([getattr(motion, name) for name in BOX_FIELDS], dim=-1)


class CarryBoxMotionCommand(MotionCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    load_box_fields(self.motion, cfg.motion_file, self.device)
    self.box = env.scene["box"]
    self.reward_anchor_index = cfg.body_names.index("torso_link")
    self.ee_indices = [
      cfg.body_names.index(name)
      for name in (
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
      )
    ]
    self._post_step = -1
    self.update_relative_body_poses()

  def _write_reference_state_to_sim(self, env_ids, *robot_state):
    super()._write_reference_state_to_sim(env_ids, *robot_state)
    state = self.motion.box_state[self.time_steps[env_ids]].clone()
    state[:, :3] += self._env.scene.env_origins[env_ids]
    self.box.write_root_state_to_sim(state, env_ids=env_ids)
    self.box.reset(env_ids=env_ids)

  def update_relative_body_poses(self):
    super().update_relative_body_poses()
    if not hasattr(self, "reward_anchor_index"):
      return
    anchor = self.reward_anchor_index
    self.aligned_body_pos, self.aligned_body_rot = align_reference_bodies(
      self._body_pos_w,
      self._body_quat_w,
      self.robot_body_pos_w[:, anchor] - self._env.scene.env_origins,
      self.robot_body_quat_w[:, anchor],
      anchor,
    )

  def reference(self):
    return (
      self._body_pos_w,
      self._body_quat_w,
      self._body_lin_vel_w,
      self._body_ang_vel_w,
      self.motion.box_state[self.time_steps],
      self.joint_pos,
      self.aligned_body_pos,
      self.aligned_body_rot,
    )

  def _update_command(self, env_ids=None):
    ids = (
      torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    )
    clip = torch.searchsorted(self.motion.motion_ends, self.time_steps[ids], right=True)
    last = self.motion.motion_ends[clip] - 1
    self.set_time_steps(ids, torch.minimum(self.time_steps[ids] + 1, last))
    if self._pending_forward:
      self._pending_forward = False
      self._env.sim.forward()
    self.update_relative_body_poses()
    if env_ids is None and self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed
        + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()


@dataclass(kw_only=True)
class CarryBoxMotionCommandCfg(MotionCommandCfg):
  box_reference: BoxReference = "current"

  def build(self, env):
    return CarryBoxMotionCommand(self, env)
