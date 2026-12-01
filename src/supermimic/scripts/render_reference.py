"""Render a local G1 reference in the official scene, without policy or physics."""

from __future__ import annotations

import math
from pathlib import Path

import mediapy as media
import mujoco
import numpy as np
import tyro
from mjlab.scene import Scene
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from PIL import Image, ImageDraw

from supermimic.scripts.prepare_lafan import model_and_fk


def frame_indices(
  frames: int, fps: float, start_seconds: float, duration_seconds: float
) -> range:
  if fps != 50 or start_seconds < 0 or duration_seconds <= 0:
    raise ValueError("Expected 50 Hz, nonnegative start and positive duration")
  start = round(start_seconds * fps)
  end = min(frames, start + math.ceil(duration_seconds * fps))
  if start >= end:
    raise ValueError("Requested interval is outside the reference")
  return range(start, end, 2)


def main(
  motion_file: Path,
  output_file: Path,
  start_seconds: float = 0,
  duration_seconds: float = 10,
) -> None:
  if output_file.exists():
    raise FileExistsError(output_file)
  _, fk = model_and_fk()
  motion = MotionLoader(str(motion_file), fk)
  indices = frame_indices(
    motion.time_step_total, motion.fps, start_seconds, duration_seconds
  )
  cfg = unitree_g1_flat_tracking_env_cfg(play=True)
  cfg.scene.num_envs = 1
  model = Scene(cfg.scene, device="cpu").compile()
  free_joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
  if len(free_joints) != 1:
    raise ValueError("Reference viewer requires exactly one floating-base robot")
  root_adr = model.jnt_qposadr[free_joints[0]]
  joint_adrs = [model.joint(f"robot/{name}").qposadr[0] for name in fk.joint_names]
  data = mujoco.MjData(model)
  camera = mujoco.MjvCamera()
  camera.distance, camera.azimuth, camera.elevation = 2.5, 135, -15
  output_file.parent.mkdir(parents=True, exist_ok=True)
  with mujoco.Renderer(model, height=480, width=640) as renderer:
    with media.VideoWriter(str(output_file), shape=(480, 640), fps=25) as writer:
      for frame in indices:
        data.qpos[root_adr : root_adr + 3] = motion.root_pos_w[frame].numpy()
        data.qpos[root_adr + 3 : root_adr + 7] = motion.root_quat_w[frame].numpy()
        data.qpos[joint_adrs] = motion.joint_pos[frame].numpy()
        mujoco.mj_forward(model, data)
        camera.lookat[:] = data.qpos[root_adr : root_adr + 3]
        renderer.update_scene(data, camera=camera)
        image = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 640, 34), fill="black")
        draw.text(
          (8, 4), "REFERENCE ONLY - kinematic replay, not a policy", fill="white"
        )
        draw.text((8, 19), f"{motion_file.stem}  t={frame / 50:.2f}s", fill="white")
        writer.add_image(np.asarray(image))
  print(f"Rendered {len(indices)} reference frames to {output_file}")


if __name__ == "__main__":
  tyro.cli(main)
