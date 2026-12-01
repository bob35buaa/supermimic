"""CarryBox clip boundaries, sensor timing and scene contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.tasks.carrybox.commands import CarryBoxMotionCommand, load_box_fields
from supermimic.tasks.carrybox.env_cfg import carrybox_env_cfg, get_carrybox_robot_spec
from supermimic.tasks.carrybox.physics import contact_history
from supermimic.tasks.carrybox.rewards import (
  CARRYBOX_REWARD_WEIGHTS,
  CARRYBOX_TERMINATION_THRESHOLDS,
)


def write_box_clip(path, length, x):
  pos = np.zeros((length, 3), dtype=np.float32)
  pos[:, 0] = x
  quat = np.zeros((length, 4), dtype=np.float32)
  quat[:, 0] = 1
  np.savez(
    path,
    box_pos_w=pos,
    box_quat_w=quat,
    box_lin_vel_w=np.zeros_like(pos),
    box_ang_vel_w=np.zeros_like(pos),
    contact_intent=np.arange(length) % 2,
  )


def test_object_clips_follow_robot_order_and_reject_bad_arrays(tmp_path):
  a, b = tmp_path / "a.npz", tmp_path / "b.npz"
  write_box_clip(a, 3, 1)
  write_box_clip(b, 5, 2)
  motion = SimpleNamespace(motion_ends=torch.tensor([5, 8]))
  load_box_fields(motion, [str(b), str(a)], "cpu")
  assert motion.box_state.shape == (8, 13)
  assert motion.box_state[:, 0].tolist() == [2] * 5 + [1] * 3
  assert motion.contact_intent.dtype == torch.bool
  with pytest.raises(ValueError, match="invalid box_pos_w"):
    load_box_fields(motion, [str(a), str(b)], "cpu")
  with np.load(b) as raw:
    arrays = dict(raw)
  arrays["box_quat_w"][2] = 0
  np.savez(b, **arrays)
  with pytest.raises(ValueError, match="unit wxyz"):
    load_box_fields(motion, [str(b), str(a)], "cpu")


def test_command_clamps_at_each_clip_end_without_teleport():
  command = CarryBoxMotionCommand.__new__(CarryBoxMotionCommand)
  command._env = SimpleNamespace(num_envs=2, device="cpu")
  command.motion = SimpleNamespace(motion_ends=torch.tensor([3, 8]))
  command.time_steps = torch.tensor([1, 7])
  command._pending_forward = False
  command.cfg = SimpleNamespace(sampling_mode="start")
  command.set_time_steps = lambda ids, frames: command.time_steps.__setitem__(
    ids, frames
  )
  command.update_relative_body_poses = lambda: None
  command._update_command()
  assert command.time_steps.tolist() == [2, 7]
  command._update_command()
  assert command.time_steps.tolist() == [2, 7]


def test_contact_history_preserves_simultaneous_substeps_and_signed_support():
  history = {}
  for name in ("left_hand_box", "right_hand_box", "box_ground"):
    history[name] = torch.zeros(1, 1, 4, 3)
  history["left_hand_box"][0, 0, 0, 0] = 2
  history["right_hand_box"][0, 0, 1, 0] = 3
  history["box_ground"][0, 0, :, 2] = torch.tensor([-4.905, -4.8, 1.0, 0.0])
  scene = {
    name: SimpleNamespace(data=SimpleNamespace(force_history=h))
    for name, h in history.items()
  }
  env = SimpleNamespace(scene=scene, cfg=SimpleNamespace(decimation=4))
  actual = contact_history(env)
  assert actual.shape == (1, 4, 3)
  assert not ((actual[..., 0] > 0.1) & (actual[..., 1] > 0.1)).any()
  torch.testing.assert_close(actual[0, :, 2], torch.tensor([0.0, 0.0, 4.8, 4.905]))
  scene["left_hand_box"].data.force_history = None
  with pytest.raises(ValueError, match="missing full control-period"):
    contact_history(env)


def test_fixed_scene_contract_and_sugar_palm_geometry():
  cfg = carrybox_env_cfg()
  assert not cfg.events
  assert cfg.sim.mujoco.timestep * cfg.decimation == 0.02
  assert {
    name: term.weight for name, term in cfg.rewards.items()
  } == CARRYBOX_REWARD_WEIGHTS
  assert all(
    cfg.terminations[name].params["threshold"] == value
    for name, value in CARRYBOX_TERMINATION_THRESHOLDS.items()
  )
  assert cfg.commands["motion"].joint_position_range == (0.0, 0.0)
  assert (
    cfg.commands["motion"].pose_range == cfg.commands["motion"].velocity_range == {}
  )
  assert "carrybox_transition" in cfg.recorders
  assert all(sensor.history_length == cfg.decimation for sensor in cfg.scene.sensors)
  assert all(sensor.secondary_policy == "error" for sensor in cfg.scene.sensors)
  spec = get_carrybox_robot_spec()
  assert not spec.equalities
  for side, sign in (("left", 1), ("right", -1)):
    geom = spec.geom(side + "_hand_collision")
    assert geom.meshname == side + "_rubber_hand"
    np.testing.assert_allclose(geom.pos, [0.0415, sign * 0.003, 0])
