"""CPU contracts for the R1/R2 hand–box geometry terms."""

import math

import mujoco
import pytest
import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_mul

from supermimic.tasks.carrybox.env_cfg import carrybox_env_cfg, get_carrybox_robot_spec
from supermimic.tasks.carrybox.physics import (
  add_hand_box_rewards,
  hand_box_reward_weights,
)
from supermimic.tasks.carrybox.rewards import (
  CARRYBOX_REWARD_WEIGHTS,
  carrybox_hand_box_terms,
)


def _yaw(angle):
  half = angle / 2
  zero = torch.zeros_like(half)
  return torch.stack((half.cos(), zero, zero, half.sin()), dim=-1)


@pytest.mark.parametrize(
  ("pos", "ori", "expected"),
  [
    (0.0, 0.0, {}),
    (0.125, 0.0, {"hand_box_pos": 0.125}),
    (0.0, 0.05, {"hand_box_ori": 0.05}),
    (0.125, 0.05, {"hand_box_pos": 0.125, "hand_box_ori": 0.05}),
  ],
)
def test_hand_box_reward_config_preserves_baseline_terms(pos, ori, expected):
  cfg = carrybox_env_cfg()
  add_hand_box_rewards(cfg, pos, ori)
  assert hand_box_reward_weights(cfg) == expected
  assert {name: term.weight for name, term in cfg.rewards.items()} == (
    CARRYBOX_REWARD_WEIGHTS | expected
  )


def test_invalid_hand_box_weights_do_not_partially_change_the_config():
  cfg = carrybox_env_cfg()
  for invalid in (-0.1, float("inf"), float("nan")):
    with pytest.raises(ValueError, match="finite and nonnegative"):
      add_hand_box_rewards(cfg, 0.125, invalid)
  cfg.scale_rewards_by_dt = False
  with pytest.raises(ValueError, match="dt-scaled rewards"):
    add_hand_box_rewards(cfg, 0.125, 0.125)
  assert not hand_box_reward_weights(cfg)


@pytest.fixture(scope="module")
def rubber_hands():
  model = get_carrybox_robot_spec().compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  geoms = [model.geom(f"{side}_hand_collision").id for side in ("left", "right")]
  wrists = [model.body(f"{side}_wrist_yaw_link").id for side in ("left", "right")]
  assert model.geom_bodyid[geoms].tolist() == wrists
  geom_rot = matrix_from_quat(torch.from_numpy(model.geom_quat[geoms]))
  mesh_center = torch.from_numpy(model.geom_aabb[geoms].reshape(2, 2, 3)[:, 0])
  local_point = torch.from_numpy(model.geom_pos[geoms]) + (
    geom_rot @ mesh_center.unsqueeze(-1)
  ).squeeze(-1)
  world_points = torch.from_numpy(data.geom_xpos[geoms]) + (
    torch.from_numpy(data.geom_xmat[geoms].reshape(2, 3, 3)) @ mesh_center.unsqueeze(-1)
  ).squeeze(-1)
  return (
    torch.from_numpy(data.xpos[wrists]),
    torch.from_numpy(data.xquat[wrists]),
    local_point,
    geom_rot,
    world_points,
  )


def test_hand_box_position_and_orientation_are_independent_and_gated(rubber_hands):
  wrist_pos, wrist_quat, hand_point, hand_rot, pad_pos = rubber_hands
  wrist_rot = matrix_from_quat(wrist_quat)
  torch.testing.assert_close(
    wrist_pos + (wrist_rot @ hand_point.unsqueeze(-1)).squeeze(-1), pad_pos
  )
  box = wrist_pos.new_tensor([0.25, 0.03, 0.22, 1.0, 0.0, 0.0, 0.0])
  distance = wrist_pos.new_tensor(0.05, requires_grad=True)
  angle = wrist_pos.new_tensor(0.35, requires_grad=True)
  left_shift = distance * wrist_pos.new_tensor([[1, 0, 0], [0, 0, 0]])
  right_rot = matrix_from_quat(_yaw(angle)) @ wrist_rot[1]
  compensated_pos = pad_pos[1] - right_rot @ hand_point[1]
  pos = torch.stack(
    (wrist_pos + left_shift, torch.stack((wrist_pos[0], compensated_pos)), wrist_pos)
  )
  rot = torch.stack((wrist_rot, torch.stack((wrist_rot[0], right_rot)), wrist_rot))

  terms = carrybox_hand_box_terms(
    pos,
    rot,
    box,
    wrist_pos,
    wrist_quat,
    box,
    hand_point_wrist=hand_point,
    hand_rot_wrist=hand_rot,
    contact_intent=torch.tensor([True, True, False]),
  )
  score = math.exp(-0.5)
  torch.testing.assert_close(terms["hand_box_pos"], wrist_pos.new_tensor([score, 1, 0]))
  torch.testing.assert_close(terms["hand_box_ori"], wrist_pos.new_tensor([1, score, 0]))
  distance_grad, angle_grad = torch.autograd.grad(
    (terms["hand_box_pos"] + terms["hand_box_ori"]).sum(), (distance, angle)
  )
  torch.testing.assert_close(distance_grad, distance.new_tensor(-score / 0.05))
  torch.testing.assert_close(angle_grad, angle.new_tensor(-score / 0.35))


def test_hand_box_terms_are_invariant_to_joint_rigid_motion_of_hands_and_box(
  rubber_hands,
):
  wrist_pos, wrist_quat, hand_point, hand_rot, _ = rubber_hands
  box = torch.cat(
    (wrist_pos.new_tensor([0.4, 0.1, 0.2]), _yaw(wrist_pos.new_tensor(-0.3)))
  )
  world_quat = _yaw(wrist_pos.new_tensor(0.8))
  world_rot = matrix_from_quat(world_quat)
  offset = wrist_pos.new_tensor([0.1, -0.5, 0.3])
  terms = carrybox_hand_box_terms(
    (world_rot @ wrist_pos.T).T + offset,
    world_rot @ matrix_from_quat(wrist_quat),
    torch.cat((world_rot @ box[:3] + offset, -quat_mul(world_quat, box[3:7]))),
    wrist_pos,
    wrist_quat,
    box,
    hand_point_wrist=hand_point,
    hand_rot_wrist=hand_rot,
    contact_intent=torch.tensor(True),
  )
  for score in terms.values():
    torch.testing.assert_close(score, wrist_pos.new_ones(()))
