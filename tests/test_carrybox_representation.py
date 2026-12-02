"""Frame, task-clock, physical-unit and gradient checks for CarryBox M0."""

from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
  subtract_frame_transforms,
)

from supermimic.representations import extract_actor_goal, term_major_to_temporal
from supermimic.tasks.carrybox.observations import carrybox_goal
from supermimic.tasks.carrybox.representation import CarryBoxRepresentation
from supermimic.tasks.carrybox.rewards import (
  CARRYBOX_MAX_REWARD,
  CARRYBOX_REWARD_WEIGHTS,
  CARRYBOX_TERMINATION_THRESHOLDS,
  align_reference_bodies,
  carrybox_reward_terms,
  carrybox_termination_errors,
  rotation_angle,
)
from supermimic.utils.helpers import quat_to_rot6d


def states(batch=3):
  generator = torch.Generator().manual_seed(13)
  state = torch.randn(batch, 84, generator=generator, dtype=torch.float64) * 0.2
  state[:, 2] = 0.8
  for start in (3, 74):
    q = torch.randn(batch, 4, generator=generator, dtype=torch.float64)
    state[:, start : start + 4] = q / q.norm(dim=-1, keepdim=True)
  return state


def representation():
  rep = CarryBoxRepresentation(29, torch.zeros(29, dtype=torch.float64))
  rep.dt = 0.02
  rep.substep_coeff = 0.625
  rep.actor_obs_mode = "proprio"
  return rep


def assert_same_state(actual, expected, atol=1e-10):
  for columns in (slice(0, 3), slice(7, 74), slice(78, 84)):
    torch.testing.assert_close(
      actual[..., columns], expected[..., columns], atol=atol, rtol=atol
    )
  for columns in (slice(3, 7), slice(74, 78)):
    torch.testing.assert_close(
      matrix_from_quat(actual[..., columns]),
      matrix_from_quat(expected[..., columns]),
      atol=atol,
      rtol=atol,
    )


def test_joint_box_roundtrip_and_global_yaw_translation_invariance():
  rep = representation()
  state = states().reshape(1, 3, 84)
  assert_same_state(
    rep.reconstruct_full_state(rep.extract_aux_state(state), rep.represent(state)),
    state,
  )
  transformed = state.clone()
  yaw = torch.tensor([0.8, 0.0, 0.0, 0.6], dtype=state.dtype).expand(
    *state.shape[:-1], 4
  )
  shift = torch.tensor([4.0, -7.0, 0.0], dtype=state.dtype)
  for start in (0, 71):
    transformed[..., start : start + 3] = (
      quat_apply(yaw, state[..., start : start + 3]) + shift
    )
    transformed[..., start + 3 : start + 7] = quat_mul(
      yaw, state[..., start + 3 : start + 7]
    )
  for start in (36, 39, 78, 81):
    transformed[..., start : start + 3] = quat_apply(yaw, state[..., start : start + 3])
  torch.testing.assert_close(rep.represent(transformed), rep.represent(state))


def test_box_semi_implicit_integration_uses_world_velocity_and_substeps():
  rep = representation()
  state = states(1)
  state[:, 3:7] = torch.tensor([0.8, 0.0, 0.0, 0.6])
  state[:, 74:78] = torch.tensor([1.0, 0.0, 0.0, 0.0])
  state[:, 81:] = 0
  delta = torch.zeros(1, 41, dtype=state.dtype)
  delta[:, 35:38] = torch.tensor([0.3, -0.4, 0.2])
  aux, features = rep.apply_prediction(
    rep.extract_aux_state(state), rep.represent(state), delta, 0.02
  )
  actual = rep.reconstruct_full_state(aux, features)
  world_delta = quat_apply(state[:, 3:7], delta[:, 35:38])
  torch.testing.assert_close(
    actual[:, 71:74], state[:, 71:74] + (state[:, 78:81] + 0.625 * world_delta) * 0.02
  )
  torch.testing.assert_close(actual[:, 78:81], state[:, 78:81] + world_delta)
  torch.testing.assert_close(
    matrix_from_quat(actual[:, 74:78]), matrix_from_quat(state[:, 74:78])
  )


def test_actor_sensor_has_pose_but_no_privileged_box_velocity():
  rep = representation()
  state = states()
  actions = torch.ones(3, 29, dtype=state.dtype) * 0.7

  def sensor(s):
    features = rep.represent(s)
    return rep.compute_actor_sensor(
      features, s[:, :0], rep.extract_aux_state(s), rep.joint_state(features), actions
    )

  first = sensor(state)
  assert first.shape == (3, 102)
  torch.testing.assert_close(first[:, 64:93], actions)
  changed = state.clone()
  changed[:, 78:84] += 100
  torch.testing.assert_close(first, sensor(changed))
  changed[:, 71] += 0.1
  assert not torch.equal(first[:, 93:], sensor(changed)[:, 93:])
  assert rep.proprio_noise_bounds(29, "cpu").shape == (102,)


def test_critic_velocity_ablation_keeps_robot_and_box_pose():
  rep = representation()
  state = rep.represent(states())
  torch.testing.assert_close(rep.critic_state(state), state)
  assert rep.critic_state_dim == 83
  rep.critic_uses_box_velocity = False
  assert rep.critic_state_dim == 77
  torch.testing.assert_close(rep.critic_state(state), state[..., :-6])
  assert state.shape[-1] == rep.rep_state_dim


def test_sensor_history_keeps_box_pose_as_one_observation_term():
  rep = representation()
  temporal = torch.arange(2 * 3 * 102).reshape(2, 3, 102).float()
  widths = rep.proprio_term_widths(29)
  assert widths == [3, 3, 29, 29, 29, 9]
  term_major = torch.cat(
    [part.flatten(1) for part in temporal.split(widths, dim=-1)], dim=-1
  )
  torch.testing.assert_close(term_major_to_temporal(term_major, widths, 3), temporal)


def task_case():
  pos = torch.zeros(2, 14, 3, dtype=torch.float64)
  pos[..., 2] = 0.7
  quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=pos.dtype).repeat(2, 14, 1)
  vel = torch.zeros_like(pos)
  box = torch.zeros(2, 13, dtype=pos.dtype)
  box[:, :3] = torch.tensor([0.4, 0.0, 0.3])
  box[:, 3] = 1
  joint = torch.zeros(2, 29, dtype=pos.dtype)
  aligned = align_reference_bodies(pos, quat, pos[:, 7], quat[:, 7], 7)
  reference = (pos, quat, vel, vel, box, joint, *aligned)
  bodies = (pos, matrix_from_quat(quat), vel, vel)
  limits = torch.tensor([-1.0, 1.0], dtype=pos.dtype).repeat(29, 1)
  return bodies, box, joint, reference, limits


def test_sugar_terms_ceiling_global_box_and_pre_step_alignment():
  bodies, box, joint, reference, limits = task_case()
  terms = carrybox_reward_terms(bodies, box, joint, joint, joint, reference, limits)
  total = sum(value * CARRYBOX_REWARD_WEIGHTS[name] for name, value in terms.items())
  torch.testing.assert_close(total, total.new_full((2,), CARRYBOX_MAX_REWARD))
  assert CARRYBOX_MAX_REWARD == 4.125
  moved_box = box.clone()
  moved_box[:, 0] += 0.3
  moved = carrybox_reward_terms(
    bodies, moved_box, joint, joint, joint, reference, limits
  )
  torch.testing.assert_close(
    moved["motion_obj_pos"], torch.exp(torch.full((2,), -1.0, dtype=box.dtype))
  )
  torch.testing.assert_close(moved["obj2body_pos"], moved["motion_obj_pos"])
  moved_body = (bodies[0] + torch.tensor([0.3, 0.0, 0.0]), *bodies[1:])
  # Reference alignment is cached before motion; scoring cannot follow POST XY.
  moved = carrybox_reward_terms(moved_body, box, joint, joint, joint, reference, limits)
  assert (moved["motion_body_pos"] < 0.4).all()
  errors = carrybox_termination_errors(
    *moved_body[:2], box, reference, 7, [3, 6, 10, 13]
  )
  torch.testing.assert_close(
    errors["anchor_pos"], errors["anchor_pos"].new_full((2,), 0.3), atol=2e-8, rtol=0
  )
  torch.testing.assert_close(errors["ee_body_pos"], errors["anchor_pos"])


def test_goal_clip_boundary_current_box_and_actor_extraction():
  rep = representation()
  motion = SimpleNamespace(
    motion_ends=torch.tensor([2, 6]),
    joint_pos=torch.arange(6.0, dtype=torch.float64)[:, None].repeat(1, 29),
    joint_vel=torch.zeros(6, 29, dtype=torch.float64),
    root_pos_w=torch.zeros(6, 3, dtype=torch.float64),
    root_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).repeat(6, 1),
    box_pos_w=torch.arange(6.0, dtype=torch.float64)[:, None].repeat(1, 3),
    box_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).repeat(6, 1),
    contact_intent=torch.tensor([False, True, False, True, False, True]),
  )
  aux = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float64).repeat(
    2, 1
  )
  wm, actor = rep.compute_wm_goal(motion, torch.tensor([1, 2]), aux)
  assert wm.shape == (2, 680) and actor.shape == (2, 650)
  torch.testing.assert_close(actor, extract_actor_goal(wm))
  human = wm[:, :580].reshape(2, 10, 58)
  assert torch.all(human[0, :, :29] == 1)
  assert torch.all(human[1, 1:, :29] == 5)
  torch.testing.assert_close(wm[:, 580:583], motion.box_pos_w[[1, 2]])
  torch.testing.assert_close(wm[:, 589], torch.tensor([1.0, 0.0], dtype=torch.float64))

  motion.box_quat_w[3] = torch.tensor([0.8, 0.0, 0.0, 0.6], dtype=aux.dtype)
  command = SimpleNamespace(
    cfg=SimpleNamespace(box_reference="current"),
    motion=motion,
    time_steps=torch.tensor([1, 2]),
    robot_anchor_pos_w=aux[:, :3],
    robot_anchor_quat_w=aux[:, 3:7],
  )
  env = SimpleNamespace(
    command_manager=SimpleNamespace(get_term=lambda _: command),
    scene=SimpleNamespace(env_origins=torch.zeros_like(aux[:, :3])),
  )
  simulated_goals = {}
  for mode, extra in (
    ("future_position", 27),
    ("future_pose", 81),
    ("future_pose_contiguous", 81),
  ):
    rep.box_reference = command.cfg.box_reference = mode
    wm_goal, actor_goal = rep.compute_wm_goal(motion, command.time_steps, aux)
    simulated_goals[mode] = wm_goal
    assert actor_goal.shape == (2, 650 + extra)
    torch.testing.assert_close(actor_goal, extract_actor_goal(wm_goal))
    torch.testing.assert_close(wm_goal, carrybox_goal(env))
    assert rep.critic_goal_dim(wm_goal.shape[-1]) == 680
    torch.testing.assert_close(rep.critic_goal(wm_goal), wm)
    torch.testing.assert_close(wm_goal[:, :590], wm[:, :590])
    assert (wm_goal[0, 590:617] == 1).all()
  a = simulated_goals["future_position"]
  b = simulated_goals["future_pose"]
  c = simulated_goals["future_pose_contiguous"]
  torch.testing.assert_close(a[:, 590:617], b[:, 590:617])
  assert (b[1, 590:617] == 5).all()
  assert (c[1, 590:599:3] == torch.tensor([3, 4, 5])).all()
  assert not torch.equal(c[1, 617:623], b[1, 617:623])


def test_current_goals_keep_their_legacy_math_and_future_positions_match_bitwise():
  rep = representation()
  aux = states(2).float()[:, :7]
  frames = torch.tensor([3, 24])
  frame_state = states(62).float()
  motion = SimpleNamespace(
    motion_ends=torch.tensor([17, 62]),
    joint_pos=frame_state[:, 7:36],
    joint_vel=frame_state[:, 42:71],
    root_pos_w=frame_state[:, :3],
    root_quat_w=frame_state[:, 3:7],
    box_pos_w=frame_state[:, 71:74],
    box_quat_w=frame_state[:, 74:78],
    contact_intent=torch.arange(62) % 2 == 0,
  )
  root_pos, root_quat = aux[:, :3], aux[:, 3:7]
  target_pos, target_quat = motion.box_pos_w[frames], motion.box_quat_w[frames]
  real_pos, real_quat = subtract_frame_transforms(
    root_pos, root_quat, target_pos, target_quat
  )
  world_pos = quat_apply_inverse(root_quat, target_pos - root_pos)
  world_quat = quat_mul(quat_inv(root_quat), target_quat)
  intent = motion.contact_intent[frames, None].float()
  expected_real = torch.cat([real_pos, quat_to_rot6d(real_quat), intent], dim=-1)
  expected_world = torch.cat([world_pos, quat_to_rot6d(world_quat), intent], dim=-1)
  command = SimpleNamespace(
    cfg=SimpleNamespace(box_reference="current"),
    motion=motion,
    time_steps=frames,
    robot_anchor_pos_w=root_pos,
    robot_anchor_quat_w=root_quat,
  )
  env = SimpleNamespace(
    command_manager=SimpleNamespace(get_term=lambda _: command),
    scene=SimpleNamespace(env_origins=torch.zeros_like(root_pos)),
  )
  world_goals, real_goals = {}, {}
  for mode in ("current", "future_position", "future_pose", "future_pose_contiguous"):
    rep.box_reference = command.cfg.box_reference = mode
    world_goals[mode], _ = rep.compute_wm_goal(motion, frames, aux)
    real_goals[mode] = carrybox_goal(env)
    assert torch.equal(world_goals[mode][:, 580:590], expected_world)
    assert torch.equal(real_goals[mode][:, 580:590], expected_real)

  for goals in (world_goals, real_goals):
    g1 = goals["future_position"][:, 590:617]
    g2 = goals["future_pose"][:, 590:617]
    g3 = goals["future_pose_contiguous"][:, 590:617]
    assert torch.equal(g1, g2)
    assert torch.equal(g2[:, :3], g3[:, 12:15])  # Both reference PRE + 5.
    for mode, stride in (("future_pose", 5), ("future_pose_contiguous", 1)):
      future = (frames[:, None] + torch.arange(1, 10) * stride).minimum(
        torch.tensor([[16], [61]])
      )
      _, prior_quat = subtract_frame_transforms(
        root_pos[:, None, :],
        root_quat[:, None, :].expand(-1, 9, -1),
        motion.box_pos_w[future],
        motion.box_quat_w[future],
      )
      assert torch.equal(goals[mode][:, 617:671], quat_to_rot6d(prior_quat).flatten(1))


def test_prediction_gradient_and_box_loss_channels_are_finite():
  rep = representation()
  state = states()
  delta = torch.zeros(3, 41, dtype=state.dtype, requires_grad=True)
  aux, features = rep.apply_prediction(
    rep.extract_aux_state(state), rep.represent(state), delta, 0.02
  )
  blocks = rep.loss_blocks(features, aux)
  assert set(blocks) == set(rep.LOSS_WEIGHT_CONFIG)
  loss = (
    blocks["box_pos"].square().sum()
    + blocks["box_ori"].sum()
    + blocks["box_lin_vel"].square().sum()
  )
  grad = torch.autograd.grad(loss, delta)[0]
  assert torch.isfinite(grad).all() and grad[:, 35:].abs().sum() > 0
  with pytest.raises(ValueError, match="84 channels"):
    rep.represent(state[:, :71])


def test_soft_failure_has_same_box_threshold_and_finite_reward_gradient():
  rep = representation()
  bodies, box, joint, reference, limits = task_case()
  rep._anchor_index = 7
  rep._ee_indices = [3, 6, 10, 13]
  rep._termination_thresholds = CARRYBOX_TERMINATION_THRESHOLDS
  rep._soft_joint_pos_limits = limits
  rep.world_frame_bodies = lambda *_: bodies
  full = torch.zeros(2, 84, dtype=torch.float64)
  full[:, 3] = 1
  full[:, 71:] = box
  full[:, 71] += torch.tensor([0.2, 0.4])
  aux = rep.extract_aux_state(full)
  features = rep.represent(full).detach().requires_grad_()
  probability = rep.compute_term_prob(aux, features, *reference, softness=0.05)
  assert probability[0] < 0.01 and probability[1] > 0.99
  reward = rep.compute_wm_reward_from_reference(
    features, aux, rep.joint_state(features), joint, joint, *reference
  )
  gradient = torch.autograd.grad((reward - probability).sum(), features)[0]
  assert torch.isfinite(gradient).all() and gradient[:, 68:71].abs().sum() > 0


@pytest.mark.parametrize("angle", [0.0, 1e-8, 1e-4, 0.8, torch.pi - 1e-5, torch.pi])
def test_rotation_reward_gradient_is_finite_at_identity_and_half_turn(angle):
  theta = torch.tensor(angle, dtype=torch.float64, requires_grad=True)
  zero = theta * 0
  quaternion = torch.stack([(theta / 2).cos(), zero, zero, (theta / 2).sin()])
  error = rotation_angle(
    torch.eye(3, dtype=torch.float64), matrix_from_quat(quaternion)
  )
  torch.testing.assert_close(error, theta, atol=1e-12, rtol=1e-12)
  gradient = torch.autograd.grad(torch.exp(-error.square() / 0.4**2), theta)[0]
  assert torch.isfinite(gradient)
