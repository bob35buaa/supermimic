"""Physical and imagined rewards use the same hand classes and PRE intent."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torch import nn

from supermimic.envs.carrybox_world_model_env import CarryBoxWorldModelEnv
from supermimic.tasks.carrybox.physics import (
  add_contact_reward,
  contact_consistency,
  contact_reward_spec,
  measured_contact_reward,
)


@pytest.mark.parametrize(
  "mode, expected", [("sugar", [1, 1, 1, 0]), ("strict", [1, 0, 0, 0])]
)
def test_measured_reward_matches_one_hot_and_uses_recorded_pre_frames(mode, expected):
  forces = torch.zeros(8, 4, 3)
  forces[:, :, 2] = 100.0
  forces[[0, 4], 3, 0] = 0.1
  forces[[1, 3, 5, 7], 3, 0] = 0.2
  forces[[2, 3, 6, 7], 0, 1] = 0.2
  recorder = SimpleNamespace(contact_forces=forces, pre_frames=torch.arange(8))
  intents = torch.tensor([False] * 4 + [True] * 4)
  command = SimpleNamespace(
    _post_step=1,
    time_steps=7 - recorder.pre_frames,
    motion=SimpleNamespace(contact_intent=intents),
  )
  env = SimpleNamespace(
    common_step_counter=1,
    command_manager=SimpleNamespace(get_term=lambda _: command),
    recorder_manager=SimpleNamespace(get_term=lambda _: recorder),
  )
  expected = torch.tensor(expected + [0, 0, 0, 1], dtype=torch.float32)
  probabilities = torch.eye(4).repeat(2, 1)
  torch.testing.assert_close(measured_contact_reward(env, mode), expected)
  torch.testing.assert_close(
    contact_consistency(probabilities[:, 3], probabilities[:, 0], intents, mode),
    expected,
  )
  recorder.contact_forces = forces[:, :3]
  with pytest.raises(ValueError, match="four-substep history"):
    measured_contact_reward(env, mode)


class _ControlledDynamics(nn.Module):
  def __init__(self):
    super().__init__()
    self.contact_head = nn.Linear(1, 4, bias=False)
    with torch.no_grad():
      self.contact_head.weight[:, 0] = torch.tensor([-1.0, 0.0, 0.0, 1.0])
    self.with_contact_calls = 0
    self.state_calls = 0

  def forward(self, rep, action, aux, ctx):
    self.state_calls += 1
    return aux, rep

  def forward_with_contact(self, rep, action, aux, ctx):
    self.with_contact_calls += 1
    return aux, rep, self.contact_head(action)


def _imagination(dynamics, mode, weight, *, ends=(3,), starts=(0, 1)):
  batch = 2
  data = torch.zeros(batch, 1)
  motion = SimpleNamespace(
    contact_intent=torch.tensor([False, True] + [False] * (ends[-1] - 2)),
    motion_ends=torch.tensor(ends),
    body_state=lambda *_: (data, data),
  )
  representation = SimpleNamespace(
    dt=0.02,
    extract_aux_state=lambda s: s,
    represent=lambda s: s,
    joint_state=lambda s: s,
    compute_wm_goal=lambda *_: (data, data),
    reference_state=lambda *_: (data, data),
    compute_actor_sensor=lambda *_, **kwargs: data,
    compute_wm_reward_from_reference=lambda *_: data[:, 0] + 0.04,
    compute_term_prob=lambda *_, **kwargs: data[:, 0],
    critic_state=lambda s: s,
    critic_goal=lambda g: g,
  )
  cfg = SimpleNamespace(
    rewards={"tracking": SimpleNamespace(weight=2.0)},
    terminations={
      n: SimpleNamespace(params={"threshold": 1}) for n in ("anchor_pos", "anchor_ori")
    },
    scale_rewards_by_dt=True,
    decimation=4,
    sim=SimpleNamespace(mujoco=SimpleNamespace(timestep=0.005)),
  )
  add_contact_reward(cfg, mode, weight)
  command = SimpleNamespace(motion=motion, motion_anchor_body_index=0)
  env = SimpleNamespace(
    cfg=cfg,
    unwrapped=SimpleNamespace(
      command_manager=SimpleNamespace(get_term=lambda _: command), step_dt=0.02
    ),
  )
  wm_env = CarryBoxWorldModelEnv(
    dynamics, representation, env, [SimpleNamespace(name="motion")], 1, 0.05
  )
  wm_env.reset(
    TensorDict(
      {
        "state": data,
        "prev_action": data,
        "sim_ctx": data,
        "motion_time": torch.tensor(starts),
        "contact_forces": torch.full((batch, 12), torch.nan),
      },
      batch_size=[batch],
    )
  )
  return wm_env, cfg


@pytest.mark.parametrize("mode, release_bonus", [("sugar", 0.75), ("strict", 0.25)])
def test_imagined_reward_uses_pre_intent_gradients_and_same_ceiling(
  mode, release_bonus
):
  dynamics = _ControlledDynamics().requires_grad_(False)
  env, cfg = _imagination(dynamics, mode, 0.5)
  assert contact_reward_spec(cfg) == (mode, 0.5)
  assert env.max_step_reward == 0.05
  action = torch.zeros(2, 1, requires_grad=True)
  _, rewards, _ = env.step(action)
  torch.testing.assert_close(rewards, 0.04 + 0.01 * torch.tensor([release_bonus, 0.25]))
  assert dynamics.with_contact_calls == 1 and dynamics.state_calls == 0
  assert env.motion_times.tolist() == [1, 2]
  (grad,) = torch.autograd.grad(rewards.sum(), action)
  torch.testing.assert_close(grad[:, 0], torch.tensor([-0.0025, 0.0025]))
  assert all(p.grad is None for p in dynamics.parameters())


def test_default_reward_keeps_state_path_and_optional_reward_requires_head():
  dynamics = _ControlledDynamics()
  dynamics.contact_head = None
  env, cfg = _imagination(dynamics, "off", 0.0)
  assert list(cfg.rewards) == ["tracking"]
  assert env.max_step_reward == 0.04
  _, rewards, _ = env.step(torch.zeros(2, 1))
  torch.testing.assert_close(rewards, torch.full((2,), 0.04))
  assert dynamics.state_calls == 1 and dynamics.with_contact_calls == 0
  with pytest.raises(ValueError, match="requires a C0 contact head"):
    _imagination(dynamics, "strict", 0.5)


def test_imagination_scores_each_final_pre_once_and_never_steps_into_the_next_clip():
  class MovingDynamics(_ControlledDynamics):
    def forward(self, rep, action, aux, ctx):
      return aux + action, rep + action

  env, _ = _imagination(MovingDynamics(), "off", 0.0, ends=(3, 7), starts=(2, 4))
  for index, (valid, done, frames, state) in enumerate(
    [
      ([True, True], [1.0, 0.0], [2, 5], [1.0, 1.0]),
      ([False, True], [1.0, 0.0], [2, 6], [1.0, 2.0]),
      ([False, True], [1.0, 1.0], [2, 6], [1.0, 3.0]),
      ([False, False], [1.0, 1.0], [2, 6], [1.0, 3.0]),
    ]
  ):
    _, reward, term = env.step(torch.ones(2, 1))
    assert env.reference_step_valid.tolist() == valid, index
    assert env.motion_times.tolist() == frames
    torch.testing.assert_close(reward, torch.tensor(valid) * 0.04)
    torch.testing.assert_close(term, torch.tensor(done))
    torch.testing.assert_close(env.rep_state[:, 0], torch.tensor(state))
