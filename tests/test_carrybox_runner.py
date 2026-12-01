"""CarryBox uses its own layout and preserves physical terminal transitions."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tensordict import TensorDict

from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import create_representation
from supermimic.runners.run_config import check_representation_matches
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.sim_context import SimContext


def test_empty_fixed_physics_context_is_not_a_scalar():
  context = SimContext([], []).read(SimpleNamespace(num_envs=2))
  assert context.shape == (2, 0)
  replay = ReplayBuffer(
    {
      "sim_ctx": FieldSpec((0,)),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    },
    4,
    2,
  )
  row = TensorDict(
    {
      "sim_ctx": context,
      "terminated": torch.zeros(2, dtype=torch.bool),
      "truncated": torch.zeros(2, dtype=torch.bool),
    },
    batch_size=[2],
  )
  replay.insert(row)
  assert replay.sample(1, 2)["sim_ctx"].shape == (2, 1, 0)


def test_task_and_state_dimensions_are_checked():
  rep = create_representation("carrybox", 84, 29, 0.02, 4, torch.zeros(29), "proprio")
  assert (rep.full_state_dim, rep.prediction_dim, rep.proprio_obs_dim(29)) == (
    84,
    41,
    102,
  )
  check_representation_matches("SuperMimic-CarryBox-G1", "carrybox")
  with pytest.raises(ValueError, match="carrybox"):
    check_representation_matches("SuperMimic-CarryBox-G1", "gencoord")
  with pytest.raises(ValueError, match="84-state"):
    create_representation("carrybox", 71, 29, 0.02, 4, torch.zeros(29), "proprio")


def test_replay_stores_post_before_reset_not_returned_reset_observation():
  runner = SuperMimicRunner.__new__(SuperMimicRunner)
  runner.cfg = SuperMimicRunnerCfg(representation="carrybox")
  runner.device = "cpu"
  runner._pending_norm_updates = []
  runner.action_manager = SimpleNamespace(action=torch.zeros(2, 29))
  runner.replay_buffer = MagicMock()
  recorder = SimpleNamespace(
    post_state=torch.full((2, 84), 7.0), contact_forces=torch.full((2, 4, 3), 3.0)
  )
  command = SimpleNamespace(time_steps=torch.tensor([3, 5]))
  base = SimpleNamespace(
    command_manager=SimpleNamespace(get_term=lambda _: command),
    recorder_manager=SimpleNamespace(get_term=lambda _: recorder),
  )
  reset_obs = TensorDict({"full_state": torch.zeros(2, 84)}, batch_size=[2])
  runner.env = SimpleNamespace(
    unwrapped=base,
    num_envs=2,
    step=lambda _: (reset_obs, torch.zeros(2), torch.ones(2, dtype=torch.bool), {}),
  )
  actor_td = TensorDict({"history": torch.zeros(2, 1, 102)}, batch_size=[2])
  runner._step_and_store(torch.zeros(2, 29), torch.ones(2, 84), actor_td, {})
  stored = runner.replay_buffer.insert.call_args.args[0]
  assert (stored["next_state"] == 7).all()
  assert (stored["contact_forces"] == 3).all()
  assert stored["terminated"].all()
  assert torch.equal(stored["motion_time"], torch.tensor([3, 5]))
