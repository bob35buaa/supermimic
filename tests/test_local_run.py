"""Offline runs preserve configs, checkpoints and the final collection count."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import cloudpickle
import pytest
import torch

from supermimic.runners import supermimic_runner as runner_module
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train import TrainConfig
from supermimic.utils import wandb_artifacts


@pytest.mark.parametrize("mode", ["offline", "disabled", "dryrun"])
def test_offline_artifacts_do_not_touch_wandb_api(monkeypatch, mode):
  run = SimpleNamespace(settings=SimpleNamespace(mode=mode))
  monkeypatch.setattr(wandb_artifacts.wandb, "run", run)
  api = MagicMock(side_effect=AssertionError("network access"))
  artifact = MagicMock(side_effect=AssertionError("artifact staging"))
  monkeypatch.setattr(wandb_artifacts.wandb, "Api", api)
  monkeypatch.setattr(wandb_artifacts.wandb, "Artifact", artifact)
  wandb_artifacts.log_model_artifact(["unused.pt"])
  api.assert_not_called()
  artifact.assert_not_called()


def test_local_config_roundtrip_preserves_observation_closures(tmp_path, monkeypatch):
  config = TrainConfig.from_task("SuperMimic-GenCoord-G1")
  config.env.commands["motion"].motion_file = "/local/motions/*.npz"
  config.env.scene.num_envs = 64
  runner = SuperMimicRunner.__new__(SuperMimicRunner)
  runner.cfg = config.runner
  runner.env = SimpleNamespace(cfg=config.env, num_envs=64)
  runner.task_id = "SuperMimic-GenCoord-G1"
  runner.device = "cpu"
  runner.registry_name = "unused-in-offline-mode"
  monkeypatch.setattr(runner_module.wandb, "init", MagicMock())
  monkeypatch.setattr(
    runner_module.wandb,
    "run",
    SimpleNamespace(settings=SimpleNamespace(mode="offline")),
  )
  api = MagicMock(side_effect=AssertionError("network access"))
  monkeypatch.setattr(runner_module.wandb, "Api", api)
  runner._init_wandb(tmp_path)

  saved = json.loads((tmp_path / "config.json").read_text())
  assert saved["seed"] == 0
  assert saved["num_envs"] == 64
  assert load_runner_cfg(saved) == config.runner
  with (tmp_path / "env.pkl").open("rb") as file:
    rebuilt = cloudpickle.load(file)
  assert rebuilt.commands["motion"].motion_file == "/local/motions/*.npz"
  assert rebuilt.scene.num_envs == 64
  term = rebuilt.observations["full_state"].terms["root_pos"]
  # The closure still captures both the data attribute and origin subtraction.
  fake_env = SimpleNamespace(
    scene=MagicMock(
      __getitem__=lambda _, key: SimpleNamespace(
        data=SimpleNamespace(root_link_pos_w=3.0)
      ),
      env_origins=1.0,
    ),
  )
  assert term.func(fake_env) == 2.0
  api.assert_not_called()


def test_final_checkpoint_and_counts_survive_nondivisible_intervals(
  tmp_path, monkeypatch
):
  runner = SuperMimicRunner.__new__(SuperMimicRunner)
  runner.cfg = SuperMimicRunnerCfg(
    log_dir=str(tmp_path / "run"),
    max_iterations=3,
    log_interval=2,
    save_interval=2,
    replay_ratio=-1,
  )
  runner.task_id = "test"
  runner.device = "cpu"
  runner.env = MagicMock(num_envs=2)
  runner._init_wandb = MagicMock()
  runner._seed_sim_history = MagicMock()
  runner._cleanup = MagicMock()
  runner.replay_buffer = MagicMock(num_transitions=100)
  runner.world_model_learner = MagicMock()
  runner.world_model_learner.update.return_value = {"Loss/state": torch.tensor(1.0)}
  runner.policy_learner = MagicMock()
  runner.policy_learner.actor = torch.nn.Linear(1, 1)
  runner.policy_learner.critic = torch.nn.Linear(1, 1)
  runner.policy_learner.update.return_value = {"Policy/reward": torch.tensor(2.0)}
  runner._wm = MagicMock()
  runner._wm.bundle.return_value = {"dynamics": {"weight": torch.tensor(1.0)}}
  runner._representation = SimpleNamespace(actor_obs_mode="rep_state")
  runner.logger = MagicMock()
  monkeypatch.setattr(runner_module, "log_model_artifact", MagicMock())
  collected = 0

  def step():
    nonlocal collected
    collected += 1
    with torch.no_grad():
      runner.policy_learner.actor.weight.fill_(collected)
    return 2

  runner.step = step
  runner.run()
  run_dir = tmp_path / "run"
  result = json.loads((run_dir / "result.json").read_text())
  assert result == {
    "iterations": 3,
    "real_transitions": 6,
    "wm_update_batches": 30,
    "policy_update_batches": 3,
    "imagined_transitions": 3 * 4096 * 32,
  }
  assert sorted(p.name for p in run_dir.glob("checkpoint_*")) == [
    "checkpoint_00000002",
    "checkpoint_00000003",
  ]
  for iteration in (2, 3):
    checkpoint = run_dir / f"checkpoint_{iteration:08d}"
    weights = torch.load(checkpoint / "actor.pt", weights_only=True)
    assert weights["weight"].item() == iteration
    counts = json.loads((checkpoint / "counts.json").read_text())
    assert counts["checkpoint_kind"] == "weights_only"
    assert counts["real_transitions"] == iteration * 2
  assert [
    c.kwargs["num_collected_steps"] for c in runner.logger.log.call_args_list
  ] == [4, 2]
  runner._cleanup.assert_called_once()
  with pytest.raises(FileExistsError):
    runner._create_log_dir()
