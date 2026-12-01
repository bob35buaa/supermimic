"""Evaluation keeps whole-clip denominators and never scores a reset pose."""

import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import cloudpickle
import pytest
import torch
from tensordict import TensorDict

from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import (
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from supermimic.scripts.diagnose_world_model import DiagnoseConfig, diagnose_file
from supermimic.scripts.evaluate import (
  EvaluateConfig,
  EvaluationRecorder,
  MotionPolicy,
  clip_result,
  evaluate_files,
  prepare_env,
  reset_clips,
  reward_ceiling,
)
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.viewers import SuperMimicViewerMixin
from supermimic.sim_context import _mean_scale
from supermimic.tasks.task_spec import build_actor_obs_td


def test_full_clip_and_early_failure_use_same_denominator():
  full = clip_result("walk", 11, 10, 0.8, 0.1, ["motion_end"], False, {})
  early = clip_result("walk", 11, 2, -0.1, 0.1, ["anchor_pos"], True, {})
  assert full["maximum_return"] == early["maximum_return"] == 1.0
  assert full["normalized_return"] == pytest.approx(0.8)
  assert early["normalized_return"] == pytest.approx(-0.1)
  assert full["completed"] and full["completion_fraction"] == 1.0
  assert not early["completed"] and early["completion_fraction"] == 0.2
  simultaneous = clip_result(
    "walk", 11, 10, 0.5, 0.1, ["motion_end", "anchor_ori"], True, {}
  )
  assert not simultaneous["completed"]
  assert simultaneous["completion_fraction"] == 1.0
  assert simultaneous["terminal_reasons"] == ["motion_end", "anchor_ori"]


def test_evaluation_removes_noise_without_changing_context_columns():
  env_cfg = TrainConfig.from_task("SuperMimic-GenCoord-G1").env
  prepare_env(env_cfg, ["a.npz", "b.npz"], seed=0)
  assert env_cfg.scene.num_envs == 2
  assert env_cfg.seed == 0
  assert not any(group.enable_corruption for group in env_cfg.observations.values())
  motion = env_cfg.commands["motion"]
  assert motion.sampling_mode == "start"
  assert not motion.pose_range and not motion.velocity_range
  assert motion.joint_position_range == (0.0, 0.0)
  assert set(env_cfg.events) == {"foot_friction", "base_com", "encoder_bias"}
  assert _mean_scale(0.0, 0.0) == (0.0, 1.0)
  assert _mean_scale(0.75, 0.75) == (0.75, 1.0)
  assert reward_ceiling(env_cfg, 0.02) == pytest.approx(0.1)


@pytest.mark.parametrize("history_length", [1, 3])
def test_policy_inputs_match_viewer_at_identical_states(history_length):
  actor = MagicMock(history_length=history_length)
  rep = MagicMock(actor_obs_mode="proprio")
  rep.represent.side_effect = lambda x: x
  rep.extract_aux_state.side_effect = lambda x: x[:, :7]
  rep.compute_actor_sensor.side_effect = lambda state, ctx, sim_actor_obs: sim_actor_obs
  wm = SimpleNamespace(representation=rep, sim_context=MagicMock())
  wm.sim_context.read.return_value = torch.zeros(2, 33)
  policy = MotionPolicy(actor, wm, MagicMock())
  viewer = SimpleNamespace(policy=actor)
  history = None
  for frame in range(4):
    obs = TensorDict(
      {
        "full_state": torch.full((2, 72), float(frame)),
        "actor": torch.full((2, 67), float(frame + 10)),
        "goal": torch.arange(2 * 380).reshape(2, 380).float(),
      },
      batch_size=[2],
    )
    history = SuperMimicViewerMixin._advance_history(viewer, history, obs["actor"])
    expected = build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history)
    actual = policy.observation(obs)
    assert set(actual.keys()) == set(expected.keys())
    for key in expected.keys():
      torch.testing.assert_close(actual[key], expected[key])
  actor.set_slot_mix.assert_called_once_with({"motion": 1.0})


def test_terminal_capture_precedes_reset_and_is_counted_only_once():
  identity = torch.tensor([1.0, 0.0, 0.0, 0.0])
  data = SimpleNamespace(
    joint_pos=torch.tensor([[1.0, 1.0], [2.0, 2.0]]),
    joint_vel=torch.zeros(2, 2),
    root_link_pos_w=torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    root_link_quat_w=identity.repeat(2, 1),
  )
  motion = SimpleNamespace(
    joint_pos=torch.zeros(5, 2),
    root_pos_w=torch.zeros(5, 3),
    root_quat_w=identity.repeat(5, 1),
    body_state=lambda frames: (
      torch.zeros(len(frames), 1, 3),
      identity.repeat(len(frames), 1, 1),
      None,
      None,
    ),
  )
  command = SimpleNamespace(
    motion=motion,
    robot=SimpleNamespace(data=data),
    robot_body_pos_w=data.root_link_pos_w[:, None],
    robot_body_quat_w=data.root_link_quat_w[:, None],
  )
  terms = {
    "motion_end": torch.tensor([True, False]),
    "anchor_pos": torch.tensor([True, False]),
  }
  env = SimpleNamespace(
    num_envs=2,
    device="cpu",
    reward_buf=torch.tensor([0.1, 0.2]),
    scene=SimpleNamespace(env_origins=torch.zeros(2, 3)),
    command_manager=SimpleNamespace(get_term=lambda name: command),
    sim=SimpleNamespace(forward=MagicMock()),
    termination_manager=SimpleNamespace(
      active_terms=list(terms),
      get_term=terms.__getitem__,
      terminated=torch.tensor([True, False]),
    ),
  )
  recorder = EvaluationRecorder(MagicMock(), env)
  recorder.frames = torch.tensor([4, 2])
  recorder.active[:] = True
  recorder.record_pre_reset(torch.tensor([0]))
  # The simulator resets env 0 after pre-reset hooks; it must never be re-scored.
  data.root_link_pos_w[0] = 99.0
  data.joint_pos[0] = 99.0
  recorder.record_post_step()
  recorder.record_pre_reset(torch.tensor([0]))
  env.sim.forward.assert_called_once()
  assert recorder.steps.tolist() == [1, 1]
  assert recorder.errors["root_position_m"].tolist() == [1.0, 2.0]
  assert recorder.errors["joint_rmse_rad"].tolist() == [1.0, 2.0]
  assert recorder.reasons[0] == ["motion_end", "anchor_pos"]
  assert recorder.failed[0]
  assert recorder.active.tolist() == [False, True]


@pytest.mark.parametrize(
  "actor_obs,history_length", [("rep_state", 1), ("proprio", 10)]
)
def test_real_cpu_clips_finish_without_counting_resampled_states(
  tmp_path, monkeypatch, actor_obs, history_length
):
  import mujoco
  import numpy as np
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  names = np.array([model.joint(i).name for i in range(1, model.njnt)])
  files = []
  for i, length in enumerate((4, 6)):
    path = tmp_path / f"clip_{i}.npz"
    np.savez(
      path,
      fps=np.array(50.0),
      joint_names=names,
      joint_pos=np.zeros((length, len(names))),
      joint_vel=np.zeros((length, len(names))),
      root_pos_w=np.tile([i, 0.0, 0.8], (length, 1)),
      root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (length, 1)),
      root_lin_vel_w=np.zeros((length, 3)),
      root_ang_vel_w=np.zeros((length, 3)),
    )
    files.append(str(path))
  cfg = TrainConfig.from_task("SuperMimic-GenCoord-G1").env
  prepare_env(cfg, files, seed=0)
  cfg.terminations = {"motion_end": cfg.terminations["motion_end"]}
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"))
  try:
    original_reset = env.reset

    def reset_with_stale_observations():
      obs, extras = original_reset()
      obs["full_state"].fill_(123.0)
      obs["goal"].fill_(123.0)
      return obs, extras

    monkeypatch.setattr(env, "reset", reset_with_stale_observations)
    lengths = reset_clips(env)
    monkeypatch.setattr(env, "reset", original_reset)
    command = env.unwrapped.command_manager.get_term("motion")
    assert command.time_steps.tolist() == [1, 5]
    obs = env.get_observations()
    torch.testing.assert_close(
      obs["full_state"][:, :3], command.motion.root_pos_w[torch.tensor([0, 4])]
    )
    for group in ("full_state", "goal"):
      direct = torch.cat(
        [
          term.func(env.unwrapped, **term.params)
          for term in cfg.observations[group].terms.values()
        ],
        dim=-1,
      )
      torch.testing.assert_close(obs[group], direct)
    recorder = env.unwrapped.recorder_manager.get_term("evaluation")
    recorder.active[:] = True
    for _ in range(int(lengths.max()) - 1):
      recorder.frames = command.time_steps.clone()
      env.step(torch.zeros(2, env.num_actions))
    assert recorder.steps.tolist() == [3, 5]
    assert recorder.reasons == [["motion_end"], ["motion_end"]]
    assert recorder.failed == [False, False]
    assert not recorder.active.any()
    assert (recorder.errors["root_position_m"] > 0).all()
    runner_cfg = SuperMimicRunnerCfg(
      dynamics_hidden_dims=(16, 16),
      actor_hidden_dims=(16,),
      latent_dim=4,
      actor_obs=actor_obs,
      history_length=history_length,
    )
    wm = build_world_model(runner_cfg, env, "cpu")
    actor = build_actor(runner_cfg, wm, "cpu")
    run = tmp_path / "run"
    checkpoint = run / "checkpoint_00000001"
    checkpoint.mkdir(parents=True)
    (run / "config.json").write_text(
      json.dumps(
        {"task_id": "SuperMimic-GenCoord-G1", "runner_cfg": asdict(runner_cfg)}
      )
    )
    with (run / "env.pkl").open("wb") as file:
      cloudpickle.dump(env.cfg, file)
    torch.save(wm.bundle(), checkpoint / "world_model.pt")
    torch.save(actor.state_dict(), checkpoint / "actor.pt")
  finally:
    env.close()
  output = tmp_path / "evaluation"
  result = evaluate_files(
    EvaluateConfig(str(checkpoint), str(output), device="cpu"), files, output
  )
  assert result["completed"] == 2
  assert [row["steps"] for row in result["clips"]] == [3, 5]
  assert [row["maximum_return"] for row in result["clips"]] == pytest.approx([0.3, 0.5])
  assert (output / "summary.json").is_file()
  assert len(list(output.glob("clip_*.json"))) == 2
  import supermimic.scripts.diagnose_world_model as diagnostic_module

  loaded = {}

  def capture_world_model(runner_cfg, env, device):
    model = build_world_model(runner_cfg, env, device)
    loaded["world_model"] = model
    loaded["action_buffer"] = env.unwrapped.action_manager.action
    return model

  def capture_actor(runner_cfg, wm, device):
    model = build_actor(runner_cfg, wm, device)
    loaded["actor"] = model
    return model

  monkeypatch.setattr(diagnostic_module, "build_world_model", capture_world_model)
  monkeypatch.setattr(diagnostic_module, "build_actor", capture_actor)
  diagnostic = tmp_path / "diagnostic"
  result = diagnose_file(
    DiagnoseConfig(str(checkpoint), str(diagnostic), files[1], device="cpu"),
    files[1],
    diagnostic,
  )
  assert result["physical_steps"] == 5
  assert result["stop_reason"] == "terminal"
  assert result["terminal_reasons"] == ["motion_end"]
  assert result["horizons"]["1"]["windows"] == 5
  assert result["horizons"]["8"]["windows"] == 0
  with np.load(diagnostic / "trajectories.npz") as trace:
    assert trace["real_states"].shape == (6, 71)
    assert trace["raw_actions"].shape == (5, 29)
    np.testing.assert_array_equal(trace["target_frame_indices"], np.arange(1, 6))
    np.testing.assert_array_equal(
      trace["terminated"] | trace["truncated"], [False] * 4 + [True]
    )
    # Reset returns exactly to frame zero; the saved final state must be POST.
    assert not np.allclose(trace["real_states"][-1], trace["real_states"][0])
    assert np.any(trace["raw_actions"][-1] != 0)
    assert not loaded["action_buffer"].any()
  for model, saved_state in (
    (loaded["actor"], torch.load(checkpoint / "actor.pt", weights_only=True)),
    (
      loaded["world_model"].dynamics,
      torch.load(checkpoint / "world_model.pt", weights_only=True)["dynamics"],
    ),
  ):
    assert not model.training
    for name, value in model.state_dict().items():
      if "normalizer" in name:
        torch.testing.assert_close(value, saved_state[name], rtol=0, atol=0)
