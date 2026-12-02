"""Evaluate CarryBox checkpoints on full episodes with true contact evidence."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import cloudpickle
import mediapy
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RecorderTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.tracking.mdp.commands import resolve_motion_file
from mjlab.utils.lab_api.math import quat_error_magnitude
from tensordict import TensorDict

from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.diagnose_world_model import predict_windows, prediction_errors
from supermimic.scripts.evaluate import EvaluationRecorder, MotionPolicy, reset_clips
from supermimic.scripts.train_utils import setup_device
from supermimic.tasks.carrybox.rewards import (
  CARRYBOX_MAX_REWARD,
  CARRYBOX_REWARD_WEIGHTS,
)
from supermimic.tasks.carrybox.scoring import score_episode


@dataclass
class EvaluateCarryBoxConfig:
  checkpoint: str
  motion_file: str
  output_dir: str
  device: str | None = None
  seed: int = 0
  video: bool = False
  """One clip per invocation when rendering a physical rollout."""
  diagnose: bool = False
  """Predict 1/7/32 steps over each episode's first 256 real transitions."""


def carrybox_prediction_errors(predicted, actual):
  return {
    **prediction_errors(predicted[..., :71], actual[..., :71]),
    "box_position_m": (predicted[..., 71:74] - actual[..., 71:74]).norm(dim=-1),
    "box_orientation_rad": quat_error_magnitude(
      predicted[..., 74:78], actual[..., 74:78]
    ),
    "box_linear_velocity_m_s": (predicted[..., 78:81] - actual[..., 78:81]).norm(
      dim=-1
    ),
    "box_angular_velocity_rad_s": (predicted[..., 81:84] - actual[..., 81:84]).norm(
      dim=-1
    ),
  }


def evaluate(
  cfg: EvaluateCarryBoxConfig,
  *,
  prepare_sim: Callable[[ManagerBasedRlEnv], None] | None = None,
  capture_pre: Callable[[ManagerBasedRlEnv], None] | None = None,
  make_action_policy: Callable[
    [ManagerBasedRlEnv],
    tuple[RslRlVecEnvWrapper, Callable[[TensorDict], torch.Tensor]],
  ]
  | None = None,
) -> dict:
  """Score either the official model or an action policy using the saved env config."""
  checkpoint = Path(cfg.checkpoint).expanduser().resolve()
  runner_cfg = None
  if make_action_policy is None:
    saved = json.loads((checkpoint.parent / "config.json").read_text())
    runner_cfg = load_runner_cfg(saved)
    check_representation_matches(saved["task_id"], runner_cfg.representation)
    if runner_cfg.representation != "carrybox":
      raise ValueError("This evaluator requires a CarryBox checkpoint")
  elif cfg.diagnose:
    raise ValueError("World-model diagnostics require the official CarryBox checkpoint")
  source = cfg.motion_file
  files = resolve_motion_file(
    [path.strip() for path in source.split(",")] if "," in source else source
  )
  if isinstance(files, str):
    files = [files]
  if not files or (cfg.video and len(files) != 1):
    raise ValueError("Expected motion clips; video requires exactly one clip")
  # env.pkl is a trusted local training artifact, like its Python checkpoint.
  with (checkpoint.parent / "env.pkl").open("rb") as stream:
    env_cfg = cloudpickle.load(stream)
  env_cfg.seed = cfg.seed
  env_cfg.scene.num_envs = len(files)
  env_cfg.episode_length_s = 1e9
  env_cfg.auto_reset = True
  for group in env_cfg.observations.values():
    group.enable_corruption = False
  command_cfg = env_cfg.commands["motion"]
  command_cfg.motion_file = files
  command_cfg.sampling_mode = "start"
  command_cfg.pose_range = {}
  command_cfg.velocity_range = {}
  command_cfg.joint_position_range = (0.0, 0.0)
  command_cfg.resampling_time_range = (1e9, 1e9)
  command_cfg.debug_vis = False
  if env_cfg.events:
    raise ValueError("M0 evaluator expects fixed physics without randomization events")
  if cfg.video:
    env_cfg.viewer.height, env_cfg.viewer.width = 480, 640
    env_cfg.viewer.max_extra_envs = 0
    env_cfg.recorders["evaluation"] = RecorderTermCfg(func=EvaluationRecorder)
  output = Path(cfg.output_dir).expanduser().resolve()
  output.mkdir(parents=True, exist_ok=False)
  start = time.perf_counter()
  device = setup_device(cfg.device)
  with ExitStack() as stack, torch.inference_mode():
    base = ManagerBasedRlEnv(
      env_cfg, device=device, render_mode="rgb_array" if cfg.video else None
    )
    stack.callback(base.close)
    if prepare_sim is not None:
      prepare_sim(base)
    wm = sim_ctx = None
    if runner_cfg is not None:
      env = RslRlVecEnvWrapper(base)
      wm = build_world_model(runner_cfg, env, device)
      wm.load_bundle(
        torch.load(
          checkpoint / "world_model.pt", map_location=device, weights_only=True
        )
      )
      wm.dynamics.eval()
      actor = build_actor(runner_cfg, wm, device)
      actor.load_state_dict(
        torch.load(checkpoint / "actor.pt", map_location=device, weights_only=True)
      )
      actor.eval()
      lengths = reset_clips(env)
      motion_policy = MotionPolicy(actor, wm, env)
      sim_ctx = motion_policy.sim_ctx

      def act_official(obs: TensorDict) -> torch.Tensor:
        return actor(motion_policy.observation(obs))

      act: Callable[[TensorDict], torch.Tensor] = act_official
    else:
      assert make_action_policy is not None
      env, act = make_action_policy(base)
      lengths = reset_clips(env)
    command = base.command_manager.get_term("motion")
    motion = command.motion
    recorder = base.recorder_manager.get_term("carrybox_transition")
    active = torch.ones(len(files), dtype=torch.bool, device=device)
    initial = env.get_observations()["full_state"].clone()
    states = [[initial[i].clone()] for i in range(len(files))]
    actions, forces, frames = ([[] for _ in files] for _ in range(3))
    returns = np.zeros(len(files))
    bonus_weights = {
      name: term.weight
      for name, term in env_cfg.rewards.items()
      if name not in CARRYBOX_REWARD_WEIGHTS and term.weight != 0
    }
    common_columns = []
    common_returns = None
    if bonus_weights:
      if {
        name: term.weight
        for name, term in env_cfg.rewards.items()
        if name in CARRYBOX_REWARD_WEIGHTS
      } != CARRYBOX_REWARD_WEIGHTS:
        raise ValueError(
          "Shared CarryBox return requires the original M0 reward weights"
        )
      common_columns = [
        i
        for i, name in enumerate(base.reward_manager.active_terms)
        if name in CARRYBOX_REWARD_WEIGHTS
      ]
      common_returns = np.zeros(len(files))
    reasons = [[] for _ in files]
    failed = [False] * len(files)
    video_recorder = None
    if cfg.video:
      video_recorder = base.recorder_manager.get_term("evaluation")
      video_recorder.active[:] = True
      video_recorder.video = stack.enter_context(
        mediapy.VideoWriter(
          str(output / "rollout.mp4"), shape=(480, 640), fps=motion.fps
        )
      )
      video_recorder.video.add_image(base.render())
    physical_steps = 0
    for _ in range(int(lengths.max()) - 1):
      if not active.any():
        break
      if capture_pre is not None:
        capture_pre(base)
      pre_frames = command.time_steps.clone()
      if video_recorder is not None:
        video_recorder.frames = pre_frames
      action = act(env.get_observations())
      if not torch.isfinite(action).all():
        raise FloatingPointError("Non-finite CarryBox actor action")
      action[~active] = 0
      _, reward, done, _ = env.step(action)
      if common_returns is not None:
        common_step_rewards = base.reward_manager.term_rewards[:, common_columns].sum(
          -1
        )
        common_returns += (common_step_rewards * active).cpu().numpy()
      physical_steps += env.num_envs
      for i in active.nonzero().flatten().tolist():
        post = recorder.post_state[i].clone()
        contact = recorder.contact_forces[i].clone()
        if not torch.isfinite(post).all() or not torch.isfinite(contact).all():
          raise FloatingPointError("Non-finite CarryBox physical POST/contact")
        states[i].append(post)
        actions[i].append(action[i].clone())
        forces[i].append(contact)
        frames[i].append(int(pre_frames[i]))
        returns[i] += float(reward[i])
        if done[i]:
          manager = base.termination_manager
          reasons[i] = [
            name for name in manager.active_terms if manager.get_term(name)[i]
          ]
          failed[i] = bool(manager.terminated[i])
          active[i] = False
    if active.any():
      raise RuntimeError("CarryBox episode did not end at its scheduled last frame")
    ceiling = base.step_dt * sum(
      term.weight for term in env_cfg.rewards.values() if term.weight > 0
    )
    rows = []
    for i, filename in enumerate(files):
      state = torch.stack(states[i])
      action = torch.stack(actions[i])
      contact = torch.stack(forces[i])
      target_frames = torch.tensor(frames[i], device=device)
      with np.load(filename, allow_pickle=False) as data:
        original_goal = data["original_goal_pose"]
        refined_goal = np.concatenate([data["box_pos_w"][-1], data["box_quat_w"][-1]])
      row = score_episode(
        state.cpu().numpy(),
        contact.cpu().numpy(),
        original_goal,
        refined_goal,
        int(lengths[i]) - 1,
        failed[i],
        dt=base.step_dt,
      )
      row.update(
        motion=Path(filename).stem,
        source=filename,
        terminal_reasons=reasons[i],
        raw_return=float(returns[i]),
        normalized_return=float(returns[i] / ((int(lengths[i]) - 1) * ceiling)),
      )
      if common_returns is not None:
        row["common_raw_return"] = float(common_returns[i])
        row["common_normalized_return"] = float(
          common_returns[i]
          / ((int(lengths[i]) - 1) * base.step_dt * CARRYBOX_MAX_REWARD)
        )
      pos_error = (state[1:, 71:74] - motion.box_pos_w[target_frames]).norm(dim=-1)
      ori_error = quat_error_magnitude(
        state[1:, 74:78], motion.box_quat_w[target_frames]
      )
      row["mean_box_tracking_position_error_m"] = float(pos_error.mean())
      row["mean_box_tracking_orientation_error_rad"] = float(ori_error.mean())
      arrays = {
        "states": state.cpu().numpy(),
        "raw_actions": action.cpu().numpy(),
        "contact_forces": contact.cpu().numpy(),
        "pre_reference_frames": np.asarray(frames[i]),
        "reference_box_pos_w": motion.box_pos_w[target_frames].cpu().numpy(),
        "reference_box_quat_w": motion.box_quat_w[target_frames].cpu().numpy(),
      }
      if cfg.diagnose:
        assert wm is not None and sim_ctx is not None
        count = min(len(action), 256)
        forecasts, diagnostic = predict_windows(
          wm,
          state[: count + 1],
          action[:count],
          sim_ctx[i : i + 1],
          horizons=(1, 7, 32),
          error_fn=carrybox_prediction_errors,
        )
        arrays.update(forecasts)
        row["world_model"] = diagnostic
      np.savez_compressed(output / f"clip_{i:03d}.npz", **arrays)
      (output / f"clip_{i:03d}.json").write_text(json.dumps(row, indent=2) + "\n")
      rows.append(row)
    result = {
      "checkpoint": str(checkpoint),
      "seed": cfg.seed,
      "clips": rows,
      "successes": sum(row["success"] for row in rows),
      "clip_count": len(rows),
      "completed": sum(row["checks"]["full_length"] for row in rows),
      "macro_normalized_return": sum(row["normalized_return"] for row in rows)
      / len(rows),
      "physical_transitions": physical_steps,
      "scored_transitions": sum(row["steps"] for row in rows),
      "total_seconds": time.perf_counter() - start,
      "protocol": (
        "M0 fixed physics, deterministic actor, state0/target1, original task goal, 1s final hold"
        if make_action_policy is None
        else "M0 fixed physics, supplied deterministic actor, state0/target1, original task goal, 1s final hold"
      ),
      "video": "rollout.mp4" if cfg.video else None,
    }
    if common_returns is not None:
      result["added_reward_weights"] = bonus_weights
      result["macro_common_normalized_return"] = sum(
        row["common_normalized_return"] for row in rows
      ) / len(rows)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
      json.dumps(
        {key: value for key, value in result.items() if key != "clips"}, indent=2
      )
    )
    return result


if __name__ == "__main__":
  evaluate(tyro.cli(EvaluateCarryBoxConfig))
