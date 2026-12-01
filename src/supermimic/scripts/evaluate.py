"""Evaluate trusted local checkpoints once per clip, from frame zero to failure/end."""

from __future__ import annotations

import json
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import cloudpickle
import mediapy
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import RecorderTerm, RecorderTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.tracking.mdp.commands import resolve_motion_file
from mjlab.utils.lab_api.math import quat_error_magnitude
from tensordict import TensorDict

from supermimic.models import MultiEncoderAE
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import (
  WorldModel,
  build_actor,
  build_world_model,
)
from supermimic.scripts.train_utils import setup_device
from supermimic.scripts.viewers import SuperMimicViewerMixin
from supermimic.tasks.task_spec import build_actor_obs_td


@dataclass
class EvaluateConfig:
  checkpoint: str
  output_dir: str
  motion_file: str | None = None
  device: str | None = None
  seed: int = 0
  video_failure: bool = False
  """Re-run the first failed clip alone and record its physical rollout."""


class MotionPolicy(SuperMimicViewerMixin):
  """Use the viewer's goal and history functions without starting a viewer."""

  def __init__(
    self, actor: MultiEncoderAE, wm: WorldModel, env: RslRlVecEnvWrapper
  ) -> None:
    self.policy = actor
    self.representation = wm.representation
    self.sim_ctx = wm.sim_context.read(env.unwrapped)
    self.current_task = "motion"
    self.history = None
    actor.set_slot_mix({"motion": 1.0})

  def observation(self, obs: TensorDict) -> TensorDict:
    rep = self.representation
    aux = rep.extract_aux_state(obs["full_state"])
    sensor = rep.compute_actor_sensor(
      rep.represent(obs["full_state"]),
      self.sim_ctx,
      sim_actor_obs=obs["actor"] if rep.actor_obs_mode == "proprio" else None,
    )
    self.history = self._advance_history(self.history, sensor)
    goal = self._build_actor_goal(obs["goal"], aux)
    return build_actor_obs_td({"motion": goal}, self.history)


def prepare_env(cfg: ManagerBasedRlEnvCfg, files: list[str], seed: int) -> None:
  cfg.seed = seed
  cfg.scene.num_envs = len(files)
  cfg.auto_reset = True
  cfg.episode_length_s = 1e9
  for group in cfg.observations.values():
    group.enable_corruption = False
  motion = cfg.commands["motion"]
  motion.motion_file = files
  motion.sampling_mode = "start"
  motion.pose_range = {}
  motion.velocity_range = {}
  motion.joint_position_range = (0.0, 0.0)
  motion.resampling_time_range = (1e9, 1e9)
  motion.debug_vis = False
  # Keep context dimensions; the checkpoint restores its training normalization.
  cfg.events = {
    name: cfg.events[name] for name in ("foot_friction", "base_com", "encoder_bias")
  }
  cfg.events["foot_friction"].params["ranges"] = (0.75, 0.75)
  cfg.events["base_com"].params["ranges"] = {i: (0.0, 0.0) for i in range(3)}
  cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
  cfg.recorders = {"evaluation": RecorderTermCfg(func=EvaluationRecorder)}


def reward_ceiling(cfg: ManagerBasedRlEnvCfg, dt: float) -> float:
  bounded_terms = {
    "motion_global_root_pos",
    "motion_global_root_ori",
    "motion_body_pos",
    "motion_body_ori",
    "motion_body_lin_vel",
    "motion_body_ang_vel",
  }
  positive = {name: term for name, term in cfg.rewards.items() if term.weight > 0}
  if not positive or not positive.keys() <= bounded_terms:
    raise ValueError("Reward ceiling is only defined for the official tracking terms")
  scale = dt if cfg.scale_rewards_by_dt else 1.0
  return scale * sum(term.weight for term in positive.values())


def clip_result(
  name: str,
  frames: int,
  steps: int,
  raw_return: float,
  ceiling: float,
  reasons: list[str],
  failed: bool,
  errors: dict[str, float],
) -> dict:
  planned_steps = frames - 1
  if planned_steps < 1 or not 0 < steps <= planned_steps:
    raise ValueError(f"Invalid clip length/step count: {frames=}, {steps=}")
  maximum_return = planned_steps * ceiling
  return {
    "motion": name,
    "reference_frames": frames,
    "planned_steps": planned_steps,
    "steps": steps,
    "completion_fraction": steps / planned_steps,
    "completed": "motion_end" in reasons and not failed and steps == planned_steps,
    "terminal_reasons": reasons,
    "raw_return": raw_return,
    "maximum_return": maximum_return,
    "normalized_return": raw_return / maximum_return,
    "mean_errors": {key: value / steps for key, value in errors.items()},
  }


class EvaluationRecorder(RecorderTerm):
  """Score each env's first episode, preserving its pre-reset terminal state."""

  def __init__(self, cfg: RecorderTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.returns = torch.zeros(self.num_envs, device=self.device)
    self.errors: dict[str, torch.Tensor] = {}
    self.reasons = [[] for _ in range(self.num_envs)]
    self.failed = [False] * self.num_envs
    self.frames: torch.Tensor | None = None
    self.video = None

  def _record(self, ids: torch.Tensor) -> None:
    if ids.numel() == 0:
      return
    env = self._env
    command = env.command_manager.get_term("motion")
    motion = command.motion
    assert self.frames is not None
    frames = self.frames[ids]
    data = command.robot.data
    body_pos, body_quat, _, _ = motion.body_state(frames)
    origins = env.scene.env_origins[ids]
    root_pos = data.root_link_pos_w[ids] - origins
    errors = {
      "joint_rmse_rad": (
        (data.joint_pos[ids] - motion.joint_pos[frames]).square().mean(-1).sqrt()
      ),
      "root_position_m": (root_pos - motion.root_pos_w[frames]).norm(dim=-1),
      "root_orientation_rad": quat_error_magnitude(
        data.root_link_quat_w[ids], motion.root_quat_w[frames]
      ),
      "body_position_m": (command.robot_body_pos_w[ids] - origins[:, None] - body_pos)
      .norm(dim=-1)
      .mean(-1),
      "body_orientation_rad": quat_error_magnitude(
        command.robot_body_quat_w[ids], body_quat
      ).mean(-1),
    }
    finite = all(torch.isfinite(value).all().item() for value in errors.values())
    finite = finite and torch.isfinite(data.joint_vel[ids]).all().item()
    if not finite:
      raise FloatingPointError("Non-finite physical state during evaluation")
    self.steps[ids] += 1
    self.returns[ids] += env.reward_buf[ids]
    for key, value in errors.items():
      if key not in self.errors:
        self.errors[key] = torch.zeros(self.num_envs, device=self.device)
      self.errors[key][ids] += value
    if self.video is not None and (ids == 0).any():
      self.video.add_image(env.render())

  def record_pre_reset(self, env_ids: torch.Tensor) -> None:
    ids = env_ids[self.active[env_ids]]
    if ids.numel() == 0:
      return
    # The usual forward runs after reset; refresh terminal link poses first.
    self._env.sim.forward()
    self._record(ids)
    manager = self._env.termination_manager
    for i in ids.tolist():
      self.reasons[i] = [
        name for name in manager.active_terms if manager.get_term(name)[i]
      ]
      self.failed[i] = bool(manager.terminated[i])
    self.active[ids] = False

  def record_post_step(self) -> None:
    self._record(self.active.nonzero(as_tuple=False).flatten())


def reset_clips(env: RslRlVecEnvWrapper) -> torch.Tensor:
  """Assign one clip per env, matching reset's state-0/target-1 timing."""
  env.reset()
  base_env = env.unwrapped
  command = base_env.command_manager.get_term("motion")
  ends = command.motion.motion_ends
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  if len(starts) != env.num_envs:
    raise ValueError("Evaluation requires one NPZ clip per environment")
  ids = torch.arange(env.num_envs, device=base_env.device)
  for i, frame in enumerate(starts.tolist()):
    command.reset_to_frame(ids[i : i + 1], frame)
  base_env.scene.write_data_to_sim()
  base_env.sim.forward()
  command.set_time_steps(ids, starts + 1)
  command.update_relative_body_poses()
  base_env.sim.sense()
  base_env.observation_manager.reset(ids)
  base_env.obs_buf = base_env.observation_manager.compute(
    update_history=True, env_ids=ids
  )
  return ends - starts


def evaluate_files(
  cfg: EvaluateConfig, files: list[str], output: Path, *, video: bool = False
) -> dict:
  checkpoint = Path(cfg.checkpoint).expanduser().resolve()
  run_dir = checkpoint.parent
  saved = json.loads((run_dir / "config.json").read_text())
  runner_cfg = load_runner_cfg(saved)
  check_representation_matches(saved["task_id"], runner_cfg.representation)
  # Like a Python checkpoint, env.pkl must come from a trusted local run.
  with (run_dir / "env.pkl").open("rb") as file:
    env_cfg = cloudpickle.load(file)
  prepare_env(env_cfg, files, cfg.seed)
  if video:
    env_cfg.viewer.height, env_cfg.viewer.width = 480, 640
    env_cfg.viewer.max_extra_envs = 0
  output.mkdir(parents=True, exist_ok=False)
  start = time.perf_counter()
  device = setup_device(cfg.device)
  with ExitStack() as stack, torch.inference_mode():
    base_env = ManagerBasedRlEnv(
      env_cfg, device=device, render_mode="rgb_array" if video else None
    )
    stack.callback(base_env.close)
    env = RslRlVecEnvWrapper(base_env)
    wm = build_world_model(runner_cfg, env, device)
    wm.load_bundle(
      torch.load(checkpoint / "world_model.pt", map_location=device, weights_only=True)
    )
    wm.dynamics.eval()
    actor = build_actor(runner_cfg, wm, device)
    actor.load_state_dict(
      torch.load(checkpoint / "actor.pt", map_location=device, weights_only=True)
    )
    actor.eval()
    lengths = reset_clips(env)
    command = base_env.command_manager.get_term("motion")
    motion = command.motion
    if abs(motion.fps * base_env.step_dt - 1.0) > 1e-6:
      raise ValueError("Motion fps does not match the simulation control rate")
    policy = MotionPolicy(actor, wm, env)
    recorder = base_env.recorder_manager.get_term("evaluation")
    recorder.active[:] = True
    if video:
      recorder.video = stack.enter_context(
        mediapy.VideoWriter(
          str(output / "rollout.mp4"),
          shape=(env_cfg.viewer.height, env_cfg.viewer.width),
          fps=motion.fps,
        )
      )
      recorder.video.add_image(base_env.render())
    ceiling = reward_ceiling(env_cfg, base_env.step_dt)
    setup_seconds = time.perf_counter() - start
    for _ in range(int(lengths.max().item()) - 1):
      if not recorder.active.any():
        break
      recorder.frames = command.time_steps.clone()
      obs = env.get_observations()
      actions = actor(policy.observation(obs))
      if not torch.isfinite(actions[recorder.active]).all():
        raise FloatingPointError("Non-finite policy action during evaluation")
      actions[~recorder.active] = 0
      env.step(actions)
    if recorder.active.any():
      raise RuntimeError("A clip did not terminate after its full N-1 transitions")
    rows = [
      clip_result(
        name,
        int(lengths[i]),
        int(recorder.steps[i]),
        float(recorder.returns[i]),
        ceiling,
        recorder.reasons[i],
        recorder.failed[i],
        {key: float(value[i]) for key, value in recorder.errors.items()},
      )
      for i, name in enumerate(motion.motion_names)
    ]
    for i, row in enumerate(rows):
      row["source"] = files[i]
      (output / f"clip_{i:03d}.json").write_text(json.dumps(row, indent=2) + "\n")
    result = {
      "checkpoint": str(checkpoint),
      "seed": cfg.seed,
      "device": device,
      "clip_count": len(rows),
      "completed": sum(row["completed"] for row in rows),
      "macro_normalized_return": sum(row["normalized_return"] for row in rows)
      / len(rows),
      "duration_weighted_normalized_return": (
        sum(row["raw_return"] for row in rows)
        / sum(row["maximum_return"] for row in rows)
      ),
      "mean_completion_fraction": sum(row["completion_fraction"] for row in rows)
      / len(rows),
      "setup_seconds": setup_seconds,
      "total_seconds": time.perf_counter() - start,
      "protocol": {
        "start_state_frame": 0,
        "first_target_frame": 1,
        "denominator": "(reference_frames - 1) * maximum_step_reward",
        "maximum_step_reward": ceiling,
        "foot_friction": 0.75,
        "com_offset": 0.0,
        "encoder_bias": 0.0,
        "observation_noise": False,
        "reset_noise": False,
        "errors": "Post-step world-frame poses against the pre-step target; body errors are global, not re-anchored.",
        "reward": "Unmodified simulator reward, including negative penalties; derived-body reward inputs retain upstream's one-physics-substep lag.",
      },
      "clips": rows,
    }
  result["total_seconds"] = time.perf_counter() - start
  (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
  return result


def main() -> None:
  cfg = tyro.cli(EvaluateConfig)
  checkpoint = Path(cfg.checkpoint).expanduser().resolve()
  if cfg.motion_file is None:
    with (checkpoint.parent / "env.pkl").open("rb") as file:
      source = cloudpickle.load(file).commands["motion"].motion_file
  else:
    source = cfg.motion_file
  files = resolve_motion_file(source)
  if not files or any(
    not Path(path).is_file() or Path(path).suffix != ".npz" for path in files
  ):
    raise ValueError("Pass existing per-clip NPZ files (or a glob) for evaluation")
  output = Path(cfg.output_dir).expanduser().resolve()
  result = evaluate_files(cfg, files, output)
  print(
    json.dumps(
      {k: v for k, v in result.items() if k not in {"clips", "protocol"}}, indent=2
    )
  )
  if cfg.video_failure:
    failed = next(
      (i for i, row in enumerate(result["clips"]) if not row["completed"]), None
    )
    if failed is not None:
      evaluate_files(cfg, [files[failed]], output / "failed_video", video=True)


if __name__ == "__main__":
  main()
