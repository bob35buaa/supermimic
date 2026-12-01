"""Compare GenCoord predictions with a single physical, first-episode rollout."""

from __future__ import annotations

import json
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import cloudpickle
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RecorderTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.tracking.mdp.commands import resolve_motion_file
from mjlab.utils.lab_api.math import quat_error_magnitude

from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import (
  WorldModel,
  build_actor,
  build_world_model,
)
from supermimic.scripts.evaluate import (
  EvaluationRecorder,
  MotionPolicy,
  prepare_env,
  reset_clips,
)
from supermimic.scripts.train_utils import setup_device
from supermimic.utils.gencoord_helpers import decompose_state

HORIZONS = (1, 8, 32)


@dataclass
class DiagnoseConfig:
  checkpoint: str
  """Trusted local checkpoint directory, alongside its run's config.json/env.pkl."""
  output_dir: str
  motion_file: str
  """One existing per-clip NPZ file."""
  device: str | None = None
  seed: int = 0
  max_steps: int = 256
  """Stop at this many physical control steps or the first terminal step."""


class StateRecorder(EvaluationRecorder):
  """Reuse terminal forward/pre-reset capture; never append a reset state."""

  def __init__(self, cfg: RecorderTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    if self.num_envs != 1:
      raise ValueError("World-model diagnostics require one clip/environment")
    self.states: list[torch.Tensor] = []
    self.actions: list[torch.Tensor] = []
    self.target_frames: list[int] = []
    self.terminated: list[bool] = []
    self.truncated: list[bool] = []

  def _record(self, ids: torch.Tensor) -> None:
    if ids.numel() == 0:
      return
    super()._record(ids)
    # obs_buf can still contain PRE at a terminal hook. Read the refreshed terms.
    state = self._env.observation_manager.compute_group(
      "full_state", update_history=False
    )
    assert isinstance(state, torch.Tensor)
    action = self._env.action_manager.action
    if not torch.isfinite(state).all() or not torch.isfinite(action).all():
      raise FloatingPointError("Non-finite physical state/action in diagnostic")
    self.states.append(state[0].clone())
    self.actions.append(action[0].clone())
    assert self.frames is not None
    self.target_frames.append(int(self.frames[0]))
    self.terminated.append(bool(self._env.termination_manager.terminated[0]))
    self.truncated.append(bool(self._env.termination_manager.time_outs[0]))


def prediction_errors(
  predicted: torch.Tensor, actual: torch.Tensor
) -> dict[str, torch.Tensor]:
  """Physical prediction errors; reference targets are deliberately absent."""
  pred_pos, pred_quat, pred_joint, _, _, pred_vel = decompose_state(predicted)
  true_pos, true_quat, true_joint, _, _, true_vel = decompose_state(actual)
  return {
    "root_position_m": (pred_pos - true_pos).norm(dim=-1),
    "root_orientation_rad": quat_error_magnitude(pred_quat, true_quat),
    "joint_position_rmse_rad": (pred_joint - true_joint).square().mean(-1).sqrt(),
    "joint_velocity_rmse_rad_s": (pred_vel - true_vel).square().mean(-1).sqrt(),
  }


@torch.inference_mode()
def predict_windows(
  wm: WorldModel,
  states: torch.Tensor,
  actions: torch.Tensor,
  sim_context: torch.Tensor,
  *,
  horizons: tuple[int, ...] = HORIZONS,
  error_fn=prediction_errors,
) -> tuple[dict[str, np.ndarray], dict]:
  """H actual actions predict H POST states, initialized only from states[start]."""
  if states.ndim != 2 or actions.ndim != 2 or len(states) != len(actions) + 1:
    raise ValueError("Expected T+1 physical states and T actual actions")
  if not all(torch.isfinite(x).all() for x in (states, actions, sim_context)):
    raise FloatingPointError("Non-finite physical trace or simulation context")
  arrays: dict[str, np.ndarray] = {}
  summary = {}
  rep = wm.representation
  for horizon in horizons:
    if horizon < 1:
      raise ValueError("Prediction horizons must be positive")
    count = max(0, len(actions) - horizon + 1)
    prefix = f"h{horizon}"
    starts = torch.arange(count, device=states.device)
    arrays[f"{prefix}_start_indices"] = starts.cpu().numpy()
    if count == 0:
      arrays[f"{prefix}_predicted_states"] = np.empty(
        (0, horizon, states.shape[-1]), dtype=np.float32
      )
      summary[str(horizon)] = {
        "status": "insufficient_physical_steps",
        "windows": 0,
        "required_actions": horizon,
        "available_actions": len(actions),
      }
      continue
    rep_state = rep.represent(states[starts])
    aux = rep.extract_aux_state(states[starts])
    context = sim_context.expand(count, -1)
    predictions = []
    # Dynamics already applies the official representation's integration.
    for offset in range(horizon):
      aux, rep_state = wm.dynamics(rep_state, actions[starts + offset], aux, context)
      predictions.append(rep.reconstruct_full_state(aux, rep_state))
    predicted = torch.stack(predictions, dim=1)
    actual = states[
      starts[:, None] + torch.arange(1, horizon + 1, device=states.device)
    ]
    errors = error_fn(predicted, actual)
    finite = torch.isfinite(predicted).all(-1)
    for values in errors.values():
      finite &= torch.isfinite(values)
    all_finite = bool(finite.all())
    arrays[f"{prefix}_predicted_states"] = predicted.cpu().numpy()
    arrays[f"{prefix}_finite"] = finite.cpu().numpy()
    for name, values in errors.items():
      arrays[f"{prefix}_{name}"] = values.cpu().numpy()
    summary[str(horizon)] = {
      "status": "finite" if all_finite else "nonfinite_prediction",
      "windows": count,
      "nonfinite_windows": int((~finite.all(-1)).sum()),
      "errors": {
        name: {
          "endpoint_mean": float(values[:, -1].mean()),
          "endpoint_max": float(values[:, -1].max()),
          "all_predicted_steps_mean": float(values.mean()),
        }
        for name, values in errors.items()
      }
      if all_finite
      else None,
    }
  return arrays, summary


def diagnose_file(cfg: DiagnoseConfig, file: str, output: Path) -> dict:
  if cfg.max_steps < 1:
    raise ValueError("max_steps must be positive")
  checkpoint = Path(cfg.checkpoint).expanduser().resolve()
  saved = json.loads((checkpoint.parent / "config.json").read_text())
  runner_cfg = load_runner_cfg(saved)
  check_representation_matches(saved["task_id"], runner_cfg.representation)
  if runner_cfg.representation != "gencoord":
    raise ValueError("This diagnostic currently supports GenCoord checkpoints only")
  # As in evaluate.py, loading env.pkl requires a trusted local run.
  with (checkpoint.parent / "env.pkl").open("rb") as stream:
    env_cfg = cloudpickle.load(stream)
  prepare_env(env_cfg, [file], cfg.seed)
  env_cfg.recorders["evaluation"] = RecorderTermCfg(func=StateRecorder)
  output.mkdir(parents=True, exist_ok=False)
  start = time.perf_counter()
  device = setup_device(cfg.device)
  with ExitStack() as stack, torch.inference_mode():
    base_env = ManagerBasedRlEnv(env_cfg, device=device)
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
    if int(lengths[0]) < 2:
      raise ValueError("The clip needs at least two reference frames")
    command = base_env.command_manager.get_term("motion")
    motion = command.motion
    if abs(motion.fps * base_env.step_dt - 1.0) > 1e-6:
      raise ValueError("Motion fps does not match the simulation control rate")
    policy = MotionPolicy(actor, wm, env)
    recorder = base_env.recorder_manager.get_term("evaluation")
    assert isinstance(recorder, StateRecorder)
    initial = env.get_observations()["full_state"][0].clone()
    recorder.states.append(initial)
    recorder.active[:] = True
    for _ in range(min(cfg.max_steps, int(lengths[0]) - 1)):
      if not recorder.active.any():
        break
      recorder.frames = command.time_steps.clone()
      obs = env.get_observations()
      action = actor(policy.observation(obs))
      if not torch.isfinite(action).all():
        raise FloatingPointError("Non-finite actor output in diagnostic")
      env.step(action)
    states = torch.stack(recorder.states)
    actions = torch.stack(recorder.actions)
    frames = torch.tensor(recorder.target_frames, device=device)
    terminated = np.asarray(recorder.terminated)
    truncated = np.asarray(recorder.truncated)
    if (terminated | truncated)[:-1].any():
      raise RuntimeError("Physical trace crossed an episode boundary")
    arrays, horizons = predict_windows(wm, states, actions, policy.sim_ctx)
    arrays.update(
      real_states=states.cpu().numpy(),
      raw_actions=actions.cpu().numpy(),
      sim_context=policy.sim_ctx.cpu().numpy(),
      state_time_s=np.arange(len(states)) * base_env.step_dt,
      target_frame_indices=frames.cpu().numpy(),
      terminated=terminated,
      truncated=truncated,
      reference_root_position_m=motion.root_pos_w[frames].cpu().numpy(),
      reference_root_quaternion_wxyz=motion.root_quat_w[frames].cpu().numpy(),
      reference_joint_position_rad=motion.joint_pos[frames].cpu().numpy(),
    )
    np.savez_compressed(output / "trajectories.npz", **arrays)
    result = {
      "checkpoint": str(checkpoint),
      "motion_file": str(Path(file).resolve()),
      "seed": cfg.seed,
      "device": device,
      "actor_obs": runner_cfg.actor_obs,
      "history_length": runner_cfg.history_length,
      "physical_steps": len(actions),
      "reference_frames": int(lengths[0]),
      "step_dt_s": base_env.step_dt,
      "stop_reason": "terminal" if not recorder.active.any() else "max_steps",
      "terminal_reasons": recorder.reasons[0],
      "horizons": horizons,
      "arrays_file": "trajectories.npz",
      "protocol": {
        "start_state_frame": 0,
        "first_target_frame": 1,
        "state_fields": list(env_cfg.observations["full_state"].terms),
        "num_joints": wm.representation.num_joints,
        "states": "Physical full_state observations; terminal POST refreshed before auto-reset. Root positions subtract env origin; quaternions are wxyz; velocities are world-frame.",
        "actions": "ActionManager raw actions actually applied, before scale/offset; Dynamics applies its saved scale/offset and normalization internally.",
        "prediction": "Every overlapping H-step window starts from one real state, then applies H recorded actions without reading intermediate real states or invoking the actor.",
        "alignment": "raw_actions[t] maps real_states[t] to real_states[t+1]. hH predictions[w,k] targets real_states[hH_start_indices[w]+k+1].",
        "reference": "reference_*[t] is the motion target used for physical action t. Reference targets are saved separately and never used as prediction ground truth.",
        "context": "Checkpoint-restored SimContext normalization; read from this evaluation environment after reset, fixed within the first episode.",
        "nonfinite": "Nonfinite model predictions remain in NPZ and invalidate that horizon's aggregate scores; finite windows are not selectively averaged.",
      },
    }
  result["total_seconds"] = time.perf_counter() - start
  (output / "summary.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )
  return result


def main() -> None:
  cfg = tyro.cli(DiagnoseConfig)
  files = resolve_motion_file(cfg.motion_file)
  if len(files) != 1 or not Path(files[0]).is_file() or Path(files[0]).suffix != ".npz":
    raise ValueError("Pass exactly one existing per-clip NPZ file")
  output = Path(cfg.output_dir).expanduser().resolve()
  result = diagnose_file(cfg, files[0], output)
  print(
    json.dumps(
      {key: value for key, value in result.items() if key != "protocol"}, indent=2
    )
  )


if __name__ == "__main__":
  main()
