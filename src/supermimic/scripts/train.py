"""Script to train World Model using SuperMimicRunner."""

from __future__ import annotations

import os
from dataclasses import dataclass

import mjlab.tasks  # noqa: F401
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import (
  create_env,
  download_registry_motions,
  setup_device,
)
from supermimic.tasks.carrybox.physics import (
  ContactRewardMode,
  add_contact_reward,
  add_hand_box_rewards,
)


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  registry_name: str | None = "supermimic/wandb-registry-motions/lafan_run1_subject5"
  motion_file: str | None = None
  contact_reward_mode: ContactRewardMode = "off"
  """CarryBox hand contact consistency reward, C1 sugar or C2 strict."""
  contact_reward_weight: float = 0.0
  """Weight on the bounded contact reward rate before control-period scaling."""
  hand_box_pos_weight: float = 0.0
  """R1 hand-box position reward weight. Prototype activation weight is 0.125."""
  hand_box_ori_weight: float = 0.0
  """R2 hand-box orientation reward weight. Prototype activation weight is 0.125."""

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    env_cfg.seed = 0
    runner = SuperMimicRunnerCfg()
    if "CarryBox" in task_id:
      runner.representation = "carrybox"
      runner.actor_obs = "proprio"
      runner.history_length = 10
      runner.slot_mix = {"motion": 1.0}
    return TrainConfig(
      env=env_cfg,
      runner=runner,
    )


def main() -> None:
  # Parse first argument to choose the task.
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  device = setup_device(args.device)
  print(f"[INFO] Loading environment: {chosen_task}")

  if os.environ.get("WANDB_MODE") in {"offline", "disabled", "dryrun"} and (
    not args.motion_file or args.runner.wandb_run_path is not None
  ):
    raise ValueError("Offline training requires --motion-file and no W&B warm start")

  if args.motion_file:
    # Local motions handed straight to MotionLoader (globs/concatenates).
    if "," in args.motion_file:
      args.env.commands["motion"].motion_file = [
        os.path.expanduser(p.strip()) for p in args.motion_file.split(",")
      ]
    else:
      args.env.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    args.registry_name = None  # avoid linking a stale registry artifact for lineage
    print(f"[INFO] Using local motion file: {args.motion_file}")
  else:
    motion_file = download_registry_motions(args.registry_name)
    if motion_file is not None:
      args.env.commands["motion"].motion_file = motion_file

  # Auto-detect representation from task_id if not explicitly set
  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")

  from supermimic.runners.run_config import check_representation_matches

  check_representation_matches(chosen_task, args.runner.representation)
  if args.contact_reward_mode != "off" and (
    args.runner.representation != "carrybox" or args.runner.wm.contact_loss_coef <= 0.0
  ):
    raise ValueError(
      "Contact reward requires CarryBox and positive C0 contact supervision"
    )
  add_contact_reward(args.env, args.contact_reward_mode, args.contact_reward_weight)
  if args.runner.representation != "carrybox" and (
    args.hand_box_pos_weight or args.hand_box_ori_weight
  ):
    raise ValueError("Hand-box reward terms require CarryBox")
  add_hand_box_rewards(args.env, args.hand_box_pos_weight, args.hand_box_ori_weight)

  args.env.commands["motion"].sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )

  env = create_env(args.env, args.num_envs, device)

  # Init Runner
  runner = SuperMimicRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    registry_name=args.registry_name,
    device=device,
  )

  runner.run()


if __name__ == "__main__":
  main()
