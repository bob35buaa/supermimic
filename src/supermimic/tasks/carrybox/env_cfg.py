"""Fixed-physics G1 CarryBox M0 environment on the official mjlab stack."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import mujoco
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
from mjlab.entity import EntityCfg
from mjlab.managers import (
  ObservationTermCfg,
  RecorderTermCfg,
  RewardTermCfg,
  TerminationTermCfg,
)
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.spec_config import CollisionCfg

from supermimic.tasks.env_cfgs import gencoord_env_cfg

from .commands import CarryBoxMotionCommandCfg
from .observations import box_pose_b, box_state, carrybox_goal
from .physics import CarryBoxTransitionRecorder, nonfinite_state, reward, termination
from .rewards import CARRYBOX_REWARD_WEIGHTS, CARRYBOX_TERMINATION_THRESHOLDS

BOX_MASS = 0.5
BOX_FRICTION = 1.0


def box_mesh_path() -> Path:
  workspace = Path(__file__).resolve().parents[6]
  data_root = Path(os.environ.get("LOCOMIMIC_DATA_ROOT", workspace / "storage"))
  path = data_root / "assets/carrybox_mjlab_v1/box_hull.obj"
  if not path.is_file():
    raise FileNotFoundError(f"Prepare the SUGAR box asset first: {path}")
  return path


def get_box_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  spec.modelname = "sugar_carrybox"
  spec.add_mesh(name="sugar_box_hull", file=str(box_mesh_path()))
  body = spec.worldbody.add_body(name="box")
  body.add_freejoint(name="box_freejoint")
  geom = body.add_geom(
    name="box_collision",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname="sugar_box_hull",
    mass=BOX_MASS,
  )
  geom.condim = 3
  geom.priority = 2
  geom.friction = [BOX_FRICTION, 0.005, 0.0001]
  geom.rgba = [0.7, 0.48, 0.25, 1.0]
  return spec


def get_carrybox_robot_spec() -> mujoco.MjSpec:
  spec = get_spec()
  for side, sign in (("left", 1), ("right", -1)):
    spec.delete(spec.geom(f"{side}_hand_collision"))
    geom = spec.body(f"{side}_wrist_yaw_link").add_geom(
      name=f"{side}_hand_collision",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=f"{side}_rubber_hand",
      pos=[0.0415, sign * 0.003, 0],
    )
    geom.group = 3
    # Wrist inertias in the official asset already include the fixed rubber hand.
    geom.mass = 0
    geom.density = 0
  return spec


def carrybox_env_cfg(play: bool = False):
  cfg = gencoord_env_cfg(play=play)
  robot = cfg.scene.entities["robot"]
  robot.spec_fn = get_carrybox_robot_spec
  robot.collisions = (
    CollisionCfg(
      geom_names_expr=(".*_collision",),
      contype=1,
      conaffinity=1,
      condim={r"^(left|right)_(foot[1-7]|hand)_collision$": 3, ".*_collision": 1},
      priority={
        r"^(left|right)_hand_collision$": 2,
        r"^(left|right)_foot[1-7]_collision$": 1,
        ".*": 0,
      },
      friction={
        r"^(left|right)_hand_collision$": (BOX_FRICTION,),
        r"^(left|right)_foot[1-7]_collision$": (0.6,),
      },
    ),
  )
  cfg.scene.entities["box"] = EntityCfg(
    init_state=EntityCfg.InitialStateCfg(pos=(0.5, 0, 0.4)),
    spec_fn=get_box_spec,
  )
  cfg.scene.sensors = tuple(
    ContactSensorCfg(
      name=f"{side}_hand_box",
      primary=ContactMatch(
        mode="geom", pattern=f"{side}_hand_collision", entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="box", entity="box"),
      secondary_policy="error",
      fields=("found", "force"),
      reduce="netforce",
      history_length=4,
    )
    for side in ("left", "right")
  ) + (
    ContactSensorCfg(
      name="box_ground",
      primary=ContactMatch(mode="body", pattern="box", entity="box"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      secondary_policy="error",
      fields=("found", "force"),
      reduce="netforce",
      history_length=4,
    ),
  )
  old = cfg.commands["motion"]
  cfg.commands["motion"] = CarryBoxMotionCommandCfg(
    **{f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.init}
  )
  motion = cfg.commands["motion"]
  motion.pose_range = {}
  motion.velocity_range = {}
  motion.joint_position_range = (0.0, 0.0)
  motion.resampling_time_range = (1e9, 1e9)
  motion.debug_vis = False
  cfg.events = {}
  cfg.observations["full_state"].terms["box_state"] = ObservationTermCfg(func=box_state)
  cfg.observations["actor"].terms["box_pose_b"] = ObservationTermCfg(func=box_pose_b)
  cfg.observations["goal"] = ObservationGroupCfg(
    terms={"carrybox_goal": ObservationTermCfg(func=carrybox_goal)},
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.rewards = {
    name: RewardTermCfg(func=reward, weight=weight, params={"name": name})
    for name, weight in CARRYBOX_REWARD_WEIGHTS.items()
  }
  cfg.terminations = {
    "nonfinite": TerminationTermCfg(func=nonfinite_state),
    **{
      name: TerminationTermCfg(
        func=termination, params={"name": name, "threshold": threshold}
      )
      for name, threshold in CARRYBOX_TERMINATION_THRESHOLDS.items()
    },
    "motion_end": cfg.terminations["motion_end"],
    "time_out": cfg.terminations["time_out"],
  }
  cfg.recorders = {
    "carrybox_transition": RecorderTermCfg(func=CarryBoxTransitionRecorder)
  }
  cfg.sim.mujoco.timestep = 0.005
  cfg.decimation = 4
  cfg.sim.nconmax = 128
  cfg.sim.njmax = 600
  cfg.episode_length_s = 1e9
  return cfg
