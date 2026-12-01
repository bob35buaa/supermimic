"""Convert the local LAFAN CSV manifest with mjlab, without registry uploads."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
from mjlab.scripts.csv_to_npz import MotionLoader as CsvMotionLoader
from mjlab.tasks.tracking.mdp.commands import MOTION_FIELDS, MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply, quat_error_magnitude, quat_mul

# The headerless G1 CSV order documented by LAFAN1_Retargeting_Dataset.
CSV_JOINT_NAMES = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]


def model_and_fk() -> tuple[mujoco.MjModel, ForwardKinematics]:
  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
  fk = ForwardKinematics(
    model,
    torch.arange(1, model.nbody),
    torch.as_tensor(model.jnt_qposadr[joints]),
    torch.arange(model.nbody - 1),
  )
  if set(fk.joint_names) != set(CSV_JOINT_NAMES):
    raise ValueError("G1 model and LAFAN CSV have different joint names")
  return model, fk


def convert_clip(
  source_csv: Path, input_frames: int, joint_names: list[str]
) -> dict[str, np.ndarray]:
  if input_frames < 3:
    raise ValueError(f"{source_csv}: need at least three input frames")
  motion = CsvMotionLoader(
    str(source_csv), CSV_JOINT_NAMES, input_fps=30, output_fps=50, device="cpu"
  )
  if motion.input_frames != input_frames:
    raise ValueError(f"{source_csv}: frame count disagrees with the manifest")
  raw_norm_error = (motion.motion_base_rots_input.norm(dim=-1) - 1).abs()
  if not torch.isfinite(raw_norm_error).all() or raw_norm_error.max() > 1e-3:
    raise ValueError(f"{source_csv}: invalid input quaternion")
  order = [CSV_JOINT_NAMES.index(name) for name in joint_names]
  arrays = {
    "root_pos_w": motion.motion_base_poss.numpy(),
    "root_quat_w": motion.motion_base_rots.numpy(),
    "root_lin_vel_w": motion.motion_base_lin_vels.numpy(),
    "root_ang_vel_w": motion.motion_base_ang_vels.numpy(),
    "joint_pos": motion.motion_dof_poss.numpy()[:, order],
    "joint_vel": motion.motion_dof_vels.numpy()[:, order],
  }
  frames = math.floor((input_frames - 1) * 50 / 30 + 1e-6) + 1
  widths = (3, 4, 3, 3, len(joint_names), len(joint_names))
  for (key, value), width in zip(arrays.items(), widths, strict=True):
    if value.shape != (frames, width) or not np.isfinite(value).all():
      raise ValueError(f"{source_csv}: invalid shape or non-finite {key}")
  if np.abs(np.linalg.norm(arrays["root_quat_w"], axis=-1) - 1).max() > 1e-4:
    raise ValueError(f"{source_csv}: output quaternions are not unit length")
  arrays.update(fps=np.array(50), joint_names=np.array(joint_names))
  return arrays


def _fk_state(
  fk: ForwardKinematics, clip: dict[str, np.ndarray], frames: np.ndarray
) -> tuple[torch.Tensor, ...]:
  return fk(
    *(
      torch.as_tensor(clip[key][frames])
      for key in (
        "root_pos_w",
        "root_quat_w",
        "joint_pos",
        "root_lin_vel_w",
        "root_ang_vel_w",
        "joint_vel",
      )
    )
  )


def _errors(
  actual: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]
) -> dict[str, float]:
  pos, quat, lin, ang = actual
  ref_pos, ref_quat, ref_lin, ref_ang = expected
  return {
    "position_max_m": float((pos - ref_pos).norm(dim=-1).max()),
    "orientation_max_rad": float(quat_error_magnitude(quat, ref_quat).max()),
    "link_linear_velocity_max_m_s": float((lin - ref_lin).norm(dim=-1).max()),
    "angular_velocity_max_rad_s": float((ang - ref_ang).norm(dim=-1).max()),
  }


def collision_floor_heights(
  model: mujoco.MjModel, body_pos: torch.Tensor, body_quat: torch.Tensor
) -> tuple[np.ndarray, torch.Tensor]:
  """Lowest world z of every collidable robot sphere/capsule, without stepping."""
  ids = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
  kinds = model.geom_type[ids]
  sphere, capsule = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE
  if len(ids) == 0 or np.any((kinds != sphere) & (kinds != capsule)):
    raise ValueError("Collision height checks require nonempty sphere/capsule geoms")
  if np.any(model.geom_bodyid[ids] == 0):
    raise ValueError("Collision height checks expect robot geoms, not world geoms")
  rows = model.geom_bodyid[ids] - 1
  pos, quat = body_pos[:, rows], body_quat[:, rows]
  local_pos = torch.as_tensor(model.geom_pos[ids], dtype=pos.dtype).expand_as(pos)
  local_quat = torch.as_tensor(model.geom_quat[ids], dtype=quat.dtype).expand_as(quat)
  center = pos + quat_apply(quat, local_pos)
  geom_quat = quat_mul(quat, local_quat)
  z_axis = torch.zeros_like(pos)
  z_axis[..., 2] = 1
  vertical_axis = quat_apply(geom_quat, z_axis)[..., 2].abs()
  radius = torch.as_tensor(model.geom_size[ids, 0], dtype=pos.dtype)
  half_length = torch.as_tensor(
    np.where(kinds == capsule, model.geom_size[ids, 1], 0), dtype=pos.dtype
  )
  return ids, center[..., 2] - vertical_axis * half_length - radius


def audit_ground(
  clip: dict[str, np.ndarray], model: mujoco.MjModel, fk: ForwardKinematics
) -> dict:
  frames = len(clip["joint_pos"])
  minimum, below, worst_frame, worst_geom = float("inf"), 0, 0, 0
  for start in range(0, frames, 4096):
    pos, quat, _, _ = _fk_state(fk, clip, np.arange(start, min(start + 4096, frames)))
    ids, heights = collision_floor_heights(model, pos, quat)
    if not torch.isfinite(heights).all():
      raise ValueError("Non-finite collision geometry height")
    below += int((heights < -0.01).any(dim=-1).sum())
    if heights.min() < minimum:
      minimum = float(heights.min())
      index = int(heights.argmin())
      worst_frame, worst_geom = start + index // len(ids), int(ids[index % len(ids)])

  samples = np.unique([0, frames // 2, frames - 1])
  pos, quat, _, _ = _fk_state(fk, clip, samples)
  ids, predicted = collision_floor_heights(model, pos, quat)
  data = mujoco.MjData(model)
  q_adr = [model.jnt_qposadr[model.joint(name).id] for name in fk.joint_names]
  half_length = np.where(
    model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_CAPSULE, model.geom_size[ids, 1], 0
  )
  errors = []
  for row, frame in enumerate(samples):
    data.qpos[:] = model.qpos0
    data.qpos[:3], data.qpos[3:7] = (
      clip["root_pos_w"][frame],
      clip["root_quat_w"][frame],
    )
    data.qpos[q_adr] = clip["joint_pos"][frame]
    mujoco.mj_forward(model, data)
    expected = (
      data.geom_xpos[ids, 2]
      - np.abs(data.geom_xmat[ids].reshape(-1, 3, 3)[:, 2, 2]) * half_length
      - model.geom_size[ids, 0]
    )
    errors.append(float(np.abs(predicted[row].numpy() - expected).max()))
  if max(errors) > 1e-4:
    raise ValueError(f"FK collision height differs from MuJoCo by {max(errors)} m")
  return {
    "frames_checked": frames,
    "collision_geoms": len(ids),
    "minimum_geometry_z_m": minimum,
    "maximum_penetration_m": max(0.0, -minimum),
    "frames_below_minus_0_01_m": below,
    "worst_frame": worst_frame,
    "worst_geom": model.geom(worst_geom).name,
    "mujoco_check_frames": samples.tolist(),
    "mujoco_height_error_max_m": max(errors),
  }


def compare_named(
  clip: dict[str, np.ndarray],
  reference_path: Path,
  model: mujoco.MjModel,
  fk: ForwardKinematics,
) -> dict:
  with np.load(reference_path) as archive:
    old = {key: archive[key] for key in archive.files}
  if old["fps"].item() != 50:
    raise ValueError(f"{reference_path}: expected 50 Hz reference")
  old_bodies = old["robot_body_names"].tolist()
  old_joints = old["robot_joint_names"].tolist()
  if len(set(old_bodies)) != len(old_bodies):
    raise ValueError(f"{reference_path}: duplicate body names")
  if len(set(old_joints)) != len(old_joints) or set(old_joints) != set(fk.joint_names):
    raise ValueError(f"{reference_path}: different or duplicate joint names")
  root = old_bodies.index("pelvis")
  body_ids = np.array([model.body(name).id for name in old_bodies])
  joint_order = [old_joints.index(name) for name in fk.joint_names]
  common_frames = min(len(clip["joint_pos"]), len(old["joint_pos"]))
  if common_frames < 3:
    raise ValueError(f"{reference_path}: need three shared frames")
  frames = np.unique(
    np.linspace(0, common_frames - 1, min(33, common_frames), dtype=int)
  )
  translation = old["body_pos_w"][0, root] - clip["root_pos_w"][0]
  pos, quat, lin_com, ang = (
    torch.as_tensor(old[key][frames])
    for key in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
  )
  # IsaacLab stores link poses but COM linear velocities in these named files.
  com_offset = quat_apply(
    quat, torch.as_tensor(model.body_ipos[body_ids], dtype=quat.dtype).expand_as(pos)
  )
  lin_link = lin_com - torch.cross(ang, com_offset, dim=-1)
  expected = (pos - torch.as_tensor(translation), quat, lin_link, ang)
  old_inputs = {
    "root_pos_w": expected[0][:, root].numpy(),
    "root_quat_w": quat[:, root].numpy(),
    "root_lin_vel_w": lin_link[:, root].numpy(),
    "root_ang_vel_w": ang[:, root].numpy(),
    "joint_pos": old["joint_pos"][frames][:, joint_order],
    "joint_vel": old["joint_vel"][frames][:, joint_order],
  }
  if any(not torch.isfinite(value).all() for value in expected) or any(
    not np.isfinite(value).all() for value in old_inputs.values()
  ):
    raise ValueError(f"{reference_path}: non-finite comparison input")
  self_fk = tuple(
    x[:, body_ids - 1] for x in _fk_state(fk, old_inputs, np.arange(len(frames)))
  )
  new_fk = tuple(x[:, body_ids - 1] for x in _fk_state(fk, clip, frames))
  return {
    "reference": str(reference_path),
    "reference_frames": len(old["joint_pos"]),
    "new_minus_reference_frames": len(clip["joint_pos"]) - len(old["joint_pos"]),
    "sample_frames": frames.tolist(),
    "removed_translation_m": translation.tolist(),
    "old_input_fk_self_consistency": _errors(self_fk, expected),
    "csv_conversion_fk_vs_old": _errors(new_fk, expected),
    "uncorrected_com_vs_link_velocity_max_m_s": float(
      (self_fk[2] - lin_com).norm(dim=-1).max()
    ),
    "joint_position_max_rad": float(
      np.abs(clip["joint_pos"][frames] - old_inputs["joint_pos"]).max()
    ),
    "joint_velocity_max_rad_s": float(
      np.abs(clip["joint_vel"][frames] - old_inputs["joint_vel"]).max()
    ),
  }


def main(manifest: Path, output_dir: Path) -> None:
  """Convert every manifest CSV; output_dir must be new. Runs entirely on CPU."""
  source = json.loads(manifest.read_text())
  records = source["records"]
  names = [record["parent"] for record in records]
  if not records or len(set(names)) != len(names):
    raise ValueError("Manifest needs nonempty, unique clip names")
  if any(not name or Path(name).name != name or name in (".", "..") for name in names):
    raise ValueError("Clip names must be plain filenames")
  if source["parents"] != len(records):
    raise ValueError("Manifest parent count disagrees with its records")
  if source["frames_30hz"] != sum(record["frames_30hz"] for record in records):
    raise ValueError("Manifest total frames disagree with its records")
  model, fk = model_and_fk()
  output_dir.mkdir(parents=True, exist_ok=False)
  summary = {
    "status": "running",
    "source_manifest": str(manifest.resolve()),
    "source_repo": source.get("source_repo"),
    "source_revision": source.get("source_revision"),
    "input_fps": 30,
    "output_fps": 50,
    "input_quaternion_order": "xyzw",
    "output_quaternion_order": "wxyz",
    "positions": "metres, world frame, root link origin",
    "angular_velocity": "radians/second, world frame",
    "joint_positions": "radians",
    "model_xml": str(G1_XML),
    "joint_names": fk.joint_names,
    "fk_body_names": [model.body(i).name for i in range(1, model.nbody)],
    "old_linear_velocity_correction": "v_link = v_com - omega cross R(body_ipos)",
    "fk_comparison": "33 evenly spaced shared 50 Hz frames per clip, including endpoints",
    "ground_penetration_check": "full-frame sphere/capsule lower bounds at z=0; kinematics only",
    "physics_tracking": "not_run",
    "records": [],
  }
  summary_path = output_dir / "summary.json"
  summary_path.write_text(json.dumps(summary, indent=2) + "\n")
  joints = [model.joint(name).id for name in fk.joint_names]
  low, high = model.jnt_range[joints].T
  try:
    for record in records:
      name = record["parent"]
      csv_path = Path(record["source_csv"])
      clip = convert_clip(csv_path, record["frames_30hz"], fk.joint_names)
      comparison = compare_named(
        clip, manifest.parent / "named_v1" / f"{name}.npz", model, fk
      )
      ground = audit_ground(clip, model, fk)
      excess = np.maximum(
        np.maximum(low - clip["joint_pos"], clip["joint_pos"] - high), 0
      )
      quat = clip["root_quat_w"]
      info = {
        "name": name,
        "source_csv": str(csv_path),
        "output_file": f"{name}.npz",
        "input_frames": record["frames_30hz"],
        "output_frames": len(clip["joint_pos"]),
        "source_duration_s": (record["frames_30hz"] - 1) / 30,
        "last_output_time_s": (len(clip["joint_pos"]) - 1) / 50,
        "quaternion_norm_error_max": float(
          np.abs(np.linalg.norm(quat, axis=-1) - 1).max()
        ),
        "quaternion_adjacent_sign_flips": int(
          (np.sum(quat[1:] * quat[:-1], axis=-1) < 0).sum()
        ),
        "joint_limit_excess_max_rad": float(excess.max()),
        "joint_limit_excess_frames_over_1e-4_rad": int(
          (excess > 1e-4).any(axis=-1).sum()
        ),
        "comparison": comparison,
        "ground_geometry": ground,
      }
      np.savez(output_dir / f"{name}.npz", **clip)
      summary["records"].append(info)
      summary_path.write_text(json.dumps(summary, indent=2) + "\n")
      print(f"{name}: {info['output_frames']} frames; FK comparison recorded")
    loaded = MotionLoader([str(output_dir / f"{name}.npz") for name in names], fk)
    expected_ends = np.cumsum([r["output_frames"] for r in summary["records"]])
    if loaded.motion_names != names or not np.array_equal(
      loaded.motion_ends.numpy(), expected_ends
    ):
      raise ValueError("Official loader changed clip names or boundaries")
    for field in MOTION_FIELDS:
      if not torch.isfinite(getattr(loaded, field)).all():
        raise ValueError(f"Official loader returned non-finite {field}")
    summary.update(
      status="complete", motions=len(names), frames_50hz=loaded.time_step_total
    )
  except KeyboardInterrupt:
    summary.update(status="interrupted", error="KeyboardInterrupt")
    raise
  except Exception as exc:
    summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
  tyro.cli(main)
