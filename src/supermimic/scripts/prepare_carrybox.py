"""Freeze a content-separated 20+4 CarryBox set and convert its references."""

from __future__ import annotations

import json
import pickle
import re
import tempfile
from pathlib import Path

import numpy as np
import torch
import tyro
from scipy.spatial.transform import Rotation

from supermimic.scripts.prepare_lafan import model_and_fk

FPS = 50
HOLD_FRAMES = 50
ROOT_COM = np.array([0.0, 0.0, -0.07605])
TRACKED_BODIES = [
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
]


class ArrayUnpickler(pickle.Unpickler):
  """The local object files contain NumPy arrays, never executable objects."""

  def find_class(self, module, name):
    allowed = {
      ("numpy", "ndarray"),
      ("numpy", "dtype"),
      ("numpy.core.multiarray", "_reconstruct"),
      ("numpy._core.multiarray", "_reconstruct"),
    }
    if (module, name) not in allowed:
      raise pickle.UnpicklingError(f"Unsupported global: {module}.{name}")
    return super().find_class(module, name)


def read_object(path: Path) -> dict[str, np.ndarray]:
  with path.open("rb") as stream:
    data = ArrayUnpickler(stream).load()
  widths = {
    "obj_trans": (3,),
    "obj_rot": (3, 3),
    "obj_lin_vel": (3,),
    "obj_ang_vel": (3,),
  }
  if not isinstance(data, dict) or not widths.keys() <= data.keys():
    raise ValueError(f"Missing object fields: {path}")
  arrays = {key: np.asarray(data[key]) for key in widths}
  length = len(arrays["obj_trans"])
  if length < 3 or any(
    a.shape != (length, *widths[k]) or not np.isfinite(a).all()
    for k, a in arrays.items()
  ):
    raise ValueError(f"Invalid object arrays: {path}")
  rot = arrays["obj_rot"]
  if not np.allclose(
    rot @ rot.swapaxes(-1, -2), np.eye(3), atol=1e-4
  ) or not np.allclose(np.linalg.det(rot), 1, atol=1e-4):
    raise ValueError(f"Invalid object rotations: {path}")
  return arrays


def unit_quaternions(value: np.ndarray) -> np.ndarray:
  if value.ndim != 2 or value.shape[1] != 4 or not np.isfinite(value).all():
    raise ValueError("Expected finite (T,4) wxyz quaternions")
  norm = np.linalg.norm(value, axis=-1, keepdims=True)
  if np.max(np.abs(norm - 1)) > 1e-3:
    raise ValueError("Non-unit quaternion")
  q = value / norm
  flips = np.r_[1, np.cumprod(np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1, 1))]
  return (q * flips[:, None]).astype(np.float32)


def link_velocity(com_velocity, angular_velocity, quaternion, local_com):
  offset_w = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).apply(local_com)
  return com_velocity - np.cross(angular_velocity, offset_w)


def contact_spans(mask):
  return (
    np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    .reshape(-1, 2)
    .tolist()
  )


def convert_clip(folder, original, source_joint_names, joint_names):
  with np.load(folder / "robot_50hz.npz", allow_pickle=False) as data:
    robot = {k: data[k] for k in data.files}
  rows = len(robot["joint_pos"])
  shapes = {
    "joint_pos": (rows, 29),
    "joint_vel": (rows, 29),
    "body_pos_w": (rows, 14, 3),
    "body_quat_w": (rows, 14, 4),
    "body_lin_vel_w": (rows, 14, 3),
    "body_ang_vel_w": (rows, 14, 3),
  }
  if rows < 3 or any(
    k not in robot or robot[k].shape != shape or not np.isfinite(robot[k]).all()
    for k, shape in shapes.items()
  ):
    raise ValueError(f"Invalid refined robot arrays: {folder}")
  if len(set(source_joint_names)) != 29 or set(source_joint_names) != set(joint_names):
    raise ValueError("Source and destination joint names differ")
  order = [source_joint_names.index(name) for name in joint_names]
  obj = read_object(folder / "obj_motion_global_50hz.pkl")
  intent = np.load(folder / "contact_labels_50hz.npy", allow_pickle=False)
  if (
    len(obj["obj_trans"]) != rows or intent.shape != (rows,) or intent.dtype != np.bool_
  ):
    raise ValueError(f"Refined streams have different clocks: {folder}")
  q = unit_quaternions(robot["body_quat_w"][:, 0])
  box_q = unit_quaternions(
    Rotation.from_matrix(obj["obj_rot"]).as_quat()[:, [3, 0, 1, 2]]
  )
  arrays = {
    "root_pos_w": robot["body_pos_w"][:, 0],
    "root_quat_w": q,
    "root_lin_vel_w": link_velocity(
      robot["body_lin_vel_w"][:, 0], robot["body_ang_vel_w"][:, 0], q, ROOT_COM
    ),
    "root_ang_vel_w": robot["body_ang_vel_w"][:, 0],
    "joint_pos": robot["joint_pos"][:, order],
    "joint_vel": robot["joint_vel"][:, order],
    "box_pos_w": obj["obj_trans"],
    "box_quat_w": box_q,
    # PhysX export omits its inferred COM; differentiate the authored link origin.
    "box_lin_vel_w": np.gradient(
      obj["obj_trans"].astype(np.float64), 1 / FPS, axis=0, edge_order=2
    ),
    "box_ang_vel_w": obj["obj_ang_vel"],
    "contact_intent": intent,
  }
  if intent[-1]:
    raise ValueError("Final reference is not released; cannot append a released hold")
  for key, value in arrays.items():
    tail = np.repeat(value[-1:], HOLD_FRAMES, axis=0)
    if "vel" in key or key == "contact_intent":
      tail[:] = 0
    dtype = np.bool_ if key == "contact_intent" else np.float32
    arrays[key] = np.concatenate([value, tail]).astype(dtype)
  original_obj = read_object(original / "obj_motion_global_50hz.pkl")
  with np.load(original / "robot_50hz.npz", allow_pickle=False) as data:
    original_rows = len(data["joint_pos"])
  if (
    original_rows < rows
    or original_rows > rows + 2
    or len(original_obj["obj_trans"]) < original_rows
  ):
    raise ValueError(f"Source prefix mapping has unexpected lengths: {folder}")
  goal_quat = Rotation.from_matrix(
    original_obj["obj_rot"][original_rows - 1]
  ).as_quat()[[3, 0, 1, 2]]
  arrays.update(
    fps=np.array(FPS),
    joint_names=np.array(joint_names),
    original_goal_pose=np.r_[
      original_obj["obj_trans"][original_rows - 1], goal_quat
    ].astype(np.float32),
    source_frames=np.array(rows),
    hold_frames=np.array(HOLD_FRAMES),
    source_box_com_lin_vel_w=obj["obj_lin_vel"].astype(np.float32),
  )
  return arrays, robot


def content_groups(reservation):
  assignment = {}
  for split, names in reservation["splits"].items():
    for name in names:
      if name in assignment:
        raise ValueError("A source appears in multiple reserved splits")
      assignment[name] = split
  groups = {name: name for name in assignment}
  for group in reservation["multi_clip_groups"]:
    if len({assignment[name] for name in group}) != 1:
      raise ValueError("A content group crosses reserved splits")
    for name in group:
      groups[name] = min(group)
  return assignment, groups


def select_diverse(rows, count, first=None):
  pool = sorted(rows, key=lambda x: x["clip"])
  if len({x["content_group"] for x in pool}) < count:
    raise ValueError("Not enough independent eligible content groups")
  features = np.array(
    [[x["frames"], x["transport_m"], x["root_turn_rad"]] for x in pool]
  )
  features = (features - features.min(axis=0)) / np.maximum(
    np.ptp(features, axis=0), 1e-9
  )
  selected = [next((i for i, x in enumerate(pool) if x["source"] == first), 0)]
  while len(selected) < count:
    used = {pool[i]["content_group"] for i in selected}
    distances = np.min(
      np.sum((features[:, None] - features[selected][None]) ** 2, axis=-1), axis=1
    )
    distances[[i for i, x in enumerate(pool) if x["content_group"] in used]] = -1
    selected.append(int(distances.argmax()))
  return [pool[i] for i in selected]


def main(
  source: Path,
  original_root: Path,
  reservation_path: Path,
  joint_audit: Path,
  box_mesh: Path,
  output: Path,
):
  source, original_root, output = (
    source.resolve(),
    original_root.resolve(),
    output.resolve(),
  )
  if (
    output.exists()
    or output.is_relative_to(source)
    or output.is_relative_to(original_root)
  ):
    raise ValueError("Expected fresh output outside read-only source datasets")
  reservation = json.loads(reservation_path.read_text())
  assignment, groups = content_groups(reservation)
  source_joints = json.loads(joint_audit.read_text())["indices"]["actual_joint_names"]
  vertices = np.array(
    [
      [float(x) for x in line.split()[1:]]
      for line in box_mesh.read_text().splitlines()
      if line.startswith("v ")
    ]
  )
  if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
    raise ValueError("Invalid box mesh vertices")
  model, fk = model_and_fk()
  inventory, eligible = [], {}
  originals = sorted(original_root.glob("data_*"))
  for folder in sorted(source.iterdir()):
    match = re.fullmatch(r"data_(\d{3})_(\d+)_t0", folder.name)
    if not folder.is_dir() or not match:
      raise ValueError(f"Unexpected refined directory: {folder}")
    source_name = f"data_{match[1]}"
    if int(match[1]) >= len(originals) or originals[int(match[1])].name != source_name:
      raise ValueError("Source index does not match SUGAR's sorted input order")
    obj = read_object(folder / "obj_motion_global_50hz.pkl")
    mask = np.load(folder / "contact_labels_50hz.npy", allow_pickle=False)
    rows = len(obj["obj_trans"])
    if mask.shape != (rows,) or mask.dtype != np.bool_:
      raise ValueError(f"Invalid contact stream: {folder}")
    ids = np.flatnonzero(mask)
    pos = obj["obj_trans"]
    initial_z = float(np.median(pos[:25, 2]))
    lift = float(pos[:, 2].max() - initial_z)
    travel = float(np.linalg.norm(pos[-1, :2] - pos[0, :2]))
    floor = float((vertices @ obj["obj_rot"][-1, 2]).min() + pos[-1, 2])
    original_obj = read_object(
      original_root / source_name / "obj_motion_global_50hz.pkl"
    )
    with np.load(
      original_root / source_name / "robot_50hz.npz", allow_pickle=False
    ) as data:
      original_rows = len(data["joint_pos"])
    target_floor = float(
      (vertices @ original_obj["obj_rot"][original_rows - 1, 2]).min()
      + original_obj["obj_trans"][original_rows - 1, 2]
    )
    reasons = []
    if not len(ids) or ids[0] < 5 or rows - 1 - ids[-1] < 5:
      reasons.append("missing approach/contact/release interval")
    if lift < 0.1 or travel < 0.2:
      reasons.append("insufficient lift or transport")
    if abs(floor) > 0.03 or abs(target_floor) > 0.04:
      reasons.append("original/refined endpoint unsupported by floor")
    row = dict(
      clip=folder.name,
      source=source_name,
      content_group=groups[source_name],
      split=assignment[source_name],
      frames=rows,
      contact_spans=contact_spans(mask),
      lift_m=lift,
      transport_m=travel,
      refined_goal_floor_m=floor,
      original_goal_floor_m=target_floor,
      rejection_reasons=reasons,
    )
    inventory.append(row)
    if reasons or source_name in eligible or row["split"] == "validation":
      continue
    with np.load(folder / "robot_50hz.npz", allow_pickle=False) as data:
      q = unit_quaternions(data["body_quat_w"][:, 0])
    euler = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_euler("xyz")
    row["root_turn_rad"] = float(np.ptp(np.unwrap(euler[:, 2])))
    eligible[source_name] = row
  selected = select_diverse(
    [r for r in eligible.values() if r["split"] == "train"], 20, "data_000"
  )
  selected += select_diverse([r for r in eligible.values() if r["split"] == "test"], 4)
  records = []
  output.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(prefix=".carrybox-", dir=output.parent) as temp:
    stage = Path(temp) / "dataset"
    stage.mkdir()
    for row in selected:
      folder, original = source / row["clip"], original_root / row["source"]
      arrays, robot = convert_clip(folder, original, source_joints, fk.joint_names)
      length = row["frames"]
      pos, quat, _, _ = fk(
        *(
          torch.from_numpy(arrays[k][:length])
          for k in (
            "root_pos_w",
            "root_quat_w",
            "joint_pos",
            "root_lin_vel_w",
            "root_ang_vel_w",
            "joint_vel",
          )
        )
      )
      ids = [model.body(name).id - 1 for name in TRACKED_BODIES]
      position_error = float(
        torch.linalg.vector_norm(
          pos[:, ids] - torch.from_numpy(robot["body_pos_w"]), dim=-1
        ).max()
      )
      source_quat = unit_quaternions(robot["body_quat_w"].reshape(-1, 4))
      predicted_quat = quat[:, ids].numpy().reshape(-1, 4)
      orientation_error = float(
        (
          Rotation.from_quat(predicted_quat[:, [1, 2, 3, 0]]).inv()
          * Rotation.from_quat(source_quat[:, [1, 2, 3, 0]])
        )
        .magnitude()
        .max()
      )
      if orientation_error > 0.005:
        raise ValueError(
          f"Mapped body orientations differ by {orientation_error}: {folder}"
        )
      if position_error > 0.03:
        raise ValueError(
          f"Mapped joint/body poses differ from official FK by {position_error}: {folder}"
        )
      destination = stage / row["split"] / (row["clip"] + ".npz")
      destination.parent.mkdir(exist_ok=True)
      np.savez_compressed(destination, **arrays)
      records.append(
        row
        | dict(
          path=str(destination.relative_to(stage)),
          source_folder=str(folder),
          original_folder=str(original),
          original_goal_pose=arrays["original_goal_pose"].tolist(),
          refined_goal_pose=np.r_[
            arrays["box_pos_w"][-1], arrays["box_quat_w"][-1]
          ].tolist(),
          total_frames=length + HOLD_FRAMES,
          hold_frames=HOLD_FRAMES,
          fk_position_max_m=position_error,
        )
      )
    train = [r["path"] for r in records if r["split"] == "train"]
    test = [r["path"] for r in records if r["split"] == "test"]
    manifest = dict(
      schema_version=1,
      source=str(source),
      original_root=str(original_root),
      reservation=str(reservation_path.resolve()),
      joint_order_evidence=str(joint_audit.resolve()),
      joint_names=fk.joint_names,
      fps=FPS,
      hold_frames=HOLD_FRAMES,
      selection_rule="First eligible export per source; one per conservative content group; deterministic farthest-point coverage of duration, transport, root yaw range; train starts with data_000, test starts lexicographically. No policy scores used.",
      coordinates="Unchanged world coordinates; wxyz; pelvis and authored box link origins. Robot COM velocity corrected with [0,0,-0.07605]; box link velocity is 50Hz second-order finite difference, raw PhysX COM velocity retained separately. No resampling.",
      hold_rule="Append 50 fixed-pose frames to every already-released reference, all velocities zero and contact intent false, included in training and evaluation.",
      contact_semantics="Refiner hands_contact_label retained as reference intent only; not mjlab physical contact supervision.",
      limitations=[
        "Source video/performer independence unverified.",
        "Historical SUGAR teacher trained all source clips; new mjlab policies train only train20.",
        "Reference data are targets/RSI only, never action-transition supervision.",
      ],
      inventory_count=len(inventory),
      eligible_sources=len(eligible),
      splits=dict(train=train, test=test),
      debug_clips=train[:2],
      clips=records,
    )
    (stage / "carrybox_train20_test4_v1.json").write_text(
      json.dumps(manifest, indent=2) + "\n"
    )
    (stage / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    stage.rename(output)
  print(
    json.dumps(
      {
        "output": str(output),
        "train": train,
        "test": test,
        "fk_max_m": max(r["fk_position_max_m"] for r in records),
      },
      indent=2,
    )
  )


if __name__ == "__main__":
  tyro.cli(main)
