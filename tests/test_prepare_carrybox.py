"""Reference conversion boundaries, clock, and frame semantics on CPU."""

import io
import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from supermimic.scripts.prepare_carrybox import (
  HOLD_FRAMES,
  ROOT_COM,
  ArrayUnpickler,
  content_groups,
  convert_clip,
  link_velocity,
  main,
  read_object,
  select_diverse,
  unit_quaternions,
)


def fixture(tmp_path):
  refined, original = tmp_path / "refined", tmp_path / "original"
  refined.mkdir()
  original.mkdir()
  t = np.arange(7) / 50
  quat = Rotation.from_euler("y", (0.4 + 0.3 * t)[:, None]).as_quat()[:, [3, 0, 1, 2]]
  omega = np.tile([0, 0.3, 0], (7, 1))
  offset = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).apply(ROOT_COM)
  com_vel = np.tile([0.2, 0.1, 0.3], (7, 1)) + np.cross(omega, offset)
  robot = {
    "joint_pos": np.tile(np.arange(29), (7, 1)).astype(float),
    "joint_vel": np.tile(np.arange(29) / 10, (7, 1)),
    "body_pos_w": np.zeros((7, 14, 3)),
    "body_quat_w": np.repeat(quat[:, None], 14, axis=1),
    "body_lin_vel_w": np.repeat(com_vel[:, None], 14, axis=1),
    "body_ang_vel_w": np.repeat(omega[:, None], 14, axis=1),
  }
  np.savez(refined / "robot_50hz.npz", **robot)
  np.savez(original / "robot_50hz.npz", joint_pos=np.zeros((8, 29)))
  pos = np.stack([2 * t, -3 * t, 0.2 + t**2], axis=-1)
  obj = {
    "obj_trans": pos,
    "obj_rot": Rotation.from_euler("z", (0.2 + t)[:, None]).as_matrix(),
    "obj_lin_vel": np.full((7, 3), 99.0),
    "obj_ang_vel": np.tile([0, 0, 1], (7, 1)),
  }
  with (refined / "obj_motion_global_50hz.pkl").open("wb") as stream:
    pickle.dump(obj, stream, protocol=4)
  raw_obj = {k: np.concatenate([v, v[-1:]]) for k, v in obj.items()}
  raw_obj["obj_trans"][-1] = [3, 4, 5]
  with (original / "obj_motion_global_50hz.pkl").open("wb") as stream:
    pickle.dump(raw_obj, stream, protocol=4)
  np.save(
    refined / "contact_labels_50hz.npy", [False, True, True, True, False, False, False]
  )
  return refined, original, [f"joint_{i}" for i in range(29)], t


def test_conversion_preserves_clock_joint_mapping_and_real_goal(tmp_path):
  refined, original, names, t = fixture(tmp_path)
  clip, _ = convert_clip(refined, original, names, names[::-1])
  assert clip["joint_names"].tolist() == names[::-1]
  assert clip["joint_pos"].shape == (7 + HOLD_FRAMES, 29)
  assert clip["source_frames"] == 7 and clip["fps"] == 50
  np.testing.assert_allclose(clip["joint_pos"][0], np.arange(29)[::-1])
  np.testing.assert_allclose(
    clip["root_lin_vel_w"][:7], np.tile([0.2, 0.1, 0.3], (7, 1))
  )
  np.testing.assert_allclose(clip["box_lin_vel_w"][:7, 0], 2)
  np.testing.assert_allclose(clip["box_lin_vel_w"][:7, 1], -3)
  np.testing.assert_allclose(clip["box_lin_vel_w"][:7, 2], 2 * t, atol=1e-6)
  np.testing.assert_allclose(clip["original_goal_pose"][:3], [3, 4, 5])
  assert np.all(clip["source_box_com_lin_vel_w"] == 99)
  for key in (
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_vel",
    "box_lin_vel_w",
    "box_ang_vel_w",
    "contact_intent",
  ):
    assert not clip[key][7:].any()
  np.testing.assert_allclose(
    clip["box_pos_w"][7:], np.tile(clip["box_pos_w"][6], (HOLD_FRAMES, 1))
  )


def test_com_correction_under_nontrivial_rotation():
  quat = Rotation.from_euler("xyz", [[0.3, -0.2, 0.7]]).as_quat()[:, [3, 0, 1, 2]]
  omega, local_com = np.array([[0.4, 0.2, -0.3]]), np.array([0.1, -0.2, 0.3])
  offset = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).apply(local_com)
  expected = np.array([[1.0, -2.0, 3.0]])
  np.testing.assert_allclose(
    link_velocity(expected + np.cross(omega, offset), omega, quat, local_com), expected
  )
  q = np.repeat(quat, 4, axis=0)
  q[1::2] *= -1
  fixed = unit_quaternions(q)
  assert np.all(np.sum(fixed[1:] * fixed[:-1], axis=1) > 0)


@pytest.mark.parametrize("failure", ["clock", "rotation", "names", "unreleased"])
def test_bad_streams_are_rejected(tmp_path, failure):
  refined, original, names, _ = fixture(tmp_path)
  if failure == "clock":
    np.save(refined / "contact_labels_50hz.npy", np.zeros(6, dtype=bool))
  elif failure == "rotation":
    obj = read_object(refined / "obj_motion_global_50hz.pkl")
    obj["obj_rot"][0, 0, 0] = 4
    with (refined / "obj_motion_global_50hz.pkl").open("wb") as stream:
      pickle.dump(obj, stream, protocol=4)
  elif failure == "names":
    names[0] = names[1]
  else:
    np.save(refined / "contact_labels_50hz.npy", np.ones(7, dtype=bool))
  with pytest.raises(ValueError):
    convert_clip(refined, original, names, names[::-1])


def test_pickle_disallows_non_array_objects():
  with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
    ArrayUnpickler(io.BytesIO(pickle.dumps(Path("/tmp")))).load()


def test_content_groups_never_cross_split_and_selection_is_diverse():
  good = {
    "splits": {"train": ["a", "b"], "test": ["c"]},
    "multi_clip_groups": [["a", "b"]],
  }
  _, groups = content_groups(good)
  assert groups["a"] == groups["b"]
  good["multi_clip_groups"] = [["a", "c"]]
  with pytest.raises(ValueError, match="crosses"):
    content_groups(good)
  rows = [
    dict(
      clip=str(i),
      source=str(i),
      content_group=str(i // 2),
      frames=100 + i,
      transport_m=i,
      root_turn_rad=i / 10,
    )
    for i in range(8)
  ]
  selected = select_diverse(rows, 4, "0")
  assert len({x["content_group"] for x in selected}) == 4
  assert selected[0]["source"] == "0"
  assert selected == select_diverse(rows, 4, "0")


@pytest.mark.parametrize("inside_source", [False, True])
def test_prepare_refuses_overwrite_and_source_output(tmp_path, inside_source):
  source = tmp_path / "source"
  source.mkdir()
  output = source / "derived" if inside_source else tmp_path / "existing"
  if not inside_source:
    output.mkdir()
    (output / "keep.txt").write_text("existing result")
  with pytest.raises(ValueError, match="fresh output"):
    main(
      source,
      tmp_path / "original",
      tmp_path / "reservation.json",
      tmp_path / "audit.json",
      tmp_path / "mesh.obj",
      output,
    )
  if not inside_source:
    assert (output / "keep.txt").read_text() == "existing result"
  else:
    assert not output.exists()
