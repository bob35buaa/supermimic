"""CPU conversion, semantic alignment and incomplete-output handling."""

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from mjlab.utils.lab_api.math import quat_apply

from supermimic.scripts.prepare_lafan import (
  CSV_JOINT_NAMES,
  _fk_state,
  collision_floor_heights,
  convert_clip,
  main,
  model_and_fk,
)


def _csv(path: Path) -> np.ndarray:
  t = np.arange(7) / 30
  rows = np.zeros((7, 7 + len(CSV_JOINT_NAMES)))
  rows[:, :3] = np.array([1, -2, 0.8]) + t[:, None] * [0.2, 0.3, -0.1]
  rows[:, 3], rows[:, 6] = np.sin((0.3 + 0.6 * t) / 2), np.cos((0.3 + 0.6 * t) / 2)
  rows[:, 7] = 0.2 * t
  np.savetxt(path, rows, delimiter=",")
  return rows


def test_conversion_preserves_time_units_and_named_joint_order(tmp_path: Path) -> None:
  source = tmp_path / "clip.csv"
  rows = _csv(source)
  names = list(reversed(CSV_JOINT_NAMES))
  clip = convert_clip(source, 7, names)
  assert clip["joint_names"].tolist() == names
  assert clip["joint_pos"].shape == (11, 29)
  np.testing.assert_allclose(clip["root_pos_w"][[0, -1]], rows[[0, -1], :3], atol=1e-6)
  np.testing.assert_allclose(clip["root_quat_w"][0], rows[0, [6, 3, 4, 5]], atol=1e-6)
  np.testing.assert_allclose(
    clip["root_lin_vel_w"], np.tile([0.2, 0.3, -0.1], (11, 1)), atol=1e-5
  )
  np.testing.assert_allclose(
    clip["root_ang_vel_w"], np.tile([0.6, 0, 0], (11, 1)), atol=1e-5
  )
  np.testing.assert_allclose(
    clip["joint_pos"][:, -1], 0.2 * np.arange(11) / 50, atol=1e-6
  )


def _manifest(tmp_path: Path) -> Path:
  path = tmp_path / "manifest.json"
  path.write_text(
    json.dumps(
      {
        "parents": 1,
        "frames_30hz": 7,
        "records": [
          {"parent": "clip", "source_csv": str(tmp_path / "clip.csv"), "frames_30hz": 7}
        ],
      }
    )
  )
  return path


def test_prepare_corrects_old_origins_and_com_velocities(tmp_path: Path) -> None:
  _csv(tmp_path / "clip.csv")
  model, fk = model_and_fk()
  clip = convert_clip(tmp_path / "clip.csv", 7, fk.joint_names)
  frames = np.arange(10)  # Old exporter excluded the on-grid endpoint.
  pos, quat, lin, ang = _fk_state(fk, clip, frames)
  offsets = torch.as_tensor(model.body_ipos[1:], dtype=pos.dtype).expand_as(pos)
  com_lin = lin + torch.cross(ang, quat_apply(quat, offsets), dim=-1)
  body_order = np.arange(model.nbody - 2, -1, -1)
  names = [model.body(i + 1).name for i in body_order]
  reference_dir = tmp_path / "named_v1"
  reference_dir.mkdir()
  np.savez(
    reference_dir / "clip.npz",
    fps=50,
    robot_joint_names=np.array(fk.joint_names)[::-1],
    robot_body_names=names,
    joint_pos=clip["joint_pos"][frames, ::-1],
    joint_vel=clip["joint_vel"][frames, ::-1],
    body_pos_w=(pos[:, body_order] + torch.tensor([4, -3, 0])).numpy(),
    body_quat_w=quat[:, body_order].numpy(),
    body_lin_vel_w=com_lin[:, body_order].numpy(),
    body_ang_vel_w=ang[:, body_order].numpy(),
  )
  manifest, output = _manifest(tmp_path), tmp_path / "converted"
  main(manifest, output)
  summary = json.loads((output / "summary.json").read_text())
  assert (summary["status"], summary["motions"], summary["frames_50hz"]) == (
    "complete",
    1,
    11,
  )
  comparison = summary["records"][0]["comparison"]
  np.testing.assert_allclose(comparison["removed_translation_m"], [4, -3, 0])
  assert comparison["new_minus_reference_frames"] == 1
  assert comparison["uncorrected_com_vs_link_velocity_max_m_s"] > 0.04
  ground = summary["records"][0]["ground_geometry"]
  assert ground["frames_checked"] == 11
  assert ground["mujoco_height_error_max_m"] < 1e-4
  for key in ("old_input_fk_self_consistency", "csv_conversion_fk_vs_old"):
    assert max(comparison[key].values()) < 2e-5
  loaded = MotionLoader(str(output / "clip.npz"), fk)
  assert loaded.motion_ends.tolist() == [11]
  with pytest.raises(FileExistsError):
    main(manifest, output)
  assert json.loads((output / "summary.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("error", ["frame_count", "nonfinite", "columns", "quaternion"])
def test_invalid_csv_is_rejected(tmp_path: Path, error: str) -> None:
  source = tmp_path / "clip.csv"
  rows = _csv(source)
  if error == "nonfinite":
    rows[3, 7] = np.nan
  if error == "columns":
    rows = rows[:, :-1]
  if error == "quaternion":
    rows[:, 3:7] *= 2
  np.savetxt(source, rows, delimiter=",")
  with pytest.raises(ValueError):
    convert_clip(source, 8 if error == "frame_count" else 7, CSV_JOINT_NAMES)


def test_failed_conversion_is_not_marked_complete(tmp_path: Path) -> None:
  np.savetxt(tmp_path / "clip.csv", np.zeros((7, 8)), delimiter=",")
  output = tmp_path / "converted"
  with pytest.raises(ValueError, match="columns"):
    main(_manifest(tmp_path), output)
  summary = json.loads((output / "summary.json").read_text())
  assert summary["status"] == "failed"
  assert summary["records"] == []
  assert not list(output.glob("*.npz"))


def test_interruption_is_recorded(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  def interrupt(*args) -> None:
    raise KeyboardInterrupt

  monkeypatch.setattr("supermimic.scripts.prepare_lafan.convert_clip", interrupt)
  output = tmp_path / "converted"
  with pytest.raises(KeyboardInterrupt):
    main(_manifest(tmp_path), output)
  assert json.loads((output / "summary.json").read_text())["status"] == "interrupted"


def test_tilted_capsule_height_includes_body_and_geom_rotation() -> None:
  model = mujoco.MjModel.from_xml_string("""
    <mujoco><compiler angle="radian"/><worldbody><body name="root"><freejoint/>
      <geom name="capsule" type="capsule" size="0.1 0.5" euler="0 0.5235987755982988 0"/>
    </body></worldbody></mujoco>
  """)
  pos = torch.tensor([[[0.0, 0.0, 1.0]], [[0.0, 0.0, 0.2]]])
  quat = torch.tensor([math.cos(math.pi / 12), 0, math.sin(math.pi / 12), 0])
  ids, heights = collision_floor_heights(model, pos, quat.expand(2, 1, 4))
  assert ids.tolist() == [0]
  # Two 30-degree rotations make the capsule's axis 60 degrees from vertical.
  torch.testing.assert_close(heights[:, 0], torch.tensor([0.65, -0.15]))


def test_unknown_collision_shape_is_rejected() -> None:
  model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body><freejoint/><geom type="box" size="0.1 0.2 0.3"/>
    </body></worldbody></mujoco>
  """)
  with pytest.raises(ValueError, match="sphere/capsule"):
    collision_floor_heights(
      model, torch.zeros(1, 1, 3), torch.tensor([[[1.0, 0, 0, 0]]])
    )
