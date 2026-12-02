"""CarryBox ONNX goal metadata matches the actor input layout."""

from types import SimpleNamespace

import onnx
import pytest
import torch

from supermimic.models import MultiEncoderAE
from supermimic.runners import exporter
from supermimic.tasks.task_spec import TaskSpec


@pytest.fixture
def export_actor(tmp_path, monkeypatch):
  monkeypatch.setattr(
    exporter,
    "get_base_metadata",
    lambda *_: {
      "observation_names": ["history"],
      "observation_terms_scale": [1.0],
      "observation_terms_clip": [[-1.0, 1.0]],
      "observation_terms_flatten_history_dim": [True],
    },
  )

  def export(mode, width):
    actor = MultiEncoderAE(
      obs_dim=102,
      action_dim=29,
      task_specs=[TaskSpec("motion", width, lambda *_: None)],
      slot_mix={"motion": 1.0},
      latent_dim=4,
      hidden_dims=(8,),
      latent_bc_weight=0.0,
      history_length=10,
    )
    command = SimpleNamespace(
      cfg=SimpleNamespace(box_reference=mode),
      motion=SimpleNamespace(box_pos_w=torch.zeros(1, 3), joint_pos=torch.zeros(1, 29)),
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: command))
    [path] = exporter.export_actor_as_onnx(actor, env, str(tmp_path), "test", [102])
    return onnx.load(path)

  return export


@pytest.mark.parametrize(
  ("mode", "stride", "extra_widths"),
  [
    ("current", None, []),
    ("future_position", 5, [27]),
    ("future_pose", 5, [27, 54]),
    ("future_pose_contiguous", 1, [27, 54]),
  ],
)
def test_carrybox_export_goal_layout(export_actor, mode, stride, extra_widths):
  widths = [580, 3, 6, 1, *extra_widths, 60]
  model = export_actor(mode, sum(widths))
  onnx.checker.check_model(model)
  metadata = {entry.key: entry.value for entry in model.metadata_props}
  names = [
    "joint_pos_vel_10_stride5",
    "current_box_target_pos_b",
    "current_box_target_rot6d_b",
    "current_contact_intent",
  ]
  if stride is None:
    assert metadata["task"] == "CarryBox-M0"
    assert "box_reference" not in metadata
    assert "future_box_frame_offsets" not in metadata
  else:
    assert metadata["task"] == "CarryBox"
    names.append(f"future_box_target_pos_9_stride{stride}_b")
    if len(extra_widths) == 2:
      names.append(f"future_box_target_rot6d_9_stride{stride}_b")
    assert metadata["box_reference"] == mode
    assert list(map(float, metadata["future_box_frame_offsets"].split(","))) == [
      stride * index for index in range(1, 10)
    ]
  assert metadata["goal_names"].split(",") == [*names, "anchor_rot6d_10_stride5_b"]
  assert list(map(float, metadata["goal_widths"].split(","))) == widths
  assert model.graph.input[0].type.tensor_type.shape.dim[1].dim_value == 1020 + sum(
    widths
  )


def test_carrybox_export_rejects_actor_goal_mismatch(export_actor, tmp_path):
  with pytest.raises(ValueError, match="metadata describes 731.*actor expects 650"):
    export_actor("future_pose", 650)
  assert not (tmp_path / "policy_motion.onnx").exists()
