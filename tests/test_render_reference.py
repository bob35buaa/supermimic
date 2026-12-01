import pytest

from supermimic.scripts.render_reference import frame_indices


def test_reference_replay_preserves_time_and_clamps_at_clip_end():
  assert list(frame_indices(100, 50, 1.8, 10)) == [90, 92, 94, 96, 98]
  assert len(frame_indices(1000, 50, 0, 10)) == 250
  with pytest.raises(ValueError):
    frame_indices(100, 50, 2, 1)
  with pytest.raises(ValueError):
    frame_indices(100, 30, 0, 1)
