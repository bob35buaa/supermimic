"""Prediction windows use H actions/H POST states, without teacher forcing."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.representations import create_representation
from supermimic.scripts.diagnose_world_model import predict_windows


def test_open_loop_uses_actual_actions_and_never_reads_intermediate_truth():
  rep = create_representation(
    "gencoord", 15, 1, 0.02, 4, torch.zeros(1), actor_obs_mode="rep_state"
  )
  states = torch.zeros(34, 15)
  states[:, 3] = 1.0
  states[:, 0] = torch.arange(34).square()
  actions = torch.arange(1, 34).float()[:, None]
  calls = []

  def dynamics(rep_state, action, aux, context):
    calls.append(action.clone())
    torch.testing.assert_close(context, torch.full_like(context, 7.0))
    next_aux = aux.clone()
    next_aux[:, 0] += action[:, 0]
    return next_aux, rep_state

  wm = SimpleNamespace(representation=rep, dynamics=dynamics)
  arrays, summary = predict_windows(wm, states, actions, torch.tensor([[7.0]]))
  assert len(calls) == 1 + 8 + 32
  for horizon in (1, 8, 32):
    starts = arrays[f"h{horizon}_start_indices"]
    assert len(starts) == 34 - horizon
    predictions = arrays[f"h{horizon}_predicted_states"]
    assert predictions.shape == (34 - horizon, horizon, 15)
    expected = starts[:, None] ** 2 + np.cumsum(
      starts[:, None] + np.arange(1, horizon + 1)[None], axis=1
    )
    np.testing.assert_array_equal(predictions[:, :, 0], expected)
    actual = (starts[:, None] + np.arange(1, horizon + 1)[None]) ** 2
    np.testing.assert_array_equal(
      arrays[f"h{horizon}_root_position_m"], np.abs(expected - actual)
    )
    assert summary[str(horizon)]["status"] == "finite"
  assert arrays["h32_predicted_states"][0, -1, 0] == 528
  assert summary["32"]["errors"]["root_position_m"]["endpoint_mean"] == 512

  short_arrays, short = predict_windows(
    wm, states[:6], actions[:5], torch.tensor([[7.0]])
  )
  assert short["1"]["windows"] == 5
  assert short["8"]["status"] == short["32"]["status"] == "insufficient_physical_steps"
  assert short_arrays["h32_predicted_states"].shape == (0, 32, 15)
  with pytest.raises(ValueError, match=r"T\+1"):
    predict_windows(wm, states[:5], actions[:5], torch.tensor([[7.0]]))
