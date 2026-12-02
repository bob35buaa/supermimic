"""Physical contact supervision uses the same PRE/action interval as dynamics."""

import pytest
import torch
from tensordict import TensorDict

from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics
from supermimic.representations import create_representation


def _dynamics(rep, *, predict_contacts=False):
  return Dynamics(
    rep,
    29,
    0,
    torch.ones(29),
    torch.zeros(29),
    (16, 16),
    predict_contacts=predict_contacts,
  )


def test_contact_loss_uses_strict_hand_threshold_and_pre_action_row():
  forces = torch.zeros(1, 5, 4, 3)
  forces[..., 2] = 100.0
  forces[0, 0, 1, 0] = 0.1
  forces[0, 1, 3, 0] = 0.2
  forces[0, 2, 2, 1] = 1.0
  forces[0, 3, 0, 0] = 0.2
  forces[0, 3, 3, 1] = 0.2
  forces[0, 4, 0, 1] = 0.3
  targets = torch.arange(4)
  logits = torch.eye(4).unsqueeze(0) * 3.0
  expected = torch.nn.functional.cross_entropy(logits[0], targets)
  loss = WorldModelLearner._contact_loss(logits, forces.flatten(-2))
  torch.testing.assert_close(loss, expected)


def test_carrybox_contact_head_shares_state_features_and_updates_on_cpu(monkeypatch):
  monkeypatch.setattr(torch, "compile", lambda fn: fn)
  rep = create_representation("carrybox", 84, 29, 0.02, 4, torch.zeros(29), "proprio")
  torch.manual_seed(2026)
  baseline = _dynamics(rep)
  baseline_rng = torch.get_rng_state()
  torch.manual_seed(2026)
  dynamics = _dynamics(rep, predict_contacts=True)
  assert torch.equal(torch.get_rng_state(), baseline_rng)
  baseline_weights = baseline.state_dict()
  weights = dynamics.state_dict()
  assert set(weights) - set(baseline_weights) == {
    "contact_head.weight",
    "contact_head.bias",
  }
  for key, value in baseline_weights.items():
    torch.testing.assert_close(weights[key], value, rtol=0, atol=0)
  assert baseline.contact_head is None
  assert baseline.mlp[-1].out_features == dynamics.mlp[-1].out_features == 41

  cfg = WorldModelLearnerCfg(horizon=3, contact_loss_coef=0.5)
  learner = WorldModelLearner(dynamics, rep, cfg)
  states = torch.zeros(2, cfg.horizon, 84)
  states[..., 3] = states[..., 74] = 1.0
  actions = torch.randn(2, cfg.horizon, 29)
  sim_ctx = torch.empty(2, cfg.horizon, 0)
  rep_state = rep.represent(states[:, 0])
  aux_state = rep.extract_aux_state(states[:, 0])
  args = (rep_state, actions[:, 0], aux_state, sim_ctx[:, 0])
  with torch.no_grad():
    baseline_pred = baseline(*args)
    extended_pred = dynamics.forward_with_contact(*args)
    torch.testing.assert_close(extended_pred[:2], baseline_pred, rtol=0, atol=0)
    torch.testing.assert_close(dynamics(*args), baseline_pred, rtol=0, atol=0)

  forces = torch.zeros(2, cfg.horizon, 4, 3)
  forces[0, 0, 3, 0] = 0.2
  forces[1, 1, 2, 1] = 0.3
  _, _, logits = learner._rollout(rep_state, actions, aux_state, sim_ctx[:, 0])
  assert logits.shape == (2, cfg.horizon - 1, 4)
  loss = learner._contact_loss(logits, forces.flatten(-2))
  assert dynamics.contact_head is not None
  for grad in torch.autograd.grad(
    loss, (dynamics.contact_head.weight, dynamics.mlp[0].weight)
  ):
    assert torch.isfinite(grad).all() and grad.count_nonzero() > 0

  td = TensorDict(
    {
      "state": states,
      "action": actions,
      "sim_ctx": sim_ctx,
      "contact_forces": forces.flatten(-2),
    },
    batch_size=[2, cfg.horizon],
  )
  contact_before = dynamics.contact_head.weight.detach().clone()
  logs = learner.update([td])
  torch.testing.assert_close(logs["Loss/contact"], loss.detach())
  assert torch.isfinite(logs["Loss/state"])
  assert not torch.equal(dynamics.contact_head.weight, contact_before)
  with pytest.raises(KeyError, match="contact_forces"):
    learner.update([td.exclude("contact_forces")])

  default = WorldModelLearner(_dynamics(rep), rep, WorldModelLearnerCfg(horizon=3))
  default.dynamics.load_state_dict(baseline_weights, strict=True)
  assert "Loss/contact" not in default.update([td.exclude("contact_forces")])
