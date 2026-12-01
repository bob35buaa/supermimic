"""Physical contact timing and original target are required for success."""

import numpy as np
import pytest

from supermimic.tasks.carrybox.scoring import score_episode


def trace():
  states = np.zeros((101, 84))
  states[:, 2] = 0.8
  states[:, 3] = states[:, 74] = 1
  states[:, 73] = 0.2
  states[5:40, 73] = 0.4
  states[5:40, 71] = np.linspace(0, 0.4, 35)
  states[40:, 71] = 0.4
  forces = np.zeros((100, 4, 3))
  forces[1:40, :, :2] = 1
  forces[:, :, 2] = 4.905
  forces[4:39, :, 2] = 0
  return states, forces, states[-1, 71:78].copy()


def test_complete_grasp_transport_release_and_support():
  states, forces, goal = trace()
  result = score_episode(states, forces, goal, goal, 100, False)
  assert result["success"]
  assert result["maximum_transport_during_grasp_m"] >= 0.2


def test_alternating_hands_never_count_as_bilateral_grasp():
  states, forces, goal = trace()
  forces[:, 0::2, 0] = forces[:, 1::2, 1] = 0
  result = score_episode(states, forces, goal, goal, 100, False)
  assert not result["checks"]["grasp"]


def test_refined_goal_does_not_replace_original_task():
  states, forces, goal = trace()
  original = goal.copy()
  original[0] += 0.2
  result = score_episode(states, forces, original, goal, 100, False)
  assert not result["checks"]["placement_position"]
  assert result["tail_max_refined_position_error_m"] == 0


def test_brief_contacts_do_not_create_continuous_grasp():
  states, forces, goal = trace()
  forces[:, 1:, :2] = 0
  result = score_episode(states, forces, goal, goal, 100, False)
  assert not result["checks"]["grasp"]
  assert result["longest_bilateral_seconds"] == 0.005


def test_ground_supported_motion_is_not_lift_and_transport():
  states, forces, goal = trace()
  forces[:, :, 2] = 4.905
  result = score_episode(states, forces, goal, goal, 100, False)
  assert result["checks"]["grasp"]
  assert not result["checks"]["lift"]
  assert not result["checks"]["transport"]


def test_terminal_and_missing_support_fail():
  states, forces, goal = trace()
  forces[-1, 0, 2] = 0
  result = score_episode(states, forces, goal, goal, 100, True)
  assert not result["checks"]["full_length"]
  assert not result["checks"]["supported"]
  with pytest.raises(ValueError, match="layout"):
    score_episode(states, forces[:-1], goal, goal, 100, False)
