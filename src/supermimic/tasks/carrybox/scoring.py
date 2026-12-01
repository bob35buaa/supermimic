"""Complete ground-placement scoring from actual, unaligned physical traces."""

from __future__ import annotations

import math

import numpy as np


def score_episode(
  states: np.ndarray,
  contact_forces: np.ndarray,
  original_goal: np.ndarray,
  refined_goal: np.ndarray,
  planned_steps: int,
  terminated: bool,
  *,
  dt: float = 0.02,
  box_mass: float = 0.5,
) -> dict:
  """Forces are T×substeps×[left norm, right norm, upward ground force]."""
  if (
    states.ndim != 2
    or states.shape[1] != 84
    or len(states) < 2
    or contact_forces.ndim != 3
    or contact_forces.shape[0] != len(states) - 1
    or contact_forces.shape[1] < 1
    or contact_forces.shape[2] != 3
    or original_goal.shape != (7,)
    or refined_goal.shape != (7,)
    or planned_steps < len(states) - 1
    or min(dt, box_mass) <= 0
  ):
    raise ValueError("Invalid CarryBox state/contact/goal trace layout")
  for array in (states, contact_forces, original_goal, refined_goal):
    if not np.isfinite(array).all():
      raise ValueError("Non-finite CarryBox evaluation trace")
  boxes = states[:, 71:84]
  for quat in (states[:, 3:7], boxes[:, 3:7], original_goal[3:], refined_goal[3:]):
    if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-4):
      raise ValueError("Evaluation requires unit quaternions")
  left, right, ground = np.moveaxis(contact_forces, -1, 0)
  bilateral = (left > 0.1) & (right > 0.1)
  released = ((left <= 0.1) & (right <= 0.1)).all(axis=-1)
  unsupported = (ground <= 0.1).all(axis=-1)
  lift = boxes[1:, 2] - boxes[0, 2]
  physics_dt = dt / bilateral.shape[1]
  required_grasp = math.ceil(0.1 / physics_dt)
  required_hold = math.ceil(1.0 / dt)
  streak = longest = 0
  lift_origin = None
  max_transport = 0.0
  stages: dict[str, int] = {}
  for i, substeps in enumerate(bilateral):
    for touching in substeps:
      streak = streak + 1 if touching else 0
      longest = max(longest, streak)
      if streak >= required_grasp:
        stages.setdefault("grasp_step", i + 1)
    if streak < required_grasp:
      lift_origin = None
      continue
    if lift[i] < 0.1 or not unsupported[i]:
      lift_origin = None
      continue
    stages.setdefault("lift_step", i + 1)
    position = boxes[i + 1, :2]
    if lift_origin is None:
      lift_origin = position
    distance = float(np.linalg.norm(position - lift_origin))
    max_transport = max(max_transport, distance)
    if distance >= 0.2:
      stages.setdefault("transport_step", i + 1)

  root_tilt = 2 * np.arcsin(np.clip(np.linalg.norm(states[:, 4:6], axis=-1), 0, 1))
  position_error = np.linalg.norm(boxes[1:, :3] - original_goal[:3], axis=-1)
  refined_error = np.linalg.norm(boxes[1:, :3] - refined_goal[:3], axis=-1)
  angle_error = 2 * np.arccos(np.clip(np.abs(boxes[1:, 3:7] @ original_goal[3:]), 0, 1))
  linear_speed = np.linalg.norm(boxes[1:, 7:10], axis=-1)
  angular_speed = np.linalg.norm(boxes[1:, 10:13], axis=-1)
  support = ground.min(axis=-1)
  tail = slice(-min(required_hold, len(bilateral)), None)
  checks = {
    "full_length": len(states) - 1 == planned_steps and not terminated,
    "grasp": "grasp_step" in stages,
    "lift": "lift_step" in stages,
    "transport": "transport_step" in stages,
    "hold_duration": len(bilateral) >= required_hold,
    "placement_position": bool((position_error[tail] <= 0.10).all()),
    "placement_orientation": bool((angle_error[tail] <= math.radians(15)).all()),
    "linear_stability": bool((linear_speed[tail] <= 0.02).all()),
    "angular_stability": bool((angular_speed[tail] <= 0.15).all()),
    "released": bool(released[tail].all()),
    "supported": bool((support[tail] >= 0.5 * box_mass * 9.81).all()),
    "robot_stable": bool(
      (states[:, 2] >= 0.35).all() and (root_tilt <= math.pi / 3).all()
    ),
  }
  return {
    "success": all(checks.values()),
    "checks": checks,
    "failure_reasons": [name for name, passed in checks.items() if not passed],
    "phase_steps": stages,
    "steps": len(states) - 1,
    "planned_steps": planned_steps,
    "longest_bilateral_seconds": longest * physics_dt,
    "maximum_lift_m": float(lift.max()),
    "maximum_transport_during_grasp_m": max_transport,
    "tail_max_original_position_error_m": float(position_error[tail].max()),
    "tail_max_refined_position_error_m": float(refined_error[tail].max()),
    "tail_max_orientation_error_rad": float(angle_error[tail].max()),
    "tail_max_linear_speed_m_s": float(linear_speed[tail].max()),
    "tail_max_angular_speed_rad_s": float(angular_speed[tail].max()),
    "tail_min_support_n": float(support[tail].min()),
    "orientation_symmetry": "none; original task quaternion",
  }
