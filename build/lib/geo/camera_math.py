"""Shared pinhole camera geometry and ENU coordinate basis utilities."""

from __future__ import annotations

import math

import numpy as np


def camera_axes_enu(
    yaw_deg: float,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    gimbal_pitch_deg: float = -60.0,
    gimbal_yaw_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit camera basis vectors (right, cam_down, forward) in ENU world coordinates."""
    total_yaw_rad = math.radians(yaw_deg + gimbal_yaw_deg)
    total_pitch_rad = math.radians(pitch_deg + gimbal_pitch_deg)
    roll_rad = math.radians(roll_deg)

    fwd = np.array(
        [
            math.cos(total_pitch_rad) * math.sin(total_yaw_rad),
            math.cos(total_pitch_rad) * math.cos(total_yaw_rad),
            math.sin(total_pitch_rad),
        ],
        dtype=np.float64,
    )
    fwd /= np.linalg.norm(fwd)

    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # If pointing nearly straight nadir/zenith, choose horizontal right perpendicular to yaw
    if abs(float(np.dot(fwd, up_world))) > 0.999:
        right = np.array([math.cos(total_yaw_rad), -math.sin(total_yaw_rad), 0.0], dtype=np.float64)
    else:
        right = np.cross(fwd, up_world)
    right /= np.linalg.norm(right)

    cam_down = np.cross(fwd, right)
    cam_down /= np.linalg.norm(cam_down)

    if abs(roll_rad) > 1e-9:
        c, s = math.cos(roll_rad), math.sin(roll_rad)
        right_rot = right * c + cam_down * s
        down_rot = -right * s + cam_down * c
        right, cam_down = right_rot, down_rot

    return right, cam_down, fwd


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    r_earth = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a))))
