"""Kinematics extraction from trajectories: speed, heading, acceleration.

Works on any Trajectory (tracker output, ground-truth annotations, or probe
data), so the same code path serves nuScenes validation and the roadside
study. Derivatives are computed with central finite differences on the
(already Kalman-smoothed) positions; an optional moving-average pass guards
against residual jitter, since acceleration amplifies noise twice.
"""

from __future__ import annotations

import numpy as np

from lidar_pilot.trajectory import Trajectory


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along axis 0; window <= 1 is a no-op.

    The window is odd-width (an even request is rounded down) and its
    half-width shrinks symmetrically near the ends: sample k averages
    k-h..k+h with h = min(window // 2, k, n-1-k). The average therefore stays
    centred and leaves straight-line motion unchanged. (np.convolve with
    mode="same", used before, zero-pads: on roadside tracks far from the
    sensor origin it pulled the end positions towards (0, 0) and faked speeds
    of tens of m/s at both ends of every track.)
    """
    if window <= 1 or len(values) < window:
        return values
    values = np.asarray(values, dtype=float)
    n, h = len(values), (window - 1) // 2
    k = np.arange(n)
    half = np.minimum(h, np.minimum(k, n - 1 - k))
    csum = np.concatenate([np.zeros((1,) + values.shape[1:]), np.cumsum(values, axis=0)])
    width = (2 * half + 1).reshape((-1,) + (1,) * (values.ndim - 1))
    return (csum[k + half + 1] - csum[k - half]) / width


def _velocity(xy: np.ndarray, t: np.ndarray, smooth_window: int = 1) -> np.ndarray:
    """Central-difference velocity for raw (xy, t) arrays.

    Split out from `velocity` so hot callers (e.g. ttc_series, which resamples
    onto a fresh grid for every track pair) can skip the Trajectory wrapper and
    its validation. Identical arithmetic.
    """
    if len(t) < 2:
        return np.zeros((len(t), 2))
    xy = _smooth(xy, smooth_window)
    v = np.empty_like(xy)
    v[0] = (xy[1] - xy[0]) / (t[1] - t[0])
    v[-1] = (xy[-1] - xy[-2]) / (t[-1] - t[-2])
    if len(t) > 2:
        dt = (t[2:] - t[:-2])[:, None]
        v[1:-1] = (xy[2:] - xy[:-2]) / dt
    return v


def velocity(traj: Trajectory, smooth_window: int = 1) -> np.ndarray:
    """(N, 2) ground-plane velocity in m/s via central differences."""
    return _velocity(traj.xy, traj.t, smooth_window)


def speed(traj: Trajectory, smooth_window: int = 1) -> np.ndarray:
    """(N,) scalar speed in m/s."""
    return np.linalg.norm(velocity(traj, smooth_window), axis=1)


def heading(traj: Trajectory, smooth_window: int = 1) -> np.ndarray:
    """(N,) course-over-ground in radians (atan2 of velocity)."""
    v = velocity(traj, smooth_window)
    return np.arctan2(v[:, 1], v[:, 0])


def longitudinal_accel(traj: Trajectory, smooth_window: int = 1) -> np.ndarray:
    """(N,) rate of change of scalar speed in m/s^2.

    Negative values are braking. This is d|v|/dt (the quantity hard-braking
    thresholds are defined on), not the magnitude of the acceleration
    vector, which would also count pure cornering.
    """
    s = speed(traj, smooth_window)
    if len(traj) < 2:
        return np.zeros(len(traj))
    a = np.empty_like(s)
    a[0] = (s[1] - s[0]) / (traj.t[1] - traj.t[0])
    a[-1] = (s[-1] - s[-2]) / (traj.t[-1] - traj.t[-2])
    if len(traj) > 2:
        a[1:-1] = (s[2:] - s[:-2]) / (traj.t[2:] - traj.t[:-2])
    return a
