"""Post-Encroachment Time (PET) between two tracked road users.

Definition used (Allen, Shin & Cooper, 1978): the conflict point is where
the two users' paths cross in space. PET is the elapsed time between the
first user leaving that point and the second user arriving at it. Unlike
TTC it is a measured (not predicted) quantity and needs no collision
course, which makes it the standard metric for path-crossing conflicts at
intersections.

Implementation: both BEV paths are treated as polylines; every segment pair
intersection yields a conflict point, and each user's passage time at that
point is linearly interpolated within its segment. Multiple crossings (e.g.
looping trajectories) yield multiple PET events.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lidar_pilot.trajectory import Trajectory


@dataclass
class PETEvent:
    pet: float                  # seconds, >= 0
    conflict_point: np.ndarray  # (2,) metres
    first_id: int               # track that cleared the point first
    second_id: int
    t_first: float              # passage times at the conflict point
    t_second: float


def pet_events(a: Trajectory, b: Trajectory, max_pet: float = 10.0) -> list[PETEvent]:
    """All path-crossing PET events between two trajectories.

    Events with PET above `max_pet` are discarded: very large gaps are
    ordinary passages, not interactions (thresholds in the literature for
    *conflicts* are typically a few seconds at most).

    All A-segment x B-segment intersections are solved in a single (na, nb)
    numpy broadcast; only the handful of crossings are handled in Python.
    Identical results to the scalar per-pair form, with the Python segment
    loop (the conflict-mining bottleneck) removed.
    """
    events: list[PETEvent] = []
    eps = 1e-9
    na, nb = len(a) - 1, len(b) - 1
    if na < 1 or nb < 1:
        return events
    p1, d1 = a.xy[:-1], a.xy[1:] - a.xy[:-1]      # (na, 2) A segment start, dir
    q1, qd = b.xy[:-1], b.xy[1:] - b.xy[:-1]      # (nb, 2) B segment start, dir
    # s (fraction along A) and u (along B) for EVERY segment pair in one
    # (na, nb) broadcast, via the cross-product intersection formula
    denom = np.outer(d1[:, 0], qd[:, 1]) - np.outer(d1[:, 1], qd[:, 0])
    ok = np.abs(denom) >= 1e-12                   # 0 => parallel/collinear
    safe = np.where(ok, denom, 1.0)
    dx = q1[:, 0][None, :] - p1[:, 0][:, None]    # (na, nb) = q1[j] - p1[i]
    dy = q1[:, 1][None, :] - p1[:, 1][:, None]
    s = (dx * qd[:, 1][None, :] - dy * qd[:, 0][None, :]) / safe
    u = (dx * d1[:, 1][:, None] - dy * d1[:, 0][:, None]) / safe
    cross = ok & (s >= -eps) & (s <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
    iis, jjs = np.nonzero(cross)                  # C-order: i outer, j inner
    if iis.size == 0:
        return events
    sc = np.clip(s[iis, jjs], 0.0, 1.0)
    uc = np.clip(u[iis, jjs], 0.0, 1.0)
    for k in range(iis.size):
        i, j = int(iis[k]), int(jjs[k])
        si, uj = sc[k], uc[k]
        # Treat segments as half-open [start, end) so a crossing on a shared
        # polyline vertex is counted once, not once per adjacent segment; the
        # final segment stays closed.
        if si >= 1 - eps and i < na - 1:
            continue
        if uj >= 1 - eps and j < nb - 1:
            continue
        t_a = a.t[i] + si * (a.t[i + 1] - a.t[i])
        t_b = b.t[j] + uj * (b.t[j + 1] - b.t[j])
        pet = abs(t_b - t_a)
        if pet > max_pet:
            continue
        first, second = (a, b) if t_a <= t_b else (b, a)
        events.append(PETEvent(
            pet=float(pet),
            conflict_point=p1[i] + si * d1[i],
            first_id=first.track_id,
            second_id=second.track_id,
            t_first=float(min(t_a, t_b)),
            t_second=float(max(t_a, t_b)),
        ))
    return events


def min_pet(a: Trajectory, b: Trajectory, **kwargs) -> PETEvent | None:
    """The most severe (smallest) PET event of the pair, or None."""
    events = pet_events(a, b, **kwargs)
    return min(events, key=lambda e: e.pet) if events else None
