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

    Each segment of A is intersected against every segment of B. The inner
    test over B's segments is vectorised (one numpy pass per A-segment) and the
    few survivors are handled in Python, giving identical results to the scalar
    per-pair form an order of magnitude faster on long roadside polylines.
    """
    events: list[PETEvent] = []
    eps = 1e-9
    na, nb = len(a) - 1, len(b) - 1
    if na < 1 or nb < 1:
        return events
    q1 = b.xy[:-1]                       # (nb, 2) B segment starts
    qd = b.xy[1:] - q1                   # (nb, 2) B segment directions
    bt0 = b.t[:-1]
    bdt = b.t[1:] - bt0
    for i in range(na):
        p1 = a.xy[i]
        d1 = a.xy[i + 1] - p1
        at0, adt = a.t[i], a.t[i + 1] - a.t[i]
        # cross products give the intersection parameters s (along A's segment)
        # and u (along each B segment) for all of B at once
        denom = d1[0] * qd[:, 1] - d1[1] * qd[:, 0]
        ok = np.abs(denom) >= 1e-12      # 0 => parallel/collinear, no crossing
        safe = np.where(ok, denom, 1.0)
        diff = q1 - p1
        s = (diff[:, 0] * qd[:, 1] - diff[:, 1] * qd[:, 0]) / safe
        u = (diff[:, 0] * d1[1] - diff[:, 1] * d1[0]) / safe
        cross = ok & (s >= -eps) & (s <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
        if not cross.any():
            continue
        sc, uc = np.clip(s, 0.0, 1.0), np.clip(u, 0.0, 1.0)
        for j in np.nonzero(cross)[0]:
            # Treat segments as half-open [start, end) so a crossing on a shared
            # polyline vertex is counted once, not once per adjacent segment;
            # the final segment stays closed.
            if sc[j] >= 1 - eps and i < na - 1:
                continue
            if uc[j] >= 1 - eps and j < nb - 1:
                continue
            t_a = at0 + sc[j] * adt
            t_b = bt0[j] + uc[j] * bdt[j]
            pet = abs(t_b - t_a)
            if pet > max_pet:
                continue
            first, second = (a, b) if t_a <= t_b else (b, a)
            events.append(PETEvent(
                pet=float(pet),
                conflict_point=p1 + sc[j] * d1,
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
