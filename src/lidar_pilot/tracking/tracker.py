"""3D multi-object tracker: Kalman prediction + Hungarian association.

Follows the AB3DMOT recipe (Weng et al., 2020) with the nuScenes-style
center-distance cost instead of 3D IoU: predicted track centers are matched
to detection centers in the ground plane with the Hungarian algorithm,
gated by a maximum distance. Tracks are confirmed after `min_hits` matches
and dropped after `max_age` consecutive misses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from lidar_pilot.tracking.kalman import KalmanBox3D
from lidar_pilot.trajectory import Trajectory


@dataclass
class Track:
    track_id: int
    label: str
    kf: KalmanBox3D
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    # History rows: [t, x, y, z, yaw, l, w, h, vx, vy, vz]
    history: list = field(default_factory=list)
    # Velocity of the most recently matched detection (velocity head),
    # kept alongside the KF estimate so the two can be compared.
    last_det_velocity: np.ndarray | None = None

    def record(self, t: float, box: np.ndarray | None = None) -> None:
        """Append one history row; box defaults to the KF posterior."""
        if box is None:
            box = self.kf.box
        self.history.append([t, *box, *self.kf.velocity])

    def to_trajectory(self) -> Trajectory:
        h = np.asarray(self.history)
        return Trajectory(
            track_id=self.track_id,
            t=h[:, 0],
            xy=h[:, 1:3],
            label=self.label,
            yaw=h[:, 4],
            size_lw=np.median(h[:, 5:7], axis=0),
            extras={"z": h[:, 3], "velocity": h[:, 8:11]},
        )


class Tracker3D:
    def __init__(self,
                 max_match_distance: float | dict[str, float] = 2.5,
                 max_age: int = 3,
                 min_hits: int = 2,
                 min_score: float = 0.3,
                 gate_growth: float = 0.0,
                 kf_params: dict | None = None,
                 record_source: str = 'posterior'):
        """max_match_distance: BEV gating radius in metres, either one
        scalar or a per-class dict (key 'default' for unlisted classes).
        Class-dependent gates matter at low frame rates: a gate wide enough
        for a car moving between frames lets pedestrian/bicycle tracks jump
        between distinct nearby objects (e.g. along a bike rack).
        max_age: consecutive missed frames before a track is terminated.
        min_hits: matches needed before a track counts as confirmed.
        min_score: detections below this confidence are ignored.
        gate_growth: fractional gate widening per consecutive miss. A track
        coasting through occlusion accumulates prediction error (the object
        may be braking or turning while unobserved), so the re-acquisition
        gate must grow with the miss count or a long max_age cannot
        actually re-acquire anything; 0 keeps gates fixed.
        kf_params: extra keyword arguments for each track's KalmanBox3D
        (e.g. accel_std), letting callers trade smoothness against
        responsiveness to real maneuvers. Either one dict applied to every
        class, or a per-class dict-of-dicts (key 'default' for unlisted
        classes), so vulnerable road users can get a more responsive filter
        (higher accel_std) than vehicles: a pedestrian changes speed and
        direction far more abruptly per second than a car.
        record_source: which box goes into the track history. 'posterior'
        stores the KF estimate (smooth, but a constant-velocity filter
        lags real maneuvers and smears e.g. braking peaks); 'detection'
        stores the matched detection box, keeping the filter for
        prediction and association only.
        """
        if record_source not in ('posterior', 'detection'):
            raise ValueError(f'unknown record_source: {record_source!r}')
        self.max_match_distance = max_match_distance
        self.max_age = max_age
        self.min_hits = min_hits
        self.min_score = min_score
        self.gate_growth = gate_growth
        self.kf_params = kf_params or {}
        self.record_source = record_source
        self._next_id = 1
        self._active: list[Track] = []
        self._finished: list[Track] = []
        self._last_t: float | None = None

    def step(self,
             boxes: np.ndarray,
             scores: np.ndarray,
             labels: list[str],
             t: float,
             velocities: np.ndarray | None = None) -> list[Track]:
        """Advance one frame.

        boxes: (N, 7) [x, y, z, yaw, l, w, h]; scores: (N,); labels: N class
        names; t: frame timestamp in seconds; velocities: optional (N, 2)
        per-detection velocity (e.g. CenterPoint's velocity head), used to
        seed new tracks. Returns currently confirmed tracks (after this
        frame's update).
        """
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 7)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        keep = scores >= self.min_score
        boxes, labels = boxes[keep], [l for l, k in zip(labels, keep) if k]
        if velocities is not None:
            velocities = np.asarray(velocities, dtype=float).reshape(-1, 2)[keep]

        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        for tr in self._active:
            tr.kf.predict(dt)

        matches, unmatched_dets, unmatched_tracks = self._associate(boxes, labels)

        for ti, di in matches:
            tr = self._active[ti]
            tr.kf.update(boxes[di])
            tr.hits += 1
            tr.misses = 0
            if tr.hits >= self.min_hits:
                tr.confirmed = True
            if velocities is not None:
                tr.last_det_velocity = velocities[di].copy()
            tr.record(t, boxes[di] if self.record_source == 'detection' else None)

        for ti in unmatched_tracks:
            self._active[ti].misses += 1

        for di in unmatched_dets:
            init_v = velocities[di] if velocities is not None else None
            tr = Track(self._next_id, labels[di],
                       KalmanBox3D(boxes[di], init_velocity=init_v,
                                   **self._kf_params(labels[di])))
            if velocities is not None:
                tr.last_det_velocity = velocities[di].copy()
            self._next_id += 1
            if self.min_hits <= 1:
                tr.confirmed = True
            tr.record(t)
            self._active.append(tr)

        still_active = []
        for tr in self._active:
            if tr.misses > self.max_age:
                if tr.confirmed:
                    self._finished.append(tr)
            else:
                still_active.append(tr)
        self._active = still_active

        return [tr for tr in self._active if tr.confirmed and tr.misses == 0]

    def _associate(self, boxes: np.ndarray, labels: list[str]):
        n_t, n_d = len(self._active), len(boxes)
        if n_t == 0 or n_d == 0:
            return [], list(range(n_d)), list(range(n_t))

        # vectorised cost matrix: pairwise BEV distance, then mask by class and
        # per-track gate (identical to the scalar double-loop, allocation-free)
        pred = np.array([tr.kf.box[:2] for tr in self._active])          # (n_t, 2)
        dist = np.linalg.norm(pred[:, None, :] - boxes[None, :, :2], axis=2)
        t_lab = np.array([tr.label for tr in self._active])
        gates = np.array([self._gate(tr.label) * (1.0 + self.gate_growth * tr.misses)
                          for tr in self._active])
        eligible = (t_lab[:, None] == np.asarray(labels)) & (dist <= gates[:, None])
        cost = np.where(eligible, dist, 1e6)        # 1e6 = non-match for the solver

        rows, cols = linear_sum_assignment(cost)
        # (matches with cost 1e6 are non-matches produced by the solver)
        matches = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < 1e6]
        matched_t = {i for i, _ in matches}
        matched_d = {j for _, j in matches}
        return (matches,
                [j for j in range(n_d) if j not in matched_d],
                [i for i in range(n_t) if i not in matched_t])

    def _gate(self, label: str) -> float:
        if isinstance(self.max_match_distance, dict):
            return self.max_match_distance.get(
                label, self.max_match_distance.get('default', 2.5))
        return self.max_match_distance

    def _kf_params(self, label: str) -> dict:
        """KalmanBox3D kwargs for a class: flat dict applies to all; a
        dict whose values are themselves dicts is treated as per-class."""
        p = self.kf_params
        if p and all(isinstance(v, dict) for v in p.values()):
            return p.get(label, p.get('default', {}))
        return p

    @property
    def trajectories(self) -> list[Trajectory]:
        """All confirmed tracks (finished and still active) as trajectories."""
        out = [tr.to_trajectory() for tr in self._finished]
        out += [tr.to_trajectory() for tr in self._active if tr.confirmed]
        return out
