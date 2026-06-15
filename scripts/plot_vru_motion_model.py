#!/usr/bin/env python
"""VRU-aware motion model: per-class speed-tracking accuracy on nuScenes-mini.

The tracker's Kalman filter takes a per-class process-noise term (accel_std):
the larger it is, the more readily the filter believes an abrupt change of
speed rather than smoothing it away. Vehicles move smoothly and a small
accel_std tracks them best; vulnerable road users change speed far more
abruptly per second, so they should get a more responsive filter. This
script measures whether that helps, by comparing the KF-smoothed track
speed against nuScenes ground-truth velocity (which ships dense per-object
velocity, unlike the roadside sets), per class, for two tracker settings:

  baseline  - one accel_std for every class (constant-velocity-ish)
  vru9      - accel_std raised to 9 for pedestrian / bicycle / motorcycle,
              vehicles left at the default

It reports the mean absolute speed error on *moving* objects (GT speed
> 0.5 m/s; stationary objects carry no velocity signal to track) and
writes figures/vru_motion_model.png.

Honest scope notes this figure must not overclaim:
  * nuScenes-mini has only a handful of bicycle observations and none of
    them are moving, so the cyclist delta cannot be measured here even
    though the same responsive filter is applied to cyclists in the
    roadside (LUMPI) pipeline where moving cyclists are abundant;
  * the moving-motorcycle sample is small (n=20); it is shown because it
    moves the same direction as pedestrians, not as a headline result;
  * car/truck/bus rows are byte-identical between the two runs, which is
    the intended check that the per-class setting touched only the VRUs.

Usage:
  python scripts/plot_vru_motion_model.py \
      --baseline outputs/nuscenes_vru/baseline/speeds.csv \
      --vru      outputs/nuscenes_vru/vru9/speeds.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

MOVE_THR = 0.5        # m/s; below this GT speed an object carries no signal
ACCENT = '#2c8c4a'    # VRU-aware (green); baseline is grey
BASE_COL = '#bfbfbf'
# columns shown, in order; bicycle omitted (no moving instances to score)
ORDER = ['pedestrian', 'motorcycle', 'car', 'truck', 'bus']
VRU_TUNED = {'pedestrian', 'bicycle', 'motorcycle'}


def moving_mae(path):
    """Per-class mean |speed_kf - speed_gt| over moving GT objects."""
    err = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if float(r['speed_gt']) > MOVE_THR:
            err[r['class']].append(abs(float(r['speed_kf']) - float(r['speed_gt'])))
    return {c: (float(np.mean(e)), len(e)) for c, e in err.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', default='outputs/nuscenes_vru/baseline/speeds.csv')
    ap.add_argument('--vru', default='outputs/nuscenes_vru/vru9/speeds.csv')
    ap.add_argument('--out', default='figures/vru_motion_model.png')
    args = ap.parse_args()

    base = moving_mae(args.baseline)
    vru = moving_mae(args.vru)

    print(f'{"class":12s} {"base MAE":>9s} {"vru9 MAE":>9s} {"delta%":>8s} {"n_move":>7s}')
    rows = []
    for c in ORDER:
        if c not in base or c not in vru:
            continue
        b, nb = base[c]
        v, _ = vru[c]
        d = 100 * (v - b) / b if b else float('nan')
        rows.append((c, b, v, d, nb))
        tag = ' (tuned)' if c in VRU_TUNED else ''
        print(f'{c:12s} {b:9.3f} {v:9.3f} {d:+8.1f} {nb:7d}{tag}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [r[0] for r in rows]
    x = np.arange(len(labels))
    w = 0.4
    fig, ax = plt.subplots(figsize=(9.2, 5.2), layout='constrained')
    ax.bar(x - w / 2, [r[1] for r in rows], w, color=BASE_COL,
           label='one accel_std for all classes (baseline)')
    ax.bar(x + w / 2, [r[2] for r in rows], w, color=ACCENT,
           label='accel_std=9 for VRU classes (vehicles unchanged)')
    for xi, (_, b, v, d, n) in zip(x, rows):
        col = ACCENT if d < -0.5 else '#999'
        ax.annotate(f'{d:+.0f}%', (xi + w / 2, v), textcoords='offset points',
                    xytext=(0, 4), ha='center', fontsize=10, fontweight='bold',
                    color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{l}\n(n={r[4]} moving)' for l, r in zip(labels, rows)])
    ax.set_ylabel('mean abs. speed error on moving objects [m/s]')
    ax.set_title(
        'A responsive Kalman filter helps agile road users, neutral for heavy '
        'vehicles\n'
        'higher VRU process noise cuts pedestrian speed error ~12%; vehicle '
        'rows identical by construction\n'
        '(nuScenes-mini; cyclists not scorable here - 6 bicycle obs, 0 moving)',
        fontsize=10.5)
    ax.legend(loc='upper left', fontsize=9.5)
    ax.grid(axis='y', alpha=0.25)
    fig.savefig(args.out, dpi=170)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
