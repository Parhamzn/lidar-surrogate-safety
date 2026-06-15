#!/usr/bin/env python
"""VRU detection diagnosis: pedestrian / cyclist recall vs range.

The whole VRU conflict chain rests on detecting the VRUs in the first
place, and the classic roadside failure mode is range: a pedestrian or
cyclist far from the sensor returns only a handful of points. This bins
the fine-tuned detector's recall (from the cached detections, no GPU)
against ground truth by distance from the sensor, separately for
pedestrian / bicycle / scooter, to locate the VRU sensing envelope.

Reads the detection cache written by run_lumpi_pipeline.py --save-detections
and the LUMPI Label.csv. Writes figures/vru_detection_range.png + a table.

Usage (qolam, GT + cache live there):
  python scripts/analyze_vru_detection.py \
      --cache outputs/lumpi_e2e_v2/detections_Measurement5.pkl \
      --label-csv data/lumpi/Label/Measurement5/Label.csv
"""

from __future__ import annotations

import argparse
import pickle
from collections import defaultdict

import numpy as np

LUMPI_TRAIN_CLASSES = ['car', 'truck', 'bus', 'pedestrian', 'bicycle',
                       'motorcycle', 'scooter']
LUMPI_ID = {0: 'pedestrian', 1: 'car', 2: 'bicycle', 3: 'motorcycle',
            4: 'bus', 5: 'truck', 6: 'scooter'}
VRUS = ['pedestrian', 'bicycle', 'scooter']
MATCH = 2.0          # m, per-class centre-distance match (eval protocol)
FPS = 10
RANGE_EDGES = np.array([0, 15, 25, 35, 45, 60])


def load_gt(csv_path, max_range):
    cols = np.loadtxt(csv_path, delimiter=',', skiprows=1, usecols=range(16), ndmin=2)
    gt = defaultdict(list)        # frame -> [(class, x, y, range)]
    for r in cols:
        name = LUMPI_ID.get(int(r[7]))
        x, y = r[9], r[10]
        rng = float(np.hypot(x, y))
        if name and rng <= max_range:
            gt[int(round(r[0] * FPS))].append((name, x, y, rng))
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--label-csv', required=True)
    ap.add_argument('--score-thr', type=float, default=0.35)
    ap.add_argument('--max-range', type=float, default=60.0)
    ap.add_argument('--out', default='figures/vru_detection_range.png')
    args = ap.parse_args()

    cache = pickle.load(open(args.cache, 'rb'))
    assert cache['meta']['classes'] == LUMPI_TRAIN_CLASSES
    gt = load_gt(args.label_csv, args.max_range)

    # per (vru class, range bin): GT count and matched (recalled) count
    tp = defaultdict(int)
    n_gt = defaultdict(int)
    for fr in cache['frames']:
        fidx = fr['fidx']
        b9, sc, lb = fr['boxes9'], fr['scores'], fr['labels']
        keep = sc >= args.score_thr
        det = defaultdict(list)   # class -> [(x,y)]
        for b, c in zip(b9[keep], lb[keep]):
            det[LUMPI_TRAIN_CLASSES[c]].append((b[0], b[1]))
        used = defaultdict(list)
        for name, x, y, rng in gt.get(fidx, []):
            if name not in VRUS:
                continue
            rb = int(np.searchsorted(RANGE_EDGES, rng, 'right') - 1)
            rb = min(rb, len(RANGE_EDGES) - 2)
            n_gt[(name, rb)] += 1
            cand = det.get(name, [])
            best, bd = -1, MATCH
            for j, (dx, dy) in enumerate(cand):
                if j in used[name]:
                    continue
                d = np.hypot(x - dx, y - dy)
                if d <= bd:
                    best, bd = j, d
            if best >= 0:
                used[name].append(best)
                tp[(name, rb)] += 1

    print(f'{"VRU":11s} ' + ' '.join(f'{int(RANGE_EDGES[i])}-{int(RANGE_EDGES[i+1])}m'.rjust(9)
                                     for i in range(len(RANGE_EDGES) - 1)))
    recalls = {}
    for v in VRUS:
        row, rec = [], []
        for rb in range(len(RANGE_EDGES) - 1):
            g = n_gt[(v, rb)]
            r = tp[(v, rb)] / g if g else np.nan
            rec.append(r)
            row.append(f'{r:.2f}({g})' if g else '   -   ')
        recalls[v] = rec
        print(f'{v:11s} ' + ' '.join(s.rjust(9) for s in row))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    centers = (RANGE_EDGES[:-1] + RANGE_EDGES[1:]) / 2
    col = {'pedestrian': '#2c8c4a', 'bicycle': '#c23a2f', 'scooter': '#6a3fa8'}
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    for v in VRUS:
        r = np.array(recalls[v], float)
        ax.plot(centers, r, 'o-', color=col[v], lw=2,
                label=f'{v} (n={sum(n_gt[(v, rb)] for rb in range(len(centers)))})')
    ax.set_xlabel('distance from sensor [m]')
    ax.set_ylabel('detection recall')
    ax.set_ylim(0, 1)
    ax.set_title('VRU detection recall falls with range\n'
                 '(fine-tuned CenterPoint, score >= %.2f, LUMPI M5)' % args.score_thr,
                 fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(args.out, dpi=170)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
