#!/usr/bin/env python
"""Convert UrbanTwin (synthetic LUMPI digital twin) into mmdet3d format.

UrbanTwin ships per-frame point clouds as .npy (N, 3 XYZ) and labels as
.txt with one box per line: `x y z l w h yaw ClassName trackid` (z is the
box centre, in a LUMPI-like frame). This writes the SAME info-pickle +
.bin format the LumpiDataset plugin consumes, so synthetic frames can be
concatenated with the real LUMPI training set unchanged.

Purpose: the real LUMPI fine-tune never learned motorcycles (~34 real
instances); CBGS resampling of those 34 did not help. UrbanTwin provides
260k diverse synthetic motorcycles, so augmenting the real training set
with a synthetic subset is the principled test of whether *more diverse*
rare-class data succeeds where resampling failed. Evaluation stays on the
REAL LUMPI val, making this a genuine sim-to-real test.

Usage (GPU box):
  python prepare_urbantwin_training.py \
      --src data/urbantwin/lumpi/UCF-DT-LUMPI-Seq-1 \
      --out-dir data/urbantwin/lumpi_kit --stride 4
"""

from __future__ import annotations

import argparse
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

CLASSES = ['car', 'truck', 'bus', 'pedestrian', 'bicycle', 'motorcycle', 'scooter']
# UrbanTwin class names -> canonical 7-class head. Van is car-like; Unknown
# is dropped. (This Seq-1 has no Person/pedestrian and no scooter.)
UT_MAP = {'Car': 'car', 'Van': 'car', 'Truck': 'truck', 'Bus': 'bus',
          'Bicycle': 'bicycle', 'Motorcycle': 'motorcycle',
          'Person': 'pedestrian', 'Pedestrian': 'pedestrian'}
NUS_GROUND_Z = -1.84
MAX_RANGE = 51.2


def read_labels(txt_path):
    """Yield (name, x, y, z_centre, l, w, h, yaw) for mappable boxes."""
    for line in Path(txt_path).read_text().splitlines():
        p = line.split()
        if len(p) < 8:
            continue
        name = UT_MAP.get(p[7])
        if name is None:
            continue
        x, y, z, l, w, h, yaw = map(float, p[:7])
        yield name, x, y, z, l, w, h, yaw


def estimate_z_shift(label_paths, sample=120):
    bottoms = []
    for tp in label_paths[:sample]:
        for name, x, y, z, l, w, h, yaw in read_labels(tp):
            if name in ('car', 'truck', 'bus'):
                bottoms.append(z - h / 2)
    return float(NUS_GROUND_Z - np.median(bottoms)) if bottoms else 0.32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='UCF-DT-LUMPI-Seq-1 dir')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--stride', type=int, default=4, help='subsample frames')
    ap.add_argument('--max-frames', type=int, default=3000)
    args = ap.parse_args()

    src = Path(args.src)
    pcds = sorted((src / 'pcd').glob('*.npy'))[::args.stride][:args.max_frames]
    out = Path(args.out_dir)
    bins_dir = out / 'bins'
    bins_dir.mkdir(parents=True, exist_ok=True)

    label_for = lambda p: src / 'lbl' / (p.stem + '.txt')
    z_shift = estimate_z_shift([label_for(p) for p in pcds])
    print(f'{len(pcds)} synthetic frames | z-shift {z_shift:+.2f} m')

    data_list, cc = [], Counter()
    for k, pcd in enumerate(pcds):
        lbl = label_for(pcd)
        if not lbl.exists():
            continue
        xyz = np.load(pcd).astype(np.float32)            # (N, 3)
        keep = np.linalg.norm(xyz[:, :2], axis=1) <= MAX_RANGE + 10
        xyz = xyz[keep]
        pts = np.column_stack([xyz[:, 0], xyz[:, 1], xyz[:, 2] + z_shift,
                               np.zeros(len(xyz), np.float32),
                               np.zeros(len(xyz), np.float32)])
        bin_path = bins_dir / f'{k:06d}.bin'
        pts.astype(np.float32).tofile(bin_path)

        instances = []
        for name, x, y, z, l, w, h, yaw in read_labels(lbl):
            if np.hypot(x, y) > MAX_RANGE:
                continue
            cc[name] += 1
            instances.append(dict(
                bbox_3d=[float(x), float(y), float(z - h / 2 + z_shift),
                         float(l), float(w), float(h), float(yaw), 0.0, 0.0],
                bbox_label_3d=CLASSES.index(name)))
        data_list.append(dict(
            sample_idx=k,
            lidar_points=dict(lidar_path=f'{k:06d}.bin', num_pts_feats=5),
            instances=instances))
        if k % 500 == 0:
            print(f'  {k}/{len(pcds)}', flush=True)

    with open(out / 'urbantwin_infos_train.pkl', 'wb') as f:
        pickle.dump(dict(metainfo=dict(classes=CLASSES, z_shift=z_shift),
                         data_list=data_list), f)
    print(f'wrote {len(data_list)} frames | instances: ' +
          ' '.join(f'{k}={cc[k]}' for k in CLASSES if cc[k]))


if __name__ == '__main__':
    main()
