#!/usr/bin/env python
"""VRU crossing-behaviour analysis: gap acceptance, speed, conflict mix.

Deepens the "VRU risk is a crossing phenomenon" finding into *why* the
crossings are dangerous. From the ground-truth LUMPI trajectories it
measures, separately for pedestrians and cyclists (and scooters):

  * gap acceptance: the post-encroachment time gap a VRU accepts when its
    path crosses a vehicle's (the full distribution, not just sub-3 s
    conflicts), and the critical gap (15th percentile) and risky fraction
    (gaps < 2 s);
  * crossing speed: the VRU's speed at the moment of the crossing;
  * conflict mix and severity by VRU interaction type.

Vehicles = car/truck/bus; VRUs = pedestrian/bicycle/scooter. Uses the same
moving-road-user selection as the conflict miner, so the population is the
mined one. Writes figures/vru_crossing_behaviour.png and prints a summary.

Usage: python scripts/analyze_vru_crossing.py
"""

from __future__ import annotations

import pickle
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from lidar_pilot.conflicts import (bboxes_overlap, coarse_copy,
                                   same_object_pair, select_moving_road_users,
                                   temporally_interacting)
from lidar_pilot.kinematics import speed
from lidar_pilot.metrics.pet import pet_events

VEHICLES = {'car', 'truck', 'bus'}
VRUS = {'pedestrian', 'bicycle', 'scooter'}
GAP_WINDOW = 12.0     # s: gaps beyond this are plainly free passages
RISKY_GAP = 2.0       # s: below this the crossing is a near-miss in time
CRIT_PCTL = 15        # critical-gap percentile (gap-acceptance convention)
COLORS = {'pedestrian': '#2c8c4a', 'bicycle': '#c23a2f', 'scooter': '#6a3fa8'}


def vru_speed_at(tr, t):
    s = speed(tr, smooth_window=5)
    return float(np.interp(t, tr.t, s))


def main():
    trajs = pickle.load(open('outputs/lumpi/tracks_Measurement5.pkl', 'rb'))
    movers, _ = select_moving_road_users(trajs)
    vrus = [t for t in movers if t.label in VRUS]
    vehs = [t for t in movers if t.label in VEHICLES]
    print(f'{len(vrus)} moving VRUs, {len(vehs)} moving vehicles')

    # PET path-crossing on full 10 Hz roadside tracks makes the segment-pair
    # loop quadratic; 2 Hz coarse copies preserve the paths (the conflict
    # miner does the same). Crossing geometry/timing is unchanged.
    coarse = {t.track_id: coarse_copy(t) for t in movers}

    # gap acceptance: every VRU-vehicle path crossing -> (gap, vru speed)
    gaps = defaultdict(list)        # vru_label -> [pet gaps]
    cross_speed = defaultdict(list)
    for v in vrus:
        cv = coarse[v.track_id]
        for c in vehs:
            if not bboxes_overlap(v, c) or not temporally_interacting(v, c):
                continue
            if same_object_pair(v, c):
                continue
            for ev in pet_events(cv, coarse[c.track_id], max_pet=GAP_WINDOW):
                gaps[v.label].append(ev.pet)
                # the VRU's passage time at the conflict point (speed on the
                # native-rate track for fidelity)
                t_vru = ev.t_first if ev.first_id == v.track_id else ev.t_second
                cross_speed[v.label].append(vru_speed_at(v, t_vru))

    order = ['pedestrian', 'bicycle', 'scooter']
    print('\n=== Gap acceptance (VRU crossing a vehicle path) ===')
    print(f'{"VRU":11s} {"crossings":>9s} {"median":>7s} {"crit(p15)":>9s} '
          f'{"<2s risky":>9s} {"cross spd":>9s}')
    summ = {}
    for lab in order:
        g = np.array(gaps[lab])
        if len(g) == 0:
            continue
        sp = np.array(cross_speed[lab])
        crit = float(np.percentile(g, CRIT_PCTL))
        risky = float((g < RISKY_GAP).mean())
        summ[lab] = dict(n=len(g), median=float(np.median(g)), crit=crit,
                         risky=risky, speed=float(np.median(sp)))
        print(f'{lab:11s} {len(g):>9d} {np.median(g):>6.2f}s {crit:>8.2f}s '
              f'{risky*100:>8.1f}% {np.median(sp):>7.2f}m/s')

    # conflict severity (TTC) by VRU-vehicle interaction, from the mined set
    import csv
    sev = defaultdict(list)
    for r in csv.DictReader(open('outputs/lumpi/conflicts.csv')):
        if r['metric'] != 'TTC':
            continue
        a, b = r['class_a'], r['class_b']
        for lab, other in ((a, b), (b, a)):
            if lab in VRUS and other in VEHICLES:
                sev[lab].append(float(r['value']))
    print('\n=== VRU-vehicle TTC conflicts (despite cautious crossing) ===')
    for lab in order:
        if sev[lab]:
            s = np.array(sev[lab])
            print(f'{lab:11s} {len(s):>4d} conflicts | median TTC {np.median(s):.2f}s '
                  f'| <0.5s severe {int((s < 0.5).sum())}')

    # ---- figure: gap acceptance + crossing speed + conflict severity ----
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), layout='constrained')
    ax = axes[0]
    bins = np.arange(0, GAP_WINDOW + 0.5, 0.5)
    for lab in order:
        if lab not in summ:
            continue
        g = np.array(gaps[lab])
        ax.hist(g, bins=bins, density=True, histtype='step', lw=2,
                color=COLORS[lab],
                label=f'{lab} (n={summ[lab]["n"]}, crit {summ[lab]["crit"]:.1f}s)')
        ax.axvline(summ[lab]['crit'], color=COLORS[lab], ls=':', lw=1.2)
    ax.axvspan(0, RISKY_GAP, color='red', alpha=0.07)
    ax.text(RISKY_GAP / 2, ax.get_ylim()[1] * 0.92, 'risky\n(<2 s)',
            ha='center', fontsize=8, color='#b00')
    ax.set_xlabel('accepted gap = post-encroachment time at crossing [s]')
    ax.set_ylabel('density')
    ax.set_title('VRU gap acceptance when crossing a vehicle path\n'
                 '(dotted = critical 15th-percentile gap)', fontsize=11)
    ax.legend(fontsize=9)

    ax = axes[1]
    # clip rare differentiation spikes for a readable violin (medians intact)
    speeds = [np.clip(np.array(cross_speed[l]), 0, 18) for l in order if l in summ]
    labs = [l for l in order if l in summ]
    parts = ax.violinplot(speeds, showmedians=True, widths=0.8)
    for pc, lab in zip(parts['bodies'], labs):
        pc.set_facecolor(COLORS[lab])
        pc.set_alpha(0.5)
    ax.set_xticks(range(1, len(labs) + 1))
    ax.set_xticklabels([l.capitalize() for l in labs])
    ax.set_ylabel('VRU speed at the crossing [m/s]')
    ax.set_title('Crossing speed by VRU type', fontsize=11)
    ax.grid(axis='y', alpha=0.25)

    ax = axes[2]
    sbins = np.arange(0, 3.0 + 0.2, 0.2)
    for lab in order:
        if sev[lab]:
            ax.hist(np.array(sev[lab]), bins=sbins, density=True, histtype='step',
                    lw=2, color=COLORS[lab],
                    label=f'{lab}-vehicle (n={len(sev[lab])})')
    ax.set_xlabel('conflict severity = min TTC [s]')
    ax.set_ylabel('density')
    ax.set_title('VRU-vehicle conflicts still occur,\ndespite cautious crossing', fontsize=11)
    ax.legend(fontsize=8.5)

    fig.suptitle('Pedestrians and cyclists at the intersection are cautious crossers '
                 '(large accepted gaps), yet still account for the VRU-vehicle conflicts:\n'
                 'the residual risk is structural (crossing geometry, vehicle approaches), '
                 'not VRU recklessness. ("Scooter" runs at ~28 km/h = mislabeled mopeds.)',
                 fontsize=9.5)
    out = 'figures/vru_crossing_behaviour.png'
    fig.savefig(out, dpi=128)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
