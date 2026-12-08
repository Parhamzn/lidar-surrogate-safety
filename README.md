# LiDAR Surrogate-Safety Pipeline

<div align="justify">

**Label-free road-safety analysis from roadside LiDAR**: 3D detection → multi-object tracking → offline smoothing → kinematics → surrogate safety metrics (TTC, PET, hard braking), validated event-by-event against 12.6 minutes of human-annotated ground truth at a real urban intersection.

<p align="center">
  <img src="media/refscan_3d.gif" width="640" alt="Tracked road users over the LiDAR reference scan of Königsworther Platz, Hanover"/>
  <br/>
  <em>Tracked road users (boxes, class-colored trails) over the survey-grade reference scan of the study intersection, Königsworther Platz, Hanover, from the LUMPI dataset [5]. (<a href="media/refscan_3d_spin.mp4">full clip</a>, <a href="media/refscan_3d_capture.mp4">second view</a>)</em>
</p>

## Contents

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Part I: a perception stack you can trust](#part-i-a-perception-stack-you-can-trust) — results 1-2
- [Part II: the intersection's safety picture, with and without labels](#part-ii-the-intersections-safety-picture-with-and-without-labels) — results 3-4
- [Part III: how far it goes](#part-iii-how-far-it-goes) — results 5-6
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Reproducing](#reproducing)
- [Data, licenses, attribution](#data-licenses-attribution)
- [References](#references)

## Results at a glance

| | Result | Headline number |
|---|---|---|
| **1** | Speed estimation validated on nuScenes | Kalman-smoothed RMSE **0.71 m/s**, beats the detector's velocity head |
| **2** | Roadside domain shift, fixed by fine-tuning | pedestrian recall **0.00 → 0.76** |
| **3** | Ground-truth conflict study | **79 %** of VRU conflicts happen while crossing |
| **4** | Label-free pipeline vs human reference | count ratio **0.97 / 0.99 / 0.92** |
| **5** | Cross-site transfer (Hanover → Munich) | held-out pedestrian AP@0.1 **2.6 → 41.7** |
| **6** | VRU deep-dive (detect / track / behaviour) | cyclist recall **0.94 → 0.38** with range; risk is structural |

The six results run in three movements: the perception stack earns trust (**1-2**), the core experiment reproduces the intersection's safety picture without labels (**3-4**), and two stress tests probe how far it goes (**5-6**).

## How it works

```
point clouds ──► CenterPoint (pillar encoder) [1], MMDetection3D [2]
                    │   pretrained on nuScenes [4], fine-tuned on LUMPI [5]
                    ▼
              Kalman tracker (AB3DMOT-style [3], this repo)
                    │   Hungarian association, per-class gates and process noise,
                    │   velocity-head seeding, yaw-flip handling
                    ▼
              RTS smoother (offline forward-backward pass [9], this repo)
                    │   causal filters lag maneuvers; recorded data has a
                    │   future, so braking peaks survive
                    ▼
              kinematics: speed, heading, longitudinal acceleration
                    ▼
              surrogate safety metrics
                TTC  ≤ 3 s   time-to-collision, point-mass closing model [7]
                PET  ≤ 3 s   post-encroachment time at path crossings [8]
                HBE          sustained deceleration beyond −3 m/s² [6]
```

Everything downstream of the detector is implemented from scratch in `src/lidar_pilot/` (no tracking/filtering dependencies) and covered by 58 closed-form synthetic tests.

## Part I: a perception stack you can trust

Before any safety claim rests on it, the detector and tracker have to produce trustworthy kinematics on roadside data.

### 1 · Speed estimation validated on nuScenes

Pretrained CenterPoint plus this repo's tracker on nuScenes-mini: Kalman-smoothed track speeds reach **RMSE 0.71 m/s** against ground-truth box velocities (n = 4,297), beating the detector's own velocity head (0.88 m/s). The head seeds association; the filter does the kinematics.

<p align="center"><img src="figures/speed_validation.png" width="680"/></p>

### 2 · Domain shift: ego-vehicle → roadside is not free

A nuScenes-pretrained detector collapses on roadside multi-LiDAR data (pedestrian recall 0.00, every pedestrian missed). Fine-tuning on 3,000 LUMPI frames (20 epochs, ~2 h on one GPU) repairs it and eliminates ~12k phantom detections of classes absent from the scene:

| class (n in val) | F1 pretrained | F1 fine-tuned |
|---|---|---|
| car | 0.42 | **0.70** |
| pedestrian | 0.03 | **0.49** (recall 0.00 → 0.76) |
| bus | 0.07 | **0.51** |
| truck | 0.14 | **0.41** |

Rare classes stayed unlearnable from ~34 instances, and that is itself the finding: neither class-balanced resampling (CBGS) nor ~12k synthetic motorcycles from a digital-twin dataset ([UrbanTwin](https://arxiv.org/abs/2509.06781)) rescued motorcycle detection (it stayed at F1 ~0), a class-level domain-adaptation gap rather than a data-quantity one.

<p align="center"><img src="figures/detection_domain_shift.png" width="760"/></p>

## Part II: the intersection's safety picture, with and without labels

The core experiment: establish the safety picture from the human labels, then show the label-free machine pipeline reproduces it.

### 3 · Where the risk lives: the ground-truth conflict study

Mining the human-annotated LUMPI trajectories (Measurement5: 12.6 min, 5 fused LiDARs, 10 Hz) yields 1,977 moving road users and **3,005 TTC conflicts, 775 PET events and 1,160 hard-braking events** (all < 3 s). Tagging each conflict with its road facility from the OpenDRIVE map, **79 % of vulnerable-road-user conflicts happen while crossing** (junction area 42 % + unmapped crossing islands 37 %), not while riding along traffic. The intersection's VRU risk is a crossing phenomenon.

<p align="center"><img src="figures/lane_facility_map_Measurement5.png" width="800"/></p>
<p align="center"><em>OpenDRIVE lane polygons over the orthophoto; white-haloed crosses are the most severe VRU conflicts. Orthophoto: © GeoBasis-DE / LGLN (2026), CC BY 4.0.</em></p>

### 4 · Closing the loop: the label-free pipeline vs the human reference

The capstone: run detection + tracking + smoothing + mining on raw point clouds with **no labels anywhere in the chain**, mine the same conflict definitions used on the human trajectories, then compare conflict sets like-for-like inside the detector's 45 m sensing envelope. The result is near count parity on all three metrics (within 8 %):

| | TTC conflicts | PET conflicts | Hard-braking events |
|---|---|---|---|
| count ratio (pipeline / ground truth) | **0.97** | **0.99** | **0.92** |
| hotspot spatial correlation *r* | 0.57 | 0.85 | 0.77 |

**Qualitatively**, two of the most severe vulnerable-road-user conflicts in the ground truth (both in its top five) are independently rediscovered by the pipeline, each shown over the frozen reference scan with its running TTC/PET readout:

| Bicycle-bicycle, PET 0.01 s | Bicycle-pedestrian, TTC 0.04 s |
|---|---|
| <img src="media/conflict_bike_bike.gif" width="420"/> | <img src="media/conflict_bike_ped.gif" width="420"/> |
| one cyclist crosses the other's path with a 0.01 s margin ([full clip](media/conflict_bike_bike.mp4)) | near-miss on the crossing island ([full clip](media/conflict_bike_ped.mp4)) |

A vehicle-pedestrian example is in [`media/conflict_car_ped.mp4`](media/conflict_car_ped.mp4); interactive 3D recordings regenerate with `scripts/make_lumpi_rrd.py`.

**Quantitatively**, count parity (above) is the headline; the stricter one-to-one event match (Hungarian on same-vehicle + braking onset) gives hard-braking recall / precision **0.32 / 0.35** against the noisy human reference, where a naive-tracker baseline manages 0.16 / 0.41.

<p align="center"><img src="figures/closing_the_loop_Measurement5.png" width="880"/></p>

**Three fixes** carried the braking column from 0.37 to near parity, found via a ~50-configuration sweep from a one-pass detection cache:

1. **Epsilon-tolerant duration gate** — floating-point dust at 10 Hz was silently deleting ~40-50 % of exact-length braking events from *every* source, ground truth included.
2. **Offline RTS smoothing** [9] — a causal filter lags real maneuvers and smears deceleration peaks below the −3 m/s² threshold.
3. **Noise calibration** against confirmed braking windows — a textbook 0.4 m measurement-noise guess recovers 8 % of true windows; the calibrated 0.15 m recovers ~85 %.

Throughput ~5.7 fps end-to-end on one RTX 5090 (detection-bound); re-tracking from the cache runs ~250 fps on a laptop CPU.

## Part III: how far it goes

Two stress tests: does the detector travel to another city, and what does the whole stack reveal when aimed squarely at vulnerable road users.

### 5 · Cross-site generalization: trained on Hanover, tested on Munich

The LUMPI-fine-tuned detector, run unchanged on a different city's intersection ([TUMTraf Intersection](https://innovation-mobility.com/en/project-providentia/a9-dataset/) [10], A9 testbed near Munich), shows **partial zero-shot transfer** (car F1 0.33 → 0.57, pedestrian 0.01 → 0.16: it learned roadside-general structure, not site-invariance) and that **a little in-domain data closes most of the gap, VRUs included**. Brief fine-tuning lifts held-out pedestrian detection from F1 0.06 to 0.53 (AP@0.1 2.6 → 41.7), the same rescue pattern seen for vehicles. Camera-plus-LiDAR fusion is set up through the OpenLABEL calibration (`scripts/project_lidar_to_camera.py`).

<p align="center"><img src="figures/gap_closing_vru_tumtraf.png" width="800"/></p>

Caveats: TUMTraf uses two LiDARs versus LUMPI's five, so part of the gap is point density rather than geography; the in-domain split is within-recording (milder leakage than a separate-recording held-out); license CC BY-NC-ND 4.0, so only aggregate-metric figures appear here.

### 6 · Vulnerable road users: detection, tracking, behaviour

Turning the full stack on the most safety-critical users, one finding per pipeline stage:

- **Detection:** pedestrian recall holds ~0.75 out to 45 m then falls; cyclist recall degrades monotonically with range (**0.94 near the sensors → 0.38 at the far edge**), so cyclists at distance are the genuine weak spot (the lever is sensor density, not score thresholds).
- **Tracking:** per-class Kalman process noise gives VRUs a more responsive filter, cutting moving-object speed MAE ~12 % for pedestrians (0.452 → 0.395 m/s, validated on nuScenes ground-truth velocity) while car/truck/bus rows stay byte-identical.
- **Behaviour:** pedestrians and cyclists are *cautious* crossers (median accepted gaps ~9 s, almost never under 2 s) yet still drive the 316 pedestrian-vehicle and 151 cyclist-vehicle conflicts: the residual risk is **structural** (crossing geometry, vehicle approaches), not VRU recklessness.

<p align="center"><img src="figures/vru_crossing_behaviour.png" width="880"/></p>

## Limitations

- **One short recording, no exposure normalization.** The conflict study is a single 12.6-minute window of one weekday afternoon at one intersection, so it captures one set of traffic, weather and lighting conditions and a limited sample of road users. Conflict counts are not normalized by exposure (traffic volume or vehicle-hours), so they reflect both how dangerous the geometry is and how busy that particular window happened to be. And surrogate conflicts (TTC, PET, hard braking) are statistical *correlates* of crash risk established in the safety literature, not crashes themselves [6]: a near-miss signals elevated risk, but turning conflict counts into an actual crash frequency needs calibration against real crash records, which the public results here do not include.

- **Count parity is weaker than event identity.** The headline is that the label-free pipeline reproduces the same *number* of conflicts as the human reference, not necessarily the same individual events. When events are matched one-to-one (same vehicle and braking onset time), only about a third of the pipeline's hard-braking events have a matching ground-truth event (35 %), and vice versa (32 %). Part of that gap is genuine pipeline error (a maneuver estimated slightly off in time or magnitude) and part is noise in the reference itself: 9 % of moving ground-truth tracks fail a class-kinematics plausibility check (for instance a "pedestrian" moving at car speed, i.e. a mislabeled vehicle) and are excluded from mining on both sides, and some unmatched pipeline events are plausibly real braking the noisy labels missed. Read count parity as "the aggregate safety picture agrees," not "every event is the same event."

- **The TTC model is deliberately simple.** TTC uses a point-mass, constant-velocity model with a combined collision radius (each road user treated as a circle). It ignores vehicle orientation and extent, so it flags some ordinary car-following situations as conflicts that lane geometry would actually resolve, inflating the TTC count. PET needs no motion model at all: it is measured at the exact point where two paths cross, so it is precise for the crossing conflicts that dominate the vulnerable-road-user risk here. Treat the TTC counts as an upper bound and lean on PET at crossings.

- **The most severe conflicts are the most artifact-prone.** The top of any severity-sorted list (the smallest TTC/PET) is exactly where data artifacts concentrate: a single mislabeled or fragmented track, or two detections of one object, can fake an extreme near-miss. The miner is hardened against the known signatures (duplicate/shadow-track suppression, fragment stitching, kinematic class-plausibility, physical deceleration bounds), and one label artifact that had faked the single worst conflict was caught and removed. The principle still stands: any "worst conflict" should be eyeballed before it is trusted, because the tail of the distribution is the least reliable part.

- **Rare classes stay unreliable.** With only ~34 real motorcycle instances in the training split, the detector never learns motorcycles or scooters well, and two standard remedies did not fix it: class-balanced resampling cannot create signal from 34 instances, and adding ~12k synthetic motorcycles from a digital-twin dataset left real-motorcycle detection at zero (a class-level sim-to-real gap). Conflicts involving powered two-wheelers are therefore under-counted, and LUMPI's "scooter" class is itself partly mislabeled mopeds. The pipeline's VRU findings hold for pedestrians and cyclists, which are learned well, but should not be extended to motorcycles or scooters.

## Repository layout

```
src/lidar_pilot/   tracking (Kalman + Hungarian + RTS smoother), metrics
                   (TTC/PET/hard-braking), conflicts.py (hardened miner),
                   kinematics.py, io/ (LUMPI + OpenDRIVE adapters), viz.py
scripts/           pipeline runners, conflict-mining CLI, eval/sweep harness,
                   figure + video generators (usage in docstrings)
tests/             58 closed-form synthetic scenarios
figures/ media/    everything shown above
```

## Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest                      # 58 tests, no GPU needed

# ground-truth study: labels → tracks → conflicts → figures
python scripts/run_lumpi_conflicts.py && python scripts/extract_conflicts.py outputs/lumpi
python scripts/tag_conflict_lanes.py outputs/lumpi data/lumpi/lumpi_lines_arcs.xodr
python scripts/plot_conflict_analysis.py outputs/lumpi

# label-free pipeline (GPU; caches every raw detection), then the capstone figure
python scripts/run_lumpi_pipeline.py --lidar-dir data/lumpi/Measurement5/lidar \
    --out-dir outputs/lumpi_e2e --save-detections outputs/lumpi_e2e/detections.pkl
python scripts/extract_conflicts.py outputs/lumpi_e2e --hbe-smooth-window 1
python scripts/plot_e2e_validation.py
```

The experiment harness (`scripts/sweep_hbe_recovery.py`) re-tracks from the detection cache at ~250 fps on CPU. GPU detection uses MMDetection3D v1.4.0; on Blackwell (sm_120) build mmcv 2.1.0 from source with `MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="12.0"`, then mmdet 3.3.0 with `--no-build-isolation`.

## Data, licenses, attribution

- **LUMPI** [5]: roadside intersection dataset, [data.uni-hannover.de/dataset/lumpi](https://data.uni-hannover.de/dataset/lumpi), **CC BY-NC 3.0**. Videos, GIFs and map figures here are non-commercial derivatives. Verified erratum used throughout: `Label.csv` class ids are 0-based (0 = pedestrian, 1 = car, 2 = bicycle, 3 = motorcycle, 4 = bus, 5 = truck, 6 = scooter), confirmed against box dimensions.
- **nuScenes** [4]: [nuscenes.org](https://www.nuscenes.org), non-commercial terms.
- **TUMTraf Intersection** [10]: A9 testbed dataset, [innovation-mobility.com](https://innovation-mobility.com/en/project-providentia/a9-dataset/), **CC BY-NC-ND 4.0**; only aggregate-metric figures appear here.
- **Orthophoto**: Lower Saxony open geodata (`ni_dop20`), © GeoBasis-DE / LGLN (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## References

[1] T. Yin, X. Zhou, P. Krähenbühl, "Center-based 3D Object Detection and Tracking," *CVPR*, 2021. [arXiv:2006.11275](https://arxiv.org/abs/2006.11275)

[2] MMDetection3D Contributors, "OpenMMLab's Next-generation Platform for General 3D Object Detection," 2020. [github.com/open-mmlab/mmdetection3d](https://github.com/open-mmlab/mmdetection3d)

[3] X. Weng, J. Wang, D. Held, K. Kitani, "3D Multi-Object Tracking: A Baseline and New Evaluation Metrics," *IROS*, 2020. [arXiv:1907.03961](https://arxiv.org/abs/1907.03961)

[4] H. Caesar et al., "nuScenes: A Multimodal Dataset for Autonomous Driving," *CVPR*, 2020. [arXiv:1903.11027](https://arxiv.org/abs/1903.11027)

[5] S. Busch, C. Koetsier, J. Axmann, C. Brenner, "LUMPI: The Leibniz University Multi-Perspective Intersection Dataset," *IEEE IV*, 2022, pp. 1127-1134. [doi:10.1109/IV51971.2022.9827157](https://doi.org/10.1109/IV51971.2022.9827157)

[6] L. Liu et al., "Smartphone-based Hard-braking Event Detection at Scale for Road Safety Services," *Transportation Research Part C*, 2022. [arXiv:2202.01934](https://arxiv.org/abs/2202.01934)

[7] J. C. Hayward, "Near-miss Determination Through Use of a Scale of Danger," *Highway Research Record* 384, 1972.

[8] B. L. Allen, B. T. Shin, P. J. Cooper, "Analysis of Traffic Conflicts and Collisions," *Transportation Research Record* 667, 1978.

[9] H. E. Rauch, F. Tung, C. T. Striebel, "Maximum Likelihood Estimates of Linear Dynamic Systems," *AIAA Journal* 3(8), 1965.

[10] W. Zimmer et al., "TUMTraf Intersection Dataset: All You Need for Urban 3D Camera-LiDAR Roadside Perception," *IEEE ITSC*, 2023. [arXiv:2306.09266](https://arxiv.org/abs/2306.09266)

</div>
