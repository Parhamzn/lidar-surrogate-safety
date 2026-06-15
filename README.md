# LiDAR Surrogate-Safety Pipeline

**Label-free road-safety analysis from roadside LiDAR**: 3D detection → multi-object tracking → offline smoothing → kinematics → surrogate safety metrics (TTC, PET, hard braking), validated event-by-event against 12.6 minutes of human-annotated ground truth at a real urban intersection.

<p align="center">
  <img src="media/refscan_3d.gif" width="640" alt="Tracked road users and their trajectories over the LiDAR reference scan of Königsworther Platz, Hanover"/>
  <br/>
  <em>Tracked road users (boxes, class-colored trails) over the survey-grade reference scan of the study intersection, Königsworther Platz, Hanover, from the LUMPI dataset [5]. (<a href="media/refscan_3d_spin.mp4">full clip</a>, <a href="media/refscan_3d_capture.mp4">second view</a>)</em>
</p>

**Headline result**: running the full machine pipeline on raw point clouds (no labels anywhere) and mining the same conflict definitions as on the human-labeled trajectories reproduces the intersection's safety picture at count parity on all three metrics, within the detector's 45 m sensing envelope:

| | TTC conflicts | PET conflicts | Hard-braking events |
|---|---|---|---|
| count ratio (pipeline / ground truth) | **0.97** | **0.98** | **1.01** |
| hotspot spatial correlation *r* | 0.56 | 0.85 | 0.76 |

---

## The pipeline

```
point clouds ──► CenterPoint (pillar encoder) [1], MMDetection3D [2]
                    │   pretrained on nuScenes [4], fine-tuned on LUMPI [5]
                    ▼
              Kalman tracker (AB3DMOT-style [3], this repo)
                    │   Hungarian association, per-class gates and process noise,
                    │   velocity-head seeding, yaw-flip handling
                    ▼
              RTS smoother (offline forward-backward pass [9], this repo)
                    │   causal filters must lag maneuvers; recorded data
                    │   has a future, so braking peaks survive
                    ▼
              kinematics: speed, heading, longitudinal acceleration
                    ▼
              surrogate safety metrics
                TTC  ≤ 3 s   time-to-collision, point-mass closing model [7]
                PET  ≤ 3 s   post-encroachment time at path crossings [8]
                HBE          sustained deceleration beyond −3 m/s² [6]
```

Everything downstream of the detector is implemented from scratch in `src/lidar_pilot/` (no tracking/filtering dependencies) and covered by 44 closed-form synthetic tests.

## Detected conflicts: machine vs reality

The two most severe vulnerable-road-user conflicts in the ground truth are independently rediscovered by the label-free pipeline. Each clip shows tracked boxes and trails over the frozen reference scan; the conflict pair is highlighted with the running TTC/PET readout.

| Bicycle-bicycle, PET 0.01 s | Bicycle-pedestrian, TTC 0.04 s |
|---|---|
| <img src="media/conflict_bike_bike.gif" width="420"/> | <img src="media/conflict_bike_ped.gif" width="420"/> |
| one cyclist crosses the other's path with a 0.01 s margin ([full clip](media/conflict_bike_bike.mp4)) | near-miss on the crossing island ([full clip](media/conflict_bike_ped.mp4)) |

A vehicle-pedestrian example is in [`media/conflict_car_ped.mp4`](media/conflict_car_ped.mp4). Interactive 3D recordings (point clouds + boxes + trails in the [rerun](https://rerun.io) viewer) can be regenerated with `scripts/make_lumpi_rrd.py`.

## Results

### 1 · Speed estimation validated on nuScenes

Pretrained CenterPoint + this repo's tracker on nuScenes-mini (10 scenes, 2 Hz keyframes): Kalman-smoothed track speeds reach **RMSE 0.71 m/s** against ground-truth box velocities (n = 4,297), beating the detector's own velocity head (0.88 m/s), the head seeds association, the filter does the kinematics.

<p align="center"><img src="figures/speed_validation.png" width="700"/></p>

### 2 · Domain shift: ego-vehicle → roadside is not free

A nuScenes-pretrained detector collapses on roadside multi-LiDAR data (pedestrian recall 0.00, every pedestrian missed). Fine-tuning on 3,000 LUMPI frames (time-split train/val, 20 epochs, ~2 h on one GPU) repairs it:

| class (n in val) | F1 pretrained | F1 fine-tuned |
|---|---|---|
| car | 0.42 | **0.70** |
| pedestrian | 0.03 | **0.49** (recall 0.00 → 0.76) |
| bus | 0.07 | **0.51** |
| truck | 0.14 | **0.41** |

…and ~12k phantom detections of classes that don't exist in the scene (barriers, traffic cones) are eliminated. Rare classes (motorcycle n = 34, scooter) did not learn from so few instances, and two standard fixes were tested, neither of which rescued motorcycle, which is itself the finding. Class-balanced resampling (CBGS) cannot create signal from ~34 real instances (motorcycle F1 stayed at ~0). Augmenting the training set with ~12k synthetic motorcycles from a digital-twin dataset ([UrbanTwin](https://arxiv.org/abs/2509.06781)) also left real motorcycle detection at 0, because of a class-level sim-to-real gap, although it did help the larger, less domain-shifted classes (bus 0.54 to 0.59, pedestrian up slightly). The motorcycle bottleneck is therefore a domain-adaptation problem, not a data-quantity one.

<p align="center"><img src="figures/detection_domain_shift.png" width="780"/></p>

### 3 · Ground-truth conflict study: where the risk lives

Mining the human-annotated LUMPI trajectories (Measurement5: 12.6 min, 5 fused LiDARs, 10 Hz, LUMPI numbers its recording campaigns 0-6; #5 is the densest) yields 1,592 moving road users with trustworthy class labels, producing **2,774 TTC conflicts (< 3 s), 743 PET events (< 3 s) and 1,044 hard-braking events**.

Tagging every conflict with its road facility from the OpenDRIVE map:

| facility | share of VRU-involved conflicts |
|---|---|
| unmapped crossing islands | 45 % |
| junction area | 41 % |
| driving lanes | 9 % |

**→ 86 % of vulnerable-road-user conflicts happen while crossing, not while riding along traffic.** The intersection's VRU risk is a crossing phenomenon.

<p align="center"><img src="figures/lane_facility_map_Measurement5.png" width="820"/></p>
<p align="center"><em>OpenDRIVE lane polygons over the orthophoto; white-haloed crosses are the most severe VRU conflicts. Orthophoto: © GeoBasis-DE / LGLN (2026), CC BY 4.0.</em></p>

Per-metric hotspot maps and severity distributions (severity shapes match the surrogate-safety literature):

<p align="center"><img src="figures/conflict_map_Measurement5.png" width="820"/></p>
<p align="center"><img src="figures/conflict_severity_Measurement5.png" width="700"/></p>

### 4 · Closing the loop: the label-free pipeline vs the human reference

The capstone experiment: run detection + tracking + smoothing + mining on raw point clouds with **no labels anywhere in the chain**, then compare conflict sets like-for-like inside the detector's sensing envelope.

<p align="center"><img src="figures/closing_the_loop_Measurement5.png" width="900"/></p>

Per-cell agreement is computed on an 8 m grid; the count ratios and spatial correlations in the header are the headline table above. Beyond counts, events are matched **one-to-one** (Hungarian assignment on same-vehicle + braking-onset time), which is a stricter and more honest test than count parity:

- hard-braking event recall 0.34 / precision 0.34 against the noisy human reference
  (a naive tracker baseline manages 0.16 / 0.43, F1 0.23 vs 0.34)
- every miss is attributed to a cause (no track / filtered track / estimate damped / noise spike / unmatched), so improvements target mechanisms, not metrics

Three things made the braking column reach parity, found via the experiment harness (`scripts/sweep_hbe_recovery.py`, ~50 configurations evaluated from a one-pass detection cache):

1. **An epsilon-tolerant event-duration gate.** With 10 Hz timestamps, `(k+2)/10 − k/10` lands on either side of 0.2 by floating-point dust depending on the start frame, silently deleting ~40-50 % of exact-length braking events from *any* source, including the ground truth. Regression-tested fix in `metrics/events.py`.
2. **Tracking-by-detection + offline RTS smoothing.** A causal Kalman filter must lag real maneuvers, smearing deceleration peaks below the −3 m/s² threshold (miss attribution showed the braking vehicle was *always* tracked, coverage was never the problem). The pipeline therefore records raw matched detections and smooths finished tracks with a Rauch-Tung-Striebel forward-backward pass [9] (`tracking/smoother.py`).
3. **Noise calibration against reference events.** The smoother's q/r bandwidth was calibrated on ground-truth-confirmed braking windows; a textbook 0.4 m measurement-noise guess recovers 8 % of true braking windows, the calibrated 0.15 m / 15 m/s² recovers ~85 %.

Throughput: ~5.7 fps end-to-end on a single RTX 5090 (detection-bound); re-tracking experiments from the detection cache run at ~250 fps on a laptop CPU.

### 5 · Cross-site generalization: trained on Hanover, tested on Munich

A pipeline is only as scalable as its detector's ability to move between sites. To test that, the LUMPI-fine-tuned detector is run unchanged on a different city's intersection: the [TUMTraf Intersection dataset](https://innovation-mobility.com/en/project-providentia/a9-dataset/) [10] from the A9 testbed near Munich (OpenLABEL labels, `.pcd` clouds, gantry-mounted LiDARs). The adapter (`io/tumtraf.py`) and detection eval (`scripts/eval_tumtraf_detection.py`) follow the same protocol as the LUMPI eval, so the numbers are directly comparable.

**Zero-shot transfer is partial.** Run with no TUMTraf training at all, the LUMPI-fine-tuned head roughly doubles car F1 (0.33 to 0.57) and rescues pedestrians from near-zero (0.01 to 0.16), so it learned roadside-general structure rather than memorizing Hanover. But every class sits well below its in-site number (car 0.57 vs 0.85 in-site), so the model is not site-invariant.

<p align="center"><img src="figures/cross_site_tumtraf.png" width="780"/></p>

**A little in-domain data closes most of the gap, including for vulnerable road users.** Fine-tuning briefly on TUMTraf (a temporal split that keeps pedestrians in both the train and held-out sets) lifts held-out pedestrian detection from F1 0.06 to 0.53 (AP@0.1 from 2.6 to 41.7), the same rescue pattern seen for vehicles. Overall mAP@0.1 on the held-out classes goes from 5.9 (pretrained) to 15.1 (zero-shot) to 59.0 (fine-tuned), in the range of the dataset's own PointPillars baseline (46.9 single-LiDAR, 55.2 early-fusion, scored over 6 classes), though our figure is over the held-out subset's classes and so is indicative rather than a like-for-like aggregate.

<p align="center"><img src="figures/gap_closing_vru_tumtraf.png" width="820"/></p>

**Camera plus LiDAR fusion.** TUMTraf ships synchronized cameras, and the calibration embedded in the OpenLABEL (`io/tumtraf.camera_projection_matrix`) lets the detector's own 3D boxes be projected into the camera image (`scripts/project_lidar_to_camera.py`), the geometric basis of sensor fusion. The dataset license (CC BY-NC-ND) does not permit redistributing its camera frames, so the figure below shows the detector's 3D boxes in bird's-eye view; the camera-overlay version is reproducible locally from the dataset.

<p align="center"><img src="figures/fusion_tumtraf.png" width="820"/></p>

Honest caveats: TUMTraf uses two LiDARs versus LUMPI's five fused, so part of the cross-site gap is point density rather than geography; the in-domain split is a within-recording temporal split (milder leakage than a separate-recording held-out); bus and bicycle clustered into the training portion and are not measured on the held-out set. License CC BY-NC-ND 4.0, so only aggregate-metric figures are shown here, not raw data or labels.

### 6 · Vulnerable road users: detection, tracking, behaviour

The ground-truth conflict study above localized the intersection's danger to vulnerable road users while crossing. This section turns the whole stack, detection, tracking and behaviour analysis, on those users in particular. Of LUMPI Measurement5's moving road users, pedestrians dominate, followed by scooters and a far smaller cyclist population (48 moving bicycle tracks), which together account for **231 pedestrian-vehicle and 151 cyclist-vehicle TTC conflicts**. Three questions follow, one per pipeline stage.

**Detection: where does the VRU sensing envelope end?** Binning the fine-tuned detector's recall by range from the cached detections (no GPU, LUMPI labels as truth), pedestrian recall holds around 0.75 out to 45 m and then falls to 0.49, so the 45 m conflict envelope used throughout this repo is well matched to pedestrians. Cyclists are the genuine weak spot: bicycle recall degrades monotonically with range, from 0.94 near the sensors to 0.38 at the far edge. The lever for cyclists at range is detection density (more fused LiDARs or a larger voxel grid), not score-threshold tuning. Scooter recall is erratic, consistent with the known mislabeled-moped artifact.

<p align="center"><img src="figures/vru_detection_range.png" width="620"/></p>

**Tracking: a motion model that respects VRU agility.** A vehicle-tuned Kalman filter is too sluggish for low-inertia road users, who change speed far more abruptly per second. `Tracker3D.kf_params` now accepts a per-class process-noise dict (with a `default` fallback), so VRUs can run a more responsive filter than cars. Validated against nuScenes-mini ground-truth velocity (the only source here with a dense per-object speed signal), raising the acceleration noise to 9 m/s² for VRU classes cuts moving-object speed error by ~12 %, for pedestrians (MAE 0.452 to 0.395 m/s, n = 87) and for motorcycles (0.511 to 0.450 m/s, n = 20, small sample), while car, truck and bus rows stay byte-identical, the intended check that the setting touched only the VRUs. Cyclists are not scorable on nuScenes-mini (6 bicycle observations, none moving); the same filter is applied to them in the roadside pipeline, where moving cyclists are abundant.

<p align="center"><img src="figures/vru_motion_model.png" width="760"/></p>

**Behaviour: the residual risk is structural, not reckless.** Deepening the crossing finding into *why* the crossings are dangerous, the ground-truth trajectories give, per VRU type, the gap a road user accepts when its path crosses a vehicle's (the post-encroachment time at the crossing), its speed through the crossing, and the resulting conflict severity. Pedestrians and cyclists are cautious crossers: median accepted gaps around 9 s, almost never under 2 s. They nonetheless produce the 231 + 151 VRU-vehicle conflicts above. The residual risk is therefore structural, a product of crossing geometry and vehicle approaches rather than VRU recklessness, which aims the safety lever at the infrastructure, not the pedestrian. (The "scooter" class crosses much smaller gaps at ~28 km/h, again the mislabeled-moped artifact, and is flagged as such.)

<p align="center"><img src="figures/vru_crossing_behaviour.png" width="900"/></p>

## Honest limitations

- 12.6 minutes of one afternoon; no exposure normalization; surrogate conflicts are *correlates* of crash risk, not crashes [6].
- Count parity ≠ event identity: at matched counts, one-to-one event agreement for hard braking is 0.34 recall / 0.34 precision, partly genuine pipeline misses, partly label noise in the reference itself (27 % of moving ground-truth tracks fail class-kinematics plausibility and are excluded from mining on both sides).
- TTC's point-mass + combined-radius model inflates car-following conflicts; PET is exact at path crossings.
- The tops of severity-sorted lists attract artifacts; the miner is hardened (duplicate/fragment suppression, kinematic class-plausibility, physical deceleration bounds), but the principle stands.
- Rare classes (motorcycle, scooter) remain unreliable after fine-tuning.

## Repository layout

```
src/lidar_pilot/
  tracking/        Kalman filter per box, Hungarian tracker, RTS smoother
  metrics/         TTC, PET, hard-braking event extraction (formulations in docstrings)
  conflicts.py     artifact-hardened conflict miner (library)
  kinematics.py    speed / heading / longitudinal acceleration
  io/              LUMPI label adapter, minimal OpenDRIVE lane-polygon parser
  viz.py           class colors, orthophoto loader
scripts/           pipeline runners, conflict mining CLI, evaluation/sweep
                   harness, figure + video generators (usage in docstrings)
tests/             44 closed-form synthetic scenarios
figures/ media/    everything shown above
```

## Reproducing

Local metrics development (no GPU needed):

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest          # 44 tests
```

The full chain, given the datasets:

```bash
# ground-truth study (labels → tracks → conflicts → figures)
python scripts/run_lumpi_conflicts.py
python scripts/extract_conflicts.py outputs/lumpi
python scripts/tag_conflict_lanes.py outputs/lumpi data/lumpi/lumpi_lines_arcs.xodr
python scripts/plot_conflict_analysis.py outputs/lumpi

# label-free pipeline (GPU; caches every raw detection on the way)
python scripts/run_lumpi_pipeline.py \
    --lidar-dir data/lumpi/Measurement5/lidar --out-dir outputs/lumpi_e2e \
    --save-detections outputs/lumpi_e2e/detections.pkl
python scripts/extract_conflicts.py outputs/lumpi_e2e --hbe-smooth-window 1
python scripts/plot_e2e_validation.py

# evaluate / experiment from the cache (CPU-only, ~250 fps re-tracking)
python scripts/sweep_hbe_recovery.py eval --gt-conflicts outputs/lumpi/conflicts.csv \
    --pipe-conflicts outputs/lumpi_e2e/conflicts.csv \
    --pipe-tracks outputs/lumpi_e2e/tracks_Measurement5_e2e.pkl
python scripts/sweep_hbe_recovery.py sweep --detections outputs/lumpi_e2e/detections.pkl \
    --gt-conflicts outputs/lumpi/conflicts.csv --out-dir outputs/hbe_sweep --jobs 6

# VRU focused study (section 6): three figures, no new training
python scripts/analyze_vru_crossing.py      # behaviour: gap acceptance, crossing speed, severity
python scripts/analyze_vru_detection.py \
    --cache outputs/lumpi_e2e/detections.pkl --label-csv data/lumpi/Label/Measurement5/Label.csv
python scripts/plot_vru_motion_model.py     # tracking: per-class speed error (baseline + --vru-accel-std 9 nuScenes runs)
```

GPU stack: detection runs on CUDA via MMDetection3D v1.4.0. On Blackwell GPUs (RTX 50-series, sm_120) prebuilt wheels do not exist; the working recipe is torch 2.7.1 (cu128 index), mmcv 2.1.0 built from source with `MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="12.0"`, then mmdet 3.3.0 and mmdetection3d v1.4.0 with `--no-build-isolation`. Pretrained CenterPoint-pillar weights come from the MMDetection3D model zoo (URLs in `configs/centerpoint/metafile.yml`).

## Data, licenses, attribution

- **LUMPI** [5]: multi-perspective roadside intersection dataset (point clouds, labels, maps), [data.uni-hannover.de/dataset/lumpi](https://data.uni-hannover.de/dataset/lumpi), **CC BY-NC 3.0**. The videos, GIFs and map-based figures in this repository are non-commercial derivatives of LUMPI data, attributed here. One verified erratum used throughout this repo: `Label.csv` class ids are 0-based (0 = pedestrian, 1 = car, 2 = bicycle, 3 = motorcycle, 4 = bus, 5 = truck, 6 = scooter), confirmed empirically against box dimensions.
- **nuScenes** [4]: [nuscenes.org](https://www.nuscenes.org), non-commercial terms of use.
- **TUMTraf Intersection** [10]: A9 testbed roadside dataset (OpenLABEL, point clouds, images), [innovation-mobility.com](https://innovation-mobility.com/en/project-providentia/a9-dataset/), **CC BY-NC-ND 4.0**. Only aggregate-metric figures appear here; raw data and labels are not redistributed.
- **Orthophoto**: Lower Saxony open geodata WMS (`ni_dop20`), © GeoBasis-DE / LGLN (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## References

[1] T. Yin, X. Zhou, P. Krähenbühl, "Center-based 3D Object Detection and Tracking," *CVPR*, 2021. [arXiv:2006.11275](https://arxiv.org/abs/2006.11275)

[2] MMDetection3D Contributors, "OpenMMLab's Next-generation Platform for General 3D Object Detection," 2020. [github.com/open-mmlab/mmdetection3d](https://github.com/open-mmlab/mmdetection3d)

[3] X. Weng, J. Wang, D. Held, K. Kitani, "3D Multi-Object Tracking: A Baseline and New Evaluation Metrics," *IROS*, 2020. [arXiv:1907.03961](https://arxiv.org/abs/1907.03961)

[4] H. Caesar et al., "nuScenes: A Multimodal Dataset for Autonomous Driving," *CVPR*, 2020. [arXiv:1903.11027](https://arxiv.org/abs/1903.11027)

[5] S. Busch, C. Koetsier, J. Axmann, C. Brenner, "LUMPI: The Leibniz University Multi-Perspective Intersection Dataset," *IEEE Intelligent Vehicles Symposium (IV)*, 2022, pp. 1127-1134. [doi:10.1109/IV51971.2022.9827157](https://doi.org/10.1109/IV51971.2022.9827157)

[6] L. Liu et al., "Smartphone-based Hard-braking Event Detection at Scale for Road Safety Services," *Transportation Research Part C*, 2022 (the −3 m/s² hard-braking definition). [arXiv:2202.01934](https://arxiv.org/abs/2202.01934)

[7] J. C. Hayward, "Near-miss Determination Through Use of a Scale of Danger," *Highway Research Record* 384, 1972 (time-to-collision).

[8] B. L. Allen, B. T. Shin, P. J. Cooper, "Analysis of Traffic Conflicts and Collisions," *Transportation Research Record* 667, 1978 (post-encroachment time).

[9] H. E. Rauch, F. Tung, C. T. Striebel, "Maximum Likelihood Estimates of Linear Dynamic Systems," *AIAA Journal* 3(8), 1965 (RTS smoother).

[10] W. Zimmer et al., "TUMTraf Intersection Dataset: All You Need for Urban 3D Camera-LiDAR Roadside Perception," *IEEE Intelligent Transportation Systems Conference (ITSC)*, 2023. [arXiv:2306.09266](https://arxiv.org/abs/2306.09266)
