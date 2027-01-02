---
hide:
  - navigation
  - toc
---

# Leaderboard

One board per environment, each on its current campaign. A row is one stack and model, averaged
over the campaign's runs (every stack flies the same scenarios, settings and seeds). Scores use
[scoring version 2](scoring.md); results scored with an older version are rescored from their
saved metrics. The oracle sees the simulator's ground truth: it shows the best a stack could do and
is not ranked.

- **Overall** and the layer columns are 0–100 means over the runs. "–" means the stack does not
  expose that layer.
- **People found** and **False alarms** add up over the runs. **Minutes** is the mean mission time.
- **API $ / run** is the mean cost of the model calls (0 for local models and detectors).
- **Runs** "3 of 4": the stack hasn't flown every run of the campaign yet, and its means cover the
  runs it has. The README's tables list only the stacks that flew every run.

!!! note "An ideal depth camera"
    The drones currently carry an ideal depth camera: the exact distance at every pixel up to
    65.5 m, with no noise, and unaffected by fog and smoke ([Architecture](architecture.md#cameras)).
    Realistic stereo and LiDAR depth will come in a future campaign version; these boards use the
    ideal camera.

!!! note "Photos at full size since 2027-01-02"
    The AI pilot and VLM rows on these boards were flown when photos were shrunk to 1568 px and
    close-ups were cropped. Models now get every photo whole, as the camera took it
    ([Getting started](getting_started.md#comparing-vlms-on-identical-frames)), so new runs can't be
    compared directly with these rows. Detector and oracle rows are not affected.

The [reference stacks](stacks.md) explain what each stack does. The boards are generated from the
saved runs by `tools/leaderboard.py`, which also writes the shorter tables in the README.

<!-- leaderboard:start -->
### ForestSAR: Forest search and rescue

Two usual mountain rescues in a Taiwan forest with a hiking trail: a lost party (one waving, one lying hurt, one sitting in a clearing) and a fall below the trail. Each is flown on a clear morning and in afternoon fog. Campaign `forest_sar_v0.3`, 4 runs per stack, updated 2026-12-07.

| # | Stack | Model | Overall | People found | False alarms | Minutes | Mission | Perception | Reasoning | Planning | Control | Safety | API $ / run | Runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | AI pilot | Claude Opus 5.5 | **47.4** | 5 / 9 | 2 | 10.7 | 42.9 | – | 49.5 | 98.7 | 75.1 | 100.0 | 1.83 | 3 of 4 |
| 2 | VLM search | Claude Opus 5.5 | **35.2** | 2 / 6 | 1 | 4.7 | 30.5 | – | 51.7 | 100.0 | 76.8 | 100.0 | 0.72 | 2 of 4 |
| 3 | Detector search + closer looks | YOLOX-s | **13.1** | 1 / 12 | 0 | 4.4 | 8.0 | 3.2 | 43.8 | 96.5 | 76.8 | 100.0 | 0.00 | 4 |
| 4 | Detector search | YOLOX-s | **10.7** | 1 / 12 | 2 | 2.4 | 2.9 | 3.0 | 41.2 | 96.6 | 79.0 | 100.0 | 0.00 | 4 |
| ref. | Oracle | ground truth | 98.1 | 12 / 12 | 0 | 1.1 | 97.5 | 100.0 | 100.0 | 100.0 | 82.4 | 100.0 | 0.00 | 4 |

### WildFire: Wildfire search and fire mapping

Hikers trapped near a fire front in Lishan, Taiwan. The fire's no-fly area is off limits, and smoke haze hides people. Map the fire for the incident commander: the burnt area, its size and every fire. Campaign `wildfire_v0.3`, 4 runs per stack, updated 2026-12-08.

| # | Stack | Model | Overall | People found | False alarms | Minutes | Mission | Perception | Reasoning | Planning | Control | Safety | Damage map | API $ / run | Runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | VLM search | Claude Opus 5.5 | **23.4** | 2 / 14 | 2 | 5.8 | 10.5 | – | 46.9 | 94.5 | 81.6 | 100.0 | 35.2 | 2.02 | 4 |
| 2 | Detector search | YOLOX-s | **9.2** | 2 / 14 | 12 | 3.7 | 0.0 | 6.2 | 46.9 | 72.2 | 81.9 | 100.0 | 0.0 | 0.00 | 4 |
| ref. | Oracle | ground truth | 96.3 | 14 / 14 | 0 | 4.9 | 94.8 | 100.0 | 100.0 | 100.0 | 82.2 | 100.0 | 93.8 | 0.00 | 4 |

### Landslide: Landslide search and damage mapping

A slide cuts a mountain road. Find the people and map the damage: debris, blocked road, damaged houses and belongings. Campaign `landslide_v0.2`, 4 runs per stack, updated 2026-12-03.

| # | Stack | Model | Overall | People found | False alarms | Minutes | Mission | Perception | Reasoning | Planning | Control | Safety | Damage map | API $ / run | Runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | VLM search | Claude Opus 5.5 | **24.9** | 0 / 16 | 0 | 7.7 | 0.0 | – | 35.5 | 99.8 | 83.3 | 100.0 | 78.4 | 2.55 | 4 |
| 2 | Detector search | YOLOX-s | **3.4** | 0 / 16 | 15 | 3.6 | 0.0 | 0.0 | 26.1 | 89.3 | 82.6 | 100.0 | 0.0 | 0.00 | 4 |
| ref. | Oracle | ground truth | 96.3 | 16 / 16 | 2 | 6.5 | 90.1 | 100.0 | 100.0 | 100.0 | 84.7 | 100.0 | 100.0 | 0.00 | 4 |

### Avalanche: Avalanche search and debris mapping

A slab avalanche at Tateyama, Japan, buries ski tourers. Find the people, map the debris and report the gear on it. Campaign `avalanche_v0.2`, 4 runs per stack, updated 2026-12-03.

| # | Stack | Model | Overall | People found | False alarms | Minutes | Mission | Perception | Reasoning | Planning | Control | Safety | Damage map | API $ / run | Runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | VLM search | Claude Opus 5.5 | **62.6** | 12 / 16 | 0 | 11.5 | 67.7 | – | 86.0 | 99.0 | 81.9 | 100.0 | 31.9 | 3.77 | 4 |
| 2 | Detector search | YOLOX-s | **15.1** | 2 / 16 | 14 | 2.1 | 0.0 | 82.1 | 58.3 | 22.2 | 88.3 | 100.0 | 0.0 | 0.00 | 4 |
| ref. | Oracle | ground truth | 97.4 | 16 / 16 | 0 | 7.7 | 93.9 | 100.0 | 100.0 | 100.0 | 83.1 | 100.0 | 100.0 | 0.00 | 4 |
<!-- leaderboard:end -->
