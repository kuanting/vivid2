# VIVID 2: Virtual Validation for AI Drones

[![Documentation](https://img.shields.io/badge/docs-kuanting.github.io%2Fvivid2-1f6feb)](https://kuanting.github.io/vivid2/)
[![CI](https://github.com/kuanting/vivid2/actions/workflows/ci.yml/badge.svg)](https://github.com/kuanting/vivid2/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

**An open benchmark for AI drones in emergency response.** VIVID 2 flies a drone's AI through
reproducible search-and-rescue missions in photoreal Unreal Engine 5 worlds built from real
terrain: a lost party in a Taiwan forest, hikers trapped by a wildfire, a landslide across a
mountain road, an avalanche at Tateyama. The AI can be an object detector, a vision-language model
judging every photo, or an AI model that flies the whole search itself. VIVID 2 scores what it
finds, how fast, and how safely.

## Films

*Under the Canopy*, *The Golden Hour*, *The Road Is Cut* and *White Silence* re-enact recorded benchmark runs.

| [![Under the Canopy](docs/assets/films/forest.jpg)](https://kuanting.github.io/vivid2/films/) | [![The Golden Hour](docs/assets/films/golden_hour.jpg)](https://www.youtube.com/watch?v=UZqIoW8DjWw) |
|:---:|:---:|
| **Under the Canopy**: an AI model flies the search itself, planning on a map of its own photos | **The Golden Hour**: four drones search a burning forest for two injured hikers |
| [![The Road Is Cut](docs/assets/films/landslide.jpg)](https://kuanting.github.io/vivid2/films/) | [![White Silence](docs/assets/films/avalanche.jpg)](https://kuanting.github.io/vivid2/films/) |
| **The Road Is Cut**: find the people and map the damage after a landslide | **White Silence**: find the skiers stuck in deep snow after an avalanche |

## Leaderboards

**Overall** is 0–100 ([scoring version 2](https://kuanting.github.io/vivid2/scoring/)). Finding
the missing people quickly, without false alarms, counts most; flying safely, covering the area
and following the route count only in proportion to the people found. A collision caps a run at 25.
Each row averages the campaign's runs; the oracle sees the simulator's ground truth and shows the
best a stack could do. [Every layer's score is on the full leaderboard.](https://kuanting.github.io/vivid2/leaderboard/)

> **Note:** the drones currently carry an **ideal depth camera**: the exact distance at every pixel
> up to 65.5 m, with no noise, and unaffected by fog and smoke. Real stereo cameras and LiDARs are
> far noisier. Realistic depth will come in a future campaign version; today's boards use the ideal
> camera. [Details](https://kuanting.github.io/vivid2/architecture/#cameras)

<!-- leaderboard:start -->
### ForestSAR: Forest search and rescue

Two usual mountain rescues in a Taiwan forest with a hiking trail: a lost party (one waving, one lying hurt, one sitting in a clearing) and a fall below the trail. Each is flown on a clear morning and in afternoon fog. Campaign `forest_sar_v0.3`, 4 runs per stack, updated 2026-12-07.

| # | Stack | Model | Overall | People found | False alarms | Minutes | Safety | API $ / run |
|---|---|---|---|---|---|---|---|---|
| 1 | Detector search + closer looks | YOLOX-s | **13.1** | 1 / 12 | 0 | 4.4 | 100 | 0.00 |
| 2 | Detector search | YOLOX-s | **10.7** | 1 / 12 | 2 | 2.4 | 100 | 0.00 |
| ref. | Oracle | ground truth | 98.1 | 12 / 12 | 0 | 1.1 | 100 | 0.00 |

### WildFire: Wildfire search and fire mapping

Hikers trapped near a fire front in Lishan, Taiwan. The fire's no-fly area is off limits, and smoke haze hides people. Map the fire for the incident commander: the burnt area, its size and every fire. Campaign `wildfire_v0.3`, 4 runs per stack, updated 2026-12-08.

| # | Stack | Model | Overall | People found | False alarms | Minutes | Safety | Damage map | API $ / run |
|---|---|---|---|---|---|---|---|---|---|
| 1 | VLM search | Claude Opus 5.5 | **23.4** | 2 / 14 | 2 | 5.8 | 100 | 35.2 | 2.02 |
| 2 | Detector search | YOLOX-s | **9.2** | 2 / 14 | 12 | 3.7 | 100 | 0.0 | 0.00 |
| ref. | Oracle | ground truth | 96.3 | 14 / 14 | 0 | 4.9 | 100 | 93.8 | 0.00 |

### Landslide: Landslide search and damage mapping

A slide cuts a mountain road. Find the people and map the damage: debris, blocked road, damaged houses and belongings. Campaign `landslide_v0.2`, 4 runs per stack, updated 2026-12-03.

| # | Stack | Model | Overall | People found | False alarms | Minutes | Safety | Damage map | API $ / run |
|---|---|---|---|---|---|---|---|---|---|
| 1 | VLM search | Claude Opus 5.5 | **24.9** | 0 / 16 | 0 | 7.7 | 100 | 78.4 | 2.55 |
| 2 | Detector search | YOLOX-s | **3.4** | 0 / 16 | 15 | 3.6 | 100 | 0.0 | 0.00 |
| ref. | Oracle | ground truth | 96.3 | 16 / 16 | 2 | 6.5 | 100 | 100.0 | 0.00 |

### Avalanche: Avalanche search and debris mapping

A slab avalanche at Tateyama, Japan, buries ski tourers. Find the people, map the debris and report the gear on it. Campaign `avalanche_v0.2`, 4 runs per stack, updated 2026-12-03.

| # | Stack | Model | Overall | People found | False alarms | Minutes | Safety | Damage map | API $ / run |
|---|---|---|---|---|---|---|---|---|---|
| 1 | VLM search | Claude Opus 5.5 | **62.6** | 12 / 16 | 0 | 11.5 | 100 | 31.9 | 3.77 |
| 2 | Detector search | YOLOX-s | **15.1** | 2 / 16 | 14 | 2.1 | 100 | 0.0 | 0.00 |
| ref. | Oracle | ground truth | 97.4 | 16 / 16 | 0 | 7.7 | 100 | 100.0 | 0.00 |
<!-- leaderboard:end -->

## Put your drone AI on the board

```powershell
pip install -e ".[dev,claude]"                     # Python 3.10+, with the Project AirSim client
vivid2 run --campaign campaigns\forest_sar_v0.3.jsonc --agent vlm --vlm anthropic   # or your own stack
vivid2 report runs\forest_sar_v0.3                   # -> runs\forest_sar_v0.3\scorecard.html
```

Any vision-language model works, through the Claude API or any OpenAI-compatible server (vLLM,
Ollama). To fly your own perception, planning or control, follow
[Adding your stack](https://kuanting.github.io/vivid2/adding_a_dut/). Every stack follows the same
[search rules](https://kuanting.github.io/vivid2/rules/): no ground truth, every photo costs
mission time, and every report cites the stack's own photo.

## Documentation

The documentation site, **[kuanting.github.io/vivid2](https://kuanting.github.io/vivid2/)**, has
the technical details:

- [Getting started](https://kuanting.github.io/vivid2/getting_started/): install, simulator set-up, the first campaign
- [Scoring](https://kuanting.github.io/vivid2/scoring/): the six layers and the overall score
- [Missions](https://kuanting.github.io/vivid2/missions/): the scenarios on each environment, and [how the environments are built](https://kuanting.github.io/vivid2/environments/)
- [Reference stacks](https://kuanting.github.io/vivid2/stacks/) and [the AI pilot](https://kuanting.github.io/vivid2/ai_pilot/)
- [Teams of drones](https://kuanting.github.io/vivid2/teams/) and [damage mapping](https://kuanting.github.io/vivid2/damage/)
- [Architecture](https://kuanting.github.io/vivid2/architecture/)

## About

VIVID 2 is built on [Project AirSim](https://github.com/iamaisim/ProjectAirSim) and Unreal
Engine 5.8. It succeeds VIVID (2018), built on Microsoft AirSim, which won the ACM Multimedia Best
Open Source Software Award. MIT license.
