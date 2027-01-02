# VIVID 2: Virtual Validation for AI Drones

VIVID 2 is an open benchmark and validation framework for drone AI, built on
[Project AirSim](https://github.com/iamaisim/ProjectAirSim) and Unreal Engine 5.8. It flies a
drone AI stack, the device under test (DUT), through standardised, reproducible
emergency-response missions, and scores each layer of the stack separately.

![The Golden Hour](assets/films/golden_hour.jpg)

## What is scored

| Layer | What is scored |
|---|---|
| **Mission** | People found, time to find, localisation error, false alarms |
| **Perception** | AP@0.5, precision and recall against the simulator's ground-truth boxes, first-detection range |
| **Reasoning** (VLM / VLA) | Decision accuracy, hallucination rate, grounding accuracy, latency, tokens and cost |
| **Planning** | Search-area coverage (a search that found everyone is complete), coverage per km flown, revisits |
| **Control** | Path-tracking error, altitude hold, speed |
| **Safety** | Collisions, terrain clearance, geofence and no-fly breaches, energy budget, return home (without a link to the control team) |
| **Damage** (disaster and wildfire missions) | The damage map: debris, blocked roads, building damage grades, clues; for a wildfire, the burnt area, its size and each fire |

The overall score weighs them as described in [Scoring](scoring.md); the current results are on
the [Leaderboard](leaderboard.md).

## Environments

| Environment | Map | Mission | Campaign |
|---|---|---|---|
| **ForestSAR**: forest search and rescue near Lishan, Taiwan, from real elevation data | `ForestTaiwan`: a mountain forest with a hiking trail | A lost party, and a fall below the trail | `forest_sar_v0.2`, `_v0.3` |
| | `ForestSAR`, `ForestSAR_Open`, `ForestSAR_Dense`: the first birch forest, in medium, open and dense variants | Missing hikers under canopy; flying low in the woods; teams | `forest_sar_v0.1`, `forest_team_v0.1` |
| | `ForestYard`: the birch forest only round the start, light enough for laptops with integrated graphics | The student build's home map: free flight | |
| **WildFire**: search and rescue in a forest fire | `ForestFire`: the same site after a forest fire, with a burning front | Hikers trapped near the fire, its no-fly area off limits; from v0.3, map the fire too | `wildfire_v0.2`, `_v0.3` |
| **Landslide**: a slide across a mountain road at the same site | `Landslide`, with a before-the-slide twin `LandslideBefore` | Find the people and map the damage | `landslide_v0.2` |
| **Avalanche**: a slab avalanche in the Raichosawa valley, Tateyama, Japan | `Avalanche` | Find buried ski tourers, map the debris, report gear | `avalanche_v0.2` |
| | `AvalancheWinter`: the same slope in midwinter, under deep powder | Find people stuck in the snow: head down in tree wells, in holes, half buried | `avalanche_v0.4` (not flown by the AI models yet) |
| **TestYard** and **Blocks** | `TestYard`, `Blocks` | Smoke tests and proxy targets | `smoke`, `blocks_v0.1` |

Each environment can have several maps (Unreal levels), and more will join; a map keeps its level
name once runs use it. The scenarios are described in [Missions](missions.md), and how the maps are
built in [Building environments](environments.md).

## Where to start

- **Run a benchmark:** [Getting started](getting_started.md).
- **Compare AI models:** the [reference stacks](stacks.md) take any vision-language model through
  the Claude API or an OpenAI-compatible server. The [AI pilot](ai_pilot.md) lets the model fly the
  whole search.
- **Test your own stack:** [Adding your stack](adding_a_dut.md) and the [search rules](rules.md).
- **Understand the design:** [Architecture](architecture.md).

## Roadmap

0. **SIL framework and Forest S&R.** Current phase.
1. ForestSAR map (DEM terrain, Fab forest, PCG hiker placement); a 20-scenario benchmark; local VLMs
   against Claude. It includes dense-fog searches that can only be solved by flying low among solid
   trees (see [Missions](missions.md#challenge-fly-low-in-the-woods)): a challenge for autonomous
   low-altitude flight, not just perception.
2. WildFire: a fire-spread model on the `ForestFire` map (static fires and the fire map done); the
   landslide map with before/after change ground truth.
3. A vendor container interface (ROS 2 / gRPC), parallel headless runners, a hidden holdout set,
   and the leaderboard.
4. Realistic depth sensors. Today's drones carry an ideal depth camera (exact distances to
   65.5 m, unaffected by fog and smoke; see [Architecture](architecture.md#cameras)); stereo and
   LiDAR profiles will come as new campaign versions.
5. Processor-in-the-loop: PX4 HITL and a companion computer running the vendor AI.
6. Rig-in-the-loop: an instrumented 3-DOF gimbal rig, rig-coupled physics, then a screen-based
   sensor-stimulation (VR) rig.

VIVID 2 succeeds VIVID (2018), built on Microsoft AirSim, which won the ACM Multimedia Best Open
Source Software Award.
