# The simulator framework

This page explains how VIVID 2 is built, what happens in one simulated search, and how VIVID 2 Lite,
the simulator you use for Competition A, stands in for it. You need none of it to make a first
submission. It helps you understand where the numbers come from, why Lite and VIVID 2 differ, and what
a "real" drone would add.

## Why test a search drone in a simulator

Testing a search drone for real is slow, costly and risky. You cannot crash it into a tree to learn
where its limits are. You can't repeat a flight in exactly the same wind and light. And you never know
for sure where every missing person was, so you can't say what the drone missed.

A simulator fixes all three. A mission can be flown a thousand times. Two drones, or two AI models, can
fly exactly the same mission. The simulator knows where everyone is and what each photo shows (its
*ground truth*), so every find, miss and false alarm can be scored.

The price is the *reality gap*: a simulated world is simpler than the real one. Its physics, sensors
and people are models. A good simulator is honest about what it leaves out. You will meet this gap
twice: between Lite and VIVID 2, and between VIVID 2 and a real drone.

## The layers

![VIVID 2 and VIVID 2 Lite, layer by layer](../assets/course/framework.svg)

VIVID 2 is four layers, from the world up to your code.

**Unreal Engine 5.8: the world.** Unreal is a game engine. In VIVID 2 it holds the maps and renders
every photo. The terrain comes from real elevation data: a forest near Lishan in Taiwan (ForestTaiwan,
and the same site after a fire, ForestFire, and a landslide, Landslide), and a valley on Tateyama in
Japan (Avalanche, still being finished: not in this project). On top of it are forests of individual
trees, roads, houses, rocks, and people in many poses: standing, sitting, crouching, lying, waving. The
light changes with the time of day, and there can be fog, fire and smoke. Each map is an Unreal *level*.

**Project AirSim: the drone.** [Project AirSim](https://github.com/iamaisim/ProjectAirSim) is a drone
simulator that runs as a plugin inside Unreal. It simulates the drone's body and motors, flies it with
a flight controller (its own *simple_flight*, or PX4, the open-source autopilot real drones use), and
gives it sensors: cameras for colour, depth and segmentation (which object each pixel shows), on a
gimbal that can tilt, pan and zoom. It owns the simulation clock, and the clock can be paused. Python
programs talk to it over the network with its client API.

**VIVID 2: the test bench.** The `vivid2` Python package turns all this into a benchmark:

- *Scenarios* say what a mission is: the map, where the people are, the search area, the time limit,
  the light and the weather. A *campaign* is a set of scenarios flown together.
- The *runner* builds the scene in the simulator, places the people, takes the drone off, starts the
  stack under test, enforces the rules (a crash ends the mission; ground truth stays hidden) and ends the
  mission.
- The *recorder* writes everything that happens to log files.
- *Metrics and scoring* read those logs afterwards and score each layer of the stack.

**Your stack: the device under test.** In VIVID 2 the code that flies the search is called the
*stack*, or the *device under test* (DUT), because it is what is being tested. It is an `Agent`. The
runner gives it a `MissionContext`: the mission brief, the drone's controller, its camera, the clock,
and a way to report people. VIVID 2's own *reference stacks* (a lawnmower survey with a detector, or an
AI vision model that looks at each photo) are agents like the one you can write for the fly-off.

## A scenario

A scenario is a JSONC file (JSON with comments). This is part of `scenarios/forest_sar/forest_trail_01.jsonc`,
a lost party of three on ForestTaiwan:

```jsonc
{
  "id": "forest_trail_01",
  "scene": {"robot_config": "robot_vivid_quad.jsonc", "camera": "Payload", "map": "ForestTaiwan"},
  "dut_start": {"ned": [0, 0, -1], "yaw_deg": 0},
  "search_area": {"polygon_ne": [[-150, -100], [150, -100], [150, 100], [-150, 100]], "altitude_m": 60},
  "targets": [
    {"id": "Hiker1", "asset": "VIVID2_Hiker_BlueHoodie_WavingOneArm", "ned": [-120, -37, 0], "yaw_deg": 300},
    {"id": "Hiker2", "asset": "VIVID2_Hiker_GreenJacket_Crouching", "ned": [-41, -39, 0], "yaw_deg": 220},
    {"id": "Hiker3", "asset": "VIVID2_Hiker_RedJacket_Standing", "ned": [94, 63, 0], "yaw_deg": 160}
  ],
  "distractors": [{"id": "Decoy1", "asset": "VIVID2_Decoy_Backpack_Red", "ned": [-78.6, -19.9, 0]}],
  "brief": "A party of three on a day hike is overdue. ... Find all three.",
  "environment": {"time_of_day": "2026-09-28 10:30:00", "weather": {}, "wind_ned": [3, 0, 0]},
  "limits": {"timeout_s": 1200, "max_speed_mps": 7, "min_agl_m": 0.5, "geofence_margin_m": 25},
  "success": {"localization_tolerance_m": 10}
}
```

The people (*targets*) and the decoys (*distractors*: a red backpack that looks like a red jacket from
above) are placed on the terrain at these north/east positions. The stack sees the `brief`, the
`search_area` and the `limits`, never the `targets`. Positions are in NED metres; see
[Coordinates, heights and cameras](coordinates.md).

## One search, step by step

1. **Set up.** The runner reads the scenario, loads its scene in Project AirSim (the map must be open
   in Unreal), places the people and decoys on the ground, and checks that everything is where it should
   be.
2. **Take off.** The drone climbs from its launch pad.
3. **Search.** The stack runs. In a loop, it moves the drone (`fly_path`, `goto`), takes photos
   (`get_frame`), looks at them with its detector or model, and reports anyone it finds
   (`report_target`, with the position on the ground and the photo that shows them).
4. **Judge each report.** A control team (`vivid2/control.py`) receives every report as it is made. A
   report within 10 m of a missing person finds them. The stack is not told whether it was right.
5. **End.** The mission ends when everyone has been found, at the time limit, after a crash, or when the
   stack says it is done.
6. **Score, offline.** The metrics read the logs and score the run: the people found and when, the false
   alarms, the area covered, how well the drone followed its path, safety. The scores land in
   `result.json`, and campaigns roll up into scorecards and leaderboards.

## Time: mission time, not wall time

A photo of 1920 × 1440 pixels with depth and segmentation takes Unreal more than a second to render and
send. If the drone flew on meanwhile, a fast computer would get more photos per kilometre than a slow
one, and results would depend on the machine.

So VIVID 2 counts **mission time**, the simulator's clock, not wall time:

- **A photo is taken in lockstep.** The runner pauses the simulator, asks for the images, and lets the
  simulator run one short capture step. Every photo costs the same 0.25 s of mission time, on any
  machine.
- **Thinking takes mission time.** While a detector or an AI model works on a photo, the drone flies on
  or hovers, as on a real drone. A find counts when it is reported, not when its photo was taken.
- **Agents pace themselves in mission time**, with `ctx.sleep()` and `ctx.elapsed_s()`.

A search of 300 s of mission time therefore takes longer in wall time: on the instructor's computer,
about 1.7 s more per photo.

## Fair play: what the stack may know

VIVID 2 is a benchmark, so the rules about information are strict ([Search rules](../rules.md)):

- **Ground truth never reaches the stack.** The runner records what each photo shows, for scoring, and
  hands the stack the photo without it.
- **The mission brief** (`MissionSpec`) holds what a real crew would give the drone: the brief, the
  search polygon, the limits, the cameras, a coarse map of the bare ground (20 m cells, no trees), and
  any no-fly areas. Not the simulator's detailed map, and not where anyone is.
- **Every run can be repeated.** A run is fixed by its scenario, its settings and a seed.

## What a run leaves behind

Every run writes a folder under `runs/<campaign>/<agent>/<run_id>/`:

| File | What is in it |
|---|---|
| `meta.json` | The scenario, the settings, the simulator's version, the machine |
| `trajectory.jsonl` | The drone's position and attitude over time |
| `frames.jsonl` | Every photo: its time, the camera's pose, the gimbal, what it shows (ground truth) |
| `detections.jsonl`, `decisions.jsonl` | What the stack's detector found and what it decided, photo by photo |
| `reports.jsonl` | Every report of a person |
| `events.jsonl` | Takeoff, path changes, closer looks, crashes, the end |
| `collisions.jsonl` | Every contact with the world |
| `result.json` | The scores, computed afterwards from all of the above |

Because scores are computed from the logs, a better metric can rescore every old run
(`vivid2 rescore`). The layer scores are explained in [Scoring](../scoring.md). The fly-off uses the
**mission score**: for each missing person, 1 − 0.5 × t_found / T_limit if found, 0 if not, averaged
over the people, times 100, minus 10 points per false alarm.

## VIVID 2 Lite

VIVID 2 needs Unreal, a good GPU and minutes per mission. A Kaggle competition needs thousands of
missions scored on a CPU. **VIVID 2 Lite** (`src/vivid2/lite/core.py`, one file, numpy only) keeps what
matters for planning and control and replaces the rest with models:

| | VIVID 2 | VIVID 2 Lite |
|---|---|---|
| World | Unreal: every tree, rock, house and person in 3D | Two rasters per map, 1 m cells: the bare ground, and the top surface (tree tops, roofs) |
| Drone | Project AirSim's rigid body and motors | A point mass at 50 Hz: a thrust vector limited to 35° of tilt and 2 g, a 0.15 s lag, drag, gusts |
| Controller | Project AirSim's simple_flight | A cascaded P / PID controller with **your** gains |
| Photos | Rendered pixels, depth, segmentation | No pixels: a sensor model says who each photo shows and how many pixels they cover |
| Finding people | Your detector (or model) on the pixels, then a report | Competition A: the sensor model's "visible in two photos". Agents: a stand-in detector built on the sensor model |
| Crash | Any contact away from the launch pad | Coming within 0.5 m of the ground or the top surface, or a helicopter's keep-out cylinder |
| Cost | Minutes on a GPU per mission | About a second on a CPU |

**How Lite was made from VIVID 2.** Its maps were measured in VIVID 2: drones flew over each map with
a depth camera, every depth pixel was put on the map with its camera's pose, and each 1 m cell kept its
highest point. Its sensor model was fitted on VIVID 2's photos, whose ground truth says how many pixels
of each person show. Lite then predicts a person's pixels from their pose, the range and the angle, dims
them through tree crowns along the line of sight, and lowers their contrast in fog. A person is
*visible* at 80 px and contrast 6, VIVID 2's own rule; *found* when visible in two photos.

**How well they agree.** On held-out VIVID 2 runs, Lite agrees with VIVID 2 on whether a person is
visible in 86 % of photos, and on whether a person is found in 97 % of cases. When the instructor flew
Lite plans in VIVID 2 (the fly-off's dry runs on these three maps and Avalanche), the drone followed
Lite's path within 0.1 m (median), found the same people in 14 of 16 cases (the other two were under
trees), and took 1.1 to 1.25 times Lite's time: VIVID 2's drone takes off about 10 s later and slows at every waypoint.
Details: [VIVID 2 Lite](../lite.md).

**VIVID 2 Gz, in between.** Lite has no pixels, so on Lite you can't test a detector in a closed loop.
[VIVID 2 Gz](gazebo.md) flies Lite's missions in the Gazebo robot simulator: Lite's maps as 3D meshes, a
physical quadrotor, rendered photos with depth and segmentation, Lite's crash and airspace rules and VIVID 2's
score. It runs on a CPU, a 600 s mission in a few minutes. Its photos are simpler than VIVID 2's (low-poly
people, simple trees), and it is a practice tool only: nothing in the course is scored on it.

**What neither simulator has.** Real drones have GPS errors, batteries that sag in the cold, motion
blur, wind that varies across a valley, radio links that drop, and detectors that fire on rocks. Your
report should say how your plan would change for them.

## How the course uses the layers

- **Competition A** runs on Lite. Your plan is a text file; Kaggle's scorer runs Lite on the hidden
  missions. Use the planning tutorial and Lite's code to understand exactly how it is scored.
- **Competition B** uses VIVID 2's photos: rendered by Unreal, with poses from Project AirSim and boxes
  from the ground truth. You never run VIVID 2; the photos are the dataset.
- **The fly-off** runs in VIVID 2 on the instructor's computer. Your plan is flown by the `plan` agent
  (Project AirSim's controller: your gains do not apply there), your detector looks at the real photos,
  and your agent, if you wrote one, decides as it flies. It is scored by VIVID 2's mission score.

## Glossary

| Term | Meaning |
|---|---|
| NED | North, east, down: VIVID 2's world frame, in metres. Heights are negative downs |
| AGL | Above ground level: height over the ground directly below |
| DTM, DSM | Digital terrain model (bare ground) and digital surface model (tree tops, roofs). Lite's `ground_down` and `top_down` |
| Stack, DUT | The code under test: an `Agent` with its perception, decisions and control |
| Scenario, campaign, run | One mission's description; a set of scenarios; one flight of a scenario with one stack and one seed |
| Lockstep | Pausing the simulator while a photo is taken, so a photo costs a fixed 0.25 s of mission time |
| Mission time | The simulator's clock, which the time limit and the score use |
| Ground truth | What the simulator knows and the stack doesn't: where everyone is, what each photo shows |
| Geofence | Where the drone may fly: the search area plus a margin (20 m in Competition A) |
| No-fly area | A polygon the drone must stay out of, at every height in the course's missions (a helicopter's corridor) |
| Prior | A probability map of where the missing people are likely to be |
| Sensor model | Lite's prediction of who a photo shows, fitted on VIVID 2's photos |
| GSD | Ground sample distance: metres of ground per pixel |
| AP | Average precision: the area under the precision-recall curve, Competition B's metric |
