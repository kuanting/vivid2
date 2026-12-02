# VIVID 2: Virtual Validation for AI Drones

VIVID 2 is an open benchmark and validation framework for drone AI, built on
[Project AirSim](https://github.com/iamaisim/ProjectAirSim) (Unreal Engine 5.8).
It flies a drone AI stack, the device under test (DUT), through standardised,
reproducible emergency-response missions. It then scores each layer of the
stack separately:

<a href="https://www.youtube.com/watch?v=OH5hdPNvfJY"><img src="http://img.youtube.com/vi/OH5hdPNvfJY/0.jpg"/></a>

| Layer | What is scored |
|---|---|
| **Perception** | AP@0.5, precision/recall against simulator ground-truth boxes, first-detection range |
| **Reasoning (VLM/VLA)** | Decision accuracy, hallucination rate, grounding accuracy, latency, tokens and cost |
| **Planning** | Search-area coverage (a search that found everyone is complete), coverage per km flown, revisits |
| **Control** | Path-tracking RMSE, altitude hold, speed |
| **Safety** | Collisions, terrain clearance, geofence/no-fly breaches, energy budget, return home (only without a link to the control team) |
| **Mission** | Targets found, time-to-find, localisation error, false alarms |

VIVID 2 succeeds VIVID (2018, built on
Microsoft AirSim, ACM MM Best Open Source Software Award).

## Missions

| Mission | Status |
|---|---|
| Forest S&R: find missing hikers under canopy | **Phase 0**: runs on Blocks (proxy targets); ForestSAR map in progress |
| Wildfire S&R: find trapped people near a fire front, keep out of the fire's no-fly area | **Started**: ForestFire map with static fires (`scenarios/wildfire`); fire spread is Phase 2 |
| Disaster S&R (landslide, avalanche, earthquake, tsunami): find visible people and map the damage (debris, blocked roads, building grades, clues) | **Started**: damage task framework ([docs/damage.md](docs/damage.md)); Landslide map with before/after twins and two scenarios (`scenarios/landslide`); Avalanche map (Tateyama) with two scenarios (`scenarios/avalanche`) |

## Layout

```
src/vivid2/          Python package
  scenario.py        scenario/campaign spec, sweeps, deterministic run ids
  sim/               scene building for Project AirSim
  stack/             DUT layer interfaces (Perception, Reasoner, Planner, Controller, VLAPolicy, Agent)
  stack/reference/   baseline layers and the reference SearchAgent
  vlm/               VLM providers: Claude API, OpenAI-compatible local servers, record/replay cache
  metrics/           offline per-layer metrics over recorded logs
  damage/            the damage task: layouts -> ground truth, what a photo observes, placement rules
  dem.py, terrain_edit.py  real-DEM terrain, and terrain edits for disaster maps (road benches, slides)
  openloop.py        evaluate a VLM on a run's saved frames (vivid2 eval-frames)
  preflight.py       checks the open map and spawned targets before each run
  scoring.py         0-100 layer scores, safety gate, bootstrap CIs
  report.py          HTML scorecard
  runner.py, cli.py  execute campaigns against a live sim
scenarios/           mission catalog (JSONC)
campaigns/           sets of scenarios to run together
sim_config/          Project AirSim scene/robot configs used by the scenarios
unreal/VIVID2Env/    environment project (maps authored in UE 5.8; UE 5.7 users run packaged builds)
unreal/engines.json  per-engine profiles (UE 5.7 / 5.8) and the prebuilt plugin download
patches/             Project AirSim UE 5.8 compatibility patch
tools/               packaging script
```

## Quick start

```powershell
# 1. Python (Python 3.10+). Install the Project AirSim client from your fork, then VIVID 2.
pip install -e ..\ProjectAirSim\client\python\projectairsim
pip install -e ".[dev,claude]"          # add local-vlm for vLLM/Ollama
pytest                                   # unit tests, no simulator needed

# 2. Simulator. Either run a packaged VIVID2Env build (any user, no Unreal needed; benchmark results
#    should come from one; each build holds a group of maps, see docs/unreal_versions.md "Packaged builds"):
#      VIVID2Env.exe /Game/VIVID2/Maps/ForestSAR -windowed -ResX=1280 -ResY=720
#    or set up the editor project for your engine (see docs/unreal_versions.md):
pip install -e ".[setup]"                                   # gdown, for the Google Drive download
vivid2 unreal setup --engine 5.8 --download                # prebuilt plugin for UE 5.8 (once published; until then use --plugin-dir)
vivid2 unreal setup --engine 5.8 --airsim-root ..\ProjectAirSim --apply-patch   # or: upgrade your own checkout
vivid2 unreal setup --engine 5.7 --airsim-root ..\ProjectAirSim                 # UE 5.7 (upstream as-is)
#    then open unreal\VIVID2Env\VIVID2Env.uproject and press Play.
#    The smoke campaigns below run on the test map: open /Game/VIVID2/Maps/TestYard first
#    (a packaged build opens it when started without a map).

# 3. Run a campaign and open the scorecard
vivid2 list-scenarios campaigns\smoke.jsonc
vivid2 run --campaign campaigns\smoke.jsonc --agent coverage_gt          # oracle upper bound
vivid2 run --campaign campaigns\smoke.jsonc --agent vlm --vlm anthropic  # Claude as the reasoner
vivid2 run --campaign campaigns\smoke.jsonc --agent vlm --vlm local --vlm-model Qwen/Qwen2.5-VL-7B-Instruct --vlm-base-url http://localhost:8001/v1
vivid2 report runs\smoke                                                 # -> runs\smoke\scorecard.html
```

### Comparing VLMs on identical frames

Each run saves the frames its agent fetched (`--frame-bank rgb`, the default)
as JPEGs at camera resolution (the payload camera is 1920 × 1440: about 4.8 cm
per pixel from 55 m, so a lying hiker is roughly 38 × 9 px). What a VLM is sent
is derived from those bytes deterministically:
- by default, the whole frame at most 1568 px per side;
- with `--vlm-tiles 2x2`, four 960 × 720 tiles at full detail, at about four
  times the cost.

Live and offline runs therefore send identical bytes. To compare models fairly,
record the frames once with the `survey` agent, then evaluate every model
offline on them. A local model can then use the whole GPU with Unreal closed.

```powershell
vivid2 run --campaign campaigns\blocks_v1.jsonc --agent survey
vivid2 eval-frames runs\blocks_v1\survey --vlm anthropic --vlm-model claude-sonnet-5-5
vivid2 eval-frames runs\blocks_v1\survey --vlm local --vlm-model qwen2.5vl:7b --vlm-base-url http://localhost:11434/v1 --vlm-point-format pixels --concurrency 1
vivid2 report runs\blocks_v1                                              # adds an open-loop comparison table
```

Add `--vlm-cache runs\vlm_cache.jsonl` to save every answer. Rerunning the same
command with `--vlm-cache-mode replay` answers from the cache without calling the
model and reproduces open-loop results exactly. Closed-loop runs re-render
every frame, so their replays mostly miss (a miss is scored as an abstention).

## Reference stacks

| `--agent` | Perception | Reasoner | Purpose |
|---|---|---|---|
| `coverage_gt` | Simulator ground truth (occlusion- and fog-checked) | Threshold | Oracle upper bound |
| `coverage_yolo` | YOLOX-s, COCO, tiled at full resolution (`pip install -e ".[yolo]"`) | Threshold | Off-the-shelf detector baseline |
| `vlm` | none | VLM on raw frames | VLM-only baseline |
| `hybrid` | YOLOX-s | VLM verifies candidates | Detector + VLM |
| `survey` | none | none | Records the frame bank for `eval-frames` |
| `ai_pilot` | none | The VLM flies: it plans routes and heights on a map of its own photos, and chooses its closer looks, reports and when to stop | Measures the model's own search decisions; see [docs/ai_pilot.md](docs/ai_pilot.md) |

The YOLO baseline downloads YOLOX-s (Apache-2.0) on first use. Any YOLOX or
YOLOv8/YOLO11-format ONNX file works via `--yolo-model path.onnx`.
`--verify on --dip on` gives it the same closer looks and dips as `vlm --dip`, so
only the eyes differ. See [docs/architecture.md](docs/architecture.md#yolo-baseline).

To plug in your own stack, see [docs/adding_a_dut.md](docs/adding_a_dut.md). Every stack follows
the search rules in [docs/rules.md](docs/rules.md):
- no ground truth;
- every photo costs mission time and is recorded;
- each report cites the stack's own search-camera photo.

The drone's search camera is on a gimbal (tilt, pan, zoom). A forward camera helps it steer
among trees.

### Teams of drones

Scenarios can be flown by teams of up to four drones (`fleet.size`), as one central agent
commanding every drone (`--team central`) or one agent per drone that shares only what it sends
over a simulated radio (`--team dist`). `campaigns/forest_team_v1.jsonc` flies a 650 × 550 m
search with 1, 2 and 4 drones and reports how each team stack scales. See
[docs/teams.md](docs/teams.md).

### Flying by hand

`vivid2 fly --map ForestSAR` (or `--scenario <file>`) puts a drone on a map for you to fly with a
radio, gamepad or keyboard: a 5-inch FPV quad, or the benchmark quad with its tilting search
camera. Nothing is recorded or scored. It needs a pilot plugin that is not part of VIVID 2; see
[docs/manual_flight.md](docs/manual_flight.md).

## Roadmap

0. **SIL framework + Forest S&R.** Current phase.
1. ForestSAR map (DEM terrain, Fab forest, PCG hiker placement); 20-scenario benchmark; local VLM vs Claude.
   Includes dense-fog searches that can only be solved by flying low among solid trees
   (see [missions.md](docs/missions.md#challenge-fly-low-in-the-woods)): a challenge for
   autonomous low-altitude flight, not just perception.
2. Wildfire: fire-spread model on the ForestFire map (static fires done); landslide map with before/after change ground truth.
3. Vendor container interface (ROS 2 / gRPC), parallel headless runners, hidden holdout set, leaderboard.
4. Processor-in-the-loop: PX4 HITL + companion computer running the vendor AI.
5. Rig-in-the-loop: instrumented 3-DOF gimbal rig, rig-coupled physics, then a screen-based sensor-stimulation (VR) rig.

See [docs/architecture.md](docs/architecture.md) for the design.

## License

MIT
