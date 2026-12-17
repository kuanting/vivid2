# VIVID 2 architecture

```
 campaign.jsonc ──► Scenario.expand() ──► Run (params, seed, run_id)
                                              │
                                              ▼
 sim_config/*.jsonc ──► scene_builder ──► World.load_scene(dict)   (Project AirSim)
                                              │   targets spawned, payload camera annotated
                                              ▼
                     ┌──────────── SimMissionContext ────────────┐
                     │ get_frame(): RGB + planar depth + camera   │
                     │              pose + GT boxes (eval only)   │
                     │ report_target(), log(), should_stop()      │
                     └───────┬──────────────────────────▲─────────┘
                             │                          │
                 Agent (DUT) │  Perception → Reasoner → Planner → Controller
                             ▼                          │
                         Recorder ──► runs/<campaign>/<agent>/<run_id>/*.jsonl + meta.json
                                              │
                          metrics (offline) ──► scoring ──► result.json ──► report.html
```

## Design rules

- **Ground truth never reaches the DUT.** The runner records each photo's ground truth, then
  hands the stack the frame with `gt` empty. Only the explicitly named reference oracle
  (`GroundTruthPerception`, `Agent.uses_ground_truth`) gets it, and its results are marked not
  eligible. `MissionSpec` carries only what a real crew would give the drone: the brief, the
  search polygon, altitude, limits and the cameras. See [rules.md](rules.md).
- **Every score can be recomputed offline.** A run writes raw JSONL streams.
  `vivid2 rescore` regenerates every `result.json` after a metric changes.
- **Reproducible runs.** A run is identified by (scenario, swept params, seed).
  Target jitter comes from the seed. The ProjectAirSim commit hash is stored in
  `meta.json`. VLM answers can be recorded and replayed.
- **Same frames for every model.** The runner JPEG-encodes each camera frame
  once and sends those exact bytes to the VLM. With a frame bank
  (`--frame-bank rgb`), the bytes are saved under `frames/` with their SHA-256,
  and `vivid2 eval-frames` replays them through any model offline (open loop).
  Open-loop results are scored on the reasoning layer only and listed in their
  own scorecard table.
- **Results don't depend on the machine's speed.** The simulator runs in real
  time, and three things take time during a run:
  - **Taking a photo** uses lockstep. The runner pauses the simulator and asks
    for the images. It then lets the simulator run exactly one capture step:
    the camera's `capture-interval` plus 0.05 s, so 0.25 s for the payload
    camera. The photo is taken at the pose where the simulator paused. Unreal
    needs a second or more to read back and send three 1920×1440 images (1.2 s
    on an RTX 5090 laptop), and that happens while the simulator stays paused.
    So every photo costs the same 0.25 s of mission time on any machine.
    `frames.jsonl` records it as `capture_s`.
  - **VIVID 2's own work on each frame** (ground truth, JPEG encoding,
    saving) also happens with the simulator paused, so the drone doesn't fly
    further on a slower machine. It is recorded as `record_wall_s`.
  - The cost is wall time. A run takes longer than its mission time: about
    1.7 s more per frame on that laptop (1.2 s sending the images, 0.5 s
    recording them).
  - If a lockstep frame fails, it is tried again, up to 3 tries, each failure
    logged as a `lockstep_retry` event. A busy editor can miss Project AirSim's
    5 s wait for a capture. If every try fails, the run fetches frames with the
    simulator running from then on, and the cost then depends on the machine.
    Such a photo is not taken at its recorded pose either. While the drone
    moves, the pose and the simulator's annotation box (`bbox`) can be metres
    off; the segmentation box (`bbox_vis`) comes from the photo's own render
    and stays on the target. The run logs a `lockstep_unavailable` event,
    marks each such frame `"running": true`, records it in `meta.json` under
    `frame_timing`, and gives `result.json` a `capture_warning`. Re-run such a
    run.
  - **The agent's thinking takes mission time**, as on a real drone: the drone
    flies on, or hovers, while the model answers. Decisions record it as
    `response_s`. A find is timed when the agent reports it, not when its frame
    was taken. Each run's `meta.json` records the machine (`host`) and the
    simulator's address, since a model's speed depends on its hardware or API.
    In closed-loop runs, replayed VLM answers take as long as the original call.

  Agents pace themselves in mission time with `ctx.sleep()` and
  `ctx.elapsed_s()`. The reference agents take a frame every `frame_period_s`
  of mission time. The hard time limit (twice the timeout plus 180 s) is
  mission time as well.
- **A crash ends the mission** (`vivid2/crash.py`), in every scenario.
  - **What counts as a crash:** the drone hits something away from its
    launch pad, or stays tipped past 60 degrees for 1 s of mission time.
    Contacts within 5 m of a pad and below 2 m are the takeoff and the
    landing, as in the safety metrics.
  - **What happens:** the runner stops the agents at once, logs a `crash`
    event (cause, object or tilt, position, drone), and ends the run as
    `crashed`. In a team, any drone's crash ends the mission.
  - **Scoring:** finds reported before the crash still count. A collision
    caps the score at 25, as before.
  - **During takeoff:** a crash before the takeoff climb is done ends the run
    as an `error` instead. The takeoff is the runner's own controller, so the
    simulator failed, not the stack. The campaign goes on to its next run,
    and running the campaign again re-runs errored runs.
  - **The climb's own check:** the reference controller gives the climb to
    survey height a limit (twice its time at 3 m/s, plus 30 s of mission
    time). After it, the drone must be within 5 m of that height and upright,
    or the controller logs `takeoff_failed`. That catches a drone stuck
    upright on the ground.
  - **Why:** before this, a crashed drone never finished its move, so the
    run waited out the hard limit.
- **The mission ends when everyone is found** (`vivid2/control.py`), when
  the drones have a link to the control team. That is the default
  (scenario `comms.control_link`): search teams set up a field network or
  use satellite.
  - **Why:** in real searches the drones report to a control team, and a
    find counts the moment it is reported. Flying home only matters without
    a link.
  - **The control team:** `ControlStation` gets every report as it is made
    and judges it with the scoring's rules. A report must cite one of the
    reporting drone's own search photos, and it is matched to a person
    within `success.localization_tolerance_m`.
  - **The end:** once everyone has been found it logs `mission_over`, and the
    runner stops the agents and ends the run as `all_found`. It tells the
    stack nothing else; confirming a report would leak ground truth.
  - **Damage runs:** finding everyone does not end a run with a damage task.
    The stack ends it when its map is done, by returning from `run()`.
  - **Scoring with a link:** there is no "returned home" check, so ending
    away from home costs no safety points.
  - **Planning, with or without a link:** a search that found everyone is
    complete and scores 100. Otherwise planning is the share of the area
    photographed.
  - **Without a link** (`comms.control_link: false`): the drone flies home
    and lands, as before, and not being home costs 10 safety points.
  - **Old runs:** runs recorded before the link have no `control_link` in
    `meta.json`. They keep the "bring it home" rules, so they rescore as
    they always did.
  - **End reasons, first match wins:**
    - `crashed`, or `error` for a crash during takeoff or a failure;
    - `all_found`;
    - `hard_timeout`;
    - `timeout`;
    - `completed`: the agent returned from `run()`.
- **Missing layers are not zero.** If a stack doesn't expose separate
  detections, its perception score is `n/a` and the layer is left out of the
  weighted overall score.
- **Safety gate.** Any collision caps the overall score at 25.
- **Overall score** (scoring version 2, `vivid2/scoring.py`, recorded as `scoring_version` in
  result.json): the weighted mean of the available layers, mission 0.35, perception 0.15,
  reasoning 0.15, planning 0.10, control 0.05 and safety 0.10 (plus damage 0.25 on damage runs).
  Planning, control and safety count in proportion to the share of the missing people found, so a
  search that finds no one scores near 0 however well it flew. Version 1 (until 2026-12-03)
  weighed safety 0.20 and counted every layer in full; it also scored a stack that never said
  "person" while people were in view as perfect reasoning. `vivid2 rescore runs/` rescores saved
  runs with the current version.

## Cameras

A drone has one search camera on a gimbal and navigation cameras (`vivid2/cameras.py`).

- **Search camera ("Payload", 1920 × 1440, 80°):**
  - colour, planar depth and segmentation, so it has ground truth;
  - `ctx.point_camera` tilts it (-90 to +10 degrees), pans it (±180 degrees) and zooms it (80 to
    8 degrees) through Project AirSim's `set_camera_pose` and `set_field_of_view`;
  - each move takes mission time (60 degrees per second, plus zoom and settling time);
  - it is not stabilised: apart from the commanded angles it stays rigid to the drone.
- **Navigation camera ("Front", 640 × 480, 90°, pitched 10° down):** colour and depth, for
  steering. Recorded, never scored.
- **The depth cameras are ideal (for now).** Both depth images are Project AirSim's *Depth Planar*
  captures, rendered from Unreal's depth buffer: the exact distance at every pixel, perfectly
  aligned with the colour photo, with no noise, holes or edge errors, and unaffected by fog and
  smoke. VIVID 2 stores them as 16-bit millimetres, so they end at 65.5 m. No real sensor is this
  good: a stereo camera (e.g. RealSense) is reliable to about 6–10 m with errors growing with
  distance, and a LiDAR is sparse and noisy and loses range in fog and smoke. Realistic depth
  profiles (stereo, LiDAR, fog and smoke) will come as a new campaign version; results on today's
  campaigns are with the ideal camera.
- **Capture:** every photo is taken in lockstep. Several cameras asked for together share one
  capture step (the longest of theirs: 0.25 s with Payload, 0.15 s for Front alone).
  - Live on the packaged build, a Payload photo took 1.74 s of wall time, Front alone 0.22 s,
    and both together 1.74 s.
  - Each `frames.jsonl` record names its `camera`, and, when the gimbal moved, its `gimbal`.
- **Coverage:**
  - Photos with the gimbal at rest use their four-corner ground footprint, as before.
  - Tilted or zoomed photos count only the ground where a lying person would show at least the
    visibility threshold of pixels (`metrics.planning.detectable_hits`).
- **The controller can turn the drone:** `fly_path(..., heading="travel"|deg)`,
  `goto(..., yaw_deg)` and `turn_to`. The forward camera turns with it.

## Teams of drones

A scenario's `fleet.size` (up to 4) puts one drone per launch pad in the scene (`Drone1` to
`DroneN`, the same robot config). The run then goes through `runner.execute_team_run` and
`vivid2/team_runtime.py`:

- **One clock, photo batches.** Project AirSim's clock is world-wide: pausing it stops every
  drone. Drones that ask for a photo at the same moment share one lockstep step: one pause, one
  GetImages per drone, one capture step, all photos recorded paused, one resume. A photo still
  costs 0.25 s of mission time.
  - All of a batch's photos are stamped within its step (probe: 0–6 ms after the request).
  - One batch of 4 photos took 1.9 s of wall time, against 1.2 s for one photo
    (`tools/probe_fleet.py`, 2026-11-08).
- **Navigation photos** (fetched running) wait for a batch to finish and hold the next one off,
  so a pause never holds one past Project AirSim's 5 s limit.
- **Fair thinking.** A pause ledger records when the clock stood still; `ctx.think` charges the
  pause that overlapped a model call back in mission time.
- **Every record is tagged** with its `drone`. Frame ids stay unique across the team.
- **Weather.** Project AirSim gives each drone its own weather actor, whose particle fog
  follows the drone. Its plugin must hide each drone's weather from the other drones'
  cameras (`patches/projectairsim-team-weather.patch`, in VIVID2Env builds from
  2026-11-09). Without it every camera saw every drone's fog: with four drones a hiker's
  contrast fell to about half, and the oracle team found fewer people than one drone.
- **Single-drone runs are untouched:** a scenario without `fleet` takes the old path. The
  golden tests (`tests/golden/`) pin its run ids, config hashes, scene and scores, and a team
  run's config hash includes `team_runtime.FLEET_VERSION`.

See [teams.md](teams.md) for the agent API (central `FleetAgent` and distributed
`DistributedTeam` with the radio), scoring and the reference team.

## Coordinate conventions

- World is NED in metres, with the origin at the Unreal world origin (0, 0, 0),
  not at the PlayerStart.
- The camera optical frame is x forward, y right, z down, which is the Project
  AirSim convention. Image messages carry the camera's world pose.
- Depth comes as 16-bit integers labelled millimetres (`16UC1`). The current
  UE 5.8 plugin build actually packs whole metres, so the runner detects the
  unit from the first frame taken above 5 m and records it in `meta.json`
  (`depth_metres_per_unit`). Raw 0 and 65504 mean no data. Where depth is
  missing, geolocation falls back to a flat-ground ray intersection.
- Contacts on the home pad (within 5 m of the start, below 2 m AGL) are
  takeoff/landing contacts (`ground_contacts`), not collisions.
- Terrain: flat maps use `search_area.ground_down_m`. A map with relief ships a
  terrain model (`sim_config/maps/<map>/terrain_dtm.npz`, see `vivid2/terrain.py`).
  Targets and the drone start keep their authored height above ground but sit
  on the real terrain, and safety measures height above it. `meta.json` records
  the file and its hash for rescoring.
- The DUT's `MissionSpec.ground_down_m` is the terrain height under the start,
  not the authored plane. `search_area.altitude_m` is therefore height above
  the start's ground: the reference agents fly at
  `ground_down_m - altitude_m` NED. On ForestSAR the start is 257.7 m up, so the
  authored plane at down 0 would put "55 m up" inside the hill. Coverage is
  scored on the same plane. With `search_area.altitude_ref: "terrain"`
  (`MissionSpec.altitude_ref`) `altitude_m` is above the ground under the drone
  instead: the reference agents fly a terrain-following survey over the coarse
  DEM, and coverage is scored on the run's terrain model.

## YOLO baseline

`coverage_yolo` flies the same zig-zag as the other reference agents and looks
with an off-the-shelf COCO person detector. The default is YOLOX-s (Apache-2.0),
downloaded to the VIVID 2 cache on first use and checked by SHA-256.

- **Tiled at full resolution.** From 55 m a person is about 15×20 px of a
  1920×1440 frame. Shrunk to the detector's 640 px input, that would be 5×7 px.
  So the frame is cut into 12 overlapping 640 px tiles, plus one pass over the
  whole frame for people seen up close. The boxes are merged with NMS.
- **One threshold, 0.3,** YOLOX's conventional value. Calibrating it on frames
  the benchmark does not use gave no usable operating point, so it is not tuned
  on the benchmark (`tools/calibrate_detector.py`, notes in
  `stack/reference/detectors.py`).
  - Plain: a detection at 0.3 or more is reported.
  - With `--verify on`: 0.15 is enough to go and look, and most close-ups (or
    dip looks) must reach 0.3.
- **Two variants in the benchmark:**
  - `coverage_yolo`, the plain zig-zag;
  - `coverage_yolo --verify on --dip on`, which flies like `vlm --dip`. The
    only difference from Claude is the eyes.
- **Detector time is thinking time** and takes mission time. The execution
  provider (DirectML, CUDA or CPU) is part of the agent's settings. On an RTX
  5090 laptop with DirectML, a frame takes about 120 ms.
- **Offline:** `vivid2 eval-frames <runs> --agent coverage_yolo` scores the
  detector on saved frames, like a VLM.
- **What it sees** (offline, earlier ForestSAR frames, at 0.3):
  - no hiker from 55 m (0 of 104 frames with a visible hiker);
  - 33% of low frames with a visible hiker (18 of 54), precision 0.47.

  Claude found about 90% on comparable low frames. A COCO detector rarely
  recognises people seen from straight above.

### Aerial detectors (research use only)

Detectors trained on drone imagery are an opt-in alternative, never the
default: `--yolo-model visdrone-yolo11s` (or `visdrone-yolo11m`,
`visdrone-yolo26m`, `aeroedge-yolo11n`).

- **Licence.** They are trained on VisDrone, which is CC BY-NC-SA 3.0, and
  the weights are AGPL-3.0: non-commercial research use only. No permissively
  licensed aerial person detector was found (2026-12). VIVID 2 does not
  redistribute them, and prints the licence each time one is loaded.
- **Getting them.** `aeroedge-yolo11n` is downloaded from its authors' page
  like YOLOX-s. The `visdrone-*` models are made on your machine from the
  authors' `model.safetensors` (pinned revision, SHA-256 checked; the pickled
  `best.pt` is never loaded):

  ```
  python -m venv .venv-export
  .venv-export\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
  .venv-export\Scripts\pip install ultralytics onnx onnxslim safetensors onnxruntime
  .venv-export\Scripts\python tools/export_visdrone_detector.py all
  ```

  The ONNX files and an export record (source, hashes, versions) go into the
  VIVID 2 cache; a changed file is refused.
- **Two person classes.** VisDrone's `pedestrian` (standing or walking) and
  `people` (other poses, such as sitting or lying) both count. For another
  ONNX file, `--yolo-classes` says which of its classes are people.
- **What they see** (offline, 4,223 saved frames of the forest, wildfire,
  golden-hour, landslide and avalanche benchmarks; a detection counts only
  if it lies on the person):

  | Detector | Hikers seen from ≥ 40 m, at 0.3 | False alarms per frame | Close looks (< 40 m) | ms / frame |
  |---|---|---|---|---|
  | YOLOX-s (COCO, default) | 3% (19 / 723) | 0.07 | 32% (20 / 63) | 134 |
  | visdrone-yolo11s | 11% (78 / 723) | 0.44 | 25% | 112 |
  | aeroedge-yolo11n | 9% (66 / 723) | 0.17 | 22% | 96 |
  | visdrone-yolo11m | 6% (46 / 723) | 4.1 | 25% | 152 |
  | visdrone-yolo26m | 15% (107 / 723) | 8.0 | 33% | 153 |

  They find more people from survey height than YOLOX-s, most of them on the
  landslide and avalanche maps; in the forest and wildfire maps the gain is
  small, and none of them sees the golden-hour hikers. Their `people` class
  also fires on stumps, rocks and debris of a person's size, and up close
  (people far larger than in VisDrone) YOLOX-s is as good with far fewer false
  alarms. From 55 m a person is about 15×20 px: few pixels for any detector.

## Closer look before reporting (reference agents)

Search crews survey from a safe height, then go and look closer at anything
suspicious before calling it in. With `verify` on (the default for the `vlm`
and `hybrid` agents; `vivid2 run --verify on|off` overrides it), the reference
`SearchAgent` does the same:

1. A *candidate* is a find at confidence 0.3 or more. The agent leaves the
   lawnmower path and flies over it.
2. It descends to 10 m above the highest obstacle around the candidate (from the
   depth image), never below its own floor of 8 m above the ground
   (`LOOK_MIN_AGL_M`; stacks under test may fly down to the scenario's
   `min_agl_m`, 0.5 m), and never above the survey altitude.
   It comes down the line of sight of the photo that saw the candidate, so it
   sees it past the same obstacles. There it points the search camera's
   gimbal at the candidate, and points it straight down again afterwards.
   Until 2026-11-26 the camera stayed pointing down. A person first seen at
   the edge of a survey photo, which is where a lawnmower survey usually
   first sees people, then stayed at the edge of the close-ups, cut off. In
   the avalanche Claude runs the VLM then missed a person it had seen six
   times. Runs since then have `"aim": "candidate"` in their `verify` settings.
   - **Ground beyond the depth range.** Depth saturates at 65 m. When the survey
     photo saw nothing around the candidate within that range, the ground there is
     unmeasured, not clear: the look is planned as if something stood 65 m below
     the camera. From that look point the ground is in range, so the agent takes a
     straight-down photo there and comes down the line of sight to 10 m above what
     it really measures (`_measure_again`, the `look_measured_again` event). Until
     2026-12-13 unmeasured ground counted as clear: a look from a photo 81 m above
     a landslide came down to 8 m above the ground and hit the person standing on a
     7 m roof. Runs since then have `"beyond_depth"` in their `verify` settings.
3. It takes up to three close-ups. For each one the VLM gets a full-resolution
   960 x 720 crop around the candidate (a digital zoom). It reports only if a
   majority confirm the target at 0.6 or more, located as the mean of those
   close-ups. One noisy "yes" is not enough: in the second Claude run on
   ForestSAR (2026-11-03), a single confirming close-up turned the red-tarp
   decoy into a false alarm.

   With `--zoom on` (off by default), the close-ups after the first also use the
   search camera's **optical zoom**. The first close-up stays wide (80 degrees),
   so it finds the person even if the survey placed them a few metres off. Then the
   camera is aimed at where that close-up saw the person (or at the candidate if it
   saw nobody), and zoomed in so that about 8 m of ground fills the photo
   (`ZOOM_VIEW_M`, within the gimbal's 8 to 80 degrees; it zooms back out after the
   look). From 15–20 m that is 25–30 degrees: about 4 mm a pixel, a person some
   400 px long and a face some 50 px across. That is about four times the detail of an
   unzoomed close-up.
   - **Optical zoom vs digital zoom.** An optical zoom is a new photo: the simulator
     renders the scene again at the narrower field of view, at the camera's full
     1920 × 1440. Like any gimbal move, it costs mission time (0.5 s per e-fold of zoom).
   - The 960 x 720 crop and any enlargement of a photo are a digital zoom. Digital zoom
     costs no time, but it only shows the pixels the photo already has.
   - Runs with zoom are named `-zoom` and have `"zoom"` in their `verify` settings.
4. It climbs back, returns to the point where it left the path and flies on from
   there, so a closer look skips none of the survey. Dismissed spots are not checked
   again, and after 8 detours it falls back to reporting finds at 0.6 directly.
   Until 2026-11-30 it flew on from the nearest part of the path instead. That part
   could be on another survey line: in one `forest_trail_02` run it skipped 372 m
   (47 %) of the path. The agent now keeps track of how far along the path it is,
   because many paths pass close to a later part of themselves (13 of the 30
   checked come within 10 m). Runs since then have `"rejoin": "where_left"` in their
   `verify` settings.

The cost of looking is scored by the existing layers: time to find, path length
and energy. Planning metrics also count `verifications`,
`verifications_confirmed` and `verify_time_s`. Decisions taken during a closer
look carry `"phase": "verify"`.

Agent names separate the behaviours: `vlm-<model>` verifies, while
`vlm-<model>-noverify`, `coverage_gt-verify` and `vlm-<model>-zoom` are the non-default
variants.

### Where a find is placed (geolocation)

The reference stacks place a find from the point the reasoner marks in a photo
(`geolocate` in `vivid2/stack/reference/agents.py`; `"geolocate"` in their settings):

- **Depth first.** The point is back-projected with the depth around it (the 75th
  percentile of a 7 × 7 patch, so a person at a crown's edge leans on the ground).
- **Under a crown.** A depth point more than 3 m above the terrain model is usually
  the crown a person is partly under (crowns were 15–23 m up in the forest runs).
  Then the pixel's ray is followed down to the terrain, as when there is no depth.
- **On a roof.** Since 2026-12-13 a raised depth point is kept when it is a person on
  a raised surface: the depth on a ring 2.5 m around it must show a flat surface
  (40 % of the ring within 0.15 m of a plane, at most 40 degrees steep) just below
  the point (up to 2.2 m below it, as a standing person's head is above the roof, or
  0.3 m above it), at most 12 m above the terrain. A crown
  is ragged and higher. Before, a person on a roof seen in a tilted photo was placed
  where the ray meets the ground, past her by the roof's height times the tangent of
  the view angle: 7.2 m for the resident on the landslide's 7 m roof.
  Project AirSim's depth comes in whole metres, so seen 55 degrees below the horizon a
  flat roof's points spread 0.8 m in height: the fit allows each point half a depth step
  along its ray (`depth_step` finds the step from the values). Without it, a zoomed
  close-up of the landslide's resident near her roof's edge found no roof.
- **A point off the photo is not a point.** The reasoner's point is on a 0–1000 grid;
  since 2026-12-13 a point outside it is dropped (`point_outside` in the decisions
  record), and the agent locates nothing from that photo. In a landslide run the AI
  model answered x 1245 for the driver at 885; placed 30 m away, it sent a closer look
  to empty ground. The reasoning score counts such a point as a grounding miss.

## The AI pilot

In the `ai_pilot` agent the model makes these decisions itself: it plans each route and its
height on a map built from the drone's own photos, chooses its closer looks and reports, decides
after each look whether to return to the route, skip ahead or plan again, and ends the search.
Our code flies the decisions safely and records them. See [ai_pilot.md](ai_pilot.md).

## Controllers

`AirSimController` drives the Project AirSim Drone API. It works for both
`simple-flight-api` and `px4-api` robot configs, because Project AirSim
forwards move commands to PX4 over MAVLink. To fly PX4 SITL, use
`robot_vivid_quad_px4_sitl.jsonc` in the scenario's `scene.robot_config` and
start PX4 as described in `ProjectAirSim/docs/controllers/px4/px4_sitl.md`.

The benchmark quad's simple_flight turns at most 90°/s (`MC_YAWRATE_MAX` in
`robot_vivid_quad.jsonc`, since `SIM_VERSION` 10). At simple_flight's default
143°/s, the yaw demand saturated the motors, and the drone lost height at every
corner of its route: 8 m in a 180° turn at 1 m/s and 14 m at 8 m/s. At 90°/s
it stays within 1 m of its height.

The search camera's photos have no depth of field (`depth-of-field-focal-region`
0 in both robot configs, since `SIM_VERSION` 11). Unreal's cine camera behind
every capture defaults to f/2 focused at 1 km. That hardly shows at 80°, but a
zoomed photo is a long lens: at 8° a person 57 m away was a smear (Laplacian
variance 5.6, against 491 without depth of field). A small-sensor drone camera
keeps everything past a few metres sharp.

## HITL path (Phases 4–5)

1. **Processor-in-the-loop:** PX4 on a real flight controller (`px4-api` HITL
   config) and the vendor AI on a companion computer. VIVID 2 streams camera
   frames to the companion computer and reads its reports.
2. **Rig-in-the-loop:** a real drone on an instrumented 3-DOF gimbal. Rig
   encoders and a load cell feed a rig-coupled physics mode, in which real
   attitude and thrust drive the simulated translation. The simulated world is
   then shown to the drone, either by injecting sensor data or by rendering it
   on a screen in front of the real camera.
