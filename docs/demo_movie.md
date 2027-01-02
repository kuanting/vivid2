# Demo movie: "The Golden Hour"

A two-minute film (1920 × 1080, 30 fps, silent: add music when editing) that shows what VIVID 2 does by
telling one rescue story: two hikers on the WildFire environment's map `ForestFire` have accidents, a team of four drones
searches and finds them. It has four acts:

1. the accident;
2. the search: team, coverage, the gimballed search camera (what it can do; how to use it is each AI's call),
   ground truth, searching in the fire, the helicopter's no-fly corridor;
3. how the AI finds a hiker, step by step on real photos:
   - the AI checks a search photo;
   - not sure, so the drone flies closer;
   - found, with a point and reasons;
   - point + depth → position;
   - the team is told;
   - a detector's false alarm as a counter-example;
4. the fire map: the AI model maps the burnt ground and every fire from the team's photos (time-lapse), one
   photo as it was shown it (the grid, the cells it called burnt, its fire points, its words), and its map
   checked against the truth;
5. the real tests: on VIVID 2's leaderboards, the people found by the best complete vision-language
   model stack and detector stack of each environment, against the oracle (`film.py real_boards`, from
   `tools/leaderboard.py`; no model names). The film's own flights are the oracle's, and the card says so.
The tools are in `tools/demo_movie/`; everything they produce goes to `runs/_film/<name>/`
(git-ignored), and the Unreal side lives in `/Game/VIVID2/Demo` (git-ignored, never cooked).

## What is real

The drones in the film fly **the logged paths of one real VIVID 2 run** (`scenarios/demo/golden_hour_02.jsonc`,
`campaigns/demo_golden_hour_v0.2.jsonc`), re-enacted in an Unreal Level Sequence. Every number, box, track,
photo and AI sentence on screen comes from that run or from real model answers:

* map shots: the run's trajectories, photo footprints (coverage), radio packets and reports;
* camera shots: the run's recorded search-camera photos. The ground-truth shot (`capture_quad.py`;
  runs don't keep segmentation images) and the gimbal shot (`capture_gimbal.py`: tilt, pan, zoom
  80° → 8° on a hiker) are live captures with the same scenario and camera;
* the position step: the AI's point + the recorded depth at that pixel + the camera pose, through
  `vivid2.geo.pixel_to_world`, compared with the hiker's true position;
* the counter-example: a false alarm of another stack (`coverage_yolo`) in another run of the same
  scenario (`--contrast-run`);
* the fire map: the benchmark's VLM damage mapper on the run's recorded photos (`film.py fire-map`,
  `tools/demo_movie/fire_map.py`), offline like the AI's words above. The run was flown without a damage
  task, so it is given `wildfire_v0.3`'s (the burnt area, its size and the fires, on ForestFire's ground
  truth, the run's search area and fires); the mapper picks the photos as in flight (one mapper for the team;
  each report goes out through the drone whose photo it cites) and its reports are scored with the
  benchmark's damage metrics. Every cell, point, word and score on screen is that map's;
* the helicopter: the scenario's hovering helicopter (`aircraft`, `vivid2.hazards.aircraft`) and its corridor,
  closed to drones at every height; the time inside it is the run's `no_fly_s`. The fire is no no-fly area:
  the team searches and maps it. The reference stacks don't route around closed areas yet, so the corridor
  lies just outside the search area, over one more fire on the front's southern flank;
* green boxes: the simulator's ground truth;
* the AI's words and point: a VLM's real answer to a recorded photo (Claude Opus 5.5's, offline),
  through the benchmark's own VLM reasoner (same prompt, schema and image bytes as a live run). On
  screen it is "the AI model", never named, as in the disaster films. A VLM answers with a verdict, a
  confidence, **one point** and its reasons, not a bounding box;
* captions with numbers (time to find, localisation error, collisions, no-fly time): the run's
  `result.json`;
* the last card: the leaderboards' saved campaign runs (written to `runs/_film/golden_hour/boards.json`).

What is staged: the hikers' walk, fall and wave (animated copies of the benchmark hikers, ending
in their benchmark poses), the story's clock times and names, the cameras, the drones' paint, and the
no-fly volume drawn round the helicopter's corridor (the corridor itself is the scenario's).
The end card says which stack flew the run.

## Steps

```powershell
# 0. the editor with MCP + Python remote execution (no tracked config is changed)
python tools/demo_movie/film.py editor
python tools/demo_movie/film.py probe              # Movie Render Queue, assets, clips present?

# 1. the real run (Play-In-Editor on ForestFire, with the v0.2 hikers and the helicopter blueprints:
#    tools/build_helicopters.py)
vivid2 run --campaign campaigns\demo_golden_hour_v0.2.jsonc --agent coverage_gt --team central --verify on --dip on --frame-bank rgbd --out runs\demo
python tools/demo_movie/capture_quad.py            # RGB / depth / segmentation / ground truth, same instant
python tools/demo_movie/capture_gimbal.py          # the search camera tilting, panning, zooming onto a hiker

# 2. plan the story shots from the run, then Claude's assessment of the hiker photos (~$0.10, cached)
python tools/demo_movie/film.py plan --run runs\demo\demo_golden_hour_v0.2\<agent>\<run>
python tools/demo_movie/film.py claude
python tools/demo_movie/film.py fire-map           # the AI model maps the fire on the run's photos (~$0.80, cached)
python tools/demo_movie/film.py fire-map --answers truth   # free: the mapper's best on these photos

# 3. build and render in the editor (stop PIE first)
python tools/demo_movie/film.py ue-assets          # the film's materials
python tools/demo_movie/film.py ue-build           # film level + one Level Sequence per shot
python tools/demo_movie/film.py ue-render --preset preview     # or final (8 temporal samples)

# 4. the cut: data shots, captions, transitions, encode
pip install -e ".[demo]"                           # bundled ffmpeg: H.264 + AAC music
python tools/demo_movie/film.py compose --preset final --contrast-run runs\demo\demo_golden_hour_v0.2\coverage_yolo-yolox-s-verify-dip-central\<run>
```

`compose` works at any time: shots that are not rendered yet show a labelled placeholder, so the
cut can be watched as an animatic first (`--half` for 960 × 540, `--start/--end` seconds for a part).
Without `imageio-ffmpeg` the MP4 is written by OpenCV (H.264 via Media Foundation) without music.

## How it fits together

| Module | Does |
|---|---|
| `ue_coords.py` | NED ↔ Unreal (`(100N, 100E, −100D)` cm, origin = world origin; ZYX Euler → `FRotator`), lens maths |
| `run_data.py` | a run, de-duplicated and interpolated per drone (`pose_at`), its frames, events, reports |
| `story.py` | the beats chosen from the run: finds, closer looks, a dip, the fire pass, take-off, landing |
| `golden_plan.py`, `planlib.py` | `plan.json`: film actors and per-shot cameras, drone keys (one per film frame), hiker animation |
| `ue/film_build.py` | editor side: film level (benchmark map streamed in, never saved), actors, Level Sequences |
| `ue/film_render.py` | editor side: Movie Render Queue (PIE executor, GameModeBase: Project AirSim does not launch) |
| `ue/film_assets.py` | the film's materials (drone paint, nav-light glow, translucent no-fly volume) |
| `data_shots.py` | map, time-lapse, camera feeds, gimbal feed, sensor quad, detection zoom with the AI's words and point, geolocation, radio, scorecard |
| `fire_map.py`, `fire_shots.py` | the fire map: the run given the wildfire's damage task and mapped offline; the map growing (`FireMap`), one mapped photo (`FirePhoto`), the check against the truth (`FireCheck`) |
| `edit.py`, `compose.py`, `typo.py`, `encode.py` | the cut (about 2 minutes), captions, transitions, MP4 |
| `ue_exec.py` | runs a Python file in the editor (Python Remote Execution; the MCP sandbox can't `import unreal`) |

The registration check (`film.py probe-plan`): a film camera placed at a recorded photo's pose
renders the same trees, rocks and shadows as the photo, pixel for pixel. That is what makes the
match cuts (render → real photo) in the AI steps work.

The fire map of 2026-12-08 (Claude Opus 5.5, effort low, 29 photos, $0.81): 11 of the 13 fires found with 4
false alarms, but 1.1 ha of the 4.2 ha burnt area marked (overlap 0.26; fire map score 43.6). The AI model marked
burnt ground where the fire's edge was in the photo; in 5 of the 7 photos taken inside the burn it marked none
("a dry, autumn-coloured conifer/birch forest"): the burnt forest's brown crowns and grey ground read as autumn
woods without the flames beside them. With answers from the ground truth the same 29 photos score 86.6 (overlap
0.81, 12 of 13 fires).

On the re-flown 2026-12-10 run (`golden_hour_02`, 29 photos, $0.81) the fire map scores 42.3: 12 of the 13
fires with 7 false alarms, and 1.1 of the 4.2 ha burnt area marked (overlap 0.26). Answers from the ground truth
score 85.4 on the same photos (overlap 0.79, 12 of 13 fires). The AI model's words on the hiker photos cost
$0.063: from 55 m, "possibly a person in a red jacket" at confidence 0.50 (below the 0.6 a report needs, so the
drone looks closer); on the aimed close-up, found at 0.80, its point on him.

The day's first `golden_hour_02` run lost lockstep 95 s in (one photo batch missed Project AirSim's 5 s
capture wait) and took its last 32 photos with the simulator running. Their recorded poses and the
simulator's annotation boxes were up to 22 m and 580 px off the photo, and the film drew the annotation box,
so Chen's ground-truth box sat below him. The runner now retries a failed batch (`LOCKSTEP_TRIES`), marks
such photos `"running": true` and warns in `result.json`; the films draw the segmentation box
(`run_data.gt_box`). That run is kept in `runs/_film/golden_hour/golden_hour_02_lockstep_lost/`.

The first reference-team run missed Lin when she stood under 9 m burnt snags:
- its closer look had to stay at obstacle + 10 m = 36 m;
- it lost her at the frame's leading edge, because the closer look doesn't use the gimbal;
- it then dismissed the spot, so later clear sightings of her were ignored.

For the film she stands in an open burnt patch. Since 2026-11-26 the reference agent's closer look
points the gimbal at the candidate.

The cut of 2026-12-10 re-enacts a new run (`golden_hour_02`, flown that day): the Nov 18 run's closer
looks still pointed straight down, so its "closer photo: found" had Chen cut off at the photo's top edge.
That cut also dropped the low flight between the crowns (the closer look shows flying low better), made
the fire a place to search ("Searching in the fire") and the helicopter's corridor the no-fly zone, and
shows the backdrop (the distant terrain past the map's edge). Then:
- Lin's find is one scene: low in front of her as she waves up at the drone with the benchmark's own
  two-arm wave, a tilt up to the drone coming down, then its photo;
- the helicopter shot pulls back from the drone until all four corner posts of the corridor show
  (`golden_plan.reveal_view`);
- the film ends on the real tests instead of this run's scorecard: its flights had the oracle's eyes
  (overall 94.8).

Movie Render Queue is enabled for the editor only (`unreal/engines.json`, `TargetAllowList: Editor`),
so packaged builds are unchanged.

## Scores on screen

The scorecards show the run's scores at the current scoring version (`vivid2.scoring.current_scores`):
a run saved under an older version is rescored from its saved metrics when the film is composed, so
recomposing a film (`film.py compose`) brings its scorecard up to date without touching the run. The
films were recomposed for scoring version 2 on 2026-12-03 (overall 94.1, 76.0 and 63.3).

## The disaster films: "The Road Is Cut" and "White Silence"

Two more two-minute films, one per disaster scene, made with the same tools (`--name landslide`,
`--name avalanche_winter`; `--name avalanche` is the first version of "White Silence", on the `Avalanche`
map). Unlike "The Golden Hour" they re-enact **Claude flying**: the runs are live benchmark runs of the `vlm`
stack with `claude-opus-5-5`, flown for the films with one-run campaigns (the defaults in `film.py`'s `FILMS`),
after closer looks began aiming the search camera at the candidate (so the person is usually in the middle of
the close-ups):
- avalanche, in deep powder (`avalanche_winter`): `runs/films_avalanche_v04_3/...`, flown on 2027-01-02 on
  `avalanche_sar_07` (the `AvalancheWinter` map) with `--zoom on`. See [below](#white-silence-in-deep-powder);
- avalanche, first version: `runs/films_v3_avalanche/...`, flown on 2026-12-07 on `avalanche_sar_05`: the injured skier laid
  on the slope (upright, in the 2026-11-27 run `runs/films_v2_avalanche/...`, the arm flung out downhill hung
  over the snow and he looked as if he floated; that cut is `runs/_film/avalanche/avalanche_v3_floating.mp4`),
  and the Snow Sports pack's skis;
- landslide: `runs/films_landslide_v03/...`, flown on 2026-12-13 on `landslide_sar_05` (landslide v0.3: the driver
  in everyday clothes, a scanned person, where `landslide_sar_01` has a hiker with a backpack) with `--zoom on`; the
  same day's run on `landslide_sar_01` (`runs/films_landslide_zoom/...`) is the cut
  `runs/_film/landslide/landslide_hiker_driver.mp4`. After the first close-up,
  the closer look zooms the search camera in optically (a new full-resolution photo of about 8 m of ground),
  and the photos have no depth of field (`SIM_VERSION` 11), so the close-ups on screen are sharp. Where the
  film enlarges a photo itself, a tag says so: "OPTICAL ZOOM" for a zoomed photo (enlarged at most 1.25×
  more), "DIGITAL ZOOM" when a wide photo is enlarged (the blur is the photo's own resolution). The
  2026-12-07 run (`runs/films_landslide_rubble/...`, cut `runs/_film/landslide/landslide_digital_zoom.mp4`)
  enlarged wide close-ups; the 2026-11-29 run (`runs/films_v3_landslide/...`, cut
  `runs/_film/landslide/landslide_floating_rubble.mp4`) saw the floating rubble, and the 2026-11-27 run
  (`runs/films_v2_landslide/...`) the pale debris. Every word, point, closer look, position and
damage report on screen is Claude's real answer during that run (`decisions.jsonl`, `reports.jsonl`,
`damage.jsonl`); nothing is asked offline. On screen the films call it "the AI model", never by name:
VIVID 2 is made to compare AI models, and these runs flew one of them.

Each film has four acts:
1. the disaster:
   - landslide: a before/after wipe on the twin maps LandslideBefore and Landslide;
   - avalanche: the aftermath;
   - then the people in their benchmark places, waving with VIVID 2's own clips (people lying hurt or sitting,
     in the Morbid Motions poses, play those clips: they breathe and stir; `disaster_plan.MOVES`);
2. the search: one drone, terrain following (logged height profile), the time-lapse map, live search photos,
   then one of two live captures (the sensor quad over the landslide debris; the gimbal zooming onto the
   buried skier);
3. how the AI model finds people, following whoever the run found:
   - a sighting, the closer look, the confirmation with its point and words;
   - the reported position against the truth (the map crop is 60 m across, the tolerance ring to scale);
   - the other finds;
   - landslide: a sighting confirmed but reported outside the 10 m tolerance, if the run has one (both
     close-ups' points and the averaged position: a false alarm, and the person not found), else a closer
     look that found nobody, preferably after a sighting of nobody (no person in that photo's ground truth;
     a person the AI model saw but placed in the wrong spot is captioned so); avalanche: the closer look at
     the skis;
   - **the person the AI model missed**, with its words on the best photo of them;
4. the damage map:
   - the AI model's reports appearing as they were made;
   - the map checked against the ground truth product by product, with the buried people;
   - a reported belonging;
   - the scorecard with the damage layer.

```powershell
# from a git worktree, point at the main checkout's editor project and runs (optional otherwise)
$env:VIVID2_UPROJECT = "C:\UnrealProjects\VIVID2\unreal\VIVID2Env\VIVID2Env.uproject"
$env:VIVID2_RUNS_DIR = "C:\UnrealProjects\VIVID2\runs"; $env:VIVID2_FILM_DIR = "C:\UnrealProjects\VIVID2\runs\_film"

python tools/demo_movie/film.py editor --level /Game/VIVID2/Maps/Landslide
python tools/demo_movie/film.py plan --name landslide      # writes landslide/ and landslide_before/ plans
python tools/demo_movie/film.py ue-build --name landslide
python tools/demo_movie/film.py ue-render --name landslide --preset final --shots L01 L02 ... L12
python tools/demo_movie/film.py ue-render --name landslide --preset final --shots MAP --res 3840 2160
python tools/demo_movie/film.py ue-build --name landslide_before
python tools/demo_movie/film.py ue-render --name landslide_before --preset final
# live captures (Play-In-Editor on the benchmark map, as for a run; landslide_sar_05 places everyone as _01)
python tools/demo_movie/capture_quad.py --scenario scenarios/landslide/landslide_sar_01.jsonc --at -286 332 --height 36 --yaw 45 --out runs/_film/landslide/quad
python tools/demo_movie/capture_gimbal.py --scenario scenarios/avalanche/avalanche_sar_03.jsonc --target Trapped1 --out runs/_film/avalanche/gimbal
python tools/demo_movie/film.py compose --name landslide --preset final
```

How the pieces differ from "The Golden Hour":

| Module | Does |
|---|---|
| `disaster_plan.py` | story shots of both films. Cameras that must see a subject search for a clear bearing with ground behind it (`pick_eye`: no sky or map edge behind the subject, which the 1 km maps show past their edge). Closer looks ride behind and above the drone, aimed between it and the person (`drone_follow`). Flight shots are anchored on places, not run times (`pass_time`: closer looks shift a survey's clock from run to run, the lanes stay); the take-off starts at the real lift-off; the landing closes the flight if the drone flew home (`finish`). Runs with a link to the rescue team end where the survey ends, and the cut goes from the damage map to the scores. |
| `disaster_shots.py` | single-drone photo feed, height profile, call map, the AI model's damage map and its check against the truth, reported position (one close-up, or two: `TwoPointPosition`), belonging zoom, before/after wipe, 7-layer scorecard, a ring on a point in a render |
| `disaster_edit.py` | the two cuts (about 125 and 130 s); captions about the damage check, the gear and the finds come from the run's scores |

### "White Silence" in deep powder

Three single flights were made for it on 2027-01-02, all on `avalanche_sar_07`. The film shows the third. The earlier
cuts are kept in `runs/_film/avalanche_winter/`:

| Run | Map | Photos sent to the AI model | People found | Overall | Cut |
|---|---|---|---|---|---|
| `films_avalanche_v04` | before its slide was [reshaped](environments.md#avalanchewinter) | shrunk, close-ups cropped | 2 of 4 | 58.4 | `avalanche_winter_first_map.mp4` |
| `films_avalanche_v04_2` | as it is now | shrunk, close-ups cropped | 3 of 4 | 70.6 | `avalanche_winter_cropped_photos.mp4` |
| `films_avalanche_v04_3` | as it is now | whole, as taken | 4 of 4 | 83.7 | `avalanche_winter.mp4` |

In the first two runs the AI model saw the snowboard and flew in, but did not confirm a person. Its points in the cropped
close-ups were mostly 90 to 250 pixels too high (12 of 14), so the zoomed photo was centred above the board. In the
whole close-ups of the third run all eight were within 30 pixels in height. These are single flights, not
a measured comparison. What is sent, and why: [architecture](architecture.md).

If the map changes again, fly a new run before rendering: the run's real photos would stand next to different snow.

`winter_plan.py` (story shots) and `winter_edit.py` (the cut, about 135 s) make the version on the
`AvalancheWinter` map. What differs from the other disaster films:

- **The people are stuck as skiers are found in deep snow**: head down beside a spruce with only the legs and the
  snowboard showing, in a hole that nothing shows from the side, buried to the waist. The only ones who wave are
  the one in the hole and the one who got out.
- **The cameras expose for snow** (`SNOW_EXPOSURE`, +1 EV), as the drone's own cameras do on this map
  (`scene.exposure_ev`). Without it the automatic exposure turns white snow grey.
- **One person is moved, by 6 cm** (`SINK_M`): the one in the hole stands deeper in the loose snow than in the run,
  because the tip of a boot broke the surface and looked like a black dot from above.
- **The cut follows the run** (`subjects`): the first find with a closer look is told step by step, the other finds
  briefly, then whoever was missed, the one the photos showed best first.
- **When everyone is found**, the last find says so, and that the two people buried out of sight are not among them
  (`found_captions`). The film still shows what went wrong: how little of the debris the AI model
  mapped, and a false gear report (it took the trapped skier's jacket for gear).
- **A sighting that slipped away** (`dropped_look`, `dropped`), for a run that has one: a closer look at a real person
  that ended unconfirmed, with the AI model's words on each photo.

```powershell
python tools/demo_movie/film.py editor --level /Game/VIVID2/Maps/AvalancheWinter
python tools/demo_movie/capture_gimbal.py --scenario scenarios/avalanche/avalanche_sar_07.jsonc --target Rider1 --out runs/_film/avalanche_winter/gimbal
python tools/demo_movie/film.py plan --name avalanche_winter   # --probe: only the shots of the people
python tools/demo_movie/film.py ue-build --name avalanche_winter
python tools/demo_movie/film.py ue-render --name avalanche_winter --preset final --shots W01 W02 ... W14
python tools/demo_movie/film.py ue-render --name avalanche_winter --preset final --shots MAP --res 3840 2160
python tools/demo_movie/film.py compose --name avalanche_winter --preset final
```

### The map plate and the live captures

The map plate is rendered at 3840 × 2160 from 450 m above the highest ground and reprojected through the
run's terrain model into a north-up orthographic map (`OrthoPlate`). A single low pinhole view of a 200 m slope
draws the search area as a trapezoid.
`capture_quad.py` and `capture_gimbal.py` now spawn a run's clues and roof-snapped people (`damage_setup`, as
a run does), and fly over the terrain (`transit`) instead of straight through a ridge.

## "Under the Canopy": the AI pilot in the ForestSAR forest

A film of about two and a half minutes (`--name forest`, on the ForestSAR environment's map `ForestTaiwan`) about the [AI pilot](ai_pilot.md): the AI model plans its
own routes and heights on a map of its own photos, and decides every closer look. It re-enacts
`forest_trail_03-93ee9c9f` (`runs/films_v3_forest/...`, flown 2026-12-07): `forest_trail_03` on the clear
morning, the setup of `forest_sar_v0.3`'s first run, with one hiker lying hurt and one sitting in a clearing. The
AI model found one of the three: it had both others in plain view (up to 661 and 488 pixels) and flew on. Every
route, height, word, point and decision on screen is the AI model's real answer during that run (`plans.jsonl`,
`decisions.jsonl`, and the map images it was sent, `agent_files/pilot_maps/`). On screen it is "the AI model",
never named. The 2026-12-03 cut (`runs/_film/forest/forest_v1_crouch.mp4`) re-enacted `forest_sar_v0.2`'s
`forest_trail_01-b5623034`, two finds and one miss, with the crouching hiker.

It has five acts:
1. the call: the forest and the trail; the three hikers where the scenario puts them; what the AI model knows at
   take-off (the search area and the launch point, nothing else);
2. an AI pilot: the take-off; its first plan (the map image it was sent, the route and height it chose, its note);
   a lane at its survey height with the run's photos; its photo map growing as it flies;
3. its decisions: a sighting and its decision to fly closer, the closer look, the report and the return to its
   route, a closer look at a red backpack it dismisses, and a second find if the run has one;
4. the hikers it missed: its new plan, then for each of them the drone passing over them and the AI model's own
   words on its photo of them (with the shape it described there, if it did; its words on another spot are left
   out), its last plans, and its last closer look and how the mission ended;
5. the scorecard, and the ForestSAR leaderboard (stacks, not models) as the README shows it, when the run's
   stack has flown every run of the board's campaign (on 2026-12-07 the AI pilot had flown 3 of
   `forest_sar_v0.3`'s 4, so the film ends on the scorecard).

The growing map is rebuilt for the film from the run's photos and camera poses, the way the stack builds it
(`PhotoMap`). The run keeps no depth images, so the photos lie on the ground model: the same picture, a few
metres off under tall trees. The plan shots show the real images the AI model was sent.

The forest hides people from the ground as well as from the air, so the cameras on the people were chosen from a
test shot: `film.py plan --name forest --probe` writes the plan `forest_probe`, one shot that holds each candidate
camera (every person and the launch pad, from every 30°, at two distances and heights) for six frames.
`PEOPLE_CAMS` and `LAUNCH_CAM` in `forest_plan.py` keep the chosen ones.

```powershell
$env:VIVID2_UPROJECT = "C:\UnrealProjects\VIVID2\unreal\VIVID2Env\VIVID2Env.uproject"
$env:VIVID2_RUNS_DIR = "C:\UnrealProjects\VIVID2\runs"; $env:VIVID2_FILM_DIR = "C:\UnrealProjects\VIVID2\runs\_film"

python tools/demo_movie/film.py editor --level /Game/VIVID2/Maps/ForestTaiwan
python tools/demo_movie/film.py plan --name forest --probe          # candidate cameras on the people
python tools/demo_movie/film.py ue-build --name forest_probe
python tools/demo_movie/film.py ue-render --name forest_probe --preset preview
python tools/demo_movie/film.py plan --name forest
python tools/demo_movie/film.py ue-build --name forest
python tools/demo_movie/film.py ue-render --name forest --preset final --shots T01 T02 T03 T04 T05 T06 T07 T08 T09 T10 T11 T12
python tools/demo_movie/film.py ue-render --name forest --preset final --shots MAP --res 3840 2160
python tools/demo_movie/film.py compose --name forest --preset final
```

| Module | Does |
|---|---|
| `forest_plan.py` | the film's beats in the run (`forest_beats`: the two finds, the person missed and the photos in which the AI model described them, a dismissed closer look, the last closer look, a calm lane for the chase), the story shots, and the camera probe |
| `forest_shots.py` | the AI model's plans on its own map images (`PlanShot`), its photo map growing (`MapGrow`), a photo with what it saw, its decision and its reason (`DecisionZoom`), the leaderboard (`Board`) |
| `forest_edit.py` | the cut; the leaderboard comes from the saved runs (`tools/leaderboard.py`) |
