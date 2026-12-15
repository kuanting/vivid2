# VIVID 2 Lite

VIVID 2 Lite is a small flight simulator in one Python file (`src/vivid2/lite/core.py`, numpy only), built from
VIVID 2. It flies a search plan over a VIVID 2 map in about a second of CPU time and says who the drone's
camera found. It runs where Unreal Engine cannot: a laptop, a Kaggle notebook, a Kaggle scoring server. It was
made for a university course on UAV systems: students plan and fly searches on Lite, and the best of them fly
their work in VIVID 2 itself.
The [UAV course](course/index.md) pages are its tutorials.

Lite is not VIVID 2. It has no pixels: a sensor model, fitted on VIVID 2's photos, decides who a photo shows.
Its drone is a point-mass model under a simple cascaded controller, not Project AirSim's. Use VIVID 2 for the
benchmark; use Lite to learn, to try many plans, and to score plans where VIVID 2 cannot run.

## What Lite simulates

| Part | Model |
|---|---|
| Drone | Point mass at 50 Hz. A thrust vector limited to 35 degrees of tilt and 2 g, reached with a 0.15 s lag; linear drag; mean wind plus gusts (sums of sines, seeded) |
| Controller | Position P loop, then a velocity PID with anti-windup and a filtered derivative. The gains are the plan's (`gains KP_POS KP_VEL KI_VEL KD_VEL`) |
| Path following | Waypoints: a reference point moves along the path at each leg's speed and waits when the drone lags. Setpoints: time-stamped positions, optionally with velocities (feed-forward) |
| Map | Two 1 m rasters per map: `ground_down` (bare ground) and `top_down` (tree tops, roofs), NED down in metres. Coming within 0.5 m of `top_down` is a crash |
| Camera | 1920 x 1440, 80 degree field of view, a photo every second; a gimbal (tilt, pan) at 60 degrees a second |
| Sensor model | A person's size in pixels = (area seen from above x cos a + area seen from the side x sin a) x (f / range)^2 for each pose; times exp(-mu x metres of the line of sight inside tree crowns); contrast falls as exp(-k x range) in fog. Visible = at least 80 px and contrast 6 (VIVID 2's rule). Found = visible in 2 photos |
| Airspace | No-fly areas: a polygon and a ceiling (stay above it; no ceiling = no drones at any height). A geofence (with a 20 m margin) and a 120 m height ceiling |

### The sensor model's fit

`tools/lite_calibrate.py` fits the sensor model on VIVID 2 photos with ground truth (each photo's
segmentation tells how many pixels of each person show) and checks it on held-out runs. On 2026-12-09, with
the four maps (7,900 person-in-photo samples, a third of the runs held out):

| | Held out |
|---|---|
| Photos where Lite and VIVID 2 agree on visible or not | 86 % (precision 0.88, recall 0.93) |
| People where Lite and VIVID 2 agree on found or not | 97 % (131 people in runs) |
| By map (photos / people) | Avalanche 96 / 100 %, ForestFire 87 / 91 %, ForestTaiwan 84 / 100 %, Landslide 82 / 97 % |

Each forest has its own canopy extinction: ForestTaiwan's birches (thin crowns on bare trunks) hide almost
nobody, ForestFire's conifers the most. Landslide agrees least: Lite treats houses and cars like tree crowns
(partly see-through). Fog is fitted from how much lower people's contrast is in fog than in clear air over the
same scenes (14 scenes, fog 0.02 to 0.04): about 20 % lower at 50 m in fog 0.02, and the loss grows with the
density. How it changes with range is less certain: within one person's photos it falls more slowly.

### The maps' rasters

`tools/lite_maps.py` builds a map's rasters from VIVID 2 runs recorded with depth (`--frame-bank rgbd`): every
depth pixel is put in the world with its camera's pose, and each 1 m cell keeps its highest point. People are
masked out, the bare-ground model comes from the map's terrain file, and the small bias of open ground over it
(about 1 m: grass, low plants) is removed.

## Plans

A plan is text; entries are separated by `;` or new lines, and `#` starts a comment that runs to the end of its
line.

```
gains KP_POS KP_VEL KI_VEL KD_VEL          # optional; default 1.0 2.0 0.2 0.0
wp N E ALT SPEED [TILT PAN]                # fly to (N, E) at ALT m above the home ground, at SPEED m/s
sp T N E ALT [VN VE VUP] [TILT PAN]        # or: be at (N, E, ALT) at T s
```

ALT is height above the ground at the home pad, positive up. TILT is the camera's angle below the horizon
(-90 straight down, the default) and PAN turns it to the right of the drone's heading; the drone faces the way
it flies. A plan uses `wp` or `sp` entries, not both: at most 5000 of them, speeds 0.5 to 15 m/s.

```python
from vivid2.lite import Mission, Rasters, evaluate, fly
rasters = Rasters.load("Landslide.npz")
result = fly(mission, "wp -85 430 60 4; wp -200 300 60 8", rasters)   # track, photos, who was found and when
evaluate(mission, plan_text, rasters)                                   # the score below, and its parts
```

### The score of a mission

The mean over the missing people of found x (1 - 0.5 t_found / T_limit), times 100; halved after a crash (into
the ground, a tree or a hovering helicopter: the flight ends there);
minus 2 points for each second in a no-fly area, 1 for each second outside the geofence and 1 for each second
above the height ceiling; at least 0.

## Missions

`vivid2.lite.missions.generate(map, rasters, id, seed, hard)` makes a mission on Landslide, Avalanche,
ForestFire or ForestTaiwan: a search area, the home pad, a time limit, sometimes a no-fly area (a rescue
helicopter's corridor; on ForestFire, always, a water-bombing helicopter's) with the helicopter hovering in it
(`Mission.aircraft`: one of VIVID 2's four helicopter blueprints, 40-80 m up and at least 15 m over the trees,
at least 30 m from anyone outside the corridor; touching its keep-out cylinder, the reach of its rotors and
tail from its skids to its rotor head, is a crash), the conditions (time of day, fog,
wind) and a probability map of where the people are (a last known point, the map's roads, trails, debris or
fire edge). A mission's no-fly areas are closed at every height and nobody missing is inside one (the
probability map is zero there); everywhere else the drone may fly as low as the search needs, down into
clearings and along trails: only the ground and the trees stop it. People are drawn from that map and kept only
if some photo could find them. Hard missions are at
dusk or in fog, with people under trees, and less time. `tools/lite_competition.py` builds a whole competition
from a secret seed.

## Closed-loop agents on Lite

`vivid2.lite.context` runs a VIVID 2 agent (`vivid2.stack.base.Agent`) on a Lite mission, so an agent that
decides as it flies can be developed on a laptop and then flown, unchanged, in VIVID 2:

```python
from vivid2.lite.context import LiteWorld, run_agent
world = LiteWorld(mission, rasters)
agent = MyAgent(perception=world.sensor_perception())   # in VIVID 2: an ONNX detector
print(run_agent(agent, world))                           # score, who was found, false alarms, ...
```

The agent gets the usual `MissionContext`: the mission (as a `MissionSpec`, with the coarse 20 m terrain a
VIVID 2 stack gets), the controller, photos, the gimbal, its pose, the clock and `report_target`. Mission time
moves only when the agent waits for it, as in VIVID 2. Photos have no pixels: `sensor_perception()` stands in
for a detector, from the sensor model, with misses, noisy scores and a few false alarms. The score is VIVID
2's mission score of the reports (people reported within 10 m, minus 10 per false alarm), with Lite's crash
and airspace rules. `run_agent` also works in a notebook.

## Flying a Lite plan in VIVID 2

The `plan` agent flies a Lite plan in VIVID 2, with Project AirSim's controller: runs of waypoints with the same
speed and camera angles become one path, the camera is pointed as the plan says, and a photo is taken every
second. With `--yolo-model` (an ONNX detector) it reports what it finds.

```
vivid2 run --campaign <campaign> --agent plan --plan alice.csv --yolo-model alice.onnx --yolo-threshold 0.4
```

`--plan` takes a plan file, or a CSV with the columns `mission_id,plan` (the row for the scenario's id, or
`--plan-id`).

To plan for a VIVID 2 scenario in Lite, turn it into a Lite mission first: `vivid2.lite.missions.from_scenario`,
or for files

```
python tools/lite_from_scenario.py scenarios/forest_sar/forest_trail_01.jsonc --rasters <rasters folder> --out flyoff
```

It writes `flyoff/flyoff/missions.json` and the priors in the planning competition's layout: the scenario's
search area, home, time limit, geofence margin, no-fly areas, wind and light, a prior drawn from the map's
features, and no people (`--with-people` keeps them, so Lite can score a plan). A VIVID 2 no-fly area with a
ceiling below the survey height (the drone may cross above it) keeps its ceiling; a closed one (`"closed": true`,
or a ceiling above Lite's 120 m) is closed at every height in Lite too. The scenario's helicopters hover where it
puts them, `height_agl_m` above Lite's ground there. Lite puts every person on the
map's ground: people authored partly buried, or on a roof, are easier in Lite than in VIVID 2. Fog is
scaled linearly with its density.

## The photo competition's tools

- `tools/export_photos.py` exports recorded VIVID 2 flights as a photo dataset: photos (thinned to one every
  12 m of flight), camera poses, depth, the map's ground model; for training flights the people's boxes and
  positions; for test flights a private answer file. Flight ids are salted hashes. `--usage` (a JSON file of
  scenario id to `Public` or `Private`) chooses each test flight's board, e.g. the hardest flights private;
  the rest are drawn with `--public-share`.
- `tools/photo_metric.py` is the competition's metric: average precision of reported ground positions,
  matched within 8 m.
- `src/vivid2/lite/photo_utils.py` puts a pixel on the ground (depth, or the ray down to the ground model) and
  merges sightings of one person across photos.
