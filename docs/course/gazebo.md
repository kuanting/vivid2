# VIVID 2 Gz: your agent with real pixels, without a big GPU

VIVID 2 needs Unreal Engine and a strong GPU. VIVID 2 Lite runs anywhere, but its photos have no pixels:
a sensor model says who each photo shows. So on Lite you can't try **your own detector** in a closed
loop, where what it sees changes where the drone flies.

**VIVID 2 Gz** fills that gap. It flies the same missions as Lite (Competition A's practice missions) in
[Gazebo](https://gazebosim.org), the open-source robot simulator. The drone is a physical quadrotor, and
the photos are rendered: colour, depth and segmentation. Your agent's code is the same on Lite, on Gz and
on VIVID 2. It runs on an ordinary laptop, with no GPU needed.

![Two VIVID 2 Gz photos over ForestTaiwan](../assets/course/gz_forest.jpg)

*Two Gz photos over ForestTaiwan. Left: the forest at 17:00 from 35 m (practice mission P022). Right: a
hiker lying in a clearing, dressed for the contrast Lite gives them (22: a dull outfit), seen from 12 m
(P021, 09:00).*

Gz is a practice tool. It changes nothing about the grading: Competition A is scored on Lite,
Competition B on VIVID 2's photos, and the fly-off in VIVID 2. This first release has the **ForestTaiwan**
map; Landslide, Avalanche and ForestFire follow. (Their missions fly already, but drawn as a forest.)

## Lite, Gz and VIVID 2

| | VIVID 2 Lite | VIVID 2 Gz | VIVID 2 |
|---|---|---|---|
| World | Two rasters per map (ground, tree tops) | The same rasters as 3D meshes: terrain, trees from the tree tops, the trail | Unreal: every tree, rock, house and person |
| Drone | A point mass with a cascaded PID controller | Gazebo's quadrotor (4 rotors, rigid body) with its velocity controller, and a position loop in Python | Project AirSim's quadrotor and simple_flight |
| Photos | None: a sensor model | Rendered: RGB, depth, segmentation (ground truth only), at 1920 × 1440 | Rendered by Unreal: photo-realistic |
| Gimbal, zoom | Tilt, pan; no zoom | Tilt, pan, zoom to 8× (80° to 10°) | Tilt, pan, zoom to 8× |
| People | Points with a pose and a contrast | Low-poly 3D people in Lite's five poses, dressed for Lite's contrast | Scanned and modelled people |
| Finding people | A stand-in detector from the sensor model | **Your detector** on the pixels | Your detector on the pixels |
| Crash, airspace, score | Lite's rules | Lite's rules, on the drone's real track | VIVID 2's |
| Time | Mission time; a photo costs 0.25 s | The same (the simulator waits for each photo) | The same |
| Cost of a 600 s mission | About a second | 2 to 10 minutes on CPU cores alone (no GPU) | Minutes on a GPU |

What Gz leaves out: its trees are simple (a trunk and a few leaf clumps; nobody can hide in a bush); the
people are low-poly (about 700 triangles, made by `vivid2.gz.people`); there is no smoke or fire; fog is
added to each photo from its depth (Lite's fog model); there is no navigation camera, only the gimbal's
camera ("Payload"). Gz's photos look simpler than VIVID 2's, so a detector trained on Competition B's
photos may find fewer people in Gz. You can fine-tune it on Gz photos (below).

## Install

Gz runs Gazebo Harmonic. The install script puts Gazebo, its Python bindings and `vivid2` in their own
environment (about 3 GB), with no administrator rights needed. At the end it runs `vivid2 gz check`,
which renders a small map and tells you how fast your machine is.

| Your computer | How |
|---|---|
| **Windows 11** | In WSL2 (Ubuntu): `wsl --install -d Ubuntu-24.04` in PowerShell once, then in Ubuntu the Linux steps |
| **Ubuntu 22.04 or 24.04** | The Linux steps |
| **macOS** | Docker (below). The install script also runs on macOS, but this is untested |
| **Anything with Docker** | Docker (below) |
| **Kaggle or Colab** | The first cell of notebook 07 (on Kaggle, turn the notebook's Internet on) |

**Linux (and WSL2):**

```
git clone -b course-lite https://github.com/kuanting/vivid2 && cd vivid2
bash tools/gz/install.sh
```

Then run Python in the environment:

```
~/.local/bin/micromamba run -n vivid2gz python my_agent.py
```

or activate it once per shell: `eval "$(~/.local/bin/micromamba shell hook -s bash)"`, then
`micromamba activate vivid2gz`.

**Docker:** build the image once (about 10 minutes), then run your code in it:

```
docker build -t vivid2-gz -f docker/gz/Dockerfile .
docker run --rm -it -v "$PWD":/work vivid2-gz vivid2 gz check
docker run --rm -it -v "$PWD":/work vivid2-gz python my_agent.py
```

On a Mac with Apple Silicon the image builds natively for arm64.

## Your first flight

You need Competition A's data folder (the practice missions and the maps). The first time a map is used,
its Gazebo world is built from its rasters into `gz_worlds/`, which takes about a minute.

```python
import json
from vivid2.gz import GzWorld
from vivid2.lite.context import run_agent
from vivid2.lite.core import Mission, Rasters

DATA = "data"  # Competition A's data folder
missions = [Mission.from_dict(d) for d in json.load(open(f"{DATA}/train/missions.json"))]
mission = next(m for m in missions if m.map == "ForestTaiwan")
rasters = Rasters.load(f"{DATA}/maps/{mission.map}.npz")

with GzWorld(mission, rasters, maps_dir="gz_worlds", keep_photos=True) as world:
    result = run_agent(MyAgent(perception=my_detector), world)   # your agent, as on Lite
    world.save_run("gz_runs/" + mission.id)                       # logs, photos, the score
print(result)
```

Everything you know from [the agent tutorial](agent.md) and notebook 06 works unchanged:
`ctx.controller`, `ctx.get_frame()`, `ctx.point_camera()`, `ctx.report_target()`, the clock. What is new is
that `frame.rgb` is a real image (BGR, like OpenCV) and `frame.depth` a real depth image (metres along the
camera's axis), so `geolocate` from the reference agents works as in VIVID 2.

From the command line, `vivid2 gz fly` flies **the files you hand in for the fly-off**: your `my_agent.py`
(`make_agent(plan_text, perception)`), your plans and your detector:

```
vivid2 gz fly --data data --mission P019 P020 P021 --agent my_agent.py --plans my_plans.csv --onnx best.onnx --lite
```

| Option | What it does |
|---|---|
| `--agent my_agent.py` | Your agent file, called as the fly-off calls it. Also `--agent survey`: a built-in lawnmower that takes a photo a second and finds nobody (for training photos), or `--agent module:factory` with `factory(world)` |
| `--plans my_plans.csv` | Your plans (`mission_id,plan`, as for the fly-off). Without it, Competition A's baseline lawnmower |
| `--onnx best.onnx` | Your detector (or `yolox-s`, VIVID 2's COCO-trained baseline). Without it, a **stand-in detector**: Lite's sensor model, applied to who is really in each rendered photo. It tests your agent's logic in Gz's world, not a detector |
| `--lite` | Also fly each mission on Lite, to compare |
| `--save-photos` | Keep every photo with the run |
| `--size 960x720` | Smaller photos, faster (default 1920x1440, VIVID 2's) |

Also `vivid2 gz check` (is Gazebo there, does it render, how fast is this machine) and
`vivid2 gz build data/maps/ForestTaiwan.npz` (build a map's world now; otherwise it is built on first use).

Notebook [07 Your agent in Gazebo](notebooks/07_agent_in_gazebo.ipynb) does all this step by step: an agent
with the stand-in detector on Gz and Lite, its photos and what was in them, the same agent with YOLOX-s, and
Gz photos as training data.

### A video of a flight

`tools/gz/demo_video.py` (in the repository you cloned) flies one mission like `vivid2 gz fly`, with the same
`--agent`, `--plans`, `--onnx`, `--size` and `--renderer` options, and films it: a chase camera behind the
drone, the drone's latest photo with who is really in it, a map of the search, and each person found, zoomed in
from the agent's best photo of them. The video plays at 5 times mission speed and ends with the score, next to
the same agent's score on Lite.

```
python tools/gz/demo_video.py --data data --mission P019 --agent my_agent.py --plans my_plans.csv --out P019.mp4
```

Filming doesn't change the flight (P019 scores the same with and without it), but the chase camera renders
five frames for each second of the mission, so it takes several times as long: P019 took 4.3 minutes instead
of 34 seconds (960x720 photos, 24 CPU threads). Add `--max-t 60` to stop the mission after a minute, for a
quick look.

## How it works

`GzWorld` is a `LiteWorld` (`vivid2.lite.context`) with three parts replaced:

- **The drone.** Gazebo simulates a 1.5 kg quadrotor: four rotors, each with a motor model, and Gazebo's
  velocity controller (attitude and rates inside). Every 0.02 s, VIVID 2's path follower gives a position
  and a velocity on your path. A position loop in Python (proportional, with a small integral term) turns
  them into a velocity command. Gazebo runs four 5 ms physics steps, and the drone's measured pose goes
  into Lite's bookkeeping: the track, the airspace seconds and the crash check. Wind and gusts are Lite's,
  pushing the drone.
- **The photos.** The gimbal is a camera rig that follows the drone, perfectly stabilised: it is placed at
  the drone's position with the gimbal's tilt, pan and the drone's heading. A photo is taken in lockstep,
  as in VIVID 2: the cameras are triggered, the simulation runs 0.25 s (the drone flies on), and the images
  are read. Zoom uses the camera with the nearest wider field of view (80°, 40°, 20° or 10°), cropped.
- **The ground truth.** The segmentation camera labels each person's pixels. A person is *visible* in a
  photo with at least 80 pixels (at 1920 × 1440) and a contrast of 6 against the ground around them,
  VIVID 2's rule. Your agent never sees this. It is in the run's `frames.jsonl`, for you afterwards.
- **The people and the light.** Lite gives each person a contrast: how different their colours are from
  the ground around them (CIELAB ΔE, VIVID 2's measure), from 8 (camouflaged) to 60 (a red jacket). In Gz
  each person is dressed for it: their jacket and trousers are mixed towards the colour of the ground
  under them until the contrast is about Lite's. Measured in Gz's photos from 40 and 60 m, it comes out
  at 0.9 to 1.0 times Lite's (median; the middle half of the people 0.75 to 1.3 times: it varies with sun
  and shade), and at most about 45.
  The camera's exposure follows the sun, like VIVID 2's auto exposure: a photo at 17:00 is as bright as
  one at noon, with longer shadows and warmer light.

The world itself is built from Lite's rasters (`vivid2.gz.worldgen`): the ground mesh comes from the bare
ground, 100 m tiles at 1 m. Trees stand where the top surface has its local maxima, with the crown's
height and radius measured from the canopy around them. One tree in eight is a conifer, as in
ForestTaiwan. For a mission, only the tiles within 150 m of the geofence are loaded. Trees are not solid
in Gazebo: the crash check is Lite's, against the rasters, so a crash happens where it would on Lite.

How close is Gz to Lite? The course's agent starter (`my_agent.py`, with the stand-in detector and the
baseline plans) scores 62.3 on average over the six ForestTaiwan practice missions on Gz, and 69.6 on Lite.
It finds 19 of the 20 people on Gz and all 20 on Lite. Four missions score within 5 points of Lite. The
difference is mostly one hiker under a tall crown: Lite's sensor model treats ForestTaiwan's thin crowns
as see-through, while Gz's crowns hide much of a person below them from straight above (a side view finds
them). Along a path, the Gz drone keeps Lite's pace (its tracks are within 0.5 m of Lite's, median); its
take-off takes about 5 s longer.

## Speed

Gazebo renders on the CPU (Mesa's software renderer), so the number of cores matters most. Measured on
practice mission P021 (ForestTaiwan): the built-in survey agent, 350 s of mission time, 249 photos, on a
desktop CPU limited to 2, 4 or all of its 24 threads:

| CPU threads | Photos 960 × 720 | Photos 1920 × 1440 |
|---|---|---|
| 2 | 1.6 min | 2.9 min |
| 4 | 1.1 min | 1.9 min |
| 24 | 1.0 min | 1.5 min |

A laptop's cores are slower than these: count on up to twice as long. A 600 s mission takes about 1.7
times as long as P021. `vivid2 gz check` measures your machine and estimates a 600 s mission.

Smaller photos are faster: `GzWorld(..., camera=Camera(width=960, height=720))`. The 80-pixel rule scales
with the photo's area. Flying between photos is cheap: about 30 times
faster than real time. On WSL2, Gazebo renders on the CPU by default. `renderer="gpu"` uses the GPU through
Windows (Direct3D 12). That is fast on an NVIDIA GPU, but on some integrated GPUs it is slower than the
CPU: `vivid2 gz check --renderer gpu` tells you.

## Fine-tuning a detector on Gz photos

A detector trained only on everyday photos (COCO) is weak from the air, in Gz as in VIVID 2. On P021,
the repository's YOLOX-s baseline found a crouching hiker seen from the side (score 0.8 to 0.9). It found
none of the people seen from straight above, nor anyone lying down, even from 25 m, where they cover about
a thousand pixels. YOLOX-s does the same on VIVID 2's photos. So train on aerial photos of people:
Competition B's, and Gz's own.

`vivid2 gz fly --save-photos` (or `GzWorld(..., keep_photos=True)` and `world.save_run(dir)`) writes every
photo as `photos/00001.jpg` with `frames.jsonl`. For each photo, `frames.jsonl` holds the camera's pose and,
for every person, their visible pixels, box (`bbox_vis`, in pixels) and contrast. Notebook 07 turns a run
into Competition B's format (`images/<flight>/<NNNN>.jpg` and `boxes.csv`), so your Competition B training
code reads Gz photos as they are. For a training set, fly the survey agent over several practice missions
(`--agent survey --save-photos`), and train on Gz's photos together with Competition B's, not instead of
them: check on Competition B's validation folds that your detector does not get worse there.

## Troubleshooting

| Problem | What to do |
|---|---|
| `GazeboMissing` | Run Python in the environment (`micromamba run -n vivid2gz ...` or `micromamba activate vivid2gz`) |
| Kaggle: the install cell fails to download | Turn the notebook's Internet on (Settings, Internet) |
| The photos are black | The renderer failed: try `renderer="cpu"`; in Docker on a Mac, give Docker 8 GB of memory |
| Slow | Smaller photos; `renderer="cpu"` with all cores; close other programs. A photo every 2 s halves the rendering |
| "this Gazebo world is closed" | One `GzWorld` is open at a time in a Python process: opening a new one closes the old one |
| `libEGL warning: ... software rendering` | Harmless |
| Streaky shadows on the ground late in the day | Gazebo's shadow maps are coarse, and a low sun stretches them. VIVID 2's photos don't have this |
