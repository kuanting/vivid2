# UAV course: start here

These pages are for students of a university course on UAV systems whose final project uses VIVID 2.
Anyone who wants to learn how a search drone is planned, flown and tested in simulation can follow them
too.

![A VIVID 2 search flight over a forest](../assets/films/forest.jpg)

## The project in one paragraph

In a forest, after a landslide or near a wildfire, a small drone searches for missing people. You plan its
flight and tune its controller, and a light flight simulator, **VIVID 2 Lite**, flies and scores your
plans. Next, you teach a detector to find people in the drone's photos and put them on the map; those
photos come from **VIVID 2**, the photo-realistic simulator built on Unreal Engine. In the end the best
projects fly in VIVID 2 itself: the plan, the detector and, if you write one, an agent that decides as
it flies.

| Part | What you do | Simulator | Where | Compute |
|---|---|---|---|---|
| Competition A: plan the search | Flight plans and controller gains | VIVID 2 Lite | [Kaggle](https://www.kaggle.com/competitions/115-1-uav-patrol-plan-the-search/) | CPU: a laptop or a Kaggle notebook |
| Competition B: find and locate | A detector, and a pixel-to-ground step | Photos rendered by VIVID 2 | Kaggle | Kaggle's free GPU |
| Fly-off | Your plan, your detector, your agent (optional) | VIVID 2 | In class, on the instructor's simulator | None of yours |

Your course page and the Kaggle competition pages give the dates, the rules and the grading. These
pages explain the ideas and the tools.

## Reading order

| Page | What you learn | Time |
|---|---|---|
| [The simulator framework](framework.md) | How VIVID 2 is built (Unreal Engine, Project AirSim, the VIVID 2 package) and how Lite stands in for it | 30 min |
| [Coordinates, heights and cameras](coordinates.md) | NED, the three kinds of height, the camera model, from a pixel to the ground | 30 min |
| [Tutorial: plan a search](planning.md) | Competition A: the plan format, the time budget, coverage, terrain, no-fly areas, the prior | 1 h, then practice |
| [Tutorial: the flight controller](control.md) | The quadrotor model, the cascaded controller, tuning, corners, smooth trajectories | 1 h, then practice |
| [Tutorial: find and locate](perception.md) | Competition B: small-object detection, locating, merging sightings, average precision | 1 h, then practice |
| [Tutorial: a closed-loop agent](agent.md) | The fly-off: VIVID 2's stack API, developing on Lite, from Lite to VIVID 2 | 1 h |
| [VIVID 2 Gz](gazebo.md) | Optional: your agent and your detector on rendered photos in Gazebo, on a CPU | 30 min, then practice |

## Notebooks

Each tutorial has notebooks you can run. They run top to bottom on a Kaggle CPU in a minute or two,
with the competition's data attached.

| Notebook | Topic | Data |
|---|---|---|
| [01 Your first flight](notebooks/01_first_flight.ipynb) | Load a mission, write a plan, fly it, read the result, write a submission | Competition A |
| [02 What the camera sees](notebooks/02_camera_and_sensor.ipynb) | Footprints, pixels on a person, trees and fog, "found in two photos" | Competition A |
| [03 Planning a search](notebooks/03_coverage_planning.ipynb) | Time budget, lawnmower, terrain following, no-fly detours, the prior | Competition A |
| [04 Control](notebooks/04_control_and_trajectories.ipynb) | Step responses, gain sweeps, gusts, corners, setpoint trajectories | Competition A |
| [05 From a pixel to the ground](notebooks/05_photos_to_ground.ipynb) | Poses, rays, depth, locating errors, merging, the metric | Competition B |
| [06 Your first agent](notebooks/06_first_agent.ipynb) | A closed-loop agent on Lite, step by step | Competition A, and the `vivid2` package |
| [07 Your agent in Gazebo](notebooks/07_agent_in_gazebo.ipynb) | The agent on rendered photos (VIVID 2 Gz), a real detector, Gz photos for training | Competition A; installs Gazebo (about 6 min) |

The competitions' own starter notebooks (on each competition's Code tab) make a first submission;
these notebooks explain the parts. Start with 01 and the planning starter.

**On Kaggle:** download the notebook from GitHub (the `course-lite` branch, folder `docs/course/notebooks`),
then in a new Kaggle notebook use *File → Import Notebook*, and attach the competition's data with
*Add Input*. The notebooks find the data under `/kaggle/input` by themselves.

**In Colab or on your own computer:** the first code cell of each notebook downloads the competition's data
from Kaggle with `kagglehub` (Colab has it; elsewhere `pip install kagglehub`). For that, join the
competition on Kaggle and create an API token there (*Settings → API*). In Colab, add the token as a secret
named `KAGGLE_API_TOKEN` (the key icon on the left); on your own computer, put it in the environment variable
`KAGGLE_API_TOKEN`, or save an older `kaggle.json` in `~/.kaggle`. To use a copy of the data you already
have, set `VIVID2_LITE_DATA` (Competition A) or `VIVID2_PHOTO_DATA` (Competition B) to its folder.

On your own computer you need Python 3.10 or later with numpy, pandas, matplotlib and Pillow. For notebook
06 and for the fly-off agent, also install the VIVID 2 package from the course branch:

```
pip install "vivid2 @ git+https://github.com/kuanting/vivid2@course-lite"
```

You never need Unreal Engine or a GPU of your own: Lite runs anywhere Python runs, and the photos for
Competition B are already rendered. To try your agent with your own detector on rendered photos before the
fly-off, use [VIVID 2 Gz](gazebo.md): the same missions in Gazebo, on a CPU (notebook 07).

## Where things are

- **Kaggle:** the data, the starter notebooks, the leaderboards, your submissions.
- **These pages:** the ideas and the tools, and the reference pages behind them:
  [VIVID 2 Lite](../lite.md) (the simulator's full description), [Scoring](../scoring.md) and
  [Search rules](../rules.md) (VIVID 2's own), [Architecture](../architecture.md).
- **The code:** [github.com/kuanting/vivid2](https://github.com/kuanting/vivid2), branch `course-lite`.
  Lite is one file, `src/vivid2/lite/core.py`: reading it is the surest way to know what the simulator
  does. Competition A's `vivid2_lite.py` is a copy of it.
