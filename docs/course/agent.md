# Tutorial: a closed-loop agent

A plan is decided before take-off. A **closed-loop agent** decides as it flies: it sees a possible person,
flies closer to make sure, reports, and goes back to its search. In the fly-off, an agent can fly your
plan with your detector and make these decisions in VIVID 2. This tutorial explains VIVID 2's stack API,
how to develop an agent on Lite, and what changes in VIVID 2. Notebook
[06 Your first agent](notebooks/06_first_agent.ipynb) builds one step by step; the competition's agent
starter notebook is the next step after it.

## Plan, sense, decide, act

A search agent runs a loop:

1. **Act:** keep flying the search path.
2. **Sense:** take a photo; run the detector on it.
3. **Decide:** for each detection: report it? ignore it? go and look closer? Is there time?
4. Back to 1, or follow a new path: to a closer look, then back where the search left off.

Each decision has a price. A report of nobody costs 10 points. A closer look costs mission time, and
every person found later is worth less. A missed person costs 100 / (number of people). Good agents
weigh these.

## The stack API

An agent is a class with an async `run(ctx)` method (`vivid2.stack.base.Agent`). The runner calls it once
per mission, with a `MissionContext` (`ctx`):

| | What it gives |
|---|---|
| `ctx.mission` | The brief (`MissionSpec`): `search_polygon_ne`, `start_ned`, `ground_down_m` (the home pad's ground), `timeout_s`, `expected_targets`, `no_fly_zones`, `camera`, and `terrain`: a coarse bare-ground model (20 m cells, no trees; `terrain.down_at(n, e)`) |
| `ctx.controller` | `takeoff(down)`, `fly_path(waypoints, speed, heading="travel")` (returns at once), `path_done()`, `goto(ned, speed)` (waits until there), `turn_to(yaw)`, `hover()` |
| `await ctx.get_frame()` | A photo (`Frame`): `rgb`, `depth` (VIVID 2 only), `cam_pos`, `cam_q`, `fov_deg`, `frame_id`, `t_ns` |
| `await ctx.point_camera(tilt_deg, pan_deg, fov_deg)` | Move the gimbal; zoom from 80° down to 8° |
| `ctx.pose()` | The drone's position (NED) and attitude (a quaternion) |
| `ctx.report_target(TargetReport(...))` | Report a person: position (NED), confidence, and the photo that shows them (`frame_id`, `t_ns`) |
| `await ctx.sleep(s)`, `ctx.elapsed_s()`, `ctx.should_stop()` | The mission clock, and whether the mission is over |
| `await ctx.think(fn, ...)` | Run your own computation (a detector) the way VIVID 2 charges it: in mission time |

**Mission time moves only when the agent waits for it**: in `ctx.sleep`, a `goto`, a photo (0.25 s), a
gimbal move (60° a second), and `ctx.think`. Pace your loop with `ctx.sleep` and `ctx.elapsed_s`, never
with `time.sleep` or `asyncio.sleep`: VIVID 2 pauses the simulator while it takes each photo, so wall time
and mission time differ, by an amount that depends on the machine.

## A minimal agent

This agent flies a list of waypoints, takes a photo every second, and reports every detection it is sure
of, once per 15 m:

```python
import math
from vivid2.stack.base import Agent, TargetReport
from vivid2.stack.reference.agents import geolocate


class SimpleAgent(Agent):
    """Fly a list of waypoints (n, e, ALT), take a photo every second, report what the detector is sure of."""
    name = "simple"

    def __init__(self, waypoints, speed, perception, report_at=0.6):
        self.waypoints, self.speed = waypoints, speed
        self.perception, self.report_at = perception, report_at

    async def run(self, ctx):
        m = ctx.mission
        path = [[n, e, m.ground_down_m - alt] for n, e, alt in self.waypoints]   # ALT -> NED down
        await ctx.controller.takeoff(path[0][2])
        await ctx.controller.fly_path(path, self.speed, heading="travel")       # returns at once
        reported = []
        while not ctx.should_stop() and not ctx.controller.path_done():
            t0 = ctx.elapsed_s()
            frame = await ctx.get_frame()                                       # 0.25 s of mission time
            if frame is not None:
                for d in await ctx.think(self.perception.detect, frame):        # thinking takes time too
                    if d.score < self.report_at:
                        continue
                    p = geolocate(frame, *d.center, m.ground_down_m, m.terrain)  # pixel -> NED
                    if p is None or any(math.hypot(p[0] - q[0], p[1] - q[1]) < 15 for q in reported):
                        continue
                    reported.append(p)
                    ctx.report_target(TargetReport(ned=p, confidence=d.score, source=self.name,
                                                   frame_id=frame.frame_id, t_ns=frame.t_ns))
            await ctx.sleep(max(0.0, 1.0 - (ctx.elapsed_s() - t0)))             # one photo a second
```

`geolocate` puts a pixel on the ground: with the photo's depth where there is one (VIVID 2), else by
following the pixel's ray down to the coarse terrain (Lite).

## Developing on Lite

`vivid2.lite.context` runs the same agent on a Lite mission:

```python
from vivid2.lite.core import parse_plan
from vivid2.lite.context import LiteWorld, run_agent

world = LiteWorld(mission, rasters)                       # a practice mission and its map
waypoints = [(n, e, alt) for n, e, alt, *_ in parse_plan(my_plan_text).points]
agent = SimpleAgent(waypoints, 6.0, world.sensor_perception())
print(run_agent(agent, world))                            # score, found, false_alarms, end_reason, ...
```

On the first four practice missions this agent scored 88, 73, 87 and 77: it found all 12 people and made no
false alarm. `run_agent` works in a notebook too.

What is the same in Lite as in VIVID 2: the `MissionContext`, the clock rules, the photo's cost, the
gimbal, the reports and how they are scored. What is not:

| | Lite | VIVID 2 |
|---|---|---|
| Photos | No pixels | Rendered colour and depth |
| Detector | `world.sensor_perception()`: a stand-in built on the sensor model. A person is detected with a probability that rises with their size in pixels (even odds at 80 px) and falls in low contrast; scores are noisy; about 2 % of photos have a false detection, mostly with a low score | Your ONNX detector from Competition B, run on the photo |
| Locating | The coarse terrain only (no depth): errors grow with the slope and the view angle | The photo's depth |
| Controller | Lite's drone with the default gains | Project AirSim's controller |
| Thinking | A fixed 0.1 s per `ctx.think` | The real time your detector takes |
| Time | | A plan takes 1.1 to 1.25 times its Lite time; a closer look took about 18 s in our tests |

So tune your *decisions* on Lite (thresholds, when a look is worth it, how to resume), not the details
of your detector, and leave time margins for VIVID 2.

## Scoring

An agent is scored by VIVID 2's mission score: each person reported within 10 m counts
1 − 0.5 × t_report / T_limit (the time of the report, not of the photo), averaged over the people, times
100, minus 10 points per false alarm. A report must cite a photo this drone took. On Lite a crash halves
the score, and no-fly, geofence and height-ceiling seconds cost what they cost in Competition A; in the
fly-off every second in the helicopter's no-fly area costs 2 points. The mission ends when everyone has
been reported, at the time limit, after a crash, or when `run` returns.

## Closer looks

A detection with a middling score is worth a second look: fly over the spot, come down, take a few
photos, report if most of them show a person there, then go back to the search.

- **When.** Only if the time left covers the look and the rest of the search, at VIVID 2's pace.
- **How low.** Lower photos see more, but your agent does not get the tree map: `ctx.mission.terrain` is
  the bare ground only. Use the heights in your plan (made with Lite's 1 m rasters) as safe heights, and in
  VIVID 2 look at the photo's depth: it shows what is below you.
- **Where to come back.** To where the search left off, not to the nearest point of the path: a lawnmower
  passes close to its own later lanes, and rejoining there skips the lanes in between.
- **Don't look twice.** Remember the spots you have reported or dismissed.

The agent starter notebook on Kaggle has all of this, as a template: `make_agent(plan_text, perception)` in
`my_agent.py` builds the agent for one fly-off mission from your plan for it and your detector.

## From Lite to VIVID 2

In the fly-off your `my_agent.py` runs on the instructor's computer, in VIVID 2, with your detector. Before
you hand it in:

- run it on every practice mission on Lite, with `world.sensor_perception()` and with a few false alarms
  more than the default (`world.sensor_perception(false_alarms_per_photo=0.05)`), and read the logs
  (`world.logs`) of the worst runs;
- check it never crashes and never enters a no-fly area, even after a closer look;
- keep it to the stack API above and to VIVID 2's [search rules](../rules.md): in particular, it may not
  read the simulator's ground truth or the run's records;
- make sure it ends: a mission that ends at the time limit is fine, an agent that never returns is not.
