# Tutorial: plan a search

This tutorial is for **Competition A**. For each mission you write a flight plan; VIVID 2 Lite flies it
and scores it. It goes from the plan format to a search that follows the terrain, avoids the
helicopters and searches the likely places first. The notebooks
[01 Your first flight](notebooks/01_first_flight.ipynb),
[02 What the camera sees](notebooks/02_camera_and_sensor.ipynb) and
[03 Planning a search](notebooks/03_coverage_planning.ipynb) go with it. Read
[Coordinates, heights and cameras](coordinates.md) first.

## A mission

![A demo mission, flown](../assets/course/demo_mission.png)

This demo mission (not from the competition) is on ForestFire. A mission gives you:

- **the search area** (`area_ne`), a polygon in north/east metres, and **the home pad** (`home_ne`),
  where the drone takes off;
- **the time limit** (`time_limit_s`) and **the number of missing people** (`n_people`);
- **no-fly areas** (`no_fly`): polygons the drone must keep out of at every height. In each one a
  helicopter hovers (`aircraft`): a crew working the fire, or a rescue. Nobody missing is inside them;
- **the geofence** (`geofence_ne`): the area and the home pad. The drone may go up to 20 m beyond it;
- **a prior** (`prior`): the probability that a person is in each 5 m cell, from the last known point and
  the map (trails, roads, the fire's edge, the debris). Its contours are purple above;
- **the conditions**: time of day, fog, the mean wind and the strength of the gusts.

The map's two rasters, the bare ground and the top surface (tree tops, roofs), show where the trees
are: green above. Where the people are is hidden in the test missions. The practice missions include
them, so you can score your ideas locally.

## The plan format

A plan is text. Entries are separated by `;` or new lines, and `#` starts a comment that runs to the end
of its line (on a one-line plan, everything after a `#` is ignored).

```
gains KP_POS KP_VEL KI_VEL KD_VEL          optional; default 1.0 2.0 0.2 0.0
wp N E ALT SPEED [TILT [PAN]]              fly to (N, E) at ALT, at SPEED m/s (0.5 to 15)
sp T N E ALT [VN VE VUP] [TILT PAN]        or: be at (N, E, ALT) at T s
```

- **ALT** is metres above the ground at the home pad, positive up (see [three kinds of height](coordinates.md#three-kinds-of-height)).
- **TILT** is the camera's angle below the horizon, −90 (straight down, the default) to 10. **PAN** is
  degrees to the right of the drone's heading. A waypoint's camera angles are used while the drone
  flies towards it.
- A plan uses `wp` or `sp` entries, not both, at most 5000 of them. Setpoint times start at 0 or
  later and grow by at least 0.2 s.
- `gains` sets the flight controller; see [the controller tutorial](control.md).

A first plan, by hand:

```
gains 1 2 0.2 0
wp 0 0 60 4                 # climb straight up over the pad to ALT 60
wp -100 50 60 8             # fly south-east at 8 m/s
wp -100 150 60 8 -45 0      # then east, the camera tilted 45° forward
```

**How Lite flies waypoints.** The drone starts hovering 1 m above the pad. A reference point (a
"carrot") moves along the straight lines between the waypoints at each leg's speed, and the controller
chases it. If the drone falls more than 2 + 0.6 × speed metres behind, the carrot waits. The drone
faces the way it flies and turns at most 90° a second. The plan is done when the drone is within 1 m of
the last waypoint and nearly still, or when the time runs out.

**Setpoints** give the reference directly: where the drone should be at each time, interpolated in
between, optionally with velocities. They let you shape smooth, fast trajectories; see
[the controller tutorial](control.md#smooth-trajectories-with-setpoints).

**Check plans before you submit.** `parse_plan(text)` raises a `PlanError` that says which entry is
wrong and why:

```python
lite.parse_plan("wp 0 0 60 20")
# PlanError: entry 1: speed 20 outside [0.5, 15] m/s
```

A plan the scorer cannot read fails the whole submission.

## The score

For each mission:

```
score = 100 × mean over the people of  found × (1 − 0.5 × t_found / T_limit)
        × 0.5 if the drone crashed (the flight ends there)
        − 2 per second in a no-fly area − 1 per second outside the geofence − 1 per second above 120 m
        (at least 0)
```

- A person is **found** at the second photo that shows them clearly: at least 80 pixels and enough
  contrast (VIVID 2's own visibility rule).
- **Time counts.** Found at 120 s of a 360 s mission, a person is worth 1 − 0.5 × 120/360 = 0.83; at
  the limit, 0.5; never found, 0. So search the likely places first.
- **A crash** is coming within 0.5 m of the ground, a tree top or roof, or a helicopter's keep-out
  cylinder. It halves the score of the people found so far, and nobody is found after it.
- The leaderboard is the mean over the test missions. A missing mission scores 0.

Lite is deterministic: the same plan always gets the same score. The gusts come from a seed that the
test missions don't show, so build plans that tolerate gusts rather than tuning to one.

## Step 1: the time budget

Before any clever idea, do the arithmetic. A lawnmower survey at a height h above the ground (or the
trees) covers lanes of width

```
swath   = 2 h tan(40°) × (1 − sidelap)        sidelap 0.2: 1.34 h
length  ≈ area / swath  (+ the turns and the flight out from the pad)
time    ≈ length / speed
```

The demo area is 269 × 287 m (7.7 ha) and the time limit is 360 s. Flown by the routed lawnmower (the
competition's baseline, with detours round the no-fly area), at a height above the tree tops:

| Above the trees | Swath | Speed | Plan done at | Found | Score |
|---|---|---|---|---|---|
| 70 m | 94 m | 8 m/s | 177 s | 0 of 4 | 0 |
| 50 m | 67 m | 8 m/s | 219 s | 2 of 4 | 40.5 |
| 40 m | 54 m | 8 m/s | 221 s | 3 of 4 | 63.4 |
| 40 m | 54 m | 6 m/s | 285 s | 4 of 4 | 80.7 |
| 30 m | 40 m | 8 m/s | 329 s | 4 of 4 | 80.7 |
| 20 m | 27 m | 8 m/s | time limit | 4 of 4 | 78.8 |

High and fast finishes early and sees nobody. Low and slow sees everyone, too late. The competition's
time limits are set so that a full lawnmower survey 40 m up at 8 m/s does not fit: the survey part gets
55 to 95 % of the time it would need (the least in the hard missions). A plan has to choose where to
look closely.

## What the camera can see

Whether a photo shows a person depends on four things (notebook 02 plots them).

**Range and pose.** A person covers about (A_top cos a + A_side sin a) × (f / r)² pixels, with f = 1144
px (see [the camera](coordinates.md#the-camera)). Straight down, the 80 px threshold is reached within
about 87 m for a lying person, 64 m sitting, 49 m waving and 43 m standing. A standing person seen from
straight above is only head and shoulders; seen at 45° from the vertical, the same person shows within
about 115 m. Oblique photos (TILT about −45) see standing people from much farther away, and under the
edge of the trees.

**Trees.** The light from a person to the camera is dimmed by exp(−μ × the metres of the line of sight
that pass through tree crowns). μ depends on the forest: 0.08 per metre on ForestFire's conifers (10 m
of crown leave 45 % of the pixels), 0.06 on Landslide, and about 0 on ForestTaiwan, whose thin birch
crowns on bare trunks hide almost nobody. Seen straight down, a person under a crown is behind the
whole crown; seen from the side, maybe behind its edge only, or behind nothing.

**Fog and light.** A person's contrast against the ground (median ΔE 22.8, lower at dawn and dusk) falls
as exp(−k × range) in fog, with k ≈ 0.0043 per metre in the missions' fog. It must stay at 6 or more:
a typical person is lost beyond about 300 m, but one in dark clothes on dark ground (ΔE 8) beyond about
70 m.

**Two photos.** A person must be visible in two photos, and the camera takes one every second. Looking
straight down from a height h, a spot stays in the photo for 1.26 h / speed seconds, so for two photos
you need about speed ≤ 0.6 h, and less where the person is visible in only part of the photo. Speed
and height are tied.

## Step 2: cover the area

The classic pattern is the **lawnmower** (boustrophedon): parallel lanes, joined at the ends.

- Run the lanes along the long side of the area, so there are fewer turns.
- Space the lanes by the swath at the height you fly; 10 to 20 % sidelap keeps gaps out.
- Clip the lanes to the polygon: don't fly the corners of its bounding box.
- Each turn costs time: the drone slows, overshoots, and the camera points away for a moment.

Other patterns are possible: an expanding square or spiral from the last known point (a standard
pattern in real search and rescue), sectors, or a route built from the prior (Step 5).

## Step 3: follow the terrain

The maps are mountains. A constant ALT is too high over the valleys and inside the hills.

- Choose a clearance over the **top surface** (`rasters.top_near(n, e, r)`: the highest tree top or
  roof within r metres), not over the bare ground: the trees are up to about 30 m tall.
- Convert to ALT: `ALT = home_down − (top_near(n, e, r) − clearance)`.
- Put waypoints every 10 to 20 m along each lane, so the height follows the ground between them.
- Take r generously (10 to 15 m). The drone is not exactly on the line: it overshoots corners and
  gusts push it about.
- The drone climbs at most 5 m/s and descends at most 3 m/s. Over steep ground at speed, it lags the
  plan's heights, so leave more margin going uphill.

## Step 4: no-fly areas and helicopters

In the course's missions every no-fly area is closed at every height, and a helicopter hovers in it.
Each second inside costs 2 points, and touching the helicopter's keep-out cylinder is a crash.

- Find the lane pieces that enter a no-fly area (grown by a margin of 10 to 15 m for overshoot and gusts),
  cut them out, and join the pieces by a detour round the area's corners.
- Keep the detour inside the geofence (+20 m): a second outside costs 1 point.
- Don't search inside the area: nobody missing is there.

On the demo mission a plain lawnmower that flew straight through the corridor found 3 people, one more than
the routed one at 50 m (someone lies just outside the corridor), but spent 20 s inside it: 40 points of
penalty, score 19.1 instead of 40.5.

## Step 5: use the prior

The prior (`m.prior`, one probability per 5 m cell, summing to 1 over the area) says where people are
likely: near the last known point, along trails and roads, at the fire's edge, in the debris. Because
a late find is worth less, order the search by it:

- **Order:** search the cells with the most probability first, then the rest.
- **Effort:** search the likely cells lower (a better chance of seeing someone) and the unlikely ones
  higher and faster.
- **An expected score** helps you compare plans before you fly them: for each cell, its probability ×
  the chance your plan sees a person there × (1 − 0.5 × the time it gets there / T_limit).

The prior is a probability, not a promise: some people are in unlikely places, and the hard missions put
more of them under trees.

## Step 6: test before you submit

- **Score on the practice missions.** They are drawn like the test missions (same maps, new places and
  conditions; the last two of each map are hard: dusk or fog, less time). `lite.evaluate(m, plan, rasters)`
  gives the score and its parts; `lite.fly` gives the whole flight, photo by photo.
- **Look at the flights.** Plot the track over the map and the height profile against the ground and
  tree tops (notebook 01). Most bugs are visible at a glance.
- **Check that each plan finishes.** `end_reason` is `plan_done`, `time_limit` or `crash`. A plan that
  runs out of time should do so on purpose, with its most useful part flown first.
- **Mind the split.** The public leaderboard uses about 30 % of the test missions; the final ranking uses
  the other 70 %, with more of the hard ones. A change that helps on the public board but not on the
  practice missions is probably noise.

Before each submission, check that:

- every plan parses (`lite.parse_plan`);
- no practice mission crashes or spends a second in a no-fly area or outside the geofence;
- the file has one row per test mission, `mission_id,plan`, written with pandas or Python's `csv`
  module so each plan is quoted correctly.

## Going further

- Plan the height per lane, or per cell, from the trees under it and the prior.
- Tilt the camera along the edges of the forest and along trails, where people are likely and trees
  hide them from above.
- In fog or at dusk, fly lower: contrast, not pixels, is then the limit.
- Use setpoints to fly faster on straight lanes and slower at the turns.
- For the fly-off, remember that VIVID 2 flies a Lite plan 1.1 to 1.25 times slower: a plan that needs
  more than about 75 % of the time limit in Lite may run out of time there.
