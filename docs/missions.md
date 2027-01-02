# Mission catalog

**Environments and maps.** The leaderboards and these pages name *environments*: **ForestSAR**,
**WildFire**, **Landslide** and **Avalanche**. Each has one or more *maps*, the Unreal levels a
scenario names in `scene.map`, and more maps will join each environment:

| Environment | Missions | Maps |
|---|---|---|
| **ForestSAR** | `forest_sar` | `ForestTaiwan` (a Taiwan mountain forest with a trail; `forest_sar_v0.2` on), `ForestSAR` (the first map, a birch forest; `forest_sar_v0.1` and the team scenarios) and its canopy variants `ForestSAR_Open` and `ForestSAR_Dense` |
| **WildFire** | `wildfire_sar` | `ForestFire` (ForestSAR's terrain after a forest fire, with a burning front) |
| **Landslide** | `landslide_sar` | `Landslide` (and `LandslideBefore`, the same slope before the slide) |
| **Avalanche** | `avalanche_sar` | `Avalanche`, `AvalancheWinter` |

A map keeps its level name once runs use it (a run records the map it flew), so a map's name
can be narrower than its environment's.

## Forest S&R: missing hiker (`mission: forest_sar`, the ForestSAR environment)

The drone gets a text brief and a search polygon. It must find every missing
person and report each one's position.
- **With a link to the control team** (the default, scenario
  `comms.control_link`): the mission is over as soon as everyone has been
  found. The drone doesn't need to fly home
  ([architecture.md](architecture.md#design-rules)).
- **Without a link** (`comms.control_link: false`): the drone must also fly
  home and land.

- **Success:** every target reported within `success.localization_tolerance_m`.
- **Mission score:** for each target, 1 − 0.5 × (time-to-find / timeout) if
  found, otherwise 0. The mean over targets is multiplied by 100, then 10
  points are subtracted per false alarm.
- **Variation axes:** target jitter (seeded), fog, time of day, wind, canopy
  density (`ForestSAR_Open` / `ForestSAR` / `ForestSAR_Dense`) and decoys.

| Scenario | Map | Targets | Sweep |
|---|---|---|---|
| `blocks_hiker_01` | Blocks | 1 proxy | 3 seeds |
| `blocks_hiker_02` | Blocks | 2 proxies | fog × time × 2 seeds |
| `forest_hiker_01` | ForestSAR | 1 hiker, red jacket, lying; 4 decoys | 5 seeds |
| `forest_hiker_02` | ForestSAR | 2 hikers at dusk; 5 decoys | fog 0 / 0.02 / 0.05 × 3 seeds |
| `forest_fog_01` | ForestSAR | 1 hiker in dense fog at midday; 3 decoys | fog 0.2 / 0.4 × 3 seeds |
| `forest_clearing_01` | ForestSAR | 2 hikers in small clearings at dusk; 3 decoys | fog 0 / 0.02 / 0.05 × 3 seeds |
| `forest_trail_01` | ForestTaiwan | 3 lost hikers: one waving in bamboo, one in green crouching at a crown's edge, one standing in a clearing; 3 decoys | clear at 10:30 / fog 0.05 at 14:30 |
| `forest_trail_02` | ForestTaiwan | 3 hikers after a fall: two on a steep slope (one collapsed, one lying injured), one waving from the trail; 3 decoys | clear at 09:00 / fog 0.03 at 15:30 |
| `forest_trail_03` | ForestTaiwan | `forest_trail_01` with the one in green lying hurt on their side and the one in the clearing sitting on the ground | as `forest_trail_01` |
| `forest_team_01` (`scenarios/forest_team/`) | ForestSAR | 4 hikers scattered over 650 × 550 m at dusk, light fog; 6 decoys | team of 1 / 2 / 4 drones × 3 seeds ([teams.md](teams.md)) |

### Campaigns

- **`forest_sar_v0.1`:** the single-drone ForestSAR scenarios (`forest_clearing_01`,
  `forest_fog_01`, `forest_hiker_01` to `_03`), 33 runs. It lists its files one by
  one, so new scenarios in the folder don't join it.
- **`forest_sar_v0.2`** (2026-11-30): usual mountain rescues in Taiwan, on the
  map `ForestTaiwan`. Each of its two scenarios is flown on a clear morning and a foggy
  afternoon (4 runs).
- **`forest_sar_v0.3`** (2026-12-07): `forest_trail_03` and `forest_trail_02` (4 runs).
  `forest_trail_03` is `forest_trail_01` with two people in new poses (Morbid Motions):
  Hiker2 lies hurt on their side where `_01` has the template's crouch, which looked
  odd, and Hiker3 sits in the clearing instead of standing. `_01` stays unchanged, so
  its saved runs stay valid.

**Why these two.** In 2025, 531 mountain rescue reports in Taiwan involved 727
people. The main causes included getting lost (38.6 %), injuries (19.4 %) and
falls into valleys (8.1 %), according to National Fire Agency figures cited by the
Control Yuan ([CNA via UDN, 17 July 2026](https://udn.com/news/story/7314/9634350),
in Chinese). The article doesn't say what the percentages are shares of.
`forest_trail_01` is a party that got lost, and `forest_trail_02` a fall below a
trail.

**Checks (2026-11-30, in the editor).** Each scenario was flown in both lights.
- **Visibility:** in a survey, `tools/check_targets.py` passes all three people in
  all four runs: 196-647 px (160 needed), feet on the ground. 0 of 644
  near-straight-down frames have holes.
- **Reference agent:** `coverage_gt` finds everyone in all four runs, with 0
  collisions and 0 false alarms.
- **Fog** lowers contrast most in the shade. In placement tests with fog 0.1 in
  the forest, none of the three green jackets reached contrast 6 (ΔE), so it has
  0.05. The slope is in shade at 15:30 and has 0.03: at 0.05, Hiker2 passed on a
  single photo. Hiker2 still has the thinnest margin: in fog, 5 of the 7 photos
  over 160 px reach contrast 6, all from one survey line.
- **Low flight:** by `tools/dip_reach.py`, Hiker3 in each scenario is 7-8 m from a
  spot where `--dip on` could descend. Everyone else is 13-33 m from one.
- **From the side:** straight-down photos and `check_targets` can't show someone
  stuck in a rock or a leg hanging over a slope. Close-ups did, and the people
  were moved or tilted.

### Challenge: fly low in the woods

Dense fog is not a defect of the benchmark; it is the case it is built for.
Real searches happen in fog, and a drone surveying from above the canopy
cannot see the ground. Finding people then means flying low, among the trees.
VIVID 2 is set up to reward stacks that can do that autonomously:

- **The fog is real.** At dusk the fog lies on the ground. With fog 0.05 the
  ground is washed out from 55 m and a hiker barely shows, while from 12 m the
  ground is clear. Fog 0.02 is in between. At midday the fog is thinner near
  the ground: even fog 0.4 (the densest the simulator makes) only hazes it from
  55 m, and a red jacket still shows.
- **People blend in.** At dusk a yellow jacket among yellow birch crowns, or a
  blue hoodie beside a fallen log, is hard to pick out even in clear air. From
  55 m a person is only 100–250 pixels of a 1920 × 1440 image.
- **The trees are solid.** Every tree has collision for its trunk and crown (24
  convex hulls per tree mesh). Below the crowns, about 4–6 m up, and between
  the trunks there is open space. Rocks, stumps and fallen logs collide too;
  grass, ferns and shrubs do not. Crowns reach about 30 m.
- **Flying low is allowed.** Every scenario sets `min_agl_m` to 0.5 m: a stack may
  fly that low, and only hitting something counts against it (each second below
  0.5 m costs safety points). `search_area.altitude_m` is only a suggestion: the
  reference agents fly it and mostly fail in dense fog. Their closer looks and dips
  keep their own floor of 8 m above the ground (`LOOK_MIN_AGL_M`); lower looks
  would cost them more time than they gain.
- **Hitting things is expensive.** Every tree, rock or log strike counts as a
  collision: the safety score drops to 0 and the overall score is capped at 25.
- **The sensors are there.**
  - **Payload camera:** the scored search camera, on a gimbal. `ctx.point_camera` tilts it from
    straight down to just above the horizon, pans it around the drone and zooms it, for example
    to look across a clearing from low down.
  - **`Front` camera:** a forward camera (RGB + depth, 640 × 480, 90° FOV, pitched 10° down;
    `await ctx.get_frame("Front")`), recorded but never scored. Turn the drone, or fly with
    `heading="travel"`, to point it.
  - An IMU, GPS, a barometer and a magnetometer.
  The stack gets a coarse terrain model, never the tree positions.
  - **The depth images are ideal for now:** exact to 65.5 m, without noise, and unaffected by
    fog and smoke ([Architecture](architecture.md#cameras)). Realistic stereo and LiDAR depth
    will come in a future campaign version.

Things a capable stack might do: plan a terrain-following route through
clearings, avoid trunks and crowns with the forward depth camera, drop below
the canopy to inspect a spot, and weigh time and energy against coverage.

**The reference low-flight baseline** (`--dip on`, any reference agent) does the
simplest safe version of this, to show the fog scenarios can be solved:

1. During the high survey it maps the highest surface in every 2 m cell from
   the nadir depth image. Depth is not affected by fog. It stores this as
   height above the coarse terrain model (`ctx.mission.terrain`).
2. After the survey it flies to the clearings it found, nearest first, while
   time and energy allow, skipping the launch clearing.
3. It descends vertically into each to about 12 m above the ground. It goes
   down in 10 m steps, re-checking the clearing with each closer depth image.
4. It looks three times from the bottom, and reports only what a majority of
   those looks agree on. Then it climbs back.
5. A guard climbs when the mapped canopy or ground ahead comes within 10 m of
   the flight level.

It never flies under the canopy or between trunks. From 12 m its camera sees
about 20 × 15 m of ground, so it only finds people in or right next to a
clearing at least 6 m in radius. People under the crowns, and spots too narrow
to descend into vertically, are left for capable stacks. That is the headroom
the benchmark measures.

On ForestSAR about 37 % of the ground is open, but a dip can see only about
15 % of a search area. On `ForestSAR_Open` it is 73 % and 62 %; on
`ForestSAR_Dense` 4 % of the ground is open and nothing outside the launch
clearing is wide enough to descend into, so the baseline does not dip at all.
`forest_clearing_01` puts its hikers inside clearings a dip reaches; the other
forest scenarios put them under crown edges, out of its reach. To place targets either way, record a survey with `--dip on
--frame-bank rgbd` and run `python tools/dip_reach.py <run dir>`.

**Visible means visible in the image, fog included.** Segmentation ground
truth is geometry only: fog does not touch it. So the runner also measures each
target's colour contrast against the ground around it in the rendered frame
(CIELAB ΔE, recorded as `contrast` in `frames.jsonl`). A target washed out by
fog, below `MIN_CONTRAST` (ΔE 6, in `src/vivid2/sim/segmentation.py`), is
don't-care in the perception and reasoning scores: missing it is not an error,
and reporting it earns nothing. Measured on 2026-11-03 (`forest_clearing_01`,
`forest_hiker_02`, `forest_fog_01`; medians per hiker, then the range):

| Condition | Camera | Hiker contrast (ΔE) | Don't-care at ΔE 6 |
|---|---|---|---|
| Dusk, clear air (including camouflaged hikers) | 55 m | 22–32 (12–41) | 0 % |
| Dusk, fog 0.02 | 55 m | 12–32 (8–38) | 0 % |
| Noon, fog 0.2 | 55 m | 10 (9–11) | 0 % |
| Dusk, fog 0.05 | 55 m | 7–16 (5–30) | 17 % |
| Dusk, fog 0.05 | 12 m (a dip) | 20–26 (13–27) | 0 % |
| Noon, fog 0.4 | 55 m | 5 (4–10) | 57 % |

Camouflage is not fog: a yellow jacket among yellow birch crowns stands well
above the threshold, so missing it still counts. The oracle `coverage_gt` uses
the same rule, so it does not see through fog either. It is perfect perception
of the rendered frames, not of the scene. The contrast of every target is kept
in `frames.jsonl`, so a different threshold can be applied to finished runs
with `vivid2 rescore`.

## Wildfire S&R (`mission: wildfire_sar`, the WildFire environment)

Find people caught by a forest fire while keeping out of the fire's no-fly
area, and (from `wildfire_v0.3`) map the fire. Scenarios run on the WildFire
environment's map `ForestFire` (ForestSAR's terrain with its east side
burnt; see [environments.md](environments.md#wildfire-map-forestfire-phase-2)), for example
`scenarios/wildfire/wildfire_hiker_01.jsonc` (campaign `wildfire_v0.1`). Campaign
`wildfire_v0.2` has the harder `wildfire_hiker_02` (smoke haze, a crew in light
grey under charred crowns and inside the no-fly area, decoys) and
`wildfire_hiker_03` (`wildfire_hiker_01` with its hiker in the burnt area where
a survey sees them; see [environments.md](environments.md#wildfire-map-forestfire-phase-2)).
Campaign `wildfire_v0.3` (2026-12-08) flies `wildfire_hiker_04` and `_05`:
`wildfire_hiker_03` and `_02` with the fire-mapping task below (same people,
fires, lights and seeds, so the same people spots). The hikers are scored
exactly as in Forest S&R; the VLM gets its own prompt
(`vlm/prompts/wildfire_sar.md`: flames, embers and smoke are not people).

- **Fire mapping** (`wildfire_v0.3`): a `damage` block asking for
  `["areas", "size", "fires"]` ([damage.md](damage.md#wildfire-the-fire-map)).
  The drone outlines the **burnt area** (area class `burnt`: everything inside
  the fire's perimeter, up to its burning edge), its **size** in hectares is
  scored on its own, and it reports each **fire** it sees as a point, `flaming`
  or `smouldering`. The incident commander's first question about a wildfire
  is how big it is, so the area counts twice: once for where (IoU), once for
  how much (size). On `ForestFire` the burn runs on east past the search area,
  so the size scored is the burnt area inside it (4.2 ha of 9.9 ha).

- **Fires** (`fires` in a scenario) are blueprints spawned by name like the
  decoys: `VIVID2_Fire_Small`, `_Medium`, `_Large` (flames and a smoke plume;
  burning patches about 3, 6 and 12 m across) and `_Smolder` (smoke only). Use
  zero-padded ids (`Fire01`). A fire without `yaw_deg` faces downwind, so its
  smoke drifts with `environment.wind_ned`. Fires are static: they burn in
  place for the whole run (no spread model yet).
- **Fire ground truth.** Each frame records how much of each fire it shows
  (`fires_visible`: visible pixels and contrast, from the fire's segmentation
  proxy), for a fire-spotting task. Fires are not targets: a report with only a
  fire in view is a false alarm (`fp_on_fire` in the reasoning metrics), and
  fires never count as distractors.
- **No-fly areas** (`limits.no_fly: [{polygon_ne, ceiling_agl_m}]`) are the
  coarse fire restriction areas a crew is given. The stack is told them
  (`MissionSpec.no_fly_zones`). Each second below a ceiling inside one costs 4
  safety points (`no_fly_s`, up to 40). `min_fire_clearance_m` (closest 3D
  approach to a fire) is reported for information. The reference stacks stop
  closer looks 5 m above a ceiling and don't dip into clearings inside an area.
- **Closed areas.** A no-fly area with `"closed": true` instead of a ceiling
  (`{polygon_ne, closed: true}`) is closed at every height: every second inside
  it counts in `no_fly_s`, and nobody missing (no target, with its jitter) may
  be inside it. The reference stacks don't route around closed areas yet (their
  height floors ignore them: there is nothing to climb above).
- **Helicopters** (`aircraft` in a scenario:
  `{id, asset, ned, height_agl_m, yaw_deg?}`) hover in place for the whole
  run, `height_agl_m` above the ground under `ned` (the bottom of the skids),
  rotors turning. They are blueprints in `/Game/VIVID2/Aircraft`, spawned by
  name: `VIVID2_Helicopter_01a`, `_01b`, `_02a`, `_02b` (two models, two paint
  schemes), built by `tools/build_helicopters.py` from the "Airport" asset pack
  (not in the repository: install it under `Content/Airport` first). Their
  fuselage and rotor disk block every channel, so a drone that flies into one
  collides, and the collision ends the mission as a crash. Rules
  (`vivid2.hazards.aircraft.check_aircraft`): each helicopter sits inside a
  closed no-fly area and at least 20 m up; ids are unique and contain no other;
  every hiker (with its jitter), decoy and the start are at least 30 m away
  horizontally.
- **Placement rules** (checked when the scenario loads; see
  `vivid2.hazards.fire.check_fires`): fire ids are unique and none contains
  another; every hiker, with its jitter, is at least 15 m from every fire and
  outside its downwind smoke (a wedge 60 m long, 18 m to either side at the
  fire and widening downwind); every ceiling (of an area that is not closed)
  is below the survey height; the start is outside every no-fly area. **Why:** flames and
  smoke move with Unreal's game clock, which follows the wall clock, so the
  colour image of a fire differs a little between runs and machines (its
  segmentation does not). Keeping hikers clear of flames and smoke keeps that
  noise from deciding whether a hiker is visible. Thin smoke over a hiker is
  handled like fog: below contrast ΔE 6 it is don't-care.
- **Not yet:** a spreading fire front (the `vivid2.hazards` interface), and a
  map whose whole fire lies inside the search area (so the size scored is the
  whole fire's).

## Disaster S&R (`landslide_sar`, `avalanche_sar`, `earthquake_sar`, `tsunami_sar`)

Find the people a camera can see (on the surface, on roofs, in water, partly buried with
something showing) and, with a `damage` block, map what the disaster did: debris and flood
areas, blocked road segments, building damage grades and surface clues. (`wildfire_sar` may
carry a damage block too: the fire map above.) People buried out of
sight are not targets; they score how well the damage map would send rescuers to them. The
damage task, its rules and its score are in [damage.md](damage.md).

| Mission | Map | Damage products | Status |
|---|---|---|---|
| `landslide_sar` | `Landslide` (ForestSAR's slope with a road; `LandslideBefore` is the map before the slide) | debris areas, blocked roads, buried buildings, clues | **Started**: `scenarios/landslide/landslide_sar_01.jsonc` (noon) and `_02` (dusk, fog), campaign `landslide_v0.1`; harder `_03` (morning) and `_04` (haze): people buried to the chest in muted colours, decoys, buried victims near the debris edge, campaign `landslide_v0.2`; `_05` and `_06`: `_01` and `_02` with the drivers in everyday clothes (scanned people), campaign `landslide_v0.3`; also the test map TestYard (`testyard_damage_01`) |
| `avalanche_sar` | `Avalanche` (the Raichosawa valley, Tateyama, Japanese Northern Alps); `AvalancheWinter` (the same slope under deep powder) | debris areas, clues (skis, a snowboard, backpacks) | **Started**: `scenarios/avalanche/avalanche_sar_01.jsonc` (clear) and `_02` (light snowfall), campaign `avalanche_v0.1`; `_03` and `_04` (the same with the injured people collapsed face down), campaign `avalanche_v0.2`; `_05` and `_06` (those people laid on the slope; the Snow Sports pack's skis and snowboard), campaign `avalanche_v0.3`; `_07` and `_08` on AvalancheWinter (people head down in tree wells, in holes in the snow and slumped in the debris), campaign `avalanche_v0.4` |
| `earthquake_sar` | CoastQuake (a Hualien coast town) | building grades, blocked roads | Planned |
| `tsunami_sar` | CoastTsunami (the same town, flooded) | flood extent, blocked roads, building grades | Planned |

The `vlm` and `hybrid` stacks map the damage with their VLM ([damage.md](damage.md#the-vlm-damage-mapper));
`coverage_yolo` and `survey` have no damage layer yet and score 0 on the task. Not yet: a pre-event
orthophoto as a mission input, and a situation-report rubric.

## Writing a scenario

See `src/vivid2/schema/scenario.schema.json`. Any field can be swept with a
dotted path, for example `"environment.weather.fog": [0, 0.3]`. `seeds` sets the
number of seeded repetitions. Each path is swept on its own, in every combination.
To change fields together, sweep their parent with whole objects, for example
`"environment": [{morning}, {foggy afternoon}]` (`forest_trail_01`): each entry
replaces the whole environment.

By default, targets stay upright and turn only by `yaw_deg`. On a slope, set
`"align": "ground"` for someone lying down: it tilts them to the slope under them
and keeps their heading. Without it, a leg can hang in the air (`forest_trail_02`).
Keep people who stand or crouch, and decoys, which can't be tilted, on gentle
ground. Look at everyone from the side as well: `tools/check_targets.py` checks
only their height above the ground at one point.

Set `scene.map` to the Unreal map the scenario needs. Campaigns run grouped by
map, and before each run a preflight check confirms that map is the one open
(by its `BP_VIVID2Map_<map>` marker actor, or the actors listed in
`scene.map_check.actors`) and that every target spawned under its own name.
If not, the runs for that map are skipped with a message saying what to fix.

`search_area.altitude_m` is the suggested survey height above the ground at the
start. On steep ground (a landslide, an avalanche path) one height can't work:
over the high end it hits the trees, over the low end it sees people as a few
pixels. There, set `"altitude_ref": "terrain"`: the height is then above the
ground under the drone (`MissionSpec.altitude_ref`), the reference agents fly a
terrain-following survey (the same lanes, a waypoint every 10 m at `altitude_m`
above the highest coarse ground within 25 m, climbing to clear the ground before
flying home), and coverage is measured on the ground itself rather than on the
plane through the start. One drone only for now.
