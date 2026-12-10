# Map authoring rules

These rules come from how Project AirSim and VIVID 2 actually behave (checked in
the plugin source and on the Blocks map). A map that breaks them still opens and
flies, but its scores are wrong. Read this before building a forest map (`ForestSAR`,
`ForestTaiwan`), a wildfire map (`ForestFire`) or a disaster map (and [damage.md](damage.md) for the damage task's ground truth).

## Coordinates and height

- **NED is measured from the Unreal world origin**, not from the PlayerStart.
  Put the PlayerStart at X = Y = 0 anyway, on the ground (on terrain, the
  ground height at the origin plus its 92 cm capsule half-height), so the editor
  camera starts where the drone does.
- **Keep the whole play area between UE Z = 0 and Z = +1000 m.** Ground-height
  queries (`GetZAtPoint`) trace down from Z = +1000 m to Z = 0 and return 1000
  when they hit nothing. Offset the landscape vertically if the real terrain
  is higher or lower.
- **Set `home-geo-point.altitude`** in the scene config to the real-world
  elevation of UE Z = 0, so GPS altitudes stay right.
- **Build terrain with `vivid2 terrain build`** (see
  [environments.md](environments.md#forestsar-map-forestsar-phase-1)). It writes the heightmap
  and the terrain model from the same numbers and follows the two rules above.
- **Start the drone above clear ground.** `dut_start.ned` must not be inside or
  touching any mesh, or the physics pins the drone to the contact point. On
  real terrain, take its height from the terrain model. Keep vegetation off
  the start: ForestSAR's PCG graph subtracts a 30 × 30 m launch clearing
  (`LaunchClearing`) around the origin from every layer.

## Everything must exist when the scene loads

The runner assigns segmentation IDs right after spawning the targets. Only
objects present at that moment are drawn as occluders in the segmentation
image. An occluder that appears later is see-through, and targets under it
count as visible when they aren't.

- **Bake PCG output** (foliage, rocks, clutter) into the level. Don't generate
  at runtime.
- **No World Partition streaming** for the search area. Load the whole area
  (about 1 km²) at all times, or disable World Partition.
- Avoid HLOD swaps over the search area, for the same reason.
- **Turn off foliage wind** where photos should repeat. With a still camera, 38-40 %
  of ForestSAR's pixels change between photos 3-10 s apart (by more than 16 of 255),
  mostly, it seems, from the Forest Fire pack's wind. ForestTaiwan wears child
  instances of the pack's materials with every wind strength at 0
  (`tools/build_forest_taiwan.py`, step `looks`), and under 0.2 % change.
- **PCG instance heights are component-local.** To place saved instances in a photo,
  use their X and Y and take the height from the terrain model (on ForestSAR's
  site the stored Z is about 150 m too low).
- **Turn off occlusion culling** (Project Settings > Engine > Rendering >
  Occlusion Culling, `r.AllowOcclusionQueries=False`). With it on, the payload
  camera reuses stale visibility, and landscape tiles go missing (white voids
  under floating trees). In ForestSAR this hit 13 of 130 survey frames; with it
  off, none. Check a new map with `tools/count_holes.py` on a survey recorded
  with `--frame-bank rgb`.

## Map identity

- **Add a marker actor** named `BP_VIVID2Map_<map>` (any empty blueprint), for
  example `BP_VIVID2Map_ForestSAR`. Preflight checks for it, so a run never flies
  on the wrong level. Each canopy variant is its own map with its own marker
  (`ForestSAR_Open`, `ForestSAR_Dense`).
- Scenarios name the map in `scene.map`.

## Obstacles must collide

Benchmarks reward flying low among trees, so everything a drone could hit needs
collision, and collision that matches the shape. Check both levels:

- **The mesh:** asset packs often give trees a token trunk capsule. Use a convex
  decomposition that follows trunk and crown (`tools/apply_tree_collision.py`
  for the Forest Fire pack), not one hull around the whole tree, which would
  close the space under the canopy.
- **The placement:** PCG's Static Mesh Spawner defaults to *no collision*. Set
  the descriptor's collision profile to `BlockAll` for obstacles.
- **Look for gaps between the hulls.** A decomposition can leave part of a thin
  trunk open (0.58 m on one red pine). `tools/build_forest_taiwan.py` (`hull_gaps`)
  measures the tallest one per mesh and uses a finer setting where needed.
- **Verify in Play,** not with editor line traces: the editor's trace tool skips
  instanced meshes. `world.get_surface_elevation_at_point` over a tree must
  return the crown top, and a drone flown into a tree must report a collision.

## Targets and distractors

- **Asset names must be unique across all content**, Fab packs included.
  Project AirSim looks assets up by short name, and the last one found wins.
  Prefix ours: `VIVID2_Hiker_RedJacket_Lying`.
- **Target ids must not be contained in any existing actor's name.** Spawning
  `Hiker1` renames it if an actor such as `Hiker1_Statue` exists. Preflight
  catches this, but it's better avoided.
- **Pose hikers in the mesh.** Spawned skeletal meshes play no animation and
  stand in the reference pose. Make standing, sitting and lying variants as
  static meshes, or as blueprints with a fixed pose (one frame of a clip,
  not playing: a moving pose would differ between runs).
- **Put the pivot at ground level, under the body** (feet, or the lowest point
  when lying), so a target's `ned.z` is the ground height and its `ned` is
  where the person is. Scoring measures a report's distance from `ned`. Some
  clips move the body away from the root; offset the mesh back.
- **Hair must be a mesh.** Project AirSim gives segmentation IDs to static,
  skeletal and procedural meshes and to landscapes only. A groom (strand hair)
  shows in the colour image but not in the ground-truth mask. Use card hair, or
  a hood or hat.
- **Every part of a target needs query collision.** Project AirSim's 3D box
  (`GetComponentsBoundingBox`) skips parts without collision, and preflight
  stops on a target that measures 0 m.
- **Cook everything spawned by name.** Assets referenced only by name are not
  packaged. Add the folder to `DirectoriesToAlwaysCook` in
  `Config/DefaultGame.ini`, for example `+DirectoriesToAlwaysCook=(Path="/Game/VIVID2/Targets")`.

## Disaster maps

- **One layout, everything from it.** A disaster map's damage lives in
  `SourceData/<map>/layout.json`; the region masks, the terrain edits, the placements and the
  ground truth are all built from it (`vivid2 damage build`, `vivid2 terrain build --layout`).
  Don't paint damage by hand: the ground truth would not know.
- **Use the masks' threshold.** The landscape material and the PCG graphs switch at mask
  value 0.5 (b = saturate(2 R - 1) at 0.5, i.e. 191 in the PNG), as the ground truth does.
- **Damage must show from the air.** A building graded partial needs visible damage from
  survey height (a sunk storey, a tilt, a debris skirt); a blocked road needs debris across it.
- **Water is an opaque, still plane with collision.** No Time node in its material, so it
  renders the same in every run; opaque, so depth and segmentation see its surface; colliding,
  so a drone that touches it has crashed. Not the Water plugin.
- **Clues are spawned, not placed**, like decoys: blueprints in `/Game/VIVID2/Clues`, cooked
  (`DirectoriesToAlwaysCook`), with query collision.

## Fires and smoke

Fires are scenario objects (`fires`), not scenery. They are the blueprints in
`/Game/VIVID2/Fire`, built by `tools/build_fire_assets.py`
(see [environments.md](environments.md#wildfire-map-forestfire-phase-2)).

- **Every flame and smoke column in a map is a scenario fire.** Don't place
  fire effects in a level: they would get no segmentation ID and no ground
  truth, so a fire-spotting score would count a correct report as a false
  alarm.
- **Use Niagara, not Cascade.** UE 5.8 still renders Cascade (`PS_*`) effects,
  but reduces them by distance from the editor's or game's player view, not
  from the drone cameras. In a 2026-11-10 probe flight, the Forest Fire pack's
  `PS_FireLarge_01` was clear 50 m from the start, a smudge at 200 m and gone
  at 450 m, while a Niagara emitter rendered at every distance.
- **No distance culling.** Leave a Niagara system's effect type empty (no
  scalability or distance culling) and give it fixed bounds.
- **Smoke drifts along the blueprint's +X axis**, in local space, so the runner
  turns each fire to face downwind (`environment.wind_ned`).
- **Ground truth needs a mesh.** Project AirSim gives segmentation IDs only to
  meshes and landscapes; particles never get one. Each fire blueprint therefore
  has a proxy cylinder the size of its flames. It is drawn only into custom
  depth (`bRenderInMainPass` and `bRenderInDepthPass` off), so segmentation sees
  the fire and the colour and depth images don't. It is query-only and ignores
  every channel, so preflight can measure it and drones fly through it. The
  depth image never shows smoke or flames.
- **Flame and smoke motion is not repeatable.** Unreal's game clock follows the
  wall clock, so particles differ a little between runs and machines; the
  segmentation proxy doesn't. Scenarios keep hikers 15 m from every fire and
  out of its downwind smoke path (`vivid2.hazards.fire.check_fires`): a wedge
  60 m long, 18 m to either side at the fire and widening by 0.3 m per metre.
  The plume spreads aloft much wider than its flames. Until 2026-11-27 the
  wedge was 8 m to either side, and a person 17 m to the side of a fire,
  12 m downwind, was under its smoke in every survey photo with them near the
  centre.
- **Name fires with zero-padded ids** (`Fire01`, not `Fire1`): Project AirSim
  renames a spawned actor whose id another actor's name contains, and
  `Fire1` is contained in `Fire10`.
- **Flag pack materials for Niagara.** Materials made for Cascade lack "used
  with Niagara sprites", and a cooked build then draws the default material.
  `tools/build_fire_assets.py` sets the flag on the pack materials it uses (a
  local change to the pack).

## Lighting and weather

- Use **SunPosition** with the scene's home latitude and longitude, so
  `environment.time_of_day` sets the sun correctly.
- Add a volumetric fog volume, so `environment.weather.fog` has a visible effect.
- After building, run a scenario with each fog and time-of-day value and check
  the camera images actually change.

## Backdrop

- **Every level of a site needs the site's backdrop.** It is the distant terrain past the 1 km
  edge, without which a tilted camera sees blue there
  ([environments.md](environments.md#backdrop-the-distant-terrain-round-the-maps)).
- **A copied site level already has it.** Otherwise add the level to `LEVELS` in
  `tools/build_backdrop.py` and run `--steps place --maps <Level>`. That places the actor
  `Backdrop` with the lighting flags off, so the map's own lighting stays as it was. It also caps
  the level's height fog at 0.5 opacity.
- **A map on a new site needs its own backdrop.** Add the site to `SITES` in `vivid2/backdrop.py`
  and to `LEVELS`, then build it as for the two sites.

## Third-party content

Fab and Megascans source assets may not be redistributed. Keep them under
their own `Content/` folders (the repo ignores everything except
`Content/VIVID2/`). List the packs a map needs in `docs/environments.md`, and
ship the map to users as a packaged build.
