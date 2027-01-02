# Building the VIVID 2 environments

All maps live in `unreal/VIVID2Env` and use `ProjectAirSimGameMode`. Maps are
**authored in UE 5.8**: 5.8 assets can't be opened in 5.7, so 5.7 users run
packaged builds. See [unreal_versions.md](unreal_versions.md).

The leaderboards name **environments** (ForestSAR, WildFire, Landslide, Avalanche); each has one
or more **maps**, the Unreal levels below, and more maps will join each
([missions.md](missions.md#mission-catalog) lists which map belongs to which environment). A map
keeps its level name once runs use it, so the **ForestSAR** environment's current map is
`ForestTaiwan`, and the **WildFire** environment's map is `ForestFire`; `ForestSAR` is also the
name of that environment's first map. The headings below say both.

## Setup

1. Get a UE 5.8 Project AirSim plugin and render the 5.8 project, using either:
   `vivid2 unreal setup --engine 5.8 --download` (prebuilt), or
   `vivid2 unreal setup --engine 5.8 --plugin-dir ..\PASBlocks\Plugins` (a local build).
2. Open `unreal\VIVID2Env\VIVID2Env.uproject` with UE 5.8 and let it compile the
   module. For 5.8, the project enables the MCP server and toolsets
   (ModelContextProtocol, EditorToolset, PCGToolset, MetaHumanGenerator,
   NiagaraToolsets, ConfigSettingsToolset). Start the server from the editor
   console with `ModelContextProtocol.StartServer`; it then serves MCP at
   `http://127.0.0.1:8000/mcp`. Only one editor can use the port, so close other
   UE projects first. The repo's `.mcp.json` registers it as `unreal-mcp` for
   Claude Code sessions started in the VIVID2 folder.
3. Create maps under `/Game/VIVID2/Maps/`: `ForestSAR` (and its variants), `ForestTaiwan`, `ForestFire`,
   `Landslide`, `Avalanche`, `AvalancheWinter`.
   In each map, set World Settings → GameMode Override to `ProjectAirSimGameMode`.
4. Place a marker actor named `BP_VIVID2Map_<map>` (for example
   `BP_VIVID2Map_ForestSAR`, any empty blueprint). The runner's preflight check
   uses it to confirm the right map is open.
5. Put a PlayerStart at X = Y = 0, on the ground. Project AirSim measures NED
   coordinates from the Unreal world origin, not from the PlayerStart.

## Third-party content and distribution

The repo never contains third-party source assets. Only VIVID 2's own content
under `Content/VIVID2/` is committed. Maps there may reference pack assets, but
the packs themselves are ignored by git.

- **Users** get packaged `VIVID2Env` builds (cooked, in `.pak` files), made with
  `tools\package_env.ps1` and published as release downloads, one per group of
  maps that share content ([unreal_versions.md](unreal_versions.md#packaged-builds)).
  They need no Unreal or Fab account.
- **Map authors** who want to edit the maps in the editor must get each pack
  below from Fab themselves and install it at the listed folder.

| Pack | Folder | Used for | Notes |
|---|---|---|---|
| Forest Fire (Fab) | `Content/ForestFire/` | ForestSAR vegetation (birch trees, shrubs, ferns, grass, stumps, logs, rocks); ForestTaiwan's birches, ferns, grass, stumps, logs and rocks, and the parents of its wind-free material instances; the flipbook textures and materials of VIVID 2's fire effects; ForestFire's burnt ground texture and the parents of its burnt material instances | Made for UE4; see [the pack in UE 5.8](#the-forest-fire-pack-in-ue-58). |
| Hiking Collection (Fab) | `Content/Hiking_Collection/` | The hikers: a man and a woman in hiking clothes with a backpack | `tools/build_hikers.py` changes it locally: compatible skeletons, textures capped at 2048 px |
| Lie Down Animation Pack (Fab, Ailive) | `Content/Fab/Lie_Down_Animation_Pack/` | Hiker poses: on the back, face down, on the side; its Manny skeleton also carries VIVID 2's waving clips | Fab imports it from FBX; save it after adding it to the project |
| Third Person template (engine) | `Content/Characters/` | Hiker pose: crouching (`MM_Death_Back_01`); the scanned people's standing (`MM_Idle`) | See [Targets](#targets-hikers) |
| Scanned 3D People Pack (Fab, Renderpeople) | `Content/Scanned3DPeoplePack/` | Scanned people in everyday clothes: the drivers of `landslide_v0.3` (`VIVID2_Person_*`) | `tools/build_hikers.py` changes it locally: compatible skeletons (the pack's own retarget modes kept) |
| Vehicles VOL 20 - Snow Sports (Fab) | `Content/VEHICLES/VOL20_SnowSports/` | The skis and snowboard of `avalanche_v0.3` (`VIVID2_Clue_SkiPair_*`, `VIVID2_Clue_Board_Blue`) | Its low-poly meshes and printed topsheets; `tools/build_avalanche.py --steps gear` |
| Morbid Motions: Animations and Poses (Fab, Ursa.Animation) | `Content/MorbidMotions_Pack/` | Hiker poses: lying hurt on the side (`anim_22`), sitting on the ground (`anim_03_B`) | Unreal format only (Manny skeleton in the pack's `Demo/Characters/Mannequins`) |
| Velocity Cars Pack (Fab) | `Content/Velocity_Cars_Pack/` | The cars in LandslideBefore and Landslide | Only its static blueprints (`Blueprints/Static_Blueprints/BP_Static_Velocity_*`) are placed, so builds carry their meshes and materials, not the drivable cars' skeletal meshes |
| Airport (asset pack) | `Content/Airport/` | The hovering helicopters of scenarios with `aircraft` (`/Game/VIVID2/Aircraft/VIVID2_Helicopter_*`): its two helicopters' meshes, material instances and textures, and its master materials | Only those parts are needed (about 60 MB). The blueprints are not committed: `tools/build_helicopters.py` builds them in the editor after the pack is installed |
| Snow Landscape Builder (Fab) | `Content/SnowLandscapeBuilder/` | AvalancheWinter's snow-laden spruces and hemlocks, and its powder's wind ripples and drifts (normal maps) | `tools/build_avalanche_winter.py --steps meshes` makes local copies without Nanite and wind |
| Snow Set 1 (Fab) | `Content/Snow_set_1/` | AvalancheWinter's piles of broken snow on the debris (two of its scanned mounds) | Copied in the same step, with collision added (the pack's have none) |
| Poly Haven scans (CC0) | `Content/PolyHaven/Landslide/` | Landslide's debris and scar: Brown Mud 02, Brown Mud 03, Dirt Aerial 02, Dirt Aerial 03 | No account needed: `tools/build_landslide.py --steps textures` downloads the 2K JPGs (into `Saved/cc0`) and imports them |
| Megascans snow surfaces (Fab, free) | `Content/Megascans/AvalancheSnow/` | Avalanche's ground and snow blocks: Fresh Windswept Snow, Snow Cliff, Trampled Snow, Snowy Road. Fresh Snow is the powder of AvalancheWinter, whose slab bed and debris use Snow Cliff and Trampled Snow | Download the 8K JPG zips into `unreal/fab/` (kept out of git); `tools/build_avalanche.py --steps textures` imports their colour and normal maps at 2048 px |

## Targets (hikers)

Scenarios spawn targets by **asset name** through `spawn-objects`. Project
AirSim looks names up in the asset registry: static meshes, skeletal meshes and
blueprints.

**Built (v0.3, 2026-11-23):** 48 blueprints in `/Game/VIVID2/Targets` (60 with the 2026-12-07 poses), named
`VIVID2_Hiker_<Outfit>_<Pose>`: realistic people in hiking clothes (jacket,
trousers, boots, a dark backpack with a harness), with faces and hair. In v0.2
(2026-11-18, `SIM_VERSION` 8) they replaced the v0.1 hikers, which were UE5
mannequins in flat colours, under the same names, so scenarios didn't change.
v0.3 (`SIM_VERSION` 9) gave `Waving` VIVID 2's own two-arm wave and added
`WavingOneArm`. `tools/build_hikers.py` builds them through the editor's MCP
server. Rebuilding a blueprint doesn't change copies already saved in a map
with the old values; scenarios spawn hikers from the blueprint, so they always
get the current one.
- **Outfits:** the jacket and trouser colours are those of the v0.1 hikers and of
  the decoys, so the decoys still match. `BlackJacket` and `GreyJacket` were added
  for the avalanche: ski tourers' shells that stand out less on snow (light grey is
  about as bright as snow in shade).

  | Outfit | Person | Jacket | Trousers |
  |---|---|---|---|
  | `RedJacket` | man | red | dark |
  | `YellowJacket` | woman | yellow | grey |
  | `BlueHoodie` | teenager (the man at 94 %) | dark blue | blue |
  | `GreenJacket` | man | olive (low contrast) | khaki |
  | `BlackJacket` | man | black | black |
  | `GreyJacket` | woman | light grey | dark grey |

- **Scanned people** (2026-12-13): `VIVID2_Person_<Name>_<Pose>`, for people who aren't hiking.
  They come from Renderpeople's Scanned 3D People Pack, with the scan's own textures and real size:

  | Person | Looks like | Pose |
  |---|---|---|
  | `Carla` | woman, 1.73 m, black jacket, light trousers | `Waving` |
  | `Eric` | man, 1.86 m, dark waistcoat over a white shirt, dark trousers | `Standing` |

  They are rigged on Epic's UE4 skeleton. It lists the clips' skeletons as compatible but keeps
  its own retarget modes: with the clips' modes Carla took Manny's spine lengths and her head sat
  20 cm low. They stand in the Third Person template's idle (`MM_Idle`; the hikers' idle clips are
  on the hiker skeleton). Standing and waving, they face the same way as the hikers.

- **Poses:** each is one frame of a clip: motion capture from the packs, or
  VIVID 2's own keyframed waving clips.

  | Pose | Clip (pack) | Looks like |
  |---|---|---|
  | `Standing` | `MM_Idle` / `MF_Idle` (Hiking Collection) | standing, arms down |
  | `Crouching` | `MM_Death_Back_01` at 1.1 s (Third Person template) | crouched, hunched forward |
  | `LyingBack` | `Sprawling_Out_on_the_Floor` at 5 s (Lie Down) | on the back, arms and legs spread |
  | `LyingFront` | `Liying_Face_Dwon_on_the_Floor` at 5 s (Lie Down) | face down, arms folded over the head, backpack up |
  | `LyingSide` | `Lying_on_the_Side_with_One_Arm` at 6 s (Lie Down) | on the side, propped on one arm |
  | `Waving` | `VIVID2_Wave_TwoArms` at 0 s (VIVID 2) | waving for help: both arms overhead, open in a V, head up |
  | `WavingOneArm` | `VIVID2_Wave_OneArm` at 0.25 s (VIVID 2) | right arm raised and waving out to the side, left arm down, head up |
  | `Unconscious` | `VIVID2_Unconscious` at 0 s (VIVID 2) | collapsed face down, limp: head turned on the ground, right arm flung out, left arm along the body palm up, right leg drawn up |
  | `LyingHurt` | `anim_22` at 2 s (Morbid Motions) | lying hurt on the side, knees drawn up, an arm held to the body |
  | `Sitting` | `anim_03_B` at 2 s (Morbid Motions) | sitting on the ground, propped on both hands, legs out |
  | `StuckBoard` | `VIVID2_Stuck_Board` at 0 s (VIVID 2) | head down in the snow, the legs and the snowboard on them sticking out |
  | `StuckSkis` | `VIVID2_Stuck_Skis` at 0 s (VIVID 2) | head down in the snow, the legs sticking out with two crossed skis on |
  | `StuckSlumped` | `VIVID2_Stuck_Slumped` at 0 s (VIVID 2) | buried to the waist, slumped forward on the snow, one arm out; not waving |

  `LyingSide` and `Waving` are new in v0.2, `WavingOneArm` in v0.3, `Unconscious`
  on 2026-11-27 (the avalanche's injured people in `avalanche_v0.2`: the pack's
  lying clips look relaxed, propped on an arm or resting on folded arms). `LyingHurt` and
  `Sitting` are new on 2026-12-07 (`forest_trail_03`: the template's crouch looked odd). Their
  clips are near-still loops (breathing). The hiker faces +X (north at `yaw_deg` 0) in the
  packs' standing and waving poses; the lying and sitting clips lie at their own angles.
  A pose is made on flat ground: a person upright on a slope has the limbs on the downhill side
  in the air (the `Unconscious` arm flung out hung 20-27 cm over the 8.5 deg debris in
  `avalanche_sar_03`), so people lying or sitting on a slope get `"align": "ground"`.
- **Waving clips:** `tools/wave_clips_blender.py` keyframes them in Blender
  (headless) on the Lie Down pack's Manny skeleton: the skeleton's reference
  pose turned to face +X, a two-bone arm solve, forearm twist for a forward
  palm, raised clavicles, open fingers and the head tilted up. They loop (one
  arm: 4 s, a wave a second; both arms: 4.8 s, between the V and crossed over
  the head every 1.2 s), so the demo movie can play them. Its FBX output is
  committed in `unreal/VIVID2Env/SourceData/Hikers/`; `tools/build_hikers.py`
  imports it into `/Game/VIVID2/Targets/Anims/`. They replace the Body Wave
  Animation Pack's `Both_Arm_Wave`, a dance move that looked like dancing.
- **Poses of people stuck in snow** (2027-01-02, for AvalancheWinter): `tools/stuck_poses_blender.py`
  makes them the same way. They only work in a hole in the snow: the snow line is at the blueprint's
  origin. The board, or the skis and boots, are the Snow Sports pack's, parts of the person's
  blueprint (`--steps people` of `tools/build_avalanche_winter.py`), so segmentation counts them as the
  person. Only these outfits are built: `StuckBoard` in `YellowJacket` and `BlueHoodie`, `StuckSkis` in
  `RedJacket` and `GreyJacket`, `StuckSlumped` in `RedJacket` and `BlackJacket`.
- **Unconscious pose:** `tools/injured_pose_blender.py` (Blender, headless)
  starts from the Lie Down pack's face-down clip at 5 s, whose body lies flat
  with the right contact, and re-poses what makes it look like sleep: the head
  drops off the folded arms and turns onto the cheek, the arms are solved onto
  the ground (one flung out palm down, one along the body palm up), the hands go
  limp and one leg is drawn up. It reports how far the posed mesh sinks into
  the ground (0.9 cm at most). One held frame, committed as
  `SourceData/Hikers/VIVID2_Unconscious.fbx`; `tools/build_hikers.py` imports it
  like the waving clips (`--blueprints-only` builds the blueprints without
  re-saving the outfit materials).
- **Construction:**
  - **Mesh:** each blueprint is one skeletal mesh component, the pack's
    combined man or woman (body, head, card hair and outfit in one mesh). It
    holds one frame of a clip: single-node animation, not playing. A moving pose
    would differ between runs, because the game clock follows the wall clock.
  - **Colours:** the jacket and trousers use instances of
    `M_VIVID2_ClothTint`. It keeps the pack's fabric (normal, roughness and
    metallic maps) and sets the colour: base colour = colour × the texture's
    relative brightness, clamped to 0.6–1.6.
  - **Collision:** the mesh's physics asset collides (BlockAll), so preflight's
    3D box and drone collisions see the hiker.
- **The clips are Manny clips on a MetaHuman-style skeleton.** The pack's
  skeleton (`SK_Human_Skeleton`) lists the clips' skeletons as compatible, and
  takes bone translations from them (`bUseRetargetModesFromCompatibleSkeleton`).
  With the pack's own retarget modes, a Manny clip pulls the right forearm off
  at the elbow. These are local changes to the pack, made by the builder.
- **Pivot:** on the ground, under the body's centre. Some clips move the body
  away from the root (the crouch by 2 m). The builder offsets the mesh by the
  measured centre of each pose's footprint, from line traces against the
  posed body. Measured centres are within 20 cm of the pivot.
- **Size:** a standing man is 1.78 m, the woman 1.68 m.
- **Textures:** the pack ships 8K textures. The builder caps the 64 the hikers
  use at 2048 px (a local pack change): the payload camera never sees a hiker
  larger than about 1,000 pixels, and the packaged build stays small.
- **Cooking:** `DirectoriesToAlwaysCook` includes `/Game/VIVID2/Targets`,
  because hikers are spawned by name and no map references them. The pack
  assets they use are cooked as references.
- **Rebuild:** add the packs (table above; save the Fab animation packs after
  adding them), open the editor with the MCP server on, then run
  `python tools/build_hikers.py`. It updates existing assets in place. Deleting
  and re-creating an asset that something references breaks the references.
- **Third Person template content:** the crouch clip comes from the engine's
  Third Person template (`Content/Characters`, not committed). Add it with
  Add → Add Feature or Content Pack → Third Person, or copy
  `<UE>/Templates/TemplateResources/High/Characters/Content` to
  `Content/Characters`.
- **Not done yet:** sitting on the ground (from the Homeless NPC Animation
  Pack, not installed yet), more outfits, and realistic decoys. Next to real
  people, the basic-shape decoys are easier to rule out.

Rules for any target asset:
- The origin must be at ground level (the feet, or the lowest point when
  lying), because scenario `ned.z` is the ground height.
- Make sure the asset gets a segmentation ID. The runner sets one per target
  by name right after spawning.

On Blocks, `1M_Cube` scaled to 0.5 × 0.5 × 1.7 stands in for a person. This
is only good for pipeline bring-up. It is meaningless for evaluating a VLM.
The legacy `blocks_*` scenarios run in Project AirSim's own Blocks project
(BlocksMap's floor is at NED −1.0 m, so their proxies stand 1 m deep in it;
they stay that way to keep their saved results). VIVID2Env has its own test
map instead.

## TestYard (test map)

`/Game/VIVID2/Maps/TestYard` is VIVID 2's own test map: a flat yard with its
ground at height 0, two crossing roads, four box houses and a landslide's
debris lobe, all made of engine shapes and VIVID 2's materials. The smoke
campaigns run on it (`campaigns/smoke.jsonc`: one hiker;
`campaigns/smoke_damage.jsonc`: the damage task). Open it in VIVID2Env and
press Play, or start any packaged build without a map.
- The damage is real geometry, so a camera-based damage mapper can be tested
  here: debris (brown ground, soil mounds, boulders, logs) across road R01;
  house B02 partly damaged (half its roof sagging in, rubble at its south
  wall); house B03 collapsed into a rubble pile across road R02; B01 and B04
  intact.
- One source, `SourceData/TestYard/layout.json`, gives both the ground truth
  (`vivid2 damage build --map TestYard`) and the geometry
  (`python tools/build_testyard.py`, which places every actor from the layout
  and its ground truth). It is a small rehearsal of how the disaster maps are
  built.
- The level is a copy of ForestSAR_Dense without its landscape and forest, so
  it has the same sun, sky and fog.

## ForestSAR: map `ForestSAR` (Phase 1)

- **Site:** a forest-zone bench near Lishan, Taichung, Taiwan, centred on
  24.2436 N, 121.2467 E (2242 m mean elevation). The central 400 m search area
  varies 27 m in height; a steep valley to the east gives 278 m of relief across
  the 1 × 1 km map. The Hehuan Main Peak point first planned (24.1426 N,
  121.2712 E) was rejected: it is alpine grassland with 397 m relief and 41°
  slopes inside 1 km.
- **Terrain:** built from the Copernicus GLO-30 DEM (30 m; a surface model, so
  it includes some canopy height) by

  ```
  vivid2 terrain build --map ForestSAR --lat 24.2436 --lon 121.2467
  ```

  This writes `unreal/VIVID2Env/SourceData/ForestSAR/heightmap.png`
  (1009 × 1009 at 1 m), the terrain model `sim_config/maps/ForestSAR/terrain_dtm.npz`
  and `terrain.json`, which holds the Landscape import settings, the home geo point
  and the DEM attribution. Import it in Landscape mode → Manage → New → Import from
  File with the printed settings (location `[0, 0, 14892]` cm, scale
  `[100, 100, 55]`, 63 × 63 quad sections, 2 × 2 sections per component,
  8 × 8 components). UE 5.8 has no scripting call for creating a landscape, so
  this one step is manual. Then check it: tracing the landscape at random points
  must give the terrain model's heights. On 2026-11-02, 400 points matched to
  within 2.6 mm.
- **Lighting:** the SunPosition plugin's `SunSky` actor. It contains the sun,
  sky light, atmosphere and clouds; the template's separate ones were removed.
  Project AirSim finds it by name for `set_sun_position_from_date_time`. Its
  settings:
  - latitude 24.2436, longitude 121.2467, time zone +8, no daylight saving;
  - sun intensity 6, the template's value, because the project uses fixed
    exposure;
  - north offset 0, which makes Unreal +X north, matching NED.

  Noon on 28 Sep puts the sun at 63.5° elevation, azimuth 188°.
- **Backdrop:** the landscape ends at the 1 km edge. Past it the site's
  backdrop carries the ground on to about 20 km
  ([Backdrop](#backdrop-the-distant-terrain-round-the-maps)). A camera tilted
  towards the horizon (the gimballed Payload, the Front camera) sees it in
  evaluated frames.
- **Ground material:** `/Game/VIVID2/Materials/M_VIVID2_Landscape`. It tiles in
  world space and needs no painted layers:
  - leaf-litter dirt, varied with pebbly dirt and a larger copy of itself to
    hide tiling;
  - green moss/herb patches from noise;
  - rock on slopes steeper than about 31°.

  Its parameters (group "VIVID2 Ground") set the tiling, the slope threshold,
  the patch amount and the tint.
- **Vegetation (built):** `/Game/VIVID2/PCG/PCG_VIVID2_Forest`, run by the
  `PCG_Forest` volume over the whole landscape. It has four layers:
  - **Trees:** birches, 19–28 m meshes scaled 0.7–1.1.
  - **Understory:** ferns, ground cover and young birches.
  - **Grass:** in the clearings.
  - **Clutter:** rocks, stumps and 11 m fallen logs.

  One canopy noise (about 65 m features) splits the map into forest patches and
  clearings. Graph parameters set the densities and the clearing fraction:
  `TreeDensity` 0.012, `ClearingFraction` 0.45, `UnderstoryDensity` 0.04,
  `GrassDensity` 0.4, `ClutterDensity` 0.002. With these the base map has about
  8,600 trees, 36,000 understory plants, 2,000 clutter objects and about
  120,000 grass clumps. Trees, young birches, rocks, stumps and fallen logs
  collide (BlockAll); ferns, shrubs and grass do not. The graph's mesh spawners
  default to **no collision**, so each obstacle entry asks for it explicitly.
  The pack's birches ship with one small capsule on the lower trunk;
  `tools/apply_tree_collision.py` replaces it with a 24-hull convex
  decomposition (trunk, then crown layers from about 4–6 m up). Run it once
  after installing the pack. Checked in the sim on 2026-11-03: surface queries
  at ten tree positions all hit the crown 8–19 m above the ground, and a drone
  flown into a crown at 8 m reported a collision. The volume is
  set to **Generate On Demand**, so it never regenerates at runtime: generate it
  in the editor and save the level, which then stores every instance.
  Not done yet: thinning trees on steep slopes. `ForestTaiwan` keeps a trail clear
  ([below](#forestsar-map-foresttaiwan-phase-1)).
- **Canopy variants (built):** `ForestSAR_Open` and `ForestSAR_Dense` are copies
  of the level, each with its own marker (`BP_VIVID2Map_ForestSAR_Open` /
  `_Dense`) and these forest volume parameters:

  | Map | TreeDensity | ClearingFraction | UnderstoryDensity | GrassDensity | ClutterDensity |
  |---|---|---|---|---|---|
  | `ForestSAR_Open` | 0.005 | 0.6 | 0.03 | 0.5 | 0.002 |
  | `ForestSAR` | 0.012 | 0.45 | 0.04 | 0.4 | 0.002 |
  | `ForestSAR_Dense` | 0.025 | 0.2 | 0.06 | 0.4 | 0.003 |

  They share ForestSAR's terrain: their `sim_config/maps/<map>/terrain.json`
  says `"terrain_of": "ForestSAR"`. A scenario picks one with `scene.map`, and a
  campaign can sweep it for all its scenarios: `campaigns/forest_canopy.jsonc`
  runs `forest_hiker_01` on all three. Preflight only runs the runs for the
  map that is open; open the next map and run the campaign again, since
  finished runs are skipped.
- **Forest yard (built):** `ForestYard` is another copy (marker
  `BP_VIVID2Map_ForestYard`, `"terrain_of": "ForestSAR"`) whose forest stops
  150 m from the start: `tools/build_forest_yard.py` gives it
  `PCG_VIVID2_ForestYard`, a copy of `PCG_VIVID2_Forest` that drops every
  point beyond that circle (trees, understory, grass and clutter; the clear
  mask `SourceData/ForestYard/clear_mask.png`), so the rest of the landscape
  is bare forest floor. It is the student build's home map (the title screen
  and free flight). From the ground and low heights it looks like the full
  forest at about ForestSAR_Open's cost; from 50 m up the bare ground past
  the yard shows. It keeps 8,011 of ForestSAR's 163,972 forest instances
  (524 of 6,678 trees). Measured on 2026-12-16 (`-FpvPilotPerfRun` in the
  packaged student build, 1280x720), in fps landed / at 50 m:

  | GPU | `ForestYard` | `ForestSAR_Open` | `ForestSAR` | `TestYard` |
  |---|---|---|---|---|
  | RTX 5090 Laptop | 162 / 152 | 126 / 147 | 67 / 77 | 277 / 277 |
  | Intel integrated graphics, 4 Xe cores | 12.2 / 12.3 | 11 / 11 | 5.6 (slow motion) | 21 / 19 |

  Below about 10 fps the sim falls behind real time and the drone flies in
  slow motion. No scenario uses ForestYard.
- **Clutter:** the PCG rocks, stumps and fallen logs are natural look-alikes
  but not scored objects.
- **Decoys (built):** `VIVID2_Decoy_*` blueprints in `/Game/VIVID2/Targets`, made
  from engine basic shapes in the hikers' clothing colours:

  | Decoy | Size | Looks like |
  |---|---|---|
  | `Backpack_Red` | 0.5 m | a red jacket, small |
  | `Tarp_Red` | 2.0 x 1.4 m, flat | the red jacket |
  | `Tent_Orange`, `Tent_Green` | 2.2 m domes | a bright / low-contrast blob |
  | `SleepingBag_Blue` | 2.1 m, person-sized | a lying person in a blue hoodie |
  | `Jacket_Yellow` | 0.9 m, arms spread | the yellow jacket |
  | `Barrel_Blue` | 0.6 m drum | blue clothing |

  Scenarios place them under `distractors`. They get segmentation IDs from 101,
  each frame records how much of each is visible (`distractors_visible`), and a
  report near one is a false alarm (`fp_on_distractor` in the reasoning
  metrics). In a 2026-11-03 survey of `forest_hiker_01`, all four of its decoys
  were seen from survey height, with up to 100–1,800 visible pixels.
- **Fog:** the scenario's `weather.fog` goes to Project AirSim's weather
  effects. The level's ExponentialHeightFog is only the base haze.
- **Terrain height:** the runner snaps targets and the drone start onto
  `terrain_dtm.npz`, and the safety metrics measure height above it. The
  reference planner flies at a fixed altitude above the start unless the
  scenario asks for a terrain-following survey (`search_area.altitude_ref`,
  [missions.md](missions.md#writing-a-scenario)), as the landslide scenarios do.

## ForestSAR: map `ForestTaiwan` (Phase 1)

The **ForestSAR** environment's current map (`forest_sar_v0.2` on): the `ForestSAR` map's site as
a Taiwan mountain forest with a hiking trail, for searches for lost hikers and for falls. It has
the same landscape, terrain model and lighting as `ForestSAR`, and a tree stands wherever
`ForestSAR` has one, except on the trail. Its terrain is `ForestSAR`'s
(`sim_config/maps/ForestTaiwan/terrain.json`).

- **Trees: realism first.** Most trees are the Forest Fire pack's birches, and
  1 in 8 is one of VIVID 2's own Taiwan trees, which stand above them. Both shares
  are choices, not a survey of one place.

  | Trees | Meshes | Scale | Height |
  |---|---|---|---|
  | 87.5 % | the pack's 19 m and 10 m birches, 5:1 (not its 28 m one) | 0.7-1.0 | 7-18.9 m |
  | 12.5 % | Taiwan red pine A and B, Taiwan hemlock A and B, equal shares | 0.9-1.0 | 19.8-30.3 m |

  PCG's `Random Choice` node splits the tree points, so none is lost. Forest
  scenarios fly 55-60 m up and assume trees of at most 31 m.
- **Undergrowth:** VIVID 2's dwarf bamboo (*Yushania*), the pack's ferns and its
  10 m birch (solid, 1 in 12 as in ForestSAR), at 0.7-1.0 times their size. More
  bamboo grows in thickets under the trees, from a sampler of its own so that no
  other plant moves (`THICKETS`), and a little in the clearings (`BAMBOO`): tall
  bamboo hides people lying in it. It is olive, because bright yellow-green clumps
  could be mistaken for yellow clothing.
- **VIVID 2's own plants** have their sources and Unreal assets in the repo
  (`SourceData/Vegetation`, `/Game/VIVID2/Vegetation`).
  `tools/taiwan_trees_blender.py` models them and draws their textures. It is
  seeded: the same version always makes the same geometry and textures.
  - **Small foliage cards.** From survey height a pixel is about 5 cm, so a 1-2 m
    leaf card shrinks to a solid patch. Each card is split into several small,
    tilted ones (`SPLIT`); the hemlocks, whose cards stayed the smoothest, need 14.
    The tall trees have 18,000-34,000 triangles; the pack's two big birches, 26,000
    and 36,000.
  - **Shading:** the foliage is shaded as if turned partly upwards (`UP_NORMAL`);
    flat cards facing away from the sun went black otherwise.
  - **Collision:** 24 convex hulls per tree, like the birches; the bamboo has none.
    At the birches' precision, a thinner red pine (not used any more) had a 0.58 m
    gap in its trunk. So the build starts at twice that precision (enough for
    today's four trees), tries finer settings while any vertical gap between hulls
    is over 0.2 m, and stops if none will do.
- **Looks (`looks` step).** The pack's plants wear child instances of its materials
  (`/Game/VIVID2/Materials/ForestTaiwan`); the pack's own assets stay as they are.
  - **No wind.** Every wind strength is 0 in all eight of its swaying materials
    (birch leaves and bark, ferns, grass). Our materials don't move vertices.
  - **Colours.** The birches stand in for evergreen broadleaf trees: deeper green
    leaves, and grey-brown bark instead of pale (`PACK_LOOK`). Our plants' colours
    are in `FOLIAGE_LOOK`. Compare colours only within one survey: the camera's
    exposure follows the scene.
- **Trail:** painted, not cut, so no heightmap is imported. Its route is in
  `SourceData/ForestTaiwan/layout.json` (1.4 km, grades up to 18 degrees): a main
  trail north-south past the launch clearing, and a branch that follows the edge of
  the east bench, above slopes of up to 29 degrees (over 40 m). One mask holds the
  distance to the trail (up to 8 m). The ground material paints the 1.2 m path from
  it, and the forest graph keeps each layer off the trail: trees 2 m, undergrowth
  and bamboo 3 m, grass 1 m, rocks and logs 4 m. Crowns may hang over the path.
- **Rebuild:** `tools/taiwan_trees_blender.py`, then `tools/build_forest_taiwan.py`
  through the editor's MCP server (steps `meshes`, `looks`, `level`, `masks`,
  `forest`, `ground`). Run `looks` and `forest` after `meshes`. New colours need
  only `looks`.
- **Checked live (2026-11-30):**
  - **Positions:** compared with ForestSAR's saved plants, no position moved. The
    only empty ones are within the trail's clearances: 34 trees, 310 undergrowth,
    458 grass, and 19 rocks, stumps and logs. Bamboo was added at 36,220 places:
    30,985 thicket clumps, 2.99 m or more from the trail and none in the launch
    clearing, and 5,235 in clearings.
  - **Collision, in Play:** height queries over 24 trees (4 of each solid mesh) all
    hit a tree, and 30 bamboo clumps read as bare ground. A drone flown into a
    birch's trunk (3 m up) and one flown into a red pine's crown (21 m up) both
    reported collisions.
  - **Wind:** a still camera 60 m up, photos 3-10 s apart: 0.17-0.19 % of pixels
    change by more than 16 of 255, and 0.16 % after reloading the scene. Before the
    pack's wind was off it was 0.3-0.4 %, about 70 % of it on the ferns and 8 % on
    the grass. ForestSAR changes 38-40 %. Photos still aren't identical, and whole
    survey flights don't repeat frame for frame.
  - **Photos:** 0 of 201 near-nadir frames with holes (the central area at 60 m, a
    smaller part of it, and the east edge at 55 m above the ground). Trees over 3 m
    cover 26.5 % of the central view (ForestSAR: 28.7 %). The painted trail lies
    3-13 cm from the layout's line and is 1.25-1.75 m wide.
  - **Colours,** median of the sunlit half in one survey (L, chroma): 19 m birch
    58, 28; 10 m birch 56, 26; bamboo 57, 34; red pine 55, 30; hemlock 47, 27.
  - **Speed:** a recorded photo takes 0.41 s of real time (median), against 0.39 s
    on ForestSAR, over the same route in the editor.
- **Scenarios:** `forest_trail_01` (a lost party) and `forest_trail_02` (a fall
  below the trail), campaign `forest_sar_v0.2` ([missions.md](missions.md#campaigns)).
  `forest_trail_03` (campaign `forest_sar_v0.3`) is `forest_trail_01` with Hiker2 lying hurt
  and Hiker3 sitting: `_01`'s crouch (the Third Person template's) looked odd.

## WildFire: map `ForestFire` (Phase 2)

The **WildFire** environment's map: `ForestSAR` after a forest fire, with the same landscape,
terrain model, trees and lighting, and the east side burnt. It is the map of the Wildfire S&R
mission ([missions.md](missions.md#wildfire-sr-mission-wildfire_sar-the-wildfire-environment)).

- **The burn.** A fire came up the steep eastern valley and burnt everything
  east of an irregular front 70-130 m east of the start: 30 % of the map. The
  burn polygon and suggested fire positions are in
  `unreal/VIVID2Env/SourceData/ForestFire/burn_layout.json`;
  `tools/burn_mask.py` turns them into `burn_mask.png` (edges roughened by
  fixed noise), imported as `/Game/VIVID2/Textures/T_VIVID2_ForestFire_BurnMask`.
- **The fire map's ground truth** (the damage task, `wildfire_v0.3`; [damage.md](damage.md#wildfire-the-fire-map)):
  `SourceData/ForestFire/layout.json` holds the same burn polygon and edge as one region, `burn`,
  and its one area class, `burnt`; `vivid2 damage build --map ForestFire` writes
  `sim_config/maps/ForestFire/damage_gt.*`. The region's field equals `burn_mask.png` pixel for pixel
  (`tests/unit/test_wildfire_damage.py`), and a cell is burnt where it is at least 0.5, the middle of
  the 6 m soft edge, where the forest graph also switches to charred trees: 30.7 ha of the map, 4.2 ha
  of the 9.9 ha search area of the wildfire scenarios. Fires are not in the map: the scenarios list
  them, and the task's fires product scores them.
- **Ground:** `M_VIVID2_Landscape_Fire`, a copy of `M_VIVID2_Landscape` that
  blends to the pack's burnt-grass texture where the mask says so (parameters
  in group "VIVID2 Burn").
- **Forest:** `PCG_VIVID2_ForestFire`, a copy of `PCG_VIVID2_Forest` with the
  same parameters and seed. After all of its sampling it splits each layer by
  the mask, so every tree stands where it stands in ForestSAR. Inside the burn,
  the 2,419 trees, the stumps and the rocks keep their meshes and collision but
  get charred bark and scorched brown crowns (material instances in
  `/Game/VIVID2/Materials/Burnt`); understory and grass are gone. Outside it,
  6,174 trees, as in ForestSAR.
- **Rebuild:** `tools/build_forest_fire.py` (through the editor's MCP server)
  re-derives all of the above in the committed level; the level itself is a
  copy of ForestSAR with its own marker `BP_VIVID2Map_ForestFire`. Its terrain is
  ForestSAR's (`sim_config/maps/ForestFire/terrain.json`). The lighting and base
  haze are left as in ForestSAR, so the two maps differ only in the burn and the
  fires; scenarios add smoky haze with `weather.fog`.
- **Fires** are not part of the map: scenarios list them (`fires`). The
  blueprints `VIVID2_Fire_{Small,Medium,Large,Smolder}` in `/Game/VIVID2/Fire`
  wrap Niagara systems `NS_VIVID2_Fire_*` in `/Game/VIVID2/FX`, built by
  `tools/build_fire_assets.py` from the pack's flipbook materials. Each has
  flames (none for `Smolder`), a smoke plume that drifts along its +X axis
  (about 3 m/s sideways, rising to some 40 m), a constant shadowless light, and
  a ground-truth proxy for segmentation. The rules are in
  [map_authoring.md](map_authoring.md#fires-and-smoke).
- **Checked live** (2026-11-10, `wildfire_hiker_01`, oracle, noon and dusk): all three hikers found, no
  false alarms, no collisions, no time in the no-fly area, 0 landscape holes. Check holes on this map
  with a survey recorded with `--frame-bank rgbd`: in colour alone, `tools/count_holes.py` takes the pale
  ash for holes. The same run twice: same frames, camera 0.7 m apart (median), no hiker switched
  between visible and don't-care, overall 96.61 vs 96.65.
- **Hiker1 hard to see in `wildfire_hiker_01` (found 2026-11-27):** Hiker1 stands under the charred
  crowns at (-60, 165), where a full survey showed them at 160 px or more in only one photo (none at
  dusk). `wildfire_hiker_01` stays unchanged, so its saved runs stay valid (a changed scenario is flown
  again on resume). `wildfire_hiker_03` (campaign `wildfire_v0.2`, one seed) is the same scenario with
  Hiker1 in a gap in the crowns at (58, 182): 324-331 px, about 10 photos. The ground-truth agent
  scores 97.6 at noon and at dusk on the packaged build.
- **Harder scenario (wildfire v0.2):** `wildfire_hiker_02`, campaign `campaigns/wildfire_v0.2.jsonc`: the
  same fires in smoke haze (fog 0.02), at 08:30 and 15:30.
  - **People:** a forestry crew of three in light grey: one lies injured just behind the front, inside
    the no-fly area (a closer look must stay above its 30 m ceiling), and two shelter under the charred
    crowns (one inside the no-fly area); a hiker in olive stands under the green canopy.
  - **Decoys:** a backpack, a jacket, a sleeping bag, a tarp and a tent in the open gaps.
  - **Placement:** measured live, not from the canopy map, which takes sparse birch crowns for solid
    cover. A probe scenario put 22 candidate people over the area and one survey per light measured
    them all. Each person shows in 3-10 survey photos at 160 px or more (230-491 px at most); the
    hardest, under the crowns, at contrast 6-8 in the afternoon haze.
  - **Not black in the burn:** in the haze black clothes on charred ground fall to contrast 2-5,
    below the scoring's 6.
  - **Not downwind of a fire:** the first spot for the injured worker, 12 m downwind and 17 m to
    the side of a fire, was under its smoke in every photo with them near the image centre. The
    placement rule's smoke wedge was widened for it ([map_authoring.md](map_authoring.md#fires-and-smoke)).
  - **Checked live** (packaged build, 2026-11-27): `check_targets` passes in both lights; the
    ground-truth agent finds all four (97.1 in both), with no false alarms, no time in the no-fly
    area and no collisions.
- **Not done yet:** a spreading fire front (`vivid2.hazards`), Megascans burnt
  snags and logs (free on Fab: Burnt Tree Trunk, Burnt Log, Burnt Tree Stump,
  Military Trenches Tree Burnt; Coal Ash for the ground), and fire crackle
  audio (the pack has none).

### The Forest Fire pack in UE 5.8

The pack was made for UE 4.27 (most assets saved in 4.10). It loads in UE 5.8
without errors; checked on 2026-11-10:

| What | Effect | VIVID 2 |
|---|---|---|
| 16 fire and smoke effects are Cascade (`PS_*`); 9 use GPU particles and vector fields | Rendered, but reduced with distance from the player view, not the drone cameras: gone 450 m from the start. `PS_FireLarge_01` also has an inverted fixed bounding box and both LOD distances at 0 | Not used. VIVID 2 builds its own Niagara effects from the pack's flipbooks |
| Fire and smoke materials were made for Cascade | Without "used with Niagara sprites" a cooked build draws the default material | `tools/build_fire_assets.py` sets the flag (local change to the pack) |
| 4 base materials use UE4 tessellation (`M_BurningGround_01`, `M_Basic_01`, `M_3MatVertBlend_01`, `M_Foliage_Trunk_01`) | The displacement is dropped: rocks, stumps and trunks are a little flatter | Accepted |
| 28 empty 534-byte packages (e.g. `PS_SmokeLarge_Liot`, most `MI_*` in `BaseMaterials*`) | Nothing references them | Never referenced |
| 13 meshes log "recomputing physics on load" | The cook is not deterministic until they are resaved | Resave them once (local) |
| `T_Flip_Fire_02_D` is 32 × 32 px | Useless as a flipbook | Not used |
| No burnt tree meshes, no sound | — | Burnt material instances on the same meshes |
| The demo maps use the deprecated AtmosphericFog and the UE4 sky | Only the demo maps | Not used |

## Disaster maps (Phase 2)

Each disaster map is described by one layout, `SourceData/<map>/layout.json`: its regions (a
slide scar, a deposit, a flood zone), roads, buildings and terrain edits. Two commands turn it
into everything else ([damage.md](damage.md)):

- `vivid2 terrain build --like <base map> --layout ... --stage pre|post`: the heightmap to import
  in Landscape mode, the terrain model, and for `post` the pre-event terrain the stack's DEM is
  made from. `--like` keeps every vertex the edits leave alone identical to the base map's.
- `vivid2 damage build --map <map>`: the damage ground truth, the surface model (roofs, water),
  the region masks the landscape material and PCG graphs read, and the actor placements.

A map before the event (e.g. LandslideBefore: ForestSAR's slope with the road bench) and after
it (Landslide) are separate levels with separate landscapes, since a landscape can't be swapped
at run time. The test map, TestYard, is built the same way at small scale
(`scenarios/landslide/testyard_damage_01.jsonc`).

Each new map goes into a build group in `unreal/VIVID2Env/package_groups.json` (the landslide
maps join `forest`, whose trees they share; Avalanche has its own group) and into `MapsToCook`; `tests/unit/test_packaging.py`
checks the two agree.

### Landslide and LandslideBefore

ForestSAR's site (Lishan) with a two-lane mountain road, R01, cut along the 2188 m contour
(Unreal Z 203 m) across the south-east slope, four houses and an orchard shed beside it, and the
forest cleared from the road, its cut and fill faces and the house yards. In **Landslide** a slab
of the steep slope above the road failed: the scar is stripped to raw soil and rock, and the
debris (soil, boulders, broken trunks) buried about 70 m of road (segments R01-04 and R01-05 blocked),
crushed house B03 and the shed B05, piled against farmhouse B02 (its slope end caved in) and ran
220 m down the slope. **LandslideBefore** is the same slope before the slide: the pre-event twin
and a null control (nothing damaged).

- **Source:** `SourceData/Landslide/layout.json` (regions, road, buildings, terrain edits, the
  spots kept clear for people and clues, the cars). Terrains:
  `vivid2 terrain build --map LandslideBefore|Landslide --like ForestSAR --layout ... --stage pre|post`;
  the ground truth: `vivid2 damage build --map Landslide`.
- **Levels:** copies of ForestSAR with their own markers and landscapes (heightmaps imported by
  hand), built in the editor by `tools/build_landslide.py` in steps: `level`, `check` (400
  landscape traces against the terrain model), `masks`, `forest` (a copy of ForestSAR's PCG graph
  that drops everything on cleared ground), `textures` (the slide's CC0 scans), `ground`
  (asphalt, bare soil, scar and debris in the landscape material), `houses` (box houses,
  placeholders until a building pack; damaged as graded), `debris` (Forest Fire pack boulders,
  rocks, logs and stumps over the debris), `cars` and `mud` (brown mud on what the slide carried).
- **Mud look (2026-11-28):** landslide debris in Taiwan is a dark-brown mix of mud, soil and
  water. Until 2026-11-28 the debris and its boulders and logs were the Forest Fire pack's pale
  dirt and rock, which looked like concrete from the air. Now:
  - **Debris:** wet brown mud with stones (Poly Haven `brown_mud_02`), with wetter patches
    (`brown_mud_03`) and the light and dark variation of a 25 m drone scan of mud
    (`dirt_aerial_03`), so the 3 m texture doesn't show as a grid.
  - **Scar:** soil stripped by the slide and streaked by runoff (`dirt_aerial_02`, a 20 m drone
    scan, at its own size).
  - **Rocks, logs and stumps** on the debris, by the houses and against the cars wear brown mud:
    tinted instances of the pack's materials (`MI_VIVID2_Muddy*`).
  - **Why so dark:** the scans are darkened in the material. The camera's auto exposure
    brightens bare ground against the dark forest, so at their own colour they look pale tan from
    the air.
  - It replaced the pale look in the Landslide map itself (no second map version). Runs flown before
    2026-11-28 (landslide v0.1's Claude campaign, the landslide film's first run `films_v2_landslide`) saw
    the pale look; the landslide film was flown again on the mud look (`films_v3_landslide`, 2026-11-29).
- **Rubble on the ground (2026-12-07):** the concrete fragments, slabs and boulders around the damaged
  houses B02 and B03 floated up to 4.4 m over the slope. A fragment's random spin also turned it about
  the house, away from the ground its height was taken from; fragments beside B02 took its floor height
  on the downhill side; and the pile against B02's broken end was raised with nothing under it. Now each
  piece turns about its own centre, and the `houses` step lowers every piece that lies on something until
  its lowest point touches the ground (or the house's floor), 5 cm in. Fixed in the Landslide map itself,
  like the mud look: runs flown before 2026-12-07 saw the floating rubble.
- **Cars** (Velocity Cars Pack, no drivers or passengers, lights off): four parked by the houses
  and one on the road before the slide; after it, B03's car lies on its side down the debris,
  one is sunk in the debris on the road, and two have stopped either side of the blockage, the
  east one with its driver's door open.
- **Scenarios:** `scenarios/landslide/landslide_sar_01.jsonc` (noon) and `_02` (dusk, light
  fog), campaign `campaigns/landslide_v0.1.jsonc`. The slide falls 185 m from the scar to its toe,
  so they fly a terrain-following survey (`search_area.altitude_ref: "terrain"`, see
  [missions.md](missions.md)).
- **Drivers in everyday clothes (landslide v0.3):** `landslide_sar_05` and `_06` are `_01` and
  `_02` with the drivers as scanned people (Carla waving, Eric standing) in place of hikers with
  backpacks, campaign `campaigns/landslide_v0.3.jsonc`. In muted clothes they stand out less from
  50 m than the blue hoodie and the red jacket did.
- **Harder scenarios (landslide v0.2):** `landslide_sar_03` (morning, low sun) and `_04` (midday
  haze), campaign `campaigns/landslide_v0.2.jsonc`.
  - **People:** buried to the chest or shoulders, in grey, black and olive, beside boulders and
    logs; one lies in black on the dark debris.
  - **Decoys:** a tarp, a barrel and a tent on the debris.
  - **Buried victims:** 3–6 m inside the debris edge, so the debris map has to reach the edge.
  - **Placement:** every spot is 1–2 m from the boulder or log beside it and clear of all the
    debris. The spots were found by replaying the debris step offline
    (`tools/build_landslide.debris_actors` is seeded); people have no jitter, so they stay there.

### Avalanche

A slab avalanche in the Raichosawa valley below Tsurugi-gozen, Tateyama, in the Northern Alps of
Japan (Copernicus GLO-30 terrain centred on 36.5860 N, 137.6102 E, 2282-2729 m; the sun at the
site, UTC+9), in spring snow. A 140 m wide slab broke away on the 33-39 deg west-facing slope at
about 2490-2580 m (its crown a 1.5 m step), ran 300 m down a scoured track and spread a 4 ha lobe of
debris (1.3 m deep on average, up to 2.8 m) onto the flat valley floor. The rescue team sets out from
the valley floor to the north-west, towards Raichozawa Hut. There is no before twin: the stack's
pre-event DEM comes from the same layout (`--stage post` also writes `pre_event_dtm.npz`).

- **Source:** `SourceData/Avalanche/layout.json` (regions release, track and deposit; the one area
  class, debris; terrain edits; the spots kept clear for people and clues). Terrain:
  `vivid2 terrain build --map Avalanche --lat 36.5860 --lon 137.6102 --layout ... --stage post`;
  the ground truth: `vivid2 damage build --map Avalanche`. Scene: `sim_config/scene_avalanche.jsonc`.
  The site was picked from a scan of the GLO-30 tile for 1 km windows with a 30-45 deg release slope
  whose fall line runs out onto a bench inside the window.
- **Level:** a copy of ForestSAR without its forest, with its own marker, landscape (heightmap
  imported by hand) and sun, built by `tools/build_avalanche.py` in steps: `level`, `check` (400
  landscape traces against the terrain model), `textures` (the Megascans snow, see the packs above),
  `ground` (windswept snow, an icy bed where the slab broke away, faint flow streaks down the track,
  rough grey trampled snow over the debris with dirty patches, rock on ground steeper than about
  48 deg, dry grass and soil where the snow has melted out on wind-scoured knolls (about 6 ha), and
  the party's skin track zigzagging up beside the avalanche path, wiped out where it ran), `clues`,
  `debris` (about 1,900 snow blocks over the debris, bigger towards the toe and the edges) and
  `scatter` (rock fragments and broken branches in the debris; rock outcrops on the steepest ground,
  rock bands on steep ridges and spurs and boulder fields melting out of the snow, the rock with
  snow lying on its upper faces; dark dwarf pine mats, the pack's small birch flattened and tinted,
  on the melted-out ground; and the layout's `scatter.features`, a boulder, block, branch or pine mat
  beside some of the scenarios' people). The site is above the tree line: dwarf pine, not trees.
  Meshes made from Forest Fire pack meshes (the snow blocks, the snowy rocks, the dwarf pine) are
  pack content: they live in `/Game/Megascans/AvalancheSnow` (not committed) and the tool remakes them.
- **Clues:** VIVID 2's own ski gear, modelled by `tools/ski_gear_blender.py` (headless Blender):
  `VIVID2_Clue_Skis_Orange`/`_Yellow` (a pair, 1.8 m), `VIVID2_Clue_Snowboard_Blue` (1.56 m) and
  `VIVID2_Clue_Backpack_Red`/`_Orange` (a 35 l touring pack) in `/Game/VIVID2/Clues`, coloured with
  the decoys' materials. A pole, a glove or a helmet would be a few pixels from survey height (the
  Payload camera's pixel is about 4.4 cm at 50 m; a clue counts from 80 px), so none is made.
  From `avalanche_v0.3` on, the skis and the snowboard are the Snow Sports pack's (Fab), with printed
  topsheets: `VIVID2_Clue_SkiPair_Orange` (orange and purple) and `_Black` (black with yellow lines),
  two of its 1.8 m skis splayed as the pair above, and `VIVID2_Clue_Board_Blue`, its snowboard with
  bindings (`tools/build_avalanche.py --steps gear`). VIVID 2's own looked plain next to the hikers.
  There, all clues are laid on the slope (`"align": "ground"`, as for people), so a ski's ends touch.
- **Scenarios:** `scenarios/avalanche/avalanche_sar_01.jsonc` (late April, late morning, clear) and
  `_02` (afternoon, light snowfall and haze), campaign `campaigns/avalanche_v0.1.jsonc`: four people
  a camera can see (one buried to the chest with one arm up; black and light grey jackets as well as
  bright ones; some beside rocks, blocks or dwarf pine), two buried out of sight, two or three pieces
  of gear. `avalanche_sar_03` and `_04` (campaign `avalanche_v0.2`, 2026-11-27) are `_01` and `_02`
  with the person lying on the debris in the `Unconscious` pose instead of `LyingSide` / `LyingBack`;
  `_01` and `_02` stay unchanged, so their saved runs stay valid.
  `avalanche_sar_05` and `_06` (campaign `avalanche_v0.3`, 2026-12-07) are `_03` and `_04` with that
  person laid on the slope (`"align": "ground"`): upright, as in `_03` and `_04`, the arm flung out
  downhill hangs 20-27 cm over the snow and the body looks as if it floats. Their skis and snowboard
  are the Snow Sports pack's, laid on the slope too.
  The debris and the lower track fall 140 m, so they fly a terrain-following survey.

### AvalancheWinter

The Avalanche map's slope in January, the morning after a storm: the same real valley and
slab, under deep powder, with holes in the snow that people have fallen into. It is a level of
its own, so the Avalanche map and its saved runs stay as they are.

- **Why people are stuck the way they are:** deep snow traps people beside trees (a *tree well*: the
  branches keep the snow round the trunk loose and hollow) and where a thin layer covers a gap. Someone
  who goes into a tree well head first hangs upside down: only the legs, the board or the skis show, and
  they can't wave. An avalanche does bury people to the waist or chest, but the snow sets hard round
  them. So nobody here stands upright in smooth snow waving: whoever is half buried lies slumped on
  broken debris, and only those at the bottom of a hole, with their arms free, wave.
- **People head down are meant to be hard to find:** there is little to see, and only from the right
  place. Missing them is a fair result for today's AI, so the benchmark gives no extra help. A smarter
  stack can aim and zoom the search camera itself (`ctx.point_camera`).
- **Source:** `SourceData/AvalancheWinter/layout.json`: Avalanche's layout with `snow_holes` (two tree
  wells, two pits, two slumps in the debris), the riders' tracks that lead to them (`rider_tracks`), and
  calmer ground under people and gear (terrain operation `smooth`). Terrain:
  `vivid2 terrain build --map AvalancheWinter --like Avalanche --layout ... --stage post`; the ground
  truth: `vivid2 damage build --map AvalancheWinter`. Scene: `sim_config/scene_avalanche_winter.jsonc`.
- **The slide** (reshaped 2027-01-02): only the break line under the summit is a sharp step. Below it the
  slab's bed runs into the track without a lower edge, and the whole path is scraped snow with faint
  streaks down the slope, painted as one picture of the path (`flow.png`). The snow piles up at the
  bottom: thin where it arrived, 3 m deep behind a steep front, with two later lobes that stopped
  on top of the first and ridges pushed up across the flow. The biggest blocks lie along the lobes' fronts.
  It is shaped for the eye: the pile holds more snow than the slab and the track lost. Uphill the
  debris ends in ragged tongues and a few stray balls of snow, so its outline, and the ground truth's
  area, is about 9% larger than Avalanche's (44,800 m², was 41,000). The terrain operations are `along`, `grain` and `ridges`
  in `vivid2.terrain_edit`.
- **Run from before the reshaping:** the first flight for the film "White Silence" (`films_avalanche_v04`) was
  scored on the first version of this map (commit `1f0ab5e`). Its map data is kept with the run; `vivid2` refuses
  to rescore it on this one. The film now shows a flight on the map as it is.
- **Snow holes** (`src/vivid2/snow_holes.py`): a landscape has one height per metre, too coarse for a hole
  a person fits in. So the heightmap is cut away under each hole, and a mesh with points 6 cm apart
  carries the hole, its rim and the snow round it. The mesh has the landscape's curvature and shading,
  so the join doesn't show: a visible outline would give the person away. Round the hole the mesh follows
  the landscape's flat triangles, which in rough debris lie centimetres off a smooth surface. Real holes in snow are pale
  blue, not black, as the walls reflect most of the light. The renderer misses that, so each point of the
  mesh stores the share of daylight it gets from the walls (`bounced_light`), and the material adds it,
  scaled by the sun.
  The terrain model (`terrain_dtm.npz`) has the snow *without* the holes, as a drone's map would.
  Someone at the bottom of a pit is authored at the pit's depth (`ned` down 2.2), and the placement
  check knows the holes (`snow_holes` in `damage_gt.json`): a person in a pit must stand on its floor.
- **Level:** `tools/build_avalanche_winter.py`, in steps (see its docstring). The heightmap is imported by
  script, and every vertex is read back and compared with the file. Small repeating textures fade out
  between 110 and 280 m from the camera, where they would show as a grid; nearer, the snow's grain mixes
  two turned copies of its scan in patches smaller than a tile. The snow is as bright as fresh snow
  (albedo 0.85; the spring map's is about 0.64). About 520 piles and 12,900 blocks of broken snow lie on
  the debris. The 650 snow-laden trees are a choice for the scenario: the real site is above the tree line.
- **Camera exposure:** automatic exposure makes snow mid-grey, as on a real camera. The scenarios set
  `"exposure_ev": 1.0`, one stop brighter, as photographers do on snow. It applies to every camera of
  the drone.
- **Scenarios:** `scenarios/avalanche/avalanche_sar_07.jsonc` (clear morning) and `_08` (afternoon, light
  snowfall), campaign `campaigns/avalanche_v0.4.jsonc`. Four people each: one head down in a tree well
  (snowboard, or skis, still on), one at the bottom of a hole, one slumped in the debris, and one on the
  surface; two buried out of sight, two pieces of gear.
  The rider's own board or skis are `"worn_gear"`: reporting them as a clue is neither a find nor a
  false alarm.

## Backdrop: the distant terrain round the maps

Every map's landscape stops at its 1 km edge (±504 m). Past it, a camera tilted towards the horizon
used to see only the sky's blue below the horizon. Since 2026-12-10, every level of a site holds
the site's backdrop, one static mesh placed at the origin as the actor `Backdrop`. The name must
not contain a target id: Project AirSim renames a spawned target whose id an existing actor's name
contains, and "VIVID2" contains "D2".

| Site | Mesh in `/Game/VIVID2/Backdrop` | Levels |
|---|---|---|
| Lishan (24.2436 N, 121.2467 E) | `SM_VIVID2_Backdrop_Lishan` | ForestSAR, ForestSAR_Open, ForestSAR_Dense, ForestYard, ForestTaiwan, ForestFire, LandslideBefore, Landslide |
| Tateyama (36.5860 N, 137.6102 E) | `SM_VIVID2_Backdrop_Tateyama` | Avalanche, AvalancheWinter |

TestYard has none.

- **Ground:** the site's Copernicus GLO-30 DEM, as for the maps, on nested square rings out to
  ±20.7 km. The rings are 12 m apart next to the map, then 24, 48 and 96 m: 656,256 triangles.
  - The ground drops with the Earth's curvature, with standard refraction.
  - The inner edge is the landscape's edge at the map's own heights, from the site map's
    `terrain_dtm.npz`. It blends to the DEM over 100 m, and a 5 m skirt hangs under it.
  - Traced in the editor on 2026-12-10, the backdrop 2-26 m past the edge lay within 3 m of the
    edge's height.
- **Not real heights past 8 km:** where the real ground doesn't rise above the horizon seen from
  the map, the outer band is raised with seeded ridge noise. The lift starts at 8 km and is full at
  16 km. It stops when the skyline stands at least 0.5° above the horizon from the map's centre,
  corners and edge midpoints, at Unreal Z 500 m (Lishan) or 650 m (Tateyama).
  - Lishan is lifted by up to 1.1 km on 43 % of directions, mostly the Dajia valley to the west
    and south-west.
  - Tateyama is lifted by up to 2.7 km all round. The Toyama plain to the west was open down to
    −7°.
  - The last 1.5 km falls away by 500 m, so the skyline is a crest, never the mesh's cut edge.
- **Colours:** set per vertex from height, slope and seeded noise. The material
  `M_VIVID2_Backdrop` multiplies them with a world-aligned canopy texture of our own. The per-site
  instances `MI_VIVID2_Backdrop_<Site>` set the tint, the brightness and the open forest's ground.
  - **Lishan:** broadleaf and conifer forest with clearings; darker conifer above about 2500 m;
    dwarf-bamboo grass above about 3300 m; rock on steep slopes. Next to the map the forest is
    open, with ground between the crowns as on the map, and it closes up over 1.5 km.
  - **Tateyama, in late April:** snow above about 1600 m; rock on steep faces and scoured ridges;
    forest with patches of snow below.
- **The map looks as before.** The backdrop only adds terrain where the edge used to show:
  - The actor casts no shadow. It is left out of distance-field and Lumen lighting, sky-light and
    reflection captures, ray tracing and decals (`FLAGS` in `tools/build_backdrop.py`).
  - **Not Nanite.** The project renders at feature level SM5. There a Nanite mesh draws only its
    coarse fallback, which left a ragged hole hundreds of metres wide round the map.
  - **Full-mesh collision** (complex as simple): a drone that leaves the map hits the ground
    there.
  - **Height fog capped at 0.5** (`FogMaxOpacity`, in every site level). The levels' exponential
    height fog (density 0.0436, falloff 0.2, at Z −68.5 m) doubles every 50 m going down, so the
    valleys 1 km below a map filled with opaque blue. Inside a map the fog never reaches the cap.
    Between any camera 0.5-600 m above a map's ground and any point of that ground, it peaks at
    0.27 on the Lishan maps and 0.30 on Avalanche.
- **Checked (2026-12-10):**
  - **Traces, in the editor:** in every level, 400 random traces inside the map all hit its ground
    or its trees, and none fell below the terrain model.
  - **Views, in the editor:** straight-down views from fixed poses are unchanged within capture
    noise.
  - **Flights, in Play:** a 4-minute nadir survey of ForestTaiwan was flown with the backdrop
    hidden and the old fog, then as saved. The mean grey of its 190 photos was 117.47 against
    117.42, a median of −0.05 per photo. A recorded photo took 0.73 s and 0.72 s of real time.
  - **Level looks, in Play:** photos with the camera 5° below level, on ForestTaiwan and
    ForestFire, now show mountains to the horizon. No flight touched anything but the map's
    ground at the start.
- **What it changes for runs:** frames that look past the map's edge now show terrain instead of
  blue: a tilted Payload, Front and Chase frames. Their auto exposure
  changes with it. Runs flown before 2026-12-10 saw the blue.
  - As with the earlier map-look fixes, SIM_VERSION is unchanged.
  - Nothing in VIVID 2's code reads the ground past ±504 m. The terrain models clamp to their grid,
    and coverage and damage use the terrain model.
  - `tools/lite_maps.py` reads ±600 m by default, so a rerun would now see 96 m of backdrop.
- **Rebuild:**

  ```
  vivid2 terrain backdrop --site Lishan            # or --site Tateyama, or --map <map>
  blender --background --factory-startup --python tools/backdrop_blender.py -- \
      --mesh unreal/VIVID2Env/SourceData/Backdrop/Lishan/backdrop_mesh.npz \
      --out unreal/VIVID2Env/SourceData/Backdrop/Lishan/SM_VIVID2_Backdrop_Lishan.fbx
  python tools/build_backdrop.py --steps assets,place   # through the editor's MCP server
  ```

  - **The first command** writes `SourceData/Backdrop/<Site>/backdrop_mesh.npz` and
    `backdrop.json` (the parameters, the DEM attribution, the stats), plus the canopy texture
    `SourceData/Backdrop/T_VIVID2_Backdrop_Canopy.png`. The npz and the FBX are not committed:
    they are rebuilt from the DEM.
  - **`assets`** imports the meshes with their vertex colours and needs a level without a
    `Backdrop` actor open, e.g. TestYard.
  - **`place`** puts the backdrop into the levels, sets the flags and the fog cap, and saves each
    level.
  - **`capture`** takes viewport views for checking.
  - **A new level:** one copied from a site level already has its backdrop. Otherwise run
    `--steps place --maps <Level>` and add the level to `LEVELS`.
