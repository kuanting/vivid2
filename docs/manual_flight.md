# Manual flight

`vivid2 fly` puts a drone on any VIVID 2 map that **you** fly with an RC radio, a gamepad or the
keyboard. Use it to look around a map, check a scenario's hikers and decoys from the air, or play a
scenario as a **search game**: find the missing people against the clock, scored the way an agent
is. Manual flights are not benchmark runs: nothing goes to the leaderboard or `runs/`, and the
benchmark's robot config, scenes and maps are not changed.

## What it needs

Python only builds the scene and loads it into the sim. The drone is flown inside Unreal by a
**pilot plugin**, `FpvPilot`. It is not part of VIVID 2 and has to be obtained separately. It
provides:

- the flight controller, which runs in Project AirSim's physics loop;
- the radio or gamepad input and its calibration;
- an on-screen display, a setup menu and the search game.

It plugs into two hooks in the Project AirSim plugin, both in
`patches/projectairsim-pilot-hooks.patch`:

- an **external flight controller**: a robot whose controller is `external-controller-api` is flown
  by a controller the host registers;
- an **RC input mailbox**, plus real-time pacing of the sim clock.

The patch is at hooks version 3 (`PROJECTAIRSIM_EXTERNAL_CONTROLLER_HOOKS_VERSION`). Version 2 adds
fixes for steep and rough ground: a landed drone settles on the slope instead of creeping, a
crashed drone comes off walls, fast physics' collision snap sweeps so a drone can't drop through
the ground, and contacts push at the right lever arm. The last two are switched by
`pas.Robot.SweepCollisionSnaps` and `pas.Robot.ContactArmInBodyFrame`; they default to 0, and the
plugin turns them on only while it flies a drone. The patch also draws propellers turning at a
speed the frame rate can show: Project AirSim draws each rotor at the sim's own angle, and the
5-inch at 30,000 rpm turns 1.5 times per 3 ms step, so its propellers looked still at full throttle.
`pas.Robot.PropMaxDegPerFrame` (default 0, the sim's angle) caps the drawn turn per frame; the plugin
sets 30 while it flies (display only).

Version 3 lets a game start without Python (the student build's title screen):

- the plugin can load a scene itself;
- a scene's `"preload"` block spawns the scene's objects and sets its sun, wind and weather after it
  loads, as a Python client does after `LoadScene`;
- `pas.SimBindAddress` (or `-pasbindip=`) picks the network interfaces the sim listens on. The
  default `*` is as before; the student build listens on `127.0.0.1` only.

A scene without `"preload"` loads as before, and Python clients never send one.

`vivid2 unreal status` reports the hooks version. `setup --apply-patch` refuses a checkout with an
older version and says how to upgrade it.

The hooks do nothing unless a robot uses `external-controller-api`. Benchmark robots use
`simple-flight-api`, so benchmark runs behave the same with or without them.

Setup needs a Project AirSim checkout, so the patch can be applied, plus the plugin folder:

```powershell
git -C ..\ProjectAirSim worktree add ..\ProjectAirSim-vivid2 -b vivid2-hooks ue5.8-support   # or any checkout
vivid2 unreal setup --engine 5.8 --airsim-root ..\ProjectAirSim-vivid2 --apply-patch `
    --copy-simlibs-from ..\PASBlocks\Plugins\ProjectAirSim\SimLibs `
    --pilot-plugin <folder with FpvPilot.uplugin>
vivid2 unreal status            # "pilot_hooks_version": 3, "pilot_plugin": "<folder>"
```

What each option does:

- `--apply-patch` applies the UE 5.8, team weather and pilot hooks patches where they are missing.
- `--copy-simlibs-from` copies prebuilt SimLibs into a fresh checkout, so SimLibs don't have to be
  built.
- `--pilot-plugin` links the plugin into `unreal/VIVID2Env/Plugins` (gitignored) and enables it in
  `VIVID2Env.uproject`. Later setups keep it; `--no-pilot-plugin` removes it.

After setting up, close the editor and build it once (the Project AirSim plugin is compiled from
the checkout):

```powershell
& "C:\Program Files\Epic Games\UE_5.8\Engine\Build\BatchFiles\Build.bat" VIVID2EnvEditor Win64 Development `
    -Project="$PWD\unreal\VIVID2Env\VIVID2Env.uproject" -WaitMutex
```

Packaged builds: `tools\package_env.ps1` refuses to package while the pilot plugin is enabled,
because it is not part of VIVID 2. Run `vivid2 unreal setup ... --no-pilot-plugin` to package a
build to share.

## Flying

There are two ways to start, in the editor or in a game window.

**In the editor:**

1. Open the map (for example ForestSAR) and press Play.
2. Load the drone:

```powershell
vivid2 fly --list                              # every map, its start and its missions
vivid2 fly --map ForestSAR                     # the 5-inch FPV quad at the launch clearing
vivid2 fly --scenario scenarios/forest_sar/forest_clearing_01.jsonc --drone quad   # a search game
```

**In a game window:** the same commands with `--launch`, which starts the map in a game window
first and waits for it:

```powershell
vivid2 fly --map ForestFire --drone quad --launch
```

| Option | |
|---|---|
| `--map` | Any of the nine maps below: free flight. With `--scenario`: fly the scenario on this map instead of its own. |
| `--scenario` | A scenario file. The drone starts at its `dut_start`, with its hikers, decoys, clues, fires and weather (time of day, fog, wind), the first sweep combination and `--seed` (target jitter). With people to find, it is a search game. |
| `--rules` | The search game's rules: `arcade` (default) or `benchmark`. |
| `--free` | Fly the scenario without the search game. |
| `--view-size` | The render size of the drone's views (every camera Tab cycles), as `WIDTHxHEIGHT`. The default, `1280x720`, keeps the forest maps close to real time; `1920x1080` is sharper, but the 5-inch then ran ForestSAR at about 0.6× real time. The quad's scored search camera (Payload) keeps its benchmark size. |
| `--list` | Every map with its start height and air density, and the scenarios on it (team scenarios are marked: manual flight flies one drone). |
| `--drone fpv5` | A 5-inch freestyle FPV quad (0.65 kg), with an FPV camera (120°, 30° uptilt) and a chase camera. In the FPV flight style it flies acro, horizon and angle. Its robot config is `sim_config/pilot/robot_fpv5.jsonc`. |
| `--drone quad` | VIVID 2's benchmark quad (`robot_vivid_quad.jsonc`) with the pilot's flight controller instead of simple_flight. In the FPV flight style it flies angle mode only. Tab cycles the chase, search (Payload) and forward cameras; the search camera tilts and holds level while the drone leans. |
| `--no-targets` | Leave the scenario's hikers, decoys and clues out (no search game). |
| `--launch`, `--wait`, `--unreal-args` | Start a game window first. `--wait` waits for the game to exit; `--unreal-args` passes extra Unreal arguments. |
| `--print-scene` | Print the scene JSON and stop (no sim needed). |

The drone starts landed on the ground at its start point. A start must be flat and clear: the
ground under the drone varies by at most 0.3 m across 3 m (about 6°) and, on maps with a surface
model, nothing stands on it. A start that isn't moves to the nearest spot that is, within 60 m of
a map's start or 25 m of a scenario's, and the console says how far it moved.

### Maps

| Map | Start (NED) | Height above sea level | Air density |
|---|---|---|---|
| `ForestSAR`, `ForestSAR_Open`, `ForestSAR_Dense`, `ForestYard`, `ForestTaiwan`, `ForestFire` | the launch clearing (0, 0) | about 2,240 m | 80 % of sea level |
| `LandslideBefore`, `Landslide` | the same launch clearing (0, 0) | about 2,240 m | 80 % |
| `Avalanche`, `AvalancheWinter` | the valley floor near (175, −425), moved to flat ground at (168, −441) | about 2,300 m | 80 % |
| `TestYard` | (0, −10) | about 2,000 m | 82 % |

On Landslide and Avalanche, a scenario's clues (debris, a backpack) are placed on the damaged
surface, as in a benchmark run. Buried people are hidden points in a benchmark run, never spawned,
so the search game leaves them out: it counts only the people you can see.

The scene runs the sim at a 2 ms step, and the plugin keeps the sim clock on wall-clock time. The
flight controller is told the air density: a spring-centred throttle stick rests near the hover.
The benchmark quad has a thrust-to-weight ratio of only about 1.4 at these heights, so it climbs
gently. The HUD shows ALT (height above the start) and AGL (height above the ground under the
drone), which differ a lot over a slope.

Loading a benchmark run afterwards (`vivid2 run`) in the same Play session replaces the scene. The
plugin then steps aside and puts its frame-rate and clock settings back.

## Search game

`vivid2 fly --scenario <file>` turns a scenario with people to find into a game. The rules are the
benchmark's, so your time and score compare with an agent's on the same scenario and seed:

1. **Briefing.** The mission, how many people, the rules and the time limit. Arm to start.
2. **Countdown** 3-2-1-GO (the drone can't arm before GO). The clock runs from GO in sim time,
   which is also when an agent starts: landed and ready.
3. **Search.** Put the crosshair on a person and press **Mark** (E, or A on an Xbox controller; a
   radio button can be set in calibration). The spot under the crosshair counts if it is within the
   scenario's `localization_tolerance_m` (10 m; 8 m on TestYard) of a person not found yet,
   measured horizontally, as an agent's report is. A mark near someone already found costs nothing;
   anywhere else (a decoy, an empty spot) it is a **false alarm**. Marking the sky does nothing.
4. **The end:** everyone found, or the hard limit (twice the time limit plus 3 minutes). Past the
   time limit the clock turns red and finds score half, as in the benchmark.

| Rules | Landing | Crash or R / Y during the search | False alarm | Ranked by |
|---|---|---|---|---|
| `arcade` (default) | free, anywhere | +30 s, back to the start, finds kept | +15 s | people found, then time plus penalties |
| `benchmark` | free, anywhere | ends the mission (finds so far count) | −10 points | the benchmark's mission score |

Under `benchmark` rules a pilot may land where an agent's run would end: the benchmark counts any
touch more than 5 m from the launch pad (or 2 m above it) as a crash (`src/vivid2/crash.py`). The
time and the finds are scored the same way; only the landings are more lenient.

The **score** is the benchmark's mission score: for each person, 1 − 0.5 × min(t / limit, 1) when
found and 0 when not, averaged over the people, × 100, minus 10 per false alarm.

The HUD shows the clock, people found, false alarms, a north-up mini-map (the search area, the
start, the drone, the people found; never the ones still missing) and a marker over each person
found. The results show each person's time, the score and your rank; R / Y flies the mission again.

**Map aids.** In a forest every tree looks alike, so the game keeps track of where you have
looked. They use only what an agent also knows (the search area and its own flight), so they are
on in both rule modes:

- **Seen ground.** The mini-map shades blue the ground your view has shown within 70 m of the
  camera (about the range at which a person is still a few pixels across). The HUD's **SEEN**
  figure is that share of the search area. Ground seen through gaps in the canopy counts as seen,
  even where the trees hide what is under them.
- **Your trail** on the mini-map.
- **The big map** (G, or View on an Xbox controller) over the screen: the search area in grid
  squares (50 m on most scenarios; columns A, B, ... from the west, rows 1, 2, ... from the north),
  the ground seen, your trail, the start, the people found and the false alarms. The clock keeps
  running while it is open.
- **The compass** at the top, from the view's heading, with **H** pointing home (the launch point)
  and, from outside it, **AREA** pointing to the search area. Under it: the distance home and the
  grid square you are in.
- **Practice: people shown** (P). Can't find anyone? P draws an amber ring around each person not
  found yet, through the trees, with their name and distance, marks them on the compass and the maps,
  and puts a grey ring and "decoy" on each look-alike. It is a way to learn what people and decoys
  look like from the air (people are small: a person lying under trees is a few pixels across from
  30 m up). A flight that shows them is practice: its result file is kept, but it never goes in your
  records. P hides them again; Retry starts a normal try.

The results add the share of the area seen, the distance flown and the landings.
F2 > Mission switches the rules (from the next try), sets the pilot name your records are kept
under, and lists the best 10 for this mission, map, seed, drone and rules.

Records stay on your computer: `unreal/VIVID2Env/Saved/FpvPilot/records.json`, and one file per
flight in `Saved/FpvPilot/Results/` (the marks, finds and times). Nothing is uploaded or added to
VIVID 2's leaderboard.

## Landing and crashes

You may land anywhere, disarm, look around, arm again and fly on. The game tells a landing from a
crash at the moment of contact, from the surface the drone touched (its slope), how fast it was
moving into the surface and along it, and how far it was tilted:

| Contact | Judged |
|---|---|
| ground (sloped up to 40°), coming down slower than the crash speed, sliding slower than twice it | **landing**: a soft knock, LANDED on the HUD |
| ground, coming down faster than the crash speed | crash: **hard landing** |
| ground, sliding faster than twice the crash speed | crash: **skidded** |
| ground, touching down tilted past 60° | crash: **upside down** |
| anything steeper (a trunk, a rock face, a roof edge) faster than the crash speed | crash: **hit something** |
| the same, slower | a **bump**: fly on |
| on the ground, tipped past 60° for a second | crash: **tipped over** (as in the benchmark) |

The crash speed is 4 m/s for `fpv5` and 3 m/s for `quad`. A drone switched off in the air falls,
and the fall is judged the same way: from a few metres up it is a hard landing. A crash disarms the
drone and shows its cause; under arcade rules it puts you back at the start, and outside the
search game you switch the arm switch off and arm again (or R / Y to reset).

The drone arms on slopes up to 45° (the flight controller's own limit is 25°), so it can take off
from where it landed in the forest. Tipped further, R / Y puts it back at the start.

## Controls

| Key / button | |
|---|---|
| Space / RB | arm toggle (throttle fully down first) |
| M / LB | flight mode: LOITER, ALT_HOLD, STABILIZE (ArduPilot style); acro, horizon, angle (FPV style) |
| L / B | LAND where the drone is (ArduPilot style); press again to cancel |
| E / A | mark the person under the crosshair (search game) |
| G / View | big map: grid squares, the ground seen, your trail (search game) |
| P | practice: show the people and decoys (search game; that flight is no record) |
| R / Y | back to the start point, disarmed (in a search: see the rules; after it: fly again) |
| Tab | next camera |
| F / X | search camera (quad): straight down, 45°, horizon |
| PgUp / PgDn | tilt the search camera 5° (quad) |
| F2 / Start | setup menu: receiver, mapping, calibration, rates, modes and flight style, PID tuning, mission, sound, Quit (Esc in a game window; in the editor Esc stops Play) |
| K | calibrate the connected radio or gamepad |
| J | input source: auto, joystick, Xbox gamepad, keyboard |
| H | help (shown by itself the first time) |
| Keyboard | W/S throttle, X cut, A/D yaw, arrows pitch and roll |

**Flight style** (F2 > Modes): **ArduPilot** (the default) flies ArduCopter's modes on every
drone; **FPV** flies Betaflight's acro, horizon and angle modes. Settings saved before ArduPilot
became the default switch to it once.

The ArduPilot style's modes (sticks in Mode 2: the right stick tilts or moves the drone, the left
stick climbs, descends and turns it). Every flight starts in LOITER; M / LB steps LOITER,
ALT_HOLD, STABILIZE, and a radio's 3-position mode switch picks STABILIZE / ALT_HOLD / LOITER:

| Mode | Right stick | Throttle | Sticks let go |
|---|---|---|---|
| LOITER | moves the drone, up to the loiter speed (the quad: 15 m/s, leaning up to 30°) | climbs and descends (the quad: up to 4 m/s); centred holds the height | brakes, then holds its position and height |
| ALT_HOLD | tilts the drone | as LOITER | levels and drifts on; holds the height |
| STABILIZE | tilts the drone | the motors' power: mid stick about hovers | levels and drifts on; the height is yours |
| LAND (L / B) | moves it sideways while it comes down | not used | comes down at 1.5 m/s, the last 10 m at 0.5 m/s, and disarms on the ground |

The yaw stick turns the drone in every mode; centred, it holds the heading. LOITER and ALT_HOLD
take off when you raise the throttle past the middle after arming: the motors speed up for a second
or two, and the drone lifts once they carry it. LOITER is the easiest mode to search in: stop over a
person, come down with the throttle and mark. To cover ground fast, fly STABILIZE and switch to
LOITER over anything suspicious: it brakes from the speed it has and holds there. The quad flies
ArduCopter's own response (it leans up to 35° in STABILIZE and ALT_HOLD). LAND can also be a button or
switch on a radio (K calibrates it); it ends when the drone disarms or you press it again, and
while it is on the drone won't arm. The position modes use the simulator's true position and
velocity in place of GPS.

In STABILIZE, mid throttle hovers on high maps too: the hover throttle is set for the map's
thinner air, as ArduCopter learns it. With "Arm with the sticks" on, throttle down and yaw right
for 2 s arms, and throttle down and yaw left for 2 s on the ground disarms. F2 > Modes also has
sliders for the handling (max tilt, yaw rate, softness, loiter speed, loiter lean, loiter braking,
climb speed, land speed; the loiter lean, not the loiter speed, decides how fast LOITER really flies)
and the "Level search camera" switch: on, the quad's search camera holds level like a camera on a
3-axis gimbal, so the picture and the crosshair stay steady while the drone leans.

**Quit** (in the menu's header) asks first; in the editor it stops Play.

**Sound.** All of it is made in code: the motors (a blade-pass tone and prop wash; the pitch
follows the props' speed, from the robot's rotors), wind that rises with speed, and the search
game's cues: countdown beeps, a chime for a find, two low buzzes for a false alarm, a thud for a
crash, three beeps a minute before the time limit, a fanfare when everyone is found, and arming
beeps. F2 > Sound has a mute switch and levels for the volume, motors, wind and game sounds.

The plugin keeps its controller mappings, flight style, pilot name, records and your
flight-controller changes in `unreal/VIVID2Env/Saved/FpvPilot/`.

## Checks

The following flies a scripted test with the drone and exits:

```
vivid2 fly ... --launch --wait --unreal-args="-FpvPilotFlightTest -FpvPilotQuitAfterTest -abslog=<log>"
```

- **5-inch:** arm, climb, a full acro roll and a pitch step, land drifting sideways, hop and reset.
- **Quad**, and any drone with `-FpvPilotFlightStyle=ardupilot`: half-stick angle steps and a yaw
  step instead of the acro steps (in STABILIZE in the ArduPilot style).

The log line `FpvPilotFlightTest: RESULT PASS` (or `FAIL`) reports the result; Unreal's exit code
doesn't. Each result is also added to `Saved/Logs/FpvPilotTestResults.txt`. The trace is in
`Saved/Logs/FpvPilotFlightTest.csv` and a screenshot of the view in
`Saved/Screenshots/FpvPilotFlightTest_fpv.png`.

Add `-FpvPilotStockProfile` to fly the drones' own settings without the changes you saved in
F2 (so a check doesn't depend on your tuning).

Other scripted checks, each on its own:

- `-FpvPilotModesTest` with `--drone quad`: the ArduPilot style's modes. It takes off in LOITER
  to 20 m (yawing a little on the way up, as a thumb on a gamepad stick does), holds, flies at
  full stick and lets go (the stop), compares STABILIZE's drift, turns, leans in ALT_HOLD, flies
  back over the start, LANDs and checks the disarm, and that the drone won't arm with LAND on
  (`FpvPilotModesTest: RESULT PASS`, a handling table in the log, trace
  `Saved/Logs/FpvPilotModesTest.csv`).
- `-FpvPilotMissionTest` with a scenario (for example `testyard_hiker_01` with `--drone quad`):
  plays the search game: a false alarm, then a mark on each person, the results, the big map and
  Retry (`FpvPilotMissionTest: RESULT PASS`). It also checks the seen ground, the trail and the
  game's sound cues. It keeps its records apart from yours.
- `-FpvPilotPeopleShots` with a scenario: checks that every person and decoy was spawned where the
  mission says, the right size and drawn, then photographs each close up and from 30 m, an overview
  from above and the drone's view with the people shown (`Saved/Screenshots/FpvPilotPeople_*.png`,
  `FpvPilotPeopleShots: RESULT PASS`); `-FpvPilotPeopleShots=check` only checks.
- `-FpvPilotMenuShots`: a screenshot of each setup page, the Quit dialog and the first-start help.
- `-FpvPilotRecordSound` with the flight test (without `-NoSound`): records three seconds of the
  game's sound while the drone hovers to `Saved/FpvPilot/FlightTestSound.wav`.

`--launch` runs the editor binary in game mode. It compiles textures synchronously
(`-DPCVars=Editor.AsyncTextureCompilation=0`), because UE 5.8's asynchronous texture compiler
crashed (TextureCompiler.cpp:355) while loading a drone there. The first launch takes longer.
