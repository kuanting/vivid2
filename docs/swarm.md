# Swarms: many drones, many cameras

Work in progress. This page describes how VIVID 2 is being taken from teams of four to swarms of
100 or more drones, each with its own cameras, and records the measurements that size it.

## Why one simulator doesn't scale with cameras

The drones themselves are cheap. Project AirSim's fast physics and simple_flight are a little
CPU math per drone and per 3 ms step. The cameras are what cost:

- **Every image type is its own render.** A Project AirSim camera holds one Unreal scene capture
  per image type (scene, depth, segmentation and four more). A payload photo with RGB, depth and
  segmentation renders the whole scene three times.
- **Each image is read back synchronously** from the GPU on Unreal's render thread, and then
  repacked pixel by pixel on the CPU.
- **It all happens in one process on one GPU.** One game thread ticks every drone and camera.

So a swarm's cameras are spread over more GPUs, the way an online game spreads its players over
clients, but with a simulator's rules:

- **One physics authority.** One simulator runs every drone (physics, flight controller,
  collisions) and renders no photos.
- **Render workers.** More simulators, on the same machine or on other PCs on the LAN, load the
  same map. There every drone is a non-physics puppet that goes where it is put. Each worker renders
  the photos of its share of the drones.
- **Lockstep, not prediction.** For each photo batch the authority's drone poses are sent to the
  workers, and every photo shows exactly those poses. The authority runs the next step while the
  workers render. A real-time mode instead streams poses at a fixed rate and stamps each photo with
  the time of its pose.

Project AirSim's own `distributed-sim` scene setting was looked at and not used. It sends every
robot's state to every peer on every 3 ms physics step, with blocking round trips. A pause sent to
one peer breaks its protocol, and it turns off the sensors (cameras included) of the robots a peer
doesn't own.

## Plan

| Phase | What |
|---|---|
| S0 | Measure one simulator: drones without photos, and photo batches (`tools/bench_swarm.py`). |
| S1 | Faster photos on one simulator: a batch capture service, idle cameras that hold no memory, batch captures while paused (done 2026-11-22; async readback still open). |
| S2 | Authority and one render worker on one PC (done 2026-11-22: lockstep, team runs). |
| S3 | Render workers on LAN PCs, compressed photos, and real-time timing (done 2026-11-23 on one PC; run with a worker on a second PC over Wi-Fi 2026-12-27). |
| S4 | Big fleets: swarm flight (one request flies every drone), pad layouts and the reference team's columns, an "oracle" sensor tier for agents that don't need pixels, metrics that scale, and a swarm scenario (built 2026-12-27). |

## Measuring one simulator (S0)

`tools/bench_swarm.py` runs against a simulator that is already running on the scenario's map:

```
python tools/bench_swarm.py authority --sizes 1 4 16 32 64 100 128 --out runs/_bench_swarm/authority
python tools/bench_swarm.py photos --drones 24 --counts 1 2 4 8 12 16 20 24 \
    --res 1920x1440 960x720 640x480 --types 0,1,3 0 --out runs/_bench_swarm/photos
```

- **`authority`:** N simple_flight drones on a grid of pads 10 m apart, no photos. For each N it
  records the scene load time, the GPU memory in use, and the real-time factor over 5 s of sim time.
  It does this for three sensor sets:
  - `full`: the stock robot config;
  - `lean`: without the IMU, GPS, barometer and magnetometer, which nothing in VIVID 2 reads;
  - `authority`: lean, with no cameras but Drone1's chase view.
- **`photos`:** N non-physics drones standing still at survey height, which is what a render worker
  holds. It takes lockstep batches of k payload photos, the way a team run takes them, and records:
  - wall time per batch;
  - failures;
  - MB per photo;
  - decode time;
  - when each photo arrives after the capture step;
  - a fit of batch wall time = fixed + per-photo × k.

Each run writes `bench.json` and `bench.md` to `--out`.

### Results (2026-11-22)

Setup:
- An RTX 5090 Laptop GPU (24 GB) with 32 GB of RAM.
- The packaged forest build on ForestSAR, windowed at 1280×720, running `forest_hiker_01`.
- The raw tables are in `runs/_bench_swarm/2026-11-22/`.

**The physics authority scales; stock cameras don't.**

| Drones | Sensors | Sim private memory | GPU memory | Real-time factor |
|---|---|---|---|---|
| 1 | stock | 3.5 GB | 4.3 GB | 0.99 |
| 32 | stock | 6.6 GB | 6.2 GB | 0.93 |
| 64 | stock | the simulator ran out of memory and died | | |
| 128 | no cameras but one chase view | 6.0 GB | 5.0 GB | 0.97 |

- **Without cameras, a drone costs about 12 MB of RAM and 6 MB of GPU memory.** 128 of them run
  in real time.
- **A stock drone costs about 97 MB of RAM and 61 MB of GPU memory before it takes a single photo.**
  At 64 drones the laptop's commit limit (RAM plus page file) ran out.
  - Most of it is render targets: `UnrealCamera::SetupCameraFromSettings` gives every image type of
    every camera a render target at that type's configured size when the scene loads, and keeps it
    whether or not a photo is ever taken. Enabled types are at full size, and depth targets are
    float RGBA, 8 bytes per pixel. Disabled types get the default 256×144, so they cost little.
  - Removing the IMU, GPS, barometer and magnetometer made no difference you could measure.
- The benchmark now checks free commit before each load and skips a size that would leave less
  than `--reserve-mib`. When commit runs out, every process on the machine fails, not only the
  simulator.

**Photo batches hit a wall at about 8 photos, whatever the resolution.**
The setup: 24 puppets at survey height, each with only the payload camera. A batch is one pause,
k `GetImages` requests, and one 0.25 s capture step.

| Payload | Image types | MB/photo | Per-photo cost (fit, k ≤ 8) | Best photos/s | Batches that fail |
|---|---|---|---|---|---|
| 1920×1440 | RGB, depth, segmentation | 22.1 | 0.65 s | 1.3 (k = 8) | some at k = 12, all from k = 16 |
| 1920×1440 | RGB | 8.3 | 0.29 s | 2.7 (k = 8) | half at 12, all from 16 |
| 960×720 | RGB, depth, segmentation | 5.5 | 0.17 s | 3.7 (k = 4) | some from k = 8, all from 16 |
| 960×720 | RGB | 2.1 | 0.10 s | 7.6 (k = 8) | half at 12, all from 16 |
| 640×480 | RGB, depth, segmentation | 2.5 | 0.11 s | 7.2 (k = 8) | some at 12, all from 16 |
| 640×480 | RGB | 0.9 | 0.02 s | 10.2 (k = 4) | some from k = 8, all from 16 |

- **The wall is in the server, not the GPU.**
  - From 8 photos per batch, the capture step itself (`continue_for_sim_time`) stops returning
    after 0.26 s and takes 1 to 11 s.
  - From 16, every batch loses photos to the server's 5 s `GetImages()` timeout, even at 640×480
    RGB, where rendering costs almost nothing.
  - The cause: each `GetImages` holds one of the server's request threads while it waits for its
    capture, and the request that steps the clock queues behind them.
  - Team runs (4 drones) stay under the wall, but a swarm can't batch through `GetImages`.
- **Below the wall, the cost follows bytes, not pixels rendered.**
  - The whole path runs at about 30 MB/s: GPU readback, per-pixel repacking, serialization,
    transport and client decoding.
  - Image data travels as a msgpack array with one element per byte, not as binary. The Python
    client then decodes 22 MB into a list of ints: 400 ms per full payload photo.
- **What this changed in S1:** see the next section.

## Faster photos on one simulator (S1)

`patches/projectairsim-swarm-hooks.patch` changes the Project AirSim plugin only; no SimLibs
rebuild. `vivid2 unreal setup --airsim-root ... --apply-patch` applies it after the pilot hooks.

### What it adds

- **`CaptureBatch`, a scene service.** It takes one request for many cameras and waits for all of
  them on one server thread. It replies with every camera's images, with the pixels as msgpack
  binary.
  - `lockstep_fetch` (team and single-drone runs alike) uses it whenever the simulator answers
    `SwarmInfo`, and falls back to one `GetImages` per camera otherwise.
  - A batch goes out as at most 4 requests of about 8 cameras each (`team_runtime.batch_chunks`),
    because the server copies a reply several times while packing it.
  - The client unpacks replies itself (`team_runtime.unpack_reply`): Project AirSim's client would
    try to read the raw pixels as msgpack.
- **How a batch photo is taken.**
  - It is served by the camera's first capture at or after the request. The camera takes it at its
    next tick, without waiting for its capture interval.
  - It is drawn immediately (`CaptureScene`), not with the next frame's deferred captures.
    `OnRendered` is queued in the camera's tick, before the frame's deferred captures draw, so with
    a deferred capture it reads the previous capture's pixels.
  - Ordinary captures keep the stock behaviour. That lag affects an image type whose capture
    component stays active between photos, for example while something subscribes to it. VIVID 2's
    photos usually activate a fresh component, which draws immediately. This is from reading the
    engine source, not yet reproduced: an upstream issue to file.
- **Batch captures while paused.** They can also start while the game is paused: the scene stands
  still, so any frame shows the paused state.
  - A batch sent to a paused simulator is served without moving its clock: 12 photos in 0.7 s, every
    one stamped with the request time.
  - Render workers (S2) need exactly this: put the drones in place, then take their photos.
- **Three console variables**, all off by default:

  | Variable | What it does |
  |---|---|
  | `pas.Camera.ShrinkIdleTargets 1` | An idle camera's render targets stay 1×1; each capture grows them first. |
  | `pas.Camera.ReleaseIdleViewStates 1` | An idle camera drops its captures' rendering state, so temporal history and auto-exposure restart at each capture. |
  | `pas.Swarm.MaxCapturesPerFrame N` | At most N cameras start a batch capture in one frame; the rest start in the next frames. |

  Set them at launch: `VIVID2Env.exe ... -ExecCmds="pas.Camera.ShrinkIdleTargets 1, pas.Camera.ReleaseIdleViewStates 1, pas.Swarm.MaxCapturesPerFrame 4"`.

### Where the memory went

Each capture component keeps a full rendering state at its resolution after its first capture:
Project AirSim sets `bAlwaysPersistRenderingState`. With Lumen that is about 290 MB per
1920×1440 camera with three image types.

- That, not the render targets, is what grew when photos were taken: about 290 MB for every camera
  that had captured once, for good.
- A batch also renders all its captures in one frame, so their working sets add up.
- With all three variables set (4 per frame), 24 cameras photographed in turn kept the simulator at
  4.1 GB, against +4.6 GB for 16 cameras without them.
- In the forest clearing, the photos were the same as with persistent state: mean grey 116.7 against
  116.7, and the same capture-to-capture noise. Scenes that depend on auto-exposure adapting over
  several frames may differ.
- 128 stock drones (four cameras each) now load at 8.2 GB private and 5.3 GB GPU, and run at a
  real-time factor of 0.94. In S0, 64 of them used up the laptop's commit limit.

### Results (2026-11-22)

Same machine, map and scenario as S0. The packaged forest build has the swarm hooks; the batches go
through `CaptureBatch` with the three variables set (4 captures per frame). The puppets went from 24
to 48. The tables are in `runs/_bench_swarm/2026-11-22/photos_batch_idle/`.

| Payload | Image types | Best photos/s before (S0) | Photos/s at k = 48 | Per photo (fit) | Failed batches |
|---|---|---|---|---|---|
| 1920×1440 | RGB, depth, segmentation | 1.3 | 8.8 | 0.11 s (was 0.65) | none |
| 1920×1440 | RGB | 2.7 | 26 | 0.033 s | none |
| 960×720 | RGB, depth, segmentation | 3.7 | 19 | 0.047 s | none |
| 960×720 | RGB | 7.6 | 47 | 0.016 s | none |
| 640×480 | RGB, depth, segmentation | 7.2 | 22 | 0.040 s | none |
| 640×480 | RGB | 10.2 | 53 | 0.013 s | none |

- **The wall is gone.** Every batch up to 48 photos succeeds, and the capture step stays at
  0.25 s, against stalls of 1-11 s and timeouts from 8-16 photos before.
- **Decoding is free.** Python reads the binary pixels with `np.frombuffer`, against up to 400 ms
  per photo.
- **About 13 ms per capture remain, even for small images.** Most likely this is the synchronous
  GPU readback, one per image type, which stalls the render thread. Async readback is the next
  candidate, if render workers need more than about 50 photos/s per GPU.

## Authority and render workers (S2)

A team run can fly on one simulator and take its photos on others. In S2 every node runs on one
PC, so this shows the split works; it doesn't add GPU power yet (S3).

### Running it

1. Start the simulators on the run's map. The authority uses the default ports; each worker needs
   its own:

   ```
   VIVID2Env.exe /Game/VIVID2/Maps/ForestSAR -NoFrontEnd -windowed -ResX=320 -ResY=180 -ExecCmds="r.Streaming.PoolSize 400"
   VIVID2Env.exe /Game/VIVID2/Maps/ForestSAR -NoFrontEnd -windowed -ResX=640 -ResY=360 -topicsport=8999 -servicesport=9000
   ```

   The authority renders only its own window, so a small texture pool is enough: two default
   instances on a 32 GB laptop would leave little commit memory. `-NoFrontEnd` keeps a build's
   title screen off (builds without one ignore it): `vivid2` loads the scenes.
2. Describe the nodes in a cluster file (`sim_config/cluster_local2.jsonc`), and check them with
   `vivid2 cluster check sim_config/cluster_local2.jsonc`. It prints each node's build and request
   round trip.
3. Run a campaign with `--render-cluster`:

   ```
   vivid2 run --campaign campaigns/forest_team_v0.1.jsonc --agent coverage_gt --team central \
       --render-cluster sim_config/cluster_local2.jsonc
   ```

   Team runs only. A single-drone scenario flies as a team of one with `--team central`.

Every node needs a build with `patches/projectairsim-swarm-hooks.patch` (`SwarmInfo` version 2;
version 3 for real-time timing and compressed photos, S3).

### How it works (`vivid2/sim/cluster.py`)

- **The authority** is a normal Project AirSim instance that loads the run's scene with every drone
  lean and with no cameras. The drones fly there, on the run's only mission clock.
- **Each worker** loads the same scene with every drone as a non-physics puppet: no controller, no
  actuators, no collision.
  - Only the drones of its shard keep their cameras. Shards are planned by pixels per photo batch
    and the worker's `weight`.
  - A worker's clock runs on its own; nothing pauses or steps it.
- **Before the mission**, each worker's world gets the run's environment and segmentation IDs. Every
  camera settles its exposure on its worker.
- **A photo batch**, with the authority paused at T0:
  1. `SwarmSnapshot` returns every drone's pose and velocity at T0, in one request.
  2. Every worker puts all its puppets there (`SwarmSetPoses`, on the game thread before it
     replies), so teammates also show in each other's photos.
  3. Then each worker takes its shard's photos (`CaptureBatch`).
  4. Meanwhile the authority runs the capture step, T0 to T1. Rendering T0 overlaps the physics
     after it.
  5. Every photo shows the drones at T0 and is stamped T0. The worker's own capture time is kept as
     `worker_time_stamp`.
- **Gimbal and zoom commands** go to the drone's puppet on its worker. Trajectories and collisions
  come from the authority.
- **Failures.** Split photos have no fallback to photos taken with the simulator running, because
  puppets only move in batches.
  - A worker that fails a batch logs `render_node_lost`, the drones' agents get the error, and the
    run ends.
  - The run's `meta.json` records `render` (nodes, shards), and `frame_timing.render_wall_s` records
    the snapshot, placement and capture wall times.
  - A split run's config hash includes the split (mode and version, not the addresses), so it isn't
    mixed up with single-simulator results.

### A capture-queue fix found on the way

Project AirSim publishes a camera's images in capture order. A publish that waits more than 5 s
for an earlier capture gives up without leaving the queue, so that camera's queue stays stuck for
good:
- every later publish times out;
- once 24 captures are queued, the camera stops capturing.

On a running worker, a batch could start one capture with a pose time just before the request (a
capture that served nobody) and then another. After 48 batches, one camera got stuck this way.

The swarm hooks now:
- capture once per request, at the first pose at or after it;
- hand a capture that only batches want straight to them, without the publish queue;
- take another capture if one lacks an image type.

Photos are unchanged.

### Results (2026-11-22)

Same laptop: the authority and one worker on the RTX 5090 Laptop GPU, ForestSAR, 4 drones of
`forest_team_01`, payload photos (1920×1440 RGB, depth, segmentation).

| Check | Single simulator | Split |
|---|---|---|
| Camera position vs the drone's pose at T0 (hover and at 8 m/s) | 0.000 m | 0.000 m |
| Same, vs its pose after the step (T1), flying at 8 m/s | 1.70 m | 1.70 m |
| Hiker pixels in segmentation, four drones, three hover batches | 1159–1164, 564–569, 1029–1031, 649–654 | 1152–1156, 565–569, 1036–1037, 656–658 |
| Mean grey | 117.4–118.0 | 117.5–118.1 |
| Wall time per batch of 4 photos | 0.68 s | 0.70–0.78 s |
| Per batch: snapshot / placing 4 puppets | | 1 ms / 10–25 ms |

- **Photos show the T0 pose in both modes.** With the swarm hooks, a single simulator also takes
  batch photos while paused, before the step.
- **Hiker pixel counts agree within 1 %.** The hover positions differ by centimetres between the
  two flights.
- **On one GPU the split costs a little wall time and saves nothing.** Both instances share the
  same GPU and CPU. The gain comes in S3, with workers on other GPUs.

**A whole team run agrees.** `forest_team_01` with 4 drones, `coverage_gt --team central`, seed 0,
was flown once on one simulator and once split. Both runs used the three console variables of S1.

| | Single simulator | Split |
|---|---|---|
| Overall score | 86.12 | 86.11 |
| Mission / control | 63.6 / 76.9 | 63.6 / 76.7 |
| Photo batches, photos | 203, 712 | 203, 712 |
| Hikers found | 3 of 4 | 3 of 4 |
| Photos with a hiker in view | 59 | 59 |
| Wall time (480 s mission) | 9 min 2 s | 9 min 26 s |

The control score differs by 0.2: the drones' flights aren't bit-identical between runs, on one
simulator either.

## Render workers on the LAN, and real time (S3)

S3 adds what a split needs once its workers are other PCs:

- **Compressed photos.** Workers can compress photos before they cross the network (`photo_encoding`
  in the cluster file).
- **Real-time timing** (`vivid2 run --timing realtime`). Nothing is paused: the drones fly on while
  their photos are rendered and sent, as on a real drone.
- **A split benchmark**, `tools/bench_swarm.py split`, to measure a cluster before running on it.

Both need swarm hooks version 3: rebuild every node from the current patch.

### Setting up worker PCs

1. **Build once, on the PC with Unreal.** Apply the current patches and package the map group the
   runs use:

   ```
   vivid2 unreal setup --engine 5.8 --airsim-root <ProjectAirSim> --apply-patch
   powershell -ExecutionPolicy Bypass -File tools\package_env.ps1 -Group forest -Zip
   ```

   Copy the zip from `dist\` to each worker PC and unzip it there. Every node must run the same build:
   `vivid2 cluster check` warns when they differ.
2. **Let the authority's PC reach each worker.** On each worker PC:
   - Set its network to **Private** (Settings → Network & internet → the network → Network profile
     type). Windows marks a new network Public, and the rule below applies on private networks only.
   - From an administrator PowerShell, open the worker's ports to PCs on the local network:

     ```
     New-NetFirewallRule -DisplayName "VIVID2 render worker" -Direction Inbound -Protocol TCP -LocalPort 8989,8990 -RemoteAddress LocalSubnet -Action Allow -Profile Private
     ```

   - Windows also asks the first time the build listens: allow it on private networks. If that
     prompt was closed or cancelled, Windows added block rules for the program, and block rules win
     over the rule above. Remove them:

     ```
     Get-NetFirewallApplicationFilter | Where-Object Program -like '*VIVID2Env*' | Get-NetFirewallRule | Where-Object { $_.Direction -eq 'Inbound' -and $_.Action -eq 'Block' } | Remove-NetFirewallRule
     ```

   The simulator's ports take requests from anyone who can reach them, with no password. Keep the
   workers on a network you trust, never on a public one. A guest network usually blocks traffic
   between PCs anyway.
3. **Start each worker** on the run's map. A PC that runs one worker can use the default ports:

   ```
   VIVID2Env.exe /Game/VIVID2/Maps/ForestSAR -NoFrontEnd -RenderOffScreen -ExecCmds="pas.Camera.ShrinkIdleTargets 1, pas.Camera.ReleaseIdleViewStates 1, pas.Swarm.MaxCapturesPerFrame 4"
   ```

   - `-NoFrontEnd` keeps a build's title screen off (builds without one ignore it). While the title
     screen is on, the simulator listens only on its own PC (127.0.0.1), so no other PC can reach it.
   - `-RenderOffScreen` runs it without a window; its cameras still render. On a laptop, a small
     window kept in front (`-windowed -ResX=640 -ResY=360` instead) took single photos about 20%
     faster: Windows slows down a laptop's windowless background programs.
   - A second worker on the same PC (a second GPU, or spare capacity) needs its own ports:
     `-topicsport=8999 -servicesport=9000`.
4. **Start the authority** on the PC that runs `vivid2`. It renders no photos, so a small window and
   texture pool are enough:

   ```
   VIVID2Env.exe /Game/VIVID2/Maps/ForestSAR -NoFrontEnd -windowed -ResX=640 -ResY=360 -ExecCmds="r.Streaming.PoolSize 400"
   ```
5. **Describe the cluster:** copy `sim_config/cluster_lan.jsonc` and put in the workers' addresses.
   Give a faster PC a larger `weight`. A batch waits for its slowest worker, so a much slower PC
   needs a much smaller weight (see [A second PC over Wi-Fi](#a-second-pc-over-wi-fi-2026-12-27)).
6. **Check it, then measure it.** First check that this PC reaches each worker:

   ```
   Test-NetConnection <worker address> -Port 8990
   ```

   It should print `TcpTestSucceeded : True`. If it doesn't, check the worker's network profile and
   firewall (step 2), and that the worker listens on every address:
   `Get-NetTCPConnection -State Listen -LocalPort 8989,8990` on the worker should show `0.0.0.0`, not
   `127.0.0.1` (step 3). Then:

   ```
   vivid2 cluster check sim_config/my_cluster.jsonc
   python tools/bench_swarm.py split --cluster sim_config/my_cluster.jsonc --drones 24 --counts 4 8 16 24 --out runs/_bench_swarm/split
   ```

   The benchmark loads 24 puppets at survey height and times photo batches for each encoding, in
   lockstep and in real time. It writes `bench.md` with photos per second, MB per photo on the network,
   decode time, and in real time each photo's latency.
7. **Run:** `vivid2 run ... --team central --render-cluster sim_config/my_cluster.jsonc`, adding
   `--timing realtime` for real time.

### Compressed photos

A worker compresses each image on its own CPU before sending it, as the cluster file's
`photo_encoding` asks:

| `photo_encoding` | Colour | Depth, segmentation | MB per 1920×1440 payload photo | Photos the same? |
|---|---|---|---|---|
| `raw` (default) | raw | raw | 22.1 | yes |
| `lossless` | raw | PNG | 8.6–9.4 | yes, pixel for pixel |
| `jpeg` | JPEG (`jpeg_quality`, default 90) | PNG | 1.2–2.3 | colour differs by about 3 grey levels on average |

Measured on ForestSAR at survey height: one capture was sent both raw and compressed in the same
`CaptureBatch`, then decoded and compared. The sizes vary with the view; denser forest compresses
less.

- **Depth and segmentation compress very well.** Depth PNG is 13–28 times smaller (0.2–0.4 MB) and
  segmentation about 150 times smaller (0.05 MB). Both decode to exactly the raw pixels.
- **Colour doesn't compress losslessly.** A rendered forest shrinks only 1.4 times as PNG, and it costs
  65 ms to decode, so `lossless` sends colour raw.
  - JPEG 90 makes colour 8 times smaller (0.95–1.1 MB) and decodes in 12–17 ms.
  - The cost is a mean difference of 2.9–3.9 grey levels from the raw image, up to about 80 at sharp
    edges.
- **Over 1 Gb/s Ethernet** (about 110 MB/s), the network caps a cluster at about:
  - 5 photos per second raw;
  - 13 per second lossless;
  - 80 per second with JPEG.

  One laptop GPU renders about 9 full payload photos per second (S1), so `jpeg` keeps the network
  from being the limit. `lossless` is fine for a few workers.
- **`jpeg` changes the photos, so it is part of a run's config hash.** `raw` and `lossless` give the
  same photos and the same hash.

### Real-time timing

In lockstep, every photo batch pauses the mission clock, so mission time doesn't depend on how fast
the machines are. In real time, nothing pauses:

- **Taking a photo.** A drone that asks for one gets each camera's next capture while the whole team
  flies on.
  - Every photo is stamped with the time of the pose it shows.
  - Its frame record says how much mission time later its agent got it (`latency_s`).
- **VIVID 2's own work costs mission time too.** Ground truth, the JPEG for vision models, and
  logging all happen while the clock runs.
- **Results depend on the machines.** A run's `meta.json` records its `timing`, and
  `frame_timing` holds:
  - `rtf`, mission seconds per wall second;
  - latency percentiles;
  - the relay's rate.
- **Real-time timing is part of the config hash.**

On one simulator, a batch is a `CaptureBatch` sent while the clock runs. With a render split, the
workers need the drones' poses all along, not only at batch time:

- **The pose relay.** A thread (`PoseRelay`, `relay_hz`, default 30) takes the authority's snapshot
  and places every worker's puppets there, with the snapshot's time, over its own connections.
  Workers keep each puppet's pose time.
- **Stamping.** A photo carries the pose time of the placement it shows (`pose_time_ns`), and VIVID 2
  stamps it with that.
  - So a photo shows exactly the poses of one authority time: the drone's own, and those of any
    teammate in view.
  - The photo can be up to one relay period (33 ms) older than the request.
- **Failures.** A relay that can't place the puppets for 3 s stops. The run's next photo batch then
  fails with `render_node_lost`.

The relay is plain Python and takes two requests per worker per cycle. Copying 100 drones' poses at
30 Hz is about 0.5 MB/s per worker (16 KB a cycle).

### Results (2026-11-23)

Same laptop as before: the authority and one worker on the RTX 5090 Laptop GPU, ForestSAR, swarm hooks
3. The tables are in `runs/_swarm_s3/`.

**A photo in real time shows exactly its stamped pose.** The four drones flew north at 8 m/s while
batches of four payload photos were taken with nothing paused:
- Every photo's camera position equalled the relayed pose of its stamp (0.000 m).
- Every image type of a photo had the same stamp.
- The relay ran at 29.0–29.5 of 30 Hz, each cycle taking 18–24 ms (p50), and the authority kept a
  real-time factor of 0.99.

**Team runs**: `forest_team_01` with 4 drones, `coverage_gt --team central`, seed 0. The splits
use `lossless` photos.

| | Lockstep split | Real-time split | Real time, one simulator |
|---|---|---|---|
| Overall score | 86.11 (S2: 86.11) | 78.95 | 78.97 |
| Photo batches, photos | 203, 712 (S2: the same) | 195, 394 | 205, 489 |
| Hikers found | 3 of 4 | 2 of 4 | 2 of 4 |
| Mission time (the agent's plan ends) | 366 s | 366 s | 366 s |
| Real-time factor | 0.64 (paused for photos) | 0.99 | 0.99 |
| Photo latency, pose to agent (p50 / p90 / max) | 0 (paused) | 1.09 / 1.27 / 1.47 s | 0.97 / 1.17 / 1.46 s |
| Relay | | 30.0 Hz, no failures | |
| MB per photo on the network | 9.3 (S2, raw: 22.1) | 9.3 | |

- **The lockstep split is unchanged by S3.**
  - With `lossless` photos it scored the same as S2, with the same batches and photos.
  - Its wall time was 9 min 28 s, against 9 min 26 s in S2.
  - Its config hash differs from S2's only because `SIM_VERSION` changed in between.

- **Real time on one laptop costs a second per photo.** Both simulators share the GPU, so the latency
  breaks down as:
  - 0.38 s to render and deliver one photo, plus 0.15 s for each more photo in the batch;
  - 0.44 s for VIVID 2's own work on the photo (ground truth, JPEG), which lockstep hides by pausing.
- **The coverage agent then took 45% fewer photos.** That left gaps in its lawnmower, so it found two
  hikers instead of three.
- **On one simulator, a lone photo takes 0.21 s to render and deliver** (0.58 s to its agent). The split
  adds about 0.17 s here, because both simulators share the GPU.
- **Faster workers shorten the render part.** VIVID 2's own part could be cut by handing the agent its
  photo before the logging is done.

**An off-screen worker** (`-RenderOffScreen`, no window) renders the same.
`tools/bench_swarm.py split` was run with 8 puppets on one off-screen worker, sharing the laptop's GPU
with the authority. Every batch succeeded:

| | 1 photo | 4 photos | 8 photos |
|---|---|---|---|
| Lockstep, photos/s (raw / lossless / jpeg) | 2.9 / 2.1 / 2.5 | 3.5 / 3.4 / 4.6 | 4.1 / 5.0 / 5.3 |
| Real time, photos/s (raw / lossless / jpeg) | 4.1 / 3.0 / 2.9 | 5.1 / 5.3 / 5.9 | 5.0 / 5.8 / 6.5 |
| Real time, latency (raw / lossless / jpeg) | 0.24 / 0.32 / 0.34 s | 0.77 / 0.78 / 0.67 s | 1.57 / 1.35 / 1.20 s |

On one machine the network costs nothing, so compression only adds its encoding and decoding time,
which batches of more photos spread over more threads. Its gain is for workers on other PCs. The
tables are in `runs/_bench_swarm/2026-11-23/split_local_offscreen/`.

### A second PC over Wi-Fi (2026-12-27)

A second laptop (RTX 3060 Laptop GPU, 6 GB) ran a render worker over home Wi-Fi, and the authority
stayed on the RTX 5090 Laptop. Both ran the same packaged forest build; `vivid2 cluster check`
measured a 2.3 ms round trip. Photos are full payload photos (1920×1440 colour, depth and
segmentation) of puppets at survey height, 3 batches a row. Every batch succeeded. The tables are in
`runs/_bench_swarm/2026-12-27/`.

**The remote worker alone** (8 puppets):

| | 1 photo | 4 photos | 8 photos |
|---|---|---|---|
| Lockstep, photos/s (raw / lossless / jpeg) | 0.70 / 0.76 / 1.03 | 0.89 / 1.19 / 1.49 | 0.94 / 1.34 / 1.87 |
| Real time, latency (raw / lossless / jpeg) | 1.29 / 1.45 / 1.16 s | 5.05 / 3.47 / 2.70 s | 8.09 / 5.88 / 4.85 s |

That is about a third of what a worker on the authority's laptop delivers (5.3 jpeg photos/s in 8-photo
batches, above). The Wi-Fi moved about 30 MB/s, so raw photos were limited by the network, but jpeg
photos were not.

**Where the time goes:** photos of a single image type, in 8-photo batches (photos/s):

| | Remote worker (RTX 3060 Laptop) | Worker on the authority's laptop |
|---|---|---|
| Colour only, jpeg | 6.7 | 15.8 |
| Colour only, raw | 2.4 | 12.0 |
| Depth only, PNG (`lossless`) | 4.0 | 14.0 |
| Depth only, raw | 3.2 | 14.1 |
| Full photo, jpeg | 1.9–2.0 | 6.4 |

- **The remote worker's GPU was mostly idle**: Task Manager showed 0–8%. Its time goes to CPU work on
  each image, above all compressing depth and segmentation to PNG, and to the network.
- **Colour-only jpeg photos ran at 6.7 photos/s there** (0.34 s for a lone photo, against 0.26 s on the
  authority's laptop). A slower PC suits colour-only cameras.
- **Sending depth raw instead doesn't help over Wi-Fi.** The extra megabytes cost about as much time as
  the compression saves. Over gigabit Ethernet, raw depth would be the faster choice.
- **A small window kept in front** (`-windowed -ResX=640 -ResY=360`) took a lone photo in 0.78 s
  against 0.97 s with `-RenderOffScreen`. Batches of 8 ran at the same speed.

**Two workers** (16 puppets): a second, off-screen worker ran on the authority's laptop (ports
8999/9000), next to the remote one.

| | 4 photos | 8 photos | 16 photos |
|---|---|---|---|
| Laptop worker alone: lockstep photos/s (jpeg / lossless) | 5.6 / 3.9 | 6.4 / 4.7 | 5.1 / 4.4 |
| Both, weights 3:1 | 3.2 / 2.5 | 3.8 / 3.5 | 5.7 / 4.1 |
| Both, weights 5:1 | 4.8 / 4.2 | 6.1 / 4.7 | 6.0 / 5.8 |
| Laptop worker alone: real-time latency (jpeg) | 0.90 s | 1.32 s | 2.95 s |
| Both, weights 3:1 | 1.22 s | 2.24 s | 2.92 s |
| Both, weights 5:1 | 0.82 s | 1.59 s | 2.49 s |

- **A batch waits for its slowest worker.** Weights decide whose cameras each worker renders. At 3:1
  the remote worker took one photo in four, and its fixed cost of about a second per batch held every
  batch back.
- **At 5:1, 16-photo batches ran 19% faster** (jpeg; 30% lossless) **and arrived 16% sooner in real
  time.** Smaller batches gained nothing:
  - with 4 photos, all of them went to the laptop's worker;
  - with 8, the remote worker's one photo set the pace.
- **So a much slower worker pays off only with big batches,** or with colour-only cameras. Measure a
  cluster with `bench_swarm split` before choosing its weights.

## Big fleets (S4)

S0 to S3 made the photos scale. S4 makes the rest scale: flying the drones, laying out their pads,
the reference team, the photos of agents that don't look at pixels, and the metrics.

### The thread wall

Project AirSim's moves (`move_on_path_async`, `takeoff_async`, `land_async`,
`move_by_velocity_async` with a duration) hold one of the sim server's threads until the drone gets
there. There are eight of them. A probe request that takes a millisecond on an idle server waited:

| Drones hovering 20 s at once | Probe request | All moves done |
|---|---|---|
| 8 | 20.2 s | 20 s |
| 24 | about 20 s, three times | 63 s (in waves of 8) |

So beyond eight drones the moves queue, and while they fly every other request waits too: the
clock step, photos, poses.

**Why eight.** The server runs each request's handler on the network thread that read it.
Project AirSim's service socket is nng (1.11), and on Windows nng reads sockets on a pool of I/O
completion threads, `min(CPUs, 8)` of them (`NNG_MAX_POLLER_THREADS`). A finished read is handed
on synchronously, from the TCP transport to the REP protocol to the waiting request context
(`nni_aio_finish_sync` at each step), and that context's callback is the server's `JobRunner`,
which calls the handler. So the handler runs on the I/O thread, and nng's 16 task threads are
never used for it. With eight moves in flight every I/O thread is inside a handler, and no socket
in the process is read until one ends: not even another client's. Measured with 10 drones each
hovering 15 s: all eight `nng:iocp` threads spun at full CPU, all sixteen `nng:task` threads were
idle, and the moves ended in two waves (8, then 2) at 31 s. The same eight is why a batch of 8
`GetImages` (each waits for its capture) stalls the clock step (Phase S0).

More threads wouldn't fix it either. nng can be given more I/O threads, but a move's wait spins
(`FunctionCaller::WaitForInterval` yields in a loop), so every move in flight burns a CPU core, and
a hundred of them would starve the simulation.

### Swarm flight (swarm hooks version 4)

With swarm flight a drone's controller is `swarm-flight-api`: the same simple_flight flight
controller, plus a path follower in the plugin that runs on the physics clock, 50 times a second
of sim time. It is a port of simple_flight's own `MoveOnPath` follower (its lookahead and braking),
with take-off, landing, turns, hovering, arming and disarming. Two requests fly any number of drones:

- `SwarmFly` gives each listed drone its next task and returns at once (a new task replaces the
  old one);
- `SwarmSnapshot` (one a beat) has every drone's pose and how its task is going: pending, active,
  done, timeout or failed.

In VIVID 2, `vivid2/sim/swarm_flight.py` has `FlightHub` (one snapshot serves every drone's wait)
and `SwarmController`, which has the reference controller's interface, so agents fly the same
either way. One difference: a path flown with the `travel` heading is flown in one go, turning to
each leg's bearing on the way, where the stock controller stops at every waypoint. A drone just
spawned settles on its pad for about a second, and simple_flight refuses to take off while it
moves, so the controller tries the take-off again for up to 5 s.

The scenario's `"swarm": {"flight": ...}` chooses:

- `auto` (the default): swarm flight for fleets of more than four, stock moves up to four, as before;
- `swarm`: always swarm flight;
- `stock`: always stock moves.

Swarm flight needs a build with the swarm hooks at version 4 (`patches/projectairsim-swarm-hooks.patch`;
`vivid2 unreal setup` says when a build is older). A run with swarm flight records `"flight": "swarm"`
in `meta.json`.

**It flies like the stock moves.** Four drones flew the same survey path both ways (ForestSAR, a
lawnmower of 100 m legs 30 m apart at 6 m/s, 40 m above the highest ground, lockstep in 100 ms steps):

| | Swarm flight | Stock moves |
|---|---|---|
| Real-time factor | 0.991 | 0.989 |
| Distance from the path: p50 / p95 / max | 0.45 / 1.25 / 2.11 m | 0.45 / 1.23 / 2.06 m |
| End point error: median / max | 0.88 / 0.99 m | 1.02 / 1.23 m |

The two tracks stayed within 0.80 m of each other at the same sim time (0.66 m median).

**It scales.** Fleets on TestYard flew that path together, starting in the air 45 m up, in lockstep
100 ms steps on the RTX 5090 Laptop. Each step's probe request measures how long anything else waits:

| Drones | Real-time factor | Paths done | Probe: median / max | Snapshot (median) |
|---|---|---|---|---|
| 32 | 0.92 | 32 of 32 | 3 / 6 ms | 2 ms |
| 64 | 0.87 | 64 of 64 | 7 / 12 ms | 4 ms |
| 128 | 0.64 | 128 of 128 | 20 / 31 ms | 11 ms |

Every drone ended within 0.97 m of its last waypoint. At 128 drones the physics sets the pace (every drone's
physics and flight controller, every 3 ms step, on the one game thread), not the requests.

**Stock moves can stop a paused clock for good.** The same test with 16 drones on stock moves never
got going. Each drone's move was sent while the clock was paused, held a server thread, and could
only end once the clock ran; so the request to run the clock found no thread left, and nothing moved
again (stopped after 16 minutes). Any eight moves sent while paused would do this. Four drones on
stock moves worked (above). That is why fleets of
more than four fly with swarm flight unless the scenario says otherwise.

A first try on ForestSAR took off from a 12 m grid of pads in the forest, and drones there flew into
the birches. Where the pads are is the scenario's job, next.

### Pads and the reference team's columns

`fleet.size` goes up to 256, and `fleet.layout` places the pads:

- `grid` (the default): up to four drones as before, more on a near-square grid around `dut_start`,
  `spacing_m` apart;
- `lanes`: the search area is cut into one west-east strip per drone, and each drone's pad is in the
  middle of its own strip, on `dut_start`'s north (the strips must be at least `spacing_m` wide);
- `ring`: a circle, the first pad due north.

The reference team (`coverage_gt` and friends with `--team`) reaches its strips over transit layers,
one per drone, which would put 64 drones 450 m up. So teams of more than four fly in **columns**:
each drone's pad must be in its own strip (`lanes`), and the drone climbs, searches and lands inside
that strip. No two drones' ways cross at any size. Before a closer look a drone waits until no
teammate is within a layer (`min_separation_m` + 2 m) of the spot, and it tells its position only
to the two drones beside it (a broadcast to everyone would grow with the square of the team). The
team refuses to start if a pad is out of its strip or if two strips' lanes are closer than a layer.

### The oracle sensor tier

A team of a hundred drones photographing every second needs more GPU frames than a few PCs render.
An agent that reads ground truth (the reference oracle, [rules.md](rules.md)) doesn't look at the
pixels, so with `"swarm": {"sensor_tier": "oracle"}` its photos are not rendered
(`vivid2/sim/oracle.py`):

- a photo takes the same capture step of mission time as a rendered one;
- the camera's pose is the drone's pose, with the camera's mount and gimbal;
- every target whose box (0.6 × 0.6 × 1.7 m) is in the image gets a ground-truth entry, as with the
  simulator's annotations. Half the box's pixels in the image count as visible, so the usual pixel
  threshold decides. A target the terrain hides (on the line of sight, over the elevation model)
  has none;
- trees, buildings, fog and the dark hide nothing, and distractors, fires and clues are not seen.

So the oracle tier is an upper bound, on its own track: only agents that read ground truth can fly
it, and its runs record `"sensor_tier": "oracle"` (in `meta.json` and its `rules`). It skips the
exposure settling and segmentation setup, which take real photos with each drone. Frames are
recorded as usual, with no image and no depth (`gt_version` 2: pixels, no contrast).

### The team's clock

Every read of Project AirSim's clock is a blocking request (about 4 ms), and a team's agents read
it all the time. In a 48-drone run they read it 12,054 times in 140 s: 44 s blocked on the event
loop all the agents share. So they missed two photo beats in three (20 batches where there should
have been about 60). A team run now asks the simulator at most once every 20 ms of wall time and
shares the answer (`team_runtime.SimClock`); a batch's own times are still read exactly. The same
run then read the clock 546 times and kept its 1 s beat: 47 batches, 2,155 photos. This changes
team runs' config hashes (`FLEET_VERSION` 3).

### Metrics that scale

- The closest approach between drones is computed for all pairs at once.
- Coverage tests only the cells each photo can reach: a bounding box, or for a tilted camera the
  range out to which a person can be resolved. The result is the same as testing every cell.
- Each drone's first find (`team.per_drone.<id>.first_find_s` and `finds`) is in the team section.

### A swarm scenario

`scenarios/swarm/testyard_swarm_01.jsonc` (campaign `campaigns/swarm_v0.1.jsonc`) has six hikers in
open ground over 380 × 560 m of TestYard. Teams of 16, 32 and 48 drones search it from a row of
pads south of the yard (`lanes`), with swarm flight and oracle photos:

```
vivid2 run --campaign campaigns/swarm_v0.1.jsonc --agent coverage_gt --team central
```

**Results (2026-12-27):** `coverage_gt` with the swarm4 test build on the RTX 5090 Laptop, seed 0.
The central and distributed teams gave the same results (central shown):

| Drones | Found | All found at | Mission | Wall time | Real-time factor | Photos | Closest approach |
|---|---|---|---|---|---|---|---|
| 16 | 6 of 6 | 59.3 s | 133 s | 136 s | 0.98 | 718 | 34.1 m |
| 32 | 6 of 6 | 59.4 s | 133 s | 142 s | 0.94 | 1,442 | 17.5 m |
| 48 | 6 of 6 | 59.3 s | 133 s | 143 s | 0.94 | 2,155 | 11.7 m |

- Every run had no collisions, no separation violations and no failed moves, and every drone came
  home. Every drone kept the 1 s photo beat (46 to 49 batches a run).
- The oracle photos took 0.1 s of wall time in a whole run.
- The distributed 48-drone team sent 2,512 messages (3,892 deliveries). Broadcasting every
  position to everyone would have been about 300,000 deliveries.
- **The find time doesn't fall with team size here.** Above about 12 drones each drone flies a
  single 380 m lane (the camera sees 59 m across from 35 m up), so the northernmost hiker sets the
  time. The scenario tests that a big team flies safely and keeps real time; a team-scaling
  benchmark for 48 drones needs an area about 2.3 km wide (47 m of lane spacing per drone), larger
  than TestYard's 600 m ground.
