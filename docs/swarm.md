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
| S2 | Authority and one render worker on one PC. |
| S3 | Render workers on LAN PCs, and the real-time mode. |
| S4 | Swarm scenarios, metrics, and a cheaper "oracle" sensor tier for drones that don't need pixels. |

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
