"""Benchmark: how far one Project AirSim instance goes with many drones and cameras.

Swarm mode, phase S0 (docs/swarm.md). Two sweeps against a simulator that is already running on
the scenario's map (packaged build or editor):

  authority  N simple_flight drones on a grid of pads, no photos. Measures scene load time, GPU
             memory and the real-time factor over a stretch of sim time, for three sensor sets:
               full       the stock robot config (the Chase view streams from Drone1 only)
               lean       without the sensors nothing reads (IMU, GPS, barometer, magnetometer)
               authority  lean, and no cameras but Drone1's Chase view (what a physics authority
                          that renders nothing would run)
             (a fourth set, worker, keeps the payload camera too: what the photo sweep's puppets carry)
  photos     N non-physics drones standing still at survey height, each with its payload camera
             (what a render worker holds).
             Lockstep photo batches of k payload photos, as a team run takes them: wall time per
             batch, failures, bytes per photo, decode time, and when each photo arrives after the
             capture step. Sweeps resolution and image types.

  split      The same puppets on a render split (phase S3): an authority holding N lean drones at
             survey height and the render workers of a cluster file, which share out the cameras.
             Photo batches of k payload photos for each photo encoding (raw, lossless, jpeg), in
             lockstep (pause, snapshot, place, capture step) and in real time (pose relay running,
             nothing paused): wall time, photos/s, MB per photo on the network, decode time, and in
             real time each photo's latency from its pose and the relay's rate.

    python tools/bench_swarm.py authority --sizes 1 4 16 32 64 100 128 --out runs/_bench_swarm/authority
    python tools/bench_swarm.py photos --drones 24 --counts 1 2 4 8 12 16 20 24 \
        --res 1920x1440 960x720 640x480 --types 0,1,3 0 --out runs/_bench_swarm/photos
    python tools/bench_swarm.py split --cluster sim_config/cluster_lan.jsonc --drones 48 \
        --counts 4 8 16 32 48 --out runs/_bench_swarm/split

Writes bench.json (every measurement, appended to after each step) and bench.md (tables) to --out.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CAMERA = "Payload"
VIEW_CAMERA = "Chase"
SENSOR_SETS = ("full", "lean", "authority", "worker")
# How to decode each image type (runner.py decodes 0, 1 and 3 the same way).
DECODE = {0: (np.uint8, 3), 1: (np.uint16, 1), 2: (np.uint16, 1), 3: (np.uint8, 3)}


# --------------------------------------------------------------------------- scenes


def grid_offsets(n: int, spacing_m: float) -> List[Tuple[float, float]]:
    """(dn, de) of ``n`` drones on a near-square grid centred on (0, 0), row by row."""
    if n <= 0:
        return []
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    return [((r - (rows - 1) / 2) * spacing_m, (c - (cols - 1) / 2) * spacing_m)
            for r, c in (divmod(i, cols) for i in range(n))]


def parse_res(text: str) -> Tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def parse_types(text: str) -> List[int]:
    return sorted({int(t) for t in text.split(",") if t.strip()})


def set_capture(robot: Dict[str, Any], camera: str, res: Optional[Tuple[int, int]] = None,
                types: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Set ``camera``'s resolution and which image types it captures (in place; returns robot).

    Types left out are switched off, so the simulator allocates no render target for them.
    """
    cam = next((s for s in robot.get("sensors", []) if s["id"] == camera), None)
    if cam is None:
        raise ValueError(f"robot config has no camera '{camera}'")
    have = {c["image-type"] for c in cam["capture-settings"]}
    if types is not None and not set(types) <= have:
        raise ValueError(f"camera '{camera}' has no capture settings for image types {sorted(set(types) - have)}")
    for c in cam["capture-settings"]:
        if res is not None:
            c["width"], c["height"] = int(res[0]), int(res[1])
        if types is not None:
            c["capture-enabled"] = c["image-type"] in types
    return robot


def swarm_scene(run, sim_cfg: str, terrain, n: int, *, sensors: str = "full", physics: str = "fast",
                altitude_m: Optional[float] = None, spacing_m: float = 10.0,
                res: Optional[Tuple[int, int]] = None, types: Optional[Sequence[int]] = None,
                update_rate_ns: Optional[int] = None) -> Tuple[Dict[str, Any], List[List[float]]]:
    """The run's scene with Drone1 cloned into Drone1..DroneN on a grid around the start.

    ``physics``: "fast" (the robot config as it is: simple_flight drones on pads on the ground)
    or "none" (non-physics puppets, see ``scene_builder.puppet_robot``). ``altitude_m``: put the
    drones that far above the start's ground instead of on it (a flat survey plane).
    Returns the scene and each drone's NED position.
    """
    from vivid2.sim.scene_builder import _fmt3, build_scene, lean_robot, puppet_robot
    from vivid2.terrain import snap_to_ground

    if sensors not in SENSOR_SETS:
        raise ValueError(f"sensors must be one of {SENSOR_SETS}, not {sensors!r}")
    if physics not in ("fast", "none"):
        raise ValueError(f"physics must be 'fast' or 'none', not {physics!r}")
    scene = build_scene(run, sim_cfg, run.resolved_targets(terrain), run.resolved_distractors(terrain),
                        run.resolved_start(terrain))
    base = next(a for a in scene["actors"] if a.get("name") == "Drone1")
    others = [a for a in scene["actors"] if a is not base]
    robot = base["robot-config"]
    if sensors == "lean":
        robot = lean_robot(robot)
    elif sensors == "authority":
        robot = lean_robot(robot, keep_cameras=[VIEW_CAMERA])
    elif sensors == "worker":
        robot = lean_robot(robot, keep_cameras=[CAMERA, VIEW_CAMERA])
    if res is not None or types is not None:
        set_capture(robot, CAMERA, res, types)
    if physics == "none":
        robot = puppet_robot(robot)
    if update_rate_ns is not None:
        scene["clock"]["real-time-update-rate"] = int(update_rate_ns)

    start = run.spec["dut_start"]["ned"]
    ground = float(terrain.down_at(start[0], start[1]))
    robots, positions = [], []
    for i, (dn, de) in enumerate(grid_offsets(n, spacing_m)):
        ned = [float(v) for v in snap_to_ground([start[0] + dn, start[1] + de, start[2]], terrain,
                                                run.authored_ground_down_m)]
        if altitude_m is not None:
            ned[2] = ground - float(altitude_m)
        a = copy.deepcopy(base)
        a["name"] = f"Drone{i + 1}"
        a["origin"] = {"xyz": _fmt3(ned), "rpy-deg": base["origin"]["rpy-deg"]}
        a["robot-config"] = copy.deepcopy(robot)
        if i > 0:  # one live view is enough; every streaming Chase camera renders all the time
            for s in a["robot-config"]["sensors"]:
                if s["id"] == VIEW_CAMERA:
                    for c in s.get("capture-settings", []):
                        c["streaming-enabled"] = False
        robots.append(a)
        positions.append(ned)
    scene["actors"] = robots + others
    return scene, positions


# --------------------------------------------------------------------------- measurements


def gpu_memory_mib() -> Optional[int]:
    """GPU memory in use on GPU 0, all processes (None without nvidia-smi)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def commit_free_mib() -> Optional[int]:
    """Commit charge still available on this Windows machine (RAM + page file), MiB.

    When it runs out every process's allocations fail, not just the simulator's (64 drones of the
    stock robot config used it up on a 32 GB laptop and the simulator died: 2026-11-22).
    """
    if sys.platform != "win32":
        return None
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MemoryStatusEx()
    st.dwLength = ctypes.sizeof(MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return int(st.ullAvailPageFile // 2**20)


def process_private_mib(name: str) -> Optional[int]:
    """Private (committed) memory of the processes called ``name`` on this machine, MiB."""
    if not name or sys.platform != "win32":
        return None
    cmd = f"(Get-Process -Name '{name}' -ErrorAction SilentlyContinue | Measure-Object PagedMemorySize64 -Sum).Sum"
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=20)
        text = out.stdout.strip()
        return int(int(text) // 2**20) if text else None
    except Exception:
        return None


def predict_private_mib(points: Sequence[Tuple[int, int]], n: int) -> Optional[float]:
    """The simulator's private memory with ``n`` drones, extrapolated from (drones, MiB) points."""
    pts = sorted(set(points))
    if len({p[0] for p in pts}) < 2:
        return None
    k = np.array([p[0] for p in pts], float)
    m = np.array([p[1] for p in pts], float)
    slope, intercept = np.polyfit(k, m, 1)
    if slope <= 0:  # noise: more drones never need less
        return float(m.max())
    return float(intercept + slope * n)


def memory_check(points: Sequence[Tuple[int, int]], n: int, current_mib: Optional[int],
                 free_mib: Optional[int], reserve_mib: int) -> Optional[str]:
    """Why loading ``n`` drones would be unsafe (None if it looks safe or can't be told).

    The new scene's memory is predicted from earlier loads; what the current scene holds is
    counted as freed, since a load replaces it.
    """
    if free_mib is None:
        return None
    if free_mib < reserve_mib:
        return f"only {free_mib} MiB of commit free (reserve {reserve_mib})"
    predicted = predict_private_mib(points, n)
    if predicted is None or current_mib is None:
        return None
    need = predicted - current_mib
    if free_mib - need < reserve_mib:
        return (f"{n} drones need about {predicted:.0f} MiB (now {current_mib}); "
                f"{free_mib} MiB of commit free would leave less than the {reserve_mib} MiB reserve")
    return None


def measure_rtf(world, sim_s: float) -> Dict[str, float]:
    """Run ``sim_s`` of sim time from a pause and time it: sim seconds per wall second."""
    world.pause()
    t0 = int(world.get_sim_time())
    w0 = time.perf_counter()
    t1 = int(world.continue_for_sim_time(int(round(sim_s * 1e9)), True))
    wall = time.perf_counter() - w0
    world.resume()
    sim = (t1 - t0) / 1e9
    return {"sim_s": round(sim, 3), "wall_s": round(wall, 3), "rtf": round(sim / wall, 3) if wall > 0 else None}


async def photo_batch(client, world, drones, camera: str, types: List[int], step_ns: int,
                      register_s: float, timeout_s: float) -> Dict[str, Any]:
    """One lockstep batch: pause, one GetImages per drone, one capture step, all replies, resume.

    The same protocol as ``team_runtime.lockstep_fetch``, timed per photo.
    """
    w0 = time.perf_counter()
    await asyncio.to_thread(world.pause)
    t_req = int(await asyncio.to_thread(world.get_sim_time))
    socks, futs = [], []
    arrivals: List[float] = [float("nan")] * len(drones)
    out: Dict[str, Any] = {"n": len(drones), "ok": [], "errors": [], "bytes": [], "decode_s": [],
                           "stamp_after_request_s": []}
    try:
        for i, d in enumerate(drones):
            req = {"method": f"{d.sensors_topic}/{camera}/GetImages", "params": {"image_type_ids": types},
                   "version": 1.0}
            sock = client.socket_services.new_context()
            socks.append(sock)
            await sock.asend(client.preprocess_request(req))
            f = asyncio.ensure_future(sock.arecv_msg())
            f.add_done_callback(lambda _f, i=i: arrivals.__setitem__(i, time.perf_counter()))
            futs.append(f)
        await asyncio.sleep(register_s)
        w_step = time.perf_counter()
        t_fetched = int(await asyncio.to_thread(world.continue_for_sim_time, step_ns, True))
        w_stepped = time.perf_counter()
        await asyncio.wait(futs, timeout=timeout_s)
        for i, f in enumerate(futs):
            if not f.done():
                out["ok"].append(False)
                out["errors"].append(f"Drone{i + 1}: no reply in {timeout_s} s")
                continue
            try:
                data = {int(k): v for k, v in client.postprocess_response(f.result()).items()}
            except Exception as e:  # the server's own GetImages timeout or error
                out["ok"].append(False)
                out["errors"].append(f"Drone{i + 1}: {e!r}")
                continue
            from vivid2.runner import _decode

            missing = [t for t in types if not data.get(t)]
            rgb = data.get(types[0])
            stamp = int(rgb["time_stamp"]) if rgb else None
            ok = not missing and stamp is not None and t_req <= stamp <= t_fetched
            out["ok"].append(ok)
            if missing:
                out["errors"].append(f"Drone{i + 1}: no image of type {missing}")
            elif not ok:
                out["errors"].append(f"Drone{i + 1}: stamp {stamp} outside [{t_req}, {t_fetched}]")
            d0 = time.perf_counter()
            nbytes = 0
            for t, msg in data.items():
                if msg:
                    nbytes += len(msg["data"])
                    dtype, ch = DECODE.get(t, (np.uint8, 3))
                    _decode(msg, dtype, ch)
            out["decode_s"].append(time.perf_counter() - d0)
            out["bytes"].append(nbytes)
            if stamp is not None:
                out["stamp_after_request_s"].append((stamp - t_req) / 1e9)
        out["sim_step_s"] = (t_fetched - t_req) / 1e9
        out["wall_step_s"] = w_stepped - w_step
        out["arrival_after_step_s"] = [a - w_stepped for a in arrivals]
    finally:
        for f in futs:
            if not f.done():
                f.cancel()
        for s in socks:
            s.close()
        await asyncio.to_thread(world.resume)
    out["wall_s"] = time.perf_counter() - w0
    return out


async def photo_batch_capture(client, world, drones, camera: str, types: List[int], step_ns: int,
                              register_s: float, timeout_s: float) -> Dict[str, Any]:
    """One lockstep batch as CaptureBatch requests (swarm hooks), split as ``lockstep_fetch`` splits
    them (``team_runtime.batch_chunks``), timed like ``photo_batch``. A photo arrives with its
    request's reply."""
    from vivid2.runner import _decode
    from vivid2.team_runtime import BATCH_REPLY_EXTRA_S, batch_chunks, unpack_reply

    scene = drones[0].sensors_topic.split("/robots/")[0]
    w0 = time.perf_counter()
    await asyncio.to_thread(world.pause)
    t_req = int(await asyncio.to_thread(world.get_sim_time))
    out: Dict[str, Any] = {"n": len(drones), "ok": [], "errors": [], "bytes": [], "decode_s": [],
                           "stamp_after_request_s": []}
    chunks = batch_chunks(len(drones))
    socks, futs = [], []
    arrivals: List[float] = [float("nan")] * len(chunks)
    try:
        for c, chunk in enumerate(chunks):
            req = {"method": f"{scene}/CaptureBatch", "version": 1.0,
                   "params": {"requests": [{"robot": drones[i].name, "camera": camera, "image_types": types}
                                           for i in chunk],
                              "timeout_ms": int(timeout_s * 1000)}}
            sock = client.socket_services.new_context()
            socks.append(sock)
            await sock.asend(client.preprocess_request(req))
            f = asyncio.ensure_future(sock.arecv_msg())
            f.add_done_callback(lambda _f, c=c: arrivals.__setitem__(c, time.perf_counter()))
            futs.append(f)
        await asyncio.sleep(register_s)
        w_step = time.perf_counter()
        t_fetched = int(await asyncio.to_thread(world.continue_for_sim_time, step_ns, True))
        w_stepped = time.perf_counter()
        await asyncio.wait(futs, timeout=timeout_s + BATCH_REPLY_EXTRA_S)
        for c, (chunk, f) in enumerate(zip(chunks, futs)):
            if not f.done():
                out["ok"] += [False] * len(chunk)
                out["errors"].append(f"request {c + 1}: no reply in {timeout_s + BATCH_REPLY_EXTRA_S} s")
                continue
            try:
                result = unpack_reply(f.result())
            except Exception as e:
                out["ok"] += [False] * len(chunk)
                out["errors"].append(f"request {c + 1}: {e!r}")
                continue
            for i, images, err in zip(chunk, result["images"], result["errors"]):
                if err or not images:
                    out["ok"].append(False)
                    out["errors"].append(f"Drone{i + 1}: {err}")
                    continue
                data = {int(k): v for k, v in images.items()}
                stamp = int(data[types[0]]["time_stamp"])
                ok = all(t in data for t in types) and t_req <= stamp <= t_fetched
                out["ok"].append(ok)
                if not ok:
                    out["errors"].append(f"Drone{i + 1}: stamp {stamp} outside [{t_req}, {t_fetched}]")
                d0 = time.perf_counter()
                nbytes = 0
                for t, msg in data.items():
                    nbytes += len(msg["data"])
                    dtype, ch = DECODE.get(t, (np.uint8, 3))
                    _decode(msg, dtype, ch)
                out["decode_s"].append(time.perf_counter() - d0)
                out["bytes"].append(nbytes)
                out["stamp_after_request_s"].append((stamp - t_req) / 1e9)
        out["sim_step_s"] = (t_fetched - t_req) / 1e9
        out["wall_step_s"] = w_stepped - w_step
        out["arrival_after_step_s"] = [arrivals[c] - w_stepped for c, chunk in enumerate(chunks) for _ in chunk]
        out["requests"] = len(chunks)
    finally:
        for f in futs:
            if not f.done():
                f.cancel()
        for s_ in socks:
            s_.close()
        await asyncio.to_thread(world.resume)
    out["wall_s"] = time.perf_counter() - w0
    return out

def _pct(values: Sequence[float], q: float) -> Optional[float]:
    v = sorted(x for x in values if x is not None and not math.isnan(x))
    if not v:
        return None
    return v[min(len(v) - 1, int(q * len(v)))]


def summarise_batches(batches: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per (configuration, k) numbers from its photo batches."""
    n = batches[0]["n"]
    walls = [b["wall_s"] for b in batches]
    arrivals = [a for b in batches for a in b.get("arrival_after_step_s", [])]
    photos_ok = sum(sum(b["ok"]) for b in batches)
    mean_wall = statistics.mean(walls)
    rnd = lambda v, d=3: None if v is None else round(v, d)  # noqa: E731
    return {
        "k": n,
        "batches": len(batches),
        "batches_ok": sum(all(b["ok"]) and len(b["ok"]) == n for b in batches),
        "photos_ok": int(photos_ok),
        "errors": [e for b in batches for e in b["errors"]][:10],
        "wall_s_mean": rnd(mean_wall),
        "wall_s_p95": rnd(_pct(walls, 0.95)),
        "wall_s_max": rnd(max(walls)),
        "photos_per_s": rnd(photos_ok / sum(walls) if sum(walls) > 0 else None, 2),  # good photos only
        "wall_step_s_mean": rnd(statistics.mean(b.get("wall_step_s", float("nan")) for b in batches)),
        "arrival_after_step_s_p50": rnd(_pct(arrivals, 0.5)),
        "arrival_after_step_s_max": rnd(_pct(arrivals, 1.0)),
        "mb_per_photo": rnd(statistics.mean(x for b in batches for x in b["bytes"]) / 1e6
                            if any(b["bytes"] for b in batches) else None, 2),
        "decode_ms_per_photo": rnd(1e3 * statistics.mean(x for b in batches for x in b["decode_s"])
                                   if any(b["decode_s"] for b in batches) else None, 1),
    }


def per_photo_cost(rows: List[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    """Least-squares fit of batch wall time = fixed + per_photo * k over complete batches."""
    pts = [(r["k"], r["wall_s_mean"]) for r in rows if r["batches_ok"] == r["batches"] and r["wall_s_mean"]]
    if len(pts) < 2:
        return None
    k = np.array([p[0] for p in pts], float)
    w = np.array([p[1] for p in pts], float)
    slope, intercept = np.polyfit(k, w, 1)
    return {"fixed_s": round(float(intercept), 3), "per_photo_s": round(float(slope), 4)}


# --------------------------------------------------------------------------- report


def markdown(bench: Dict[str, Any]) -> str:
    lines = [f"# Swarm benchmark ({bench.get('host', {}).get('gpu', '?')})", ""]
    if bench.get("authority"):
        lines += ["## Authority: real-time factor with N drones, no photos", "",
                  "| sensors | N | load s | sim private MiB | GPU MiB | RTF | sim s | wall s | note |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in bench["authority"]:
            note = r.get("skipped") or r.get("error") or ""
            lines.append(f"| {r['sensors']} | {r['n']} | {r.get('load_s')} | {r.get('sim_private_mib')} | "
                         f"{r.get('gpu_mib')} | {r.get('rtf')} | {r.get('sim_s')} | {r.get('wall_s')} | {note} |")
        lines.append("")
    for cfg in bench.get("photos", []):
        if cfg.get("skipped"):
            lines += [f"## Photos: {cfg['res']} types {cfg['types']}: skipped, {cfg['skipped']}", ""]
            continue
        lines += [f"## Photos: {cfg['res']} types {cfg['types']}, {cfg['drones']} puppets, "
                  f"{cfg.get('capture', 'getimages')}{(' [' + cfg['sim_cvars'] + ']') if cfg.get('sim_cvars') else ''} "
                  f"(load {cfg.get('load_s')} s, sim private {cfg.get('sim_private_mib')} MiB, "
                  f"GPU {cfg.get('gpu_mib')} MiB)", "",
                  "| k | ok | wall s mean | p95 | step s | photos/s | arrival p50 / max s | MB/photo | decode ms |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in cfg["rows"]:
            lines.append(f"| {r['k']} | {r['batches_ok']}/{r['batches']} | {r['wall_s_mean']} | {r['wall_s_p95']} | "
                         f"{r['wall_step_s_mean']} | {r['photos_per_s']} | {r['arrival_after_step_s_p50']} / {r['arrival_after_step_s_max']} | "
                         f"{r['mb_per_photo']} | {r['decode_ms_per_photo']} |")
        if cfg.get("fit"):
            lines.append(f"\nFit: batch wall = {cfg['fit']['fixed_s']} s + {cfg['fit']['per_photo_s']} s x k")
        lines.append("")
    for cfg in bench.get("split", []):
        if cfg.get("skipped"):
            lines += [f"## Render split: skipped, {cfg['skipped']}", ""]
            continue
        lines += [f"## Render split: {cfg['res']} types {cfg['types']}, {cfg['drones']} puppets on "
                  f"{len(cfg['workers'])} worker(s) {', '.join(cfg['workers'])} (load {cfg.get('load_s')} s)", "",
                  "| encoding | timing | k | ok | wall s mean | p95 | photos/s | MB/photo on the network | decode ms "
                  "| latency s p50 / max | relay Hz |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in cfg["rows"]:
            lat = (f"{r['latency_s_p50']} / {r['latency_s_max']}" if r.get("latency_s_p50") is not None else "")
            lines.append(f"| {r['encoding']} | {r['timing']} | {r['k']} | {r['batches_ok']}/{r['batches']} | "
                         f"{r['wall_s_mean']} | {r['wall_s_p95']} | {r['photos_per_s']} | {r['mb_per_photo']} | "
                         f"{r['decode_ms_per_photo']} | {lat} | {r.get('relay_hz') or ''} |")
        lines.append("")
    return "\n".join(lines)


def host_record() -> Dict[str, Any]:
    from vivid2.runner import host_info

    rec = dict(host_info())
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        rec["gpu"] = out.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return rec


class Bench:
    """bench.json and bench.md in ``out``, rewritten after every measurement."""

    def __init__(self, out: Path, args):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.data: Dict[str, Any] = {"args": {k: v for k, v in vars(args).items() if k != "func"},
                                     "host": host_record(), "authority": [], "photos": [], "split": []}
        self.memory_points: List[Tuple[int, int]] = []  # (drones, sim private MiB) of the last sensor set

    def save(self) -> None:
        (self.out / "bench.json").write_text(json.dumps(self.data, indent=1, default=str), encoding="utf-8")
        (self.out / "bench.md").write_text(markdown(self.data), encoding="utf-8")


# --------------------------------------------------------------------------- sweeps


def _connect(address: str):
    from projectairsim import ProjectAirSimClient

    from vivid2.runner import allow_long_async_requests, serialize_requests

    client = ProjectAirSimClient(address=address)
    client.connect()
    serialize_requests(client)
    allow_long_async_requests(client)
    return client


def _load(args):
    from vivid2.scenario import Scenario
    from vivid2.terrain import load_for_run

    sim_cfg = str(ROOT / "sim_config")
    run = Scenario.load(ROOT / args.scenario).expand(seeds=[0])[0]
    terrain, _ = load_for_run(sim_cfg, run.spec)
    return run, sim_cfg, terrain


def _sim_process(args) -> str:
    """The simulator's process name, if it runs on this machine (its memory is watched)."""
    local = args.address in ("127.0.0.1", "localhost", "::1")
    return args.sim_process if local else ""


def _timed_load(client, scene, sim_cfg):
    from vivid2.runner import load_world

    w = time.perf_counter()
    world = load_world(client, scene, sim_cfg)
    return world, round(time.perf_counter() - w, 1)


async def sweep_authority(args, bench: Bench) -> None:
    from projectairsim import Drone

    from vivid2.runner import apply_environment

    run, sim_cfg, terrain = _load(args)
    client = _connect(args.address)
    proc = _sim_process(args)
    try:
        for sensors in args.sensors:
            points: List[Tuple[int, int]] = []  # (drones, sim private MiB) of this sensor set's loads
            for n in args.sizes:
                rec: Dict[str, Any] = {"sensors": sensors, "n": n}
                # A set's first load is predicted from the previous (heavier) set's points.
                why = memory_check(points or bench.memory_points, n, process_private_mib(proc), commit_free_mib(),
                                   args.reserve_mib)
                if why:
                    rec["skipped"] = why
                    print(json.dumps(rec), flush=True)
                    bench.data["authority"].append(rec)
                    bench.save()
                    break  # larger sizes need more
                scene, _ = swarm_scene(run, sim_cfg, terrain, n, sensors=sensors, physics="fast",
                                       spacing_m=args.spacing, update_rate_ns=args.update_rate_ns)
                try:
                    world, rec["load_s"] = _timed_load(client, scene, sim_cfg)
                    apply_environment(world, run.spec.get("environment", {}))
                    if args.hover:
                        drones = [Drone(client, world, f"Drone{i + 1}") for i in range(n)]
                        for d in drones:
                            d.enable_api_control()
                            d.arm()
                        await asyncio.gather(*[await d.takeoff_async() for d in drones])
                    await asyncio.sleep(args.settle)
                    rec["gpu_mib"] = gpu_memory_mib()
                    rec["sim_private_mib"] = process_private_mib(proc)
                    rec["commit_free_mib"] = commit_free_mib()
                    if rec["sim_private_mib"] is not None:
                        points.append((n, rec["sim_private_mib"]))
                        bench.memory_points = points
                    rec.update(measure_rtf(world, args.sim_s))
                except Exception as e:  # a size the simulator can't take: record it and stop this set
                    rec["error"] = repr(e)[:300]
                print(json.dumps(rec), flush=True)
                bench.data["authority"].append(rec)
                bench.save()
                if "error" in rec:
                    return  # the simulator is most likely gone
    finally:
        client.disconnect()


async def sweep_photos(args, bench: Bench) -> None:
    from projectairsim import Drone

    from vivid2.runner import apply_environment

    run, sim_cfg, terrain = _load(args)
    altitude = args.altitude if args.altitude is not None else float(run.spec["search_area"]["altitude_m"])
    counts = sorted(k for k in args.counts if k <= args.drones)
    client = _connect(args.address)
    proc = _sim_process(args)
    fetch = photo_batch_capture if args.capture == "batch" else photo_batch
    try:
        for res_text in args.res:
            for types_text in args.types:
                res, types = parse_res(res_text), parse_types(types_text)
                scene, _ = swarm_scene(run, sim_cfg, terrain, args.drones, sensors="worker", physics="none",
                                       altitude_m=altitude, spacing_m=args.spacing, res=res, types=types,
                                       update_rate_ns=args.update_rate_ns)
                cfg: Dict[str, Any] = {"res": res_text, "types": types, "drones": args.drones,
                                       "altitude_m": altitude, "capture": args.capture,
                                       "sim_cvars": args.sim_cvars, "rows": []}
                bench.data["photos"].append(cfg)
                why = memory_check(bench.memory_points, args.drones, process_private_mib(proc), commit_free_mib(),
                                   args.reserve_mib)
                if why:
                    cfg["skipped"] = why
                    print(f"{res_text} {types}: skipped, {why}", flush=True)
                    bench.save()
                    continue
                world, cfg["load_s"] = _timed_load(client, scene, sim_cfg)
                apply_environment(world, run.spec.get("environment", {}))
                drones = [Drone(client, world, f"Drone{i + 1}") for i in range(args.drones)]
                await asyncio.sleep(args.settle)
                cfg["gpu_mib"] = gpu_memory_mib()
                cfg["sim_private_mib"] = process_private_mib(proc)
                cfg["commit_free_mib"] = commit_free_mib()
                step_ns = int(round(args.step * 1e9))
                for _ in range(args.warmup):  # first captures compile shaders and allocate targets
                    await fetch(client, world, drones[:1], CAMERA, types, step_ns, args.register, args.reply_timeout)
                for k in counts:
                    batches = []
                    for _ in range(args.batches):
                        batches.append(await fetch(client, world, drones[:k], CAMERA, types, step_ns,
                                                         args.register, args.reply_timeout))
                        await asyncio.sleep(args.gap)
                    row = summarise_batches(batches)
                    cfg["rows"].append(row)
                    cfg["fit"] = per_photo_cost(cfg["rows"])
                    print(f"{res_text} {types} k={k}: {row['batches_ok']}/{row['batches']} ok, wall {row['wall_s_mean']} s "
                          f"({row['photos_per_s']} photos/s), {row['mb_per_photo']} MB/photo, errors {row['errors'][:2]}",
                          flush=True)
                    bench.save()
                    if row["batches_ok"] == 0 and args.stop_on_error:
                        break  # past the cliff: larger batches only fail slower
    finally:
        client.disconnect()


async def sweep_split(args, bench: Bench) -> None:
    """Photo batches through a render split (``vivid2.sim.cluster``), per encoding and timing."""
    from vivid2.runner import allow_long_async_requests, apply_environment, load_world, serialize_requests
    from vivid2.sim import cluster as cl

    run, sim_cfg, terrain = _load(args)
    spec = cl.ClusterSpec.load(args.cluster)
    altitude = args.altitude if args.altitude is not None else float(run.spec["search_area"]["altitude_m"])
    res, types = parse_res(args.res), parse_types(args.types)
    counts = sorted(k for k in args.counts if k <= args.drones)
    # every drone a puppet at survey height (it holds still: the authority's physics doesn't matter here)
    scene, _ = swarm_scene(run, sim_cfg, terrain, args.drones, sensors="worker", physics="none",
                           altitude_m=altitude, spacing_m=args.spacing, res=res, types=types)
    ids = [f"Drone{i + 1}" for i in range(args.drones)]

    def prep(c):
        serialize_requests(c)
        allow_long_async_requests(c)

    node = spec.authority
    from projectairsim import ProjectAirSimClient

    client = ProjectAirSimClient(address=node.address, port_topics=node.topics_port, port_services=node.services_port)
    client.connect()
    prep(client)
    split = cl.RenderSplit.connect(spec, prepare=prep, timing="realtime" if "realtime" in args.timings else "lockstep")
    cfg: Dict[str, Any] = {"res": args.res, "types": types, "drones": args.drones, "altitude_m": altitude,
                           "cluster": spec.record(), "workers": [w.name for w in spec.workers], "rows": []}
    bench.data["split"].append(cfg)
    free = commit_free_mib()  # this machine's: a worker here shares it (remote workers are not watched)
    if free is not None and free < args.reserve_mib:
        cfg["skipped"] = f"only {free} MiB of commit free (--reserve-mib {args.reserve_mib})"
        print(cfg["skipped"], flush=True)
        split.disconnect()
        client.disconnect()
        return
    try:
        w0 = time.perf_counter()
        world = load_world(client, cl.authority_scene(scene), sim_cfg)
        split.load(scene, sim_cfg, {i: 1.0 for i in ids}, load_world)
        cfg["load_s"] = round(time.perf_counter() - w0, 1)
        cfg["shards"] = {w: sum(1 for n in split.shards.values() if n == w) for w in cfg["workers"]}
        for w in [world] + list(split.worlds.values()):
            apply_environment(w, run.spec.get("environment", {}))
        await asyncio.sleep(args.settle)
        step_ns = int(round(args.step * 1e9))
        reqs = [(f"{world.parent_topic}/robots/{i}/sensors/{CAMERA}", types) for i in ids]

        async def lockstep(k):
            await asyncio.to_thread(world.pause)
            try:
                return await split.fetch(world, reqs[:k], step_ns, 0.0, args.reply_timeout)
            finally:
                await asyncio.to_thread(world.resume)

        async def realtime(k):
            t_req = world.get_sim_time()
            t, images = await split.fetch_realtime(world, reqs[:k], step_ns, 0.0, args.reply_timeout)
            return t, images, t_req

        for timing in args.timings:
            if timing == "realtime":
                split.start_relay(world.parent_topic)
            try:
                for enc in args.encodings:
                    split.spec.photo_encoding = enc
                    fetch = realtime if timing == "realtime" else lockstep
                    for _ in range(args.warmup):
                        await fetch(1)
                    for k in counts:
                        batches = []
                        for _ in range(args.batches):
                            wire0, photos0, dec0 = split.wire_bytes, split.photos, split.timing["decode_s"]
                            b: Dict[str, Any] = {"n": k, "ok": [], "errors": [], "bytes": [], "decode_s": []}
                            w1 = time.perf_counter()
                            try:
                                got = await fetch(k)
                                b["ok"] = [bool(imgs) for imgs in got[1]]
                                if timing == "realtime":
                                    b["latency_s"] = [(got[0] - int(m[types[0]]["time_stamp"])) / 1e9 for m in got[1]]
                            except Exception as e:
                                b["ok"] = [False] * k
                                b["errors"].append(repr(e)[:200])
                            b["wall_s"] = time.perf_counter() - w1
                            n = split.photos - photos0
                            if n:
                                b["bytes"] = [(split.wire_bytes - wire0) / n] * n
                                b["decode_s"] = [(split.timing["decode_s"] - dec0) / n] * n
                            batches.append(b)
                            await asyncio.sleep(args.gap)
                        row = {"encoding": enc, "timing": timing, **summarise_batches(batches)}
                        lat = [x for b in batches for x in b.get("latency_s", [])]
                        if lat:
                            row["latency_s_p50"] = round(_pct(lat, 0.5), 3)
                            row["latency_s_max"] = round(max(lat), 3)
                        if split.relay is not None:
                            row["relay_hz"] = split.relay.stats().get("achieved_hz")
                        cfg["rows"].append(row)
                        print(f"{enc} {timing} k={k}: {row['batches_ok']}/{row['batches']} ok, wall {row['wall_s_mean']} s "
                              f"({row['photos_per_s']} photos/s), {row['mb_per_photo']} MB/photo, decode "
                              f"{row['decode_ms_per_photo']} ms, latency {row.get('latency_s_p50')} s, errors "
                              f"{row['errors'][:1]}", flush=True)
                        bench.save()
            finally:
                if timing == "realtime":
                    cfg["relay"] = split.relay.stats() if split.relay is not None else None
                    split.stop_relay()
    finally:
        split.disconnect()
        client.disconnect()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="sweep", required=True)

    def common(sp):
        sp.add_argument("--scenario", default="scenarios/forest_sar/forest_hiker_01.jsonc")
        sp.add_argument("--address", default="127.0.0.1")
        sp.add_argument("--spacing", type=float, default=10.0, help="grid spacing between drones, m")
        sp.add_argument("--settle", type=float, default=2.0, help="wall seconds after a load before measuring")
        sp.add_argument("--update-rate-ns", type=int, default=None,
                        help="override the clock's real-time-update-rate (below step-ns runs faster than real time)")
        sp.add_argument("--sim-process", default="VIVID2Env",
                        help="the simulator's process name, to watch its memory when it runs on this machine ('' off)")
        sp.add_argument("--reserve-mib", type=int, default=8192,
                        help="skip a load that would leave less commit (RAM + page file) free than this")
        sp.add_argument("--stop-on-error", action="store_true")
        sp.add_argument("--out", required=True)

    a = sub.add_parser("authority", help="real-time factor with N drones and no photos")
    common(a)
    a.add_argument("--sizes", type=int, nargs="+", default=[1, 4, 16, 32, 64, 100, 128])
    a.add_argument("--sensors", nargs="+", choices=SENSOR_SETS, default=["full", "lean", "authority"])
    a.add_argument("--sim-s", type=float, default=5.0, help="sim seconds timed per size")
    a.add_argument("--hover", action="store_true", help="take every drone off before timing")
    a.set_defaults(func=sweep_authority)

    ph = sub.add_parser("photos", help="lockstep photo batches from N puppets at survey height")
    common(ph)
    ph.add_argument("--drones", type=int, default=24)
    ph.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 20, 24])
    ph.add_argument("--res", nargs="+", default=["1920x1440"], help="payload resolutions, WxH")
    ph.add_argument("--types", nargs="+", default=["0,1,3"], help="image type sets, comma separated")
    ph.add_argument("--altitude", type=float, default=None, help="m above the start's ground (default: survey altitude)")
    ph.add_argument("--batches", type=int, default=10)
    ph.add_argument("--warmup", type=int, default=3)
    ph.add_argument("--step", type=float, default=0.25, help="capture step, sim s (the payload's capture-interval + 0.05)")
    ph.add_argument("--register", type=float, default=0.02, help="wall s for the server to take the requests")
    ph.add_argument("--gap", type=float, default=0.2, help="wall s the simulator runs between batches")
    ph.add_argument("--reply-timeout", type=float, default=30.0)
    ph.add_argument("--capture", choices=["getimages", "batch"], default="getimages",
                    help="one GetImages per photo, or one CaptureBatch per batch (needs the swarm hooks)")
    ph.add_argument("--sim-cvars", default="",
                    help="the console variables the simulator was started with, recorded with the results "
                         "(e.g. \"pas.Camera.ShrinkIdleTargets 1, pas.Swarm.MaxCapturesPerFrame 4\")")
    ph.set_defaults(func=sweep_photos)

    sp = sub.add_parser("split", help="photo batches through a render split (authority and render workers)")
    sp.add_argument("--cluster", required=True, help="cluster file (jsonc), e.g. sim_config/cluster_local2.jsonc")
    sp.add_argument("--scenario", default="scenarios/forest_sar/forest_hiker_01.jsonc")
    sp.add_argument("--drones", type=int, default=24)
    sp.add_argument("--counts", type=int, nargs="+", default=[1, 4, 8, 16, 24])
    sp.add_argument("--res", default="1920x1440", help="payload resolution, WxH")
    sp.add_argument("--types", default="0,1,3", help="image types, comma separated")
    sp.add_argument("--encodings", nargs="+", choices=["raw", "lossless", "jpeg"], default=["raw", "lossless", "jpeg"])
    sp.add_argument("--timings", nargs="+", choices=["lockstep", "realtime"], default=["lockstep", "realtime"])
    sp.add_argument("--altitude", type=float, default=None, help="m above the start's ground (default: survey altitude)")
    sp.add_argument("--spacing", type=float, default=10.0, help="grid spacing between drones, m")
    sp.add_argument("--batches", type=int, default=6)
    sp.add_argument("--warmup", type=int, default=2)
    sp.add_argument("--step", type=float, default=0.25, help="lockstep capture step, sim s")
    sp.add_argument("--gap", type=float, default=0.2, help="wall s between batches")
    sp.add_argument("--settle", type=float, default=2.0, help="wall seconds after the load before measuring")
    sp.add_argument("--reply-timeout", type=float, default=30.0)
    sp.add_argument("--reserve-mib", type=int, default=3072,
                    help="don't load if this machine has less commit (RAM + page file) free than this")
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=sweep_split)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    bench = Bench(Path(args.out), args)
    try:
        asyncio.run(args.func(args, bench))
    finally:
        bench.save()
        print("wrote", Path(args.out) / "bench.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
