"""VIVID 2 Gz feasibility probe (P0): can this machine fly a ForestTaiwan mission in Gazebo, how fast, and is it
repeatable? Runs in an environment with Gazebo Harmonic's Python bindings (gz.sim8, gz.transport13, gz.msgs10,
gz.math7), e.g. the conda-forge env from tools/gz/install_conda.sh.

    python tools/gz/probe.py --rasters maps/ForestTaiwan.npz --tiles gz_worlds --out probe_out [--size 960x720]

Prints a JSON summary: sim speed without photos, wall time per photo (RGB + depth + segmentation), whether the
photos arrived, the drone's track hash (run twice: the same hash = repeatable), and photo files to look at.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from vivid2.gz import sdf  # noqa: E402
from vivid2.gz.meshes import grid_height  # noqa: E402
from vivid2.gz.worldgen import tiles_near  # noqa: E402
from vivid2.lite.core import Rasters  # noqa: E402


def decode(msg) -> np.ndarray:
    h, w = msg.height, msg.width
    buf = msg.data
    n = len(buf) // (h * w)
    if n == 4 and msg.pixel_format_type in (13,):  # R_FLOAT32
        return np.frombuffer(buf, np.float32).reshape(h, w)
    return np.frombuffer(buf, np.uint8).reshape(h, w, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rasters", required=True)
    ap.add_argument("--tiles", required=True, help="folder with <map>/manifest.json from vivid2.gz.worldgen")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="960x720")
    ap.add_argument("--fovs", default="80", help="zoom cameras to build, e.g. 80,40,20,10")
    ap.add_argument("--margin", type=float, default=150.0)
    ap.add_argument("--no-shadows", action="store_true")
    ap.add_argument("--render-engine", default="ogre2")
    ap.add_argument("--photos", type=int, default=40)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--far", type=float, default=2000.0)
    ap.add_argument("--save-every", type=int, default=10)
    args = ap.parse_args()

    from gz.math7 import Pose3d
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.image_pb2 import Image
    from gz.msgs10.twist_pb2 import Twist
    from gz.sim8 import Link, Model, TestFixture, World, world_entity
    from gz.transport13 import Node

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = (int(x) for x in args.size.lower().split("x"))
    r = Rasters.load(args.rasters)
    man = json.loads((Path(args.tiles) / r.name / "manifest.json").read_text())
    area = [[-150, -100], [150, -100], [150, 100], [-150, 100]]  # forest_trail_01's search area
    tiles = tiles_near(man, area, args.margin)
    root = (Path(args.tiles) / r.name).resolve()
    zg = -np.asarray(r.ground_down, float)
    ground = lambda n, e: grid_height(zg, r.e0, r.n0, r.cell_m, e, n)  # noqa: E731
    home_z = ground(0.0, 0.0)
    models = [sdf.mesh_model_sdf(f"g_{t['key']}", f"file://{root / t['ground']}", cast_shadows=False) for t in tiles]
    models += [sdf.mesh_model_sdf(f"f_{t['key']}", f"file://{root / t['forest']}") for t in tiles if t.get("forest")]
    people = [("Hiker1", -120, -37, "waving", "blue"), ("Hiker2", -41, -39, "crouching", "green"),
              ("Hiker3", 94, 63, "standing", "red"), ("Probe1", 30, 6, "lying", "yellow")]
    for k, (pid, n, e, pose, jacket) in enumerate(people):
        models.append(sdf.person_proxy_sdf(pid, e, n, ground(n, e), 0.4 * k, pose, sdf.JACKETS[jacket], label=10 + k))
    models.append(sdf.pad_sdf(0.0, 0.0, home_z))
    models.append(sdf.drone_sdf(0.0, 0.0, home_z + 0.1, sdf.gz_yaw(0.0)))
    fovs = [float(x) for x in args.fovs.split(",")]
    cams = sdf.rig_cameras(w, h, fovs, args.far)
    models.append(sdf.rig_sdf(cams, 0.0, 0.0, home_z + 30))
    world_path = sdf.write_world(out / "world.sdf", sdf.world_sdf("probe", models, shadows=not args.no_shadows,
                                                                  render_engine=args.render_engine))
    summary = {"tag": args.tag, "size": [w, h], "tiles": len(tiles),
               "triangles": sum(t["ground_triangles"] + t.get("forest_triangles", 0) for t in tiles),
               "platform": platform.platform(), "display": os.environ.get("DISPLAY"),
               "env": {k: os.environ[k] for k in ("LIBGL_ALWAYS_SOFTWARE", "GALLIUM_DRIVER",
                                                  "MESA_D3D12_DEFAULT_ADAPTER_NAME") if k in os.environ}}

    state = {"p": None, "v": None, "yaw": 0.0, "t": 0.0}
    pending = {"rig": None}
    handles = {}

    def post(info, ecm):
        if "link" not in handles:
            world = World(world_entity(ecm))
            handles["link"] = Link(Model(world.model_by_name(ecm, sdf.DRONE)).canonical_link(ecm))
        link = handles["link"]
        pose = link.world_pose(ecm)
        vel = link.world_linear_velocity(ecm)
        state["p"] = np.array([pose.pos().x(), pose.pos().y(), pose.pos().z()])
        state["v"] = np.array([vel.x(), vel.y(), vel.z()]) if vel is not None else np.zeros(3)
        state["yaw"] = pose.rot().yaw()
        state["t"] = info.sim_time.total_seconds() if hasattr(info.sim_time, "total_seconds") else float(info.sim_time)

    def pre(info, ecm):
        if pending["rig"] is not None:
            if "rig" not in handles:
                world = World(world_entity(ecm))
                handles["rig"] = Model(world.model_by_name(ecm, sdf.RIG))
            handles["rig"].set_world_pose_cmd(ecm, pending["rig"])
            pending["rig"] = None

    t0 = time.time()
    fixture = TestFixture(str(world_path))
    fixture.on_post_update(post)
    fixture.on_pre_update(pre)
    fixture.finalize()
    server = fixture.server()
    node = Node()
    twist_pub = node.advertise(f"/{sdf.DRONE}/gazebo/command/twist", Twist)
    enable_pub = node.advertise(f"/{sdf.DRONE}/enable", Boolean)
    trig = {t: node.advertise(sdf.trigger_topic(t), Boolean) for t in sorted({c.trigger for c in cams})}
    images = {}
    lock = threading.Lock()
    got = threading.Condition(lock)

    def make_cb(name):
        def cb(msg):
            with got:
                images[name] = (msg, time.time())
                got.notify_all()
        return cb

    for c in cams:
        topic = sdf.camera_topic(c) + ("/labels_map" if c.kind == "segmentation" else "")
        node.subscribe(Image, topic, make_cb(c.name))
    steps_per_ctl = int(round(0.02 / sdf.PHYSICS_STEP_S))
    steps_per_photo = int(round(0.25 / sdf.PHYSICS_STEP_S))
    server.run(True, 1, False)
    summary["load_s"] = round(time.time() - t0, 2)
    enable_pub.publish(Boolean(data=True))

    track = []

    def command(v_world, yaw_rate=0.0):
        c, s = math.cos(state["yaw"]), math.sin(state["yaw"])
        vx, vy, vz = v_world
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.linear.z = c * vx + s * vy, -s * vx + c * vy, vz
        msg.angular.z = yaw_rate
        twist_pub.publish(msg)

    def ctl_step(target, speed):
        p = state["p"]
        d = np.asarray(target, float) - p
        v = 1.0 * d
        nrm = np.linalg.norm(v)
        if nrm > speed:
            v *= speed / nrm
        command(v)
        server.run(True, steps_per_ctl, False)
        track.append([round(state["t"], 3), *np.round(state["p"], 4), round(state["yaw"], 5)])

    def photo(k):
        p = state["p"]
        pending["rig"] = Pose3d(p[0], p[1], p[2] - 0.15, 0.0, math.pi / 2, state["yaw"])  # nadir
        server.run(True, 1, False)  # the rig moves
        with got:
            images.clear()
        t1 = time.time()
        trig[f"z{int(round(fovs[0]))}"].publish(Boolean(data=True))
        server.run(True, steps_per_photo - 1, False)
        t2 = time.time()
        want = {c.name for c in cams if c.fov_deg == fovs[0]}
        with got:
            got.wait_for(lambda: want <= set(images), timeout=30.0)
            have = dict(images)
        t3 = time.time()
        rec = {"k": k, "step_s": round(t2 - t1, 3), "wait_s": round(t3 - t2, 3), "total_s": round(t3 - t1, 3),
               "got": sorted(have), "pos": [round(float(x), 2) for x in p]}
        if k % args.save_every == 0 and have:
            import cv2
            for name, (msg, _t) in have.items():
                a = decode(msg)
                if name.startswith("rgb"):
                    cv2.imwrite(str(out / f"{args.tag}_{k:03d}_{name}.jpg"), a[..., ::-1])
                    rec["rgb_mean"] = round(float(a.mean()), 1)
                elif name.startswith("depth"):
                    fin = a[np.isfinite(a)]
                    rec["depth_m"] = [round(float(np.percentile(fin, q)), 1) for q in (5, 50, 95)] if fin.size else None
                    cv2.imwrite(str(out / f"{args.tag}_{k:03d}_{name}.png"),
                                np.clip(np.nan_to_num(a, posinf=0) / 120.0 * 255, 0, 255).astype(np.uint8))
                else:
                    labels, counts = np.unique(a[..., 0], return_counts=True)
                    rec["labels_px"] = {int(lb): int(c) for lb, c in zip(labels, counts) if lb}
                    cv2.imwrite(str(out / f"{args.tag}_{k:03d}_{name}.png"), (a[..., 0].astype(np.uint16) * 17 % 256).astype(np.uint8))
        return rec

    # 1. take off to 50 m over the pad, no photos: sim speed
    t1 = time.time()
    sim0 = state["t"]
    while state["p"][2] < home_z + 49.0 and state["t"] - sim0 < 40:
        ctl_step([0.0, 0.0, home_z + 50.0], 4.0)
    summary["takeoff"] = {"sim_s": round(state["t"] - sim0, 2), "wall_s": round(time.time() - t1, 2),
                          "alt_m": round(float(state["p"][2] - home_z), 2)}
    t1 = time.time()
    sim0 = state["t"]
    for _ in range(250):  # 5 s hover
        ctl_step([0.0, 0.0, home_z + 50.0], 4.0)
    summary["sim_speed_x"] = round((state["t"] - sim0) / (time.time() - t1), 1)
    hover_err = np.linalg.norm(state["p"] - np.array([0.0, 0.0, home_z + 50.0]))
    summary["hover_err_m"] = round(float(hover_err), 3)

    # 2. fly north to Probe1 and on along the trail's search area, a photo every second
    route = [[6.0, 30.0], [-37.0, -120.0], [63.0, 94.0], [0.0, 0.0]]  # x east, y north
    photos = []
    t_flight = time.time()
    sim_flight = state["t"]
    k = 0
    for x, y in route:
        target = [x, y, ground(y, x) + 50.0]
        next_photo = state["t"]
        while np.linalg.norm(np.asarray(target) - state["p"]) > 2.0 and k < args.photos:
            if state["t"] >= next_photo:
                photos.append(photo(k))
                k += 1
                next_photo += 1.0
            ctl_step(target, 7.0)
        if k >= args.photos:
            break
    wall = time.time() - t_flight
    sim = state["t"] - sim_flight
    tot = [p["total_s"] for p in photos]
    summary["flight"] = {"sim_s": round(sim, 1), "wall_s": round(wall, 1), "photos": len(photos),
                         "photo_total_s_median": round(float(np.median(tot)), 3) if tot else None,
                         "photo_total_s_max": round(float(np.max(tot)), 3) if tot else None,
                         "photo_wait_s_median": round(float(np.median([p["wait_s"] for p in photos])), 3) if photos else None,
                         "all_arrived": all(len(p["got"]) == 3 for p in photos),
                         "wall_per_mission_s_at_1_photo_per_s": round(wall / max(sim, 1e-6) * 600, 0)}
    summary["photos_sampled"] = [p for p in photos if "rgb_mean" in p or "labels_px" in p]
    summary["track_hash"] = hashlib.sha1(json.dumps(track).encode()).hexdigest()[:16]
    summary["track_points"] = len(track)
    summary["max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 0)
    (out / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    os._exit(0)  # skip the server's slow teardown


if __name__ == "__main__":
    main()
