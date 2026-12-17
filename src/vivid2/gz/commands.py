"""``vivid2 gz ...``: build a map's Gazebo world, check an installation, fly a mission (see docs/course/gazebo.md)."""
from __future__ import annotations

import asyncio
import csv
import importlib
import importlib.util
import inspect
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np


def cmd_build(args) -> int:
    from vivid2.gz.worldgen import build_map
    from vivid2.lite.core import Rasters

    for f in args.rasters:
        r = Rasters.load(f)
        t0 = time.time()
        man = build_map(r, Path(args.out), px_per_m=args.px_per_m)
        n_tri = sum(t["ground_triangles"] + t.get("forest_triangles", 0) for t in man["tiles"])
        print(f"{r.name}: {len(man['tiles'])} tiles, {man['n_trees']} trees, {n_tri / 1e6:.2f} M triangles "
              f"-> {Path(args.out) / r.name} ({time.time() - t0:.0f} s)")
    return 0


def _demo_rasters():
    """A small forest map (400 x 400 m): rolling ground and crowns as dense as ForestTaiwan's (about 140 trees
    a hectare), so the photo times are close to a mission's."""
    from vivid2.lite.core import Rasters

    size = 400
    n = np.arange(size + 1)[:, None].astype(float)
    e = np.arange(size + 1)[None, :].astype(float)
    g = -(100.0 + 3.0 * np.sin(n / 40.0) + 2.0 * np.cos(e / 30.0)) + 0 * e
    top = g.copy()
    rng = np.random.RandomState(0)
    for _ in range(2500):
        cn, ce, h, rr = rng.uniform(10, size - 10), rng.uniform(10, size - 10), rng.uniform(10, 18), rng.uniform(2.5, 4.5)
        if math.hypot(cn - size / 2, ce - size / 2) < 25:
            continue  # keep the launch pad and the people in the open
        i0, i1, j0, j1 = int(max(cn - 6, 0)), int(min(cn + 7, size + 1)), int(max(ce - 6, 0)), int(min(ce + 7, size + 1))
        r = np.hypot(n[i0:i1] - cn, e[:, j0:j1] - ce)
        top[i0:i1, j0:j1] = np.minimum(top[i0:i1, j0:j1], g[i0:i1, j0:j1] - h * np.clip(1.0 - (r / rr) ** 2, 0.0, 1.0))
    top[top > g - 1.0] = g[top > g - 1.0]
    return Rasters(g.astype(np.float32), top.astype(np.float32), -size / 2, -size / 2, 1.0, "GzCheck")


def cmd_check(args) -> int:
    """Is Gazebo there, does it render, and how fast is this machine? (A small map, five photos.)"""
    from vivid2.gz.sim import GazeboMissing, gz_modules

    try:
        mods = gz_modules()
    except GazeboMissing as e:
        print(f"FAIL: {e}")
        return 1
    print(f"Gazebo Python modules: {mods['release']}")
    from vivid2.gz.world import GzWorld
    from vivid2.lite.core import Camera, Mission, Person

    w, h = (int(x) for x in args.size.split("x"))
    tmp = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="vivid2_gz_check_"))
    rasters = _demo_rasters()
    mission = Mission(id="check", map="GzCheck", area_ne=[[-60, -60], [60, -60], [60, 60], [-60, 60]], time_limit_s=300,
                      n_people=2, gust_mps=1.0, seed=1, conditions={"time_of_day": "10:00"},
                      people=[Person(id="A", n=12.0, e=-8.0, pose="waving"), Person(id="B", n=-10.0, e=6.0, pose="lying")])
    t0 = time.time()
    world = GzWorld(mission, rasters, maps_dir=tmp / "worlds", camera=Camera(width=w, height=h), renderer=args.renderer,
                    work_dir=tmp)
    load = time.time() - t0
    ok = True
    try:
        async def go():
            await world.controller.takeoff(world.mission.ground_down_m - 40.0)
            t1, k1 = time.time(), world.flight.k
            await world.controller.goto([30.0, 0.0, world.mission.ground_down_m - 40.0], 6.0)
            fly_rate = (world.flight.k - k1) * 0.02 / max(time.time() - t1, 1e-6)
            times = []
            frame = None
            for _ in range(5):
                t2 = time.time()
                frame = await world.get_frame()
                times.append(time.time() - t2)
            return fly_rate, times, frame

        fly_rate, times, frame = asyncio.new_event_loop().run_until_complete(go())
        seen = {pid for f in world.logs["frames"] for pid, g in f["gt"].items() if g["visible_px"] > 0}
        print(f"world loaded in {load:.1f} s (first build included)")
        print(f"flying: {fly_rate:.1f} x real time")
        print(f"photos ({w} x {h}, RGB + depth + segmentation): {np.median(times):.2f} s each")
        est = 600.0 / max(fly_rate, 1e-6) + 600 * np.median(times)
        print(f"a 600 s mission with a photo a second: about {est / 60:.1f} min here")
        if frame is None or frame.rgb.mean() < 5:
            print("FAIL: the photo is black (no rendering)")
            ok = False
        if not seen:
            print("FAIL: nobody in the photos (the segmentation camera saw no one)")
            ok = False
        if args.out:
            import cv2
            cv2.imwrite(str(tmp / "check_photo.jpg"), frame.rgb)
            print(f"photo: {tmp / 'check_photo.jpg'}")
    finally:
        world.close()
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


def agent_factory(spec: str) -> Callable[[Any, str, Any], Any]:
    """``--agent``: a function (world, plan_text, perception) -> Agent.

    - ``survey``: the built-in survey agent;
    - ``my_agent.py``: the file's ``make_agent(plan_text, perception)``, the fly-off's convention;
    - ``module:factory``: ``factory(world)``, or ``factory(plan_text, perception)`` if it takes two arguments.
    """
    if spec == "survey":
        return lambda world, plan_text, perception: SurveyAgent(world)
    if spec.endswith(".py"):
        path = Path(spec).resolve()
        if not path.is_file():
            raise SystemExit(f"no agent file {spec}")
        sys.path.insert(0, str(path.parent))
        mspec = importlib.util.spec_from_file_location(f"gz_agent_{path.stem}", path)
        mod = importlib.util.module_from_spec(mspec)
        mspec.loader.exec_module(mod)
        fn = getattr(mod, "make_agent", None)
        if fn is None:
            raise SystemExit(f"{spec} has no make_agent(plan_text, perception)")
    else:
        mod_name, _, name = spec.partition(":")
        sys.path.insert(0, str(Path.cwd()))
        fn = getattr(importlib.import_module(mod_name), name or "make_agent")
    if len(inspect.signature(fn).parameters) >= 2:
        return lambda world, plan_text, perception: fn(plan_text, perception)
    return lambda world, plan_text, perception: fn(world)


class SurveyAgent:
    """A built-in agent: the baseline lawnmower over the search area at 50 m, a photo a second, no detector (for
    labelled photos: ``vivid2 gz fly --save-photos``), then home."""

    name = "survey"

    def __init__(self, world):
        from vivid2.lite.baselines import lawnmower
        from vivid2.lite.core import parse_plan

        hd = world.mission.ground_down_m
        plan = parse_plan(lawnmower(world.lite, world.rasters, above_m=50.0, speed=6.0))
        self.path = [[float(n), float(e), hd - float(a)] for n, e, a, *_ in plan.points]

    async def run(self, ctx) -> None:
        await ctx.controller.takeoff(self.path[0][2])
        await ctx.controller.fly_path(self.path, 6.0, heading="travel")
        while not ctx.should_stop() and not ctx.controller.path_done():
            t0 = ctx.elapsed_s()
            await ctx.get_frame()
            await ctx.sleep(max(0.0, 1.0 - (ctx.elapsed_s() - t0)))
        if not ctx.should_stop():
            await ctx.controller.return_and_land(ctx.mission.start_ned, 8.0)


def cmd_fly(args) -> int:
    from vivid2.gz.world import GzWorld
    from vivid2.lite.baselines import lawnmower
    from vivid2.lite.context import LiteWorld, run_agent
    from vivid2.lite.core import Camera, Mission, Rasters

    data = Path(args.data)
    missions = json.loads((data / args.split / "missions.json").read_text(encoding="utf-8"))
    pick: List[dict] = [m for m in missions if m["id"] in args.mission] if args.mission else missions[:1]
    if not pick:
        print(f"no mission {args.mission} in {data / args.split / 'missions.json'}")
        return 1
    plans: Dict[str, str] = {}
    if args.plans:
        with open(args.plans, newline="", encoding="utf-8") as f:
            plans = {r["mission_id"]: r["plan"] for r in csv.DictReader(f)}
    make = agent_factory(args.agent)
    detector = None
    if args.onnx:
        from vivid2.registry import make_detector

        detector = make_detector(args.onnx)
    w, h = (int(x) for x in args.size.split("x"))
    scores = []
    for md in pick:
        mission = Mission.from_dict(md)
        rasters = Rasters.load(str(data / "maps" / f"{mission.map}.npz"))
        plan_text = plans.get(mission.id)
        if plan_text is None:
            if args.plans:
                print(f"{mission.id}: no plan in {args.plans}, so the baseline lawnmower")
            plan_text = lawnmower(mission, rasters)
        if args.lite:  # the same agent on Lite, with Lite's stand-in detector (Lite's photos have no pixels)
            lw = LiteWorld(mission, rasters)
            lres = run_agent(make(lw, plan_text, lw.sensor_perception()), lw)
            print(f"{mission.id} on Lite: score {lres['score']:.1f}, found {len(lres['found'])}/{lres['of']}, "
                  f"false alarms {lres['false_alarms']}, {lres['end_reason']} at {lres['t_end']:.0f} s")
        t0 = time.time()
        world = GzWorld(mission, rasters, maps_dir=args.worlds, camera=Camera(width=w, height=h), renderer=args.renderer,
                        keep_photos=args.save_photos, work_dir=Path(args.out) / mission.id)
        try:
            res = run_agent(make(world, plan_text, detector or world.sensor_perception()), world)
            out = world.save_run(Path(args.out) / mission.id)
        finally:
            world.close()
        scores.append(res["score"])
        print(f"{mission.id} on Gz: score {res['score']:.1f}, found {len(res['found'])}/{res['of']}, "
              f"false alarms {res['false_alarms']}, {res['end_reason']} at {res['t_end']:.0f} s, "
              f"{res['photos']} photos, {time.time() - t0:.0f} s wall -> {out}")
    if len(scores) > 1:
        print(f"mean score on Gz over {len(scores)} missions: {np.mean(scores):.1f}")
    return 0


def add_parser(sub) -> None:
    s = sub.add_parser("gz", help="VIVID 2 Gz: missions in Gazebo, for computers without a big GPU "
                                  "(docs/course/gazebo.md)")
    gsub = s.add_subparsers(dest="gz_cmd", required=True)
    b = gsub.add_parser("build", help="a map's Gazebo world from its Lite rasters (.npz), ~1 min a map")
    b.add_argument("rasters", nargs="+", help="e.g. data/maps/ForestTaiwan.npz")
    b.add_argument("--out", default="gz_worlds")
    b.add_argument("--px-per-m", type=float, default=4.0, help="ground texture resolution")
    b.set_defaults(fn=cmd_build)
    c = gsub.add_parser("check", help="check the installation: render a small map, time the photos")
    c.add_argument("--size", default="1920x1440")
    c.add_argument("--renderer", default="auto", choices=["auto", "cpu", "gpu"])
    c.add_argument("--out", help="keep the files (and a photo) here")
    c.set_defaults(fn=cmd_check)
    f = gsub.add_parser("fly", help="fly an agent on missions of a Lite data folder (train/missions.json, maps/)")
    f.add_argument("--data", required=True, help="the planning competition's data folder")
    f.add_argument("--split", default="train")
    f.add_argument("--mission", nargs="*", help="mission ids (default: the first)")
    f.add_argument("--agent", default="survey",
                   help="'survey' (built in: a lawnmower, no detector); my_agent.py with the fly-off's "
                        "make_agent(plan_text, perception); or module:factory with factory(world)")
    f.add_argument("--plans", help="your plans, a CSV mission_id,plan as for the fly-off (default: the baseline "
                                   "lawnmower)")
    f.add_argument("--onnx", help="your detector (best.onnx), or yolox-s; default: a stand-in detector from each "
                                  "photo's ground truth (Lite's sensor model)")
    f.add_argument("--lite", action="store_true", help="also fly each mission on Lite, to compare")
    f.add_argument("--worlds", default="gz_worlds", help="where the maps' Gazebo worlds are (built if missing)")
    f.add_argument("--out", default="gz_runs")
    f.add_argument("--size", default="1920x1440")
    f.add_argument("--renderer", default="auto", choices=["auto", "cpu", "gpu"])
    f.add_argument("--save-photos", action="store_true", help="write every photo (JPEG) with the run")
    f.set_defaults(fn=cmd_fly)
