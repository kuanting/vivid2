"""Fly the course's starter agent (notebook 06's lawnmower + reports) on a practice mission in Lite and in
VIVID 2 Gz, and compare: score, people found, the tracks, timing. Needs Gazebo's Python bindings.

    python tools/gz/fly_test.py --data <compA data folder> --maps gz_worlds --mission P0xx --out gz_test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from vivid2.lite.baselines import lawnmower  # noqa: E402
from vivid2.lite.context import LiteWorld, run_agent  # noqa: E402
from vivid2.lite.core import Mission, Rasters, parse_plan  # noqa: E402
from vivid2.stack.base import Agent, TargetReport  # noqa: E402
from vivid2.stack.reference.agents import geolocate  # noqa: E402


class ReportingAgent(Agent):
    """Notebook 06's agent: a lawnmower at 50 m, a photo a second, reports above ``report_at``."""
    name = "reporting"

    def __init__(self, path, perception, speed=6.0, report_at=0.5, land=True):
        self.path, self.perception, self.speed, self.report_at, self.land = path, perception, speed, report_at, land
        self.reported = []
        self.frames = []

    async def run(self, ctx):
        m = ctx.mission
        await ctx.controller.takeoff(self.path[0][2])
        await ctx.controller.fly_path(self.path, self.speed, heading="travel")
        while not ctx.should_stop() and not ctx.controller.path_done():
            t0 = ctx.elapsed_s()
            frame = await ctx.get_frame()
            if frame is None:
                break
            self.frames.append(frame.frame_id)
            for d in sorted(await ctx.think(self.perception.detect, frame), key=lambda d: -d.score):
                p = geolocate(frame, *d.center, m.ground_down_m, m.terrain)
                if p is None or any(math.hypot(p[0] - q[0], p[1] - q[1]) < 12 for q in self.reported):
                    continue
                if d.score >= self.report_at:
                    self.reported.append([float(p[0]), float(p[1])])
                    ctx.report_target(TargetReport(ned=np.asarray(p, float), confidence=float(d.score), source=self.name,
                                                   frame_id=frame.frame_id, t_ns=frame.t_ns, note="seen"))
                break
            await ctx.sleep(max(0.0, 1.0 - (ctx.elapsed_s() - t0)))
        if self.land and not ctx.should_stop():
            await ctx.controller.return_and_land(m.start_ned, 8.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--mission", default=None)
    ap.add_argument("--map", default="ForestTaiwan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--renderer", default="cpu")
    ap.add_argument("--size", default="1920x1440")
    args = ap.parse_args()
    from vivid2.gz.world import GzWorld
    from vivid2.lite.core import Camera

    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    missions = [Mission.from_dict(d) for d in json.loads((data / "train/missions.json").read_text())]
    mission = next(m for m in missions if (m.id == args.mission if args.mission else m.map == args.map))
    rasters = Rasters.load(str(data / "maps" / f"{mission.map}.npz"))
    w, h = (int(x) for x in args.size.split("x"))
    cam = Camera(width=w, height=h)

    def path_for(world):
        plan = parse_plan(lawnmower(mission, rasters, above_m=50.0, speed=6.0))
        hd = world.mission.ground_down_m
        return [[float(n), float(e), hd - float(alt)] for n, e, alt, *_ in plan.points]

    lite = LiteWorld(mission, rasters, camera=cam)
    agent = ReportingAgent(path_for(lite), lite.sensor_perception())
    t0 = time.time()
    r_lite = run_agent(agent, lite)
    lite_wall = time.time() - t0

    t0 = time.time()
    gz = GzWorld(mission, rasters, maps_dir=args.maps, camera=cam, renderer=args.renderer, work_dir=out,
                 keep_photos=True)
    load = time.time() - t0
    agent_gz = ReportingAgent(path_for(gz), gz.sensor_perception())
    t0 = time.time()
    r_gz = run_agent(agent_gz, gz)
    gz_wall = time.time() - t0
    gz.save_run(out / "run")

    import cv2
    frames = gz.logs.get("frames", [])
    lt = np.array([(t, n, e, d) for t, n, e, d, _y in lite.flight.track])
    gt_ = np.array([(t, n, e, d) for t, n, e, d, _y in gz.flight.track])
    # how far the Gz track is from Lite's, in space (Gz takes off from the pad, so the times differ a little):
    # each Gz point on the search path to the nearest point of Lite's track, densified to 0.25 m
    seg = np.diff(lt[:, 1:], axis=0)
    steps = np.maximum(1, np.ceil(np.linalg.norm(seg, axis=1) / 0.25)).astype(int)
    dense = np.concatenate([lt[i, 1:] + np.outer(np.arange(k) / k, seg[i]) for i, k in enumerate(steps)])
    t_path = [e_["t"] / 1e9 for e_ in gz.logs["events"] if e_["kind"] in ("path_start", "goto")]
    t_lite = [e_["t"] / 1e9 for e_ in lite.logs["events"] if e_["kind"] == "path_start"]
    offset = t_path[0] - t_lite[0] if t_lite else 0.0  # Gz takes off from the pad: a few seconds later
    t_stop = min(t_path[1] if len(t_path) > 1 else 1e9, lite.flight.t + offset)  # where both flew the path
    on_path = gt_[(gt_[:, 0] > t_path[0] + 5.0) & (gt_[:, 0] < t_stop)]
    sep = np.concatenate([np.sqrt(((c[:, None, :] - dense[None, :, :]) ** 2).sum(-1)).min(1)
                          for c in np.array_split(on_path[:, 1:], max(1, len(on_path) // 200))]) if len(on_path) else np.array([np.nan])
    vis = [(f["frame_id"], pid, g["visible_px"], g["contrast"], g["visible"]) for f in frames
           for pid, g in f["gt"].items() if g["visible_px"]]
    summary = {
        "mission": mission.id, "map": mission.map, "people": [p.to_dict() for p in mission.people],
        "lite": {k_: r_lite[k_] for k_ in ("score", "found", "false_alarms", "end_reason", "t_end", "photos", "crash")},
        "gz": {k_: r_gz[k_] for k_ in ("score", "found", "false_alarms", "end_reason", "t_end", "photos", "crash")},
        "lite_wall_s": round(lite_wall, 2), "gz_load_s": round(load, 1), "gz_wall_s": round(gz_wall, 1),
        "gz_wall_per_mission_s": round(gz_wall / max(r_gz["t_end"], 1e-6), 3),
        "events_lite": [(round(e_["t"] / 1e9, 1), e_["kind"]) for e_ in lite.logs["events"]],
        "events_gz": [(round(e_["t"] / 1e9, 1), e_["kind"]) for e_ in gz.logs["events"]],
        "track_sep_m": {"median": round(float(np.median(sep)), 2), "p95": round(float(np.percentile(sep, 95)), 2),
                                  "max": round(float(sep.max()), 2)},
        "people_frames": vis[:40], "scene": {k_: v for k_, v in gz.scene.items() if k_ != "cameras"},
    }
    if gz.last_photo is not None:
        cv2.imwrite(str(out / "last_photo.jpg"), gz.last_photo)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k_: v for k_, v in summary.items() if k_ != "people_frames"}, indent=1, default=str))
    import os
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
