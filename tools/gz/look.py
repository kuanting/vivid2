"""Render photos from chosen camera poses in a mission's Gazebo world (no flight): for checking how the world
looks, and what the cameras and the ground truth see.

    python tools/gz/look.py --data <compA data> --maps gz_worlds --mission P021 --out look \\
        --at P3:50:-90 --at P3:20:-45:180 --at 0,0:30:-30:90

Each --at is TARGET:HEIGHT:TILT[:FROM_DEG[:FOV]]: TARGET a person id or "n,e"; HEIGHT above the target's ground;
TILT the camera's tilt (-90 = straight down); FROM_DEG the compass direction the camera stands in, seen from
the target (for oblique views it is placed so it looks at the target); FOV the field of view (default 80).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from vivid2.lite.core import Camera, Mission, Rasters  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--mission", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--at", action="append", required=True)
    ap.add_argument("--size", default="1920x1440")
    ap.add_argument("--renderer", default="cpu")
    ap.add_argument("--no-shadows", action="store_true")
    args = ap.parse_args()
    import cv2

    from vivid2.gz import sdf
    from vivid2.gz.sim import GzSim, set_renderer
    from vivid2.gz.world import mission_world

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mission = next(Mission.from_dict(d) for d in json.loads((data / "train/missions.json").read_text())
                   if d["id"] == args.mission)
    rasters = Rasters.load(str(data / "maps" / f"{mission.map}.npz"))
    w, h = (int(x) for x in args.size.split("x"))
    set_renderer(args.renderer)
    fovs = sorted({80.0} | {float(a.split(":")[4]) for a in args.at if len(a.split(":")) > 4}, reverse=True)
    scene = mission_world(mission, rasters, Path(args.maps), out / f"{mission.id}.sdf", Camera(width=w, height=h),
                          fovs, shadows=not args.no_shadows)
    sim = GzSim(Path(scene["world"]), scene["cameras"])
    people = {p.id: p for p in mission.people}
    for k, spec in enumerate(args.at):
        f = spec.split(":")
        if f[0] in people:
            tn, te = people[f[0]].n, people[f[0]].e
        else:
            tn, te = (float(x) for x in f[0].split(","))
        height, tilt = float(f[1]), float(f[2])
        frm = float(f[3]) if len(f) > 3 else 0.0
        fov = float(f[4]) if len(f) > 4 else 80.0
        ground = -float(rasters.ground(tn, te))
        if tilt <= -89.9:
            cn, ce, yaw = tn, te, 0.0
        else:
            dist = height / math.tan(math.radians(-tilt)) if tilt < 0 else 30.0
            cn, ce = tn + dist * math.cos(math.radians(frm)), te + dist * math.sin(math.radians(frm))
            yaw = (frm + 180.0) % 360.0
        sim.place_rig(ce, cn, ground + height, 0.0, -math.radians(tilt), sdf.gz_yaw(yaw))
        sim.step(4)
        key = f"z{int(round(fov))}"
        sim.trigger(key)
        sim.step(50)
        names = {c.kind: c.name for c in scene["cameras"] if c.trigger == key}
        imgs = sim.collect(names.values())
        rgb = imgs[names["camera"]][..., :3]
        seg = imgs[names["segmentation"]][..., 0]
        tag = f"{k:02d}_{spec.replace(':', '_').replace(',', '_')}"
        cv2.imwrite(str(out / f"{tag}.jpg"), np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        px = {pid: int((seg == lab).sum()) for pid, lab in scene["labels"].items()}
        print(tag, "visible px:", {k_: v for k_, v in px.items() if v})
    sys.stdout.flush()
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
