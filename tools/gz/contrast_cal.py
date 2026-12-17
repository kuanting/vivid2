"""Calibrate how people are dressed for their contrast (vivid2.gz.people.CONTRAST_SCALE).

Flies over each person of some practice missions and photographs them straight down from survey heights, then
prints each person's contrast as Lite has it (the target), as predicted when they were dressed, and as measured
in the photos (VIVID 2's measure, vivid2.sim.segmentation.contrast), with the median of measured / target.

    python tools/gz/contrast_cal.py --data DATA --mission P020 P021 P022 [--heights 50 35] [--size 960x720]
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np


def save_crop(out: Path, name: str, bgr: np.ndarray, g: dict, dressed: dict) -> None:
    """A crop around the person (4x) and the mean colours of the person's box and of a ring around it."""
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = (int(round(v)) for v in g["bbox_vis"])
    pad = max(x2 - x1, y2 - y1) * 2 + 10
    crop = bgr[max(y1 - pad, 0):y2 + pad, max(x1 - pad, 0):x2 + pad]
    cv2.imwrite(str(out / f"{name}.png"), cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    box = bgr[y1:y2 + 1, x1:x2 + 1].reshape(-1, 3)
    ring = np.concatenate([bgr[max(y1 - 8, 0):max(y1 - 3, 0), x1:x2 + 1].reshape(-1, 3),
                           bgr[y2 + 3:y2 + 8, x1:x2 + 1].reshape(-1, 3)])
    print(f"   {name}: box mean rgb {np.round(box.mean(0)[::-1] / 255, 2)}, ring mean rgb "
          f"{np.round(ring.mean(0)[::-1] / 255, 2) if len(ring) else None}; dressed jacket {dressed['jacket']}, "
          f"trousers {dressed['trousers']}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mission", nargs="+", required=True)
    ap.add_argument("--heights", nargs="+", type=float, default=[50.0, 35.0])
    ap.add_argument("--size", default="960x720")
    ap.add_argument("--worlds", default="gz_worlds")
    ap.add_argument("--work", default="gz_cal")
    ap.add_argument("--photos", help="also save a crop around each person here, with the colours measured")
    a = ap.parse_args()

    from vivid2.gz.world import GzWorld
    from vivid2.lite.core import Camera, Mission, Rasters

    w, h = (int(x) for x in a.size.split("x"))
    missions = {d["id"]: d for d in json.load(open(Path(a.data) / "train" / "missions.json"))}
    rows = []
    for mid in a.mission:
        m = Mission.from_dict(missions[mid])
        r = Rasters.load(str(Path(a.data) / "maps" / f"{m.map}.npz"))
        world = GzWorld(m, r, maps_dir=a.worlds, camera=Camera(width=w, height=h), renderer="cpu",
                        work_dir=Path(a.work) / mid)

        async def go():
            ctl = world.controller
            await ctl.takeoff(world.mission.ground_down_m - 60.0)
            for p in m.people:
                here = world.flight.drone.p
                safe = min(float(r.ground(here[0], here[1])), float(r.ground(p.n, p.e)),
                           float(r.top(p.n, p.e))) - 40.0
                await ctl.goto([here[0], here[1], min(safe, here[2])], 6.0)
                await ctl.goto([p.n + 2.0, p.e - 2.0, min(safe, here[2])], 10.0)
                await world.point_camera(tilt_deg=-90.0, pan_deg=0.0, fov_deg=80.0)
                for hgt in sorted(a.heights, reverse=True):
                    gd = float(r.ground(p.n, p.e))
                    ring = [(p.n + 2.0 + dn, p.e - 2.0 + de) for dn in (-3, 0, 3) for de in (-3, 0, 3)]
                    if gd - hgt > min(float(r.top(n, e)) for n, e in ring) - 2.0:
                        continue  # too close to a crown at this height
                    await ctl.goto([p.n + 2.0, p.e - 2.0, gd - hgt], 4.0)
                    if world.flight.crash:
                        return
                    frame = await world.get_frame()
                    g = world.logs["frames"][-1]["gt"].get(p.id, {})
                    if a.photos and g.get("bbox_vis"):
                        save_crop(Path(a.photos), f"{mid}_{p.id}_{hgt:.0f}", frame.rgb, g, world.scene["people"][p.id])
                    rows.append({"mission": mid, "person": p.id, "pose": p.pose, "height": hgt,
                                 "target": round(float(p.contrast), 1),
                                 "predicted": world.scene["people"][p.id]["predicted"],
                                 "measured": g.get("contrast"), "px": g.get("visible_px")})
                    print(rows[-1], flush=True)
                await ctl.goto([p.n + 2.0, p.e - 2.0, min(safe, world.flight.drone.p[2])], 4.0)

        asyncio.new_event_loop().run_until_complete(go())
        world.close()
    ok = [x for x in rows if x["measured"] is not None and x["px"] and x["px"] >= 20]
    for hgt in sorted(a.heights, reverse=True):
        rs = [x["measured"] / x["target"] for x in ok if x["height"] == hgt]
        if rs:
            print(f"{hgt:.0f} m: measured / target median {np.median(rs):.2f} (quartiles {np.quantile(rs, 0.25):.2f}"
                  f"-{np.quantile(rs, 0.75):.2f}) over {len(rs)} people")
    sys.stdout.flush()
    os._exit(0)  # Gazebo's teardown at exit can hang


if __name__ == "__main__":
    sys.exit(main())
