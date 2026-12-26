"""Export VIVID 2 flights as the photo competition's data ("Find and locate").

    python tools/export_photos.py --split train --runs C:/UnrealProjects/VIVID2/runs --out <dir> --salt <secret>
    python tools/export_photos.py --split test  --runs <private capture runs> --out <dir> --salt <secret>

One flight = one recorded run (several agents flown in the same world keep only the run with the most photos;
depth banks are preferred). Photos are thinned to one every ``--thin-m`` metres of camera travel.

Written under --out:

    data/<split>/flights.csv     flight_id, map, time_of_day, fog, photos, depth, fold (train: flights of the
                                 same spot share a fold 0-4, for validation splits that do not leak)
    data/<split>/poses.csv       image_id, flight_id, t_s, cam_n, cam_e, cam_d, qw, qx, qy, qz, width, height, fov_deg
    data/<split>/images/<flight_id>/<k>.jpg  (and depth/<flight_id>/<k>.png: uint16 mm, half size, 0 = none)
    data/maps/<map>_dtm.npz      ground model: down (NED, m) on a grid, n0, e0, cell_m
    data/vivid2_photo_utils.py   pixel -> ground, clustering, validation answers (src/vivid2/lite/photo_utils.py)
    data/vivid2_photo_metric.py  the competition's metric (tools/photo_metric.py)
    train only:
      data/train/boxes.csv       image_id, person_id, x0, y0, x1, y1, visible_px, contrast, state (visible|partial)
      data/train/people.csv      flight_id, person_id, n, e, d, pose
    test only:
      private/solution_photos.csv   flight_id, Usage, people ([[n, e], ...] seen clearly), dontcare (the others)
      data/sample_submission_photos.csv  flight_id, reports ("nobody" for every flight)

Flight ids are salted hashes, so they do not reveal the scenario.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivid2.lite.core import pose_class  # noqa: E402
from vivid2.sim.segmentation import MIN_CONTRAST, min_visible_px  # noqa: E402
from vivid2.terrain import terrain_file  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from lite_calibrate import load_scenario_env  # noqa: E402


def find_flights(roots, maps, min_sim_version):
    """Best run per world: (map, scenario, seed, params) -> run dir with the most banked photos."""
    best = {}
    for root in roots:
        for meta_p in Path(root).rglob("meta.json"):
            d = meta_p.parent
            if "openloop" in d.parts or not (d / "frames").is_dir() or not (d / "frames.jsonl").exists():
                continue
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if maps and meta.get("map") not in maps:
                continue
            if (meta.get("sim_version") or 0) < min_sim_version or not meta.get("targets"):
                continue
            n_jpg = sum(1 for _ in (d / "frames").glob("*.jpg"))
            if not n_jpg:
                continue
            rgbd = (meta.get("frame_bank") or {}).get("mode") == "rgbd"
            key = (meta.get("map"), meta.get("scenario_id"), meta.get("seed"),
                   json.dumps(meta.get("params"), sort_keys=True))
            rank = (rgbd, n_jpg)
            if key not in best or rank > best[key][0]:
                best[key] = (rank, d, meta)
    return [(d, meta) for _, d, meta in best.values()]


def thin(records, thin_m: float):
    kept, last = [], None
    for r in records:
        p = np.asarray(r["cam_pos"], float)
        if last is None or np.hypot(*(p[:2] - last[:2])) >= thin_m or abs(p[2] - last[2]) >= thin_m / 2:
            kept.append(r)
            last = p
    return kept


def flight_id(salt: str, run_dir: Path) -> str:
    return "F" + hashlib.sha1((salt + "|" + run_dir.as_posix()).encode()).hexdigest()[:8]


def export(split: str, flights, out: Path, salt: str, thin_m: float, public_share: float, sim_config: Path,
           usage: Optional[Dict[str, str]] = None):
    """``usage``: scenario id -> "Public" or "Private" for the test split's board; flights it doesn't list are
    drawn at random with ``public_share``."""
    data = out / "data"
    sd = data / split
    (sd / "images").mkdir(parents=True, exist_ok=True)
    (data / "maps").mkdir(parents=True, exist_ok=True)
    rows_f, rows_p, rows_b, rows_people, rows_sol = [], [], [], [], []
    maps_used = set()
    rng = np.random.RandomState(int(hashlib.sha1(salt.encode()).hexdigest()[:8], 16))
    # folds: the spots (scenarios) of each map dealt round-robin in a salted order, so every fold mixes maps
    # and all flights over one spot share a fold
    spots = sorted({(m["map"], str(m.get("scenario_id"))) for _, m in flights},
                   key=lambda k: (k[0], hashlib.sha1((salt + "|" + k[1]).encode()).hexdigest()))
    fold_of = {k: i % 5 for i, k in enumerate(spots)}
    for run_dir, meta in sorted(flights, key=lambda x: flight_id(salt, x[0])):
        fid = flight_id(salt, run_dir)
        env = load_scenario_env(meta)
        recs = [json.loads(line) for line in (run_dir / "frames.jsonl").open(encoding="utf-8")]
        recs = [r for r in recs if r.get("camera", "Payload") == "Payload" and r.get("rgb")
                and (run_dir / r["rgb"]).exists()]
        kept = thin(recs, thin_m)
        if not kept:
            continue
        maps_used.add(meta["map"])
        (sd / "images" / fid).mkdir(parents=True, exist_ok=True)
        has_depth = False
        seen = defaultdict(int)  # person -> photos where clearly visible
        for k, r in enumerate(kept, 1):
            iid = f"{fid}_{k:04d}"
            shutil.copy2(run_dir / r["rgb"], sd / "images" / fid / f"{k:04d}.jpg")
            if r.get("depth") and (run_dir / r["depth"]).exists():
                (sd / "depth" / fid).mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_dir / r["depth"], sd / "depth" / fid / f"{k:04d}.png")
                has_depth = True
            q = r["cam_q"]
            rows_p.append([iid, fid, round((r["t"] - meta.get("t0_ns", 0)) / 1e9, 3),
                           *[round(float(x), 3) for x in r["cam_pos"]], *[round(float(x), 6) for x in q],
                           r["width"], r["height"], r["fov_deg"]])
            min_px = min_visible_px(r["width"], r["height"])
            for g in r.get("gt") or []:
                vp = g.get("visible_px") or 0
                if vp <= 0 or not g.get("bbox_vis"):
                    continue
                visible = vp >= min_px and (g.get("contrast") or 0) >= MIN_CONTRAST
                if visible:
                    seen[g["object_id"]] += 1
                if split == "train":
                    x0, y0, x1, y1 = g["bbox_vis"]
                    rows_b.append([iid, g["object_id"], x0, y0, x1, y1, vp, g.get("contrast"),
                                   "visible" if visible else "partial"])
        fold = fold_of[(meta["map"], str(meta.get("scenario_id")))]
        rows_f.append([fid, meta["map"], env.get("time_of_day", ""), (env.get("weather") or {}).get("fog", 0.0),
                       len(kept), int(has_depth)] + ([fold] if split == "train" else []))
        people = [(t["id"], t["ned"], t["asset"]) for t in meta["targets"]]
        if split == "train":
            for pid, ned, asset in people:
                rows_people.append([fid, pid, *[round(float(x), 2) for x in ned], pose_class(asset)])
        else:
            found = [[round(float(n[0]), 2), round(float(n[1]), 2)] for pid, n, _ in people if seen[pid] >= 1]
            dc = [[round(float(n[0]), 2), round(float(n[1]), 2)] for pid, n, _ in people if seen[pid] == 0]
            drawn = "Public" if rng.rand() < public_share else "Private"
            rows_sol.append([fid, (usage or {}).get(str(meta.get("scenario_id")), drawn), json.dumps(found),
                             json.dumps(dc)])

    def write(path, head, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)

    write(sd / "flights.csv", ["flight_id", "map", "time_of_day", "fog", "photos", "depth"]
          + (["fold"] if split == "train" else []), rows_f)
    shutil.copy2(ROOT / "src" / "vivid2" / "lite" / "photo_utils.py", data / "vivid2_photo_utils.py")
    shutil.copy2(ROOT / "tools" / "photo_metric.py", data / "vivid2_photo_metric.py")
    write(sd / "poses.csv", ["image_id", "flight_id", "t_s", "cam_n", "cam_e", "cam_d", "qw", "qx", "qy", "qz",
                             "width", "height", "fov_deg"], rows_p)
    if split == "train":
        write(sd / "boxes.csv", ["image_id", "person_id", "x0", "y0", "x1", "y1", "visible_px", "contrast",
                                 "state"], rows_b)
        write(sd / "people.csv", ["flight_id", "person_id", "n", "e", "d", "pose"], rows_people)
    else:
        (out / "private").mkdir(parents=True, exist_ok=True)
        write(out / "private" / "solution_photos.csv", ["flight_id", "Usage", "people", "dontcare"], rows_sol)
        write(data / "sample_submission_photos.csv", ["flight_id", "reports"], [[r[0], "nobody"] for r in rows_sol])
    for m in maps_used:
        tf = terrain_file(sim_config, m)
        if tf is not None:
            shutil.copy2(tf, data / "maps" / f"{m}_dtm.npz")
    return {"split": split, "flights": len(rows_f), "photos": len(rows_p), "boxes": len(rows_b),
            "visible_boxes": sum(1 for b in rows_b if b[-1] == "visible"), "maps": sorted(maps_used),
            "people": len(rows_people) or sum(len(json.loads(s[2])) for s in rows_sol)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--salt", required=True, help="secret: flight ids are salted hashes")
    ap.add_argument("--maps", nargs="*", default=["ForestTaiwan", "ForestFire", "Landslide", "Avalanche"])
    ap.add_argument("--min-sim-version", type=int, default=8, help="8 = the realistic hikers")
    ap.add_argument("--thin-m", type=float, default=12.0)
    ap.add_argument("--public-share", type=float, default=0.3)
    ap.add_argument("--usage", help="test split: JSON file of scenario id -> Public or Private (e.g. the hardest "
                                    "flights private); flights it doesn't list are drawn with --public-share")
    ap.add_argument("--sim-config", default=str(ROOT / "sim_config"))
    ap.add_argument("--exclude", nargs="*", default=[], help="scenario ids to leave out")
    a = ap.parse_args(argv)
    flights = [(d, m) for d, m in find_flights(a.runs, set(a.maps), a.min_sim_version)
               if m.get("scenario_id") not in a.exclude]
    usage = json.loads(Path(a.usage).read_text(encoding="utf-8")) if a.usage else None
    print(json.dumps(export(a.split, flights, Path(a.out), a.salt, a.thin_m, a.public_share, Path(a.sim_config), usage),
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
