"""Compare a VIVID 2 flight of a Lite plan (``vivid2 run --agent plan``) with what Lite predicts for it.

    python tools/lite_vs_vivid2.py <run dir> [<run dir> ...] --plan plans.csv --rasters <rasters folder>

For each run: the run's scenario as a Lite mission (``vivid2.lite.missions.from_scenario``, with its people)
flown in Lite with the same plan, against the VIVID 2 flight:

* the path: how far each VIVID 2 position (every 0.5 s, from the first waypoint on) is from Lite's path,
  across the ground and in height above home; and the time each took to fly the plan;
* who was found: in Lite, a person in 2 photos by the sensor model; in VIVID 2, a person in 2 photos where the
  ground truth says visible (at least the visible pixels and contrast of VIVID 2's rule), and the time.

Prints a line per run and a total; ``--json`` saves everything.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivid2.lite.core import Rasters, fly  # noqa: E402
from vivid2.lite.missions import from_scenario  # noqa: E402
from vivid2.scenario import load_jsonc  # noqa: E402
from vivid2.sim.segmentation import MIN_CONTRAST, min_visible_px  # noqa: E402

FOUND_PHOTOS = 2


def read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def vivid2_found(run_dir: Path, t0_ns: int):
    """Person id -> mission time (s) of their FOUND_PHOTOS-th clearly visible photo."""
    counts, found = {}, {}
    for r in read_jsonl(run_dir / "frames.jsonl"):
        if r.get("camera", "Payload") != "Payload":
            continue
        need = min_visible_px(r["width"], r["height"])
        for g in r.get("gt") or []:
            if (g.get("visible_px") or 0) >= need and (g.get("contrast") or 0) >= MIN_CONTRAST:
                pid = g["object_id"]
                counts[pid] = counts.get(pid, 0) + 1
                if counts[pid] == FOUND_PHOTOS:
                    found[pid] = (r["t"] - t0_ns) / 1e9
    return found


def path_error(lite_track: np.ndarray, v_ned: np.ndarray, home_down_lite: float, home_down_v: float):
    """Across-ground distance of each VIVID 2 point to Lite's path (polyline), and height-above-home error at
    the nearest Lite point."""
    p = lite_track[:, 1:3]
    a, b = p[:-1], p[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-9)
    h_lite = home_down_lite - lite_track[:, 3]
    across, height = [], []
    for q in v_ned:
        t = np.clip(((q[:2] - a) * ab).sum(1) / L2, 0, 1)
        proj = a + t[:, None] * ab
        d = np.hypot(*(proj - q[:2]).T)
        k = int(np.argmin(d))
        across.append(d[k])
        hl = h_lite[k] + t[k] * (h_lite[k + 1] - h_lite[k])
        height.append(abs((home_down_v - q[2]) - hl))
    return np.asarray(across), np.asarray(height)


def compare(run_dir: Path, plans, rasters_dir: Path):
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    spec = load_jsonc(meta["scenario_source"])
    sid = meta["scenario_id"]
    plan = plans[sid]
    rasters = Rasters.load(rasters_dir / f"{meta['map']}.npz")
    mission, _ = from_scenario(spec, rasters, with_people=True)
    lite = fly(mission, plan, rasters)
    t0 = int(meta["t0_ns"])
    traj = read_jsonl(run_dir / "trajectory.jsonl")
    t = np.array([(r["t"] - t0) / 1e9 for r in traj])
    pos = np.array([r["pos"] for r in traj], float)
    home_down_v = float(meta["start_ned"][2])
    home_down_lite = float(lite.track[0, 3])
    # from the first time VIVID 2 is near the plan's first waypoint (the climb differs) to the end
    first = np.array(lite.track[np.argmax(home_down_lite - lite.track[:, 3] > 5.0), 1:3])
    near = np.hypot(*(pos[:, :2] - first).T) < 10.0
    start = int(np.argmax(near)) if near.any() else 0
    keep = np.arange(start, len(t), max(1, int(round(0.5 / max(np.median(np.diff(t)), 1e-3)))))
    across, height = path_error(lite.track, pos[keep], home_down_lite, home_down_v)
    v_found = vivid2_found(run_dir, t0)
    people = [p.id for p in mission.people]
    agree = sum((p in lite.found) == (p in v_found) for p in people)
    out = {
        "run": run_dir.name, "scenario": sid, "map": meta["map"],
        "time_s": {"lite": round(float(lite.t_end), 1), "vivid2": round(float(t[-1]), 1),
                   "vivid2_end": meta.get("end_reason")},
        "across_m": {"median": round(float(np.median(across)), 2), "p90": round(float(np.percentile(across, 90)), 2),
                     "max": round(float(across.max()), 2)},
        "height_m": {"median": round(float(np.median(height)), 2), "p90": round(float(np.percentile(height, 90)), 2)},
        "found": {"lite": {p: round(lite.found[p], 1) for p in people if p in lite.found},
                  "vivid2": {p: round(v_found[p], 1) for p in people if p in v_found}},
        "people": len(people), "agree": agree,
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--plan", required=True, help="CSV mission_id,plan (mission_id = scenario id)")
    ap.add_argument("--rasters", required=True)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    with open(a.plan, newline="", encoding="utf-8") as f:
        plans = {r["mission_id"]: r["plan"] for r in csv.DictReader(f)}
    rows = []
    for rd in a.runs:
        r = compare(Path(rd), plans, Path(a.rasters))
        rows.append(r)
        print(f"{r['scenario']:22s} {r['map']:12s} time Lite {r['time_s']['lite']:6.0f} s, VIVID 2 "
              f"{r['time_s']['vivid2']:6.0f} s; off Lite's path {r['across_m']['median']:.1f} m median, "
              f"{r['across_m']['p90']:.1f} m p90, height {r['height_m']['median']:.1f} m; found Lite "
              f"{len(r['found']['lite'])}, VIVID 2 {len(r['found']['vivid2'])} of {r['people']} (agree {r['agree']})")
    n = sum(r["people"] for r in rows)
    print(f"who was found agrees for {sum(r['agree'] for r in rows)} of {n} people")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
