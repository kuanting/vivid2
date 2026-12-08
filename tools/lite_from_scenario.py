"""VIVID 2 scenarios as VIVID 2 Lite missions, in the planning competition's layout.

A plan made for these missions in Lite (same NED frame, area, home, time limit, no-fly areas) can be flown
in VIVID 2 on the scenario with ``vivid2 run --agent plan --plan plans.csv``: the CSV's mission_id is the
scenario id.

    python tools/lite_from_scenario.py scenarios/forest_sar/forest_trail_01.jsonc --rasters maps --out flyoff
    python tools/lite_from_scenario.py <scenarios> --rasters maps --out flyoff --with-people   # for scoring

Writes ``<out>/<split>/missions.json`` and ``<out>/<split>/priors/<id>.npy``. Without ``--with-people``
the missions carry no people (as given to a planner); with it, the scenario's people, so Lite can score a
plan.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivid2.lite.core import Rasters  # noqa: E402
from vivid2.lite.missions import from_scenario  # noqa: E402
from vivid2.scenario import load_jsonc  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--rasters", required=True, help="folder of <map>.npz Lite rasters")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="flyoff")
    ap.add_argument("--with-people", action="store_true")
    a = ap.parse_args(argv)
    d = Path(a.out) / a.split
    (d / "priors").mkdir(parents=True, exist_ok=True)
    rasters, docs = {}, []
    for path in a.scenarios:
        spec = load_jsonc(path)
        m = spec["scene"]["map"]
        if m not in rasters:
            f = Path(a.rasters) / f"{m}.npz"
            if not f.exists():
                print(f"no Lite rasters for {m} ({f})", file=sys.stderr)
                return 2
            rasters[m] = Rasters.load(f)
        mission, prior = from_scenario(spec, rasters[m], with_people=a.with_people)
        np.save(d / "priors" / f"{mission.id}.npy", prior.grid)
        doc = mission.to_dict() if a.with_people else mission.public_dict()
        doc["prior"] = {"file": f"priors/{mission.id}.npy", **prior.meta()}
        docs.append(doc)
        print(f"{mission.id}: {m}, {len(mission.area_ne)}-corner area, {mission.time_limit_s:.0f} s, "
              f"{len(mission.no_fly)} no-fly, {mission.n_people} people")
    (d / "missions.json").write_text(json.dumps(docs, indent=1), encoding="utf-8")
    print(d / "missions.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
