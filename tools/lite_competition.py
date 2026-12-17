"""Build the files of the planning competition ("Plan the search") from VIVID 2 Lite rasters.

    python tools/lite_competition.py --rasters <dir with <map>.npz> --out <private folder> --seed <secret>

Writes, under --out:

    data/                       upload as the competition's data (students see all of it)
      maps/<Map>.npz            ground_down, top_down (NED down, m), n0, e0, cell_m, observed
      train/missions.json       practice missions WITH the people (answers), for local scoring
      train/priors/<id>.npy     each mission's probability map (see the mission's "prior" block)
      test/missions.json        competition missions without the people
      test/priors/<id>.npy
      sample_submission.csv     mission_id,plan: the lawnmower baseline
      vivid2_lite.py            the simulator and scorer (src/vivid2/lite/core.py)
    private/                    NEVER publish: the answers
      solution.csv              mission_id,Usage,mission (the full mission JSON)
      missions_full.json
      baseline.json             baseline scores, public and private
    metric/plan_metric.py       paste into the Kaggle metric notebook (self-contained: simulator + maps)

The hidden missions depend only on --seed: keep it secret, like the files under private/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivid2.lite.baselines import lawnmower  # noqa: E402
from vivid2.lite.core import LITE_VERSION, Mission, Rasters, evaluate  # noqa: E402
from vivid2.lite.missions import MAPS, generate  # noqa: E402

CORE = ROOT / "src" / "vivid2" / "lite" / "core.py"

METRIC_TAIL = '''

# ==========================================================================================================
# Kaggle metric: the code above is VIVID 2 Lite (vivid2_lite.py in the competition data), unchanged.

import pandas as pd  # noqa: E402

MAPS_B64 = __MAPS_B64__
_RASTERS = {}


class ParticipantVisibleError(Exception):
    pass


def _rasters(name):
    if name not in _RASTERS:
        _RASTERS[name] = Rasters.from_b64(MAPS_B64[name])
    return _RASTERS[name]


def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    """Mean mission score (0-100) of the submitted plans; a missing plan scores 0. A plan that cannot be
    read fails the submission with its mission and the reason (check plans with vivid2_lite.parse_plan)."""
    if "plan" not in submission.columns:
        raise ParticipantVisibleError("the submission needs the columns mission_id,plan")
    plans = dict(zip(submission[row_id_column_name].astype(str), submission["plan"]))
    scores = []
    for mid, mission_json in zip(solution[row_id_column_name].astype(str), solution["mission"]):
        plan = plans.get(mid)
        if not isinstance(plan, str) or not plan.strip():
            scores.append(0.0)
            continue
        mission = Mission.from_dict(json.loads(mission_json))
        result = evaluate(mission, plan, _rasters(mission.map))
        if "error" in result:
            raise ParticipantVisibleError(f"mission {mid}: {result['error']}")
        scores.append(float(result["score"]))
    return float(np.mean(scores)) if scores else 0.0


# Kaggle's metric check reads score's annotations and wants the types themselves; "from __future__ import
# annotations" at the top (VIVID 2 Lite's) would leave them as text ("float").
score.__annotations__ = {"solution": pd.DataFrame, "submission": pd.DataFrame, "row_id_column_name": str,
                         "return": float}
'''


def build(rasters_dir: Path, out: Path, seed: int, maps, practice: int, public: int, private: int,
          public_hard: int, private_hard: int, practice_hard: int = 2) -> dict:
    rasters = {}
    for m in maps:
        p = rasters_dir / f"{m}.npz"
        if p.exists():
            # The metric holds the maps in their compact form (ground to 1 cm, heights to 1 dm). Use that form
            # everywhere, so the students' maps, the missions and the baseline score as the leaderboard does.
            rasters[m] = Rasters.from_b64(Rasters.load(p).to_b64())
        else:
            print(f"skipping {m}: no rasters at {p}")
    if not rasters:
        raise SystemExit("no rasters")
    data, priv, met = out / "data", out / "private", out / "metric"
    for d in (data / "maps", data / "train" / "priors", data / "test" / "priors", priv, met):
        d.mkdir(parents=True, exist_ok=True)
    for m, r in rasters.items():
        with np.load(rasters_dir / f"{m}.npz", allow_pickle=False) as z:
            keep = {k: z[k] for k in z.files if k not in ("ground_down", "top_down")}  # observed, source, ...
        np.savez_compressed(data / "maps" / f"{m}.npz", ground_down=r.ground_down, top_down=r.top_down, **keep)
    shutil.copy2(CORE, data / "vivid2_lite.py")

    rng = np.random.RandomState(seed)
    train, test = [], []  # (mission, prior, usage)
    for m, r in rasters.items():
        plan = (["train"] * practice + ["Public"] * public + ["Private"] * private)
        # the last practice_hard practice missions of each map are hard ones (dusk or fog, less time), so students
        # can try their plans on what the private board holds most of
        hard = ([k >= practice - practice_hard for k in range(practice)] + [k < public_hard for k in range(public)]
                + [k < private_hard for k in range(private)])
        for split, h in zip(plan, hard):
            for attempt in range(20):
                s = int(rng.randint(1, 2 ** 31 - 1))
                try:
                    mission, prior = generate(m, r, "tmp", s, hard=h)
                    break
                except RuntimeError:
                    continue
            else:
                raise RuntimeError(f"no mission for {m}")
            (train if split == "train" else test).append((mission, prior, split))
    order = rng.permutation(len(test))
    test = [test[k] for k in order]
    for k, (mission, prior, _) in enumerate(train):
        mission.id = f"P{k + 1:03d}"
    for k, (mission, prior, _) in enumerate(test):
        mission.id = f"M{k + 1:03d}"

    def entry(mission: Mission, prior, full: bool) -> dict:
        d = mission.to_dict() if full else mission.public_dict()
        d["prior"] = {"file": f"priors/{mission.id}.npy", **prior.meta()}
        return d

    for split, items, full in (("train", train, True), ("test", test, False)):
        docs = []
        for mission, prior, _ in items:
            np.save(data / split / "priors" / f"{mission.id}.npy", prior.grid)
            docs.append(entry(mission, prior, full))
        (data / split / "missions.json").write_text(json.dumps(docs, indent=1), encoding="utf-8")
    (priv / "missions_full.json").write_text(
        json.dumps([{**entry(m, p, True), "usage": u} for m, p, u in test], indent=1), encoding="utf-8")

    baseline = {"Public": [], "Private": [], "train": []}
    with (data / "sample_submission.csv").open("w", newline="", encoding="utf-8") as f, \
            (priv / "solution.csv").open("w", newline="", encoding="utf-8") as g:
        sub, sol = csv.writer(f), csv.writer(g)
        sub.writerow(["mission_id", "plan"])
        sol.writerow(["mission_id", "Usage", "mission"])
        for mission, prior, usage in test:
            plan = lawnmower(mission, rasters[mission.map])
            sub.writerow([mission.id, plan])
            sol.writerow([mission.id, usage, json.dumps(mission.to_dict())])
            baseline[usage].append(evaluate(mission, plan, rasters[mission.map])["score"])
    for mission, prior, _ in train:
        baseline["train"].append(evaluate(mission, lawnmower(mission, rasters[mission.map]),
                                          rasters[mission.map])["score"])
    summary = {k: round(float(np.mean(v)), 2) for k, v in baseline.items() if v}
    summary.update({"lite_version": LITE_VERSION, "maps": sorted(rasters), "train_missions": len(train),
                    "test_missions": len(test),
                    "public": sum(u == "Public" for *_, u in test), "private": sum(u == "Private" for *_, u in test)})
    (priv / "baseline.json").write_text(json.dumps({"summary": summary, "scores": baseline}, indent=1),
                                        encoding="utf-8")

    maps_b64 = {m: r.to_b64() for m, r in rasters.items()}
    code = CORE.read_text(encoding="utf-8") + METRIC_TAIL.replace("__MAPS_B64__", json.dumps(maps_b64, indent=1))
    (met / "plan_metric.py").write_text(code, encoding="utf-8")
    summary["metric_kb"] = round(len(code.encode()) / 1024)
    summary["core_sha256"] = hashlib.sha256(CORE.read_bytes()).hexdigest()[:16]
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rasters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True, help="secret: decides every hidden mission")
    ap.add_argument("--maps", nargs="*", default=list(MAPS))
    ap.add_argument("--practice", type=int, default=6, help="practice missions per map (with answers)")
    ap.add_argument("--public", type=int, default=3, help="public-board missions per map")
    ap.add_argument("--private", type=int, default=7, help="private-board missions per map")
    ap.add_argument("--public-hard", type=int, default=1)
    ap.add_argument("--private-hard", type=int, default=4)
    ap.add_argument("--practice-hard", type=int, default=2, help="hard missions among each map's practice missions")
    a = ap.parse_args(argv)
    summary = build(Path(a.rasters), Path(a.out), a.seed, a.maps, a.practice, a.public, a.private,
                    a.public_hard, a.private_hard, a.practice_hard)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
