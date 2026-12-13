"""Write the leaderboards in README.md and docs/leaderboard.md from saved runs.

    python tools/leaderboard.py [--runs ../../runs]

Each board is one environment's current campaign (BOARDS below), named by the environment
(ForestSAR, WildFire, Landslide, Avalanche), not by its map's Unreal level (docs/missions.md). A row is one stack (agent and
model) and averages its runs, scored with the current scoring version (``vivid2.scoring``): runs
scored with an older version are rescored from their saved metrics, so the boards never mix
versions. The oracle (ground truth) is shown as a reference and not ranked. Runs are not in git;
the boards are regenerated from the run folders listed here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vivid2.scoring import current_scores  # noqa: E402

BOARDS: List[Dict[str, Any]] = [
    # forest_sar_v0.3: forest_trail_03 (new) and forest_trail_02 (as in v0.2, so its v0.2 runs count)
    {"env": "ForestSAR", "title": "Forest search and rescue", "campaign": "forest_sar_v0.3",
     "about": "Two usual mountain rescues in a Taiwan forest with a hiking trail: a lost party (one waving, one "
              "lying hurt, one sitting in a clearing) and a fall below the trail. Each is flown on a clear morning "
              "and in afternoon fog.",
     "folders": ["forest_sar_v2_ai_pilot", "films_v3_forest", "forest_sar_v2_rejoin", "forest_sar_v2_yolo",
                 "forest_sar_v0.3_yolo", "forest_sar_v2_oracle", "forest_sar_v0.3_oracle"]},
    # wildfire_v0.3: wildfire_v0.2's scenarios with the fire map (burnt area, its size, every fire)
    {"env": "WildFire", "title": "Wildfire search and fire mapping", "campaign": "wildfire_v0.3",
     "about": "Hikers trapped near a fire front in Lishan, Taiwan. The fire's no-fly area is off limits, and smoke "
              "haze hides people. Map the fire for the incident commander: the burnt area, its size and every fire.",
     "folders": ["wildfire_v0.3"]},
    {"env": "Landslide", "title": "Landslide search and damage mapping", "campaign": "landslide_v0.2",
     "about": "A slide cuts a mountain road. Find the people and map the damage: debris, blocked road, damaged "
              "houses and belongings.",
     "folders": ["landslide_v2"]},
    {"env": "Avalanche", "title": "Avalanche search and debris mapping", "campaign": "avalanche_v0.2",
     "about": "A slab avalanche at Tateyama, Japan, buries ski tourers. Find the people, map the debris and report "
              "the gear on it.",
     "folders": ["avalanche_v2"]},
]

STACKS = {  # agent kind -> (stack name, what it is)
    "ai_pilot": ("AI pilot", "the model flies the search: route, height, closer looks, when to stop"),
    "vlm": ("VLM search", "the model judges every photo; a fixed lawnmower route and closer-look rules"),
    "coverage_yolo": ("Detector search", "a person detector on every photo; a fixed lawnmower route"),
    "hybrid": ("Detector + VLM", "the detector proposes, the model judges"),
    "coverage_gt": ("Oracle", "simulator ground truth; the upper bound, not ranked"),
}
LAYERS = ("mission", "perception", "reasoning", "planning", "control", "safety", "damage")
START, END = "<!-- leaderboard:start -->", "<!-- leaderboard:end -->"


def model_name(agent: str, cfg: Dict[str, Any]) -> str:
    m = cfg.get("reasoner_model") or ((cfg.get("params") or {}).get("provider") or {}).get("model")
    if agent.startswith("coverage_yolo") or agent.startswith("hybrid"):
        det = "YOLOX-s" if "yolox-s" in agent else agent.split("-", 1)[-1]
        return det if not m else f"{det} + {pretty(m)}"
    if agent.startswith("coverage_gt"):
        return "ground truth"
    return pretty(m) if m else "?"


def pretty(model: str) -> str:
    c = re.fullmatch(r"claude-([a-z]+)-(\d+)-(\d+)", model)
    return f"Claude {c.group(1).title()} {c.group(2)}.{c.group(3)}" if c else model


def stack_name(agent: str) -> str:
    kind = agent.split("-", 1)[0]
    name = STACKS.get(kind, (kind, ""))[0]
    extras = [x for x in ("verify", "dip", "look", "zoom") if re.search(rf"-{x}(-|$)", agent)]
    if "verify" in extras:
        name += " + closer looks"
    if "zoom" in extras:
        name += " + zoom"
    if "dip" in extras:
        name += " + dips"
    return name


def campaign_scenarios(campaign: str) -> set:
    text = (REPO / "campaigns" / f"{campaign}.jsonc").read_text(encoding="utf-8")
    return {Path(p).stem for p in re.findall(r'"([^"]+\.jsonc)"', text)}


def scored(run_dir: Path) -> Optional[Dict[str, Any]]:
    """The run's result with its scores at the current scoring version."""
    r = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if r.get("mode") == "open_loop":
        return None
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    r["scores"] = current_scores(r, meta.get("weights"))
    r["_cost"] = sum(float(x.get("cost_usd") or 0) for name in ("decisions", "plans")
                     if (run_dir / f"{name}.jsonl").exists()
                     for x in map(json.loads, filter(str.strip, (run_dir / f"{name}.jsonl").read_text(
                         encoding="utf-8").splitlines())))
    r["_date"] = dt.date.fromtimestamp((run_dir / "result.json").stat().st_mtime)
    return r


def board_rows(runs: Path, board: Dict[str, Any]) -> List[Dict[str, Any]]:
    scen = campaign_scenarios(board["campaign"])
    by_agent: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for folder in board["folders"]:
        for res in sorted((runs / folder).rglob("result.json")):
            r = scored(res.parent)
            if r is None or r["scenario_id"] not in scen or r.get("team"):
                continue
            runs_of = by_agent.setdefault(r["agent"], {})
            if r["run_id"] not in runs_of or r["_date"] > runs_of[r["run_id"]]["_date"]:
                runs_of[r["run_id"]] = r
    n_runs = max((len(v) for v in by_agent.values()), default=0)
    rows = []
    for agent, rr in by_agent.items():
        rs = list(rr.values())
        mi = [r["metrics"]["mission"] for r in rs]
        layer = {k: [r["scores"].get(k) for r in rs if r["scores"].get(k) is not None] for k in LAYERS}
        rows.append({
            "agent": agent, "stack": stack_name(agent), "model": model_name(agent, rs[0]["agent_config"]),
            "ranked": all(r.get("eligible", True) for r in rs) and not agent.startswith("coverage_gt"),
            "overall": float(np.mean([r["scores"]["overall"] for r in rs])),
            "found": sum(m["targets_found"] for m in mi), "total": sum(m["targets_total"] for m in mi),
            "false_alarms": sum(m["false_alarms"] for m in mi),
            "minutes": float(np.mean([m["mission_time_s"] for m in mi])) / 60.0,
            "collisions": sum(r["metrics"]["safety"]["collisions"] for r in rs),
            "layers": {k: (float(np.mean(v)) if v else None) for k, v in layer.items()},
            "cost": float(np.mean([r["_cost"] for r in rs])), "runs": len(rs), "of": n_runs,
            "date": max(r["_date"] for r in rs),
        })
    rows.sort(key=lambda x: (not x["ranked"], -x["overall"]))
    return rows


def fmt(v: Optional[float], nd: int = 1) -> str:
    return "–" if v is None else f"{v:.{nd}f}"


def table(rows: List[Dict[str, Any]], detail: bool) -> str:
    damage = any(r["layers"]["damage"] is not None for r in rows)
    head = ["#", "Stack", "Model", "Overall", "People found", "False alarms", "Minutes"]
    if detail:
        head += ["Mission", "Perception", "Reasoning", "Planning", "Control", "Safety"]
    else:
        head += ["Safety"]
    head += ["Damage map"] if damage else []
    head += ["API $ / run", "Runs"] if detail else ["API $ / run"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    rank = 0
    for r in rows:
        if not detail and r["runs"] < r["of"]:
            continue  # the README shows only stacks that flew every run; the site shows "n of N"
        rank += r["ranked"]
        cells = [str(rank) if r["ranked"] else "ref.", r["stack"], r["model"],
                 f"**{r['overall']:.1f}**" if r["ranked"] else f"{r['overall']:.1f}",
                 f"{r['found']} / {r['total']}", str(r["false_alarms"]), f"{r['minutes']:.1f}"]
        lay = r["layers"]
        if detail:
            cells += [fmt(lay[k]) for k in ("mission", "perception", "reasoning", "planning", "control", "safety")]
        else:
            cells += [fmt(lay["safety"], 0)]
        cells += [fmt(lay["damage"])] if damage else []
        cells += [f"{r['cost']:.2f}"]
        if detail:
            cells += [f"{r['runs']}" + (f" of {r['of']}" if r["runs"] < r["of"] else "")]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def render(runs: Path, detail: bool) -> str:
    parts = []
    for b in BOARDS:
        rows = board_rows(runs, b)
        if not rows:
            continue
        date = max(r["date"] for r in rows)
        parts.append(f"### {b['env']}: {b['title']}\n\n{b['about']} Campaign `{b['campaign']}`, "
                     f"{rows[0]['of']} runs per stack, updated {date:%Y-%m-%d}.\n\n{table(rows, detail)}\n")
    return "\n".join(parts)


def splice(path: Path, body: str) -> bool:
    text = path.read_text(encoding="utf-8")
    i, j = text.index(START) + len(START), text.index(END)
    new = text[:i] + "\n" + body.rstrip() + "\n" + text[j:]
    if new != text:
        path.write_text(new, encoding="utf-8")
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default=str(REPO / "runs"), help="the runs folder (default: runs/)")
    args = ap.parse_args()
    runs = Path(args.runs)
    for path, detail in ((REPO / "README.md", False), (REPO / "docs" / "leaderboard.md", True)):
        changed = splice(path, render(runs, detail))
        print(f"{path.relative_to(REPO)}: {'updated' if changed else 'unchanged'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
