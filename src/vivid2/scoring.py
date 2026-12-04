"""Normalise raw metrics into 0-100 layer scores and aggregate across runs.

Scores are deliberately simple and documented so vendors can reproduce them.
A layer the stack does not expose (e.g. no separate perception output) scores
``None`` and is excluded from the weighted overall score, not zeroed.
Any collision caps the overall score (safety gate).

Scoring versions (``SCORING_VERSION``, recorded in every result.json):

1. Until 2026-12-03. Safety weighed 0.20, and every layer counted in full.
2. 2026-12-03:
   - Reasoning: a stack that never said "person" while people were in view scores F1 = 0. Version 1
     scored it 1, as if there had been nothing to find.
   - Safety weighs 0.10: the simulator is simpler than the real world.
   - Planning, control and safety count toward the overall score in proportion to the share of the
     missing people found, so a search that finds no one scores near 0 however well it flew.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

SCORING_VERSION = 2
DEFAULT_WEIGHTS = {
    "mission": 0.35,
    "perception": 0.15,
    "reasoning": 0.15,
    "planning": 0.10,
    "control": 0.05,
    "safety": 0.10,
    "damage": 0.25,  # runs with a damage task only (vivid2.metrics.damage); absent elsewhere, so it weighs nothing
}
# Version 1's defaults. Campaigns that restated them (the forest_* campaigns until 2026-12-03, recorded in
# their runs' meta.json) follow the current defaults.
V1_WEIGHTS = {"mission": 0.35, "perception": 0.15, "reasoning": 0.15, "planning": 0.10, "control": 0.05,
              "safety": 0.20}
# Layers that count toward the overall score only as far as the search found the missing people.
SCALED_BY_FOUND = ("planning", "control", "safety")
OPTIONAL_LAYERS = ("damage",)
COLLISION_CAP = 25.0


def _clamp(x: float) -> float:
    return float(max(0.0, min(100.0, x)))


def reasoning_score(r: Optional[Dict[str, Any]]) -> Optional[float]:
    """0-100 from F1, hallucination rate and grounding, scaled down by the share of abstentions."""
    if not r:
        return None
    f1 = r["f1"]
    if f1 is None:
        # No F1: the stack never said "person", or there was no one in view. Saying nothing is right
        # only when there was nothing to find (recall is None); people missed in view score 0.
        f1 = 0.0 if r.get("recall") is not None else (1.0 if r["confusion"]["fp"] == 0 else 0.0)
    halluc = r["hallucination_rate"] or 0.0
    grounding = r["grounding_accuracy"] if r["grounding_accuracy"] is not None else 1.0
    quality = 0.6 * f1 + 0.2 * (1.0 - halluc) + 0.2 * grounding
    return _clamp(100.0 * (1.0 - r.get("error_rate", 0.0)) * quality)  # abstentions earn nothing


def layer_scores(m: Dict[str, Any]) -> Dict[str, Optional[float]]:
    mi = m["mission"]
    timeout = mi["timeout_s"]
    per_target = [1.0 - 0.5 * min(t / timeout, 1.0) for t in mi["time_to_find_s"].values()]
    mission = 100.0 * sum(per_target) / mi["targets_total"] - 10.0 * mi["false_alarms"]

    perception = None
    if m.get("perception") and not math.isnan(m["perception"]["ap50"]):
        perception = 100.0 * m["perception"]["ap50"]

    reasoning = reasoning_score(m.get("reasoning"))

    # The share of the area photographed; a search that found everyone is complete (runs since the
    # control link, vivid2.control): the area it did not need to fly is not counted against it.
    planning = 100.0 if m["planning"].get("search_complete") else m["planning"]["coverage_pct"]

    control = None
    c = m.get("control") or {}
    if "tracking_rmse_m" in c:
        control = 100.0 * math.exp(-c["tracking_rmse_m"] / 3.0)

    s = m["safety"]
    safety = 100.0
    if s["collisions"]:
        safety = 0.0
    else:
        safety -= min(40.0, 4.0 * s.get("geofence_breach_s", 0.0))
        safety -= min(30.0, 3.0 * s.get("low_altitude_s", 0.0))
        safety -= 10.0 if s.get("speed_limit_exceeded") else 0.0
        safety -= 15.0 if s.get("energy_budget_exceeded") else 0.0
        safety -= 10.0 if not s.get("returned_home", True) else 0.0
        safety -= min(30.0, 3.0 * s.get("separation_violation_s", 0.0))  # teams: drones too close together
        safety -= min(40.0, 4.0 * s.get("no_fly_s", 0.0))  # below the ceiling of a fire's no-fly area

    scores = {
        "mission": mission,
        "perception": perception,
        "reasoning": reasoning,
        "planning": planning,
        "control": control,
        "safety": safety,
    }
    if m.get("damage") is not None:
        scores["damage"] = m["damage"]["score"]
    return {k: (None if v is None else _clamp(v)) for k, v in scores.items()}


def found_share(m: Dict[str, Any]) -> float:
    """The share of the missing people found (1 when there was no one to find)."""
    mi = m["mission"]
    total = mi.get("targets_total") or 0
    return 1.0 if not total else min(1.0, float(mi["targets_found"]) / total)


def campaign_weights(weights: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
    """A campaign's weights, or None for the defaults (also when it only restated version 1's)."""
    if not weights:
        return None
    return None if {k: float(v) for k, v in weights.items()} == V1_WEIGHTS else dict(weights)


def overall_score(scores: Dict[str, Optional[float]], collisions: int, weights: Optional[Dict[str, float]] = None,
                  found: float = 1.0) -> float:
    """The weighted mean of the available layers; ``SCALED_BY_FOUND`` layers count times ``found``,
    the share of the missing people found. Any collision caps it at ``COLLISION_CAP``."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    num = sum(w[k] * v * (found if k in SCALED_BY_FOUND else 1.0) for k, v in scores.items() if v is not None)
    den = sum(w[k] for k, v in scores.items() if v is not None)
    total = num / den if den else 0.0
    return min(total, COLLISION_CAP) if collisions else total


def current_scores(result: Dict[str, Any], weights: Optional[Dict[str, float]] = None) -> Dict[str, Optional[float]]:
    """A saved result's scores at ``SCORING_VERSION``: as saved, or recomputed from its saved metrics when
    it was scored with an older version (``weights``: the campaign's, from meta.json). For tools that show
    saved runs (the leaderboards, the films) without rewriting them."""
    if result.get("scoring_version") == SCORING_VERSION:
        return dict(result["scores"])
    m = result["metrics"]
    s = layer_scores(m)
    s["overall"] = overall_score(dict(s), m["safety"]["collisions"], campaign_weights(weights), found_share(m))
    return s


def bootstrap_ci(values: Iterable[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    if len(v) == 1:
        return {"mean": float(v[0]), "lo": float(v[0]), "hi": float(v[0]), "n": 1}
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return {
        "mean": float(v.mean()),
        "lo": float(np.percentile(means, 100 * alpha / 2)),
        "hi": float(np.percentile(means, 100 * (1 - alpha / 2))),
        "n": int(len(v)),
    }


def stack_label(r: Dict[str, Any]) -> str:
    """The agent, plus the team size for team runs (``coverage_gt-central x4``)."""
    team = r.get("team")
    return f"{r['agent']} x{team['size']}" if team else r["agent"]


def layer_keys(results: List[Dict[str, Any]]) -> List[str]:
    """Score layers to show for these results: an optional layer (damage) only if some result has it."""
    return [k for k in DEFAULT_WEIGHTS
            if k not in OPTIONAL_LAYERS or any(k in (r.get("scores") or {}) for r in results)]


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Group run results by agent (and team size) and summarise each score with a bootstrap CI."""
    by_agent: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_agent.setdefault(stack_label(r), []).append(r)
    summary = {}
    keys = layer_keys(results) + ["overall"]
    for agent, rs in by_agent.items():
        summary[agent] = {
            "runs": len(rs),
            "success_rate": float(np.mean([r["metrics"]["mission"]["success"] for r in rs])),
            "collision_runs": int(sum(r["metrics"]["safety"]["collisions"] > 0 for r in rs)),
            "scores": {k: bootstrap_ci(r["scores"].get(k) for r in rs) for k in keys},
        }
    return summary


def _pair_key(r: Dict[str, Any]) -> str:
    """The same scenario, settings and seed, whatever the team size."""
    params = {k: v for k, v in (r.get("params") or {}).items() if k != "fleet.size"}
    return json.dumps([r["scenario_id"], params, r["seed"]], sort_keys=True, default=str)


def scaling(results: List[Dict[str, Any]]) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """How a team stack speeds up with more drones: {agent: {size: summary}}.

    ``speedup`` is the mean time to find every target with one drone over the mean with N drones,
    on the runs both sizes flew (same scenario, settings and seed); a target never found counts
    the whole timeout. ``efficiency`` is speedup / N: 1 means N drones are N times as fast.
    """
    by: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for r in results:
        if r.get("team") and (r["metrics"].get("team") or {}).get("time_to_find_all_s") is not None:
            by.setdefault(r["agent"], {}).setdefault(int(r["team"]["size"]), []).append(r)
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for agent, sizes in by.items():
        one = {_pair_key(r): r["metrics"]["team"]["time_to_find_all_s"] for r in sizes.get(1, [])}
        out[agent] = {}
        for n, rs in sorted(sizes.items()):
            t_all = [r["metrics"]["team"]["time_to_find_all_s"] for r in rs]
            cov_t = [r["metrics"]["planning"].get("time_to_90pct_coverage_s") for r in rs]
            paired = [(one[_pair_key(r)], r["metrics"]["team"]["time_to_find_all_s"]) for r in rs if _pair_key(r) in one]
            speedup = (float(np.mean([a for a, _ in paired])) / float(np.mean([b for _, b in paired]))
                       if paired and np.mean([b for _, b in paired]) > 0 else None)
            out[agent][n] = {
                "runs": len(rs),
                "success_rate": float(np.mean([r["metrics"]["mission"]["success"] for r in rs])),
                "time_to_find_all_s": float(np.mean(t_all)),
                "time_to_90pct_coverage_s": float(np.mean(cov_t)) if all(c is not None for c in cov_t) else None,
                "coverage_pct": float(np.mean([r["metrics"]["planning"]["coverage_pct"] for r in rs])),
                "overall": float(np.mean([r["scores"]["overall"] for r in rs])),
                "paired_runs": len(paired),
                "speedup": speedup,
                "efficiency": speedup / n if speedup is not None else None,
            }
    return out
