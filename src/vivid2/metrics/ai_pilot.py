"""What the AI pilot decided and how long it took (vivid2.stack.reference.ai_pilot; docs/ai_pilot.md).

Computed only for runs with the pilot's ``plans`` stream, so every other run's metrics stay as they
were. Shown on the scorecard, not scored: the decisions already count through the mission, planning
and safety scores. Times are mission seconds (the ``mission_s`` of the pilot's records).
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from vivid2.recorder import RunLog


def _paired_s(starts: List[Dict[str, Any]], ends: List[Dict[str, Any]], key: str = "look") -> List[float]:
    """Durations of start/end event pairs with the same ``key``."""
    end_at = {e.get(key): e for e in ends}
    out = []
    for s in starts:
        e = end_at.get(s.get(key))
        if e is not None and "mission_s" in s and "mission_s" in e:
            out.append(max(float(e["mission_s"]) - float(s["mission_s"]), 0.0))
    return out


def ai_pilot_metrics(log: RunLog) -> Optional[Dict[str, Any]]:
    plans = log["plans"]
    if not plans:
        return None
    events = log["events"]

    def kind(k: str) -> List[Dict[str, Any]]:
        return [e for e in events if e.get("kind") == k]

    photos = [d for d in log["decisions"] if d.get("layer") == "reasoner" and d.get("phase") == "survey"]
    closeups = [d for d in log["decisions"] if d.get("layer") == "reasoner" and d.get("phase") == "verify"]
    routes = kind("route_set")
    looks = [e for e in kind("verify_start") if "look" in e]
    look_s = _paired_s(looks, kind("verify_end"))
    rejoin_s = _paired_s(kind("rejoin_start"), kind("rejoin_end"))
    reports = kind("pilot_report")
    ends = kind("mission_end")
    thinking = sum(float(d.get("response_s") or 0.0) for d in photos + closeups)
    plan_s = sum(float(p.get("response_s") or 0.0) for p in plans)
    return {
        "plan_calls": len(plans),
        "plan_retries": sum(int(p.get("attempt", 1)) > 1 for p in plans),
        "plan_unusable": sum(bool(p.get("problems")) for p in plans),
        "plan_repairs": sum(len(p.get("repairs") or []) for p in plans),
        "plan_actions": dict(Counter(p.get("action") or "unusable" for p in plans)),
        "plan_time_s": plan_s,
        "plan_cost_usd": float(sum(float(p.get("cost_usd") or 0.0) for p in plans)),
        "plan_input_tokens": int(sum(int(p.get("input_tokens") or 0) for p in plans)),
        "plan_output_tokens": int(sum(int(p.get("output_tokens") or 0) for p in plans)),
        "routes": len(routes),
        "heights_m": [float(r["height_m"]) for r in routes if "height_m" in r],
        "route_planned_m": float(sum(float(r.get("length_m") or 0.0) for r in routes)),
        "photo_actions": dict(Counter(str(d["output"].get("action") or "none") for d in photos)),
        # photos where the model saw a possible person but flew on without a look or a report
        "candidates_passed": sum(bool(d["output"].get("target_found")) and d["output"].get("action") == "continue"
                                 for d in photos),
        "looks": len(looks),
        "look_time_s": float(sum(look_s)),
        "look_times_s": [round(s, 2) for s in look_s],
        "closeups": len(closeups),
        "looks_dismissed": sum(e.get("decision") == "dismiss" for e in kind("verify_end")),
        "rejoin_choices": dict(Counter(e.get("choice") for e in kind("rejoin_start"))),
        "rejoin_time_s": float(sum(rejoin_s)),
        "skipped_m": float(sum(float(e.get("skipped_m") or 0.0) for e in kind("rejoin_end"))),
        "reports_direct": sum(e.get("how") == "direct" for e in reports),
        "reports_after_look": sum(e.get("how") == "after_look" for e in reports),
        "guard_climbs": len(kind("guard_climb")),
        "thinking_time_s": thinking + plan_s,
        "ended_by": ends[-1].get("by") if ends else None,
        "map_seen_pct": ends[-1].get("map_seen_pct") if ends else None,
    }
