"""The cut of "Under the Canopy" (about 2.5 minutes at 30 fps): the AI pilot on ForestTaiwan.

Story shots are the Movie Render Queue renders of ``forest_plan.py`` (placeholders until rendered); data shots
are drawn from the run (``forest_shots.py``, ``disaster_shots.py``, ``data_shots.py``). Every route, height,
word, point and decision on screen is the AI model's real answer during the run (``plans.jsonl``,
``decisions.jsonl``); the leaderboard is the campaign's saved runs. As in the other films, the AI model is
never named.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from demo_movie import compose as cp
from demo_movie import disaster_shots as dz
from demo_movie import forest_shots as fs
from demo_movie import typo as ty
from demo_movie.edit import AI, cap
from demo_movie.forest_plan import FRAMES, time_of_day
from demo_movie.story import Story

TITLE = "Under the Canopy"
# how the film names the people of forest_trail_01 (by what they wear, as the brief does)
PEOPLE = {"Hiker1": {"label": "hiker in blue", "who": "the hiker in blue"},
          "Hiker2": {"label": "hiker in green", "who": "the hiker in green"},
          "Hiker3": {"label": "hiker in red", "who": "the hiker in red"}}


def _n(k: int, noun: str) -> str:
    return f"{k} {noun}" + ("" if k == 1 else "s")


def end_card(story: Story) -> np.ndarray:
    end = ty.card([("VIVID 2", 120, "display"), ("Virtual Validation for AI Drones", 44, "light"),
                   (f"{TITLE} · a VIVID 2 forest search", 36, "regular"),
                   ("open benchmark · MIT · github.com/kuanting/vivid2", 30, "regular")])
    ty.text(end, (ty.W // 2, ty.H - 92),
            f"The flight re-enacts VIVID 2 run {story.run.meta.get('run_id', '')} (an AI model piloting one drone).",
            22, "light", color=(170, 170, 170), anchor="ma", shadow=False)
    ty.text(end, (ty.W // 2, ty.H - 58), "Its routes, heights, words and decisions are its real answers during that run. "
            "All on-screen data is real.", 22, "light", color=(170, 170, 170), anchor="ma", shadow=False)
    return end


def board_rows(runs_dir: Optional[Path], campaign: str) -> List[Dict[str, Any]]:
    """The campaign's leaderboard rows (tools/leaderboard.py), or [] if it can't be built here."""
    if runs_dir is None:
        return []
    try:
        import leaderboard as lb
    except ImportError:
        return []
    board = next((b for b in lb.BOARDS if b["campaign"] == campaign), None)
    return lb.board_rows(Path(runs_dir), board) if board else []


class Cut:
    def __init__(self, story: Story, plan: Dict[str, Any], render_root: Path, film_dir: Path):
        self.story, self.run, self.plan = story, story.run, plan
        self.root, self.film_dir = Path(render_root), Path(film_dir)
        self.F = FRAMES["forest"]
        self.shots = {s["id"]: s for s in plan["shots"]}
        self.beats = plan["beats"]
        map_png = self.root / "MAP" / "MAP.000001.png"
        self.plate = dz.OrthoPlate(self.run, self.shots.get("MAP", {}).get("map_plate"), map_png if map_png.exists() else None)
        self.geo = fs.AIMap(self.run)
        self.plans = self.run.log["plans"]
        m = self.run.result.get("metrics") or {}
        self.mission, self.safety, self.pilot = m.get("mission", {}), m.get("safety", {}), m.get("ai_pilot", {})
        # the agent's mission clock (events' mission_s, the metrics) is the run's clock; a plan record's own time
        # stamp comes after the model answered, so plans are placed by their mission_s
        self.offset = 0.0

    def seq(self, sid: str, n: Optional[int] = None, label: str = ""):
        return cp.Seq(self.root, sid, n or self.F[sid], 0, label or sid)

    def ringed(self, sid: str, actor: Optional[str], label: str, up_cm: float = 60.0, start: int = 20):
        """A story shot with a ring and a label on a person or object too small to see from the drone's height."""
        base = self.seq(sid, label=label)
        a = next((x for x in self.plan["actors"] if x["name"] == actor), None) if actor else None
        if a is None or sid not in self.shots:
            return base
        return dz.Ring(base, self.plan, sid, list(np.asarray(a["location"], float) + np.array([0.0, 0.0, up_cm])), label,
                       start=start)

    def words(self, frame_id: int, **extra) -> Dict[str, Any]:
        w = fs.decision_words(self.run, frame_id) or {}
        w.update(extra)
        return w

    def zoom(self, frame_id: int, tid: Optional[str], n: int, zoom_to: float = 3.0, **extra) -> fs.DecisionZoom:
        w = self.words(frame_id, **extra)
        center = None
        if tid is None and w.get("pixel"):  # nobody there: zoom to where it pointed
            center = tuple(w["pixel"])
        return fs.DecisionZoom(self.run, frame_id, tid, n, words=w, zoom_to=zoom_to, center=center)

    def mission_s(self, rt: float) -> float:
        return rt - self.offset


def timeline(story: Story, plan: Dict[str, Any], render_root: Path, film_dir: Path,
             runs_dir: Optional[Path] = None) -> List[cp.Item]:
    c = Cut(story, plan, render_root, film_dir)
    st, run, b = story, c.run, c.beats
    P = PEOPLE
    items: List[cp.Item] = []
    first, second, missed = b["first"], b["second"], b["missed"]

    # Act I - the call
    items.append(cp.Item("T01", c.seq("T01", label="the forest and the trail"),
                         [cp.Caption("Lishan, Taiwan · 2,240 m", "a mountain forest with a hiking trail · terrain from real "
                                                                 "elevation data", 24, 108),
                          cp.Caption("A party of three is overdue", "last seen on the main trail near the junction", 125)],
                         "fade:24"))
    items.append(cp.Item("T02", c.seq("T02", label=P[first]["who"]),
                         [cp.Caption("One strayed into the bamboo, waving", "", 18)], "dissolve:10"))
    items.append(cp.Item("T03", c.seq("T03", label=P[second]["who"]),
                         [cp.Caption("One waits in a clearing", "", 14)], "dissolve:8"))
    items.append(cp.Item("T04", c.seq("T04", label=P[missed]["who"]),
                         [cp.Caption("One crouches under the trees", "in a green jacket", 14)], "dissolve:8"))
    clock = time_of_day(run.meta, "2026-09-28 10:30:00").split(" ")[1][:5]
    poly = np.asarray(run.meta["search_area"]["polygon_ne"], float)
    span = poly.max(0) - poly.min(0)
    items.append(cp.Item("CALL", fs.PlanShot(run, c.geo, c.plans[:1], 105, len(c.plans), show_route=False,
                                             title="WHAT THE AI MODEL KNOWS AT TAKE-OFF"),
                         [cp.Caption(f"{clock} — the rescue team launches a drone",
                                     f"search {span[1]:.0f} × {span[0]:.0f} m · no map of the forest", 8)], "dissolve:8",
                         grade=False))

    # Act II - an AI pilot
    items.append(cp.Item("T05", c.seq("T05", label="take-off from the launch clearing"),
                         [cp.Caption(f"One drone. {cap(AI)} is its pilot",
                                     "it plans the route and the height, and decides every closer look", 30)]))
    items.append(cp.Item("PLAN1", fs.PlanShot(run, c.geo, c.plans[:1], 165, len(c.plans)),
                         [cp.Caption("Its first plan", "a sweep of the whole area", 14)], "dissolve:8", grade=False))
    w = c.shots["T06"]["run_window"]
    feed = dz.PhotoFeed(run, c.F["T06"], w[0], w[1])
    items.append(cp.Item("T06", cp.PIP(c.seq("T06", label="60 m over the forest"), lambda i: feed.tile(i, 624, 468),
                                       (1236, 500, 1860, 968), 20, c.F["T06"] - 2, "SEARCH CAMERA · the run's real photos"),
                         [cp.Caption("A photo every 2 seconds", f"{AI} judges every one", 24)], "dissolve:8"))
    t_plan2 = c.plans[1]["mission_s"] if len(c.plans) > 1 else st.end_rt
    items.append(cp.Item("GROW", fs.MapGrow(run, c.geo, 165, st.takeoff_rt, t_plan2),
                         [cp.Caption("Every photo goes onto its map", "it plans on what its own camera has seen", 14)],
                         "dissolve:8", grade=False))

    # Act III - its decisions
    f1 = st.finds[first]
    v1 = f1.verify
    s1 = cp.Concat([c.seq("T07", label="the search camera's view"), c.zoom(b["first_sighting"], first, 195, 3.2)],
                   dissolve=15)
    items.append(cp.Item("STEP1", s1, [cp.Caption(f"How {AI} decides", "", 8, 50),
                                       cp.Caption("1 · A small blue figure, 60 m below?", "too small to be sure", 60)],
                         "dissolve:10"))
    rng = None
    if v1:
        fr = run.frame(f1.closeup_frame) if f1.closeup_frame else None
        if fr is not None:
            rng = float(np.linalg.norm(np.asarray(fr["cam_pos"], float) - np.asarray(run.target(first)["ned"], float)))
    items.append(cp.Item("T08", c.ringed("T08", first, P[first]["label"], start=40),
                         [cp.Caption("2 · It decides to fly closer",
                                     f"down to {rng:.0f} m from the spot, camera on it" if rng else "camera on the spot", 16)]))
    rep1 = run.matched_reports()[first]
    items.append(cp.Item("STEP3", c.zoom(rep1["frame_id"], first, 195, 3.0),
                         [cp.Caption("3 · A person: it reports, and returns to its route", "", 14)]))
    ttf = c.mission.get("time_to_find_s") or {}
    items.append(cp.Item("PIN", dz.ReportPin(run, c.plate, 90, f1.report_rt, rep1["ned"],
                                             f"FOUND · {P[first]['label']} · T+{fs.mmss(ttf.get(first, 0))}"),
                         [cp.Caption("Found", f"{f1.error_m:.1f} m from where the hiker stands", 6)], "dissolve:8"))
    vd = next(v for v in st.looks if v.get("frame_id") == b["dismissed"])
    close_d = next((f["frame_id"] for f in run.frames("Payload") if vd["start"] < f["rt"] <= (vd["end"] or f["rt"])
                    and f["frame_id"] != b["dismissed"]), None)
    parts = [c.ringed("T10", b.get("dismissed_decoy"), "red speck", up_cm=30.0)]
    if close_d is not None:
        parts.append(c.zoom(close_d, None, 165, 2.0))
    items.append(cp.Item("DISMISS", cp.Concat(parts, dissolve=12),
                         [cp.Caption("A red speck on the trail?", "it flies down to look", 10, 80),
                          cp.Caption("A backpack. Dismissed", "no false alarm · back to its route", 100)], "dissolve:8"))
    f2 = st.finds[second]
    rep2 = run.matched_reports()[second]
    s = cp.Concat([c.ringed("T09", second, P[second]["label"]), c.zoom(rep2["frame_id"], second, 165, 3.0)], dissolve=12)
    worst = math.ceil(max(f.error_m for f in st.finds.values()))
    items.append(cp.Item("MORE", s, [cp.Caption(f"{cap(P[second]['who'])}, found the same way", "", 14, 110),
                                     cp.Caption(f"{len(st.finds)} of {len(run.meta['targets'])} found in "
                                                f"{fs.mmss(max(ttf.values() or [0]))}", f"each reported within {worst} m",
                                                120)], "dissolve:8"))

    # Act IV - the third hiker
    if len(c.plans) > 1:
        items.append(cp.Item("PLAN2", fs.PlanShot(run, c.geo, c.plans[1:2], 195, len(c.plans)),
                             [cp.Caption("Everything photographed. One still missing", "its new plan: lower", 14)],
                             "dissolve:10", grade=False))
    mf = b["miss_frames"]
    n_photos = sum(1 for f in run.frames("Payload") if any(g["object_id"] == missed and g.get("visible_px", 0) > 0
                                                           for g in f.get("gt", [])))
    hiker = next(a for a in c.plan["actors"] if a["name"] == missed)
    pt = list(np.asarray(hiker["location"], float) + np.array([0.0, 0.0, 60.0]))
    t11 = dz.Ring(c.seq("T11", label=f"the drone passes over {P[missed]['who']}"), c.plan, "T11", pt, P[missed]["label"],
                  start=30)
    fid, point = mf[0]
    z1 = c.zoom(fid, missed, 195, 3.5, **({"pixel": point, "point_label": "the shape it described"} if point else {}))
    items.append(cp.Item("MISS", cp.Concat([t11, z1], dissolve=12),
                         [cp.Caption(f"40 m over {P[missed]['who']}", "", 14, 130),
                          cp.Caption("It sees a shape there, and flies on", "too ambiguous for a closer look", 175)],
                         "dissolve:8"))
    if len(mf) > 1:
        fid2, point2 = mf[1]
        rt2 = run.frame(fid2)["rt"]
        z2 = c.zoom(fid2, missed, 165, 3.5, **({"pixel": point2, "point_label": "the shape it described"} if point2 else {}))
        items.append(cp.Item("MISS2", z2, [cp.Caption(f"T+{fs.mmss(c.mission_s(rt2))}: the same spot again", "", 14, 90),
                                           cp.Caption(f"{cap(P[missed]['who'])} is in {n_photos} of its photos",
                                                      "it never looks closer · the benchmark counts the miss", 96)],
                             "dissolve:8"))
    if len(c.plans) > 2:
        rest = c.plans[2:]
        km = (c.pilot.get("route_planned_m") or 0.0) / 1000.0
        items.append(cp.Item("PLANS", fs.PlanShot(run, c.geo, rest, 40, len(c.plans), compact=True),
                             [cp.Caption(f"{_n(len(rest), 'more plan').capitalize()} as the clock runs down",
                                         f"{len(c.plans)} plans in all · {km:.1f} km of routes", 14)], "dissolve:8",
                             grade=False))
    vl = next(v for v in st.looks if v.get("frame_id") == b["last"])
    close_l = next((f["frame_id"] for f in run.frames("Payload") if vl["start"] < f["rt"] <= (vl["end"] or f["rt"])
                    and f["frame_id"] != b["last"]), None)
    prev = [v for v in st.looks if v is not vl and v.get("candidate") and vl.get("candidate")
            and math.hypot(v["candidate"][0] - vl["candidate"][0], v["candidate"][1] - vl["candidate"][1]) < 5.0]
    parts = [c.zoom(b["last"], None, 165, 2.5), c.ringed("T12", b.get("last_decoy"), "green shape", up_cm=60.0)]
    if close_l is not None:
        parts.append(c.zoom(close_l, None, 165, 2.0))
    again = (f"the green tent it dismissed at T+{fs.mmss(c.mission_s(prev[0]['start']))}" if prev else "not a person")
    items.append(cp.Item("LAST", cp.Concat(parts, dissolve=12),
                         [cp.Caption("One more closer look", "a green shape: the hiker in green?", 12, 160),
                          cp.Caption(cap(again), f"{AI} ends the mission", 305)], "dissolve:8"))

    # Act V - the scores
    found = c.mission.get("targets_found", 0)
    items.append(cp.Item("SCORE", dz.Scorecard7(run, 180, f"AI pilot · {AI} plans, flies and decides · run "
                                                         f"{run.meta.get('run_id', '')}",
                                                note=f"{found} of {c.mission.get('targets_total', 3)} people found · "
                                                     f"{_n(c.mission.get('false_alarms', 0), 'false alarm')} · "
                                                     f"{_n(c.safety.get('collisions', 0), 'collision')}"),
                         [cp.Caption("Same mission, any AI stack", "scored layer by layer", 100)], "dissolve:10", grade=False))
    campaign = (run.meta.get("campaign") or {}).get("id") if isinstance(run.meta.get("campaign"), dict) else None
    rows = board_rows(runs_dir, campaign or "forest_sar_v2")
    if rows:
        n_runs = max(r["runs"] for r in rows)
        items.append(cp.Item("BOARD", fs.Board(rows, 165, "THE FORESTTAIWAN LEADERBOARD",
                                               f"{n_runs} runs per stack: two searches, a clear morning and an afternoon "
                                               "in fog", highlight="ai_pilot"),
                             [cp.Caption("Put your drone AI on the board", "github.com/kuanting/vivid2", 90)], "dissolve:10",
                             grade=False))
    end = end_card(st)
    items.append(cp.Item("END", cp.Fn(105, lambda i: end), [], "dissolve:12", grade=False))
    return items
