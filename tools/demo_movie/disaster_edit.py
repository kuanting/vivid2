"""The cuts of the disaster films (about 2 minutes each at 30 fps): "The Road Is Cut" (landslide) and
"White Silence" (avalanche). Story shots are the Movie Render Queue renders of ``disaster_plan.py``
(placeholders until rendered); data shots are drawn from Claude's real run (``disaster_shots.py``,
``data_shots.py``). Every number, word and point on screen is the run's: Claude's words are its real
answers during the run, quoted from ``decisions.jsonl`` and the damage reports.

Live captures (optional, ``<film dir>/quad`` and ``/gimbal``; ``capture_quad.py`` / ``capture_gimbal.py``)
replace their placeholders when present.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from demo_movie import compose as cp
from demo_movie import data_shots as ds
from demo_movie import disaster_shots as dz
from demo_movie import typo as ty
from demo_movie.disaster_plan import FRAMES, landslide_subjects
from demo_movie.edit import AI, _mmss, cap
from demo_movie.story import Story

FPS = 30
GREEN = (120, 255, 140)


# -- the run's own words ------------------------------------------------------------------------

def decision(story: Story, frame_id: Optional[int]) -> Optional[Dict[str, Any]]:
    """Claude's assessment of a photo during the run: its words, confidence, point, verdict."""
    if frame_id is None:
        return None
    d = next((d for d in story.run.log["decisions"] if d.get("frame_id") == frame_id), None)
    if not d or not (d.get("output") or {}).get("description"):
        return None
    out = d["output"]
    return {"description": out.get("description", ""), "confidence": out.get("confidence"), "pixel": out.get("pixel"),
            "found": out.get("target_found"), "model": ""}  # the panel says "AI ASSESSMENT", no model


def best_found_frame(story: Story, tid: str, lo: float, hi: float) -> Optional[int]:
    """The photo in [lo, hi] run seconds showing ``tid`` that Claude called a find: the one the camera
    zoomed in on most (a sharp close-up), then the most confident."""
    best, best_c = None, (-1.0, -1.0)
    run = story.run
    for d in run.log["decisions"]:
        out = d.get("output") or {}
        rec = next((f for f in run.log["frames"] if f["frame_id"] == d.get("frame_id")), None)
        if rec is None or not out.get("target_found"):
            continue
        rt = run.rt(rec["t"])
        if not (lo <= rt <= hi) or not any(g["object_id"] == tid and g.get("visible_px", 0) > 0 for g in rec.get("gt", [])):
            continue
        key = (round(ds.photo_zoom(run, rec)[0], 2), out.get("confidence") or 0)
        if key > best_c:
            best, best_c = d["frame_id"], key
    return best


def look_zoom(story: Story, look: Optional[Dict[str, Any]]) -> Optional[float]:
    """The optical zoom of a closer look's most zoomed photo; None if the camera did not zoom."""
    if not look:
        return None
    zooms = [ds.photo_zoom(story.run, f)[0] for f in story.run.frames("Payload")
             if look["start"] <= f["rt"] <= (look["end"] or f["rt"])]
    return max(zooms) if zooms and max(zooms) > 1.05 else None


def missed_frame(story: Story, tid: str) -> Optional[int]:
    """The photo that showed a missed person best and that Claude assessed (its words say what it saw)."""
    best, best_px = None, 0
    for f in story.run.frames("Payload"):
        px = max([g["visible_px"] for g in f.get("gt", []) if g["object_id"] == tid] or [0])
        w = decision(story, f["frame_id"])
        if w and not w["found"] and px > best_px:
            best, best_px = f["frame_id"], px
    return best


def agent_label(story: Story) -> str:
    cfg = story.run.result.get("agent_config") or {}
    return f"AI model under test · one drone · run {story.run.meta.get('run_id', '')}"


def claude_report(story: Story, tid: str) -> Optional[Dict[str, Any]]:
    return story.run.matched_reports().get(tid)


def end_card(story: Story, title: str, live: str) -> np.ndarray:
    end = ty.card([("VIVID 2", 120, "display"), ("Virtual Validation for AI Drones", 44, "light"),
                   (title, 36, "regular"), ("open benchmark · MIT · github.com/kuanting/vivid2", 30, "regular")])
    ty.text(end, (ty.W // 2, ty.H - 92),
            f"The flight re-enacts VIVID 2 run {story.run.meta.get('run_id', '')} (an AI model flying one drone); "
            f"the {live} is a live capture.", 22, "light",
            color=(170, 170, 170), anchor="ma", shadow=False)
    ty.text(end, (ty.W // 2, ty.H - 58), "The AI model's words, points and damage reports are its real answers during that run. "
            "All on-screen data is real.", 22, "light", color=(170, 170, 170), anchor="ma", shadow=False)
    return end


class Common:
    """What both cuts share: renders, the map plate, the run's results."""

    def __init__(self, film: str, story: Story, plan: Dict[str, Any], render_root: Path, film_dir: Path,
                 before_root: Optional[Path] = None):
        self.film, self.story, self.run, self.plan = film, story, story.run, plan
        self.root, self.film_dir, self.before_root = Path(render_root), Path(film_dir), before_root
        self.F = FRAMES[film]
        self.shots = {s["id"]: s for s in plan["shots"]}
        map_png = self.root / "MAP" / "MAP.000001.png"
        self.plate = dz.OrthoPlate(self.run, self.shots.get("MAP", {}).get("map_plate"), map_png if map_png.exists() else None)
        res = self.run.result.get("metrics", {})
        self.mission, self.safety = res.get("mission", {}), res.get("safety", {})
        self.who = AI

    def seq(self, sid: str, n: Optional[int] = None, offset: int = 0, label: str = "", root: Optional[Path] = None):
        return cp.Seq(root or self.root, sid, n or self.F[sid], offset, label or sid)

    def zoom(self, frame_id: int, tid: Optional[str], n: int, words=None, zoom_to: float = 3.0):
        center = None
        if tid is None and words and words.get("pixel"):  # nobody there: zoom to where Claude pointed
            rec = self.run.frame(frame_id)
            img_w = cv2.imread(str(self.run.run_dir / rec["rgb"])).shape[1]
            s = img_w / rec["width"]
            center = (words["pixel"][0] * s, words["pixel"][1] * s)
        return ds.DetectionZoom(self.run, frame_id, tid, n, words=words, zoom_to=zoom_to, center=center)

    def feed_pip(self, sid: str, title: str):
        w = self.shots[sid].get("run_window") or [0, 6]
        feed = dz.PhotoFeed(self.run, self.F[sid], w[0], w[1])
        return cp.PIP(self.seq(sid), lambda i: feed.tile(i, 624, 468), (1236, 500, 1860, 968), 20, self.F[sid] - 2, title)

    def profile_pip(self, sid: str, speed: float):
        w = self.shots[sid]["run_window"]
        prof = dz.TerrainProfile(self.run, self.F[sid], w[0], w[1], speed=speed)
        return cp.PIP(self.seq(sid), lambda i: prof.tile(i), (1100, 110, 1860, 530), 12, self.F[sid] - 2,
                      "TERRAIN FOLLOWING · logged flight")

    def quad(self, n: int, fallback_frame: int):
        qd = self.film_dir / "quad"
        if (qd / "seg.png").exists():
            return ds.SensorQuad.from_capture(qd, n)
        return ds.SensorQuad.from_run(self.run, fallback_frame, n)

    def report_pin(self, tid: str, label: str, n: int = 90):
        f = self.story.finds[tid]
        rep = claude_report(self.story, tid)
        return dz.ReportPin(self.run, self.plate, n, f.report_rt, rep["ned"], label)

    def position(self, tid: str, frame_id: int, n: int, name: str):
        rep = claude_report(self.story, tid)
        w = decision(self.story, rep["frame_id"]) if rep else None
        if not rep or not w or not w.get("pixel"):
            return cp.Fn(n, lambda i: ty.card([("(no point to locate)", 40, "regular")]))
        f = self.story.finds.get(tid)
        k = averaged(self.story, f.verify) if f is not None and f.verify else 1
        return dz.ReportedPosition(self.run, self.plate, rep, tid, w["pixel"], n, who=self.who, name=name, averaged=k)

    def miss(self, tid: str, n: int, zoom_to: float = 3.5):
        fid = missed_frame(self.story, tid)
        if fid is None:
            return None, None, 0
        w = dict(decision(self.story, fid))
        px = max(g["visible_px"] for g in self.run.frame(fid)["gt"] if g["object_id"] == tid)
        return self.zoom(fid, tid, n, words=w, zoom_to=zoom_to), fid, px

    def clue(self, clue_id: str, n: int):
        """A clue report matched to a ground-truth clue (the nearest within the tolerance)."""
        from vivid2.metrics.damage import check_reports
        task = dz.damage_task(self.run)
        c = next(c for c in task.clues if c["id"] == clue_id)
        valid, _, _ = check_reports(self.run.log, task)
        reps = [r for r in valid if r["kind"] == "clue"]
        r = min(reps, key=lambda r: math.hypot(r["ned"][0] - c["ned"][0], r["ned"][1] - c["ned"][1]))
        return dz.ClueZoom(self.run, r, c, n, who=self.who), r, c

    def finish(self, sid: str, landing_label: str) -> List[cp.Item]:
        """The landing, if the drone flew home. A run with a link to the rescue team ends where its survey
        ends, and the cut goes straight from the damage map to the scores."""
        if self.story.landed_rt.get("Drone1") and sid in self.shots:
            return [cp.Item(sid, self.seq(sid, label=landing_label), [], "dissolve:8")]
        return []

    def black(self, n):
        return cp.Fn(n, lambda i: np.zeros((ty.H, ty.W, 3), np.uint8))


def damage_metrics(run) -> Dict[str, Any]:
    return (run.result.get("metrics") or {}).get("damage") or {}


def found_clue(run, prefer: Sequence[str]) -> Optional[str]:
    """The first of ``prefer`` the run reported (matched within the tolerance), else any it reported."""
    matched = (damage_metrics(run).get("clues") or {}).get("matched") or {}
    return next((c for c in prefer if c in matched), next(iter(matched), None))


def _n(k: int, noun: str) -> str:
    return f"{k} {noun}" + ("" if k == 1 else "s")


def _more(k: int) -> str:
    return {1: "One more is", 2: "Two more are", 3: "Three more are"}.get(k, f"{k} more are")


def _count(k: int, n: int) -> str:
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    return "both" if k == n == 2 else ("all" if k == n and n > 2 else words.get(k, str(k)))


def damage_words(run) -> Dict[str, str]:
    """The damage check in words: debris, gear, buried victims (from the run's scores)."""
    dm = damage_metrics(run)
    out: Dict[str, str] = {}
    areas = dm.get("areas") or {}
    if areas:
        rec = float(np.mean([a.get("recall", 0.0) for a in areas.values()]))
        out["debris"] = "half the debris mapped" if 0.45 <= rec <= 0.55 else f"{rec:.0%} of the debris mapped"
    cl = dm.get("clues") or {}
    if cl.get("clues"):
        names = {c["id"]: dz.clue_name(c["asset"]) for c in run.meta.get("clues") or []}
        got = [names.get(k, k) for k in names if k in (cl.get("matched") or {})]
        missed = [names[k] for k in names if k not in (cl.get("matched") or {})]
        if not missed:
            out["gear"] = "all the gear found"
        elif not got:
            out["gear"] = "no gear found"
        else:
            out["gear"] = f"the {' and the '.join(got)} found, not the {' or the '.join(missed)}"
        if cl.get("false_alarms"):  # the winter film says it in words; the score panel shows it in every film
            out["false_gear"] = _n(cl["false_alarms"], "false gear report")
    bu = (dm.get("buried") or {}).get("covered") or {}
    if bu:
        k, n = sum(bool(v) for v in bu.values()), len(bu)  # covered: within BURIED_BUFFER_M (3 m) of the map
        out["buried"] = (f"{_count(k, n)} buried {'victim' if k == 1 else 'victims'} in or next to the map"
                         if k else "the buried victims outside the map")
    return out


# the landslide's people, as the film names them
LANDSLIDE_PEOPLE = {
    "Roof1": {"sight": "a small figure on a roof?", "stands": "she stands", "label": "resident on the roof",
              "who": "the resident on the roof", "pronoun": "she", "desc": "the resident on the roof", "obj": "her"},
    "Trapped1": {"sight": "a small red figure on the debris?", "stands": "he stands", "label": "man trapped in the debris",
                 "who": "the trapped man", "pronoun": "he", "desc": "the trapped man", "obj": "him"},
    "Driver1": {"sight": "a figure by a stopped car?", "stands": "he stands", "label": "the driver", "who": "the driver",
                "pronoun": "he", "desc": "the driver", "obj": "him"},
    "Injured1": {"stands": "he lies", "who": "the injured man", "pronoun": "he", "desc": "the injured man in green",
                 "obj": "him"},
}


def look_range(v: Optional[Dict[str, Any]]) -> Optional[float]:
    """How close a closer look came: from its look point to the candidate (m)."""
    e = (v or {}).get("event") or {}
    if not e.get("look_at") or not e.get("candidate"):
        return None
    return float(np.linalg.norm(np.asarray(e["look_at"], float) - np.asarray(e["candidate"], float)))


def averaged(story: Story, look: Dict[str, Any]) -> int:
    """How many close-ups' positions a closer look's report is the mean of: the votes the stack logged at its end
    (a close-up the AI said yes to can be left out: too unsure, or a point too far from the spot zoomed on)."""
    end = next((e for e in story.run.events("verify_end") if abs(e["rt"] - (look["end"] or -1e9)) < 0.01), {})
    return end.get("votes") or len(verify_points(story, look))


def verify_points(story: Story, look: Dict[str, Any]) -> List[Tuple[int, List[float]]]:
    """The closer look's photos the AI said yes to, with its points: [(frame id, pixel)] (not the search photo
    that started the look)."""
    out = []
    first = look.get("frame_id", (look.get("event") or {}).get("frame_id"))  # Find.verify keeps it in its event only
    for f in story.run.frames("Payload"):
        if f["frame_id"] != first and look["start"] <= f["rt"] <= (look["end"] or f["rt"]):
            w = decision(story, f["frame_id"])
            if w and w.get("found") and w.get("pixel"):
                out.append((f["frame_id"], list(w["pixel"])))
    return out


def _words_miss(w: Dict[str, Any]) -> Dict[str, Any]:
    w = dict(w)
    w["verdict"] = "no person found"  # (a "no" answer's confidence means different things across answers)
    return w


# -- "The Road Is Cut" -----------------------------------------------------------------------------

def landslide(c: Common) -> List[cp.Item]:
    st, run = c.story, c.run
    items: List[cp.Item] = []

    # Act I - the slide
    after = c.seq("L01", label="the slide: crane over the road (after)")
    before = c.seq("L01", label="the valley before the slide", root=c.before_root) if c.before_root else after
    items.append(cp.Item("L01", dz.Wipe(before, after, at=110, dur=45),
                         [cp.Caption("Lishan, Taiwan · 2,190 m", "a mountain road, five houses · terrain from real elevation data", 24, 108),
                          cp.Caption("After a night of typhoon rain, the slope gives way",
                                     "debris buries the road and two buildings, 220 m down the slope", 160)], "fade:24"))
    items.append(cp.Item("L02", c.seq("L02", label="the driver at the debris"),
                         [cp.Caption("A driver, stopped by the debris", "", 18)], "dissolve:10"))
    items.append(cp.Item("L03", c.seq("L03", label="the resident on the roof"),
                         [cp.Caption("A resident escaped onto her roof", "", 14)], "dissolve:8"))
    items.append(cp.Item("L04", c.seq("L04", label="trapped in the debris"),
                         [cp.Caption("Another is trapped in the debris —", "and two people are buried out of sight", 14)],
                         "dissolve:8"))
    poly = np.asarray(run.meta["search_area"]["polygon_ne"], float)
    span = poly.max(0) - poly.min(0)
    call = dz.CallMap(run, c.plate, 90)
    items.append(cp.Item("CALL", call, [cp.Caption("12:00 — the rescue team arrives",
                                                   f"search {span[1]:.0f} × {span[0]:.0f} m · find the people · map the damage", 8)],
                         "dissolve:8"))

    # Act II - the search
    items.append(cp.Item("L05", c.seq("L05", label="take-off from the road"),
                         [cp.Caption(f"One drone. {cap(c.who)} is its eyes and judgement",
                                     f"a standard sweep flies it · every search photo goes to {c.who}", 30)]))
    items.append(cp.Item("L06", c.profile_pip("L06", 4.0),
                         [cp.Caption("Terrain following", "50 m above the ground, all the way down the slope · 4× speed", 20)],
                         "dissolve:8"))
    t_end = st.end_rt
    items.append(cp.Item("TL", ds.MapShot(run, c.plate, 120, "timelapse", t0=st.takeoff_rt, t1=t_end),
                         [cp.Caption(f"The whole mission in 5 seconds · {_mmss(t_end - st.takeoff_rt)} of flight",
                                     "every photo and every report is logged", 10)], "dissolve:8"))
    items.append(cp.Item("L07", c.feed_pip("L07", "SEARCH CAMERA · the run's real photos"),
                         [cp.Caption("Photographing the ground", "1920 × 1440 search camera, straight down", 24)]))
    first_trapped = run.best_frame("Trapped1") or run.frames("Payload")[0]
    items.append(cp.Item("QUAD", c.quad(120, first_trapped["frame_id"]),
                         [cp.Caption("Pixel-exact ground truth", "depth · segmentation · every person and belonging", 14)]))

    # Act III - how Claude finds them: whom this run found (disaster_plan.landslide_subjects)
    sub = landslide_subjects(st)
    main, second = sub["main"], sub["second"]
    ph = LANDSLIDE_PEOPLE
    f_main = st.finds[main]
    w1 = decision(st, f_main.survey_frame)
    f_close = best_found_frame(st, main, f_main.verify["start"], f_main.report_rt + 1) if f_main.verify else f_main.frame_id
    w2 = decision(st, f_close)
    s1 = cp.Concat([c.seq("L08", label="the search camera's view"),
                    c.zoom(f_main.survey_frame, main, 165, words=w1, zoom_to=3.2)], dissolve=15)
    items.append(cp.Item("STEP1", s1, [cp.Caption(f"How {c.who} finds a person", "", 8, 50),
                                       cp.Caption(f"1 · {cap(c.who)} checks every search photo",
                                                  f"from 50 m up: {ph[main]['sight']}", 56)], "dissolve:10"))
    rng = look_range(f_main.verify)
    zm = look_zoom(st, f_main.verify)
    zoomed = f" and zooms in {zm:.0f}×" if zm else ""
    items.append(cp.Item("L09", c.seq("L09", label=f"the closer look at {ph[main]['who']}"),
                         [cp.Caption("2 · A sighting? Fly closer to confirm",
                                     (f"the drone flies in to {rng:.0f} m, points its camera at it{zoomed}" if rng
                                      else f"the drone flies in, points its camera at it{zoomed}"), 16)]))
    items.append(cp.Item("STEP3", c.zoom(f_close, main, 150, words=w2, zoom_to=3.0),
                         [cp.Caption("3 · Confirmed from close up",
                                     (f"a sharp, optically zoomed photo · {c.who} marks a point and says why" if zm
                                      else f"{c.who} marks a point and says why"), 14)]))
    items.append(cp.Item("STEP4", c.position(main, f_close, 165, ph[main]["stands"]),
                         [cp.Caption("4 · Point + depth → a position", "sent to the rescue team", 110)], "dissolve:8", grade=False))
    items.append(cp.Item("PIN", c.report_pin(main, f"FOUND · {ph[main]['label']} · T+{_mmss(f_main.report_rt - st.takeoff_rt)}"),
                         [cp.Caption("5 · Reported", f"{f_main.error_m:.1f} m from where {ph[main]['stands']}", 6)], "dissolve:8"))
    if second:
        f2 = st.finds[second]
        fd = best_found_frame(st, second, f2.verify["start"] if f2.verify else 0, f2.report_rt + 1) or f2.frame_id
        parts = [c.seq("L10", label=f"{ph[second]['who']} found"), c.zoom(fd, second, 120, words=decision(st, fd), zoom_to=3.0)]
        items.append(cp.Item("MORE", cp.Concat(parts, dissolve=12),
                             [cp.Caption(f"{ph[second]['who'].capitalize()} is found the same way", "", 14, 120),
                              cp.Caption(f"{len(st.finds)} people found in "
                                         f"{_mmss(max((c.mission.get('time_to_find_s') or {}).values() or [0]))}",
                                         "each reported within the 10 m tolerance", 130)], "dissolve:8"))
    near, tgt = sub["near"], sub["near_target"]
    if near is not None and tgt is not None and "L11" in c.shots:
        rep = next(r for r in run.reports() if r["rt"] >= near["start"] - 0.5)
        tp = dz.TwoPointPosition(run, c.plate, rep, tgt, verify_points(st, near), 210, who=c.who,
                                 name=ph.get(tgt, {}).get("stands", "the person is"))
        tol = tp.tol
        s = cp.Concat([c.seq("L11", label=f"the closer look at {ph[tgt]['who']}"), tp], dissolve=12)
        items.append(cp.Item("NEAR", s, [cp.Caption(f"{ph[tgt]['who'].capitalize()}: confirmed from close up", "", 12, 76),
                                         cp.Caption(f"but reported {tp.err:.1f} m away · the benchmark allows {tol:.0f} m",
                                                    f"a false alarm, and {ph[tgt]['pronoun']} counts as not found", 100)],
                             "dissolve:8", grade=False))
    elif sub["empty"] is not None and "L11" in c.shots:
        empty = sub["empty"]
        w = decision(st, empty["frame_id"])
        s = cp.Concat([c.zoom(empty["frame_id"], None, 90, words=w, zoom_to=2.5), c.seq("L11", label="closer look: nobody")],
                      dissolve=12)
        # a person in the sighting photo: the AI model saw them but placed them wrong, so not "not a person"
        title = "A sighting placed in the wrong spot" if sub.get("empty_seen") else "Not every sighting is a person"
        items.append(cp.Item("EMPTY", s, [cp.Caption(title, "", 12, 76),
                                          cp.Caption("A closer look: nobody there", "nothing reported, no false alarm", 84)],
                             "dissolve:8"))
    # the miss: the person not found that the photos showed best (not the near miss)
    missed = [t["id"] for t in run.meta["targets"] if t["id"] not in st.finds and t["id"] != tgt]
    best = max(((tid,) + c.miss(tid, 150) for tid in missed), key=lambda x: x[3], default=None)
    if best is not None and best[1] is not None:
        tid, zm, fid, px = best
        zm.words = _words_miss(zm.words)
        items.append(cp.Item("MISS", zm, [cp.Caption("And one is missed entirely" if near is not None else "And one is missed",
                                                     "", 10, 70),
                                          cp.Caption(f"{ph.get(tid, {}).get('desc', 'A person').capitalize()}: "
                                                     f"{px} pixels of {ph.get(tid, {}).get('obj', 'them')} in this photo",
                                                     f"{c.who} saw only debris · the benchmark counts the miss", 76)], "dissolve:8"))

    # Act IV - the damage map
    items.append(cp.Item("DMAP", dz.DamageMap(run, c.plate, 240, st.takeoff_rt, st.end_rt),
                         [cp.Caption("Mapping the damage", f"{c.who} maps the debris, the blocked road, the damaged houses "
                                                           "and belongings", 14)], "dissolve:10", grade=False))
    buried = {"Buried1": "buried in house B03", "Buried2": "buried in the debris"}
    cov = (damage_metrics(run).get("buried") or {}).get("covered") or {}
    sub_b = ("the buried people: the map sends rescuers to the right ground" if cov and all(cov.values())
             else damage_words(run).get("buried", ""))
    items.append(cp.Item("DCHECK", dz.DamageCheck(run, c.plate, 210, buried),
                         [cp.Caption("Checked against the truth", sub_b, 120)], "dissolve:8", grade=False))
    cz = None
    gear = found_clue(run, ("Bag1", "Jacket1"))
    if gear:
        cz, rep, clue = c.clue(gear, 120)
    if cz is not None:
        items.append(cp.Item("CLUE", cz, [cp.Caption("Belongings on the debris", "they show rescuers where to dig", 14)], "dissolve:8"))
    items += c.finish("L12", "landing on the road")

    found = c.mission.get("targets_found", 0)
    items.append(cp.Item("SCORE", dz.Scorecard7(run, 180, agent_label(st),
                                                note=f"{found} of {c.mission.get('targets_total', 4)} people found · "
                                                     f"{_n(c.mission.get('false_alarms', 0), 'false alarm')} · "
                                                     f"{_n(c.safety.get('collisions', 0), 'collision')}"),
                         [cp.Caption("Same mission, any AI stack", "people + damage map, scored layer by layer", 100)],
                         "dissolve:10", grade=False))
    end = end_card(st, "The Road Is Cut · a VIVID 2 landslide mission", "sensor quad")
    items.append(cp.Item("END", cp.Fn(105, lambda i: end), [], "dissolve:12", grade=False))
    return items


# -- "White Silence" ---------------------------------------------------------------------------------

def avalanche(c: Common) -> List[cp.Item]:
    st, run = c.story, c.run
    items: List[cp.Item] = []

    # Act I - the avalanche
    items.append(cp.Item("A01", c.seq("A01", label="Raichosawa: the avalanche path"),
                         [cp.Caption("Tateyama, Japan · 2,300 m · April", "the Raichosawa valley · terrain from real elevation data", 30, 118),
                          cp.Caption("10:00 — a slab breaks loose above four ski tourers",
                                     "it runs 300 m down the slope onto the valley floor", 125)], "fade:24"))
    items.append(cp.Item("A02", c.seq("A02", label="the debris, skis in the snow"),
                         [cp.Caption("Silence. Skis in the debris", "", 20)], "dissolve:12"))
    items.append(cp.Item("A03", c.seq("A03", label="buried to the chest"),
                         [cp.Caption("One is buried to the chest,", "one arm free", 16)], "dissolve:8"))
    items.append(cp.Item("A04", c.seq("A04", label="injured on the debris"),
                         [cp.Caption("One lies injured on the debris —", "two more are buried out of sight", 14)], "dissolve:8"))
    poly = np.asarray(run.meta["search_area"]["polygon_ne"], float)
    span = poly.max(0) - poly.min(0)
    items.append(cp.Item("CALL", dz.CallMap(run, c.plate, 90),
                         [cp.Caption("10:20 — the hut's rescue team launches a drone",
                                     f"search {span[1]:.0f} × {span[0]:.0f} m · find the people · map the debris · report gear", 8)],
                         "dissolve:8"))

    # Act II - the search
    items.append(cp.Item("A05", c.seq("A05", label="take-off near the hut"),
                         [cp.Caption(f"One drone. {cap(c.who)} is its eyes and judgement",
                                     f"a standard sweep flies it · every search photo goes to {c.who}", 30)]))
    items.append(cp.Item("A06", c.profile_pip("A06", 4.0),
                         [cp.Caption("Terrain following", "50 m above the snow as the slope rises · 4× speed", 20)], "dissolve:8"))
    items.append(cp.Item("TL", ds.MapShot(run, c.plate, 120, "timelapse", t0=st.takeoff_rt, t1=st.end_rt),
                         [cp.Caption(f"The whole mission in 5 seconds · {_mmss(st.end_rt - st.takeoff_rt)} of flight",
                                     "every photo and every report is logged", 10)], "dissolve:8"))
    items.append(cp.Item("A07", c.feed_pip("A07", "SEARCH CAMERA · the run's real photos"),
                         [cp.Caption("White on white", "1920 × 1440 search camera, straight down", 24)]))
    gd = c.film_dir / "gimbal"
    if (gd / "photos.json").exists():
        g = ds.GimbalFeed(gd, 210, label="buried skier")
        pxs = [max([x["visible_px"] for x in p["gt"] if x["object_id"] == g.target] or [0]) for p in g.photos]
        first = next((v for v in pxs if v > 0), 0)
        items.append(cp.Item("G1", g, [cp.Caption("The search camera is on a gimbal",
                                                  f"tilt · pan · zoom 80° → 8°: the buried skier grows from {first:,} to {max(pxs):,} pixels", 20)]))
    else:
        items.append(cp.Item("G1", cp.Fn(210, lambda i: ty.card([("gimbal demo", 50, "display"),
                                                                  ("capture_gimbal.py --target Trapped1", 28, "light")])), []))

    # Act III - how Claude finds them
    f_inj = st.finds.get("Injured1")
    if f_inj:
        w1 = decision(st, f_inj.survey_frame)
        f_close = best_found_frame(st, "Injured1", f_inj.verify["start"], f_inj.report_rt + 1) if f_inj.verify else f_inj.frame_id
        w2 = decision(st, f_close)
        s1 = cp.Concat([c.seq("A08", label="the search camera's view"),
                        c.zoom(f_inj.survey_frame, "Injured1", 165, words=w1, zoom_to=3.2)], dissolve=15)
        items.append(cp.Item("STEP1", s1, [cp.Caption(f"How {c.who} finds a person", "", 8, 50),
                                           cp.Caption(f"1 · {cap(c.who)} checks every search photo",
                                                      "from 50 m up: a dark figure on the debris?", 56)], "dissolve:10"))
        items.append(cp.Item("A09", c.seq("A09", label="the closer look"),
                             [cp.Caption("2 · A sighting? Fly closer to confirm",
                                         (f"the drone flies in to {rng:.0f} m and points its camera at it"
                                          if (rng := look_range(f_inj.verify)) else "the drone flies in and points its camera at it"),
                                         16)]))
        items.append(cp.Item("STEP3", c.zoom(f_close, "Injured1", 150, words=w2, zoom_to=3.0),
                             [cp.Caption("3 · Confirmed from close up", f"{c.who} marks a point and says why", 14)]))
        items.append(cp.Item("STEP4", c.position("Injured1", f_close, 165, "he lies"),
                             [cp.Caption("4 · Point + depth → a position", "sent to the rescue team", 110)], "dissolve:8", grade=False))
        items.append(cp.Item("PIN", c.report_pin("Injured1", f"FOUND · injured skier · T+{_mmss(f_inj.report_rt - st.takeoff_rt)}"),
                             [cp.Caption("5 · Reported", f"{f_inj.error_m:.1f} m from where he lies", 6)], "dissolve:8"))
    # a closer look that found gear, not a person: the one at the skis (the plan's A10)
    sk = next((x for x in run.meta.get("clues") or [] if x["id"] == "Skis1"), None)
    skis = next((v for v in st.looks if v["found"] is None and sk is not None
                 and math.hypot(v["candidate"][0] - sk["ned"][0], v["candidate"][1] - sk["ned"][1]) < 8.0), None)
    if skis and "A10" in c.shots:
        w = decision(st, skis["frame_id"])
        s = cp.Concat([c.zoom(skis["frame_id"], None, 90, words=w, zoom_to=3.0), c.seq("A10", label="closer look: just skis")],
                      dissolve=12)
        items.append(cp.Item("SKIS", s, [cp.Caption("An orange spot: a person?", "", 12, 76),
                                         cp.Caption("Closer: just the skis", "no false alarm · the skis go on the map as gear", 84)],
                             "dissolve:8"))
    f_surv, f_slope = st.finds.get("Survivor1"), st.finds.get("Slope1")
    parts = []
    if f_surv:
        fs = best_found_frame(st, "Survivor1", f_surv.verify["start"] if f_surv.verify else 0, f_surv.report_rt + 1) or f_surv.frame_id
        parts += [c.seq("A11", label="the survivor found"), c.zoom(fs, "Survivor1", 105, words=decision(st, fs), zoom_to=3.0)]
    if f_slope:
        fl = best_found_frame(st, "Slope1", f_slope.verify["start"] if f_slope.verify else 0, f_slope.report_rt + 1) or f_slope.frame_id
        parts.append(c.zoom(fl, "Slope1", 105, words=decision(st, fl), zoom_to=3.0))
    if parts:
        worst = math.ceil(max(f.error_m for f in st.finds.values()))
        items.append(cp.Item("MORE", cp.Concat(parts, dissolve=12),
                             [cp.Caption(f"{_more(len([p for p in (f_surv, f_slope) if p]))} found the same way", "", 14, 120),
                              cp.Caption(f"{len(st.finds)} people found in "
                                         f"{_mmss(max((c.mission.get('time_to_find_s') or {}).values() or [0]))}",
                                         f"each reported within {worst} m", 130)], "dissolve:8"))
    # the miss: the buried skier
    zm, fid, px = c.miss("Trapped1", 150)
    if zm is not None:
        zm.words = _words_miss(zm.words)
        trap = next(a for a in c.plan["actors"] if a["name"] == "Trapped1")
        pt = list(np.asarray(trap["location"], float) + np.array([0.0, 0.0, 60.0]))
        a12 = dz.Ring(c.seq("A12", label="the drone passes over the buried skier"), c.plan, "A12", pt, "buried skier", start=40)
        s = cp.Concat([a12, zm], dissolve=12)
        items.append(cp.Item("MISS", s, [cp.Caption("The drone passes over the buried skier", "", 14, 140),
                                         cp.Caption(f"Only an arm and a shoulder show: {px} pixels",
                                                    f"{c.who} saw no one · a miss, and the benchmark counts it", 160)],
                             "dissolve:8"))

    # Act IV - the damage map
    items.append(cp.Item("DMAP", dz.DamageMap(run, c.plate, 240, st.takeoff_rt, st.end_rt, legend="THE AI MODEL'S DEBRIS MAP"),
                         [cp.Caption("Mapping the avalanche", f"{c.who} outlines the debris and reports gear on it", 14)],
                         "dissolve:10", grade=False))
    buried = {"Buried1": "buried 1.4 m deep", "Buried2": "buried 1.8 m deep"}
    dw = damage_words(run)
    items.append(cp.Item("DCHECK", dz.DamageCheck(run, c.plate, 210, buried),
                         [cp.Caption("Checked against the truth", " · ".join(dw[k] for k in ("debris", "gear", "buried") if k in dw),
                                     120)], "dissolve:8", grade=False))
    gear = found_clue(run, ("Pack1", "Skis1"))
    if gear:
        cz, rep, clue = c.clue(gear, 120)
        items.append(cp.Item("CLUE", cz, [cp.Caption("Gear on the debris", "it shows rescuers where to probe", 14)], "dissolve:8"))
    items += c.finish("A13", "landing at the hut")
    found = c.mission.get("targets_found", 0)
    items.append(cp.Item("SCORE", dz.Scorecard7(run, 180, agent_label(st),
                                                note=f"{found} of {c.mission.get('targets_total', 4)} people found · "
                                                     f"{_n(c.mission.get('false_alarms', 0), 'false alarm')} · "
                                                     f"{_n(c.safety.get('collisions', 0), 'collision')}"),
                         [cp.Caption("Same mission, any AI stack", "people + damage map, scored layer by layer", 100)],
                         "dissolve:10", grade=False))
    end = end_card(st, "White Silence · a VIVID 2 avalanche mission", "gimbal demo")
    items.append(cp.Item("END", cp.Fn(105, lambda i: end), [], "dissolve:12", grade=False))
    return items


def timeline(film: str, story: Story, plan: Dict[str, Any], render_root: Path, film_dir: Path,
             before_root: Optional[Path] = None) -> List[cp.Item]:
    c = Common(film, story, plan, render_root, film_dir, before_root)
    if film == "avalanche_winter":
        from demo_movie.winter_edit import timeline as winter
        return winter(c)
    return {"landslide": landslide, "avalanche": avalanche}[film](c)
