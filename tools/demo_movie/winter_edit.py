"""The cut of "White Silence" on the AvalancheWinter map (``--name avalanche_winter``; story shots from
``winter_plan.py``). Like the other disaster cuts (``disaster_edit.py``), every number, word and point on screen
is the run's own. Act III follows the run: the first person found step by step, the others found, then the
people the AI model missed: a sighting its closer look did not confirm, with the part of each photo it was sent
(``SentView``), or its words on the survey photo that showed them best.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from demo_movie import compose as cp
from demo_movie import data_shots as ds
from demo_movie import disaster_shots as dz
from demo_movie import typo as ty
from demo_movie.disaster_edit import (Common, _mmss, _n, _words_miss, best_found_frame, cap, damage_words, decision,
                                      end_card, found_clue, look_range, look_zoom, agent_label)
from demo_movie.run_data import gt_box
from demo_movie.winter_plan import dropped_look, subjects

# the people, as the film names them
PEOPLE = {
    "Rider1": {"sight": "legs and a board beside a tree?", "who": "the snowboarder", "label": "snowboarder, head down",
               "is": "the snowboarder is", "ring": "snowboarder", "shows": "legs and a board"},
    "Hole1": {"sight": "someone in a hole in the snow?", "who": "the person in the hole", "label": "person in a hole",
              "is": "the person is", "ring": "person in the hole", "shows": "a person over 2 m down"},
    "Trapped1": {"sight": "a red shape in the debris?", "who": "the skier buried to the waist", "label": "buried to the waist",
                 "is": "the skier is", "ring": "buried to the waist", "shows": "a red jacket in the debris"},
    "Survivor1": {"sight": "a small dark figure on the snow?", "who": "the skier who got out", "label": "survivor, waving",
                  "is": "the skier is", "ring": "survivor", "shows": "a skier waving"},
}
NUMBER = {1: "One", 2: "Two", 3: "Three", 4: "Four"}
# What the stack sent of a close-up in the film's run: the middle of the photo. Since later on 2027-01-02 it sends the
# whole photo, so a film of a newer run must not use SentView (``dropped``).
SENT_CROP = (960, 720)


class SentView:
    """A close-up as the camera took it, then the part of it the AI model was sent, and its answer.

    In the film's run the stack sent a close-up as a full-resolution crop around the spot the camera is aimed at,
    the middle of the photo (``SENT_CROP``), so its words are about the crop, not the whole photo."""

    X0, Y0, PW, PH = 620, 40, 1280, 960

    def __init__(self, run, frame_id: int, target: str, n: int, words: Dict[str, Any]):
        self.n, self.words = n, words
        rec = run.frame(frame_id)
        img = cv2.imread(str(run.run_dir / rec["rgb"]))
        h, w = img.shape[:2]
        self.s = self.PW / w
        self.img = cv2.resize(img, (self.PW, self.PH), interpolation=cv2.INTER_AREA)
        cw, ch = SENT_CROP
        self.crop = [int(round(v * self.s)) for v in ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)]
        g = next(g for g in rec["gt"] if g["object_id"] == target)
        k = self.s * w / rec["width"]
        self.box, self.px = [v * k for v in gt_box(g)], g["visible_px"]

    def frame(self, i: int) -> np.ndarray:
        n, (x0, y0, x1, y1) = self.n, self.crop
        out = np.full((ty.H, ty.W, 3), (16, 16, 18), np.uint8)
        a = ty.ease((i - 0.18 * n) / (0.12 * n))
        photo = (self.img.astype(np.float32) * (1.0 - 0.62 * a)).astype(np.uint8)
        photo[y0:y1, x0:x1] = self.img[y0:y1, x0:x1]
        out[self.Y0:self.Y0 + self.PH, self.X0:self.X0 + self.PW] = photo
        bx = [self.box[0] + self.X0 - 8, self.box[1] + self.Y0 - 8, self.box[2] + self.X0 + 8, self.box[3] + self.Y0 + 8]
        ty.label_box(out, bx, "", color=(90, 230, 110), alpha=ty.ease((i - 0.04 * n) / (0.08 * n)))
        if a > 0:
            ty.label_box(out, (x0 + self.X0, y0 + self.Y0, x1 + self.X0, y1 + self.Y0), "the view sent to the AI model", alpha=a)
        aw = ty.ease((i - 0.34 * n) / (0.08 * n))
        if aw > 0:
            desc = self.words["description"]
            body = dz._wrap(desc[:int(len(desc) * min(1.0, max(0.0, (i - 0.38 * n) / (0.34 * n))))], 29)
            ty.text(out, (48, 110), "AI ASSESSMENT", 24, "semibold", color=ty.ACCENT, alpha=aw)
            ty.text(out, (48, 160), body, 32, "regular", alpha=aw, spacing=10)
            if i >= 0.74 * n:
                ty.text(out, (48, 190 + 44 * (dz._wrap(desc, 29).count("\n") + 1)),
                        f"not sure · confidence {self.words['confidence']:.2f}", 30, "semibold", color=(60, 200, 255), alpha=aw)
        return out


def look_photos(c: Common, look: Dict[str, Any], tid: str) -> List[int]:
    """The photos of a closer look that show a person and have the AI model's words."""
    return [f["frame_id"] for f in c.run.frames("Payload") if f["frame_id"] != look["frame_id"]
            and look["start"] <= f["rt"] <= look["end"] + 0.5 and decision(c.story, f["frame_id"])
            and any(g["object_id"] == tid and g["visible_px"] > 0 for g in f.get("gt", []))]


def dropped(c: Common, sid: str, tid: str, look: Dict[str, Any]) -> cp.Item:
    """A sighting that slipped away: the survey photo, the flight in, the wide close-up, and the zoomed close-up
    as the AI model was sent it."""
    st, who = c.story, PEOPLE[tid]
    wide, close = look_photos(c, look, tid)[:2]
    parts = [c.zoom(look["frame_id"], tid, 150, words=decision(st, look["frame_id"]), zoom_to=3.2),
             c.seq(sid, label=f"the closer look at {who['who']}"),
             c.zoom(wide, tid, 180, words=decision(st, wide), zoom_to=3.0),
             SentView(c.run, close, tid, 180, decision(st, close))]
    d = 12
    at = [0]
    for p in parts[:-1]:
        at.append(at[-1] + p.n - d)
    caps = [cp.Caption("One sighting slips away", "from 50 m up: tracks that end at a tree", 8, at[1] - 4),
            cp.Caption("The drone flies in", "", at[1] + 12, at[2] - 4),
            cp.Caption("A snowboard stands in the snow", f"{c.who} marks a point just above it", at[2] + 12, at[3] - 4),
            cp.Caption("The next view is centred on that point", "only the tip of the board is in it · not confirmed, not reported",
                       at[3] + 14)]
    return cp.Item(f"MISS_{tid}", cp.Concat(parts, dissolve=d), caps, "dissolve:8")


def find_words(c: Common, tid: str):
    """(photo that started the closer look, best close-up, its words) of a find."""
    f = c.story.finds[tid]
    close = (best_found_frame(c.story, tid, f.verify["start"], f.report_rt + 1) if f.verify else None) or f.frame_id
    return f.survey_frame, close, decision(c.story, close)


def timeline(c: Common) -> List[cp.Item]:
    st, run = c.story, c.run
    sub = subjects(st)
    items: List[cp.Item] = []
    add = lambda *a, **k: items.append(cp.Item(*a, **k))

    # Act I - the snow
    add("W01", c.seq("W01", label="the avalanche path in deep powder"),
        [cp.Caption("Tateyama, Japan · 2,300 m · January", "the Raichosawa valley · terrain from real elevation data", 30, 118),
         cp.Caption("After a night of heavy snow, a slab breaks loose",
                    "it runs 300 m down the slope onto the valley floor", 125)], "fade:24")
    add("W02", c.seq("W02", label="skis on the debris"), [cp.Caption("Silence. Skis on the debris", "", 16)], "dissolve:12")
    add("W05", c.seq("W05", label="buried to the waist"),
        [cp.Caption("One is buried to the waist,", "slumped on the snow, not moving", 14)], "dissolve:8")
    add("W03", c.seq("W03", label="head down beside a tree"),
        [cp.Caption("One fell head first into the loose snow around a tree", "only the legs and the board show", 14)], "dissolve:8")
    add("W04", c.seq("W04", label="the hidden hole"),
        [cp.Caption("From the side, there is nothing to see", "", 10, 62),
         cp.Caption("From above: someone fell into a hole", "over 2 m down, waving", 84)], "dissolve:8")
    add("W06", c.seq("W06", label="the survivor"),
        [cp.Caption("One got out, and waves for help —", "two more are buried out of sight", 12)], "dissolve:8")
    poly = np.asarray(run.meta["search_area"]["polygon_ne"], float)
    span = poly.max(0) - poly.min(0)
    add("CALL", dz.CallMap(run, c.plate, 90),
        [cp.Caption("10:30 — the hut's rescue team launches a drone",
                    f"search {span[1]:.0f} × {span[0]:.0f} m · find the people · map the debris · report gear", 8)], "dissolve:8")

    # Act II - the search
    add("W07", c.seq("W07", label="take-off near the hut"),
        [cp.Caption(f"One drone. {cap(c.who)} is its eyes and judgement",
                    f"a standard sweep flies it · every search photo goes to {c.who}", 30)])
    add("W08", c.profile_pip("W08", 4.0),
        [cp.Caption("Terrain following", "it climbs with the slope · 4× speed", 20)], "dissolve:8")
    add("TL", ds.MapShot(run, c.plate, 120, "timelapse", t0=st.takeoff_rt, t1=st.end_rt),
        [cp.Caption(f"The whole mission in 4 seconds · {_mmss(st.end_rt - st.takeoff_rt)} of flight",
                    "every photo and every report is logged", 10)], "dissolve:8")
    add("W09", c.feed_pip("W09", "SEARCH CAMERA · the run's real photos"),
        [cp.Caption("White on white", "1920 × 1440 search camera, straight down", 24)])
    gd = c.film_dir / "gimbal"
    if (gd / "photos.json").exists():
        import json
        tid = json.loads((gd / "photos.json").read_text(encoding="utf-8"))["target"]
        g = ds.GimbalFeed(gd, 210, label=PEOPLE[tid]["ring"])
        pxs = [max([x["visible_px"] for x in p["gt"] if x["object_id"] == g.target] or [0]) for p in g.photos]
        first = next((v for v in pxs if v > 0), 0)
        add("G1", g, [cp.Caption("The search camera is on a gimbal",
                                 f"tilt · pan · zoom 80° → 8°: {PEOPLE[tid]['who']} grows from {first:,} to {max(pxs):,} pixels", 20)])

    # Act III - how the AI model finds them
    main = sub["main"]
    f, who = st.finds[main], PEOPLE[main]
    survey, close, w2 = find_words(c, main)
    s1 = cp.Concat([c.seq("W10", label="the search camera's view"),
                    c.zoom(survey, main, 165, words=decision(st, survey), zoom_to=3.2)], dissolve=15)
    rec = run.frame(survey)
    g = next(g for g in rec["gt"] if g["object_id"] == main)
    y = 90 if gt_box(g)[3] > 0.7 * rec["height"] else 900  # the caption away from a person low in the photo
    add("STEP1", s1, [cp.Caption(f"How {c.who} finds a person", "", 8, 50, y),
                      cp.Caption(f"1 · {cap(c.who)} checks every search photo", f"from 50 m up: {who['sight']}", 56, y=y)],
        "dissolve:10")
    zm = look_zoom(st, f.verify)
    if f.verify:
        rng = look_range(f.verify)
        add("W11", c.seq("W11", label="the closer look"),
            [cp.Caption("2 · A sighting? Fly closer to confirm",
                        (f"the drone flies in to {rng:.0f} m" if rng else "the drone flies in") + ", points its camera at it"
                        + (f" and zooms in {zm:.0f}×" if zm else ""), 16)])
    add("STEP3", c.zoom(close, main, 150, words=w2, zoom_to=3.0),
        [cp.Caption("3 · Confirmed from close up", (f"a sharp, optically zoomed photo · {c.who} marks a point and says why" if zm
                                                    else f"{c.who} marks a point and says why"), 14)])
    add("STEP4", c.position(main, close, 165, who["is"]),
        [cp.Caption("4 · Point + depth → a position", "sent to the rescue team", 110)], "dissolve:8", grade=False)
    add("PIN", c.report_pin(main, f"FOUND · {who['label']} · T+{_mmss(f.report_rt - st.takeoff_rt)}"),
        [cp.Caption("5 · Reported", f"{f.error_m:.1f} m from where {who['is']}", 6)], "dissolve:8")
    for sid, tid in zip(("W12", "W13"), sub["others"]):
        _, fl, w = find_words(c, tid)
        zoom = c.zoom(fl, tid, 110, words=w, zoom_to=3.0)
        parts = [c.seq(sid, label=f"{PEOPLE[tid]['who']} found"), zoom] if sid in c.shots else [zoom]
        add(f"FOUND_{tid}", cp.Concat(parts, dissolve=12) if len(parts) > 1 else zoom,
            [cp.Caption(f"{cap(PEOPLE[tid]['who'])} is found the same way", f"{st.finds[tid].error_m:.1f} m off", 14)], "dissolve:8")

    # whom it missed, in its own words
    k = len(sub["missed"])
    for i, (sid, tid) in enumerate(zip(("W14", "W15"), sub["missed"])):
        look = dropped_look(st, tid)
        if look and sid in c.shots and len(look_photos(c, look, tid)) > 1:
            items.append(dropped(c, sid, tid, look))
            continue
        zmiss, fid, px = c.miss(tid, 165)
        if zmiss is None or sid not in c.shots:
            continue
        zmiss.words = _words_miss(zmiss.words)
        actor = next(a for a in c.plan["actors"] if a["name"] == tid)
        pt = list(np.asarray(actor["location"], float) + np.array([0.0, 0.0, 60.0]))
        over = dz.Ring(c.seq(sid, label=f"the drone passes over {PEOPLE[tid]['who']}"), c.plan, sid, pt, PEOPLE[tid]["ring"], start=30)
        n0 = over.n
        lead = f"{NUMBER.get(k, str(k))} {'is' if k == 1 else 'are'} missed" if i == 0 else "And one is not noticed at all"
        add(f"MISS_{tid}", cp.Concat([over, zmiss], dissolve=12),
            [cp.Caption(lead, f"the drone passes right over {PEOPLE[tid]['who']}", 12, n0 - 10),
             cp.Caption(f"{cap(PEOPLE[tid]['shows'])}: {px} pixels in this photo",
                        f"{c.who} reports no one · the benchmark counts the miss", n0 + 8)], "dissolve:8")

    # Act IV - the debris map, checked, and the scores
    add("DMAP", dz.DamageMap(run, c.plate, 240, st.takeoff_rt, st.end_rt, legend="THE AI MODEL'S DEBRIS MAP"),
        [cp.Caption("Mapping the avalanche", f"{c.who} outlines the debris and reports gear on it", 14)], "dissolve:10", grade=False)
    buried = {"Buried1": "buried 1.4 m deep", "Buried2": "buried 1.8 m deep"}
    dw = damage_words(run)
    add("DCHECK", dz.DamageCheck(run, c.plate, 210, buried),
        [cp.Caption("Checked against the truth", " · ".join(dw[x] for x in ("debris", "gear", "buried") if x in dw), 120)],
        "dissolve:8", grade=False)
    gear = found_clue(run, ("Pack1", "Skis1"))
    if gear:
        add("CLUE", c.clue(gear, 120)[0], [cp.Caption("Gear on the debris", "it shows rescuers where to probe", 14)], "dissolve:8")
    found, total = c.mission.get("targets_found", 0), c.mission.get("targets_total", 4)
    add("SCORE", dz.Scorecard7(run, 180, agent_label(st),
                               note=f"{found} of {total} people found · {_n(c.mission.get('false_alarms', 0), 'false alarm')} · "
                                    f"{_n(c.safety.get('collisions', 0), 'collision')}"),
        [cp.Caption("Same mission, any AI stack", "people + damage map, scored layer by layer", 100)], "dissolve:10", grade=False)
    end = end_card(st, "White Silence · a VIVID 2 avalanche mission", "gimbal demo")
    add("END", cp.Fn(105, lambda i: end), [], "dissolve:12", grade=False)
    return items
