"""Data shots of "Under the Canopy": how the AI pilot (``ai_pilot``) flies a search, drawn from a real run.

* ``PlanShot``      the AI model's own map at a plan call (the images it was sent, ``agent_files/pilot_maps``),
                    the route and height it chose drawn on it, and its note;
* ``MapGrow``       its photo map building up as it flies: the run's straight-down photos laid onto the
                    ground, as the stack does (``PhotoMap``), with its track, reports and dismissed spots;
* ``DecisionZoom``  a photo it judged: what it saw, the decision it made and its reason, in its own words;
* ``Board``         the environment's leaderboard (stacks, not models).

Every route, height, word and number is the run's (``plans.jsonl``, ``decisions.jsonl``, ``events.jsonl``).
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from demo_movie import data_shots as ds
from demo_movie import typo as ty
from demo_movie.run_data import FilmRun
from vivid2.geo import quat_to_rot
from vivid2.stack.reference.photo_map import BORDER_PX, LABEL_LEFT_PX, PhotoMap

W, H = ty.W, ty.H
BG = (16, 16, 18)
ROUTE = (255, 90, 255)     # BGR: the route it chose (magenta, as on its own maps)
GREEN = (120, 255, 140)
SOFT = (200, 200, 200)
MAP_BOX = (70, 40, 1000)   # x, y and height of the map on screen


def mmss(t: float) -> str:
    m, s = divmod(max(0, int(round(t))), 60)
    return f"{m}:{s:02d}"


def wrap(s: str, width: int) -> str:
    return ds._wrap(s, width)


class AIMap:
    """The grid of the AI model's photo map in this run (the same ``PhotoMap`` the stack built), so points
    can be drawn on the images it was sent; and a fresh map to lay the run's photos on (``MapGrow``)."""

    def __init__(self, run: FilmRun):
        from vivid2 import terrain as terrain_mod
        lim = ((run.result.get("agent_config") or {}).get("limits") or {})
        self.cell = float(lim.get("map_cell_m", 0.5))
        self.max_side = int(lim.get("map_max_side_px", 1024))
        meta = run.meta
        self.terrain = terrain_mod.from_meta(meta)
        self.args = (meta["search_area"]["polygon_ne"], self.terrain)
        self.start = meta["start_ned"][:2]
        self.pm = self.fresh()
        nn, ne = self.pm.shape
        self.s = min(1.0, self.max_side / float(max(nn, ne)))
        self.ppm = self.s / self.cell

    def fresh(self) -> PhotoMap:
        return PhotoMap(*self.args, start_ne=self.start, cell_m=self.cell)

    def px(self, n: float, e: float):
        """A point (north, east) on the AI model's map images (pixels)."""
        nn = self.pm.shape[0]
        return (LABEL_LEFT_PX + (e - self.pm.e0) * self.ppm, BORDER_PX + (nn - 1) * self.s - (n - self.pm.n0) * self.ppm)


def place_map(out: np.ndarray, img: np.ndarray, alpha: float = 1.0):
    """Draw one of the AI's map images on the left, MAP_BOX high; returns (x0, y0, scale)."""
    x0, y0, h = MAP_BOX
    sc = h / img.shape[0]
    big = cv2.resize(img, (int(round(img.shape[1] * sc)), h), interpolation=cv2.INTER_CUBIC)
    region = out[y0:y0 + h, x0:x0 + big.shape[1]]
    region[:] = big if alpha >= 1 else (big * alpha + region * (1 - alpha)).astype(np.uint8)
    return x0, y0, sc


def draw_route(out, pts_px: Sequence, frac: float, labels: bool = True):
    """The route drawn up to ``frac`` of its length, waypoints numbered as they are reached."""
    pts = np.asarray(pts_px, float)
    if len(pts) < 2 or frac <= 0:
        return
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum()) or 1.0
    want, acc, path = frac * total, 0.0, [pts[0]]
    reached = 1
    for k, L in enumerate(seg):
        if acc + L <= want:
            path.append(pts[k + 1])
            acc += L
            reached = k + 2
        else:
            path.append(pts[k] + (pts[k + 1] - pts[k]) * ((want - acc) / max(L, 1e-6)))
            break
    p = np.asarray(path, np.int32)
    cv2.polylines(out, [p], False, (20, 20, 20), 7, cv2.LINE_AA)
    cv2.polylines(out, [p], False, ROUTE, 4, cv2.LINE_AA)
    for k in range(reached):
        c = tuple(int(v) for v in pts[k])
        cv2.circle(out, c, 7, ROUTE, -1, cv2.LINE_AA)
        cv2.circle(out, c, 7, (20, 20, 20), 1, cv2.LINE_AA)
        if labels and k > 0:
            ty.text(out, (c[0] + 9, c[1] - 26), str(k), 20, "semibold", color=ROUTE)


WHY = {"start": "before take-off", "route_done": "its route is done", "asked": "it asked to replan",
       "replan": "it asked to replan", "look": "after a closer look"}


class PlanShot:
    """One or more of the AI model's plan calls, ``per`` frames each: the map it was sent (the real image),
    then the route it chose drawing itself on it, with the height, the length and its note."""

    def __init__(self, run: FilmRun, geo: AIMap, plans: Sequence[Dict[str, Any]], per: int, total_plans: int,
                 show_route: bool = True, compact: bool = False, title: str = ""):
        self.run, self.geo, self.plans, self.per = run, geo, list(plans), per
        self.n = per * len(self.plans)
        self.total, self.show_route, self.compact, self.title = total_plans, show_route, compact, title
        self.timeout = float((run.meta.get("limits") or {}).get("timeout_s") or 0.0)
        self.imgs = [cv2.imread(str(run.run_dir / p["maps"][0])) for p in self.plans]
        self.hts = [cv2.imread(str(run.run_dir / p["maps"][1])) for p in self.plans]

    def frame(self, i: int) -> np.ndarray:
        k = min(i // self.per, len(self.plans) - 1)
        j, n = i - k * self.per, self.per
        p, img = self.plans[k], self.imgs[k]
        out = np.full((H, W, 3), BG, np.uint8)
        a = ty.ease(j / 8.0) if (k == 0 or not self.compact) else 1.0
        x0, y0, sc = place_map(out, img, a)
        to = lambda ne: (x0 + self.geo.px(ne[0], ne[1])[0] * sc, y0 + self.geo.px(ne[0], ne[1])[1] * sc)
        out_ = p.get("output") or {}
        route = p.get("route") or []
        r0, r1 = (0.05, 0.45) if self.compact else (0.25, 0.6)
        if self.show_route and route:
            draw_route(out, [to(q) for q in route], ty.ease((j - r0 * n) / ((r1 - r0) * n)), labels=not self.compact)
        # the panel
        px0 = 1010
        t_rt = p["mission_s"]
        head = self.title or f"THE AI MODEL'S PLAN {p['plan']} OF {self.total}"
        ty.text(out, (px0, 70), head, 30, "semibold", color=ty.ACCENT, alpha=a)
        when = f"T+{mmss(t_rt)} · {WHY.get(p.get('trigger'), p.get('trigger') or '')}"
        if self.timeout and p.get("trigger") != "start":
            when += f" · {mmss(self.timeout - t_rt)} left"
        ty.text(out, (px0, 116), when, 28, "regular", color=SOFT, alpha=a)
        st = p.get("status") or {}
        if not self.compact:
            ty.text(out, (px0, 190), "WHAT IT IS SHOWN", 22, "semibold", color=SOFT, alpha=a)
            seen = st.get("seen_pct") or 0.0
            lines = [f"its photo map: {seen:.0f}% of the area photographed" if seen else
                     "its photo map: nothing photographed yet",
                     f"{st.get('reported', 0)} people reported · {st.get('looks', 0)} closer looks so far",
                     "the search area, the launch point, its track"]
            for q, s in enumerate(lines):
                ty.text(out, (px0, 222 + 38 * q), s, 28, "regular", alpha=a)
        y = 362 if not self.compact else 190
        if self.show_route and out_.get("height_m") is not None:
            b = ty.ease((j - r0 * n) / (0.08 * n))
            ty.text(out, (px0, y), "WHAT IT CHOOSES", 22, "semibold", color=SOFT, alpha=b)
            length = float(sum(math.dist(u, v) for u, v in zip(route, route[1:])))
            ty.text(out, (px0, y + 36), f"{out_['height_m']:.0f} m above the ground", 44, "semibold", color=ROUTE, alpha=b)
            ty.text(out, (px0, y + 96), f"{len(out_.get('waypoints') or [])} waypoints · {length / 1000:.1f} km", 30,
                    "regular", alpha=b)
            note = out_.get("note") or ""
            c0, c1 = (0.25, 0.7) if self.compact else (0.45, 0.8)
            chars = int(len(note) * min(1.0, max(0.0, (j - c0 * n) / ((c1 - c0) * n))))
            if chars:
                ty.text(out, (px0, y + 160), "ITS NOTE", 22, "semibold", color=SOFT)
                ty.text(out, (px0, y + 196), wrap(f"“{note[:chars]}”", 46), 32, "regular", spacing=10)
        # the height map it was sent too, small, under the note (once it shows anything)
        if not self.compact and self.hts[k] is not None and (st.get("seen_pct") or 0) > 0:
            hh = 230
            hs = hh / self.hts[k].shape[0]
            small = cv2.resize(self.hts[k], (int(self.hts[k].shape[1] * hs), hh), interpolation=cv2.INTER_AREA)
            hx, hy = px0, H - 40 - hh
            out[hy:hy + hh, hx:hx + small.shape[1]] = (small * a + out[hy:hy + hh, hx:hx + small.shape[1]] * (1 - a)).astype(np.uint8)
            ty.text(out, (hx + small.shape[1] + 24, hy + hh - 80), "and the tree heights its depth\ncamera measured",
                    24, "regular", color=SOFT, alpha=a, spacing=8)
        return out


class MapGrow:
    """The photo map growing as the drone flies (run times t0..t1): the run's straight-down search photos laid
    onto the ground through their recorded poses, as the stack does, with the track, the reports and the
    spots it dismissed. (The stack also measured the trees with its depth camera; the run keeps no depth
    images, so here the photos lie on the ground model: the same picture, a few metres off under tall trees.)"""

    def __init__(self, run: FilmRun, geo: AIMap, n: int, t0: float, t1: float):
        self.run, self.geo, self.n, self.t0, self.t1 = run, geo, n, t0, t1
        self.photos = [f for f in run.frames("Payload") if self.straight_down(f) and f["rt"] <= t1]
        self.reports = [(r["rt"], r["ned"][:2]) for r in run.reports()]
        self.dismissed = []
        for e in run.events("verify_end"):
            if not e.get("confirmed"):
                s = next((x for x in run.events("verify_start") if x.get("look") == e.get("look")), None)
                if s and s.get("candidate"):
                    self.dismissed.append((e["rt"], s["candidate"][:2]))
        self.track = run.tracks[run.drones[0]]
        self._reset()

    @staticmethod
    def straight_down(f: Dict[str, Any]) -> bool:
        r = quat_to_rot(f["cam_q"])
        return r[2, 0] > 0.995 and abs(f.get("fov_deg", 80.0) - 80.0) < 1.0

    def _reset(self):
        self.pm, self.k, self.t = self.geo.fresh(), 0, -1e9

    def _advance(self, t: float):
        if t < self.t:
            self._reset()
        while self.k < len(self.photos) and self.photos[self.k]["rt"] <= t:
            f = self.photos[self.k]
            img = cv2.imread(str(self.run.run_dir / f["rgb"]))
            fr = SimpleNamespace(rgb=img, cam_pos=np.asarray(f["cam_pos"], float), cam_q=f["cam_q"],
                                 fov_deg=f["fov_deg"], gimbal=None, camera="Payload")
            self.pm.add(fr, t_s=f["rt"])
            self.k += 1
        self.t = t

    def frame(self, i: int) -> np.ndarray:
        t = self.t0 + (self.t1 - self.t0) * min(1.0, i / max(1, self.n - 1))
        self._advance(t)
        ts = np.arange(max(self.t0 - 1e3, self.track.t[0]), t, 1.0)
        track = [self.track.pose_at(float(x))[0][:2] for x in ts]
        p, q = self.track.pose_at(t)
        from demo_movie import ue_coords as uc
        yaw = uc.quat_ned_to_rotator(q)["yaw"]
        im = self.pm.render(self.geo.max_side, track=track, drone=p[:2], drone_yaw_deg=yaw, launch=self.geo.start,
                            reports=[ne for rt, ne in self.reports if rt <= t],
                            dismissed=[ne for rt, ne in self.dismissed if rt <= t])["photo"]
        out = np.full((H, W, 3), BG, np.uint8)
        place_map(out, im)
        px0 = 1010
        ty.text(out, (px0, 70), "THE AI MODEL'S PHOTO MAP", 30, "semibold", color=ty.ACCENT)
        ty.text(out, (px0, 116), f"T+{mmss(t)}", 28, "regular", color=SOFT)
        ty.text(out, (px0, 200), f"{self.pm.photos} photos laid onto the ground", 34, "regular")
        ty.text(out, (px0, 250), f"{100 * self.pm.seen_share():.0f}% of the search area seen", 34, "regular")
        nrep = sum(1 for rt, _ in self.reports if rt <= t)
        ndis = sum(1 for rt, _ in self.dismissed if rt <= t)
        ty.text(out, (px0, 300), f"{nrep} reported (red) · {ndis} dismissed (grey ×)", 34, "regular")
        ty.text(out, (px0, H - 110), "rebuilt for the film from the run's photos and camera poses", 24, "light", color=SOFT)
        return out


DECISION_WORDS = {"inspect": "FLY CLOSER", "continue": "FLY ON", "report": "REPORT A PERSON", "dismiss": "DISMISS IT",
                  "replan": "REPLAN", "end_mission": "END THE MISSION", "look_again": "LOOK AGAIN"}
AFTER_WORDS = {"return": "then back to its route", "skip": "then skip ahead", "replan": "then replan",
               "end_mission": "then end the mission"}


def decision_words(run: FilmRun, frame_id: int) -> Optional[Dict[str, Any]]:
    """The AI model's answer on a photo during the run: what it saw, its decision and its reason."""
    d = next((d for d in run.log["decisions"] if d.get("frame_id") == frame_id), None)
    if not d:
        return None
    o = d.get("output") or {}
    act = o.get("decision") or o.get("action") or "continue"
    return {"description": o.get("description", ""), "confidence": o.get("confidence"), "pixel": o.get("pixel"),
            "found": o.get("target_found"), "decision": act, "after": o.get("after"), "reason": o.get("reason") or "",
            "model": "", "phase": d.get("phase")}


class DecisionZoom(ds.DetectionZoom):
    """A real photo the AI model judged, zooming to the spot: what it saw, its decision and its reason."""

    def _words(self, img, i, left=False):
        n, w = self.n, self.words
        a = ty.ease((i - 0.3 * n) / (0.06 * n))
        if a <= 0:
            return
        x0, y0, pw = (50 if left else W - 690), 60, 640
        desc = w.get("description", "")
        c1 = int(len(desc) * min(1.0, max(0.0, (i - 0.32 * n) / (0.16 * n))))
        body = wrap(desc[:c1], 37)
        full_lines = wrap(desc, 37).count("\n") + 1
        reason = w.get("reason", "")
        r_lines = wrap(f"“{reason}”", 41).count("\n") + 1 if reason else 0
        h = 60 + 40 * full_lines + 70 + 90 + 36 * r_lines + 30
        ty.panel(img, x0, y0, x0 + pw, y0 + h, alpha=0.66 * a)
        ty.text(img, (x0 + 30, y0 + 22), "WHAT THE AI MODEL SEES", 22, "semibold", color=ty.ACCENT, alpha=a)
        ty.text(img, (x0 + 30, y0 + 60), body, 30, "regular", alpha=a, spacing=8)
        y = y0 + 60 + 40 * full_lines + 14
        conf = w.get("confidence")
        if conf is not None and c1 >= len(desc):
            v = w.get("verdict") or (f"a person? confidence {conf:.2f}" if w.get("found") else f"no person · confidence {conf:.2f}")
            ty.text(img, (x0 + 30, y), v, 26, "semibold", color=GREEN if w.get("found") else (60, 200, 255), alpha=a)
        b = ty.ease((i - 0.5 * n) / (0.05 * n))
        if b > 0:
            y += 50
            ty.text(img, (x0 + 30, y), "ITS DECISION", 22, "semibold", color=ty.ACCENT, alpha=b)
            dec = DECISION_WORDS.get(w.get("decision"), (w.get("decision") or "").upper())
            after = AFTER_WORDS.get(w.get("after") or "", "")
            ty.text(img, (x0 + 30, y + 30), dec + (f" · {after}" if after else ""), 32, "semibold", alpha=b)
            c2 = int(len(reason) * min(1.0, max(0.0, (i - 0.54 * n) / (0.16 * n))))
            if c2:
                ty.text(img, (x0 + 30, y + 84), wrap(f"“{reason[:c2]}”", 41), 27, "regular", color=(225, 225, 225),
                        alpha=b, spacing=8)


class Board:
    """The environment's leaderboard: every stack's mean overall score over the campaign (stacks, not models)."""

    def __init__(self, rows: Sequence[Dict[str, Any]], n: int, title: str, sub: str, highlight: str = ""):
        self.rows, self.n, self.title, self.sub, self.highlight = list(rows), n, title, sub, highlight

    def frame(self, i: int) -> np.ndarray:
        img = np.full((H, W, 3), BG, np.uint8)
        a = ty.fade(i, self.n, 12, 0)
        ty.text(img, (160, 96), self.title, 54, "display", alpha=a)
        ty.text(img, (160, 166), self.sub, 28, "regular", color=(190, 190, 190), alpha=a)
        x0, x1, step = 930, 1600, 110
        for k, r in enumerate(self.rows):
            y = 270 + k * step
            grow = ty.ease((i - 10 - 8 * k) / 24.0)
            ranked = r.get("ranked", True)
            name = r["stack"] + ("" if ranked else " (ground truth)")
            col = ty.ACCENT if r["agent"].startswith(self.highlight) and self.highlight else (150, 150, 155)
            if not ranked:
                col = (110, 200, 120)
            rank = f"{k + 1}" if ranked else "ref."
            ty.text(img, (160, y), rank, 38, "semibold", color=SOFT, alpha=min(1.0, grow * 3))
            ty.text(img, (240, y), name, 38, "semibold", alpha=min(1.0, grow * 3))
            ty.text(img, (240, y + 50), f"{r['found']} of {r['total']} people found · {r['false_alarms']} false alarms",
                    24, "regular", color=SOFT, alpha=min(1.0, grow * 3))
            cv2.rectangle(img, (x0, y + 8), (x1, y + 50), (45, 45, 50), -1)
            cv2.rectangle(img, (x0, y + 8), (x0 + int((x1 - x0) * r["overall"] / 100.0 * grow), y + 50), col, -1)
            ty.text(img, (x1 + 30, y), f"{r['overall'] * grow:5.1f}", 42, "mono", alpha=min(1.0, grow * 3))
        return img
