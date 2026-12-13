"""The Golden Hour's fire map (docs/demo_movie.md): the AI model's map of the fire, made from the team run's
own photos by the benchmark's VLM damage mapper (``fire_map.py``), drawn like the disaster films' damage map.
Every cell, point, word and number comes from that map (``runs/_film/<name>/fire_map/<run_id>/``) and the
map's ground truth:

* ``FireMap``    the photos the AI model mapped light up as the team took them, each fire it reported pops
                 up, and at the end of the survey its outline of the burnt ground (time-lapse);
* ``FirePhoto``  one mapped photo as the AI model was shown it: the labelled grid, the cells it called burnt,
                 its fire points and its own words;
* ``FireCheck``  the map against the ground truth: the burnt perimeter, every fire found or missed, the scores.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from demo_movie import data_shots as ds
from demo_movie import typo as ty
from demo_movie.run_data import FilmRun
from vivid2.geo import pixel_ray_to_ground

W, H = ty.W, ty.H
BURNT = (40, 80, 225)          # BGR: the AI model's burnt area
FLAMING, SMOULDERING = (40, 200, 255), (200, 200, 200)
GOOD, SHORT, WRONG = (120, 255, 140), (90, 200, 255), (70, 70, 240)
GRID = (12, 9)                 # the mapper's labelled grid (vivid2.stack.reference.damage_vlm.GRID)


def _mmss(t: float) -> str:
    m, s = divmod(max(0, int(round(t))), 60)
    return f"{m}:{s:02d}"


class FireData:
    """The fire map of a run: its task, valid reports, per-photo answers and scores."""

    def __init__(self, run: FilmRun, folder: Path):
        from vivid2 import terrain as terrain_mod
        from vivid2.damage.run import DamageTask
        from vivid2.metrics.damage import check_reports
        from vivid2.recorder import RunLog

        self.run, self.folder = run, Path(folder)
        log = RunLog.load(self.folder)
        self.meta = log.meta
        self.task = DamageTask.from_meta(self.meta, terrain_mod.from_meta(self.meta))
        valid, _, _ = check_reports(log, self.task)
        self.reports = sorted((dict(r, rt=run.rt(r.get("t_report", r["t"]))) for r in valid), key=lambda r: r["rt"])
        self.fires = [r for r in self.reports if r["kind"] == "fire"]
        self.areas = [r for r in self.reports if r["kind"] == "area"]
        self.answers = {d["frame_id"]: dict(d["output"] or {}, rt=run.rt(d["t"]))
                        for d in log["decisions"] if d.get("layer") == "damage_mapper"}
        self.metrics = json.loads((self.folder / "damage_metrics.json").read_text(encoding="utf-8"))
        from vivid2.damage.geometry import raster_polygons
        self.burnt_ai = raster_polygons([r for r in self.areas if r.get("area_class") == "burnt"], self.task.cells)
        self.burnt_gt = self.task.gt_cells["burnt"]

    @staticmethod
    def load(run: FilmRun, film_dir: Path) -> Optional["FireData"]:
        folder = Path(film_dir) / "fire_map" / run.meta["run_id"]
        return FireData(run, folder) if (folder / "damage_metrics.json").exists() else None

    def false_alarms(self) -> List[Dict[str, Any]]:
        from vivid2.metrics.damage import _match_points
        _, fa = _match_points(self.fires, self.task.fires + self.task.other_fires, self.task.fire_tolerance_m, "fire_kind")
        return fa

    def inside_photos(self, share: float = 0.8) -> Tuple[int, int]:
        """Of the mapped photos whose observed ground is at least ``share`` burnt (truth): how many, and in how
        many the AI model marked no burnt cell."""
        n = blank = 0
        for fid, ans in self.answers.items():
            seen = self.task.seen(self.run.frame(fid))
            if seen.sum() and float(self.burnt_gt[seen].mean()) >= share:
                n += 1
                blank += not (ans.get("areas") or {}).get("burnt")
        return n, blank

    def best_photo(self) -> Optional[int]:
        """A mapped photo that shows the fire's edge (burnt and unburnt cells) with fires the AI model reported,
        all on the side away from the words panel."""
        best, best_s = None, -1.0
        for fid, ans in self.answers.items():
            cells = (ans.get("areas") or {}).get("burnt") or []
            fires = [f for f in ans.get("fires") or [] if f.get("point") and not f.get("repeat")]
            if not cells or not fires:
                continue
            cols = [ord(c[0].upper()) - 65 for c in cells]
            left_panel = float(np.mean(cols)) >= GRID[0] / 2  # burnt on the right: words on the left
            xs = [f["point"][0] / 1000.0 for f in fires]
            if any((x < 0.42) if left_panel else (x > 0.58) for x in xs):
                continue
            s = min(len(cells), GRID[0] * GRID[1] - len(cells)) + 15 * len(fires)
            if s > best_s:
                best, best_s = fid, s
        return best


def _cells_px(plate: ds.MapPlate, task) -> Tuple[np.ndarray, float]:
    cell_px = plate.view.f_px * task.cell_m / max(1.0, plate.gd(*task.aoi[0]) - plate.view.cam_down)
    return np.array([plate.p(c[0], c[1]) for c in task.cells], np.int32), cell_px


def _mask(cells_px: np.ndarray, cell_px: float, sel: np.ndarray) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    half = max(1, int(math.ceil(cell_px / 2)))
    for x, y in cells_px[sel]:
        cv2.rectangle(m, (x - half, y - half), (x + half, y + half), 255, -1)
    return m


def _tint(img: np.ndarray, mask: np.ndarray, color, alpha: float, edge: int = 2) -> None:
    if alpha <= 0 or not mask.any():
        return
    over = img.copy()
    over[mask > 0] = color
    cv2.addWeighted(over, 0.4 * alpha, img, 1 - 0.4 * alpha, 0, img)
    cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if edge:
        over = img.copy()
        cv2.drawContours(over, cs, -1, color, edge, cv2.LINE_AA)
        cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)


def fire_mark(img: np.ndarray, xy, kind: str, alpha: float = 1.0, r: int = 9) -> None:
    """A reported fire: a flame-coloured dot (flaming) or a grey ring (smouldering)."""
    if alpha <= 0:
        return
    x, y = int(xy[0]), int(xy[1])
    over = img.copy()
    cv2.circle(over, (x, y), r + 4, (20, 20, 20), -1, cv2.LINE_AA)
    if kind == "smouldering":
        cv2.circle(over, (x, y), r, SMOULDERING, 3, cv2.LINE_AA)
    else:
        cv2.circle(over, (x, y), r, (0, 110, 255), -1, cv2.LINE_AA)
        cv2.circle(over, (x, y), max(2, r // 2), FLAMING, -1, cv2.LINE_AA)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)


def _side_x(cells_px: np.ndarray, burnt: np.ndarray, width: int) -> int:
    """Left edge of a panel ``width`` px wide on the unburnt side of the map (the burnt side is the story)."""
    x = float(cells_px[burnt, 0].mean()) if burnt.any() else float(cells_px[:, 0].mean())
    return 60 if x > W / 2 else W - 60 - width


class FireMap(ds.MapShot):
    """The AI model's fire map growing over the run: the photos it mapped (as the team took them), the fires
    it reported, and at the end of the survey its outline of the burnt ground."""

    def __init__(self, run: FilmRun, plate: ds.MapPlate, fire: FireData, n: int, t0: float, hold: int = 60):
        self.fire, self.hold = fire, hold
        mapped = sorted(fire.answers, key=lambda k: fire.answers[k]["rt"])
        self.mapped = mapped
        self.t_end = max((fire.answers[k]["rt"] for k in mapped), default=t0) + 2.0
        super().__init__(run, plate, n, "timelapse", t0, self.t_end)
        self.fires = []      # the truth's fires are not drawn: the map is what the AI model found
        self.reports = []    # the hiker reports belong to the search, not the fire map
        self.nofly = []      # the no-fly area would hide the burnt ground
        self.cells_px, self.cell_px = _cells_px(plate, fire.task)
        self.burnt_mask = _mask(self.cells_px, self.cell_px, fire.burnt_ai)
        self.aoi = plate.poly_px(fire.task.aoi)

    def _prepare_tracks(self):
        super()._prepare_tracks()
        keep = set(self.fire.answers)
        recs = {f["frame_id"]: f for f in self.run.frames("Payload")}
        self.footprints = []
        for fid in keep:
            f = recs[fid]
            gd = self.plate.gd(f["cam_pos"][0], f["cam_pos"][1])
            corners = [pixel_ray_to_ground(u, v, f["cam_pos"], f["cam_q"], f["width"], f["height"], f["fov_deg"], gd)
                       for u, v in ((0, 0), (f["width"], 0), (f["width"], f["height"]), (0, f["height"]))]
            if all(c is not None for c in corners):
                poly = np.array([self.plate.view.px(c) for c in corners], np.int32)
                self.footprints.append((f["rt"], f.get("drone", self.run.drones[0]), poly))
        self.footprints.sort(key=lambda x: x[0])
        self.cov_color = (235, 235, 235)  # mapped ground: one colour for the team

    def t_at(self, i: int) -> float:
        return self.t0 + (self.t1 - self.t0) * min(1.0, i / max(1, self.n - self.hold - 1))

    def _coverage_until(self, t):
        while self._cov_i < len(self.footprints) and self.footprints[self._cov_i][0] <= t:
            poly = self.footprints[self._cov_i][2]
            cv2.fillPoly(self._cov, [poly], self.cov_color, cv2.LINE_AA)
            cv2.fillPoly(self._cov_mask, [poly], 255, cv2.LINE_AA)
            self._cov_i += 1

    def _draw_team(self, img, t):
        """The drones where they are (no tracks: the search was shown before) and the mission clock."""
        for d in self.tracks:
            x, y = self._pos_px(d, t)
            cv2.circle(img, (x, y), 9, self.colors[d], -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 9, (20, 20, 20), 2, cv2.LINE_AA)
        mm, ss = divmod(max(0, int(t)), 60)
        ty.panel(img, W - 330, 40, W - 40, 120, alpha=0.55)
        ty.text(img, (W - 315, 52), f"T+{mm:02d}:{ss:02d}", 48, "display")
        ty.text(img, (W - 120, 66), "mission time", 18, "regular", color=(200, 200, 200), anchor="ma")

    def frame(self, i: int) -> np.ndarray:
        img = (self.plate.base.astype(np.float32) * 0.8).astype(np.uint8)
        t = self.t_at(i)
        self._coverage_until(t)
        m = (self._cov_mask.astype(np.float32) / 255.0 * 0.16)[..., None]
        img = (img * (1 - m) + self._cov * m).astype(np.uint8)
        self._static(img, i)
        a_area = ty.ease((i - (self.n - self.hold)) / (0.5 * self.hold))
        _tint(img, self.burnt_mask, BURNT, a_area, 3)
        for fp in self.footprints:  # the newest mapped photo: a white outline for a moment
            age = t - fp[0]
            if 0 <= age <= 3.0 and i < self.n - self.hold:
                cv2.polylines(img, [fp[2]], True, (255, 255, 255), 2, cv2.LINE_AA)
        shown = [r for r in self.fire.fires if r["rt"] <= t]
        for r in shown:
            a = min(1.0, (t - r["rt"]) / max(0.5, (self.t1 - self.t0) / 60))
            fire_mark(img, self.plate.p(r["ned"][0], r["ned"][1]), r.get("fire_kind", "flaming"), a)
        self._draw_team(img, min(t, self.run.duration))
        self._legend(img, t, shown, a_area)
        return img

    def _legend(self, img, t, shown, a_area):
        x0, y0 = _side_x(self.cells_px, self.fire.burnt_gt, 600), 150
        ty.panel(img, x0, y0, x0 + 600, y0 + 330, alpha=0.62)
        ty.text(img, (x0 + 28, y0 + 22), "THE AI MODEL'S FIRE MAP", 26, "semibold", color=ty.ACCENT)
        k = sum(1 for k in self.fire.answers.values() if k["rt"] <= t)
        nf = sum(1 for r in shown if r.get("fire_kind") == "flaming")
        ns = len(shown) - nf
        ha = float(self.fire.burnt_ai.sum()) * self.fire.task.cell_m ** 2 / 1e4
        rows = [((235, 235, 235), f"photos mapped: {k}"),
                ((0, 110, 255), f"fires: {nf} flaming · {ns} smouldering"),
                (BURNT, f"burnt area: {ha:.1f} ha" if a_area > 0.5 else "burnt area: outlined at the end")]
        for j, (col, s) in enumerate(rows):
            y = y0 + 88 + 62 * j
            cv2.circle(img, (x0 + 44, y + 16), 10, col, -1, cv2.LINE_AA)
            ty.text(img, (x0 + 70, y), s, 26, "regular")


class FirePhoto:
    """One photo the AI model mapped, as it was shown it: the labelled grid, then the cells it called burnt, its
    fire points with their kind, and its own one-sentence summary."""

    def __init__(self, run: FilmRun, fire: FireData, frame_id: int, n: int):
        self.run, self.n = run, n
        self.rec = run.frame(frame_id)
        self.ans = fire.answers[frame_id]
        self.img = cv2.imread(str(run.run_dir / self.rec["rgb"]))
        ih, iw = self.img.shape[:2]
        self.cells = []
        for c in (self.ans.get("areas") or {}).get("burnt") or []:
            col, row = ord(c[0].upper()) - 65, int(c[1:]) - 1
            self.cells.append((col, row))
        self.fires = [f for f in self.ans.get("fires") or [] if f.get("point") and not f.get("repeat")]
        cols = [c for c, _ in self.cells] or [GRID[0]]
        self.left = float(np.mean(cols)) >= GRID[0] / 2
        self.iw, self.ih = iw, ih

    def frame(self, i: int) -> np.ndarray:
        n, iw, ih = self.n, self.iw, self.ih
        z = 1.0 + 0.06 * (i / max(1, n - 1))
        out = ty.cover(self.img, W, H, (iw / 2, ih / 2), z)
        s = max(W / iw, H / ih) * z
        x0, y0 = iw / 2 - W / s / 2, ih / 2 - H / s / 2
        to_px = lambda u, v: (int(round((u - x0) * s)), int(round((v - y0) * s)))
        cw, ch = iw / GRID[0], ih / GRID[1]
        a_grid = ty.ease((i - 0.08 * n) / (0.12 * n))
        if a_grid > 0:
            over = out.copy()
            for c in range(GRID[0] + 1):
                cv2.line(over, to_px(c * cw, 0), to_px(c * cw, ih), (255, 255, 255), 1, cv2.LINE_AA)
            for r in range(GRID[1] + 1):
                cv2.line(over, to_px(0, r * ch), to_px(iw, r * ch), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.addWeighted(over, 0.55 * a_grid, out, 1 - 0.55 * a_grid, 0, out)
            for c in range(GRID[0]):
                for r in range(GRID[1]):
                    x, y = to_px(c * cw + 6, r * ch + 4)
                    if 0 <= x < W - 30 and 0 <= y < H - 20:
                        ty.text(out, (x, y), f"{chr(65 + c)}{r + 1}", 18, "semibold", alpha=0.8 * a_grid, shadow=False)
        # the burnt cells, swept in column by column away from the words panel
        over = out.copy()
        order = sorted(self.cells, key=lambda cr: (-cr[0] if self.left else cr[0]))
        for k, (c, r) in enumerate(order):
            a = ty.ease((i - (0.25 + 0.2 * k / max(1, len(order))) * n) / (0.06 * n))
            if a > 0:
                p0, p1 = to_px(c * cw, r * ch), to_px((c + 1) * cw, (r + 1) * ch)
                cv2.rectangle(over, p0, p1, BURNT, -1)
        cv2.addWeighted(over, 0.38, out, 0.62, 0, out)
        for k, f in enumerate(self.fires):
            a = ty.ease((i - (0.5 + 0.06 * k) * n) / (0.06 * n))
            if a <= 0:
                continue
            u, v = to_px(f["point"][0] / 1000.0 * iw, f["point"][1] / 1000.0 * ih)
            col = FLAMING if f.get("kind") == "flaming" else SMOULDERING
            over = out.copy()
            cv2.circle(over, (u, v), 24, (20, 20, 20), 7, cv2.LINE_AA)
            cv2.circle(over, (u, v), 24, col, 3, cv2.LINE_AA)
            cv2.addWeighted(over, a, out, 1 - a, 0, out)
            ty.text(out, (u + 34, v - 16), f.get("kind", "flaming"), 26, "semibold", color=col, alpha=a)
        self._words(out, i)
        return out

    def _words(self, img, i):
        n = self.n
        a = ty.ease((i - 0.55 * n) / (0.08 * n))
        if a <= 0:
            return
        desc = self.ans.get("summary", "")
        chars = int(len(desc) * min(1.0, max(0.0, (i - 0.6 * n) / (0.28 * n))))
        body = ds._wrap(desc[:chars], 34)
        x0, y0 = (60 if self.left else W - 760), 110
        lines = max(3, ds._wrap(desc, 34).count("\n") + 1)
        ty.panel(img, x0, y0, x0 + 700, y0 + 110 + 44 * lines + 70, alpha=0.66 * a)
        ty.text(img, (x0 + 32, y0 + 26), "AI FIRE MAPPING · this photo", 24, "semibold", color=ty.ACCENT, alpha=a)
        ty.text(img, (x0 + 32, y0 + 76), body, 34, "regular", alpha=a, spacing=10)
        if chars >= len(desc):
            nb = len(self.cells)
            fl = sum(1 for f in self.fires if f.get("kind") == "flaming")
            sm = len(self.fires) - fl
            ty.text(img, (x0 + 32, y0 + 100 + 44 * lines), f"{nb} cells burnt · {fl} flaming · {sm} smouldering",
                    28, "semibold", color=GOOD, alpha=a)


class FireCheck:
    """The AI model's final fire map, then the truth over it: the burnt perimeter, every fire (found, missed),
    its false alarms, and the scores."""

    def __init__(self, run: FilmRun, plate: ds.MapPlate, fire: FireData, n: int):
        self.run, self.plate, self.fire, self.n = run, plate, fire, n
        self.cells_px, self.cell_px = _cells_px(plate, fire.task)
        self.ai_mask = _mask(self.cells_px, self.cell_px, fire.burnt_ai)
        self.gt_mask = _mask(self.cells_px, self.cell_px, fire.burnt_gt)
        self.base = (plate.base.astype(np.float32) * 0.78).astype(np.uint8)
        self.aoi = plate.poly_px(fire.task.aoi)
        m = fire.metrics.get("fires") or {}
        self.found = set((m.get("matched") or {}).keys())
        self.false = fire.false_alarms()

    def frame(self, i: int) -> np.ndarray:
        n, f = self.n, self.fire
        img = self.base.copy()
        cv2.polylines(img, [self.aoi], True, (255, 255, 255), 2, cv2.LINE_AA)
        _tint(img, self.ai_mask, BURNT, 1.0, 3)
        for r in f.fires:
            fire_mark(img, self.plate.p(r["ned"][0], r["ned"][1]), r.get("fire_kind", "flaming"), 1.0)
        a = ty.ease((i - 0.12 * n) / (0.15 * n))
        if a > 0:  # the truth: the burnt perimeter and every fire
            cs, _ = cv2.findContours(self.gt_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            over = img.copy()
            cv2.drawContours(over, cs, -1, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.addWeighted(over, a, img, 1 - a, 0, img)
            for t in f.task.fires:
                x, y = self.plate.p(t["ned"][0], t["ned"][1])
                col = GOOD if t["id"] in self.found else SHORT
                d = 15
                pts = np.array([[x, y - d], [x + d, y], [x, y + d], [x - d, y]], np.int32)
                over = img.copy()
                cv2.polylines(over, [pts], True, (20, 20, 20), 7, cv2.LINE_AA)
                cv2.polylines(over, [pts], True, col, 3, cv2.LINE_AA)
                cv2.addWeighted(over, a, img, 1 - a, 0, img)
        a2 = ty.ease((i - 0.3 * n) / (0.1 * n))
        for r in self.false:
            x, y = self.plate.p(r["ned"][0], r["ned"][1])
            over = img.copy()
            cv2.drawMarker(over, (x, y), WRONG, cv2.MARKER_TILTED_CROSS, 26, 4, cv2.LINE_AA)
            cv2.addWeighted(over, a2, img, 1 - a2, 0, img)
        self._key(img, a)
        self._scores(img, i)
        return img

    def _key(self, img, a):
        if a <= 0:
            return
        x0 = _side_x(self.cells_px, self.fire.burnt_gt, 640)
        y0 = 50
        items = [("white line: the true burnt perimeter", (255, 255, 255)), ("diamond: a fire · green found, amber missed", GOOD)]
        for k, (s, col) in enumerate(items):
            ty.text(img, (x0 + 8, y0 + 34 * k), s, 22, "regular", color=col, alpha=a)

    def _scores(self, img, i):
        n, dm = self.n, self.fire.metrics
        x0, y0 = _side_x(self.cells_px, self.fire.burnt_gt, 640), 130
        rows: List[Tuple[str, str, bool]] = []
        ar = (dm.get("areas") or {}).get("burnt")
        if ar:
            rows.append(("burnt area", f"overlap {ar['iou']:.2f} · {ar['reported_m2'] / 1e4:.1f} of {ar['gt_m2'] / 1e4:.1f} ha marked",
                         ar["iou"] >= 0.6))
        sz = (dm.get("size") or {}).get("burnt")
        if sz and sz.get("error_pct") is not None:
            rows.append(("fire size", f"{sz['reported_ha']:.1f} ha reported · {sz['true_ha']:.1f} ha true "
                                      f"({sz['error_pct']:+.0f} %)", abs(sz["error_pct"]) <= 25))
        fr = dm.get("fires")
        if fr:
            fa = fr["false_alarms"]
            rows.append(("fires", f"{fr['found']} of {fr['fires']} found · {fa} false alarm" + ("s" if fa != 1 else ""),
                         fr["found"] >= 0.8 * fr["fires"] and fa <= 2))
        a = ty.ease((i - 0.42 * n) / (0.12 * n))
        if a <= 0:
            return
        ty.panel(img, x0, y0, x0 + 640, y0 + 110 + 92 * len(rows) + 90, alpha=0.7 * a)
        ty.text(img, (x0 + 28, y0 + 22), "CHECKED AGAINST THE TRUTH", 26, "semibold", color=ty.ACCENT, alpha=a)
        for k, (name, s, ok) in enumerate(rows):
            ak = ty.ease((i - (0.48 + 0.07 * k) * n) / (0.06 * n))
            y = y0 + 80 + 92 * k
            col = GOOD if ok else SHORT
            if ak > 0:
                over = img.copy()
                if ok:
                    cv2.polylines(over, [np.array([[x0 + 30, y + 22], [x0 + 40, y + 33], [x0 + 58, y + 10]], np.int32)],
                                  False, col, 4, cv2.LINE_AA)
                else:
                    cv2.line(over, (x0 + 30, y + 22), (x0 + 56, y + 22), col, 4, cv2.LINE_AA)
                cv2.addWeighted(over, ak, img, 1 - ak, 0, img)
            ty.text(img, (x0 + 68, y), name, 30, "semibold", color=col, alpha=ak)
            ty.text(img, (x0 + 68, y + 40), s, 24, "regular", color=(215, 215, 215), alpha=ak)
        score = dm.get("score")
        if score is not None:
            ag = ty.ease((i - 0.78 * n) / (0.1 * n))
            ty.text(img, (x0 + 28, y0 + 100 + 92 * len(rows)), f"fire map score {score:.1f}", 40, "display",
                    color=ty.ACCENT, alpha=ag)
