"""Data shots of the disaster films (one drone, terrain following, the damage task). Like ``data_shots.py``,
every line, number, box and word is drawn from a real run's logs and its ground truth:

* ``PhotoFeed``       the drone's newest search photo at a run time (picture-in-picture);
* ``TerrainProfile``  the ground under the drone and the drone's height over a stretch of flight;
* ``CallMap``         the search area and the pre-event map the stack is given (road, houses);
* ``DamageMap``       Claude's damage reports appearing on the map as they were made (time-lapse);
* ``DamageCheck``     the same map against the ground truth, product by product, buried people;
* ``ReportedPosition`` the AI's point in a photo and where the run's report put the person;
* ``ClueZoom``        a reported belonging: the photo it was cited from, the true spot, the AI's note;
* ``Wipe``            before/after of two renders of the same camera move;
* ``Scorecard7``      the layer scores including ``damage``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from demo_movie import data_shots as ds
from demo_movie import typo as ty
from demo_movie.run_data import FilmRun, gt_box
from vivid2.geo import world_to_pixel

W, H = ty.W, ty.H
GRADE_BGR = {"none": (90, 210, 110), "partial": (0, 165, 255), "collapsed": (50, 50, 235)}
GRADE_WORD = {"none": "intact", "partial": "damaged", "collapsed": "collapsed"}
AREA_BGR = {"debris": (255, 150, 40), "scar": (40, 170, 255)}
GREEN, RED = (110, 230, 120), (60, 60, 240)
CLAUDE = ty.ACCENT


def _mmss(t: float) -> str:
    m, s = divmod(max(0, int(round(t))), 60)
    return f"{m}:{s:02d}"


# -- the search camera, one drone -----------------------------------------------------------------

class PhotoFeed:
    """The drone's newest real search photo at run times t0..t1, with height above ground."""

    def __init__(self, run: FilmRun, n: int, t0: float, t1: float):
        self.run, self.n, self.t0, self.t1 = run, n, t0, t1
        self.frames = run.frames("Payload")
        self.cache = ds.FrameCache(run)
        from vivid2 import terrain as terrain_mod
        self.ground = terrain_mod.from_meta(run.meta)

    def tile(self, i: int, w: int = 640, h: int = 480) -> np.ndarray:
        t = self.t0 + (self.t1 - self.t0) * (i / max(1, self.n - 1))
        f = ds.latest_frame(self.frames, t) or self.frames[0]
        out = ty.cover(self.cache.get(f), w, h)
        agl = float(self.ground.down_at(f["cam_pos"][0], f["cam_pos"][1]) - f["cam_pos"][2])
        fs = max(16, h // 18)
        ty.text(out, (12, 8), f"photo {f['frame_id']}  ·  {agl:.0f} m above ground", fs, "semibold")
        return out

    def frame(self, i: int) -> np.ndarray:
        return self.tile(i, W, H)


# -- terrain following ----------------------------------------------------------------------------

class TerrainProfile:
    """Side view of a stretch of flight: the ground under the drone (filled) and the drone's height,
    drawn as the flight goes on, with the height above ground. ``speed``: the render's time-lapse."""

    def __init__(self, run: FilmRun, n: int, t0: float, t1: float, speed: float = 1.0, drone: str = "Drone1",
                 w: int = 760, h: int = 420):
        from vivid2 import terrain as terrain_mod
        self.n, self.t0, self.t1, self.speed, self.w, self.h = n, t0, t1, speed, w, h
        ground = terrain_mod.from_meta(run.meta)
        ts = np.linspace(t0, t1, 240)
        pos = np.array([run.tracks[drone].pose_at(float(t))[0] for t in ts])
        self.ts = ts
        step = np.r_[0.0, np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)]
        self.dist = np.cumsum(step)
        self.alt = -pos[:, 2]
        # the ground along the track, sampled finely between the drone's positions
        self.gnd = np.array([-float(ground.down_at(p[0], p[1])) for p in pos])
        lo = min(self.gnd.min(), self.alt.min()) - 15
        hi = max(self.gnd.max(), self.alt.max()) + 15
        self.lo, self.hi = lo, hi
        self.agl = self.alt - self.gnd

    def _xy(self, d, z):
        m = 56
        x = m + (self.w - 2 * m) * d / max(1e-6, self.dist[-1])
        y = self.h - 48 - (self.h - 100) * (z - self.lo) / max(1e-6, self.hi - self.lo)
        return x, y

    def tile(self, i: int, w: Optional[int] = None, h: Optional[int] = None) -> np.ndarray:
        img = np.full((self.h, self.w, 3), (22, 20, 18), np.uint8)
        k = int(round((len(self.ts) - 1) * min(1.0, i / max(1, self.n - 1))))
        gpts = np.array([self._xy(d, z) for d, z in zip(self.dist, self.gnd)], np.float32)
        poly = np.vstack([gpts, [[gpts[-1][0], self.h], [gpts[0][0], self.h]]]).astype(np.int32)
        cv2.fillPoly(img, [poly], (70, 92, 84), cv2.LINE_AA)
        cv2.polylines(img, [gpts.astype(np.int32)], False, (150, 190, 170), 2, cv2.LINE_AA)
        apts = np.array([self._xy(d, z) for d, z in zip(self.dist[:k + 1], self.alt[:k + 1])], np.int32)
        if len(apts) >= 2:
            cv2.polylines(img, [apts], False, CLAUDE, 3, cv2.LINE_AA)
        x, y = self._xy(self.dist[k], self.alt[k])
        gx, gy = self._xy(self.dist[k], self.gnd[k])
        for yy in range(int(y) + 8, int(gy) - 4, 12):  # the height above ground, dashed
            cv2.line(img, (int(x), yy), (int(x), min(int(gy) - 4, yy + 6)), (235, 235, 235), 2, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 9, CLAUDE, -1, cv2.LINE_AA)
        ty.text(img, (int(x) + 14, int((y + gy) / 2) - 16), f"{self.agl[k]:.0f} m", 30, "mono")
        ty.text(img, (20, 14), "HEIGHT ABOVE THE SLOPE", 22, "semibold", color=CLAUDE)
        drop = self.gnd[0] - self.gnd[k]
        ty.text(img, (20, 44), f"ground {'down' if drop >= 0 else 'up'} {abs(drop):.0f} m  ·  {self.dist[k]:.0f} m flown",
                22, "regular", color=(210, 210, 210))
        if self.speed != 1.0:
            ty.text(img, (self.w - 20, 14), f"{self.speed:g}× speed", 22, "regular", color=(180, 180, 180), anchor="ra")
        if w and h and (w, h) != (self.w, self.h):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return img


# -- maps -----------------------------------------------------------------------------------------

MAP_EDGE_M = 496.0  # the maps' landscapes end at about +-500 m: outside is shown dark
OUTSIDE = (26, 24, 22)


class OrthoPlate(ds.MapPlate):
    """A north-up orthographic map: the nadir Movie Render Queue plate (a pinhole view from a few hundred
    metres, so lower ground looks smaller) reprojected through the run's terrain model, fitted to the
    search area with ``margin_m``. Overlays then draw with true north-east scale everywhere."""

    def __init__(self, run: FilmRun, plate: Optional[Dict[str, Any]], png: Optional[Any], margin_m: float = 30.0):
        from vivid2 import terrain as terrain_mod
        self.run = run
        self.ground = terrain_mod.from_meta(run.meta)
        if plate and plate.get("ortho"):  # the map the plate was rendered for
            o = plate["ortho"]
        else:
            from demo_movie.disaster_plan import ortho_rect
            o = ortho_rect(run.meta, margin_m)
        c, mpp = np.array([o["n0"], o["e0"]]), o["mpp"]
        self.view = ds.MapView.ortho(float(c[0]), float(c[1]), mpp)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        n = c[0] - (ys - H / 2) * mpp
        e = c[1] + (xs - W / 2) * mpp
        outside = (np.abs(n) > MAP_EDGE_M) | (np.abs(e) > MAP_EDGE_M)
        img = None
        if plate and png is not None and Path(str(png)).exists():
            src = cv2.imread(str(png))
            sh, sw = src.shape[:2]
            g = np.asarray(self.ground.down_at(np.clip(n, -MAP_EDGE_M, MAP_EDGE_M), np.clip(e, -MAP_EDGE_M, MAP_EDGE_M)),
                           np.float32)
            depth = g - plate["cam_down"]
            f = plate["f_px"] * sw / 1920.0
            mx = (sw / 2 + f * (e - plate["e0"]) / depth).astype(np.float32)
            my = (sh / 2 - f * (n - plate["n0"]) / depth).astype(np.float32)
            img = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=OUTSIDE)
        if img is None:
            img = ds.hillshade(run, self.view, self.ground)
        img[outside] = OUTSIDE
        self.base = img


def damage_task(run: FilmRun):
    from vivid2 import terrain as terrain_mod
    from vivid2.damage.run import DamageTask
    return DamageTask.from_meta(run.meta, terrain_mod.from_meta(run.meta))


class CallMap(ds.MapShot):
    """The call: the search area draws itself, then what the drone is told about the place before the
    disaster (the road and the houses, from the pre-event map) and its home base."""

    def __init__(self, run: FilmRun, plate: ds.MapPlate, n: int, labels: Sequence[Tuple[Sequence[float], str]] = ()):
        super().__init__(run, plate, n, "call")
        task = damage_task(run)
        view = task.mission_view()
        self.roads = [plate.poly_px(r["polyline_ne"]) for r in view.get("roads", [])]
        self.houses = [(b["id"], plate.poly_px(b["footprint_ne"])) for b in view.get("buildings", [])]
        self.home = plate.p(*run.meta["start_ned"][:2])
        self.labels = [(plate.p(*ne[:2]), s) for ne, s in labels]

    def frame(self, i: int) -> np.ndarray:
        img = super().frame(i)
        a = ty.ease((i - 0.4 * self.n) / (0.25 * self.n))
        if a > 0:
            over = img.copy()
            for r in self.roads:
                cv2.polylines(over, [r], False, (230, 230, 230), 5, cv2.LINE_AA)
            for _, b in self.houses:
                cv2.fillPoly(over, [b], (230, 230, 230), cv2.LINE_AA)
            cv2.addWeighted(over, 0.8 * a, img, 1 - 0.8 * a, 0, img)
            x, y = self.home
            cv2.circle(img, (x, y), 9, CLAUDE, -1, cv2.LINE_AA)
            ty.text(img, (x + 16, y - 14), "home", 24, "semibold", alpha=a)
            for (x, y), s in self.labels:
                ty.text(img, (x + 12, y + 6), s, 24, "semibold", alpha=a)
        return img


class DamageMap:
    """The AI model's damage map on the map plate, as it was reported over the run (time-lapse t0..t1):
    road segments (open / blocked), house grades, belongings, and the debris areas (reported at the end)."""

    def __init__(self, run: FilmRun, plate: ds.MapPlate, n: int, t0: float, t1: float, hold: int = 45,
                 legend: str = "THE AI MODEL'S DAMAGE MAP"):
        from vivid2.metrics.damage import check_reports
        self.run, self.plate, self.n, self.t0, self.t1, self.hold, self.legend = run, plate, n, t0, t1, hold, legend
        self.task = damage_task(run)
        valid, _, _ = check_reports(run.log, self.task)
        self.reports = sorted((dict(r, rt=run.rt(r.get("t_report", r["t"]))) for r in valid), key=lambda r: r["rt"])
        self.roads = {r["id"]: r for r in self.task.roads}
        self.houses = {b["id"]: b for b in self.task.buildings}
        self.cell_px = plate.view.f_px * self.task.cell_m / max(1.0, plate.gd(*self.task.aoi[0]) - plate.view.cam_down)
        self.cells_px = np.array([plate.p(c[0], c[1]) for c in self.task.cells], np.int32)
        self._area_cache: Dict[int, np.ndarray] = {}
        self.base = (plate.base.astype(np.float32) * 0.78).astype(np.uint8)
        self.aoi = plate.poly_px(self.task.aoi)

    def t_at(self, i: int) -> float:
        return self.t0 + (self.t1 - self.t0) * min(1.0, i / max(1, self.n - self.hold - 1))

    def state(self, t: float):
        roads, grades, clues, areas = {}, {}, [], []
        for r in self.reports:
            if r["rt"] > t:
                break
            if r["kind"] == "road":
                roads[r["segment"]] = r["blocked"]
            elif r["kind"] == "building":
                grades[r["building"]] = r["grade"]
            elif r["kind"] == "clue":
                clues.append(r)
            elif r["kind"] == "area":
                areas.append(r)
        return roads, grades, clues, areas

    def cells_mask(self, cells: np.ndarray, color) -> np.ndarray:
        """A plate-sized mask of the given cells (boolean per task cell)."""
        m = np.zeros((H, W), np.uint8)
        half = max(1, int(math.ceil(self.cell_px / 2)))
        for (x, y) in self.cells_px[cells]:
            cv2.rectangle(m, (x - half, y - half), (x + half, y + half), 255, -1)
        return m

    def area_cells(self, areas: List[Dict[str, Any]], name: str) -> np.ndarray:
        from vivid2.damage.geometry import raster_polygons
        key = ("cells", len(areas), name)
        if key not in self._area_cache:
            self._area_cache[key] = raster_polygons([r for r in areas if r.get("area_class") == name], self.task.cells)
        return self._area_cache[key]

    def area_mask(self, areas: List[Dict[str, Any]], name: str) -> np.ndarray:
        key = ("mask", len(areas), name)
        if key not in self._area_cache:
            self._area_cache[key] = self.cells_mask(self.area_cells(areas, name), None)
        return self._area_cache[key]

    def draw_reports(self, img: np.ndarray, t: float, alpha: float = 1.0, labels: bool = True) -> Dict[str, Any]:
        roads, grades, clues, areas = self.state(t)
        for name in self.task.area_classes:
            m = self.area_mask(areas, name)
            if m.any():
                over = img.copy()
                over[m > 0] = AREA_BGR.get(name, (255, 255, 255))
                cv2.addWeighted(over, 0.38 * alpha, img, 1 - 0.38 * alpha, 0, img)
                cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, AREA_BGR.get(name, (255, 255, 255)), 2, cv2.LINE_AA)
        blocked_pts = []
        for seg, blocked in roads.items():
            pts = self.plate.poly_px(self.roads[seg]["polyline_ne"])
            cv2.polylines(img, [pts], False, (20, 20, 20), 11, cv2.LINE_AA)
            cv2.polylines(img, [pts], False, RED if blocked else GREEN, 7, cv2.LINE_AA)
            if blocked:
                blocked_pts.append(pts)
        if blocked_pts and labels:  # one label beside the blocked stretch, on its outer (west) side
            allp = np.vstack(blocked_pts)
            k = int(np.argmin(allp[:, 0]))
            s_ = "ROAD BLOCKED"
            tw = ty.text_size(s_, 24, "semibold")[0]
            ty.panel(img, int(allp[k, 0]) - tw - 44, int(allp[k, 1]) - 22, int(allp[k, 0]) - 12, int(allp[k, 1]) + 18,
                     alpha=0.7 * alpha, radius=6)
            ty.text(img, (int(allp[k, 0]) - tw - 28, int(allp[k, 1]) - 18), s_, 24, "semibold", color=RED, alpha=alpha)
        for bid, grade in grades.items():
            fp = self.plate.poly_px(self.houses[bid]["footprint_ne"])
            cv2.polylines(img, [fp], True, GRADE_BGR[grade], 4, cv2.LINE_AA)
            if labels and grade != "none":
                x, y = fp[:, 0].max(), fp[:, 1].mean()
                ty.text(img, (int(x) + 10, int(y) - 13), f"{bid} {GRADE_WORD[grade]}", 22, "semibold",
                        color=GRADE_BGR[grade], alpha=alpha)
        for c in clues:
            x, y = self.plate.p(c["ned"][0], c["ned"][1])
            cv2.circle(img, (x, y), 11, (20, 20, 20), 5, cv2.LINE_AA)
            cv2.circle(img, (x, y), 11, (255, 230, 120), 3, cv2.LINE_AA)
        return {"roads": roads, "grades": grades, "clues": clues, "areas": areas}

    def side_x(self, width: int) -> int:
        """Left edge of a panel ``width`` px wide on the side of the frame away from the search area."""
        cx = float(self.aoi[:, 0].mean())
        return 60 if cx > W / 2 else W - 60 - width

    def _legend(self, img, st, t, a=1.0):
        x0, y0 = self.side_x(640), 150
        ty.panel(img, x0, y0, x0 + 640, y0 + 380, alpha=0.62 * a)
        ty.text(img, (x0 + 28, y0 + 22), self.legend, 26, "semibold", color=CLAUDE, alpha=a)
        rows = []
        if "roads" in self.task.products:
            nb = sum(1 for v in st["roads"].values() if v)
            rows.append(((40, 40, 230), f"road: {len(st['roads'])} segments seen, {nb} blocked"))
        if "buildings" in self.task.products:
            g = list(st["grades"].values())
            rows.append(((0, 165, 255), f"houses: {g.count('collapsed')} collapsed, {g.count('partial')} damaged, "
                                        f"{g.count('none')} intact"))
        if "clues" in self.task.products:
            rows.append(((255, 230, 120), f"belongings: {len(st['clues'])} reported"))
        if "areas" in self.task.products:
            done = bool(st["areas"])
            ha = 0.0
            if done:
                for name in self.task.area_classes:
                    ha += float(self.area_cells(st["areas"], name).sum()) * self.task.cell_m ** 2 / 1e4
            names = " + ".join(self.task.area_classes)
            rows.append(((255, 150, 40), f"{names}: {ha:.1f} ha" if done else f"{names}: mapped at the end"))
        for k, (col, s) in enumerate(rows):
            y = y0 + 90 + 62 * k
            cv2.circle(img, (x0 + 44, y + 16), 10, col, -1, cv2.LINE_AA)
            ty.text(img, (x0 + 70, y), s, 25, "regular", alpha=a)
        ty.text(img, (x0 + 28, y0 + 320), f"T+{_mmss(t)}", 34, "mono", alpha=a)

    def frame(self, i: int) -> np.ndarray:
        img = self.base.copy()
        cv2.polylines(img, [self.aoi], True, (255, 255, 255), 2, cv2.LINE_AA)
        t = self.t_at(i)
        st = self.draw_reports(img, t)
        self._legend(img, st, t)
        return img


class DamageCheck(DamageMap):
    """The AI model's final damage map, then the ground truth over it, product by product, with the run's scores."""

    def __init__(self, run: FilmRun, plate: ds.MapPlate, n: int, buried_words: Optional[Dict[str, str]] = None):
        super().__init__(run, plate, n, run.duration, run.duration, hold=0)
        self.dm = (run.result.get("metrics") or {}).get("damage") or {}
        self.buried_words = buried_words or {}
        gt = np.zeros(len(self.task.cells), bool)
        for name in self.task.area_classes:
            gt |= self.task.gt_cells[name]
        self.gt_mask = self.cells_mask(gt, None)

    def frame(self, i: int) -> np.ndarray:
        n = self.n
        img = self.base.copy()
        cv2.polylines(img, [self.aoi], True, (255, 255, 255), 2, cv2.LINE_AA)
        self.draw_reports(img, self.t1 + 1, labels=False)
        a = ty.ease((i - 0.12 * n) / (0.15 * n))
        if a > 0:  # the truth: the debris outline, blocked segments, grades, belongings, buried people
            cs, _ = cv2.findContours(self.gt_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            over = img.copy()
            cv2.drawContours(over, cs, -1, (255, 255, 255), 3, cv2.LINE_AA)
            for r in self.task.roads:
                if r["blocked"]:
                    pts = self.plate.poly_px(r["polyline_ne"])
                    cv2.polylines(over, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
            for b in self.task.buildings:
                fp = self.plate.poly_px(b["footprint_ne"])
                c = fp.mean(0)
                cv2.polylines(over, [(c + 1.45 * (fp - c)).astype(np.int32)], True, (255, 255, 255), 2, cv2.LINE_AA)
            for c in self.task.clues:
                x, y = self.plate.p(c["ned"][0], c["ned"][1])
                cv2.drawMarker(over, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 22, 3, cv2.LINE_AA)
            cv2.addWeighted(over, a, img, 1 - a, 0, img)
        a2 = ty.ease((i - 0.35 * n) / (0.15 * n))
        if a2 > 0:
            pts = [(b, self.plate.p(b["ned"][0], b["ned"][1])) for b in self.task.buried]
            pts.sort(key=lambda bp: bp[1][1])
            for k, (b, (x, y)) in enumerate(pts):
                cv2.drawMarker(img, (x, y), (20, 20, 20), cv2.MARKER_TILTED_CROSS, 30, 8, cv2.LINE_AA)
                cv2.drawMarker(img, (x, y), (255, 80, 255), cv2.MARKER_TILTED_CROSS, 30, 4, cv2.LINE_AA)
                word = self.buried_words.get(b["id"], "buried")
                tw, th = ty.text_size(word, 24, "semibold")
                lx, ly = x + 24, (y - th - 22) if k == 0 else (y + 14)
                ty.panel(img, lx - 8, ly - 4, lx + tw + 10, ly + th + 12, alpha=0.7 * a2, radius=6)
                ty.text(img, (lx, ly), word, 24, "semibold", color=(255, 150, 255), alpha=a2)
        self._scores(img, i)
        return img

    def _scores(self, img, i):
        n, dm = self.n, self.dm
        x0, y0 = self.side_x(640), 130
        rows: List[Tuple[str, str, bool]] = []
        areas = dm.get("areas") or {}
        for name, v in areas.items():
            rows.append((f"{name} area", f"overlap {v['iou']:.2f} · precision {v['precision']:.2f} · recall {v['recall']:.2f}",
                         v["iou"] >= 0.6))
        rd = dm.get("roads")
        if rd:
            rows.append(("blocked road", f"{rd['tp']} of {len(rd['blocked'])} segments"
                                         + (f" · {rd['claims'] - rd['tp']} wrong" if rd["claims"] > rd["tp"] else " · none wrong"),
                         rd["recall"] >= 1.0 and rd["precision"] >= 1.0))
        bd = dm.get("buildings")
        if bd:
            conf = np.asarray(bd.get("confusion_gt_by_reported") or [[0]])
            right = int(np.trace(conf))
            rows.append(("house damage", f"{right} of {bd['buildings']} grades right", right == bd["buildings"]))
        cl = dm.get("clues")
        if cl:
            rows.append(("belongings", f"{cl['found']} of {cl['clues']} found · {cl['false_alarms']} false alarm"
                                       + ("s" if cl["false_alarms"] != 1 else ""), cl["found"] == cl["clues"] and cl["false_alarms"] <= 1))
        bu = dm.get("buried")
        if bu:
            k = sum(1 for v in bu["covered"].values() if v)
            rows.append(("buried people", f"{k} of {bu['buried']} in or next to the mapped debris", k == bu["buried"]))
        a = ty.ease((i - 0.45 * n) / (0.12 * n))
        if a <= 0:
            return
        ty.panel(img, x0, y0, x0 + 640, y0 + 110 + 92 * len(rows) + 90, alpha=0.66 * a)
        ty.text(img, (x0 + 28, y0 + 22), "CHECKED AGAINST THE TRUTH", 26, "semibold", color=CLAUDE, alpha=a)
        for k, (name, s, ok) in enumerate(rows):
            ak = ty.ease((i - (0.5 + 0.06 * k) * n) / (0.06 * n))
            y = y0 + 80 + 92 * k
            col = (120, 255, 140) if ok else (90, 200, 255)
            if ak > 0:
                over = img.copy()
                if ok:  # a check mark (the fonts have no glyph for it)
                    cv2.polylines(over, [np.array([[x0 + 30, y + 22], [x0 + 40, y + 33], [x0 + 58, y + 10]], np.int32)],
                                  False, col, 4, cv2.LINE_AA)
                else:
                    cv2.line(over, (x0 + 30, y + 22), (x0 + 56, y + 22), col, 4, cv2.LINE_AA)
                cv2.addWeighted(over, ak, img, 1 - ak, 0, img)
            ty.text(img, (x0 + 68, y), name, 30, "semibold", color=col, alpha=ak)
            ty.text(img, (x0 + 68, y + 40), s, 24, "regular", color=(215, 215, 215), alpha=ak)
        score = dm.get("score")
        if score is not None:
            ag = ty.ease((i - 0.8 * n) / (0.1 * n))
            ty.text(img, (x0 + 28, y0 + 100 + 92 * len(rows)), f"damage score {score:.1f}", 40, "display", color=CLAUDE, alpha=ag)


# -- from a point in a photo to a reported position ---------------------------------------------------

def map_labels(out: np.ndarray, truth: Tuple[int, int], rep: Tuple[int, int], a_truth: float, a_rep: float,
               rep_color) -> None:
    """'true position' and 'reported' beside their marks, each on the side away from the other mark."""
    green = (120, 255, 140)
    dx, dy = rep[0] - truth[0], rep[1] - truth[1]
    tw = ty.text_size("true position", 24, "semibold")[0]
    rw = ty.text_size("reported", 24, "semibold")[0]
    ty.text(out, (truth[0] + (-tw - 22 if dx > 0 else 22), truth[1] + (-40 if dy > 0 else 14)), "true position", 24,
            "semibold", color=green, alpha=a_truth)
    if a_rep > 0:
        ty.text(out, (rep[0] + (22 if dx > 0 else -rw - 22), rep[1] + (14 if dy > 0 else -40)), "reported", 24, "semibold",
                color=rep_color, alpha=a_rep)


class ReportedPosition:
    """The AI's point in the photo it reported from, and the position the run reported (the stack turned
    the point into a position with the depth at that pixel and the camera's pose), next to the truth."""

    def __init__(self, run: FilmRun, plate: ds.MapPlate, report: Dict[str, Any], target: str, point: Sequence[float],
                 n: int, who: str = "the AI model", name: str = "the person", averaged: int = 1):
        self.run, self.plate, self.n, self.who, self.name = run, plate, n, who, name
        self.averaged = averaged  # the report is the mean of this many close-ups' positions
        self.rec = run.frame(report["frame_id"])
        self.img = cv2.imread(str(run.run_dir / self.rec["rgb"]))
        self.u, self.v = float(point[0]), float(point[1])
        self.rep = report["ned"]
        self.truth = run.target(target)["ned"]
        self.err = math.hypot(self.rep[0] - self.truth[0], self.rep[1] - self.truth[1])
        self.tol = float((run.meta.get("success") or {}).get("localization_tolerance_m", 10.0))
        self.cam = self.rec["cam_pos"]
        # a photo the camera zoomed optically already shows the person large: crop less tightly
        self.crop_zoom = 2.4 if ds.photo_zoom(run, self.rec)[0] <= 1.05 else 1.2

    def _map_crop(self, zw, zh):
        """The map plate around the person, zoomed so that ~60 m fill the crop."""
        x, y = self.plate.p(self.truth[0], self.truth[1])
        mpp = self.plate.view.m_per_px(self.plate.gd(self.truth[0], self.truth[1]))
        ph, pw = self.plate.base.shape[:2]
        zoom = (zw * mpp) / 60.0 / max(zw / pw, zh / ph)  # ty.cover's zoom is relative to filling the crop
        crop = ty.cover(self.plate.base, zw, zh, center=(x, y), zoom=zoom)
        if crop.mean() > 150:  # snow: darker, for the marks and words on it
            crop = (crop.astype(np.float32) * (100.0 / crop.mean())).astype(np.uint8)
        return crop, ty.cover_map(W, H, zw, zh, (x, y), zoom)

    def frame(self, i: int) -> np.ndarray:
        n = self.n
        out = np.full((H, W, 3), (16, 16, 18), np.uint8)
        zw, zh = 900, 506
        a1 = ty.ease(i / (0.12 * n))
        a2 = ty.ease((i - 0.3 * n) / (0.12 * n))
        crop = ty.cover(self.img, zw, zh, center=(self.u, self.v), zoom=self.crop_zoom)
        out[90:90 + zh, 60:60 + zw] = (crop.astype(np.float32) * a1).astype(np.uint8)
        ih, iw = self.img.shape[:2]
        pu, pv = ty.cover_map(iw, ih, zw, zh, (self.u, self.v), self.crop_zoom)(self.u, self.v)
        if a1 > 0:
            c = (int(60 + pu), int(90 + pv))
            cv2.circle(out, c, 24, CLAUDE, 3, cv2.LINE_AA)
            cv2.drawMarker(out, c, CLAUDE, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
            ty.text(out, (60, 40), f"PHOTO {self.rec['frame_id']} · {self.who}'s point", 28, "semibold", alpha=a1)
        mc, mp = self._map_crop(zw, zh)
        out[90:90 + zh, 960:960 + zw] = (mc.astype(np.float32) * a2).astype(np.uint8)
        if a2 > 0:
            ty.text(out, (960, 40), "MAP · reported vs true position", 28, "semibold", alpha=a2)
            tx, tyy = mp(*self.plate.p(self.truth[0], self.truth[1]))
            rx, ry = mp(*self.plate.p(self.rep[0], self.rep[1]))
            to = lambda x, y: (int(960 + x), int(90 + y))
            mpp_crop = 60.0 / zw
            cv2.circle(out, to(tx, tyy), int(self.tol / mpp_crop), (120, 255, 140), 1, cv2.LINE_AA)
            cv2.circle(out, to(tx, tyy), 12, (120, 255, 140), 3, cv2.LINE_AA)
            a3 = ty.ease((i - 0.5 * n) / (0.1 * n))
            if a3 > 0:
                cv2.line(out, to(tx, tyy), to(rx, ry), (240, 240, 240), 2, cv2.LINE_AA)
                cv2.drawMarker(out, to(rx, ry), CLAUDE, cv2.MARKER_CROSS, 30, 4, cv2.LINE_AA)
            map_labels(out, to(tx, tyy), to(rx, ry), a2, a3, CLAUDE)
        mean = f"   (mean of {self.averaged} close-ups)" if self.averaged > 1 else ""
        lines = [f"pixel ({self.u:.0f}, {self.v:.0f}) in a photo from {(-self.cam[2]) - (-self.plate.gd(self.cam[0], self.cam[1])):.0f} m up",
                 "+ depth at that pixel + camera pose (position, attitude, gimbal)",
                 f"= N {self.rep[0]:.1f} m   E {self.rep[1]:.1f} m{mean}",
                 f"{self.err:.1f} m from where {self.name}  ·  counts as found within {self.tol:.0f} m"]
        for k, s in enumerate(lines):
            a = ty.ease((i - (0.4 + 0.1 * k) * n) / (0.06 * n))
            ty.text(out, (120, 640 + k * 56), s, 34 if k < 3 else 32, "mono" if k < 3 else "semibold",
                    color=(120, 255, 140) if k == 3 else ty.WHITE, alpha=a)
        return out


OUTSIDE_TOL = (80, 110, 255)  # BGR: a report outside the tolerance


TWO_POINT_CROP_ZOOM = 4.0  # the close-up crops' enlargement of an unzoomed photo


class TwoPointPosition(ReportedPosition):
    """A report made from two close-ups: both of the AI's points next to the person's box, and the position
    the run reported (the two geolocated points averaged) against the truth and the tolerance ring."""

    def __init__(self, run: FilmRun, plate: ds.MapPlate, report: Dict[str, Any], target: str,
                 points: Sequence[Tuple[int, Sequence[float]]], n: int, who: str = "the AI model", name: str = "the person"):
        super().__init__(run, plate, report, target, points[-1][1], n, who=who, name=name)
        self.looks = []
        for fid, px in points:
            rec = run.frame(fid)
            img = cv2.imread(str(run.run_dir / rec["rgb"]))
            sc = img.shape[1] / rec["width"]
            g = next((g for g in rec.get("gt", []) if g["object_id"] == target and g.get("bbox")), None)
            bb = [v * sc for v in gt_box(g)] if g else None
            u, v = px[0] * sc, px[1] * sc
            off = 0.0
            if bb:
                dx = max(bb[0] - u, 0.0, u - bb[2])
                dy = max(bb[1] - v, 0.0, v - bb[3])
                off = math.hypot(dx, dy) / sc
            optical = ds.photo_zoom(run, rec)[0]
            self.looks.append({"fid": fid, "img": img, "pt": (u, v), "bb": bb, "off": off,
                               "zoom": max(1.0, TWO_POINT_CROP_ZOOM / optical)})

    def frame(self, i: int) -> np.ndarray:
        n = self.n
        out = np.full((H, W, 3), (16, 16, 18), np.uint8)
        cw, ch = 430, 506
        for k, lk in enumerate(self.looks[:2]):
            zoom = lk["zoom"]
            a = ty.ease((i - 0.1 * k * n) / (0.1 * n))
            if a <= 0:
                continue
            x0, y0 = 60 + k * (cw + 40), 90
            bb = lk["bb"]
            c = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2) if bb else lk["pt"]
            ih, iw = lk["img"].shape[:2]
            crop = ty.cover(lk["img"], cw, ch, center=c, zoom=zoom)
            out[y0:y0 + ch, x0:x0 + cw] = (crop.astype(np.float32) * a).astype(np.uint8)
            m = ty.cover_map(iw, ih, cw, ch, c, zoom)
            if bb:
                p0, p1 = m(bb[0], bb[1]), m(bb[2], bb[3])
                cv2.rectangle(out, (int(x0 + p0[0]) - 4, int(y0 + p0[1]) - 4), (int(x0 + p1[0]) + 4, int(y0 + p1[1]) + 4),
                              (120, 255, 140), 2, cv2.LINE_AA)
            pu, pv = m(*lk["pt"])
            if 0 <= pu < cw and 0 <= pv < ch:
                cv2.circle(out, (int(x0 + pu), int(y0 + pv)), 18, CLAUDE, 3, cv2.LINE_AA)
                cv2.drawMarker(out, (int(x0 + pu), int(y0 + pv)), CLAUDE, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
            ty.text(out, (x0, 40), f"CLOSE-UP {k + 1} · photo {lk['fid']}", 26, "semibold", alpha=a)
            words = "on " + ("her" if "she" in self.name else "him") if lk["off"] < 1 else f"{lk['off']:.0f} px off"
            ty.text(out, (x0, y0 + ch + 14), f"{self.who[:1].upper() + self.who[1:]}'s point: {words}", 26, "semibold",
                    color=(120, 255, 140) if lk["off"] < 1 else OUTSIDE_TOL, alpha=a)
        zw, zh = 900, 506
        a2 = ty.ease((i - 0.3 * n) / (0.12 * n))
        mc, mp = self._map_crop(zw, zh)
        out[90:90 + zh, 960:960 + zw] = (mc.astype(np.float32) * a2).astype(np.uint8)
        outside = self.err > self.tol
        if a2 > 0:
            ty.text(out, (960, 40), "MAP · reported vs true position", 28, "semibold", alpha=a2)
            tx, tyy = mp(*self.plate.p(self.truth[0], self.truth[1]))
            rx, ry = mp(*self.plate.p(self.rep[0], self.rep[1]))
            to = lambda x, y: (int(960 + x), int(90 + y))
            mpp_crop = 60.0 / zw
            cv2.circle(out, to(tx, tyy), int(self.tol / mpp_crop), (120, 255, 140), 2, cv2.LINE_AA)
            cv2.circle(out, to(tx, tyy), 12, (120, 255, 140), 3, cv2.LINE_AA)
            a3 = ty.ease((i - 0.5 * n) / (0.1 * n))
            if a3 > 0:
                cv2.line(out, to(tx, tyy), to(rx, ry), (240, 240, 240), 2, cv2.LINE_AA)
                cv2.drawMarker(out, to(rx, ry), OUTSIDE_TOL if outside else CLAUDE, cv2.MARKER_CROSS, 30, 4, cv2.LINE_AA)
            map_labels(out, to(tx, tyy), to(rx, ry), a2, a3, OUTSIDE_TOL if outside else CLAUDE)
            ty.text(out, (to(tx, tyy)[0] - 60, to(tx, tyy)[1] - int(self.tol / mpp_crop) - 36), f"{self.tol:.0f} m", 22,
                    "semibold", color=(120, 255, 140), alpha=a2)
        lines = [(f"the report averages the {len(self.looks)} points' positions: N {self.rep[0]:.1f} m   E {self.rep[1]:.1f} m",
                  ty.WHITE, "mono", 30),
                 (f"{self.err:.1f} m from where {self.name}  ·  counts as found within {self.tol:.0f} m",
                  OUTSIDE_TOL if outside else (120, 255, 140), "semibold", 32)]
        if outside:
            lines.append(("scored as a false alarm, and the person as not found", OUTSIDE_TOL, "semibold", 32))
        for k, (txt, col, font, size) in enumerate(lines):
            a = ty.ease((i - (0.45 + 0.1 * k) * n) / (0.06 * n))
            ty.text(out, (120, 680 + k * 60), txt, size, font, color=col, alpha=a)
        return out


class ClueZoom:
    """A reported belonging: the photo the report cites, zooming to it; the true spot (ground truth,
    projected into the photo) and the AI's note."""

    def __init__(self, run: FilmRun, report: Dict[str, Any], clue: Dict[str, Any], n: int, zoom_to: float = 4.0,
                 who: str = "the AI model"):
        self.run, self.n, self.zoom_to, self.who = run, n, zoom_to, who
        self.rec = run.frame(report["frame_id"])
        self.img = cv2.imread(str(run.run_dir / self.rec["rgb"]))
        r = self.rec
        uv = world_to_pixel(clue["ned"], r["cam_pos"], r["cam_q"], r["width"], r["height"], r["fov_deg"])
        sx, sy = self.img.shape[1] / r["width"], self.img.shape[0] / r["height"]
        self.center = (uv[0] * sx, uv[1] * sy) if uv is not None else (self.img.shape[1] / 2, self.img.shape[0] / 2)
        self.report, self.clue = report, clue
        self.err = math.hypot(report["ned"][0] - clue["ned"][0], report["ned"][1] - clue["ned"][1])
        self.optical, self.fov = ds.photo_zoom(run, self.rec)
        if self.optical > 1.05:
            self.zoom_to = min(zoom_to, ds.OPTICAL_ENLARGE_MAX)

    def frame(self, i: int) -> np.ndarray:
        n = self.n
        zt = ty.ease((i - 0.1 * n) / (0.45 * n))
        z = 1.0 + (self.zoom_to - 1.0) * zt
        ih, iw = self.img.shape[:2]
        cx, cy = ds.zoom_center(iw, ih, self.center, zt, z)  # the belonging stays on screen
        out = ty.cover(self.img, W, H, (cx, cy), z)
        mp = ty.cover_map(iw, ih, W, H, (cx, cy), z)
        u, v = mp(*self.center)
        a = ty.ease((i - 0.5 * n) / (0.1 * n))
        if a > 0:
            r = 34
            ty.label_box(out, (u - r, v - r, u + r, v + r), f"ground truth · {clue_name(self.clue['asset'])}",
                         color=(90, 230, 110), alpha=a)
        a2 = ty.ease((i - 0.6 * n) / (0.1 * n))
        if a2 > 0:
            x0, y0 = (60 if u > W / 2 else W - 760), 120
            ty.panel(out, x0, y0, x0 + 700, y0 + 270, alpha=0.62 * a2)
            ty.text(out, (x0 + 32, y0 + 26), f"BELONGING REPORTED · {self.who}", 24, "semibold", color=CLAUDE, alpha=a2)
            note = self.report.get("note", "")
            chars = int(len(note) * min(1.0, max(0.0, (i - 0.62 * n) / (0.2 * n))))
            ty.text(out, (x0 + 32, y0 + 76), _wrap(f"“{note[:chars]}”", 34), 32, "regular", alpha=a2, spacing=10)
            ty.text(out, (x0 + 32, y0 + 206), f"{self.err:.1f} m from the true spot", 30, "semibold", color=(120, 255, 140), alpha=a2)
        ds.zoom_tag(out, ty.ease((i - 0.05 * n) / (0.08 * n)) if self.optical > 1.05 else ty.ease((z - 1.1) / 0.4),
                    self.optical, self.fov, self.zoom_to)
        return out


def _wrap(s: str, width: int) -> str:
    return ds._wrap(s, width)


CLUE_WORDS = {"SkiPair": "skis", "Board": "snowboard"}  # the Snow Sports pack's gear (avalanche_v0.3)


def clue_name(asset: str) -> str:
    """'VIVID2_Decoy_SleepingBag_Blue' -> 'sleeping bag'; 'VIVID2_Clue_Skis_Orange' and
    'VIVID2_Clue_SkiPair_Orange' -> 'skis'."""
    import re
    parts = asset.split("_")
    word = parts[2] if len(parts) > 2 else asset
    if word in CLUE_WORDS:
        return CLUE_WORDS[word]
    return " ".join(w.lower() for w in re.findall(r"[A-Z][a-z]*", word)) or word.lower()


class ReportPin(ds.MapShot):
    """The map at the moment of a find: the pin, a pulse, and the report's label (kept inside the frame)."""

    def __init__(self, run: FilmRun, plate: ds.MapPlate, n: int, t: float, ned: Sequence[float], label: str):
        super().__init__(run, plate, n, "pins", t1=t)
        self.at, self.label = plate.p(ned[0], ned[1]), label

    def frame(self, i: int) -> np.ndarray:
        img = super().frame(i)
        x, y = self.at
        ph = (i % 36) / 36.0
        for k in range(3):
            r = int(30 + 220 * ((ph + k / 3) % 1.0))
            over = img.copy()
            cv2.circle(over, (x, y), r, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.addWeighted(over, 0.6 * (1 - r / 250), img, 1 - 0.6 * (1 - r / 250), 0, img)
        a = ty.ease((i - 15) / 15.0)
        tw = ty.text_size(self.label, 30, "semibold")[0]
        lx = x + 34 if x + 34 + tw + 30 < W - 40 else x - 34 - tw - 30
        ty.panel(img, lx, y - 74, lx + tw + 30, y - 22, color=CLAUDE, alpha=0.9 * a, radius=8)
        ty.text(img, (lx + 15, y - 70), self.label, 30, "semibold", color=ty.INK, alpha=a, shadow=False)
        return img


# -- edit helpers ---------------------------------------------------------------------------------

class Wipe:
    """Two renders of the same camera move: ``before`` until frame ``at``, wiping left to right to ``after``
    over ``dur`` frames, with BEFORE / AFTER tags."""

    def __init__(self, before: Any, after: Any, at: int, dur: int = 36, labels=("BEFORE", "AFTER")):
        self.before, self.after, self.at, self.dur, self.labels = before, after, at, dur, labels
        self.n = min(before.n, after.n)

    def frame(self, i: int) -> np.ndarray:
        x = int(W * ty.ease((i - self.at) / max(1, self.dur)))
        if x <= 0:
            img = self.before.frame(i).copy()
        elif x >= W:
            img = self.after.frame(i).copy()
        else:
            img = self.before.frame(i).copy()
            img[:, :x] = self.after.frame(i)[:, :x]
            cv2.line(img, (x, 0), (x, H), (255, 255, 255), 3, cv2.LINE_AA)
        for k, (lab, show) in enumerate(((self.labels[0], x < W), (self.labels[1], x > 0))):
            if not show:
                continue
            tw, _ = ty.text_size(lab, 30, "semibold")
            xx = (W - 60 - tw) if k == 0 else 60
            if k == 0 and x > W - 80 - tw:
                continue
            if k == 1 and x < 80 + tw:
                continue
            ty.panel(img, xx - 16, 50, xx + tw + 16, 102, color=CLAUDE if k else ty.INK, alpha=0.8, radius=8)
            ty.text(img, (xx, 56), lab, 30, "semibold", color=ty.INK if k else ty.WHITE, shadow=False)
        return img


LAYERS7 = ["perception", "reasoning", "planning", "control", "safety", "mission", "damage"]
LAYER_NAMES = {"perception": "Perception", "reasoning": "Reasoning", "planning": "Planning", "control": "Control",
               "safety": "Safety", "mission": "Mission", "damage": "Damage map"}


class Scorecard7:
    """The run's layer scores (the layers it was scored on), then the overall score."""

    def __init__(self, run: FilmRun, n: int, agent_label: str = "", note: str = ""):
        self.n, self.agent_label, self.note = n, agent_label, note
        sc = run.result.get("scores", {})
        self.rows = [(LAYER_NAMES[k], float(sc[k])) for k in LAYERS7 if sc.get(k) is not None]
        self.overall = float(sc.get("overall") or 0.0)

    def frame(self, i: int) -> np.ndarray:
        img = np.full((H, W, 3), (16, 16, 18), np.uint8)
        n = self.n
        ty.text(img, (160, 96), "SCORED, LAYER BY LAYER", 54, "display", alpha=ty.fade(i, n, 12, 0))
        if self.agent_label:
            ty.text(img, (160, 166), self.agent_label, 28, "regular", color=(190, 190, 190), alpha=ty.fade(i, n, 12, 0))
        x0, x1 = 520, 1640
        step = 78
        for k, (name, v) in enumerate(self.rows):
            y = 222 + k * step
            grow = ty.ease((i - 8 - 6 * k) / 24.0)
            col = CLAUDE if name != "Damage map" else (255, 150, 40)
            ty.text(img, (160, y), name, 40, "semibold", alpha=min(1.0, grow * 3))
            cv2.rectangle(img, (x0, y + 6), (x1, y + 46), (45, 45, 50), -1)
            cv2.rectangle(img, (x0, y + 6), (x0 + int((x1 - x0) * v / 100.0 * grow), y + 46), col, -1)
            ty.text(img, (x1 + 30, y), f"{v * grow:5.1f}", 40, "mono", alpha=min(1.0, grow * 3))
        g = ty.ease((i - 60) / 30.0)
        yo = 222 + len(self.rows) * step + 16
        ty.text(img, (160, yo + 15), "Overall", 52, "display", alpha=g)
        ty.text(img, (x0, yo), f"{self.overall * g:.1f}", 96, "display", color=CLAUDE, alpha=g)
        if self.note:
            ty.text(img, (x0 + 260, yo + 36), self.note, 28, "regular", color=(190, 190, 190), alpha=g)
        return img


def _key_at(tk: Dict[str, Any], k: float):
    fr = tk["frames"]
    if k <= fr[0]:
        return np.asarray(tk["loc"][0], float), tk["rot"][0]
    if k >= fr[-1]:
        return np.asarray(tk["loc"][-1], float), tk["rot"][-1]
    j = max(x for x in range(len(fr)) if fr[x] <= k)
    a = (k - fr[j]) / (fr[j + 1] - fr[j])
    loc = np.asarray(tk["loc"][j], float) * (1 - a) + np.asarray(tk["loc"][j + 1], float) * a
    return loc, [x * (1 - a) + y * a for x, y in zip(tk["rot"][j], tk["rot"][j + 1])]


def project_in_shot(plan: Dict[str, Any], sid: str, point_ue: Sequence[float], k: float) -> Optional[Tuple[float, float]]:
    """Where an Unreal point shows in a planned shot's camera at film frame ``k`` (1920 x 1080), or None
    behind it. Camera keys are interpolated linearly (Sequencer's curves differ by a few pixels)."""
    shot = next(s for s in plan["shots"] if s["id"] == sid)
    cam = next(a for a in plan["actors"] if a["name"] == shot["camera"]["actor"])
    eye, (_, pitch, yaw) = _key_at(shot["camera"]["transform"], k)
    yr, pr = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), math.sin(pr)])
    right = np.array([-math.sin(yr), math.cos(yr), 0.0])
    up = np.cross(fwd, right)
    d = np.asarray(point_ue, float) - eye
    z = float(d @ fwd)
    if z <= 0:
        return None
    f = cam["focal_mm"] / cam.get("sensor_mm", [36.0])[0] * W
    return W / 2 + f * float(d @ right) / z, H / 2 - f * float(d @ up) / z


class LockOn:
    """A rendered shot with corner brackets closing in on a person (the drone's camera aiming at them), from
    frame ``start``: they start at three times the person's size and settle on them, with a label."""

    def __init__(self, base: Any, plan: Dict[str, Any], sid: str, head_ue: Sequence[float], feet_ue: Sequence[float],
                 label: str, start: int = 30, settle: int = 40):
        self.base, self.plan, self.sid, self.label = base, plan, sid, label
        self.head, self.feet, self.start, self.settle = head_ue, feet_ue, start, settle
        self.n = base.n

    def box(self, i: int) -> Optional[Tuple[float, float, float, float]]:
        """The brackets' (x0, y0, x1, y1) at film frame ``i``, or None before they show (or behind the camera)."""
        a = (i - self.start) / float(self.settle)
        h, f = project_in_shot(self.plan, self.sid, self.head, i), project_in_shot(self.plan, self.sid, self.feet, i)
        if a < 0 or h is None or f is None:
            return None
        cx, cy = (h[0] + f[0]) / 2, (h[1] + f[1]) / 2
        half_h = max(18.0, abs(f[1] - h[1]) * 0.75)
        half_w = max(18.0, half_h * 0.7)
        k = 3.0 - 2.0 * ty.ease(min(1.0, a))
        return cx - half_w * k, cy - half_h * k, cx + half_w * k, cy + half_h * k

    def frame(self, i: int) -> np.ndarray:
        img = self.base.frame(i).copy()
        b = self.box(i)
        if b is None:
            return img
        alpha = ty.ease((i - self.start) / 10.0)
        ty.label_box(img, b, self.label, color=ty.ACCENT, thick=3, alpha=alpha)
        return img


class Ring:
    """A rendered shot with a ring and a label on a point (e.g. a person too small to find), from frame ``start``."""

    def __init__(self, base: Any, plan: Dict[str, Any], sid: str, point_ue: Sequence[float], label: str, start: int = 20):
        self.base, self.plan, self.sid, self.point, self.label, self.start = base, plan, sid, point_ue, label, start
        self.n = base.n

    def frame(self, i: int) -> np.ndarray:
        img = self.base.frame(i).copy()
        a = ty.ease((i - self.start) / 15.0)
        uv = project_in_shot(self.plan, self.sid, self.point, i)
        if a > 0 and uv is not None:
            u, v = int(round(uv[0])), int(round(uv[1]))
            over = img.copy()
            cv2.circle(over, (u, v), 34, (40, 36, 34), 7, cv2.LINE_AA)  # a dark edge, to show on snow too
            cv2.circle(over, (u, v), 34, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.addWeighted(over, a, img, 1 - a, 0, img)
            tw = ty.text_size(self.label, 26, "semibold")[0]
            lx = u + 46 if u + 46 + tw < W - 40 else u - 46 - tw
            ty.panel(img, lx - 10, v - 22, lx + tw + 10, v + 20, alpha=0.45 * a, radius=8)
            ty.text(img, (lx, v - 16), self.label, 26, "semibold", alpha=a)
        return img
