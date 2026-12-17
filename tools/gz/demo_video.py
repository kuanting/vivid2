"""A video of one mission in VIVID 2 Gz: a chase camera behind the drone, the drone's latest photo with who is
really in it, a map of the search, and each person found, zoomed in from the agent's best photo of them.

    python tools/gz/demo_video.py --data <compA data> --mission P019 --agent my_agent.py --out P019.mp4

The agent options are ``vivid2 gz fly``'s (``--agent``, ``--plans``, ``--onnx``, ``--size``, ``--renderer``,
``--worlds``). The chase camera is one more camera on the photo rig: every ``--chase-dt`` of mission time (0.2 s,
a 5x video at 25 frames a second) the rig is moved behind the drone and triggered, and the drone flies on
meanwhile, as it does while the agent takes a photo. The video starts with a title card and ends with the result
(and, unless ``--no-lite``, the same agent's score on Lite). It uses ffmpeg if there is one (the ``vivid2gz``
environment has it), otherwise OpenCV's own MPEG-4 writer.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

VW, VH = 1920, 1080      # the video
CW, CH = 1440, 1080      # the chase view
RW = VW - CW             # the right column: photo, map, numbers
CHASE_FOV = 70.0
BACK, UP, AHEAD = 5.0, 4.5, 1.5   # the chase camera: metres behind and above the drone; it looks this far ahead
FPS = 25
INSET_W, INSET_H = 384, 288       # a found person's best photo, zoomed

YELLOW, WHITE, GREEN, RED, CYAN = (0, 215, 255), (240, 240, 240), (90, 200, 70), (60, 60, 230), (230, 200, 40)
FONT = cv2.FONT_HERSHEY_DUPLEX


def text(img, s, xy, scale=0.6, color=WHITE, thick=1):
    """Text with a black outline (drawn as offset strokes: a thicker stroke is also wider)."""
    x, y = xy
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(img, s, (x + dx, y + dy), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, xy, FONT, scale, color, thick, cv2.LINE_AA)


class Video:
    """Frames (BGR, VW x VH) to an MP4: H.264 through ffmpeg if there is one, else OpenCV's MPEG-4 writer."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        exe = shutil.which("ffmpeg")
        if exe is None:
            try:
                import imageio_ffmpeg
                exe = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                exe = None
        self.proc, self.cv, self.n = None, None, 0
        if exe:
            self.proc = subprocess.Popen(
                [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW}x{VH}",
                 "-framerate", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                 "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        else:
            print("no ffmpeg: OpenCV's MPEG-4 writer (a bigger file)", flush=True)
            self.cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VW, VH))

    def write(self, img):
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(img, np.uint8).tobytes())
        else:
            self.cv.write(img)
        self.n += 1

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed on {self.path}")
        elif self.cv is not None:
            self.cv.release()


def chase_world_class():
    from vivid2.gz.world import DT, GzWorld

    class ChaseWorld(GzWorld):
        """A GzWorld that films itself: between the agent's photos, every ``chase_dt`` of mission time, the rig is
        put behind the drone and its chase camera triggered; ``on_chase(bgr, world)`` gets each frame."""

        def __init__(self, *a, chase_dt=0.2, max_t=None, on_chase=None, **kw):
            super().__init__(*a, **kw)
            self.chase_dt, self.max_t, self.on_chase = chase_dt, max_t, on_chase
            self.next_chase = 0.0
            self.busy = False      # inside the agent's photo, or a chase frame: no chase frames
            self.heading = None    # the chase camera's heading, low-passed (deg, from north)

        def should_stop(self):
            return super().should_stop() or (self.max_t is not None and self.flight.t >= self.max_t)

        async def get_frame(self, camera=None):
            self.busy = True
            try:
                return await super().get_frame(camera)
            finally:
                self.busy = False

        def _over(self):
            return (self.flight.crash is not None or self.landed or self.flight.t >= self.lite.time_limit_s - 1e-9
                    or (self.max_t is not None and self.flight.t >= self.max_t))

        def advance(self, seconds):
            if self.busy or self.on_chase is None:
                return super().advance(seconds)
            left = max(0.0, float(seconds))
            while left > 1e-9:
                if self._over():
                    return super().advance(left)
                gap = self.next_chase - self.flight.t
                if gap > 1e-6:
                    chunk = min(left, gap)
                    super().advance(chunk)
                    left -= chunk
                    continue
                left -= self._chase()
                while self.next_chase <= self.flight.t + 1e-6:
                    self.next_chase += self.chase_dt

        def _chase(self):
            d = self.flight.drone
            n, e, dn = d.p
            sp = math.hypot(d.v[0], d.v[1])
            want = math.degrees(math.atan2(d.v[1], d.v[0])) if sp > 1.5 else d.yaw
            if self.heading is None:
                self.heading = want
            else:
                a = 1.0 - math.exp(-self.chase_dt / 1.2)
                self.heading += a * ((want - self.heading + 180.0) % 360.0 - 180.0)
            h = math.radians(self.heading)
            cn, ce = n - BACK * math.cos(h), e - BACK * math.sin(h)
            up = max(-dn + UP, -float(self.rasters.top(cn, ce)) + 2.0)  # never inside a crown
            tn, te, tup = n + AHEAD * math.cos(h), e + AHEAD * math.sin(h), -dn
            dx, dy, dz = te - ce, tn - cn, tup - up  # Gazebo's frame: x east, y north, z up
            yaw, pitch = math.atan2(dy, dx), math.atan2(-dz, math.hypot(dx, dy))
            t0 = self.flight.t
            img = None
            self.busy = True
            try:
                self.sim.place_rig(ce, cn, up, 0.0, pitch, yaw)
                super().advance(DT)
                self.sim.trigger("chase")
                for _ in range(10):
                    super().advance(DT)
                    try:
                        img = self.sim.collect(["chase"], timeout_s=1.0)["chase"]
                        break
                    except TimeoutError:
                        continue
            finally:
                self.busy = False
            if img is not None:
                rgb = img[..., :3]
                if self.scene.get("gain", 1.0) > 1.001:  # the photos' exposure for a low sun
                    rgb = (rgb.astype(np.float32) * self.scene["gain"]).clip(0, 255).astype(np.uint8)
                self.on_chase(np.ascontiguousarray(rgb[..., ::-1]), self)
            return self.flight.t - t0

    return ChaseWorld


class Film:
    """Lays out each video frame: the chase view, a title strip, the latest photo, the map and the numbers."""

    def __init__(self, md, rasters, video, speed, label, mission_kind):
        self.md, self.rasters, self.video, self.speed, self.label = md, rasters, video, speed, label
        self.kind = mission_kind
        self.found_seen = {}
        self.insets = []  # [frames left, image or None, caption]
        self.last = None
        self.next_print = 60.0
        self._map_base()

    # -- the map -------------------------------------------------------------------------------------------------
    def _map_base(self):
        fence = np.array(self.md["geofence_ne"], float)
        pad = 12.0
        self.n_lo, self.n_hi = fence[:, 0].min() - pad, fence[:, 0].max() + pad
        self.e_lo, self.e_hi = fence[:, 1].min() - pad, fence[:, 1].max() + pad
        self.ms = min((RW - 20) / (self.e_hi - self.e_lo), 440 / (self.n_hi - self.n_lo))  # pixels a metre
        w, h = int((self.e_hi - self.e_lo) * self.ms), int((self.n_hi - self.n_lo) * self.ms)
        ee, nn = np.meshgrid(self.e_lo + (np.arange(w) + 0.5) / self.ms, self.n_hi - (np.arange(h) + 0.5) / self.ms)
        g, t = self.rasters.ground(nn, ee), self.rasters.top(nn, ee)
        chm = np.clip((g - t) / 30.0, 0, 1)[..., None]  # canopy height, 0..30 m
        shade = np.gradient(-g, axis=1) * 0.6 - np.gradient(-g, axis=0) * 0.6
        lo, hi = np.array([120, 160, 175], float), np.array([40, 95, 45], float)  # BGR: bare ground -> tall trees
        img = lo * (1 - chm) + hi * chm
        img = (img * np.clip(1.0 + shade[..., None] * 0.15, 0.7, 1.3)).clip(0, 255).astype(np.uint8)
        over = img.copy()
        for z in self.md.get("no_fly", []):
            cv2.fillPoly(over, [self._px(z["polygon_ne"])], (40, 40, 200))
        img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
        for z in self.md.get("no_fly", []):
            cv2.polylines(img, [self._px(z["polygon_ne"])], True, RED, 2, cv2.LINE_AA)
        cv2.polylines(img, [self._px(self.md["geofence_ne"])], True, WHITE, 1, cv2.LINE_AA)
        for a in self.md.get("aircraft", []):
            c = tuple(int(v) for v in self._px([[a["n"], a["e"]]])[0])
            cv2.circle(img, c, max(4, int(a["radius_m"] * self.ms)), RED, 2, cv2.LINE_AA)
            text(img, "heli", (c[0] - 14, c[1] + 4), 0.38, WHITE)
        hx, hy = (int(v) for v in self._px([self.md["home_ne"]])[0])
        cv2.rectangle(img, (hx - 5, hy - 5), (hx + 5, hy + 5), WHITE, 2)
        self.map0 = img

    def _px(self, ne):
        a = np.array(ne, float)
        return np.stack([(a[:, 1] - self.e_lo) * self.ms, (self.n_hi - a[:, 0]) * self.ms], 1).round().astype(np.int32)

    def _map(self, w, found):
        img = self.map0.copy()
        tr = np.array([[p[1], p[2]] for p in w.flight.track[::5]] + [w.flight.drone.p[:2]], float)
        if len(tr) > 1:
            cv2.polylines(img, [self._px(tr)], False, CYAN, 2, cv2.LINE_AA)
        for p in self.md["people"]:
            c = tuple(int(v) for v in self._px([[p["n"], p["e"]]])[0])
            if p["id"] in found:
                cv2.circle(img, c, 7, GREEN, -1, cv2.LINE_AA)
                cv2.circle(img, c, 7, WHITE, 1, cv2.LINE_AA)
            else:
                cv2.circle(img, c, 6, WHITE, 2, cv2.LINE_AA)
            text(img, p["id"], (c[0] + 9, c[1] + 5), 0.42, WHITE)
        n, e, _ = w.flight.drone.p
        x, y = self._px([[n, e]])[0]
        h = math.radians(w.flight.drone.yaw)
        f, r = (math.sin(h), -math.cos(h)), (math.cos(h), math.sin(h))  # forward and right, in the image
        pts = np.array([[x + 11 * f[0], y + 11 * f[1]], [x - 6 * f[0] + 6 * r[0], y - 6 * f[1] + 6 * r[1]],
                        [x - 6 * f[0] - 6 * r[0], y - 6 * f[1] - 6 * r[1]]], np.int32)
        cv2.fillPoly(img, [pts], YELLOW, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)
        return img

    # -- the photos ----------------------------------------------------------------------------------------------
    @staticmethod
    def _photo(w):
        """The latest photo, with who is really in it (yellow: visible by VIVID 2's rule; grey: a few pixels)."""
        if w.last_photo is None:
            ph = np.zeros((int(RW * 0.75), RW, 3), np.uint8)
            text(ph, "no photo yet", (RW // 2 - 70, ph.shape[0] // 2), 0.6, WHITE)
            return ph
        s = RW / w.last_photo.shape[1]
        ph = cv2.resize(w.last_photo, (RW, int(w.last_photo.shape[0] * s)), interpolation=cv2.INTER_AREA)
        fr = w.logs.get("frames", [])
        if fr:
            for pid, g in fr[-1]["gt"].items():
                if g.get("visible_px", 0) > 0 and "bbox_vis" in g:
                    x0, y0, x1, y1 = (v * s for v in g["bbox_vis"])
                    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(9, (x1 - x0) / 2 + 4, (y1 - y0) / 2 + 4)
                    col = YELLOW if g.get("visible") else (150, 150, 150)
                    cv2.rectangle(ph, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), col, 2)
                    text(ph, pid, (int(cx + half + 3), int(cy + 5)), 0.45, col)
        return ph

    @staticmethod
    def _inset_for(w, pid):
        """The agent's photo with the most of ``pid`` in it: a crop a tenth of the photo wide around them, zoomed."""
        best, fid = None, None
        for fr in w.logs.get("frames", []):
            g = fr["gt"].get(pid, {})
            if g.get("visible_px", 0) > 0 and (best is None or g["visible_px"] > best["visible_px"]):
                best, fid = g, fr["frame_id"]
        if best is None or fid not in w.photos_jpeg:
            return None, 0.0
        ph = cv2.imdecode(np.frombuffer(w.photos_jpeg[fid], np.uint8), cv2.IMREAD_COLOR)
        hw = max(24, ph.shape[1] // 20)
        hh = min(hw * 3 // 4, ph.shape[0] // 2)
        x0, y0, x1, y1 = best["bbox_vis"]
        cx = int(min(max((x0 + x1) // 2, hw), ph.shape[1] - hw))
        cy = int(min(max((y0 + y1) // 2, hh), ph.shape[0] - hh))
        zx, zy = INSET_W / (2 * hw), INSET_H / (2 * hh)
        crop = cv2.resize(ph[cy - hh:cy + hh, cx - hw:cx + hw], (INSET_W, INSET_H), interpolation=cv2.INTER_CUBIC)
        b = (int((x0 - cx + hw) * zx) - 10, int((y0 - cy + hh) * zy) - 10,
             int((x1 - cx + hw) * zx) + 10, int((y1 - cy + hh) * zy) + 10)
        cv2.rectangle(crop, b[:2], b[2:], YELLOW, 2, cv2.LINE_AA)
        return crop, zx

    # -- the frames ----------------------------------------------------------------------------------------------
    def __call__(self, chase, w):
        res = w.result()
        found = res.get("found", {})
        for pid, f in found.items():
            if pid not in self.found_seen:
                self.found_seen[pid] = f
                pose = next(p.get("pose", "") for p in self.md["people"] if p["id"] == pid)
                ins, zoom = self._inset_for(w, pid)
                cap = f"{pid} found at {f['t']:.0f} s" + (f" ({pose})" if pose else "") + \
                      f", reported {f['error_m']:.1f} m off"
                self.insets.append([int(3.5 * FPS), ins, zoom, cap])
        v = np.zeros((VH, VW, 3), np.uint8)
        v[:, :CW] = chase if chase.shape[:2] == (CH, CW) else cv2.resize(chase, (CW, CH))
        # the title strip
        v[:44, :CW] = (v[:44, :CW] * 0.4).astype(np.uint8)
        tod = self.md.get("conditions", {}).get("time_of_day")
        text(v, f"VIVID 2 Gz  |  {self.md['map']}, {self.kind} {self.md['id']}" + (f", {tod}" if tod else "")
             + f"  |  {self.label}", (16, 30), 0.68, WHITE)
        text(v, f"{self.speed:g}x speed", (CW - 130, 30), 0.68, YELLOW)
        text(v, "chase camera", (16, CH - 18), 0.6, WHITE)
        # a person found: their best photo, zoomed
        if self.insets:
            left, ins, zoom, cap = self.insets[0]
            if ins is not None:
                y0 = CH - INSET_H - 70
                v[y0:y0 + INSET_H, 24:24 + INSET_W] = ins
                cv2.rectangle(v, (24, y0), (24 + INSET_W, y0 + INSET_H), GREEN, 3)
                text(v, f"its best photo, {zoom:.0f}x", (32, y0 + 24), 0.55, WHITE)
            text(v, cap, (24, CH - 50), 0.75, GREEN, 2)
            self.insets[0][0] -= 1
            if self.insets[0][0] <= 0:
                self.insets.pop(0)
        # the right column: the photo, the map, the numbers
        ph = self._photo(w)
        v[:ph.shape[0], CW:] = ph
        text(v, f"drone camera, photo {w.frame_id}", (CW + 10, 24), 0.55, WHITE)
        y = ph.shape[0]
        mp = self._map(w, found)
        mh, mw = mp.shape[:2]
        v[y + 8:y + 8 + mh, CW + (RW - mw) // 2:CW + (RW - mw) // 2 + mw] = mp
        y += 8 + mh + 30
        d = w.flight.drone
        agl = float(self.rasters.ground(d.p[0], d.p[1])) - d.p[2]
        sp = math.hypot(d.v[0], d.v[1])
        t, tl = w.flight.t, w.lite.time_limit_s
        no_fly = res.get("no_fly_s", 0.0)
        lines = [(f"mission time  {int(t // 60)}:{int(t % 60):02d} of {int(tl // 60)}:{int(tl % 60):02d}", WHITE),
                 (f"height above ground  {agl:4.0f} m    speed  {sp:4.1f} m/s", WHITE),
                 (f"found  {len(found)} of {len(self.md['people'])}", GREEN if found else WHITE),
                 (f"in the no-fly area  {no_fly:.0f} s", RED if no_fly > 0.5 else WHITE),
                 (f"score so far  {res['score']:.1f}", YELLOW)]
        for s, col in lines:
            text(v, s, (CW + 14, y), 0.6, col)
            y += 32
        if self.last is None:
            self.title_card(v)
        self.video.write(v)
        self.last = v
        if t >= self.next_print:
            print(f"  {t:.0f} s: found {len(found)} of {len(self.md['people'])}, {w.frame_id} photos", flush=True)
            self.next_print += 60.0

    def card(self, base, title, lines, seconds):
        img = (base.astype(np.float32) * 0.3).astype(np.uint8)
        text(img, title, (120, 420), 1.5, WHITE, 2)
        y = 500
        for s, col in lines:
            text(img, s, (124, y), 0.9, col, 1)
            y += 50
        for _ in range(int(seconds * FPS)):
            self.video.write(img)

    def title_card(self, first):
        md = self.md
        heli = " A rescue helicopter hovers in a no-fly area." if md.get("aircraft") else ""
        lines = [("Lite's missions as a 3D world in Gazebo, with a physical drone and rendered photos:", WHITE),
                 ("no Unreal, no big GPU.", WHITE),
                 (f"{md['map']}, {self.kind} {md['id']}: {len(md['people'])} people to find.{heli}", WHITE),
                 (f"The agent: {self.label}.", WHITE)]
        self.card(first, "VIVID 2 Gz: a search mission", lines, 4.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="the planning competition's data folder")
    ap.add_argument("--split", default="train")
    ap.add_argument("--mission", required=True, help="a mission id, e.g. P019")
    ap.add_argument("--agent", default="survey", help="as for vivid2 gz fly: 'survey', my_agent.py or module:factory")
    ap.add_argument("--plans", help="your plans, a CSV mission_id,plan (default: the baseline lawnmower)")
    ap.add_argument("--onnx", help="your detector (best.onnx), or yolox-s; default: the stand-in detector")
    ap.add_argument("--label", help="what the video calls the agent (default: from --agent)")
    ap.add_argument("--worlds", default="gz_worlds", help="where the maps' Gazebo worlds are (built if missing)")
    ap.add_argument("--size", default="1920x1440", help="the agent's photos (960x720 is faster)")
    ap.add_argument("--renderer", default="auto", choices=["auto", "cpu", "gpu"])
    ap.add_argument("--out", help="the video (default: gz_demo_<mission>.mp4)")
    ap.add_argument("--chase-dt", type=float, default=0.2, help="mission seconds between chase frames (0.2 s: 5x)")
    ap.add_argument("--max-t", type=float, help="stop the mission here (seconds), for a short test")
    ap.add_argument("--no-lite", action="store_true", help="don't also fly the agent on Lite for the end card")
    a = ap.parse_args()

    from vivid2.gz import sdf
    from vivid2.gz.commands import agent_factory
    from vivid2.lite.baselines import lawnmower
    from vivid2.lite.context import LiteWorld, run_agent
    from vivid2.lite.core import Camera, Mission, Rasters

    data = Path(a.data)
    md = next((m for m in json.loads((data / a.split / "missions.json").read_text(encoding="utf-8"))
               if m["id"] == a.mission), None)
    if md is None:
        print(f"no mission {a.mission} in {data / a.split / 'missions.json'}")
        return 1
    mission = Mission.from_dict(md)
    rasters = Rasters.load(str(data / "maps" / f"{mission.map}.npz"))
    plan_text = None
    if a.plans:
        with open(a.plans, newline="", encoding="utf-8") as f:
            plan_text = {r["mission_id"]: r["plan"] for r in csv.DictReader(f)}.get(mission.id)
        if plan_text is None:
            print(f"{mission.id}: no plan in {a.plans}, so the baseline lawnmower")
    if plan_text is None:
        plan_text = lawnmower(mission, rasters)
    make = agent_factory(a.agent)
    label = a.label or ("the built-in survey agent" if a.agent == "survey" else Path(a.agent.split(":")[0]).stem)
    detector = None
    if a.onnx:
        from vivid2.registry import make_detector
        detector = make_detector(a.onnx)
    lres = None
    if not a.no_lite:
        lw = LiteWorld(mission, rasters)
        lres = run_agent(make(lw, plan_text, lw.sensor_perception()), lw)
        print(f"{mission.id} on Lite: score {lres['score']:.1f}, found {len(lres['found'])}/{lres['of']}", flush=True)

    # the chase camera: one more camera on the photo rig, triggered on its own
    orig = sdf.rig_cameras

    def with_chase(w, h, fovs=sdf.ZOOM_FOVS, far_m=2000.0):
        return orig(w, h, fovs, far_m) + [sdf.RigCamera("chase", "camera", CHASE_FOV, CW, CH, "chase", far_m)]

    out = Path(a.out or f"gz_demo_{mission.id}.mp4")
    work = Path(tempfile.mkdtemp(prefix="vivid2_gz_demo_"))
    video = Video(out)
    film = Film(md, rasters, video, speed=a.chase_dt * FPS, label=label,
                mission_kind="practice mission" if a.split == "train" else "mission")
    w, h = (int(x) for x in a.size.split("x"))
    t0 = time.time()
    world = None
    try:
        sdf.rig_cameras = with_chase
        try:
            world = chase_world_class()(mission, rasters, maps_dir=a.worlds, camera=Camera(width=w, height=h),
                                        renderer=a.renderer, keep_photos=True, work_dir=work, chase_dt=a.chase_dt,
                                        max_t=a.max_t, on_chase=film)
        finally:
            sdf.rig_cameras = orig
        res = run_agent(make(world, plan_text, detector or world.sensor_perception()), world)
    finally:
        if world is not None:
            world.close()
    print(f"{mission.id} on Gz: score {res['score']:.1f}, found {len(res['found'])}/{res['of']}, "
          f"{res['end_reason']} at {res['t_end']:.0f} s, {res['photos']} photos, {video.n} video frames, "
          f"{time.time() - t0:.0f} s wall", flush=True)
    end = [(f"found {len(res['found'])} of {res['of']} people in {res['t_end']:.0f} s"
            + (f", {res['no_fly_s']:.0f} s in a no-fly area" if res["no_fly_s"] > 0.5 else ""), WHITE),
           (f"score {res['score']:.1f}" + (f"   (the same agent on Lite: {lres['score']:.1f}, found "
                                            f"{len(lres['found'])} of {lres['of']})" if lres else ""), YELLOW)]
    film.card(film.last if film.last is not None else np.zeros((VH, VW, 3), np.uint8),
              f"Mission over: {res['end_reason'].replace('_', ' ')}", end, 3.5)
    video.close()
    shutil.rmtree(work, ignore_errors=True)
    print(f"video: {out} ({video.n / FPS:.0f} s)")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # Gazebo's teardown at exit can hang
