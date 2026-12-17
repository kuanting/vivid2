"""VIVID 2 Gz: a Lite mission flown in Gazebo, with rendered photos and a physics drone, for VIVID 2 agents.

    from vivid2.gz import GzWorld
    from vivid2.lite.context import run_agent
    world = GzWorld(mission, rasters, maps_dir="gz_worlds")    # built by `vivid2 gz build ForestTaiwan`
    agent = MyAgent(perception=my_detector)                     # a real detector on real pixels
    print(run_agent(agent, world))                              # the same score as on Lite

``GzWorld`` is a ``vivid2.lite.context.LiteWorld``: the mission brief, the clock rules, the gimbal's slew time,
reports and the score are Lite's, unchanged. What changes:

- the drone is a Gazebo quadrotor (rotor models and Gazebo's velocity controller); VIVID 2's path follower and
  a position loop (``kp_pos``, with an integral term) command it every 0.02 s. Wind: Lite's mean wind and gusts
  push it (Gazebo's rotor model gives it its own air drag);
- photos are rendered: RGB, planar depth (m) and a segmentation image (ground truth, never given to the agent),
  in lockstep: a photo costs 0.25 s of mission time on any machine, as in VIVID 2. The gimbal is perfectly
  stabilized; zoom is optical up to 8x (cameras at 80, 40, 20 and 10 degrees, cropped to the asked field);
- fog is applied from each photo's depth with Lite's fog model, so it is the same on every renderer;
- exposure: a photo at 17:00 is as bright as at noon, as with VIVID 2's auto exposure (sdf.exposure, the
  sun's and the ambient light's levels, and sdf.camera_gain on the pixels);
- each person is dressed for Lite's contrast for them (people.outfit_for_contrast);
- crashes follow Lite's rule from the map's 1 m rasters (within 0.5 m of the ground or the tree tops, or a
  helicopter's keep-out cylinder); trees are not solid in Gazebo itself. The launch pad area is exempt, so the
  drone can take off and land there.

One GzWorld is open at a time in a Python process (Gazebo's renderer allows one server): opening the next one
closes the one before (or use ``with GzWorld(...) as world:``).

The photo's ground truth uses VIVID 2's rule: a person is visible with at least 80 px (at 1920 x 1440, scaled
with image area) and a colour contrast of at least 6 against the ground around them.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.cameras import GimbalState
from vivid2.geo import rpy_to_quat
from vivid2.gz import sdf
from vivid2.gz.meshes import grid_height
from vivid2.gz.people import outfit_for_contrast, person_seed, write_person
from vivid2.gz.worldgen import ensure_built, ground_rgb, tiles_near
from vivid2.lite.context import CAPTURE_S, LiteController, LiteWorld
from vivid2.lite.core import DT, Airframe, Camera, Flight, Gains, Gusts, Mission, Rasters
from vivid2.stack.base import Frame

PAD_EXEMPT_RADIUS_M = 3.0  # around home: below PAD_EXEMPT_HEIGHT_M over the pad, touching it is no crash
PAD_EXEMPT_HEIGHT_M = 2.0
CAMERA_BELOW_M = 0.15  # the payload camera hangs this far below the drone's centre
WIND_DRAG_PER_S = 0.3  # Lite's linear drag against the air: the wind pushes the drone with m * this * wind
YAW_GAIN = 2.0  # 1/s: heading error -> yaw rate
KI_POS = 0.3  # 1/s: integral of the position error (Gazebo's velocity loop alone sags 0.5 m at 6 m/s, 2 m at 12)
I_ZONE_M = 2.0  # integrate only this close to the reference (no wind-up in climbs and long moves)
I_MAX_MPS = 3.0
# where each map is (latitude, longitude, UTC offset in hours): for the sun
MAP_GEO = {"ForestTaiwan": (24.2436, 121.2467, 8.0), "ForestFire": (24.2436, 121.2467, 8.0),
           "Landslide": (24.2436, 121.2467, 8.0), "Avalanche": (36.586, 137.6102, 9.0)}
MISSION_DATE = "2026-09-28"  # VIVID 2's scenarios' date


# -- the sun ---------------------------------------------------------------------------------------------------
def sun_position(lat_deg: float, lon_deg: float, date: str, local_time: str, utc_offset_h: float
                 ) -> Tuple[float, float]:
    """(elevation, azimuth clockwise from north) of the sun in degrees (NOAA's approximation, ~0.5 degrees)."""
    d = _dt.date.fromisoformat(date)
    hh, mm = (int(x) for x in local_time.split(":")[:2])
    doy = d.timetuple().tm_yday
    g = 2 * math.pi / 365.0 * (doy - 1 + (hh - 12) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                       - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = hh * 60 + mm + eqtime + 4 * lon_deg - 60 * utc_offset_h
    ha = math.radians(tst / 4.0 - 180.0)
    lat = math.radians(lat_deg)
    cos_z = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    zen = math.acos(max(-1.0, min(1.0, cos_z)))
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(lat) - math.tan(decl) * math.cos(lat))) + 180
    return 90.0 - math.degrees(zen), az % 360.0


# -- the scene ---------------------------------------------------------------------------------------------------
def _hash01(*parts: Any) -> float:
    import hashlib
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def helicopter_proxy_sdf(name: str, x: float, y: float, z: float, yaw: float, radius: float, height: float) -> str:
    """A hovering rescue helicopter as simple shapes, sized to its keep-out cylinder (rotor radius, height)."""
    r, h = radius, height
    red, white, dark = (0.70, 0.08, 0.06), (0.85, 0.85, 0.85), (0.08, 0.08, 0.09)
    parts = [((0.15 * r, 0, 0.45 * h), (0.75 * r, 0.24 * r, 0.50 * h), red),
             ((-0.55 * r, 0, 0.60 * h), (0.80 * r, 0.06 * r, 0.12 * h), white),
             ((-0.95 * r, 0, 0.80 * h), (0.10 * r, 0.03 * r, 0.40 * h), red),
             ((0.1 * r, 0.14 * r, 0.03 * h), (0.70 * r, 0.03 * r, 0.04 * h), dark),
             ((0.1 * r, -0.14 * r, 0.03 * h), (0.70 * r, 0.03 * r, 0.04 * h), dark)]
    vis = "".join(f"<visual name='p{k}'><pose>{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 0 0 0</pose><geometry><box><size>"
                  f"{s[0]:.3f} {s[1]:.3f} {s[2]:.3f}</size></box></geometry>{sdf._material(rgb)}</visual>"
                  for k, (c, s, rgb) in enumerate(parts))
    vis += (f"<visual name='rotor'><pose>0 0 {0.97 * h:.3f} 0 0 0</pose><geometry><cylinder><radius>{r:.3f}</radius>"
            f"<length>0.04</length></cylinder></geometry>{sdf._material(dark)}<transparency>0.6</transparency></visual>")
    return (f"<model name='{name}'><static>true</static><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>"
            f"<link name='link'>{vis}</link></model>")


def mission_world(mission: Mission, rasters: Rasters, maps_dir: Path, out_path: Path, camera: Camera,
                  fovs: Sequence[float] = sdf.ZOOM_FOVS, margin_m: float = 150.0, shadows: bool = True,
                  date: str = MISSION_DATE) -> Dict[str, Any]:
    """Writes the mission's Gazebo world; returns what the runtime needs (cameras, labels, sky colour)."""
    manifest = ensure_built(rasters, Path(maps_dir))
    root = (Path(maps_dir) / rasters.name).resolve()
    fence = mission.geofence_ne or mission.area_ne
    pts = list(fence) + [list(mission.home_ne)] + [[a.n, a.e] for a in mission.aircraft]
    tiles = tiles_near(manifest, pts, margin_m)
    models = [sdf.mesh_model_sdf(f"ground_{t['key']}", (root / t["ground"]).as_uri(), cast_shadows=False)
              for t in tiles]
    models += [sdf.mesh_model_sdf(f"forest_{t['key']}", (root / t["forest"]).as_uri()) for t in tiles if t.get("forest")]
    zg = -np.asarray(rasters.ground_down, float)

    def ground_z(n: float, e: float) -> float:  # the rendered ground's height
        return grid_height(zg, rasters.e0, rasters.n0, rasters.cell_m, e, n)

    labels: Dict[str, int] = {}
    jackets = sorted(sdf.JACKETS)
    people_dir = Path(out_path).parent / f"{mission.id}_people"
    people_dir.mkdir(parents=True, exist_ok=True)
    dressed: Dict[str, Dict[str, Any]] = {}
    for k, p in enumerate(mission.people):
        z = -p.down if p.down is not None else ground_z(p.n, p.e)
        hue = jackets[int(_hash01(mission.seed, p.id) * len(jackets))]
        yaw = 2 * math.pi * _hash01(mission.seed, p.id, "yaw")
        labels[p.id] = k + 1
        seed = person_seed(mission.seed, p.id)
        under = ground_rgb(maps_dir, manifest, p.n, p.e)
        jacket, trousers, predicted = outfit_for_contrast(p.pose, seed, float(p.contrast), under, hue)
        dressed[p.id] = {"hue": hue, "jacket": [round(c, 3) for c in jacket], "trousers": [round(c, 3) for c in trousers],
                         "contrast": float(p.contrast), "predicted": round(predicted, 1)}
        glb = write_person(people_dir / f"{p.id}.glb", p.pose, jacket, seed, trousers)
        models.append(sdf.placed_mesh_sdf(f"person_{p.id}", glb.resolve().as_uri(), p.e, p.n, z, yaw, k + 1))
    for k, a in enumerate(mission.aircraft):
        models.append(helicopter_proxy_sdf(f"helicopter_{k}", a.e, a.n, -a.down, sdf.gz_yaw(a.yaw_deg),
                                           a.radius_m, a.height_m))
    hn, he = mission.home_ne
    home_z = ground_z(hn, he)
    models.append(sdf.pad_sdf(he, hn, home_z))
    models.append(sdf.drone_sdf(he, hn, home_z + 0.06, sdf.gz_yaw(0.0)))
    cams = sdf.rig_cameras(camera.width, camera.height, fovs)
    models.append(sdf.rig_sdf(cams, he, hn, home_z + 30.0))
    lat, lon, tz = MAP_GEO.get(rasters.name, MAP_GEO["ForestTaiwan"])
    elev, azim = sun_position(lat, lon, date, str(mission.conditions.get("time_of_day", "12:00")), tz)
    text = sdf.world_sdf(f"vivid2_{mission.id}", models, elev_deg=elev, azim_deg=azim, shadows=shadows)
    sdf.write_world(out_path, text)
    return {"world": str(out_path), "cameras": cams, "labels": labels, "home_z": home_z, "tiles": len(tiles),
            "sun": {"elevation_deg": round(elev, 1), "azimuth_deg": round(azim, 1)},
            "sky_rgb": sdf.sky_rgb(elev), "gain": sdf.camera_gain(elev), "people": dressed}


# -- the flight's bookkeeping --------------------------------------------------------------------------------------
class GzFlight(Flight):
    """Lite's ``Flight`` fed from Gazebo: the drone's state is measured, not integrated, and ``Flight.step`` keeps
    the track, the airspace seconds and the crash check exactly as in Lite. Only touching the launch pad is
    allowed (Lite's drone never lands: it starts and ends hovering over the pad)."""

    def __init__(self, mission: Mission, rasters: Rasters, camera: Camera, airframe: Optional[Airframe] = None):
        super().__init__(mission, rasters, Gains(), None, camera, airframe, with_people=False)
        self.drone.step = lambda *a, **k: None  # the state comes from Gazebo (observe)
        hn, he = mission.home_ne
        self.home_ne = (float(hn), float(he))

    def on_pad(self, n: float, e: float, d: float) -> bool:
        return (math.hypot(n - self.home_ne[0], e - self.home_ne[1]) < PAD_EXEMPT_RADIUS_M
                and d > self.home_down - PAD_EXEMPT_HEIGHT_M)

    def observe(self, p: Sequence[float], v: Sequence[float], yaw_deg: float, cam: Tuple[float, float]) -> bool:
        """One DT step of bookkeeping from the measured state (NED); False on a crash."""
        d = self.drone
        d.p, d.v, d.yaw = [float(x) for x in p], [float(x) for x in v], float(yaw_deg)
        if self.step(None, None, None, cam):
            return True
        if self.crash and self.crash["what"] != "helicopter" and self.on_pad(*d.p):
            self.crash = None
            return True
        return False


class GzController(LiteController):
    """VIVID 2's Controller on the Gazebo drone (Lite's path follower; Gazebo's velocity controller)."""

    name = "gz"

    async def return_and_land(self, home_ned, speed_mps) -> None:
        w = self.w
        d = w.flight.drone
        await self.goto([home_ned[0], home_ned[1], d.p[2]], speed_mps)
        await self.goto([home_ned[0], home_ned[1], w.flight.home_down - 1.5], 1.5)  # as Lite
        await self.goto([home_ned[0], home_ned[1], w.flight.home_down - 0.06], 0.5)  # and down on the pad
        w.landed = True


# -- the world -------------------------------------------------------------------------------------------------------
class GzWorld(LiteWorld):
    """A Lite mission in Gazebo as a VIVID 2 MissionContext (see the module notes)."""

    def __init__(self, mission: Mission, rasters: Rasters, maps_dir: Any = "gz_worlds", camera: Optional[Camera] = None,
                 think_s: float = 0.1, altitude_m: float = 50.0, renderer: str = "auto", kp_pos: float = 1.0,
                 drone: Optional[sdf.DroneParams] = None, shadows: bool = True, margin_m: float = 150.0,
                 work_dir: Any = None, zoom: bool = True, keep_photos: bool = False):
        from vivid2.gz.sim import GzSim, set_renderer

        super().__init__(mission, rasters, camera=camera, think_s=think_s, altitude_m=altitude_m)
        self.controller = GzController(self)
        self.flight = GzFlight(mission, rasters, self.cam0)
        self.kp_pos = float(kp_pos)
        self.af = self.flight.af
        self.fovs = tuple(sdf.ZOOM_FOVS if zoom else (self.cam0.fov_deg,))
        if not zoom:  # no zoom: the MissionSpec says so (the agent's gimbal commands are clamped to it)
            self.mission.cameras["Payload"]["gimbal"]["fov_range_deg"] = [self.cam0.fov_deg, self.cam0.fov_deg]
        work = Path(work_dir) if work_dir else Path(maps_dir) / "_missions"
        set_renderer(renderer)
        self.scene = mission_world(mission, rasters, Path(maps_dir), work / f"{mission.id}.sdf", self.cam0,
                                   self.fovs, margin_m, shadows, MISSION_DATE)
        self.sim = GzSim(Path(self.scene["world"]), self.scene["cameras"])
        self.steps_per_dt = int(round(DT / sdf.PHYSICS_STEP_S))
        self._gusts = Gusts(mission.wind_ne, mission.gust_mps, mission.seed)
        mass = (drone or sdf.DroneParams()).mass

        def wind_force(p, v, t):  # Gazebo frame: x east, y north, z up
            wn, we, wd = self._gusts.at(t)
            return (mass * WIND_DRAG_PER_S * we, mass * WIND_DRAG_PER_S * wn, -mass * WIND_DRAG_PER_S * wd)

        self.sim.set_force(wind_force)
        self._integ = [0.0, 0.0, 0.0]
        self._flying = False
        self._observe()
        self._flying = True
        self.flight.k = 0
        self.flight.t = 0.0
        self.flight.start = tuple(self.flight.drone.p)
        from vivid2.lite.context import _Hold
        self.follower = _Hold(self.flight.drone.p)
        self.last_photo: Optional[np.ndarray] = None
        self.keep_photos = keep_photos  # keep every photo as JPEG bytes (save_run writes them)
        self.photos_jpeg: Dict[int, bytes] = {}
        self._ray_cos: Dict[Tuple[int, int, float], np.ndarray] = {}

    # -- flying -----------------------------------------------------------------------------------------------------
    def _observe(self) -> bool:
        s = self.sim
        p = (s.p[1], s.p[0], -s.p[2])
        v = (s.v[1], s.v[0], -s.v[2])
        yaw = (math.degrees(math.pi / 2.0 - s.yaw) + 180.0) % 360.0 - 180.0
        if not self._flying:  # the state at the start: no time step yet
            d = self.flight.drone
            d.p, d.v, d.yaw = list(p), list(v), yaw
            return True
        return self.flight.observe(p, v, yaw, (self.gimbal.tilt_deg, self.gimbal.pan_deg))

    def _control(self, ref, vff) -> None:
        d, af = self.flight.drone, self.af
        p = d.p
        for k in range(3):
            e = ref[k] - p[k]
            if abs(e) < I_ZONE_M:
                self._integ[k] = max(-I_MAX_MPS, min(I_MAX_MPS, self._integ[k] + KI_POS * e * DT))
        vc = [vff[k] + self.kp_pos * (ref[k] - p[k]) + self._integ[k] for k in range(3)]
        h = math.hypot(vc[0], vc[1])
        if h > af.v_max_h:
            vc[0], vc[1] = vc[0] * af.v_max_h / h, vc[1] * af.v_max_h / h
        vc[2] = max(-af.v_max_up, min(af.v_max_down, vc[2]))
        rate = 0.0
        sp = math.hypot(d.v[0], d.v[1])
        if d.yaw_hold is not None or sp > 1.0:
            want = d.yaw_hold if d.yaw_hold is not None else math.degrees(math.atan2(d.v[1], d.v[0]))
            err = (want - d.yaw + 180.0) % 360.0 - 180.0
            rate = max(-af.yaw_rate_dps, min(af.yaw_rate_dps, YAW_GAIN * err))
        # NED -> Gazebo (x east, y north, z up); a clockwise NED yaw rate is a negative Gazebo one
        self.sim.command((vc[1], vc[0], -vc[2]), -math.radians(rate))

    def advance(self, seconds: float) -> None:
        """Fly on for ``seconds`` of mission time (stops at a crash, a landing or the time limit)."""
        self._owed += max(0.0, float(seconds))
        while self._owed >= DT - 1e-9:
            if (self.flight.crash is not None or self.landed
                    or self.flight.t >= self.lite.time_limit_s - 1e-9):
                self._owed = 0.0
                self.sim.command((0.0, 0.0, 0.0))
                return
            ref, vff, _aff = self.follower.update(self.flight.drone.p, DT)
            self._control(ref, vff)
            self.sim.step(self.steps_per_dt)
            self._observe()
            self._owed -= DT

    # -- photos -----------------------------------------------------------------------------------------------------
    def _cos_map(self, w: int, h: int, fov_deg: float) -> np.ndarray:
        key = (w, h, round(fov_deg, 4))
        if key not in self._ray_cos:
            f = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
            xs = (np.arange(w) + 0.5 - w / 2.0) / f
            ys = (np.arange(h) + 0.5 - h / 2.0) / f
            self._ray_cos[key] = 1.0 / np.sqrt(1.0 + xs[None, :] ** 2 + ys[:, None] ** 2)
        return self._ray_cos[key]

    @staticmethod
    def _crop(img: np.ndarray, frac: float, w: int, h: int, nearest: bool) -> np.ndarray:
        import cv2

        if frac >= 0.9999:
            return img
        cw, ch = max(1, int(round(w * frac))), max(1, int(round(h * frac)))
        x0, y0 = (img.shape[1] - cw) // 2, (img.shape[0] - ch) // 2
        crop = np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)

    async def get_frame(self, camera: Optional[str] = None) -> Optional[Frame]:
        if camera not in (None, "Payload"):
            return None  # Gz has no navigation cameras (yet)
        if self.should_stop():
            return None
        g = self.gimbal
        base = min((f for f in self.fovs if f >= g.fov_deg - 1e-6), default=self.fovs[0])
        key = f"z{int(round(base))}"
        d = self.flight.drone
        n, e, dn = d.p
        cam_ned = np.array([n, e, dn + CAMERA_BELOW_M])
        yaw_cam = d.yaw + g.pan_deg
        q = rpy_to_quat(0.0, math.radians(g.tilt_deg), math.radians(yaw_cam))
        self.sim.place_rig(e, n, -(dn + CAMERA_BELOW_M), 0.0, -math.radians(g.tilt_deg), sdf.gz_yaw(yaw_cam))
        self.advance(DT)  # the rig moves with this step
        if self.flight.crash is not None:
            return None
        t_ns = self.t_ns
        self.sim.trigger(key)
        self.advance(CAPTURE_S - DT)
        if self.sim.t <= 0:
            return None
        names = {c.kind: c.name for c in self.scene["cameras"] if c.trigger == key}
        imgs = self.sim.collect(names.values())
        rgb, depth, seg = imgs[names["camera"]][..., :3], imgs[names["depth_camera"]], imgs[names["segmentation"]]
        w, h = self.cam0.width, self.cam0.height
        frac = math.tan(math.radians(g.fov_deg) / 2.0) / math.tan(math.radians(base) / 2.0)
        rgb = self._crop(rgb, frac, w, h, nearest=False)
        depth = self._crop(depth, frac, w, h, nearest=True)
        labels = self._crop(np.ascontiguousarray(seg[..., 0]), frac, w, h, nearest=True)
        depth = np.where(np.isfinite(depth), depth, np.inf).astype(np.float32)
        if self.scene.get("gain", 1.0) > 1.001:  # the camera's exposure for a low sun (sdf.camera_gain)
            rgb = (rgb.astype(np.float32) * self.scene["gain"]).clip(0, 255).astype(np.uint8)
        if self.lite.fog_per_m > 0:
            rng_m = depth / self._cos_map(w, h, g.fov_deg)
            trans = np.exp(-self.lite.fog_per_m * np.where(np.isfinite(rng_m), rng_m, 1e6))[..., None]
            haze = np.array(self.scene["sky_rgb"], float) * 255.0
            rgb = (rgb.astype(np.float32) * trans + haze * (1.0 - trans)).clip(0, 255).astype(np.uint8)
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        self.frame_id += 1
        gt = self._ground_truth(bgr, labels)
        # for the stand-in detector (sensor_perception): sizes in VIVID 2's 1920 x 1440 pixels, as Lite's
        ref = 1920 * 1440 / float(bgr.shape[0] * bgr.shape[1])
        self._seen[self.frame_id] = {pid: (r["u"], r["v"], r["visible_px"] * ref, r["contrast"] or 0.0)
                                     for pid, r in gt.items() if r["visible_px"] > 0}
        gimbal = None if g.is_default() else g.record()
        self.log("frames", {"t": t_ns, "frame_id": self.frame_id, "cam_pos": [round(float(x), 3) for x in cam_ned],
                            "yaw": round(d.yaw, 2), "tilt": round(g.tilt_deg, 2), "pan": round(g.pan_deg, 2),
                            "fov_deg": g.fov_deg, "gt": gt})
        self.last_photo = bgr
        if self.keep_photos:
            import cv2
            self.photos_jpeg[self.frame_id] = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        depth_out = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
        return Frame(t_ns, self.frame_id, bgr, cam_ned, q, g.fov_deg, depth=depth_out, gimbal=gimbal)

    def _ground_truth(self, bgr: np.ndarray, labels: np.ndarray) -> Dict[str, Dict[str, Any]]:
        from vivid2.sim.segmentation import MIN_CONTRAST, contrast, min_visible_px

        out = {}
        h, w = labels.shape
        min_px = min_visible_px(w, h)
        labelled = labels > 0
        for pid, lab in self.scene["labels"].items():
            mask = labels == lab
            px = int(mask.sum())
            rec: Dict[str, Any] = {"visible_px": px, "contrast": None, "visible": False}
            if px:
                ys, xs = np.nonzero(mask)
                box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                c = contrast(bgr, mask, box, labelled & ~mask)
                rec.update({"bbox_vis": box, "u": round(float(xs.mean()), 1), "v": round(float(ys.mean()), 1),
                            "contrast": None if c is None else round(c, 2),
                            "visible": px >= min_px and (c is None or c >= MIN_CONTRAST)})
            out[pid] = rec
        return out

    def close(self) -> None:
        """Shut Gazebo down (also done when the next GzWorld opens: one at a time per Python process)."""
        self.sim.close()

    def __enter__(self) -> "GzWorld":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- viewing and saving -------------------------------------------------------------------------------------------
    def show(self, wait_ms: int = 1) -> None:
        """The last photo in a window (where there is a display)."""
        import cv2

        if self.last_photo is not None:
            img = self.last_photo
            scale = 960.0 / img.shape[1]
            cv2.imshow("VIVID 2 Gz", cv2.resize(img, None, fx=scale, fy=scale))
            cv2.waitKey(wait_ms)

    def save_run(self, out_dir: Any) -> Path:
        """The run's logs as JSON lines (frames with their ground truth, events, reports), the track and the
        result."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for stream, recs in self.logs.items():
            (out / f"{stream}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        (out / "trajectory.jsonl").write_text(
            "".join(json.dumps({"t": t, "ned": [n, e, d], "yaw": y}) + "\n" for t, n, e, d, y in self.flight.track),
            encoding="utf-8")
        (out / "result.json").write_text(json.dumps(self.result(), indent=1), encoding="utf-8")
        if self.photos_jpeg:
            (out / "photos").mkdir(exist_ok=True)
            for fid, data in self.photos_jpeg.items():
                (out / "photos" / f"{fid:05d}.jpg").write_bytes(data)
        (out / "meta.json").write_text(json.dumps({"mission": self.lite.public_dict(), "scene": {
            k: v for k, v in self.scene.items() if k not in ("cameras",)}, "simulator": "vivid2-gz"}, indent=1),
            encoding="utf-8")
        return out
