"""VIVID 2 Lite: a light search-mission simulator that scores flight plans without Unreal.

One file, numpy only, no other VIVID 2 imports: the Kaggle scoring notebook embeds it verbatim, and students
run the very same code on their own computers. Coordinates follow VIVID 2: NED metres (north, east, down) from
the mission origin; a plan gives heights as ``alt`` = metres above the home ground (up is positive).

A mission is flown in four parts:

1. **Plan** (``parse_plan``): controller gains plus waypoints (``wp``) or time-stamped setpoints (``sp``).
2. **Flight** (``fly``): a 50 Hz quadrotor model (tilt-limited thrust, a first-order attitude lag, drag and
   gusts) under a cascaded position-P / velocity-PID controller tracks the plan. The flown path, not the plan,
   is checked against the ground, the tree tops and any hovering helicopter (``Aircraft``).
3. **Photos**: the gimballed payload camera takes a photo every ``Camera.period_s``. The sensor model
   (``photo_visibility``) predicts each person's visible pixels (size from range and pose, light through the
   tree crowns along the line of sight) and contrast (fog); VIVID 2's own rule says *visible* at
   >= 80 px (1920x1440) and contrast >= 6.
4. **Score** (``mission_score``): a person is found at the second photo that shows them visible.

Mission score (0-100) = 100 x mean over people of found x (1 - 0.5 t_found / time_limit), halved after a
crash (the flight ends there), minus penalties per second in a no-fly area below its ceiling, outside the
geofence, or above the height ceiling.
"""
from __future__ import annotations

import base64
import io
import json
import lzma
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LITE_VERSION = "0.2.1"  # 0.2: hovering helicopters (Mission.aircraft); 0.2.1: no waypoint lock-up, comments to line end
G = 9.81
DT = 0.02  # s, simulation step (50 Hz)

# Scoring
TIME_WEIGHT = 0.5  # a person found at the time limit is worth 1 - TIME_WEIGHT
CRASH_FACTOR = 0.5
NO_FLY_PENALTY_PER_S = 2.0
GEOFENCE_PENALTY_PER_S = 1.0
CEILING_PENALTY_PER_S = 1.0
PHOTOS_TO_FIND = 2

# Plans
MAX_POINTS = 5000
SPEED_RANGE = (0.5, 15.0)  # m/s, waypoint speeds
ALT_RANGE = (-100.0, 600.0)  # m above the home ground
MIN_SETPOINT_GAP_S = 0.2  # at most 5 setpoints per second


class PlanError(ValueError):
    """A plan the simulator cannot fly; the message says which entry and why."""


# ----------------------------------------------------------------------------------------------------------
# Vehicle, controller, camera


@dataclass
class Gains:
    """Cascaded controller: v_cmd = v_ff + kp_pos e_p;  a_cmd = a_ff + kp_vel e_v + ki_vel int(e_v) + kd_vel de_v/dt."""
    kp_pos: float = 1.0
    kp_vel: float = 2.0
    ki_vel: float = 0.2
    kd_vel: float = 0.0

    BOUNDS = {"kp_pos": (0.2, 4.0), "kp_vel": (0.5, 8.0), "ki_vel": (0.0, 4.0), "kd_vel": (0.0, 0.5)}

    def check(self) -> None:
        for k, (lo, hi) in self.BOUNDS.items():
            v = getattr(self, k)
            if not (math.isfinite(v) and lo <= v <= hi):
                raise PlanError(f"gains: {k} = {v:g} is outside [{lo:g}, {hi:g}]")


@dataclass
class Airframe:
    max_tilt_deg: float = 35.0
    thrust_to_weight: float = 2.0
    tau_att_s: float = 0.15  # thrust direction follows the command with this lag
    drag_per_s: float = 0.3  # linear drag against the air (wind included)
    v_max_h: float = 15.0  # m/s, the controller's own limits
    v_max_up: float = 5.0
    v_max_down: float = 3.0
    yaw_rate_dps: float = 90.0
    radius_m: float = 0.5  # closer than this to the ground or a tree top is a crash
    integ_limit: float = 3.0  # m/s, anti-windup clamp of the velocity integrator
    d_filter_s: float = 0.05  # low-pass on the derivative term


@dataclass
class Camera:
    width: int = 1920
    height: int = 1440
    fov_deg: float = 80.0  # horizontal
    period_s: float = 1.0
    slew_dps: float = 60.0
    tilt_range: Tuple[float, float] = (-90.0, 10.0)  # -90 straight down
    pan_range: Tuple[float, float] = (-180.0, 180.0)  # relative to the drone's heading, + to the right

    @property
    def focal_px(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.fov_deg) / 2.0)

    @property
    def min_visible_px(self) -> float:  # VIVID 2: 80 px at 1920x1440, scaled with image area
        return 80.0 * self.width * self.height / (1920.0 * 1440.0)


# ----------------------------------------------------------------------------------------------------------
# Map rasters


@dataclass
class Rasters:
    """Ground (DTM) and top surface (DSM: tree tops, rocks, roofs) as NED down, metres, on one grid.

    Node [i, j] is at north = n0 + i cell, east = e0 + j cell. ``top_down <= ground_down`` (up is negative).
    """
    ground_down: np.ndarray
    top_down: np.ndarray
    n0: float
    e0: float
    cell_m: float = 1.0
    name: str = ""

    def __post_init__(self):
        self.ground_down = np.asarray(self.ground_down, np.float32)
        self.top_down = np.minimum(np.asarray(self.top_down, np.float32), self.ground_down)
        self._min_top = float(np.nanmin(self.top_down))

    def _ij(self, n, e):
        nn, ne = self.ground_down.shape
        i = np.clip(np.rint((np.asarray(n, float) - self.n0) / self.cell_m), 0, nn - 1).astype(int)
        j = np.clip(np.rint((np.asarray(e, float) - self.e0) / self.cell_m), 0, ne - 1).astype(int)
        return i, j

    def ground(self, n, e) -> np.ndarray:
        """Ground down at (n, e), bilinear."""
        n, e = np.asarray(n, float), np.asarray(e, float)
        d = self.ground_down
        nn, ne = d.shape
        fi = np.clip((n - self.n0) / self.cell_m, 0, nn - 1)
        fj = np.clip((e - self.e0) / self.cell_m, 0, ne - 1)
        i0 = np.minimum(fi.astype(int), nn - 2).clip(0)
        j0 = np.minimum(fj.astype(int), ne - 2).clip(0)
        di, dj = fi - i0, fj - j0
        i1, j1 = np.minimum(i0 + 1, nn - 1), np.minimum(j0 + 1, ne - 1)
        return ((1 - di) * (1 - dj) * d[i0, j0] + di * (1 - dj) * d[i1, j0]
                + (1 - di) * dj * d[i0, j1] + di * dj * d[i1, j1])

    def top(self, n, e) -> np.ndarray:
        """Top surface down at (n, e): the nearest cell (trees are not smooth)."""
        i, j = self._ij(n, e)
        return self.top_down[i, j]

    def top_near(self, n: float, e: float, r: float) -> float:
        """Highest top surface (smallest down) within a square of half-width r around (n, e)."""
        i0, j0 = self._ij(n - r, e - r)
        i1, j1 = self._ij(n + r, e + r)
        return float(self.top_down[int(i0):int(i1) + 1, int(j0):int(j1) + 1].min())

    # -- files ------------------------------------------------------------------------------------------
    def to_npz_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, ground_down=self.ground_down, top_down=self.top_down, n0=self.n0, e0=self.e0,
                            cell_m=self.cell_m, name=self.name)
        return buf.getvalue()

    @classmethod
    def from_npz_bytes(cls, data: bytes) -> "Rasters":
        z = np.load(io.BytesIO(data), allow_pickle=False)
        return cls(z["ground_down"], z["top_down"], float(z["n0"]), float(z["e0"]), float(z["cell_m"]),
                   str(z["name"]))

    def save(self, path) -> None:
        with open(path, "wb") as f:
            f.write(self.to_npz_bytes())

    @classmethod
    def load(cls, path) -> "Rasters":
        with open(path, "rb") as f:
            return cls.from_npz_bytes(f.read())

    def to_b64(self) -> str:
        """Compact text form for embedding in a notebook: the ground in centimetres as second differences and
        the height of the top surface over it in decimetres, each lzma-compressed, then base64."""
        g = np.rint(self.ground_down.astype(np.float64) * 100).astype(np.int32)
        g2 = np.diff(np.diff(g, axis=1, prepend=0), axis=0, prepend=0).astype(np.int32)
        h = np.rint((self.ground_down.astype(np.float64) - self.top_down) * 10).clip(0, 32767).astype(np.int16)
        head = json.dumps({"v": 2, "shape": list(g.shape), "n0": self.n0, "e0": self.e0, "cell_m": self.cell_m,
                           "name": self.name}).encode()
        a, b = lzma.compress(g2.tobytes()), lzma.compress(h.tobytes())
        raw = len(head).to_bytes(4, "little") + head + len(a).to_bytes(4, "little") + a + b
        return base64.b64encode(raw).decode("ascii")

    @classmethod
    def from_b64(cls, text: str) -> "Rasters":
        raw = base64.b64decode(text)
        k = int.from_bytes(raw[:4], "little")
        head = json.loads(raw[4:4 + k])
        la = int.from_bytes(raw[4 + k:8 + k], "little")
        shape = head["shape"]
        g2 = np.frombuffer(lzma.decompress(raw[8 + k:8 + k + la]), np.int32).reshape(shape)
        h = np.frombuffer(lzma.decompress(raw[8 + k + la:]), np.int16).reshape(shape)
        g = np.cumsum(np.cumsum(g2.astype(np.int64), axis=0), axis=1) / 100.0
        return cls(g, g - h / 10.0, head["n0"], head["e0"], head["cell_m"], head["name"])


# ----------------------------------------------------------------------------------------------------------
# People and the sensor model

POSES = ("standing", "crouching", "sitting", "lying", "waving")


def pose_class(asset_or_pose: str) -> str:
    """VIVID 2 hiker asset (``VIVID2_Hiker_<Outfit>_<Pose>``) or pose name -> one of POSES."""
    p = asset_or_pose.rsplit("_", 1)[-1].lower()
    if p.startswith("lying") or p in ("unconscious", "lying"):
        return "lying"
    if p.startswith("waving"):
        return "waving"
    if p in POSES:
        return p
    raise ValueError(f"unknown pose {asset_or_pose!r}")


@dataclass
class SensorParams:
    """Calibrated on VIVID 2 photos with ground truth (tools/lite_calibrate.py, 2026-12-09, four maps: on
    held-out runs 86% of photos and 97% of who-was-found agree with VIVID 2)."""
    # projected area seen from straight above / from the side (m^2) and the body's centre height (m)
    area_top: Dict[str, float] = field(default_factory=lambda: {
        "standing": 0.115, "crouching": 0.18, "sitting": 0.252, "lying": 0.462, "waving": 0.149})
    area_side: Dict[str, float] = field(default_factory=lambda: {
        "standing": 1.054, "crouching": 1.045, "sitting": 1.05, "lying": 0.89, "waving": 0.977})
    centre_m: Dict[str, float] = field(default_factory=lambda: {
        "standing": 0.9, "crouching": 0.5, "sitting": 0.5, "lying": 0.2, "waving": 0.9})
    canopy_mu: float = 0.06  # 1/m: light through tree crowns falls as exp(-mu x path length inside them)
    # the same for a map whose trees differ (by Rasters.name): thin crowns on bare trunks let more through
    canopy_mu_map: Dict[str, float] = field(default_factory=lambda: {
        "ForestFire": 0.08, "ForestTaiwan": 0.0, "Landslide": 0.06})
    min_canopy_m: float = 1.0  # surface this little above the ground is not canopy (grass, the person)
    skip_near_m: float = 1.0  # the ray's first metre from the person is not checked (own body, ground snags)
    step_m: float = 0.5
    max_contrast: float = 60.0

    def mu(self, map_name: str) -> float:
        """The canopy extinction (1/m) on a map."""
        return float(self.canopy_mu_map.get(map_name, self.canopy_mu))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SensorParams":
        return cls(**d)


@dataclass
class Person:
    """A missing person (hidden in competition missions). ``contrast`` = colour difference (CIELAB Delta E)
    against the ground around them in clear air; fog lowers it with range."""
    id: str
    n: float
    e: float
    pose: str
    contrast: float = 25.0
    down: Optional[float] = None  # ground (or roof) under them; None = the map's ground

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def rot_cam(yaw_deg: float, tilt_deg: float) -> np.ndarray:
    """Camera axes in NED (columns: forward x, right y, down z) for a camera at heading ``yaw`` (0 north)
    pitched ``tilt`` (-90 straight down)."""
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return rz @ ry


def canopy_path_m(rasters: Rasters, p: np.ndarray, c: np.ndarray, params: SensorParams) -> float:
    """Metres of the line of sight from a person (p) to the camera (c) that pass through tree crowns
    (or anything else that stands >= min_canopy_m above the ground)."""
    d = c - p
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        return 0.0
    u = d / length
    if u[2] < -1e-6:  # the ray climbs: stop once it is above every tree top
        s_top = (rasters._min_top - p[2]) / u[2]
        s_end = min(length, s_top)
    else:
        s_end = length
    if s_end <= params.skip_near_m:
        return 0.0
    s = np.arange(params.skip_near_m, s_end, params.step_m)
    pts = p[None, :] + s[:, None] * u[None, :]
    i, j = rasters._ij(pts[:, 0], pts[:, 1])
    top = rasters.top_down[i, j]
    ground = rasters.ground_down[i, j]
    inside = (pts[:, 2] > top) & (pts[:, 2] < ground) & (ground - top >= params.min_canopy_m)
    return float(inside.sum()) * params.step_m


def photo_visibility(cam_pos: Sequence[float], yaw_deg: float, tilt_deg: float, people: Sequence[Person],
                     people_pts: np.ndarray, rasters: Rasters, camera: Camera, params: SensorParams,
                     fog_per_m: float) -> List[Optional[Tuple[float, float]]]:
    """Per person: None when outside the photo, else (visible_px, contrast)."""
    c = np.asarray(cam_pos, float)
    r = rot_cam(yaw_deg, tilt_deg)
    rel = people_pts - c[None, :]
    pc = rel @ r  # camera frame: x forward, y right, z down
    f = camera.focal_px
    out: List[Optional[Tuple[float, float]]] = []
    for k, person in enumerate(people):
        x, y, z = pc[k]
        if x <= 0.5:
            out.append(None)
            continue
        u = camera.width / 2.0 + f * y / x
        v = camera.height / 2.0 + f * z / x
        if not (0.0 <= u < camera.width and 0.0 <= v < camera.height):
            out.append(None)
            continue
        dist = float(np.linalg.norm(rel[k]))
        cos_a = max(0.0, min(1.0, rel[k][2] / dist))  # 1 = seen from straight above (the person is below: +down)
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        area = params.area_top[person.pose] * cos_a + params.area_side[person.pose] * sin_a
        px = area * (f / dist) ** 2
        if px >= 1.0:
            px *= math.exp(-params.mu(rasters.name) * canopy_path_m(rasters, people_pts[k], c, params))
        contrast = min(params.max_contrast, person.contrast) * math.exp(-fog_per_m * dist)
        out.append((px, contrast))
    return out


# ----------------------------------------------------------------------------------------------------------
# Missions


@dataclass
class NoFly:
    polygon_ne: List[List[float]]
    ceiling_agl_m: float = 1e9  # stay above this height over the ground inside the polygon

    def to_dict(self) -> Dict[str, Any]:
        return {"polygon_ne": self.polygon_ne, "ceiling_agl_m": self.ceiling_agl_m}


@dataclass
class Aircraft:
    """A helicopter hovering in place (VIVID 2: ``vivid2.hazards.aircraft``), inside a closed no-fly area.

    Its keep-out cylinder: ``radius_m`` around (n, e), from the bottom of its skids (``down``, NED) up
    ``height_m``. A drone that comes within its own radius of the cylinder has flown into it: a crash."""
    n: float
    e: float
    down: float
    radius_m: float = 8.6
    height_m: float = 4.1
    yaw_deg: float = 0.0
    asset: str = "VIVID2_Helicopter_01a"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def hit(self, n: float, e: float, d: float, margin: float) -> bool:
        return ((n - self.n) ** 2 + (e - self.e) ** 2 < (self.radius_m + margin) ** 2
                and self.down - self.height_m - margin < d < self.down + margin)


@dataclass
class Mission:
    id: str
    map: str
    area_ne: List[List[float]]  # search polygon
    home_ne: Tuple[float, float] = (0.0, 0.0)
    time_limit_s: float = 900.0
    n_people: int = 1
    no_fly: List[NoFly] = field(default_factory=list)
    aircraft: List[Aircraft] = field(default_factory=list)  # hovering helicopters, each in a closed no-fly area
    geofence_ne: Optional[List[List[float]]] = None  # where the drone may fly (default: the search area)
    geofence_margin_m: float = 20.0
    ceiling_agl_m: float = 120.0
    fog_per_m: float = 0.0  # contrast falls as exp(-fog_per_m x range)
    gust_mps: float = 1.0
    wind_ne: Tuple[float, float] = (0.0, 0.0)
    seed: int = 0  # gusts
    conditions: Dict[str, Any] = field(default_factory=dict)  # informational: time of day, fog, ...
    people: List[Person] = field(default_factory=list)  # hidden in competition missions

    def public_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k not in ("people", "seed")}
        d["no_fly"] = [z.to_dict() for z in self.no_fly]
        d["aircraft"] = [a.to_dict() for a in self.aircraft]
        return d

    def to_dict(self) -> Dict[str, Any]:
        d = self.public_dict()
        d["seed"] = self.seed
        d["people"] = [p.to_dict() for p in self.people]
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Mission":
        d = dict(d)
        d["no_fly"] = [NoFly(**z) for z in d.get("no_fly", [])]
        d["aircraft"] = [Aircraft(**a) for a in d.get("aircraft", [])]
        d["people"] = [Person(**p) for p in d.get("people", [])]
        d["home_ne"] = tuple(d.get("home_ne", (0.0, 0.0)))
        d["wind_ne"] = tuple(d.get("wind_ne", (0.0, 0.0)))
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})


def point_in_polygon(n: float, e: float, poly: Sequence[Sequence[float]]) -> bool:
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        ni, ei = poly[i]
        nj, ej = poly[j]
        if (ei > e) != (ej > e) and n < (nj - ni) * (e - ei) / (ej - ei + 1e-12) + ni:
            inside = not inside
        j = i
    return inside


def distance_to_polygon(n: float, e: float, poly: Sequence[Sequence[float]]) -> float:
    """0 inside, else the distance to the nearest edge (m)."""
    if point_in_polygon(n, e, poly):
        return 0.0
    best = float("inf")
    for i in range(len(poly)):
        a, b = np.asarray(poly[i - 1], float), np.asarray(poly[i], float)
        ab = b - a
        t = 0.0 if not ab.any() else max(0.0, min(1.0, float(np.dot([n, e] - a, ab) / np.dot(ab, ab))))
        best = min(best, float(np.hypot(*(a + t * ab - [n, e]))))
    return best


# ----------------------------------------------------------------------------------------------------------
# Plans


@dataclass
class Plan:
    gains: Gains
    kind: str  # "wp" or "sp"
    points: np.ndarray  # wp: (N, 6) n e alt speed tilt pan;  sp: (N, 9) t n e alt vn ve vup tilt pan
    has_vel: bool = False


def parse_plan(text: str) -> Plan:
    """Read a plan. Entries are separated by ';' or new lines; '#' starts a comment that runs to the end of the
    line (so on a one-line plan, everything after a '#' is ignored).

    ``gains KP_POS KP_VEL KI_VEL KD_VEL``      optional, once
    ``wp N E ALT SPEED [TILT [PAN]]``          fly to (N, E) at ALT m above home at SPEED m/s
    ``sp T N E ALT [VN VE VUP] [TILT PAN]``    be at (N, E, ALT) at T s (velocity feed-forward optional)

    A plan uses wp or sp entries, not both. TILT -90 (default) looks straight down; PAN is relative to the
    drone's heading (it faces where it flies). Camera angles apply from the entry's start onwards.
    """
    if not isinstance(text, str):
        raise PlanError("plan is not text")
    gains = Gains()
    seen_gains = False
    kind = None
    rows: List[List[float]] = []
    has_vel = None
    # a comment runs to the end of its line, ';' inside it included
    entries = [e.strip() for line in text.split("\n") for e in line.split("#", 1)[0].split(";")]
    for k, entry in enumerate(x for x in entries if x):
        tok = entry.split()
        key = tok[0].lower()
        try:
            vals = [float(t) for t in tok[1:]]
        except ValueError:
            raise PlanError(f"entry {k + 1} ({entry!r}): numbers expected after {tok[0]!r}") from None
        if any(not math.isfinite(v) for v in vals):
            raise PlanError(f"entry {k + 1} ({entry!r}): not a finite number")
        if key == "gains":
            if seen_gains:
                raise PlanError("gains given twice")
            if len(vals) != 4:
                raise PlanError(f"entry {k + 1}: gains needs 4 numbers (kp_pos kp_vel ki_vel kd_vel)")
            gains = Gains(*vals)
            gains.check()
            seen_gains = True
            continue
        if key not in ("wp", "sp"):
            raise PlanError(f"entry {k + 1} ({entry!r}): unknown keyword {tok[0]!r} (use gains, wp or sp)")
        if kind is not None and key != kind:
            raise PlanError(f"entry {k + 1}: a plan uses wp or sp entries, not both")
        kind = key
        if key == "wp":
            if len(vals) not in (4, 5, 6):
                raise PlanError(f"entry {k + 1} ({entry!r}): wp needs N E ALT SPEED [TILT [PAN]]")
            n, e, alt, speed = vals[:4]
            tilt = vals[4] if len(vals) > 4 else -90.0
            pan = vals[5] if len(vals) > 5 else 0.0
            if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
                raise PlanError(f"entry {k + 1}: speed {speed:g} outside [{SPEED_RANGE[0]:g}, {SPEED_RANGE[1]:g}] m/s")
            rows.append([n, e, alt, speed, tilt, pan])
        else:
            if len(vals) not in (4, 6, 7, 9):
                raise PlanError(f"entry {k + 1} ({entry!r}): sp needs T N E ALT [VN VE VUP] [TILT PAN]")
            vel = len(vals) in (7, 9)
            if has_vel is not None and vel != has_vel:
                raise PlanError(f"entry {k + 1}: give velocities in every sp entry or in none")
            has_vel = vel
            t, n, e, alt = vals[:4]
            vn, ve, vup = vals[4:7] if vel else (0.0, 0.0, 0.0)
            rest = vals[7:] if vel else vals[4:]
            tilt, pan = (rest[0], rest[1]) if rest else (-90.0, 0.0)
            rows.append([t, n, e, alt, vn, ve, vup, tilt, pan])
        alt_v = rows[-1][2] if key == "wp" else rows[-1][3]
        if not ALT_RANGE[0] <= alt_v <= ALT_RANGE[1]:
            raise PlanError(f"entry {k + 1}: alt {alt_v:g} outside [{ALT_RANGE[0]:g}, {ALT_RANGE[1]:g}] m")
        tilt_v, pan_v = rows[-1][-2], rows[-1][-1]
        if not -90.0 <= tilt_v <= 10.0 or not -180.0 <= pan_v <= 180.0:
            raise PlanError(f"entry {k + 1}: camera tilt must be in [-90, 10] and pan in [-180, 180] degrees")
        if len(rows) > MAX_POINTS:
            raise PlanError(f"more than {MAX_POINTS} wp/sp entries")
    if kind is None:
        raise PlanError("the plan has no wp or sp entries")
    pts = np.asarray(rows, float)
    if kind == "sp":
        t = pts[:, 0]
        if t[0] < 0:
            raise PlanError("sp times must start at 0 s or later")
        gaps = np.diff(t)
        if len(gaps) and gaps.min() < MIN_SETPOINT_GAP_S - 1e-9:
            k = int(np.argmin(gaps)) + 2
            raise PlanError(f"entry {k}: sp times must increase by at least {MIN_SETPOINT_GAP_S:g} s")
    return Plan(gains, kind, pts, bool(has_vel))


def format_plan(gains: Optional[Gains], kind: str, points: Sequence[Sequence[float]], decimals: int = 2) -> str:
    """The inverse of parse_plan (one line per entry joined by '; ')."""
    out = []
    if gains is not None:
        out.append("gains " + " ".join(f"{v:g}" for v in (gains.kp_pos, gains.kp_vel, gains.ki_vel, gains.kd_vel)))
    for p in points:
        out.append(kind + " " + " ".join(f"{float(v):.{decimals}f}".rstrip("0").rstrip(".") for v in p))
    return "; ".join(out)


# ----------------------------------------------------------------------------------------------------------
# Flight


class Gusts:
    """Deterministic gusts: a mean wind plus a few sine waves per axis (periods 4-25 s)."""

    def __init__(self, mean_ne: Sequence[float], amp_mps: float, seed: int):
        rs = np.random.RandomState(seed & 0x7FFFFFFF)
        self.mean = (float(mean_ne[0]), float(mean_ne[1]), 0.0)
        self.waves = []
        for axis, scale in ((0, 1.0), (1, 1.0), (2, 0.3)):
            w = rs.uniform(0.5, 1.0, 3)
            w = w / w.sum() * amp_mps * scale
            per = rs.uniform(4.0, 25.0, 3)
            ph = rs.uniform(0, 2 * math.pi, 3)
            self.waves.append([(float(a), 2 * math.pi / float(p), float(f)) for a, p, f in zip(w, per, ph)])

    def at(self, t: float) -> Tuple[float, float, float]:
        return tuple(self.mean[k] + sum(a * math.sin(w * t + f) for a, w, f in self.waves[k]) for k in range(3))


class Drone:
    """Point-mass quadrotor with a lagged, tilt- and thrust-limited thrust vector under a cascaded controller."""

    def __init__(self, pos: Sequence[float], gains: Gains, airframe: Airframe, gusts: Gusts):
        self.p = [float(x) for x in pos]
        self.v = [0.0, 0.0, 0.0]
        self.f = [0.0, 0.0, -G]  # specific thrust (m/s^2, NED), hovering
        self.yaw = 0.0
        self.yaw_hold: Optional[float] = None
        self.gains, self.af, self.gusts = gains, airframe, gusts
        self.integ = [0.0, 0.0, 0.0]
        self.prev_e = None
        self.dterm = [0.0, 0.0, 0.0]
        self.tilt_max = math.tan(math.radians(airframe.max_tilt_deg))
        self.f_max = airframe.thrust_to_weight * G

    def step(self, t: float, p_ref, v_ff, a_ff, dt: float = DT) -> None:
        g, af = self.gains, self.af
        p, v = self.p, self.v
        # position loop -> velocity command (with limits)
        vc = [v_ff[k] + g.kp_pos * (p_ref[k] - p[k]) for k in range(3)]
        h = math.hypot(vc[0], vc[1])
        if h > af.v_max_h:
            vc[0], vc[1] = vc[0] * af.v_max_h / h, vc[1] * af.v_max_h / h
        vc[2] = max(-af.v_max_up, min(af.v_max_down, vc[2]))
        # velocity loop (PID with anti-windup and a filtered derivative)
        e = [vc[k] - v[k] for k in range(3)]
        if self.prev_e is None:
            self.prev_e = e
        alpha = dt / (af.d_filter_s + dt)
        a = [0.0, 0.0, 0.0]
        for k in range(3):
            self.integ[k] = max(-af.integ_limit, min(af.integ_limit, self.integ[k] + e[k] * dt))
            self.dterm[k] += alpha * ((e[k] - self.prev_e[k]) / dt - self.dterm[k])
            a[k] = a_ff[k] + g.kp_vel * e[k] + g.ki_vel * self.integ[k] + g.kd_vel * self.dterm[k]
        self.prev_e = e
        # desired specific thrust f = a - g, limited: thrust in [0.1 g, f_max], tilt <= max, vertical first
        fz = min(-0.1 * G, a[2] - G)
        fz = max(fz, -self.f_max)
        fh = [a[0], a[1]]
        hmax = min(-fz * self.tilt_max, math.sqrt(max(0.0, self.f_max ** 2 - fz * fz)))
        hn = math.hypot(fh[0], fh[1])
        if hn > hmax:
            fh = [fh[0] * hmax / hn, fh[1] * hmax / hn]
        fd = (fh[0], fh[1], fz)
        # attitude lag
        beta = dt / (af.tau_att_s + dt)
        f = self.f
        for k in range(3):
            f[k] += beta * (fd[k] - f[k])
        # dynamics
        w = self.gusts.at(t)
        for k in range(3):
            acc = f[k] + (G if k == 2 else 0.0) - af.drag_per_s * (v[k] - w[k])
            v[k] += acc * dt
            p[k] += v[k] * dt
        # heading: a held heading (vivid2.lite.context), else face the direction of travel when moving
        sp = math.hypot(v[0], v[1])
        if self.yaw_hold is not None or sp > 1.0:
            want = self.yaw_hold if self.yaw_hold is not None else math.degrees(math.atan2(v[1], v[0]))
            d = (want - self.yaw + 180.0) % 360.0 - 180.0
            lim = af.yaw_rate_dps * dt
            self.yaw = (self.yaw + max(-lim, min(lim, d)) + 180.0) % 360.0 - 180.0


class WaypointFollower:
    """A carrot that moves along the waypoint polyline at each leg's speed and waits when the drone lags."""

    def __init__(self, start: Sequence[float], pts: np.ndarray, home_down: float):
        self.nodes = [np.asarray(start, float)]
        self.speed, self.cam = [], []
        for n, e, alt, speed, tilt, pan in pts:
            self.nodes.append(np.array([n, e, home_down - alt]))
            self.speed.append(speed)
            self.cam.append((tilt, pan))
        self.leg = 0
        self.s = 0.0  # distance along the current leg
        self.ref = self.nodes[0].copy()

    def done(self, p, v) -> bool:
        return self.leg >= len(self.speed) and math.dist(p, self.nodes[-1]) < 1.0 and math.hypot(*v) < 0.5

    def camera(self) -> Tuple[float, float]:
        return self.cam[min(self.leg, len(self.cam) - 1)]

    def update(self, p, dt: float):
        zero = (0.0, 0.0, 0.0)
        if self.leg >= len(self.speed):
            return self.nodes[-1], zero, zero
        speed = self.speed[self.leg]
        lead_max = 2.0 + 0.6 * speed
        # The carrot waits while the drone lags more than lead_max behind it (a climb, a slow turn), but not when
        # the drone is ahead of it along the leg (within 60 degrees of straight ahead), as after overshooting a
        # corner: there the feed-forward and the position loop balance at speed / kp_pos ahead of a waiting
        # carrot, and the drone would hover until the time limit (before Lite 0.2.1, at kp_pos 1 above ~8 m/s).
        d = np.subtract(p, self.ref)
        dist = float(np.linalg.norm(d))
        leg = self.nodes[self.leg + 1] - self.nodes[self.leg]
        length = float(np.linalg.norm(leg))
        ahead = length > 0 and float(np.dot(d, leg)) / length > 0.5 * dist
        if dist < lead_max or ahead:
            self.s += speed * dt
        while self.leg < len(self.speed):
            a, b = self.nodes[self.leg], self.nodes[self.leg + 1]
            length = float(np.linalg.norm(b - a))
            if self.s < length:
                u = (b - a) / length
                self.ref = a + u * self.s
                v = u * self.speed[self.leg]
                return self.ref, (v[0], v[1], v[2]), zero
            self.s -= length
            self.leg += 1
            if self.leg < len(self.speed):
                # carry the extra distance into the next leg at that leg's speed
                self.s *= self.speed[self.leg] / max(speed, 1e-6)
        self.ref = self.nodes[-1]
        return self.ref, zero, zero


class SetpointFollower:
    """Linear interpolation between time-stamped setpoints, with velocity (given or from differences) and
    acceleration feed-forward."""

    def __init__(self, start: Sequence[float], pts: np.ndarray, has_vel: bool, home_down: float):
        self.t = pts[:, 0]
        self.p = np.column_stack([pts[:, 1], pts[:, 2], home_down - pts[:, 3]])
        if has_vel:
            self.v = np.column_stack([pts[:, 4], pts[:, 5], -pts[:, 6]])
        else:
            self.v = np.zeros_like(self.p)
            if len(self.t) > 1:
                dv = np.diff(self.p, axis=0) / np.diff(self.t)[:, None]
                self.v[:-1] = dv
        self.cam = [(r[7], r[8]) for r in pts]
        self.start = np.asarray(start, float)
        self.has_vel = has_vel
        self.k = 0

    def done(self, t: float, p, v) -> bool:
        return t > self.t[-1] + 1.0 and math.dist(p, self.p[-1]) < 1.0 and math.hypot(*v) < 0.5

    def camera(self) -> Tuple[float, float]:
        return self.cam[max(0, self.k)]

    def ref_at(self, t: float):
        zero = (0.0, 0.0, 0.0)
        if t < self.t[0]:  # before the first setpoint: move there in a straight line, arriving on time
            frac = t / self.t[0] if self.t[0] > 0 else 1.0
            p = self.start + (self.p[0] - self.start) * frac
            v = (self.p[0] - self.start) / self.t[0] if self.t[0] > 0 else np.zeros(3)
            return p, tuple(v), zero
        if t >= self.t[-1]:
            self.k = len(self.t) - 1
            return self.p[-1], zero, zero
        while self.k + 1 < len(self.t) and self.t[self.k + 1] <= t:
            self.k += 1
        k = self.k
        h = self.t[k + 1] - self.t[k]
        x = (t - self.t[k]) / h
        p = self.p[k] + (self.p[k + 1] - self.p[k]) * x
        if self.has_vel:
            v = self.v[k] + (self.v[k + 1] - self.v[k]) * x
            a = (self.v[k + 1] - self.v[k]) / h
            return p, tuple(v), tuple(a)
        return p, tuple(self.v[k]), zero


@dataclass
class FlightResult:
    mission_id: str
    end_reason: str  # plan_done | time_limit | crash
    t_end: float
    crash: Optional[Dict[str, Any]]
    track: np.ndarray  # (N, 5) t n e down yaw, every 0.1 s
    photos: List[Dict[str, Any]]  # t, pos, yaw, tilt, pan, seen {person_id: [px, contrast]}
    found: Dict[str, float]  # person id -> time found
    no_fly_s: float
    geofence_s: float
    ceiling_s: float
    min_clearance_m: float

    def summary(self) -> Dict[str, Any]:
        return {"mission_id": self.mission_id, "end_reason": self.end_reason, "t_end": round(float(self.t_end), 2),
                "crash": self.crash, "photos": len(self.photos), "found": dict(self.found),
                "no_fly_s": round(float(self.no_fly_s), 2), "geofence_s": round(float(self.geofence_s), 2),
                "ceiling_s": round(float(self.ceiling_s), 2),
                "min_clearance_m": round(float(self.min_clearance_m), 2)}


def start_position(mission: Mission, rasters: Rasters) -> Tuple[float, float, float]:
    """The drone starts hovering 1 m above the home pad."""
    n, e = mission.home_ne
    return (float(n), float(e), float(rasters.ground(n, e)) - 1.0)


class Flight:
    """One drone in a mission, step by step: dynamics, the camera gimbal, airspace time, crash check and photos.

    ``fly`` drives it from a plan; ``vivid2.lite.context`` drives it from a VIVID 2 agent. ``step`` moves one
    time step DT towards a reference (and returns False on a crash); ``photo`` takes a photo where the drone is.
    """

    def __init__(self, mission: Mission, rasters: Rasters, gains: Gains, params: Optional[SensorParams] = None,
                 camera: Optional[Camera] = None, airframe: Optional[Airframe] = None, with_people: bool = True):
        self.mission, self.rasters = mission, rasters
        self.params = params or SensorParams()
        self.camera = camera or Camera()
        self.af = airframe or Airframe()
        self.start = start_position(mission, rasters)
        self.home_down = float(rasters.ground(*mission.home_ne))
        self.drone = Drone(self.start, gains, self.af, Gusts(mission.wind_ne, mission.gust_mps, mission.seed))
        self.people = list(mission.people) if with_people else []
        self.people_pts = np.array([[pp.n, pp.e, (pp.down if pp.down is not None else float(rasters.ground(pp.n, pp.e)))
                                     - self.params.centre_m[pp.pose]] for pp in self.people], float).reshape(-1, 3)
        self.fence = mission.geofence_ne or mission.area_ne
        self.tilt, self.pan = -90.0, 0.0
        self.track: List[Tuple[float, float, float, float, float]] = []
        self.photos: List[Dict[str, Any]] = []
        self.seen_count: Dict[str, int] = {}
        self.found: Dict[str, float] = {}
        self.no_fly_s = self.geofence_s = self.ceiling_s = 0.0
        self.min_clear = float("inf")
        self.crash: Optional[Dict[str, Any]] = None
        self.k = 0  # steps taken
        self.t = 0.0
        self._track_every = int(round(0.1 / DT))
        self._slew = self.camera.slew_dps * DT

    def step(self, ref, vff, aff, cam_want: Tuple[float, float]) -> bool:
        """One time step; False when the drone crashed (and the flight is over)."""
        self.k += 1
        t = self.t = self.k * DT
        mission, rasters, af, drone = self.mission, self.rasters, self.af, self.drone
        drone.step(t, ref, vff, aff)
        self.tilt += max(-self._slew, min(self._slew, cam_want[0] - self.tilt))
        self.pan += max(-self._slew, min(self._slew, cam_want[1] - self.pan))
        n, e, d = drone.p
        top = rasters.top_near(n, e, af.radius_m)
        clear = top - d
        self.min_clear = min(self.min_clear, clear)
        ground = float(rasters.ground(n, e))
        agl = ground - d
        if mission.no_fly and any(point_in_polygon(n, e, z.polygon_ne) and agl < z.ceiling_agl_m for z in mission.no_fly):
            self.no_fly_s += DT
        if distance_to_polygon(n, e, self.fence) > mission.geofence_margin_m:
            self.geofence_s += DT
        if agl > mission.ceiling_agl_m:
            self.ceiling_s += DT
        if self.k % self._track_every == 0:
            self.track.append((t, n, e, d, drone.yaw))
        if clear < af.radius_m:
            self.crash = {"t": round(t, 2), "ne": [round(float(n), 2), round(float(e), 2)], "down": round(float(d), 2),
                          "what": "ground" if ground - d < af.radius_m + 0.01 else "tree or obstacle"}
            return False
        for a in mission.aircraft:
            if a.hit(n, e, d, af.radius_m):
                self.crash = {"t": round(t, 2), "ne": [round(float(n), 2), round(float(e), 2)],
                              "down": round(float(d), 2), "what": "helicopter"}
                return False
        return True

    def photo(self) -> Dict[str, Any]:
        """A photo from where the drone is: who the sensor model says it shows ({person: [px, contrast]})."""
        n, e, d = self.drone.p
        ph = {"t": round(self.t, 2), "pos": [round(float(n), 2), round(float(e), 2), round(float(d), 2)],
              "yaw": round(self.drone.yaw, 2), "tilt": round(self.tilt, 2), "pan": round(self.pan, 2), "seen": {}}
        if self.people:
            vis = photo_visibility(self.drone.p, self.drone.yaw + self.pan, self.tilt, self.people, self.people_pts,
                                   self.rasters, self.camera, self.params, self.mission.fog_per_m)
            for person, r in zip(self.people, vis):
                if r is None:
                    continue
                ph["seen"][person.id] = [round(r[0], 1), round(r[1], 2)]
                if r[0] >= self.camera.min_visible_px and r[1] >= 6.0 and person.id not in self.found:
                    self.seen_count[person.id] = self.seen_count.get(person.id, 0) + 1
                    if self.seen_count[person.id] >= PHOTOS_TO_FIND:
                        self.found[person.id] = round(self.t, 2)
        self.photos.append(ph)
        return ph

    def result(self, end_reason: str) -> FlightResult:
        return FlightResult(self.mission.id, "crash" if self.crash else end_reason, self.t, self.crash,
                            np.asarray(self.track, float).reshape(-1, 5), self.photos, self.found, self.no_fly_s,
                            self.geofence_s, self.ceiling_s, self.min_clear)


def fly(mission: Mission, plan, rasters: Rasters, params: Optional[SensorParams] = None,
        camera: Optional[Camera] = None, airframe: Optional[Airframe] = None, with_people: bool = True) -> FlightResult:
    """Fly a plan (text or Plan) and take the photos. ``with_people`` False skips the sensor model."""
    if isinstance(plan, str):
        plan = parse_plan(plan)
    fl = Flight(mission, rasters, plan.gains, params, camera, airframe, with_people)
    if plan.kind == "wp":
        follower = WaypointFollower(fl.start, plan.points, fl.home_down)
    else:
        follower = SetpointFollower(fl.start, plan.points, plan.has_vel, fl.home_down)
    end_reason = "time_limit"
    n_steps = int(round(mission.time_limit_s / DT))
    photo_every = int(round(fl.camera.period_s / DT))
    for step in range(1, n_steps + 1):
        t = step * DT
        if plan.kind == "wp":
            ref, vff, aff = follower.update(fl.drone.p, DT)
        else:
            ref, vff, aff = follower.ref_at(t)
        if not fl.step(ref, vff, aff, follower.camera()):
            break
        if step % photo_every == 0:
            fl.photo()
        p, v = fl.drone.p, fl.drone.v
        if follower.done(p, v) if plan.kind == "wp" else follower.done(t, p, v):
            end_reason = "plan_done"
            break
    return fl.result(end_reason)


def mission_score(mission: Mission, result: FlightResult) -> Dict[str, Any]:
    """Mission score 0-100 and its parts."""
    n = max(1, len(mission.people))
    people_part = sum(1.0 - TIME_WEIGHT * min(1.0, result.found[p.id] / mission.time_limit_s)
                      for p in mission.people if p.id in result.found) / n
    s = 100.0 * people_part
    if result.crash:
        s *= CRASH_FACTOR
    penalty = (NO_FLY_PENALTY_PER_S * result.no_fly_s + GEOFENCE_PENALTY_PER_S * result.geofence_s
               + CEILING_PENALTY_PER_S * result.ceiling_s)
    total = max(0.0, s - penalty)
    return {"score": round(total, 4), "people": round(100 * people_part, 2), "found": len(result.found),
            "of": len(mission.people), "crashed": bool(result.crash), "penalty": round(penalty, 2),
            "end_reason": result.end_reason}


def evaluate(mission: Mission, plan_text: str, rasters: Rasters, params: Optional[SensorParams] = None) -> Dict[str, Any]:
    """Score one plan; an unreadable plan scores 0 with the reason."""
    try:
        plan = parse_plan(plan_text)
    except PlanError as exc:
        return {"score": 0.0, "error": str(exc)}
    res = fly(mission, plan, rasters, params)
    return {**mission_score(mission, res), **{"flight": res.summary()}}
