"""Search missions for VIVID 2 Lite: areas, a probability prior, hidden people that can be found, conditions.

A mission gives the student what a search team would know (the area, the home pad, no-fly areas, how many
people are missing, a probability map of where they may be, the time of day and fog) and hides where the people
are. People are drawn from the prior itself, so a good prior is worth following, and only where some camera
position above the trees sees them (``findable``), so every person can be found.

A mission's no-fly areas are closed at every height and nobody missing is inside one: its prior is zero there.
Each is a helicopter's corridor, and the helicopter hovers in it (``place_helicopter``): a drone that flies into
it crashes. Everywhere else the drone may fly as low as the search needs (down into clearings,
along trails, between the crowns); only the ground and the trees stop it, and Lite's height ceiling is the only
height rule.

The map knowledge (home pads, candidate areas, features the priors use) comes from VIVID 2's maps:
the damage ground truth (landslide debris and scar, avalanche deposit, burnt forest), roads and buildings,
and the ForestTaiwan trail.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.hazards.aircraft import HELICOPTERS, MIN_TARGET_AIRCRAFT_DISTANCE_M
from vivid2.lite.core import (Aircraft, Camera, Mission, NoFly, Person, Rasters, SensorParams, distance_to_polygon,
                              photo_visibility, point_in_polygon, pose_class)

ROOT = Path(__file__).resolve().parents[3]
PRIOR_CELL_M = 5.0
MIN_SEPARATION_M = 15.0
# Lite's contrast loss per metre in VIVID 2's fog 0.02, and linear in the density (tools/lite_calibrate.py
# fog_levels: the median of 14 scenes in fog 0.02-0.04, each scaled to 0.02)
FOG_PER_M_002 = 0.0043
FIND_MARGIN = 1.25  # a person must reach FIND_MARGIN x the visible threshold from some viewpoint
HOME_CLEAR_M = 25.0  # a no-fly area keeps this far from the home pad's centre (the pad is 30 m square)
HOVER_AGL_M = (40.0, 80.0)  # a corridor's helicopter hovers this high (the bottom of its skids)...
HOVER_ABOVE_TREES_M = 15.0  # ... and at least this far above the tree tops under it


@dataclass
class MapSetup:
    name: str
    home_ne: Tuple[float, float]
    areas: List[Tuple[float, float, float, float]]  # candidate search boxes n0, n1, e0, e1
    poses: Dict[str, float]  # pose -> weight
    times: List[str]  # time of day choices
    story: str
    features: Callable[[Rasters], Dict[str, np.ndarray]] = None
    # (rng, search box n0 n1 e0 e1, home) -> the mission's no-fly areas, clear of the home pad
    no_fly: Callable[[np.random.RandomState, Tuple[float, float, float, float], Tuple[float, float]], List[NoFly]] = None
    lkp_on: Optional[str] = None  # feature the last known point is drawn on


def _grid(r: Rasters):
    nn, ne = r.ground_down.shape
    return np.meshgrid(r.n0 + np.arange(nn) * r.cell_m, r.e0 + np.arange(ne) * r.cell_m, indexing="ij")


def _damage_bits(r: Rasters, map_name: str) -> Dict[int, np.ndarray]:
    """Area-class bits of the map's damage ground truth, on the rasters' grid."""
    z = np.load(ROOT / "sim_config" / "maps" / map_name / "damage_gt.npz")
    cls, n0, e0, cell = z["classes"], float(z["n0"]), float(z["e0"]), float(z["cell_m"])
    gn, ge = _grid(r)
    i = np.clip(np.rint((gn - n0) / cell).astype(int), 0, cls.shape[0] - 1)
    j = np.clip(np.rint((ge - e0) / cell).astype(int), 0, cls.shape[1] - 1)
    c = cls[i, j]
    return {b: (c >> b) & 1 > 0 for b in range(4)}


def _near_polylines(r: Rasters, lines, dist_m: float) -> np.ndarray:
    gn, ge = _grid(r)
    out = np.zeros(gn.shape, bool)
    for line in lines:
        pts = np.asarray(line, float)
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            L2 = float(ab @ ab) or 1e-9
            t = np.clip(((gn - a[0]) * ab[0] + (ge - a[1]) * ab[1]) / L2, 0, 1)
            d2 = (gn - a[0] - t * ab[0]) ** 2 + (ge - a[1] - t * ab[1]) ** 2
            out |= d2 <= dist_m ** 2
    return out


def _landslide_features(r: Rasters) -> Dict[str, np.ndarray]:
    bits = _damage_bits(r, "Landslide")
    gt = json.loads((ROOT / "sim_config/maps/Landslide/damage_gt.json").read_text(encoding="utf-8"))
    roads = _near_polylines(r, [x["polyline_ne"] for x in gt["roads"]], 8.0)
    houses = _near_polylines(r, [x["footprint_ne"] + x["footprint_ne"][:1] for x in gt["buildings"]], 15.0)
    return {"debris": bits[1], "scar": bits[0], "road": roads, "houses": houses}


def _avalanche_features(r: Rasters) -> Dict[str, np.ndarray]:
    return {"debris": _damage_bits(r, "Avalanche")[0]}


def _wildfire_features(r: Rasters) -> Dict[str, np.ndarray]:
    burnt = _damage_bits(r, "ForestFire")[0]
    import cv2

    edge = cv2.dilate(burnt.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    return {"burnt": burnt, "fire_edge": edge & ~burnt}


def _taiwan_features(r: Rasters) -> Dict[str, np.ndarray]:
    lay = json.loads((ROOT / "unreal/VIVID2Env/SourceData/ForestTaiwan/layout.json").read_text(encoding="utf-8"))
    return {"trail": _near_polylines(r, lay["trail"]["polylines_ne"], 10.0)}


def _corridor(rng, box, home, sides, w: float = 40.0) -> List[NoFly]:
    """A helicopter's corridor, 2 w wide, closed at every height: in from one of ``sides`` of the search box (from
    30 m outside it to 30-45 % of the way across), centred 30-70 % along that side. Drawn again until it keeps
    HOME_CLEAR_M from the home pad; [] if it never does."""
    n0, n1, e0, e1 = box
    for _ in range(50):
        side = sides[rng.randint(len(sides))]
        depth = rng.uniform(0.3, 0.45)
        if side in ("west", "east"):
            c = rng.uniform(n0 + 0.3 * (n1 - n0), n0 + 0.7 * (n1 - n0))
            out, inner = (e0 - 30, e0 + depth * (e1 - e0)) if side == "west" else (e1 + 30, e1 - depth * (e1 - e0))
            z = NoFly([[c - w, out], [c + w, out], [c + w, inner], [c - w, inner]])
        else:
            c = rng.uniform(e0 + 0.3 * (e1 - e0), e0 + 0.7 * (e1 - e0))
            out, inner = (n1 + 30, n1 - depth * (n1 - n0)) if side == "north" else (n0 - 30, n0 + depth * (n1 - n0))
            z = NoFly([[out, c - w], [inner, c - w], [inner, c + w], [out, c + w]])
        if distance_to_polygon(home[0], home[1], z.polygon_ne) >= HOME_CLEAR_M:
            return [z]
    return []


def _water_bomber_no_fly(rng, box, home):
    """A water-bombing helicopter works the fire, which burns east of the trailhead: always a corridor in from the
    east side of the area."""
    return _corridor(rng, box, home, ("east",))


def _helicopter_no_fly(rng, box, home):
    """In half the missions a rescue helicopter works part of the area (its crew searches it, so nobody missing is
    left there): a corridor in from the west or the north side."""
    return _corridor(rng, box, home, ("west", "north")) if rng.rand() < 0.5 else []


def place_helicopter(rng, zone: NoFly, box, rasters: Rasters) -> Aircraft:
    """The helicopter working a corridor: on its centre line, 30-60 % of the way from the search area's edge to the
    corridor's inner end but at least MIN_TARGET_AIRCRAFT_DISTANCE_M short of it (so everyone outside the corridor
    is that far away, as VIVID 2 requires), hovering HOVER_AGL_M up and at least HOVER_ABOVE_TREES_M above the tree
    tops under it, nose any way. One of VIVID 2's four helicopter blueprints, with its keep-out cylinder."""
    n0, n1, e0, e1 = box
    p = np.asarray(zone.polygon_ne, float)
    pn0, pn1, pe0, pe1 = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
    outside = {"south": n0 - pn0, "north": pn1 - n1, "west": e0 - pe0, "east": pe1 - e1}
    side = max(outside, key=outside.get)  # the end that pokes out of the area
    if side in ("west", "east"):
        edge, inner = (e0, pe1) if side == "west" else (e1, pe0)
    else:
        edge, inner = (n1, pn0) if side == "north" else (n0, pn1)
    length = abs(inner - edge)
    hi = max(0.0, min(0.6 * length, length - MIN_TARGET_AIRCRAFT_DISTANCE_M))
    s = rng.uniform(min(0.3 * length, hi), hi) * (1.0 if inner > edge else -1.0)
    n, e = ((pn0 + pn1) / 2, edge + s) if side in ("west", "east") else (edge + s, (pe0 + pe1) / 2)
    names = sorted(HELICOPTERS)
    asset = names[rng.randint(len(names))]
    size = HELICOPTERS[asset]
    ground = float(rasters.ground(n, e))
    trees = rasters.top_near(n, e, size["radius_m"])
    down = min(ground - rng.uniform(*HOVER_AGL_M), trees - HOVER_ABOVE_TREES_M)
    return Aircraft(round(float(n), 1), round(float(e), 1), round(float(down), 2), size["radius_m"], size["height_m"],
                    round(float(rng.uniform(0.0, 360.0)), 1), asset)


MAPS: Dict[str, MapSetup] = {
    "Landslide": MapSetup(
        "Landslide", (-85.0, 430.5), [(-420, -75, 210, 455), (-460, -180, 180, 420), (-380, -120, 240, 470)],
        {"waving": 3, "lying": 3, "crouching": 2, "standing": 1}, ["09:30", "12:00", "13:00", "16:00"],
        "A landslide buried a mountain road and farmhouses. Residents and drivers are missing.",
        _landslide_features, _helicopter_no_fly, lkp_on="road"),
    "Avalanche": MapSetup(
        "Avalanche", (175.0, -425.0), [(-130, 190, -440, -60), (-170, 150, -400, -100), (-100, 230, -460, -160)],
        {"lying": 3, "crouching": 2, "waving": 2, "standing": 1}, ["10:00", "12:30", "15:30"],
        "An avalanche ran down a slope used by ski tourers. A party is missing.",
        _avalanche_features, _helicopter_no_fly, lkp_on="debris"),
    "ForestFire": MapSetup(
        "ForestFire", (0.0, 0.0), [(-150, 150, -100, 230), (-200, 100, -120, 200), (-100, 200, -80, 240)],
        {"standing": 2, "crouching": 2, "lying": 2, "waving": 2}, ["08:30", "13:00", "15:30", "17:00"],
        "A wildfire is burning east of the trailhead. A fire crew and hikers are out of contact.",
        _wildfire_features, _water_bomber_no_fly, lkp_on="fire_edge"),
    "ForestTaiwan": MapSetup(
        "ForestTaiwan", (0.0, 0.0), [(-150, 150, -100, 100), (-100, 250, -120, 120), (-250, 100, -100, 120)],
        {"standing": 2, "crouching": 2, "sitting": 1, "lying": 2, "waving": 2}, ["09:00", "10:30", "14:30", "17:00"],
        "Hikers left the trail in a mountain forest and did not come back.",
        _taiwan_features, _helicopter_no_fly, lkp_on="trail"),
}


# ----------------------------------------------------------------------------------------------------------
# Priors


@dataclass
class Prior:
    grid: np.ndarray  # (nN, nE) probability per PRIOR_CELL_M cell, sums to 1 inside the area
    n0: float  # south-west corner of cell [0, 0] (not its centre)
    e0: float
    cell_m: float
    about: Dict[str, Any] = field(default_factory=dict)

    def sample(self, rng: np.random.RandomState) -> Tuple[float, float]:
        """A point drawn from the grid: a cell by its probability, then uniformly inside it. Cell [i, j] spans
        north n0 + i cell_m to n0 + (i + 1) cell_m (and east likewise)."""
        flat = self.grid.ravel()
        k = int(rng.choice(len(flat), p=flat / flat.sum()))
        i, j = divmod(k, self.grid.shape[1])
        return (self.n0 + (i + rng.uniform(0.0, 1.0)) * self.cell_m,
                self.e0 + (j + rng.uniform(0.0, 1.0)) * self.cell_m)

    def meta(self) -> Dict[str, Any]:
        return {"n0": self.n0, "e0": self.e0, "cell_m": self.cell_m, "shape": list(self.grid.shape), **self.about}


def polygon_mask(gn, ge, poly) -> np.ndarray:
    poly = np.asarray(poly, float)
    inside = np.zeros(gn.shape, bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        (ni, ei), (nj, ej) = poly[i], poly[j]
        cond = ((ei > ge) != (ej > ge)) & (gn < (nj - ni) * (ge - ei) / (ej - ei + 1e-12) + ni)
        inside ^= cond
        j = i
    return inside


def make_prior(rng, setup: MapSetup, rasters: Rasters, feats: Dict[str, np.ndarray], area,
               closed: Sequence[Sequence[Sequence[float]]] = ()) -> Prior:
    """Mixture of a last-known-point Gaussian, the map's features (blurred) and a uniform floor; zero in the
    ``closed`` polygons (no-fly areas: nobody missing is there)."""
    poly = np.asarray(area, float)
    n0, e0 = poly[:, 0].min(), poly[:, 1].min()
    nn = int(math.ceil((poly[:, 0].max() - n0) / PRIOR_CELL_M))
    ne = int(math.ceil((poly[:, 1].max() - e0) / PRIOR_CELL_M))
    gn, ge = np.meshgrid(n0 + (np.arange(nn) + 0.5) * PRIOR_CELL_M, e0 + (np.arange(ne) + 0.5) * PRIOR_CELL_M,
                         indexing="ij")
    inside = polygon_mask(gn, ge, poly)
    for z in closed:
        inside &= ~polygon_mask(gn, ge, z)
    i = np.clip(np.rint((gn - rasters.n0) / rasters.cell_m).astype(int), 0, rasters.ground_down.shape[0] - 1)
    j = np.clip(np.rint((ge - rasters.e0) / rasters.cell_m).astype(int), 0, rasters.ground_down.shape[1] - 1)
    names = [k for k, m in feats.items() if m[i, j][inside].any()]
    lkp_name = setup.lkp_on if setup.lkp_on in names else None
    # last known point: on the map's lkp feature inside the area if there is one
    cand = np.argwhere(inside & (feats[lkp_name][i, j] if lkp_name else inside))
    ci, cj = cand[rng.randint(len(cand))]
    lkp = (float(gn[ci, cj]), float(ge[ci, cj]))
    sigma = float(rng.uniform(50, 110))
    g = np.exp(-((gn - lkp[0]) ** 2 + (ge - lkp[1]) ** 2) / (2 * sigma ** 2))
    feat = np.zeros_like(g)
    picked = []
    if names:
        for name in rng.permutation(names)[: max(1, rng.randint(1, len(names) + 1))]:
            feat += feats[name][i, j].astype(float)
            picked.append(str(name))
        import cv2

        feat = cv2.GaussianBlur(feat.astype(np.float32), (0, 0), 2.0).astype(float)
    w_lkp, w_feat = rng.dirichlet([2.0, 2.0 if names else 0.01])
    w_uni = 0.15
    parts = [(w_lkp, g), (w_feat, feat), (w_uni, np.ones_like(g))]
    prior = np.zeros_like(g)
    for w, comp in parts:
        s = comp[inside].sum()
        if s > 0:
            prior += w * comp / s
    prior[~inside] = 0
    prior /= prior.sum()
    about = {"last_known_ne": [round(lkp[0], 1), round(lkp[1], 1)], "lkp_sigma_m": round(sigma, 1),
             "features": picked, "weights": {"last_known": round(float(w_lkp), 3),
                                             "features": round(float(w_feat), 3), "uniform": w_uni}}
    return Prior(prior.astype(np.float32), float(n0), float(e0), PRIOR_CELL_M, about)


# ----------------------------------------------------------------------------------------------------------
# People


def best_view(person: Person, rasters: Rasters, params: SensorParams, camera: Camera, fog: float,
              clearance_m: float = 5.0) -> Tuple[float, float]:
    """Highest visible pixels (with its contrast) over a set of camera positions at least ``clearance_m``
    above everything: straight above at 10-60 m over the local top, and oblique looks from 8 directions."""
    ground = float(rasters.ground(person.n, person.e)) if person.down is None else person.down
    pt = np.array([[person.n, person.e, ground - params.centre_m[person.pose]]])
    best = (0.0, 0.0)
    for h in (10.0, 20.0, 35.0, 60.0):
        top = rasters.top_near(person.n, person.e, 3.0)
        cam = (person.n, person.e, min(top, ground) - h)
        v = photo_visibility(cam, 0.0, -90.0, [person], pt, rasters, camera, params, fog)[0]
        if v and v[0] > best[0]:
            best = v
    for off in (25.0, 40.0):
        for az in range(0, 360, 45):
            a = math.radians(az)
            cn, ce = person.n + off * math.cos(a), person.e + off * math.sin(a)
            top = rasters.top_near(cn, ce, 2.0)
            cd = min(top - clearance_m, ground - 15.0)
            dn, de, dd = person.n - cn, person.e - ce, pt[0, 2] - cd
            yaw = math.degrees(math.atan2(de, dn))
            tilt = -math.degrees(math.atan2(dd, math.hypot(dn, de)))
            v = photo_visibility((cn, ce, cd), yaw, max(-90.0, tilt), [person], pt, rasters, camera, params, fog)[0]
            if v and v[0] > best[0]:
                best = v
    return best


def sample_contrast(rng, tod: str) -> float:
    """Clear-air contrast of a person against their surroundings (CIELAB Delta E): lognormal fitted to VIVID 2
    photos (median 22.8, 10th percentile 8.1); a little lower early and late in the day."""
    hour = int(tod.split(":")[0])
    median = 22.8 * (0.8 if hour < 9 or hour >= 16 else 1.0)
    return float(np.clip(median * math.exp(0.81 * rng.randn()), 7.0, 60.0))


def place_people(rng, setup: MapSetup, rasters: Rasters, prior: Prior, area, k: int, tod: str, fog: float,
                 params: SensorParams, camera: Camera, tries: int = 400,
                 avoid: Sequence[Sequence[Sequence[float]]] = ()) -> List[Person]:
    """``k`` people drawn from the prior, inside the area, outside the ``avoid`` polygons (no-fly areas), each one
    findable from some camera position."""
    poses = list(setup.poses)
    pw = np.array([setup.poses[p] for p in poses], float)
    people: List[Person] = []
    for _ in range(tries):
        if len(people) == k:
            break
        n, e = prior.sample(rng)
        if not point_in_polygon(n, e, area):  # an edge cell can reach past the area's edge
            continue
        if any(point_in_polygon(n, e, z) for z in avoid):  # and the edges of a no-fly area
            continue
        if any(math.hypot(n - p.n, e - p.e) < MIN_SEPARATION_M for p in people):
            continue
        if math.hypot(n - setup.home_ne[0], e - setup.home_ne[1]) < 30:
            continue
        p = Person(f"P{len(people) + 1}", round(n, 2), round(e, 2), str(rng.choice(poses, p=pw / pw.sum())),
                   round(sample_contrast(rng, tod), 2))
        px, c = best_view(p, rasters, params, camera, fog)
        if px >= FIND_MARGIN * camera.min_visible_px and c >= 6.0 * FIND_MARGIN:
            people.append(p)
    if len(people) < k:
        raise RuntimeError(f"could only place {len(people)} of {k} findable people")
    return people


# ----------------------------------------------------------------------------------------------------------
# Missions


def coverage_time_s(area, alt_m: float = 40.0, speed: float = 8.0, sidelap: float = 0.2,
                    camera: Optional[Camera] = None) -> float:
    """Time a lawnmower needs to photograph the whole area's bounding box from ``alt_m`` (no transit)."""
    camera = camera or Camera()
    poly = np.asarray(area, float)
    dn, de = np.ptp(poly[:, 0]), np.ptp(poly[:, 1])
    swath = 2 * alt_m * math.tan(math.radians(camera.fov_deg) / 2) * (1 - sidelap)
    lanes = math.ceil(min(dn, de) / swath) + 1
    return (lanes * max(dn, de) + (lanes - 1) * swath) / speed


def geofence(area, home_ne, pad_m: float = 15.0) -> List[List[float]]:
    """Convex hull of the search area and a square around the home pad (counter-clockwise, rounded)."""
    pts = [tuple(map(float, p)) for p in area]
    hn, he = home_ne
    pts += [(hn - pad_m, he - pad_m), (hn + pad_m, he - pad_m), (hn + pad_m, he + pad_m), (hn - pad_m, he + pad_m)]
    pts = sorted(set(pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return [[round(a, 1), round(b, 1)] for a, b in lower[:-1] + upper[:-1]]


def generate(map_name: str, rasters: Rasters, mission_id: str, seed: int, hard: bool = False,
             params: Optional[SensorParams] = None, camera: Optional[Camera] = None) -> Tuple[Mission, Prior]:
    """One mission. ``hard``: dusk or fog, more people under trees, less time."""
    rng = np.random.RandomState(seed)
    params = params or SensorParams()
    camera = camera or Camera()
    setup = MAPS[map_name]
    feats = setup.features(rasters) if setup.features else {}
    n0, n1, e0, e1 = setup.areas[rng.randint(len(setup.areas))]
    # jitter and shrink the box a little so missions differ
    dn, de = n1 - n0, e1 - e0
    s = rng.uniform(0.75, 1.0)
    cn, ce = (n0 + n1) / 2 + rng.uniform(-0.1, 0.1) * dn, (e0 + e1) / 2 + rng.uniform(-0.1, 0.1) * de
    box = (round(cn - s * dn / 2), round(cn + s * dn / 2), round(ce - s * de / 2), round(ce + s * de / 2))
    area = [[box[0], box[2]], [box[1], box[2]], [box[1], box[3]], [box[0], box[3]]]
    times = setup.times
    tod = str(rng.choice([t for t in times if int(t[:2]) >= 15 or int(t[:2]) < 9] or times) if hard
              else rng.choice(times))
    fog_density = float(rng.choice([0.02]) if hard else rng.choice([0.0, 0.0, 0.02]))
    fog_k = FOG_PER_M_002 if fog_density > 0 else 0.0
    no_fly = setup.no_fly(rng, box, tuple(setup.home_ne)) if setup.no_fly else []
    assert all(z.ceiling_agl_m >= 1e8 for z in no_fly), "a mission's no-fly areas are closed at every height"
    closed = [z.polygon_ne for z in no_fly]
    # the helicopters draw from their own stream, so adding them moved no person, area or condition
    heli_rng = np.random.RandomState((int(seed) * 7919 + 17) % (2 ** 31 - 1))
    aircraft = [place_helicopter(heli_rng, z, box, rasters) for z in no_fly]
    prior = make_prior(rng, setup, rasters, feats, area, closed=closed)
    k = int(rng.choice([2, 3, 3, 4]))
    people = place_people(rng, setup, rasters, prior, area, k, tod, fog_k, params, camera, avoid=closed)
    ratio = rng.uniform(0.55, 0.75) if hard else rng.uniform(0.7, 0.95)
    transit = 2 * max(math.hypot(x - setup.home_ne[0], y - setup.home_ne[1]) for x, y in area) / 8.0
    t_limit = 30.0 * round((ratio * coverage_time_s(area) + transit + 60.0) / 30.0)
    wind_dir = rng.uniform(0, 2 * math.pi)
    wind = rng.uniform(0.0, 3.0)
    mission = Mission(
        id=mission_id, map=map_name, area_ne=area, home_ne=tuple(setup.home_ne), time_limit_s=t_limit,
        geofence_ne=geofence(area, setup.home_ne),
        n_people=k, no_fly=no_fly, aircraft=aircraft,
        fog_per_m=fog_k, gust_mps=round(float(rng.uniform(0.5, 2.5)), 2),
        wind_ne=(round(wind * math.cos(wind_dir), 2), round(wind * math.sin(wind_dir), 2)),
        seed=int(rng.randint(1, 2 ** 31 - 1)),
        conditions={"time_of_day": tod, "fog": fog_density, "story": setup.story, "hard": bool(hard)},
        people=people)
    return mission, prior


# ----------------------------------------------------------------------------------------------------------
# VIVID 2 scenarios


def from_scenario(spec: Dict[str, Any], rasters: Rasters, with_people: bool = True,
                  seed: Optional[int] = None) -> Tuple[Mission, Prior]:
    """A VIVID 2 scenario (as ``load_jsonc`` reads it) as a Lite mission, so a plan can be made for it in Lite
    and flown in VIVID 2 (``--agent plan``): same NED frame, search polygon, home, time limit, geofence
    margin, no-fly areas, wind and light. The prior is drawn from the map's features as for Lite's own
    missions (``seed``: default from the scenario id). Fog other than 0.02 is scaled from the calibrated
    0.02 (an approximation). ``with_people``: the scenario's people (positions as authored, before any
    jitter; contrast drawn as Lite's), else none, as a mission given to a student. Aircraft hover where the
    scenario puts them, above Lite's own ground there."""
    sid = str(spec["id"])
    if seed is None:
        seed = int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)
    rng = np.random.RandomState(seed)
    map_name = spec["scene"]["map"]
    area = [[float(n), float(e)] for n, e in spec["search_area"]["polygon_ne"]]
    home = tuple(float(x) for x in spec["dut_start"]["ned"][:2])
    lim = spec.get("limits", {})
    env = spec.get("environment", {})
    fog = float((env.get("weather") or {}).get("fog", 0.0))
    tod = str(env.get("time_of_day", "2026-09-28 12:00:00")).split(" ")[-1][:5]
    setup = MAPS.get(map_name)
    feats = setup.features(rasters) if setup is not None and setup.features else {}
    prior = make_prior(rng, setup or MapSetup(map_name, home, [], {}, [], ""), rasters, feats, area)
    people = []
    if with_people:
        for t in spec.get("targets", []):
            people.append(Person(str(t["id"]), float(t["ned"][0]), float(t["ned"][1]), pose_class(t["asset"]),
                                 round(sample_contrast(rng, tod), 2)))
    wind = env.get("wind_ned") or [0.0, 0.0, 0.0]

    def ceiling(z):  # closed, or a ceiling above Lite's height ceiling: no drones at any height
        c = 1e9 if z.get("closed") else float(z.get("ceiling_agl_m", 1e9))
        return 1e9 if c >= Mission.ceiling_agl_m else c

    aircraft = []
    for a in spec.get("aircraft", []):
        size = HELICOPTERS[a["asset"]]
        n, e = float(a["ned"][0]), float(a["ned"][1])
        down = round(float(rasters.ground(n, e)) - float(a["height_agl_m"]), 2)
        aircraft.append(Aircraft(n, e, down, size["radius_m"], size["height_m"], float(a.get("yaw_deg", 0.0)), a["asset"]))

    mission = Mission(
        id=sid, map=map_name, area_ne=area, home_ne=home, time_limit_s=float(lim.get("timeout_s", 900.0)),
        geofence_ne=geofence(area, home, pad_m=0.0), geofence_margin_m=float(lim.get("geofence_margin_m", 20.0)),
        n_people=len(spec.get("targets", [])),
        no_fly=[NoFly([[float(n), float(e)] for n, e in z["polygon_ne"]], ceiling(z)) for z in lim.get("no_fly", [])],
        aircraft=aircraft,
        fog_per_m=FOG_PER_M_002 * fog / 0.02, gust_mps=1.0, wind_ne=(float(wind[0]), float(wind[1])),
        seed=int(rng.randint(1, 2 ** 31 - 1)),
        conditions={"time_of_day": tod, "fog": fog, "story": spec.get("brief", ""), "hard": False,
                    "scenario": sid},
        people=people)
    return mission, prior
