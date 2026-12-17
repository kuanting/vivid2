"""Low-poly people for VIVID 2 Gz, made here (numpy only, no outside assets): a jointed body in one of Lite's
five poses (``vivid2.lite.core.POSES``), dressed in a jacket, trousers and shoes, some with a backpack.

The body is built from tapered segments between joints, placed by simple forward kinematics. Sizes follow an
adult of about 1.72 m (each person is scaled 0.92-1.08). Local frame: x right, y forward, z up, the origin on
the ground under the person's centre. A lying person lies on their back, head towards +y.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from vivid2.gz.meshes import MeshBuilder, icosphere, prism, write_glb

SKIN = ((0.80, 0.62, 0.50), (0.66, 0.48, 0.36), (0.52, 0.37, 0.27), (0.88, 0.72, 0.60))
HAIR = ((0.10, 0.08, 0.06), (0.22, 0.15, 0.09), (0.35, 0.30, 0.26), (0.05, 0.05, 0.05))
TROUSERS = ((0.12, 0.13, 0.18), (0.22, 0.20, 0.17), (0.30, 0.31, 0.28), (0.10, 0.10, 0.10))
PACKS = ((0.10, 0.10, 0.12), (0.45, 0.10, 0.08), (0.12, 0.25, 0.40), (0.30, 0.32, 0.20))
SHOES = (0.12, 0.10, 0.09)

# segment lengths (m) of a 1.72 m adult
L = {"thigh": 0.44, "shin": 0.43, "upper": 0.30, "fore": 0.27, "torso": 0.52, "neck": 0.08}
HIP_W, SHOULDER_W = 0.10, 0.19


def _u(*v: float) -> np.ndarray:
    a = np.array(v, float)
    return a / np.linalg.norm(a)


# per pose: pelvis height, torso direction, and each limb's directions (right side; the left mirrors x unless
# given). Directions in the person's frame (x right, y forward, z up).
POSE_DEFS: Dict[str, Dict[str, object]] = {
    "standing": {"pelvis_z": 0.95, "torso": _u(0, 0.02, 1),
                 "arm_r": (_u(0.14, 0.02, -1), _u(0.05, 0.12, -1)), "leg_r": (_u(0.03, 0, -1), _u(0, -0.02, -1))},
    "waving": {"pelvis_z": 0.95, "torso": _u(0, 0.0, 1),
               "arm_r": (_u(0.45, 0.05, 1), _u(0.1, 0.1, 1)), "arm_l": (_u(-0.14, 0.02, -1), _u(-0.05, 0.12, -1)),
               "leg_r": (_u(0.05, 0, -1), _u(0, -0.02, -1))},
    "crouching": {"pelvis_z": 0.50, "torso": _u(0, 0.72, 0.70),
                  "arm_r": (_u(0.12, 0.45, -0.88), _u(0.0, 0.95, -0.3)), "leg_r": (_u(0.14, 0.97, -0.12), _u(0, -0.35, -0.94))},
    "sitting": {"pelvis_z": 0.13, "torso": _u(0, -0.2, 0.98),
                "arm_r": (_u(0.2, -0.35, -0.92), _u(0.05, -0.25, -0.97)), "leg_r": (_u(0.08, 0.98, 0.18), _u(0, 0.82, -0.57))},
    "lying": {"pelvis_z": 0.95, "torso": _u(0, 0.0, 1),
              "arm_r": (_u(0.45, 0.0, -0.9), _u(0.3, 0.1, -0.95)), "leg_r": (_u(0.1, 0, -1), _u(0.02, 0, -1))},
}


def _mirror(d: np.ndarray) -> np.ndarray:
    return np.array([-d[0], d[1], d[2]])


def _segment(a: np.ndarray, b: np.ndarray, ra: float, rb: float, n: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """A tapered tube from a to b (radius ra at a, rb at b), with closed ends."""
    v, f = prism(n, ra, rb, 0.0, 1.0, caps=True)
    d = b - a
    length = float(np.linalg.norm(d))
    v = v * np.array([1.0, 1.0, length])
    z = d / length
    x = np.cross(z, [0.0, 0.0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return v @ np.stack([x, y, z]) + a, f


def _blob(c: np.ndarray, r: Sequence[float], subdiv: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    v, f = icosphere(subdiv)
    return v * np.asarray(r, float) + c, f


def person_mesh(pose: str, jacket: Sequence[float], seed: int, trousers: Optional[Sequence[float]] = None
                ) -> Tuple[MeshBuilder, Dict[str, Dict[str, object]]]:
    """A person as a MeshBuilder (local frame, see the module notes) and its materials (``trousers``: else one
    of TROUSERS, picked by the seed)."""
    if pose not in POSE_DEFS:
        raise ValueError(f"pose {pose!r}: one of {sorted(POSE_DEFS)}")
    rng = np.random.RandomState(seed & 0x7FFFFFFF)
    s = rng.uniform(0.92, 1.08)  # body size
    p = POSE_DEFS[pose]
    b = MeshBuilder()
    pelvis = np.array([0.0, 0.0, float(p["pelvis_z"]) * s])
    up = np.asarray(p["torso"], float)
    right = np.array([1.0, 0.0, 0.0])
    neck = pelvis + up * L["torso"] * s
    # torso: hips to chest to shoulders, slightly flattened front to back
    fwd = np.cross(up, right)
    flat = np.stack([right, fwd, up])  # rows: the torso's axes

    def torso_part(a, bb, ra, rb, depth=0.62):
        v, f = _segment(a, bb, ra, rb, 10)
        loc = (v - a) @ flat.T
        loc[:, 1] *= depth
        return loc @ flat + a, f

    b.add("trousers", *torso_part(pelvis - up * 0.06 * s, pelvis + up * 0.10 * s, 0.17 * s, 0.17 * s))
    b.add("jacket", *torso_part(pelvis + up * 0.08 * s, neck - up * 0.02 * s, 0.17 * s, 0.205 * s))
    b.add("jacket", *_blob(neck - up * 0.04 * s, (0.2 * s, 0.13 * s, 0.07 * s)))  # shoulders
    b.add("skin", *_segment(neck - up * 0.03 * s, neck + up * L["neck"] * s, 0.055 * s, 0.05 * s, 8))
    head = neck + up * (L["neck"] + 0.11) * s
    b.add("skin", *_blob(head, (0.085 * s, 0.10 * s, 0.115 * s)))
    b.add("hair", *_blob(head + up * 0.03 * s - fwd * 0.015 * s, (0.09 * s, 0.10 * s, 0.10 * s)))
    if rng.rand() < 0.5 and pose != "lying":  # a backpack (not under someone lying on their back)
        pack_c = neck - up * 0.25 * s - fwd * 0.17 * s
        b.add("pack", *_blob(pack_c, (0.16 * s, 0.09 * s, 0.22 * s), 1))
    for side in ("r", "l"):
        sx = 1.0 if side == "r" else -1.0
        up_d, fore_d = p.get(f"arm_{side}") or tuple(_mirror(d) for d in p["arm_r"])  # type: ignore[misc]
        sh = neck - up * 0.05 * s + right * sx * SHOULDER_W * s
        el = sh + np.asarray(up_d) * L["upper"] * s
        wr = el + np.asarray(fore_d) * L["fore"] * s
        b.add("jacket", *_segment(sh, el, 0.058 * s, 0.05 * s))
        b.add("jacket", *_segment(el, wr, 0.048 * s, 0.04 * s))
        b.add("skin", *_blob(wr + np.asarray(fore_d) * 0.05 * s, (0.045 * s, 0.045 * s, 0.05 * s), 0))
        th_d, sh_d = p.get(f"leg_{side}") or tuple(_mirror(d) for d in p["leg_r"])  # type: ignore[misc]
        hip = pelvis + right * sx * HIP_W * s
        kn = hip + np.asarray(th_d) * L["thigh"] * s
        an = kn + np.asarray(sh_d) * L["shin"] * s
        b.add("trousers", *_segment(hip, kn, 0.085 * s, 0.06 * s))
        b.add("trousers", *_segment(kn, an, 0.058 * s, 0.045 * s))
        toe = -np.cross(np.asarray(sh_d), right)  # the foot points forward, square to the shin
        toe /= np.linalg.norm(toe)
        b.add("shoes", *_segment(an - toe * 0.05 * s, an + toe * 0.17 * s, 0.05 * s, 0.045 * s, 6))
    if pose == "lying":  # the standing body turned onto its back, head towards +y, resting on the ground
        rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # (x, y, z) -> (x, -z, y)
        for parts in b.parts.values():
            for k, (v, f, uv, nrm) in enumerate(parts):
                parts[k] = (v @ rot.T, f, uv, nrm)
    # stand on the ground: lowest point at z = 0, centred over the origin
    allv = np.concatenate([v for parts in b.parts.values() for v, *_ in parts])
    shift = np.array([-(allv[:, 0].max() + allv[:, 0].min()) / 2, -(allv[:, 1].max() + allv[:, 1].min()) / 2,
                      -allv[:, 2].min()])
    for parts in b.parts.values():
        for k, (v, f, uv, nrm) in enumerate(parts):
            parts[k] = (v + shift, f, uv, nrm)
    picked = TROUSERS[rng.randint(len(TROUSERS))]
    mats = {"jacket": {"kd": tuple(jacket)}, "trousers": {"kd": tuple(trousers) if trousers is not None else picked},
            "skin": {"kd": SKIN[rng.randint(len(SKIN))]}, "hair": {"kd": HAIR[rng.randint(len(HAIR))]},
            "shoes": {"kd": SHOES}, "pack": {"kd": PACKS[rng.randint(len(PACKS))]}}
    return b, mats


def write_person(path: Path, pose: str, jacket: Sequence[float], seed: int,
                 trousers: Optional[Sequence[float]] = None) -> Path:
    """The person as a GLB file (Gazebo frame: z up)."""
    b, mats = person_mesh(pose, jacket, seed, trousers)
    write_glb(Path(path), b, mats)
    return Path(path)


# -- dressing a person for their contrast ------------------------------------------------------------------------
# Lite gives each person a contrast: the CIELAB Delta E between the mean colour of their pixels and the ground
# around them (vivid2.sim.segmentation.contrast, VIVID 2's measure). A person in Gz is dressed for it: their
# jacket and trousers are mixed from a jacket colour towards the ground's colour until the predicted Delta E is
# the person's. The prediction: the top view's mean Lab colour (each material by its share of the area seen from
# above) against the ground's, both as rendered (albedo x RENDER_GAIN). CONTRAST_SCALE corrects it to what
# the camera measures at survey height (edges blend with the ground), from renders (tools/gz/contrast_cal.py).
RENDER_GAIN = 1.0
CONTRAST_SCALE = 0.5  # tools/gz/contrast_cal.py, P020-P022 at 40 and 60 m (2026-12-16): measured / target median
#                      0.86-1.02, quartiles 0.74-1.28; the most it reaches is about 45 (Lite: up to 60)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-1) to CIELAB (D65), as OpenCV's BGR2Lab on float images."""
    c = np.clip(np.asarray(rgb, float), 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169],
                          [0.019334, 0.119193, 0.950227]]).T
    xyz = xyz / np.array([0.950456, 1.0, 1.088754])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    lum = np.where(xyz[..., 1] > 0.008856, 116.0 * np.cbrt(xyz[..., 1]) - 16.0, 903.3 * xyz[..., 1])
    return np.stack([lum, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)


def top_view_shares(b: MeshBuilder) -> Dict[str, float]:
    """Each material's share of the person's area seen from straight above (upward faces, projected)."""
    area: Dict[str, float] = {}
    for mat, parts in b.parts.items():
        a = 0.0
        for v, f, *_ in parts:
            t = v[f]
            cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            a += float(np.maximum(cr[:, 2], 0.0).sum() / 2.0)
        area[mat] = a
    total = sum(area.values()) or 1.0
    return {k: a / total for k, a in area.items()}


def predicted_contrast(shares: Dict[str, float], colours: Dict[str, Sequence[float]], ground: Sequence[float]) -> float:
    lab = {k: srgb_to_lab(np.asarray(c, float) * RENDER_GAIN) for k, c in colours.items()}
    mean = sum(shares[k] * lab[k] for k in shares)
    return CONTRAST_SCALE * float(np.linalg.norm(mean - srgb_to_lab(np.asarray(ground, float) * RENDER_GAIN)))


def outfit_for_contrast(pose: str, seed: int, target: float, ground: Sequence[float], hue: str
                        ) -> Tuple[Tuple[float, ...], Tuple[float, ...], float]:
    """(jacket, trousers, predicted contrast) for a person whose contrast should be ``target`` on ``ground``.

    The jacket starts from JACKETS[hue] and the trousers from the seed's pick; both are mixed towards the ground
    colour by the same amount. If this jacket colour can't reach the target, the next one (in JACKETS' sorted
    order) that can is used; if none can, the one that reaches furthest, in full."""
    from vivid2.gz.sdf import JACKETS

    b, mats = person_mesh(pose, JACKETS[hue], seed)
    shares = top_view_shares(b)
    g = np.asarray(ground, float)
    fixed = {k: m["kd"] for k, m in mats.items() if k not in ("jacket", "trousers")}
    trousers0 = np.asarray(mats["trousers"]["kd"], float)

    def outfit(jacket0, t):
        j = tuple(float(x) for x in g + t * (np.asarray(jacket0, float) - g))
        tr = tuple(float(x) for x in g + t * (trousers0 - g))
        return j, tr, predicted_contrast(shares, {**fixed, "jacket": j, "trousers": tr}, g)

    names = sorted(JACKETS)
    k = names.index(hue)
    for name in names[k:] + names[:k]:
        j0 = JACKETS[name]
        if outfit(j0, 1.0)[2] >= target:
            break
    else:
        return max((outfit(c, 1.0) for c in JACKETS.values()), key=lambda o: o[2])
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2.0
        if outfit(j0, mid)[2] < target:
            lo = mid
        else:
            hi = mid
    return outfit(j0, hi)


def person_seed(mission_seed: int, person_id: str) -> int:
    return int(hashlib.sha1(f"{mission_seed}:{person_id}:body".encode()).hexdigest()[:8], 16)


def extent(pose: str, jacket: Sequence[float] = (0.5, 0.1, 0.1), seed: int = 0) -> Dict[str, float]:
    """Height, and the footprint (m^2) of the person seen from straight above (its bounding box's area)."""
    b, _ = person_mesh(pose, jacket, seed)
    v = np.concatenate([v for parts in b.parts.values() for v, *_ in parts])
    return {"height": float(v[:, 2].max()), "top_box_m2": float(np.ptp(v[:, 0]) * np.ptp(v[:, 1]))}


def _check() -> Optional[str]:  # a quick self-check of every pose
    for pose in POSE_DEFS:
        e = extent(pose)
        if not 0.2 < e["height"] < 2.2:
            return f"{pose}: height {e['height']:.2f}"
    return None
