"""Model the trees of a Taiwan mountain forest in Blender, for VIVID 2's ForestTaiwan map.

Run headless with Blender 4.2+ (tested 5.1):

    blender --background --factory-startup --python tools/taiwan_trees_blender.py -- \\
        --out unreal/VIVID2Env/SourceData/Vegetation [--preview DIR] [--only RedPine_A,Hemlock_A]

Species typical of Taiwan's middle and high mountains: Taiwan red pine (*Pinus taiwanensis*) and Taiwan
hemlock (*Tsuga chinensis* var. *formosana*), the map's tall trees, and *Yushania niitakayamensis* dwarf
bamboo. How much of each the map plants is a choice of tools/build_forest_taiwan.py, not a survey of one
place. This script makes them from nothing but code: tapered tubes for trunks and limbs, and alpha cards
for needles and leaves whose textures it also draws (numpy). Everything it writes is VIVID 2's own, so it
may be committed (MIT, like the rest of the repository).

    VIVID2_RedPine_A/B         26 / 22 m       grey fissured lower trunk, orange-red upper trunk, limbs in
                                               the top third ending in pads of needle tufts
    VIVID2_Hemlock_A/B         30 / 24 m       conical crown of layered flat sprays, drooping leader
    VIVID2_DwarfBamboo_A/B/C   1.8 / 1.2 / 0.7 m  thickets 2-4 m wide of thin canes with lance-shaped leaves

Heights stay at or below 31 m, as tall as ForestSAR's birches: the forest scenarios' survey heights
assume it (docs/missions.md). The map plants the trees at 0.9-1.0 times their size and the bamboo at
0.7-1.0.

Each FBX holds one mesh, its pivot at the foot of the trunk (the trunk reaches 0.5 m below it so trees
on slopes don't float), +Z up, in metres (Unreal gets centimetres). Material slots are
named ``<Species>_<role>``: ``Bark`` (and ``BarkUpper`` on the pines), or ``Culm`` on the bamboo, and
``Foliage``. The corner colour attribute ``Col`` darkens cards inside a crown (grey shade, multiplied into
the base colour in Unreal).
There is no wind, so these plants look the same in every frame. Collision is made in Unreal (convex hulls, as
tools/apply_tree_collision.py does for the birches); the bamboo gets none, like grass.

Textures (PNG, sRGB, next to the FBX files): ``T_VIVID2_<Species>_Foliage`` (1024 px, RGBA, a 2 x 2 atlas
of variants) and ``T_VIVID2_<Species>_Bark`` (512 x 1024, tiling); ``T_VIVID2_RedPine_BarkUpper``.

The script is seeded: the same version always makes the same geometry (it prints a digest per mesh;
the FBX files themselves carry a creation time).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

UP = Vector((0.0, 0.0, 1.0))
GOLDEN = math.pi * (3 - math.sqrt(5))


# -- textures ------------------------------------------------------------------------------------------

class Canvas:
    """An RGBA image (row 0 at the top) painted with antialiased strokes and leaves. Transparent pixels
    keep the base colour, so mipmaps don't fringe the cards with black."""

    def __init__(self, w: int, h: int, base) -> None:
        self.w, self.h = w, h
        self.rgb = np.empty((h, w, 3), np.float32)
        self.rgb[:] = base
        self.a = np.zeros((h, w), np.float32)

    def _box(self, xs, ys, pad):
        x0, x1 = max(0, int(min(xs) - pad)), min(self.w, int(max(xs) + pad) + 2)
        y0, y1 = max(0, int(min(ys) - pad)), min(self.h, int(max(ys) + pad) + 2)
        if x0 >= x1 or y0 >= y1:
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        return (slice(y0, y1), slice(x0, x1)), xx, yy

    def _paint(self, sl, cov, col) -> None:
        c = cov[..., None]
        self.rgb[sl] = self.rgb[sl] * (1 - c) + np.asarray(col, np.float32) * c
        self.a[sl] = self.a[sl] + cov * (1 - self.a[sl])

    def stroke(self, p0, p1, w0, w1, col) -> None:
        """A segment from ``p0`` to ``p1`` (pixels), ``w0`` .. ``w1`` wide."""
        box = self._box((p0[0], p1[0]), (p0[1], p1[1]), max(w0, w1) + 1)
        if box is None:
            return
        sl, xx, yy = box
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        l2 = max(dx * dx + dy * dy, 1e-6)
        t = np.clip(((xx - p0[0]) * dx + (yy - p0[1]) * dy) / l2, 0, 1)
        d = np.hypot(xx - (p0[0] + t * dx), yy - (p0[1] + t * dy))
        cov = np.clip((w0 + (w1 - w0) * t) / 2 + 0.5 - d, 0, 1)
        self._paint(sl, cov, col)

    def leaf(self, base, angle, length, width, col, shine, power) -> None:
        """A leaf from ``base`` pointing at ``angle`` (radians, 0 = up the image), ``width`` at its widest;
        one half lit (``shine``) as a leaf catches the light."""
        dx, dy = math.sin(angle), -math.cos(angle)
        tip = (base[0] + dx * length, base[1] + dy * length)
        box = self._box((base[0], tip[0]), (base[1], tip[1]), width)
        if box is None:
            return
        sl, xx, yy = box
        u = ((xx - base[0]) * dx + (yy - base[1]) * dy) / length
        v = -(xx - base[0]) * dy + (yy - base[1]) * dx
        uc = np.clip(u, 0, 1)
        half = width / 2 * np.maximum(np.sin(np.pi * uc), 0.0) ** power * (1.0 - 0.25 * uc)
        cov = np.clip(half - np.abs(v) + 0.5, 0, 1) * (u >= 0) * (u <= 1)
        col = np.asarray(col, np.float32)
        side = (v > 0)[..., None]
        self._paint(sl, cov, np.clip(np.where(side, col * shine, col), 0, 1))

    def rgba(self) -> np.ndarray:
        return np.dstack([np.clip(self.rgb, 0, 1), np.clip(self.a, 0, 1)])


def mix(a, b, t):
    return [a[i] + (b[i] - a[i]) * t for i in range(3)]


def atlas(draw, base, rng, cell=512) -> np.ndarray:
    """A 2 x 2 atlas of four variants of ``draw(canvas, rng)`` (each on its own ``cell`` square)."""
    out = np.zeros((2 * cell, 2 * cell, 4), np.float32)
    for k in range(4):
        cv = Canvas(cell, cell, base)
        draw(cv, rng)
        r, c = divmod(k, 2)
        out[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = cv.rgba()
    return out


# UV of atlas cell k (0..3): the image's top-left cell is k = 0; UV v runs bottom-up.
def cell_uv(k: int):
    r, c = divmod(k, 2)
    u0, v0 = c * 0.5, 0.5 - r * 0.5
    return u0, v0


PINE_DARK, PINE_LIGHT = (0.15, 0.24, 0.10), (0.30, 0.40, 0.16)
HEMLOCK_DARK, HEMLOCK_LIGHT = (0.10, 0.19, 0.10), (0.21, 0.31, 0.15)
BAMBOO_DARK, BAMBOO_LIGHT, BAMBOO_DRY = (0.36, 0.42, 0.15), (0.52, 0.56, 0.23), (0.62, 0.56, 0.33)
TWIG = (0.26, 0.17, 0.10)


def draw_pine_tuft(cv: Canvas, rng) -> None:
    """A pine shoot seen from the side: a twig up from the bottom centre, a brush of long needles."""
    w, h = cv.w, cv.h
    bx, by = w * 0.5 + rng.uniform(-10, 10), h * 0.99
    tx, ty = w * 0.5 + rng.uniform(-40, 40), h * 0.42
    cv.stroke((bx, by), (tx, ty), 11, 6, TWIG)
    for _ in range(700):
        s = rng.random() ** 0.6                      # more needles towards the tip
        ox, oy = bx + (tx - bx) * s, by + (ty - by) * s
        lean = (ox - w / 2) / w
        ang = rng.gauss(lean * 1.2, 0.55 + 0.25 * (1 - s))
        length = rng.uniform(0.17, 0.30) * h
        col = mix(PINE_DARK, PINE_LIGHT, rng.random() ** 1.5)
        cv.stroke((ox, oy), (ox + math.sin(ang) * length, oy - math.cos(ang) * length), 2.4, 0.9, col)
    for _ in range(40):                              # the bud and the youngest needles at the tip
        ang = rng.gauss(0, 0.35)
        length = rng.uniform(0.08, 0.16) * h
        cv.stroke((tx, ty), (tx + math.sin(ang) * length, ty - math.cos(ang) * length), 2.4, 1.0,
                  mix(PINE_LIGHT, (0.42, 0.48, 0.24), rng.random()))


def draw_hemlock_spray(cv: Canvas, rng) -> None:
    """A flat hemlock spray seen from above: a main twig across the card, alternate side twigs, and
    short flat needles in two ranks along every twig."""
    w, h = cv.w, cv.h
    twigs = []
    x0, y0 = w * 0.04, h * 0.5 + rng.uniform(-20, 20)
    x1, y1 = w * 0.96, h * 0.5 + rng.uniform(-40, 40)
    twigs.append(((x0, y0), (x1, y1), 1.0))
    n = 14
    for i in range(1, n):
        t = i / n
        px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        side = 1 if i % 2 else -1
        ang = math.radians(rng.uniform(38, 58))
        length = (1 - t) ** 0.7 * h * 0.46 + 24
        ex = px + math.cos(ang) * length
        ey = py + side * math.sin(ang) * length
        twigs.append(((px, py), (ex, ey), 0.7))
        for j in (1, 2, 3):                          # third order on the longer side twigs
            if length > 60 * j:
                s = j / 4
                qx, qy = px + (ex - px) * s, py + (ey - py) * s
                l2 = length * 0.38
                for sgn in (1, -1):
                    a2 = ang + sgn * math.radians(rng.uniform(35, 55))
                    twigs.append(((qx, qy), (qx + math.cos(a2) * l2, qy + side * math.sin(a2) * l2), 0.45))
    for (ax, ay), (bx, by), wgt in twigs:
        cv.stroke((ax, ay), (bx, by), 4 * wgt + 1.5, 1.5, TWIG)
    for (ax, ay), (bx, by), wgt in twigs:
        L = math.hypot(bx - ax, by - ay)
        if L < 1:
            continue
        dx, dy = (bx - ax) / L, (by - ay) / L
        steps = int(L / 3.2)
        for k in range(steps):
            t = k / max(steps - 1, 1)
            px, py = ax + (bx - ax) * t, ay + (by - ay) * t
            for side in (-1, 1):
                nl = rng.uniform(13, 21) * (0.6 + 0.4 * (1 - t * 0.5))
                nx, ny = -dy * side, dx * side
                fx, fy = nx * 0.92 + dx * 0.38, ny * 0.92 + dy * 0.38   # needles lean towards the tip
                cv.stroke((px, py), (px + fx * nl, py + fy * nl), 4.6, 2.6,
                          mix(HEMLOCK_DARK, HEMLOCK_LIGHT, rng.random() ** 1.3))


def draw_bamboo_fan(cv: Canvas, rng) -> None:
    """A dwarf-bamboo cane top seen from the side: a short cane, a fan of long lance-shaped leaves,
    some with pale withered tips."""
    w, h = cv.w, cv.h
    bx, by = w * 0.5, h * 0.99
    tx, ty = w * 0.5 + rng.uniform(-30, 30), h * 0.45
    cv.stroke((bx, by), (tx, ty), 7, 5, (0.45, 0.47, 0.22))
    for k in range(rng.randint(6, 9)):
        s = rng.uniform(0.35, 1.0)
        px, py = bx + (tx - bx) * s, by + (ty - by) * s
        ang = rng.choice((-1, 1)) * rng.uniform(0.25, 1.25)
        L = rng.uniform(0.38, 0.55) * h
        col = mix(BAMBOO_DARK, BAMBOO_LIGHT, rng.random())
        cv.leaf((px, py), ang, L, L * 0.13, col, shine=1.15, power=0.55)
        if rng.random() < 0.35:                         # a withered tip
            tip = (px + math.sin(ang) * L * 0.72, py - math.cos(ang) * L * 0.72)
            cv.leaf(tip, ang, L * 0.28, L * 0.08, BAMBOO_DRY, shine=1.0, power=0.5)


def periodic_noise(shape, rng, sx=1.0, sy=1.0, power=1.8, cutoff=0.25) -> np.ndarray:
    """Tileable noise in 0..1 (filtered in Fourier space); ``sy`` < 1 stretches it along the trunk."""
    h, w = shape
    spec = np.fft.fft2(rng.standard_normal(shape))
    fy = np.fft.fftfreq(h)[:, None] / sy
    fx = np.fft.fftfreq(w)[None, :] / sx
    f = np.sqrt(fx * fx + fy * fy)
    filt = np.where(f > 0, 1.0 / np.maximum(f, 1e-3) ** power, 0.0) * np.exp(-(f / cutoff) ** 2)
    n = np.real(np.fft.ifft2(spec * filt))
    return ((n - n.min()) / (n.max() - n.min())).astype(np.float32)


def bark(rng, kind: str, w=512, h=1024) -> np.ndarray:
    big = periodic_noise((h, w), rng, sx=1.0, sy=0.25, cutoff=0.05)
    fine = periodic_noise((h, w), rng, sx=1.0, sy=0.5, power=1.2, cutoff=0.4)
    if kind == "pine_lower":        # grey-brown plates split by deep dark fissures
        plates, cracks, edge = (0.38, 0.32, 0.27), (0.11, 0.08, 0.07), 0.42
    elif kind == "pine_upper":      # thin orange-red flaking bark
        plates, cracks, edge = (0.64, 0.35, 0.18), (0.44, 0.22, 0.12), 0.30
        big = periodic_noise((h, w), rng, sx=1.0, sy=0.6, cutoff=0.08)
    elif kind == "hemlock":         # dark reddish-brown, deeply furrowed
        plates, cracks, edge = (0.33, 0.22, 0.16), (0.10, 0.07, 0.06), 0.45
    else:
        raise ValueError(kind)
    if kind in ("pine_lower", "hemlock"):
        # furrows: dark lines along the contours of noise stretched up the trunk, two scales
        n1 = periodic_noise((h, w), rng, sx=1.0, sy=0.16, power=1.6, cutoff=0.10)
        n2 = periodic_noise((h, w), rng, sx=1.0, sy=0.22, power=1.4, cutoff=0.22)
        crack = np.maximum(np.clip(1 - np.abs(n1 - 0.5) * 2 / 0.13, 0, 1),
                           0.7 * np.clip(1 - np.abs(n2 - 0.5) * 2 / 0.07, 0, 1))
        t = (1 - crack)[..., None]
    else:
        t = np.clip((big - edge) / 0.12, 0, 1)[..., None]
    rgb = np.asarray(cracks) * (1 - t) + np.asarray(plates) * t
    rgb = rgb * (0.8 + 0.4 * fine[..., None])
    a = np.ones((h, w, 1), np.float32)
    return np.dstack([np.clip(rgb, 0, 1).astype(np.float32), a])


def culm(w=256, h=512) -> np.ndarray:
    """A bamboo cane, one node per tile (tile = 0.25 m): green-yellow, a dark node ring with a pale
    sheath scar under it."""
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    base = np.asarray((0.43, 0.46, 0.20), np.float32)
    rgb = np.repeat((base * (0.85 + 0.25 * v))[:, None, :], w, axis=1).reshape(h, w, 3)
    rgb[:8] = (0.24, 0.24, 0.12)
    rgb[8:40] = (0.60, 0.55, 0.34)
    return np.dstack([rgb, np.ones((h, w, 1), np.float32)])


SPECIES_TEX = {
    "RedPine": dict(foliage=(draw_pine_tuft, PINE_DARK), bark="pine_lower", upper="pine_upper"),
    "Hemlock": dict(foliage=(draw_hemlock_spray, HEMLOCK_DARK), bark="hemlock"),
    "DwarfBamboo": dict(foliage=(draw_bamboo_fan, BAMBOO_DARK), culm=True),
}


def save_png(arr: np.ndarray, path: str):
    h, w = arr.shape[:2]
    name = os.path.splitext(os.path.basename(path))[0]
    img = bpy.data.images.get(name) or bpy.data.images.new(name, w, h, alpha=True)
    if tuple(img.size) != (w, h):
        img.scale(w, h)
    img.pixels.foreach_set(np.ascontiguousarray(np.flipud(arr)).astype(np.float32).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def make_textures(species: str, out: str, seed: int) -> dict:
    spec = SPECIES_TEX[species]
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    imgs = {}
    draw, base = spec["foliage"]
    imgs["Foliage"] = save_png(atlas(draw, base, rng), os.path.join(out, f"T_VIVID2_{species}_Foliage.png"))
    if spec.get("culm"):
        imgs["Culm"] = save_png(culm(), os.path.join(out, f"T_VIVID2_{species}_Culm.png"))
    else:
        imgs["Bark"] = save_png(bark(nrng, spec["bark"]), os.path.join(out, f"T_VIVID2_{species}_Bark.png"))
    if spec.get("upper"):
        imgs["BarkUpper"] = save_png(bark(nrng, spec["upper"]), os.path.join(out, f"T_VIVID2_{species}_BarkUpper.png"))
    return imgs


# -- geometry --------------------------------------------------------------------------------------------

def frames(pts):
    """Tangents and parallel-transported normals along a polyline."""
    tans = []
    for i in range(len(pts)):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        tans.append((b - a).normalized())
    ref = Vector((1, 0, 0)) if abs(tans[0].x) < 0.9 else Vector((0, 1, 0))
    n = tans[0].cross(ref).normalized()
    norms = [n]
    for i in range(1, len(pts)):
        n = (tans[i - 1].rotation_difference(tans[i]) @ n).normalized()
        norms.append(n)
    return tans, norms


def along(pts, t: float) -> tuple:
    """The point and the tangent at fraction ``t`` of a polyline's length."""
    seg = [(pts[i + 1] - pts[i]).length for i in range(len(pts) - 1)]
    goal, acc = t * sum(seg), 0.0
    for i, L in enumerate(seg):
        if acc + L >= goal or i == len(seg) - 1:
            f = 0.0 if L == 0 else min(1.0, (goal - acc) / L)
            return pts[i].lerp(pts[i + 1], f), (pts[i + 1] - pts[i]).normalized()
        acc += L
    return pts[-1], (pts[-1] - pts[-2]).normalized()


def horiz(v: Vector) -> Vector:
    h = Vector((v.x, v.y, 0.0))
    return h.normalized() if h.length > 1e-6 else Vector((1, 0, 0))


def unit_dir(az: float, elev: float) -> Vector:
    return Vector((math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)))


def bent(start: Vector, d0: Vector, length: float, segs: int, rng, up=0.0, droop=0.0, wander=0.08) -> list:
    """A limb from ``start``: it begins along ``d0`` and turns ``up`` radians towards the sky (or ``droop``
    towards the ground) by its end, wandering a little."""
    pts, d, step = [start.copy()], d0.normalized(), length / segs
    for _ in range(segs):
        side = horiz(d).cross(UP)
        turn = (up - droop) / segs
        d = (d + UP * turn + side * rng.uniform(-wander, wander) + Vector(
            (0, 0, rng.uniform(-wander, wander) * 0.5))).normalized()
        pts.append(pts[-1] + d * step)
    return pts


class Builder:
    """One mesh: tubes (bark) and cards (foliage), with UVs and the ``Col`` shade attribute.

    ``split`` breaks every foliage card into smaller ones scattered over it: (how many, their size as a
    share of the card's, how far they tilt in degrees, how far they leave its plane as a share of its
    size). From survey height a pixel is about 5 cm, so a whole 1-2 m card shrinks to a solid patch; small
    tilted cards leave gaps and shadows between them. They draw from their own random stream, so the
    split never changes where the tree's limbs and cards are."""

    def __init__(self, name: str, slots, split=None, seed: int = 0) -> None:
        self.name, self.slots = name, list(slots)
        self.split, self.leaf_rng = split, random.Random(seed * 7919 + 13)
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.col = self.bm.loops.layers.color.new("Col")
        self.cards = 0

    def slot(self, name: str) -> int:
        return self.slots.index(name)

    def tube(self, pts, radii, sides, mat, tile=(0.6, 1.2), shade=1.0) -> None:
        """A tapered tube along ``pts``; ``mat`` is a slot index or a function of the segment index."""
        tans, norms = frames(pts)
        bm = self.bm
        rings, dist = [], [0.0]
        for i in range(1, len(pts)):
            dist.append(dist[-1] + (pts[i] - pts[i - 1]).length)
        u_rep = max(1, round(2 * math.pi * radii[0] / tile[0]))
        for p, t, n, r in zip(pts, tans, norms, radii):
            b = t.cross(n)
            rings.append([bm.verts.new(p + (n * math.cos(a) + b * math.sin(a)) * r)
                          for a in (2 * math.pi * k / sides for k in range(sides))])
        for i in range(len(pts) - 1):
            m = mat(i) if callable(mat) else mat
            for k in range(sides):
                k2 = (k + 1) % sides
                f = bm.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
                f.material_index = m
                uvs = ((k / sides, dist[i]), ((k + 1) / sides, dist[i]), ((k + 1) / sides, dist[i + 1]),
                       (k / sides, dist[i + 1]))
                for loop, (u, d) in zip(f.loops, uvs):
                    loop[self.uv].uv = (u * u_rep, d / tile[1])
                    loop[self.col] = (shade, shade, shade, 1.0)
        tip = bm.faces.new(rings[-1][::-1])                    # close the tip
        tip.material_index = mat(len(pts) - 2) if callable(mat) else mat
        for loop in tip.loops:
            loop[self.uv].uv = (0.0, 0.0)
            loop[self.col] = (shade, shade, shade, 1.0)

    def card(self, anchor: Vector, x: Vector, y: Vector, w: float, h: float, cell: int, shade: float,
             centred: bool = False) -> None:
        """A foliage quad ``w`` wide along ``x`` and ``h`` tall along ``y``, its bottom edge centred on
        ``anchor`` (or its centre, if ``centred``), showing atlas cell ``cell``."""
        if self.split:
            n, rel, tilt, out = self.split
            r, xn, yn = self.leaf_rng, x.normalized(), y.normalized()
            zn = xn.cross(yn)
            base = anchor - yn * (h / 2) if centred else anchor
            for _ in range(n):
                a, rad = r.uniform(0, 2 * math.pi), math.sqrt(r.random()) * 0.5
                u, v = math.cos(a) * rad, 0.5 + math.sin(a) * rad        # in the card: a disc, not its corners
                off = r.uniform(-out, out)
                c = base + xn * (u * w) + yn * (v * h) + zn * (off * h)
                # turned within the card (fanning out from its foot) and tilted out of its plane
                turn = u * 1.6 + r.uniform(-0.5, 0.5)
                yd = yn * math.cos(turn) + xn * math.sin(turn)
                xd = xn * math.cos(turn) - yn * math.sin(turn)
                t1, t2 = (math.radians(r.uniform(-tilt, tilt)) for _ in range(2))
                yd = yd * math.cos(t1) + zn * math.sin(t1)
                xd = xd * math.cos(t2) + zn * math.sin(t2)
                size = rel * r.uniform(0.8, 1.2)
                lit = shade * r.uniform(0.72, 1.08) * (1.0 + 0.5 * off * (1.0 if zn.z >= 0 else -1.0))
                self._quad(c - yd.normalized() * (h * size / 2), xd, yd, w * size, h * size, r.randrange(4), lit)
            return
        self._quad(anchor - y.normalized() * (h / 2) if centred else anchor, x, y, w, h, cell, shade)

    def _quad(self, o: Vector, x: Vector, y: Vector, w: float, h: float, cell: int, shade: float) -> None:
        x, y = x.normalized() * (w / 2), y.normalized() * h
        vs = [self.bm.verts.new(p) for p in (o - x, o + x, o + x + y, o - x + y)]
        f = self.bm.faces.new(vs)
        f.material_index = self.slot("Foliage")
        u0, v0 = cell_uv(cell)
        s = max(0.0, min(1.0, shade))
        for loop, uv in zip(f.loops, ((u0, v0), (u0 + 0.5, v0), (u0 + 0.5, v0 + 0.5), (u0, v0 + 0.5))):
            loop[self.uv].uv = uv
            loop[self.col] = (s, s, s, 1.0)
        self.cards += 1

    def crossed(self, anchor, axis, w, h, cell, shade, rng, centred=False) -> None:
        """Two cards crossing along ``axis`` (a shoot seen from any side)."""
        x1 = axis.cross(unit_dir(rng.uniform(0, 2 * math.pi), 0.0))
        if x1.length < 1e-6:
            x1 = axis.cross(Vector((1, 0, 0)))
        x1.normalize()
        x2 = axis.cross(x1).normalized()
        self.card(anchor, x1, axis, w, h, cell, shade, centred)
        self.card(anchor, x2, axis, w, h, (cell + 1) % 4, shade, centred)

    def finish(self, materials) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(self.name)
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-5)
        self.bm.to_mesh(mesh)
        self.bm.free()
        for s in self.slots:
            mesh.materials.append(materials[s])
        obj = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj


def trunk(rng, height: float, r0: float, lean: float, segs: int = 12) -> tuple:
    """Points and radii of a trunk from 0.5 m below ground to ``height``, gently curved and tapering."""
    top = Vector((rng.uniform(-1, 1) * lean, rng.uniform(-1, 1) * lean, height))
    sway = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)) * 0.25
    pts, radii = [], []
    for i in range(segs + 1):
        t = i / segs
        z = -0.5 + (height + 0.5) * t
        p = Vector((top.x * t * t, top.y * t * t, z)) + sway * math.sin(math.pi * t)
        pts.append(p)
        flare = 1.0 + 0.35 * max(0.0, 1 - (z + 0.5) / 1.5)   # root flare at the foot
        radii.append(max(0.03, r0 * (1 - 0.88 * t) ** 1.1 * flare))
    return pts, radii


def red_pine(name, seed, height, crown_r, r0, mats) -> bpy.types.Object:
    rng = random.Random(seed)
    b = Builder(name, ["Bark", "BarkUpper", "Foliage"], SPLIT["RedPine"], seed)
    pts, radii = trunk(rng, height * 0.93, r0, lean=0.6)
    upper_from = int(len(pts) * 0.55)
    b.tube(pts, radii, 10, lambda i: 1 if i >= upper_from else 0)

    def pad(centre, outward, scale):
        """A cloud of needle tufts at a branch end: flat-topped, as red pine foliage sits in layers."""
        for _ in range(rng.randint(18, 26)):
            ang, rr = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * 1.35 * scale
            off = Vector((math.cos(ang) * rr, math.sin(ang) * rr, rng.uniform(-0.3, 0.4) * scale))
            tilt = math.radians(rng.uniform(15, 60))
            axis = (UP * math.cos(tilt) + (horiz(outward + off * 0.6)) * math.sin(tilt)).normalized()
            size = rng.uniform(0.95, 1.35)
            shade = rng.uniform(0.7, 1.0) * (0.82 + 0.18 * (off.z / (0.4 * scale) if off.z > 0 else 0))
            b.crossed(centre + off - axis * 0.3 * size, axis, size * 0.95, size, rng.randrange(4), shade, rng)

    for k in range(rng.randint(14, 19)):
        hf = rng.uniform(0.58, 0.93)
        start, _ = along(pts, hf)
        az = k * GOLDEN * 2 + rng.uniform(-0.4, 0.4)
        elev = math.radians(rng.uniform(12, 38) + (hf - 0.58) * 60)
        L = crown_r * rng.uniform(0.65, 1.0) * (1.2 - 0.8 * (hf - 0.58) / 0.35)
        limb = bent(start, unit_dir(az, elev), L, 5, rng, up=0.35, wander=0.1)
        r_a = min(0.16, 0.45 * radii[min(len(radii) - 1, int(hf * len(radii)))])
        b.tube(limb, [r_a * (1 - 0.8 * i / 5) for i in range(6)], 6, 1)
        out = horiz(limb[-1] - limb[0])
        for s in sorted(rng.sample((0.4, 0.6, 0.8, 1.0), rng.randint(2, 3))):
            c, _ = along(limb, s)
            pad(c + UP * 0.25, out, rng.uniform(0.8, 1.1))
        for _ in range(rng.randint(1, 2)):                # a side branch with its own pad
            p, tan = along(limb, rng.uniform(0.35, 0.7))
            side = bent(p, (horiz(tan).cross(UP) * rng.choice((-1, 1)) + tan + UP * 0.3), L * 0.45, 3, rng,
                        up=0.3, wander=0.1)
            b.tube(side, [r_a * 0.45 * (1 - 0.7 * i / 3) for i in range(4)], 5, 1)
            pad(side[-1] + UP * 0.2, horiz(side[-1] - side[0]), rng.uniform(0.7, 0.95))
    pad(pts[-1] + UP * 0.2, Vector((1, 0, 0)), 1.1)
    return b.finish(mats)


def hemlock(name, seed, height, crown_r, r0, mats) -> bpy.types.Object:
    rng = random.Random(seed)
    b = Builder(name, ["Bark", "Foliage"], SPLIT["Hemlock"], seed)
    pts, radii = trunk(rng, height - 1.4, r0, lean=0.25, segs=14)
    b.tube(pts, radii, 10, 0)
    # the drooping leader: the top 1.8 m arches over
    lead = bent(pts[-1], (UP + horiz(Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0))) * 0.2), 1.9, 4, rng,
                droop=1.3, wander=0.02)
    b.tube(lead, [radii[-1] * (1 - 0.8 * i / 4) for i in range(5)], 6, 0)
    hb = height * rng.uniform(0.25, 0.33)
    z, k = hb, 0
    while z < height - 1.6:
        frac = (z - hb) / (height - hb)
        L = crown_r * (1 - frac) ** 0.85 + 0.45 + rng.uniform(-0.3, 0.3)
        start, _ = along(pts, (z + 0.5) / (height - 1.4 + 0.5))
        az = k * GOLDEN * 2 + rng.uniform(-0.3, 0.3)
        elev = math.radians(rng.uniform(-14, 2) + 10 * frac)
        segs = max(3, int(L / 0.8))
        limb = bent(start, unit_dir(az, elev), L, segs, rng, droop=0.25, wander=0.06)
        r_a = 0.025 + 0.06 * L / crown_r
        b.tube(limb, [r_a * (1 - 0.75 * i / segs) for i in range(segs + 1)], 5, 0)
        n_spray = max(2, int(L / 0.32))
        for j in range(n_spray):
            t = 0.1 + 0.9 * j / max(n_spray - 1, 1)
            p, tan = along(limb, t)
            y = horiz(tan)
            x = y.cross(UP)
            size = rng.uniform(1.4, 1.9) * (0.65 + 0.35 * min(1.0, L / crown_r)) * (1.0 - 0.35 * t)
            shade = (0.5 + 0.5 * t) * (0.75 + 0.25 * frac) * rng.uniform(0.9, 1.05)
            # sprays fan out flat on both sides of the branch, sagging a little; one on top now and then
            for sgn in (-1, 1):
                roll = math.radians(sgn * rng.uniform(8, 24))
                pitch = math.radians(rng.uniform(-16, 2))
                xr = (x * math.cos(roll) + UP * math.sin(roll)).normalized()
                yr = (y * math.cos(pitch) + UP * math.sin(pitch)).normalized()
                b.card(p + x * sgn * size * 0.28, xr, yr, size * 0.75, size, rng.randrange(4), shade,
                       centred=True)
            if rng.random() < 0.4:
                b.card(p + UP * rng.uniform(0.1, 0.25), x, y, size * 0.8, size * 0.9, rng.randrange(4),
                       shade * 1.08, centred=True)
        z += rng.uniform(0.3, 0.45)
        k += 1
    for i in range(1, len(lead)):                         # small sprays on the leader
        p = lead[i]
        b.card(p, Vector((1, 0, 0)), Vector((0, 1, 0)), 0.6, 0.6, rng.randrange(4), 1.0, centred=True)
    return b.finish(mats)


def dwarf_bamboo(name, seed, height, radius, canes, mats) -> bpy.types.Object:
    rng = random.Random(seed)
    b = Builder(name, ["Culm", "Foliage"])
    patches = []                                          # overlapping patches: an uneven outline, not a disc
    for _ in range(5):
        a, r0 = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * radius * 0.65
        patches.append((math.cos(a) * r0, math.sin(a) * r0, radius * rng.uniform(0.3, 0.6)))
    for _ in range(canes):
        px, py, pr = rng.choice(patches)
        ang, off = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * pr
        base = Vector((px + math.cos(ang) * off, py + math.sin(ang) * off, -0.05))
        rr = min(radius, math.hypot(base.x, base.y))
        out = horiz(base + Vector((rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), 0)))
        lean = math.radians(rng.uniform(4, 22) * (0.4 + rr / radius))
        h = height * rng.uniform(0.6, 1.0)
        cane = bent(base, (UP * math.cos(lean) + out * math.sin(lean)), h, 4, rng, droop=rng.uniform(0, 0.25),
                    wander=0.03)
        b.tube(cane, [0.007 * (1 - 0.5 * i / 4) for i in range(5)], 3, 0, tile=(0.05, 0.25))
        for j in range(rng.randint(9, 14)):
            s = rng.uniform(0.3, 1.0) ** 0.8
            p, tan = along(cane, s)
            # every way round, so a clump is leafy in the middle too (all outwards, it was a ring from above)
            fan = tan * 0.35 + unit_dir(rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(-25, 30)))
            fan.normalize()
            x = fan.cross(UP)
            if x.length < 1e-6:
                x = Vector((1, 0, 0))
            shade = rng.uniform(0.7, 1.0) * (0.72 + 0.28 * s)
            sz = rng.uniform(0.85, 1.15) * min(1.0, 0.5 + height / 3)
            b.card(p, x, fan, 0.32 * sz, 0.46 * sz, rng.randrange(4), shade)
    return b.finish(mats)


# How each species' foliage cards are split (see Builder); the bamboo's are small already.
SPLIT = {"RedPine": (3, 0.55, 28, 0.2), "Hemlock": (14, 0.26, 35, 0.2)}

# name -> (species, builder, kwargs); seeds are fixed per mesh
MESHES = {
    "RedPine_A": ("RedPine", red_pine, dict(seed=11, height=26.0, crown_r=4.2, r0=0.34)),
    "RedPine_B": ("RedPine", red_pine, dict(seed=12, height=22.0, crown_r=3.6, r0=0.28)),
    "Hemlock_A": ("Hemlock", hemlock, dict(seed=21, height=30.0, crown_r=4.6, r0=0.42)),
    "Hemlock_B": ("Hemlock", hemlock, dict(seed=22, height=24.0, crown_r=3.8, r0=0.32)),
    "DwarfBamboo_A": ("DwarfBamboo", dwarf_bamboo, dict(seed=51, height=1.8, radius=1.3, canes=150)),
    "DwarfBamboo_B": ("DwarfBamboo", dwarf_bamboo, dict(seed=52, height=1.2, radius=1.0, canes=110)),
    "DwarfBamboo_C": ("DwarfBamboo", dwarf_bamboo, dict(seed=53, height=0.7, radius=0.7, canes=70)),
}
TEX_SEEDS = {"RedPine": 101, "Hemlock": 102, "DwarfBamboo": 105}


def texture_material(mat, img, foliage: bool) -> None:
    """Make ``mat`` a Cycles material for the previews: texture x the ``Col`` shade, alpha from the texture."""
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Col"
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(tex.outputs["Color"], mul.inputs[6])
    nt.links.new(attr.outputs["Color"], mul.inputs[7])
    nt.links.new(mul.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85 if foliage else 0.95
    bsdf.inputs["Specular IOR Level"].default_value = 0.2
    if foliage:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])


def export(obj, out_dir: str) -> str:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    path = os.path.join(out_dir, obj.name + ".fbx")
    bpy.ops.export_scene.fbx(
        filepath=path, use_selection=True, object_types={"MESH"}, apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_NONE", global_scale=1.0, axis_forward="-Z", axis_up="Y",
        use_mesh_modifiers=False, mesh_smooth_type="FACE", use_tspace=False, add_leaf_bones=False,
        colors_type="SRGB", bake_anim=False)
    return path


def digest(obj) -> str:
    co = np.empty(len(obj.data.vertices) * 3, np.float64)
    obj.data.vertices.foreach_get("co", co)
    return hashlib.sha1(np.round(co, 4).tobytes()).hexdigest()[:12]


# -- previews ----------------------------------------------------------------------------------------------

def preview(objs: dict, out_dir: str) -> None:
    """Cycles renders: the meshes in a row from the side and from above, and a stand of them as the
    Payload camera sees it from 55 m (80 degree field of view) and from an oblique angle."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 24
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.cycles.transparent_max_bounces = 32
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.66, 0.82, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    sc.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = 3.5, math.radians(1.0)
    sun.rotation_euler = (math.radians(30), 0, math.radians(200))   # 60 degrees up, from the south-west
    bpy.context.collection.objects.link(sun)

    ground_mat = bpy.data.materials.new("ground")
    ground_mat.use_nodes = True
    nt = ground_mat.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.08
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.10, 0.07, 0.045, 1)
    ramp.color_ramp.elements[1].color = (0.16, 0.14, 0.07, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    nt.nodes["Principled BSDF"].inputs["Roughness"].default_value = 1.0

    def plane(name, size, loc=(0, 0, 0), mat=ground_mat):
        me = bpy.data.meshes.new(name)
        h = size / 2
        me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
        ob = bpy.data.objects.new(name, me)
        ob.location = loc
        me.materials.append(mat)
        bpy.context.collection.objects.link(ob)
        return ob

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam

    def shoot(fname, loc, look_at=None, ortho=None, res=(1600, 700), fov=None):
        cam.location = Vector(loc)
        if look_at is None:
            cam.rotation_euler = (0, 0, 0)
        else:
            cam.rotation_euler = (Vector(look_at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        cam.data.type = "ORTHO" if ortho else "PERSP"
        if ortho:
            cam.data.ortho_scale = ortho
        if fov:
            cam.data.sensor_fit, cam.data.angle = "HORIZONTAL", math.radians(fov)
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = os.path.join(out_dir, fname)
        bpy.ops.render.render(write_still=True)
        print(f"preview: {sc.render.filepath}")

    # 1. the row
    names = list(objs)
    xs, x = [], 0.0
    for n in names:
        w = objs[n].dimensions.x
        x += w / 2 + 2.0
        xs.append(x)
        objs[n].location = (x, 0, 0)
        x += w / 2
    row_len = x + 2.0
    g = plane("row_ground", 1.0, (row_len / 2, 0, 0))
    g.scale = (row_len + 20, 40, 1)
    shoot("trees_side.png", (row_len / 2, -120, 16), (row_len / 2, 0, 16), ortho=row_len + 6, res=(2000, 680))
    shoot("trees_top.png", (row_len / 2, 0, 80), ortho=row_len + 6, res=(2000, 320))
    bam = [xs[i] for i, n in enumerate(names) if n.startswith("DwarfBamboo")]
    if bam:
        mid = (bam[0] + bam[-1]) / 2
        shoot("bamboo_close.png", (mid, -7.5, 2.4), (mid, 0, 0.6), fov=50, res=(1400, 600))
    bpy.data.objects.remove(g)

    # 2. a stand on a 140 m square, seen as the drone sees it (needs every species: not with --only)
    if not all(any(n.startswith(sp) for n in names) for sp in SPECIES_TEX):
        return
    for o in objs.values():
        o.location = (0, 0, -1000)                          # keep the originals out of the shot
    rng = random.Random(7)
    plane("ground", 140.0)
    trail_mat = bpy.data.materials.new("trail")
    trail_mat.use_nodes = True
    trail_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.24, 0.18, 0.12, 1)
    trail = plane("trail", 1.0, (0, 6, 0.02), mat=trail_mat)
    trail.scale, trail.rotation_euler = (140, 1.2, 1), (0, 0, math.radians(18))
    weights = [("RedPine", 0.5), ("Hemlock", 0.5)]
    trees = {sp: [n for n in names if n.startswith(sp)] for sp, _ in weights}
    placed = []
    trail_dir = Vector((math.cos(math.radians(18)), math.sin(math.radians(18)), 0))
    for _ in range(4000):
        p = Vector((rng.uniform(-68, 68), rng.uniform(-68, 68), 0))
        if abs((p - Vector((0, 6, 0))).cross(trail_dir).z) < 3.0:
            continue                                        # the trail's corridor stays clear
        if abs(p.x - 18) < 9 and abs(p.y + 22) < 9:
            continue                                        # a clearing
        if all((p - q).length > 5.2 for q, _ in placed):
            r = rng.random()
            acc = 0.0
            for sp, wgt in weights:
                acc += wgt
                if r <= acc:
                    break
            placed.append((p, rng.choice(trees[sp])))
    bamboo = [n for n in names if n.startswith("DwarfBamboo")]
    for _ in range(2600):
        p = Vector((rng.uniform(-68, 68), rng.uniform(-68, 68), 0))
        if abs((p - Vector((0, 6, 0))).cross(trail_dir).z) < 1.2:
            continue
        placed.append((p, rng.choice(bamboo)))
    for i, (p, n) in enumerate(placed):
        ob = bpy.data.objects.new(f"inst{i}", objs[n].data)
        ob.location = p
        ob.rotation_euler = (0, 0, rng.uniform(0, 2 * math.pi))
        s = rng.uniform(0.9, 1.1)
        ob.scale = (s, s, s)
        bpy.context.collection.objects.link(ob)
    red = bpy.data.materials.new("person")
    red.use_nodes = True
    red.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.6, 0.05, 0.04, 1)
    person = bpy.data.objects.new("person", bpy.data.meshes.new("person"))
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(person.data)
    bm.free()
    person.data.materials.append(red)
    person.location, person.scale = (18, -22, 0.15), (1.75, 0.5, 0.3)   # a person lying in the clearing
    bpy.context.collection.objects.link(person)
    print(f"stand: {sum(1 for _, n in placed if not n.startswith('DwarfBamboo'))} trees, "
          f"{sum(1 for _, n in placed if n.startswith('DwarfBamboo'))} bamboo clumps")
    shoot("stand_drone_55m.png", (0, 0, 55), fov=80, res=(1200, 900))
    shoot("stand_oblique.png", (-60, -60, 38), (0, 0, 6), fov=60, res=(1400, 800))


def main(argv) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview")
    ap.add_argument("--only", help="comma-separated mesh names, e.g. RedPine_A,Hemlock_A")
    args = ap.parse_args(argv)
    args.out = os.path.abspath(args.out)  # Blender saves images with a relative path nowhere useful
    os.makedirs(args.out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system, sc.unit_settings.scale_length = "METRIC", 1.0
    wanted = set(args.only.split(",")) if args.only else set(MESHES)
    species = sorted({MESHES[n][0] for n in wanted})
    # The meshes are exported with plain named materials: for a textured one, the FBX would store the
    # texture's absolute path, user folder included. Unreal's materials are made by the build tool.
    imgs = {sp: make_textures(sp, args.out, TEX_SEEDS[sp]) for sp in species}
    mats = {sp: {slot: bpy.data.materials.new(f"{sp}_{slot}") for slot in imgs[sp]} for sp in species}
    objs = {}
    for name, (sp, build, kw) in MESHES.items():
        if name not in wanted:
            continue
        obj = build(f"VIVID2_{name}", mats=mats[sp], **kw)
        d = obj.dimensions
        tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
        print(f"{obj.name}: {d.x:.1f} x {d.y:.1f} x {d.z:.1f} m, {tris} triangles, digest {digest(obj)} -> "
              f"{export(obj, args.out)}")
        objs[name] = obj
    if args.preview:
        for sp in species:
            for slot, img in imgs[sp].items():
                texture_material(mats[sp][slot], img, slot == "Foliage")
        os.makedirs(args.preview, exist_ok=True)
        preview(objs, args.preview)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
