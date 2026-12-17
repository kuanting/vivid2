"""Small mesh tools for VIVID 2 Gz worlds: numpy only, deterministic, written as Wavefront OBJ + MTL or as
binary glTF (GLB, for foliage: Gazebo honours glTF's alpha cutout, not OBJ's).

Gazebo loads both through assimp. Everything here is in Gazebo's
world frame: x east, y north, z up, metres. A ``MeshBuilder`` collects triangles per material and writes one
OBJ; the same input always gives the same bytes (fixed number formats, no dict-order surprises).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_ICO: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def icosphere(subdiv: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """A unit sphere: (vertices (N, 3), faces (M, 3)); 12 vertices / 20 faces, then x4 faces per level."""
    if subdiv in _ICO:
        return _ICO[subdiv][0].copy(), _ICO[subdiv][1].copy()
    t = (1.0 + math.sqrt(5.0)) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
         (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    faces = list(f)
    for _ in range(subdiv):
        mid: Dict[Tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in mid:
                p = verts[a] + verts[b]
                verts.append(p / np.linalg.norm(p))
                mid[key] = len(verts) - 1
            return mid[key]

        nf = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = nf
    out = (np.array(verts, float), np.array(faces, np.int64))
    _ICO[subdiv] = out
    return out[0].copy(), out[1].copy()


def prism(n: int, r0: float, r1: float, z0: float, z1: float, caps: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """A frustum around the z axis: ``n`` sides, radius ``r0`` at ``z0`` and ``r1`` at ``z1`` (r1 = 0: a cone)."""
    a = np.arange(n) * 2.0 * math.pi / n
    ring0 = np.stack([r0 * np.cos(a), r0 * np.sin(a), np.full(n, z0)], 1)
    if r1 <= 0.0:
        v = np.vstack([ring0, [[0.0, 0.0, z1]]])
        f = [(i, (i + 1) % n, n) for i in range(n)]
    else:
        ring1 = np.stack([r1 * np.cos(a), r1 * np.sin(a), np.full(n, z1)], 1)
        v = np.vstack([ring0, ring1])
        f = []
        for i in range(n):
            j = (i + 1) % n
            f += [(i, j, n + j), (i, n + j, n + i)]
        if caps:
            v = np.vstack([v, [[0.0, 0.0, z0], [0.0, 0.0, z1]]])
            c0, c1 = 2 * n, 2 * n + 1
            for i in range(n):
                j = (i + 1) % n
                f += [(j, i, c0), (n + i, n + j, c1)]
    return np.asarray(v, float), np.array(f, np.int64)


def box(sx: float, sy: float, sz: float) -> Tuple[np.ndarray, np.ndarray]:
    """An axis-aligned box centred on the origin."""
    x, y, z = sx / 2.0, sy / 2.0, sz / 2.0
    v = np.array([[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z],
                  [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]], float)
    f = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                  (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)], np.int64)
    return v, f


def rot_z(v: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return v @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Area-weighted smooth normals."""
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return n / ln


class MeshBuilder:
    """Triangles grouped by material, written as one OBJ (+ its MTL). Normals are smooth within each part."""

    def __init__(self) -> None:
        self.parts: Dict[str, List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]] = {}

    def add(self, material: str, v: np.ndarray, f: np.ndarray, uv: Optional[np.ndarray] = None,
            normals: Optional[np.ndarray] = None) -> None:
        """``normals``: per-vertex normals to use instead of the part's own smooth ones (e.g. a ground tile's,
        taken from the whole map so neighbouring tiles shade alike at their shared edge)."""
        self.parts.setdefault(material, []).append((np.asarray(v, float), np.asarray(f, np.int64),
                                                    None if uv is None else np.asarray(uv, float),
                                                    None if normals is None else np.asarray(normals, float)))

    @property
    def n_triangles(self) -> int:
        return int(sum(len(p[1]) for parts in self.parts.values() for p in parts))

    def write(self, obj_path: Path, materials: Dict[str, Dict[str, object]], digits: int = 3) -> None:
        """Writes ``obj_path`` and ``obj_path.with_suffix('.mtl')``. ``materials[name]`` holds ``kd`` (RGB 0-1)
        and optionally ``map_kd`` (a texture file name next to the OBJ)."""
        obj_path = Path(obj_path)
        mtl_path = obj_path.with_suffix(".mtl")
        fmt = f"{{:.{digits}f}}"
        lines = [f"mtllib {mtl_path.name}"]
        base_v = base_vt = 0
        for name in sorted(self.parts):
            lines.append(f"o {name}")
            lines.append(f"usemtl {name}")
            for v, f, uv, nrm in self.parts[name]:
                n = vertex_normals(v, f) if nrm is None else nrm
                lines += ["v " + " ".join(fmt.format(x) for x in p) for p in v]
                lines += ["vn " + " ".join(f"{x:.3f}" for x in p) for p in n]
                if uv is not None:
                    lines += ["vt " + " ".join(f"{x:.5f}" for x in p) for p in uv]
                    lines += [f"f {a + base_v + 1}/{a + base_vt + 1}/{a + base_v + 1} "
                              f"{b + base_v + 1}/{b + base_vt + 1}/{b + base_v + 1} "
                              f"{c + base_v + 1}/{c + base_vt + 1}/{c + base_v + 1}" for a, b, c in f]
                    base_vt += len(uv)
                else:
                    lines += [f"f {a + base_v + 1}//{a + base_v + 1} {b + base_v + 1}//{b + base_v + 1} "
                              f"{c + base_v + 1}//{c + base_v + 1}" for a, b, c in f]
                base_v += len(v)
        obj_path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
        mtl = []
        for name in sorted(self.parts):
            m = materials[name]
            kd = m.get("kd", (0.8, 0.8, 0.8))
            mtl += [f"newmtl {name}", "Ka 0.000 0.000 0.000",
                    "Kd " + " ".join(f"{float(x):.4f}" for x in kd),  # type: ignore[union-attr]
                    "Ks 0.000 0.000 0.000", "Ns 1.0", "d 1.0", "illum 1"]
            if m.get("map_kd"):
                mtl.append(f"map_Kd {m['map_kd']}")
            mtl.append("")
        mtl_path.write_text("\n".join(mtl), encoding="ascii", newline="\n")


def write_glb(path: Path, builder: "MeshBuilder", materials: Dict[str, Dict[str, object]],
              y_up: bool = False) -> None:
    """``builder``'s parts as one binary glTF (one primitive per material). ``materials[name]``: ``kd`` (RGB),
    optionally ``texture`` (PNG bytes, embedded; RGBA for leaves with gaps) and ``mask`` (alpha cutout at 0.5:
    Gazebo then draws only the texture's opaque pixels, so you can see through a crown; two-sided unless
    ``double_sided`` is False). Vertices are in
    Gazebo's frame (z up) and stay so: Gazebo reads a glTF's vertices as z-up. ``y_up`` adds a root turn into
    glTF's own y-up convention, for other viewers."""
    import json
    import struct

    blob = bytearray()
    views: List[Dict[str, object]] = []
    accessors: List[Dict[str, object]] = []

    def add_view(data: bytes, target: Optional[int] = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **({"target": target} if target else {})})
        blob.extend(data)
        return len(views) - 1

    def add_accessor(arr: np.ndarray, kind: str, comp: int, target: int, minmax: bool = False) -> int:
        view = add_view(arr.tobytes(), target)
        acc: Dict[str, object] = {"bufferView": view, "componentType": comp, "count": int(arr.shape[0]), "type": kind}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(0)]
            acc["max"] = [float(x) for x in arr.max(0)]
        accessors.append(acc)
        return len(accessors) - 1

    gl_materials, images, textures, primitives = [], [], [], []
    for name in sorted(builder.parts):
        vs, ns, uvs, fs = [], [], [], []
        base = 0
        has_uv = all(p[2] is not None for p in builder.parts[name])
        for v, f, uv, nrm in builder.parts[name]:
            vs.append(v)
            ns.append(vertex_normals(v, f) if nrm is None else nrm)
            if has_uv:
                uvs.append(uv)
            fs.append(f + base)
            base += len(v)
        pos = np.concatenate(vs).astype(np.float32)
        nor = np.concatenate(ns).astype(np.float32)
        idx = np.concatenate(fs).astype(np.uint32).ravel()
        attrs = {"POSITION": add_accessor(pos, "VEC3", 5126, 34962, minmax=True),
                 "NORMAL": add_accessor(nor, "VEC3", 5126, 34962)}
        if has_uv:
            attrs["TEXCOORD_0"] = add_accessor(np.concatenate(uvs).astype(np.float32), "VEC2", 5126, 34962)
        ind = add_accessor(idx.reshape(-1, 1), "SCALAR", 5125, 34963)
        accessors[ind]["type"] = "SCALAR"
        m = materials[name]
        kd = [float(x) for x in m.get("kd", (0.8, 0.8, 0.8))] + [1.0]  # type: ignore[union-attr]
        pbr: Dict[str, object] = {"baseColorFactor": kd, "metallicFactor": 0.0, "roughnessFactor": 1.0}
        if m.get("texture") is not None and has_uv:
            images.append({"bufferView": add_view(bytes(m["texture"])), "mimeType": "image/png"})  # type: ignore[arg-type]
            textures.append({"source": len(images) - 1, "sampler": 0})
            pbr["baseColorTexture"] = {"index": len(textures) - 1}
        mat: Dict[str, object] = {"name": name, "pbrMetallicRoughness": pbr, "doubleSided": bool(m.get("double_sided", m.get("mask")))}
        if m.get("mask"):
            mat.update({"alphaMode": "MASK", "alphaCutoff": 0.5})
        gl_materials.append(mat)
        primitives.append({"attributes": attrs, "indices": ind, "material": len(gl_materials) - 1, "mode": 4})
    node: Dict[str, object] = {"mesh": 0}
    if y_up:  # (x, y, z) z-up -> (x, z, -y) y-up: a -90 degree turn about x (column-major matrix)
        node["matrix"] = [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
    gltf = {"asset": {"version": "2.0", "generator": "vivid2.gz.meshes"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [node], "meshes": [{"primitives": primitives}], "materials": gl_materials,
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    if images:
        gltf.update({"images": images, "textures": textures,
                     "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]})
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(blob) % 4:
        blob.append(0)
    out = (struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
           + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
    Path(path).write_bytes(out)


def grid_mesh(z: np.ndarray, x0: float, y0: float, step: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A height field as triangles: ``z[i, j]`` at (x0 + j step, y0 + i step). Returns (v, f, uv); uv spans the
    grid (0..1), with v = 0 at the first row. Each cell is split along the same diagonal (see ``grid_height``)."""
    rows, cols = z.shape
    jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
    v = np.stack([x0 + jj * step, y0 + ii * step, z], -1).reshape(-1, 3)
    uv = np.stack([jj / max(cols - 1, 1), ii / max(rows - 1, 1)], -1).reshape(-1, 2)
    a = (ii[:-1, :-1] * cols + jj[:-1, :-1]).ravel()
    b, c, d = a + 1, a + cols, a + cols + 1
    f = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    return v.astype(float), f.astype(np.int64), uv.astype(float)


def grid_normals(z: np.ndarray, step: float) -> np.ndarray:
    """Unit normals of a height field (rows = y, columns = x), from central differences: shape (rows, cols, 3)."""
    dzdy, dzdx = np.gradient(z.astype(float), step)
    n = np.stack([-dzdx, -dzdy, np.ones_like(z, float)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def grid_height(z: np.ndarray, x0: float, y0: float, step: float, x: float, y: float) -> float:
    """The height of ``grid_mesh(z, ...)``'s surface at (x, y): the same triangles, so things placed with it sit
    exactly on the rendered ground."""
    rows, cols = z.shape
    fj = min(max((x - x0) / step, 0.0), cols - 1.000001)
    fi = min(max((y - y0) / step, 0.0), rows - 1.000001)
    j, i = int(fj), int(fi)
    u, w = fj - j, fi - i  # u along x (columns), w along y (rows)
    za, zb, zc, zd = z[i, j], z[i, j + 1], z[i + 1, j], z[i + 1, j + 1]
    if u >= w:  # triangle a, b, d
        return float(za + u * (zb - za) + w * (zd - zb))
    return float(za + w * (zc - za) + u * (zd - zc))  # triangle a, d, c


def png_bytes(rgb: np.ndarray) -> bytes:
    """An 8-bit RGB or RGBA image as PNG bytes (zlib only, deterministic)."""
    import struct
    import zlib

    img = np.ascontiguousarray(rgb, np.uint8)
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    colour_type = 6 if img.ndim == 3 and img.shape[2] == 4 else 2
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, colour_type, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def value_noise(shape: Sequence[int], cell_px: float, rng: np.random.RandomState, tile: bool = False) -> np.ndarray:
    """Smooth noise in [0, 1]: random values on a coarse lattice, smoothly upsampled. ``tile``: the noise wraps
    around (for textures that repeat); the size should then be a multiple of ``cell_px``."""
    h, w = int(shape[0]), int(shape[1])
    gh, gw = int(math.ceil(h / cell_px)) + 2, int(math.ceil(w / cell_px)) + 2
    g = rng.rand(gh, gw)
    yy = np.arange(h) / cell_px
    xx = np.arange(w) / cell_px
    y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
    fy, fx = (yy - y0)[:, None], (xx - x0)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    y1, x1 = y0 + 1, x0 + 1
    if tile:
        ny, nx = int(round(h / cell_px)), int(round(w / cell_px))
        y0, y1, x0, x1 = y0 % ny, y1 % ny, x0 % nx, x1 % nx
    a, b = g[y0][:, x0], g[y0][:, x1]
    c, d = g[y1][:, x0], g[y1][:, x1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
