"""Build the AvalancheWinter map in the open editor (UE 5.8): the Avalanche map's slope in midwinter.

The same real valley (Raichosawa, Tateyama), slab, track and debris outline as tools/build_avalanche.py,
under deep fresh powder after a storm. The layout,
unreal/VIVID2Env/SourceData/AvalancheWinter/layout.json, gives the terrain, the debris ground truth and
the holes in the snow that people have fallen into (vivid2.snow_holes).

    1. vivid2 terrain build --map AvalancheWinter --like Avalanche \\
           --layout unreal/VIVID2Env/SourceData/AvalancheWinter/layout.json --stage post
       vivid2 damage build --map AvalancheWinter
    2. open unreal/VIVID2Env with its MCP server and Python remote execution on
       (python tools/demo_movie/film.py editor does both); stop Play-In-Editor
    3. python tools/build_avalanche_winter.py --steps level,heightmap,...

Steps (each can be rerun):
    level      /Game/VIVID2/Maps/AvalancheWinter: a copy of Avalanche without its debris blocks, rocks and
               dwarf pine, with its own marker
    heightmap  import the heightmap into the landscape by script, and check every vertex against the file
    ground     M_VIVID2_Landscape_AvalancheWinter: fresh powder as bright as real snow (albedo about 0.85; the
               spring map's is 0.64, its debris 0.5), wind ripples at three scales, clean broken snow on the
               debris, grooved ski and board tracks, streaks down the avalanche's path
    holes      the snow holes' meshes (vivid2.snow_holes, through Blender) over their cuts in the landscape
    meshes     local copies of pack meshes: Snow Landscape Builder's spruces and hemlocks wearing snow, and
               Snow Set 1's scanned snow piles (Nanite off, LODs, collision, no wind), never committed
    debris     piles and thousands of blocks of broken snow over the debris
    light      the winter sun the editor shows (January, mid-morning) and the camera's white balance for it
    trees      clumps of snow-laden trees on the valley floor, and the ones beside the tree wells
    people     the people stuck in the snow: blueprints VIVID2_Hiker_<Outfit>_Stuck<Board|Skis|Slumped> in
               /Game/VIVID2/Targets, with the Snow Sports pack's board, or skis and boots, fitted to their feet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import build_avalanche as ba
import build_backdrop as bb
from _mcp import URL, Mcp
from demo_movie import ue_exec

ROOT = Path(__file__).resolve().parents[1]
NAME = "AvalancheWinter"
BASE = "/Game/VIVID2/Maps/Avalanche"
WORK = ROOT / "runs" / "_winter"      # scratch files (not committed)
LOCAL_DIR = "/Game/Megascans/AvalancheWinter"  # derived pack content: local, never committed
A = ba.A
ba.use_map(NAME)


def ed(op: str, **args):
    """Run one operation of tools/winter_editor.py in the editor."""
    with ue_exec.EditorPython() as e:
        return ue_exec.last_json(e.run_file(ROOT / "tools/winter_editor.py", {"op": op, "level": ba.LEVEL, **args}))


# -- level ---------------------------------------------------------------------------------------------

def step_level(m: Mcp) -> None:
    marker = f"BP_VIVID2Map_{NAME}"
    if not m.tool(A, "exists", {"path": f"{ba.MAP_DIR}/{marker}"}):
        m.tool(A, "duplicate", {"path": f"{ba.MAP_DIR}/BP_VIVID2Map_Avalanche", "new_path": f"{ba.MAP_DIR}/{marker}"})
        m.tool(A, "save_assets", {"asset_paths": [f"{ba.MAP_DIR}/{marker}"]})
    r = ed("level", base=BASE, folder=ba.MAP_DIR, marker=marker, drop_labels=["BP_VIVID2Map_Avalanche"],
           drop_tags=[ba.DEBRIS_TAG, *ba.SCATTER_TAGS])
    print(f"{ba.LEVEL}: {'copied from Avalanche' if r['made'] else 'exists'}, {r['removed']} actors removed, {r['actors']} left")


# -- heightmap -----------------------------------------------------------------------------------------

def step_heightmap(m: Mcp) -> int:
    import cv2
    from vivid2.dem import read_heightmap_png

    h = read_heightmap_png(ba.SOURCE / "heightmap.png")
    n = h.shape[0]
    WORK.mkdir(parents=True, exist_ok=True)
    png = WORK / "heightmap_rg.png"
    cv2.imwrite(str(png), np.dstack([np.zeros_like(h), h & 255, h >> 8]).astype(np.uint8))  # BGR
    tex, mat = f"{LOCAL_DIR}/T_Heightmap", f"{LOCAL_DIR}/M_Heightmap"
    for p in (mat, tex):
        if m.tool(A, "exists", {"path": p}):
            m.tool(A, "delete", {"path": p})
    m.tool(ba.TEX, "import_file", {"folder_path": LOCAL_DIR, "asset_name": "T_Heightmap", "source_file": str(png)})
    ba.setp(m, ba.obj(tex), SRGB=False, CompressionSettings="TC_VectorDisplacementmap", MipGenSettings="TMGS_NoMipmaps",
            NeverStream=True, AddressX="TA_Clamp", AddressY="TA_Clamp", Filter="TF_Nearest")
    m.tool(ba.MT, "create_material", {"folder_path": LOCAL_DIR, "asset_name": "M_Heightmap"})
    g = ba._Mat(m, mat)
    ba.setp(m, g.mat, ShadingModel="MSM_Unlit")
    uv = g.add("MaterialExpressionTextureCoordinate")
    t = g.tex(tex, uv, "SAMPLERTYPE_LinearColor", "SSM_FromTextureAsset")
    hi, lo = g.mul(t, g.const(255.0 * 256.0), "R"), g.mul(t, g.const(255.0), "G")
    # the importer truncates: half a step up rounds
    g.out(g.op("MaterialExpressionAdd", g.op("MaterialExpressionAdd", hi, lo), g.const(0.5)), "MP_EmissiveColor")
    m.tool(ba.MT, "recompile", {"material_or_function": g.mat})
    for attempt in range(6):  # until the material's shaders are ready, it draws black
        time.sleep(3)
        if not ed("heightmap", vertices=n, material=mat)["ok"]:
            raise RuntimeError("the landscape refused the heightmap")
        time.sleep(1)
        back = exported_heights(n)
        d = np.abs(back.astype(np.int64) - h.astype(np.int64))
        if d.max() <= 1:
            break
        print(f"  attempt {attempt + 1}: {int((d > 1).sum())} vertices differ (worst {int(d.max())} steps)")
    step_cm = float(ba.terrain_info()["scale"][2]) / 128
    print(f"heightmap: {n}x{n} vertices, {int((d == 0).sum())} exact, worst {int(d.max())} steps ({d.max() * step_cm:.2f} cm)")
    if d.max() > 1:
        return 1
    ba._save_settled(m)
    for p in (mat, tex):
        m.tool(A, "delete", {"path": p})
    return 0


def exported_heights(n: int) -> np.ndarray:
    """The landscape's own heights, as the editor has them."""
    import cv2

    f = WORK / "heights_back.png"
    f.unlink(missing_ok=True)
    ed("heightmap_check", vertices=n, folder=str(WORK).replace("\\", "/"), file=f.name)
    img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"can't read {f}")
    return (img[..., 2].astype(np.int64) << 8) | img[..., 1]


# -- ground --------------------------------------------------------------------------------------------

SLB = "/Game/SnowLandscapeBuilder"
SET1 = "/Game/Snow_set_1"
TRACK_TEX = f"/Game/VIVID2/Textures/T_VIVID2_{NAME}_Tracks"
TRACK_PX = 4096
TRACK_DEPTH_M = 0.16
FLOW_TEX = f"/Game/VIVID2/Textures/T_VIVID2_{NAME}_Flow"
FLOW_PX = 2048
FAR_M = (110.0, 280.0)  # the small repeating textures fade out over this distance: from afar they show as a grid
ba.ROCK_SLOPE_DEG = (52.0, 60.0)  # deep snow: rock only on the steepest faces
ALBEDO = {"powder": 0.85, "debris": 0.77}
TEX_MEAN = {"FreshSnow": (0.686, 0.693, 0.710), "TrampledSnow": (0.483, 0.479, 0.479)}


def track_image() -> np.ndarray:
    """The tracks on the map's grid ([row = east, col = north]) as BGR: R how much track, G and B the
    groove's surface normal along north and east (0.5 = flat)."""
    import cv2
    from vivid2.damage import regions as rg

    lay = ba.layout()
    ext = float(lay["mask"]["extent_m"])
    px = ext / TRACK_PX
    f = np.zeros((TRACK_PX, TRACK_PX), np.float32)
    path = np.max([rg.region_field(lay["regions"][k], 1024, ext) for k in ("release", "track", "deposit")], axis=0)
    off = 1.0 - cv2.resize(path.astype(np.float32), (TRACK_PX, TRACK_PX))
    for tr in (lay["tracks"], lay["rider_tracks"]):
        w = float(tr["width_m"])
        for line in tr["polylines_ne"]:
            pts = smooth_line(np.asarray(line, float))
            m = np.zeros_like(f)
            q = np.round(np.column_stack([pts[:, 0], pts[:, 1]]) / px + TRACK_PX / 2).astype(np.int32)  # x = col = north
            cv2.polylines(m, [q.reshape(-1, 1, 2)], False, 1.0, thickness=max(1, int(round(w / px))), lineType=cv2.LINE_AA)
            f = np.maximum(f, m)
    f = cv2.GaussianBlur(f, (0, 0), 0.7) * np.clip(off * 1.5 - 0.25, 0, 1)
    h = -TRACK_DEPTH_M * f
    de, dn = np.gradient(h, px)
    to8 = lambda a: np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([to8(0.5 - 0.5 * np.clip(de, -1, 1)), to8(0.5 - 0.5 * np.clip(dn, -1, 1)), to8(f)])


def flow_image() -> np.ndarray:
    """What the avalanche scraped into the snow it ran over, on the map's grid ([row = east, col = north]) as BGRA:
    R brightness of the streaks (0.5 on average), G and B the grooves' surface normal along north and east
    (0.5 = flat). One picture of the whole path, so nothing repeats. A: patches smaller than a tile of the snow's
    grain, which mix two turned copies of it so that neither shows its tiles."""
    import cv2
    from vivid2.terrain_edit import _grained

    px = float(ba.layout()["mask"]["extent_m"]) / FLOW_PX
    grooves = lambda wide, along, seed: _grained((FLOW_PX, FLOW_PX), wide / px, along / px, ba.FLOW, seed)
    some = np.clip(0.45 + 0.45 * grooves(9.0, 40.0, 35), 0, 1.3)  # here deeply scored, there almost smooth
    h = (some * (0.018 * grooves(0.7, 9.0, 31) + 0.045 * grooves(1.9, 18.0, 32))).T  # m, [east, north]
    de, dn = np.gradient(h, px)
    tone = (0.5 * some * grooves(0.9, 11.0, 33) + 0.8 * grooves(5.0, 35.0, 34)).T
    to8 = lambda a: np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
    patches = cv2.GaussianBlur(np.random.default_rng(36).standard_normal(h.shape).astype(np.float32), (0, 0), 0.9 / px)
    patches = np.maximum(to8(0.5 + 0.45 * patches / patches.std()), 1)  # an importer may drop colours where alpha is 0
    return np.dstack([to8(0.5 - 0.5 * np.clip(de, -1, 1)), to8(0.5 - 0.5 * np.clip(dn, -1, 1)), to8(0.5 + 0.2 * tone), patches])


def smooth_line(p: np.ndarray, step_m: float = 1.0) -> np.ndarray:
    """A Catmull-Rom curve through the points (linked turns instead of corners)."""
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        k = max(2, int(np.hypot(*(q[i + 1] - q[i])) / step_m))
        t = np.linspace(0, 1, k, endpoint=False)[:, None]
        out.append(0.5 * ((2 * q[i]) + (q[i + 1] - q[i - 1]) * t + (2 * q[i - 1] - 5 * q[i] + 4 * q[i + 1] - q[i + 2]) * t ** 2
                          + (-q[i - 1] + 3 * q[i] - 3 * q[i + 1] + q[i + 2]) * t ** 3))
    return np.vstack(out + [q[-2][None]])


def step_ground(m: Mcp) -> None:
    import cv2

    lay = ba.layout()
    half_cm = float(lay["mask"]["extent_m"]) * 50.0
    png, png_t, png_f = (ba.SOURCE / f for f in ("ground_mask.png", "tracks.png", "flow.png"))
    cv2.imwrite(str(png), ba.ground_mask())
    cv2.imwrite(str(png_t), track_image())
    cv2.imwrite(str(png_f), flow_image())
    # the landscape and the hole meshes use the material: rebuild it in place, so they keep it
    if not m.tool(A, "exists", {"path": ba.GROUND_MAT}):
        folder, asset = ba.GROUND_MAT.rsplit("/", 1)
        m.tool(ba.MT, "create_material", {"folder_path": folder, "asset_name": asset})
    ed("clear_material", material=ba.GROUND_MAT)
    for tex, src, comp in ((ba.GROUND_TEX, png, "TC_VectorDisplacementmap"), (TRACK_TEX, png_t, "TC_BC7"),
                           (FLOW_TEX, png_f, "TC_BC7")):
        if m.tool(A, "exists", {"path": tex}):
            m.tool(A, "delete", {"path": tex})
        folder, asset = tex.rsplit("/", 1)
        m.tool(ba.TEX, "import_file", {"folder_path": folder, "asset_name": asset, "source_file": str(src)})
        ba.setp(m, ba.obj(tex), SRGB=False, CompressionSettings=comp, AddressX="TA_Clamp", AddressY="TA_Clamp")
        m.tool(A, "save_assets", {"asset_paths": [tex]})
    g = ba._Mat(m, ba.GROUND_MAT)
    xy = g.add("MaterialExpressionComponentMask", R=True, G=True, B=False, A=False)
    g.link(g.add("MaterialExpressionWorldPosition"), "XYZ", xy, "")
    shifted = g.add("MaterialExpressionAdd", ConstB=half_cm)
    g.link(xy, "", shifted, "A")
    muv = g.add("MaterialExpressionDivide", ConstB=2 * half_cm)
    g.link(shifted, "", muv, "A")
    msk = g.tex(ba.GROUND_TEX, muv, "SAMPLERTYPE_LinearColor", "SSM_Clamp_WorldGroupSettings")
    trk = g.tex(TRACK_TEX, muv, "SAMPLERTYPE_LinearColor", "SSM_Clamp_WorldGroupSettings")
    flow = g.tex(FLOW_TEX, muv, "SAMPLERTYPE_LinearColor", "SSM_Clamp_WorldGroupSettings")
    far = g.add("MaterialExpressionSaturate")
    beyond = g.add("MaterialExpressionSubtract", ConstB=FAR_M[0] * 100)
    g.link(g.add("MaterialExpressionPixelDepth"), "", beyond, "A")
    share_far = g.add("MaterialExpressionDivide", ConstB=(FAR_M[1] - FAR_M[0]) * 100)
    g.link(beyond, "", share_far, "A")
    g.link(share_far, "", far, "")

    def uv(tile_cm):
        d = g.add("MaterialExpressionDivide", ConstB=tile_cm)
        g.link(xy, "", d, "A")
        return d

    def colour(surface, tile_cm, albedo, tint=(1.0, 1.0, 1.0)):
        k = [albedo * t / v for t, v in zip(tint, TEX_MEAN[surface])]
        near = g.mul(g.tex(ba.snow_tex(surface, "BaseColor"), uv(tile_cm)), g.const3(*k), "RGB")
        return g.lerp(near, g.const3(*(albedo * t for t in tint)), far)

    def normal(tex, tile_cm):
        e = g.tex(tex, uv(tile_cm), "SAMPLERTYPE_Normal")
        return g.lerp(e, g.const3(0, 0, 1), far if tile_cm < 2000 else g.const(0.0), "RGB")

    def add_normal(n, other, strength):
        """n + strength * other's tilt (its x and y)."""
        t = g.mul(g.op("MaterialExpressionSubtract", other, g.const3(0, 0, 1)), g.const3(strength, strength, 0))
        return g.op("MaterialExpressionAdd", n, t)

    def grain(strength):
        """The fresh snow scan's relief without visible tiles: patches of two scales of it, turned differently."""

        def across(v, a, b):  # a v.x + b v.y
            return g.op("MaterialExpressionDotProduct", v, g.add("MaterialExpressionConstant2Vector", R=a, G=b))

        def pair(x, y):
            v = g.add("MaterialExpressionAppendVector")
            g.link(x, "", v, "A")
            g.link(y, "", v, "B")
            return v

        def turned(tile_cm, deg):
            p, c, s = uv(tile_cm), float(np.cos(np.radians(deg))), float(np.sin(np.radians(deg)))
            e = g.tex(ba.snow_tex("FreshSnow", "Normal"), pair(across(p, c, s), across(p, -s, c)), "SAMPLERTYPE_Normal")
            xy2 = g.add("MaterialExpressionComponentMask", R=True, G=True, B=False, A=False)
            g.link(e, "RGB", xy2, "")
            back = pair(pair(across(xy2, c, -s), across(xy2, s, c)), g.const(1.0))  # its tilt, turned back
            return add_normal(g.const3(0, 0, 1), g.lerp(back, g.const3(0, 0, 1), far), strength)

        return g.lerp(turned(330.0, -23.0), turned(470.0, 37.0), flow, "", "", "A")

    def stored_normal(tex):
        """The tilt stored in a picture's G (north) and B (east), 0.5 = flat."""
        v = g.add("MaterialExpressionAppendVector")
        g.link(tex, "G", v, "A")
        g.link(tex, "B", v, "B")
        v3 = g.add("MaterialExpressionAppendVector")
        g.link(g.mul(g.op("MaterialExpressionSubtract", v, g.const(0.5)), g.const(2.0)), "", v3, "A")
        g.link(g.const(0.0), "", v3, "B")
        return v3

    def macro(tile_cm, lo, hi):
        e = g.add("MaterialExpressionLinearInterpolate", ConstA=lo, ConstB=hi)
        g.link(g.tex(ba.snow_tex("WindsweptSnow", "BaseColor"), uv(tile_cm)), "R", e, "Alpha")
        return e

    powder = g.mul(colour("FreshSnow", 330.0, ALBEDO["powder"]), macro(2900.0, 0.95, 1.02))
    # the avalanche's path, from under the slab down to the debris: scraped, firmer snow, streaked down the slope
    scour = g.op("MaterialExpressionMax", msk, msk, "R", "G")
    streaks = g.add("MaterialExpressionLinearInterpolate", ConstA=0.87, ConstB=1.0)
    g.link(flow, "R", streaks, "Alpha")
    path = g.mul(g.mul(powder, streaks), g.const3(0.965, 0.985, 1.0))
    debris = g.mul(colour("TrampledSnow", 400.0, ALBEDO["debris"], (0.985, 0.99, 1.0)), macro(2300.0, 0.94, 1.02))
    rock = g.mul(g.tex(ba.PACK_ROCK + "_D", uv(600.0)), g.const3(0.6, 0.6, 0.62), "RGB")
    col = g.lerp(powder, g.mul(powder, g.const3(0.80, 0.83, 0.88)), trk, "", "", "R")
    col = g.lerp(col, path, scour)
    col = g.lerp(col, debris, msk, "", "", "B")
    col = g.lerp(col, rock, msk, "", "", "A")
    g.out(col, "MP_BaseColor")
    # Light bounced between a hole's walls (vivid2.snow_holes.bounced_light, in the meshes' vertex colour; off on
    # the landscape). It follows the sun as the atmosphere dims it: daylight on open snow is the sun's light x the
    # sine of its height, and about a fifth more from the sky; matt snow sends 1/pi of it per steradian.
    glow = g.add("MaterialExpressionScalarParameter", ParameterName="BouncedLight", DefaultValue=0.0)
    sun = g.add("MaterialExpressionSkyAtmosphereLightIlluminanceOnGround")
    height = g.add("MaterialExpressionComponentMask", R=False, G=False, B=True, A=False)
    g.link(g.add("MaterialExpressionSkyAtmosphereLightDirection"), "", height, "")
    up = g.op("MaterialExpressionMax", height, g.const(0.0))
    day = g.mul(g.mul(sun, up), g.const(1.2 / np.pi))
    share = g.mul(g.add("MaterialExpressionVertexColor"), glow, "R", "")
    blue = g.mul(col, g.const3(0.80, 0.95, 1.12))  # snow takes a little red at every bounce
    g.out(g.mul(g.mul(day, share), blue), "MP_EmissiveColor")
    r = g.lerp(g.const(0.68), g.const(0.55), scour)
    r = g.lerp(r, g.const(0.8), msk, "", "", "B")
    r = g.lerp(r, g.const(0.85), msk, "", "", "A")
    g.out(r, "MP_Roughness")
    # powder: the scan's grain, wind ripples a few metres long, and soft drifts tens of metres long
    fresh = grain(0.3)
    n = fresh  # soft powder
    n = add_normal(n, normal(f"{SLB}/Textures/T_Snow_Detail_Normal_02", 1130.0), 0.16)
    n = add_normal(n, normal(f"{SLB}/Textures/T_Snow_Normal", 3700.0), 0.35)
    # the tracks' grooves: their normal is stored, 0.5 = flat
    n = g.op("MaterialExpressionAdd", n, stored_normal(trk))
    n = g.lerp(n, g.op("MaterialExpressionAdd", fresh, stored_normal(flow)), scour)
    dn = add_normal(normal(ba.snow_tex("TrampledSnow", "Normal"), 400.0), normal(ba.snow_tex("TrampledSnow", "Normal"), 1500.0), 1.0)
    n = g.lerp(n, dn, msk, "", "", "B")
    n = g.lerp(n, g.tex(ba.PACK_ROCK + "_N", uv(600.0), "SAMPLERTYPE_Normal"), msk, "", "RGB", "A")
    # Tilt the surface's own normal along the world's axes, not along tangents: the hole meshes' tangents
    # aren't the landscape's, and the join would show.
    def part(e, **c):
        k = g.add("MaterialExpressionComponentMask", **{x: bool(c.get(x)) for x in "RGBA"})
        g.link(e, "", k, "")
        return k

    tilt = g.add("MaterialExpressionAppendVector")
    g.link(part(n, R=True, G=True), "", tilt, "A")
    g.link(g.const(0.0), "", tilt, "B")
    world = g.op("MaterialExpressionAdd", g.mul(g.add("MaterialExpressionVertexNormalWS"), part(n, B=True)), tilt)
    norm = g.add("MaterialExpressionNormalize")
    g.link(world, "", norm, "VectorInput")
    ba.setp(m, ba.obj(ba.GROUND_MAT), bTangentSpaceNormal=False)
    g.out(norm, "MP_Normal")
    m.tool(ba.MT, "layout_expressions", {"material_or_function": g.mat})
    m.tool(ba.MT, "recompile", {"material_or_function": g.mat})
    m.tool(A, "save_assets", {"asset_paths": [ba.GROUND_MAT]})
    ba._open(m)
    for a in ba._named(m, "Landscape_"):
        ba.setp(m, a, LandscapeMaterial=ba.obj(ba.GROUND_MAT)["refPath"])
    ba._save_settled(m)
    print(f"{ba.GROUND_MAT}: set on the landscape; saved")


# -- holes ---------------------------------------------------------------------------------------------

HOLE_DIR = "/Game/VIVID2/SnowHoles"
HOLE_MAT = f"/Game/VIVID2/Materials/{NAME}/MI_VIVID2_WinterSnowHole"
HOLE_TAG, TREE_TAG, WELL_TREE_TAG = "VIVID2SnowHole", "VIVID2WinterTrees", "VIVID2WellTrees"
BLENDER = Path("C:/Program Files/Blender Foundation/Blender 5.1/blender.exe")


def terrain():
    from vivid2.terrain import TerrainModel

    return TerrainModel.load(ROOT / f"sim_config/maps/{NAME}/terrain_dtm.npz")


def step_holes(m: Mcp) -> None:
    import subprocess

    from vivid2 import snow_holes as sh

    up, land = sh.smooth_surface(terrain()), sh.facets(terrain())
    WORK.mkdir(parents=True, exist_ok=True)
    jobs, sets = [], []
    for h in sh.holes(ba.layout()):
        name = f"SM_VIVID2_SnowHole_{h['id']}"
        p = sh.patch(h, up, land=land)
        v = p["verts"]
        # Unreal flips v on import: store -east so that its v grows eastwards, like the landscape's
        colour = np.column_stack([p["bounce"]] * 3 + [np.ones(len(v))]).astype(np.float32)
        np.savez(WORK / f"{name}.npz", verts=v, faces=p["faces"], colour=colour, normals=p["normals"],
                 uv=np.column_stack([v[:, 0], -v[:, 1]]) / 3.3, slot="Snow")
        jobs.append((name, subprocess.Popen(
            [str(BLENDER), "--background", "--factory-startup", "--python", str(ROOT / "tools/backdrop_blender.py"), "--",
             "--mesh", str(WORK / f"{name}.npz"), "--out", str(WORK / f"{name}.fbx")], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True)))
        n, e, z = p["origin"]
        sets.append({"label": f"SnowHole_{h['id']}", "mesh": f"{HOLE_DIR}/{name}", "single": True,
                     "rows": [[n * 100, e * 100, z * 100, 0, 0, 0, 1, 1, 1]]})
    for name, job in jobs:
        out, _ = job.communicate(timeout=100)
        if job.returncode or not (WORK / f"{name}.fbx").exists():
            raise RuntimeError(f"Blender failed on {name}:\n{out[-1500:]}")
    ed("instance_material", path=HOLE_MAT, parent=ba.GROUND_MAT, scalars={"BouncedLight": 1.0})
    ed("place", tag=HOLE_TAG, sets=[])  # the old actors go first: they hold the meshes
    for name, _ in jobs:
        path = f"{HOLE_DIR}/{name}"
        if m.tool(A, "exists", {"path": path}):
            m.tool(A, "delete", {"path": path})
        with bb.fbx_vertex_colours(m, normals=True):  # their bounced light, and the landscape's shading
            m.tool(ba.SM, "import_file", {"folder_path": HOLE_DIR, "asset_name": name, "source_file": str(WORK / f"{name}.fbx"),
                                          "import_materials": False, "import_textures": False, "combine_meshes": True})
        r = ed("hole_mesh", path=path, material=HOLE_MAT)
        print(f"{path}: {r['tris']} triangles, own normals {r['own_normals']}, x {r['min'][0]:.0f}..{r['max'][0]:.0f} y {r['min'][1]:.0f}..{r['max'][1]:.0f} "
              f"z {r['min'][2]:.0f}..{r['max'][2]:.0f} cm")
    r = ed("place", tag=HOLE_TAG, sets=sets)
    ed("save")
    print(f"placed {len(r['made'])} holes; saved")


# -- meshes --------------------------------------------------------------------------------------------

TREES = {  # name -> (pack mesh, its height (m), crown width (m), (branch, trunk) materials)
    "SpruceA": (f"{SLB}/Demo/ProTrees/PiceaPungens/StaticMeshes/SM_Picea_Pungens_Colorado_Blue_Spruce_08", 9.6, 4.9, "Spruce"),
    "SpruceB": (f"{SLB}/Demo/ProTrees/PiceaPungens/StaticMeshes/SM_Picea_Pungens_Colorado_Blue_Spruce_10", 14.2, 6.5, "Spruce"),
    "Hemlock": (f"{SLB}/Demo/ProTrees/WesternHemlock/StaticMeshes/SM_Western_Hemlock_05", 15.3, 7.0, "Hemlock"),
}
TREE_MATS = {  # (branch, trunk) parents
    "Spruce": (f"{SLB}/Demo/ProTrees/PiceaPungens/Materials/Trees/Winter/MI_Picea_Pungens_Branch_01_01",
               f"{SLB}/Demo/ProTrees/PiceaPungens/Materials/Trees/Winter/MI_Trunk_Branches_Picea_Pungens_01"),
    "Hemlock": (f"{SLB}/Demo/ProTrees/WesternHemlock/Materials/M_Western_Hemlock_Branch_01",
                f"{SLB}/Demo/ProTrees/WesternHemlock/Materials/M_Trunk_Branches_Western_Hemlock_01"),
}
PILES = {k: f"{SET1}/Mesh/SM_Snow_mount_{k}" for k in (1, 2)}  # the others are ridges with cut ends
STRAYS = 170  # balls of snow on the track above the debris: about one per 20 m2 next to it, soon none
PILE_SIZE = {1: (7.5, 5.4, 1.5), 2: (4.9, 4.9, 1.2)}
BLOCK_MAT = f"/Game/VIVID2/Materials/{NAME}/M_VIVID2_WinterSnowBlock"


def block_material(m: Mcp) -> None:
    """Clean broken snow for the blocks, as bright as the debris round them."""
    if m.tool(A, "exists", {"path": BLOCK_MAT}):
        return
    folder, asset = BLOCK_MAT.rsplit("/", 1)
    m.tool(ba.MT, "create_material", {"folder_path": folder, "asset_name": asset})
    g = ba._Mat(m, BLOCK_MAT)
    uv = g.add("MaterialExpressionTextureCoordinate", UTiling=1.5, VTiling=1.5)
    k = [0.80 / v for v in TEX_MEAN["FreshSnow"]]
    g.out(g.mul(g.tex(ba.snow_tex("FreshSnow", "BaseColor"), uv), g.const3(*k), "RGB"), "MP_BaseColor")
    g.out(g.tex(ba.snow_tex("TrampledSnow", "Normal"), uv, "SAMPLERTYPE_Normal"), "MP_Normal", "RGB")
    g.out(g.const(0.75), "MP_Roughness")
    m.tool(ba.MT, "layout_expressions", {"material_or_function": g.mat})
    m.tool(ba.MT, "recompile", {"material_or_function": g.mat})
    m.tool(A, "save_assets", {"asset_paths": [BLOCK_MAT]})


def step_meshes(m: Mcp) -> None:
    block_material(m)
    mats = {}
    for kind, parents in TREE_MATS.items():
        for part, parent in zip(("Branch", "Trunk"), parents):
            path = f"/Game/VIVID2/Materials/{NAME}/MI_VIVID2_Winter{kind}_{part}"
            r = ed("instance_material", path=path, parent=parent, switches={"Wind": False},  # still trees: same pictures every run
                   scalars={"Snow": 1.0, "WindIntensity": 0.0, "WindWeight": 0.0, "WindSpeed": 0.0})
            mats[kind, part] = path
            print(f"{path}: switches {r['switches']}")
    lods = [[1.0, 1.0], [0.5, 0.22], [0.25, 0.09], [0.1, 0.03]]
    for name, (src, _, _, kind) in TREES.items():
        b, t = mats[kind, "Branch"], mats[kind, "Trunk"]
        r = ed("derive", src=src, path=f"{LOCAL_DIR}/SM_{name}", materials=[b, b, t, t], lods=lods, hulls=[3, 16])
        print(f"{r['path']}: {r['tris']} triangles, {r['hulls']} hulls, top {r['max'][2] / 100:.1f} m")
    for k, src in PILES.items():
        r = ed("derive", src=src, path=f"{LOCAL_DIR}/SM_Pile_{k}", materials=[], lods=[[1.0, 1.0], [0.4, 0.15], [0.12, 0.05]], hulls=[4, 16])
        print(f"{r['path']}: {r['tris']} triangles, {r['hulls']} hulls")
    for k, (rock, _) in ba.ROCKS.items():
        r = ed("derive", src=ba._mesh_path(m, rock), path=f"{LOCAL_DIR}/SM_Block_{k}", materials=[BLOCK_MAT] * 4,
               lods=[[1.0, 1.0], [0.4, 0.06], [0.15, 0.02]])
        print(f"{r['path']}: {r['tris']} triangles, {r['simple'] + r['hulls']} simple collisions")


# -- debris --------------------------------------------------------------------------------------------

def spots() -> np.ndarray:
    """Every place a scenario may put someone or something: kept clear."""
    from vivid2 import snow_holes as sh

    lay = ba.layout()
    return np.asarray(lay["scatter"]["keep_clear_ne"] + [h["ne"] for h in sh.holes(lay)], float)


def tilt(t, n, e, yaw_deg, d=2.0):
    """Pitch and roll that lay a thing with this yaw on the slope."""
    up = lambda a, b: -float(t.down_at(a, b))
    gn, ge = (up(n + d, e) - up(n - d, e)) / (2 * d), (up(n, e + d) - up(n, e - d)) / (2 * d)
    y = np.radians(yaw_deg)
    fwd, right = gn * np.cos(y) + ge * np.sin(y), -gn * np.sin(y) + ge * np.cos(y)
    return float(np.degrees(np.arctan(fwd))), float(-np.degrees(np.arctan(right)))


def step_debris(m: Mcp) -> None:
    from vivid2.damage import regions as rg

    lay = ba.layout()
    ext = float(lay["mask"]["extent_m"])
    dep = rg.fields(lay)["deposit"]
    # the fronts where each lobe of debris stopped: the biggest blocks are pushed up there
    lobes = [rg.region_sdf(lay["regions"][k], int(lay["mask"]["size_px"]), ext) for k in ("deposit", "surge", "surge2")]
    front = np.max([np.exp(-((d - 3.0) / 4.0) ** 2) for d in lobes], axis=0).astype(np.float32)
    trk = rg.fields(lay)["track"]
    t = terrain()
    keep, clear = spots(), float(lay["scatter"]["keep_clear_m"])
    rng = np.random.default_rng(int(lay["scatter"]["seed"]))
    a, b = np.asarray(ba.FLOW[0]), np.asarray(ba.FLOW[1])
    rows, taken = {}, [np.empty((0, 3))]

    def draw(k, lo, hi, weight, gap, stray=False):
        """Up to k spots on the debris: uniform draws thinned by ``weight`` (of the debris there, how far down the
        path, and how near a lobe's front), no two closer than their sizes."""
        cand = np.column_stack([rng.uniform(-78, 148, 40 * k), rng.uniform(-405, -60, 40 * k)])
        f = rg.sample(dep, cand[:, 0], cand[:, 1], ext)
        down = ((cand - a) @ (b - a)) / np.hypot(*(b - a))  # m from the break line
        u = np.clip(down / np.hypot(*(b - a)), 0, 1)
        # where the debris starts it is thin: few blocks, and nothing pushed up into a front
        early = np.clip((down - 290.0) / 90.0, 0, 1)
        w = (0.3 + 0.7 * early) * weight(f, u, early * rg.sample(front, cand[:, 0], cand[:, 1], ext))
        if stray:  # a few balls of snow that stopped on the track just above
            d = rg.sample(lobes[0].astype(np.float32), cand[:, 0], cand[:, 1], ext)
            w = np.where((f < 0.05) & (rg.sample(trk, cand[:, 0], cand[:, 1], ext) > 0.5), np.exp(d / 11.0), 0.0)
        ok = (stray | (f >= 0.6)) & (rng.uniform(size=len(cand)) < w)
        out = []
        have = np.vstack(taken)
        mine = np.empty((0, 3))
        for n, e in cand[ok]:
            size = rng.uniform(lo, hi)
            if (np.hypot(keep[:, 0] - n, keep[:, 1] - e) < clear + size / 2).any():
                continue
            near = np.vstack([have, mine])
            if gap and (np.hypot(near[:, 0] - n, near[:, 1] - e) < gap * (near[:, 2] + size) / 2).any():
                continue
            mine = np.vstack([mine, [n, e, size]])
            out.append((n, e, size))
            if len(out) >= k:
                break
        taken.append(mine)
        return out

    up = lambda n, e: -float(t.down_at(n, e))
    for n, e, size in draw(520, 2.6, 7.0, lambda f, u, k: 0.15 + 0.25 * u + 0.6 * k, 0.6):  # scanned snow piles
        k = (1, 2)[rng.integers(2)]
        yaw = rng.uniform(0, 360)
        s = size / max(PILE_SIZE[k][:2])
        sz = s * rng.uniform(0.9, 1.5)
        pitch, roll = tilt(t, n, e, yaw)
        rows.setdefault(f"SM_Pile_{k}", []).append([n * 100, e * 100, (up(n, e) - 0.30 * PILE_SIZE[k][2] * sz) * 100, pitch, yaw, roll, s, s, sz])
    for kind, count, lo, hi, embed in (("L", 130, 2.0, 3.6, (0.3, 0.5)), ("M", 1300, 0.9, 2.2, (0.25, 0.45)),
                                       ("S", 3800, 0.4, 1.0, (0.2, 0.4)), ("S", 7500, 0.15, 0.4, (0.1, 0.3)),
                                       ("S", STRAYS, 0.2, 0.7, (0.2, 0.4))):
        native = ba.ROCKS[kind][1]
        for n, e, size in draw(count, lo, hi, lambda f, u, k: (0.1 if lo >= 0.9 else 0.3) + 0.2 * u + 0.6 * k, 0.8 if lo >= 0.9 else 0.0, count == STRAYS):
            s = size / native
            h = native * s * 0.7
            rows.setdefault(f"SM_Block_{kind}", []).append(
                [n * 100, e * 100, (up(n, e) + h * (0.5 - rng.uniform(*embed))) * 100, rng.uniform(-35, 35), rng.uniform(0, 360),
                 rng.uniform(-35, 35), s * rng.uniform(0.75, 1.2), s * rng.uniform(0.75, 1.2), s * rng.uniform(0.6, 0.95)])
    r = ed("place", tag=ba.DEBRIS_TAG, sets=[{"label": f"Debris_{k[3:]}", "mesh": f"{LOCAL_DIR}/{k}",
                                              "rows": np.round(v, 3).tolist()} for k, v in rows.items()])
    ed("save")
    print(f"debris: {r['made']}; saved")


# -- light ---------------------------------------------------------------------------------------------

# A camera set to daylight shows snow under a low sun as beige sand; a real one balances it to white. The
# level's own post-process volume does that, for every camera (they set their exposure, not this).
WHITE_TEMP_K = 5400.0
SUN = {"Month": 1, "Day": 17, "SolarTime": 10.5}


def step_light(m: Mcp) -> None:
    ba._open(m)
    for sun in ba._named(m, "SunSky"):
        ba.setp(m, sun, **{**ba.SITE, **SUN})
    r = ed("white_balance", label="WinterWhiteBalance", kelvin=WHITE_TEMP_K)
    ed("save")
    print(f"sun {SUN}, white balance {r['kelvin']:.0f} K; saved")


# -- trees ---------------------------------------------------------------------------------------------

def plan_trees() -> dict:
    import cv2
    from vivid2 import snow_holes as sh
    from vivid2.damage import regions as rg

    lay = ba.layout()
    spec = lay["trees"]
    ext = float(lay["mask"]["extent_m"])
    f = rg.fields(lay)
    path = cv2.dilate((np.max([f["release"], f["track"], f["deposit"]], axis=0) > 0.05).astype(np.uint8), np.ones((33, 33), np.uint8)).astype(np.float32)
    t = terrain()
    rng = np.random.default_rng(int(spec["seed"]))
    c = (np.arange(504) + 0.5) * 2.0 - 504
    E, N = np.meshgrid(c, c, indexing="ij")
    z = cv2.GaussianBlur((-t.down_at(N.ravel(), E.ravel())).reshape(E.shape).astype(np.float32), (0, 0), 2)
    ge, gn = np.gradient(z, 2.0)
    slope = np.degrees(np.arctan(np.hypot(ge, gn)))
    grove = cv2.GaussianBlur(rng.standard_normal(E.shape).astype(np.float32), (0, 0), 9)   # clumps about 40 m across
    grove = grove / grove.std()
    lines = np.vstack([smooth_line(np.asarray(p, float)) for k in ("tracks", "rider_tracks") for p in lay[k]["polylines_ne"]])
    keep = spots()
    start = np.array([175.0, -425.0])
    rows, have = {}, np.empty((0, 3))
    lo, hi = spec["height_m"]
    while len(have) < int(spec["count"]):
        n, e = rng.uniform(-490, 490, 2)
        i, j = int((e + 504) / 2), int((n + 504) / 2)
        if slope[i, j] > float(spec["max_slope_deg"]) or rng.uniform() > np.clip((grove[i, j] - 0.35) * 1.6, 0.015, 1):
            continue
        if rg.sample(path, np.array([n]), np.array([e]), ext)[0] > 0.01:
            continue
        height = lo + (hi - lo) * rng.beta(1.6, 2.0)
        if (np.hypot(keep[:, 0] - n, keep[:, 1] - e) < float(spec["keep_clear_m"])).any() or \
                np.hypot(*(start - [n, e])) < float(spec["pad_clear_m"]) or \
                (np.hypot(lines[:, 0] - n, lines[:, 1] - e) < float(spec["track_clear_m"])).any() or \
                (np.hypot(have[:, 0] - n, have[:, 1] - e) < 0.17 * (have[:, 2] + height)).any():
            continue
        have = np.vstack([have, [n, e, height]])
        add_tree(rows, t, rng, n, e, height)
    wells = {}
    for h in sh.holes(lay):
        if "tree" in h:
            n, e = np.asarray(h["ne"]) + h["tree"]["offset_m"]
            add_tree(wells, t, rng, float(n), float(e), float(h["tree"]["height_m"]), "SpruceA")
    return {TREE_TAG: rows, WELL_TREE_TAG: wells}


def add_tree(rows, t, rng, n, e, height, kind=None):
    kind = kind or ("SpruceA" if height < 7 and rng.uniform() < 0.8 else ("SpruceB", "Hemlock")[int(rng.uniform() < 0.6)])
    s = height / TREES[kind][1]
    z = -float(t.down_at(n, e)) - 0.25 * s - 0.1  # a little of the lowest branches under the snow
    w = s * rng.uniform(1.0, 1.2)
    rows.setdefault(f"SM_{kind}", []).append([n * 100, e * 100, z * 100, rng.uniform(-3, 3), rng.uniform(0, 360), rng.uniform(-3, 3), w, w, s])


def step_trees(m: Mcp) -> None:
    for tag, rows in plan_trees().items():
        pre = "Trees" if tag == TREE_TAG else "WellTrees"
        r = ed("place", tag=tag, sets=[{"label": f"{pre}_{k[3:]}", "mesh": f"{LOCAL_DIR}/{k}", "rows": np.round(v, 3).tolist()}
                                       for k, v in rows.items()])
        print(f"{pre}: {r['made']}")
    ed("save")


# -- people --------------------------------------------------------------------------------------------

SPORT = "/Game/VEHICLES/VOL20_SnowSports"
STUCK = {  # blueprint's outfit and pose -> the gear's materials
    ("YellowJacket", "StuckBoard"): {"board": "MI_Snow_Board_01b"},
    ("BlueHoodie", "StuckBoard"): {"board": "MI_Snow_Board_01a"},
    ("RedJacket", "StuckSkis"): {"ski": "MI_Ski_01b"},
    ("GreyJacket", "StuckSkis"): {"ski": "MI_Ski_01a"},
    ("RedJacket", "StuckSlumped"): {},
    ("BlackJacket", "StuckSlumped"): {},
}


def step_people(m: Mcp) -> None:
    import build_hikers as bh

    sys.path.insert(0, str(ROOT / "tools"))
    bh.import_own_clips(m)
    unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
    for (outfit, pose), look in STUCK.items():
        mats = {part: f"{bh.HIKER_MATS}/MI_VIVID2_Hiker_{outfit}_{part}" for part in ("Jacket", "Pants")}
        path = bh.build_blueprint(m, outfit, pose, mats)
        b = {k: np.asarray(v) for k, v in ed("bones", blueprint=path, bones=["foot_l", "foot_r", "ball_l", "ball_r", "calf_l", "calf_r", "head"]).items()}
        parts = []
        if pose != "StuckSlumped":
            # a foot's own frame from its bones: the toes, and where the sole faces (away from the shin)
            toes, sole = {}, {}
            for s in "lr":
                shin = unit(b[f"foot_{s}"] - b[f"calf_{s}"])
                f = b[f"ball_{s}"] - b[f"foot_{s}"]
                n = np.asarray(SOLES[pose][s], float) * [1, -1, 1]  # the pose's, in Unreal's frame
                n = unit(n)
                toes[s], sole[s] = unit(f - n * (f @ n)), n
                assert n @ shin > 0.5
        if pose == "StuckBoard":
            mid = (b["foot_l"] + b["foot_r"]) / 2
            along = b["foot_l"] - b["foot_r"]
            n = unit((sole["l"] + sole["r"]) / 2)
            along = unit(along - n * (along @ n))
            fwd = np.cross(along, -n)  # the mesh's +Y for its +X along the feet's line (left-handed frame)
            fwd = fwd if fwd @ toes["l"] > 0 else -fwd
            parts.append({"name": "Board", "mesh": f"{SPORT}/Meshes/LP/SM_Snowboard_01a", "material": f"{SPORT}/Materials/{look['board']}",
                          "at": (mid + n * (ANKLE_CM + 4.0) + fwd * 5.0).tolist(), "y": fwd.tolist(), "z": (-n).tolist()})
        elif pose == "StuckSkis":
            for s, side in (("l", "L"), ("r", "R")):
                at = b[f"foot_{s}"] + toes[s] * 5.0
                parts.append({"name": f"Ski{side}", "mesh": f"{SPORT}/Meshes/LP/SM_Ski_01a", "material": f"{SPORT}/Materials/{look['ski']}",
                              "at": (at + sole[s] * (ANKLE_CM + 5.0)).tolist(), "y": toes[s].tolist(), "z": (-sole[s]).tolist()})
                parts.append({"name": f"Boot{side}", "mesh": f"{SPORT}/Meshes/LP/SM_Ski_Shoes_01{'a' if s == 'l' else 'b'}", "material": None,
                              "at": (at + sole[s] * (ANKLE_CM + 1.0)).tolist(), "y": toes[s].tolist(), "z": (-sole[s]).tolist(), "scale": 1.12})
        if parts:
            ed("gear", blueprint=path, parts=parts)
        print(f"{path}: feet {b['foot_l'].round().tolist()} {b['foot_r'].round().tolist()}, head {b['head'].round().tolist()}, "
              f"gear {[g['name'] for g in parts]}")


ANKLE_CM = 10.0  # the ankle joint above the boot's sole
SOLES = {"StuckBoard": {"l": (0.14, -0.28, 0.95), "r": (0.14, -0.28, 0.95)},   # tools/stuck_poses_blender.py
         "StuckSkis": {"l": (0.20, 0.10, 0.97), "r": (-0.08, -0.12, 0.99)}}


STEPS = {"level": step_level, "heightmap": step_heightmap, "ground": step_ground, "holes": step_holes, "meshes": step_meshes,
         "debris": step_debris, "trees": step_trees, "people": step_people, "light": step_light}



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", required=True, help=f"comma-separated, from: {', '.join(STEPS)}")
    ap.add_argument("--url", default=URL)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    m = Mcp(args.url)
    bad = 0
    for s in args.steps.split(","):
        t0 = time.monotonic()
        bad += STEPS[s.strip()](m) or 0
        print(f"[{s.strip()}: {time.monotonic() - t0:.0f} s]")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
