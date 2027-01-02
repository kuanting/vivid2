"""Build the backdrop, the distant terrain round the maps, in the editor and place it in the levels.

Through the editor's MCP server (start it with ``ModelContextProtocol.StartServer``), after

    vivid2 terrain backdrop --site Lishan      # and --site Tateyama
    blender --background --factory-startup --python tools/backdrop_blender.py -- \\
        --mesh unreal/VIVID2Env/SourceData/Backdrop/<Site>/backdrop_mesh.npz \\
        --out unreal/VIVID2Env/SourceData/Backdrop/<Site>/SM_VIVID2_Backdrop_<Site>.fbx

Steps (``--steps``, comma-separated):

* ``assets``: the canopy detail texture, the material ``M_VIVID2_Backdrop`` (vertex colour squared x
  tint x the world-aligned canopy texture where the vertex alpha says forest), one instance per site
  and the two meshes (not Nanite: see NANITE), with complex collision only: an imported mesh's
  automatic convex hull would wrap the whole ring, the map included.
* ``place``: in each level of ``--maps`` (default: every level of both sites), one actor named
  ``Backdrop`` at the origin, with the flags that keep the map's own lighting as it was: no
  shadows, no distance-field or Lumen lighting, not in sky or reflection captures, not in ray
  tracing; and the height fog capped (FOG_MAX_OPACITY). Saves each level.
* ``capture``: viewport captures for checking (``--out``): near-level looks at the horizon from
  inside the maps and an oblique view of each site.
* ``look``: only the instances' parameters (``LOOK``), for tuning.

The actor's name must not contain a target id (``preflight.py``): "VIVID2" holds "D2", so it is
plain ``Backdrop``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _mcp import URL, Mcp  # noqa: E402
from build_avalanche import capture  # noqa: E402
from build_landslide import A, MAP_DIR, OBJ, SCENE, _actors, _Mat, _open, _save_settled, obj, setp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "unreal/VIVID2Env/SourceData/Backdrop"
BD = "/Game/VIVID2/Backdrop"
MAT = f"{BD}/M_VIVID2_Backdrop"
CANOPY = f"{BD}/T_VIVID2_Backdrop_Canopy"
MT = "editor_toolset.toolsets.material.MaterialTools"
MI = "editor_toolset.toolsets.material_instance.MaterialInstanceTools"
TEX = "editor_toolset.toolsets.texture.TextureTools"
SM = "editor_toolset.toolsets.static_mesh.StaticMeshTools"
ACTOR_TOOLS = "editor_toolset.toolsets.actor.ActorTools"
ACTOR = "Backdrop"
# NANITE: off. The project runs D3D12 at feature level SM5, where a Nanite mesh draws its coarse fallback
# (about 14k triangles for the whole 41 km ring, with a jagged hole hundreds of metres round the map).
# As a plain mesh all 656k triangles draw, and its complex collision is the full mesh too.
FBX_IMPORT_DEFAULTS = ("/Script/UnrealEd.Default__FbxImportUI:StaticMeshImportData",
                       "/Script/UnrealEd.Default__FbxStaticMeshImportData")
LEVELS = {"Lishan": ["ForestSAR", "ForestSAR_Open", "ForestSAR_Dense", "ForestYard", "ForestTaiwan", "ForestFire",
                     "LandslideBefore", "Landslide"],
          "Tateyama": ["Avalanche"]}
SITE_OF_LEVEL = {lv: s for s, lvs in LEVELS.items() for lv in lvs}
CANOPY_TILE_M = 48.0  # vivid2.backdrop.CANOPY_TILE_M
MAP_HALF_CM = 50400.0  # vivid2.backdrop.MAP_HALF_M
# Per site: tint (linear RGB) and brightness on the stored albedo, and how strongly the canopy texture shows
# Ground: the open forest's floor next to the map (linear albedo), OpenStrength how much of it shows
# between the crowns, fading out over OpenFadeM from the map's edge
LOOK = {"Lishan": {"Tint": (1.0, 1.0, 1.0), "Brightness": 0.85, "DetailStrength": 0.8,
                   "Ground": (0.07, 0.035, 0.02), "OpenStrength": 0.9, "OpenFadeM": 1500.0},
        "Tateyama": {"Tint": (1.0, 1.0, 1.0), "Brightness": 1.0, "DetailStrength": 0.8,
                     "Ground": (0.05, 0.045, 0.04), "OpenStrength": 0.0, "OpenFadeM": 1500.0}}
# Component flags: the map's lighting stays exactly as without the backdrop
FLAGS = {"CastShadow": False, "bAffectDistanceFieldLighting": False, "bAffectDynamicIndirectLighting": False,
         "bAffectIndirectLightingWhileHidden": False, "bVisibleInRealTimeSkyCaptures": False,
         "bVisibleInReflectionCaptures": False, "bVisibleInRayTracing": False, "bReceivesDecals": False}
# Height-fog cap. The levels' exponential fog (density 0.0436, falloff 0.2 at Z -68.5 m) doubles every 50 m
# going down, so the real valleys 1 km below a map fill with opaque sky-blue fog: blue "lakes". Capped, they
# read as hazy terrain. Inside a map the fog never gets near the cap (worst pair of points: 0.27 on the
# Lishan maps, 0.30 on Avalanche; docs/environments.md), so every in-map pixel renders as before.
FOG_MAX_OPACITY = 0.5
# Capture poses: (level, name, north, east, Unreal Z m, pitch, yaw) - near-level looks, then obliques
POSES = [("ForestTaiwan", "heli_look", 25.9, -33.7, 329.9, -5.0, -51.9),
         ("ForestTaiwan", "west_valley", 0.0, 0.0, 400.0, -3.0, 270.0),
         ("ForestTaiwan", "north_high", 0.0, 0.0, 450.0, -8.0, 20.0),
         ("ForestTaiwan", "edge_low", 380.0, 120.0, 330.0, -12.0, 10.0),
         ("ForestTaiwan", "west_edge", -17.0, -380.0, 300.0, -12.0, 270.0),
         ("ForestTaiwan", "east_top", 0.0, 800.0, 900.0, -89.0, 0.0),
         ("Landslide", "heli_look", -250.2, 420.8, 209.5, -5.3, -3.7),
         ("Avalanche", "heli_look", 168.2, -332.0, 68.3, -4.7, -122.7),
         ("Avalanche", "west_plain", 0.0, 0.0, 400.0, -3.0, 270.0),
         ("Avalanche", "east_high", 0.0, 0.0, 450.0, -8.0, 90.0)]


def mesh_path(site: str) -> str:
    return f"{BD}/SM_VIVID2_Backdrop_{site}"


def mi_path(site: str) -> str:
    return f"{BD}/MI_VIVID2_Backdrop_{site}"


def fresh(m: Mcp, path: str) -> None:
    if m.tool(A, "exists", {"path": path}):
        m.tool(A, "delete", {"path": path})


# -- assets --------------------------------------------------------------------------------------------

def make_material(m: Mcp) -> None:
    """Base colour = vertex colour squared (it holds the square root of the albedo) x Tint x Brightness,
    shaded by the world-aligned canopy texture where the vertex alpha says forest. Near the map the
    forest is open like the map's: Ground shows between the texture's crowns, fading out over OpenFadeM
    from the map's edge."""
    folder, name = MAT.rsplit("/", 1)
    m.tool(MT, "create_material", {"folder_path": folder, "asset_name": name})
    g = _Mat(m, MAT)

    def scalar(nm, v):
        return g.add("MaterialExpressionScalarParameter", ParameterName=nm, DefaultValue=v)

    def vector(nm, rgb):
        return g.add("MaterialExpressionVectorParameter", ParameterName=nm,
                     DefaultValue={"R": rgb[0], "G": rgb[1], "B": rgb[2], "A": 1.0})

    def one(cls, a, a_out=""):
        e = g.add(cls)
        g.link(a, a_out, e, "")
        return e

    def mask(src, ch):
        e = g.add("MaterialExpressionComponentMask", R=ch == "R", G=ch == "G", B=ch == "B", A=False)
        g.link(src, "", e, "")
        return e

    def out(e, prop, pin=""):
        m.tool(MT, "connect_to_output", {"expression": e, "output_name": pin, "material_property": prop})

    mul = "MaterialExpressionMultiply"
    vc = g.add("MaterialExpressionVertexColor")
    albedo = g.op(mul, vc, vc)
    col = g.op(mul, g.op(mul, albedo, vector("Tint", (1.0, 1.0, 1.0)), "", "RGB"), scalar("Brightness", 1.0))
    # canopy texture, world-aligned at two scales so its repeat doesn't show
    wp = g.add("MaterialExpressionWorldPosition")
    xy = g.add("MaterialExpressionComponentMask", R=True, G=True, B=False, A=False)
    g.link(wp, "", xy, "")
    uv1 = g.op("MaterialExpressionDivide", xy, g.const(CANOPY_TILE_M * 100.0))
    uv2 = g.op("MaterialExpressionAdd", g.op("MaterialExpressionDivide", xy, g.const(CANOPY_TILE_M * 100.0 * 2.37)),
               g.const(0.37))
    t1 = g.add("MaterialExpressionTextureSample", Texture=obj(CANOPY)["refPath"], SamplerType="SAMPLERTYPE_LinearGrayscale")
    t2 = g.add("MaterialExpressionTextureSample", Texture=obj(CANOPY)["refPath"], SamplerType="SAMPLERTYPE_LinearGrayscale")
    g.link(uv1, "", t1, "UVs")
    g.link(uv2, "", t2, "UVs")
    detail = g.op("MaterialExpressionAdd", t1, t2, "R", "R")  # mean about 1
    strength = g.op(mul, vc, scalar("DetailStrength", 0.8), "A")
    canopy = g.op(mul, col, g.lerp(g.const(1.0), detail, strength))
    # open forest near the map: ground between the crowns of the first texture
    crown = one("MaterialExpressionSaturate",
                g.op(mul, g.op("MaterialExpressionSubtract", t1, g.const(0.32), "R"), g.const(5.0)))
    cheb = g.op("MaterialExpressionMax", one("MaterialExpressionAbs", mask(wp, "R")),
                one("MaterialExpressionAbs", mask(wp, "G")))
    fade = g.op(mul, scalar("OpenFadeM", 1500.0), g.const(100.0))
    near = one("MaterialExpressionOneMinus", one("MaterialExpressionSaturate", g.op(
        "MaterialExpressionDivide", g.op("MaterialExpressionSubtract", cheb, g.const(MAP_HALF_CM)), fade)))
    gap = g.op(mul, g.op(mul, one("MaterialExpressionOneMinus", crown), near),
               g.op(mul, vc, scalar("OpenStrength", 0.0), "A"))
    ground = g.op(mul, vector("Ground", (0.07, 0.035, 0.02)),
                  g.op("MaterialExpressionAdd", t2, g.const(0.5), "R"), "RGB")
    out(g.lerp(canopy, ground, gap), "MP_BaseColor")
    out(scalar("Roughness", 0.95), "MP_Roughness")
    out(scalar("Specular", 0.25), "MP_Specular")
    m.tool(MT, "layout_expressions", {"material_or_function": g.mat})
    m.tool(MT, "recompile", {"material_or_function": g.mat})
    m.tool(A, "save_assets", {"asset_paths": [MAT]})


def set_look(m: Mcp, site: str) -> None:
    inst = obj(mi_path(site))
    look = LOOK[site]
    for k in ("Tint", "Ground"):
        r, gr, b = look[k]
        m.tool(MI, "set_vector_parameter", {"instance": inst, "name": k, "value": {"R": r, "G": gr, "B": b, "A": 1.0}})
    for k in ("Brightness", "DetailStrength", "OpenStrength", "OpenFadeM"):
        m.tool(MI, "set_scalar_parameter", {"instance": inst, "name": k, "value": float(look[k])})
    m.tool(A, "save_assets", {"asset_paths": [mi_path(site)]})


@contextmanager
def fbx_vertex_colours(m: Mcp, normals: bool = False):
    """StaticMeshTools.import_file has no vertex-colour option and the FBX importer's default ignores them,
    so switch the importer's defaults (its class default objects, in memory only) to keep them while
    importing, then put them back. ``normals``: also keep the file's normals instead of computing them."""
    for p in FBX_IMPORT_DEFAULTS:
        setp(m, {"refPath": p}, VertexColorImportOption="Replace", **(
            {"NormalImportMethod": "FBXNIM_ImportNormals"} if normals else {}))
    try:
        yield
    finally:
        for p in FBX_IMPORT_DEFAULTS:
            setp(m, {"refPath": p}, VertexColorImportOption="Ignore", **(
                {"NormalImportMethod": "FBXNIM_ComputeNormals"} if normals else {}))


def step_assets(m: Mcp, sites) -> None:
    current = m.tool(SCENE, "get_current_level", {})
    if current.rsplit("/", 1)[-1] in SITE_OF_LEVEL and _actors(m, ACTOR):
        raise SystemExit(f"{current} holds a Backdrop actor: open another level (e.g. TestYard) first")
    png = SOURCE / "T_VIVID2_Backdrop_Canopy.png"
    for site in sites:
        fbx = SOURCE / site / f"SM_VIVID2_Backdrop_{site}.fbx"
        if not fbx.exists() or not png.exists():
            raise SystemExit(f"missing {fbx} or {png}: run `vivid2 terrain backdrop` and tools/backdrop_blender.py")
    for site in sites:
        fresh(m, mesh_path(site))
        fresh(m, mi_path(site))
    fresh(m, MAT)
    fresh(m, CANOPY)
    folder, name = CANOPY.rsplit("/", 1)
    m.tool(TEX, "import_file", {"folder_path": folder, "asset_name": name, "source_file": str(png)})
    setp(m, obj(CANOPY), SRGB=False, CompressionSettings="TC_Grayscale")
    m.tool(A, "save_assets", {"asset_paths": [CANOPY]})
    make_material(m)
    for site in sites:
        folder, name = mi_path(site).rsplit("/", 1)
        m.tool(MI, "create", {"folder_path": folder, "asset_name": name, "parent": obj(MAT)})
        set_look(m, site)

        folder, name = mesh_path(site).rsplit("/", 1)
        t0 = time.time()
        with fbx_vertex_colours(m):
            m.tool(SM, "import_file", {"folder_path": folder, "asset_name": name,
                                       "source_file": str(SOURCE / site / f"SM_VIVID2_Backdrop_{site}.fbx"),
                                       "import_materials": False, "import_textures": False, "combine_meshes": True})
        mesh = obj(mesh_path(site))
        got = json.loads(m.tool(OBJ, "get_properties", {"instance": mesh, "properties": ["AssetImportData"]}))
        opt = json.loads(m.tool(OBJ, "get_properties", {"instance": got["AssetImportData"],
                                                        "properties": ["VertexColorImportOption"]}))
        if opt.get("VertexColorImportOption") != "Replace":
            raise RuntimeError(f"{mesh_path(site)}: vertex colours not imported ({opt})")
        slots = [s.get("slotName") or s.get("name") if isinstance(s, dict) else s
                 for s in m.tool(SM, "get_material_slots", {"mesh": mesh})]
        if slots != ["Backdrop"]:
            raise RuntimeError(f"{mesh_path(site)}: slots {slots}, expected ['Backdrop']")
        m.tool(SM, "set_material", {"mesh": mesh, "slot_name": "Backdrop", "material": obj(mi_path(site))})
        m.tool(SM, "remove_collisions", {"mesh": mesh})  # the import's convex hull would cover the map
        body = json.loads(m.tool(OBJ, "get_properties", {"instance": mesh, "properties": ["BodySetup"]}))["BodySetup"]
        setp(m, body, CollisionTraceFlag="CTF_UseComplexAsSimple")
        if m.tool(SM, "is_nanite_enabled", {"mesh": mesh}):  # see NANITE
            m.tool(SM, "set_nanite_enabled", {"mesh": mesh, "enabled": False})
        m.tool(A, "save_assets", {"asset_paths": [mesh_path(site)]})
        b = m.tool(SM, "get_bounds", {"mesh": mesh})
        tris = m.tool(SM, "get_triangle_count", {"mesh": mesh, "lod_index": 0})
        want = json.loads((SOURCE / site / "backdrop.json").read_text(encoding="utf-8"))["triangles"]
        if tris != want:
            raise RuntimeError(f"{mesh_path(site)}: {tris} triangles, the source has {want}")
        print(f"{mesh_path(site)}: {tris} triangles, bounds z {b['min']['z'] / 100:.0f}..{b['max']['z'] / 100:.0f} m, "
              f"x {b['min']['x'] / 100:.0f}..{b['max']['x'] / 100:.0f} m ({time.time() - t0:.0f} s)")


# -- place ---------------------------------------------------------------------------------------------

def step_place(m: Mcp, levels) -> None:
    for name in levels:
        site = SITE_OF_LEVEL[name]
        level = f"{MAP_DIR}/{name}"
        _open(m, level)
        old = _actors(m, ACTOR)
        for a in old:
            m.tool(SCENE, "remove_from_scene", {"actor": a})
        act = m.tool(SCENE, "add_to_scene_from_asset", {
            "asset_path": mesh_path(site), "name": ACTOR,
            "xform": {"location": {"x": 0, "y": 0, "z": 0}, "rotation": {"pitch": 0, "yaw": 0, "roll": 0},
                      "scale": {"x": 1, "y": 1, "z": 1}}})
        comp = m.tool(ACTOR_TOOLS, "get_root_component", {"actor": act})
        setp(m, comp, **FLAGS)
        got = json.loads(m.tool(OBJ, "get_properties", {"instance": comp, "properties": list(FLAGS)}))
        wrong = {k: got.get(k) for k, v in FLAGS.items() if got.get(k) != v}
        if wrong:
            raise RuntimeError(f"{level}: flags not set: {wrong}")
        fogs = _actors(m, "ExponentialHeightFog")
        if len(fogs) != 1:
            raise RuntimeError(f"{level}: expected one ExponentialHeightFog, found {len(fogs)}")
        fog = m.tool(ACTOR_TOOLS, "get_root_component", {"actor": fogs[0]})
        setp(m, fog, FogMaxOpacity=FOG_MAX_OPACITY)
        _save_settled(m, level)
        print(f"{level}: removed {len(old)} old backdrop actor(s), placed {mesh_path(site)} as '{ACTOR}', "
              f"fog capped at {FOG_MAX_OPACITY}; saved")


# -- capture -------------------------------------------------------------------------------------------

def step_capture(m: Mcp, levels, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in levels:
        poses = [p for p in POSES if p[0] == name]
        if not poses:
            continue
        _open(m, f"{MAP_DIR}/{name}")
        time.sleep(20)  # shaders and streaming after a level load
        for _, tag, n, e, z, pitch, yaw in poses:
            capture(m, out / f"{name}_{tag}.png", n, e, z, pitch, yaw)  # one to settle exposure
            time.sleep(2)
            p = capture(m, out / f"{name}_{tag}.png", n, e, z, pitch, yaw)
            print(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="assets,place")
    ap.add_argument("--sites", default=",".join(LEVELS))
    ap.add_argument("--maps", help="levels for place/capture (default: every level of --sites)")
    ap.add_argument("--out", default=str(ROOT / "runs" / "_backdrop"), help="capture folder")
    ap.add_argument("--url", default=URL)
    args = ap.parse_args()
    m = Mcp(args.url)
    sites = [s for s in args.sites.split(",") if s]
    levels = args.maps.split(",") if args.maps else [lv for s in sites for lv in LEVELS[s]]
    for step in args.steps.split(","):
        if step == "assets":
            step_assets(m, sites)
        elif step == "look":
            for s in sites:
                set_look(m, s)
        elif step == "place":
            step_place(m, levels)
        elif step == "capture":
            step_capture(m, levels, Path(args.out))
        else:
            raise SystemExit(f"unknown step {step}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
