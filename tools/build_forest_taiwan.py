"""Build the ForestTaiwan map in the open editor, through its MCP server (UE 5.8).

ForestTaiwan is ForestSAR's site as a Taiwan mountain forest with a hiking trail: the same landscape,
terrain model and lighting, and a tree wherever ForestSAR has one (except on the trail). Realistic trees
come first: most are the Forest Fire pack's birches, recoloured as evergreen broadleaf trees, under our
own taller Taiwan red pines and hemlocks, with our dwarf bamboo (tools/taiwan_trees_blender.py).
The trail is painted, not cut, so the terrain stays ForestSAR's. One layout,
unreal/VIVID2Env/SourceData/ForestTaiwan/layout.json, holds the trail; one mask made from it (the
distance to the trail) is read by both the ground material and the forest graph.

Steps (run some with --steps; each can be rerun):
    meshes  import our trees, bamboo and their textures into /Game/VIVID2/Vegetation, with two master
            materials (M_VIVID2_Foliage, M_VIVID2_Bark), an instance per texture, and collision: 24
            convex hulls per tree (as tools/apply_tree_collision.py), none on the bamboo. No wind, so
            these plants look the same in every frame. Rerun looks and forest after it.
    looks   our foliage's colours (FOLIAGE_LOOK), and the pack's swaying materials as child instances
            with the wind off, some recoloured (PACK_LOOK), in /Game/VIVID2/Materials/ForestTaiwan.
            Updated in place: new colours need only this step.
    level   create /Game/VIVID2/Maps/ForestTaiwan if missing: a copy of ForestSAR with its own marker
            (BP_VIVID2Map_ForestTaiwan)
    masks   SourceData/ForestTaiwan/trail_mask.png: 1 on the trail's centre line, 0 from TRAIL_REACH_M
            away, linear in between, encoded as every VIVID 2 mask (128 + 127 b); imported as
            /Game/VIVID2/Textures/T_VIVID2_ForestTaiwan_TrailMask
    forest  PCG_VIVID2_ForestTaiwan: a copy of PCG_VIVID2_Forest with the same sampling, this map's
            plants (TREES, UNDERSTORY; grass and clutter as in ForestSAR) and each layer kept CLEAR_M
            off the trail. A share of the tree points becomes the tall trees (TALL), and dwarf bamboo is
            added under the trees (THICKETS) and in patches of the clearings (BAMBOO). The pack's plants
            wear the looks step's materials. Set on the map's PCG volume, the forest regenerated, the
            level saved
    ground  M_VIVID2_Landscape_ForestTaiwan: a copy of M_VIVID2_Landscape with pine-needle litter
            colours and the trail's packed dirt; set on the landscape, the level saved

Sizes: ForestSAR scales its trees 0.7-1.1 and its understory 0.7-1.3; here both stop at 1.0, and the tall
trees have 0.9-1.0 of their own. Every tall tree (19.8-30.3 m) is taller than every birch of its layer
(7-18.9 m), none is over the 31 m the forest scenarios assume, and no bamboo is taller than 2 m.

    1. blender --background --factory-startup --python tools/taiwan_trees_blender.py -- \\
           --out unreal/VIVID2Env/SourceData/Vegetation
    2. install the Forest Fire pack and run tools/apply_tree_collision.py once (docs/environments.md)
    3. open unreal/VIVID2Env in UE 5.8 with the MCP server on, stop Play-In-Editor
    4. python tools/build_forest_taiwan.py [--steps meshes,looks,level,masks,forest,ground]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time

import numpy as np

from _mcp import URL, Mcp
from apply_tree_collision import HULL_VERTS, HULLS
from build_landslide import (A, BASE, FOREST_LAYERS, FOREST_SRC, GROUND_SRC, MAP_DIR, MT, OBJ, PACK_TEX, PCG, ROOT,
                             SCENE, _actors, _Mat, _open, _save_settled, obj, setp)

NAME = "ForestTaiwan"
LEVEL, MARKER = f"{MAP_DIR}/{NAME}", f"{MAP_DIR}/BP_VIVID2Map_{NAME}"
SOURCE = ROOT / "unreal/VIVID2Env/SourceData"
LAYOUT, TRAIL_PNG = SOURCE / NAME / "layout.json", SOURCE / NAME / "trail_mask.png"
TRAIL_TEX = f"/Game/VIVID2/Textures/T_VIVID2_{NAME}_TrailMask"
GRAPH = f"/Game/VIVID2/PCG/PCG_VIVID2_{NAME}"
GROUND = f"/Game/VIVID2/Materials/M_VIVID2_Landscape_{NAME}"
VEG = "/Game/VIVID2/Vegetation"
FOLIAGE, BARK = f"{VEG}/M_VIVID2_Foliage", f"{VEG}/M_VIVID2_Bark"
LOOKS = f"/Game/VIVID2/Materials/{NAME}"
SM = "editor_toolset.toolsets.static_mesh.StaticMeshTools"
MI = "editor_toolset.toolsets.material_instance.MaterialInstanceTools"
TEX = "editor_toolset.toolsets.texture.TextureTools"

# mesh -> species (its textures and materials), in build order
MESHES = {"RedPine_A": "RedPine", "RedPine_B": "RedPine", "Hemlock_A": "Hemlock", "Hemlock_B": "Hemlock",
          "DwarfBamboo_A": "DwarfBamboo", "DwarfBamboo_B": "DwarfBamboo", "DwarfBamboo_C": "DwarfBamboo"}
SLOTS = {"RedPine": ("Bark", "BarkUpper", "Foliage"), "Hemlock": ("Bark", "Foliage"),
         "DwarfBamboo": ("Culm", "Foliage")}
MAX_TREE_M = 31.0       # what the forest scenarios' survey heights assume (docs/missions.md)
MASK_CLIP = 0.33
# Tried in turn until no gap is over MAX_GAP_M. apply_tree_collision.py's 500,000 left a 0.58 m hole in the
# thin trunk of an 18 m red pine (not used any more); more hulls did not help, finer voxels did (but take up
# to a minute). Today's four trees pass at 1,000,000.
PRECISIONS = (1000000, 2000000, 4000000)
MAX_GAP_M = 0.2         # the tallest vertical gap allowed between a tree's hulls (smaller than a drone)

# How our foliage looks: a linear tint on its texture and the master material's other parameters. Set
# against the birches' crowns in the same survey photos; real conifers are darker than broadleaf trees.
FOLIAGE_LOOK = {"RedPine": {"Tint": (0.46, 0.40, 0.56), "ShadeStrength": 0.5, "Transmission": 0.6},
                "Hemlock": {"Tint": (0.52, 0.46, 0.41), "ShadeStrength": 0.4, "Transmission": 0.8},
                # olive: bright yellow-green clumps could be mistaken for yellow clothing
                "DwarfBamboo": {"Tint": (0.12, 0.13, 0.13), "Transmission": 0.3}}
UP_NORMAL = 0.6         # foliage is shaded as if turned this far upwards: flat cards facing away went black

# The Forest Fire pack's plants wear child instances of its materials with the wind off: with a still
# camera, 38-40 % of ForestSAR's pixels change between photos 3-10 s apart. PACK_LOOK recolours
# some of them as well: the birches stand in for the evergreen broadleaf trees of Taiwan's mountains, so
# their leaves are a deeper green and their pale bark grey-brown.
PACK_MI = "/Game/ForestFire/Materials/MatInstances"
WIND = ("Directional Strength", "Global Bend Strength", "Rotational Strength", "Vertex Noise Strength")
BIRCH_LEAVES = {"Base Tint": (0.42, 0.58, 0.50), "Base Desaturation": 0.15, "SSS Mult": 0.8}
BIRCH_BARK = {"Base Tint": (0.40, 0.34, 0.28), "Base Desaturation": 0.2}
PACK_LOOK = {"MI_Birch_Large_01": BIRCH_LEAVES, "MI_Birch_Small_01": BIRCH_LEAVES,
             "MI_Bark_Birch_Large_01": BIRCH_BARK, "MI_Bark_Birch_Small_01": BIRCH_BARK}

# What grows where: mesh -> weight. "pack:" is one of the pack's meshes in ForestSAR's layer.
# Realistic trees come first: most of the main layer is the pack's birches (all but its 28 m one, so they
# stay a lower layer, 7-18.9 m), and TALL_SHARE of the trees are our Taiwan pines and hemlocks, at
# 19.8-30.3 m taller than every birch. Both shares are choices, not a survey of one place.
TREES = {"pack:SM_Birch_Large_01": 5, "pack:SM_Birch_Small_01": 1}
TALL = {"RedPine_A": 1, "RedPine_B": 1, "Hemlock_A": 1, "Hemlock_B": 1}
TALL_SHARE, TALL_SCALE = 0.125, (0.9, 1.0)
UNDERSTORY = {"DwarfBamboo_A": 3, "DwarfBamboo_B": 3, "DwarfBamboo_C": 2, "pack:SM_Fern_01": 3,
              "pack:SM_Birch_Small_01": 1}                    # solid, 1 in 12, as in ForestSAR
SCALE_MAX = {"TreePose": 1.0, "UnderPose": 1.0}
# Dwarf bamboo besides the understory's. In the clearings: added to some grass points, inside patches of a
# noise; tall bamboo hides people lying in it, so it covers only a small share of a clearing. Under the
# trees: thickets with their own sampler (so no other plant moves), only where the canopy noise has forest.
BAMBOO = {"patch_scale": 5.0, "patch_from": 0.62, "ratio": 0.25, "scale": (0.7, 1.0),
          "mix": {"DwarfBamboo_A": 1, "DwarfBamboo_B": 3, "DwarfBamboo_C": 3}}
THICKETS = {"per_m2": 0.09, "patch_scale": 4.0, "patch_from": 0.5,
            "mix": {"DwarfBamboo_A": 3, "DwarfBamboo_B": 3, "DwarfBamboo_C": 2}}

TRAIL_REACH_M = 8.0     # the mask's distance range
# No plant's foot closer to the trail's centre line than this. A bamboo clump is up to 4.6 m wide and a big
# rock about 6 m; tree crowns may hang over the trail.
CLEAR_M = {"Tree": 2.0, "Under": 3.0, "Grass": 1.0, "Clutter": 4.0}
BAMBOO_CLEAR_M = 3.0

GROUND_TINT = (0.60, 0.50, 0.40)        # pine-needle litter: browner than ForestSAR's (0.62, 0.58, 0.52)
GREEN_AMOUNT = 0.65                     # less moss than ForestSAR's 0.85
TRAIL_TINT = (0.95, 0.80, 0.64)         # trodden dirt, lighter than the litter


def layout() -> dict:
    return json.loads(LAYOUT.read_text(encoding="utf-8"))


def mesh_path(name: str) -> str:
    return f"{VEG}/SM_VIVID2_{name}"


def tex_path(species: str, slot: str) -> str:
    return f"{VEG}/T_VIVID2_{species}_{slot}"


def mi_path(species: str, slot: str) -> str:
    return f"{VEG}/MI_VIVID2_{species}_{slot}"


def still_path(pack_mi: str) -> str:
    """Our wind-free instance of a pack material instance (``MI_Fern_01`` -> .../MI_VIVID2_Fern_01_Still)."""
    return f"{LOOKS}/MI_VIVID2_{pack_mi[len('MI_'):]}_Still"


def fresh(m: Mcp, path: str) -> None:
    if m.tool(A, "exists", {"path": path}):
        m.tool(A, "delete", {"path": path})


def import_texture(m: Mcp, path: str, source, **settings) -> None:
    fresh(m, path)
    folder, name = path.rsplit("/", 1)
    m.tool(TEX, "import_file", {"folder_path": folder, "asset_name": name, "source_file": str(source)})
    setp(m, obj(path), **settings)
    m.tool(A, "save_assets", {"asset_paths": [path]})


# -- meshes --------------------------------------------------------------------------------------------

def hull_gaps(m: Mcp, mesh) -> tuple:
    """How many convex hulls the mesh has, and the tallest height range between them with none (m)."""
    body = json.loads(m.tool(OBJ, "get_properties", {"instance": mesh, "properties": ["BodySetup"]}))["BodySetup"]
    geom = json.loads(m.tool(OBJ, "get_properties", {"instance": body, "properties": ["AggGeom"]}))["AggGeom"]
    spans = sorted((min(v["z"] for v in c["vertexData"]) / 100.0, max(v["z"] for v in c["vertexData"]) / 100.0)
                   for c in geom.get("convexElems", []))
    gap, top = 0.0, spans[0][1] if spans else 0.0
    for lo, hi in spans:
        gap, top = max(gap, lo - top), max(top, hi)
    return len(spans), gap


def make_masters(m: Mcp) -> None:
    """The two master materials: colour x the mesh's ``Col`` shade x a tint. Neither moves vertices."""
    any_foliage, any_bark = tex_path("RedPine", "Foliage"), tex_path("RedPine", "Bark")
    for path, texture, foliage in ((FOLIAGE, any_foliage, True), (BARK, any_bark, False)):
        folder, name = path.rsplit("/", 1)
        m.tool(MT, "create_material", {"folder_path": folder, "asset_name": name})
        g = _Mat(m, path)
        if foliage:
            setp(m, g.mat, BlendMode="BLEND_Masked", ShadingModel="MSM_TwoSidedFoliage", TwoSided=True,
                 OpacityMaskClipValue=MASK_CLIP, bTangentSpaceNormal=False)
        setp(m, g.mat, bUsedWithInstancedStaticMeshes=True)  # a packaged build has no shader for it otherwise

        def scalar(nm, v):
            return g.add("MaterialExpressionScalarParameter", ParameterName=nm, DefaultValue=v)

        def out(e, prop, pin=""):
            m.tool(MT, "connect_to_output", {"expression": e, "output_name": pin, "material_property": prop})

        t = g.add("MaterialExpressionTextureSampleParameter2D", ParameterName="Texture", Texture=obj(texture)["refPath"],
                  SamplerType="SAMPLERTYPE_Color")
        tint = g.add("MaterialExpressionVectorParameter", ParameterName="Tint",
                     DefaultValue={"R": 1.0, "G": 1.0, "B": 1.0, "A": 1.0})
        shade = g.lerp(g.const(1.0), g.add("MaterialExpressionVertexColor"), scalar("ShadeStrength", 1.0), "", "R")
        col = g.op("MaterialExpressionMultiply", g.op("MaterialExpressionMultiply", t, tint, "RGB"), shade)
        out(col, "MP_BaseColor")
        out(scalar("Roughness", 0.75 if foliage else 0.9), "MP_Roughness")
        out(scalar("Specular", 0.2), "MP_Specular")
        if foliage:
            out(t, "MP_OpacityMask", "A")
            out(g.op("MaterialExpressionMultiply", col, scalar("Transmission", 0.5)), "MP_SubsurfaceColor")
            face = g.op("MaterialExpressionMultiply", g.add("MaterialExpressionVertexNormalWS"),
                        g.add("MaterialExpressionTwoSidedSign"))
            nrm = g.add("MaterialExpressionNormalize")
            g.link(g.lerp(face, g.const3(0.0, 0.0, 1.0), scalar("UpNormal", UP_NORMAL)), "", nrm, "")
            out(nrm, "MP_Normal")  # world space
        m.tool(MT, "layout_expressions", {"material_or_function": g.mat})
        m.tool(MT, "recompile", {"material_or_function": g.mat})
        m.tool(A, "save_assets", {"asset_paths": [path]})


def step_meshes(m: Mcp) -> None:
    if m.tool(SCENE, "get_current_level", {}) == LEVEL:
        _open(m, f"{MAP_DIR}/{BASE}")  # the level uses what is about to be replaced
    for name in MESHES:
        fresh(m, mesh_path(name))
    for sp, slots in SLOTS.items():
        for slot in slots:
            fresh(m, mi_path(sp, slot))
    for path in (FOLIAGE, BARK):
        fresh(m, path)

    for sp, slots in SLOTS.items():
        for slot in slots:
            extra = {}
            if slot == "Foliage":  # keep the leaves' coverage in the small mips: crowns thin out with distance otherwise
                extra = {"AlphaCoverageThresholds": {"x": 0.0, "y": 0.0, "z": 0.0, "w": MASK_CLIP},
                         "bDoScaleMipsForAlphaCoverage": True}
            import_texture(m, tex_path(sp, slot), SOURCE / f"Vegetation/T_VIVID2_{sp}_{slot}.png", SRGB=True,
                           NeverStream=True, **extra)
    make_masters(m)
    for sp, slots in SLOTS.items():
        for slot in slots:
            path = mi_path(sp, slot)
            folder, name = path.rsplit("/", 1)
            inst = m.tool(MI, "create", {"folder_path": folder, "asset_name": name,
                                         "parent": obj(FOLIAGE if slot == "Foliage" else BARK)})
            m.tool(MI, "set_texture_parameter", {"instance": inst, "name": "Texture", "value": obj(tex_path(sp, slot))})
            m.tool(A, "save_assets", {"asset_paths": [path]})

    for name, sp in MESHES.items():
        path = mesh_path(name)
        folder, asset = path.rsplit("/", 1)
        m.tool(SM, "import_file", {"folder_path": folder, "asset_name": asset,
                                   "source_file": str(SOURCE / f"Vegetation/VIVID2_{name}.fbx"),
                                   "import_materials": False, "combine_meshes": True})
        mesh = obj(path)
        slots = [s.get("slotName") or s.get("name") if isinstance(s, dict) else s
                 for s in m.tool(SM, "get_material_slots", {"mesh": mesh})]
        want = {f"{sp}_{slot}": mi_path(sp, slot) for slot in SLOTS[sp]}  # the FBX's material names
        if set(slots) != set(want):
            raise RuntimeError(f"{path}: slots {slots}, expected {list(want)}")
        for slot, inst in want.items():
            m.tool(SM, "set_material", {"mesh": mesh, "slot_name": slot, "material": obj(inst)})
        if m.tool(SM, "is_nanite_enabled", {"mesh": mesh}):
            m.tool(SM, "set_nanite_enabled", {"mesh": mesh, "enabled": False})
        if sp == "DwarfBamboo":
            m.tool(SM, "remove_collisions", {"mesh": mesh})
            hulls = "no collision"
        else:
            for precision in PRECISIONS:
                if not m.tool(SM, "generate_convex_collisions", {"mesh": mesh, "hull_count": HULLS,
                                                                 "max_hull_verts": HULL_VERTS,
                                                                 "hull_precision": precision}):
                    raise RuntimeError(f"{path}: no collision generated")
                count, gap = hull_gaps(m, mesh)
                if count and gap <= MAX_GAP_M:
                    break
            else:
                raise RuntimeError(f"{path}: {count} hulls with a {gap:.2f} m gap: a drone could pass through the tree")
            hulls = f"{count} hulls (widest gap {gap:.2f} m, precision {precision})"
        b = m.tool(SM, "get_bounds", {"mesh": mesh})
        top = b["max"]["z"] / 100.0
        if top > MAX_TREE_M:
            raise RuntimeError(f"{path}: {top:.1f} m tall, over {MAX_TREE_M:.0f} m")
        m.tool(A, "save_assets", {"asset_paths": [path]})
        tris = m.tool(SM, "get_triangle_count", {"mesh": mesh, "lod_index": 0})
        print(f"{path}: {top:.1f} m above ground, {tris} triangles, {hulls}")


# -- looks ---------------------------------------------------------------------------------------------

def mesh_entries(m: Mcp, graph: str, spawner: str) -> list:
    """A spawner's weighted mesh entries."""
    info = m.tool(PCG, "GetNodeInfo", {"node": {"refPath": f"{graph}.{graph.rsplit('/', 1)[-1]}:{spawner}"}})
    sel = (json.loads(info) if isinstance(info, str) else info)["paramOverrides"]["meshSelectorParameters"]
    return json.loads(m.tool(OBJ, "get_properties", {"instance": sel, "properties": ["MeshEntries"]}))["MeshEntries"]


def slot_materials(m: Mcp, mesh) -> list:
    """The material of each slot of a static mesh: its path, or None."""
    slots = json.loads(m.tool(OBJ, "get_properties", {"instance": mesh, "properties": ["StaticMaterials"]}))["StaticMaterials"]
    out = []
    for s in slots:
        mi = s.get("materialInterface")
        out.append(mi.get("refPath") if isinstance(mi, dict) else None)
    return out


def set_look(m: Mcp, inst, look: dict) -> None:
    for name, v in look.items():
        if isinstance(v, tuple):
            m.tool(MI, "set_vector_parameter", {"instance": inst, "name": name,
                                                "value": {"r": v[0], "g": v[1], "b": v[2], "a": 1.0}})
        else:
            m.tool(MI, "set_scalar_parameter", {"instance": inst, "name": name, "value": v})


def step_looks(m: Mcp) -> None:
    for sp, look in FOLIAGE_LOOK.items():
        path = mi_path(sp, "Foliage")
        if m.tool(A, "exists", {"path": path}):
            set_look(m, obj(path), look)
            m.tool(A, "save_assets", {"asset_paths": [path]})

    used = {n[len("pack:"):] for mix in (TREES, UNDERSTORY) for n in mix if n.startswith("pack:")}
    swaying = {}  # pack material instance -> its wind parameters
    for spawner in ("TreeSpawner", "UnderSpawner", "GrassSpawner", "ClutterSpawner"):
        for e in mesh_entries(m, FOREST_SRC, spawner):
            mesh = e["descriptor"]["staticMesh"]
            if spawner in ("TreeSpawner", "UnderSpawner") and mesh["refPath"].rsplit(".", 1)[-1] not in used:
                continue
            for ref in slot_materials(m, mesh):
                if ref is None or ref in swaying:
                    continue
                names = {p["name"] for p in m.tool(MI, "list_parameters", {"material": {"refPath": ref}})}
                wind = [w for w in WIND if w in names
                        and m.tool(MI, "get_scalar_parameter", {"instance": {"refPath": ref}, "name": w}) != 0]
                if wind:
                    swaying[ref] = wind
    unknown = set(PACK_LOOK) - {ref.rsplit(".", 1)[-1] for ref in swaying}
    if unknown:
        raise RuntimeError(f"PACK_LOOK names materials this map's plants don't wear: {sorted(unknown)}")
    for ref, wind in swaying.items():
        short = ref.rsplit(".", 1)[-1]
        path = still_path(short)
        folder, name = path.rsplit("/", 1)
        if m.tool(A, "exists", {"path": path}):  # updated in place: the level's plants wear it
            inst = obj(path)
            m.tool(MI, "clear_parameters", {"instance": inst})
        else:
            inst = m.tool(MI, "create", {"folder_path": folder, "asset_name": name, "parent": {"refPath": ref}})
        set_look(m, inst, {**{w: 0.0 for w in wind}, **PACK_LOOK.get(short, {})})
        left = [w for w in wind if m.tool(MI, "get_scalar_parameter", {"instance": inst, "name": w}) != 0]
        if left:
            raise RuntimeError(f"{path}: still has wind ({left})")
        m.tool(A, "save_assets", {"asset_paths": [path]})
    print(f"{LOOKS}: {len(swaying)} pack materials without wind, {len(PACK_LOOK)} of them recoloured "
          f"({', '.join(sorted(r.rsplit('.', 1)[-1] for r in swaying))})")


# -- level ---------------------------------------------------------------------------------------------

def step_level(m: Mcp) -> None:
    if not m.tool(A, "exists", {"path": MARKER}):
        m.tool(A, "duplicate", {"path": f"{MAP_DIR}/BP_VIVID2Map_{BASE}", "new_path": MARKER})
        m.tool(A, "save_assets", {"asset_paths": [MARKER]})
    made = not m.tool(A, "exists", {"path": LEVEL})
    if made:
        m.tool(A, "duplicate", {"path": f"{MAP_DIR}/{BASE}", "new_path": LEVEL})
        m.tool(A, "save_assets", {"asset_paths": [LEVEL]})
    _open(m, LEVEL)
    for a in _actors(m, f"BP_VIVID2Map_{BASE}"):
        if a["refPath"].rsplit(".", 1)[-1].startswith(f"BP_VIVID2Map_{BASE}_C"):
            m.tool(SCENE, "remove_from_scene", {"actor": a})
    if not _actors(m, f"BP_VIVID2Map_{NAME}"):
        m.tool(SCENE, "add_to_scene_from_asset", {"asset_path": MARKER, "name": f"BP_VIVID2Map_{NAME}",
                                                  "xform": {"location": {"x": 0, "y": 0, "z": 0}}})
    _save_settled(m, LEVEL)
    print(f"{LEVEL}: {'created from ' + BASE if made else 'exists'}; marker BP_VIVID2Map_{NAME}")


# -- masks ---------------------------------------------------------------------------------------------

def trail_distance(lay: dict) -> np.ndarray:
    """The distance (m, at most TRAIL_REACH_M) from each mask pixel's centre to the trail's centre line
    ([row = east, col = north]). Exact, not rasterised: the painted edge is finer than the mask's 0.5 m pixels."""
    size, extent = int(lay["mask"]["size_px"]), float(lay["mask"]["extent_m"])
    px_m = extent / size
    c = (np.arange(size) + 0.5) * px_m - extent / 2.0
    d = np.full((size, size), TRAIL_REACH_M, np.float64)
    for line in lay["trail"]["polylines_ne"]:
        pts = np.asarray(line, float)
        for a, b in zip(pts[:-1], pts[1:]):
            lo = np.minimum(a, b) - TRAIL_REACH_M - px_m
            hi = np.maximum(a, b) + TRAIL_REACH_M + px_m
            j0, j1 = np.searchsorted(c, [lo[0], hi[0]])  # cols: north
            i0, i1 = np.searchsorted(c, [lo[1], hi[1]])  # rows: east
            if j0 == j1 or i0 == i1:
                continue
            E, N = np.meshgrid(c[i0:i1], c[j0:j1], indexing="ij")
            ab = b - a
            u = np.clip(((N - a[0]) * ab[0] + (E - a[1]) * ab[1]) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
            dist = np.hypot(N - (a[0] + u * ab[0]), E - (a[1] + u * ab[1]))
            d[i0:i1, j0:j1] = np.minimum(d[i0:i1, j0:j1], dist)
    return d


def mask_at(distance_m: float) -> float:
    """The mask texture's value (0..1) at this distance from the trail."""
    return (128.0 + 127.0 * (1.0 - distance_m / TRAIL_REACH_M)) / 255.0


def step_masks(m: Mcp) -> None:
    import cv2
    from vivid2.damage import regions as rg

    lay = layout()
    d = trail_distance(lay)
    cv2.imwrite(str(TRAIL_PNG), rg.to_png(1.0 - d / TRAIL_REACH_M))
    import_texture(m, TRAIL_TEX, TRAIL_PNG, SRGB=False, CompressionSettings="TC_Grayscale",
                   MipGenSettings="TMGS_NoMipmaps", NeverStream=True, AddressX="TA_Clamp", AddressY="TA_Clamp")
    length = sum(float(np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1).sum())
                 for p in lay["trail"]["polylines_ne"])
    print(f"{NAME}: {length:.0f} m of trail, {TRAIL_PNG.name} -> {TRAIL_TEX}")


# -- forest --------------------------------------------------------------------------------------------

def step_forest(m: Mcp) -> None:
    half_cm = float(layout()["mask"]["extent_m"]) * 50.0
    fresh(m, GRAPH)  # rebuilt, never patched: PCG reuses cached node results
    m.tool(A, "duplicate", {"path": FOREST_SRC, "new_path": GRAPH})
    g, gname = obj(GRAPH), GRAPH.rsplit("/", 1)[-1]

    def node(n):
        return {"refPath": f"{GRAPH}.{gname}:{n}"}

    def info(n):
        r = m.tool(PCG, "GetNodeInfo", {"node": node(n)})
        return json.loads(r) if isinstance(r, str) else r

    def add(kind, n, params, title, x, y):
        m.tool(PCG, "AddNode", {"graph": g, "nativeNodeType": kind, "nodeName": n, "jsonParams": json.dumps(params),
                                "nodeTitle": title, "nodeComment": "", "xPositionIdx": x, "yPositionIdx": y})

    def connect(a, ap, b, bp):
        m.tool(PCG, "ConnectNodePins", {"fromNode": node(a), "fromPinLabel": ap, "toNode": node(b), "toPinLabel": bp})

    def selector(n):
        return info(n)["paramOverrides"]["meshSelectorParameters"]

    def entries(n):
        return mesh_entries(m, GRAPH, n)

    def collides(e):
        return e["descriptor"]["bodyInstance"]["collisionProfileName"] == "BlockAll"

    def still(e):
        """The entry with the pack's materials replaced by their wind-free instances (the looks step)."""
        over = []
        for ref in slot_materials(m, e["descriptor"]["staticMesh"]):
            path = still_path(ref.rsplit(".", 1)[-1]) if ref and ref.startswith(PACK_MI) else None
            swap = path is not None and m.tool(A, "exists", {"path": path})
            over.append(obj(path) if swap else ({"refPath": ref} if ref else "None"))
        e["descriptor"]["overrideMaterials"] = over
        return e

    def plant(mix, old):
        """Mesh entries for ``mix``. Each copies an entry of ForestSAR's layer, so it keeps that layer's
        collision, shadows and cull distances: solid meshes copy a solid one, bamboo one without collision."""
        out = []
        for name, weight in mix.items():
            if name.startswith("pack:"):
                e = still(copy.deepcopy(next(
                    e for e in old if e["descriptor"]["staticMesh"]["refPath"].endswith("." + name[5:]))))
            else:
                solid = MESHES[name] != "DwarfBamboo"
                e = copy.deepcopy(next(e for e in old if collides(e) == solid))
                e["descriptor"]["staticMesh"] = obj(mesh_path(name))
                e["descriptor"]["overrideMaterials"] = []
                e["descriptor"]["hash"] = 0
            e["weight"] = weight
            out.append(e)
        return out

    def set_entries(n, new):
        setp(m, selector(n), MeshEntries=[])  # a list can't change its length and its elements at once
        setp(m, selector(n), MeshEntries=new)

        def key(e):
            d = e["descriptor"]
            return d["staticMesh"]["refPath"], e["weight"], collides(e), [
                o["refPath"] if isinstance(o, dict) else o for o in d["overrideMaterials"]]

        got, want = [key(e) for e in entries(n)], [key(e) for e in new]
        if got != want:
            raise RuntimeError(f"{n}: the meshes were not set ({got})")

    trees, under = entries("TreeSpawner"), entries("UnderSpawner")  # under: ferns without, young birches with collision
    for spawner, mix, old in (("TreeSpawner", TREES, trees), ("UnderSpawner", UNDERSTORY, under)):
        set_entries(spawner, plant(mix, old))
    for spawner in ("GrassSpawner", "ClutterSpawner"):
        set_entries(spawner, [still(e) for e in entries(spawner)])
    for pose, top in SCALE_MAX.items():
        m.tool(PCG, "UpdateNode", {"node": node(pose), "jsonParams": json.dumps({"scaleMax": {"x": top, "y": top, "z": top}}),
                                   "nodeTitle": info(pose)["title"]})
        got = info(pose)["paramOverrides"].get("scaleMax", {"x": 1.0})  # only non-default values are listed
        if abs(got["x"] - top) > 1e-6:
            raise RuntimeError(f"{pose}: scaleMax was not set")

    add("Get Texture Data", "TrailMask", {
        "texture": obj(TRAIL_TEX), "bUseAbsoluteTransform": True, "colorChannel": "Red", "filter": "Bilinear",
        "transform": {"location": {"x": 0, "y": 0, "z": 0}, "rotation": {"pitch": 0, "yaw": 0, "roll": 0},
                      "scale": {"x": half_cm, "y": half_cm, "z": 1}}},
        f"Trail Mask (SourceData/{NAME}/trail_mask.png)", 6, -2)
    for key, pose, spawner, row in FOREST_LAYERS:
        m.tool(PCG, "DisconnectNodePins", {"fromNode": node(pose), "fromPinLabel": "Out", "toNode": node(spawner),
                                           "toPinLabel": "In"})
        add("Attribute Maths Op", f"{key}DensityOne", {"operation": "Ceil", "inputSource1": "$Density",
                                                       "outputTarget": "$Density"},
            "Density = 1 (the mask sample multiplies it)", 6, row)
        add("Sample Texture", f"{key}TrailSample", {"densityMergeFunction": "Set"},
            f"Sample Trail Mask (1 on the trail .. 0.5 from {TRAIL_REACH_M:.0f} m)", 7, row)
        add("Density Filter", f"{key}Kept", {"lowerBound": 0.0, "upperBound": mask_at(CLEAR_M[key])},
            f"Off the trail ({CLEAR_M[key]} m)", 8, row)
        connect(pose, "Out", f"{key}DensityOne", "In")
        connect(f"{key}DensityOne", "Out", f"{key}TrailSample", "Point")
        connect("TrailMask", "Out", f"{key}TrailSample", "BaseTexture")
        connect(f"{key}TrailSample", "Out", f"{key}Kept", "In")
        connect(f"{key}Kept", "Out", spawner, "In")

    # the tall trees: a share of the tree points, at their own size (Random Choice keeps every point)
    lo, hi = TALL_SCALE
    m.tool(PCG, "DisconnectNodePins", {"fromNode": node("TreeKept"), "fromPinLabel": "Out", "toNode": node("TreeSpawner"),
                                       "toPinLabel": "In"})
    add("Random Choice", "TallChoice", {"bFixedMode": False, "ratio": TALL_SHARE, "bOutputDiscardedEntries": True},
        "Tall Taiwan Trees (Chosen), Birches (Discarded)", 9, 0)
    add("Transform Points", "TallPose", {"scaleMin": {"x": lo, "y": lo, "z": lo}, "scaleMax": {"x": hi, "y": hi, "z": hi},
                                         "bAbsoluteScale": True, "bUniformScale": True},
        "Own size (taller than every birch)", 10, 0)
    add("Static Mesh Spawner", "TallSpawner", {}, "Red Pines and Hemlocks", 11, 0)
    connect("TreeKept", "Out", "TallChoice", "In")
    connect("TallChoice", "Discarded", "TreeSpawner", "In")
    connect("TallChoice", "Chosen", "TallPose", "In")
    connect("TallPose", "Out", "TallSpawner", "In")
    set_entries("TallSpawner", plant(TALL, trees))

    # bamboo thickets under the trees: the understory's chain again, from a sampler of their own
    def like(src, n, title, x, **params):
        """A node of the same kind and settings as ``src``, with ``params`` changed."""
        i = info(src)
        add(i["nodeType"], n, {**i["paramOverrides"], **params}, title, x, 9)

    ps = THICKETS["patch_scale"]
    like("UnderSampler", "ThicketSampler", "Thicket Candidates", 1, pointsPerSquaredMeter=THICKETS["per_m2"])
    like("UnderClear", "ThicketClear", "Minus Launch Clearing", 2)
    like("ToPoint_1", "ThicketPoints", "To Point", 3)
    like("TreeNoise", "ThicketCanopy", "Canopy Noise (Same As Trees)", 4)
    like("TreeClearings", "ThicketForest", "Drop Clearings", 5)
    add("Spatial Noise", "ThicketNoise", {"transform": {
        "location": {"x": 57, "y": 23, "z": 0}, "rotation": {"pitch": 0, "yaw": 0, "roll": 0},
        "scale": {"x": ps, "y": ps, "z": 1}}}, "Thicket Noise", 6, 9)
    add("Density Filter", "ThicketPatches", {"lowerBound": THICKETS["patch_from"], "upperBound": 1.0},
        "Thickets", 7, 9)
    like("UnderSpacing", "ThicketSpacing", "Self Pruning", 8)
    like("UnderPose", "ThicketPose", "Transform Points", 9)
    like("UnderDensityOne", "ThicketDensityOne", "Density = 1 (the mask sample multiplies it)", 10)
    like("UnderTrailSample", "ThicketTrailSample", "Sample Trail Mask", 11)
    add("Density Filter", "ThicketKept", {"lowerBound": 0.0, "upperBound": mask_at(BAMBOO_CLEAR_M)},
        f"Off the trail ({BAMBOO_CLEAR_M} m)", 12, 9)
    add("Static Mesh Spawner", "ThicketSpawner", {}, "Dwarf Bamboo under the Trees", 13, 9)
    connect("Landscape", "Out", "ThicketSampler", "Surface")
    connect("ThicketSampler", "Out", "ThicketClear", "Source")
    connect("LaunchClearing", "Out", "ThicketClear", "Differences")
    connect("P_ClearingFraction", "Out", "ThicketForest", "LowerBound")
    connect("TrailMask", "Out", "ThicketTrailSample", "BaseTexture")
    chain = ("ThicketClear", "ThicketPoints", "ThicketCanopy", "ThicketForest", "ThicketNoise", "ThicketPatches",
             "ThicketSpacing", "ThicketPose", "ThicketDensityOne", "ThicketTrailSample", "ThicketKept", "ThicketSpawner")
    for a, b in zip(chain[:-1], chain[1:]):
        connect(a, "Out", b, "Point" if b == "ThicketTrailSample" else "In")
    set_entries("ThicketSpawner", plant(THICKETS["mix"], under))

    # dwarf bamboo in the clearings: some of the grass points, in patches, at its own size
    lo, hi = BAMBOO["scale"]
    add("Density Filter", "BambooOffTrail", {"lowerBound": 0.0, "upperBound": mask_at(BAMBOO_CLEAR_M)},
        f"Off the trail ({BAMBOO_CLEAR_M} m)", 8, 5)
    add("Spatial Noise", "BambooNoise", {"transform": {
        "location": {"x": 91, "y": 17, "z": 0}, "rotation": {"pitch": 0, "yaw": 0, "roll": 0},
        "scale": {"x": BAMBOO["patch_scale"], "y": BAMBOO["patch_scale"], "z": 1}}}, "Bamboo Noise", 9, 5)
    add("Density Filter", "BambooPatches", {"lowerBound": BAMBOO["patch_from"], "upperBound": 1.0}, "Bamboo Patches", 10, 5)
    add("Select Points", "BambooShare", {"ratio": BAMBOO["ratio"]}, "Share of Points", 11, 5)
    add("Transform Points", "BambooPose", {"scaleMin": {"x": lo, "y": lo, "z": lo}, "scaleMax": {"x": hi, "y": hi, "z": hi},
                                           "bAbsoluteScale": True, "bUniformScale": True},
        "Own size (the grass is scaled 1.5-2.5)", 12, 5)
    add("Static Mesh Spawner", "BambooSpawner", {}, "Dwarf Bamboo in Clearings", 13, 5)
    chain = ("GrassTrailSample", "BambooOffTrail", "BambooNoise", "BambooPatches", "BambooShare", "BambooPose",
             "BambooSpawner")
    for a, b in zip(chain[:-1], chain[1:]):
        connect(a, "Out", b, "In")
    set_entries("BambooSpawner", plant(BAMBOO["mix"], under))
    m.tool(A, "save_assets", {"asset_paths": [GRAPH]})

    _open(m, LEVEL)
    vols = m.tool(PCG, "ListGraphInstances", {})
    if len(vols) != 1:
        raise RuntimeError(f"expected one PCG volume in {LEVEL}, found {len(vols)}")
    vol = vols[0]["actor"]
    setp(m, {"refPath": vol["refPath"] + ".PCG Component.PCGGraphInstance"}, Graph=obj(GRAPH)["refPath"])
    for _ in range(12):  # the first call can collide with the refresh the graph change starts
        try:
            msgs = m.tool(PCG, "ExecuteGraphInstance", {"pCGVolume": vol})
            break
        except RuntimeError:
            time.sleep(5)
    else:
        raise RuntimeError("the forest did not regenerate")
    time.sleep(15)
    _save_settled(m, LEVEL)
    print(f"{LEVEL}: forest {gname} regenerated ({msgs or 'no messages'}), saved")


# -- ground --------------------------------------------------------------------------------------------

def step_ground(m: Mcp) -> None:
    lay = layout()
    half_cm = float(lay["mask"]["extent_m"]) * 50.0
    half_w, soft = float(lay["trail"]["width_m"]) / 2.0, float(lay["trail"]["soft_m"])
    fresh(m, GROUND)
    m.tool(A, "duplicate", {"path": GROUND_SRC, "new_path": GROUND})
    g = _Mat(m, GROUND)
    params = {}
    for e in m.tool(MT, "get_expressions", {"material_or_function": g.mat}):
        if "Parameter" in e["refPath"].rsplit(":", 1)[-1]:
            p = json.loads(m.tool(OBJ, "get_properties", {"instance": e, "properties": ["ParameterName"]}))
            params[p["ParameterName"]] = e
    r, gr, b = GROUND_TINT
    setp(m, params["GroundTint"], DefaultValue={"R": r, "G": gr, "B": b, "A": 1.0})
    setp(m, params["GreenPatchAmount"], DefaultValue=GREEN_AMOUNT)

    base = m.tool(MT, "get_property_input", {"material": g.mat, "material_property": "MP_BaseColor"})
    nrm = m.tool(MT, "get_property_input", {"material": g.mat, "material_property": "MP_Normal"})
    xy = g.add("MaterialExpressionComponentMask", R=True, G=True, B=False, A=False)
    g.link(g.add("MaterialExpressionWorldPosition"), "XYZ", xy, "")

    def uv(tile_cm):
        d = g.add("MaterialExpressionDivide", ConstB=tile_cm)
        g.link(xy, "", d, "A")
        return d

    plus = g.add("MaterialExpressionAdd", ConstB=half_cm)
    g.link(xy, "", plus, "A")
    muv = g.add("MaterialExpressionDivide", ConstB=2 * half_cm)
    g.link(plus, "", muv, "A")
    mask = g.add("MaterialExpressionTextureSample", Texture=obj(TRAIL_TEX)["refPath"],
                 SamplerType="SAMPLERTYPE_LinearGrayscale", SamplerSource="SSM_Clamp_WorldGroupSettings")
    g.link(muv, "", mask, "UVs")
    # the mask back to metres (see mask_at), its edge roughened by a few decimetres, then the painted width
    dist = g.op("MaterialExpressionMultiply", g.op("MaterialExpressionSubtract", g.const(1.0), mask, "", "R"),
                g.const(TRAIL_REACH_M * 255.0 / 127.0))
    dirt = f"{PACK_TEX}/Ground/T_Ground_Dirt_02"
    rough_edge = g.op("MaterialExpressionMultiply",
                      g.op("MaterialExpressionSubtract", g.tex(dirt + "_D", uv(310.0)), g.const(0.3), "R"), g.const(0.5))
    dist = g.op("MaterialExpressionAdd", dist, rough_edge)
    alpha = g.add("MaterialExpressionSaturate")
    g.link(g.op("MaterialExpressionDivide", g.op("MaterialExpressionSubtract", g.const(half_w + soft / 2.0), dist),
                g.const(soft)), "", alpha, "")
    u_dirt = uv(260.0)
    trail = g.op("MaterialExpressionMultiply", g.tex(dirt + "_D", u_dirt), g.const3(*TRAIL_TINT), "RGB")
    m.tool(MT, "connect_to_output", {"expression": g.lerp(base["expression"], trail, alpha, base["output_name"]),
                                     "output_name": "", "material_property": "MP_BaseColor"})
    n = g.lerp(nrm["expression"], g.tex(dirt + "_N", u_dirt, normal=True), alpha, nrm["output_name"], "RGB")
    m.tool(MT, "connect_to_output", {"expression": n, "output_name": "", "material_property": "MP_Normal"})
    m.tool(MT, "layout_expressions", {"material_or_function": g.mat})
    m.tool(MT, "recompile", {"material_or_function": g.mat})
    m.tool(A, "save_assets", {"asset_paths": [GROUND]})

    _open(m, LEVEL)
    land = [a for a in _actors(m, "Landscape") if a["refPath"].rsplit(".", 1)[-1].startswith("Landscape_")]
    if not land:
        raise RuntimeError(f"no landscape in {LEVEL}")
    for a in land:
        setp(m, a, LandscapeMaterial=obj(GROUND)["refPath"])
    _save_settled(m, LEVEL)
    print(f"{LEVEL}: ground {GROUND.rsplit('/', 1)[-1]} set on {len(land)} landscape actor(s), saved")


STEPS = {"meshes": step_meshes, "looks": step_looks, "level": step_level, "masks": step_masks,
         "forest": step_forest, "ground": step_ground}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma-separated, from {','.join(STEPS)}")
    args = ap.parse_args(argv)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        ap.error(f"unknown steps {unknown}")
    try:
        m = Mcp()
    except OSError as e:
        print(f"cannot reach the editor's MCP server at {URL} ({e}); start it with ModelContextProtocol.StartServer",
              file=sys.stderr)
        return 1
    if m.tool("EditorToolset.EditorAppToolset", "IsPIERunning", {}):
        print("stop Play-In-Editor first: assets can't be edited while it runs", file=sys.stderr)
        return 1
    for s in STEPS:  # always in this order
        if s in steps:
            STEPS[s](m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
