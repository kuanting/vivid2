"""Build the ForestYard map in the open editor, through its MCP server (UE 5.8).

ForestYard is ForestSAR with its forest only round the launch clearing: every plant of the PCG forest
(trees, understory, grass and clutter) whose foot is within YARD_RADIUS_M of the map's origin (the
start) stays, and the rest of the landscape is bare forest floor. Same landscape, sun, sky, fog and
backdrop as ForestSAR. It is the student build's home map (the title screen and free flight): from the
ground and at low height it looks like the full forest, at about the frame rate of ForestSAR_Open, and
it stays above 10 fps on a weak integrated GPU where the full forest drops into slow motion.
It keeps 8,011 of ForestSAR's 163,972 forest instances (524 of 6,678 trees). Measured 2026-12-16 in the
packaged student build (-FpvPilotPerfRun, fps landed / 50 m, 1280x720): RTX 5090 Laptop 162 / 152
(ForestSAR 67 / 77), Intel integrated graphics with 4 Xe cores 12.2 / 12.3 (ForestSAR 5.6, at 0.02x real
time).

Steps (run some with --steps; each can be rerun):
    level   create /Game/VIVID2/Maps/ForestYard if missing: a copy of ForestSAR with its own marker
            (BP_VIVID2Map_ForestYard)
    mask    SourceData/ForestYard/clear_mask.png: cleared beyond YARD_RADIUS_M of the origin (0.5 forest
            .. 1 cleared, as the landslide maps' clear masks), over the whole landscape; imported as
            /Game/VIVID2/Textures/T_VIVID2_ForestYard_ClearMask
    forest  PCG_VIVID2_ForestYard: a copy of PCG_VIVID2_Forest that drops every point where the mask is
            over half (build_landslide.py's forest step); set on the map's PCG volume, the forest
            regenerated, the level saved

    1. open unreal/VIVID2Env in UE 5.8 with the MCP server on, stop Play-In-Editor
    2. python tools/build_forest_yard.py [--steps level,mask,forest]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from _mcp import URL, Mcp
from build_landslide import (A, BASE, MAP_DIR, ROOT, SCENE, _actors, _open, _save_settled, clear_tex, obj, setp,
                             step_forest)

NAME = "ForestYard"
LEVEL, MARKER = f"{MAP_DIR}/{NAME}", f"{MAP_DIR}/BP_VIVID2Map_{NAME}"
MASK_PNG = ROOT / f"unreal/VIVID2Env/SourceData/{NAME}/clear_mask.png"
YARD_RADIUS_M = 150.0   # the forest's reach from the start: a yard 300 m across
EDGE_M = 1.0            # the mask's ramp across the edge (the forest stops where it is half)
EXTENT_M = 1008.0       # the mask covers ForestSAR's whole landscape (sim_config/maps/ForestSAR/terrain.json)
MASK_PX = 2048


def yard_field(size: int = MASK_PX, extent_m: float = EXTENT_M, radius_m: float = YARD_RADIUS_M) -> np.ndarray:
    """The cleared ground in [0, 1] on the mask grid (pixel centres at (k + 0.5) extent / size - extent / 2)."""
    c = (np.arange(size) + 0.5) * extent_m / size - extent_m / 2.0
    r = np.hypot(*np.meshgrid(c, c, indexing="ij"))
    return np.clip((r - radius_m) / EDGE_M + 0.5, 0.0, 1.0).astype(np.float32)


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


def step_mask(m: Mcp) -> None:
    import cv2
    from vivid2.damage import regions as rg

    field = yard_field()
    MASK_PNG.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(MASK_PNG), rg.to_png(field))
    tex = clear_tex(NAME)
    if m.tool(A, "exists", {"path": tex}):
        m.tool(A, "delete", {"path": tex})
    folder, asset = tex.rsplit("/", 1)
    m.tool("editor_toolset.toolsets.texture.TextureTools", "import_file",
           {"folder_path": folder, "asset_name": asset, "source_file": str(MASK_PNG)})
    setp(m, obj(tex), SRGB=False, CompressionSettings="TC_Grayscale", MipGenSettings="TMGS_NoMipmaps",
         NeverStream=True, AddressX="TA_Clamp", AddressY="TA_Clamp")
    m.tool(A, "save_assets", {"asset_paths": [tex]})
    kept = (field < 0.5).sum() * (EXTENT_M / MASK_PX) ** 2 / 1e4
    print(f"{NAME}: clear mask {MASK_PNG.name} (forest on {kept:.1f} ha, within {YARD_RADIUS_M:.0f} m) -> {tex}")


def step_forest_yard(m: Mcp) -> None:
    step_forest(m, maps=(NAME,), extent_m=EXTENT_M)
    _save_settled(m, LEVEL)


STEPS = {"level": step_level, "mask": step_mask, "forest": step_forest_yard}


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
