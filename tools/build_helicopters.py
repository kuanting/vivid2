"""Build VIVID 2's helicopter blueprints in the open editor, through its MCP server (UE 5.8).

Scenarios spawn a helicopter by blueprint name (``aircraft`` in a scenario; src/vivid2/hazards/aircraft.py):
it hovers where it is put, its rotors turning, and a drone that touches it crashes. This tool (re)creates

  /Game/VIVID2/Aircraft/VIVID2_Helicopter_<01|02><a|b>

from the two helicopters of the "Airport" pack (Content/Airport: meshes, material instances, textures, the
master material; the pack must be installed, it is not part of the repository) in its two paint schemes (a, b).
Each blueprint holds

  * Body, Rotor, TailRotor: the pack's meshes, turned so the nose points along +X (north at yaw 0: a scenario's
    ``yaw_deg`` is the nose's heading); no collision;
  * RotorSpin, TailSpin: rotating movements, pointed at the rotors at BeginPlay (main rotor 6 turns a second,
    tail rotor 30);
  * Hull (the pack's collision mesh) and RotorDisk (a flat cylinder the size of the rotor at the hub): not
    drawn, blocking every channel, so a drone that flies into the fuselage or the rotor disk collides (a crash).

The actor's origin is the bottom of the skids. Sizes (each blueprint's keep-out cylinder) are in
``vivid2.hazards.aircraft.HELICOPTERS``.

The pack's material draws the whole helicopter as matte paint (roughness about 0.55, no metal on the paint) and
its windows as dark grey patches of the same paint. The parts use our own instead,
/Game/VIVID2/Aircraft/M_VIVID2_HelicopterPaint, with the pack's textures (MI_VIVID2_Helicopter_<01|02><a|b>):

  * paint: the clear-coat shading model (a glossy lacquer over the pack's colours, as on aircraft and car
    paint), a little metal and a smoother base, so the sun leaves glints on the fuselage;
  * metal parts (the pack's metallic map): kept, smoother;
  * glass: the windows are the dark texels whose metallic value sits in one narrow band (GlassMetal* below);
    they become dark, not metallic and nearly mirror-smooth, so they reflect the sky.

Every number is a parameter of the instances (PAINT), to tune without rebuilding the graph.

    1. open unreal/VIVID2Env in UE 5.8 with the MCP server on (ModelContextProtocol.StartServer)
    2. stop Play-In-Editor, then: python tools/build_helicopters.py [--only 01a] [--paint-only] [--rebuild]
       (--paint-only: the paint material and its instances, not the blueprints; an existing blueprint is
       repainted in place unless --rebuild)

Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

from _mcp import URL, Mcp

OUT = "/Game/VIVID2/Aircraft"
PACK = "/Game/Airport"
ASSETS = "editor_toolset.toolsets.asset.AssetTools"
OBJ = "editor_toolset.toolsets.object.ObjectTools"
ACTOR = "editor_toolset.toolsets.actor.ActorTools"
BPT = "editor_toolset.toolsets.blueprint.BlueprintTools"
SMC = "/Script/Engine.StaticMeshComponent"
CYLINDER = "/Engine/BasicShapes/Cylinder.Cylinder"  # 1 m across and 1 m tall, pivot at its centre

# The pack's layout (BP_helicopter_0x_a, read 2026-12-09), in the pack's frame (nose along +Y), cm and degrees.
LAYOUT: Dict[str, Dict[str, Any]] = {
    "01": dict(rotor_z=322.86, tail=(14.95, -726.57, 232.98), tail_roll=-30.0, rotor_r=685.0),
    "02": dict(rotor_z=295.36, tail=(20.56, -556.37, 253.65), tail_roll=-40.0, rotor_r=461.0),
}
ROTOR_DEG_S, TAIL_DEG_S = 6 * 360.0, 30 * 360.0
BLOCK_ALL = {"collisionEnabled": "QueryAndPhysics", "collisionProfileName": "BlockAll"}
NO_COLLISION = {"collisionEnabled": "NoCollision", "collisionProfileName": "NoCollision"}
MAT = "editor_toolset.toolsets.material.MaterialTools"
MIT = "editor_toolset.toolsets.material_instance.MaterialInstanceTools"
PAINT_MAT = f"{OUT}/M_VIVID2_HelicopterPaint"
# The paint material's parameters (scalars; GlassColor is linear RGB). The glass band: the pack's windows have one
# metallic value in its ORM map (blue channel), the rest of its dark parts are spread over many.
PAINT: Dict[str, Any] = {
    "PaintMetallic": 0.35,        # the least metal anywhere but the glass (the pack's paint has none)
    "RoughnessScale": 0.55,       # times the pack's roughness (about 0.55 -> 0.3)
    "ClearCoat": 1.0,             # the lacquer layer's strength
    "ClearCoatRoughness": 0.08,
    # the windows' band in the ORM map's metallic channel (linear; about 0.38 on both helicopters, found by
    # painting the mask magenta: the editor's thumbnails show these linear maps gamma-encoded, near 0.65)
    "GlassMetalLo": 0.32, "GlassMetalHi": 0.44,
    "GlassLumMax": 0.15,          # ... among texels no brighter than this (albedo luminance, linear)
    "GlassSharpness": 40.0,       # how fast the mask goes from paint to glass at the band's edges
    "GlassRoughness": 0.03,
    "GlassColor": (0.015, 0.018, 0.022),
}


def ref(path: str) -> Dict[str, str]:
    """An object reference; a package path /Game/X/Name becomes /Game/X/Name.Name."""
    name = path.rsplit("/", 1)[-1]
    return {"refPath": path if "." in name else f"{path}.{name}"}


def _set(mcp: Mcp, obj: Dict[str, str], values: Dict[str, Any]) -> None:
    for k, v in values.items():  # one at a time, so a failure names its property
        if not mcp.tool(OBJ, "set_properties", {"instance": obj, "values": json.dumps({k: v})}):
            raise RuntimeError(f"could not set {k} on {obj['refPath']}")


def _collision(mcp: Mcp, comp: Dict[str, str], how: Dict[str, str]) -> None:
    body = mcp.tool(OBJ, "get_properties", {"instance": comp, "properties": ["BodyInstance"]})
    body = (json.loads(body) if isinstance(body, str) else body)["BodyInstance"]
    body.update(how)
    _set(mcp, comp, {"BodyInstance": body})


def _turn(x: float, y: float, z: float):
    """The pack's frame (nose +Y) to ours (nose +X): a -90 degree yaw."""
    return {"X": y, "Y": -x, "Z": z}


# ------------------------------------------------------------------------------------------- paint material
def _expr(mcp: Mcp, mat: Dict[str, str], cls: str, x: int, y: int, **props) -> Dict[str, str]:
    e = mcp.tool(MAT, "add_expression", {"material_or_function": mat,
                                         "expression_class": {"refPath": f"/Script/Engine.MaterialExpression{cls}"},
                                         "x": x, "y": y})
    if props:
        _set(mcp, e, props)
    return e


def _wire(mcp: Mcp, a: Dict[str, str], a_out: str, b: Dict[str, str], b_in: str) -> None:
    mcp.tool(MAT, "connect_expressions", {"from_expression": a, "from_output_name": a_out,
                                          "to_expression": b, "to_input_name": b_in})


def _out(mcp: Mcp, e: Dict[str, str], name: str, prop: str) -> None:
    mcp.tool(MAT, "connect_to_output", {"expression": e, "output_name": name, "material_property": prop})


def build_paint_material(mcp: Mcp) -> str:
    """M_VIVID2_HelicopterPaint (clear coat): the pack's textures, glossier paint and metal, and glass windows.

    glass = band(ORM.b, GlassMetalLo, GlassMetalHi) x (albedo luminance < GlassLumMax), each edge a clamped ramp
    of slope GlassSharpness; then
      base colour = lerp(albedo, GlassColor, glass)
      metallic    = lerp(max(ORM.b, PaintMetallic), 0, glass)
      roughness   = lerp(ORM.g x RoughnessScale, GlassRoughness, glass)
      clear coat  = ClearCoat, its roughness lerp(ClearCoatRoughness, GlassRoughness, glass)
      AO = ORM.r; normal = the pack's.
    Rebuilt inside the same asset when it exists (deleting it would clear the instances' parent).
    """
    mat = ref(PAINT_MAT)
    if mcp.tool(ASSETS, "exists", {"path": PAINT_MAT}):
        for e in mcp.tool(MAT, "get_expressions", {"material_or_function": mat}) or []:
            mcp.tool(MAT, "delete_expression", {"material_or_function": mat, "expression": e})
    else:
        mcp.tool(MAT, "create_material", {"folder_path": OUT, "asset_name": PAINT_MAT.rsplit("/", 1)[1]})
    tex01 = f"{PACK}/Textures/Airplanes/helicopter_01/T_helicopter_01"
    albedo = _expr(mcp, mat, "TextureSampleParameter2D", -1600, -400, ParameterName="Albedo",
                   SamplerType="SAMPLERTYPE_Color", Texture=ref(f"{tex01}_d_a")["refPath"])
    orm = _expr(mcp, mat, "TextureSampleParameter2D", -1600, 100, ParameterName="ORM",
                SamplerType="SAMPLERTYPE_LinearColor", Texture=ref(f"{tex01}_orm")["refPath"])
    normal = _expr(mcp, mat, "TextureSampleParameter2D", -1600, 600, ParameterName="Normal",
                   SamplerType="SAMPLERTYPE_Normal", Texture=ref(f"{tex01}_n")["refPath"])

    y = [-900]

    def scalar(name: str) -> Dict[str, str]:
        y[0] += 110
        return _expr(mcp, mat, "ScalarParameter", -1300, y[0], ParameterName=name, DefaultValue=float(PAINT[name]))

    def op(cls: str, a, b, x: int, yy: int, a_out: str = "", b_out: str = "", a_in: str = "A", b_in: str = "B"):
        e = _expr(mcp, mat, cls, x, yy)
        _wire(mcp, a, a_out, e, a_in)
        if b is not None:
            _wire(mcp, b, b_out, e, b_in)
        return e

    def ramp(a, b, sharp, x: int, yy: int, a_out: str = "", b_out: str = ""):
        """saturate((a - b) x sharp): 0 below b, 1 a little above it."""
        sat = _expr(mcp, mat, "Saturate", x + 400, yy)
        _wire(mcp, op("Multiply", op("Subtract", a, b, x, yy, a_out, b_out), sharp, x + 200, yy), "", sat, "None")
        return sat

    lo, hi, lum_max, sharp = scalar("GlassMetalLo"), scalar("GlassMetalHi"), scalar("GlassLumMax"), scalar("GlassSharpness")
    weights = _expr(mcp, mat, "Constant3Vector", -1300, -500, Constant={"R": 0.2126, "G": 0.7152, "B": 0.0722, "A": 0})
    lum = op("DotProduct", albedo, weights, -1100, -500, a_out="RGB")
    above_lo = ramp(orm, lo, sharp, -1000, -200, a_out="B")
    below_hi = ramp(hi, orm, sharp, -1000, -50, b_out="B")
    dark = ramp(lum_max, lum, sharp, -1000, 100)
    glass = op("Multiply", op("Multiply", above_lo, below_hi, -300, -120), dark, -150, -50)

    glass_color = _expr(mcp, mat, "VectorParameter", -300, -600, ParameterName="GlassColor",
                        DefaultValue={"R": PAINT["GlassColor"][0], "G": PAINT["GlassColor"][1],
                                      "B": PAINT["GlassColor"][2], "A": 1.0})
    base = _expr(mcp, mat, "LinearInterpolate", 100, -500)
    _wire(mcp, albedo, "RGB", base, "A")
    _wire(mcp, glass_color, "RGB", base, "B")
    _wire(mcp, glass, "", base, "Alpha")

    paint_metal = op("Max", orm, scalar("PaintMetallic"), -300, 150, a_out="B")
    zero = _expr(mcp, mat, "Constant", -100, 250, R=0.0)
    metallic = _expr(mcp, mat, "LinearInterpolate", 100, 150)
    _wire(mcp, paint_metal, "", metallic, "A")
    _wire(mcp, zero, "", metallic, "B")
    _wire(mcp, glass, "", metallic, "Alpha")

    glass_rough = scalar("GlassRoughness")
    base_rough = op("Multiply", orm, scalar("RoughnessScale"), -300, 350, a_out="G")
    roughness = _expr(mcp, mat, "LinearInterpolate", 100, 350)
    _wire(mcp, base_rough, "", roughness, "A")
    _wire(mcp, glass_rough, "", roughness, "B")
    _wire(mcp, glass, "", roughness, "Alpha")

    coat_rough = _expr(mcp, mat, "LinearInterpolate", 100, 550)
    _wire(mcp, scalar("ClearCoatRoughness"), "", coat_rough, "A")
    _wire(mcp, glass_rough, "", coat_rough, "B")
    _wire(mcp, glass, "", coat_rough, "Alpha")

    _out(mcp, base, "", "MP_BaseColor")
    _out(mcp, metallic, "", "MP_Metallic")
    _out(mcp, roughness, "", "MP_Roughness")
    _out(mcp, scalar("ClearCoat"), "", "MP_CustomData0")
    _out(mcp, coat_rough, "", "MP_CustomData1")
    _out(mcp, orm, "R", "MP_AmbientOcclusion")
    _out(mcp, normal, "RGB", "MP_Normal")
    _set(mcp, mat, {"ShadingModel": "MSM_ClearCoat"})
    mcp.tool(MAT, "recompile", {"material_or_function": mat})
    mcp.tool(ASSETS, "save_assets", {"asset_paths": [PAINT_MAT]})
    print(f"{PAINT_MAT}: built")
    return PAINT_MAT


def build_paint_instance(mcp: Mcp, heli: str, paint: str) -> str:
    """MI_VIVID2_Helicopter_<heli><paint>: the paint material with this helicopter's textures and PAINT."""
    name = f"MI_VIVID2_Helicopter_{heli}{paint}"
    path = f"{OUT}/{name}"
    inst = ref(path)
    if mcp.tool(ASSETS, "exists", {"path": path}):
        mcp.tool(MIT, "set_parent", {"instance": inst, "parent": ref(PAINT_MAT)})
    else:
        mcp.tool(MIT, "create", {"folder_path": OUT, "asset_name": name, "parent": ref(PAINT_MAT)})
    tex = f"{PACK}/Textures/Airplanes/helicopter_{heli}/T_helicopter_{heli}"
    for param, suffix in (("Albedo", f"_d_{paint}"), ("ORM", "_orm"), ("Normal", "_n")):
        mcp.tool(MIT, "set_texture_parameter", {"instance": inst, "name": param, "value": ref(f"{tex}{suffix}")})
    for k, v in PAINT.items():
        if k == "GlassColor":
            mcp.tool(MIT, "set_vector_parameter", {"instance": inst, "name": k,
                                                   "value": {"r": v[0], "g": v[1], "b": v[2], "a": 1.0}})
        else:
            mcp.tool(MIT, "set_scalar_parameter", {"instance": inst, "name": k, "value": float(v)})
    mcp.tool(ASSETS, "save_assets", {"asset_paths": [path]})
    return path


def repaint(mcp: Mcp, heli: str, paint: str) -> str:
    """Point an existing blueprint's visible parts at its paint instance (MI_VIVID2_Helicopter_<heli><paint>)."""
    name = f"VIVID2_Helicopter_{heli}{paint}"
    path = f"{OUT}/{name}"
    cdo = {"refPath": f"{path}.Default__{name}_C"}
    mi = ref(f"{OUT}/MI_VIVID2_Helicopter_{heli}{paint}")["refPath"]
    comps = {c["refPath"].rsplit(":", 1)[-1]: c for c in mcp.tool(ACTOR, "get_components", {"actor": cdo}) or []}
    for cname in ("Body", "Rotor", "TailRotor"):
        _set(mcp, comps[f"{cname}_GEN_VARIABLE"], {"OverrideMaterials": [mi]})
    mcp.tool(BPT, "compile_blueprint", {"blueprint": ref(path)})
    mcp.tool(ASSETS, "save_assets", {"asset_paths": [path]})
    print(f"{path}: repainted")
    return path


def build(mcp: Mcp, heli: str, paint: str) -> str:
    lay = LAYOUT[heli]
    name = f"VIVID2_Helicopter_{heli}{paint}"
    path = f"{OUT}/{name}"
    if mcp.tool(ASSETS, "exists", {"path": path}):
        mcp.tool(ASSETS, "delete", {"path": path})
        if mcp.tool(ASSETS, "exists", {"path": path}):  # the editor keeps an asset it has loaded
            raise RuntimeError(f"{path} could not be deleted: restart the editor and build it first")
    mcp.tool(BPT, "create", {"folder_path": OUT, "asset_name": name, "asset_type": {"refPath": "/Script/Engine.Actor"}})
    bp = ref(path)
    mi = f"{OUT}/MI_VIVID2_Helicopter_{heli}{paint}"  # build_paint_instance
    mesh = lambda part: f"{PACK}/Meshes/Airplanes/helicopter_{heli}/SM_helicopter_{heli}_{part}"  # noqa: E731

    def part(cname: str, sm: str, loc, rot, visible: bool = True, collide: bool = False, scale=None):
        c = mcp.tool(ACTOR, "add_component", {"owner": bp, "component_type": {"refPath": SMC}, "name": cname})
        vals = {"StaticMesh": ref(sm)["refPath"], "RelativeLocation": loc, "RelativeRotation": rot,
                "Mobility": "Movable"}
        if scale:
            vals["RelativeScale3D"] = scale
        if visible:
            vals["OverrideMaterials"] = [ref(mi)["refPath"]]
        else:  # not drawn, no shadow: only its collision counts
            vals.update({"bVisible": False, "bHiddenInGame": True, "CastShadow": False, "bVisibleInRayTracing": False,
                         "bVisibleInReflectionCaptures": False, "bVisibleInRealTimeSkyCaptures": False})
        _set(mcp, c, vals)
        _collision(mcp, c, BLOCK_ALL if collide else NO_COLLISION)
        return c

    nose_x = {"Pitch": 0.0, "Yaw": -90.0, "Roll": 0.0}
    part("Body", mesh("main"), _turn(0, 0, 0), nose_x)
    part("Rotor", mesh("rotor"), _turn(0, 0, lay["rotor_z"]), nose_x)
    part("TailRotor", mesh("backrotor"), _turn(*lay["tail"]), {"Pitch": 0.0, "Yaw": -90.0, "Roll": lay["tail_roll"]})
    part("Hull", mesh("colmesh"), _turn(0, 0, 0), nose_x, visible=False, collide=True)
    d = 2.0 * lay["rotor_r"] / 100.0
    part("RotorDisk", CYLINDER, _turn(0, 0, lay["rotor_z"]), {"Pitch": 0.0, "Yaw": 0.0, "Roll": 0.0},
         visible=False, collide=True, scale={"X": d, "Y": d, "Z": 0.6})
    for cname, rate in (("RotorSpin", {"Pitch": 0.0, "Yaw": ROTOR_DEG_S, "Roll": 0.0}),
                        ("TailSpin", {"Pitch": 0.0, "Yaw": 0.0, "Roll": TAIL_DEG_S})):
        c = mcp.tool(ACTOR, "add_component", {"owner": bp, "name": cname, "component_type": {
            "refPath": "/Script/Engine.RotatingMovementComponent"}})
        # not the root: pointed at its rotor at BeginPlay (below), so it never turns the whole helicopter
        _set(mcp, c, {"bAutoRegisterUpdatedComponent": False, "RotationRate": rate, "bRotationInLocalSpace": True})
    mcp.tool(BPT, "compile_blueprint", {"blueprint": bp})
    graph = mcp.tool(BPT, "get_graph", {"blueprint": bp, "graph_name": "EventGraph"})
    mcp.tool(BPT, "write_graph_dsl", {"graph": graph, "code": """
(event EventBeginPlay
  (bind spin (Variables|Default|GetRotorSpin))
  (bind rotor (Variables|Default|GetRotor))
  (Components|Movement|SetUpdatedComponent :self spin :NewUpdatedComponent rotor)
  (bind tspin (Variables|Default|GetTailSpin))
  (bind tail (Variables|Default|GetTailRotor))
  (Components|Movement|SetUpdatedComponent :self tspin :NewUpdatedComponent tail))
"""})
    mcp.tool(BPT, "compile_blueprint", {"blueprint": bp})
    mcp.tool(ASSETS, "save_assets", {"asset_paths": [path]})
    print(f"{path}: built (rotor disk {d:g} m)")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", action="append", help="build only these, e.g. 01a")
    ap.add_argument("--paint-only", action="store_true", help="the paint material and its instances, not the blueprints")
    ap.add_argument("--rebuild", action="store_true",
                    help="delete and re-create existing blueprints (default: repaint them in place; the editor may "
                         "refuse to delete one it has loaded)")
    args = ap.parse_args(argv)
    try:
        mcp = Mcp()
    except OSError as e:
        print(f"cannot reach the editor's MCP server at {URL} ({e}); start it with ModelContextProtocol.StartServer",
              file=sys.stderr)
        return 1
    if mcp.tool("EditorToolset.EditorAppToolset", "IsPIERunning", {}):
        print("stop Play-In-Editor first: assets can't be edited while it runs", file=sys.stderr)
        return 1
    if not mcp.tool(ASSETS, "exists", {"path": f"{PACK}/Meshes/Airplanes/helicopter_01/SM_helicopter_01_main"}):
        print(f"the Airport pack's helicopters are not in {PACK}: install the pack first", file=sys.stderr)
        return 1
    build_paint_material(mcp)
    for heli in sorted(LAYOUT):
        for paint in "ab":
            if args.only and f"{heli}{paint}" not in args.only:
                continue
            print(f"{build_paint_instance(mcp, heli, paint)}: paint")
            if args.paint_only:
                continue
            if args.rebuild or not mcp.tool(ASSETS, "exists", {"path": f"{OUT}/VIVID2_Helicopter_{heli}{paint}"}):
                build(mcp, heli, paint)
            else:
                repaint(mcp, heli, paint)
    return 0


if __name__ == "__main__":
    sys.exit(main())
