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

The actor's origin is the bottom of the skids. Sizes (the keep-out cylinder Lite uses) are in
``vivid2.hazards.aircraft.HELICOPTERS``.

    1. open unreal/VIVID2Env in UE 5.8 with the MCP server on (ModelContextProtocol.StartServer)
    2. stop Play-In-Editor, then: python tools/build_helicopters.py [--only 01a]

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


def build(mcp: Mcp, heli: str, paint: str) -> str:
    lay = LAYOUT[heli]
    name = f"VIVID2_Helicopter_{heli}{paint}"
    path = f"{OUT}/{name}"
    if mcp.tool(ASSETS, "exists", {"path": path}):
        mcp.tool(ASSETS, "delete", {"path": path})
    mcp.tool(BPT, "create", {"folder_path": OUT, "asset_name": name, "asset_type": {"refPath": "/Script/Engine.Actor"}})
    bp = ref(path)
    mi = f"{PACK}/MaterialInstances/Airplanes/helicopter_{heli}/MI_helicopter_{heli}{paint}"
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
    for heli in sorted(LAYOUT):
        for paint in "ab":
            if args.only and f"{heli}{paint}" not in args.only:
                continue
            build(mcp, heli, paint)
    return 0


if __name__ == "__main__":
    sys.exit(main())
