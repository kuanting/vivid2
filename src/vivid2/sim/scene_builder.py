"""Turn a concrete Run into a Project AirSim scene-config dict.

The base scene and robot configs are ordinary Project AirSim JSONC files in
the campaign's sim_config directory. The builder:
  * points the DUT actor at the scenario's robot config and start pose,
  * adds target actors (hikers...), distractors, fires, clues and aircraft as ``spawn-objects``,
  * turns on bbox annotations for those targets on the payload camera,
  * for a team, clones the DUT actor into Drone1..DroneN, one per launch pad.
The result is passed to ``World.load_scene(dict)``, so nothing is written to disk.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, List, Optional

from vivid2.scenario import Run, load_jsonc


def _fmt3(v) -> str:
    return " ".join(f"{float(x):.3f}" for x in v)


def build_scene(run: Run, sim_config_dir: str, targets: List[Dict[str, Any]],
                distractors: Optional[List[Dict[str, Any]]] = None, start_ned=None,
                fleet: Optional[List[Dict[str, Any]]] = None,
                fires: Optional[List[Dict[str, Any]]] = None,
                robot: Optional[Dict[str, Any]] = None,
                clues: Optional[List[Dict[str, Any]]] = None,
                aircraft: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """``fleet`` (``Run.resolved_fleet()``): a team's drones; one drone uses ``start_ned``.
    ``fires`` (``Run.resolved_fires()``) and ``clues`` (``Run.resolved_clues()``) default to the
    scenario's own, unresolved; ``aircraft`` to ``run.resolved_aircraft()`` without a terrain (authored
    ground heights).
    ``robot``: a robot config to fly instead of the scenario's ``scene.robot_config``
    (manual flight, ``vivid2.pilot``)."""
    spec = run.spec
    sc = spec["scene"]
    scene = load_jsonc(os.path.join(sim_config_dir, sc["base"]))
    robot = copy.deepcopy(robot) if robot is not None else load_jsonc(os.path.join(sim_config_dir, sc["robot_config"]))

    if sc.get("exposure_ev"):
        compensate_exposure(robot, float(sc["exposure_ev"]))

    drone_name = sc.get("drone_name", "Drone1")
    actor = next((a for a in scene["actors"] if a["type"] == "robot" and a["name"] == drone_name), None)
    if actor is None:
        raise ValueError(f"base scene {sc['base']} has no robot actor named {drone_name}")
    actor["origin"] = {"xyz": _fmt3(start_ned if start_ned is not None else spec["dut_start"]["ned"]), "rpy-deg": f"0 0 {spec['dut_start'].get('yaw_deg', 0.0)}"}
    actor["robot-config"] = _annotate(robot, sc.get("camera", "Payload"), [t["id"] for t in targets])
    if fleet is not None and len(fleet) > 1:
        if "px4" in str(robot.get("controller", {}).get("type", "")).lower():
            raise ValueError(f"{sc['robot_config']}: teams fly simple_flight only (PX4 SITL ports are per vehicle)")
        # Every drone gets the same robot config, as an inline dict: the simulator only expands
        # file names when it loads a scene from a file.
        team = []
        for d in fleet:
            a = copy.deepcopy(actor)
            a["name"] = d["id"]
            a["origin"] = {"xyz": _fmt3(d["ned"]), "rpy-deg": f"0 0 {d.get('yaw_deg', 0.0)}"}
            team.append(a)
        i = scene["actors"].index(actor)
        scene["actors"][i:i + 1] = team

    spawn = scene.setdefault("spawn-objects", {}).setdefault("sim-packaged", [])
    if distractors is None:
        distractors = run.spec.get("distractors", [])
    if fires is None:
        fires = run.spec.get("fires", [])
    if clues is None:
        clues = run.spec.get("clues", [])
    if aircraft is None:
        aircraft = run.resolved_aircraft()
    for t in list(targets) + list(distractors) + list(fires) + list(clues) + list(aircraft):
        spawn.append({
            "name": t["id"],
            "asset-path": t["asset"],
            # upright, unless Run.resolved_targets() laid it on the slope (align: "ground")
            "origin": {"xyz": _fmt3(t["ned"]),
                       "rpy-deg": _fmt3(t["rpy_deg"]) if "rpy_deg" in t else f"0 0 {t.get('yaw_deg', 0.0)}"},
            "scale": _fmt3(t.get("scale", [1, 1, 1])),
            "physics-enabled": False,
        })
    scene["id"] = scene.get("id", "VIVID2Scene")
    return scene


def _annotate(robot: Dict[str, Any], camera_id: str, object_ids: List[str]) -> Dict[str, Any]:
    robot = copy.deepcopy(robot)
    cam = next((s for s in robot.get("sensors", []) if s["id"] == camera_id), None)
    if cam is None:
        raise ValueError(f"robot config has no camera sensor '{camera_id}'")
    ann = cam.setdefault("annotation-settings", {})
    ann["enabled"] = True
    ann["object-ids"] = sorted(set(ann.get("object-ids", [])) | set(object_ids))
    ann.setdefault("bbox2D-settings", {"alignment": "axis"})
    ann.setdefault("bbox3D-settings", {"alignment": "axis"})
    return robot


# Sensors nothing in VIVID2 reads: simple_flight flies on ground-truth kinematics
# (SimpleFlightApi::SetKinematics) and takes its GPS fix from the environment, and no agent
# subscribes to them. Each still costs a message per robot per physics step on the simulator's
# single topic thread, which matters at swarm size.
UNREAD_SENSOR_TYPES = ("imu", "gps", "barometer", "magnetometer")


def lean_robot(robot: Dict[str, Any], keep_cameras: Optional[List[str]] = None) -> Dict[str, Any]:
    """A copy of ``robot`` without the sensors nothing reads.

    ``keep_cameras``: camera ids to keep (None keeps every camera, [] drops them all, as on a
    physics authority that renders nothing).
    """
    robot = copy.deepcopy(robot)
    kept = []
    for s in robot.get("sensors", []):
        if s.get("type") in UNREAD_SENSOR_TYPES:
            continue
        if s.get("type") == "camera" and keep_cameras is not None and s["id"] not in keep_cameras:
            continue
        kept.append(s)
    robot["sensors"] = kept
    return robot


def puppet_robot(robot: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of ``robot`` that only goes where it is put: a render-only stand-in for a drone.

    Like Project AirSim's own non-physics example: ``non-physics``, no controller, no actuators
    (rotor actuators without a controller fail at load), fixed joints, and no link collision (a
    sweep against the world could stop a puppet short of the pose it is given).
    """
    robot = copy.deepcopy(robot)
    robot["physics-type"] = "non-physics"
    robot.pop("controller", None)
    robot.pop("actuators", None)
    for link in robot.get("links", []):
        link["collision"] = {"enabled": False}
    for joint in robot.get("joints", []):
        joint["type"] = "fixed"
    return robot


def compensate_exposure(robot: Dict[str, Any], ev: float) -> None:
    """Add ``ev`` stops to every auto-exposing image of a robot config (in place): ``scene.exposure_ev``."""
    for sensor in robot.get("sensors", []):
        for cap in sensor.get("capture-settings", []):
            if "auto-exposure-bias" in cap:
                cap["auto-exposure-bias"] = float(cap["auto-exposure-bias"]) + ev


def robot_config(robot_or_scene: Dict[str, Any], drone_name: str = "Drone1") -> Dict[str, Any]:
    """A drone's robot config, from a loaded scene (or the robot config itself)."""
    if "actors" in robot_or_scene:
        return next(a for a in robot_or_scene["actors"] if a.get("name") == drone_name)["robot-config"]
    return robot_or_scene


def _camera(robot_or_scene: Dict[str, Any], camera_id: str, drone_name: str) -> Dict[str, Any]:
    return next(s for s in robot_config(robot_or_scene, drone_name)["sensors"] if s["id"] == camera_id)


def camera_config(robot_or_scene: Dict[str, Any], camera_id: str, drone_name: str = "Drone1") -> Dict[str, Any]:
    """Return the whole sensor entry of ``camera_id`` (mount ``origin`` and capture settings)."""
    return _camera(robot_or_scene, camera_id, drone_name)


def camera_settings(robot_or_scene: Dict[str, Any], camera_id: str, drone_name: str = "Drone1") -> Dict[str, Any]:
    """Return the RGB capture settings of ``camera_id`` from a loaded scene or robot dict."""
    return next(c for c in _camera(robot_or_scene, camera_id, drone_name)["capture-settings"] if c["image-type"] == 0)


def captures(robot_or_scene: Dict[str, Any], camera_id: str, image_type: int, drone_name: str = "Drone1") -> bool:
    """Whether ``camera_id`` has capture enabled for ``image_type`` (3 = segmentation)."""
    cam = _camera(robot_or_scene, camera_id, drone_name)
    return any(c["image-type"] == image_type and c.get("capture-enabled", False) for c in cam["capture-settings"])
