"""Manual flight: fly a VIVID 2 map by hand with a radio, gamepad or keyboard (``vivid2 fly``).

Python only builds and loads the scene. The drone is flown inside Unreal by the pilot plugin
(``FpvPilot``, linked with ``vivid2 unreal setup --pilot-plugin``; not part of VIVID 2): its
flight controller runs in Project AirSim's physics loop through the external-controller-api
hook (``patches/projectairsim-pilot-hooks.patch``) and reads the sticks itself. See
docs/manual_flight.md.

Manual flights are not benchmark runs: nothing goes into runs/ or the leaderboard, and the
benchmark's own robot config and scenes are untouched (the pilot drone is built from them here).

A scenario with people to find is a search game: the pilot plugin times the search, the pilot
marks each person with the crosshair (a mark counts within the scenario's
``success.localization_tolerance_m``, horizontally, as an agent's report does), and the plugin
keeps the best times. Python only hands it the mission (``mission_block``).

Drones:
    fpv5   a 5-inch freestyle quad (FPV style: acro / horizon / angle), sim_config/pilot/robot_fpv5.jsonc
    quad   VIVID 2's benchmark quad (robot_vivid_quad.jsonc) with the pilot's flight controller
           instead of simple_flight (FPV style: angle mode only); its search camera tilts (F / X,
           PgUp / PgDn)

Both fly the ArduPilot style by default: LOITER at every start, ALT_HOLD and STABILIZE (M / LB),
and LAND (L / B).
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from vivid2.scenario import Run, Scenario, load_jsonc

PILOT_FACTORY = "pilot-fc"
# The sim clock for flying by hand: the flight controller runs every 2 ms step. The scheduler's
# period is below the step so it never sleeps (Windows sleeps round up to 15.6 ms); the pilot
# plugin turns on pas.SimRealTimePacing, which keeps sim time on the wall clock.
PILOT_STEP_NS = 2_000_000
PILOT_REAL_TIME_UPDATE_NS = 500_000
# The views' render size (vivid2 fly --view-size). Tab switches the window to each streaming
# camera's render size, so every view gets the same one. 1280 x 720 keeps the forest maps near real
# time: the 5-inch's view at 1920 x 1080 ran ForestSAR at about 0.6x.
STREAM_SIZE = (1280, 720)
VIEW_SIZE_RANGE = ((320, 240), (3840, 2160))

DRONES: Dict[str, Dict[str, Any]] = {
    "fpv5": {
        "robot": "pilot/robot_fpv5.jsonc",
        "name": "5-inch FPV",
        # start-landed: the robot rests where it spawns until it lifts off, so spawn it just
        # above the ground: the 5-inch frame reaches 6 cm below its origin.
        "spawn_height_m": 0.10,
        "prop_blades": 3,  # freestyle tri-blades (the motor sound's blade-pass tone)
    },
    "quad": {
        "robot": "robot_vivid_quad.jsonc",
        "name": "VIVID2 quad",
        "fc_profile": "vivid_quad",
        # /Drone/Quadrotor1 reaches 18 cm below its origin.
        "spawn_height_m": 0.22,
        "prop_blades": 2,
        # The pilot's search camera: Payload (scored in the benchmark) and its preview share a mount.
        "gimbal_cameras": ["Payload", "PayloadPreview"],
        "streaming": ["Chase", "PayloadPreview", "Front"],
        "crash_speed_mps": 3.0,
    },
}

# Every VIVID 2 forest map uses the same base scene (sim_config/scene_forest_sar.jsonc); the
# avalanche map, on its own terrain in the Northern Alps, and the flat test yard have their own.
MAP_BASES = {
    "ForestSAR": "scene_forest_sar.jsonc",
    "ForestSAR_Open": "scene_forest_sar.jsonc",
    "ForestSAR_Dense": "scene_forest_sar.jsonc",
    "ForestYard": "scene_forest_sar.jsonc",
    "ForestTaiwan": "scene_forest_sar.jsonc",
    "ForestFire": "scene_forest_sar.jsonc",
    "LandslideBefore": "scene_forest_sar.jsonc",
    "Landslide": "scene_forest_sar.jsonc",
    "Avalanche": "scene_avalanche.jsonc",
    "AvalancheWinter": "scene_avalanche_winter.jsonc",
    "TestYard": "scene_testyard.jsonc",
}
# Where `vivid2 fly --map` starts looking for a launch spot (NE, m): the launch clearing at the
# origin, except on the avalanche maps (their origin is on the avalanche track, 38 deg; the scenarios
# start on the valley floor) and the test yard (its scenarios' pad, clear of the houses).
MAP_STARTS = {"Avalanche": (175.0, -425.0), "AvalancheWinter": (175.0, -425.0), "TestYard": (0.0, -10.0)}
# Exposure compensation (stops) on maps of snow, as their scenarios set it (scene.exposure_ev).
MAP_EXPOSURE_EV = {"AvalancheWinter": 1.0}

# A launch spot: the ground across a LAUNCH_SQUARE_M square under the drone varies by at most
# MAX_LAUNCH_RELIEF_M (about 5.7 deg), and, where the map has a surface model, nothing (a rock,
# debris, a roof) stands more than MAX_LAUNCH_CLUTTER_M above that ground. A start that isn't one
# moves to the nearest that is, within MAP_LAUNCH_RADIUS_M of a map's start or
# SCENARIO_LAUNCH_RADIUS_M of a scenario's.
LAUNCH_SQUARE_M = 3.0
MAX_LAUNCH_RELIEF_M = 0.3
MAX_LAUNCH_CLUTTER_M = 0.3
MAP_LAUNCH_RADIUS_M = 60.0
SCENARIO_LAUNCH_RADIUS_M = 25.0
LAUNCH_GRID_M = 1.0

# The search game (see the module docstring). Arcade: a crash costs time and the drone goes back
# to its start; benchmark rules: a crash ends the mission, and it is scored as a benchmark
# mission is (per person 1 - 0.5 min(t / timeout, 1), minus 10 points per false alarm).
GAME_RULES = ("arcade", "benchmark")
CRASH_PENALTY_S = 30.0
FALSE_ALARM_PENALTY_S = 15.0
DEFAULT_TOLERANCE_M = 10.0

SERVICES_PORT = 8990


# -- robot ---------------------------------------------------------------------------------------

def air_density_ratio(altitude_m: float) -> float:
    """ISA troposphere density over sea level's at a geometric altitude (m)."""
    return float((1.0 - 2.25577e-5 * max(0.0, min(altitude_m, 11000.0))) ** 4.2559)


def parse_view_size(text: str) -> Tuple[int, int]:
    """``"1280x720"`` -> (1280, 720), within VIEW_SIZE_RANGE; ValueError otherwise."""
    parts = text.lower().replace("*", "x").split("x")
    try:
        w, h = (int(p) for p in parts)
    except ValueError:
        raise ValueError(f"view size {text!r}: write it as WIDTHxHEIGHT, e.g. 1280x720") from None
    (w0, h0), (w1, h1) = VIEW_SIZE_RANGE
    if not (w0 <= w <= w1 and h0 <= h <= h1):
        raise ValueError(f"view size {text!r}: from {w0}x{h0} to {w1}x{h1}")
    return w, h


def set_stream_size(robot: Dict[str, Any], size: Tuple[int, int]) -> Dict[str, Any]:
    """Render every streaming (viewport) camera image at ``size``; capture-only cameras keep theirs."""
    w, h = size
    for sensor in robot.get("sensors", []):
        if sensor.get("type") != "camera":
            continue
        for cap in sensor.get("capture-settings", []):
            if cap.get("streaming-enabled") and cap.get("image-type", 0) == 0:
                cap["width"], cap["height"] = w, h
    return robot


def quad_pilot_robot(robot: Dict[str, Any], density_ratio: float = 1.0,
                     stream_size: Tuple[int, int] = STREAM_SIZE) -> Dict[str, Any]:
    """VIVID 2's benchmark quad with the pilot's flight controller instead of simple_flight.

    Only the controller block and the cameras' streaming flags change: links, actuators, cameras'
    mounts and lenses stay those of the benchmark airframe, so a manual flight sees what an agent's
    drone sees. The motor order is the benchmark controller's actuator-order (PX4 quad-X).
    """
    spec = DRONES["quad"]
    out = copy.deepcopy(robot)
    ctrl = out["controller"]
    settings = next((v for k, v in ctrl.items() if k.endswith("-settings") and isinstance(v, dict)), None)
    if not settings or "actuator-order" not in settings:
        raise ValueError("robot config's controller has no actuator-order")
    out["controller"] = {
        "id": "PilotFC",
        "airframe-setup": ctrl.get("airframe-setup", "quadrotor-x"),
        "type": "external-controller-api",
        "external-controller-api-settings": {
            "factory": PILOT_FACTORY,
            "fc-profile": spec["fc_profile"],
            # Project AirSim's rotor is linear in its command; the profile assumes no ESC curve.
            "thrust-curve": 0.0,
            "crash-speed": spec["crash_speed_mps"],
            "name": spec["name"],
            "modes": ["angle"],
            "gimbal-cameras": list(spec["gimbal_cameras"]),
            "air-density-ratio": round(density_ratio, 4),
            "actuator-order": copy.deepcopy(settings["actuator-order"]),
        },
    }
    for sensor in out.get("sensors", []):
        if sensor.get("type") != "camera":
            continue
        streaming = sensor["id"] in spec["streaming"]
        for i, cap in enumerate(sensor.get("capture-settings", [])):
            cap["streaming-enabled"] = streaming and i == 0 and cap.get("image-type", 0) == 0
    return set_stream_size(out, stream_size)


# A drone landed on a slope or a root can take off again: arming up to this tilt (the flight
# controller's profiles say 25 deg). Tipped past 60 deg for a second is a crash.
ARM_MAX_TILT_DEG = 45.0
# The pilot plugin's crash speed when a drone's settings give none (m/s): a landing coming down
# faster, or a hit on anything steeper than ground faster, is a crash.
DEFAULT_CRASH_SPEED_MPS = 4.0


def motor_sound(robot: Dict[str, Any], blades: int) -> Optional[Dict[str, Any]]:
    """The props for the pilot plugin's motor sound, from the robot's first rotor."""
    rotor = next((a for a in robot.get("actuators", []) if a.get("type") == "rotor"), None)
    if rotor is None:
        return None
    settings = rotor.get("rotor-settings", {})
    return {"blades": blades, "max-rpm": float(settings.get("max-rpm", 20000.0)),
            "propeller-diameter": float(settings.get("propeller-diameter", 0.127))}


def pilot_robot(drone: str, sim_config_dir: str, density_ratio: float = 1.0,
                mission: Optional[Dict[str, Any]] = None,
                stream_size: Tuple[int, int] = STREAM_SIZE) -> Dict[str, Any]:
    """The pilot drone's robot config; ``mission`` (the search game) goes into its controller settings.

    Its views (streaming cameras) render at ``stream_size``.
    """
    if drone not in DRONES:
        raise ValueError(f"unknown drone {drone!r}; choose from {sorted(DRONES)}")
    robot = load_jsonc(os.path.join(sim_config_dir, DRONES[drone]["robot"]))
    if drone == "quad":
        robot = quad_pilot_robot(robot, density_ratio, stream_size)
    else:
        robot["controller"]["external-controller-api-settings"]["air-density-ratio"] = round(density_ratio, 4)
        set_stream_size(robot, stream_size)
    settings = robot["controller"]["external-controller-api-settings"]
    settings["arming-max-tilt-deg"] = ARM_MAX_TILT_DEG
    sound = motor_sound(robot, DRONES[drone]["prop_blades"])
    if sound is not None:
        settings["motor-sound"] = sound
    if mission is not None:
        settings["mission"] = mission
    return robot


# -- scene ---------------------------------------------------------------------------------------

def map_run(map_name: str) -> Run:
    """A run with no targets near the map's launch clearing (MAP_STARTS; the scene moves it to flat ground)."""
    if map_name not in MAP_BASES:
        raise ValueError(f"unknown map {map_name!r}; choose from {sorted(MAP_BASES)} (or use --scenario)")
    n, e = MAP_STARTS.get(map_name, (0.0, 0.0))
    spec = {
        "id": f"fly_{map_name}",
        "scene": {"base": MAP_BASES[map_name], "robot_config": "robot_vivid_quad.jsonc", "camera": "Payload",
                  "map": map_name, **({"exposure_ev": MAP_EXPOSURE_EV[map_name]} if map_name in MAP_EXPOSURE_EV else {})},
        "dut_start": {"ned": [n, e, -1.0], "yaw_deg": 0.0},
        "search_area": {"ground_down_m": 0.0},
        "targets": [],
    }
    return Run(run_id=spec["id"], scenario_id=spec["id"], seed=0, params={}, spec=spec)


def scenario_run(path: str, seed: int = 0, map_name: Optional[str] = None) -> Run:
    """The scenario's first sweep combination with ``seed`` (target jitter), optionally on another map."""
    extra = {"scene.map": [map_name]} if map_name else None
    runs = Scenario.load(path).expand(seeds=[seed], extra_sweep=extra)
    return runs[0]


def _launch_patches(terrain, n, e):
    """The ground (and its square's sample points) under drones at points (n, e)."""
    import numpy as np

    g = np.linspace(-LAUNCH_SQUARE_M / 2, LAUNCH_SQUARE_M / 2, 5)
    pn = np.asarray(n, float)[..., None, None] + g[:, None]
    pe = np.asarray(e, float)[..., None, None] + g[None, :]
    return pn, pe, terrain.down_at(pn, pe)


def launch_quality(terrain, n: float, e: float, surface=None) -> Tuple[float, float]:
    """(relief, clutter) in metres under a drone at (n, e): see MAX_LAUNCH_RELIEF_M."""
    pn, pe, d = _launch_patches(terrain, n, e)
    relief = float(d.max() - d.min())
    clutter = 0.0 if surface is None else float(abs(surface.down_at(pn, pe) - d).max())
    return relief, clutter


def launch_point(terrain, near_ne: Sequence[float], radius_m: float, surface=None) -> Tuple[float, float]:
    """The launch spot nearest ``near_ne`` within ``radius_m`` (flattest there if none qualifies)."""
    import numpy as np

    n0, e0 = float(near_ne[0]), float(near_ne[1])
    relief, clutter = launch_quality(terrain, n0, e0, surface)
    if relief <= MAX_LAUNCH_RELIEF_M and clutter <= MAX_LAUNCH_CLUTTER_M:
        return n0, e0
    r = np.arange(-radius_m, radius_m + LAUNCH_GRID_M / 2, LAUNCH_GRID_M)
    nn, ee = np.meshgrid(n0 + r, e0 + r, indexing="ij")
    dist = np.hypot(nn - n0, ee - e0)
    inside = dist <= radius_m
    nn, ee, dist = nn[inside], ee[inside], dist[inside]
    pn, pe, d = _launch_patches(terrain, nn, ee)
    reliefs = d.max(axis=(1, 2)) - d.min(axis=(1, 2))
    ok = reliefs <= MAX_LAUNCH_RELIEF_M
    if surface is not None:
        ok &= np.abs(surface.down_at(pn, pe) - d).max(axis=(1, 2)) <= MAX_LAUNCH_CLUTTER_M
    i = int(np.argmin(np.where(ok, dist, np.inf))) if ok.any() else int(np.argmin(reliefs + 0.01 * dist))
    return float(nn[i]), float(ee[i])


def mission_block(run: Run, targets: List[Dict[str, Any]], distractors: List[Dict[str, Any]],
                  start_ned: Sequence[float], rules: str = "arcade") -> Dict[str, Any]:
    """The search game's mission for the pilot plugin (its robot config's controller settings).

    The people to find and the decoys are where the scene spawns them; a mark counts within
    ``tolerance-m`` of a person, horizontally, like an agent's report (vivid2.metrics.mission).
    """
    if rules not in GAME_RULES:
        raise ValueError(f"unknown rules {rules!r}; choose from {GAME_RULES}")
    spec = run.spec
    limits = spec.get("limits") or {}
    if "timeout_s" not in limits:
        raise ValueError(f"{run.scenario_id} has no limits.timeout_s")
    area = (spec.get("search_area") or {}).get("polygon_ne") or []

    def ned(x):
        return [round(float(v), 3) for v in x["ned"]]

    return {
        "id": run.scenario_id,
        "variant": json.dumps(run.params, sort_keys=True) if run.params else "",
        "seed": run.seed,
        "map": spec["scene"].get("map"),
        "brief": spec.get("brief") or spec.get("description") or "",
        "targets": [{"id": x["id"], "ned": ned(x)} for x in targets],
        "decoys": [{"id": x["id"], "ned": ned(x)} for x in distractors],
        "tolerance-m": float((spec.get("success") or {}).get("localization_tolerance_m", DEFAULT_TOLERANCE_M)),
        "timeout-s": float(limits["timeout_s"]),
        "search-area": [[round(float(n), 3), round(float(e), 3)] for n, e in area],
        "start-ned": [round(float(v), 3) for v in start_ned],
        "rules": rules,
        "crash-penalty-s": CRASH_PENALTY_S,
        "false-alarm-penalty-s": FALSE_ALARM_PENALTY_S,
    }


def pilot_scene(run: Run, sim_config_dir: str, drone: str = "fpv5", with_targets: bool = True,
                game: bool = True, rules: str = "arcade",
                stream_size: Tuple[int, int] = STREAM_SIZE) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The run's scene with the pilot drone landed at its start, and a summary for the console.

    The start moves to the nearest flat, clear spot if it isn't one (``launch_point``). With people
    to find (``with_targets``) and ``game``, the drone's controller settings carry the search
    game's ``mission`` (``mission_block``). The views render at ``stream_size``.
    """
    from vivid2.damage.gt import surface_model
    from vivid2.sim.scene_builder import build_scene
    from vivid2.terrain import load_for_run

    if run.fleet_size > 1:
        raise ValueError(f"{run.scenario_id} flies a team; manual flight flies one drone")
    terrain, _ = load_for_run(sim_config_dir, run.spec)
    surface, _ = surface_model(sim_config_dir, run.spec["scene"].get("map") or "")
    # Targets with snap "surface" lie on the map's surface model (roofs), as in a benchmark run.
    targets = run.resolved_targets(terrain, surface) if with_targets else []
    distractors = run.resolved_distractors(terrain) if with_targets else []
    clues = run.resolved_clues(terrain) if with_targets else []
    fires = run.resolved_fires(terrain)
    aircraft = run.resolved_aircraft(terrain)
    n0, e0, _ = run.resolved_start(terrain)
    radius = MAP_LAUNCH_RADIUS_M if not run.spec.get("targets") else SCENARIO_LAUNCH_RADIUS_M
    n, e = launch_point(terrain, (n0, e0), radius, surface)
    start = [n, e, float(terrain.down_at(n, e)) - DRONES[drone]["spawn_height_m"]]

    base = load_jsonc(os.path.join(sim_config_dir, run.spec["scene"]["base"]))
    altitude = float(base.get("home-geo-point", {}).get("altitude", 0.0)) - start[2]
    density = air_density_ratio(altitude)
    mission = mission_block(run, targets, distractors, start, rules) if (game and targets) else None
    robot = pilot_robot(drone, sim_config_dir, density, mission, stream_size)

    # The scene builder annotates the scenario's scored camera with the targets; the 5-inch has no
    # Payload camera, so it annotates the drone's first camera instead and that is undone below.
    cameras = [x["id"] for x in robot.get("sensors", []) if x.get("type") == "camera"]
    unannotate = None
    if run.spec["scene"].get("camera", "Payload") not in cameras:
        spec = copy.deepcopy(run.spec)
        spec["scene"]["camera"] = unannotate = cameras[0]
        run = dataclasses.replace(run, spec=spec)
    scene = build_scene(run, sim_config_dir, targets, distractors, start, fires=fires, robot=robot, clues=clues,
                        aircraft=aircraft)
    name = run.spec["scene"].get("drone_name", "Drone1")
    actor = next(a for a in scene["actors"] if a.get("type") == "robot" and a.get("name") == name)
    actor["start-landed"] = True
    if unannotate:
        for x in actor["robot-config"]["sensors"]:
            if x["id"] == unannotate:
                x.pop("annotation-settings", None)
    scene["clock"]["step-ns"] = PILOT_STEP_NS
    scene["clock"]["real-time-update-rate"] = PILOT_REAL_TIME_UPDATE_NS
    # The pilot plugin paces the clock from the first frame (pas.SimRealTimePacing), paused or not.
    # Without this the client resumes a steppable clock once it has spawned the scene's objects, and
    # it runs free until the next frame: the sim jumped 1.4 s, the flight controller saw its radio
    # link time out, and an arm switch held through it had to be switched off and on again.
    scene["clock"]["pause-on-start"] = True
    scene["id"] = "VIVID2Pilot"
    info = {
        "drone": DRONES[drone]["name"],
        "map": run.spec["scene"].get("map"),
        "scenario": run.scenario_id,
        "params": run.params,
        "start_ned": [round(v, 2) for v in start],
        "start_moved_m": round(float(((n - n0) ** 2 + (e - e0) ** 2) ** 0.5), 1),
        "altitude_m": round(altitude, 1),
        "air_density_ratio": round(density, 3),
        "view_size": list(stream_size),
        "targets": [t["id"] for t in targets],
        "distractors": [d["id"] for d in distractors],
        "fires": [f["id"] for f in fires],
        "clues": [c["id"] for c in clues],
        "aircraft": [a["id"] for a in aircraft],
        "game": None if mission is None else {"rules": rules, "people": len(targets),
                                              "tolerance_m": mission["tolerance-m"], "timeout_s": mission["timeout-s"],
                                              "crash_speed_mps": DRONES[drone].get("crash_speed_mps",
                                                                                   DEFAULT_CRASH_SPEED_MPS)},
    }
    return scene, info


# -- sim -----------------------------------------------------------------------------------------

def load_into_sim(scene: Dict[str, Any], map_name: Optional[str], environment: Dict[str, Any],
                  sim_config_dir: str, address: str = "127.0.0.1") -> None:
    """Load the scene into the running sim (editor Play or a game window), check the map, set the weather."""
    from projectairsim import ProjectAirSimClient

    from vivid2.preflight import check_map
    from vivid2.runner import apply_environment, load_world

    client = ProjectAirSimClient(address)
    client.connect()
    try:
        world = load_world(client, scene, sim_config_dir)
        check_map(world, {"map": map_name} if map_name else {})
        apply_environment(world, environment or {})
    finally:
        client.disconnect()


def unreal_editor(state: Dict[str, Any]) -> Path:
    engine_dir = state.get("engine_dir")
    if not engine_dir:
        raise RuntimeError("no engine recorded in .vivid2-setup.json; run vivid2 unreal setup")
    return Path(engine_dir) / "Engine" / "Binaries" / "Win64" / "UnrealEditor.exe"


def launch_command(state: Dict[str, Any], map_name: str, extra: Sequence[str] = ()) -> List[str]:
    """The editor binary in game mode on the map: the pilot plugin is an editor-build plugin."""
    if not state.get("pilot_plugin"):
        raise RuntimeError("the pilot plugin isn't linked: vivid2 unreal setup ... --pilot-plugin <dir>")
    # The editor binary in -game mode compiles textures on first use; its asynchronous texture
    # compiler crashed (TextureCompiler.cpp:355, a texture registered during another's post-compile)
    # loading a robot on ForestSAR. Compile them synchronously instead.
    return [str(unreal_editor(state)), str(state["uproject"]), f"/Game/VIVID2/Maps/{map_name}", "-game",
            "-windowed", "-ResX=1600", "-ResY=900", "-nosplash", "-DPCVars=Editor.AsyncTextureCompilation=0",
            *extra]


def wait_for_sim(address: str, timeout_s: float, proc: Optional[subprocess.Popen] = None,
                 log: Callable[[str], None] = print) -> None:
    """Until the sim's services port accepts connections (the map has loaded and play started)."""
    deadline = time.monotonic() + timeout_s
    last = 0.0
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Unreal exited (code {proc.returncode}) before the sim started")
        try:
            with socket.create_connection((address, SERVICES_PORT), timeout=1.0):
                return
        except OSError:
            pass
        if time.monotonic() - last > 30:
            log("  waiting for the sim (first start compiles shaders)...")
            last = time.monotonic()
        time.sleep(1.0)
    raise TimeoutError(f"no sim at {address}:{SERVICES_PORT} after {timeout_s:.0f} s")


KEYS = """In the Unreal window:
  F2 / Start      setup menu (controller, rates, modes and flight style, PID tuning, mission, sound, quit;
                  K calibrates)
  Space / RB      arm (throttle fully down first), or arm with the sticks (F2 > Modes)
  M / LB          flight mode: LOITER (start), ALT_HOLD, STABILIZE
  L / B           LAND here (again to cancel)          R / Y   back to the launch pad
  H               help                                 Tab     next camera"""
KEYS_GIMBAL = "  F / X           search camera: straight down, 45 deg, horizon   PgUp / PgDn  tilt"
KEYS_GAME = """Search game ({rules} rules): find {people}, put the crosshair on each and press Mark (E / A).
  A mark counts within {tolerance:g} m of a person; anywhere else it is a false alarm{fa_cost}.
  The clock starts at GO; the time limit is {limit}. A crash{crash_cost}.
  R / Y during the search counts as a crash; after it, R / Y flies the mission again.
  Land anywhere and fly on (disarm, then arm). A crash: coming down faster than {crash_speed:g} m/s,
  hitting something faster than that, or tipping over.
  G / View        map: grid squares, the ground you have seen (shaded blue), your trail;
                  the compass at the top points home (H) and, from outside it, to the search area"""


def game_keys(info: Dict[str, Any]) -> str:
    game = info["game"]
    arcade = game["rules"] == "arcade"
    people = game["people"]
    limit = game["timeout_s"]
    return KEYS_GAME.format(
        rules="arcade" if arcade else "benchmark",
        people=f"{people} {'person' if people == 1 else 'people'}",
        tolerance=game["tolerance_m"],
        fa_cost=f" (+{FALSE_ALARM_PENALTY_S:g} s)" if arcade else " (-10 points)",
        limit=f"{int(limit // 60)}:{int(limit % 60):02d}",
        crash_cost=f" costs {CRASH_PENALTY_S:g} s and puts you back at the start" if arcade
        else " ends the mission",
        crash_speed=game.get("crash_speed_mps", DEFAULT_CRASH_SPEED_MPS))


def map_start(map_name: str, sim_config_dir: str) -> Optional[Dict[str, float]]:
    """Where ``vivid2 fly --map`` lands the drone: NED start, height above sea level, air density.

    None when the map's terrain isn't there (Git LFS not pulled)."""
    try:
        _, info = pilot_scene(map_run(map_name), sim_config_dir, "fpv5")
    except (FileNotFoundError, OSError, ValueError):
        return None
    return {"start_ned": info["start_ned"], "altitude_m": info["altitude_m"],
            "air_density_ratio": info["air_density_ratio"]}


def catalog(repo: Path, sim_config_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    """Every map ``vivid2 fly`` knows, with the scenarios (missions) on it, for ``vivid2 fly --list``."""
    from vivid2.scenario import Scenario

    out: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MAP_BASES}
    for path in sorted((repo / "scenarios").glob("*/*.jsonc")):
        try:
            run = Scenario.load(str(path)).expand(seeds=[0])[0]
        except Exception:  # noqa: BLE001 - a broken scenario is listed by the scenario tools, not here
            continue
        map_name = run.spec["scene"].get("map")
        if map_name not in out:
            continue
        out[map_name].append({
            "path": path.relative_to(repo).as_posix(),
            "id": run.scenario_id,
            "people": len(run.spec.get("targets", [])),
            "decoys": len(run.spec.get("distractors", [])),
            "timeout_s": (run.spec.get("limits") or {}).get("timeout_s"),
            "team_only": run.fleet_size > 1,
        })
    return out


__all__ = ["DRONES", "MAP_BASES", "MAP_STARTS", "GAME_RULES", "air_density_ratio", "quad_pilot_robot",
           "pilot_robot", "map_run", "map_start", "scenario_run", "launch_quality", "launch_point", "mission_block",
           "pilot_scene", "load_into_sim", "launch_command", "wait_for_sim", "catalog", "game_keys", "KEYS",
           "KEYS_GIMBAL"]
