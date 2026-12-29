"""Execute runs against a live Project AirSim server and score them."""
from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2 import metrics as vmetrics
from vivid2.metrics.rules import check as rule_check
from vivid2.metrics.rules import eligible as rules_eligible
from vivid2.metrics.rules import rules_active
from vivid2.control import ControlStation, control_link
from vivid2.crash import CrashWatch
from vivid2.cameras import (SEARCH, CameraInfo, GimbalState, camera_infos, capture_step_ns, clamp_gimbal,
                            detect_depth_scale_rays, is_nadir, mount_pose, slew_time_s)
from vivid2.preflight import PreflightError, run_preflight, scenario_map
from vivid2.radio import Radio, RadioProfile
from vivid2.recorder import Recorder, RunLog, agent_file_rel
from vivid2.scenario import Campaign, Run
from vivid2.scoring import (SCORING_VERSION, campaign_weights, found_share, layer_scores, overall_score,
                             reasoning_score)
from vivid2.sim.oracle import blank_image
from vivid2.sim.scene_builder import build_scene, camera_config, camera_settings, captures, robot_config
from vivid2.sim.segmentation import (SegmentationError, assign_ids, min_visible_px, palette, seen_of, split_seen,
                                     visibility)
from vivid2.stack.base import (Agent, DistributedTeam, FleetAgent, Frame, GTAnnotation, MissionContext, MissionSpec,
                               TargetReport, damage_record)
from vivid2.stack.reference.controllers import AirSimController
from vivid2.team_runtime import (FLEET_VERSION, ClockState, SimClock, SimFleetContext, TeamAgentError, TeamRuntime,
                                 exact_sim_time, lockstep_fetch, run_tasks)
from vivid2.viewer import make_viewer
from vivid2.terrain import TerrainModel, load_for_run
from vivid2.unreal_setup import status as unreal_status
from vivid2.vlm.base import FRAME_JPEG_MAX_SIDE, JPEG_QUALITY, encode_jpeg_bytes, sha256_hex
from vivid2.vlm.retry import HOLD_OWNER, ThinkCall, clock_hold

TRAJECTORY_HZ = 10.0
DUT_DEM_CELL_M = 20.0  # cell size of the terrain model the DUT is given
RTL_GRACE_S = 180.0
HARD_TIMEOUT_WALL_FACTOR = 3.0  # wall-clock safety net, in case the simulator stops answering
LOCKSTEP_REGISTER_S = 0.02  # wall time for the server to take the image request before the clock moves
LOCKSTEP_TIMEOUT_S = 15.0  # wall time to receive a lockstep frame (Project AirSim gives up after 5 s)
TEAM_REPLY_EXTRA_S = 5.0  # more wall time per extra drone in a team's photo batch
# Lockstep tries per photo (or team batch) before the run falls back to photos fetched running. A busy
# editor can miss Project AirSim's 5 s capture wait once (golden_hour_02, 2026-12-10: one 4-photo batch
# of 41), and photos fetched running are not taken at their recorded pose (docs/architecture.md).
LOCKSTEP_TRIES = 3


def _xyz(d: Dict[str, float]) -> List[float]:
    return [d["x"], d["y"], d["z"]]


def _wxyz(d: Dict[str, float]) -> Tuple[float, float, float, float]:
    return (d["w"], d["x"], d["y"], d["z"])


def mission_spec(run: Run, start_ned=None, terrain=None, camera: Optional[Dict[str, Any]] = None,
                 datum_ned=None, drone_id: Optional[str] = None, team: Optional[List[Dict[str, Any]]] = None,
                 team_mode: Optional[str] = None, cameras: Optional[Dict[str, Dict[str, Any]]] = None,
                 damage: Optional[Dict[str, Any]] = None, dut_terrain=None) -> MissionSpec:
    """What the DUT is told. ``ground_down_m`` is the real ground under the start point.

    Scenarios author heights against flat ``search_area.ground_down_m``; on a map
    with relief that plane can be hundreds of metres off, so the DUT gets the
    terrain height at its start instead (flat maps: unchanged). ``altitude_m``
    is then height above the start's ground, or with ``search_area.altitude_ref``
    "terrain" above the ground under the drone (``MissionSpec.altitude_ref``).

    In a team, ``start_ned`` is the drone's own pad and ``datum_ned`` the centre of the pads
    (``dut_start``): every drone measures heights from the ground there.

    ``dut_terrain``: the terrain the stack's coarse DEM is made from, if not ``terrain`` (a map's
    pre-event terrain: a crew's DEM predates the landslide). ``damage``: the damage task as the
    stack is told it (``DamageTask.mission_view``).
    """
    s = run.spec
    lim = s["limits"]
    ground = float(s["search_area"].get("ground_down_m", 0.0))
    datum = datum_ned if datum_ned is not None else start_ned
    if terrain is not None and datum is not None:
        ground = float(terrain.down_at(datum[0], datum[1]))
    # The DUT gets a coarse DEM, never the 1 m model the scoring uses.
    dem_from = dut_terrain if dut_terrain is not None else terrain
    dem = dem_from.downsample(DUT_DEM_CELL_M) if dem_from is not None else TerrainModel.flat(ground)
    return MissionSpec(
        mission=s["mission"],
        brief=s["brief"],
        search_polygon_ne=s["search_area"]["polygon_ne"],
        altitude_m=s["search_area"]["altitude_m"],
        ground_down_m=ground,
        start_ned=list(start_ned) if start_ned is not None else s["dut_start"]["ned"],
        max_speed_mps=lim.get("max_speed_mps", 8.0),
        timeout_s=lim["timeout_s"],
        expected_targets=len(s["targets"]),
        min_agl_m=lim.get("min_agl_m", 0.5),
        geofence_margin_m=lim.get("geofence_margin_m", 20.0),
        energy_budget_m=lim.get("energy_budget_m"),
        camera=dict(camera) if camera else None,
        cameras={c: dict(v) for c, v in cameras.items()} if cameras else None,
        terrain=dem,
        drone_id=drone_id,
        team=team,
        team_mode=team_mode,
        min_separation_m=float(lim.get("min_separation_m", 5.0)) if team else None,
        no_fly_zones=[dict(z) for z in lim["no_fly"]] if lim.get("no_fly") else None,
        damage=damage,
        altitude_ref="terrain" if s["search_area"].get("altitude_ref") == "terrain" else None,
        control_link=control_link(s),
    )


def damage_setup(run: Run, sim_config_dir: str, terrain: TerrainModel) -> Dict[str, Any]:
    """A run's clues, damage task, surface model and pre-event terrain (each empty or None if unused).

    Checks the scenario's placements against the map's damage ground truth
    (``vivid2.damage.check.check_damage_gt``); a problem raises PreflightError before the
    scene loads. Runs without clues, a damage task or surface-snapped targets skip all of it.
    """
    from vivid2.damage.check import check_damage_gt
    from vivid2.damage.gt import pre_event_model, surface_model
    from vivid2.damage.run import DamageTask

    spec = run.spec
    map_name = (spec.get("scene") or {}).get("map")
    surface, surface_meta = None, None
    snapping = any(t.get("snap") == "surface" for t in spec["targets"])
    if snapping:
        surface, surface_meta = surface_model(sim_config_dir, map_name)
    pre, pre_meta = pre_event_model(sim_config_dir, map_name)
    clues = run.resolved_clues(terrain)
    buried = run.resolved_buried(terrain)
    try:
        task = DamageTask.for_run(spec, sim_config_dir, terrain, clues, buried, run.resolved_fires(terrain))
    except (FileNotFoundError, ValueError) as e:
        raise PreflightError(str(e)) from e
    if task is not None or clues or snapping:
        problems = check_damage_gt(spec, task, run.resolved_targets(terrain, surface), run.authored_ground_down_m,
                                   surface, terrain, buried)
        if problems:
            raise PreflightError(f"{run.scenario_id}: " + "; ".join(problems))
    return {"task": task, "clues": clues, "surface": surface, "surface_meta": surface_meta,
            "pre": pre, "pre_meta": pre_meta}


def damage_meta(dmg: Dict[str, Any]) -> Dict[str, Any]:
    """meta.json keys for a run's clues, damage task, surface model and pre-event terrain (only those it has)."""
    return {**({"clues": dmg["clues"]} if dmg["clues"] else {}),
            **({"damage": dmg["task"].meta()} if dmg["task"] is not None else {}),
            **({"surface": dmg["surface_meta"]} if dmg["surface_meta"] else {}),
            **({"dut_terrain": dmg["pre_meta"]} if dmg["pre_meta"] else {})}


def serialize_requests(client) -> None:
    """Make the client's synchronous ``request()`` safe to call from several threads.

    Project AirSim's ``request()`` sends and receives on one shared nng REQ
    socket, and a second request from another thread cancels the one in flight
    (``pynng.exceptions.Canceled``). The runner polls the drone pose from a
    worker thread while the agent requests camera images, so the synchronous
    calls take turns. ``request_async`` already uses its own socket context.

    The lock is exposed as ``client.request_lock`` (reentrant), so a caller can
    make several requests back to back, e.g. a pose and its timestamp.
    """
    lock = threading.RLock()
    raw = client.request

    def request(request_data):
        with lock:
            return raw(request_data)

    client.request = request
    client.request_lock = lock


ASYNC_RECV_TIMEOUT_S = 6 * 3600.0


def allow_long_async_requests(client) -> None:
    """Give each async request (a move: takeoff, a whole survey path, landing) ASYNC_RECV_TIMEOUT_S.

    The client's socket gives up on a reply after 300 s of wall time, and an async request's context
    inherits that. A survey path is one request that lasts until the drone arrives, and with the
    simulator paused while frames are sent and recorded, its wall time is far longer than its
    mission time. Synchronous requests keep 300 s; ``run_agent`` stops a run that hangs.
    """
    sock = getattr(client, "socket_services", None)
    if sock is None:
        return
    from pynng import lib

    raw_new_context = sock.new_context

    def new_context():
        ctx = raw_new_context()
        lib.nng_ctx_set_ms(ctx._context[0], b"recv-timeout", int(ASYNC_RECV_TIMEOUT_S * 1000))
        return ctx

    sock.new_context = new_context


# Camera the live view (--view) shows until the first scored frame; robot configs without it get no preview.
PREVIEW_CAMERA = "PayloadPreview"

DEPTH_NO_DATA = 65504  # float16 max: the plugin's value where nothing was rendered (0 is also no data)


def detect_depth_scale(raw: np.ndarray, cam_height_m: float) -> Optional[float]:
    """Metres per raw unit of Project AirSim's 16UC1 planar depth, or None if undecidable.

    The encoding is documented as millimetres, but the UE 5.8 plugin build packs
    whole metres. Decide from a frame taken well above the ground: a mm-encoded
    image has valid values in the thousands, a metre-encoded one in the tens.
    """
    if cam_height_m < 5.0:
        return None
    valid = raw[(raw > 0) & (raw < DEPTH_NO_DATA)]
    if valid.size < raw.size // 2:
        return None
    return 0.001 if float(np.median(valid)) > 1000.0 else 1.0


# What the runner and the environment's settings do to a run (part of every run's config hash, so changing
# it re-runs on resume). 2: segmentation visible pixels; 3: exposure settled before the mission, contrast
# (fog) in visibility; 4: environment capped at 30 fps and Lumen's lighting range moved down for dusk;
# 5: the mission spec carries the camera, so agents no longer take a frame on the ground before takeoff
# (frame 1 is the first survey frame), and the payload camera's exposure settles at survey height;
# 6: payload frames in lockstep (the simulator runs one capture step per frame and is paused while the
# images are sent and recorded), agents pace frames by mission (sim) time, so the frames a run takes no
# longer depend on the machine's speed; a find is timed when it is reported; 7: gimballed search camera,
# recorded forward camera, heading control; 8: realistic hikers (people in hiking clothes with backpacks
# from a Fab pack, real lying poses) replace the mannequins under the same names (tools/build_hikers.py);
# 9: the Waving hikers wave both arms overhead with VIVID 2's own clip (tools/wave_clips_blender.py) instead
# of a dance pose from a Fab pack; new WavingOneArm hikers; 10: the benchmark quad turns at most 90 deg/s
# (robot_vivid_quad.jsonc): at simple_flight's full yaw rate it lost up to 14 m of height in each turn; 11: no
# depth of field on the search camera's photos (robot_vivid_quad.jsonc): focused at 1 km by default, zoomed photos
# were a blur; 12: a model call costs its own wall time in mission time even if a photo or another call paused
# the clock meanwhile, or the simulator ran slower than real time (``SimMissionContext.think``).
SIM_VERSION = 12


RULES_VERSION = 1


def uses_ground_truth(agent) -> bool:
    """Whether a stack is the reference oracle: it reads ground truth, so it is not ranked."""
    return bool(getattr(agent, "uses_ground_truth", False))


def rules_record(agent, sensor_tier: str = "render") -> Dict[str, Any]:
    """The search rules a run was held to (meta.json; docs/rules.md). The oracle sensor tier (no
    pictures, vivid2.sim.oracle) is its own track, so its runs say so."""
    oracle = uses_ground_truth(agent)
    return {"version": RULES_VERSION, "ground_truth_to_stack": oracle, "eligible": not oracle,
            "citation": "own_recorded_search_frame", **({"sensor_tier": sensor_tier} if sensor_tier != "render" else {})}


def run_config_hash(run: Run, agent_desc: Dict[str, Any], render: Optional[Dict[str, Any]] = None) -> str:
    """Fingerprint of everything that determines a run's outcome.

    The run id stays (scenario, swept params, seed) so different agents can be
    paired on the same run; this hash also covers the resolved scenario spec, the
    agent's configuration and ``SIM_VERSION``, so changing any of them forces a
    re-run on resume. ``render``: ``vivid2.sim.cluster.render_hash`` of the run's render split
    and timing (one simulator in lockstep, the default, adds nothing).
    """
    fp: Dict[str, Any] = {"spec": run.spec, "seed": run.seed, "agent": agent_desc, "sim": SIM_VERSION}
    if run.fleet_size > 1:
        fp["fleet_rt"] = FLEET_VERSION  # team runs only: single-drone hashes stay as they were
    if render:
        fp["render"] = render
    blob = json.dumps(fp, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def flight_hash(render: Optional[Dict[str, Any]], flight: str) -> Optional[Dict[str, Any]]:
    """``render_hash`` plus swarm flight (stock flight adds nothing, so those hashes stay as they were)."""
    return {**(render or {}), "flight": flight} if flight == "swarm" else render


def apply_environment(world, env: Dict[str, Any]) -> None:
    """Mirror of projectairsim.test.EnvProfile.configure, driven by the scenario dict."""
    from projectairsim.types import WeatherParameter

    if env.get("time_of_day"):
        world.set_sun_position_from_date_time(datetime.strptime(env["time_of_day"], "%Y-%m-%d %H:%M:%S"))
    if env.get("cloud_shadow_strength") is not None:
        world.set_cloud_shadow_strength(env["cloud_shadow_strength"])
    if env.get("sunlight_intensity") is not None:
        world.set_sunlight_intensity(env["sunlight_intensity"])
    if env.get("wind_ned"):
        world.set_wind_velocity(*env["wind_ned"])
    weather = {k: v for k, v in (env.get("weather") or {}).items() if v}
    if weather:
        world.enable_weather_visual_effects()
        for name, value in weather.items():
            world.set_weather_visual_effects_param(WeatherParameter[name.upper()], float(value))


EXPOSURE_MAX_CAPTURES = 20
EXPOSURE_PERIOD_S = 0.5
EXPOSURE_SETTLED_GREY = 1.5  # spread of mean grey level (0-255) over the last 3 captures that counts as settled


def lifted_pose(camera: Dict[str, Any], lift_m: float) -> Dict[str, Dict[str, float]]:
    """A camera's configured mount (relative to the drone, NED), raised ``lift_m`` straight up.

    Rotation as configured (``rpy-deg``, applied yaw-pitch-roll), computed here because the
    client's ``rpy_to_quaternion`` clips pitch at 89.9 degrees and a payload camera looks
    straight down.
    """
    origin = camera.get("origin", {})
    x, y, z = (float(v) for v in origin.get("xyz", "0 0 0").split())
    r, p, yw = (np.radians(float(v)) / 2.0 for v in origin.get("rpy-deg", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(yw), np.sin(yw)
    q = (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)
    return {"translation": {"x": x, "y": y, "z": z - float(lift_m)},
            "rotation": {"w": float(q[0]), "x": float(q[1]), "y": float(q[2]), "z": float(q[3])}}


async def settle_exposure(drone, cameras: Sequence[str],
                          views: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    """Capture from each camera until its auto exposure has settled to this run's light and fog.

    A camera's exposure state survives from the previous run in the same Unreal session, and it
    only adapts when the camera captures. Without this, the first frames of a run are too bright
    or too dark depending on what ran before (the very first one is sometimes black). Called
    before the mission clock starts; the frames are thrown away.

    ``views`` moves a camera for the warm-up (camera id -> ``{"pose": lifted_pose(...), "lift_m": m}``)
    and puts it back on its mount afterwards. The payload camera warms up at survey height: on
    the ground it sits centimetres above the terrain, renders flat grey, and would settle to that,
    leaving the first survey frames too dark at dusk.
    """
    from projectairsim.types import ImageType, Pose, Quaternion, Vector3

    out: Dict[str, Dict[str, Any]] = {}
    for cam in cameras:
        view = (views or {}).get(cam)
        if view:
            pose = Pose({"translation": Vector3(view["pose"]["translation"]),
                         "rotation": Quaternion(view["pose"]["rotation"])})
            await asyncio.to_thread(drone.set_camera_pose, cam, pose, True)
        greys: List[float] = []
        settled = False
        try:
            for _ in range(EXPOSURE_MAX_CAPTURES):
                imgs = await asyncio.to_thread(drone.get_images, cam, [ImageType.SCENE])
                msg = imgs.get(ImageType.SCENE)
                if msg:
                    greys.append(float(_decode(msg, np.uint8, 3).mean()))
                    if len(greys) >= 3 and greys[-1] > 1.0 and max(greys[-3:]) - min(greys[-3:]) < EXPOSURE_SETTLED_GREY:
                        settled = True
                        break
                await asyncio.sleep(EXPOSURE_PERIOD_S)
        finally:
            if view:
                await asyncio.to_thread(drone.reset_camera_pose, cam, True)
        out[cam] = {"captures": len(greys), "settled": settled, "mean_grey": [round(g, 1) for g in greys],
                    **({"lifted_m": view["lift_m"]} if view else {})}
    return out


@functools.lru_cache(maxsize=1)
def host_info() -> Dict[str, Any]:
    """The machine VIVID 2 and the agent ran on (the simulator may run on another: ``sim_address``).

    Agents think in mission time, so a model's speed on this hardware (or its API's) is part of a result.
    """
    info: Dict[str, Any] = {"node": platform.node(), "os": platform.platform(), "python": platform.python_version(),
                            "cpu": platform.processor(), "cpus": os.cpu_count()}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            info["gpus"] = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def projectairsim_commit(airsim_root: Optional[str]) -> Optional[str]:
    if not airsim_root:
        return None
    try:
        return subprocess.check_output(["git", "-C", airsim_root, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


FRAME_BANK_MODES = ("off", "rgb", "rgbd")


def write_bank_files(run_dir: Path, frame_id: int, jpeg: bytes, depth_m: Optional[np.ndarray]) -> Dict[str, Any]:
    """Save one frame to the run's frame bank; returns the ``frames`` record fields that point at it.

    RGB is the exact JPEG the VLM is sent. Depth (``rgbd``) is stored at half
    resolution as 16-bit millimetres (0 = no data).
    """
    from PIL import Image

    bank = Path(run_dir) / "frames"
    bank.mkdir(exist_ok=True)
    rel = f"frames/{frame_id:06d}.jpg"
    (Path(run_dir) / rel).write_bytes(jpeg)
    out: Dict[str, Any] = {"rgb": rel, "rgb_sha256": sha256_hex(jpeg)}
    if depth_m is not None:
        mm = np.clip(np.nan_to_num(depth_m[::2, ::2]) * 1000.0, 0, 65535).astype(np.uint16)
        drel = f"frames/{frame_id:06d}_d.png"
        Image.fromarray(mm).save(Path(run_dir) / drel)
        out["depth"] = drel
    return out


class RunClockHold:
    """The run's clock, held while a model call waits out a busy API (``vivid2.vlm.retry.ClockHold``).

    Called from the model's worker thread. Each hold is an ``api_hold`` event; ``record()`` is the
    run's ``meta.json`` ``api`` block. A call that ran out of retries lost its answer to the API,
    not to the model: ``gave_up`` > 0 marks a run worth running again rather than scoring.
    """

    def __init__(self, world, clock: ClockState, recorder: Recorder, ledger=None):
        self.world, self.clock, self.recorder, self.ledger = world, clock, recorder, ledger
        self._lock = threading.Lock()
        self.calls = self.retries = self.gave_up = self.unheld = 0

    def hold(self, owner: Optional[ThinkCall]):
        if not self.clock.hold(self.world):
            return None  # this clock cannot pause (real-time timing): retries cost mission time
        if owner is not None:
            owner.hold_started()
        return (owner, self.ledger.hold_started(owner.drone if owner else None) if self.ledger is not None else None)

    def release(self, token, info: Dict[str, Any]) -> None:
        if token is not None:
            if token[1] is not None:
                self.ledger.hold_ended(token[1])
            self.clock.unhold(self.world)
            if token[0] is not None:
                token[0].hold_ended()
        with self._lock:
            self.calls += 1
            self.retries += max(0, info.get("attempts", 1) - 1)
            self.gave_up += 0 if info.get("answered") else 1
            self.unheld += 1 if token is None else 0
        owner = token[0] if token is not None else HOLD_OWNER.get()
        self.recorder.log("events", {"t": self.clock.last_t_ns, "kind": "api_hold", "held": token is not None,
                                     **({"drone": owner.drone} if self.ledger is not None and owner else {}), **info})

    def record(self) -> Dict[str, Any]:
        return {"calls_retried": self.calls, "retries": self.retries, "gave_up": self.gave_up,
                "not_held": self.unheld, "held_wall_s": round(self.clock.held_wall_s(), 3)}


def _shared(name: str):
    """A context attribute that lives in the run's clock state (shared by a team's drones)."""
    return property(lambda self: getattr(self._clock, name), lambda self, v: setattr(self._clock, name, v))


class SimMissionContext(MissionContext):
    """One drone's view of a live run. ``team`` (a TeamRuntime) when it flies in a team."""

    t0_ns = _shared("t0_ns")
    last_t_ns = _shared("last_t_ns")
    depth_scale = _shared("depth_scale")
    lockstep = _shared("lockstep")
    pause_to_record = _shared("pause_to_record")
    capture_step_ns = _shared("capture_step_ns")

    def __init__(self, run: Run, world, drone, camera_id: str, recorder: Recorder, controller: AirSimController,
                 fov_deg: float, frame_bank: str = "off", seg_ids: Optional[Dict[str, int]] = None,
                 target_ids: Optional[List[str]] = None, start_ned=None, terrain=None, viewer=None,
                 camera: Optional[Dict[str, Any]] = None, drone_id: Optional[str] = None,
                 team: Optional[TeamRuntime] = None, datum_ned=None, team_info=None, team_mode: Optional[str] = None,
                 fire_ids: Optional[List[str]] = None, cameras: Optional[Dict[str, CameraInfo]] = None,
                 ground_truth_to_stack: bool = True, clue_ids: Optional[List[str]] = None, damage=None,
                 dut_terrain=None, camera_drone=None):
        self._viewer = viewer  # optional live camera windows (vivid2.viewer.RunViewer)
        self._preview_topic: Optional[str] = None  # the viewer's live preview, unsubscribed at the first frame
        if frame_bank not in FRAME_BANK_MODES:
            raise ValueError(f"frame_bank must be one of {FRAME_BANK_MODES}")
        self._frame_bank = frame_bank
        self._seg_ids = seg_ids or {}  # segmentation ID per target/distractor; empty = no visibility ground truth
        self._target_ids = set(target_ids or [])
        self._fire_ids = set(fire_ids or [])  # fires: recorded as fires_visible, never as distractors
        self._clue_ids = set(clue_ids or [])  # clues (damage task): recorded as clues_visible
        self._damage = damage  # the run's DamageTask (vivid2.damage.run), or None
        self._seg_colours = palette() if self._seg_ids else None
        self._run = run
        self._world = world
        self._drone = drone
        # Where the drone's cameras are: the drone itself, or its puppet on a render worker (render split).
        self._cam_drone = camera_drone if camera_drone is not None else drone
        self.camera_id = camera_id  # the search camera
        self._recorder = recorder
        self.controller = controller
        self.fov_deg = fov_deg
        # The drone's cameras (vivid2.cameras), search camera first. Without them (tests), the search
        # camera alone, with the run's capture step and image types.
        self._cams: Dict[str, CameraInfo] = dict(cameras) if cameras else {camera_id: CameraInfo(
            camera_id, SEARCH, int((camera or {}).get("width", 0)), int((camera or {}).get("height", 0)),
            float(fov_deg), 0, [])}
        self._gimbal = GimbalState(fov_deg=float(fov_deg), base_fov_deg=float(fov_deg))
        self.mission = mission_spec(run, start_ned, terrain, camera, datum_ned=datum_ned, drone_id=drone_id,
                                    team=team_info, team_mode=team_mode,
                                    cameras={c: i.spec() for c, i in self._cams.items()} if cameras else None,
                                    damage=damage.mission_view(dut_terrain is not None) if damage is not None else None,
                                    dut_terrain=dut_terrain)
        self._team = team
        self.drone_id = drone_id or "Drone1"
        # The clock (t0, frame ids, lockstep...): the team's, or this drone's own.
        self._clock = team if team is not None else ClockState(world.get_sim_time())
        self._capture_lock = asyncio.Lock()  # one drone alone: one photo request at a time
        # Frames carry ground truth to the stack only if it is the reference oracle (docs/rules.md);
        # the recorder and the viewer always get it.
        self._gt_to_stack = ground_truth_to_stack
        self._search_frames: set = set()  # this drone's recorded search photos: what a report may cite
        self.reports: List[TargetReport] = []
        self._stop = False
        self._control: Optional[ControlStation] = None  # the control team the reports reach (vivid2.control); it knows the ground truth, so private

    # -- cameras --------------------------------------------------------------
    def _ordered(self, cameras: Sequence[str]) -> List[str]:
        """``cameras`` without repeats, in the drone's camera order; an unknown camera is an error."""
        unknown = [c for c in cameras if c not in self._cams]
        if unknown:
            raise ValueError(f"{self.drone_id} has no camera {unknown[0]!r}; its cameras: {list(self._cams)}")
        wanted = set(cameras)
        return [c for c in self._cams if c in wanted]

    def _types(self, camera: str) -> List[int]:
        """Image types a photo from ``camera`` asks for: colour and depth, plus segmentation on the search camera."""
        info = self._cams[camera]
        if info.types:
            return [t for t in info.types if t != 3 or self._seg_ids]
        return [0, 1] + ([3] if self._seg_ids and info.role == SEARCH else [])

    def _step_ns(self, camera: str) -> int:
        return self._cams[camera].capture_step_ns or self.capture_step_ns

    def _camera_topic(self, camera: str) -> str:
        return f"{self._cam_drone.sensors_topic}/{camera}"

    def image_types(self) -> list:
        """The search camera's image types (kept for tools that ask)."""
        return self._types(self.camera_id)

    def oracle_camera(self, camera: str) -> Dict[str, Any]:
        """What the oracle tier needs to take a photo with ``camera`` now (``vivid2.sim.oracle``)."""
        from vivid2.sim.oracle import mount_quat

        info = self._cams[camera]
        search = info.role == SEARCH
        if search:  # on the gimbal: its tilt, pan and zoom
            q = mount_quat(self._gimbal.tilt_deg, self._gimbal.pan_deg)
            fov = self._gimbal.fov_deg
        else:
            r, p, y = info.mount_rpy_deg
            q = mount_quat(p, y, r)
            fov = info.fov_deg
        return {"drone": self.drone_id, "width": info.width, "height": info.height, "fov_deg": float(fov),
                "mount_xyz": tuple(info.mount_xyz), "mount_q": q, "search": search}

    # -- MissionContext API -------------------------------------------------
    async def get_frame(self, camera: Optional[str] = None) -> Optional[Frame]:
        """The next photo from ``camera`` (default: the search camera); see ``get_frames``."""
        cam = camera or self.camera_id
        return (await self.get_frames([cam]))[cam]

    async def get_frames(self, cameras: Sequence[str]) -> Dict[str, Optional[Frame]]:
        """Photos from several of the drone's cameras, taken together: one capture step of mission time.

        Lockstep: pause the simulator, ask for every camera's images, let it run exactly one
        capture step (the longest of these cameras'), then receive and record the images while it
        stays paused. Unreal takes a second or more to read back and send a 1920x1440 photo, and
        how long depends on the machine; paused, that costs no mission time. Nor does VIVID 2's own
        work (ground truth, encoding, saving). If a lockstep step fails, photos are fetched with the
        simulator running from then on (machine-dependent, logged once) and only that work is paused.
        """
        cams = self._ordered(cameras)
        if self._team is not None:
            got = await self._team.get_frames(self, cams)  # in the team's next batch
        else:
            async with self._capture_lock:
                got = await self._take(cams)
        return {c: got.get(c) for c in cameras}

    async def _take(self, cams: List[str]) -> Dict[str, Optional[Frame]]:
        """One drone's photos, in lockstep (see ``get_frames``)."""
        from projectairsim.types import ImageType

        if not self.lockstep:
            return await self._running_frames(cams)
        w = self._world
        for attempt in range(1, LOCKSTEP_TRIES + 1):
            try:
                await asyncio.to_thread(self._clock.photo_pause, w)
                t_request = int(await asyncio.to_thread(exact_sim_time, w))
                t_fetched, images = await lockstep_fetch(
                    w, [(self._camera_topic(c), self._types(c)) for c in cams], max(self._step_ns(c) for c in cams),
                    LOCKSTEP_REGISTER_S, LOCKSTEP_TIMEOUT_S + TEAM_REPLY_EXTRA_S * (len(cams) - 1))
                break
            except Exception as e:
                with contextlib.suppress(Exception):
                    await self._resume()
                if attempt < LOCKSTEP_TRIES:
                    self._recorder.log("events", {"t": self.last_t_ns, "kind": "lockstep_retry", "attempt": attempt,
                                                  "error": repr(e)})
                    continue
                self.lockstep = False
                self._recorder.log("events", {"t": self.last_t_ns, "kind": "lockstep_unavailable", "error": repr(e)})
                return await self._running_frames(cams)
        wall0 = time.monotonic()
        out: Dict[str, Optional[Frame]] = {}
        try:
            for c, imgs in zip(cams, images):
                rgb_msg = imgs.get(ImageType.SCENE)
                out[c] = await self._record_frame(imgs, rgb_msg, t_request, t_fetched, wall0, camera=c) if rgb_msg else None
            return out
        finally:
            await self._resume()

    async def _running_frames(self, cams: List[str]) -> Dict[str, Optional[Frame]]:
        """Photos fetched with the simulator running, then recorded paused (after lockstep failed)."""
        from projectairsim.types import ImageType

        t_request = self.sim_time_or_last()
        images = [await asyncio.to_thread(self._cam_drone.get_images, c, self._types(c)) for c in cams]
        paused = await self._pause()
        t_fetched = self.sim_time_or_last()
        wall0 = time.monotonic()
        out: Dict[str, Optional[Frame]] = {}
        try:
            for c, imgs in zip(cams, images):
                rgb_msg = imgs.get(ImageType.SCENE)
                if not rgb_msg:
                    out[c] = None
                    continue
                fid = None
                if self._team is not None:
                    self._team.frame_id += 1
                    fid = self._team.frame_id
                    self._team.frame_owner[fid] = self.drone_id
                out[c] = await self._record_frame(imgs, rgb_msg, t_request, t_fetched, wall0, frame_id=fid, camera=c,
                                                  running=True)
            return out
        finally:
            if paused:
                await self._resume()

    async def _pause(self) -> bool:
        if not self.pause_to_record:
            return False
        try:
            await asyncio.to_thread(self._clock.photo_pause, self._world)
            if self._team is not None:
                self._team.ledger.paused()
            return True
        except Exception as e:  # e.g. a real-time clock, which cannot pause
            self.pause_to_record = False
            self._recorder.log("events", {"t": self.last_t_ns, "kind": "pause_unavailable", "error": repr(e)})
            return False

    async def _resume(self) -> None:
        await asyncio.to_thread(self._clock.photo_resume, self._world)
        if self._team is not None:
            self._team.ledger.resumed()

    async def _record_frame(self, imgs, rgb_msg, t_request: int, t_fetched: int, wall0: float,
                            frame_id: Optional[int] = None, deferred: Optional[list] = None,
                            batch: Optional[int] = None, camera: Optional[str] = None, running: bool = False) -> Frame:
        """Decode, add ground truth, encode and log one photo (the simulator is paused).

        A team batch passes the ``frame_id`` it assigned and a ``deferred`` list, which collects
        the ``frames`` record so the batch can write its records in frame order. Only the search
        camera's photos get ground truth; a navigation camera's are recorded without it.
        ``running``: fetched with the simulator running (lockstep failed); the record says so, because
        such a photo is not taken at its recorded pose and its annotation boxes can be off the target.
        """
        from projectairsim.types import ImageType

        cam = camera or self.camera_id
        info = self._cams.get(cam)
        search = info is None or info.role == SEARCH
        oracle = bool(rgb_msg.get("oracle"))  # the oracle tier: no picture (vivid2.sim.oracle)
        rgb = blank_image(rgb_msg["width"], rgb_msg["height"]) if oracle else _decode(rgb_msg, np.uint8, 3)
        cam_pos = np.array([rgb_msg["pos_x"], rgb_msg["pos_y"], rgb_msg["pos_z"]])
        cam_q = (rgb_msg["rot_w"], rgb_msg["rot_x"], rgb_msg["rot_y"], rgb_msg["rot_z"])
        fov = self._gimbal.fov_deg if search else info.fov_deg
        depth = None
        dmsg = None if oracle else imgs.get(ImageType.DEPTH_PLANAR)
        if dmsg:
            raw = _decode(dmsg, np.uint16, 1)
            if self.depth_scale is None:
                if search and is_nadir(cam_q):
                    self.depth_scale = detect_depth_scale(raw, self.mission.ground_down_m - rgb_msg["pos_z"])
                else:
                    self.depth_scale = detect_depth_scale_rays(raw, cam_pos, cam_q, fov, self.mission.ground_down_m)
                if self.depth_scale is not None:
                    self._recorder.log("events", {"t": int(rgb_msg["time_stamp"]), "kind": "depth_units",
                                                 "metres_per_unit": self.depth_scale})
            if self.depth_scale is not None:  # until then (on the ground) agents fall back to flat-ground rays
                depth = raw.astype(np.float32) * self.depth_scale
                depth[(raw == 0) | (raw >= DEPTH_NO_DATA)] = 0.0  # no data
        vis: Dict[str, Dict[str, Any]] = {}
        smsg = imgs.get(ImageType.SEGMENTATION) if (self._seg_ids and search) else None
        seg = None
        if oracle:  # visible pixels as the oracle tier projected them
            vis = dict(rgb_msg.get("visible") or {}) if search else {}
        elif smsg:
            seg = _decode(smsg, np.uint8, 3)
            # the colour image too: fog does not show in segmentation, only in the object's contrast
            vis = await asyncio.to_thread(visibility, seg, self._seg_ids, self._seg_colours,
                                          rgb if rgb.shape[:2] == seg.shape[:2] else None)
        gt = []
        if search:
            for a in rgb_msg.get("annotations") or []:
                c, s = a["bbox2d"]["center"], a["bbox2d"]["size"]
                v = vis.get(a["object_id"], {})
                gt.append(GTAnnotation(a["object_id"], (c["x"] - s["x"] / 2, c["y"] - s["y"] / 2, c["x"] + s["x"] / 2, c["y"] + s["y"] / 2),
                                       v.get("visible_px"), tuple(v["bbox_vis"]) if v.get("bbox_vis") else None,
                                       v.get("contrast")))
            annotated = {g.object_id for g in gt}
            for oid, v in vis.items():  # seen in segmentation but outside the annotation's frustum test
                if oid in self._target_ids and oid not in annotated and v["visible_px"]:
                    gt.append(GTAnnotation(oid, tuple(v["bbox_vis"]), v["visible_px"], tuple(v["bbox_vis"]), v.get("contrast")))
        distractors_seen, fires_seen = split_seen(vis, self._target_ids, self._fire_ids, self._clue_ids)
        clues_seen = seen_of(vis, self._clue_ids) if self._clue_ids else {}
        if frame_id is None:
            self._clock.frame_id += 1
            frame_id = self._clock.frame_id
        self._clock.frames_by_camera[cam] = self._clock.frames_by_camera.get(cam, 0) + 1
        gimbal = self._gimbal.record() if search and not self._gimbal.is_default() else None
        # encoded once at camera resolution; what a VLM is sent is derived from these bytes (vlm_views)
        jpeg = None if oracle else await asyncio.to_thread(encode_jpeg_bytes, rgb, FRAME_JPEG_MAX_SIDE)
        frame = Frame(t_ns=int(rgb_msg["time_stamp"]), frame_id=frame_id, rgb=rgb, depth=depth, cam_pos=cam_pos,
                      cam_q=cam_q, fov_deg=fov, gt=gt, jpeg=jpeg, camera=cam, gimbal=gimbal)
        bank: Dict[str, Any] = {}
        if self._frame_bank != "off" and not oracle:
            bank = await asyncio.to_thread(write_bank_files, self._recorder.run_dir, frame.frame_id, jpeg,
                                           depth if self._frame_bank == "rgbd" else None)
        record = {
            "t": frame.t_ns, "frame_id": frame.frame_id, "camera": cam,
            **({"drone": self.drone_id, "batch": batch} if self._team is not None else {}),
            "cam_pos": frame.cam_pos, "cam_q": list(frame.cam_q),
            "width": frame.width, "height": frame.height, "fov_deg": frame.fov_deg,
            **({"gimbal": gimbal} if gimbal else {}),
            **({"gt": [_gt_record(g) for g in gt]} if search else {}), **bank,
            **({"distractors_visible": distractors_seen} if distractors_seen else {}),
            **({"fires_visible": fires_seen} if fires_seen else {}),
            **({"clues_visible": clues_seen} if clues_seen else {}),
            # mission time the frame took (one capture step in lockstep), and VIVID 2's work on it (paused)
            "capture_s": round(max(0, t_fetched - t_request) / 1e9, 3),
            "record_wall_s": round(time.monotonic() - wall0, 3),
            **({"running": True} if running else {}),
        }
        if deferred is not None:
            deferred.append((frame.frame_id, record))
        else:
            self._recorder.log("frames", record)
        if self._viewer is not None and not oracle:
            extra = f"t {self.elapsed_s():.0f} s  height {self.mission.ground_down_m - frame.cam_pos[2]:.0f} m"
            if not search:
                self._viewer.show_frame(frame, extra=f"{self.drone_id}  {cam}  {extra}", camera=cam)
            elif self._team is not None:
                self._viewer.show_frame(frame, seg=seg, extra=f"{self.drone_id}  {extra}", drone=self.drone_id)
            else:
                self._viewer.show_frame(frame, seg=seg, extra=extra)
        if search:
            self._search_frames.add(frame.frame_id)
        if not self._gt_to_stack:
            frame.gt = []
        elif search and self._damage is not None:  # the oracle's view of the damage (docs/rules.md)
            frame.damage_gt = await asyncio.to_thread(self._damage.observe, frame, clues_seen,
                                                      min_visible_px(frame.width, frame.height), fires_seen)
        if self._preview_topic is not None:
            # The test has started: stop the live preview, so Unreal stops rendering its camera.
            topic, self._preview_topic = self._preview_topic, None
            try:
                await asyncio.to_thread(self._world.client.unsubscribe, topic)
            except Exception:
                pass
        return frame

    async def point_camera(self, tilt_deg: Optional[float] = None, pan_deg: Optional[float] = None,
                           fov_deg: Optional[float] = None) -> Dict[str, float]:
        """Move the search camera's gimbal and zoom; returns where it points (see vivid2.cameras).

        Angles are clamped to the gimbal's limits. The move takes mission time (the drone flies on),
        the same on every machine. The camera only renders its new pose while the simulator runs,
        so in a team the command waits for any photo batch in progress.
        """
        from projectairsim.types import Pose, Quaternion, Vector3

        old = self._gimbal
        new = clamp_gimbal(old, tilt_deg, pan_deg, fov_deg)
        took = slew_time_s(old, new)
        if took == 0.0:
            return new.record()
        info = self._cams[self.camera_id]

        async def send() -> None:
            if (new.tilt_deg, new.pan_deg) != (old.tilt_deg, old.pan_deg):
                p = mount_pose(info.mount_xyz, new.tilt_deg, new.pan_deg)
                pose = Pose({"translation": Vector3(p["translation"]), "rotation": Quaternion(p["rotation"])})
                await asyncio.to_thread(self._cam_drone.set_camera_pose, self.camera_id, pose, True)
            if new.fov_deg != old.fov_deg:  # every image type, so ground truth stays aligned with colour
                for t in self._types(self.camera_id):
                    await asyncio.to_thread(self._cam_drone.set_field_of_view, self.camera_id, int(t), new.fov_deg)

        if self._team is not None:
            async with self._team.command_gate():
                await send()
        else:
            async with self._clock.command():  # never while a model call holds the clock
                await send()
        self._gimbal = new
        self.log("events", {"t": self.sim_time_or_last(), "kind": "gimbal", **new.record(), "move_s": round(took, 3)})
        await self.sleep(took)
        return new.record()

    def pose(self):
        p = self._drone.get_ground_truth_pose()
        return np.asarray(_xyz(p["translation"])), _wxyz(p["rotation"])

    async def sleep(self, seconds: float) -> None:
        if self._team is not None:  # a batch of photos starting just before may wake it early
            await self._team.sleep_until(self.elapsed_s() + seconds, self.should_stop)
            return
        # The simulator runs at about real time between frames, so a wall sleep gets close; then top up.
        target = self.elapsed_s() + seconds
        while not self.should_stop():
            left = target - self.elapsed_s()
            if left <= 0.001:
                return
            await asyncio.sleep(min(left, 1.0))

    async def think(self, fn, *args, **kwargs):
        """Run ``fn``; it costs its own wall time in mission time, whatever the clock did meanwhile.

        The clock may have stood still (a photo, another call's hold) or run slower than real time
        (a weak PC): the mission time still owed is waited out before the answer is returned. Time
        this call itself held the clock for a busy API is not owed (vivid2.vlm.retry). Real-time
        timing depends on the machines by design: nothing is added.
        """
        clock = self._clock
        call = ThinkCall(self.drone_id)
        pauses, running = clock.pauses, not clock.is_paused()
        m0, w0 = self.elapsed_s(), time.monotonic()
        token = HOLD_OWNER.set(call)
        try:
            result = await super().think(fn, *args, **kwargs)
        finally:
            HOLD_OWNER.reset(token)
        w1, m1 = time.monotonic(), self.elapsed_s()
        thought, passed = w1 - w0 - call.held_s(), m1 - m0
        realtime = self._team is not None and self._team.timing_mode == "realtime"
        owed = 0.0 if realtime else max(0.0, thought - passed)
        clock.thought(self.drone_id, thought, passed, owed, unpaused=running and clock.pauses == pauses)
        if self._team is not None:  # for the record: how much of it other drones' photos and holds paused
            st = clock.think_stats[self.drone_id]
            st["paused_s"] = st.get("paused_s", 0.0) + self._team.ledger.overlap(w0, w1, exclude=self.drone_id)
        if owed > 0:
            await self.sleep(owed)
        return result

    def report_target(self, report: TargetReport) -> None:
        if report.frame_id not in self._search_frames:  # scored as a false alarm; flagged live too
            self.log("events", {"t": self.sim_time_or_last(), "kind": "rule_violation", "rule": "uncited_report",
                                "frame_id": report.frame_id})
        self.reports.append(report)
        # "t" is the frame the find was made on; "t_report" when the agent reported it (after thinking)
        record = {"t": report.t_ns, "t_report": self.sim_time_or_last(), "frame_id": report.frame_id,
                  **({"drone": self.drone_id} if self._team is not None else {}),
                  "ned": report.ned, "confidence": report.confidence, "source": report.source, "note": report.note}
        self._recorder.log("reports", record)
        if self._control is not None:
            self._control.report(record, cited=report.frame_id in self._search_frames)
        if self._viewer is not None:
            self._viewer.note("reports", {"frame_id": report.frame_id})

    def report_damage(self, report) -> None:
        if self._damage is None:
            raise RuntimeError("this run has no damage task (mission.damage is None)")
        rec = damage_record(report)
        if report.frame_id not in self._search_frames:  # scored as invalid; flagged live too
            self.log("events", {"t": self.sim_time_or_last(), "kind": "rule_violation", "rule": "uncited_damage_report",
                                "frame_id": report.frame_id})
        self._recorder.log("damage", {"t": int(report.t_ns), "t_report": self.sim_time_or_last(),
                                     **({"drone": self.drone_id} if self._team is not None else {}), **rec})

    def log(self, stream: str, record: Dict[str, Any]) -> None:
        if self._team is not None:
            record = {**record, "drone": self.drone_id}
        self._recorder.log(stream, record)
        if self._viewer is not None and stream in ("detections", "decisions"):
            self._viewer.note(stream, record)

    def save_file(self, name: str, data: bytes) -> Optional[str]:
        rel = agent_file_rel(name, self.drone_id if self._team is not None else "")
        self._recorder.write_bytes(rel, data)
        return rel

    def should_stop(self) -> bool:
        return (self._stop or self._clock.stop or self.elapsed_s() >= self.mission.timeout_s
                or (self._control is not None and self._control.mission_over()))

    def elapsed_s(self) -> float:
        return (self._world.get_sim_time() - self.t0_ns) / 1e9

    def sim_time_or_last(self) -> int:
        """Sim time, or the last one seen if the sim no longer answers."""
        try:
            self.last_t_ns = self._world.get_sim_time()
        except Exception:
            pass
        return self.last_t_ns


def _gt_record(g: GTAnnotation) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"object_id": g.object_id, "bbox": list(g.bbox)}
    if g.visible_px is not None:
        rec["visible_px"] = g.visible_px
        rec["bbox_vis"] = list(g.bbox_vis) if g.bbox_vis else None
    if g.contrast is not None:
        rec["contrast"] = round(g.contrast, 2)
    return rec


def _decode(msg: Dict[str, Any], dtype, channels: int) -> np.ndarray:
    data = msg["data"]
    buf = np.array(data, dtype=np.uint8) if isinstance(data, list) else np.frombuffer(data, dtype=np.uint8)
    arr = buf.view(dtype)
    shape = (msg["height"], msg["width"]) if channels == 1 else (msg["height"], msg["width"], channels)
    return arr.reshape(shape)


async def run_agent(agent: Agent, ctx: MissionContext, hard_s: float,
                    stop_when: Callable[[], bool] = lambda: False, held_s: Callable[[], float] = lambda: 0.0) -> bool:
    """Run the agent; stop it if it overruns ``hard_s`` of mission time or when ``stop_when()`` (the drone
    crashed, or the control team has everyone found). True if it was stopped.

    Mission time, because the simulator is paused while frames are recorded. A wall-clock limit
    (HARD_TIMEOUT_WALL_FACTOR x, extended by the time the clock was held for a busy API: ``held_s``)
    still catches a simulator that stops answering. The agent's own errors are raised.
    """
    task = asyncio.create_task(agent.run(ctx))
    wall_end = time.monotonic() + HARD_TIMEOUT_WALL_FACTOR * hard_s
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=1.0)
            if done:
                task.result()
                return False
            if stop_when() or ctx.elapsed_s() > hard_s or time.monotonic() - held_s() > wall_end:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
                return True
    finally:
        if not task.done():
            task.cancel()


async def _halt(controllers, timeout_s: float = 10.0) -> None:
    """Stop each drone's path in progress before the client disconnects (best effort, bounded)."""
    with contextlib.suppress(Exception):
        await asyncio.wait_for(asyncio.gather(*(c.halt() for c in controllers if hasattr(c, "halt")),
                                              return_exceptions=True), timeout_s)


async def _poll_trajectory(ctx: SimMissionContext, stop: asyncio.Event, watch: Optional[CrashWatch] = None) -> None:
    lock = getattr(ctx._world.client, "request_lock", None) or contextlib.nullcontext()

    def pose_and_time():
        # Back to back under the request lock: a camera fetch slipping in between
        # would skew the timestamp by ~0.5 s and fake a speed spike.
        with lock:
            return ctx._drone.get_ground_truth_pose(), ctx._world.get_sim_time()

    last = None
    while not stop.is_set():
        try:
            p, t = await asyncio.to_thread(pose_and_time)
            ctx.last_t_ns = t
            if last is not None and t <= last:  # paused while a frame is recorded
                await asyncio.sleep(1.0 / TRAJECTORY_HZ)
                continue
            last = t
            ctx._recorder.log("trajectory", {"t": t, "pos": _xyz(p["translation"]), "q": list(_wxyz(p["rotation"]))})
            if watch is not None:
                watch.pose(t, _xyz(p["translation"]), _wxyz(p["rotation"]))
            if ctx._viewer is not None and ctx._viewer.live:
                ctx._viewer.set_progress(ctx.mission.ground_down_m - p["translation"]["z"], (t - ctx.t0_ns) / 1e9)
        except Exception:
            pass
        await asyncio.sleep(1.0 / TRAJECTORY_HZ)


def load_world(client, scene: Dict[str, Any], sim_config_dir: str):
    """Create a projectairsim World for an in-memory scene dict.

    ``World(client)`` without a scene file still issues a request against the
    default scene topic, which fails if another scene is loaded; so build the
    object bare, load our scene, then do the rest of World's init against it.
    """
    from projectairsim import World

    world = World.__new__(World)
    world.client = client
    world.sim_config_path = sim_config_dir
    world.sim_instance_idx = -1
    world.sim_config = None
    world.home_geo_point = None
    world.load_scene(scene, delay_after_load_sec=2)
    world.import_ned_trajectory("null_trajectory", [0, 1], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0])
    return world


def capture_warning(log: RunLog) -> Optional[str]:
    """Why a run's photos are not all trustworthy, or None: lockstep was lost and later photos were
    fetched with the simulator running, so their recorded poses and annotation boxes can be metres off
    (the segmentation box stays on the target). Such a run should be re-run."""
    if (log.meta.get("frame_timing") or {}).get("lockstep") is not False:
        return None
    lost = next((e["t"] for e in log["events"] if e.get("kind") == "lockstep_unavailable"), None)
    # "running" is recorded since 2026-12-10; before, a team photo outside a batch after the loss was one
    later = [f for f in log["frames"] if f.get("running") or (log.meta.get("team") and f.get("batch") is None
                                                               and lost is not None and f["t"] >= lost)]
    at = f" at t={(lost - log.meta.get('t0_ns', 0)) / 1e9:.0f} s" if lost is not None else ""
    return (f"lockstep lost{at}: {len(later)} of {len(log['frames'])} photos fetched with the simulator running "
            "(poses and annotation boxes of moving photos can be metres off); re-run")


def score_run_dir(run_dir: Path, weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """(Re)compute metrics and scores for a recorded run; writes result.json.

    Without explicit ``weights``, the campaign weights stored in meta.json are used.
    """
    log = RunLog.load(run_dir)
    if log.meta.get("mode") == "open_loop":
        return _score_open_loop(run_dir, log)
    if weights is None:
        weights = campaign_weights(log.meta.get("weights"))
    m = vmetrics.compute_all(log)
    scores = layer_scores(m)
    scores["overall"] = overall_score({k: v for k, v in scores.items()}, m["safety"]["collisions"], weights,
                                      found_share(m))
    meta = log.meta
    _, violations = rule_check(log)
    if m.get("damage"):  # damage reports break their own rules (vivid2.metrics.damage)
        violations = violations + m["damage"]["violations"]
    result = {
        "run_id": meta["run_id"], "scenario_id": meta["scenario_id"], "agent": meta["agent"]["agent"],
        "agent_config": meta["agent"], "seed": meta["seed"], "params": meta["params"],
        "scoring_version": SCORING_VERSION, "metrics": m, "scores": scores, "reasoning_summary": m.get("reasoning"),
        **({"team": {"mode": meta["team"].get("mode"), "size": meta["team"].get("size")}} if meta.get("team") else {}),
        # rankable (not the reference oracle), and broken search rules (docs/rules.md)
        "eligible": rules_eligible(meta),
        **({"rule_violations": violations} if rules_active(meta) else {}),
        **({"capture_warning": w} if (w := capture_warning(log)) else {}),
    }
    with open(Path(run_dir) / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return result


def _score_open_loop(run_dir: Path, log: RunLog) -> Dict[str, Any]:
    """Open-loop runs (saved frames replayed through a reasoner) score the reasoning layer only."""
    r = vmetrics.reasoning_metrics(log)
    score = reasoning_score(r)
    meta = log.meta
    result = {
        "mode": "open_loop", "scoring_version": SCORING_VERSION, "run_id": meta["run_id"], "scenario_id": meta["scenario_id"],
        "agent": meta["agent"]["agent"], "agent_config": meta["agent"], "seed": meta["seed"], "params": meta["params"],
        "source_run": meta.get("source_run"), "metrics": {"reasoning": r},
        "scores": {"reasoning": score, "overall": score}, "reasoning_summary": r,
    }
    with open(Path(run_dir) / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return result


async def execute_run(
    client,
    run: Run,
    agent_factory: Callable[[Run], Agent],
    sim_config_dir: str,
    out_dir: Path,
    weights: Optional[Dict[str, float]] = None,
    airsim_root: Optional[str] = None,
    agent: Optional[Agent] = None,
    frame_bank: str = "off",
    viewer=None,
    render=None,
    timing: str = "lockstep",
) -> Dict[str, Any]:
    from projectairsim import Drone

    agent = agent or agent_factory(run)
    if run.fleet_size > 1 or not isinstance(agent, Agent):
        if isinstance(agent, Agent):
            raise ValueError(f"{run.run_id} flies a team of {run.fleet_size}: it needs a team agent "
                             "(vivid2 run --team central|dist)")
        return await execute_team_run(client, run, agent, sim_config_dir, out_dir, weights, airsim_root,
                                      frame_bank, viewer, render=render, timing=timing)
    if render is not None:
        raise ValueError(f"{run.run_id}: a render split flies team runs only (add --team central or --team dist)")
    if timing != "lockstep":
        raise ValueError(f"{run.run_id}: real-time timing flies team runs only (add --team central or --team dist)")
    if viewer is not None:
        viewer.start_run(f"{run.run_id}  {agent.name}")
    run_dir = Path(out_dir) / agent.name / run.run_id
    terrain, terrain_meta = load_for_run(sim_config_dir, run.spec)
    dmg = damage_setup(run, sim_config_dir, terrain)
    targets = run.resolved_targets(terrain, dmg["surface"])
    distractors = run.resolved_distractors(terrain)
    fires = run.resolved_fires(terrain)
    aircraft = run.resolved_aircraft(terrain)
    clues = dmg["clues"]
    start_ned = run.resolved_start(terrain)
    sc = run.spec["scene"]
    scene = build_scene(run, sim_config_dir, targets, distractors, start_ned, fires=fires, clues=clues, aircraft=aircraft)
    cam = camera_settings(scene, sc.get("camera", "Payload"), sc.get("drone_name", "Drone1"))

    try:
        world = load_world(client, scene, sim_config_dir)
    except Exception as e:
        raise PreflightError(
            f"loading the scene failed ({e!r}). Check that map {sc.get('map', '?')!r} is open and that it has "
            f"the assets {sorted({t['asset'] for t in targets + fires + clues + aircraft})}."
        ) from e
    preflight = run_preflight(world, run.spec, targets + distractors + fires + clues + aircraft)  # raises PreflightError before anything is recorded
    seg_ids: Dict[str, int] = {}
    if captures(scene, sc.get("camera", "Payload"), 3, sc.get("drone_name", "Drone1")):
        try:
            seg_ids = assign_ids(world, targets, distractors, fires, clues)
        except SegmentationError as e:
            raise PreflightError(str(e)) from e

    rec = Recorder(run_dir)
    drone = Drone(client, world, sc.get("drone_name", "Drone1"))
    watch = CrashWatch([start_ned], terrain, rec.log, took_off=lambda _: getattr(controller, "took_off", True))
    control = ControlStation.for_run(run.spec, targets, dmg["task"] is not None, rec.log)

    def on_collision(_, msg):
        record = {"t": msg.get("time_stamp"), "object_name": msg.get("object_name"), "impact_point": msg.get("impact_point")}
        rec.log("collisions", record)
        watch.collision(record)

    client.subscribe(drone.robot_info["collision_info"], on_collision)
    apply_environment(world, run.spec.get("environment", {}))
    preview = None
    if viewer is not None:
        sensors = getattr(drone, "sensors", {})
        chase = sensors.get("Chase", {}).get("scene_camera")
        if chase:
            client.subscribe(chase, viewer.chase_callback())
        # Live preview of the payload view until the first scored frame (see vivid2.viewer).
        preview = sensors.get(PREVIEW_CAMERA, {}).get("scene_camera")
        if preview:
            client.subscribe(preview, viewer.preview_callback())
        else:
            viewer.no_preview()
        viewer.set_phase("on the ground, settling camera exposure (this camera sees nothing until takeoff)")
    payload_cam = sc.get("camera", "Payload")
    infos = camera_infos(robot_config(scene, sc.get("drone_name", "Drone1")), payload_cam)
    # Before the mission clock starts. Every camera warms up lifted to the survey height, looking at the
    # forest the survey will see (on the ground the payload camera sits centimetres above the terrain).
    lift = float(run.spec["search_area"]["altitude_m"])
    views = {c: {"pose": lifted_pose(camera_config(scene, c, sc.get("drone_name", "Drone1")), lift), "lift_m": lift}
             for c in infos}
    exposure = await settle_exposure(drone, list(infos), views)

    controller = AirSimController(drone, world.get_sim_time, rec.log)
    ctx = SimMissionContext(run, world, drone, payload_cam, rec, controller, cam["fov-degrees"], frame_bank,
                            seg_ids=seg_ids, target_ids=[t["id"] for t in targets], start_ned=start_ned,
                            terrain=terrain, viewer=viewer, fire_ids=[f["id"] for f in fires],
                            camera={"width": int(cam["width"]), "height": int(cam["height"]),
                                    "fov_deg": float(cam["fov-degrees"])}, cameras=infos,
                            ground_truth_to_stack=uses_ground_truth(agent), clue_ids=[c["id"] for c in clues],
                            damage=dmg["task"], dut_terrain=dmg["pre"])
    ctx._preview_topic = preview
    ctx.capture_step_ns = infos[payload_cam].capture_step_ns
    ctx._control = control
    if viewer is not None:
        viewer.set_phase("mission clock started: taking off and climbing")
    meta = {
        "run_id": run.run_id, "scenario_id": run.scenario_id, "seed": run.seed, "params": run.params,
        "mission": run.spec["mission"], "agent": agent.describe(), "targets": targets,
        "search_area": run.spec["search_area"], "limits": run.spec["limits"], "success": run.spec.get("success", {}),
        "control_link": control.link,  # the rules the run is scored by (vivid2.control); absent in older runs
        "start_ned": start_ned, "terrain": terrain_meta, "t0_ns": ctx.t0_ns, "wall_start": datetime.now().isoformat(),
        "projectairsim_commit": projectairsim_commit(airsim_root), "scenario_source": run.source,
        "unreal": unreal_status(), "host": host_info(), "sim_address": getattr(client, "address", None),
        "weights": weights or {},
        "config_hash": run_config_hash(run, agent.describe()),
        "map": sc.get("map"), "preflight": preflight,
        "mission_spec": ctx.mission.record(),  # what the DUT was told; open-loop evaluation reuses it
        "distractors": distractors, **({"fires": fires} if fires else {}),
        **({"aircraft": aircraft} if aircraft else {}), "segmentation_ids": seg_ids,
        **damage_meta(dmg),
        # 2: ground truth carries per-target visible pixels; 3: and contrast in the colour image (fog)
        "gt_version": 3 if seg_ids else 1,
        "sim_version": SIM_VERSION, "exposure": exposure,
        "cameras": {c: i.spec() for c, i in infos.items()},
        "rules": rules_record(agent),
        "frame_bank": {"mode": frame_bank, "jpeg_quality": JPEG_QUALITY, "jpeg_max_side": FRAME_JPEG_MAX_SIDE,
                       "depth": "uint16 mm, half resolution, 0 = no data"},
    }
    rec.write_json("meta.json", meta)

    stop = asyncio.Event()
    poller = asyncio.create_task(_poll_trajectory(ctx, stop, watch))
    end_reason = "completed"
    api = RunClockHold(world, ctx._clock, rec)  # a busy API is waited out with the clock held
    try:
        with clock_hold(api):
            stopped = await run_agent(agent, ctx, run.spec["limits"]["timeout_s"] * 2 + RTL_GRACE_S,
                                      stop_when=lambda: watch.crashed() or control.mission_over(),
                                      held_s=ctx._clock.held_wall_s)
        if stopped:
            end_reason = "hard_timeout"
        elif ctx.elapsed_s() >= ctx.mission.timeout_s:
            end_reason = "timeout"
        end_reason = watch.end_reason() or control.end_reason() or end_reason
    except Exception as e:
        end_reason = "error"
        rec.log("events", {"t": ctx.sim_time_or_last(), "kind": "error", "error": repr(e), "trace": traceback.format_exc()})
    finally:
        await _halt([controller])  # a mission over mid-survey leaves the drone's path running
        stop.set()
        await poller
        client.unsubscribe_all()  # before closing the recorder, so no late callback writes to it
        meta.update({"end_ns": ctx.sim_time_or_last(), "end_reason": end_reason, "wall_end": datetime.now().isoformat(),
                     "depth_metres_per_unit": ctx.depth_scale, "api": api.record(),
                     "think": ctx._clock.think_record(),
                     # lockstep stays True unless a frame failed (see the lockstep_unavailable event)
                     "frame_timing": {"lockstep": ctx.lockstep, "capture_step_s": ctx.capture_step_ns / 1e9,
                                      "pause_to_record": ctx.pause_to_record,
                                      "capture_steps_s": {c: i.capture_step_ns / 1e9 for c, i in infos.items()},
                                      "frames_by_camera": dict(ctx._clock.frames_by_camera)}})
        rec.write_json("meta.json", meta)
        rec.close()
    return score_run_dir(run_dir, weights)


async def execute_team_run(client, run: Run, agent, sim_config_dir: str, out_dir: Path,
                           weights: Optional[Dict[str, float]] = None, airsim_root: Optional[str] = None,
                           frame_bank: str = "off", viewer=None, render=None, timing: str = "lockstep") -> Dict[str, Any]:
    """A run with a team of drones: a FleetAgent (central) or a DistributedTeam (one agent per drone).

    Like ``execute_run``, plus: one drone per launch pad, photos taken in shared lockstep batches
    (``vivid2.team_runtime``), and every record tagged with its ``drone``.

    ``render`` (a connected ``vivid2.sim.cluster.RenderSplit``): ``client`` is the physics
    authority, where the drones fly without cameras, and every photo comes from the render workers
    (docs/swarm.md). ``timing``: ``lockstep`` (photos pause the clock) or ``realtime`` (nothing
    pauses; a split relays the drones' poses to its workers all along).
    """
    from projectairsim import Drone

    from vivid2.sim.cluster import RenderSplitError, authority_scene, hooks_info, render_hash
    from vivid2.sim.oracle import OracleTier, sensor_tier
    from vivid2.sim.swarm_flight import (FlightHub, SwarmController, SwarmFlightError, check_hooks, flight_mode,
                                         swarm_flight_scene)

    if not isinstance(agent, (FleetAgent, DistributedTeam)):
        raise TypeError(f"a team run needs a FleetAgent or a DistributedTeam, not {type(agent).__name__}")
    if viewer is not None:
        viewer.start_run(f"{run.run_id}  {agent.name}")
    run_dir = Path(out_dir) / agent.name / run.run_id
    terrain, terrain_meta = load_for_run(sim_config_dir, run.spec)
    dmg = damage_setup(run, sim_config_dir, terrain)
    targets = run.resolved_targets(terrain, dmg["surface"])
    distractors = run.resolved_distractors(terrain)
    fires = run.resolved_fires(terrain)
    aircraft = run.resolved_aircraft(terrain)
    clues = dmg["clues"]
    centre = run.resolved_start(terrain)  # the pads sit around it; the team's height datum
    fleet = run.resolved_fleet(terrain)
    ids = [d["id"] for d in fleet]
    if isinstance(agent, DistributedTeam) and len(agent.agents) != len(fleet):
        raise ValueError(f"{agent.name}: {len(agent.agents)} agents for a team of {len(fleet)}")
    # the oracle sensor tier renders no photos: for agents that read ground truth only (vivid2.sim.oracle)
    tier = sensor_tier(run.spec)
    if tier == "oracle" and not uses_ground_truth(agent):
        raise PreflightError(f"swarm.sensor_tier oracle takes no pictures, so only an agent that reads ground truth "
                             f"(docs/rules.md) can fly it, not {agent.name}")
    if tier == "oracle" and render is not None:
        raise PreflightError("swarm.sensor_tier oracle renders nothing: run it without a render split")
    sc = run.spec["scene"]
    camera_id = sc.get("camera", "Payload")
    scene = build_scene(run, sim_config_dir, targets, distractors, centre, fleet=fleet, fires=fires, clues=clues,
                        aircraft=aircraft)
    # big fleets fly with swarm flight (SwarmFly): stock moves hold the sim server's few request threads
    flight = flight_mode(run.spec, len(fleet))
    if flight == "swarm":
        scene = swarm_flight_scene(scene)
    cam = camera_settings(scene, camera_id, ids[0])
    infos = {i: camera_infos(robot_config(scene, i), camera_id) for i in ids}

    try:
        world = load_world(client, authority_scene(scene) if render is not None else scene, sim_config_dir)
        if render is not None:
            # each drone's pixels per batch, to share the drones out among the workers
            costs = {i: float(sum(c.width * c.height * max(1, len(c.types)) for c in infos[i].values())) for i in ids}
            render.load(scene, sim_config_dir, costs, load_world)
    except RenderSplitError as e:
        raise PreflightError(str(e)) from e
    except Exception as e:
        raise PreflightError(
            f"loading the scene failed ({e!r}). Check that map {sc.get('map', '?')!r} is open and that it has "
            f"the assets {sorted({t['asset'] for t in targets + fires + clues + aircraft})}."
        ) from e
    # a team's agents read the clock constantly: one request per CLOCK_MAX_AGE_S serves them all
    SimClock.install(world)
    if flight == "swarm":
        try:
            check_hooks(hooks_info(world))
        except SwarmFlightError as e:
            raise PreflightError(str(e)) from e
    spawned = targets + distractors + fires + clues + aircraft
    preflight = run_preflight(world, run.spec, spawned)
    # the worlds whose cameras take the photos: the authority's, or the render workers'
    camera_worlds = list(render.worlds.values()) if render is not None else [world]
    if render is not None:
        for w in camera_worlds:
            run_preflight(w, run.spec, spawned)
    seg_ids: Dict[str, int] = {}
    if captures(scene, camera_id, 3, ids[0]) and tier != "oracle":
        try:
            got = [assign_ids(w, targets, distractors, fires, clues) for w in camera_worlds]
        except SegmentationError as e:
            raise PreflightError(str(e)) from e
        if any(g != got[0] for g in got[1:]):
            raise PreflightError("the render workers gave the targets different segmentation IDs")
        seg_ids = got[0]

    rec = Recorder(run_dir)
    drones = {i: Drone(client, world, i) for i in ids}
    # Any drone's crash ends the team's mission.
    watch = CrashWatch([d["ned"] for d in fleet], terrain, rec.log,
                       took_off=lambda i: getattr(ctxs[i].controller, "took_off", True))
    control = ControlStation.for_run(run.spec, targets, dmg["task"] is not None, rec.log)  # one for the team
    # each drone's cameras: on the drone, or on its puppet on its render worker
    cam_drones = ({i: Drone(render.client_of(i), render.world_of(i), i) for i in ids}
                  if render is not None else drones)
    for name, drone in drones.items():
        def on_collision(_, msg, name=name):  # the name bound now: each drone's own callback
            other = msg.get("object_name")
            record = {"t": msg.get("time_stamp"), "object_name": other, "impact_point": msg.get("impact_point"),
                      "drone": name, **({"other_drone": other} if other in drones else {})}
            rec.log("collisions", record)
            watch.collision(record)
        client.subscribe(drone.robot_info["collision_info"], on_collision)
    for w in [world] + (camera_worlds if render is not None else []):
        apply_environment(w, run.spec.get("environment", {}))
    lead = cam_drones[ids[0]]
    preview = None
    if viewer is not None:  # the live view follows the first drone
        sensors = getattr(lead, "sensors", {})
        chase = sensors.get("Chase", {}).get("scene_camera")
        if chase:
            lead.client.subscribe(chase, viewer.chase_callback())
        preview = sensors.get(PREVIEW_CAMERA, {}).get("scene_camera")
        if preview:
            lead.client.subscribe(preview, viewer.preview_callback())
        else:
            viewer.no_preview()
        viewer.set_phase(f"team of {len(ids)} on the ground, settling camera exposure")
    lift = float(run.spec["search_area"]["altitude_m"])
    exposure = {}
    for i in (ids if tier != "oracle" else []):  # one drone at a time: synchronous requests take turns anyway
        views = {c: {"pose": lifted_pose(camera_config(scene, c, i), lift), "lift_m": lift} for c in infos[i]}
        exposure[i] = await settle_exposure(cam_drones[i], list(infos[i]), views)

    n = len(ids)
    if render is not None and timing == "realtime":
        try:  # from now on the workers' puppets follow the authority's drones
            render.start_relay(world.parent_topic)
        except RenderSplitError as e:
            raise PreflightError(str(e)) from e
    team = TeamRuntime(world, rec, ids, register_s=LOCKSTEP_REGISTER_S, reply_timeout_s=LOCKSTEP_TIMEOUT_S,
                       reply_extra_s=TEAM_REPLY_EXTRA_S, render=render, timing=timing)
    team.capture_step_ns = infos[ids[0]][camera_id].capture_step_ns
    team_info = [{"id": d["id"], "start_ned": list(d["ned"])} for d in fleet]
    hub = FlightHub(world) if flight == "swarm" else None
    mode = agent.team_mode
    camera = {"width": int(cam["width"]), "height": int(cam["height"]), "fov_deg": float(cam["fov-degrees"])}
    ctxs: Dict[str, SimMissionContext] = {}
    for k, d in enumerate(fleet):
        name = d["id"]
        tagged = (lambda stream, record, name=name: rec.log(stream, {**record, "drone": name}))
        if hub is not None:
            controller = SwarmController(hub, drones[name], world.get_sim_time, tagged,
                                         should_stop=lambda: bool(getattr(team, "stop", False)))
        else:
            controller = AirSimController(drones[name], world.get_sim_time, tagged)
        ctx = SimMissionContext(run, world, drones[name], camera_id, rec, controller, cam["fov-degrees"], frame_bank,
                                seg_ids=seg_ids, target_ids=[t["id"] for t in targets], start_ned=d["ned"],
                                terrain=terrain, viewer=viewer, camera=camera, drone_id=name,
                                team=team, datum_ned=centre, team_info=team_info, team_mode=mode,
                                fire_ids=[f["id"] for f in fires], cameras=infos[name],
                                ground_truth_to_stack=uses_ground_truth(agent), clue_ids=[c["id"] for c in clues],
                                damage=dmg["task"], dut_terrain=dmg["pre"], camera_drone=cam_drones[name])
        ctx._control = control
        ctxs[name] = ctx
    ctxs[ids[0]]._preview_topic = preview
    if tier == "oracle":
        by_topic = {c._camera_topic(k): (c, k) for c in ctxs.values() for k in infos[c.drone_id]}

        def oracle_poses(which):
            if hub is not None:  # every drone's pose in one request
                snap = hub.snapshot()
                return snap.get("time_ns"), {i: hub.poses[i] for i in which if i in hub.poses}
            return None, {i: (lambda p: (_xyz(p["translation"]), _wxyz(p["rotation"])))(
                drones[i].get_ground_truth_pose()) for i in which}

        team.oracle = OracleTier(targets, terrain, lambda topic: by_topic[topic][0].oracle_camera(by_topic[topic][1]),
                                 oracle_poses)
    team_mission = mission_spec(run, centre, terrain, camera, datum_ned=centre, team=team_info, team_mode=mode,
                                cameras={c: i.spec() for c, i in infos[ids[0]].items()},
                                damage=dmg["task"].mission_view(dmg["pre"] is not None) if dmg["task"] else None,
                                dut_terrain=dmg["pre"])
    if viewer is not None:
        viewer.set_phase("mission clock started: taking off and climbing")
    meta = {
        "run_id": run.run_id, "scenario_id": run.scenario_id, "seed": run.seed, "params": run.params,
        "mission": run.spec["mission"], "agent": agent.describe(), "targets": targets,
        "search_area": run.spec["search_area"], "limits": run.spec["limits"], "success": run.spec.get("success", {}),
        "start_ned": list(fleet[0]["ned"]),  # the first drone's pad, for tools that read one start
        "fleet": [{"id": d["id"], "start_ned": list(d["ned"]), "yaw_deg": d["yaw_deg"]} for d in fleet],
        "team": {"mode": mode, "size": n, "centre_ned": list(centre)},
        "control_link": control.link,
        "comms": run.spec.get("comms"),
        "terrain": terrain_meta, "t0_ns": team.t0_ns, "wall_start": datetime.now().isoformat(),
        "projectairsim_commit": projectairsim_commit(airsim_root), "scenario_source": run.source,
        "unreal": unreal_status(), "host": host_info(), "sim_address": getattr(client, "address", None),
        "weights": weights or {},
        "config_hash": run_config_hash(run, agent.describe(), flight_hash(
            render_hash(render.spec if render is not None else None, timing), flight)),
        "map": sc.get("map"), "preflight": preflight, "timing": timing, "flight": flight,
        **({"sensor_tier": tier} if tier != "render" else {}),
        **({"render": render.record()} if render is not None else {}),
        "mission_spec": team_mission.record(),
        "distractors": distractors, **({"fires": fires} if fires else {}),
        **({"aircraft": aircraft} if aircraft else {}), "segmentation_ids": seg_ids,
        **damage_meta(dmg),
        "gt_version": 3 if seg_ids else (2 if tier == "oracle" else 1),  # oracle: pixels, no contrast
        "sim_version": SIM_VERSION, "fleet_version": FLEET_VERSION, "exposure": exposure,
        "cameras": {c: i.spec() for c, i in infos[ids[0]].items()},
        "rules": rules_record(agent, tier),
        "frame_bank": {"mode": frame_bank, "jpeg_quality": JPEG_QUALITY, "jpeg_max_side": FRAME_JPEG_MAX_SIDE,
                       "depth": "uint16 mm, half resolution, 0 = no data"},
    }
    rec.write_json("meta.json", meta)

    lead_ctx = ctxs[ids[0]]
    if isinstance(agent, FleetAgent):
        named = {"team": agent.run(SimFleetContext(team_mission, ctxs, team))}
    else:
        # The drones share only what they send over the scenario's radio.
        profile = RadioProfile.from_spec(run.spec.get("comms"))

        def position(i):
            return team.last_pos.get(i) if i in team.last_pos else ctxs[i].pose()[0]

        radio = Radio(profile, ids, clock=lead_ctx.elapsed_s, t_ns=lead_ctx.sim_time_or_last, position=position,
                      log=rec.log, seed=run.seed)
        for i, c in ctxs.items():
            c.radio = radio.port(i, c.sleep)
        meta["comms"] = profile.record()
        rec.write_json("meta.json", meta)
        named = {i: a.run(ctxs[i]) for i, a in zip(ids, agent.agents)}
    stop = asyncio.Event()
    poller = asyncio.create_task(_poll_swarm_trajectory(team, hub, ctxs, stop, watch) if hub is not None
                                 else _poll_team_trajectory(team, ctxs, stop, watch))
    end_reason = "completed"
    api = RunClockHold(team.world, team, rec, team.ledger)  # a busy API is waited out with the clock held
    try:
        with clock_hold(api):
            stopped = await run_tasks(named, lead_ctx.elapsed_s, run.spec["limits"]["timeout_s"] * 2 + RTL_GRACE_S,
                                      HARD_TIMEOUT_WALL_FACTOR, stop_when=lambda: watch.crashed() or control.mission_over(),
                                      held_s=team.held_wall_s)
        if stopped:
            end_reason = "hard_timeout"
        elif lead_ctx.elapsed_s() >= lead_ctx.mission.timeout_s:
            end_reason = "timeout"
        end_reason = watch.end_reason() or control.end_reason() or end_reason
    except Exception as e:
        end_reason = "error"
        who = e.who if isinstance(e, TeamAgentError) else None
        err = e.error if isinstance(e, TeamAgentError) else e
        rec.log("events", {"t": lead_ctx.sim_time_or_last(), "kind": "error", "error": repr(err),
                           **({"drone": who} if who and who in ctxs else {}), "trace": traceback.format_exc()})
    finally:
        team.stop = True
        await _halt([c.controller for c in ctxs.values()])
        stop.set()
        await poller
        if render is not None:
            render.stop_relay()
        client.unsubscribe_all()
        if render is not None:
            for c in render.clients.values():
                with contextlib.suppress(Exception):
                    c.unsubscribe_all()
        meta.update({"end_ns": lead_ctx.sim_time_or_last(), "end_reason": end_reason,
                     "wall_end": datetime.now().isoformat(), "depth_metres_per_unit": team.depth_scale,
                     "frame_timing": team.timing(), "api": api.record(),
                     "think": team.think_record()})
        rec.write_json("meta.json", meta)
        rec.close()
    return score_run_dir(run_dir, weights)


async def _poll_team_trajectory(team: TeamRuntime, ctxs: Dict[str, "SimMissionContext"], stop: asyncio.Event,
                                watch: Optional[CrashWatch] = None) -> None:
    """Every drone's pose at one sim time, 10 Hz (one ``trajectory`` record per drone)."""
    world = team.world
    lock = getattr(world.client, "request_lock", None) or contextlib.nullcontext()
    lead = next(iter(ctxs.values()))

    def poses_and_time():
        with lock:
            return [(i, c._drone.get_ground_truth_pose()) for i, c in ctxs.items()], world.get_sim_time()

    last = None
    while not stop.is_set():
        try:
            poses, t = await asyncio.to_thread(poses_and_time)
            team.last_t_ns = t
            if last is not None and t <= last:  # paused while photos are recorded
                await asyncio.sleep(1.0 / TRAJECTORY_HZ)
                continue
            last = t
            for i, p in poses:
                team.recorder.log("trajectory", {"t": t, "pos": _xyz(p["translation"]), "q": list(_wxyz(p["rotation"])),
                                                 "drone": i})
                team.last_pos[i] = _xyz(p["translation"])
                if watch is not None:
                    watch.pose(t, _xyz(p["translation"]), _wxyz(p["rotation"]), drone=i)
            if lead._viewer is not None:
                lead._viewer.set_team_progress({i: lead.mission.ground_down_m - p["translation"]["z"] for i, p in poses},
                                              (t - team.t0_ns) / 1e9)
        except Exception:
            pass
        await asyncio.sleep(1.0 / TRAJECTORY_HZ)


async def _poll_swarm_trajectory(team: TeamRuntime, hub, ctxs: Dict[str, "SimMissionContext"],
                                 stop: asyncio.Event, watch: Optional[CrashWatch] = None) -> None:
    """Swarm flight: every drone's pose from one ``SwarmSnapshot`` (one sim time), 10 Hz.

    The same ``trajectory`` records as ``_poll_team_trajectory`` with one request instead of one per drone;
    the snapshot also tells the drones' controllers how their moves are going (``FlightHub``).
    """
    lead = next(iter(ctxs.values()))
    last = None
    while not stop.is_set():
        try:
            snap = await asyncio.to_thread(hub.snapshot)
            t = int(snap["time_ns"])
            team.last_t_ns = t
            if last is None or t > last:  # not while paused for photos
                last = t
                robots = [r for r in snap["robots"] if r["id"] in ctxs]
                for r in robots:
                    p = [float(v) for v in r["pose"]]
                    team.recorder.log("trajectory", {"t": t, "pos": p[:3], "q": p[3:7], "drone": r["id"]})
                    team.last_pos[r["id"]] = p[:3]
                    if watch is not None:
                        watch.pose(t, p[:3], p[3:7], drone=r["id"])
                if lead._viewer is not None:
                    lead._viewer.set_team_progress({r["id"]: lead.mission.ground_down_m - r["pose"][2] for r in robots},
                                                  (t - team.t0_ns) / 1e9)
        except Exception:
            pass
        await asyncio.sleep(1.0 / TRAJECTORY_HZ)


def order_runs(runs: List[Run]) -> List[Run]:
    """Group runs by Unreal map (then scenario), so a campaign switches maps as rarely as possible."""
    return sorted(runs, key=lambda r: (scenario_map(r.spec) or "", r.scenario_id))


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


async def execute_campaign(
    campaign: Campaign,
    agent_factory: Callable[[Run], Agent],
    out_dir: Path,
    address: str = "127.0.0.1",
    resume: bool = True,
    airsim_root: Optional[str] = None,
    log: Callable[[str], None] = print,
    frame_bank: str = "off",
    view: bool = False,
    render_cluster=None,
    timing: str = "lockstep",
) -> List[Dict[str, Any]]:
    """Every run of ``campaign``. ``render_cluster`` (a ``vivid2.sim.cluster.ClusterSpec``): fly
    team runs on its authority and take their photos on its render workers (``address`` is then
    the authority's). ``timing``: ``lockstep`` or ``realtime`` (team runs only; docs/swarm.md)."""
    out = Path(out_dir) / campaign.name
    sim_cfg = campaign.sim_config_dir
    if not sim_cfg:
        raise ValueError("campaign must set sim_config_dir")
    results = []
    runs = order_runs(campaign.runs())
    blocked_maps: Dict[Optional[str], str] = {}  # map -> why its runs can't start
    viewer = make_viewer(view, log)
    try:
        return await _run_all(runs, campaign, agent_factory, out, sim_cfg, address, resume, airsim_root, log,
                              frame_bank, viewer, results, blocked_maps, render_cluster, timing)
    finally:
        if viewer is not None:
            viewer.close()


async def _run_all(runs, campaign, agent_factory, out, sim_cfg, address, resume, airsim_root, log, frame_bank,
                   viewer, results, blocked_maps, render_cluster=None, timing="lockstep") -> List[Dict[str, Any]]:
    from projectairsim import ProjectAirSimClient

    from vivid2.sim.cluster import RenderSplit, RenderSplitError, render_hash

    split_hash = render_hash(render_cluster, timing)

    for i, run in enumerate(runs, 1):
        map_name = scenario_map(run.spec)
        if map_name in blocked_maps:
            log(f"[{i}/{len(runs)}] {run.run_id} skipped: {blocked_maps[map_name]}")
            continue
        agent = agent_factory(run)
        name = agent.name
        run_dir = out / name / run.run_id
        done = run_dir / "result.json"
        if resume and done.exists():
            prev = _read_json(run_dir / "meta.json")
            if prev.get("config_hash") != run_config_hash(run, agent.describe(), split_hash):
                log(f"[{i}/{len(runs)}] {run.run_id} ({name}) scenario or agent config changed, re-running")
            elif prev.get("end_reason") == "error":
                log(f"[{i}/{len(runs)}] {run.run_id} ({name}) previous attempt errored, re-running")
            else:
                log(f"[{i}/{len(runs)}] {run.run_id} ({name}) already done, skipping")
                results.append(json.loads(done.read_text(encoding="utf-8")))
                continue
        log(f"[{i}/{len(runs)}] {run.run_id} ({name}) params={run.params} seed={run.seed}")
        # A fresh connection per run: Project AirSim disconnects the client when an
        # async task fails, and one bad run must not take the rest of the campaign down.
        node = render_cluster.authority if render_cluster is not None else None
        client = (ProjectAirSimClient(address=node.address, port_topics=node.topics_port,
                                      port_services=node.services_port)
                  if node is not None else ProjectAirSimClient(address=address))
        where = f"{node.address}:{node.topics_port}/{node.services_port} (the authority)" if node else address
        try:
            client.connect()
        except Exception as e:
            log(f"    -> cannot connect to Project AirSim at {where} ({type(e).__name__}): is the simulator "
                "running? In the editor, open the map and press Play (or start the packaged build). Stopping.")
            break
        serialize_requests(client)
        allow_long_async_requests(client)
        render = None
        if render_cluster is not None:
            try:
                render = RenderSplit.connect(render_cluster,
                                             prepare=lambda c: (serialize_requests(c), allow_long_async_requests(c)),
                                             timing=timing)
            except RenderSplitError as e:
                log(f"    -> {e} Stopping.")
                with contextlib.suppress(Exception):
                    client.disconnect()
                break
        try:
            r = await execute_run(client, run, agent_factory, sim_cfg, out, campaign.weights, airsim_root, agent=agent,
                                  frame_bank=frame_bank, viewer=viewer, render=render, timing=timing)
        except PreflightError as e:
            log(f"    -> preflight failed: {e}")
            blocked_maps[map_name] = f"map {map_name!r} failed preflight"
            continue
        except Exception as e:
            log(f"    -> run failed: {e!r}")
            log(traceback.format_exc())
            continue
        finally:
            try:
                client.disconnect()
            except Exception:
                pass
            if render is not None:
                render.disconnect()
        log(f"    -> success={r['metrics']['mission']['success']} end={r['metrics']['mission']['end_reason']} "
            f"overall={r['scores']['overall']:.1f}")
        if r.get("capture_warning"):
            log(f"    !! {r['capture_warning']}")
        results.append(r)
    return results
