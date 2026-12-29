"""DUT stack interfaces.

VIVID 2 scores each layer of a drone AI stack separately, so a stack is
composed of pluggable layers:

    Perception  : Frame -> [Detection]
    Reasoner    : Frame (+ detections, mission brief) -> Assessment   (VLM layer)
    Planner     : MissionSpec -> waypoints; may accept replanning hints
    Controller  : waypoints / setpoints -> flight (simple_flight, PX4, ...)
    VLAPolicy   : Frame + brief -> velocity command (end-to-end alternative)

An Agent wires layers together and drives a mission through a MissionContext
supplied by the runner. Vendors can implement any subset; the reference
implementations live in ``vivid2.stack.reference``.

Teams of drones (``fleet.size`` > 1 in a scenario) run in one of two modes:

    central      a FleetAgent commands every drone through a FleetContext (a ground
                 station that sees every photo)
    distributed  a DistributedTeam runs one ordinary Agent per drone; the drones
                 share information only over ``ctx.radio``
"""
from __future__ import annotations

import abc
import asyncio
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.terrain import TerrainModel


@dataclass
class GTAnnotation:
    object_id: str
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels); sim box, ignores occlusion
    visible_px: Optional[int] = None  # pixels of the object in the segmentation image (None: not measured)
    bbox_vis: Optional[Tuple[float, float, float, float]] = None  # tight box around the visible pixels
    contrast: Optional[float] = None  # CIELAB Delta E against the surrounding ground (low in fog); None: not measured


@dataclass
class Frame:
    t_ns: int
    frame_id: int
    rgb: np.ndarray  # H x W x 3, uint8, BGR as delivered by the sim
    cam_pos: np.ndarray  # NED (m)
    cam_q: Tuple[float, float, float, float]  # w, x, y, z
    fov_deg: float
    depth: Optional[np.ndarray] = None  # H x W planar depth (m)
    # Ground truth, for scoring: empty in the frames a stack gets, unless it is the reference
    # oracle (see docs/rules.md). Never use it in a stack under test.
    gt: List[GTAnnotation] = field(default_factory=list)
    jpeg: Optional[bytes] = None  # the frame as encoded once by the runner, at camera resolution
    # Set by an agent taking a closer look: the pixel of the candidate it came to inspect. A
    # reasoner may then look at a full-resolution crop around it (a digital zoom).
    focus: Optional[Tuple[float, float]] = None
    camera: str = "Payload"  # the camera that took it: the search camera, or a navigation camera ("Front")
    # The search camera's gimbal when it took the photo, if not straight down at full field of view:
    # {"tilt_deg", "pan_deg", "fov_deg"} (see vivid2.cameras). None for navigation cameras.
    gimbal: Optional[Dict[str, float]] = None
    # Damage ground truth this photo shows (vivid2.damage.run.DamageTask.observe), like ``gt``: only
    # in the reference oracle's frames, and only on runs with a damage task.
    damage_gt: Optional[Dict[str, Any]] = None

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])


@dataclass
class Detection:
    label: str
    bbox: Tuple[float, float, float, float]
    score: float

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)


@dataclass
class Assessment:
    """Output of a Reasoner (VLM) for one frame."""

    target_found: bool
    confidence: float = 0.0
    pixel: Optional[Tuple[float, float]] = None
    description: str = ""
    hazards: List[str] = field(default_factory=list)
    next_action: str = "continue"  # continue | inspect | skip_area | return_home
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UsageStats:
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""  # the model that served the reply (may differ from the one requested)
    fallback: bool = False  # True when a server-side refusal fallback answered
    retries: int = 0  # attempts the API failed before this answer (rate limit, overload: vivid2.vlm.retry)
    retry_wait_s: float = 0.0  # wall seconds waited between them, with the mission clock held

    def extras(self) -> Dict[str, Any]:
        """Keys a decision record adds only when they apply (a fallback answered, the API was retried)."""
        out: Dict[str, Any] = {}
        if self.fallback:
            out["fallback"] = True
        if self.retries:
            out.update(retries=self.retries, retry_wait_s=self.retry_wait_s)
        return out


@dataclass
class TargetReport:
    ned: np.ndarray
    confidence: float
    source: str
    frame_id: int
    t_ns: int
    note: str = ""


# -- the damage task (docs/damage.md) ---------------------------------------------------------
# Every damage report cites one of the drone's own recorded search photos (frame_id, t_ns).

@dataclass
class AreaReport:
    """Ground of one area class (``MissionSpec.damage["area_classes"]``) inside a polygon.

    Reports apply in order: ``op`` "add" marks the cells inside, "remove" clears them (a hole).
    """

    area_class: str
    polygon_ne: List[Sequence[float]]
    frame_id: int
    t_ns: int
    op: str = "add"
    confidence: float = 1.0
    note: str = ""


@dataclass
class RoadReport:
    """Whether a known road segment (``MissionSpec.damage["roads"]``) is blocked; the last report counts."""

    segment: str
    blocked: bool
    frame_id: int
    t_ns: int
    confidence: float = 1.0
    note: str = ""


@dataclass
class BuildingReport:
    """A known building's damage grade (none, partial, collapsed); the last report counts."""

    building: str
    grade: str
    frame_id: int
    t_ns: int
    confidence: float = 1.0
    note: str = ""


@dataclass
class ClueReport:
    """A surface clue (a ski, a backpack...) of a kind in ``MissionSpec.damage["clue_kinds"]``."""

    ned: Sequence[float]
    kind: str
    frame_id: int
    t_ns: int
    confidence: float = 1.0
    note: str = ""


@dataclass
class FireReport:
    """A single fire (flames, or smoke rising from burnt ground) of a kind in ``MissionSpec.damage["fire_kinds"]``,
    where it meets the ground."""

    ned: Sequence[float]
    kind: str
    frame_id: int
    t_ns: int
    confidence: float = 1.0
    note: str = ""


DamageReport = Any  # one of AreaReport, RoadReport, BuildingReport, ClueReport, FireReport


def damage_record(report: DamageReport) -> Dict[str, Any]:
    """The ``damage`` stream fields of a report (without the times and the drone)."""
    if isinstance(report, AreaReport):
        body = {"kind": "area", "area_class": report.area_class, "op": report.op,
                "polygon_ne": [[float(v) for v in p[:2]] for p in report.polygon_ne]}
    elif isinstance(report, RoadReport):
        body = {"kind": "road", "segment": report.segment, "blocked": bool(report.blocked)}
    elif isinstance(report, BuildingReport):
        body = {"kind": "building", "building": report.building, "grade": report.grade}
    elif isinstance(report, ClueReport):
        body = {"kind": "clue", "ned": [float(v) for v in report.ned], "clue_kind": report.kind}
    elif isinstance(report, FireReport):
        body = {"kind": "fire", "ned": [float(v) for v in report.ned], "fire_kind": report.kind}
    else:
        raise TypeError(f"not a damage report: {type(report).__name__}")
    return {**body, "frame_id": int(report.frame_id), "confidence": float(report.confidence), "note": report.note}


@dataclass
class MissionSpec:
    """What the DUT is allowed to know about the mission (no ground truth)."""

    mission: str
    brief: str
    search_polygon_ne: List[Sequence[float]]
    altitude_m: float
    ground_down_m: float
    start_ned: Sequence[float]
    max_speed_mps: float
    timeout_s: float
    expected_targets: int
    # The limits the stack is scored on, so it can respect them.
    min_agl_m: float = 0.5
    geofence_margin_m: float = 20.0
    energy_budget_m: Optional[float] = None  # path-length proxy for the battery
    # The payload camera, so a stack can plan before its first frame: {"width": px, "height": px, "fov_deg": deg}.
    camera: Optional[Dict[str, Any]] = None
    # Every camera the stack may use, by id (vivid2.cameras.CameraInfo.spec): the search camera
    # ("role": "search", with its "gimbal" limits) and navigation cameras ("role": "nav").
    cameras: Optional[Dict[str, Dict[str, Any]]] = None
    # Coarse bare-ground terrain, like the public DEM a real crew carries (20 m cells on maps
    # with relief, flat ground otherwise): ``terrain.down_at(n, e)`` is the NED down of the
    # ground. Never the simulator's 1 m model, and no trees.
    terrain: Optional[TerrainModel] = field(default=None, repr=False, compare=False)
    # Teams only (None for one drone). ``start_ned`` is then this drone's own launch pad, while
    # ``ground_down_m`` stays the ground under the centre of the pads, one height datum for all.
    drone_id: Optional[str] = None
    team: Optional[List[Dict[str, Any]]] = None  # every drone's {"id", "start_ned"}: public knowledge
    team_mode: Optional[str] = None  # "central" or "distributed"
    min_separation_m: Optional[float] = None  # drones closer than this (3D) cost safety score
    # No-fly areas (None when the scenario has none): [{"polygon_ne", "ceiling_agl_m"}] or, closed at every
    # height (a hovering helicopter's airspace), [{"polygon_ne", "closed": true}]. Inside a polygon the drone
    # must stay above the ceiling (m above ground), or out of it altogether; see vivid2.hazards.fire.
    no_fly_zones: Optional[List[Dict[str, Any]]] = None
    # The damage task (None without one): {"products", "aoi_ne", and what responders know before the
    # event: "area_classes" {name: about}, "roads" [{id, polyline_ne, width_m, kind}], "buildings"
    # [{id, footprint_ne, height_m, roof, use}], "building_grades", "clue_kinds", "fire_kinds", "terrain"
    # ("pre_event": ``terrain`` is the DEM from before the event)}. Report with ctx.report_damage.
    damage: Optional[Dict[str, Any]] = None
    # "terrain" when ``altitude_m`` is height above the ground under the drone, a terrain-following
    # survey for steep ground (scenario ``search_area.altitude_ref``); None: above the start's ground.
    altitude_ref: Optional[str] = None
    # A link to the control team (scenario ``comms.control_link``, default on; vivid2.control): reports
    # reach it at once, and the mission is over when everyone has been found (the runner then stops the
    # agent) or when the agent returns from ``run()``; no need to fly home. False: no link, the drone must
    # come home and land. None: not said (records from before the link).
    control_link: Optional[bool] = None

    def record(self) -> Dict[str, Any]:
        """JSON-ready fields for meta.json; the terrain is summarised, not copied."""
        out = {f.name: getattr(self, f.name) for f in fields(self)
               if f.name != "terrain" and not (f.name in OPTIONAL_FIELDS and getattr(self, f.name) is None)}
        t = self.terrain
        out["terrain_info"] = None if t is None else {"flat": t.is_flat, "cell_m": None if t.is_flat else t.cell_m,
                                                      "source": t.source}
        return out

    @classmethod
    def from_record(cls, rec: Dict[str, Any]) -> "MissionSpec":
        """Rebuild from ``record()`` output (without the terrain grid)."""
        names = {f.name for f in fields(cls)} - {"terrain"}
        return cls(**{k: v for k, v in rec.items() if k in names})


TEAM_FIELDS = ("drone_id", "team", "team_mode", "min_separation_m")
# Left out of record() when None, so records of runs without them stay as they were.
OPTIONAL_FIELDS = TEAM_FIELDS + ("no_fly_zones", "cameras", "damage", "altitude_ref", "control_link")


class Perception(abc.ABC):
    name = "perception"

    @abc.abstractmethod
    def detect(self, frame: Frame) -> List[Detection]:
        ...


class Reasoner(abc.ABC):
    name = "reasoner"

    @abc.abstractmethod
    def assess(
        self, frame: Frame, detections: List[Detection], mission: MissionSpec
    ) -> Tuple[Assessment, UsageStats]:
        ...


class Planner(abc.ABC):
    name = "planner"

    @abc.abstractmethod
    def plan(self, mission: MissionSpec, camera_fov_deg: float, image_wh: Tuple[int, int]) -> List[List[float]]:
        """Return NED waypoints covering the mission."""


class Controller(abc.ABC):
    name = "controller"

    @abc.abstractmethod
    async def takeoff(self, altitude_down_m: float) -> None: ...

    @abc.abstractmethod
    async def fly_path(self, waypoints: List[List[float]], speed_mps: float, heading: Any = "hold") -> None:
        """Start following the path; must return promptly (non-blocking).

        ``heading``: "hold" (keep the drone's heading), "travel" (face the direction of travel, so a
        forward camera looks where the drone flies) or a heading in degrees (0 north, 90 east).
        """

    @abc.abstractmethod
    async def goto(self, ned: Sequence[float], speed_mps: float, yaw_deg: Optional[float] = None) -> None:
        """Fly to a point; ``yaw_deg`` turns the drone to that heading on the way (None: keep it)."""

    async def turn_to(self, yaw_deg: float, rate_dps: Optional[float] = None) -> None:
        """Turn on the spot to a heading in degrees (0 north, 90 east)."""
        raise NotImplementedError("this controller cannot turn the drone")

    @abc.abstractmethod
    def path_done(self) -> bool: ...

    @abc.abstractmethod
    async def hover(self) -> None: ...

    @abc.abstractmethod
    async def return_and_land(self, home_ned: Sequence[float], speed_mps: float) -> None: ...


class VLAPolicy(abc.ABC):
    name = "vla"

    @abc.abstractmethod
    def act(self, frame: Frame, mission: MissionSpec) -> Tuple[np.ndarray, UsageStats]:
        """Return body-frame velocity command [vx, vy, vz, yaw_rate]."""


class MissionContext(abc.ABC):
    """Runner-provided services available to an Agent during a run (one drone's view of it)."""

    mission: MissionSpec
    controller: Controller
    drone_id: str = "Drone1"
    radio: Optional[Any] = None  # distributed teams: this drone's RadioPort (vivid2.radio); else None

    @abc.abstractmethod
    async def get_frame(self, camera: Optional[str] = None) -> Optional[Frame]:
        """The next photo from ``camera`` (default: the search camera); it costs a capture step."""

    async def get_frames(self, cameras: Sequence[str]) -> Dict[str, Optional[Frame]]:
        """Photos from several cameras at once: one capture step for all of them.

        This default takes them one after another; the runner takes them together.
        """
        return {c: await self.get_frame(c) for c in cameras}

    async def point_camera(self, tilt_deg: Optional[float] = None, pan_deg: Optional[float] = None,
                           fov_deg: Optional[float] = None) -> Dict[str, float]:
        """Move the search camera's gimbal; returns where it points (see vivid2.cameras)."""
        raise NotImplementedError("this context has no camera gimbal")

    @abc.abstractmethod
    def pose(self) -> Tuple[np.ndarray, Tuple[float, float, float, float]]: ...

    @abc.abstractmethod
    def report_target(self, report: TargetReport) -> None: ...

    def report_damage(self, report: DamageReport) -> None:
        """Report damage (an AreaReport, RoadReport, BuildingReport, ClueReport or FireReport) on a run
        with a damage task (``mission.damage``); it must cite one of this drone's recorded search photos."""
        raise NotImplementedError("this context has no damage task")

    @abc.abstractmethod
    def log(self, stream: str, record: Dict[str, Any]) -> None: ...

    def save_file(self, name: str, data: bytes) -> Optional[str]:
        """Keep a file the stack made (a map it drew, say) with the run's records, under
        ``agent_files/``. Returns its path in the run folder, or None where the context keeps no files.
        A stack may write its own files there; it may not read the run's records (docs/rules.md)."""
        return None

    @abc.abstractmethod
    def should_stop(self) -> bool: ...

    @abc.abstractmethod
    def elapsed_s(self) -> float: ...

    async def sleep(self, seconds: float) -> None:
        """Wait ``seconds`` of mission time (sim time, as ``elapsed_s``).

        Pace with this, not ``asyncio.sleep``: VIVID 2 pauses the simulator while
        it records each frame, so wall time runs ahead of mission time by an
        amount that depends on the machine.
        """
        target = self.elapsed_s() + seconds
        while not self.should_stop():
            left = target - self.elapsed_s()
            if left <= 0:
                return
            await asyncio.sleep(min(left, 0.05))

    async def think(self, fn, *args, **kwargs):
        """Run the stack's own computation (a model call, a detector) and return its result.

        ``fn`` is a function, run in a worker thread, or a coroutine function. Thinking takes
        mission time: the drone flies on meanwhile. If the clock stood still for a photo or ran
        slower than real time, the runner adds the mission time still owed before it returns the
        answer, so a model costs the same on every simulator PC. Run models through it.
        """
        if asyncio.iscoroutinefunction(fn):
            return await fn(*args, **kwargs)
        return await asyncio.to_thread(fn, *args, **kwargs)

    async def get_nav_frame(self, camera: str = "Front") -> Optional[Frame]:
        """A photo from a navigation camera (colour + planar depth in metres), for obstacle avoidance.

        The same as ``get_frame(camera)``: it costs a capture step of mission time and is recorded,
        but it has no ground truth and is never scored, and a report may not cite it. The robot's
        ``Front`` camera looks forward, pitched 10 degrees down, 640x480, 90 degree FOV. None if
        the drone has no such camera.
        """
        cams = getattr(getattr(self, "mission", None), "cameras", None) or {}
        if cams.get(camera, {}).get("role") != "nav":
            return None
        return await self.get_frame(camera)


class DamageMapper(abc.ABC):
    """A stack's damage layer: looks at search photos and turns them into damage reports.

    ``observe`` runs on the photos ``wants`` accepts (through ``ctx.think``: it takes mission
    time) and returns reports to send now; ``finish`` returns the last ones (e.g. area outlines)
    before the drone flies home.
    """

    name = "damage_mapper"
    uses_ground_truth = False

    def wants(self, frame: Frame, mission: MissionSpec) -> bool:
        return True

    @abc.abstractmethod
    def observe(self, frame: Frame, mission: MissionSpec) -> Tuple[List[DamageReport], UsageStats, Dict[str, Any]]:
        """Reports to send now, the model usage, and a record for the ``decisions`` stream."""

    def finish(self, mission: MissionSpec) -> List[DamageReport]:
        return []

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name}


class Agent(abc.ABC):
    name = "agent"
    # True only for the reference oracle, which reads ground truth: frames carry it to this stack
    # alone, and its results are marked not eligible for ranking (docs/rules.md).
    uses_ground_truth = False

    def describe(self) -> Dict[str, Any]:
        return {"agent": self.name}

    @abc.abstractmethod
    async def run(self, ctx: MissionContext) -> None:
        ...


class FleetContext(abc.ABC):
    """A central team's view of the run: every drone's context, one shared clock.

    ``drones`` maps drone id to that drone's MissionContext (its own ``get_frame``,
    ``controller``, ``pose``...). Finds are reported per drone, through that drone's context.
    """

    mission: MissionSpec  # the team's mission: start_ned is the centre of the pads, team lists them
    drones: Dict[str, MissionContext]

    @abc.abstractmethod
    def should_stop(self) -> bool: ...

    @abc.abstractmethod
    def elapsed_s(self) -> float: ...

    def t_ns(self) -> int:
        """Sim time in ns, for records (default: mission time)."""
        return int(self.elapsed_s() * 1e9)

    async def sleep(self, seconds: float) -> None:
        await next(iter(self.drones.values())).sleep(seconds)

    def log(self, stream: str, record: Dict[str, Any]) -> None:
        next(iter(self.drones.values())).log(stream, record)


class FleetAgent(abc.ABC):
    """A central team stack: one agent that commands every drone (``team_mode`` "central")."""

    name = "fleet_agent"
    team_mode = "central"
    uses_ground_truth = False  # see Agent

    def describe(self) -> Dict[str, Any]:
        return {"agent": self.name, "team_mode": self.team_mode}

    @abc.abstractmethod
    async def run(self, fleet: FleetContext) -> None:
        ...


class DistributedTeam:
    """A distributed team stack: one Agent per drone, in drone order (``team_mode`` "distributed").

    The agents may share information only through their contexts' ``radio``.
    """

    team_mode = "distributed"

    def __init__(self, name: str, agents: Sequence[Agent]):
        self.name = name
        self.agents = list(agents)

    @property
    def uses_ground_truth(self) -> bool:
        return any(getattr(a, "uses_ground_truth", False) for a in self.agents)

    def describe(self) -> Dict[str, Any]:
        first = self.agents[0].describe()
        return {**first, "agent": self.name, "team_mode": self.team_mode}
