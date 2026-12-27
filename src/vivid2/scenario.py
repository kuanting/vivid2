"""Scenario and campaign specs: loading, validation and sweep expansion.

A *scenario* is a logical test (e.g. "find one hiker in the north valley").
A *run* is one concrete, reproducible instance of it: swept parameters fixed,
a seed fixed, and a deterministic ``run_id`` derived from both.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import commentjson
import jsonschema
import numpy as np


def _load_schema(name: str) -> Dict:
    text = resources.files("vivid2.schema").joinpath(name).read_text(encoding="utf-8")
    return json.loads(text)


def load_jsonc(path: Union[str, Path]) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return commentjson.load(f)


def get_path(d: Dict, dotted: str) -> Any:
    cur = d
    for key in dotted.split("."):
        cur = cur[key]
    return cur


def set_path(d: Dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


@dataclass
class Run:
    """One concrete run of a scenario."""

    run_id: str
    scenario_id: str
    seed: int
    params: Dict[str, Any]
    spec: Dict[str, Any]
    source: Optional[str] = None

    @property
    def rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    @property
    def authored_ground_down_m(self) -> float:
        return float(self.spec["search_area"].get("ground_down_m", 0.0))

    def resolved_targets(self, terrain=None, surface=None) -> List[Dict]:
        """Targets with seeded horizontal jitter, then (given a terrain model) set on the ground there.

        A target with ``snap: "surface"`` is set on ``surface`` instead (the map's surface model:
        roofs and water), when given. ``jitter_m`` on a target overrides ``target_jitter_m``.
        A target with ``align: "ground"`` also gets ``rpy_deg``, which lays it on the slope there.
        """
        jitter = float(self.spec.get("target_jitter_m", 0.0))
        rng = self.rng
        out = []
        for tgt in self.spec["targets"]:
            t = copy.deepcopy(tgt)
            j = float(t.get("jitter_m", jitter))
            if j > 0:  # no draw for a target without jitter, so other targets' draws don't move
                r = j * np.sqrt(rng.uniform())
                a = rng.uniform(0, 2 * np.pi)
                t["ned"] = [t["ned"][0] + r * np.cos(a), t["ned"][1] + r * np.sin(a), t["ned"][2]]
            ground = surface if (t.get("snap") == "surface" and surface is not None) else terrain
            if ground is not None:
                t["ned"] = _snap(t["ned"], ground, self.authored_ground_down_m)
                if t.get("align") == "ground":
                    from vivid2.terrain import slope_rpy_deg

                    t["rpy_deg"] = slope_rpy_deg(ground, *t["ned"][:2], float(t.get("yaw_deg", 0.0)))
            out.append(t)
        return out

    def resolved_distractors(self, terrain=None) -> List[Dict]:
        out = copy.deepcopy(self.spec.get("distractors", []))
        if terrain is not None:
            for d in out:
                d["ned"] = _snap(d["ned"], terrain, self.authored_ground_down_m)
        return out

    def resolved_fires(self, terrain=None) -> List[Dict]:
        """Fires set on the ground like the distractors, each turned to face downwind unless it has a yaw."""
        from vivid2.hazards.fire import fire_yaw_deg

        wind = (self.spec.get("environment") or {}).get("wind_ned")
        out = copy.deepcopy(self.spec.get("fires", []))
        for f in out:
            f["yaw_deg"] = fire_yaw_deg(f, wind)
            if terrain is not None:
                f["ned"] = _snap(f["ned"], terrain, self.authored_ground_down_m)
        return out

    def resolved_aircraft(self, terrain=None) -> List[Dict]:
        """Aircraft (``vivid2.hazards.aircraft``): ``ned`` set on the ground like the distractors, then raised by
        ``height_agl_m``, so it is where the actor's origin (the bottom of its skids) goes; ``yaw_deg`` filled in."""
        from vivid2.hazards.aircraft import hover_ned

        out = copy.deepcopy(self.spec.get("aircraft", []))
        for a in out:
            ground = _snap(a["ned"], terrain, self.authored_ground_down_m) if terrain is not None else a["ned"]
            a["ned"] = hover_ned(ground, a["height_agl_m"])
            a["yaw_deg"] = float(a.get("yaw_deg", 0.0))
        return out

    def resolved_clues(self, terrain=None) -> List[Dict]:
        """Clues (damage task) set on the ground like the distractors; with ``align: "ground"`` also laid
        on the slope there (``rpy_deg``), as targets are."""
        out = copy.deepcopy(self.spec.get("clues", []))
        if terrain is not None:
            for c in out:
                c["ned"] = _snap(c["ned"], terrain, self.authored_ground_down_m)
                if c.get("align") == "ground":
                    from vivid2.terrain import slope_rpy_deg

                    c["rpy_deg"] = slope_rpy_deg(terrain, *c["ned"][:2], float(c.get("yaw_deg", 0.0)))
        return out

    def resolved_buried(self, terrain=None) -> List[Dict]:
        """Buried victims (damage.buried): hidden points, set on the ground like the targets (never spawned)."""
        out = copy.deepcopy((self.spec.get("damage") or {}).get("buried", []))
        if terrain is not None:
            for b in out:
                b["ned"] = _snap(b["ned"], terrain, self.authored_ground_down_m)
        return out

    def resolved_start(self, terrain=None) -> List[float]:
        ned = list(self.spec["dut_start"]["ned"])
        return _snap(ned, terrain, self.authored_ground_down_m) if terrain is not None else ned

    @property
    def fleet_size(self) -> int:
        return fleet_size(self.spec)

    def resolved_fleet(self, terrain=None) -> List[Dict[str, Any]]:
        """Every drone's id and launch pad, ``[{"id", "ned", "yaw_deg"}]``, set on the terrain like the start.

        One drone (no ``fleet``, or size 1) sits exactly at ``dut_start``. A team gets explicit
        ``fleet.drones`` pads or a ``fleet.layout`` (``launch_layout``): by default a grid centred on
        ``dut_start``, ``spacing_m`` apart; ``lanes`` puts each drone's pad in the middle of its own
        strip of the search area, on ``dut_start``'s north.
        """
        n = self.fleet_size
        start = self.spec["dut_start"]
        if n == 1:
            name = self.spec["scene"].get("drone_name", "Drone1")
            return [{"id": name, "ned": self.resolved_start(terrain), "yaw_deg": float(start.get("yaw_deg", 0.0))}]
        fleet = self.spec["fleet"]
        if fleet.get("drones"):
            if len(fleet["drones"]) < n:
                raise ValueError(f"scenario {self.scenario_id}: fleet.size {n} but only {len(fleet['drones'])} drones listed")
            pads = [(list(d["ned"]), float(d.get("yaw_deg", start.get("yaw_deg", 0.0)))) for d in fleet["drones"][:n]]
        else:
            n0, e0, d0 = start["ned"]
            area = (self.spec.get("search_area") or {}).get("polygon_ne")
            east = np.asarray(area, float)[:, 1] - e0 if area else None
            try:
                offsets = launch_layout(n, fleet.get("layout", "grid"), float(fleet.get("spacing_m", DEFAULT_PAD_SPACING_M)),
                                        area_e=(float(east.min()), float(east.max())) if east is not None else None)
            except ValueError as e:
                raise ValueError(f"scenario {self.scenario_id}: {e}") from None
            pads = [([n0 + dn, e0 + de, d0], float(start.get("yaw_deg", 0.0))) for dn, de in offsets]
        close = closest_pads([p[:2] for p, _ in pads])
        if close is not None and close[0] < MIN_PAD_SPACING_M - 1e-9:
            a, b = pads[close[1]][0], pads[close[2]][0]
            raise ValueError(f"scenario {self.scenario_id}: launch pads {a[:2]} and {b[:2]} are closer than "
                             f"{MIN_PAD_SPACING_M} m (each pad's 5 m radius is its own)")
        return [{"id": f"Drone{i + 1}", "ned": _snap(ned, terrain, self.authored_ground_down_m) if terrain is not None
                 else ned, "yaw_deg": yaw} for i, (ned, yaw) in enumerate(pads)]


# A team's automatic launch layout around dut_start, in half-spacings (north, east): a row of two,
# then a 2 x 2 square. Pads at least 10 m apart keep each drone's 5 m home-pad radius its own.
GRID_LAYOUT = {2: [(0, -1), (0, 1)], 3: [(-1, -1), (-1, 1), (1, -1)], 4: [(-1, -1), (-1, 1), (1, -1), (1, 1)]}
DEFAULT_PAD_SPACING_M = 10.0
MIN_PAD_SPACING_M = 10.0
LAYOUTS = ("grid", "lanes", "ring")


def launch_layout(n: int, layout: str = "grid", spacing_m: float = DEFAULT_PAD_SPACING_M,
                  area_e: Optional[Tuple[float, float]] = None) -> List[Tuple[float, float]]:
    """Each of ``n`` pads' (north, east) offset from ``dut_start``, at least ``spacing_m`` apart.

    ``grid``: up to four drones as ``GRID_LAYOUT``; more on a near-square grid, row by row from the
    north-west. ``lanes``: one west-to-east row. Given the search area's east extent ``area_e``
    (relative to ``dut_start``), the area is cut into ``n`` equal west-east strips and the k-th pad
    from the west sits in the middle of the k-th strip, so every drone can take off, search its
    strip and land without crossing another's way (the strips must be at least ``spacing_m``
    wide); without it, the row is ``spacing_m`` apart around ``dut_start``. ``ring``: a circle, the
    first pad due north, then clockwise.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"fleet.layout must be one of {LAYOUTS}, not {layout!r}")
    s = float(spacing_m)
    if layout == "lanes" and area_e is not None:
        lo, hi = area_e
        width = (hi - lo) / n
        if width < s - 1e-9:
            raise ValueError(f"fleet.layout lanes: the search area is {hi - lo:.0f} m wide, so {n} drones get "
                             f"strips of {width:.1f} m, narrower than spacing_m {s:g} m")
        return [(0.0, lo + (k + 0.5) * width) for k in range(n)]
    if layout == "grid" and n in GRID_LAYOUT:
        return [(dn * s / 2.0, de * s / 2.0) for dn, de in GRID_LAYOUT[n]]
    if layout == "grid":
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        return [((r - (rows - 1) / 2.0) * s, (c - (cols - 1) / 2.0) * s) for r, c in (divmod(i, cols) for i in range(n))]
    if layout == "lanes":
        return [(0.0, (k - (n - 1) / 2.0) * s) for k in range(n)]
    # ring: neighbours spacing_m apart along the chord (a ring of two or three is still that wide)
    r = s / (2.0 * np.sin(np.pi / n)) if n > 1 else 0.0
    return [(float(r * np.cos(2 * np.pi * k / n)), float(r * np.sin(2 * np.pi * k / n))) for k in range(n)]


def closest_pads(points: Sequence[Sequence[float]]) -> Optional[Tuple[float, int, int]]:
    """The closest two of ``points`` (2-D): (distance, i, j) with i < j, or None for fewer than two."""
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) < 2:
        return None
    d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
    d[np.tril_indices(len(p))] = np.inf
    j = int(np.argmin(d))
    i, k = divmod(j, len(p))
    return float(d[i, k]), i, k


def fleet_size(spec: Dict[str, Any]) -> int:
    """Number of drones a scenario flies (1 unless ``fleet.size`` says otherwise)."""
    return int((spec.get("fleet") or {}).get("size", 1))


def _snap(ned, terrain, authored_ground_down_m: float) -> List[float]:
    from vivid2.terrain import snap_to_ground

    return snap_to_ground(ned, terrain, authored_ground_down_m)


def validate_scenario(spec: Dict, where: str = "") -> None:
    """Raise jsonschema.ValidationError if ``spec`` isn't a valid scenario, or ValueError if its
    fires or no-fly areas break the rules in ``vivid2.hazards.fire.check_fires``, its aircraft those in
    ``vivid2.hazards.aircraft.check_aircraft``, or its clues or damage task those in
    ``vivid2.damage.check.check_damage_spec``."""
    from vivid2.damage.check import check_damage_spec
    from vivid2.hazards.aircraft import check_aircraft
    from vivid2.hazards.fire import check_fires

    try:
        jsonschema.validate(spec, _load_schema("scenario.schema.json"))
    except jsonschema.ValidationError as e:
        if where:
            e.message = f"{where}: {e.message}"
        raise
    problems = check_fires(spec) + check_aircraft(spec) + check_damage_spec(spec)
    if spec["search_area"].get("altitude_ref") == "terrain" and fleet_size(spec) > 1:
        problems.append('a terrain-following survey (search_area.altitude_ref "terrain") is for one drone only')
    if problems:
        raise ValueError(f"{where or spec.get('id', 'scenario')}: " + "; ".join(problems))


def make_run_id(scenario_id: str, params: Dict[str, Any], seed: int) -> str:
    blob = json.dumps({"s": scenario_id, "p": params, "seed": seed}, sort_keys=True)
    return f"{scenario_id}-{hashlib.sha1(blob.encode()).hexdigest()[:8]}"


class Scenario:
    def __init__(self, spec: Dict, source: Optional[str] = None):
        validate_scenario(spec)
        self.spec = spec
        self.source = source

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Scenario":
        return cls(load_jsonc(path), source=str(path))

    @property
    def id(self) -> str:
        return self.spec["id"]

    def expand(self, seeds: Optional[Union[int, List[int]]] = None,
               extra_sweep: Optional[Dict[str, List[Any]]] = None) -> List[Run]:
        """Grid-expand ``sweep`` and seeds into concrete runs.

        ``seeds`` overrides ``sweep.seeds``; an int N means seeds 0..N-1.
        ``extra_sweep`` (a campaign's sweep) adds or replaces dotted-path axes.
        """
        sweep = dict(self.spec.get("sweep", {}))
        sweep.update(extra_sweep or {})
        seed_spec = sweep.pop("seeds", 1) if seeds is None else seeds
        sweep.pop("seeds", None)
        seed_list = list(range(seed_spec)) if isinstance(seed_spec, int) else list(seed_spec)

        keys = sorted(sweep)
        combos = list(itertools.product(*(sweep[k] for k in keys))) if keys else [()]
        runs = []
        for combo in combos:
            params = dict(zip(keys, combo))
            base = copy.deepcopy(self.spec)
            base.pop("sweep", None)
            for k, v in params.items():
                set_path(base, k, v)
            # Sweeps write by dotted path, so a typo'd path or out-of-range value
            # only shows up in the expanded spec.
            validate_scenario(base, f"scenario {self.id} with sweep {params}")
            for seed in seed_list:
                runs.append(
                    Run(
                        run_id=make_run_id(self.id, params, seed),
                        scenario_id=self.id,
                        seed=seed,
                        params=params,
                        spec=base,
                        source=self.source,
                    )
                )
        return runs


@dataclass
class Campaign:
    name: str
    scenarios: List[Scenario]
    seeds: Optional[Union[int, List[int]]] = None
    weights: Dict[str, float] = field(default_factory=dict)
    sim_config_dir: Optional[str] = None
    sweep: Dict[str, List[Any]] = field(default_factory=dict)  # applied to every scenario, e.g. {"scene.map": [...]}

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Campaign":
        path = Path(path)
        spec = load_jsonc(path)
        scenario_paths: List[Path] = []
        for entry in spec["scenarios"]:
            p = path.parent / entry
            if "*" in p.name:
                scenario_paths.extend(sorted(p.parent.resolve().glob(p.name)))
            else:
                scenario_paths.append(p.resolve())
        sim_cfg = spec.get("sim_config_dir")
        return cls(
            name=spec.get("name", path.stem),
            scenarios=[Scenario.load(p) for p in scenario_paths],
            seeds=spec.get("seeds"),
            weights=spec.get("weights", {}),
            sim_config_dir=str((path.parent / sim_cfg).resolve()) if sim_cfg else None,
            sweep=spec.get("sweep", {}),
        )

    def runs(self) -> List[Run]:
        out: List[Run] = []
        for sc in self.scenarios:
            out.extend(sc.expand(self.seeds, self.sweep))
        return out
