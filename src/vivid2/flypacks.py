"""Fly packs: ``vivid2 fly`` scenes saved to files, so a packaged game can fly them without Python.

``vivid2 fly`` builds a scene in Python (``vivid2.pilot.pilot_scene``) and loads it into a running sim
through the client: the scene itself, then each target, decoy, fire and clue (``SpawnObject``), then
the time of day, wind and weather (``vivid2.runner.apply_environment``). All of that is a
deterministic function of the scenario, its seed, the map, the drone and the view size, and needs no
sim. A fly pack is that result as one scene file:

* the scene ``vivid2 fly`` builds, with the robot config inline;
* its ``spawn-objects`` moved into a ``preload`` block, with the environment the client would set
  (``preload.environment``: time of day, weather, sunlight, cloud shadows);
* the wind in the scene's own ``wind`` setting, which the sim reads when it loads the scene.

Project AirSim with the pilot hooks (version 3, ``patches/projectairsim-pilot-hooks.patch``) applies
the ``preload`` block itself when the host loads a scene file (``-sceneconfig=<file>``, or the pilot
plugin's menu). Clients never send it, so benchmark runs are unchanged.

``export_packs`` writes every map's free flight and every pilotable scenario (one file per drone and
seed) under ``packs/``, plus ``index.json``: what the pilot plugin's menu lists (title, map, people,
time limit, conditions, difficulty). ``vivid2 fly --export-packs DIR`` runs it.
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from vivid2 import pilot

PACK_FORMAT = 1
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_DRONES = ("quad", "fpv5")
# Where a map's level is in VIVID2Env, and the map the game's title screen shows: ForestSAR's forest only
# round the start, so it runs on weak laptops (tools/build_forest_yard.py; in the forest build).
MAP_LEVEL_ROOT = "/Game/VIVID2/Maps/"
TITLE_MAP = "ForestYard"
# The environment keys a client sets after loading a scene (runner.apply_environment); wind_ned goes
# into the scene's own "wind" setting instead.
_ENV_KEYS = ("time_of_day", "sunlight_intensity", "cloud_shadow_strength")


def _fmt3(v: Sequence[float]) -> str:
    return " ".join(f"{float(x):.3f}" for x in v)


def pack_scene(scene: Dict[str, Any], environment: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """``scene`` (from ``pilot.pilot_scene``) as a fly pack: objects and environment in ``preload``."""
    out = copy.deepcopy(scene)
    spawn = out.pop("spawn-objects", None) or {}
    unknown = sorted(k for k in spawn if k != "sim-packaged")
    if unknown:
        raise ValueError(f"fly packs hold sim-packaged objects only, not {unknown}")
    env_in = environment or {}
    env: Dict[str, Any] = {k: env_in[k] for k in _ENV_KEYS if env_in.get(k) is not None}
    # apply_environment sets only the non-zero weather entries
    weather = {k: float(v) for k, v in (env_in.get("weather") or {}).items() if v}
    if weather:
        env["weather"] = weather
    wind = env_in.get("wind_ned")
    if wind and any(float(x) != 0.0 for x in wind):
        out["wind"] = {"velocity": _fmt3(wind)}
    out["preload"] = {"objects": copy.deepcopy(spawn.get("sim-packaged", [])), "environment": env}
    return out


# Scenario-id words that read badly as a title.
_TITLE_WORDS = {"sar": "search", "testyard": "Test Yard"}


def _title(scenario_id: str) -> str:
    """``forest_clearing_01`` -> ``Forest clearing 1``, ``landslide_sar_01`` -> ``Landslide search 1``."""
    words = [_TITLE_WORDS.get(w, w) for w in scenario_id.split("_")]
    if words and words[-1].isdigit():
        words[-1] = str(int(words[-1]))
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def _area_ha(polygon: Sequence[Sequence[float]]) -> float:
    if len(polygon) < 3:
        return 0.0
    s = 0.0
    for (n0, e0), (n1, e1) in zip(polygon, list(polygon[1:]) + [polygon[0]]):
        s += n0 * e1 - n1 * e0
    return abs(s) / 2.0 / 10_000.0


def _hour(time_of_day: Optional[str]) -> Optional[float]:
    if not time_of_day:
        return None
    try:
        t = _dt.datetime.strptime(time_of_day, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return t.hour + t.minute / 60.0


def difficulty(entry: Dict[str, Any]) -> int:
    """1-3 stars for the menu, from what makes a search harder for a person at the sticks."""
    points = 0
    area = entry.get("search_area_ha") or 0.0
    points += (area > 5.0) + (area > 15.0)
    points += entry.get("people", 0) >= 3
    points += (entry.get("fog") or 0.0) > 0.0
    hour = _hour(entry.get("time_of_day"))
    points += hour is not None and (hour < 7.5 or hour > 16.5)
    points += (entry.get("wind_mps") or 0.0) >= 6.0
    points += entry.get("map") == "ForestSAR_Dense"
    return 1 if points <= 1 else 2 if points <= 3 else 3


def _conditions(run, entry: Dict[str, Any]) -> None:
    env = run.spec.get("environment") or {}
    entry["time_of_day"] = env.get("time_of_day")
    entry["fog"] = float((env.get("weather") or {}).get("fog") or 0.0)
    wind = env.get("wind_ned") or [0.0, 0.0, 0.0]
    entry["wind_mps"] = round(math.hypot(float(wind[0]), float(wind[1])), 1)


def _set_mission_title(scene: Dict[str, Any], title: str) -> None:
    """The title the pilot's briefing shows, in the robot's mission block."""
    for actor in scene.get("actors") or []:
        robot = actor.get("robot-config")
        settings = (robot or {}).get("controller", {}).get("external-controller-api-settings", {}) \
            if isinstance(robot, dict) else {}
        if isinstance(settings.get("mission"), dict):
            settings["mission"]["title"] = title


def _write(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def _commit(repo: Path) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def plan_entries(repo: Path, sim_config_dir: str, maps: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """What to export: each map's free flight, then each pilotable scenario (map order of MAP_BASES)."""
    wanted = list(maps) if maps is not None else list(pilot.MAP_BASES)
    unknown = sorted(set(wanted) - set(pilot.MAP_BASES))
    if unknown:
        raise ValueError(f"unknown maps {unknown}; choose from {sorted(pilot.MAP_BASES)}")
    catalog = pilot.catalog(repo, sim_config_dir)
    out: List[Dict[str, Any]] = []
    for map_name in wanted:
        out.append({"kind": "free", "id": f"free_{map_name}", "map": map_name})
        for m in catalog.get(map_name, []):
            if m["team_only"] or not m["people"]:
                continue
            out.append({"kind": "mission", "id": m["id"], "map": map_name, "path": m["path"]})
    return out


def export_packs(repo: Path, out_dir: Path, sim_config_dir: Optional[str] = None,
                 seeds: Sequence[int] = DEFAULT_SEEDS, drones: Sequence[str] = DEFAULT_DRONES,
                 maps: Optional[Iterable[str]] = None, view_size: Tuple[int, int] = pilot.STREAM_SIZE,
                 progress: Callable[[str], None] = print) -> Dict[str, Any]:
    """Write ``out_dir/packs/<id>/<drone>_s<seed>.json`` and ``out_dir/index.json``; return the index."""
    repo = Path(repo)
    out_dir = Path(out_dir)
    sim_config_dir = sim_config_dir or str(repo / "sim_config")
    for d in drones:
        if d not in pilot.DRONES:
            raise ValueError(f"unknown drone {d!r}; choose from {sorted(pilot.DRONES)}")
    if not seeds:
        raise ValueError("give at least one seed")

    entries: List[Dict[str, Any]] = []
    map_info: Dict[str, Dict[str, Any]] = {}
    files = 0
    for plan in plan_entries(repo, sim_config_dir, maps):
        free = plan["kind"] == "free"
        entry: Dict[str, Any] = {"id": plan["id"], "kind": plan["kind"], "map": plan["map"]}
        packs: Dict[str, List[str]] = {}
        for drone in drones:
            packs[drone] = []
            for seed in ([0] if free else seeds):
                run = (pilot.map_run(plan["map"]) if free
                       else pilot.scenario_run(str(repo / plan["path"]), seed))
                scene, info = pilot.pilot_scene(run, sim_config_dir, drone, stream_size=view_size)
                if not free:
                    _set_mission_title(scene, _title(plan["id"]))
                rel = f"packs/{plan['id']}/{drone}_s{seed}.json"
                _write(out_dir / rel, pack_scene(scene, run.spec.get("environment")))
                packs[drone].append(rel)
                files += 1
                if free and drone == drones[0]:
                    map_info[plan["map"]] = {"level": MAP_LEVEL_ROOT + plan["map"], "start_ned": info["start_ned"],
                                             "altitude_m": info["altitude_m"],
                                             "air_density_ratio": info["air_density_ratio"]}
        if free:
            entry["title"] = plan["map"]
        else:
            spec = run.spec
            limits = spec.get("limits") or {}
            entry.update({
                "scenario": plan["path"],
                "title": _title(plan["id"]),
                "description": spec.get("description") or "",
                "brief": spec.get("brief") or "",
                "people": len(spec.get("targets") or []),
                "decoys": len(spec.get("distractors") or []),
                "clues": len(spec.get("clues") or []),
                "fires": len(spec.get("fires") or []),
                "aircraft": len(spec.get("aircraft") or []),
                "timeout_s": float(limits["timeout_s"]),
                "tolerance_m": float((spec.get("success") or {}).get("localization_tolerance_m",
                                                                     pilot.DEFAULT_TOLERANCE_M)),
                "search_area_ha": round(_area_ha((spec.get("search_area") or {}).get("polygon_ne") or []), 2),
                "seeds": list(seeds),
            })
            _conditions(run, entry)
            entry["difficulty"] = difficulty(entry)
        entry["packs"] = packs
        entries.append(entry)
        progress(f"  {plan['id']}: {sum(len(v) for v in packs.values())} packs")

    index = {
        "format": PACK_FORMAT,
        "vivid2_commit": _commit(repo),
        "exported": _dt.datetime.now().replace(microsecond=0).isoformat(),
        "view_size": list(view_size),
        "title_map": TITLE_MAP,
        "drones": {d: {"name": pilot.DRONES[d]["name"]} for d in drones},
        "maps": map_info,
        "entries": entries,
    }
    _write(out_dir / "index.json", index)
    progress(f"wrote {files} fly packs and index.json to {out_dir}")
    return index


__all__ = ["PACK_FORMAT", "DEFAULT_SEEDS", "DEFAULT_DRONES", "MAP_LEVEL_ROOT", "TITLE_MAP", "pack_scene",
           "difficulty", "plan_entries", "export_packs"]
