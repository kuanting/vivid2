"""The Golden Hour's fire map: the AI model maps the fire on the team run's own photos (docs/demo_movie.md).

The film's run (the reference team on ``golden_hour_01``) was flown without a damage task. This gives it the
wildfire's (``wildfire_v0.3``: the burnt area, its size and the fires, on ForestFire's ground truth, the run's
search area and its fires) and runs the benchmark's VLM damage mapper on the run's recorded photos, as
``tools/eval_damage_mapper.py`` does: the same choice of photos (one mapper for the whole team), prompt,
schema and images as in flight. Its reports are scored with the benchmark's damage metrics.

Written to ``runs/_film/golden_hour/fire_map/<run_id>/`` (meta.json with the task, damage.jsonl,
decisions.jsonl, damage_metrics.json); the model's answers are cached in ``fire_map/vlm_cache.jsonl``, so a
rerun is free. ``answers="truth"`` answers from the ground truth instead (free; the mapper's best).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
PRODUCTS = ["areas", "size", "fires"]  # as wildfire_v0.3 asks


def fire_task_meta(run_dir: Path, sim_config: Path = ROOT / "sim_config") -> Dict[str, Any]:
    """The run's meta.json with the wildfire's damage task: ``damage`` as a run records it, and the task's
    view in ``mission_spec.damage`` (what a stack is told)."""
    from vivid2.damage.run import DamageTask
    from vivid2.terrain import from_meta

    meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    if meta.get("damage"):
        raise ValueError(f"{run_dir} has a damage task already")
    spec = {"damage": {"products": list(PRODUCTS)}, "scene": {"map": meta["map"]}, "search_area": meta["search_area"]}
    task = DamageTask.for_run(spec, sim_config, from_meta(meta), [], [], meta.get("fires") or [])
    out = copy.deepcopy(meta)
    out["damage"] = task.meta()
    out["mission_spec"]["damage"] = task.mission_view()
    out["film_fire_map"] = {"products": list(PRODUCTS), "about": "damage task given to the run for the film"}
    return out


def map_fire(run_dir: Path, out_root: Path, answers: str = "anthropic", model: Optional[str] = None,
             effort: str = "low", max_cost: float = 3.0, concurrency: int = 3, log=print) -> Dict[str, Any]:
    """Map the fire on the run's photos; the damage metrics (also in out_root/<run_id>/damage_metrics.json)."""
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    from eval_damage_mapper import (OUTPUT_TOKENS, PROMPT_TOKENS, TOKENS_PER_IMAGE, TruthAnsweringMapper, _pose_frame,
                                    _read_jsonl, evaluate, stack_mission, summary)
    from vivid2.damage.gt import load_gt
    from vivid2.metrics.cameras import frame_camera, search_cameras
    from vivid2.stack.reference.damage_vlm import VLMDamageMapper

    meta = fire_task_meta(run_dir)
    out_root = Path(out_root)
    if answers == "truth":
        gt = load_gt(meta["damage"]["gt"]["file"], meta["damage"]["gt"].get("sha256"))
        mapper: VLMDamageMapper = TruthAnsweringMapper(gt, [], meta.get("fires") or [])
    else:
        from vivid2.registry import make_vlm
        from vivid2.vlm.anthropic_provider import DEFAULT_MODEL, PRICES

        model = model or DEFAULT_MODEL
        provider = make_vlm({"vlm": "anthropic", "vlm_model": model, "vlm_effort": effort,
                             "vlm_cache": str(out_root / "vlm_cache.jsonl")})
        mapper = VLMDamageMapper(provider)
        mission = stack_mission(meta)
        frames = [f for f in _read_jsonl(Path(run_dir) / "frames.jsonl")
                  if frame_camera(f) in search_cameras(meta) and f.get("rgb")]
        probe = VLMDamageMapper(provider)  # one mapper: it remembers the ground already mapped
        n = sum(probe.wants(_pose_frame(f), mission) for f in frames)
        pin, pout = PRICES.get(model, (0.0, 0.0))
        est = n * ((2 * TOKENS_PER_IMAGE + PROMPT_TOKENS) * pin + OUTPUT_TOKENS * pout) / 1e6
        log(f"{n} photos to map, about ${est:.2f} with {model} (cached answers are free)")
        if est > max_cost:
            raise SystemExit(f"estimate ${est:.2f} is over --max-cost ${max_cost:.2f}")
    m = evaluate(Path(run_dir), mapper, out_root, concurrency if answers == "anthropic" else 1, log=log, meta=meta)
    log(summary(m))
    return m
