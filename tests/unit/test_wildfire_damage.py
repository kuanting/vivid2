"""The wildfire damage task: the burnt area (from the same numbers as the ForestFire map's burn mask),
its size, and the scenario's fires as points (docs/damage.md)."""
import asyncio
import copy
import json

import numpy as np
import pytest

from conftest import FakeWorld, lfs_file, write_meta
from vivid2.damage.check import check_damage_spec
from vivid2.damage.run import DamageTask
from vivid2.hazards.fire import fire_kind
from vivid2.metrics.damage import f1
from vivid2.recorder import Recorder
from vivid2.registry import AgentFactory
from vivid2.runner import score_run_dir
from vivid2.scenario import Campaign, Run, Scenario, validate_scenario
from vivid2.stack.base import FireReport, damage_record
from vivid2.terrain import TerrainModel

FIRE_DIR = "unreal/VIVID2Env/SourceData/ForestFire"


# -- the map's ground truth -----------------------------------------------------------------------

def test_the_damage_layout_is_the_burn_layout(root):
    burn = json.loads((root / FIRE_DIR / "burn_layout.json").read_text(encoding="utf-8"))
    layout = json.loads((root / FIRE_DIR / "layout.json").read_text(encoding="utf-8"))
    region = layout["regions"]["burn"]
    assert region["polygon_ne"] == burn["burn_polygon_ne"] and region["edge"] == burn["edge"]
    assert layout["mask"]["size_px"] == burn["mask"]["size_px"] and layout["mask"]["extent_m"] == burn["mask"]["extent_m"]
    assert list(layout["area_classes"]) == ["burnt"] and layout["area_classes"]["burnt"]["regions"] == ["burn"]


def test_the_burnt_area_is_the_maps_burn_mask_pixel_for_pixel(root):
    import cv2

    from vivid2.damage import regions as rg

    png = lfs_file(root / FIRE_DIR / "burn_mask.png")
    layout = json.loads((root / FIRE_DIR / "layout.json").read_text(encoding="utf-8"))
    field = rg.fields(layout)["burn"]
    assert np.array_equal(rg.to_png(field), cv2.imread(str(png), cv2.IMREAD_UNCHANGED))


def test_the_ground_truth_rebuilds_identically(root):
    from vivid2.damage.gt import load_gt
    from vivid2.damage.layout import build_damage
    from vivid2.terrain import terrain_file

    lfs_file(root / "sim_config/maps/ForestFire/damage_gt.npz")
    post = TerrainModel.load(lfs_file(terrain_file(root / "sim_config", "ForestFire")))
    layout = json.loads((root / FIRE_DIR / "layout.json").read_text(encoding="utf-8"))
    build = build_damage(layout, post)
    gt = load_gt(root / "sim_config/maps/ForestFire/damage_gt.json")
    assert not build.problems and np.array_equal(build.classes, gt.classes)
    assert gt.roads == [] and gt.buildings == [] and list(gt.area_classes) == ["burnt"]
    # burnt east of the front, not at the start
    assert gt.class_at("burnt", np.array([0.0, 0.0]), np.array([200.0, 0.0])).tolist() == [True, False]


# -- the scenarios ----------------------------------------------------------------------------------

def test_wildfire_v03_adds_the_damage_task_to_v02s_scenarios(root):
    runs = Campaign.load(root / "campaigns/wildfire_v0.3.jsonc").runs()
    assert [r.scenario_id for r in runs] == ["wildfire_hiker_04"] * 2 + ["wildfire_hiker_05"] * 2
    for new, old in (("wildfire_hiker_04", "wildfire_hiker_03"), ("wildfire_hiker_05", "wildfire_hiker_02")):
        a = Scenario.load(root / f"scenarios/wildfire/{new}.jsonc").spec
        b = Scenario.load(root / f"scenarios/wildfire/{old}.jsonc").spec
        assert a["damage"] == {"products": ["areas", "size", "fires"]}
        same = ("scene", "dut_start", "search_area", "targets", "distractors", "fires", "environment", "limits",
                "success", "sweep", "target_jitter_m")
        assert all(a.get(k) == b.get(k) for k in same), [k for k in same if a.get(k) != b.get(k)]
        assert a["brief"].startswith(b["brief"]) and "burnt area" in a["brief"]
        # the same seed, so the same people spots as the scenario they copy (measured live)
        ra = Scenario.load(root / f"scenarios/wildfire/{new}.jsonc").expand()[0]
        rb = Scenario.load(root / f"scenarios/wildfire/{old}.jsonc").expand()[0]
        assert ra.resolved_targets() == rb.resolved_targets()


def test_the_wildfire_task_scores_the_fires_inside_the_search_area(root):
    from vivid2.runner import damage_setup
    from vivid2.terrain import load_for_run

    lfs_file(root / "sim_config/maps/ForestFire/damage_gt.npz")
    run = Scenario.load(root / "scenarios/wildfire/wildfire_hiker_04.jsonc").expand()[0]
    terrain, _ = load_for_run(root / "sim_config", run.spec)
    task = damage_setup(run, str(root / "sim_config"), terrain)["task"]
    assert task.products == ["areas", "size", "fires"] and task.area_classes == ["burnt"]
    assert len(task.fires) == 13 and [f["id"] for f in task.other_fires] == ["Fire09"]  # on the area's edge
    assert sorted(f["id"] for f in task.fires if f["kind"] == "smouldering") == ["Fire12", "Fire13", "Fire14"]
    burnt_ha = task.gt_cells["burnt"].sum() * task.cell_m ** 2 / 1e4
    assert 3.5 < burnt_ha < 5.0
    view = task.mission_view()
    assert view["fire_kinds"] == ["flaming", "smouldering"] and "burnt" in view["area_classes"]
    assert "Fire" not in json.dumps(view)  # never where the fires are


def test_fire_kinds():
    assert fire_kind({"asset": "VIVID2_Fire_Smolder"}) == "smouldering"
    assert fire_kind({"asset": "VIVID2_Fire_Large"}) == "flaming"
    assert fire_kind({"asset": "VIVID2_Fire_Large", "kind": "smouldering"}) == "smouldering"


def _wildfire_spec(root):
    """The test yard's damage scenario as a wildfire: its debris class standing in for the burnt area,
    two fires inside the search area and one on its edge."""
    spec = copy.deepcopy(Scenario.load(root / "scenarios/landslide/testyard_damage_01.jsonc").spec)
    spec.update(id="testyard_fire_01", mission="wildfire_sar")
    spec.pop("clues")
    spec["damage"] = {"products": ["areas", "size", "fires"], "area_classes": ["debris"]}
    spec["fires"] = [{"id": "Fire01", "asset": "VIVID2_Fire_Medium", "ned": [30, 40, 0], "description": "front"},
                     {"id": "Fire02", "asset": "VIVID2_Fire_Smolder", "ned": [-30, 60, 0], "description": "smouldering"},
                     {"id": "Fire03", "asset": "VIVID2_Fire_Small", "ned": [70, 0, 0], "description": "on the edge"}]
    return spec


def test_damage_spec_rules_for_fires_and_size(root):
    spec = _wildfire_spec(root)
    validate_scenario(spec)
    assert check_damage_spec(spec) == []
    no_areas = copy.deepcopy(spec)
    no_areas["damage"]["products"] = ["size", "fires"]
    no_areas["damage"].pop("area_classes")
    assert any("size without areas" in p for p in check_damage_spec(no_areas))
    no_fires = copy.deepcopy(spec)
    no_fires.pop("fires")
    assert any("asks for fires but the scenario has none" in p for p in check_damage_spec(no_fires))
    forest = {**copy.deepcopy(spec), "mission": "forest_sar"}
    assert any("disaster mission" in p for p in check_damage_spec(forest))


# -- a flight in the fake simulator -------------------------------------------------------------------

@pytest.fixture
def fire_run(root):
    spec = _wildfire_spec(root)
    return Run(run_id="testyard_fire_01-0", scenario_id=spec["id"], spec=spec, params={}, seed=0)


def _fly(tmp_path, run, sim_config):
    terrain = TerrainModel.flat(0.0)
    task = DamageTask.for_run(run.spec, sim_config, terrain, [], [], run.resolved_fires(terrain))
    run_dir = tmp_path / "coverage_gt" / run.run_id
    rec = Recorder(run_dir)
    world = FakeWorld(run, rec, damage=task)
    agent = AgentFactory("coverage_gt")(run)
    asyncio.run(agent.run(world))
    write_meta(rec, run, agent.describe(), world.targets, world.t_ns,
               extra={"damage": task.meta(), "fires": run.resolved_fires(terrain),
                      "mission_spec": world.mission.record()})
    rec.close()
    return run_dir, score_run_dir(run_dir), task


def _rescore(run_dir, reports):
    (run_dir / "damage.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reports), encoding="utf-8")
    return score_run_dir(run_dir)


def _frame_over(run_dir, n, e):
    frames = [json.loads(x) for x in (run_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    return min(frames, key=lambda f: np.hypot(f["cam_pos"][0] - n, f["cam_pos"][1] - e))


def _report(kind, frame, **kw):
    return {"t": frame["t"], "t_report": frame["t"], "frame_id": frame["frame_id"], "kind": kind,
            "confidence": 1.0, "note": "", **kw}


def test_the_oracle_maps_the_area_its_size_and_the_fires(tmp_path, fire_run, damage_sim_config):
    run_dir, res, task = _fly(tmp_path, fire_run, damage_sim_config)
    d = res["metrics"]["damage"]
    assert d["components"] == {"areas": 1.0, "size": 1.0, "fires": 1.0} and d["score"] == 100.0
    assert d["fires"]["found"] == 2 and d["fires"]["false_alarms"] == 0 and d["fires"]["kind_accuracy"] == 1.0
    assert d["size"]["debris"]["error_pct"] == 0.0 and d["violations"] == []
    told = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))["mission_spec"]["damage"]
    assert told["products"] == ["areas", "size", "fires"] and told["fire_kinds"] == ["flaming", "smouldering"]


def test_the_oracle_sees_a_fire_only_with_its_centre_in_the_photo(tmp_path, fire_run, damage_sim_config):
    """A large fire's flames can show at a photo's edge while its centre is outside it (wildfire_v0.3's first
    oracle flight, 2026-12-08): a report citing that photo would break the in-view rule, so the oracle waits."""
    from vivid2.damage.geometry import point_in_view

    run_dir, _, task = _fly(tmp_path, fire_run, damage_sim_config)
    frames = [json.loads(x) for x in (run_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    n, e = next(f for f in task.fires if f["id"] == "Fire01")["ned"][:2]
    over = _frame_over(run_dir, n, e)
    far = max(frames, key=lambda f: np.hypot(f["cam_pos"][0] - n, f["cam_pos"][1] - e))
    assert point_in_view(over, [n, e, 0.0], task.terrain) and not point_in_view(far, [n, e, 0.0], task.terrain)
    flames = {"Fire01": {"visible_px": 5000}}
    assert [x["id"] for x in task.observe(over, {}, 100, flames)["fires"]] == ["Fire01"]
    assert task.observe(far, {}, 100, flames)["fires"] == []
    assert task.observe(over, {}, 100, {"Fire01": {"visible_px": 50}})["fires"] == []  # too few pixels


def test_size_and_fire_scores(tmp_path, fire_run, damage_sim_config):
    run_dir, res, task = _fly(tmp_path, fire_run, damage_sim_config)
    true_ha = res["metrics"]["damage"]["size"]["debris"]["true_ha"]
    over_fire = _frame_over(run_dir, 30, 40)
    over_edge = _frame_over(run_dir, 66, 0)
    far = _frame_over(run_dir, -60, -60)
    lobe = [[16, -58], [44, -54], [50, -30], [46, -10], [28, -6], [18, -18], [12, -36]]
    reports = [
        _report("area", over_fire, area_class="debris", polygon_ne=lobe),
        _report("fire", over_fire, ned=[32, 43, 0], fire_kind="smouldering"),      # Fire01, wrong kind
        _report("fire", over_fire, ned=[31, 41, 0], fire_kind="flaming"),          # the same fire again
        _report("fire", over_fire, ned=[10, 30, 0], fire_kind="flaming"),          # nothing there
        _report("fire", over_edge, ned=[68, 1, 0], fire_kind="flaming"),           # outside the area: ignored
        _report("fire", far, ned=[-30, 60, 0], fire_kind="smouldering"),           # Fire02, not in that photo
        _report("fire", over_fire, ned=[30, 40, 0], fire_kind="embers"),           # unknown kind
    ]
    d = _rescore(run_dir, reports)["metrics"]["damage"]
    kinds = sorted(v["kind"] for v in d["violations"])
    assert kinds == ["damage_not_in_cited_frame", "invalid_damage_report"]
    fires = d["fires"]
    # found Fire01 (kind wrong); a false alarm, and two rule breaks counted as false alarms; Fire02 missed
    assert fires["found"] == 1 and fires["false_alarms"] == 3 and fires["kind_accuracy"] == 0.0
    assert fires["missed"] == ["Fire02"] and fires["outside_aoi"] == ["Fire03"]
    assert d["components"]["fires"] == pytest.approx(f1(1, 4, 2))
    size = d["size"]["debris"]
    assert size["reported_ha"] > 0 and abs(size["error_pct"]) < 25
    assert d["components"]["size"] == pytest.approx(1 - abs(size["reported_ha"] - true_ha) / true_ha, abs=1e-3)
    # twice the true area scores 0; none scores 0
    nothing = _rescore(run_dir, [])["metrics"]["damage"]
    assert nothing["components"]["size"] == 0.0 and nothing["size"]["debris"]["error_pct"] == -100.0
    big = [[-70, -70], [70, -70], [70, 70], [-70, 70]]
    assert _rescore(run_dir, [_report("area", far, area_class="debris", polygon_ne=big)]
                    )["metrics"]["damage"]["components"]["size"] == 0.0


def test_the_size_counts_reported_ground_the_drone_did_not_photograph(tmp_path, fire_run, damage_sim_config):
    """Areas score only where the drone looked; the size is the area the reports cover, looked at or not
    (an outline may close the fire's perimeter across ground the drone did not see)."""
    run_dir, res, task = _fly(tmp_path, fire_run, damage_sim_config)
    over_fire = _frame_over(run_dir, 30, 40)
    outside = [[-200, -200], [-190, -200], [-190, -190], [-200, -190]]  # outside the area of interest: no cells
    lobe = [[16, -58], [44, -54], [50, -30], [46, -10], [28, -6], [18, -18], [12, -36]]
    a = _rescore(run_dir, [_report("area", over_fire, area_class="debris", polygon_ne=lobe)])["metrics"]["damage"]
    b = _rescore(run_dir, [_report("area", over_fire, area_class="debris", polygon_ne=lobe),
                           _report("area", over_fire, area_class="debris", polygon_ne=outside)])["metrics"]["damage"]
    assert a["size"] == b["size"]  # only the area of interest counts


def test_a_fire_report_is_recorded_with_its_kind():
    rec = damage_record(FireReport([1.0, 2.0, 0.0], "flaming", 7, 10**9, note="front"))
    assert rec == {"kind": "fire", "ned": [1.0, 2.0, 0.0], "fire_kind": "flaming", "frame_id": 7,
                   "confidence": 1.0, "note": "front"}


def test_runs_with_other_damage_tasks_get_no_fire_or_size_keys(root, damage_sim_config):
    run = Scenario.load(root / "scenarios/landslide/testyard_damage_01.jsonc").expand()[0]
    terrain = TerrainModel.flat(0.0)
    task = DamageTask.for_run(run.spec, damage_sim_config, terrain, run.resolved_clues(terrain),
                              run.resolved_buried(terrain), run.resolved_fires(terrain))
    assert "fire_tolerance_m" not in task.meta() and "fire_kinds" not in task.mission_view()
    assert task.fires == [] and task.other_fires == []


# -- the VLM damage mapper -----------------------------------------------------------------------------

def test_the_vlm_mapper_reports_fires_like_clues():
    from test_damage_vlm import Scripted, _frame, _mission

    from vivid2.stack.reference.damage_vlm import VLMDamageMapper, damage_schema, load_damage_prompt

    schema = damage_schema(["areas", "size", "fires"], ["burnt"], [], ["flaming", "smouldering"])
    assert schema["required"] == ["areas", "fires", "summary"]
    assert schema["properties"]["fires"]["items"]["properties"]["kind"]["enum"] == ["flaming", "smouldering"]
    intro, sections = load_damage_prompt("wildfire_sar")
    assert {"areas", "fires", "end"} <= set(sections) and "{fire_kinds}" in sections["fires"]

    seen = {"areas": [{"area_class": "burnt", "cells": ["F5"]}], "summary": "",
            "fires": [{"kind": "flaming", "point": [500, 500], "description": "flames"},
                      {"kind": "embers", "point": [100, 100], "description": "?"}]}
    m = _mission(products=("areas", "size", "fires"))
    m.mission = "wildfire_sar"
    m.damage.update(area_classes={"burnt": "ash"}, fire_kinds=["flaming", "smouldering"])
    mapper = VLMDamageMapper(Scripted([seen, seen]))
    photo = mapper.prepare(_frame(), m)
    assert "flaming, smouldering" in photo.prompt and "burnt: ash" in photo.prompt and "{" not in photo.prompt
    reports, _, rec = mapper.observe(_frame(fid=1), m)
    assert [type(r).__name__ for r in reports] == ["FireReport"] and reports[0].kind == "flaming"
    assert np.allclose(reports[0].ned[:2], [0, 0], atol=0.5) and rec["ignored"]
    reports, _, rec = mapper.observe(_frame(fid=2), m)  # the same fire again
    assert reports == [] and rec["fires"][0]["repeat"]
    assert {type(r).__name__ for r in mapper.finish(m)} == {"AreaReport"}
