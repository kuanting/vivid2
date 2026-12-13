"""The AI pilot (vivid2.stack.reference.ai_pilot): the model's decisions are flown as made, safely, and recorded."""
import asyncio
import json

import numpy as np
import pytest

from conftest import FakeWorld, write_meta
from pilot_fakes import PilotWorld, ScriptedPilot, lanes
from vivid2.metrics import compute_all
from vivid2.recorder import Recorder
from vivid2.registry import AgentFactory
from vivid2.runner import score_run_dir
from vivid2.scenario import Scenario
from vivid2.stack.reference.ai_pilot import (CLOSEUP_SCHEMA, PHOTO_SCHEMA, PLAN_SCHEMA, PilotAgent, PilotLimits,
                                          PilotReasoner, into_polygon)
from vivid2.stack.reference.reasoners import load_prompt
from vivid2.vlm.base import VLMError, VLMProvider

ROOT_SCEN = "scenarios/forest_sar/{}.jsonc"


def _run(root, name="blocks_hiker_02"):
    return Scenario.load(root / ROOT_SCEN.format(name)).expand(seeds=[0])[0]


def _fly(tmp_path, root, scenario="blocks_hiker_02", link=False, limits=None, world_kw=None, **model_kw):
    run = _run(root, scenario)
    rec = Recorder(tmp_path / run.run_id)
    world = PilotWorld(run, rec, link=link, **(world_kw or {}))
    model = ScriptedPilot(world, **model_kw)
    agent = PilotAgent("ai_pilot-scripted", PilotReasoner(model, mission=run.spec["mission"]), frame_period_s=0.0,
                       limits=limits)
    asyncio.run(agent.run(world))
    write_meta(rec, run, agent.describe(), world.targets, world.t_ns,
               "timeout" if world.elapsed_s() >= world.mission.timeout_s else "completed",
               control_link=link)
    rec.close()
    return score_run_dir(rec.run_dir), world, rec, model


def _stream(rec, name):
    p = rec.run_dir / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def _events(rec, kind):
    return [e for e in _stream(rec, "events") if e.get("kind") == kind]


def test_pilot_plans_inspects_reports_and_returns_to_its_route(tmp_path, root):
    result, world, rec, model = _fly(tmp_path, root)
    mi, pi = result["metrics"]["mission"], result["metrics"]["ai_pilot"]
    assert mi["targets_found"] == 2 and mi["false_alarms"] == 0
    assert pi["looks"] == 2 and pi["reports_after_look"] == 2 and pi["reports_direct"] == 0
    assert pi["rejoin_choices"] == {"return": 2} and pi["skipped_m"] == 0.0
    assert pi["plan_calls"] == 2 and pi["plan_actions"] == {"fly": 1, "end_mission": 1}
    assert pi["ended_by"] == "ai" and pi["heights_m"] == [40.0]
    assert pi["look_time_s"] > 0 and len(pi["look_times_s"]) == 2 and pi["rejoin_time_s"] > 0
    # back to where it left the route, at the route's height
    for start, end in zip(_events(rec, "verify_start"), _events(rec, "rejoin_end")):
        assert end["choice"] == "return"
    gotos = [e for e in _events(rec, "goto")]
    assert any(abs(g["target"][2] - (-40.0)) < 1e-6 for g in gotos)
    # the whole route was flown: the first plan's lanes end where the drone's survey ended
    assert result["metrics"]["planning"]["coverage_pct"] > 95
    assert result["metrics"]["safety"]["returned_home"]
    # no link: it flew home after ending
    assert _events(rec, "rtl")


def test_skip_is_recorded_with_the_metres_left_out(tmp_path, root):
    result, _, rec, _ = _fly(tmp_path, root, after="skip")
    pi = result["metrics"]["ai_pilot"]
    assert pi["rejoin_choices"].get("skip", 0) >= 1
    assert pi["skipped_m"] > 0


def test_direct_reports_need_no_closer_look(tmp_path, root):
    result, _, rec, model = _fly(tmp_path, root, photo_action="report")
    pi = result["metrics"]["ai_pilot"]
    assert pi["looks"] == 0 and pi["reports_direct"] == 2
    assert result["metrics"]["mission"]["targets_found"] == 2
    # a person once reported is listed in later prompts where it shows, and not reported again
    assert any("P1 (reported) near point" in p for s, p, _ in model.prompts if "action" in s["properties"])
    assert len(_stream(rec, "reports")) == 2


def test_the_models_point_is_used_even_when_it_is_unsure(tmp_path, root):
    # "inspect" or "report" with target_found false is still the model's decision (forest_sar_v0.2, 2026-12-03:
    # an unsure "inspect" on a red speck was dropped)
    result, _, rec, _ = _fly(tmp_path, root, unsure=True)
    pi = result["metrics"]["ai_pilot"]
    assert pi["looks"] == 2 and pi["reports_after_look"] == 2 and not _events(rec, "pilot_ignored")
    assert result["metrics"]["mission"]["targets_found"] == 2
    result, _, rec, _ = _fly(tmp_path / "direct", root, unsure=True, photo_action="report")
    assert result["metrics"]["ai_pilot"]["reports_direct"] == 2 and result["metrics"]["mission"]["targets_found"] == 2


def test_plan_repairs_are_recorded_and_told(tmp_path, root):
    far = {"action": "fly", "height_m": 300, "waypoints": [[500, 0], [0, 0], "x"], "note": ""}
    result, world, rec, model = _fly(tmp_path, root, plans=[far])
    plan = _stream(rec, "plans")[0]
    assert plan["height_m"] == 120.0
    assert any("moved 1 waypoints into the search area" in r for r in plan["repairs"])
    assert any("unreadable" in r for r in plan["repairs"]) and any("120" in r for r in plan["repairs"])
    assert plan["route"][0][0] <= 80 - 2.0 + 1e-6  # just inside the north edge
    second = [p for s, p, _ in model.prompts if "waypoints" in s["properties"]][1]
    assert "What the autopilot changed since your last plan" in second


def test_unusable_plans_get_one_retry_then_the_drone_stays_down(tmp_path, root):
    bad = {"action": "hover", "height_m": 50, "waypoints": [], "note": ""}
    result, world, rec, model = _fly(tmp_path, root, plans=[bad, dict(bad)])
    plans = _stream(rec, "plans")
    assert [p["attempt"] for p in plans] == [1, 2] and all(p["problems"] for p in plans)
    assert "could not be used" in model.prompts[1][1]
    assert not _events(rec, "takeoff") and not _events(rec, "rtl")
    assert result["metrics"]["ai_pilot"]["ended_by"] == "no_plan"


def test_plan_limit(tmp_path, root):
    result, _, rec, model = _fly(tmp_path, root, limits=PilotLimits(max_plans=1))
    assert len(_stream(rec, "plans")) == 1 and _events(rec, "plan_limit")
    assert result["metrics"]["ai_pilot"]["ended_by"] == "no_plan"


def test_replan_after_a_look_flies_the_new_route(tmp_path, root):
    run = _run(root)
    poly = run.spec["search_area"]["polygon_ne"]
    first = {"action": "fly", "height_m": 40, "waypoints": lanes(poly, 40), "note": ""}
    second = {"action": "fly", "height_m": 60, "waypoints": [[0, 0], [10, 10]], "note": "new"}
    result, _, rec, _ = _fly(tmp_path, root, after="replan", plans=[first, second])
    pi = result["metrics"]["ai_pilot"]
    assert pi["rejoin_choices"].get("replan") and pi["routes"] >= 2 and 60.0 in pi["heights_m"]
    assert _events(rec, "rejoin_end")[0]["outcome"] == "new_route"


def test_with_a_link_the_mission_ends_when_everyone_is_found(tmp_path, root):
    result, world, rec, _ = _fly(tmp_path, root, link=True)
    assert result["metrics"]["mission"]["targets_found"] == 2
    assert not _events(rec, "rtl")  # no flight home with a link


def test_routes_keep_clear_of_measured_trees(tmp_path, root):
    # 35 m trees everywhere: a 40 m route must be raised over what the depth camera has measured
    second = {"action": "fly", "height_m": 40, "waypoints": [[60, -60], [60, 60]], "note": ""}
    run = _run(root)
    first = {"action": "fly", "height_m": 40, "waypoints": lanes(run.spec["search_area"]["polygon_ne"], 40), "note": ""}
    result, _, rec, _ = _fly(tmp_path, root, plans=[first, second, {"action": "end_mission", "height_m": 0,
                                                                     "waypoints": [], "note": ""}],
                             world_kw={"surface": lambda n, e: np.full(np.shape(n), 35.0), "surface_max_m": 36.0,
                                       "width": 320, "height": 240}, photo_action="continue")
    routes = _events(rec, "route_set")
    assert routes[1]["raised"]["trees"] > 0
    assert result["metrics"]["safety"]["collisions"] == 0


def test_photo_prompt_is_the_vlm_judgement_without_next_action(root):
    run = _run(root)
    from vivid2.runner import mission_spec
    m = mission_spec(run)
    r = PilotReasoner(None, mission="forest_sar")
    text = r.judgement_prompt(m, 40.0)
    vlm = load_prompt("forest_sar").format(altitude_m=40.0, brief=m.brief, detections_block="")
    assert "next_action" not in text
    assert text.rstrip("\n") == "\n".join(l for l in vlm.split("\n") if not l.startswith("- next_action:")).rstrip("\n")
    for mission in ("forest_sar", "wildfire_sar", "landslide_sar", "avalanche_sar"):
        assert sum(l.startswith("- next_action:") for l in load_prompt(mission).split("\n")) == 1


def test_schemas_are_closed():
    for s in (PHOTO_SCHEMA, CLOSEUP_SCHEMA, PLAN_SCHEMA):
        assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])


def test_a_failed_photo_call_is_an_abstention_and_the_drone_flies_on(tmp_path, root):
    run = _run(root)
    rec = Recorder(tmp_path / run.run_id)
    world = PilotWorld(run, rec)
    model = ScriptedPilot(world)

    class Flaky(VLMProvider):
        model = "flaky"

        def query(self, images, prompt, schema, system=None):
            if "waypoints" in schema["properties"]:
                return model.query(images, prompt, schema, system)
            raise VLMError("overloaded")

    agent = PilotAgent("ai_pilot-flaky", PilotReasoner(Flaky(), mission="forest_sar"), frame_period_s=0.0)
    asyncio.run(agent.run(world))
    decisions = _stream(rec, "decisions")
    assert decisions and all(d["output"].get("error") for d in decisions)
    assert all(d["output"]["action"] is None for d in decisions)


def test_into_polygon():
    poly = np.array([[-80, -80], [80, -80], [80, 80], [-80, 80]], float)
    p, d = into_polygon([0, 0], poly, 2.0)
    assert d == 0 and list(p) == [0, 0]
    p, d = into_polygon([200, 10], poly, 2.0)
    assert p[0] == pytest.approx(78.0, abs=0.5) and d > 100


def test_registry_builds_the_pilot_and_refuses_what_it_does_not_support(root, monkeypatch):
    from vivid2 import registry

    class Stub:
        model = "claude-opus-5-5"

        def fingerprint(self):
            return {"provider": "stub", "model": self.model}

    monkeypatch.setattr(registry, "make_vlm", lambda opts, closed_loop=False: Stub())
    f = AgentFactory("ai_pilot", {})
    assert f.name == "ai_pilot-claude-opus-5-5"
    agent = f(_run(root))
    assert isinstance(agent, PilotAgent)
    d = agent.describe()
    assert d["pilot"] == "ai" and d["limits"]["min_height_m"] == 40.0 and len(d["prompts"]) == 12
    for opts in ({"dip": "on"}, {"verify": "on"}, {"team": "central"}, {"vlm_tiles": "2x2"}, {"zoom": "on"}):
        with pytest.raises(ValueError):
            AgentFactory("ai_pilot", opts)


def test_runs_without_plans_have_no_pilot_metrics(tmp_path, root):
    from vivid2.stack.reference.agents import SearchAgent
    from vivid2.stack.reference.perception import GroundTruthPerception
    from vivid2.stack.reference.planners import LawnmowerPlanner
    from vivid2.stack.reference.reasoners import DetectionThresholdReasoner

    run = _run(root, "blocks_hiker_01")
    rec = Recorder(tmp_path / run.run_id)
    world = FakeWorld(run, rec)
    agent = SearchAgent("gt", LawnmowerPlanner(), DetectionThresholdReasoner(0.5),
                        GroundTruthPerception(run.resolved_targets()), frame_period_s=0.0)
    asyncio.run(agent.run(world))
    write_meta(rec, run, agent.describe(), world.targets, world.t_ns)
    rec.close()
    assert "ai_pilot" not in compute_all(rec.run_dir)
    assert not (rec.run_dir / "plans.jsonl").exists()


def test_map_images_are_saved_with_the_run(tmp_path, root):
    _, _, rec, model = _fly(tmp_path, root)
    plans = _stream(rec, "plans")
    for p in plans:
        assert len(p["maps"]) == 2
        for rel in p["maps"]:
            assert (rec.run_dir / rel).stat().st_size > 1000
    assert all(n == 2 for s, _, n in model.prompts if "waypoints" in s["properties"])


def test_every_photo_call_is_recorded_with_its_prompt_reply_and_image(tmp_path, root):
    # frames larger than the close-up crop, so close-ups are crops and are saved beside the frame bank
    _, world, rec, model = _fly(tmp_path, root, world_kw={"width": 1920, "height": 1440})
    calls = [(s, p) for s, p, _ in model.prompts if "waypoints" not in s["properties"]]
    ds = [d for d in _stream(rec, "decisions") if d["layer"] == "reasoner"]
    assert len(ds) == len(calls) and [d["prompt"] for d in ds] == [p for _, p in calls]
    frames = {f["frame_id"] for f in _stream(rec, "frames")}
    for d in ds:
        assert d["frame_id"] in frames and d["reply"]["reason"] == "scripted"
        assert d["output"]["reason"] == "scripted"
        x0, y0, w, h, sx, sy = d["view"]
        if d["phase"] == "survey":
            assert (x0, y0) == (0, 0) and "image" not in d
        else:
            assert (rec.run_dir / d["image"]).stat().st_size > 1000 and d["image"].startswith("agent_files/")
            assert "pilot_views/look_" in d["image"] and abs(sx - 1.0) < 1e-6
    assert any(d["phase"] == "verify" for d in ds)


def test_scorecard_shows_the_pilot_decisions_and_counts_plan_costs(tmp_path, root):
    from vivid2.report import write_report

    result, _, rec, _ = _fly(tmp_path, root)
    page = write_report(tmp_path).read_text(encoding="utf-8")
    assert "AI pilot decisions" in page and "return 2" in page
    plan_cost = result["metrics"]["ai_pilot"]["plan_cost_usd"]
    photo_cost = result["metrics"]["reasoning"]["cost_usd"]
    assert f"{plan_cost + photo_cost:.3f}" in page


def test_a_replan_after_a_photo_hovers_and_keeps_the_route(tmp_path, root):
    run = _run(root)
    rec = Recorder(tmp_path / run.run_id)
    world = PilotWorld(run, rec)

    class OnceReplan(ScriptedPilot):
        asked = False

        def query(self, images, prompt, schema, system=None):
            props = schema["properties"]
            if "waypoints" in props and "You asked to plan again" in prompt:
                return {"action": "keep_route", "height_m": 0, "waypoints": [], "note": ""}, self.usage()
            out, usage = super().query(images, prompt, schema, system)
            if out.get("action") == "continue" and not self.asked and world.elapsed_s() > 30:
                self.asked = True
                out = {**out, "action": "replan"}
            return out, usage

    model = OnceReplan(world, photo_action="continue")
    agent = PilotAgent("ai_pilot-once", PilotReasoner(model, mission="forest_sar"), frame_period_s=0.0)
    asyncio.run(agent.run(world))
    write_meta(rec, run, agent.describe(), world.targets, world.t_ns, "completed")
    rec.close()
    result = score_run_dir(rec.run_dir)
    plans = _stream(rec, "plans")
    assert [p["trigger"] for p in plans] == ["start", "asked", "route_done"]
    assert plans[1]["action"] == "keep_route"
    assert result["metrics"]["planning"]["coverage_pct"] > 95  # no stretch of the route left without photos


def test_looks_from_high_up_measure_first(tmp_path, root):
    # from 100 m the depth camera does not reach the trees: the drone first comes down to 50 m above the spot
    result, _, rec, _ = _fly(tmp_path, root, height=100.0)
    points = _events(rec, "look_point")
    assert points and all(p["measured_first"] for p in points)
    gotos = _events(rec, "goto")
    assert any(abs(g["target"][2] - (-50.0)) < 0.5 for g in gotos)
    result40, _, rec40, _ = _fly(tmp_path / "low", root, height=40.0)
    assert not any(p["measured_first"] for p in _events(rec40, "look_point"))


def test_the_map_and_status_number_only_the_models_waypoints(tmp_path, root):
    run = _run(root)
    poly = run.spec["search_area"]["polygon_ne"]
    first = {"action": "fly", "height_m": 40, "waypoints": lanes(poly, 40), "note": ""}
    result, _, rec, model = _fly(tmp_path, root, after="replan",
                                 plans=[first, {"action": "keep_route", "height_m": 0, "waypoints": [], "note": ""}])
    plan_prompts = [p for s, p, _ in model.prompts if "waypoints" in s["properties"]]
    after_look = [p for p in plan_prompts if "after a closer look" in p][0]
    line = [l for l in after_look.split("\n") if l.startswith("Current route:")][0]
    nums = [int(x) for x in line.split("through your waypoints ")[1].split(" (")[0].split(", ")]
    assert nums == sorted(nums) and nums[-1] == len(first["waypoints"]) and len(nums) < len(first["waypoints"])


def test_closer_looks_stay_inside_the_area_and_above_what_was_measured(tmp_path, root):
    # a 'person' seen just outside the east edge: the drone looks from inside, the camera aimed out
    run = _run(root)
    rec = Recorder(tmp_path / run.run_id)
    world = PilotWorld(run, rec, targets=[{"id": "Out", "ned": [0.0, 95.0, 0.0]}])
    model = ScriptedPilot(world)
    agent = PilotAgent("ai_pilot-edge", PilotReasoner(model, mission="forest_sar"), frame_period_s=0.0)
    asyncio.run(agent.run(world))
    rec.close()
    points = _events(rec, "look_point")
    assert points and points[0]["moved_into_area"] and points[0]["look_at"][1] <= 78.1
    for p in _events(rec, "goto"):
        assert p["target"][1] <= 80 + 1e-6  # never east of the search area
