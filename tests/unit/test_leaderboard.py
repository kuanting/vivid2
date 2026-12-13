"""tools/leaderboard.py: boards from saved runs, always at the current scoring version."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

from conftest import FakeWorld, write_meta
from vivid2.recorder import Recorder
from vivid2.registry import AgentFactory
from vivid2.runner import score_run_dir
from vivid2.scoring import SCORING_VERSION
from vivid2.stack.base import Assessment, Reasoner, UsageStats
from vivid2.stack.reference.agents import SearchAgent
from vivid2.stack.reference.planners import LawnmowerPlanner

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import leaderboard as lb  # noqa: E402


class Blind(Reasoner):
    name = "blind"

    def assess(self, frame, detections, mission):
        return Assessment(False), UsageStats(model="claude-test-1-0", cost_usd=0.01)


def _fly(runs: Path, agent, run) -> Path:
    run_dir = runs / "board" / "blocks" / agent.name / run.run_id
    rec = Recorder(run_dir)
    world = FakeWorld(run, rec)
    asyncio.run(agent.run(world))
    write_meta(rec, run, agent.describe(), world.targets, world.t_ns)
    rec.close()
    score_run_dir(run_dir)
    return run_dir


def test_boards_rank_stacks_at_the_current_scoring_version(tmp_path, blocks_run, monkeypatch):
    oracle = _fly(tmp_path, AgentFactory("coverage_gt")(blocks_run), blocks_run)
    blind = _fly(tmp_path, SearchAgent("vlm-claude-test-1-0", LawnmowerPlanner(), Blind(), frame_period_s=0.0),
                 blocks_run)
    monkeypatch.setattr(lb, "campaign_scenarios", lambda campaign: {blocks_run.scenario_id})
    board = {"env": "Blocks", "title": "test", "campaign": "blocks_v0.1", "about": "A test.", "folders": ["board"]}

    rows = lb.board_rows(tmp_path, board)
    assert [r["stack"] for r in rows] == ["VLM search", "Oracle"]
    assert rows[0]["ranked"] and not rows[1]["ranked"]  # the oracle shows the best, unranked
    want = json.loads((blind / "result.json").read_text(encoding="utf-8"))
    assert want["scoring_version"] == SCORING_VERSION
    assert rows[0]["overall"] == pytest.approx(want["scores"]["overall"])

    # a result scored with an older version is rescored from its saved metrics
    old = dict(want, scores=dict(want["scores"], overall=99.0))
    old.pop("scoring_version")
    (blind / "result.json").write_text(json.dumps(old), encoding="utf-8")
    assert lb.board_rows(tmp_path, board)[0]["overall"] == pytest.approx(want["scores"]["overall"])

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{lb.START}\nold\n{lb.END}\nend\n", encoding="utf-8")
    assert lb.splice(readme, lb.table(rows, detail=False))
    text = readme.read_text(encoding="utf-8")
    assert "| 1 | VLM search |" in text and "| ref. | Oracle | ground truth |" in text and "old" not in text
    assert text.startswith("intro\n") and text.endswith(f"{lb.END}\nend\n")


def test_model_and_stack_names():
    assert lb.pretty("claude-opus-5-5") == "Claude Opus 5.5"
    assert lb.pretty("qwen2.5vl:7b") == "qwen2.5vl:7b"
    assert lb.stack_name("coverage_yolo-yolox-s-verify") == "Detector search + closer looks"
    assert lb.stack_name("ai_pilot-claude-opus-5-5") == "AI pilot"
    assert lb.stack_name("coverage_yolo-yolox-s-verify-zoom") == "Detector search + closer looks + zoom"
    assert lb.model_name("coverage_yolo-yolox-s", {}) == "YOLOX-s"
