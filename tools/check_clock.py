"""Can this PC fly fair runs with AI models? A short, free flight with a fake model (no API calls).

    python tools/check_clock.py [--think-s 4] [--mission-s 60] [--out runs/_check_clock]

Start the simulator on the campaign's map first (docs/unreal_versions.md). The fake model takes
``--think-s`` seconds to judge each photo for people and, in the background, to map damage, and
finds nothing. Each call must cost its own time in mission time whatever the PC (docs/rules.md,
Compute). Prints, by layer, mission time / model time of the calls (should be 1.0), and the PC's
clock rate (1.0 is real time). Exits 1 if calls are off by more than 10 % or lockstep was lost.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivid2.registry import AgentFactory  # noqa: E402
from vivid2.runner import execute_campaign  # noqa: E402
from vivid2.scenario import Campaign  # noqa: E402
from vivid2.stack.base import UsageStats  # noqa: E402
from vivid2.vlm.base import VLMProvider  # noqa: E402


def empty_reply(schema):
    """The emptiest answer a JSON schema allows: nothing found, nothing seen."""
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if isinstance(kind, list):
        if "null" in kind:
            return None
        kind = kind[0]
    if kind == "object":
        return {k: empty_reply(v) for k, v in schema.get("properties", {}).items() if k in schema.get("required", [])}
    return {"array": [], "string": "", "boolean": False, "null": None}.get(kind, schema.get("minimum", 0))


class FakeModel(VLMProvider):
    name = "fake"
    model = "fake"

    def __init__(self, think_s: float):
        self.think_s = think_s

    def query(self, images, prompt, schema, system=None):
        t0 = time.perf_counter()
        time.sleep(self.think_s)
        return empty_reply(schema), UsageStats(latency_s=time.perf_counter() - t0, model=self.model)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default=str(ROOT / "campaigns" / "wildfire_v0.3.jsonc"))
    ap.add_argument("--think-s", type=float, default=4.0)
    ap.add_argument("--mission-s", type=float, default=60.0)
    ap.add_argument("--out", default="runs/_check_clock")
    ap.add_argument("--address", default="127.0.0.1")
    ap.add_argument("--airsim-root", default=str(ROOT.parent / "ProjectAirSim"))
    args = ap.parse_args()

    campaign = Campaign.load(args.campaign)
    run = campaign.runs()[0]
    run.spec["limits"]["timeout_s"] = args.mission_s
    campaign.runs = lambda: [run]
    factory = AgentFactory("vlm", {"vlm": "local", "vlm_model": "fake"})
    factory._vlm = FakeModel(args.think_s)
    out = Path(args.out)
    results = asyncio.run(execute_campaign(campaign, factory, out, address=args.address, resume=False,
                                           airsim_root=args.airsim_root))
    if not results:
        print("no run finished (see above)", file=sys.stderr)
        return 1
    run_dir = out / campaign.name / factory.name / run.run_id
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    layers = {}
    for line in (run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d.get("latency_s") and d.get("response_s") is not None:
            layers.setdefault(d["layer"], []).append(d["response_s"] / d["latency_s"])
    ok = bool(layers) and meta["frame_timing"]["lockstep"]
    print(f"\nrun: {run_dir}\nGPU: {', '.join(meta['host'].get('gpus') or ['?'])}\nend: {meta['end_reason']}, "
          f"lockstep {'kept' if meta['frame_timing']['lockstep'] else 'LOST'}")
    for layer, r in layers.items():
        print(f"{layer}: {len(r)} calls, mission time / model time {statistics.median(r):.3f} "
              f"(min {min(r):.3f}, max {max(r):.3f})")
        ok = ok and 0.9 <= min(r) and max(r) <= 1.1
    for drone, st in meta["think"].items():
        print(f"{drone}: {json.dumps(st)}")
    print("OK: this PC charges model calls fairly" if ok else "NOT OK: do not compare this PC's runs with others")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
