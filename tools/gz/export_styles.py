"""Copy each map's trails from its layout (unreal/VIVID2Env/SourceData/<map>/layout.json) into
src/vivid2/gz/styles/<map>.json, which ships with the vivid2 package (VIVID 2 Gz's world builder reads it).

    python tools/gz/export_styles.py ForestTaiwan
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

for name in sys.argv[1:] or ["ForestTaiwan"]:
    lay = json.loads((ROOT / f"unreal/VIVID2Env/SourceData/{name}/layout.json").read_text(encoding="utf-8"))
    t = lay["trail"]
    out = {"map": name, "source": f"unreal/VIVID2Env/SourceData/{name}/layout.json (trail)",
           "trails": [{"width_m": t["width_m"], "soft_m": t["soft_m"],
                       "polylines_ne": [[[round(float(a), 2), round(float(b), 2)] for a, b in line]
                                        for line in t["polylines_ne"]]}]}
    dst = ROOT / f"src/vivid2/gz/styles/{name}.json"
    dst.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    print(dst)
