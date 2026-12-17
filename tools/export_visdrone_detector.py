"""Export a research-use aerial detector (``detectors.py`` entries with an ``export`` block) to ONNX.

VIVID 2 does not redistribute these weights: they are AGPL-3.0 and trained on VisDrone, which is
CC BY-NC-SA 3.0 (non-commercial research only). This script makes the ONNX file on your machine:

1. downloads the authors' ``model.safetensors`` at the pinned Hugging Face revision and checks its
   SHA-256 (the pickled ``best.pt`` is never loaded: unpickling runs code);
2. builds the network from Ultralytics' own architecture file (``yolo11m.yaml`` ...) with the
   checkpoint's class count, and loads the weights: every tensor must match by name and shape;
3. exports ONNX (640 px, static shape, raw head in the YOLOv8 layout, NMS left to VIVID 2) into the
   VIVID 2 detector cache, with an export record next to it (source, hashes, versions), which
   ``resolve_detector`` checks on every load.

It needs a Python with ultralytics, torch, onnx, onnxslim, safetensors and onnxruntime, kept apart
from the vivid2 environment (only one onnxruntime package may be installed there):

    python -m venv .venv-export
    .venv-export\\Scripts\\pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv-export\\Scripts\\pip install ultralytics onnx onnxslim safetensors onnxruntime
    .venv-export\\Scripts\\python tools/export_visdrone_detector.py visdrone-yolo11m

Set ``VIVID2_CACHE`` the same way as for vivid2 if you use a custom cache.
"""
import argparse
import json
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import vivid2  # noqa: F401
except ImportError:  # the export environment does not install vivid2: use this checkout's (stdlib-only) registry
    sys.path.insert(0, str(ROOT / "src"))

from vivid2.stack.reference.detectors import KNOWN_DETECTORS, detector_cache, export_record_path  # noqa: E402
from vivid2.unreal_setup import sha256_file  # noqa: E402

VISDRONE_NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus",
                  "motor", "others"]
IMGSZ = 640
OPSET = 17


def download(url: str, dest: Path, sha256: str) -> None:
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)
    got = sha256_file(dest)
    if got != sha256:
        dest.unlink()
        raise SystemExit(f"error: {url} has SHA-256 {got}, expected {sha256}")


def head_classes(state) -> int:
    """The class count from the detection head's last class convolution (model.<last>.cv3.0.2.weight)."""
    last = max(int(k.split(".")[1]) for k in state if k.startswith("model."))
    return int(state[f"model.{last}.cv3.0.2.weight"].shape[0])


def build(arch: str, state):
    """The Ultralytics DetectionModel for ``arch`` with the checkpoint's weights; every tensor must match."""
    import torch
    from ultralytics.nn.tasks import DetectionModel

    nc = head_classes(state)
    model = DetectionModel(arch, nc=nc, verbose=False)
    own = model.state_dict()
    missing, extra = sorted(set(own) - set(state)), sorted(set(state) - set(own))
    wrong = sorted(k for k in set(own) & set(state) if tuple(own[k].shape) != tuple(state[k].shape))
    if missing or extra or wrong:
        raise SystemExit(f"error: the weights do not fit {arch} (nc={nc}): missing {missing[:5]}, "
                         f"unexpected {extra[:5]}, wrong shape {wrong[:5]}")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()}, strict=True)
    model.float().eval()
    model.names = dict(enumerate(VISDRONE_NAMES if nc == len(VISDRONE_NAMES) else [str(i) for i in range(nc)]))
    with torch.no_grad():
        model(torch.zeros(1, 3, IMGSZ, IMGSZ))  # builds the head's anchors; fails early on a broken model
    return model, nc


def export_one(name: str) -> Path:
    entry = KNOWN_DETECTORS.get(name)
    if entry is None or "export" not in entry:
        exportable = sorted(k for k, e in KNOWN_DETECTORS.items() if "export" in e)
        raise SystemExit(f"error: {name!r} is not exported locally; choose from {exportable}")
    src = entry["export"]
    import onnxruntime as ort
    import torch
    import ultralytics
    from safetensors.torch import load_file
    from ultralytics import YOLO

    print(f"{name}: {entry['license']}")
    dest = detector_cache() / entry["file"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        weights = tmp / src["file"]
        download(f"https://huggingface.co/{src['repo']}/resolve/{src['revision']}/{src['file']}", weights,
                 src["sha256"])
        model, nc = build(src["arch"], load_file(str(weights)))
        # The wrapper builds a fresh 80-class model; ours takes its place with the same settings it gave its own.
        wrapper = YOLO(src["arch"], task="detect")
        model.args, model.task = dict(wrapper.model.args, imgsz=IMGSZ), wrapper.model.task
        model.pt_path = str(tmp / f"{name}.pt")  # where the exporter names its output (nothing is written there)
        wrapper.model = model
        # nms left at None: the raw (one-to-many) head, also for YOLO26, whose NMS-free branch stays off
        out = Path(wrapper.export(format="onnx", imgsz=IMGSZ, opset=OPSET, simplify=True, dynamic=False,
                                  device="cpu"))
        session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        shape = list(session.run(None, {session.get_inputs()[0].name:
                                        torch.zeros(1, 3, IMGSZ, IMGSZ).numpy()})[0].shape)
        if shape != [1, 4 + nc, (IMGSZ // 8) ** 2 + (IMGSZ // 16) ** 2 + (IMGSZ // 32) ** 2]:
            raise SystemExit(f"error: {out.name} gives output {shape}, not the YOLOv8 layout [1, {4 + nc}, 8400]")
        sha = sha256_file(out)
        out.replace(dest)
    record = {
        "name": name, "repo": src["repo"], "revision": src["revision"], "source_file": src["file"],
        "source_sha256": src["sha256"], "arch": src["arch"], "classes": model.names, "onnx_sha256": sha,
        "output_shape": shape, "imgsz": IMGSZ, "opset": OPSET, "license": entry["license"],
        "ultralytics": ultralytics.__version__, "torch": torch.__version__,
        "exported": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    export_record_path(dest).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: {dest} (output {shape}, SHA-256 {sha[:8]})")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="detector names from detectors.py, or 'all'")
    args = ap.parse_args()
    names = sorted(k for k, e in KNOWN_DETECTORS.items() if "export" in e) if args.names == ["all"] else args.names
    for name in names:
        export_one(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
