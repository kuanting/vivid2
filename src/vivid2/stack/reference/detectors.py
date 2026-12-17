"""Named detector weights for the YOLO baseline.

The default, YOLOX-s, is permissively licensed (Apache-2.0) and downloaded on first use, so
results with it can be published with VIVID 2 without conditions.

The ``use: "research"`` entries are aerial detectors trained on VisDrone. VisDrone is CC BY-NC-SA
3.0 and the weights are AGPL-3.0, so they are for non-commercial research only and never the
default. VIVID 2 does not redistribute them: either they are downloaded from their authors'
page, or ``tools/export_visdrone_detector.py`` turns the authors' ``model.safetensors`` into
ONNX in the local cache (entries with an ``export`` block). Any other ONNX detector can be
passed as a file path instead of a name.

``threshold`` is the detection score that counts as a find. Calibrating it on frames the
benchmark does not use (tools/calibrate_detector.py on the ForestSAR_Open/_Dense survey-dip
frames, 2026-11-07) gave no usable operating point. YOLOX-s found the lying red-jacket hiker
in 0 of 12 survey frames and at most 3 of 19 low frames. So yolox-s keeps the conventional
0.3, untuned on the benchmark.

For information only, on the benchmark scenarios' own frames at 0.3:
- survey frames (55 m): recall 0/104;
- low frames (close looks and dips): recall 18/54, precision 0.47.

The research-use entries keep the conventional 0.3 too, not calibrated. Offline on 4,223 saved
benchmark frames (2026-12-17, information only; a detection counts only on the person), at 0.3 they
saw 6-15% of the hikers visible from 40 m or more, against 3% for yolox-s, with 0.17-8 false alarms
per frame against 0.07 (table in docs/architecture.md).

``classes`` are the model's output classes that count as a person (default ``[0]``, COCO's
person). VisDrone has two: 0 "pedestrian" (standing or walking) and 1 "people" (other poses,
such as sitting or lying).
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

from vivid2.unreal_setup import cache_root, sha256_file

VISDRONE_LICENSE = ("research use only: AGPL-3.0 weights trained on VisDrone (CC BY-NC-SA 3.0, "
                    "non-commercial)")


def _visdrone_export(repo: str, revision: str, sha256: str, arch: str) -> Dict[str, Any]:
    """An entry exported from a dronefreak/visdrone-* model card's safetensors (tools/export_visdrone_detector.py)."""
    name = repo.split("/")[-1]
    return {
        "export": {"repo": repo, "revision": revision, "file": "model.safetensors", "sha256": sha256,
                   "arch": arch},
        "file": f"{name}.onnx",
        "format": "yolov8",
        "classes": [0, 1],
        "use": "research",
        "license": VISDRONE_LICENSE,
        "source": f"{arch.split('.')[0].upper()} trained on VisDrone2019-DET (https://huggingface.co/{repo})",
        "threshold": 0.3,
    }


KNOWN_DETECTORS: Dict[str, Dict[str, Any]] = {
    "yolox-s": {
        "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        "sha256": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        "file": "yolox_s.onnx",
        "format": "yolox",
        "license": "Apache-2.0",
        "source": "YOLOX-s (Megvii), COCO-trained",
        "threshold": 0.3,
    },
    "visdrone-yolo11s": _visdrone_export(
        "dronefreak/visdrone-yolo11s", "9889e4c512f0fcad78febac54a34fba5477992f6",
        "0bb8bb215205ef93ecc789f8398190691326a6e4a552d5731da07c6bc61a7ec8", "yolo11s.yaml"),
    "visdrone-yolo11m": _visdrone_export(
        "dronefreak/visdrone-yolo11m", "21539fa743cbbb3158f5ac4c38c96a00da7ff1d2",
        "d462a9c964f8ef30f97b83f8284c45e96dd52a2162e5006a288d7494f31e3ad0", "yolo11m.yaml"),
    "visdrone-yolo26m": _visdrone_export(
        "dronefreak/visdrone-yolo26m", "732bccea926400b9b77fbb9202f46f62c35d7f4f",
        "b2044d137660c08c344004d97263009c4a957e9bbdec5f858336594b84e96724", "yolo26m.yaml"),
    "aeroedge-yolo11n": {
        "url": "https://huggingface.co/pavanyadava07/aeroedge-yolo11n/resolve/"
               "675ea1554514faa40f37756292ef9793b79edcae/aero_fp32.onnx",
        "sha256": "b50972cf849fd58d671273e8c3e8002f682acb028422a60f2a3ea2a4e6e482c5",
        "file": "aeroedge_yolo11n_fp32.onnx",
        "format": "yolov8",
        "classes": [0],
        "use": "research",
        "license": "research use only: AGPL-3.0 weights trained on VisDrone (CC BY-NC-SA 3.0) and DOTA (academic use)",
        "source": "YOLO11n trained on VisDrone + DOTA tiles (https://huggingface.co/pavanyadava07/aeroedge-yolo11n)",
        "threshold": 0.3,
    },
}
DEFAULT_DETECTOR = "yolox-s"
EXPORT_TOOL = "tools/export_visdrone_detector.py"


def detector_cache() -> Path:
    return cache_root().parent / "detectors"


def export_record_path(onnx_path: Path) -> Path:
    """The JSON written next to an exported ONNX: where it came from and its own SHA-256."""
    return onnx_path.with_suffix(".export.json")


def _resolve_export(name: str, entry: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    src = entry["export"]
    dest = detector_cache() / entry["file"]
    record_path = export_record_path(dest)
    how = f"export it first: python {EXPORT_TOOL} {name} (needs ultralytics; docs/architecture.md, YOLO baseline)"
    if not dest.is_file() or not record_path.is_file():
        raise ValueError(f"{name} is made locally from {src['repo']}, not downloaded: {how}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("source_sha256") != src["sha256"]:
        raise ValueError(f"{dest} was exported from other weights than {src['repo']}@{src['revision'][:8]}: {how}")
    got = sha256_file(dest)
    if got != record.get("onnx_sha256"):
        raise ValueError(f"{dest} has SHA-256 {got}, but its export record says {record.get('onnx_sha256')}: {how}")
    return str(dest), {"name": name, **entry, "sha256": got}


def resolve_detector(name_or_path: str, progress: Callable[[str], None] = print) -> Tuple[str, Dict[str, Any]]:
    """The weights' local path and their registry entry (``{"name": ...}`` only for a plain file).

    A known name is downloaded into the VIVID 2 cache (``VIVID2_CACHE`` or %LOCALAPPDATA%\\VIVID2)
    on first use and checked against its SHA-256 every time. An ``export`` entry must have been
    exported with ``tools/export_visdrone_detector.py``; it is checked against its export record.
    Research-use weights print their licence each time they are loaded.
    """
    entry = KNOWN_DETECTORS.get(name_or_path)
    if entry is None:
        path = Path(name_or_path)
        if not path.is_file():
            raise ValueError(f"detector {name_or_path!r} is neither a file nor one of {sorted(KNOWN_DETECTORS)}")
        return str(path), {"name": path.stem, "sha256": sha256_file(path)}
    if entry.get("use") == "research":
        progress(f"{name_or_path}: {entry['license']}")
    if "export" in entry:
        return _resolve_export(name_or_path, entry)
    dest = detector_cache() / entry["file"]
    if not dest.is_file() or sha256_file(dest) != entry["sha256"]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        progress(f"downloading {name_or_path} ({entry['license']}) from {entry['url']}")
        urllib.request.urlretrieve(entry["url"], tmp)
        got = sha256_file(tmp)
        if got != entry["sha256"]:
            tmp.unlink()
            raise ValueError(f"{name_or_path}: downloaded file has SHA-256 {got}, expected {entry['sha256']}")
        tmp.replace(dest)
    return str(dest), {"name": name_or_path, **entry}
