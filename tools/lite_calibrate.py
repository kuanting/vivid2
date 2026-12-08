"""Calibrate the VIVID 2 Lite sensor model on VIVID 2 photos with ground truth, and report how well it agrees.

For every recorded Payload photo of a map with Lite rasters, and every person in the run, the tool predicts
the visible pixels and contrast the Lite model gives and pairs them with the photo's ground truth
(visible_px, contrast). It then fits

- each pose's projected area seen from above and from the side (people with a clear line of sight),
- the canopy extinction (people behind tree crowns) of each map with enough samples (``canopy_mu_map``: a
  forest of thin crowns on bare trunks lets more through than a dense one), and ``canopy_mu`` for the others,
- the fog extinction per metre: for each fog density from each person's contrast against range, and the one
  Lite uses (``fog_levels``) from how much lower contrast is in fog than in clear air over the same scenes,

and reports, on runs held out from the fit, how often Lite and VIVID 2 agree that a person is *visible* in a
photo and that a run *finds* a person (>= 2 visible photos).

    python tools/lite_calibrate.py --rasters <dir with <map>.npz> --runs C:/UnrealProjects/VIVID2/runs --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivid2.geo import focal_px, quat_to_rot  # noqa: E402
from vivid2.lite.core import POSES, Rasters, SensorParams, canopy_path_m, pose_class  # noqa: E402

MIN_CONTRAST = 6.0
EDGE_MARGIN = 0.03  # people this close to the image edge are cut off: left out of the area fit


def load_scenario_env(meta: dict) -> dict:
    """The run's environment block: the scenario file's, with the run's sweep overrides applied."""
    import commentjson

    src = Path(meta.get("scenario_source") or "")
    if not src.exists():
        group = src.parent.name
        src = ROOT / "scenarios" / group / src.name
    env = {}
    if src.exists():
        spec = commentjson.loads(src.read_text(encoding="utf-8"))
        env = json.loads(json.dumps(spec.get("environment") or {}))
    for k, v in (meta.get("params") or {}).items():
        if not k.startswith("environment."):
            continue
        cur = env
        parts = k.split(".")[1:]
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return env


def collect(roots, rasters: dict, params: SensorParams, fog_maps=()):
    """One sample per (photo, person in the photo). Maps in ``fog_maps`` have no rasters: their samples
    (canopy_m None) only feed the fog fit."""
    rows = []
    seen_runs = set()
    for root in roots:
        for meta_p in Path(root).rglob("meta.json"):
            run_dir = meta_p.parent
            if not (run_dir / "frames.jsonl").exists() or "openloop" in run_dir.parts:
                continue
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            r = rasters.get(meta.get("map"))
            if (r is None and meta.get("map") not in fog_maps) or not meta.get("targets"):
                continue
            key = (meta.get("run_id"), meta.get("config_hash"), meta.get("wall_start"))
            if key in seen_runs:
                continue
            seen_runs.add(key)
            env = load_scenario_env(meta)
            weather = env.get("weather") or {}
            fog = float(weather.get("fog", 0.0))
            snow = float(weather.get("snow", 0.0))
            tod = env.get("time_of_day", "")
            people = []
            for t in meta["targets"]:
                try:
                    pose = pose_class(t["asset"])
                except ValueError:
                    continue
                n, e, d = map(float, t["ned"])
                people.append((t["id"], pose, np.array([n, e, d - params.centre_m[pose]])))
            run_id = str(run_dir.relative_to(root)).replace("\\", "/")
            for line in (run_dir / "frames.jsonl").open(encoding="utf-8"):
                rec = json.loads(line)
                if rec.get("camera", "Payload") != "Payload" or "cam_q" not in rec:
                    continue
                gt = {g["object_id"]: g for g in rec.get("gt") or []}
                c = np.asarray(rec["cam_pos"], float)
                rot = quat_to_rot(rec["cam_q"])
                w, h, fov = int(rec["width"]), int(rec["height"]), float(rec["fov_deg"])
                f = focal_px(w, fov)
                scale = 1920.0 * 1440.0 / (w * h)  # pixel counts at 1920x1440
                for pid, pose, pt in people:
                    rel = pt - c
                    x, y, z = rot.T @ rel
                    if x <= 0.5:
                        continue
                    u, v = w / 2 + f * y / x, h / 2 + f * z / x
                    if not (0 <= u < w and 0 <= v < h):
                        continue
                    dist = float(np.linalg.norm(rel))
                    g = gt.get(pid, {})
                    rows.append({
                        "map": meta["map"], "run": run_id, "frame": rec["frame_id"], "t": rec["t"], "person": pid,
                        "pose": pose, "dist": dist, "cos": max(0.0, min(1.0, rel[2] / dist)),
                        "f_px": f * math.sqrt(scale),
                        "edge": bool(min(u / w, v / h, 1 - u / w, 1 - v / h) < EDGE_MARGIN),
                        "canopy_m": canopy_path_m(r, pt, c, params) if r is not None else None,
                        "px": float(g.get("visible_px") or 0) * scale,
                        "contrast": g.get("contrast"), "fog": fog, "snow": snow, "tod": tod,
                    })
    return rows


def fit_areas(rows, params: SensorParams):
    out_top, out_side = dict(params.area_top), dict(params.area_side)
    for pose in POSES:
        s = [r for r in rows if r["pose"] == pose and r["canopy_m"] == 0 and not r["edge"] and r["px"] >= 20]
        if len(s) < 20:
            continue
        k = np.array([(r["f_px"] / r["dist"]) ** 2 for r in s])
        cos = np.array([r["cos"] for r in s])
        sin = np.sqrt(1 - cos ** 2)
        y = np.array([r["px"] for r in s])
        a = np.column_stack([cos * k, sin * k]) / y[:, None]  # relative error: weight 1/px
        sol, *_ = np.linalg.lstsq(a, np.ones(len(y)), rcond=None)
        sol = np.clip(sol, 0.02, 2.0)
        out_top[pose], out_side[pose] = round(float(sol[0]), 3), round(float(sol[1]), 3)
    return out_top, out_side


def predicted_px(r, p: SensorParams):
    sin = math.sqrt(max(0.0, 1 - r["cos"] ** 2))
    area = p.area_top[r["pose"]] * r["cos"] + p.area_side[r["pose"]] * sin
    return area * (r["f_px"] / r["dist"]) ** 2 * math.exp(-p.mu(r["map"]) * r["canopy_m"])


MU_MIN_SAMPLES = 100  # samples behind crowns a map needs for a canopy_mu of its own


def fit_mu(rows, p: SensorParams):
    """The canopy extinction that best tells visible from hidden behind tree crowns: one for each map with at
    least MU_MIN_SAMPLES samples (forests differ), and one for the other maps: fitted on their samples if
    they have enough, else the median of the maps' own (a typical forest, not the most sampled one). Returns
    (mu, {map: mu}, {"other maps" or map: agreement})."""
    s = [r for r in rows if r["canopy_m"] > 0 and not r["edge"]]

    def best(samples):
        out = (p.canopy_mu, -1.0)
        for mu in np.arange(0.0, 1.5001, 0.02):
            q = SensorParams(**{**p.to_dict(), "canopy_mu": float(mu), "canopy_mu_map": {}})
            agree = float(np.mean([(predicted_px(r, q) >= 80) == (r["px"] >= 80) for r in samples]))
            if agree > out[1]:
                out = (round(float(mu), 3), round(agree, 4))
        return out

    if not s:
        return p.canopy_mu, {}, {}
    per_map, agreement_of = {}, {}
    for m in sorted({r["map"] for r in s}):
        sm = [r for r in s if r["map"] == m]
        if len(sm) >= MU_MIN_SAMPLES:
            per_map[m], agreement_of[m] = best(sm)
    rest = [r for r in s if r["map"] not in per_map]
    if len(rest) >= MU_MIN_SAMPLES or not per_map:
        mu, agreement_of["other maps"] = best(rest or s)
    else:
        mu = round(float(np.median(list(per_map.values()))), 3)
    return mu, per_map, agreement_of


def fit_fog(rows):
    """Per fog density: contrast = c0(person, run) x exp(-k dist); k by least squares on log contrast with a
    separate intercept per (run, person)."""
    by_fog = defaultdict(list)
    for r in rows:
        if r["contrast"] and r["contrast"] > 0.5 and r["px"] >= 20:
            by_fog[r["fog"]].append(r)
    out = {}
    for fog, s in sorted(by_fog.items()):
        groups = defaultdict(list)
        for r in s:
            groups[(r["run"], r["person"])].append(r)
        xs, ys = [], []
        for g in groups.values():
            if len(g) < 3:
                continue
            d = np.array([r["dist"] for r in g])
            lc = np.log([r["contrast"] for r in g])
            xs.append(d - d.mean())
            ys.append(lc - lc.mean())
        if not xs:
            continue
        x, y = np.concatenate(xs), np.concatenate(ys)
        k = -float((x * y).sum() / max((x * x).sum(), 1e-9))
        out[fog] = {"k_per_m": round(max(0.0, k), 5), "samples": int(len(x))}
    return out


FOG_LEVEL_MIN_PEOPLE = 3  # people seen in each of fog and clear air for a scene to count


def fit_fog_levels(rows):
    """Fog's contrast loss from the level of contrast, the number Lite uses (missions.FOG_PER_M_002). For
    each map and time of day flown both in clear air and in fog, the median contrast of the people seen in
    fog over that of the people seen in clear air (other people, same scene) gives k = -ln(ratio) / median
    range, scaled to fog 0.02 (Lite scales linearly with the density); the median over those scenes. The
    per-person fit (fit_fog) finds far less: over the ranges of a survey VIVID 2's fog lowers contrast more
    than the range alone explains."""
    def scene(r):
        return r["map"], (r["tod"] or "").split(" ")[-1][:5]

    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["contrast"] and r["px"] >= 80:
            groups[scene(r) + (r["fog"],)][(r["run"], r["person"])].append(r)

    def level(people):
        return (float(np.median([np.median([r["contrast"] for r in s]) for s in people.values()])),
                float(np.median([r["dist"] for s in people.values() for r in s])))

    pairs = []
    for (m, tod, fog), people in sorted(groups.items()):
        clear = groups.get((m, tod, 0.0))
        if fog <= 0 or not clear or min(len(people), len(clear)) < FOG_LEVEL_MIN_PEOPLE:
            continue
        (c, d), (c_clear, _) = level(people), level(clear)
        pairs.append({"map": m, "time": tod, "fog": fog, "people": len(people), "ratio": round(c / c_clear, 3),
                      "k_per_m_002": round(-math.log(c / c_clear) / d * 0.02 / fog, 5)})
    if not pairs:
        return {}
    return {"k_per_m_002": round(float(np.median([p["k_per_m_002"] for p in pairs])), 5), "scenes": pairs}


def person_contrast0(rows, fog_k):
    """Clear-air contrast of each (run, person): median of contrast x exp(k dist)."""
    out = defaultdict(list)
    for r in rows:
        if r["contrast"] and r["px"] >= 20:
            k = fog_k.get(r["fog"], {}).get("k_per_m", 0.0)
            out[(r["run"], r["person"])].append(r["contrast"] * math.exp(k * r["dist"]))
    return {key: float(np.median(v)) for key, v in out.items()}


def agreement(rows, p: SensorParams, fog_k, c0):
    """Photo-level and run-level agreement of Lite with VIVID 2's ground truth."""
    tp = fp = fn = tn = 0
    found_true = defaultdict(list)
    found_pred = defaultdict(list)
    for r in rows:
        k = fog_k.get(r["fog"], {}).get("k_per_m", 0.0)
        cpred = c0.get((r["run"], r["person"]), 25.0) * math.exp(-k * r["dist"])
        pred = predicted_px(r, p) >= 80 and cpred >= MIN_CONTRAST
        true = r["px"] >= 80 and (r["contrast"] or 0) >= MIN_CONTRAST
        tp += pred and true
        fp += pred and not true
        fn += true and not pred
        tn += not pred and not true
        if true:
            found_true[(r["run"], r["person"])].append(r["t"])
        if pred:
            found_pred[(r["run"], r["person"])].append(r["t"])
    keys = {(r["run"], r["person"]) for r in rows}
    run_agree = sum((len(found_true[k]) >= 2) == (len(found_pred[k]) >= 2) for k in keys)
    both = [k for k in keys if len(found_true[k]) >= 2 and len(found_pred[k]) >= 2]
    dt = [abs(sorted(found_true[k])[1] - sorted(found_pred[k])[1]) / 1e9 for k in both]
    n = tp + fp + fn + tn
    return {"photos": n, "photo_agreement": round((tp + tn) / max(n, 1), 4),
            "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4),
            "visible_true": tp + fn, "visible_pred": tp + fp,
            "people_runs": len(keys), "found_agreement": round(run_agree / max(len(keys), 1), 4),
            "found_true": sum(len(found_true[k]) >= 2 for k in keys),
            "found_pred": sum(len(found_pred[k]) >= 2 for k in keys),
            "find_time_err_s_median": round(float(np.median(dt)), 1) if dt else None}


def held_out(run: str) -> bool:
    return int(hashlib.sha1(run.encode()).hexdigest(), 16) % 3 == 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rasters", required=True, help="folder with <map>.npz from tools/lite_maps.py")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", help="reuse a samples file from an earlier run")
    ap.add_argument("--fog-maps", nargs="*", default=["ForestSAR", "ForestSAR_Open", "ForestSAR_Dense"],
                    help="maps without rasters whose photos only feed the fog fit")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rasters = {p.stem: Rasters.load(p) for p in Path(a.rasters).glob("*.npz")}
    params = SensorParams()
    if a.samples:
        rows = json.loads(Path(a.samples).read_text(encoding="utf-8"))
    else:
        rows = collect(a.runs, rasters, params, set(a.fog_maps))
        (out / "samples.json").write_text(json.dumps(rows), encoding="utf-8")
    fog_rows = [r for r in rows if not held_out(r["run"])]
    rows = [r for r in rows if r["canopy_m"] is not None]
    train = [r for r in rows if not held_out(r["run"])]
    test = [r for r in rows if held_out(r["run"])]
    print(f"{len(rows)} samples ({len(train)} fit, {len(test)} held out) on maps "
          f"{sorted({r['map'] for r in rows})}")
    top, side = fit_areas(train, params)
    params = SensorParams(**{**params.to_dict(), "area_top": top, "area_side": side})
    mu, mu_map, mu_agree = fit_mu(train, params)
    params = SensorParams(**{**params.to_dict(), "canopy_mu": mu, "canopy_mu_map": mu_map})
    fog_k = fit_fog(fog_rows)
    c0 = person_contrast0(rows, fog_k)
    report = {"params": params.to_dict(), "fog": {str(k): v for k, v in fog_k.items()},
              "fog_levels": fit_fog_levels(fog_rows),
              "canopy_fit_agreement": mu_agree,
              "held_out": agreement(test, params, fog_k, c0),
              "fit": agreement(train, params, fog_k, c0),
              "by_map": {m: agreement([r for r in test if r["map"] == m], params, fog_k, c0)
                         for m in sorted({r["map"] for r in rows})},
              "by_pose": {ps: agreement([r for r in test if r["pose"] == ps], params, fog_k, c0)
                          for ps in POSES if any(r["pose"] == ps for r in test)},
              "contrast0": {"median": round(float(np.median(list(c0.values()))), 2),
                            "p10": round(float(np.percentile(list(c0.values()), 10)), 2),
                            "p90": round(float(np.percentile(list(c0.values()), 90)), 2)}}
    text = json.dumps(report, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    (out / "calibration.json").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
