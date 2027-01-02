"""The demo movies ("The Golden Hour"; the disaster films "landslide", "avalanche" and "avalanche_winter";
"Under the Canopy", "forest", the AI pilot on ForestTaiwan): one command per production step
(docs/demo_movie.md). Pick a film with --name (default golden_hour).

    python tools/demo_movie/film.py editor                      # start the editor for filming
    python tools/demo_movie/film.py probe                       # P0: what the editor side has
    python tools/demo_movie/film.py plan    --run RUN_DIR       # plan.json from the real run
    python tools/demo_movie/film.py claude  --run RUN_DIR       # Claude on the hiker frames
    python tools/demo_movie/film.py fire-map                    # the AI model maps the fire on the run's photos
    python tools/demo_movie/film.py ue-build                    # film level + sequences
    python tools/demo_movie/film.py ue-render --preset preview  # Movie Render Queue
    python tools/demo_movie/film.py compose --run RUN_DIR       # data shots + edit + encode

Everything is written under runs/_film/<name>/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from demo_movie import ue_exec  # noqa: E402

# the editor project (from a git worktree, point this at the main checkout: its Content has the untracked packs)
PROJECT = Path(os.environ.get("VIVID2_UPROJECT") or ROOT / "unreal" / "VIVID2Env" / "VIVID2Env.uproject")
UE_DIR = Path(__file__).resolve().parent / "ue"
FILM_DIR = Path(os.environ.get("VIVID2_FILM_DIR") or ROOT / "runs" / "_film")
RUNS = Path(os.environ.get("VIVID2_RUNS_DIR") or ROOT / "runs")

# the films: the run each one re-enacts by default, and the map the editor opens for it. The disaster films
# re-enact runs of the vlm stack with claude-opus-5-5, flown for the films with campaigns of one run each,
# after closer looks began aiming at the candidate: the avalanche on 2026-12-07 (films_v3_avalanche:
# avalanche_sar_05, the injured skier laid on the slope, the Snow Sports pack's skis), the landslide on
# 2026-12-13 on landslide_sar_05 (the driver in everyday clothes, a scanned person) with optical zoom in its
# closer looks and no depth of field (films_landslide_v03, SIM_VERSION 11; the same day on landslide_sar_01 with
# a hiker as the driver, films_landslide_zoom; on 2026-12-07, films_landslide_rubble with digitally enlarged
# close-ups, and on 2026-11-29, on its mud look, films_v3_landslide).
FILMS = {
    "golden_hour": {"level": "/Game/VIVID2/Maps/ForestFire"},
    "landslide": {"level": "/Game/VIVID2/Maps/Landslide",
                  "run": "films_landslide_v03/films_landslide_v03/vlm-claude-opus-5-5-zoom/landslide_sar_05-76b308ea"},
    "landslide_before": {"level": "/Game/VIVID2/Maps/LandslideBefore"},
    "avalanche": {"level": "/Game/VIVID2/Maps/Avalanche",
                  "run": "films_v3_avalanche/films_v3_avalanche/vlm-claude-opus-5-5/avalanche_sar_05-2b41dd2d"},
    # "White Silence" on the deep-powder twin of the map (2027-01-02, films_avalanche_v04_3): avalanche_sar_07, people
    # stuck in the snow as rescuers find them, optical zoom in the closer looks; all four found. In the same day's
    # earlier runs the AI model was sent shrunk and cropped photos and lost the snowboarder (films_avalanche_v04_2; and
    # films_avalanche_v04, on the map before its slide was reshaped). "avalanche" above is the film's first version,
    # on the Avalanche map
    "avalanche_winter": {"level": "/Game/VIVID2/Maps/AvalancheWinter",
                         "run": "films_avalanche_v04_3/films_avalanche_v04_3/vlm-claude-opus-5-5-zoom/avalanche_sar_07-cb4081ec"},
    # "Under the Canopy": the AI pilot on forest_trail_03 on the clear morning (2026-12-07, films_v3_forest; as
    # forest_sar_v0.3's first run): one of three found. The 2026-12-03 cut re-enacted forest_sar_v0.2's
    # forest_trail_01-b5623034, with the crouching hiker
    "forest": {"level": "/Game/VIVID2/Maps/ForestTaiwan",
               "run": "films_v3_forest/films_v3_forest/ai_pilot-claude-opus-5-5/forest_trail_03-93ee9c9f"},
}
DISASTERS = ("landslide", "avalanche", "avalanche_winter")

HIKER_BPS = ["/Game/VIVID2/Targets/VIVID2_Hiker_RedJacket_LyingSide", "/Game/VIVID2/Targets/VIVID2_Hiker_YellowJacket_Waving"]
DRONE_MESHES = ["/Drone/Quadrotor1", "/Drone/PropellerRed", "/Drone/PropellerWhite"]
FIRE_BPS = ["/Game/VIVID2/Fire/VIVID2_Fire_Large", "/Game/VIVID2/Fire/VIVID2_Fire_Smolder"]
CLIPS = ["MM_Walk_Fwd", "MF_Walk_Fwd", "MM_Walk_InPlace", "MF_Walk_InPlace", "MM_Fall_Loop", "MM_Death_Front_01",
         "Lying_on_the_Side_with_One_Arm_Anim", "Lying_on_the_Side_with_One_Arm", "VIVID2_Wave_TwoArms_Anim",
         "MM_Idle", "MF_Idle"]


def cmd_editor(a) -> None:
    cmd = ue_exec.editor_command(PROJECT, a.level)
    print(" ".join(cmd))
    subprocess.Popen(" ".join(f'"{c}"' if " " in c and not c.startswith("-") else c for c in cmd))


def cmd_probe(a) -> None:
    with ue_exec.EditorPython() as ed:
        out = ed.run_file(UE_DIR / "probe_env.py", {"assets": HIKER_BPS + DRONE_MESHES + FIRE_BPS,
                                                     "anims": CLIPS, "hikers": HIKER_BPS})
    print(json.dumps(ue_exec.last_json(out), indent=1))


def film_dir(name: str) -> Path:
    d = FILM_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_plan(plan) -> Path:
    path = film_dir(plan["name"]) / "plan.json"
    path.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(f"plan: {path} ({len(plan['actors'])} actors, {len(plan['shots'])} shots, "
          f"{sum(s['frames'] for s in plan['shots'])} frames)")
    return path


def cmd_probe_plan(a) -> None:
    from demo_movie.probe_plan import probe_plan
    from demo_movie.run_data import load_run
    write_plan(probe_plan(load_run(a.run), a.frame))


def default_run(name: str) -> str:
    run = FILMS.get(name, {}).get("run")
    if not run:
        sys.exit(f"--run is needed for {name}")
    return str(RUNS / run)


def _story(run_dir, name: str = "golden_hour"):
    from demo_movie.run_data import load_run
    from demo_movie.story import build_story
    if name in DISASTERS or name == "forest":
        return build_story(load_run(run_dir), people=None)
    return build_story(load_run(run_dir))


def cmd_plan(a) -> None:
    if a.name in DISASTERS:
        return plan_disaster(a)
    if a.name == "forest":
        return plan_forest(a)
    from demo_movie.golden_plan import golden_plan
    story = _story(a.run or default_run(a.name))
    for note in story.notes:
        print(f"  note: {note}")
    for tid, f in story.finds.items():
        print(f"  {tid}: found by {f.drone} at {f.report_rt:.1f} s, {f.error_m:.1f} m off, frame {f.frame_id}, "
              f"closer look {'yes' if f.verify else 'no'}")
    plan = golden_plan(story)
    plan["run_dir"] = str(Path(a.run).resolve())
    write_plan(plan)


def plan_disaster(a) -> None:
    from demo_movie import disaster_plan as dp
    run = a.run or default_run(a.name)
    story = _story(run, a.name)
    for note in story.notes:
        print(f"  note: {note}")
    for tid, f in story.finds.items():
        print(f"  {tid}: found at {f.report_rt:.1f} s, {f.error_m:.1f} m off, frame {f.frame_id}, "
              f"closer look {'yes' if f.verify else 'no'} (from frame {f.survey_frame}, best close-up {f.closeup_frame})")
    for v in story.looks:
        print(f"  closer look {v['start']:.1f}-{(v['end'] or 0):.1f} s from frame {v['frame_id']}: {v['found'] or 'nobody'}")
    if a.name == "avalanche_winter":
        from demo_movie import winter_plan as wp
        plans = (wp.people_probe(story) if a.probe else wp.winter_plan(story),)
    else:
        plans = dp.landslide_plans(story) if a.name == "landslide" else (dp.avalanche_plan(story),)
    for plan in plans:
        plan["run_dir"] = str(Path(run).resolve())
        write_plan(plan)


def plan_forest(a) -> None:
    from demo_movie import forest_plan as fp
    run = a.run or default_run(a.name)
    story = _story(run, a.name)
    if a.probe:
        plan = fp.probe_plan(story)
        plan["run_dir"] = str(Path(run).resolve())
        write_plan(plan)
        return
    beats = fp.forest_beats(story)
    print("  beats: " + json.dumps(beats))
    for tid, f in story.finds.items():
        print(f"  {tid}: found at {f.report_rt:.1f} s, {f.error_m:.1f} m off, from frame {f.survey_frame}")
    plan = fp.forest_plan(story, beats)
    plan["run_dir"] = str(Path(run).resolve())
    plan["beats"] = beats
    write_plan(plan)


def real_boards(name: str) -> dict:
    """Today's leaderboards from the saved campaign runs (tools/leaderboard.py), summarised per environment
    for the film's last card; written to the film folder as a record of what the cut showed."""
    import importlib.util

    from demo_movie.data_shots import board_summary
    spec = importlib.util.spec_from_file_location("vivid2_leaderboard", ROOT / "tools" / "leaderboard.py")
    lb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lb)
    boards = [(b, lb.board_rows(RUNS, b)) for b in lb.BOARDS]
    dates = [r["date"] for _, rows in boards for r in rows]
    out = {"date": max(dates).strftime("%B %Y") if dates else "", "boards": board_summary(boards)}
    (film_dir(name) / "boards.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def cmd_compose(a) -> None:
    import time
    from demo_movie import compose as cp
    from demo_movie.edit import timeline
    from demo_movie.encode import VideoOut
    plan = json.loads((film_dir(a.name) / "plan.json").read_text(encoding="utf-8"))
    story = _story(a.run or plan["run_dir"], a.name)
    root = film_dir(a.name) / "ue" / a.preset
    quad, gimbal = film_dir(a.name) / "quad", film_dir(a.name) / "gimbal"
    from demo_movie import claude_frames
    from demo_movie.run_data import load_run
    contrast = load_run(a.contrast_run) if a.contrast_run else None
    if a.name in DISASTERS:
        from demo_movie import disaster_edit
        items = disaster_edit.timeline(a.name, story, plan, root, film_dir(a.name),
                                       before_root=film_dir(f"{a.name}_before") / "ue" / a.preset)
    elif a.name == "forest":
        from demo_movie import forest_edit
        items = forest_edit.timeline(story, plan, root, film_dir(a.name), RUNS)
    else:
        from demo_movie.fire_shots import FireData
        fire = FireData.load(story.run, film_dir(a.name))
        print("fire map:", "yes" if fire else "none (film.py fire-map)")
        items = timeline(story, plan, root, quad if quad.exists() else None, claude_frames.load(film_dir(a.name)),
                         gimbal if gimbal.exists() else None, contrast, fire, real_boards(a.name))
    print(f"cut: {len(items)} shots, {sum(it.n for it in items)} frames ({sum(it.n for it in items) / 30:.1f} s)")
    out = Path(a.out) if a.out else film_dir(a.name) / f"{a.name}{'' if a.preset == 'final' else '_' + a.preset}.mp4"
    w, h = (1920, 1080) if not a.half else (960, 540)
    vo = VideoOut(out, w, h, 30, Path(a.music) if a.music else None, duration_s=sum(it.n for it in items) / 30.0)
    t0 = time.time()
    frames = range(a.start * 30, a.end * 30) if a.end else None
    n = cp.render(items, vo, lambda g, tot: print(f"  {g}/{tot} frames  {time.time() - t0:5.0f} s", flush=True)
                  if g % 300 == 0 else None, frames)
    vo.close()
    print(f"{out}: {n} frames, {vo.backend}, {time.time() - t0:.0f} s")


def cmd_claude(a) -> None:
    import os
    from demo_movie import claude_frames
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set")
    plan = json.loads((film_dir(a.name) / "plan.json").read_text(encoding="utf-8"))
    story = _story(a.run or plan["run_dir"])
    picks = claude_frames.pick_frames(story)
    print(f"{len(picks)} photos: {picks}")
    claude_frames.assess(story.run, picks, film_dir(a.name), model=a.model, max_cost=a.max_cost)


def cmd_fire_map(a) -> None:
    import os
    from demo_movie import fire_map
    if a.answers == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set")
    plan = json.loads((film_dir(a.name) / "plan.json").read_text(encoding="utf-8"))
    out = film_dir(a.name) / ("fire_map" if a.answers == "anthropic" else "fire_map_truth")
    fire_map.map_fire(Path(a.run or plan["run_dir"]), out, a.answers, a.model, a.effort, a.max_cost)


def cmd_ue_assets(a) -> None:
    from demo_movie import planlib as pl
    with ue_exec.EditorPython() as ed:
        out = ed.run_file(UE_DIR / "film_assets.py", {"paints": pl.PAINTS, "glows": pl.GLOWS, "inplace": pl.INPLACE_CLIPS})
    print(json.dumps(ue_exec.last_json(out), indent=1))


def cmd_ue_build(a) -> None:
    plan_path = film_dir(a.name) / "plan.json"
    with ue_exec.EditorPython() as ed:
        out = ed.run_file(UE_DIR / "film_build.py", {"plan": str(plan_path), "shots": a.shots})
    res = ue_exec.last_json(out)
    print(json.dumps(res, indent=1))


def cmd_ue_render(a) -> None:
    import time
    plan = json.loads((film_dir(a.name) / "plan.json").read_text(encoding="utf-8"))
    shots = [{"id": s["id"], "sequence": f"{plan['seq_dir']}/LS_{s['id']}"} for s in plan["shots"]
             if not a.shots or s["id"] in a.shots]
    out_dir = film_dir(a.name) / "ue" / a.preset
    args = {"out": str(out_dir), "preset": a.preset, "shots": shots, "map": plan["level"]["film"]}
    if a.res:
        args["res"] = a.res
    with ue_exec.EditorPython() as ed:
        print(ue_exec.last_json(ed.run_file(UE_DIR / "film_render.py", args)))
    status = out_dir / "render_status.json"
    t0 = time.time()
    while a.wait:
        time.sleep(5)
        st = json.loads(status.read_text()) if status.exists() else {}
        n = sum(len(list((out_dir / s["id"]).glob("*.png"))) for s in shots)
        print(f"  {time.time() - t0:6.0f} s  {n} frames  {st.get('state')}  done={[d.get('id') for d in st.get('done', [])]}",
              flush=True)
        if st.get("state") == "finished":
            print(json.dumps(st))
            break


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("editor", help="start the Unreal editor with MCP + Python remote execution")
    s.add_argument("--level", default="/Game/VIVID2/Maps/ForestFire",
                   help="map to open (landslide: /Game/VIVID2/Maps/Landslide; avalanche: /Game/VIVID2/Maps/Avalanche; "
                        "avalanche_winter: /Game/VIVID2/Maps/AvalancheWinter; forest: /Game/VIVID2/Maps/ForestTaiwan)")
    s.set_defaults(fn=cmd_editor)
    s = sub.add_parser("probe", help="P0: check the editor has what the film needs")
    s.set_defaults(fn=cmd_probe)
    s = sub.add_parser("probe-plan", help="P0: test shots (registration, motion) from a ForestFire run")
    s.add_argument("--run", required=True)
    s.add_argument("--frame", type=int, default=67)
    s.set_defaults(fn=cmd_probe_plan)
    s = sub.add_parser("plan", help="plan the story shots from the real run (plan.json)")
    s.add_argument("--name", default="golden_hour", choices=[k for k in FILMS if k != "landslide_before"])
    s.add_argument("--run", help="run directory (default: the film's run, see FILMS)")
    s.add_argument("--probe", action="store_true",
                   help="forest: a test shot of candidate cameras around each person (plan forest_probe); "
                        "avalanche_winter: only the shots of the people in the snow (plan avalanche_winter_probe)")
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("compose", help="data shots + edit + encode (placeholders for unrendered shots)")
    s.add_argument("--name", default="golden_hour")
    s.add_argument("--run", help="run directory (default: the plan's)")
    s.add_argument("--preset", choices=["preview", "final"], default="preview")
    s.add_argument("--music", help="music file (needs imageio-ffmpeg)")
    s.add_argument("--contrast-run", help="another run whose false alarm is shown as a counter-example")
    s.add_argument("--out")
    s.add_argument("--half", action="store_true", help="960 x 540 output (quick look)")
    s.add_argument("--start", type=int, default=0, help="first second")
    s.add_argument("--end", type=int, default=0, help="last second (0 = all)")
    s.set_defaults(fn=cmd_compose)
    s = sub.add_parser("claude", help="Claude's assessment of the hiker photos (real answers, cached)")
    s.add_argument("--name", default="golden_hour")
    s.add_argument("--run", help="run directory (default: the plan's)")
    s.add_argument("--model", default=None)
    s.add_argument("--max-cost", type=float, default=0.25)
    s.set_defaults(fn=cmd_claude)
    s = sub.add_parser("fire-map", help="the AI model maps the fire on the run's photos (real answers, cached)")
    s.add_argument("--name", default="golden_hour")
    s.add_argument("--run", help="run directory (default: the plan's)")
    s.add_argument("--answers", choices=["anthropic", "truth"], default="anthropic",
                   help="truth: answers from the ground truth (free; the mapper's best on these photos)")
    s.add_argument("--model", default=None)
    s.add_argument("--effort", default="low")
    s.add_argument("--max-cost", type=float, default=3.0)
    s.set_defaults(fn=cmd_fire_map)
    s = sub.add_parser("ue-assets", help="create/update the film's materials in the editor")
    s.set_defaults(fn=cmd_ue_assets)
    s = sub.add_parser("ue-build", help="build the film level and shot sequences in the editor")
    s.add_argument("--name", default="golden_hour")
    s.add_argument("--shots", nargs="*")
    s.set_defaults(fn=cmd_ue_build)
    s = sub.add_parser("ue-render", help="render shot sequences with Movie Render Queue")
    s.add_argument("--name", default="golden_hour")
    s.add_argument("--preset", choices=["preview", "final"], default="preview")
    s.add_argument("--shots", nargs="*")
    s.add_argument("--res", type=int, nargs=2)
    s.add_argument("--no-wait", dest="wait", action="store_false")
    s.set_defaults(fn=cmd_ue_render)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
