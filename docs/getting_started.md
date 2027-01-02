# Getting started

VIVID 2 runs on Windows with Unreal Engine 5.8 (or a packaged build) and Python 3.10 or later.
The unit tests need no simulator.

## Install and run a campaign

```powershell
# 1. Python (Python 3.10+). Install the Project AirSim client from your fork, then VIVID 2.
pip install -e ..\ProjectAirSim\client\python\projectairsim
pip install -e ".[dev,claude]"          # add local-vlm for vLLM/Ollama
pytest                                   # unit tests, no simulator needed

# 2. Simulator. Either run a packaged VIVID2Env build (any user, no Unreal needed; benchmark results
#    should come from one; each build holds a group of maps, see docs/unreal_versions.md "Packaged builds"):
#      VIVID2Env.exe /Game/VIVID2/Maps/ForestSAR -windowed -ResX=1280 -ResY=720
#    or set up the editor project for your engine (see docs/unreal_versions.md):
pip install -e ".[setup]"                                   # gdown, for the Google Drive download
vivid2 unreal setup --engine 5.8 --download                # prebuilt plugin for UE 5.8 (once published; until then use --plugin-dir)
vivid2 unreal setup --engine 5.8 --airsim-root ..\ProjectAirSim --apply-patch   # or: upgrade your own checkout
vivid2 unreal setup --engine 5.7 --airsim-root ..\ProjectAirSim                 # UE 5.7 (upstream as-is)
#    then open unreal\VIVID2Env\VIVID2Env.uproject and press Play.
#    The smoke campaigns below run on the test map: open /Game/VIVID2/Maps/TestYard first
#    (a packaged build opens it when started without a map).

# 3. Run a campaign and open the scorecard
vivid2 list-scenarios campaigns\smoke.jsonc
vivid2 run --campaign campaigns\smoke.jsonc --agent coverage_gt          # oracle upper bound
vivid2 run --campaign campaigns\smoke.jsonc --agent vlm --vlm anthropic  # Claude as the reasoner
vivid2 run --campaign campaigns\smoke.jsonc --agent vlm --vlm local --vlm-model Qwen/Qwen2.5-VL-7B-Instruct --vlm-base-url http://localhost:8001/v1
vivid2 report runs\smoke                                                 # -> runs\smoke\scorecard.html
```

The scorecard is a single HTML page: every stack's layer scores with 95 % bootstrap intervals, and
one row per run. The leaderboards on this site are built from the same results by
`tools/leaderboard.py`.

## Comparing VLMs on identical frames

Each run saves the frames its agent fetched (`--frame-bank rgb`, the default)
as JPEGs at camera resolution (the payload camera is 1920 × 1440: about 4.8 cm
per pixel from 55 m, so a lying hiker is roughly 38 × 9 px). What a VLM is sent
comes from those bytes, always in the same way:
- by default, the whole photo as the camera took it, 1920 × 1440, close-ups and
  zoomed photos included. Nothing is cropped or shrunk. Claude 4.7 and later
  models read it at that size (3,588 image tokens); older ones shrink it
  themselves. A local model server needs a context window with room for it;
- with `--vlm-tiles 2x2`, each search photo as four 960 × 720 tiles, one question
  each. It is meant for models that shrink a 1920 × 1440 photo.

Until 2027-01-02 photos were shrunk to 1568 px, and close-ups were cropped to
960 × 720 pixels around the sighting. Runs since then have `photo_max_side` in
their agent settings; don't compare the two directly.

Live and offline runs therefore send identical bytes. To compare models fairly,
record the frames once with the `survey` agent, then evaluate every model
offline on them. A local model can then use the whole GPU with Unreal closed.

```powershell
vivid2 run --campaign campaigns\blocks_v0.1.jsonc --agent survey
vivid2 eval-frames runs\blocks_v0.1\survey --vlm anthropic --vlm-model claude-sonnet-5-5
vivid2 eval-frames runs\blocks_v0.1\survey --vlm local --vlm-model qwen2.5vl:7b --vlm-base-url http://localhost:11434/v1 --vlm-point-format pixels --concurrency 1
vivid2 report runs\blocks_v0.1                                              # adds an open-loop comparison table
```

Add `--vlm-cache runs\vlm_cache.jsonl` to save every answer. Rerunning the same
command with `--vlm-cache-mode replay` answers from the cache without calling the
model and reproduces open-loop results exactly. Closed-loop runs re-render
every frame, so their replays mostly miss (a miss is scored as an abstention).

## Repository layout

```
src/vivid2/          Python package
  scenario.py        scenario/campaign spec, sweeps, deterministic run ids
  sim/               scene building for Project AirSim
  stack/             DUT layer interfaces (Perception, Reasoner, Planner, Controller, VLAPolicy, Agent)
  stack/reference/   baseline layers and the reference SearchAgent
  vlm/               VLM providers: Claude API, OpenAI-compatible local servers, record/replay cache
  metrics/           offline per-layer metrics over recorded logs
  damage/            the damage task: layouts -> ground truth, what a photo observes, placement rules
  dem.py, terrain_edit.py  real-DEM terrain, and terrain edits for disaster maps (road benches, slides)
  openloop.py        evaluate a VLM on a run's saved frames (vivid2 eval-frames)
  preflight.py       checks the open map and spawned targets before each run
  scoring.py         0-100 layer scores, safety gate, bootstrap CIs
  report.py          HTML scorecard
  runner.py, cli.py  execute campaigns against a live sim
scenarios/           mission catalog (JSONC)
campaigns/           sets of scenarios to run together
sim_config/          Project AirSim scene/robot configs used by the scenarios
unreal/VIVID2Env/    environment project (maps authored in UE 5.8; UE 5.7 users run packaged builds)
unreal/engines.json  per-engine profiles (UE 5.7 / 5.8) and the prebuilt plugin download
patches/             Project AirSim UE 5.8 compatibility patch
tools/               packaging, map building and the leaderboard (tools/leaderboard.py)
```

## The leaderboards and this site

The leaderboards are rebuilt from the saved runs with `python tools/leaderboard.py --runs runs`,
which writes the tables in `README.md` and `docs/leaderboard.md`. The site itself is
[MkDocs Material](https://squidfunk.github.io/mkdocs-material/) over `docs/`: preview it with
`pip install -e ".[docs]"` and `mkdocs serve`. Every push to `main` that changes `docs/` or
`mkdocs.yml` publishes it (`.github/workflows/docs.yml`).
