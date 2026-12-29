# Getting started

VIVID 2 runs on Windows with Unreal Engine 5.8 (or a packaged build) and Python 3.10 or later.
The unit tests need no simulator.

## Install and run a campaign

```powershell
# 1. Python (Python 3.10+). Install the Project AirSim client from your fork, then VIVID 2.
pip install -e ..\ProjectAirSim\client\python\projectairsim
pip install -e ".[dev,claude]"          # add openai, gemini, or local-vlm for vLLM/Ollama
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
vivid2 run --campaign campaigns\smoke.jsonc --agent vlm --vlm openai --vlm-model gpt-6.2-sol       # OPENAI_API_KEY
vivid2 run --campaign campaigns\smoke.jsonc --agent vlm --vlm gemini --vlm-model gemini-3.8-flash  # GEMINI_API_KEY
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
is derived from those bytes deterministically:
- by default, the whole frame at most 1568 px per side;
- with `--vlm-tiles 2x2`, four 960 × 720 tiles at full detail, at about four
  times the cost.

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

### Claude, GPT and Gemini on the same footing

`--vlm anthropic`, `--vlm openai` and `--vlm gemini` send the same JPEG bytes and the same prompt,
and each asks for a reply that follows the JSON schema (Claude's `output_config.format`, OpenAI's
strict `json_schema`, Gemini's `response_json_schema`). `--vlm-effort` (default `low`) is Claude's
effort, OpenAI's reasoning effort or Gemini's thinking level; each model accepts only some
levels. The output cap (16,000 tokens) counts thinking tokens for all three. Images go at full
detail: OpenAI `detail: "high"`, Gemini `media_resolution` HIGH. OpenAI is told not to store
requests; use a paid Gemini key, since Google may use free-tier prompts. The cost column uses each
provider's list prices (`PRICES` in `vivid2/vlm/*_provider.py`, checked 2026-12-28); the
provider's bill is the authority.

A rate limit, an overloaded server or a dropped connection is retried with the mission clock
held, so it costs no mission time ([rules](rules.md#sensing-costs-mission-time-the-same-on-every-machine)).
A call that still fails after about 10 minutes is an abstention, and the run's `meta.json`
`api.gave_up` counts it: run such a run again rather than score it.

## Repository layout

```
src/vivid2/          Python package
  scenario.py        scenario/campaign spec, sweeps, deterministic run ids
  sim/               scene building for Project AirSim
  stack/             DUT layer interfaces (Perception, Reasoner, Planner, Controller, VLAPolicy, Agent)
  stack/reference/   baseline layers and the reference SearchAgent
  vlm/               VLM providers: Claude, GPT, Gemini, OpenAI-compatible local servers; retries; record/replay cache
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
