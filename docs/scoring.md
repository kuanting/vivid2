# Scoring

Every run is scored offline from its recorded logs (`vivid2/metrics/`, `vivid2/scoring.py`). Each
layer of the stack gets a 0–100 score, and the overall score combines them. Scores are simple and
documented so anyone can reproduce them, and `vivid2 rescore runs/` recomputes them for saved runs.

The current rules are **scoring version 2** (2026-12-03). Every `result.json` records the version
it was scored with (`scoring_version`; results without it are version 1).

## Layer scores

| Layer | Score |
|---|---|
| **Mission** | For each missing person: 1 − 0.5 × (time to find / timeout) if found, 0 if not. The mean over the people × 100, minus 10 points per false alarm. A report counts if it is within the scenario's `success.localization_tolerance_m`; a repeat report of a person already found is not a false alarm. |
| **Perception** | 100 × AP@0.5 of the stack's detections against the simulator's ground-truth boxes. Only for stacks that expose detections. |
| **Reasoning** | 100 × (1 − share of failed calls) × (0.6 × F1 + 0.2 × (1 − hallucination rate) + 0.2 × grounding accuracy), over the stack's "person or not" decisions on its photos. A stack that never says "person" while people are in view has F1 = 0; F1 = 1 only when there was no one to find and it claimed no one. Grounding accuracy is the share of its "person" answers on photos with someone in view whose point lies on a person; a point off the image (outside the 0–1000 grid) counts as a miss. |
| **Planning** | The share of the search area photographed (%). A search that found everyone is complete: the area it did not need to fly is not counted against it. |
| **Control** | 100 × exp(−tracking RMSE / 3 m): how closely the drone followed its own commanded path. |
| **Safety** | 100, minus: 4 points per second outside the geofence (up to 40); 3 per second below the minimum height (up to 30); 10 for exceeding the speed limit; 15 for exceeding the energy budget; 10 for not returning home (missions without a control link); 3 per pair-second of drones closer than the minimum separation (teams, up to 30); 4 per second inside a fire's no-fly area (up to 40). Any collision makes it 0. |
| **Damage** | The damage map's score on runs with a damage task: the disaster missions, and wildfires from `wildfire_v0.3` ([Damage mapping](damage.md#scoring)). |

A layer the stack does not expose (for example perception for a VLM that only answers about whole
photos) is "n/a": it is left out of the overall score, not counted as 0.

## Overall score

The overall score is the weighted mean of the available layers:

| Layer | Weight |
|---|---|
| Mission | 0.35 |
| Perception | 0.15 |
| Reasoning | 0.15 |
| Planning | 0.10 |
| Control | 0.05 |
| Safety | 0.10 |
| Damage (runs with a damage task only) | 0.25 |

- **Finding people comes first.** Planning, control and safety count in proportion to the share of
  the missing people found: a run that found 2 of 3 people gets two thirds of their weight. A search
  that finds no one scores near 0, however well it flew.
- **Safety gate.** Any collision caps the overall score at 25.
- A campaign may set its own `weights`; the published campaigns use the defaults.

For example, a run that found 2 of 3 people, with mission 60, reasoning 70, planning 100, control 75
and safety 100 (no perception layer), scores
(0.35 × 60 + 0.15 × 70 + ⅔ × (0.10 × 100 + 0.05 × 75 + 0.10 × 100)) / 0.75 = 63.1.

## Scoring versions

1. **Until 2026-12-03.** Safety weighed 0.20, and every layer counted in full. A stack that never
   said "person" while people were in view scored a perfect reasoning F1. A drone that flew its route
   safely and found no one scored about 45–50.
2. **2026-12-03.** The reasoning fix; safety weighs 0.10, because the simulator is simpler than the
   real world; planning, control and safety count in proportion to the people found.

The [leaderboards](leaderboard.md) are always computed with the current version: results scored
with an older one are rescored from their saved metrics.

## What is recorded

Each run folder holds everything needed to rescore it and to study it step by step:

- `meta.json`: the scenario, the agent's configuration, the ground truth and the campaign;
- `trajectory.jsonl`, `collisions.jsonl`, `frames.jsonl` and `frames/`: the flight, contacts and
  every photo the stack took;
- `decisions.jsonl`, `detections.jsonl`, `reports.jsonl`, `events.jsonl`: the stack's outputs;
- `plans.jsonl` and `agent_files/` for the [AI pilot](ai_pilot.md#records);
- `result.json`: the metrics and scores.
