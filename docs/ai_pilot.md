# The AI pilot (`--agent ai_pilot`)

In the other reference stacks, the model only judges photos: is there a person, where, and how
sure. Our code plans a lawnmower route, decides when to look closer and when the search is over.
The AI pilot hands those decisions to the model, so a campaign measures the model's own flying:
where it searches, how high, when it spends time on a closer look, and when it stops. Our code
only flies the decisions safely and records them.

```
vivid2 run --campaign campaigns/forest_sar_v0.3.jsonc --agent ai_pilot --vlm anthropic --vlm-model claude-opus-5-5
```

Any `--vlm` backend works, including local models behind an OpenAI-compatible server. Runs are
named `ai_pilot-<model>`. Teams, dips, look-around, `--verify` and `--vlm-tiles` are not
supported yet.

## Who decides what

| Decision | `vlm` agent | `ai_pilot` |
|---|---|---|
| Route | Our code: lawnmower | The model: waypoints, planned on its photo map |
| Search height | The scenario's | The model: 40–120 m above the ground |
| Closer look | Our code: confidence ≥ 0.3, at most 8 | The model, on each photo |
| Report a person | Our code: a majority of 3 close-ups | The model: from a search photo, or after close-ups |
| After a closer look | Our code: back to the route | The model: return (the usual choice), skip ahead, or plan again |
| End of the search | Our code: as many reports as missing people | The model. With a control link, the mission still ends when everyone is really found. |
| Flying safely | Our code | Our code |

## The photo map

Nobody has a map of the wild; the model plans on what the drone's own cameras have seen
(`vivid2/stack/reference/photo_map.py`). It is the mapping half of SLAM, with known positions:

- Every straight-down search photo is laid onto a 0.5 m grid over the search area. Each map cell
  is projected into the photo through the camera's pose, onto the surface the depth camera
  measured there, or onto the coarse ground where it measured none. A cell keeps the colour of the
  photo that saw it most nearly straight on.
- The depth camera's surface heights (the `CanopyMap` of the low-flight code, 2 m cells) make a
  second layer: how tall the trees are. Depth saturates at 65.5 m, so from higher than about
  60 m tree heights are not measured.
- The map is in world north/east metres and records which drone saw each cell, so several
  drones' maps can be merged (`PhotoMap.merge`) for teams.

Before the first photo the map is blank apart from the launch point and the search area's edge.
The model gets no terrain map, trails or aerial photos in advance; the coarse ground model stays
in our safety code.

## The model calls

Every call is one stateless request through `VLMProvider.query`, the same for every model and
backend. What the model must remember is in the map and the status text. The prompts are
`vivid2/vlm/prompts/ai_pilot_*.md`; their hash is in the run's config, so a changed prompt
makes the runner fly again.

1. **Plan** (two images: the photo map and the height map, north up, with a labelled grid, the
   search area, the launch point, the track flown, the route still to fly, the drone, and the
   spots reported or dismissed; and a status text).
   - Asked before takeoff, when the route is finished, and whenever the model asks to plan
     again. At most 30 plan calls per mission; the model is told.
   - The status gives the brief, the area's corners, time and energy used and left, the
     estimated time home (without a control link), the people reported, the closer looks and how
     long they took, the share of the area photographed, and what the autopilot changed.
   - It also gives the facts needed to plan: a photo covers 1.68 × h by 1.26 × h metres, a
     photo every 2 s, the speed, the height limits, and how large a person looks from 40, 60 and
     120 m.
   - Answer: `action` (`fly`, `keep_route` or `end_mission`), `height_m`, `waypoints`
     (`[north, east]` points) and a short `note`.
2. **Photo**, every search photo (one every 2 s, as for the `vlm` agent). The prompt is the
   mission's own photo prompt, the one the `vlm` agent gets, at the drone's actual height. Only
   its `next_action` line is replaced by the pilot's choices: `continue`, `inspect`, `report`,
   `replan` or `end_mission`, and a one-sentence `reason` (left empty when it flies on and saw no
   possible person). It also gives a one-line status, and the spots already reported or
   dismissed that fall inside the photo, as image points.
3. **Close-up**, after our code has flown the closer-look approach; at most 5 per look. The
   model decides `report`, `dismiss` or `look_again`, and what to do afterwards: `return`,
   `skip`, `replan` or `end_mission`, with a one-sentence `reason`. A missing or unreadable
   choice means `return`.

The models are called without extended thinking, so what a model writes (the plan's `note`, the
photo's `description` and `reason`) is all there is of its reasoning; all of it is recorded.

Photo and close-up answers are logged in `decisions.jsonl` (layer `reasoner`, phases `survey`
and `verify`), so perception and reasoning are scored exactly as for any other stack.

## What our code still does

Every change is recorded and told to the model at its next plan call.

- **Route repairs:** waypoints outside the search area are moved 2 m inside it; at most 100
  waypoints; the height is clamped to 40–120 m (agents know only the bare ground, the tallest
  trees in VIVID 2's maps are about 31 m, and 120 m is a common legal ceiling).
- **Ground following:** every route follows the coarse ground (the highest ground within 25 m),
  so the height the model chooses is above the ground under the drone.
- **Trees and no-fly areas:** route points are raised to stay 10 m above the trees the depth
  camera has measured, and above fire no-fly ceilings. During the flight the tree guard climbs
  when trees ahead come within 10 m.
- **The closer-look approach:** the reference agents' geometry. The drone comes down the line
  of sight of the photo that saw the candidate, to 10 m above the highest obstacle and at least
  8 m above the ground, and points the camera at the candidate.
  - The obstacles come from the photo's depth. From more than about 55 m above the spot, depth
    doesn't reach the trees (it saturates at 65.5 m). The drone then first comes down the line of
    sight to 50 m above the spot and takes a photo there to measure them. Without this, the first
    free flights went down blind from 100 m and hit trees.
  - Closer looks stay inside the search area. A spot outside is looked at from the edge, with the
    camera aimed at it.
  - A look never goes lower than 10 m above anything the depth camera has measured within 8 m.
    Where nothing has been measured there, it stays 50 m above the ground.
- **Planning again in flight:** when the model asks to plan again after a photo, the drone hovers
  while the model plans, so no stretch of the route goes unphotographed.
- **After a look:** `return` flies back to where the drone left its route, so none of it is
  skipped; `skip` goes on from the nearest point ahead on the route and records the metres left
  out; `replan` asks for a new route.
- **Ending:** without a control link, the drone flies home after the search ends.
- **Bad or failed answers:** a failed photo call is an abstention and the drone flies on; an
  `inspect` or `report` without a point is ignored. With a point, it is flown even when the model
  answers `target_found: false` (a closer look at something it isn't sure of is its choice to
  make; the decision is still scored as it answered). A plan that can't be used gets one retry
  with the problem explained; then the drone keeps its route, or ends the mission if it has none.

## Records

Every step the model takes is saved with the run, so a mission can be studied call by call
afterwards: what the model was shown, what it answered and why, and what the drone then did.

- **`plans.jsonl`** (written only by the AI pilot): every plan call, with its mission time, why
  it was asked, the status and the whole prompt sent, the answer, the problems and repairs, the
  route, the response time, tokens and cost, and the two map images, saved under
  `agent_files/pilot_maps/` in the run folder (`MissionContext.save_file`).
- **`decisions.jsonl`**: every photo and close-up call (phases `survey` and `verify`), with the
  frame it judged (`frame_id`, in the run's frame bank), the whole prompt sent (`prompt`), the
  model's whole reply (`reply`), its choice and `reason`, the response time, tokens and cost.
  `view` is where the image sent sits in the frame (`[x0, y0, width, height, sx, sy]`: frame
  pixel = x0 + u × sx); it is the whole frame. Until 2027-01-02 a close-up was sent as a crop, saved
  as `agent_files/pilot_views/look_NN_<frame>.jpg` (`image`).
- **Events:** `route_set`, `verify_start` / `verify_end` (with the look number, decision and
  choice), `rejoin_start` / `rejoin_end` (with the metres skipped), `pilot_report`,
  `pilot_ignored`, `plan_limit` and `mission_end` (who ended it, and the share of the area on
  the map). They carry `mission_s`, the mission time in seconds.
- **`metrics.ai_pilot`** in `result.json`, shown on the scorecard under "AI pilot decisions" and
  not scored (the decisions already count through the mission, planning and safety scores):
  plan calls, their time, cost and repairs; the heights chosen; closer looks and their time;
  the time flying back to the route; the return, skip and replan choices; the metres skipped;
  reports made directly and after a look; possible people passed without a look; total thinking
  time; and what ended the mission. The scorecard's "VLM $" includes the plan calls.

## Next

Teams of AI pilots that share one photo map: a central team shares it directly, a distributed
team sends map pieces over the simulated radio.
