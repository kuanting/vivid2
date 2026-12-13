# Reference stacks

VIVID 2 ships reference stacks so that every environment has baselines, from the ground-truth
oracle to an AI model that flies the whole search. Pick one with `vivid2 run --agent`.

| `--agent` | Perception | Reasoner | Purpose |
|---|---|---|---|
| `coverage_gt` | Simulator ground truth (occlusion- and fog-checked) | Threshold | Oracle upper bound |
| `coverage_yolo` | YOLOX-s, COCO, tiled at full resolution (`pip install -e ".[yolo]"`) | Threshold | Off-the-shelf detector baseline |
| `vlm` | none | VLM on raw frames | VLM-only baseline |
| `hybrid` | YOLOX-s | VLM verifies candidates | Detector + VLM |
| `survey` | none | none | Records the frame bank for `eval-frames` |
| `ai_pilot` | none | The VLM flies: it plans routes and heights on a map of its own photos, and chooses its closer looks, reports and when to stop | Measures the model's own search decisions; see [The AI pilot](ai_pilot.md) |

The YOLO baseline downloads YOLOX-s (Apache-2.0) on first use. Any YOLOX or
YOLOv8/YOLO11-format ONNX file works via `--yolo-model path.onnx`.
`--verify on --dip on` gives it the same closer looks and dips as `vlm --dip`, so
only the eyes differ. See [Architecture](architecture.md#yolo-baseline).

To plug in your own stack, see [Adding your stack](adding_a_dut.md). Every stack follows
the [search rules](rules.md):
- no ground truth;
- every photo costs mission time and is recorded;
- each report cites the stack's own search-camera photo.

The drone's search camera is on a gimbal (tilt, pan, zoom). A forward camera helps it steer
among trees. The reference closer look points the camera at the candidate. With `--zoom on`, the
close-ups after the first also use the camera's optical zoom: new, sharper photos, not
enlargements. See [Architecture](architecture.md#closer-look-before-reporting-reference-agents).

## Teams of drones

Scenarios can be flown by teams of up to four drones (`fleet.size`), as one central agent
commanding every drone (`--team central`) or one agent per drone that shares only what it sends
over a simulated radio (`--team dist`). `campaigns/forest_team_v0.1.jsonc` flies a 650 × 550 m
search with 1, 2 and 4 drones and reports how each team stack scales. See
[Teams of drones](teams.md).

## Flying by hand

`vivid2 fly --map ForestSAR` (or `--scenario <file>`) puts a drone on a map for you to fly with a
radio, gamepad or keyboard: a 5-inch FPV quad, or the benchmark quad with its tilting search
camera. Nothing is recorded or scored. It needs a pilot plugin that is not part of VIVID 2; see
[Manual flight](manual_flight.md).
