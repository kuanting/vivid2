# Tutorial: find and locate

This tutorial is for **Competition B**. A drone has flown over a disaster area and taken photos; you find
the missing people in them and say where they are on the ground. It walks through the pipeline that
almost every good solution has: detect, locate, merge, rank. The competition's photo starter notebook
trains a first detector on Kaggle's GPU; notebook
[05 From a pixel to the ground](notebooks/05_photos_to_ground.ipynb) explains the geometry and the
metric. Read [Coordinates, heights and cameras](coordinates.md) first.

## The task

For each test **flight** you get its photos (1920 × 1440), the camera's pose for every photo, a depth
image for some flights, and the map's ground model. You report each missing person once, as
`confidence north east`. The photos are VIVID 2 renders: real terrain and trees, people lying, sitting,
crouching and waving, decoys (tarps, barrels, tents, backpacks), dusk and fog.

The training flights come with boxes around every person in every photo (`boxes.csv`) and the people's
positions (`people.csv`). A box is `visible` (clear enough to be found: at least 80 pixels and enough
contrast) or `partial` (mostly hidden, or too small).

## The pipeline

```
photo ──► detect people (boxes, scores) ──► locate each box on the ground (north, east)
                                                     │
flight's sightings ──► merge sightings of one person ──► rank by confidence ──► report
```

Each stage has its own errors, and each can be checked on the training flights on its own: detection
against the boxes, locating against `people.csv`, merging and ranking with the competition's metric.

## Detecting small people

**People are small.** From 50 m a person is about 15 × 20 pixels of a 1920 × 1440 photo; a standing
person seen from straight above is only head and shoulders. Shrink the photo to a detector's usual
640 px input and the person becomes 5 × 7 pixels: gone.

**Tile the photo.** Cut each photo into overlapping 640 × 640 tiles at full resolution (4 × 3 tiles with
20 % overlap for 1920 × 1440), detect on each tile, shift the boxes back, and merge the duplicates in the
overlaps with non-maximum suppression (NMS). VIVID 2's own detector does exactly this, plus one pass over
the whole photo for people seen up close.

**Fine-tune.** A detector pretrained on COCO knows people seen from the side at eye level, and rarely
recognises them from above: VIVID 2's off-the-shelf YOLOX-s found no hiker from 55 m in our tests.
Fine-tune a small pretrained model on the training tiles. Ideas that usually help:

- Train on the tiles with people, plus a share of empty tiles, so the detector learns the background.
- **Hard negatives:** tiles where it fires on rocks, stumps, tarps, barrels, backpacks. The maps have decoys
  on purpose.
- The `partial` boxes are the hard cases: use them, as people or as boxes to ignore.
- Photos taken straight down have no "up": flips and 90° rotations are honest augmentations.
- Validate on a held-out **fold** (below), never on tiles of the training flights.

## Locating a box on the ground

A box is a set of pixels; the report needs metres. Choose a pixel in the box and follow its ray (see
[From the world to a pixel, and back](coordinates.md#from-the-world-to-a-pixel-and-back)):

- **Which pixel.** Straight down, the box's centre is the person's centre. In an oblique photo, the
  bottom centre of the box (the feet) is on the ground; the centre is above it.
- **Ray to ground model.** Intersect the ray with the map's ground model. Errors: the model's own
  height error, and anyone not on the bare ground (on a roof, on debris).
- **Depth.** Back-project the depth at that pixel (`C + z · d`). Errors: around a person seen through
  branches the depth may hit the leaves, metres above the person, so read a patch (the box) and take its
  far end, not its median; depth stops at 65.5 m; it is half size.
- `vivid2_photo_utils.locate(u, v, pose, ground, depth, box)` does both: the depth of the box (its 90th
  percentile) where there is depth, so a person on a roof stays on the roof; the ground model where there
  is none, which puts a person on a roof seen from far behind the house.

On the training flights you can measure each choice: locate the centre of every `visible` box and compare
with `people.csv`. Notebook 05 plots the errors by range and by camera angle.

## Merging sightings

A person seen in five photos gives five boxes and five slightly different positions. Report them five
times and four are false alarms. Cluster the located sightings of a flight and report each cluster once.
`vivid2_photo_utils.cluster` is a simple start: it takes the most confident sighting, joins every
sighting within the radius (6 m by default) to it, and repeats with what is left; each cluster is
reported at the confidence-weighted mean position, with the best confidence raised a little by each
extra sighting.

- **The radius.** Larger than your locating error, smaller than the distance between two people. 4 to
  6 m is a good start; check it on the training flights.
- **The confidence.** A person seen in several photos is more likely real than one seen once: combine
  the detector's scores and the number of sightings.

## The metric: average precision

All reports of all test flights are ranked by confidence. Going down the list, a report within **8 m** of
a person of its flight who is not yet matched is a hit; anything else is a false alarm, including a
second report of the same person. People who are never clearly visible in a flight's photos are ignored:
reports near them count neither way. The score is the area under the precision-recall curve.

What follows from it:

- **Ranking is everything.** A false alarm ranked above your true finds costs much more than one ranked
  below them. Confidences must be comparable across flights.
- **Low-confidence reports at the end of the list cost almost nothing:** they can only add recall. Report
  everything plausible, up to 50 per flight, ranked well.
- **Duplicates are false alarms.** Merge before you report.
- **8 m is generous straight down and tight at a low angle.** A good detector with a careless locate step
  scores poorly.

## Validation

`flights.csv` has a `fold` (0 to 4): flights over the same spot share a fold. Hold out a whole fold, train
on the others, and score the held-out flights with the competition's own metric
(`vivid2_photo_metric.py`; `vivid2_photo_utils.validation_solution` builds its answer file). The public
leaderboard is a small sample of the test flights; your validation fold is a second opinion.

## For the fly-off

The best students' detectors fly in VIVID 2. Export yours to ONNX with a 640 × 640 input (YOLOv8, YOLO11
or YOLOX output; the starter notebook shows how); VIVID 2 runs it tiled, as above, on every photo. With
your plan, each detection at or above your threshold is put on the ground (with the photo's depth) and
reported, at most one report per 15 m; with your agent, your code decides.

Choose the fly-off threshold differently from the competition's ranking: in VIVID 2's mission score
**every false alarm costs 10 points**, while a find is worth at most 100 divided by the number of people.
A threshold that keeps false alarms rare is worth more than a few more finds.
