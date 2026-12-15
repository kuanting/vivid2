# Coordinates, heights and cameras

Most bugs in a first search plan are frame bugs: a height measured from the wrong ground, a sign the
wrong way round, a camera that looks backwards. This page sets out the conventions VIVID 2 and Lite use.
Notebook [02 What the camera sees](notebooks/02_camera_and_sensor.ipynb) and
[05 From a pixel to the ground](notebooks/05_photos_to_ground.ipynb) let you try them out.

## The world frame: NED

Positions are **NED**: metres **north**, **east** and **down** from the map's origin. NED is the usual
frame in aviation and in PX4 and Project AirSim. It is right-handed, and *down* is positive, so a point
high up has a large negative down.

- On Landslide the home pad's ground is about 205 m above the origin: its down is about −205.
- A drone 40 m above that pad is at down −245.

**Headings** (yaw) are degrees clockwise from north, seen from above: 0 is north, 90 east, 180 south,
−90 west. A heading is `atan2(east, north)`, not `atan2(y, x)` as in a maths textbook.

In Lite the drone faces the way it flies whenever it moves faster than 1 m/s, and turns at most 90°
a second (VIVID 2's drone is set up the same way). The camera's pan is relative to that heading.

## Three kinds of height

![Heights on Landslide](../assets/course/heights.png)

| Height | Measured from | Where you meet it |
|---|---|---|
| **down** (NED) | the map's origin, positive down | Positions in the simulator, the rasters, VIVID 2's logs, Competition B's poses |
| **ALT** | the ground at the **home pad**, positive up | The heights in a Lite plan (`wp N E ALT ...`) |
| **height above ground** (AGL) | the ground right under the drone | Safety, the 120 m height ceiling, how big people look |

And one more distance that decides whether you crash: the **clearance** over the tree tops and roofs
under the drone.

With Lite's rasters (`ground_down` for the bare ground, `top_down` for the top surface; both NED down on
a 1 m grid):

```
down      = home_down − ALT                 home_down = rasters.ground(*mission.home_ne)
AGL       = rasters.ground(n, e) − down
clearance = rasters.top(n, e) − down        a crash when it falls below 0.5 m
tree height at (n, e) = rasters.ground(n, e) − rasters.top(n, e)
```

The figure shows why this matters. A plan at a constant ALT of 40 m is 97 m above the valley floor at
the right, too high to see anyone well, and it would fly into the hill on the left at ALT 20 m. A
search plan has to follow the terrain: choose the height above the ground (or the tree tops) you want
at each waypoint, and convert it to ALT.

Two more limits use heights:

- **The height ceiling:** 120 m above the ground under the drone. Above it costs 1 point a second.
- **No-fly areas:** in the course's missions, closed at every height. Flying over one does not help.

In VIVID 2 itself, a scenario's `search_area.altitude_m` is above the launch pad's ground, like ALT,
unless the scenario says `"altitude_ref": "terrain"`. A VIVID 2 stack gets only a coarse map of the
bare ground (20 m cells, no trees), not Lite's 1 m rasters: real crews have a public elevation model,
not a survey of every tree.

## The camera

The search camera is a pinhole camera, 1920 × 1440 pixels, with an 80° horizontal field of view.

**Focal length in pixels.** Half the image width spans half the field of view:

```
f = (W / 2) / tan(FOV / 2) = 960 / tan(40°) ≈ 1144 px
vertical field of view = 2 · atan(720 / 1144) ≈ 64.4°
```

**Ground sample distance.** One pixel covers `range / f` metres: 4.4 cm at 50 m, 1.7 cm at 20 m.

**Footprint.** Looking straight down from a height h over flat ground, a photo covers

```
across the heading:  2 h tan(40°)  ≈ 1.68 h      84 m from 50 m
along the heading:   2 h · 720/1144 ≈ 1.26 h     63 m from 50 m
```

The image's top edge is ahead of the drone and its right edge to the drone's right. Survey lanes are
spaced by the footprint *across* the heading, less an overlap (the *sidelap*), and photos are taken every
second along the heading.

![Camera footprints and the size of a person](../assets/course/camera.png)

**The gimbal.** The camera hangs on a gimbal: **tilt** is the angle below the horizon (−90 looks straight
down, the default; up to +10), **pan** turns it right of the drone's heading (−180 to 180). It moves at
60° a second. Tilting forward (left figure) sees much farther ahead, but the far part of the photo is
far away, so people there are small.

**How big a person looks.** A person covers about

```
pixels ≈ (A_top · cos a + A_side · sin a) · (f / r)²
```

where r is the range from the camera, a the angle of the line of sight from the vertical (0 straight
down), and A_top and A_side the person's area seen from above and from the side: a standing person is
0.12 m² from above but 1.05 m² from the side; a lying person 0.46 m² from above. The right figure shows
the result. **From straight above, a standing person drops under the 80 px visibility threshold beyond
about 43 m; seen from the side, beyond about 130 m.** That is why low flights and oblique looks pay off.
Trees and fog reduce it further: see [the planning tutorial](planning.md#what-the-camera-can-see).

**Zoom.** In VIVID 2, and for agents on Lite, the camera can also zoom from 80° down to 8°
(`ctx.point_camera(fov_deg=...)`). A Lite plan cannot zoom: its camera is always at 80°.

## From the world to a pixel, and back

**The camera frame** is x forward (along the optical axis), y right, z down: Project AirSim's convention.
A rotation matrix R holds the camera's axes in NED, as columns. In Lite it is
`rot_cam(yaw + pan, tilt)` = R_z(yaw + pan) · R_y(tilt). In Competition B's `poses.csv` it is given as a
quaternion (qw, qx, qy, qz), camera to world.

**World to pixel.** For a point P seen by a camera at C:

```
(x, y, z) = Rᵀ · (P − C)            the point in the camera frame; visible only if x > 0
u = W/2 + f · y / x                 column, from the left
v = H/2 + f · z / x                 row, from the top
```

**Pixel to world.** A pixel (u, v) is a ray from the camera:

```
d = R · [1, (u − W/2) / f, (v − H/2) / f]
```

You then need one more number to know *where* along the ray the person is:

- **The ground model.** Walk along the ray until it goes below the ground: `C + s·d` with the smallest
  s where its down reaches the ground's down there. Simple, but a person under a tree, on a roof or on
  a mis-measured slope ends up in the wrong place.
- **A depth image.** VIVID 2's depth is *planar*: the distance along the optical axis, not along the
  ray. With depth z at the pixel, the point is `C + z · d` (d's first camera component is 1). In
  Competition B depth images are half size, in millimetres, 0 where there is none, and stop at 65.5 m.
  At the edge of a tree crown the depth may hit the crown, not the person.

**How errors grow.** Seen straight down from 50 m, 1° of error in the camera's angle moves the point
on the ground by about 0.9 m. Seen 45° from the vertical from the same height, it moves it by about
1.7 m, and every metre of error in the ground's height moves it by another metre. An 8 m match radius
(Competition B) or 10 m (VIVID 2) is generous straight down and tight at a low angle.
