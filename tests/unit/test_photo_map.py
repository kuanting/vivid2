"""The photo map (vivid2.stack.reference.photo_map): photos land where they were taken, north up."""
import math

import numpy as np

from conftest import NADIR_Q
from vivid2.geo import rpy_to_quat, world_to_pixel
from vivid2.stack.base import Frame
from vivid2.stack.reference.lowflight import CanopyMap
from vivid2.stack.reference.photo_map import UNSEEN_BGR, PhotoMap
from vivid2.terrain import TerrainModel

POLY = [[-60, -60], [60, -60], [60, 60], [-60, 60]]
W, H, FOV = 320, 240, 80.0


def _photo(cam, q=NADIR_Q, marks=(), depth=None):
    """A grey photo from ``cam`` with a coloured 7x7 square where each (ned, bgr) mark projects."""
    rgb = np.full((H, W, 3), 90, np.uint8)
    for ned, bgr in marks:
        u, v, _ = world_to_pixel(ned, cam, q, W, H, FOV)
        rgb[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4] = bgr
    return Frame(0, 1, rgb, np.asarray(cam, float), q, FOV, depth=depth)


def _cell(m, n, e):
    return int(round((n - m.n0) / m.cell)), int(round((e - m.e0) / m.cell))


def test_a_photo_lands_where_it_was_taken():
    m = PhotoMap(POLY, TerrainModel.flat(0.0))
    red, blue = (0, 0, 255), (255, 0, 0)
    covered = m.add(_photo([0, 0, -50], marks=[([20, -10, 0], red), ([-15, 25, 0], blue)]), t_s=3.0)
    assert covered > 0 and m.photos == 1
    assert tuple(m.rgb[_cell(m, 20, -10)]) == red
    assert tuple(m.rgb[_cell(m, -15, 25)]) == blue
    # the footprint of a 50 m nadir photo: 1.68 x 50 m across (east), 1.26 x 50 m along (north)
    i, j = _cell(m, 0, 41.0)
    assert m.count[i, j] == 1 and m.count[_cell(m, 0, 43.5)] == 0
    assert m.count[_cell(m, 30.5, 0)] == 1 and m.count[_cell(m, 33.0, 0)] == 0
    assert m.first_s[i, j] == 3.0
    assert 0.2 < m.seen_share() < 0.5


def test_render_is_north_up_and_east_right():
    m = PhotoMap(POLY, TerrainModel.flat(0.0))
    red = (0, 0, 255)
    m.add(_photo([0, 0, -50], marks=[([25, 30, 0], red)]))
    out = m.render(max_side_px=400)
    img, ppm = out["photo"], out["px_per_m"]
    reds = np.argwhere((img[:, :, 2] > 200) & (img[:, :, 0] < 60) & (img[:, :, 1] < 60))
    y, x = reds.mean(axis=0)
    # north is up and east is right: the mark sits right of and above the map's centre
    centre_y, centre_x = np.argwhere((img == UNSEEN_BGR).all(axis=2)).mean(axis=0)
    assert x > centre_x and y < centre_y
    assert out["height"].shape[1] == img.shape[1]  # the same map; the height image has its colour key below


def test_straighter_views_win_and_tilted_photos_are_left_out():
    m = PhotoMap(POLY, TerrainModel.flat(0.0))
    m.add(_photo([0, 0, -50], marks=[([30, 0, 0], (0, 255, 0))]))  # the spot near this photo's edge
    m.add(_photo([30, 0, -50], marks=[([30, 0, 0], (0, 0, 255))]))  # right below this one
    assert tuple(m.rgb[_cell(m, 30, 0)]) == (0, 0, 255)
    m.add(_photo([30, 0, -50], marks=[([30, 0, 0], (255, 0, 0))]))  # the same view again: the newer wins a tie
    assert tuple(m.rgb[_cell(m, 30, 0)]) == (255, 0, 0)
    tilted = _photo([0, 0, -50], q=rpy_to_quat(0.0, math.radians(-50), 0.0))
    tilted.gimbal = {"tilt_deg": -50.0, "pan_deg": 0.0, "fov_deg": FOV}
    assert m.add(tilted) == 0


def test_photos_are_laid_on_the_measured_surface():
    # a 20 m tall block measured by depth: its top shows where it is, not shifted as if on the ground
    terrain = TerrainModel.flat(0.0)
    canopy = CanopyMap(POLY, terrain)
    cam = np.array([0.0, 0.0, -50.0])
    top = np.array([10.0, 12.0, -20.0])  # 30 m below the camera, well inside the photo
    u, v, d = world_to_pixel(top, cam, NADIR_Q, W, H, FOV)
    depth = np.full((H, W), 50.0, np.float32)
    depth[int(v) - 12:int(v) + 13, int(u) - 12:int(u) + 13] = d
    frame = _photo(cam, marks=[(top, (0, 0, 255))], depth=depth)
    canopy.add(frame)
    m = PhotoMap(POLY, terrain, canopy=canopy)
    m.add(frame)
    assert tuple(m.rgb[_cell(m, 10, 12)]) == (0, 0, 255)
    h = m.heights()
    assert abs(h[_cell(m, 10, 12)] - 20.0) < 0.5 and abs(h[_cell(m, -20, -20)]) < 0.5


def test_two_drones_maps_merge():
    a = PhotoMap(POLY, TerrainModel.flat(0.0))
    b = PhotoMap(POLY, TerrainModel.flat(0.0))
    a.add(_photo([-30, 0, -50]), drone="Drone1")
    b.add(_photo([30, 0, -50]), drone="Drone2")
    share_a = a.seen_share()
    a.merge(b)
    assert a.drones == ["Drone1", "Drone2"] and a.photos == 2
    assert a.seen_share() > share_a
    assert a.drone[_cell(a, 30, 0)] == 1 and a.drone[_cell(a, -30, 0)] == 0
