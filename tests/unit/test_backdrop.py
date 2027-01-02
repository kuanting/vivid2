"""The backdrop: distant terrain round a site's maps (vivid2.backdrop)."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from vivid2 import backdrop as bd
from vivid2.cli import site_of_map
from vivid2.dem import GeoDEM
from vivid2.terrain import TerrainModel

REPO = Path(__file__).resolve().parents[2]
LAT0, LON0, HOME_ALT = 24.2436, 121.2467, 1985.0
SMALL_RINGS = ((42, 64, 1), (64, 128, 2), (128, 256, 4))


def _dem(low_m: float) -> GeoDEM:
    """Gently rolling lowland about ``low_m`` below Unreal Z = 0, on a 0.002 degree grid."""
    step, half = 0.002, 0.3
    k = int(2 * half / step) + 1
    lat = LAT0 + half - np.arange(k) * step
    lon = LON0 - half + np.arange(k) * step
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    z = HOME_ALT - low_m + 40.0 * np.sin(la * 300.0) * np.cos(lo * 250.0)
    return GeoDEM(z=z, lat_r0=lat[0], lon_c0=lon[0], dlat=step, dlon=step, source="synthetic")


def _site(low_m: float = 300.0, **kw) -> bd.Site:
    """A map on a 60 m high table (8 m grid) above the lowland: nothing round it hides the horizon."""
    ax = np.arange(127) * 8.0 - 504.0
    n, e = np.meshgrid(ax, ax, indexing="ij")
    edge = TerrainModel(down=-(60.0 + 0.01 * n + 0.02 * e), n0=-504.0, e0=-504.0, cell_m=8.0, source="table")
    return bd.Site(name="Test", lat0=LAT0, lon0=LON0, home_alt=HOME_ALT, dem=_dem(low_m), edge=edge,
                   eye_z_m=300.0, seed=7, palette=kw.pop("palette", "lishan"), **kw)


@pytest.fixture(scope="module")
def built():
    site = _site()
    return site, bd.build(site)


def _edges(faces):
    return Counter((int(a), int(b)) for f in faces for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])))


def test_rings_are_watertight_and_wound_one_way():
    mesh = bd.ring_mesh(SMALL_RINGS)
    edges = _edges(mesh.faces)
    assert max(edges.values()) == 1  # no edge twice in one direction: one winding throughout
    open_edges = [e for e in edges if (e[1], e[0]) not in edges]
    pts = mesh.ij[np.array(open_edges)]  # (k, 2 ends, 2)
    cheb = np.abs(pts).max(axis=2)
    on_inner = (cheb == 42).all(axis=1)
    on_outer = (cheb == 256).all(axis=1)
    assert (on_inner | on_outer).all()  # cracks would leave open edges where the rings meet
    assert on_inner.sum() == 8 * 42 and on_outer.sum() == 8 * 256 // 4
    verts = np.column_stack([mesh.ij * bd.UNIT_M, np.zeros(len(mesh.ij))])
    assert (bd.face_normals(verts, mesh.faces)[:, 2] > 0).all()  # up in Blender's frame (y = -east)
    assert len(mesh.border) == 8 * 42 and (np.abs(mesh.ij[mesh.border]).max(axis=1) == 42).all()


def test_rings_must_nest():
    with pytest.raises(ValueError):
        bd.ring_mesh(((42, 64, 1), (66, 128, 2)))
    with pytest.raises(ValueError):
        bd.ring_mesh(((42, 63, 2),))


def test_edge_takes_the_maps_heights_and_blends_out(built):
    site, b = built
    v = b.verts.astype(float)
    surface = v[: len(v) - 2 * 8 * 42]
    out = bd.outside_m(surface[:, 0], surface[:, 1])
    assert out.min() >= -1e-6  # nothing inside the map
    edge = np.abs(out) < 1e-6
    want = -site.edge.down_at(surface[edge, 0], surface[edge, 1])
    assert np.abs(surface[edge, 2] - want).max() < 1e-3
    # past the blend the ground is the DEM's (lowered for curvature), plus any rim lift
    n, e = np.array([800.0, -900.0]), np.array([0.0, 650.0])
    assert np.allclose(bd.base_z(site, n, e), bd.dem_z(site, n, e))


def test_skirt_hangs_below_the_edge_facing_the_map(built):
    _, b = built
    k = 8 * 42
    top, bot = b.verts[-2 * k:-k], b.verts[-k:]
    assert np.allclose(top[:, :2], bot[:, :2]) and np.allclose(top[:, 2] - bot[:, 2], bd.SKIRT_M)
    skirt = b.faces[-2 * k:]
    nrm = bd.face_normals(b.verts.astype(float), skirt)
    mid = bd.blender_frame(b.verts[skirt].mean(axis=1))
    assert ((nrm[:, :2] * -mid[:, :2]).sum(axis=1) > 0).all()


def test_rim_lift_hides_the_horizon_from_every_eye(built):
    site, b = built
    assert site.lift.max() > 300.0  # the lowland lies far below the eye: the rim had to rise
    ang, _ = bd.horizon_angles(site)
    assert ang.min() >= bd.MARGIN_DEG - 1e-6
    assert b.info["horizon"]["min_margin_deg"] >= 0.3
    # and without the lift the horizon shows
    bare, _ = bd.horizon_angles(site, z_of=lambda n, e: bd.base_z(site, n, e))
    assert bare.min() < 0


def test_lift_spares_ground_near_the_map(built):
    site, _ = built
    n = np.array([0.0, 3000.0, 7000.0])
    e = np.zeros(3)
    assert np.allclose(bd.height(site, n, e), bd.base_z(site, n, e))


def test_outer_band_falls_away_so_the_skyline_is_a_crest(built):
    site, b = built
    x = bd.EXTENT_M
    # untouched until the band; the full drop on the outer edge, sides and corners alike
    assert bd.falloff(np.array([0.0, x - bd.FALLOFF_W_M, 3000.0]), np.array([0.0, 0.0, x - bd.FALLOFF_W_M])).max() == 0
    assert np.allclose(bd.falloff(np.array([x, -x, 5000.0, x]), np.array([0.0, 7000.0, -x, x])), bd.FALLOFF_M)
    r = np.linspace(x - bd.FALLOFF_W_M, x, 60)
    assert (np.diff(bd.falloff(r, np.zeros_like(r))) >= 0).all()
    # the ground applies it: lift and DEM as before, less the drop
    n, e = np.array([x, x - 500.0, -x]), np.array([0.0, x, -1234.0])
    want = bd.base_z(site, n, e) + bd.lift_amp(site, n, e) * bd.lift_shape(site, n, e) - bd.falloff(n, e)
    assert np.allclose(bd.height(site, n, e), want)
    # the mesh's outer border sits the full drop below the ground it would have had
    v = b.verts.astype(float)
    rim = np.abs(v[:, :2]).max(axis=1) >= x - 1e-3
    vn, ve = v[rim, 0], v[rim, 1]
    undropped = bd.base_z(site, vn, ve) + bd.lift_amp(site, vn, ve) * bd.lift_shape(site, vn, ve)
    assert np.allclose(undropped - v[rim, 2], bd.FALLOFF_M, atol=0.05)


def test_colours_are_albedos_and_detail_strengths(built):
    _, b = built
    assert b.colour.shape == (len(b.verts), 4)
    assert (b.colour >= 0).all() and (b.colour <= 1).all()
    albedo = b.colour[:, :3].astype(float) ** 2
    assert 0.02 < np.median(albedo) < 0.2  # forest: dark


@pytest.mark.parametrize("palette", ["lishan", "tateyama"])
def test_same_seed_same_ground_and_colours(palette):
    pts = np.random.default_rng(1).uniform(-20000, 20000, (500, 2))
    a, c = _site(palette=palette), _site(palette=palette)
    a.lift[:] = c.lift[:] = 400.0
    za, zc = bd.height(a, pts[:, 0], pts[:, 1]), bd.height(c, pts[:, 0], pts[:, 1])
    assert np.array_equal(za, zc)
    slope = np.full(len(pts), 20.0)
    ca = bd.PALETTES[palette](a, pts[:, 0], pts[:, 1], za + HOME_ALT, slope)
    cc = bd.PALETTES[palette](c, pts[:, 0], pts[:, 1], zc + HOME_ALT, slope)
    assert np.array_equal(ca[0], cc[0]) and np.array_equal(ca[1], cc[1])


def test_snow_above_the_line_at_tateyama():
    s = _site(palette="tateyama")
    n, e = np.zeros(2), np.array([5000.0, 5000.0])
    col, _ = bd.palette_tateyama(s, n, e, np.array([1000.0, 2600.0]), np.array([10.0, 10.0]))
    assert col[1].mean() > 0.5 > col[0].mean()


def test_canopy_lift_raises_forest_only_away_from_the_edge():
    s = _site(canopy_m=10.0)
    s.lift[:] = 0.0
    b = bd.build(s, rings=SMALL_RINGS, fit=False)
    surface = b.verts[: len(b.verts) - 2 * 8 * 42].astype(float)
    flat = bd.height(s, surface[:, 0], surface[:, 1])
    rise = surface[:, 2] - flat
    out = bd.outside_m(surface[:, 0], surface[:, 1])
    assert np.abs(rise[out < 1e-6]).max() < 1e-3 and 0 < rise[out > 100].max() <= 10.0 + 1e-3


def test_canopy_texture_tiles_round_mid_grey():
    img = bd.canopy_texture(px=128).astype(float)
    assert abs(img.mean() - 128) < 6 and img.std() > 30
    seam = np.abs(img[:, 0] - img[:, -1]).mean() + np.abs(img[0] - img[-1]).mean()
    inner = np.abs(img[:, 60] - img[:, 61]).mean() + np.abs(img[60] - img[61]).mean()
    assert seam < 2.5 * inner  # no seam where it repeats
    assert np.array_equal(bd.canopy_texture(px=128), bd.canopy_texture(px=128))


@pytest.mark.parametrize("name, site", [("ForestSAR", "Lishan"), ("ForestYard", "Lishan"), ("ForestTaiwan", "Lishan"), ("ForestFire", "Lishan"),
                                        ("Landslide", "Lishan"), ("LandslideBefore", "Lishan"),
                                        ("Avalanche", "Tateyama"), ("AvalancheWinter", "Tateyama"), ("TestYard", None)])
def test_site_of_map(name, site):
    assert site_of_map(REPO / "sim_config", name) == site


@pytest.mark.parametrize("site", sorted(bd.SITES))
def test_committed_backdrop_records(site):
    info = json.loads((REPO / f"unreal/VIVID2Env/SourceData/Backdrop/{site}/backdrop.json").read_text(encoding="utf-8"))
    assert info["site"] == site and info["map"] == bd.SITES[site]["map"]
    assert info["horizon"]["min_margin_deg"] >= 0.3
    assert info["extent_m"] == bd.EXTENT_M and info["triangles"] > 500_000
    assert len(info["lift"]["amplitude_m"]) == bd.LIFT_BINS
    assert "Copernicus" in info["dem"]["attribution"]
