"""The photo competition's metric (tools/photo_metric.py) and helpers (vivid2.lite.photo_utils)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from vivid2.lite.photo_utils import cluster, format_reports, locate, validation_solution

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))


def _pm():
    """The metric needs pandas (Kaggle has it; the package's test install may not): skip without it."""
    pytest.importorskip("pandas")
    import photo_metric

    return photo_metric


def solution():
    import pandas as pd

    return pd.DataFrame({"flight_id": ["A", "B"],
                         "people": [json.dumps([[0, 0], [50, 0]]), json.dumps([[100, 100]])],
                         "dontcare": [json.dumps([[0, 80]]), json.dumps([])]})


def score(reports):
    pm = _pm()
    import pandas as pd

    sub = pd.DataFrame({"flight_id": ["A", "B"], "reports": [reports.get("A", ""), reports.get("B", "")]})
    return pm.score(solution(), sub, "flight_id")


def test_perfect_empty_and_tolerance():
    assert score({"A": "0.9 0 0; 0.8 50 0", "B": "0.7 100 100"}) == 1.0
    assert score({}) == 0.0
    assert score({"A": "nobody", "B": "Nobody"}) == 0.0  # the word for "no one found" (Kaggle refuses empty cells)
    assert score({"A": "0.9 0 0; 0.8 50 0", "B": "nobody"}) == pytest.approx(2 / 3)
    assert score({"A": "0.9 4 6; 0.8 50 0", "B": "0.7 100 100"}) == 1.0  # 7.2 m off: a hit
    # 8.5 m: a false alarm first, and that person is missed: precision 1/2 and 2/3 at recall 1/3 and 2/3
    assert score({"A": "0.9 6 6; 0.8 50 0", "B": "0.7 100 100"}) == pytest.approx(4 / 9)


def test_duplicates_false_alarms_and_dont_care():
    # a second report of one person is a false alarm, ranked above the last hit
    assert score({"A": "0.9 0 0; 0.85 1 0; 0.8 50 0", "B": "0.7 100 100"}) < 1.0
    # near someone never clearly visible: ignored
    assert score({"A": "0.95 0 81; 0.9 0 0; 0.8 50 0", "B": "0.7 100 100"}) == 1.0
    # a confident false alarm first: precision 1/2, 2/3, 3/4 at the hits; interpolated (the best precision at
    # this recall or more), every step counts 3/4
    assert score({"A": "0.99 300 300; 0.9 0 0; 0.8 50 0", "B": "0.7 100 100"}) == pytest.approx(0.75)


@pytest.mark.parametrize("text, msg", [("0.9 1", "expected"), ("0.9 a b", "not numbers"), ("nan 0 0", "finite"),
                                       ("; ".join(["0.5 0 0"] * 51), "more than 50")])
def test_errors_are_shown_to_the_participant(text, msg):
    with pytest.raises(_pm().ParticipantVisibleError, match=msg):
        score({"A": text})


def test_format_reports_keeps_the_most_confident():
    text = format_reports([(i / 100, float(i), 0.0) for i in range(80)])
    rows = [r.split() for r in text.split("; ")]
    assert len(rows) == 50 and float(rows[0][0]) == 0.79 and float(rows[-1][0]) == 0.30
    assert format_reports([]) == "nobody"  # Kaggle refuses empty cells


def test_cluster_merges_sightings_of_one_person():
    out = cluster([(0.6, 10.0, 10.0), (0.5, 12.0, 10.0), (0.9, 40.0, 0.0)], radius_m=6.0)
    assert len(out) == 2 and out[0][1:] == (40.0, 0.0)
    assert out[1][0] > 0.6 and 10.0 < out[1][1] < 12.0  # more sightings: more sure; position averaged


def test_locate_straight_down_on_flat_ground(tmp_path):
    np.savez(tmp_path / "g.npz", down=np.zeros((50, 50)), n0=-100.0, e0=-100.0, cell_m=5.0)
    from vivid2.lite.photo_utils import Ground

    s = 0.5 ** 0.5  # nadir camera: optical axis (x) down, image right (y) east
    pose = {"cam_n": 10.0, "cam_e": 20.0, "cam_d": -50.0, "qw": s, "qx": 0.0, "qy": -s, "qz": 0.0,
            "width": 1920, "height": 1440, "fov_deg": 80.0}
    p = locate(960.0, 720.0, pose, Ground(tmp_path / "g.npz"))
    assert np.allclose(p, [10.0, 20.0, 0.0], atol=0.05)
    depth = np.full((720, 960), 50000, np.uint16)  # 50 m, in mm, half size
    assert np.allclose(locate(960.0, 720.0, pose, None, depth), [10.0, 20.0, 0.0], atol=0.05)


def test_locate_trusts_depth_on_a_roof_and_sees_past_leaves(tmp_path):
    np.savez(tmp_path / "g.npz", down=np.zeros((50, 50)), n0=-100.0, e0=-100.0, cell_m=5.0)
    from vivid2.lite.photo_utils import Ground

    ground = Ground(tmp_path / "g.npz")
    # camera 40 m up, 20 m south of n 0, looking north and 45 degrees down (a turn of -45 degrees about east)
    c, s = 0.9238795325, 0.3826834324  # cos, sin of 22.5 degrees
    pose = {"cam_n": -20.0, "cam_e": 0.0, "cam_d": -40.0, "qw": c, "qx": 0.0, "qy": -s, "qz": 0.0,
            "width": 1920, "height": 1440, "fov_deg": 80.0}
    mm = lambda m: int(round(m * 2 ** 0.5 * 1000))  # noqa: E731  planar depth (mm) of a point m metres down the axis
    # a person on a 7 m roof at the image centre: placed on the roof, not 7 m behind it on the ground
    roof = np.full((720, 960), mm(33), np.uint16)
    assert np.allclose(locate(960.0, 720.0, pose, ground, roof), [13.0, 0.0, -7.0], atol=0.1)
    # a person on the ground seen through branches 10 m above them over most of the window or box
    leaves = np.full((720, 960), mm(40), np.uint16)
    leaves[350:362, 470:490] = mm(30)
    assert np.allclose(locate(960.0, 720.0, pose, ground, leaves), [20.0, 0.0, 0.0], atol=0.1)
    box = (940.0, 700.0, 980.0, 740.0)
    assert np.allclose(locate(960.0, 720.0, pose, ground, leaves, box=box), [20.0, 0.0, 0.0], atol=0.1)


def test_validation_solution(tmp_path):
    (tmp_path / "boxes.csv").write_text("image_id,person_id,x0,y0,x1,y1,visible_px,contrast,state\n"
                                        "F1_0001,P1,0,0,1,1,200,20,visible\nF1_0002,P2,0,0,1,1,30,20,partial\n")
    (tmp_path / "people.csv").write_text("flight_id,person_id,n,e,d,pose\nF1,P1,1,2,0,lying\nF1,P2,3,4,0,waving\n")
    (row,) = validation_solution(str(tmp_path))
    assert json.loads(row["people"]) == [[1.0, 2.0]] and json.loads(row["dontcare"]) == [[3.0, 4.0]]
