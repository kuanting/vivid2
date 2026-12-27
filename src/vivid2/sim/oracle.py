"""The oracle sensor tier: photos without pictures, for big ground-truth teams (docs/swarm.md).

A rendered photo costs the simulator a GPU frame, and a team of a hundred drones photographing
every second or two needs more of them than one machine (or a few, docs/swarm.md) can render.
An agent that reads ground truth (the reference oracle, docs/rules.md) does not look at the
pixels, so with ``"swarm": {"sensor_tier": "oracle"}`` its photos are not rendered at all:

* A photo takes the same capture step of mission time as a rendered one (lockstep: the simulator
  runs that step, then each photo is taken at the drone's pose after it).
* The camera pose is the drone's pose with the camera's mount and, for the search camera, its
  gimbal (rigid to the drone, as in ``vivid2.cameras``).
* Every target whose nominal box (``TARGET_BOX_M``) projects into the image gets a ground-truth
  entry, as the simulator's annotations do. Its visible pixels are ``OCCUPANCY`` of the box's
  area inside the image, so the same pixel threshold decides whether it counts as visible; a
  target the terrain hides (on the line of sight, over the mission's elevation model) has none.
* Nothing else hides a target: no trees, buildings, fog or dark. Distractors, fires and clues are
  not seen. So the oracle tier is an upper bound, scored on its own track (docs/rules.md).

The frames are recorded like rendered ones, with no image (``Frame.rgb`` is an all-zero view of
the camera's size that takes no memory) and no depth.
"""
from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.geo import focal_px, quat_to_rot, rpy_to_quat

SENSOR_TIERS = ("render", "oracle")
TARGET_BOX_M = (0.6, 0.6, 1.7)  # a person's box: north, east, height (m), standing on its ground point
OCCUPANCY = 0.5  # share of the box's pixels that are the person
LOS_STEP_M = 2.0  # line-of-sight samples along the ray
LOS_MARGIN_M = 0.5  # the terrain must stay this far below the ray
LOS_END_M = 1.5  # the ray's last metres (at the target) are not tested
SCENE = 0  # projectairsim.types.ImageType.SCENE


class OracleError(RuntimeError):
    """The oracle tier cannot run this team (raised before the run starts)."""


def sensor_tier(spec: Dict[str, Any]) -> str:
    """The scenario's sensor tier: ``swarm.sensor_tier``, "render" unless it says otherwise."""
    tier = (spec.get("swarm") or {}).get("sensor_tier", "render")
    if tier not in SENSOR_TIERS:
        raise ValueError(f"swarm.sensor_tier must be one of {SENSOR_TIERS}, not {tier!r}")
    return tier


def quat_mul(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float, float]:
    """Hamilton product a * b of (w, x, y, z) quaternions: b's rotation, then a's."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def mount_quat(tilt_deg: float, pan_deg: float, roll_deg: float = 0.0) -> Tuple[float, float, float, float]:
    """A camera's rotation on the drone: roll, pitch ``tilt``, yaw ``pan`` (``vivid2.cameras.mount_pose``)."""
    return rpy_to_quat(math.radians(roll_deg), math.radians(tilt_deg), math.radians(pan_deg))


def camera_pose(drone_pos: Sequence[float], drone_q: Sequence[float], mount_xyz: Sequence[float],
                mount_q: Sequence[float]) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """The camera's world pose (NED position, w-x-y-z attitude) from the drone's and the mount's."""
    pos = np.asarray(drone_pos, float) + quat_to_rot(drone_q) @ np.asarray(mount_xyz, float)
    return pos, quat_mul(drone_q, mount_q)


def project_box(ground_ned: Sequence[float], cam_pos: Sequence[float], cam_q: Sequence[float], width: int,
                height: int, fov_deg: float, box_m: Sequence[float] = TARGET_BOX_M) -> Optional[Dict[str, Any]]:
    """A target's box in the image: ``{"bbox"}`` (unclipped), ``{"bbox_vis", "visible_px"}`` (inside the
    image), or None if no part of it is in view."""
    n, e, d = (float(v) for v in ground_ned)
    hn, he, h = box_m[0] / 2.0, box_m[1] / 2.0, float(box_m[2])
    corners = np.array([[n + sn * hn, e + se * he, d - z] for sn in (-1, 1) for se in (-1, 1) for z in (0.0, h)])
    p = (corners - np.asarray(cam_pos, float)) @ quat_to_rot(cam_q)  # rows: camera frame (x forward)
    front = p[:, 0] > 0.1
    if not front.any():
        return None
    p = p[front]
    f = focal_px(width, fov_deg)
    u = width / 2.0 + f * p[:, 1] / p[:, 0]
    v = height / 2.0 + f * p[:, 2] / p[:, 0]
    x1, y1, x2, y2 = float(u.min()), float(v.min()), float(u.max()), float(v.max())
    cx1, cy1, cx2, cy2 = max(x1, 0.0), max(y1, 0.0), min(x2, float(width)), min(y2, float(height))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return {"bbox": (x1, y1, x2, y2), "bbox_vis": (cx1, cy1, cx2, cy2),
            "visible_px": int(round(OCCUPANCY * (cx2 - cx1) * (cy2 - cy1)))}


def line_of_sight(terrain, cam_pos: Sequence[float], point: Sequence[float]) -> bool:
    """Whether the terrain leaves the straight line from the camera to ``point`` clear (no terrain: yes)."""
    if terrain is None:
        return True
    a, b = np.asarray(cam_pos, float), np.asarray(point, float)
    length = float(np.linalg.norm(b - a))
    if length <= LOS_END_M:
        return True
    s = np.arange(0.0, length - LOS_END_M, LOS_STEP_M) / length
    pts = a + s[:, None] * (b - a)
    ground = np.asarray(terrain.down_at(pts[:, 0], pts[:, 1]), float)
    return bool(np.all(ground > pts[:, 2] + LOS_MARGIN_M))


def oracle_photo(t_ns: int, cam_pos: Sequence[float], cam_q: Sequence[float], width: int, height: int,
                 fov_deg: float, targets: Sequence[Dict[str, Any]], terrain=None) -> Dict[str, Any]:
    """One photo as a camera message (``Frame`` fields, ``annotations`` like the simulator's, and
    ``visible``: each annotated target's visible pixels and box, as segmentation would give them)."""
    annotations, visible = [], {}
    if targets:
        for t in targets:
            box = project_box(t["ned"], cam_pos, cam_q, width, height, fov_deg)
            if box is None:
                continue
            x1, y1, x2, y2 = box["bbox"]
            annotations.append({"object_id": t["id"], "bbox2d": {"center": {"x": (x1 + x2) / 2, "y": (y1 + y2) / 2},
                                                                 "size": {"x": x2 - x1, "y": y2 - y1}}})
            centre = np.asarray(t["ned"], float) - np.array([0.0, 0.0, TARGET_BOX_M[2] / 2.0])
            seen = line_of_sight(terrain, cam_pos, centre)
            visible[t["id"]] = {"visible_px": box["visible_px"] if seen else 0,
                                "bbox_vis": list(box["bbox_vis"]) if seen else None}
    return {"time_stamp": int(t_ns), "pos_x": float(cam_pos[0]), "pos_y": float(cam_pos[1]),
            "pos_z": float(cam_pos[2]), "rot_w": float(cam_q[0]), "rot_x": float(cam_q[1]),
            "rot_y": float(cam_q[2]), "rot_z": float(cam_q[3]), "width": int(width), "height": int(height),
            "fov_deg": float(fov_deg), "annotations": annotations, "visible": visible, "oracle": True}


def blank_image(width: int, height: int) -> np.ndarray:
    """An all-zero H x W x 3 image that takes no memory (a read-only broadcast view)."""
    return np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (int(height), int(width), 3))


# camera topic -> what the oracle needs to take its photo now:
# {"drone", "width", "height", "fov_deg", "mount_xyz", "mount_q", "search"}
CameraSpec = Callable[[str], Dict[str, Any]]
# drone ids -> (sim time in ns or None, {id: ([x, y, z], [w, x, y, z])})
PoseSource = Callable[[List[str]], Tuple[Optional[int], Dict[str, Tuple[Sequence[float], Sequence[float]]]]]


class OracleTier:
    """Takes a team's photos without rendering (``TeamRuntime`` fetches through it).

    ``fetch`` and ``fetch_realtime`` have the simulator fetches' signature: (world, [(camera
    topic, image types)], capture step, register time, timeout) -> (sim time, [{image type:
    message}]). Only search cameras' photos carry ground truth.
    """

    def __init__(self, targets: Sequence[Dict[str, Any]], terrain, camera: CameraSpec, poses: PoseSource):
        self.targets = [{"id": t["id"], "ned": [float(v) for v in t["ned"]]} for t in targets]
        self.terrain = terrain
        self.camera = camera
        self.poses = poses
        self.photos = 0
        self.wall_s = 0.0

    async def fetch(self, world, requests: List[Tuple[str, List[int]]], step_ns: int, register_s: float,
                    timeout_s: float) -> Tuple[int, List[Dict[int, Any]]]:
        """Lockstep (the caller has paused): run one capture step, then take every photo."""
        t = int(await asyncio.to_thread(world.continue_for_sim_time, int(step_ns), True))
        return await self._take(requests, t)

    async def fetch_realtime(self, world, requests: List[Tuple[str, List[int]]], step_ns: int, register_s: float,
                             timeout_s: float) -> Tuple[int, List[Dict[int, Any]]]:
        """Real time: every photo at the drones' poses now."""
        return await self._take(requests, None)

    async def _take(self, requests: List[Tuple[str, List[int]]], t_ns: Optional[int]):
        specs = [self.camera(topic) for topic, _ in requests]
        t_pose, poses = await asyncio.to_thread(self.poses, sorted({s["drone"] for s in specs}))
        t = int(t_pose if t_pose is not None else t_ns)
        wall0 = time.monotonic()
        out = []
        for s in specs:
            if s["drone"] not in poses:
                raise RuntimeError(f"oracle tier: no pose for {s['drone']}")
            pos, q = poses[s["drone"]]
            cam_pos, cam_q = camera_pose(pos, q, s["mount_xyz"], s["mount_q"])
            out.append({SCENE: oracle_photo(t, cam_pos, cam_q, s["width"], s["height"], s["fov_deg"],
                                            self.targets if s["search"] else (), self.terrain)})
        self.photos += len(out)
        self.wall_s += time.monotonic() - wall0
        return t, out

    def stats(self) -> Dict[str, Any]:
        return {"photos": self.photos, "wall_s": round(self.wall_s, 3)}
