"""The Gazebo server inside this Python process: load a world, step it, command the drone, take photos.

Everything Gazebo-specific is here (and only imported when a ``GzSim`` is made), so the rest of ``vivid2`` and
its tests run without Gazebo. The server runs paused; ``step(n)`` runs ``n`` physics steps and returns when
they are done, so the simulation is deterministic and independent of the machine's speed. A photo is taken in
lockstep: the camera rig is placed, its cameras are triggered, and they render during the next steps.

One Gazebo server at a time per Python process (two at once crash Gazebo's renderer): making a ``GzSim`` closes
the one before. Gazebo Harmonic (gz-sim 8) is the tested version; Ionic and Jetty's Python modules are tried too.
"""
from __future__ import annotations

import gc
import importlib
import math
import os
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.gz import sdf

# (sim, transport, msgs, math) Python modules per Gazebo release: Harmonic, Ionic, Jetty
_RELEASES = (("gz.sim8", "gz.transport13", "gz.msgs10", "gz.math7"),
             ("gz.sim9", "gz.transport14", "gz.msgs11", "gz.math8"),
             ("gz.sim10", "gz.transport15", "gz.msgs12", "gz.math9"))


class GazeboMissing(ImportError):
    pass


def gz_modules() -> Dict[str, Any]:
    """Gazebo's Python modules: ``sim``, ``transport``, ``msgs`` (twist, boolean, image) and ``math``."""
    errors = []
    for names in _RELEASES:
        try:
            sim, tr, msgs, gmath = (importlib.import_module(n) for n in names)
            return {"sim": sim, "transport": tr, "math": gmath, "release": names[0],
                    "Twist": importlib.import_module(names[2] + ".twist_pb2").Twist,
                    "Boolean": importlib.import_module(names[2] + ".boolean_pb2").Boolean,
                    "Image": importlib.import_module(names[2] + ".image_pb2").Image}
        except ImportError as e:  # noqa: PERF203
            errors.append(f"{names[0]}: {e}")
    raise GazeboMissing("Gazebo's Python bindings were not found (" + "; ".join(errors) + "). Install them as in "
                        "docs/course/gazebo.md, e.g. micromamba create -n vivid2gz -c conda-forge gz-sim8 "
                        "gz-transport13-python gz-msgs10-python gz-math7-python")


def set_renderer(mode: str) -> None:
    """Choose how photos are rendered, before the first Gazebo server starts: ``cpu`` (Mesa's llvmpipe: works
    everywhere and is fast enough), ``gpu`` (the default GPU; on WSL2 through Direct3D 12), or ``auto`` (leave
    the system's choice; on WSL2 that is llvmpipe; the environment variable ``VIVID2_GZ_RENDERER`` can set it)."""
    if mode == "auto":
        mode = os.environ.get("VIVID2_GZ_RENDERER", "auto")
    if mode == "cpu":
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    elif mode == "gpu":
        os.environ.pop("LIBGL_ALWAYS_SOFTWARE", None)
        if "microsoft" in os.uname().release.lower():  # WSL2: Mesa's Direct3D 12 driver reaches the GPU
            os.environ["GALLIUM_DRIVER"] = "d3d12"
    elif mode != "auto":
        raise ValueError(f"renderer {mode!r}: use cpu, gpu or auto")


def decode_image(msg: Any) -> np.ndarray:
    """A gz.msgs Image as an array: float32 (H, W) for depth, uint8 (H, W, C) otherwise."""
    h, w = int(msg.height), int(msg.width)
    data = msg.data
    if msg.pixel_format_type == 13:  # R_FLOAT32
        return np.frombuffer(data, np.float32).reshape(h, w)
    return np.frombuffer(data, np.uint8).reshape(h, w, len(data) // (h * w))


class GzSim:
    """One Gazebo world in this process (one at a time)."""

    _live: Optional["weakref.ref[GzSim]"] = None  # the process's open server

    def __init__(self, world_path: Path, cameras: Sequence["sdf.RigCamera"], drone: str = sdf.DRONE,
                 rig: str = sdf.RIG, physics_step_s: float = sdf.PHYSICS_STEP_S):
        g = gz_modules()
        prev = GzSim._live() if GzSim._live is not None else None
        if prev is not None:
            prev.close()
        self.closed = False
        self.g = g
        self.cameras = list(cameras)
        self.drone_name, self.rig_name = drone, rig
        self.physics_step_s = physics_step_s
        self.p = np.zeros(3)  # Gazebo frame: x east, y north, z up
        self.v = np.zeros(3)
        self.yaw = 0.0  # Gazebo yaw (rad), 0 = east, counter-clockwise
        self.t = 0.0
        self.contacts = 0
        self._rig_cmd: Optional[Tuple[float, ...]] = None
        self._force: Optional[Callable[[np.ndarray, np.ndarray, float], Sequence[float]]] = None
        self._h: Dict[str, Any] = {}
        self._images: Dict[str, Any] = {}
        self._cv = threading.Condition()
        sim = g["sim"]
        self.fixture = sim.TestFixture(str(world_path))
        self.fixture.on_pre_update(self._pre)
        self.fixture.on_post_update(self._post)
        self.fixture.finalize()
        self.server = self.fixture.server()
        self.node = g["transport"].Node()
        self._twist = self.node.advertise(f"/{drone}/gazebo/command/twist", g["Twist"])
        self._enable = self.node.advertise(f"/{drone}/enable", g["Boolean"])
        self._triggers = {t: self.node.advertise(sdf.trigger_topic(t), g["Boolean"])
                          for t in sorted({c.trigger for c in self.cameras})}
        for c in self.cameras:
            topic = sdf.camera_topic(c) + ("/labels_map" if c.kind == "segmentation" else "")
            self.node.subscribe(g["Image"], topic, self._image_cb(c.name))
        self.server.run(True, 1, False)  # load the world and read the drone's state
        self._enable.publish(g["Boolean"](data=True))
        GzSim._live = weakref.ref(self)

    # -- the step callbacks (Gazebo's thread) ---------------------------------------------------------------------
    def _handles(self, ecm) -> None:
        sim = self.g["sim"]
        world = sim.World(sim.world_entity(ecm))
        self._h["drone"] = sim.Link(sim.Model(world.model_by_name(ecm, self.drone_name)).canonical_link(ecm))
        self._h["rig"] = sim.Model(world.model_by_name(ecm, self.rig_name))

    def _pre(self, info, ecm) -> None:
        if "drone" not in self._h:
            self._handles(ecm)
        if self._rig_cmd is not None:
            self._h["rig"].set_world_pose_cmd(ecm, self.g["math"].Pose3d(*self._rig_cmd))
            self._rig_cmd = None
        if self._force is not None:
            f = self._force(self.p, self.v, self.t)
            if any(f):
                self._h["drone"].add_world_force(ecm, self.g["math"].Vector3d(*[float(x) for x in f]))

    def _post(self, info, ecm) -> None:
        if "drone" not in self._h:
            self._handles(ecm)
        link = self._h["drone"]
        pose = link.world_pose(ecm)
        vel = link.world_linear_velocity(ecm)
        self.p = np.array([pose.pos().x(), pose.pos().y(), pose.pos().z()])
        if vel is not None:
            self.v = np.array([vel.x(), vel.y(), vel.z()])
        self.yaw = float(pose.rot().yaw())
        st = info.sim_time
        self.t = st.total_seconds() if hasattr(st, "total_seconds") else float(st)

    def _image_cb(self, name: str):
        def cb(msg) -> None:
            with self._cv:
                self._images[name] = msg
                self._cv.notify_all()
        return cb

    # -- the API ------------------------------------------------------------------------------------------------
    def step(self, n: int) -> None:
        if self.closed:
            raise RuntimeError("this Gazebo world is closed (one world per Python process: a newer one replaced it)")
        if n > 0:
            self.server.run(True, int(n), False)

    def command(self, v_world: Sequence[float], yaw_rate: float = 0.0) -> None:
        """Velocity (Gazebo frame, m/s) and yaw rate (rad/s, counter-clockwise) for the velocity controller,
        which takes them in the drone's heading frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vx, vy, vz = (float(x) for x in v_world)
        msg = self.g["Twist"]()
        msg.linear.x, msg.linear.y, msg.linear.z = c * vx + s * vy, -s * vx + c * vy, vz
        msg.angular.z = float(yaw_rate)
        self._twist.publish(msg)

    def set_force(self, fn: Optional[Callable[[np.ndarray, np.ndarray, float], Sequence[float]]]) -> None:
        """A force on the drone (Gazebo frame, N) applied every physics step: ``fn(p, v, t)`` (wind)."""
        self._force = fn

    def place_rig(self, x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> None:
        """Put the camera rig there at the next physics step (Gazebo frame and angles)."""
        self._rig_cmd = (x, y, z, roll, pitch, yaw)

    def trigger(self, key: str) -> None:
        with self._cv:
            for c in self.cameras:
                if c.trigger == key:
                    self._images.pop(c.name, None)
        self._triggers[key].publish(self.g["Boolean"](data=True))

    def collect(self, names: Iterable[str], timeout_s: float = 60.0) -> Dict[str, np.ndarray]:
        """The images of the named cameras once they have all arrived (after a trigger and some steps)."""
        want = set(names)
        with self._cv:
            ok = self._cv.wait_for(lambda: want <= set(self._images), timeout=timeout_s)
            msgs = {k: self._images.pop(k) for k in want if k in self._images}
        if not ok:
            raise TimeoutError(f"no image from {sorted(want - set(msgs))} after {timeout_s:g} s")
        return {k: decode_image(m) for k, m in msgs.items()}

    def close(self) -> None:
        """Shut the server down and let go of its topics (another world can be opened after this)."""
        if self.closed:
            return
        self.closed = True
        try:
            self.command((0.0, 0.0, 0.0))
        except Exception:  # noqa: BLE001
            pass
        for a in ("_twist", "_enable", "_triggers", "node", "server", "fixture"):
            if hasattr(self, a):
                delattr(self, a)
        self._h.clear()
        self._images.clear()
        if GzSim._live is not None and GzSim._live() is self:
            GzSim._live = None
        gc.collect()
