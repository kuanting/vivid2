"""Author VIVID 2's poses of people stuck in deep snow, in Blender.

Run headless with Blender 4.2+ (tested 5.1):

    blender --background --factory-startup --python tools/stuck_poses_blender.py -- \\
        --skeleton unreal/VIVID2Env/SourceData/Hikers/VIVID2_Wave_OneArm.fbx \\
        --out unreal/VIVID2Env/SourceData/Hikers

A rider who falls into a tree well or soft snow usually goes in head first and can't get out: what
shows is the legs, with the board or the skis still on. Nobody like that can wave. Three still clips
(a 1 s take holding the pose), all with the origin at the snow surface, so that a scenario places them
like anyone else, on the ground:

  * ``VIVID2_Stuck_Board``: head down, the hips half a metre under the surface, both feet side by side
    on a snowboard (its base to the sky), one end higher than the other;
  * ``VIVID2_Stuck_Skis``: head down, the legs apart and crossed by their skis, one foot higher;
  * ``VIVID2_Stuck_Slumped``: buried to the waist in a hollow of broken snow, fallen forward on to it:
    the chest and the head down on the snow, one arm reaching out, the other limp; no waving.

Coordinates: Blender armature space of the FBX (cm), z up, origin at the snow surface; the person faces
+X when upright, left is +Y. Unreal mirrors Y. ``tools/build_hikers.py`` imports the clips;
``tools/build_avalanche_winter.py --steps people`` puts the board, the skis and the boots on.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import injured_pose_blender as ip  # noqa: E402
import wave_clips_blender as wc  # noqa: E402

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def turn(front: Vector, up: Vector) -> Matrix:
    """The rotation (3x3) from the reference pose (facing -Y, up +Z) to this front and up."""
    f = front.normalized()
    u = (up - f * up.dot(f)).normalized()
    to = Matrix((f, u, f.cross(u))).transposed()
    ref = Matrix((-Y, Z, (-Y).cross(Z))).transposed()
    return to @ ref.inverted()


def leaning(deg: float) -> tuple:
    """(front, up) of a body pitched forward by ``deg`` about its left-right axis (180: upside down)."""
    a = math.radians(deg)
    return Vector((math.cos(a), 0, -math.sin(a))), Vector((math.sin(a), 0, math.cos(a)))


POSES = {
    # foot: ankle position, direction of the toes, direction the sole faces
    "VIVID2_Stuck_Board": dict(
        hips=Vector((4, 0, -50)), body=leaning(168.0), spine=4.0, head=0.0,
        feet={"l": (Vector((-6, 25, 33)), Vector((-0.98, 0.0, 0.14)), Vector((0.14, -0.28, 0.95))),
              "r": (Vector((-6, -25, 18)), Vector((-0.98, 0.0, 0.14)), Vector((0.14, -0.28, 0.95)))},
        knee=Vector((-1.0, 0.0, 0.1)), arms="down"),
    "VIVID2_Stuck_Skis": dict(
        hips=Vector((4, 0, -50)), body=leaning(166.0), spine=4.0, head=0.0,
        feet={"l": (Vector((-4, 20, 35)), Vector((-0.93, 0.28, 0.22)), Vector((0.20, 0.10, 0.97))),
              "r": (Vector((8, -22, 20)), Vector((-0.90, -0.42, -0.10)), Vector((-0.08, -0.12, 0.99)))},
        knee=Vector((-1.0, 0.0, 0.1)), arms="down"),
    "VIVID2_Stuck_Slumped": dict(
        hips=Vector((-20, 0, -58)), body=leaning(44.0), spine=7.0, head=16.0,
        feet={"l": (Vector((-34, 14, -138)), Vector((0.9, 0.2, -0.4)), Vector((-0.4, 0.0, -0.9))),
              "r": (Vector((-8, -12, -140)), Vector((0.95, -0.1, -0.3)), Vector((-0.3, 0.0, -0.95)))},
        knee=Vector((1.0, 0.0, 0.1)),
        # wrist, elbow pole, palm
        arms={"r": (Vector((74, -30, 2)), Vector((0.0, -1.0, 0.5)), -Z),
              "l": (Vector((34, 50, -6)), Vector((-0.3, 0.8, 0.7)), -Z)}),
}


def make_controller(rig: wc.Rig, p: dict):
    h = rig.head
    arms = {s: ip.limb(rig, f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}",
                       (h[f"lowerarm_{s}"] - h[f"upperarm_{s}"]).cross(h[f"hand_{s}"] - h[f"lowerarm_{s}"])) for s in "lr"}
    legs = {s: ip.limb(rig, f"thigh_{s}", f"calf_{s}", f"foot_{s}", (h[f"calf_{s}"] - h[f"thigh_{s}"]).cross(Y)) for s in "lr"}
    front, up = p["body"]
    body = turn(front, up)
    left = body @ X  # the reference pose's left is +X
    solved = {}

    def ctrl(name, m, pose):
        if name == "pelvis":
            return ip.place(rig.rest[name], p["hips"], body)
        if name in ("spine_03", "spine_04", "spine_05"):
            return wc.about(m, m.translation, wc.rot(left, p["spine"]))
        if name in ("neck_01", "neck_02", "head"):
            return wc.about(m, m.translation, wc.rot(left, p["head"] / 3.0))
        for s in "lr":
            if name == f"thigh_{s}":
                w, _, _ = p["feet"][s]
                du, dl, e, wr = ip.solve(legs[s], m.translation.copy(), w, p["knee"])
                solved["leg" + s] = dl
                reach = (w - m.translation).length / (legs[s][0].length + legs[s][1].length)
                print(f"  leg {s}: reach {reach:.2f}" + (" (WARNING: too far)" if reach > 0.995 else ""))
                return ip.place(rig.rest[name], m.translation, du)
            if name == f"calf_{s}":
                return ip.place(rig.rest[name], m.translation, solved["leg" + s])
            if name == f"foot_{s}":
                _, toes, sole = p["feet"][s]
                return ip.place(rig.rest[name], m.translation, turn(toes, -sole))
            if name == f"upperarm_{s}":
                if p["arms"] == "down":  # past the head, deep in the snow
                    sh = m.translation.copy()
                    side = 1.0 if s == "l" else -1.0
                    w, pole, palm = sh + Vector((-8, 14 * side, -46)), Vector((0, side, 0)), -front
                else:
                    w, pole, palm = p["arms"][s]
                du, dl, e, wr = ip.solve(arms[s], m.translation.copy(), w, pole)
                b1 = wr - e
                dl = Matrix.Rotation(wc.signed_angle(dl @ rig.palm[s], palm, b1), 3, b1.normalized()) @ dl
                solved[s] = dl
                return ip.place(rig.rest[name], m.translation, du)
            if name in (f"lowerarm_{s}", f"hand_{s}"):
                return ip.place(rig.rest[name], m.translation, solved[s])
            if name.endswith(f"_{s}") and wc.is_finger_joint(name):
                target = (28.0, 30.0, 18.0)[int(name.split("_")[1]) - 1]
                hand = pose[f"hand_{s}"]
                pn = (hand.to_3x3() @ rig.rest[f"hand_{s}"].to_3x3().inverted() @ rig.palm[s]).normalized()
                d = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
                return wc.about(m, m.translation, wc.rot(d.cross(pn), target - rig.bend[name]))
        return None

    return ctrl


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skeleton", required=True, help="an FBX with the UE5 Manny skeleton (one of VIVID 2's own clips)")
    ap.add_argument("--out", required=True, help="folder for the clip FBX files")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for name, p in POSES.items():
        arm, _ = wc.load_skeleton(a.skeleton)
        rig = wc.Rig(arm)
        print(name)
        pose = rig.pose(make_controller(rig, p))
        ip.bake_still(arm, rig, pose, name)
        for b in ("pelvis", "spine_05", "head", "hand_l", "hand_r", "foot_l", "foot_r", "ball_l", "ball_r"):
            t = pose[b].translation
            print(f"  {b}: {t.x:.0f} {t.y:.0f} {t.z:.0f}")
        proxy = wc.add_proxy(arm, rig)
        path = os.path.join(os.path.abspath(a.out), f"{name}.fbx")
        wc.export(arm, proxy, path)
        print(f"WROTE {path}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
