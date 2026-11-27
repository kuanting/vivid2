"""Author VIVID 2's unconscious pose in Blender: a person collapsed face down, limp.

Run headless with Blender 4.2+ (tested 5.1):

    blender --background --factory-startup --python tools/injured_pose_blender.py -- \\
        --base <Ailive Liying_Face_Dwon_on_the_Floor FBX> --out unreal/VIVID2Env/SourceData/Hikers [--preview DIR]

The Lie Down pack's lying clips look relaxed (propped on an arm, arms folded under the head, a
stretch), which reads wrong for an avalanche or landslide victim. This pose starts from the pack's
face-down clip at 5 s (the body flat on the ground, its weight and contact right) and re-poses what
makes it look like sleep:

  * the head drops off the folded arms and turns, the cheek on the ground;
  * the right arm is flung out beside the head, slightly bent, palm down;
  * the left arm lies along the body, palm up (the back of the hand on the ground);
  * the right leg is drawn out to the side, knee bent, the left leg stays straight;
  * the hands are limp, the fingers half curled.

Writes ``VIVID2_Unconscious.fbx``: the skeleton, a 1 cm proxy mesh skinned to the pelvis (Unreal
imports animation through a skeletal mesh) and a 1 s take holding the pose. ``tools/build_hikers.py``
imports it onto the pack skeleton (pose "Unconscious"). Coordinates: Blender armature space of the
imported FBX (cm), as in ``tools/wave_clips_blender.py``; lying, the head points to +X, the body's
left is +Y and its back is +Z.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wave_clips_blender as wc  # noqa: E402

FPS = 30
BASE_T = 5.0          # s into the face-down clip
SECONDS = 1.0         # the take holds the pose this long
FLOOR = 0.0           # armature-space height of the ground (cm)
HEAD_DROP_DEG = 55.0  # the neck bends this much towards the ground once the folded arms are gone
FLOP_DEG = {"l": 15.0, "r": 25.0}  # wrist bend towards the palm: the palm-up hand curls, the palm-down one rests flat
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def load_clip(fbx: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=fbx)
    arm = bpy.data.objects["root"]
    mesh = None
    for o in list(bpy.data.objects):
        if o is arm:
            continue
        if o.type == "MESH" and o.name.endswith("LOD0"):
            mesh = o  # preview renders only; never exported
            continue
        bpy.data.objects.remove(o)
    return arm, mesh


def sample(arm, t: float) -> dict:
    """Armature-space pose matrices of the imported take at ``t`` s."""
    sc = bpy.context.scene
    sc.frame_set(int(round(t * sc.render.fps / sc.render.fps_base)))
    bpy.context.view_layer.update()
    return {pb.name: pb.matrix.copy() for pb in arm.pose.bones}


def pose_from(rig: wc.Rig, base: dict, ctrl) -> dict:
    """Like ``Rig.pose``, but bones follow the base pose (not the reference pose) unless overridden."""
    pose = {}
    for name in rig.order:
        p = rig.parent[name]
        m = base[name] if p is None else pose[p] @ base[p].inverted() @ base[name]
        pose[name] = ctrl(name, m, pose) or m
    return pose


def limb(rig: wc.Rig, upper: str, lower: str, end: str, n0: Vector):
    """Rest vectors of a two-bone limb: (upper, lower, hinge axis)."""
    h = rig.head
    return h[lower] - h[upper], h[end] - h[lower], n0.normalized()


def solve(rest, sh: Vector, w: Vector, pole: Vector):
    """Rotations (3x3) taking the rest limb to reach ``w`` from ``sh``, bending towards ``pole``."""
    a0, b0, n0 = rest
    l1, l2 = a0.length, b0.length
    e = wc.two_bone(sh, w, l1, l2, pole)
    a1, b1 = e - sh, w - e
    n1 = a1.cross(b1).normalized()
    du = wc.frame3(a1, n1) @ wc.frame3(a0, n0).inverted()
    dl = wc.frame3(b1, n1) @ wc.frame3(b0, n0).inverted()
    return du, dl, e, w


def place(m_rest: Matrix, at: Vector, d: Matrix) -> Matrix:
    return Matrix.Translation(at) @ d.to_4x4() @ wc.strip(m_rest)


def make_controller(rig: wc.Rig, base: dict):
    h = rig.head
    bp = {n: base[n].translation.copy() for n in base}
    # rest limbs; the arm hinges as wave_clips_blender (its rest elbow is bent); the knee hinge is
    # the leg's lateral axis (the reference pose faces -Y, the calf bends back to +Y)
    arms = {s: limb(rig, f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}",
                    (h[f"lowerarm_{s}"] - h[f"upperarm_{s}"]).cross(h[f"hand_{s}"] - h[f"lowerarm_{s}"])) for s in "lr"}
    legs = {s: limb(rig, f"thigh_{s}", f"calf_{s}", f"foot_{s}", (h[f"calf_{s}"] - h[f"thigh_{s}"]).cross(Y)) for s in "lr"}
    sh = {s: bp[f"upperarm_{s}"] for s in "lr"}
    hip = {s: bp[f"thigh_{s}"] for s in "lr"}
    # arm targets (wrist, elbow pole direction, palm direction)
    arm_t = {
        "r": (Vector((sh["r"].x + 24, sh["r"].y - 46, FLOOR + 6)), Vector((-0.6, -0.2, 1.0)), -Z),
        "l": (Vector((hip["l"].x - 3, hip["l"].y + 24, FLOOR + 6)), Vector((0.2, 1.0, 0.1)), Z),
    }
    # the right leg drawn out to the side, the knee on the ground
    leg_t = {"r": (Vector((hip["r"].x - 62, hip["r"].y - 24, FLOOR + 9)), Vector((0.1, -1.0, 0.05)))}
    neck_axis = (bp["head"] - bp["neck_01"]).normalized()
    solved = {}

    def ctrl(name, m, pose):
        if name in ("neck_01", "neck_02", "head"):
            share = {"neck_01": 0.35, "neck_02": 0.35, "head": 0.3}[name]
            # turn the face to the right (towards the flung arm), and let the head drop to the ground
            turn = Matrix.Rotation(math.radians(-72.0 * share), 4, neck_axis)
            drop = Matrix.Rotation(math.radians(HEAD_DROP_DEG * share), 4, Y)
            return wc.about(m, m.translation, drop @ turn)
        for s in "lr":
            if name == f"clavicle_{s}":  # shoulders halfway back to the reference pose (arms no longer overhead)
                ref = pose["spine_05"] @ rig.rest["spine_05"].inverted() @ rig.rest[name]
                q = m.to_quaternion().slerp(ref.to_quaternion(), 0.5)
                return Matrix.Translation(m.translation) @ q.to_matrix().to_4x4()
            if name == f"upperarm_{s}":
                w, pole, palm = arm_t[s]
                du, dl, e, wr = solve(arms[s], m.translation.copy(), w, pole)
                b1 = wr - e
                tw = wc.signed_angle(dl @ rig.palm[s], palm, b1)  # forearm twist: the palm faces ``palm``
                dl = Matrix.Rotation(tw, 3, b1.normalized()) @ dl
                solved[s] = dl
                return place(rig.rest[name], m.translation, du)
            if name == f"lowerarm_{s}" and s in solved:
                return place(rig.rest[name], m.translation, solved[s])
            if name == f"hand_{s}" and s in solved:
                flop = Matrix.Rotation(math.radians(FLOP_DEG[s]), 3, (solved[s] @ rig.palm[s]).cross(
                    solved[s] @ (h[f"hand_{s}"] - h[f"lowerarm_{s}"])).normalized())
                return place(rig.rest[name], m.translation, flop @ solved[s])
            if name.endswith(f"_{s}") and wc.is_finger_joint(name):
                target = (28.0, 30.0, 18.0)[int(name.split("_")[1]) - 1]
                hand = pose[f"hand_{s}"]
                pn = (hand.to_3x3() @ rig.rest[f"hand_{s}"].to_3x3().inverted() @ rig.palm[s]).normalized()
                d = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
                return wc.about(m, m.translation, wc.rot(d.cross(pn), target - rig.bend[name]))
            if name == f"thigh_{s}" and s in leg_t:
                w, pole = leg_t[s]
                du, dl, e, wr = solve(legs[s], m.translation.copy(), w, pole)
                solved["leg_" + s] = dl
                return place(rig.rest[name], m.translation, du)
            if name == f"calf_{s}" and ("leg_" + s) in solved:
                return place(rig.rest[name], m.translation, solved["leg_" + s])
            if name == f"foot_{s}" and ("leg_" + s) in solved:
                # the foot lies on its inner side, pointing out
                return place(rig.rest[name], m.translation, Matrix.Rotation(math.radians(-25.0), 3, X)
                             @ solved["leg_" + s])
        return None

    return ctrl


def ground_check(arm, mesh, tol_cm: float = 1.0) -> float:
    """How far the posed mesh sinks into the ground (cm); prints a warning past ``tol_cm``."""
    sc = bpy.context.scene
    sc.frame_set(0)
    bpy.context.view_layer.update()
    me = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    low = min((mesh.matrix_world @ v.co).z for v in me.vertices) * 100.0 - FLOOR
    mesh.to_mesh_clear()
    print(f"ground check: lowest vertex {low:+.1f} cm" + ("" if low >= -tol_cm else f" (WARNING: below -{tol_cm} cm)"))
    return low


def bake_still(arm, rig: wc.Rig, pose: dict, name: str):
    arm.animation_data_clear()
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    act = bpy.data.actions.new(name)
    arm.animation_data_create()
    arm.animation_data.action = act
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = FPS, 1.0
    n = int(round(SECONDS * FPS))
    for i in (0, n):
        rig.key(pose, i)
    sc.frame_start, sc.frame_end = 0, n
    return act


def preview(arm, out_dir: str, name: str):
    """Workbench renders over a floor: from above (as a drone), two obliques, from the side."""
    sc = bpy.context.scene
    try:
        sc.render.engine = "BLENDER_WORKBENCH"
    except TypeError:
        pass
    sc.display.shading.light = "STUDIO"
    sc.render.resolution_x, sc.render.resolution_y = 480, 360
    if sc.world is None:
        sc.world = bpy.data.worlds.new("w")
    if "floor" not in bpy.data.objects:
        bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, 0))
        bpy.context.active_object.name = "floor"
    cam = bpy.data.objects.get("cam")
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.type = "ORTHO"
        sc.collection.objects.link(cam)
    sc.camera = cam
    sc.frame_set(0)
    pel = arm.matrix_world @ arm.pose.bones["pelvis"].head
    c = Vector((pel.x + 0.2, pel.y, 0.1))
    os.makedirs(out_dir, exist_ok=True)
    for vn, (d, scale) in {"top": (Vector((0.001, 0, 1)), 2.6), "sw": (Vector((-1, -1, 0.9)), 2.6),
                           "ne": (Vector((1, 1, 0.7)), 2.6), "side": (Vector((0, -1, 0.08)), 2.6),
                           "head": (Vector((1, -0.4, 0.25)), 1.0)}.items():
        eye = c + d.normalized() * 6
        cam.location = eye
        cam.rotation_euler = (c - eye).to_track_quat("-Z", "Y").to_euler()
        cam.data.ortho_scale = scale
        sc.render.filepath = os.path.join(out_dir, f"{name}_{vn}.png")
        bpy.ops.render.render(write_still=True)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the Lie Down pack's Liying_Face_Dwon_on_the_Floor FBX")
    ap.add_argument("--out", required=True, help="folder for the clip FBX")
    ap.add_argument("--preview", help="also render preview images into this folder")
    a = ap.parse_args(argv)
    arm, mesh = load_clip(a.base)
    base = sample(arm, BASE_T)
    rig = wc.Rig(arm)
    pose = pose_from(rig, base, make_controller(rig, base))
    name = "VIVID2_Unconscious"
    bake_still(arm, rig, pose, name)
    if mesh is not None:
        ground_check(arm, mesh)
    if a.preview:
        preview(arm, a.preview, name)
    if mesh is not None:
        bpy.data.objects.remove(mesh)
    proxy = wc.add_proxy(arm, rig)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{name}.fbx")
    wc.export(arm, proxy, path)
    print(f"WROTE {path}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
