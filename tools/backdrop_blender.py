"""Write a site's backdrop mesh as FBX for Unreal (and optionally render previews).

Run headless with Blender 4.2+ (tested 5.1):

    blender --background --factory-startup --python tools/backdrop_blender.py -- \\
        --mesh unreal/VIVID2Env/SourceData/Backdrop/Lishan/backdrop_mesh.npz \\
        --out unreal/VIVID2Env/SourceData/Backdrop/Lishan/SM_VIVID2_Backdrop_Lishan.fbx

``backdrop_mesh.npz`` comes from ``vivid2 terrain backdrop`` (vivid2.backdrop): vertices in Unreal
metres (north, east, up), triangles, and a vertex colour (RGB = square root of the linear albedo,
A = canopy detail strength). Blender's frame is (north, -east, up): Unreal's FBX import turns
Blender (x, y, z) back into Unreal (x, -y, z). The colour goes out as is (``colors_type="LINEAR"``),
so the material reads the stored numbers. The mesh has one plain material slot, ``Backdrop``, and
no texture: an FBX would store a texture's absolute path, user folder included.

``--preview DIR --views ...`` also renders Cycles previews with the map's own ground (its
terrain_dtm.npz, ``--map-dtm``) in a flat colour: views are ``n,e,z,yaw_deg,pitch_deg`` in Unreal
metres and degrees (yaw from north towards east, pitch up), separated by ``;``.
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler


def build_mesh(name: str, verts: np.ndarray, faces: np.ndarray, colour: np.ndarray, uv=None, slot: str = "Backdrop",
               normals=None):
    v = np.array(verts, np.float64)
    v[:, 1] *= -1.0  # Unreal east -> Blender -y
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], faces.tolist())
    me.update(calc_edges=True)
    if hasattr(me, "shade_smooth"):
        me.shade_smooth()
    else:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    col = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    col.data.foreach_set("color", np.asarray(colour, np.float32).ravel())
    me.color_attributes.active_color = col
    if uv is not None:  # per vertex (snow hole patches: their normal maps need a tangent frame)
        layer = me.uv_layers.new(name="UVMap")
        loop_v = np.empty(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", loop_v)
        layer.data.foreach_set("uv", np.asarray(uv, np.float32)[loop_v].ravel())
    if normals is not None:  # per vertex, in the frame of verts: shade it like the landscape it lies in
        me.normals_split_custom_set_from_vertices((np.asarray(normals, np.float64) * (1.0, -1.0, 1.0)).tolist())
    mat = bpy.data.materials.new(slot)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob, mat


def export(ob, path: str) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.fbx(
        filepath=path, use_selection=True, object_types={"MESH"}, apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_NONE", global_scale=1.0, axis_forward="-Z", axis_up="Y",
        use_mesh_modifiers=False, mesh_smooth_type="FACE", use_tspace=False, add_leaf_bones=False,
        colors_type="LINEAR", bake_anim=False)


def preview(ob, mat, args) -> None:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 2
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y = 960, 720
    sc.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.42, 0.58, 0.85, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    sc.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(35), 0, math.radians(200))
    bpy.context.collection.objects.link(sun)

    nt = mat.node_tree if mat.use_nodes else None
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Col"
    sq = nt.nodes.new("ShaderNodeVectorMath")
    sq.operation = "MULTIPLY"
    nt.links.new(attr.outputs["Color"], sq.inputs[0])
    nt.links.new(attr.outputs["Color"], sq.inputs[1])
    nt.links.new(sq.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9

    if args.map_dtm:  # the map's own ground, 4 m apart, in one colour
        z = np.load(args.map_dtm)
        down, n0, e0, cell = z["down"], float(z["n0"]), float(z["e0"]), float(z["cell_m"])
        k = 4
        d = down[::k, ::k]
        ni, nj = d.shape
        ii, jj = np.meshgrid(np.arange(ni), np.arange(nj), indexing="ij")
        verts = np.column_stack([n0 + ii.ravel() * cell * k, -(e0 + jj.ravel() * cell * k), -d.ravel()])
        q = (ii[:-1, :-1] * nj + jj[:-1, :-1]).ravel()
        faces = np.column_stack([q, q + 1, q + nj + 1, q + nj])
        me = bpy.data.meshes.new("map")
        me.from_pydata(verts.tolist(), [], faces.tolist())
        me.update()
        gm = bpy.data.materials.new("map")
        gm.use_nodes = True
        g = next(n for n in gm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        g.inputs["Base Color"].default_value = tuple(float(x) for x in args.map_colour.split(",")) + (1.0,)
        me.materials.append(gm)
        m_ob = bpy.data.objects.new("map", me)
        bpy.context.collection.objects.link(m_ob)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.angle = math.radians(80.0)
    cam.data.clip_end = 60000.0
    os.makedirs(args.preview, exist_ok=True)
    for i, view in enumerate(args.views.split(";")):
        n, e, zz, yaw, pitch = (float(x) for x in view.split(","))
        cam.location = (n, -e, zz)
        # Blender camera looks down its -Z; yaw from north (+x) towards east (-y), pitch up
        cam.rotation_euler = Euler((math.radians(90.0 + pitch), 0.0, math.radians(-90.0 - yaw)), "XYZ")
        sc.render.filepath = os.path.join(args.preview, f"view_{i}.png")
        bpy.ops.render.render(write_still=True)
        print(f"preview {sc.render.filepath}")


def main(argv) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True, help="the FBX to write; the object is named after it")
    ap.add_argument("--preview")
    ap.add_argument("--views", default="0,0,330,0,-5")
    ap.add_argument("--map-dtm")
    ap.add_argument("--map-colour", default="0.06,0.07,0.035")
    args = ap.parse_args(argv)
    args.out = os.path.abspath(args.out)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system, sc.unit_settings.scale_length = "METRIC", 1.0
    z = np.load(args.mesh)
    name = os.path.splitext(os.path.basename(args.out))[0]
    ob, mat = build_mesh(name, z["verts"], z["faces"], z["colour"], z["uv"] if "uv" in z else None,
                         str(z["slot"]) if "slot" in z else "Backdrop", z["normals"] if "normals" in z else None)
    print(f"{name}: {len(ob.data.vertices)} vertices, {len(ob.data.polygons)} triangles")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    export(ob, args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")
    if args.preview:
        preview(ob, mat, args)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
