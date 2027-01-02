"""Runs inside the Unreal editor (Python Remote Execution) for tools/build_avalanche_winter.py.

One file, several operations (``{"op": ..., ...}`` in the JSON argument file); each prints one JSON line.
Everything here is what the MCP toolsets can't do or do one call at a time: importing a heightmap,
thousands of instances, derived meshes.
"""
import json
import sys

import unreal

EAS = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
LES = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
EAL = unreal.EditorAssetLibrary
SMS = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
LOADSAVE = unreal.EditorLoadingAndSavingUtils


def world():
    return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()


def current_level():
    return world().get_path_name().split(".")[0]


def open_level(level):
    if current_level() == level:
        return
    dirty = [str(p.get_name()) for p in LOADSAVE.get_dirty_map_packages()]
    if dirty:  # loading another level would drop these without asking
        raise RuntimeError(f"unsaved changes in {dirty}: save or discard them first")
    if not LES.load_level(level):
        raise RuntimeError(f"could not open {level}")


def landscape():
    found = [a for a in EAS.get_all_level_actors() if isinstance(a, unreal.Landscape)]
    if len(found) != 1:
        raise RuntimeError(f"expected one landscape, found {len(found)}")
    return found[0]


def op_level(a):
    """The level as a copy of ``base``, without the actors that carry one of ``drop_tags``."""
    made = not EAL.does_asset_exist(a["level"])
    if made:
        if not EAL.duplicate_asset(a["base"], a["level"]) or not EAL.save_asset(a["level"], False):
            raise RuntimeError(f"could not copy {a['base']}")
    open_level(a["level"])
    gone = [x for x in EAS.get_all_level_actors() if any(str(t) in a["drop_tags"] for t in x.tags)
            or x.get_actor_label() in a["drop_labels"]]
    if gone:
        EAS.destroy_actors(gone)
    if not any(x.get_class().get_name() == a["marker"] + "_C" for x in EAS.get_all_level_actors()):
        x = EAS.spawn_actor_from_class(EAL.load_blueprint_class(f"{a['folder']}/{a['marker']}"), unreal.Vector(0, 0, 0))
        x.set_actor_label(a["marker"])
    LES.save_current_level()
    return {"made": made, "removed": len(gone), "actors": len(EAS.get_all_level_actors())}


def op_heightmap(a):
    """Import the heightmap (as a texture holding its high byte in R and low byte in G) into the landscape,
    then write the landscape's own heights to ``export`` for a check of every vertex."""
    open_level(a["level"])
    land = landscape()
    n = int(a["vertices"])
    rl = unreal.RenderingLibrary
    rt = rl.create_render_target2d(world(), n, n, unreal.TextureRenderTargetFormat.RTF_RGBA32F)
    rl.draw_material_to_render_target(world(), rt, unreal.load_asset(a["material"]))
    ok = land.landscape_import_heightmap_from_render_target(rt, False, 0)
    return {"ok": bool(ok)}


def op_heightmap_check(a):
    open_level(a["level"])
    n = int(a["vertices"])
    rl = unreal.RenderingLibrary
    back = rl.create_render_target2d(world(), n, n, unreal.TextureRenderTargetFormat.RTF_RGBA8)
    ok = landscape().landscape_export_heightmap_to_render_target(back, True, True)  # R: high byte, G: low byte
    rl.export_render_target(world(), back, a["folder"], a["file"])
    return {"ok": bool(ok)}


def op_instance_material(a):
    """A material instance of ``parent`` with the given switches and scalars."""
    folder, name = a["path"].rsplit("/", 1)
    if EAL.does_asset_exist(a["path"]):
        mi = unreal.load_asset(a["path"])
    else:
        mi = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            name, folder, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    mel = unreal.MaterialEditingLibrary
    mel.set_material_instance_parent(mi, unreal.load_asset(a["parent"]))
    names = {"switches": [str(n) for n in mel.get_static_switch_parameter_names(mi)],
             "scalars": [str(n) for n in mel.get_scalar_parameter_names(mi)]}
    for k, v in a.get("switches", {}).items():
        if k in names["switches"]:
            mel.set_material_instance_static_switch_parameter_value(mi, k, v)
    for k, v in a.get("scalars", {}).items():
        if k in names["scalars"]:
            mel.set_material_instance_scalar_parameter_value(mi, k, v)
    mel.update_material_instance(mi)
    EAL.save_asset(a["path"], False)
    return {"path": a["path"], **names}


def op_derive(a):
    """A copy of a pack mesh with Nanite off (the project renders SM5, where a Nanite mesh draws only its
    coarse fallback), its own materials and a chain of reduced LODs."""
    if EAL.does_asset_exist(a["path"]):
        EAL.delete_asset(a["path"])
    if not EAL.duplicate_asset(a["src"], a["path"]):
        raise RuntimeError(f"could not copy {a['src']}")
    sm = unreal.load_asset(a["path"])
    ns = SMS.get_nanite_settings(sm)
    if ns.enabled:
        ns.enabled = False
        SMS.set_nanite_settings(sm, ns, apply_changes=True)
    for i, mat in enumerate(a.get("materials") or []):
        if i < len(sm.static_materials):
            sm.set_material(i, unreal.load_asset(mat))
    opts = unreal.StaticMeshReductionOptions()
    opts.auto_compute_lod_screen_size = False
    opts.reduction_settings = [unreal.StaticMeshReductionSettings(percent_triangles=p, screen_size=s) for p, s in a["lods"]]
    SMS.set_lods(sm, opts)
    hulls = a.get("hulls")
    if hulls:
        SMS.remove_collisions(sm)
        SMS.set_convex_decomposition_collisions(sm, hulls[0], hulls[1], 100000)
    EAL.save_asset(a["path"], False)
    b = sm.get_bounding_box()
    return {"path": a["path"], "tris": [sm.get_num_triangles(i) for i in range(sm.get_num_lods())],
            "min": [b.min.x, b.min.y, b.min.z], "max": [b.max.x, b.max.y, b.max.z],
            "hulls": SMS.get_convex_collision_count(sm), "simple": SMS.get_simple_collision_count(sm)}


def op_place(a):
    """Replace the actors tagged ``tag``: one actor per entry of ``sets``, each holding one mesh's instances
    ([x, y, z (cm), pitch, yaw, roll, sx, sy, sz] rows), or a plain mesh actor if ``single``."""
    open_level(a["level"])
    old = [x for x in EAS.get_all_level_actors() if a["tag"] in [str(t) for t in x.tags]]
    if old:
        EAS.destroy_actors(old)
    sub = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    lib = unreal.SubobjectDataBlueprintFunctionLibrary
    made = {}
    for s in a["sets"]:
        mesh = unreal.load_asset(s["mesh"])
        if mesh is None:
            raise RuntimeError(f"no mesh {s['mesh']}")
        xf = [unreal.Transform(unreal.Vector(*r[0:3]), unreal.Rotator(pitch=r[3], yaw=r[4], roll=r[5]), unreal.Vector(*r[6:9]))
              for r in s["rows"]]
        if s.get("single"):
            act = EAS.spawn_actor_from_object(mesh, xf[0].translation, unreal.Rotator(pitch=s["rows"][0][3], yaw=s["rows"][0][4], roll=s["rows"][0][5]))
            act.set_actor_scale3d(xf[0].scale3d)
            comp = act.static_mesh_component
        else:
            act = EAS.spawn_actor_from_class(unreal.Actor, unreal.Vector(0, 0, 0))
            root = sub.k2_gather_subobject_data_for_instance(act)[0]
            h, why = sub.add_new_subobject(unreal.AddNewSubobjectParams(
                parent_handle=root, new_class=unreal.HierarchicalInstancedStaticMeshComponent, blueprint_context=None))
            comp = lib.get_object(sub.k2_find_subobject_data_from_handle(h))
            if comp is None:
                raise RuntimeError(f"no instance component: {why}")
            comp.set_static_mesh(mesh)
            comp.add_instances(xf, False, True)
            made[s["label"]] = comp.get_instance_count()
        comp.set_collision_profile_name("BlockAll")
        comp.set_mobility(unreal.ComponentMobility.STATIC)
        act.set_actor_label(s["label"])
        act.tags = [unreal.Name(a["tag"])]
        made.setdefault(s["label"], 1)
    return {"removed": len(old), "made": made}


def op_clear_material(a):
    """Empty a material for a rebuild in place (what uses it keeps using it)."""
    unreal.MaterialEditingLibrary.delete_all_material_expressions(unreal.load_asset(a["material"]))
    return {"ok": True}


def op_hole_mesh(a):
    """A snow hole's mesh: its own surface is its collision, no Nanite, the ground's material."""
    sm = unreal.load_asset(a["path"])
    ns = SMS.get_nanite_settings(sm)
    if ns.enabled:
        ns.enabled = False
        SMS.set_nanite_settings(sm, ns, apply_changes=True)
    SMS.remove_collisions(sm)
    sm.get_editor_property("body_setup").set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    sm.set_material(0, unreal.load_asset(a["material"]))
    EAL.save_asset(a["path"], False)
    b = sm.get_bounding_box()
    own = not SMS.get_lod_build_settings(sm, 0).get_editor_property("recompute_normals")
    return {"own_normals": own, "tris": sm.get_num_triangles(0), "min": [b.min.x, b.min.y, b.min.z], "max": [b.max.x, b.max.y, b.max.z]}


def op_bones(a):
    """Where a blueprint's bones are (cm, in the blueprint's frame), from a copy spawned for a moment."""
    act = EAS.spawn_actor_from_class(EAL.load_blueprint_class(a["blueprint"]), unreal.Vector(0, 0, 0))
    try:
        body = act.get_component_by_class(unreal.SkeletalMeshComponent)
        out = {}
        for b in a["bones"]:
            t = body.get_socket_transform(b, unreal.RelativeTransformSpace.RTS_WORLD)
            out[b] = [t.translation.x, t.translation.y, t.translation.z]
        return out
    finally:
        EAS.destroy_actor(act)


def op_gear(a):
    """Static mesh components (ski gear) on a blueprint, replacing its old ones. Each has an origin and two axes
    in the blueprint's frame: ``y`` (the mesh's +Y) and ``z`` (its +Z)."""
    sub = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    lib = unreal.SubobjectDataBlueprintFunctionLibrary
    bp = unreal.load_asset(a["blueprint"])
    handles = sub.k2_gather_subobject_data_for_blueprint(bp)
    old = [h for h in handles if isinstance(lib.get_object(sub.k2_find_subobject_data_from_handle(h)), unreal.StaticMeshComponent)]
    if old:
        sub.delete_subobjects(handles[0], old, bp)
        handles = sub.k2_gather_subobject_data_for_blueprint(bp)
    for g in a["parts"]:
        h, why = sub.add_new_subobject(unreal.AddNewSubobjectParams(parent_handle=handles[0], new_class=unreal.StaticMeshComponent,
                                                                    blueprint_context=bp))
        comp = lib.get_object(sub.k2_find_subobject_data_from_handle(h))
        if comp is None:
            raise RuntimeError(f"{g['name']}: {why}")
        sub.rename_subobject(h, unreal.Text(g["name"]))
        comp.set_static_mesh(unreal.load_asset(g["mesh"]))
        if g.get("material"):
            comp.set_material(0, unreal.load_asset(g["material"]))
        rot = unreal.MathLibrary.make_rot_from_zy(unreal.Vector(*g["z"]), unreal.Vector(*g["y"]))
        comp.set_editor_property("relative_location", unreal.Vector(*g["at"]))
        comp.set_editor_property("relative_rotation", rot)
        comp.set_editor_property("relative_scale3d", unreal.Vector(*([g.get("scale", 1.0)] * 3)))
        comp.set_collision_profile_name("BlockAll")
    unreal.BlueprintEditorLibrary.compile_blueprint(bp)
    EAL.save_asset(a["blueprint"], False)
    return {"removed": len(old), "parts": [g["name"] for g in a["parts"]]}


def op_white_balance(a):
    """One unbound post-process volume that sets only the white balance."""
    old = [x for x in EAS.get_all_level_actors() if x.get_actor_label() == a["label"]]
    vol = old[0] if old else EAS.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0, 0, 0))
    vol.set_actor_label(a["label"])
    vol.set_editor_property("unbound", True)
    s = vol.get_editor_property("settings")
    s.set_editor_property("override_white_temp", True)
    s.set_editor_property("white_temp", float(a["kelvin"]))
    vol.set_editor_property("settings", s)
    return {"kelvin": vol.get_editor_property("settings").get_editor_property("white_temp")}


def op_save(a):
    return {"saved": bool(LES.save_current_level())}


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        a = json.load(f)
    print(json.dumps(globals()["op_" + a["op"]](a)))


main()
