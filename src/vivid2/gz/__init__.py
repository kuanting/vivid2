"""VIVID 2 Gz: VIVID 2's missions and agents on Gazebo, for computers that can't run Unreal.

``vivid2.gz.worldgen`` builds a map's Gazebo meshes from its Lite rasters (numpy only); ``vivid2.gz.world.GzWorld``
flies a Lite mission in Gazebo as a VIVID 2 ``MissionContext`` (needs Gazebo's Python bindings). See
docs/course/gazebo.md.
"""


def __getattr__(name):  # GzWorld imports Gazebo's bindings only when it is used
    if name in ("GzWorld", "GzFlight", "GzController", "mission_world"):
        from vivid2.gz import world
        return getattr(world, name)
    raise AttributeError(name)
