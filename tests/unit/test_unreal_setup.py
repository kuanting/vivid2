import json
import zipfile

import pytest

from vivid2 import unreal_setup as us


def _fake_plugins(root, build_id="55116800"):
    """Minimal plugin tree shaped like a built Project AirSim plugin."""
    pas = root / "ProjectAirSim"
    (pas / "Binaries/Win64").mkdir(parents=True)
    (pas / "Binaries/Win64/UnrealEditor.modules").write_text(json.dumps({"BuildId": build_id, "Modules": {}}))
    (pas / "Binaries/Win64/UnrealEditor-ProjectAirSim.dll").write_bytes(b"dll")
    (pas / "Binaries/Win64/UnrealEditor-ProjectAirSim.pdb").write_bytes(b"pdb")
    (pas / "Intermediate/Build").mkdir(parents=True)
    (pas / "Intermediate/Build/junk.obj").write_bytes(b"x" * 100)
    (pas / "SimLibs/eigen/.git").mkdir(parents=True)
    (pas / "SimLibs/eigen/.git/index").write_bytes(b"git")
    (pas / "SimLibs/eigen/Eigen.h").write_text("// eigen")
    (pas / "SimLibs/commit_hash.txt").write_text("abc123\n")
    (pas / "ProjectAirSim.uplugin").write_text("{}")
    (root / "Drone/Content").mkdir(parents=True)
    (root / "Drone/Drone.uplugin").write_text("{}")
    return root


def _env_dir(tmp_path, root):
    env = tmp_path / "VIVID2Env"
    env.mkdir()
    (env / "VIVID2Env.uproject.template.json").write_text(
        (root / "unreal/VIVID2Env/VIVID2Env.uproject.template.json").read_text(encoding="utf-8"))
    return env


def test_engines_manifest_profiles():
    engines = us.load_engines()
    assert {"5.7", "5.8"} <= set(engines["engines"])
    assert engines["engines"]["5.7"]["extra_plugins"] == ["Fab"]
    assert "ModelContextProtocol" in engines["engines"]["5.8"]["extra_plugins"]
    assert (us.REPO / engines["engines"]["5.8"]["patch"]).exists()
    with pytest.raises(us.SetupError):
        us.engine_profile("5.6", engines)


@pytest.mark.parametrize("engine", ["5.7", "5.8"])
def test_uproject_rendered_per_engine(tmp_path, root, engine):
    env = _env_dir(tmp_path, root)
    up = json.loads(us.write_uproject(engine, env).read_text())
    names = [p["Name"] for p in up["Plugins"]]
    assert up["EngineAssociation"] == engine
    assert "ProjectAirSim" in names
    assert ("ModelContextProtocol" in names) == (engine == "5.8")
    # UE 5.8 renamed the Fab plugin to FabLauncher (on by default); listing "Fab" breaks the build
    assert ("Fab" in names) == (engine == "5.7")
    assert len(names) == len(set(names))
    if engine == "5.8":  # Movie Render Queue (demo movie) is editor-only: never in packaged builds
        mrq = next(p for p in up["Plugins"] if p["Name"] == "MovieRenderPipeline")
        assert mrq == {"Name": "MovieRenderPipeline", "Enabled": True, "TargetAllowList": ["Editor"]}


def test_uproject_plugin_entries_may_be_references():
    template = {"Plugins": [{"Name": "PCG", "Enabled": True}]}
    profile = {"extra_plugins": ["PCG", "A", {"Name": "B", "Enabled": True, "TargetAllowList": ["Editor"]}, "A"]}
    up = us.render_uproject(template, "5.8", profile)
    assert up["Plugins"] == [{"Name": "PCG", "Enabled": True}, {"Name": "A", "Enabled": True},
                             {"Name": "B", "Enabled": True, "TargetAllowList": ["Editor"]}]
    assert profile["extra_plugins"][2] == {"Name": "B", "Enabled": True, "TargetAllowList": ["Editor"]}


def test_build_id_and_commit(tmp_path):
    plugins = _fake_plugins(tmp_path / "Plugins")
    assert us.plugin_build_id(plugins) == "55116800"
    assert us.simlibs_commit(plugins) == "abc123"
    assert us.read_build_id(tmp_path / "missing.modules") is None


def test_supports_ue58(tmp_path):
    hdr = tmp_path / "unreal/Blocks/Plugins/ProjectAirSim/Source/ProjectAirSim/Private/UnrealCompatibility.h"
    hdr.parent.mkdir(parents=True)
    hdr.write_text("#define UE_IS_5_7 (1)\n")
    assert not us.supports_ue58(tmp_path)
    hdr.write_text("#define UE_IS_5_8 (1)\n")
    assert us.supports_ue58(tmp_path)


def test_team_weather_fix_detected_and_its_patch_matches_the_check(tmp_path, root):
    src = tmp_path / "unreal/Blocks/Plugins/ProjectAirSim/Source/ProjectAirSim/Private/World/WeatherLib.cpp"
    src.parent.mkdir(parents=True)
    src.write_text("void UWeatherLib::initWeather() {}\n")
    assert not us.has_team_weather_fix(tmp_path)
    patch = (root / us.TEAM_WEATHER_PATCH).read_text(encoding="utf-8")
    assert "+static void HideOtherRobotsWeather(" in patch and "World/WeatherLib.cpp" in patch
    src.write_text(patch)  # whatever the patch adds is what the check looks for
    assert us.has_team_weather_fix(tmp_path)


def test_pack_excludes_intermediate_git_and_pdb(tmp_path):
    plugins = _fake_plugins(tmp_path / "Plugins")
    info = us.pack_plugin(plugins, "5.8", tmp_path / "dist", strip_pdb=True)
    names = zipfile.ZipFile(info["zip"]).namelist()
    assert "ProjectAirSim/ProjectAirSim.uplugin" in names and "Drone/Drone.uplugin" in names
    assert "ProjectAirSim/SimLibs/eigen/Eigen.h" in names
    assert not any("Intermediate" in n or "/.git/" in n or n.endswith(".pdb") for n in names)
    assert "VIVID2_PLUGIN.json" in names
    assert info["sha256"] == us.sha256_file(tmp_path / "dist" / info["file_name"])
    assert (tmp_path / "dist" / (info["file_name"] + ".sha256")).read_text().startswith(info["sha256"])


def test_zip_roundtrip_and_sha_check(tmp_path):
    plugins = _fake_plugins(tmp_path / "Plugins")
    info = us.pack_plugin(plugins, "5.8", tmp_path / "dist")
    cache = tmp_path / "cache"
    with pytest.raises(us.SetupError, match="SHA-256 mismatch"):
        us.extract_plugin_zip(tmp_path / "dist" / info["file_name"], "5.8", "0" * 64, cache)
    out = us.extract_plugin_zip(tmp_path / "dist" / info["file_name"], "5.8", info["sha256"], cache)
    assert (out / "ProjectAirSim/ProjectAirSim.uplugin").exists()
    assert us.plugin_build_id(out) == "55116800"
    # second call reuses the cache
    assert us.extract_plugin_zip(tmp_path / "dist" / info["file_name"], "5.8", None, cache) == out


def test_zip_with_path_traversal_rejected(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(us.SetupError, match="unsafe"):
        us.extract_plugin_zip(bad, "5.8", None, tmp_path / "cache")


def test_setup_from_plugin_dir_links_and_records(tmp_path, root):
    plugins = _fake_plugins(tmp_path / "Plugins")
    env = _env_dir(tmp_path, root)
    state = us.setup("5.8", plugin_dir=plugins, env_dir=env, log=lambda s: None)
    assert (env / "Plugins/ProjectAirSim/ProjectAirSim.uplugin").exists()
    assert us._is_link(env / "Plugins/ProjectAirSim")
    assert json.loads((env / "VIVID2Env.uproject").read_text())["EngineAssociation"] == "5.8"
    assert us.status(env)["plugin_build_id"] == "55116800" == state["plugin_build_id"]
    # re-running (e.g. switching engines) replaces the links
    us.setup("5.7", plugin_dir=plugins, env_dir=env, log=lambda s: None)
    assert json.loads((env / "VIVID2Env.uproject").read_text())["EngineAssociation"] == "5.7"


def test_setup_requires_exactly_one_source(tmp_path, root):
    with pytest.raises(us.SetupError, match="exactly one"):
        us.setup("5.8", env_dir=_env_dir(tmp_path, root), log=lambda s: None)


def test_onedrive_direct_link():
    assert us.onedrive_direct("https://1drv.ms/u/s!abc") == "https://1drv.ms/u/s!abc?download=1"
    assert us.onedrive_direct("https://x/y?e=1") == "https://x/y?e=1&download=1"


def _fake_pilot_plugin(path):
    path.mkdir(parents=True)
    (path / "FpvPilot.uplugin").write_text("{}")
    return path


def test_pilot_hooks_detected_and_their_patch_matches_the_check(tmp_path, root):
    plugins = _fake_plugins(tmp_path / "Plugins")
    assert not us.has_pilot_hooks(plugins)
    patch = (root / us.PILOT_HOOKS_PATCH).read_text(encoding="utf-8")
    # the file the check looks for is one the patch creates
    assert f"+++ b/unreal/Blocks/Plugins/{us.PILOT_HOOKS_HEADER}" in patch
    (plugins / us.PILOT_HOOKS_HEADER).parent.mkdir(parents=True)
    (plugins / us.PILOT_HOOKS_HEADER).write_text("// hooks")
    assert us.has_pilot_hooks(plugins) and us.pilot_hooks_version(plugins) == 1
    # the patch's header declares the version setup asks for
    assert f"+#define PROJECTAIRSIM_EXTERNAL_CONTROLLER_HOOKS_VERSION {us.PILOT_HOOKS_VERSION}\n" in patch
    _write_hooks(plugins)
    assert us.pilot_hooks_version(plugins) == us.PILOT_HOOKS_VERSION


def _write_hooks(plugins, version=us.PILOT_HOOKS_VERSION):
    header = plugins / us.PILOT_HOOKS_HEADER
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text(f"// hooks\n#define PROJECTAIRSIM_EXTERNAL_CONTROLLER_HOOKS_VERSION {version}\n")


def test_stale_pilot_hooks_are_refused_for_the_pilot(tmp_path, root):
    plugins = _fake_plugins(tmp_path / "Plugins")
    env = _env_dir(tmp_path, root)
    pilot = _fake_pilot_plugin(tmp_path / "FpvPilot")
    quiet = {"env_dir": env, "log": lambda s: None}
    _write_hooks(plugins, 1)
    with pytest.raises(us.SetupError, match="version 1"):
        us.setup("5.8", plugin_dir=plugins, pilot_plugin=pilot, **quiet)
    _write_hooks(plugins)
    state = us.setup("5.8", plugin_dir=plugins, pilot_plugin=pilot, **quiet)
    assert state["pilot_hooks_version"] == us.PILOT_HOOKS_VERSION


def test_swarm_hooks_detected_and_their_patch_matches_the_check(tmp_path, root):
    plugins = _fake_plugins(tmp_path / "Plugins")
    assert not us.has_swarm_hooks(plugins)
    patch = (root / us.SWARM_HOOKS_PATCH).read_text(encoding="utf-8")
    # the file the check looks for is one the patch creates
    assert f"+++ b/unreal/Blocks/Plugins/{us.SWARM_HOOKS_HEADER}" in patch
    (plugins / us.SWARM_HOOKS_HEADER).parent.mkdir(parents=True)
    (plugins / us.SWARM_HOOKS_HEADER).write_text("// hooks")
    assert us.has_swarm_hooks(plugins) and us.swarm_hooks_version(plugins) == 1
    # the current patch has the render split services
    assert "+//   <scene>/SwarmSetPoses" in patch
    (plugins / us.SWARM_HOOKS_HEADER).write_text("//   <scene>/SwarmSetPoses  robots")
    assert us.swarm_hooks_version(plugins) == 2
    # and compressed photos with pose times (version 3)
    assert '"pose_time_ns"' in patch
    (plugins / us.SWARM_HOOKS_HEADER).write_text('//   <scene>/SwarmSetPoses  robots ... "pose_time_ns"')
    assert us.swarm_hooks_version(plugins) == 3
    # and swarm flight (version 4), with its own controller and service
    assert "+//     Version 4 adds SwarmFly" in patch
    assert "+++ b/unreal/Blocks/Plugins/ProjectAirSim/Source/ProjectAirSim/Private/Swarm/SwarmFlight.cpp" in patch
    (plugins / us.SWARM_HOOKS_HEADER).write_text('//   <scene>/SwarmSetPoses ... "pose_time_ns" ... SwarmFly')
    assert us.swarm_hooks_version(plugins) == 4
    # plugin sources only, and no private project's name
    files = [line[len("+++ b/"):] for line in patch.splitlines() if line.startswith("+++ b/")]
    assert files and all(f.startswith("unreal/Blocks/Plugins/ProjectAirSim/Source/") for f in files)
    assert "skytwin" not in patch.lower()
    state = us.setup("5.8", plugin_dir=plugins, env_dir=_env_dir(tmp_path, root), log=lambda s: None)
    assert state["swarm_hooks"] == 4


def test_pilot_plugin_linked_enabled_kept_and_unlinked(tmp_path, root):
    plugins = _fake_plugins(tmp_path / "Plugins")
    env = _env_dir(tmp_path, root)
    pilot = _fake_pilot_plugin(tmp_path / "FpvPilot")
    quiet = {"env_dir": env, "log": lambda s: None}
    # the plugin needs the hooks in the Project AirSim plugin
    with pytest.raises(us.SetupError, match="pilot hooks"):
        us.setup("5.8", plugin_dir=plugins, pilot_plugin=pilot, **quiet)
    _write_hooks(plugins)

    def enabled():
        up = json.loads((env / "VIVID2Env.uproject").read_text())
        return [p for p in up["Plugins"] if p["Name"] == "FpvPilot"]

    state = us.setup("5.8", plugin_dir=plugins, pilot_plugin=pilot, **quiet)
    assert us._is_link(env / "Plugins/FpvPilot") and (env / "Plugins/FpvPilot/FpvPilot.uplugin").exists()
    assert enabled() == [{"Name": "FpvPilot", "Enabled": True}]
    assert state["pilot_hooks"] and state["pilot_plugin"] == str(pilot.resolve())
    # a later setup (another engine) keeps it
    us.setup("5.7", plugin_dir=plugins, **quiet)
    assert us._is_link(env / "Plugins/FpvPilot") and len(enabled()) == 1
    # --no-pilot-plugin removes the link and the uproject entry
    state = us.setup("5.8", plugin_dir=plugins, no_pilot_plugin=True, **quiet)
    assert not (env / "Plugins/FpvPilot").exists() and enabled() == [] and state["pilot_plugin"] is None
    with pytest.raises(us.SetupError, match="not the pilot plugin"):
        us.setup("5.8", plugin_dir=plugins, pilot_plugin=tmp_path, **quiet)


def test_copy_simlibs_only_when_missing(tmp_path):
    src = _fake_plugins(tmp_path / "Prebuilt") / "ProjectAirSim/SimLibs"
    dest_plugins = tmp_path / "Checkout/Plugins"
    (dest_plugins / "ProjectAirSim").mkdir(parents=True)
    us.copy_simlibs(src, dest_plugins, log=lambda s: None)
    assert us.simlibs_commit(dest_plugins) == "abc123"
    (src / "commit_hash.txt").write_text("def456\n")
    us.copy_simlibs(src, dest_plugins, log=lambda s: None)  # already there: untouched
    assert us.simlibs_commit(dest_plugins) == "abc123"
    with pytest.raises(us.SetupError, match="SimLibs"):
        us.copy_simlibs(tmp_path / "nothing", tmp_path / "Other/Plugins", log=lambda s: None)
