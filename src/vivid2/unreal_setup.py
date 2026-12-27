"""Set up unreal/VIVID2Env for a chosen Unreal Engine version (5.7 or 5.8).

The Project AirSim plugin source compiles for both engines once the 5.8
compatibility patch is applied; only built binaries are engine-specific. A
user can get a working plugin in one of four ways:

    --plugin-dir   an already-built plugin folder (e.g. ..\\PASBlocks\\Plugins)
    --airsim-root  a Project AirSim checkout (5.8 needs patches/projectairsim-ue5.8.patch)
    --plugin-zip   a prebuilt plugin zip downloaded manually
    --download     the prebuilt plugin zip listed in unreal/engines.json

The plugin folders are linked (directory junctions on Windows) into
unreal/VIVID2Env/Plugins, VIVID2Env.uproject is rendered for the engine, and
the result is recorded in unreal/VIVID2Env/.vivid2-setup.json.

Manual flight (vivid2 fly, docs/manual_flight.md) needs two more things: the pilot hooks in
the Project AirSim plugin (patches/projectairsim-pilot-hooks.patch, applied with --airsim-root
--apply-patch) and a pilot plugin (--pilot-plugin, a folder with FpvPilot.uplugin) linked into
unreal/VIVID2Env/Plugins and enabled in the uproject. The pilot plugin is not part of VIVID 2.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
UNREAL = REPO / "unreal"
ENV_DIR = UNREAL / "VIVID2Env"
PLUGIN_NAMES = ("ProjectAirSim", "Drone")
EXCLUDED_DIRS = {"Intermediate", ".git"}
STATE_FILE = ".vivid2-setup.json"
FILE_ATTRIBUTE_REPARSE_POINT = 0x400


class SetupError(RuntimeError):
    pass


# -- engine profiles / uproject -------------------------------------------

def load_engines(path: Optional[Path] = None) -> Dict[str, Any]:
    return json.loads(Path(path or UNREAL / "engines.json").read_text(encoding="utf-8"))


def engine_profile(engine: str, engines: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    engines = engines or load_engines()
    try:
        return engines["engines"][engine]
    except KeyError:
        raise SetupError(f"unsupported engine {engine!r}; supported: {sorted(engines['engines'])}") from None


def render_uproject(template: Dict[str, Any], engine: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(template))
    out["EngineAssociation"] = engine
    names = {p["Name"] for p in out.get("Plugins", [])}
    for entry in profile.get("extra_plugins", []):
        # a plugin name, or a whole plugin reference (e.g. with "TargetAllowList": ["Editor"] for
        # editor-only plugins that must not end up in packaged builds)
        ref = {"Name": entry, "Enabled": True} if isinstance(entry, str) else dict(entry)
        if ref["Name"] not in names:
            out.setdefault("Plugins", []).append(ref)
            names.add(ref["Name"])
    return out


def write_uproject(engine: str, env_dir: Path = ENV_DIR, engines: Optional[Dict[str, Any]] = None,
                   pilot_plugin: bool = False) -> Path:
    template = json.loads((env_dir / "VIVID2Env.uproject.template.json").read_text(encoding="utf-8"))
    out = render_uproject(template, engine, engine_profile(engine, engines))
    if pilot_plugin:
        # Linked by --pilot-plugin; the plugin is off by default (EnabledByDefault false).
        out.setdefault("Plugins", []).append({"Name": PILOT_PLUGIN, "Enabled": True})
    path = env_dir / "VIVID2Env.uproject"
    path.write_text(json.dumps(out, indent="\t") + "\n", encoding="utf-8")
    return path


# -- engine / plugin inspection ---------------------------------------------

def find_engine_dir(engine: str) -> Optional[Path]:
    """Locate an installed launcher engine via the registry, then the default path."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\EpicGames\Unreal Engine\{engine}") as k:
                p = Path(winreg.QueryValueEx(k, "InstalledDirectory")[0])
                if p.exists():
                    return p
        except OSError:
            pass
    p = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Epic Games" / f"UE_{engine}"
    return p if p.exists() else None


def read_build_id(modules_file: Path) -> Optional[str]:
    try:
        return str(json.loads(modules_file.read_text(encoding="utf-8")).get("BuildId"))
    except (OSError, ValueError):
        return None


def engine_build_id(engine_dir: Optional[Path]) -> Optional[str]:
    return read_build_id(engine_dir / "Engine/Binaries/Win64/UnrealEditor.modules") if engine_dir else None


def plugin_build_id(plugins_dir: Path) -> Optional[str]:
    return read_build_id(plugins_dir / "ProjectAirSim/Binaries/Win64/UnrealEditor.modules")


def simlibs_commit(plugins_dir: Path) -> Optional[str]:
    p = plugins_dir / "ProjectAirSim/SimLibs/commit_hash.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def supports_ue58(airsim_root: Path) -> bool:
    header = airsim_root / "unreal/Blocks/Plugins/ProjectAirSim/Source/ProjectAirSim/Private/UnrealCompatibility.h"
    return header.exists() and "UE_IS_5_8" in header.read_text(encoding="utf-8", errors="ignore")


# Teams of drones: each drone's cameras must see only its own weather (fog) actor, any engine.
TEAM_WEATHER_PATCH = "patches/projectairsim-team-weather.patch"


def has_team_weather_fix(airsim_root: Path) -> bool:
    src = airsim_root / "unreal/Blocks/Plugins/ProjectAirSim/Source/ProjectAirSim/Private/World/WeatherLib.cpp"
    return src.exists() and "HideOtherRobotsWeather" in src.read_text(encoding="utf-8", errors="ignore")


# Manual flight (vivid2 fly): an external flight-controller hook, an RC input mailbox and real-time
# pacing for the sim clock. Inert unless a robot's controller is "external-controller-api".
PILOT_HOOKS_PATCH = "patches/projectairsim-pilot-hooks.patch"
PILOT_HOOKS_HEADER = "ProjectAirSim/Source/ProjectAirSim/Public/ProjectAirSimExternalController.h"
# The hooks' version, as their header defines it (a header without the define is version 1).
# Version 2: a drone at rest after a non-landing touchdown is settled, one stuck on a wall is let
# go, and the swept collision snap and body-frame contact arm (both off unless the pilot turns
# them on, so benchmark robots fly as before).
# Version 3: a host plugin can load a scene in the game (the student build's title screen); a scene's
# "preload" block spawns its objects and sets its environment, as a client does after LoadScene;
# pas.SimBindAddress (default "*", as before) sets the interfaces the sim's ports listen on.
PILOT_HOOKS_VERSION = 3
_HOOKS_VERSION_RE = re.compile(r"#define\s+PROJECTAIRSIM_EXTERNAL_CONTROLLER_HOOKS_VERSION\s+(\d+)")


def has_pilot_hooks(plugins_dir: Path) -> bool:
    return (Path(plugins_dir) / PILOT_HOOKS_HEADER).exists()


def pilot_hooks_version(plugins_dir: Path) -> int:
    """0 without the hooks, else the version their header declares."""
    header = Path(plugins_dir) / PILOT_HOOKS_HEADER
    if not header.exists():
        return 0
    m = _HOOKS_VERSION_RE.search(header.read_text(encoding="utf-8", errors="ignore"))
    return int(m.group(1)) if m else 1


def stale_hooks_message(root: Path, version: int) -> str:
    return (f"{root} has pilot hooks version {version}; this VIVID 2 needs version {PILOT_HOOKS_VERSION}. "
            f"Take the old hooks out (git -C \"{root}\" checkout -- the files {PILOT_HOOKS_PATCH} changes, "
            f"and delete the files it added), then rerun with --apply-patch. Setup re-applies the team "
            f"weather fix too if it goes with them. The swarm hooks ({SWARM_HOOKS_PATCH}) sit on top of the "
            f"pilot hooks: if they are in, take them out the same way first; setup re-applies them.")


# Swarms (docs/swarm.md): one CaptureBatch request for a whole photo batch, answered with binary
# pixels, and idle camera render targets kept at 1x1 (pas.Camera.ShrinkIdleTargets); the render
# split services; and swarm flight (SwarmFly, the swarm-flight-api controller), which flies many
# drones without holding the sim server's few request threads. Applied after the pilot hooks.
# Without it, photo batches use one GetImages per camera, which stalls from about 8 cameras a
# batch, and more than a few drones moving at once stall every other request.
SWARM_HOOKS_PATCH = "patches/projectairsim-swarm-hooks.patch"
SWARM_HOOKS_HEADER = "ProjectAirSim/Source/ProjectAirSim/Private/Swarm/SwarmCapture.h"


def has_swarm_hooks(plugins_dir: Path) -> bool:
    return (Path(plugins_dir) / SWARM_HOOKS_HEADER).exists()


def swarm_hooks_version(plugins_dir: Path) -> int:
    """0 without the swarm hooks; 1 with photo batches only; 2 with the render split services too; 3
    with compressed photos and pose times (real-time render split); 4 with swarm flight (SwarmFly)."""
    header = Path(plugins_dir) / SWARM_HOOKS_HEADER
    if not header.exists():
        return 0
    text = header.read_text(encoding="utf-8", errors="ignore")
    if "SwarmFly" in text:
        return 4
    if "pose_time_ns" in text:
        return 3
    return 2 if "SwarmSetPoses" in text else 1


# The pilot plugin (manual flight with a radio or gamepad); not part of VIVID 2.
PILOT_PLUGIN = "FpvPilot"


def check_pilot_plugin(path: Path) -> Path:
    path = Path(path).resolve()
    if not (path / f"{PILOT_PLUGIN}.uplugin").exists():
        raise SetupError(f"{path} is not the pilot plugin (no {PILOT_PLUGIN}.uplugin)")
    return path


def copy_simlibs(src: Path, plugins_dir: Path, log: Callable[[str], None] = print) -> Path:
    """Copy a prebuilt SimLibs folder (untracked in git) into a checkout's plugin, if it has none."""
    dest = Path(plugins_dir) / "ProjectAirSim" / "SimLibs"
    if dest.exists():
        log(f"SimLibs already present in {dest}; not copying")
        return dest
    src = Path(src)
    if not (src / "commit_hash.txt").exists():
        raise SetupError(f"{src} does not look like a SimLibs folder (no commit_hash.txt)")
    shutil.copytree(src, dest)
    log(f"copied SimLibs ({simlibs_commit(Path(plugins_dir))}) from {src}")
    return dest


# -- linking -------------------------------------------------------------------

def _is_link(p: Path) -> bool:
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    return os.path.islink(p) or bool(getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT)


def link_dir(target: Path, link: Path, force: bool = False) -> None:
    """Point ``link`` at ``target``: a junction on Windows, a symlink elsewhere."""
    if _is_link(link):
        os.rmdir(link) if sys.platform == "win32" else link.unlink()
    elif link.exists():
        if not force:
            raise SetupError(f"{link} is a real directory; move it away or pass --force")
        shutil.rmtree(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def link_plugins(plugins_dir: Path, env_dir: Path = ENV_DIR, force: bool = False) -> None:
    for name in PLUGIN_NAMES:
        src = plugins_dir / name
        if not src.is_dir():
            raise SetupError(f"missing plugin folder {src}")
        link_dir(src.resolve(), env_dir / "Plugins" / name, force)


# -- zip packaging / download --------------------------------------------------

def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def iter_plugin_files(plugins_dir: Path, strip_pdb: bool = False) -> Iterator[Tuple[Path, str]]:
    for name in PLUGIN_NAMES:
        root = plugins_dir / name
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIRS]
            for fn in filenames:
                if strip_pdb and fn.lower().endswith(".pdb"):
                    continue
                p = Path(dirpath) / fn
                yield p, p.relative_to(plugins_dir).as_posix()


def pack_plugin(plugins_dir: Path, engine: str, out_dir: Path, strip_pdb: bool = False,
                progress: Callable[[str], None] = lambda s: None) -> Dict[str, Any]:
    plugins_dir, out_dir = Path(plugins_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"ProjectAirSim-Plugins-UE{engine}-Win64.zip"
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=6) as zf:
        for path, arc in iter_plugin_files(plugins_dir, strip_pdb):
            zf.write(path, arc)
            n += 1
            if n % 500 == 0:
                progress(f"{n} files...")
        zf.writestr("VIVID2_PLUGIN.json", json.dumps({
            "engine": engine, "build_id": plugin_build_id(plugins_dir), "simlibs_commit": simlibs_commit(plugins_dir),
            "created": datetime.now().isoformat(timespec="seconds"),
        }, indent=2))
    sha = sha256_file(zip_path)
    (out_dir / (zip_path.name + ".sha256")).write_text(f"{sha}  {zip_path.name}\n", encoding="utf-8")
    return {"zip": str(zip_path), "files": n, "sha256": sha, "size": zip_path.stat().st_size, "file_name": zip_path.name}


def cache_root() -> Path:
    base = os.environ.get("VIVID2_CACHE") or os.path.join(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"), "VIVID2")
    return Path(base) / "plugins"


def extract_plugin_zip(zip_path: Path, engine: str, expected_sha256: Optional[str] = None,
                       cache: Optional[Path] = None) -> Path:
    """Verify and extract a plugin zip into the cache; returns the Plugins dir."""
    sha = sha256_file(zip_path)
    if expected_sha256 and sha.lower() != expected_sha256.lower():
        raise SetupError(f"SHA-256 mismatch for {zip_path}: got {sha}, expected {expected_sha256}")
    dest = (cache or cache_root()) / f"ue{engine}" / sha[:8] / "Plugins"
    if (dest / "ProjectAirSim" / "ProjectAirSim.uplugin").exists():
        return dest
    tmp = dest.with_name("Plugins.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():  # refuse path traversal
            if member.startswith(("/", "\\")) or ".." in Path(member).parts:
                raise SetupError(f"unsafe path in zip: {member}")
        zf.extractall(tmp)
    if not (tmp / "ProjectAirSim" / "ProjectAirSim.uplugin").exists():
        raise SetupError("zip does not contain ProjectAirSim/ProjectAirSim.uplugin at its root")
    tmp.rename(dest)
    return dest


def onedrive_direct(url: str) -> str:
    return url if "download=1" in url else url + ("&" if "?" in url else "?") + "download=1"


def download(url: str, provider: str, dest: Path, progress: Callable[[str], None] = print) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if provider == "gdrive":
        try:
            import gdown
        except ImportError:
            raise SetupError("Google Drive downloads need gdown: pip install \"vivid2[setup]\" "
                             "(or download in a browser and use --plugin-zip)") from None
        out = gdown.download(url, str(dest), quiet=False, fuzzy=True, resume=True)
        if not out:
            raise SetupError("gdown could not download the file (quota or permissions?); use --plugin-zip instead")
        return dest
    if provider == "onedrive":
        url = onedrive_direct(url)
    have = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as resp, open(dest, "ab" if have and resp.status == 206 else "wb") as f:
        total = int(resp.headers.get("Content-Length", 0)) + (have if resp.status == 206 else 0)
        done = have if resp.status == 206 else 0
        last = -1
        while True:
            block = resp.read(8 << 20)
            if not block:
                break
            f.write(block)
            done += len(block)
            pct = int(100 * done / total) if total else -1
            if pct != last and pct % 5 == 0:
                progress(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB ({pct}%)")
                last = pct
    return dest


# -- orchestration ---------------------------------------------------------------

def setup(
    engine: str,
    plugin_dir: Optional[Path] = None,
    airsim_root: Optional[Path] = None,
    plugin_zip: Optional[Path] = None,
    do_download: bool = False,
    apply_patch: bool = False,
    force: bool = False,
    env_dir: Path = ENV_DIR,
    log: Callable[[str], None] = print,
    copy_simlibs_from: Optional[Path] = None,
    pilot_plugin: Optional[Path] = None,
    no_pilot_plugin: bool = False,
) -> Dict[str, Any]:
    engines = load_engines()
    profile = engine_profile(engine, engines)
    chosen = [x for x in (plugin_dir, airsim_root, plugin_zip, do_download or None) if x]
    if len(chosen) != 1:
        raise SetupError("choose exactly one of --plugin-dir, --airsim-root, --plugin-zip, --download")
    if copy_simlibs_from and not airsim_root:
        raise SetupError("--copy-simlibs-from only applies with --airsim-root")
    if pilot_plugin and no_pilot_plugin:
        raise SetupError("choose one of --pilot-plugin and --no-pilot-plugin")
    # The pilot plugin stays linked across setups unless --no-pilot-plugin removes it.
    pilot_link = env_dir / "Plugins" / PILOT_PLUGIN
    previous = status(env_dir) or {}
    pilot: Optional[Path] = None
    if pilot_plugin:
        pilot = check_pilot_plugin(pilot_plugin)
    elif not no_pilot_plugin and previous.get("pilot_plugin") and _is_link(pilot_link):
        pilot = check_pilot_plugin(Path(previous["pilot_plugin"]))

    source: Dict[str, Any]
    if plugin_dir:
        plugins = Path(plugin_dir).resolve()
        source = {"kind": "plugin-dir", "path": str(plugins)}
    elif airsim_root:
        root = Path(airsim_root).resolve()
        plugins = root / "unreal/Blocks/Plugins"
        if engine != "5.7" and not supports_ue58(root):
            patch = REPO / profile["patch"]
            if not apply_patch:
                raise SetupError(f"{root} does not support UE {engine} yet. Apply the patch:\n"
                                 f"  git -C \"{root}\" apply \"{patch}\"\nor rerun with --apply-patch")
            subprocess.run(["git", "-C", str(root), "apply", str(patch)], check=True)
            log(f"applied {patch.name} to {root}")
        if not has_team_weather_fix(root):
            patch = REPO / TEAM_WEATHER_PATCH
            if apply_patch:
                subprocess.run(["git", "-C", str(root), "apply", str(patch)], check=True)
                log(f"applied {patch.name} to {root}")
            else:  # single-drone runs don't need it
                log(f"warning: {root} lacks the team weather fix; team runs (fleet.size > 1) would see every "
                    f"drone's fog. Apply it: git -C \"{root}\" apply \"{patch}\" (or rerun with --apply-patch)")
        hooks = pilot_hooks_version(plugins)
        if not hooks:
            patch = REPO / PILOT_HOOKS_PATCH
            if apply_patch:
                subprocess.run(["git", "-C", str(root), "apply", str(patch)], check=True)
                log(f"applied {patch.name} to {root}")
            elif pilot:
                raise SetupError(f"{root} lacks the pilot hooks the pilot plugin needs. Apply them:\n"
                                 f"  git -C \"{root}\" apply \"{patch}\"\nor rerun with --apply-patch")
        elif hooks < PILOT_HOOKS_VERSION:
            if pilot:
                raise SetupError(stale_hooks_message(root, hooks))
            log("warning: " + stale_hooks_message(root, hooks))
        if has_pilot_hooks(plugins) and not has_swarm_hooks(plugins):
            patch = REPO / SWARM_HOOKS_PATCH
            if apply_patch:
                subprocess.run(["git", "-C", str(root), "apply", str(patch)], check=True)
                log(f"applied {patch.name} to {root}")
            else:  # teams of up to four don't need it
                log(f"note: {root} lacks the swarm hooks; photo batches of 8 or more cameras stall without "
                    f"them. Apply them: git -C \"{root}\" apply \"{patch}\" (or rerun with --apply-patch)")
        elif swarm_hooks_version(plugins) < 4:
            log(f"note: {root} has an older version of the swarm hooks (version {swarm_hooks_version(plugins)}): "
                f"fleets of more than four drones need swarm flight (version 4), and the render split's real-time "
                f"timing and compressed photos need version 3. Restore the plugin's files ({SWARM_HOOKS_PATCH} "
                f"lists them) and apply the current patch.")
        if copy_simlibs_from:
            copy_simlibs(Path(copy_simlibs_from), plugins, log)
        if not (plugins / "ProjectAirSim/SimLibs").exists():
            log(f"warning: no SimLibs in {plugins}/ProjectAirSim; copy a prebuilt one with --copy-simlibs-from "
                f"or run build.cmd simlibs_release in {root}")
        source = {"kind": "airsim-root", "path": str(root)}
    else:
        z = profile.get("plugin_zip")
        if plugin_zip:
            zpath = Path(plugin_zip).resolve()
        else:
            if not z or not z.get("url"):
                raise SetupError(f"no download URL for UE {engine} in unreal/engines.json; use --plugin-zip")
            zpath = cache_root() / "downloads" / z["file_name"]
            log(f"downloading {z['file_name']} ({z.get('size', 0) / 1e9:.1f} GB) ...")
            download(z["url"], z.get("provider", "http"), zpath, log)
        log("verifying and extracting ...")
        # Check against the manifest hash unless the user supplied a differently named (own) zip.
        expected = (z or {}).get("sha256") or None
        if plugin_zip and z and zpath.name != z.get("file_name"):
            expected = None
        plugins = extract_plugin_zip(zpath, engine, expected)
        source = {"kind": "plugin-zip" if plugin_zip else "download", "path": str(zpath), "extracted": str(plugins)}

    link_plugins(plugins, env_dir, force)
    if pilot:
        hooks = pilot_hooks_version(plugins)
        if not hooks:
            raise SetupError(f"the Project AirSim plugin in {plugins} lacks the pilot hooks "
                             f"({PILOT_HOOKS_PATCH}); use --airsim-root <checkout> --apply-patch")
        if hooks < PILOT_HOOKS_VERSION:
            raise SetupError(f"the Project AirSim plugin in {plugins} has pilot hooks version {hooks}; "
                             f"the pilot needs version {PILOT_HOOKS_VERSION} ({PILOT_HOOKS_PATCH})")
        link_dir(pilot, pilot_link, force)
        log(f"pilot plugin linked: {pilot_link} -> {pilot}")
    elif _is_link(pilot_link):
        os.rmdir(pilot_link) if sys.platform == "win32" else pilot_link.unlink()
        log(f"pilot plugin unlinked: {pilot_link}")
    uproject = write_uproject(engine, env_dir, engines, pilot_plugin=pilot is not None)

    eng_dir = find_engine_dir(engine)
    state = {
        "engine": engine,
        "engine_dir": str(eng_dir) if eng_dir else None,
        "engine_build_id": engine_build_id(eng_dir),
        "plugin_build_id": plugin_build_id(plugins),
        "simlibs_commit": simlibs_commit(plugins),
        "plugins_dir": str(plugins),
        "pilot_hooks": has_pilot_hooks(plugins),
        "pilot_hooks_version": pilot_hooks_version(plugins),
        "swarm_hooks": swarm_hooks_version(plugins),
        "pilot_plugin": str(pilot) if pilot else None,
        "source": source,
        "uproject": str(uproject),
        "updated": datetime.now().isoformat(timespec="seconds"),
    }
    (env_dir / STATE_FILE).write_text(json.dumps(state, indent=2), encoding="utf-8")

    if eng_dir is None:
        log(f"warning: UE {engine} not found (registry or Program Files); install it from the Epic launcher")
    elif state["plugin_build_id"] and state["plugin_build_id"] != state["engine_build_id"]:
        log(f"warning: plugin binaries were built for BuildId {state['plugin_build_id']}, engine is "
            f"{state['engine_build_id']}; UE will offer to rebuild the plugin (needs Visual Studio)")
    elif not state["plugin_build_id"]:
        log("note: plugin has no editor binaries yet; UE will compile it on first open (needs Visual Studio)")
    return state


def status(env_dir: Path = ENV_DIR) -> Optional[Dict[str, Any]]:
    p = env_dir / STATE_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
