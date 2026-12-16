<#
.SYNOPSIS
  Package unreal/VIVID2Env as a standalone Windows build (no Unreal install needed to run it).

.DESCRIPTION
  Without -Group: cooks every map listed in Config/DefaultGame.ini (ForestSAR, ForestSAR_Open,
  ForestSAR_Dense, ForestTaiwan, ForestFire, LandslideBefore, Landslide, TestYard) plus the content spawned at
  runtime (hikers, decoys, fires, drone, weather), and archives the build to build\VIVID2Env-ue<engine>-Win64\Windows.
  With -Zip it also writes dist\VIVID2Env-ue<engine>-Win64-<commit>.zip to copy to other machines.

  With -Group <name>: cooks only that group's maps from unreal\VIVID2Env\package_groups.json (maps
  that share content ship together; every group also gets TestYard), plus the same runtime content,
  to build\VIVID2Env-<group>-ue<engine>-Win64 and dist\VIVID2Env-<group>-ue<engine>-Win64-<commit>.zip.
  Started without a map, any build opens TestYard.

  -NoDebugInfo leaves out the game's debug symbols (VIVID2Env.pdb, about 0.5 GB); crash dumps from
  such a build have no function names.

  The build contains third-party content (Fab packs) in cooked form only: never commit it,
  share it as a binary download.

  The editor may stay open: only the game target is compiled (-nocompileeditor), and the
  cook uses the editor binaries as they are. Close the editor if the cook runs out of memory.

  The pilot plugin for manual flight (vivid2 unreal setup --pilot-plugin) is not part of VIVID 2:
  packaging refuses while it is enabled, unless -AllowPrivatePlugins (a build for your own use).
  Run vivid2 unreal setup ... --no-pilot-plugin to package a build to share.

  -Student packages the student build: double-click, a title screen, fly with the keyboard, no
  Python. It needs the pilot plugin and the pilot hooks version 3, and writes the fly packs
  (vivid2 fly --export-packs) into the build's VIVID2Env\FlyPacks, which turn the title screen on.
  -Python names the Python that runs the export (default: python on PATH).

  -Project packages another checkout's VIVID2Env.uproject (e.g. the main checkout, which has the
  local Fab content) with this checkout's script; the build record names that checkout's commit.

.EXAMPLE
  vivid2 unreal setup --engine 5.8 --download      # once: plugin + VIVID2Env.uproject for that engine
  powershell -ExecutionPolicy Bypass -File tools\package_env.ps1 -Engine 5.8 -Zip
  # then start a map:
  build\VIVID2Env-ue5.8-Win64\Windows\VIVID2Env.exe /Game/VIVID2/Maps/ForestSAR_Open -windowed -ResX=1280 -ResY=720

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools\package_env.ps1 -Group forest -NoDebugInfo -Zip
  # -> build\VIVID2Env-forest-ue5.8-Win64, dist\VIVID2Env-forest-ue5.8-Win64-<commit>.zip

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools\package_env.ps1 -Student -Group forest
  # -> build\VIVID2Env-student-forest-ue5.8-Win64: double-click Windows\VIVID2Env.exe
#>
param(
    [ValidateSet("5.7", "5.8")]
    [string]$Engine = "5.8",
    [string]$UERoot = "",
    [ValidateSet("Development", "Shipping", "DebugGame")]
    [string]$Config = "Development",
    [string]$OutDir = "",
    [string]$Group = "",
    [switch]$NoDebugInfo,
    [switch]$Zip,
    [switch]$AllowPrivatePlugins,
    [switch]$Student,
    [string]$Python = "python",
    [string]$Project = ""
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $UERoot) { $UERoot = "C:\Program Files\Epic Games\UE_$Engine" }

# The maps to cook: a group's (package_groups.json), or MapsToCook from DefaultGame.ini (no -Group).
$mapRoot = "/Game/VIVID2/Maps/"
if ($Group) {
    $groups = Get-Content (Join-Path $repo "unreal\VIVID2Env\package_groups.json") -Raw | ConvertFrom-Json
    $names = @($groups.groups.PSObject.Properties.Name)
    if ($names -notcontains $Group) { throw "unknown group '$Group'; package_groups.json has: $($names -join ', ')" }
    $maps = @($groups.groups.$Group) + @($groups.every_build | Where-Object { @($groups.groups.$Group) -notcontains $_ })
    $buildName = "VIVID2Env-$(if ($Student) { 'student-' })$Group-ue$Engine-Win64"
} else {
    $ini = Get-Content (Join-Path $repo "unreal\VIVID2Env\Config\DefaultGame.ini")
    $maps = @($ini | Select-String '^\+MapsToCook=\(FilePath="([^"]+)"\)' | ForEach-Object { $_.Matches[0].Groups[1].Value.Replace($mapRoot, "") })
    $buildName = "VIVID2Env-$(if ($Student) { 'student-' })ue$Engine-Win64"
}
if (-not $OutDir) { $OutDir = Join-Path $repo "build\$buildName" }
$uproject = if ($Project) { $Project } else { Join-Path $repo "unreal\VIVID2Env\VIVID2Env.uproject" }
if (-not (Test-Path $uproject)) { throw "VIVID2Env.uproject not found; run: vivid2 unreal setup --engine $Engine ..." }
$assoc = (Get-Content $uproject -Raw | ConvertFrom-Json).EngineAssociation
if ($assoc -ne $Engine) { throw "VIVID2Env.uproject is set up for UE $assoc; rerun: vivid2 unreal setup --engine $Engine ..." }
$pilot = (Get-Content $uproject -Raw | ConvertFrom-Json).Plugins | Where-Object { $_.Name -eq "FpvPilot" -and $_.Enabled }
if ($Student) {
    if (-not $pilot) { throw "-Student needs the pilot plugin: vivid2 unreal setup --engine $Engine ... --pilot-plugin <FpvPilot folder>" }
    # The title screen loads fly packs through the pilot hooks version 3 (host scene loads).
    $hooks = Join-Path (Split-Path $uproject) "Plugins\ProjectAirSim\Source\ProjectAirSim\Public\ProjectAirSimExternalController.h"
    $version = if (Test-Path $hooks) { Select-String -Path $hooks -Pattern '#define\s+PROJECTAIRSIM_EXTERNAL_CONTROLLER_HOOKS_VERSION\s+(\d+)' | ForEach-Object { [int]$_.Matches[0].Groups[1].Value } } else { 0 }
    if (-not $version -or $version -lt 3) { throw "-Student needs the pilot hooks version 3 in the Project AirSim plugin (found $(if ($version) { $version } else { 'none' })): apply patches\projectairsim-pilot-hooks.patch" }
    # The exporter of this checkout, even where the Python has another vivid2 installed.
    $env:PYTHONPATH = (Join-Path $repo "src") + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" } else { "" })
    & $Python -c "import vivid2.flypacks"
    if ($LASTEXITCODE -ne 0) { throw "-Student exports fly packs with Python: pass -Python <python.exe> of the vivid2 environment" }
    $AllowPrivatePlugins = $true
}
if ($pilot -and -not $AllowPrivatePlugins) {
    throw "The pilot plugin (FpvPilot) is enabled; it is not part of VIVID 2. Unlink it first (vivid2 unreal setup --engine $Engine ... --no-pilot-plugin) or pass -AllowPrivatePlugins for a build you keep."
}

$uat = Join-Path $UERoot "Engine\Build\BatchFiles\RunUAT.bat"
if (-not (Test-Path $uat)) { throw "RunUAT not found at $uat (set -UERoot)" }
$project = (Resolve-Path $uproject).Path

# Quote "-name=$value" arguments: PowerShell passes an unquoted -clientconfig=$Config literally.
$extra = @()
# -MapsToCook overrides the ini's MapsToCook; DirectoriesToAlwaysCook and the default map
# (TestYard, in every group) are still cooked.
if ($Group) { $extra += "-MapsToCook=" + (($maps | ForEach-Object { "$mapRoot$_" }) -join "+") }
if ($NoDebugInfo) { $extra += "-nodebuginfo" }
& $uat BuildCookRun "-project=$project" -platform=Win64 "-clientconfig=$Config" `
    -build -nocompileeditor -cook -stage -pak -prereqs -archive "-archivedirectory=$OutDir" `
    -unattended -noP4 -utf8output @extra
if ($LASTEXITCODE -ne 0) { throw "BuildCookRun failed ($LASTEXITCODE)" }

# Record what was packaged, next to the exe: VIVID 2 commit, engine, config, maps, date.
$build = Join-Path $OutDir "Windows"
$projectRepo = (git -C (Split-Path $uproject) rev-parse --show-toplevel).Trim()
$commit = (git -C $projectRepo rev-parse --short HEAD).Trim()
$modified = @(git -C $projectRepo status --porcelain -- unreal/VIVID2Env/Content/VIVID2 unreal/VIVID2Env/Config unreal/VIVID2Env/Source unreal/VIVID2Env/package_groups.json)
$record = [ordered]@{ vivid2_commit = $commit; uncommitted_changes = $modified; engine = $Engine; config = $Config
   group = $(if ($Group) { $Group } else { "all" }); maps = $maps; debug_info = -not $NoDebugInfo
   packaged = (Get-Date -Format "s") }

if ($Student) {
    # The fly packs: every map's free flight and every pilotable scenario (all maps: the title
    # screen marks the maps this build lacks). Written next to the game, read at start.
    $packs = Join-Path $build "VIVID2Env\FlyPacks"
    if (Test-Path $packs) { Remove-Item -Recurse -Force $packs }
    & $Python -m vivid2.cli fly --export-packs $packs
    if ($LASTEXITCODE -ne 0) { throw "fly pack export failed ($LASTEXITCODE)" }
    $record.student = $true
    $record.script_commit = (git -C $repo rev-parse --short HEAD).Trim()
    $record.fly_packs = @(Get-ChildItem $packs -Recurse -Filter *.json).Count - 1
}
$record | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $build "vivid2_build.json")
Write-Host "Packaged UE $Engine build ($($maps -join ', ')) to $build"

if ($Zip) {
    $dist = Join-Path $repo "dist"
    New-Item -ItemType Directory -Force $dist | Out-Null
    $zipPath = Join-Path $dist "$buildName-$commit.zip"
    if (Test-Path $zipPath) { Remove-Item $zipPath }
    # tar.exe (bsdtar, in Windows 10+) because Compress-Archive fails on files over 2 GB (the .pak/.ucas)
    tar.exe -a -c -f $zipPath -C $build .
    if ($LASTEXITCODE -ne 0) { throw "zip failed ($LASTEXITCODE)" }
    $hash = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLower()
    Set-Content -Encoding ascii "$zipPath.sha256" "$hash  $(Split-Path $zipPath -Leaf)"
    Write-Host "Zipped to $zipPath ($([math]::Round((Get-Item $zipPath).Length / 1GB, 2)) GB, sha256 $hash)"
}
