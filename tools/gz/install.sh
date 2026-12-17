#!/usr/bin/env bash
# VIVID 2 Gz: Gazebo Harmonic, its Python bindings and vivid2, in their own environment. No root needed.
#
#   bash install.sh                 # Ubuntu 22.04 / 24.04 (also in WSL2 on Windows 11), macOS (experimental)
#   VIVID2_SRC=. bash install.sh    # vivid2 from this checkout (pip install -e) instead of GitHub
#
# Then:  ~/.local/bin/micromamba run -n vivid2gz vivid2 gz check
# Gazebo comes from conda-forge (the same packages on every Linux and macOS), installed with micromamba, a single
# file that needs nothing else. Size: about 3 GB. See docs/course/gazebo.md.
set -euo pipefail

ENV_NAME=${VIVID2_GZ_ENV:-vivid2gz}
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/micromamba}
VIVID2_SRC=${VIVID2_SRC:-"git+https://github.com/kuanting/vivid2@course-lite"}
BIN=$HOME/.local/bin

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) PLATFORM=linux-64 ;;
  Linux-aarch64) PLATFORM=linux-aarch64 ;;
  Darwin-arm64) PLATFORM=osx-arm64 ;;
  Darwin-x86_64) PLATFORM=osx-64 ;;
  *) echo "unsupported system: $(uname -s) $(uname -m)"; exit 1 ;;
esac

# 1. micromamba (one binary, in ~/.local/bin)
MM=$(command -v micromamba || true)
if [ -z "$MM" ]; then
  MM=$BIN/micromamba
  if [ ! -x "$MM" ]; then
    echo "== micromamba ($PLATFORM)"
    mkdir -p "$BIN"
    tmp=$(mktemp -d)
    curl -fsSL "https://micro.mamba.pm/api/micromamba/$PLATFORM/latest" | tar -xj -C "$tmp" bin/micromamba
    mv "$tmp/bin/micromamba" "$MM"
    rm -rf "$tmp"
  fi
fi

# 2. Gazebo Harmonic and its Python bindings (conda-forge)
echo "== Gazebo Harmonic -> environment '$ENV_NAME' (a few minutes the first time)"
"$MM" create -y -q -n "$ENV_NAME" -c conda-forge python=3.12 pip numpy \
  gz-sim8 gz-sim8-python gz-transport13-python gz-msgs10-python gz-math7-python

# 3. vivid2 (and its pip dependencies)
echo "== vivid2 from $VIVID2_SRC"
if [ "$VIVID2_SRC" = "." ] || [ -d "$VIVID2_SRC" ]; then
  "$MM" run -n "$ENV_NAME" python -m pip install -q -e "$VIVID2_SRC[yolo]"
else
  "$MM" run -n "$ENV_NAME" python -m pip install -q "vivid2[yolo] @ $VIVID2_SRC"
fi

# 4. check: Gazebo renders, and how fast this machine is
echo "== check"
"$MM" run -n "$ENV_NAME" vivid2 gz check --size 960x720
echo
echo "Done. Run things in the environment with:"
echo "  $MM run -n $ENV_NAME vivid2 gz check"
echo "  $MM run -n $ENV_NAME python my_agent.py"
echo "or activate it in your shell:  eval \"\$($MM shell hook -s bash)\" && micromamba activate $ENV_NAME"
