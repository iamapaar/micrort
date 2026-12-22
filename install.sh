#!/usr/bin/env bash
# MicroRT one-line installer:
#   curl -fsSL https://raw.githubusercontent.com/iamapaar/micrort/main/install.sh | bash
# Downloads (or updates) MicroRT into ~/.local/share/micrort/src, then runs `micrort install` (finds ROCm and the GPU,
# downloads llama.cpp, applies MicroRT, builds; ~10 min). Nothing needs sudo. Options are passed on, e.g.:
#   curl -fsSL .../install.sh | bash -s -- --rocm /opt/rocm
set -euo pipefail

MICRORT_REPO=${MICRORT_REPO:-https://github.com/iamapaar/micrort}
MICRORT_REF=${MICRORT_REF:-main}
DEST=${MICRORT_PREFIX:-$HOME/.local/share/micrort}/src

command -v git >/dev/null || { echo "micrort: git is missing. On Ubuntu: sudo apt install git" >&2; exit 1; }

if [ -d "$DEST/.git" ]; then
    echo "micrort: updating MicroRT in $DEST"
    git -C "$DEST" fetch --quiet --depth 1 origin "$MICRORT_REF" && git -C "$DEST" checkout --quiet --force FETCH_HEAD
else
    echo "micrort: downloading MicroRT into $DEST"
    mkdir -p "$(dirname "$DEST")"
    git clone --quiet --depth 1 --branch "$MICRORT_REF" "$MICRORT_REPO" "$DEST"
fi
exec "$DEST/micrort" install "$@"
