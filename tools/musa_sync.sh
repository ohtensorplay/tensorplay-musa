#!/usr/bin/env bash
# Sub-second mtime-preserving rsync of tensorplay-musa (and optionally
# tensorplay-main) to a remote MTT S4000/S5000 host over a persistent SSH
# ControlMaster socket (preserves mtimes so Ninja + ccache incremental builds
# NEVER invalidate untouched headers or objects!).
#
# Usage:
#   MUSA_HOST=user@host MUSA_SSH_PORT=30000 ./tools/musa_sync.sh [musa|main|all]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${REPO_DIR}/.." && pwd)"
MAIN_DIR="${TP_MAIN_DIR:-${ROOT_DIR}/tensorplay-main}"

MUSA_HOST="${MUSA_HOST:?set MUSA_HOST to your remote MTT S4000/S5000 SSH host}"
MUSA_SSH_PORT="${MUSA_SSH_PORT:-}"
REMOTE_ROOT="${MUSA_REMOTE_ROOT:-/workspace/tensorplay-musa-src}"
REMOTE_MAIN="${MUSA_REMOTE_MAIN:-/workspace/tensorplay-src}"
CONTROL_PATH="${MUSA_SSH_CONTROL_PATH:-/tmp/tp-musa-ctrl}"

PORT_ARG=""
if [ -n "$MUSA_SSH_PORT" ]; then
    PORT_ARG="-p ${MUSA_SSH_PORT}"
fi

SSH_CMD="ssh ${PORT_ARG} -o ControlMaster=auto -o ControlPersist=2h -o ControlPath=${CONTROL_PATH} -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o LogLevel=ERROR"
TARGET="${1:-musa}"

sync_musa() {
    rsync -az --delete \
        --rsync-path="mkdir -p '${REMOTE_ROOT}' && rsync" \
        -e "$SSH_CMD" \
        --exclude='.git/' \
        --exclude='build/' \
        --exclude='dist/' \
        --exclude='runs/' \
        --exclude='devdoc/' \
        --exclude='AGENTS.md' \
        --exclude='*.egg-info/' \
        --exclude='__pycache__/' \
        --exclude='*.pyc' \
        --exclude='.pytest_cache/' \
        --exclude='.ruff_cache/' \
        --exclude='musified/' \
        "${REPO_DIR}/" \
        "${MUSA_HOST}:${REMOTE_ROOT}/"
}

sync_main() {
    if [ ! -d "$MAIN_DIR" ]; then
        echo "ERROR: tensorplay-main not found at $MAIN_DIR" >&2
        exit 1
    fi
    rsync -az --delete \
        --rsync-path="mkdir -p '${REMOTE_MAIN}' && rsync" \
        -e "$SSH_CMD" \
        --exclude='.git/' \
        --exclude='build/' \
        --exclude='dist/' \
        --exclude='runs/' \
        --exclude='devdoc/' \
        --exclude='AGENTS.md' \
        --exclude='*.egg-info/' \
        --exclude='__pycache__/' \
        --exclude='*.pyc' \
        --exclude='.pytest_cache/' \
        --exclude='.ruff_cache/' \
        --exclude='.tp_cache/' \
        --exclude='docs/' \
        --exclude='refs/' \
        --exclude='test/' \
        --exclude='benchmark/' \
        --exclude='third_party/' \
        --exclude='tensorplay/lib/' \
        --exclude='tensorplay/_C/*.so*' \
        --exclude='*.so' \
        --exclude='*.so.*' \
        "${MAIN_DIR}/" \
        "${MUSA_HOST}:${REMOTE_MAIN}/"
}

case "$TARGET" in
    musa) sync_musa ;;
    main) sync_main ;;
    all) sync_main; sync_musa ;;
    *) echo "Usage: $0 [musa|main|all]" >&2; exit 2 ;;
esac
