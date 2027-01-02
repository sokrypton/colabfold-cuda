#!/usr/bin/env bash
# Build WARP's pinned ESMFold2 (cf-ef2) checkpoint in an isolated detached worktree
# without disturbing warp-hopper's OpenBind-0 (cf-af3) working tree or cpp submodule.
#
# Usage:
#   bash scripts/build-ef2-warp.sh [BUILD_DIR] [JOBS]
# Example:
#   bash scripts/build-ef2-warp.sh /tmp/warp-ef2-build 16
set -euo pipefail

EF2_BRANCH="warp-hopper-ef2"
EF2_SHA="e311fafd6a5179a728bf9b072f73a4905b57c442"
EF2_BASE_SHA="ca4879a2e" # origin/faster Batch 87
EF2_CPP_SHA="074f4c810c4958f233a346f86eabb1c9a6900b47"
EF2_UPSTREAM_URL="https://github.com/sokrypton/colabfold-cuda.git"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_COMMON="$(git -C "${REPO_ROOT}" rev-parse --path-format=absolute --git-common-dir)"
BUILD_DIR="${1:-/tmp/warp-ef2-build}"
# git -C changes the base for worktree add. Keep all paths relative to the caller.
if [[ "${BUILD_DIR}" != /* ]]; then BUILD_DIR="${PWD}/${BUILD_DIR}"; fi
JOBS="${2:-16}"

echo "[build-ef2-warp] repo=${REPO_ROOT}"
echo "[build-ef2-warp] ef2=${EF2_SHA} (branch ${EF2_BRANCH}, base B87 ${EF2_BASE_SHA})"
echo "[build-ef2-warp] cpp=${EF2_CPP_SHA}"
echo "[build-ef2-warp] dir=${BUILD_DIR} jobs=${JOBS}"

has_ef2_pin() {
  git -C "${REPO_ROOT}" cat-file -e "${EF2_SHA}^{commit}" 2>/dev/null
}

if ! has_ef2_pin; then
  # A fork can fetch successfully but still be behind the pinned commit.
  if ! git -C "${REPO_ROOT}" fetch origin "${EF2_BRANCH}" 2>/dev/null || ! has_ef2_pin; then
    git -C "${REPO_ROOT}" fetch "${EF2_UPSTREAM_URL}" "${EF2_BRANCH}"
    git -C "${REPO_ROOT}" cat-file -e "${EF2_SHA}^{commit}"
  fi
fi

if [ -e "${BUILD_DIR}" ]; then
  BUILD_REAL="$(cd "${BUILD_DIR}" && pwd)"
  if [ "${BUILD_REAL}" = "${REPO_ROOT}" ]; then
    echo "[build-ef2-warp] ERROR: BUILD_DIR cannot be the main repo (${REPO_ROOT})" >&2
    exit 1
  fi
  if [ ! -f "${BUILD_DIR}/.git" ]; then
    echo "[build-ef2-warp] ERROR: ${BUILD_DIR} exists and is not a linked git worktree" >&2
    exit 1
  fi
  BUILD_COMMON="$(git -C "${BUILD_DIR}" rev-parse --path-format=absolute --git-common-dir)"
  if [ "${BUILD_COMMON}" != "${REPO_COMMON}" ]; then
    echo "[build-ef2-warp] ERROR: ${BUILD_DIR} belongs to a different repo (${BUILD_COMMON})" >&2
    exit 1
  fi
  if git -C "${BUILD_DIR}" symbolic-ref -q HEAD >/dev/null 2>&1; then
    echo "[build-ef2-warp] ERROR: ${BUILD_DIR} is on a checked-out branch, not a detached worktree" >&2
    exit 1
  fi
  if [ -n "$(git -C "${BUILD_DIR}" status --porcelain --ignore-submodules=untracked)" ]; then
    echo "[build-ef2-warp] ERROR: ${BUILD_DIR} has local modifications; refuse to overwrite" >&2
    exit 1
  fi
  if [ -e "${BUILD_DIR}/cpp/.git" ] && [ -n "$(git -C "${BUILD_DIR}/cpp" status --porcelain)" ]; then
    echo "[build-ef2-warp] ERROR: ${BUILD_DIR}/cpp has local modifications; refuse to overwrite" >&2
    exit 1
  fi
  if [ "$(git -C "${BUILD_DIR}" rev-parse HEAD)" != "${EF2_SHA}" ]; then
    git -C "${BUILD_DIR}" checkout --detach "${EF2_SHA}"
  fi
else
  mkdir -p "$(dirname "${BUILD_DIR}")"
  git -C "${REPO_ROOT}" worktree add --detach "${BUILD_DIR}" "${EF2_SHA}"
fi

git -C "${BUILD_DIR}" submodule update --init cpp
ACTUAL_CPP="$(git -C "${BUILD_DIR}/cpp" rev-parse HEAD)"
if [ "${ACTUAL_CPP}" != "${EF2_CPP_SHA}" ]; then
  echo "[build-ef2-warp] ERROR: cpp at ${ACTUAL_CPP}, expected ${EF2_CPP_SHA}" >&2
  exit 1
fi
if [ -n "$(git -C "${BUILD_DIR}/cpp" status --porcelain)" ]; then
  echo "[build-ef2-warp] ERROR: ${BUILD_DIR}/cpp is dirty" >&2
  exit 1
fi

cd "${BUILD_DIR}"
bash build.sh ef2 --incremental --jobs="${JOBS}"
echo "[build-ef2-warp] ready: ${BUILD_DIR}/cf-ef2"
