#!/usr/bin/env bash
# Portable Python launcher: activates local .venv and resolves NixOS shared libs if needed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="$(command -v python3)"
fi

_ld_has_lib() {
  local lib="$1"
  local IFS=':'
  local dir
  for dir in ${LD_LIBRARY_PATH:-}; do
    if [[ -n "${dir}" && -e "${dir}/${lib}" ]]; then
      return 0
    fi
  done
  return 1
}

if [[ -d /nix/store ]]; then
  for spec in "libstdc++.so.6:*-gcc-*-lib/lib" "libz.so.1:*-zlib-*/lib"; do
    lib="${spec%%:*}"
    glob="${spec#*:}"
    if _ld_has_lib "${lib}"; then
      continue
    fi
    LIB_PATH=""
    # Search canonical NixOS gcc/zlib store outputs deterministically; never fall back to '.'
    for candidate in /nix/store/${glob}/${lib}; do
      if [[ -e "${candidate}" ]]; then
        LIB_PATH="${candidate}"
        break
      fi
    done
    if [[ -n "${LIB_PATH}" ]]; then
      LIB_DIR="$(dirname "${LIB_PATH}")"
      if [[ -n "${LIB_DIR}" && "${LIB_DIR}" != "." && -d "${LIB_DIR}" && ":${LD_LIBRARY_PATH:-}:" != *":${LIB_DIR}:"* ]]; then
        export LD_LIBRARY_PATH="${LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      fi
    fi
  done
fi

exec "${PY}" "$@"
