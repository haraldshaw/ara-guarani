#!/usr/bin/env bash
# Portable Python launcher: activates local .venv and resolves NixOS shared libs if needed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="$(command -v python3)"
fi
if [[ -d /nix/store ]]; then
  for lib in libstdc++.so.6 libz.so.1; do
    if [[ "${LD_LIBRARY_PATH:-}" != *"${lib%%.*}"* ]]; then
      LIB_DIR="$(dirname "$(find /nix/store -maxdepth 3 -name "${lib}" 2>/dev/null | head -n 1)" 2>/dev/null || true)"
      if [[ -n "${LIB_DIR}" && -d "${LIB_DIR}" && ":${LD_LIBRARY_PATH:-}:" != *":${LIB_DIR}:"* ]]; then
        export LD_LIBRARY_PATH="${LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      fi
    fi
  done
fi
exec "${PY}" "$@"
