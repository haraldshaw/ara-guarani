#!/usr/bin/env bash
# Portable Python launcher: activates local .venv and resolves NixOS shared libs safely.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="$(command -v python3)"
fi

_ld_has_lib() {
  local lib="$1"
  local -a dirs=()
  local dir
  IFS=':' read -ra dirs <<< "${LD_LIBRARY_PATH:-}"
  for dir in "${dirs[@]+"${dirs[@]}"}"; do
    if [[ -n "${dir}" && -e "${dir}/${lib}" ]]; then
      return 0
    fi
  done
  return 1
}

_resolve_nix_lib_dir() {
  local lib="$1"
  local pattern="$2"
  local -a matches=()
  local candidate base ver best_dir=""
  # Use nullglob locally; filter out cross-compiled/non-host store outputs and pick highest version
  shopt -s nullglob
  for candidate in /nix/store/${pattern}/${lib}; do
    base="$(basename "$(dirname "$(dirname "${candidate}")")")"
    case "${base}" in
      *aarch64*|*armv*|*i686*|*mingw*|*riscv*|*mips*|*powerpc*|*musl*|*static*)
        continue
        ;;
    esac
    # Extract version token after package name (e.g., gcc-14.4.0-lib -> 14.4.0, zlib-1.3.2 -> 1.3.2)
    ver="$(printf '%s\n' "${base}" | sed -nE 's/^[^-]+-[a-zA-Z0-9_]+-([0-9]+(\.[0-9]+)*).*/\1/p')"
    matches+=("${ver:-0.0.0}	$(dirname "${candidate}")")
  done
  shopt -u nullglob
  if [[ ${#matches[@]} -eq 0 ]]; then
    return 1
  fi
  best_dir="$(printf '%s\n' "${matches[@]}" | sort -t $'\t' -k1,1V -k2,2 | tail -n 1 | cut -f2)"
  if [[ -n "${best_dir}" && "${best_dir}" != "." && -d "${best_dir}" ]]; then
    printf '%s\n' "${best_dir}"
    return 0
  fi
  return 1
}

if [[ -d /nix/store ]]; then
  for spec in "libstdc++.so.6:*-gcc-*-lib/lib" "libz.so.1:*-zlib-*/lib"; do
    lib="${spec%%:*}"
    glob="${spec#*:}"
    if _ld_has_lib "${lib}"; then
      continue
    fi
    LIB_DIR="$(_resolve_nix_lib_dir "${lib}" "${glob}" || true)"
    if [[ -n "${LIB_DIR}" && "${LIB_DIR}" != "." && -d "${LIB_DIR}" && ":${LD_LIBRARY_PATH:-}:" != *":${LIB_DIR}:"* ]]; then
      export LD_LIBRARY_PATH="${LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
  done
fi

exec "${PY}" "$@"
