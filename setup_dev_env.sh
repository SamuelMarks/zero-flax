#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

_find_uv() {
  if [ -x "$HOME/.local/bin/uv" ]; then
    printf '%s\n' "$HOME/.local/bin/uv"
  elif command -v uv >/dev/null 2>&1; then
    command -v uv
  fi
  return 0
}

_is_ready_venv() {
  local venv_dir="$1"
  [ -x "$venv_dir/bin/python3" ] || return 1
  if [ -f "$venv_dir/.ready_v01212" ]; then
    [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
    return 0
  fi
  "$venv_dir/bin/python3" -c '
import sys
if sys.version_info < (3, 10):
    raise SystemExit(1)
import interrogate, ml_ecosystem_snapshots, ml_switcheroo_compiler, ml_switcheroo_ir, ml_switcheroo_types, mypy, pydantic, pytest
import zero_chex, zero_jax, zero_optax, zero_orbax
' >/dev/null 2>&1 || return 1
  [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
  touch "$venv_dir/.ready_v01212" 2>/dev/null || true
  return 0
}

_install_dev_requirements() {
  local target_python="$1"
  local quiet_flag="${2:-}"
  local uv_bin
  uv_bin="$(_find_uv)"

  if [ -n "$uv_bin" ]; then
    local override_file
    override_file="$(mktemp)"
    local rc=0
    printf "griffe ; python_version < '0'\n" >"$override_file"
    "$uv_bin" pip install --python "$target_python" ${quiet_flag:+"$quiet_flag"} \
      --overrides "$override_file" \
      -r "$REPO_ROOT/requirements-dev.txt" || rc=$?
    rm -f "$override_file"
    return "$rc"
  else
    "$target_python" -m pip install ${quiet_flag:+"$quiet_flag"} --upgrade pip
    UV_DYNAMIC_VERSIONING_BYPASS="${UV_DYNAMIC_VERSIONING_BYPASS:-2.2.0}" \
      PDM_BUILD_SCM_VERSION="${PDM_BUILD_SCM_VERSION:-2.2.0}" \
      "$target_python" -m pip install ${quiet_flag:+"$quiet_flag"} --ignore-requires-python --no-deps \
      "griffelib @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffelib" \
      "griffecli @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffecli" \
      "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest" || true
    UV_DYNAMIC_VERSIONING_BYPASS="${UV_DYNAMIC_VERSIONING_BYPASS:-2.2.0}" \
      PDM_BUILD_SCM_VERSION="${PDM_BUILD_SCM_VERSION:-2.2.0}" \
      "$target_python" -m pip install ${quiet_flag:+"$quiet_flag"} --ignore-requires-python \
      -r "$REPO_ROOT/requirements-dev.txt"
  fi
}

_bootstrap_cache_venv() {
  local cache_venv="$1"
  local uv_bin
  uv_bin="$(_find_uv)"

  if [ -n "$uv_bin" ]; then
    "$uv_bin" venv --seed --python 3.12 --clear "$cache_venv" >/dev/null
  else
    python3 -m venv "$cache_venv"
  fi
  _install_dev_requirements "$cache_venv/bin/python" --quiet
}

if [ "${1:-}" = "--exec" ]; then
  shift
  ACTIVE_VENV=""
  if _is_ready_venv "$REPO_ROOT/.venv"; then
    ACTIVE_VENV="$REPO_ROOT/.venv"
  else
    CACHE_BASE="${PRE_COMMIT_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/pre-commit}"
    mkdir -p "$CACHE_BASE"
    CACHE_VENV="$CACHE_BASE/zero-flax-py312"
    if ! _is_ready_venv "$CACHE_VENV"; then
      _bootstrap_cache_venv "$CACHE_VENV"
    fi
    ACTIVE_VENV="$CACHE_VENV"
  fi
  export PATH="$ACTIVE_VENV/bin:/opt/homebrew/bin:$HOME/.local/bin:$PATH"
  export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
  exec "$@"
fi

echo "Setting up local editable environment..."
ACTIVE_PYTHON="$(command -v python3 || command -v python)"
UV_BIN="$(_find_uv)"
if [ -n "$UV_BIN" ]; then
  "$UV_BIN" pip uninstall --python "$ACTIVE_PYTHON" zero-grain ml-switcheroo >/dev/null 2>&1 || true
  _install_dev_requirements "$ACTIVE_PYTHON"
  "$UV_BIN" pip install --python "$ACTIVE_PYTHON" --no-build-isolation --no-deps -e "$REPO_ROOT"
else
  "$ACTIVE_PYTHON" -m pip uninstall -y zero-grain ml-switcheroo >/dev/null 2>&1 || true
  _install_dev_requirements "$ACTIVE_PYTHON"
  "$ACTIVE_PYTHON" -m pip install --no-build-isolation --no-deps -e "$REPO_ROOT"
fi
echo "Done!"
