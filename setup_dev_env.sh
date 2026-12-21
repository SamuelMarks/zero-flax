#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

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

_bootstrap_cache_venv() {
  local cache_venv="$1"
  local uv_bin=""
  if [ -x "$HOME/.local/bin/uv" ]; then
    uv_bin="$HOME/.local/bin/uv"
  elif command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
  fi

  if [ -n "$uv_bin" ]; then
    "$uv_bin" venv --seed --python 3.12 --clear "$cache_venv" >/dev/null
    "$uv_bin" pip install --python "$cache_venv/bin/python" --quiet \
      pytest pytest-cov mypy ruff interrogate pydantic numpy \
      build hatchling hatch-requirements-txt editables \
      "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl" \
      "ml-switcheroo-types @ https://github.com/SamuelMarks/ml-switcheroo-types/releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl" \
      "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl" \
      "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl"
    "$uv_bin" pip install --python "$cache_venv/bin/python" --quiet --no-deps \
      "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/ml_ecosystem_snapshots-0.0.11-py3-none-any.whl"
    "$uv_bin" pip install --python "$cache_venv/bin/python" --quiet --no-deps \
      -r "$REPO_ROOT/requirements.txt"
  else
    python3 -m venv "$cache_venv"
    "$cache_venv/bin/pip" install --quiet --upgrade pip
    grep -v '^ml-ecosystem-snapshots' "$REPO_ROOT/requirements-dev.txt" | "$cache_venv/bin/pip" install --quiet -r /dev/stdin
    grep '^ml-ecosystem-snapshots' "$REPO_ROOT/requirements-dev.txt" | "$cache_venv/bin/pip" install --quiet --no-deps -r /dev/stdin
    "$cache_venv/bin/pip" install --quiet --no-deps -r "$REPO_ROOT/requirements.txt"
  fi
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
pip uninstall -y zero-grain ml-switcheroo >/dev/null 2>&1 || true
grep -v '^ml-ecosystem-snapshots' "$REPO_ROOT/requirements-dev.txt" | pip install -r /dev/stdin
pip install --ignore-requires-python --no-deps \
  "griffelib @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffelib" \
  "griffecli @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffecli" \
  "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest" || true
grep '^ml-ecosystem-snapshots' "$REPO_ROOT/requirements-dev.txt" | pip install --no-deps -r /dev/stdin
pip install --no-deps -r "$REPO_ROOT/requirements.txt"
pip install --no-deps -e "$REPO_ROOT"
echo "Done!"
