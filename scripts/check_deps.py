"""Bidirectional dependency isolation and runtime manifest verifier for `zero-flax`.

This script enforces:
1. Runtime source files in `src/zero_flax/` import strictly Python standard library
   modules plus packages explicitly declared in `requirements.txt` (`ml_switcheroo_types`,
   `ml_switcheroo_ir`, `ml_switcheroo_compiler`, `zero_jax`, `zero_chex`, `zero_optax`,
   `zero_orbax`, and `zero_flax`).
2. Test-only dependencies (`ml_ecosystem_snapshots`, `pydantic`, `cdd`, `pytest`,
   `numpy`) are permitted in `scripts/` and `tests/` and forbidden in `src/zero_flax/`.
3. Unused upstream packages (`ml_switcheroo`, `zero_grain`) are actively rejected across `src/`,
   `scripts/`, and `tests/`.
4. Every package declared in `requirements.txt` has at least one active import in
   `src/zero_flax/` ("Only depend if you use them").
5. No distribution is declared more than once within or across `requirements.txt`,
   `requirements-test.txt`, and `requirements-dev.txt`.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
import sysconfig
from collections.abc import Sequence
from pathlib import Path

ALLOWED_RUNTIME_3RD_PARTY: frozenset[str] = frozenset(
    {
        "ml_switcheroo_types",
        "ml_switcheroo_ir",
        "ml_switcheroo_compiler",
        "zero_jax",
        "zero_chex",
        "zero_optax",
        "zero_orbax",
        "zero_flax",
    }
)

ALLOWED_TEST_AND_SCRIPT_3RD_PARTY: frozenset[str] = ALLOWED_RUNTIME_3RD_PARTY | frozenset(
    {
        "ml_ecosystem_snapshots",
        "pydantic",
        "cdd",
        "pytest",
        "numpy",
        "scripts",
    }
)

FORBIDDEN_EVERYWHERE: frozenset[str] = frozenset({"ml_switcheroo", "zero_grain"})

DEFAULT_MANIFEST_PATHS: tuple[Path, ...] = (
    Path("requirements.txt"),
    Path("requirements-test.txt"),
    Path("requirements-dev.txt"),
)

DIST_TO_IMPORT_NAME: dict[str, str] = {
    "ml-switcheroo-types": "ml_switcheroo_types",
    "ml-switcheroo-ir": "ml_switcheroo_ir",
    "ml-switcheroo-compiler": "ml_switcheroo_compiler",
    "ml-ecosystem-snapshots": "ml_ecosystem_snapshots",
    "ml-switcheroo": "ml_switcheroo",
    "zero-jax": "zero_jax",
    "zero-chex": "zero_chex",
    "zero-optax": "zero_optax",
    "zero-orbax": "zero_orbax",
    "pydantic": "pydantic",
    "cdd": "cdd",
    "cdd-python": "cdd",
}


def is_stdlib(module_name: str) -> bool:
    """Check whether ``module_name`` belongs to the Python standard library.

    Args:
        module_name: Top-level import module name to check.

    Returns:
        ``True`` if ``module_name`` is a standard library or builtin module.
    """
    base_module = module_name.split(".")[0]
    if base_module == "__future__" or base_module in sys.builtin_module_names:
        return True
    if base_module in sys.stdlib_module_names:
        return True

    spec = importlib.util.find_spec(base_module)
    if spec is None or spec.origin is None:
        return False
    stdlib_path = sysconfig.get_path("stdlib") or ""
    return spec.origin in ("built-in", "frozen") or (
        spec.origin.startswith(stdlib_path) and "site-packages" not in spec.origin
    )


def collect_src_files(paths: Sequence[str]) -> list[str]:
    """Collect ``.py`` files from ``paths`` (defaulting to ``src/zero_flax``, ``scripts``, ``tests``).

    Args:
        paths: Sequence of file or directory paths.

    Returns:
        Sorted list of Python source file paths.
    """
    targets = list(paths) if len(paths) > 0 else ["src/zero_flax", "scripts", "tests"]
    result: list[str] = []
    for path in targets:
        if os.path.isfile(path):
            result.append(path)
        else:
            for root, _dirs, files in os.walk(path):
                for fname in files:
                    if fname.endswith(".py"):
                        result.append(os.path.join(root, fname))
    return sorted(set(result))


def extract_file_imports(filepath: str) -> tuple[bool, set[str]]:
    """Parse ``filepath`` and collect all top-level imported module names.

    Args:
        filepath: Path to the Python file to parse.

    Returns:
        Pair ``(syntax_ok, top_level_import_names)``.
    """
    with open(filepath, encoding="utf-8") as handle:
        content = handle.read()

    try:
        tree = ast.parse(content, filename=filepath)
    except SyntaxError as exc:
        print(f"SyntaxError in {filepath}: {exc}")
        return False, set()

    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.add(node.module.split(".")[0])
    return True, imports


def _is_runtime_src_path(filepath: str) -> bool:
    """Determine whether ``filepath`` belongs to ``src/zero_flax/``.

    Args:
        filepath: Candidate file path string.

    Returns:
        ``True`` when ``filepath`` is inside ``src/``.
    """
    norm = filepath.replace(chr(92), "/")
    return norm.startswith("src/") or "/src/zero_flax/" in norm


def check_file(filepath: str) -> bool:
    """Verify that ``filepath`` contains no unauthorized or forbidden third-party imports.

    Args:
        filepath: Path to the Python source file to inspect.

    Returns:
        ``True`` if all imports are allowed for ``filepath``'s tier, ``False`` otherwise.
    """
    ok, imports = extract_file_imports(filepath)
    if not ok:
        return False

    allowed = (
        ALLOWED_RUNTIME_3RD_PARTY
        if _is_runtime_src_path(filepath)
        else ALLOWED_TEST_AND_SCRIPT_3RD_PARTY
    )
    unauthorized: list[str] = []
    for mod in sorted(imports):
        if mod in FORBIDDEN_EVERYWHERE or (mod not in allowed and not is_stdlib(mod)):
            unauthorized.append(mod)

    if unauthorized:
        print(f"Error in {filepath}: Unauthorized 3rd-party imports found: {unauthorized}")
        return False
    return True


def parse_manifest_distributions(requirements_path: Path) -> list[str]:
    """Extract normalized distribution names declared in ``requirements.txt``.

    Args:
        requirements_path: Path to ``requirements.txt``.

    Returns:
        Ordered list of lowercase hyphenated distribution names.
    """
    if not requirements_path.is_file():
        return []
    dists: list[str] = []
    for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        token = re.split(r"[\s@>=<!~\[]", line, maxsplit=1)[0]
        dists.append(token.lower().replace("_", "-"))
    return dists


def check_manifest_used_deps(
    requirements_path: Path = Path("requirements.txt"),
    src_root: str = "src/zero_flax",
) -> list[str]:
    """Verify every package declared in ``requirements_path`` is actively imported in ``src_root``.

    Args:
        requirements_path: Path to runtime ``requirements.txt``.
        src_root: Runtime source directory to scan for active imports.

    Returns:
        List of violation messages for any unused or unmapped runtime dependency.
    """
    if not requirements_path.is_file() or not os.path.isdir(src_root):
        return []
    observed_imports: set[str] = set()
    for fpath in collect_src_files([src_root]):
        ok, imps = extract_file_imports(fpath)
        if ok:
            observed_imports.update(imps)

    violations: list[str] = []
    for dist in parse_manifest_distributions(requirements_path):
        imp_name = DIST_TO_IMPORT_NAME.get(dist, dist.replace("-", "_"))
        if imp_name in FORBIDDEN_EVERYWHERE:
            violations.append(
                f"{requirements_path}: forbidden package '{dist}' declared in runtime manifest"
            )
        elif imp_name not in observed_imports:
            violations.append(
                f"{requirements_path}: declared runtime dependency '{dist}' ('{imp_name}') "
                f"is unused in {src_root}"
            )
    return violations


def check_no_duplicate_manifest_deps(
    manifest_paths: Sequence[Path] = DEFAULT_MANIFEST_PATHS,
) -> list[str]:
    """Verify no distribution is declared more than once within or across manifest files.

    Args:
        manifest_paths: Ordered sequence of requirement manifest paths to inspect.

    Returns:
        List of violation messages for any duplicate distribution declarations.
    """
    seen_first: dict[str, Path] = {}
    violations: list[str] = []
    for manifest_path in manifest_paths:
        for dist in parse_manifest_distributions(manifest_path):
            first_path = seen_first.get(dist)
            if first_path is not None:
                violations.append(
                    f"{manifest_path}: duplicate dependency '{dist}' already declared in {first_path}"
                )
            else:
                seen_first[dist] = manifest_path
    return violations


def main(
    argv: Sequence[str] | None = None,
    requirements_path: Path = Path("requirements.txt"),
    manifest_paths: Sequence[Path] = DEFAULT_MANIFEST_PATHS,
) -> int:
    """Run bidirectional dependency isolation and manifest hygiene checks.

    Args:
        argv: Optional command-line file/directory arguments.
        requirements_path: Path to runtime ``requirements.txt`` checked when scanning default paths.
        manifest_paths: Requirement manifest files checked for duplicate distribution entries.

    Returns:
        Exit code ``0`` if all files and manifests pass, ``1`` otherwise.
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    files = collect_src_files(args)
    all_passed = True
    for filepath in files:
        if not check_file(filepath):
            all_passed = False

    if len(args) == 0 or "src/zero_flax" in args:
        manifest_errs = [
            *check_manifest_used_deps(requirements_path=requirements_path),
            *check_no_duplicate_manifest_deps(manifest_paths=manifest_paths),
        ]
        if manifest_errs:
            for err in manifest_errs:
                print(f"Error: {err}")
            all_passed = False

    if not all_passed:
        return 1
    print(f"Dependency check passed across {len(files)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
