"""AST-based static typing, anti-dunder, and reflection linter for `zero-flax`.

This script inspects Python files in `src/zero_flax`, `scripts`, and `tests` to
enforce:
- Zero imports or annotations of `typing.Any`
- Zero annotations or base classes using `object`
- Zero imports or calls of `typing.cast`
- Zero calls to `.unwrap()`
- Zero calls to `getattr`, `setattr`, `hasattr`, `delattr`, `vars`, `globals`,
  `locals`, `eval`, `exec`, `compile`, or `__import__` across `src/`, `scripts/`, and `tests/`
- Zero banned dunder reflection attribute accesses (`__dict__`, `__class__`, `__name__`,
  `__bases__`, `__mro__`, `__subclasses__`, `__globals__`, `__code__`, `__closure__`,
  `__func__`, `__self__`, `__qualname__`, `__annotations__`, `__doc__`, `__file__`,
  `__setattr__`, `__getattribute__`, `__getattr__`, `__delattr__`, `__new__`) across
  `src/`, `scripts/`, and `tests/`
- Zero `if TYPE_CHECKING:` blocks, `# noqa` suppressions, or `assert` statements in `src/zero_flax`
- Zero `# type: ignore`, `# pragma: no cover`, or `# pragma: no branch` comments anywhere
- Explicit parameter and return type annotations on every function and method
"""

from __future__ import annotations

import ast
import os
import sys
from collections.abc import Sequence

BANNED_REFLECTION_CALLS: frozenset[str] = frozenset(
    {
        "getattr",
        "setattr",
        "hasattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "eval",
        "exec",
        "compile",
        "__import__",
    }
)

BANNED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__dict__",
        "__class__",
        "__name__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__closure__",
        "__func__",
        "__self__",
        "__qualname__",
        "__annotations__",
        "__doc__",
        "__file__",
        "__setattr__",
        "__getattribute__",
        "__getattr__",
        "__delattr__",
        "__new__",
    }
)


def collect_python_files(paths: Sequence[str]) -> list[str]:
    """Collect all ``.py`` file paths from the provided files or directories.

    Args:
        paths: Sequence of directory or file paths to scan.

    Returns:
        Sorted list of discovered ``.py`` file paths.
    """
    collected: list[str] = []
    for path in paths:
        if os.path.isfile(path):
            collected.append(path)
        else:
            for root, _dirs, files in os.walk(path):
                for fname in files:
                    if fname.endswith(".py"):
                        collected.append(os.path.join(root, fname))
    return sorted(set(collected))


def check_file(filepath: str) -> list[str]:
    """Inspect a single Python file for typing, cast, unwrap, pragma, and reflection violations.

    Args:
        filepath: Path to the Python source file to inspect.

    Returns:
        List of human-readable violation descriptions (empty if compliant).
    """
    violations: list[str] = []
    with open(filepath, encoding="utf-8") as handle:
        source = handle.read()

    norm_path = filepath.replace(chr(92), "/")
    is_src = norm_path.startswith("src/") or "/src/zero_flax/" in norm_path
    is_self_linter = norm_path.endswith("lint_typing.py")

    type_ignore_marker = "# type:" + " ignore"
    pragma_no_cover = "# pragma:" + " no cover"
    pragma_no_branch = "# pragma:" + " no branch"
    noqa_marker = "#" + " noqa"

    if not is_self_linter:
        for line_no, line in enumerate(source.splitlines(), start=1):
            if type_ignore_marker in line:
                violations.append(f"{filepath}:{line_no}: forbidden type-ignore comment")
            if pragma_no_cover in line or pragma_no_branch in line:
                violations.append(f"{filepath}:{line_no}: forbidden coverage pragma comment")
            if is_src and noqa_marker in line:
                violations.append(f"{filepath}:{line_no}: forbidden noqa suppression in src/")

    tree = ast.parse(source, filename=filepath)

    for node in ast.walk(tree):
        if is_src and isinstance(node, ast.Assert):
            violations.append(f"{filepath}:{node.lineno}: forbidden 'assert' statement in src/")
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in ("Any", "cast"):
                    violations.append(f"{filepath}:{node.lineno}: forbidden import '{alias.name}'")
                if is_src and alias.name == "TYPE_CHECKING":
                    violations.append(
                        f"{filepath}:{node.lineno}: forbidden 'TYPE_CHECKING' import in src/"
                    )
        elif isinstance(node, ast.Name):
            if node.id == "Any":
                violations.append(f"{filepath}:{node.lineno}: forbidden usage of 'Any'")
            elif node.id == "object":
                violations.append(f"{filepath}:{node.lineno}: forbidden usage of 'object'")
            elif is_src and node.id == "TYPE_CHECKING":
                violations.append(
                    f"{filepath}:{node.lineno}: forbidden usage of 'TYPE_CHECKING' in src/"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr == "Any":
                violations.append(f"{filepath}:{node.lineno}: forbidden attribute '.Any'")
            if node.attr in BANNED_DUNDER_ATTRS:
                violations.append(
                    f"{filepath}:{node.lineno}: forbidden dunder access '.{node.attr}'"
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id == "cast":
                    violations.append(f"{filepath}:{node.lineno}: forbidden call to 'cast()'")
                if node.func.id in BANNED_REFLECTION_CALLS:
                    violations.append(
                        f"{filepath}:{node.lineno}: forbidden reflection call '{node.func.id}()'"
                    )
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr == "cast":
                    violations.append(f"{filepath}:{node.lineno}: forbidden call to '.cast()'")
                elif node.func.attr == "unwrap":
                    violations.append(f"{filepath}:{node.lineno}: forbidden call to '.unwrap()'")

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is None:
                violations.append(
                    f"{filepath}:{node.lineno}: function '{node.name}' missing return type annotation"
                )
            all_args = (
                list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            )
            for arg in all_args:
                if arg.arg in ("self", "cls"):
                    continue
                if arg.annotation is None:
                    violations.append(
                        f"{filepath}:{node.lineno}: parameter '{arg.arg}' in '{node.name}' missing type annotation"
                    )
            if node.args.vararg is not None and node.args.vararg.annotation is None:
                violations.append(
                    f"{filepath}:{node.lineno}: *{node.args.vararg.arg} in '{node.name}' missing type annotation"
                )
            if node.args.kwarg is not None and node.args.kwarg.annotation is None:
                violations.append(
                    f"{filepath}:{node.lineno}: **{node.args.kwarg.arg} in '{node.name}' missing type annotation"
                )

    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """Run the typing, dunder, and reflection linter across target paths.

    Args:
        argv: Optional sequence of command-line arguments (defaults to ``src/zero_flax``, ``scripts``, ``tests``).

    Returns:
        Exit code ``0`` if no violations are found, ``1`` otherwise.
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    targets = args if len(args) > 0 else ["src/zero_flax", "scripts", "tests"]
    files = collect_python_files(targets)
    all_violations: list[str] = []
    for fpath in files:
        all_violations.extend(check_file(fpath))

    if all_violations:
        for v in all_violations:
            print(f"ERROR: {v}")
        return 1

    print(
        f"Typing lint passed across {len(files)} files "
        f"(0 Any, 0 object, 0 cast, 0 unwrap, 0 reflection, 0 banned dunders)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
