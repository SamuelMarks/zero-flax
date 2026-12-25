"""Unit tests for all quality, compliance, typing, dependency, and function-coverage scripts in `scripts/`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType as object_free_module

from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase, ProvenSnapshot
from ml_switcheroo_types import Err, Ok, Result

import zero_flax
from scripts import (
    check_compiler_tests,
    check_compliance,
    check_deps,
    check_docs,
    check_function_coverage,
    check_parity_tests,
    lint_typing,
    update_badges,
    verify_parity,
)
from zero_flax.nnx.module import Module

NL = chr(10)


def test_lint_typing_script(tmp_path: Path) -> None:
    """Verify lint_typing passes on clean code and catches Any, object, cast, unwrap, pragma, and reflection.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    assert lint_typing.main(["src/zero_flax", "scripts", "tests"]) == 0
    assert lint_typing.main([]) == 0

    clean_file = tmp_path / "clean.py"
    clean_lines = [
        '"""Clean module."""',
        "",
        "def add(x: int, y: int) -> int:",
        '    """Add.',
        "",
        "    Args:",
        "        x: First.",
        "        y: Second.",
        "",
        "    Returns:",
        "        Sum.",
        '    """',
        "    return x + y",
    ]
    clean_file.write_text(NL.join(clean_lines) + NL, encoding="utf-8")
    assert lint_typing.main([str(clean_file)]) == 0

    src_dir = tmp_path / "src" / "zero_flax"
    src_dir.mkdir(parents=True)
    bad_file = src_dir / "bad.py"
    bad_lines = [
        "from typing import Any, TYPE_CHECKING, cast",
        "# type:" + " ignore",
        "# pragma:" + " no cover",
        "#" + " noqa: F401",
        "if TYPE_CHECKING:",
        "    pass",
        "def bad(self, x, *args, **kwargs):",
        "    assert x is not None",
        "    y: Any = x.Any",
        "    z: object = cast(int, y)",
        "    w = int.cast(z)",
        "    u = w.unwrap()",
        "    getattr(u, 'a')",
        "    return getattr(w, 'b') or w." + "__dict__",
    ]
    bad_file.write_text(NL.join(bad_lines) + NL, encoding="utf-8")
    assert lint_typing.main([str(src_dir)]) == 1


def test_check_docs_script(tmp_path: Path) -> None:
    """Verify check_docs passes on the repository and catches missing/stub docstrings and @typing.overload.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    assert check_docs.main(["src/zero_flax", "scripts", "tests"]) == 0

    good_file = tmp_path / "good.py"
    good_lines = [
        '"""Module doc."""',
        "import typing",
        "from typing import overload",
        "@overload",
        "def f(x: int) -> int:",
        '    """Overload doc."""',
        "@typing.overload",
        "def f(x: float) -> float:",
        '    """Overload float doc."""',
        "def f(x: int | float) -> int | float:",
        '    """Compute f.',
        "",
        "    Args:",
        "        x: Input.",
        "",
        "    Returns:",
        "        Result.",
        '    """',
        "    return x",
    ]
    good_file.write_text(NL.join(good_lines) + NL, encoding="utf-8")
    assert check_docs.main([str(good_file)]) == 0

    bad_doc_file = tmp_path / "bad_doc.py"
    bad_doc_lines = [
        "class NoDoc:",
        "    def m1(self) -> None:",
        "        pass",
        "    def m2(self, a: int) -> int:",
        '        """Initialize."""',
        "        return a",
        "    def m3(self, a: int, *args: int, **kwargs: int) -> int:",
        '        """Missing args section."""',
        "        return a",
        "    def m4(self, a: int, b: int) -> int:",
        '        """Has Args:',
        "            a: Documented.",
        '        """',
        "        return a + b",
    ]
    bad_doc_file.write_text(NL.join(bad_doc_lines) + NL, encoding="utf-8")
    assert check_docs.main([str(tmp_path)]) == 1

    src_sub = tmp_path / "src" / "zero_flax"
    src_sub.mkdir(parents=True)
    bad_raise = src_sub / "bad_raise.py"
    bad_raise.write_text(
        NL.join(
            [
                '"""Module doc."""',
                "def r() -> None:",
                '    """Missing raises doc."""',
                "    raise ValueError('err')",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert check_docs.main([str(bad_raise)]) == 1


def test_check_deps_script(tmp_path: Path) -> None:
    """Verify check_deps passes on allowed imports and enforces bidirectional manifest rules.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    assert check_deps.main([]) == 0
    assert check_deps.main(["src/zero_flax"]) == 0
    assert check_deps.is_stdlib("os")
    assert check_deps.is_stdlib("__future__")
    assert check_deps.is_stdlib("pathlib")
    assert check_deps.is_stdlib("sys")
    assert check_deps.is_stdlib("_ast")
    assert not check_deps.is_stdlib("pytest")
    assert not check_deps.is_stdlib("nonexistent_third_party_pkg_xyz")

    good_cross_imp = tmp_path / "good_cross_imp.py"
    good_cross_imp.write_text(
        NL.join(
            [
                "import zero_chex",
                "import zero_optax",
                "import zero_orbax",
                "import zero_jax",
                "from zero_chex import assert_shape",
                "from zero_optax import adam",
                "from zero_optax import adamw",
                "from zero_orbax import checkpoint",
            ]
        ),
        encoding="utf-8",
    )
    assert check_deps.main([str(good_cross_imp)]) == 0

    bad_grain = tmp_path / "bad_grain.py"
    bad_grain.write_text("import zero_grain" + NL, encoding="utf-8")
    assert check_deps.main([str(bad_grain)]) == 1

    bad_switcheroo = tmp_path / "bad_switcheroo.py"
    bad_switcheroo.write_text("import ml_switcheroo" + NL, encoding="utf-8")
    assert check_deps.main([str(bad_switcheroo)]) == 1

    src_tier = tmp_path / "src" / "zero_flax"
    src_tier.mkdir(parents=True)
    bad_src_test_dep = src_tier / "leak.py"
    bad_src_test_dep.write_text("import ml_ecosystem_snapshots" + NL, encoding="utf-8")
    assert check_deps.main([str(bad_src_test_dep)]) == 1

    bad_imp = tmp_path / "bad_imp.py"
    bad_imp.write_text(
        NL.join(["import nonexistent_third_party_pkg_xyz", "from another_bad_pkg import foo"]),
        encoding="utf-8",
    )
    assert check_deps.main([str(bad_imp)]) == 1

    syntax_only_dir = tmp_path / "syntax_only"
    syntax_only_dir.mkdir(parents=True)
    syntax_err = syntax_only_dir / "syntax_err.py"
    syntax_err.write_text("def broken(:" + NL, encoding="utf-8")
    assert check_deps.main([str(tmp_path)]) == 1

    assert check_deps.parse_manifest_distributions(tmp_path / "missing_req.txt") == []
    assert check_deps.check_manifest_used_deps(tmp_path / "missing_req.txt") == []

    bad_req = tmp_path / "requirements_bad.txt"
    bad_req.write_text(
        NL.join(
            [
                "# comment",
                "-r other.txt",
                "ml-switcheroo @ https://example.com/ml_switcheroo.whl",
                "ml-ecosystem-snapshots @ https://example.com/snap.whl",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    manifest_errs = check_deps.check_manifest_used_deps(bad_req, "src/zero_flax")
    assert len(manifest_errs) == 2
    assert len(check_deps.check_manifest_used_deps(bad_req, str(syntax_only_dir))) == 2
    assert check_deps.main(["src/zero_flax"], requirements_path=bad_req) == 1

    dup_a = tmp_path / "dup_a.txt"
    dup_b = tmp_path / "dup_b.txt"
    dup_a.write_text("pytest>=7.0" + NL, encoding="utf-8")
    dup_b.write_text("-r dup_a.txt" + NL + "pytest>=8.0" + NL, encoding="utf-8")
    dup_errs = check_deps.check_no_duplicate_manifest_deps((dup_a, dup_b))
    assert len(dup_errs) == 1
    assert check_deps.main([], manifest_paths=(dup_a, dup_b)) == 1


def _load_synthetic_bad_registry(tmp_path: Path) -> dict[str, type[Module]]:
    """Compile and load synthetic non-compliant Module classes from ``tmp_path`` without dunder mutation.

    Args:
        tmp_path: Temporary pytest directory fixture.

    Returns:
        Registry dictionary containing ``NoClassDoc``, ``NoInitDoc``, and ``BadParams`` classes.
    """
    mod_file = tmp_path / "synthetic_bad_modules.py"
    mod_file.write_text(
        NL.join(
            [
                "from zero_flax.nnx.module import Module",
                "",
                "class NoClassDoc(Module):",
                "    def __init__(self, x: int) -> None:",
                '        """Init doc. Args: x: val."""',
                "        super().__init__()",
                "",
                "class NoInitDoc(Module):",
                '    """Has class doc."""',
                "    def __init__(self, x: int) -> None:",
                "        super().__init__()",
                "",
                "class BadParams(Module):",
                '    """Has class doc."""',
                "    def __init__(self, a, *, b: int) -> None:",
                '        """Init doc.\\n\\nArgs:\\n    a: Documented a.\\n"""',
                "        super().__init__()",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("_synthetic_bad_modules", mod_file)
    if spec is None or spec.loader is None:
        return {}
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    out: dict[str, type[Module]] = {}
    for key, val in inspect_module_classes(loaded).items():
        out[key] = val
    return out


def inspect_module_classes(mod_obj: object_free_module) -> dict[str, type[Module]]:
    """Extract ``Module`` subclasses from a dynamically loaded module via ``inspect.getmembers``.

    Args:
        mod_obj: Loaded Python moduleType instance.

    Returns:
        Dictionary mapping class names to ``Module`` subclasses.
    """
    import inspect

    found: dict[str, type[Module]] = {}
    for name, member in inspect.getmembers(mod_obj, inspect.isclass):
        if issubclass(member, Module) and member is not Module:
            found[name] = member
    return found


def test_check_compliance_script(tmp_path: Path) -> None:
    """Verify check_compliance against SEMANTIC_PLAN.md, ml-ecosystem-snapshots v0.0.11, and synthetic plans.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    assert check_compliance.main([]) == 0
    assert check_compliance._resolve_module_and_symbol("## Other", "Linear") == (
        "zero_flax.nnx",
        "Linear",
    )
    assert check_compliance._resolve_module_and_symbol("## jax.nn.initializers", "ones") == (
        "zero_jax.nn.initializers",
        "ones",
    )
    assert check_compliance._resolve_module_and_symbol("## jax.nn", "gelu") == (
        "zero_jax.nn",
        "gelu",
    )
    assert check_compliance._resolve_module_and_symbol("## optax.losses", "l2_loss") == (
        "zero_optax.losses",
        "l2_loss",
    )
    assert check_compliance._resolve_module_and_symbol(
        "## optax.schedules", "constant_schedule"
    ) == (
        "zero_optax.schedules",
        "constant_schedule",
    )

    assert check_compliance.verify_no_forbidden_submodules(str(tmp_path / "nonexistent_src")) == []
    bad_src = tmp_path / "bad_src"
    (bad_src / "grain").mkdir(parents=True)
    (bad_src / "optax.py").write_text("# forbidden\n", encoding="utf-8")
    (bad_src / "allowed.py").write_text("# allowed\n", encoding="utf-8")
    assert len(check_compliance.verify_no_forbidden_submodules(str(bad_src))) == 2
    assert check_compliance.main([], src_root=str(bad_src)) == 1

    missing_snap = tmp_path / "no_snap.json"
    assert check_compliance.main([], snapshot_path=missing_snap) == 1
    missing_cert = check_compliance.certify_flax_snapshot_result(missing_snap)
    assert hasattr_free_is_err(missing_cert)

    invalid_env_snap = tmp_path / "invalid_env.json"
    invalid_env_snap.write_text('{"categories": 123}' + NL, encoding="utf-8")
    assert hasattr_free_is_err(check_compliance.certify_flax_snapshot_result(invalid_env_snap))
    _, _, req_errs = check_compliance.verify_snapshot_v009(
        snapshot_path=invalid_env_snap,
        require_proven_envelope=True,
    )
    assert len(req_errs) == 1

    invalid_hyd_snap = tmp_path / "invalid_hyd.json"
    invalid_hyd_snap.write_text(
        NL.join(
            [
                "{",
                '  "schema_version": "2.0.0",',
                '  "target": "flax_nnx",',
                '  "version": "0.12.12",',
                '  "generated_at": "2026-11-26T00:00:00+00:00",',
                '  "categories": {"layer": [{"bad_ghost_ref": true}]}',
                "}",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert hasattr_free_is_err(check_compliance.certify_flax_snapshot_result(invalid_hyd_snap))

    custom_registry = {
        **_load_synthetic_bad_registry(tmp_path),
        "Linear": zero_flax.nnx.Linear,
    }
    bad_snap = tmp_path / "bad_snap.json"
    bad_snap.write_text(
        NL.join(
            [
                "{",
                '  "version": "0.12.12",',
                '  "categories": {',
                '    "layer": [',
                "      123,",
                '      {"api_path": "jax.nn.relu", "name": "relu"},',
                '      {"api_path": "flax.nnx.MissingCls", "name": "MissingCls"},',
                '      {"api_path": "flax.nnx.NoClassDoc", "name": "NoClassDoc"},',
                '      {"api_path": "flax.nnx.NoInitDoc", "name": "NoInitDoc"},',
                '      {"api_path": "flax.nnx.BadParams", "name": "BadParams", "params": 123},',
                '      {"api_path": "flax.nnx.BadParams", "name": "BadParams", "params": [',
                "        456,",
                '        {"name": "missing_p", "kind": "POSITIONAL_OR_KEYWORD", "default": null},',
                '        {"name": "a", "kind": "KEYWORD_ONLY", "default": "1"},',
                '        {"name": "b", "kind": "KEYWORD_ONLY", "default": "2"}',
                "      ]},",
                '      {"api_path": "flax.nnx.Linear", "name": "Linear", "params": [',
                '        {"name": "in_features", "kind": "POSITIONAL_OR_KEYWORD", "default": null},',
                '        {"name": "out_features", "kind": "POSITIONAL_OR_KEYWORD", "default": null},',
                '        {"name": "use_bias", "kind": "KEYWORD_ONLY", "default": "True"}',
                "      ]}",
                "    ]",
                "  }",
                "}",
            ]
        ),
        encoding="utf-8",
    )
    ok_cnt, tot_cnt, snap_errs = check_compliance.verify_snapshot_v005(
        snapshot_path=bad_snap,
        registry=custom_registry,
    )
    assert ok_cnt == 1
    assert tot_cnt == 6
    assert len(snap_errs) >= 6

    missing_plan = tmp_path / "MISSING.md"
    assert check_compliance.main([str(missing_plan)]) == 0

    bad_plan = tmp_path / "BAD_PLAN.md"
    bad_plan.write_text(
        NL.join(
            [
                "## Flax NNX (`flax.nnx`)",
                "- [x] NoBacktickLine",
                "- [x] `NonExistentLayerXYZ`",
                "## Bad Module (`optax.losses`)",
                "- [x] `NonExistentLossXYZ`",
            ]
        ),
        encoding="utf-8",
    )
    assert check_compliance.main([str(bad_plan)]) == 1


def hasattr_free_is_err(
    res: Result[str, ProvenSnapshot[EnvelopeAndHydratedPhase]],
) -> bool:
    """Check whether ``res`` is an ``Err`` outcome without dynamic reflection.

    Args:
        res: Snapshot certification ``Result``.

    Returns:
        ``True`` if ``res`` is ``Err``.
    """
    return isinstance(res, Err)


def test_check_function_coverage_script(tmp_path: Path) -> None:
    """Verify check_function_coverage handles missing reports, overload stubs, and uncovered functions.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    missing_cov = tmp_path / "no_cov.json"
    assert check_function_coverage.main([str(missing_cov)]) == 1

    sample_py = tmp_path / "sample_mod.py"
    sample_py.write_text(
        NL.join(
            [
                '"""Sample module."""',
                "import typing",
                "from typing import Protocol, overload",
                "",
                "class P(Protocol):",
                "    def stub(self) -> int:",
                '        """Doc only."""',
                "        ...",
                "",
                "class C:",
                "    @staticmethod",
                "    def sm() -> int:",
                "        return 7",
                "",
                "@overload",
                "def ov(x: int) -> int: ...",
                "@typing.overload",
                "def ov(x: str) -> str: ...",
                "def ov(x: int | str) -> int | str:",
                '    """Impl."""',
                "    def inner() -> int:",
                "        return 1",
                "    return x",
                "",
                "def unexecuted() -> int:",
                "    return 42",
            ]
        )
        + NL,
        encoding="utf-8",
    )

    cov_missing_file = tmp_path / "cov_empty.json"
    cov_missing_file.write_text('{"files": {}}' + NL, encoding="utf-8")
    assert check_function_coverage.main([str(cov_missing_file), str(sample_py)]) == 1

    cov_partial = tmp_path / "cov_partial.json"
    cov_partial.write_text(
        f'{{"files": {{"{sample_py.as_posix()}": {{"executed_lines": [13, 21, 22, 23], "excluded_lines": []}}}}}}'
        + NL,
        encoding="utf-8",
    )
    assert check_function_coverage.main([str(cov_partial), str(sample_py)]) == 1

    cov_full = tmp_path / "cov_full.json"
    cov_full.write_text(
        f'{{"files": {{"{sample_py.as_posix()}": {{"executed_lines": [13, 21, 22, 23, 26], "excluded_lines": []}}}}}}'
        + NL,
        encoding="utf-8",
    )
    assert check_function_coverage.main([str(cov_full), str(tmp_path)]) == 0


def test_check_compiler_and_parity_tests_scripts(tmp_path: Path) -> None:
    """Verify check_compiler_tests, check_parity_tests, and verify_parity scripts.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    assert check_compiler_tests.main([]) == 0
    assert check_compiler_tests.main([str(tmp_path / "missing.py")]) == 1

    vacuous_parity = tmp_path / "vacuous.py"
    vacuous_parity.write_text(
        NL.join(
            [
                "def test_linear_parity() -> None:",
                "    pass",
                "def test_dense_parity() -> None:",
                "    x = print(1)",
                "    assert x.shape == (1, 1)",
                "def test_conv_parity() -> None:",
                "    assert_allclose(1, 1)",
            ]
        ),
        encoding="utf-8",
    )
    assert check_compiler_tests.main([str(vacuous_parity)]) == 1

    assert check_parity_tests.main([]) == 0
    assert check_parity_tests.verify_parity_references(str(tmp_path / "no_plan.md")) == []
    assert check_parity_tests.main(["SEMANTIC_PLAN.md", str(tmp_path / "no_test.py")]) == 1
    assert check_parity_tests.main(["SEMANTIC_PLAN.md", str(vacuous_parity)]) == 1

    assert verify_parity.main([]) == 0
    assert verify_parity.main([str(tmp_path / "missing.py")]) == 1
    assert verify_parity.main([str(vacuous_parity)]) == 1


def test_update_badges_script(tmp_path: Path) -> None:
    """Verify update_badges color mapping, compliance calculation, and README badge replacement.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    assert update_badges.get_color(100.0) == "brightgreen"
    assert update_badges.get_color(95.0) == "green"
    assert update_badges.get_color(85.0) == "yellowgreen"
    assert update_badges.get_color(70.0) == "yellow"
    assert update_badges.get_color(40.0) == "red"

    assert update_badges.get_api_compliance(str(tmp_path / "missing.md")) == 100.0
    empty_plan = tmp_path / "empty.md"
    empty_plan.write_text("# Empty" + NL, encoding="utf-8")
    assert update_badges.get_api_compliance(str(empty_plan)) == 100.0

    half_plan = tmp_path / "half.md"
    half_plan.write_text(NL.join(["- [x] `A`", "- [ ] `B`"]), encoding="utf-8")
    assert update_badges.get_api_compliance(str(half_plan)) == 50.0

    readme = tmp_path / "README.md"
    readme.write_text(
        NL.join(
            [
                "# Title",
                "![Test Coverage](https://img.shields.io/badge/coverage-80%25-yellowgreen.svg)",
                "![Doc Coverage](https://img.shields.io/badge/docs-80%25-yellowgreen.svg)",
                "![API Compliance](https://img.shields.io/badge/api_compliance-80%25-yellowgreen.svg)",
            ]
        ),
        encoding="utf-8",
    )
    update_badges.update_readme(str(readme), cov_pct=100.0, doc_pct=100.0, api_pct=100.0)
    updated_text = readme.read_text(encoding="utf-8")
    assert "test_coverage-100%25-brightgreen.svg" in updated_text
    assert "doc_coverage-100%25-brightgreen.svg" in updated_text
    assert "api_compliance-100%25-brightgreen.svg" in updated_text

    readme_no_api = tmp_path / "README_NO_API.md"
    readme_no_api.write_text("# Title" + NL, encoding="utf-8")
    update_badges.update_readme(str(readme_no_api))

    update_badges.update_readme(str(tmp_path / "nonexistent_readme.md"))
    assert update_badges.main([]) == 0


def test_version_packaging_and_ci_contracts() -> None:
    """Verify package version matches Flax snapshot, dynamic Hatch config, and singular CI release workflow."""
    cert_res = check_compliance.certify_flax_snapshot_result()
    assert isinstance(cert_res, Ok)
    assert zero_flax.__version__ == "0.12.12"
    assert zero_flax.__version__ == cert_res.value.version

    pyproject_text = Path("pyproject.toml").read_text(encoding="utf-8")
    for line in pyproject_text.splitlines():
        assert not line.strip().startswith("version =")
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in pyproject_text
    assert "[tool.hatch.version]" in pyproject_text
    assert 'path = "src/zero_flax/__init__.py"' in pyproject_text
    assert 'files = ["requirements.txt"]' in pyproject_text
    assert 'dev = ["requirements-test.txt", "requirements-dev.txt"]' in pyproject_text
    assert 'test = ["requirements-test.txt"]' in pyproject_text

    for req_name in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt"):
        req_path = Path(req_name)
        assert req_path.is_file()
        assert len(check_deps.parse_manifest_distributions(req_path)) > 0

    assert check_deps.check_no_duplicate_manifest_deps() == []

    runtime_req_text = Path("requirements.txt").read_text(encoding="utf-8")
    expected_zero_wheels: tuple[str, ...] = (
        "ml-switcheroo-types @ https://github.com/SamuelMarks/ml-switcheroo-types/releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl",
        "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl",
        "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl",
        "zero-jax @ https://github.com/SamuelMarks/zero-jax/releases/download/v0.12.2/zero_jax-0.12.2-py3-none-any.whl",
        "zero-chex @ https://github.com/SamuelMarks/zero-chex/releases/download/v0.1.92/zero_chex-0.1.92-py3-none-any.whl",
        "zero-optax @ https://github.com/SamuelMarks/zero-optax/releases/download/v0.2.9/zero_optax-0.2.9-py3-none-any.whl",
        "zero-orbax @ https://github.com/SamuelMarks/zero-orbax/releases/download/v0.12.13/zero_orbax-0.12.13-py3-none-any.whl",
    )
    for expected_wheel in expected_zero_wheels:
        assert expected_wheel in runtime_req_text

    expected_snapshot_wheel = (
        "ml-ecosystem-snapshots @ "
        "https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/"
        "ml_ecosystem_snapshots-0.0.11-py3-none-any.whl"
    )
    test_req_text = Path("requirements-test.txt").read_text(encoding="utf-8")
    dev_req_text = Path("requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in test_req_text.splitlines()
    assert "-r requirements-test.txt" in dev_req_text.splitlines()
    assert expected_snapshot_wheel in test_req_text
    assert expected_snapshot_wheel not in dev_req_text

    unused_zero_packages: frozenset[str] = frozenset(
        {
            "zero-flax",
            "zero-grain",
            "zero-keras",
            "zero-mlx",
            "zero-pax",
            "zero-pytorch",
            "zero-tensorflow",
        }
    )
    for req_name in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt"):
        req_file_text = Path(req_name).read_text(encoding="utf-8")
        assert "git+https://github.com/SamuelMarks/zero-" not in req_file_text
        declared_dists = set(check_deps.parse_manifest_distributions(Path(req_name)))
        assert declared_dists.isdisjoint(unused_zero_packages)

    setup_script_text = Path("setup_dev_env.sh").read_text(encoding="utf-8")
    assert "../zero-" not in pyproject_text
    assert "../zero-" not in setup_script_text
    assert ".whl" not in setup_script_text
    assert 'requirements-dev.txt"' in setup_script_text

    workflows = sorted(p.name for p in Path(".github/workflows").glob("*.yml"))
    assert workflows == ["ci.yml"]
    ci_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "../zero-" not in ci_text
    assert "Checkout zero-" not in ci_text
    assert '"v*"' in ci_text
    assert "startsWith(github.ref, 'refs/tags/v')" in ci_text
    assert "dist/*-py3-none-any.whl" in ci_text
    assert "softprops/action-gh-release" in ci_text
