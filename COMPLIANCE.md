# API Compliance Declaration

This framework is a frontend routing wrapper over the `ml-switcheroo-compiler` (`v0.0.4`) backend engine and `ml-switcheroo-ir` (`v0.0.9`) intermediate representation, validated against `ml-ecosystem-snapshots` `v0.0.9` (`flax_nnx_v0.12.12.json` via `ProvenSnapshot[EnvelopeAndHydratedPhase]`).
All mathematical and gradient computations evaluate through the central abstract IR and sibling `zero-*` ecosystem (`../zero-jax`, `../zero-chex`, `../zero-optax`, `../zero-orbax`, and `../zero-grain`).

- **100% Documentation Coverage**: Maintained across all files, modules, classes, functions, and arguments (`interrogate` + `scripts/check_docs.py`).
- **100% Test Coverage**: Maintained across 100.0% of functions, lines, and branches (`pytest --cov-branch` + `scripts/check_function_coverage.py`).
- **Strong Typing [Haskell-Inspired]**: Maintained with explicit type annotations, closed `ZeroFlaxDomainError` ADT, validated `NewType` smart constructors, `FrontendDialectContract` (`SpatialLayout.NHWC` + `StateParadigm.TREE_MODULE`), `CheckedIso`, `Codec`, `Monoid`, `ProvenGraph`, zero `Any`, zero `object`, zero `cast`, zero `.unwrap()`, zero `TYPE_CHECKING`, and zero reflection/dunder tricks.
- **Minimal Used-Only Runtime Dependencies**: Runtime `requirements.txt` depends strictly on actively used packages (`ml-switcheroo-ir` `v0.0.9`, `ml-switcheroo-compiler` `v0.0.4`, `zero-jax`, `zero-chex`, `zero-grain`, `zero-optax`, `zero-orbax`), while dev/test packages (`ml-ecosystem-snapshots` `v0.0.9`, `pydantic`, `cdd`, `pytest`, `ruff`, `mypy`, `interrogate`, `pre-commit`) are scoped strictly to `requirements-dev.txt` and `requirements-test.txt`.
