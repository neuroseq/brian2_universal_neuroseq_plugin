# Universal Brian2 substrate for NeuroSeq

This repository owns the Brian2 network adapter, model assembly, units and archive
codecs, model editor, code-generation settings, simulator examples, notebooks,
and simulator-specific tests. The saved substrate kind remains `brian2`.

Put this checkout directly under
`<neuroseq>/src/neuroseq/substrates/private/` and restart NeuroSeq. Its
`neuroseq.substrates` entry point is discovered automatically; the public
NeuroSeq package contains no implementation shim. Alternatively, install it into
the same environment with `pip install -e <path-to-this-checkout>`.

The engine dependency belongs to this package: install `brian2` in the environment
that runs NeuroSeq. The `numpy` target needs no compiler; `cython` requires a
working C/C++ toolchain. The plugin adds its own Settings page and console names.

The plugin registers model examples, an initial workspace and a preferred
Getting Started example. Without this plugin, NeuroSeq uses its public NumPy
example. Legacy `neuroseq:brian2_external` and `neuroseq:pynn_demo` source strings
resolve through aliases registered by this plugin. Existing project archive
schemas, model dictionaries, units, checkpoints and run history stay supported.

From the NeuroSeq checkout, run the private tests using its environment:

```powershell
python -m pytest -c src/neuroseq/substrates/private/brian2_universal_neuroseq_plugin/pyproject.toml src/neuroseq/substrates/private/brian2_universal_neuroseq_plugin/plugin_tests -n 2 --wait-timeout=30
```

The integration tests reuse NeuroSeq's generic `tests.conftest` fixtures and
helpers, so keep the two checkouts together for development. Public tests disable
private discovery; set `NEUROSEQ_PRIVATE_SUBSTRATES=0` to exercise the application
without local substrates. Original simulator documentation and development notes
are preserved under `migration_docs/` and `migration_notes/`.
