"""Keep lower layers from importing the visualization widgets.

``visualization_support`` (shared state and helpers) and ``stimulation``
(stimulus logic) must not depend on ``neuroseq.visualization`` at runtime.
Imports inside ``if TYPE_CHECKING:`` blocks are allowed.
"""

from __future__ import annotations

from tests.import_scan import SRC
from tests.import_scan import module_runtime_imports
from tests.import_scan import public_python_files

FORBIDDEN = "neuroseq.visualization"
# Widgets that compose a visualization widget themselves.
ALLOWED = {
    # The stimulation editor embeds the StimWidget it edits.
    "stimulation/stim_editor.py",
}


def _is_forbidden(module: str) -> bool:
    return module == FORBIDDEN or module.startswith(FORBIDDEN + ".")


CORE_ALLOWED_THIRD_PARTY = ("numpy",)


def test_core_imports_no_qt_brian2_or_substrates() -> None:
    """Rule R1: core/ stays free of Qt, Brian2 and every other neuroseq package."""
    violations: list[str] = []
    for path in sorted((SRC / "core").rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        for line, module in module_runtime_imports(path):
            top = module.split(".")[0]
            if top == "neuroseq":
                if not (
                    module == "neuroseq.core" or module.startswith("neuroseq.core.")
                ):
                    violations.append(f"{relative}:{line} imports {module}")
            elif top in ("qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6", "brian2"):
                violations.append(f"{relative}:{line} imports {module}")
    assert not violations, "\n".join(violations)


#: Feature packages reach substrates only through neuroseq.core (rule R4).
FEATURE_PACKAGES = (
    "stimulation",
    "visualization",
    "visualization_support",
    "importers",
    "export",
)
#: Files that still need a substrate import until a later phase removes it.
R4_ALLOWLIST: set[str] = set()


#: The workspace shell's network-facing modules (UI rework): substrate UI comes
#: from network_gui_registry, never from importing a substrate here.
SHELL_MODULES = (
    "workspace_selection.py",
    "project_tree_model.py",
    "project_tree.py",
    "data_actions.py",
    "run_dialogs.py",
    "run_bar_state.py",
    "run_bar.py",
    "network_panel.py",
    "network_overview.py",
    "importers/biological_network_target.py",
    "data_views_controller.py",
    "network_colors.py",
)


#: Code that may name a substrate: the substrate packages themselves and
#: content written for one substrate (example projects, bundled Python models,
#: bundled resources).
SUBSTRATE_SPECIFIC = (
    "substrates/",
    "example_projects/",
    "python_models/",
    "resources/",
)
#: Shared modules that still name a substrate (rule R5). Entries only ever
#: leave this set: a listed file that no longer names one fails the test too.
R5_ALLOWLIST: set[str] = set()


def _substrate_mentions(path) -> list[str]:
    """Imports of a substrate package and substrate kinds written as strings
    ("brian2", ...) in the Python file at ``path``."""
    import ast

    from neuroseq.substrates import BUILTIN

    found = [
        f"{line} imports {module}"
        for line, module in module_runtime_imports(path)
        if module == "neuroseq.substrates" or module.startswith("neuroseq.substrates.")
    ]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found.extend(
        f"{node.lineno} names {node.value!r}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value in BUILTIN
    )
    return found


def test_shared_modules_name_no_substrate() -> None:
    """Rule R5: only substrate packages know substrates. Shared code finds
    them through the registries and asks networks what they can do."""
    violations: list[str] = []
    stale: list[str] = []
    for path in sorted(public_python_files(SRC)):
        relative = path.relative_to(SRC).as_posix()
        if relative.startswith(SUBSTRATE_SPECIFIC):
            continue
        mentions = _substrate_mentions(path)
        if relative in R5_ALLOWLIST:
            if not mentions:
                stale.append(relative)
            continue
        violations.extend(f"{relative}:{mention}" for mention in mentions)
    assert not violations, "\n".join(violations)
    assert not stale, "Remove from R5_ALLOWLIST: " + ", ".join(stale)


#: Code that may name a lab software: the plugin packages and content
#: written for one substrate or plugin (rule R6).
PLUGIN_SPECIFIC = (*SUBSTRATE_SPECIFIC, "devices/", "processing/")
#: Lab software NeuroSeq has plugins for; shared code names none of them.
SOFTWARE_NAMES = ("syscon", "scanimage", "cellpose", "suite2p", "holo4d")
#: Shared modules that still name a lab software (rule R6). Entries only ever
#: leave this set: a listed file that no longer names one fails the test too.
R6_ALLOWLIST: set[str] = set()


def _software_mentions(path) -> list[str]:
    """Imports of a device/processing plugin, plugin keys written as strings
    and identifiers naming a lab software in the Python file at ``path``."""
    import ast

    found = [
        f"{line} imports {module}"
        for line, module in module_runtime_imports(path)
        if module.split(".")[:2]
        in (["neuroseq", "devices"], ["neuroseq", "processing"])
    ]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    # Historical archive entry names (e.g. the "cellpose" blob of a slice)
    # are file-format data, kept for compatibility: not a software choice.
    archive_names = {
        id(argument)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and getattr(call.func, "id", getattr(call.func, "attr", ""))
        in ("load_from_zip", "append_to_zip")
        for argument in call.args
    }
    for node in ast.walk(tree):
        names: list[str] = []
        if id(node) in archive_names:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.lower() in ("syscon2", "scanimage", "cellpose", "suite2p"):
                found.append(f"{node.lineno} names {node.value!r}")
            continue
        if isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.arg):
            names = [node.arg]
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names = [node.name]
        elif isinstance(node, ast.alias):
            names = [node.asname or node.name.split(".")[-1]]
        for name in names:
            if any(software in name.lower() for software in SOFTWARE_NAMES):
                found.append(f"{getattr(node, 'lineno', 0)} uses {name}")
    return found


#: Remaining legacy shim; new private substrates use repository entry points.
PRIVATE_SUBSTRATES = {"bss2": "neuroseq_bss2"}


def _private_packages() -> set[str]:
    """Private package names from checkout layouts, including dependencies."""
    private = SRC / "substrates" / "private"
    packages = set(PRIVATE_SUBSTRATES.values())
    for layout in ("*/*/__init__.py", "*/src/*/__init__.py"):
        packages.update(path.parent.name for path in private.glob(layout))
    return packages
