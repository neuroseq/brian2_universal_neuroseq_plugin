"""Example registration with the plugin's default menu group."""

from neuroseq.example_projects._registry import register_example_project as register


def register_example_project(
    name: str, section: str, kind: str | None = None, *, default: bool = False
):
    return register(name, section, kind=kind or "Brian2 models", default=default)
