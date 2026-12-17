"""One Settings dialog, starting a project with a network, shortcuts (UI 08)."""

from __future__ import annotations

from typing import Any

import pytest
from pytestqt.qtbot import QtBot

from neuroseq.project_workspace import ProjectWorkspace
from tests.public_plugins import without_private


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_every_setting_has_a_page(gui: ProjectWorkspace) -> None:
    dialog: Any = gui.open_settings()
    assert without_private(dialog.page_widgets) == [
        "General",
        "Assistant",
        "Biological network",
        "SysCon2 (HOLO4D)",
    ]
    texts = [a.text().replace("&", "") for a in gui.menu_settings.actions()]
    assert texts == ["Settings…", "Theme"]
    general = dialog.page_widgets["General"]
    general.cmb_theme.activated.emit(general.cmb_theme.findData("dark"))
    assert gui.settings.theme == "dark"
    dialog.accept()


def test_examples_are_also_grouped_by_network_kind(gui: ProjectWorkspace) -> None:
    examples = next(
        a.menu()
        for a in gui.menu_file.actions()
        if a.text().replace("&", "") == "Open example project"
    )
    by_kind = next(
        a.menu() for a in examples.actions() if a.text() == "By network &kind"
    )
    kinds = [a.text() for a in by_kind.actions()]
    assert "Brian2 models" in kinds and "Python models" in kinds
