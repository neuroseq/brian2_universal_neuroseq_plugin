"""Biological networks in the UI (UI phase 04): the imaging views follow the
selected slice, imports go to it, and its panel shows its own state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from brian2_universal_neuroseq_plugin.adapter import add_brian2_network
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

import neuroseq.biological_network_views_controller
import neuroseq.project_workspace
from neuroseq.importers.biological_network_target import NEW_BIOLOGICAL_NETWORK
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.segmentation import Segmentation
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork


def _cellpose(n_cells: int) -> Segmentation:
    segmentation = np.zeros((32, 32), np.int32)
    for k in range(n_cells):
        segmentation[2 + 5 * k : 5 + 5 * k, 2:5] = k + 1
    return Segmentation(
        Path("fov.png"),
        segmentation,
        np.zeros((32, 32, 3), np.uint8),
        None,
        None,
        np.arange(1, n_cells + 1, dtype=np.int32),
        None,
    )


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def _two_slices(gui: ProjectWorkspace) -> tuple[BiologicalNetwork, BiologicalNetwork]:
    project = Project()
    first = BiologicalNetwork(name="Network A")
    second = BiologicalNetwork(name="Network B")
    project.add_network(first)
    project.add_network(second)
    first.biological_network_state.cell_segmentation = _cellpose(2)
    second.biological_network_state.cell_segmentation = _cellpose(4)
    first.biological_network_state.calcium_videos.append(
        {"id": "va", "name": "rec A", "paths": ["/a.tif"], "fps": 30}
    )
    gui.update_project(project)
    return first, second


def _shown_cells(gui: ProjectWorkspace) -> int:
    data = gui.spatial_footprint_widget._state.cell_segmentation
    return 0 if data is None else len(np.unique(data.label_image)) - 1


def test_the_imaging_views_show_only_for_a_network_with_a_field_of_view(
    gui: ProjectWorkspace,
) -> None:
    first, _second = _two_slices(gui)
    brian2 = add_brian2_network(gui.project)
    gui.update_project(gui.project)
    panel = gui.spatial_footprint_widget
    action = gui._view_actions[panel]
    gui.selection.set_network_id(first.id)
    assert not panel.isHidden() and action.isEnabled()
    gui.selection.set_network_id(brian2.id)
    assert panel.isHidden() and not action.isEnabled()
    # The user's choice is kept for the next network with a field of view.
    assert action.isChecked()
    gui.selection.set_network_id(None)
    assert panel.isHidden()
    gui.selection.set_network_id(first.id)
    assert not panel.isHidden()
    assert panel.source_label.text() == "Network A"
    action.trigger()
    assert panel.isHidden()
    gui.selection.set_network_id(brian2.id)
    gui.selection.set_network_id(first.id)
    assert panel.isHidden() and not action.isChecked()


def test_imported_imaging_selects_its_network_to_show_it(
    gui: ProjectWorkspace,
) -> None:
    brian2 = next(iter(gui.project.networks.values()), None) or add_brian2_network(
        gui.project
    )
    assert not isinstance(brian2, BiologicalNetwork)
    gui.update_project(gui.project)
    gui.selection.set_network_id(brian2.id)
    # As the segmentation and TIFF import handlers do.
    gui._apply_segmentation_import(_cellpose(3))
    gui._auto_show_widget(gui.spatial_footprint_widget)
    network = biological_network_ops.current_network(gui.project)
    assert network is not None and network is not brian2
    assert gui.selection.network_id == network.id
    assert not gui.spatial_footprint_widget.isHidden()


def test_an_ambiguous_biological_network_import_asks_which_biological_network(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _two_slices(gui)
    brian2 = add_brian2_network(gui.project)
    gui.update_project(gui.project)
    gui.selection.set_network_id(brian2.id)
    asked: list[Any] = []

    def ask(_parent, choices, current, what):
        asked.append((choices, what))
        return second.id

    monkeypatch.setattr(
        neuroseq.biological_network_views_controller,
        "ask_biological_network_target",
        ask,
    )
    assert gui.biological_network_views.choose_biological_network_for_import(
        "this segmentation"
    )
    assert asked[0][0] == [(first.id, "Network A"), (second.id, "Network B")]
    assert biological_network_ops.focused_network_id(gui.project) == second.id
    assert gui.selection.network_id == second.id

    gui.selection.set_network_id(brian2.id)
    monkeypatch.setattr(
        neuroseq.biological_network_views_controller,
        "ask_biological_network_target",
        lambda *a: NEW_BIOLOGICAL_NETWORK,
    )
    parents: list[Any] = []

    def get_text(parent, *a, **k):
        # The real dialog needs a widget as parent (or None).
        assert parent is None or isinstance(parent, QtWidgets.QWidget)
        parents.append(parent)
        return ("Network C", True)

    monkeypatch.setattr(
        "neuroseq.network_gui_registry.QtWidgets.QInputDialog.getText", get_text
    )
    assert gui.biological_network_views.choose_biological_network_for_import(
        "this recording"
    )
    new = gui.project.networks[
        biological_network_ops.focused_network_id(gui.project) or ""
    ]
    assert new.name == "Network C"
    assert parents == [gui]
    monkeypatch.setattr(
        neuroseq.biological_network_views_controller,
        "ask_biological_network_target",
        lambda *a: None,
    )
    gui.selection.set_network_id(brian2.id)
    assert not gui.biological_network_views.choose_biological_network_for_import(
        "this recording"
    )


def test_one_biological_network_needs_no_question(gui: ProjectWorkspace) -> None:
    project = Project()
    project.add_network(BiologicalNetwork(name="Only"))
    add_brian2_network(project)
    gui.update_project(project)
    assert gui.biological_network_views.choose_biological_network_for_import(
        "this segmentation"
    )
