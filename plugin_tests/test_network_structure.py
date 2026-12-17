"""What a network is made of (UI phase 05): core contract, adapters, view."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.data import SynapseData
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.segmentation import Segmentation
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _registry() -> NeuronRegistry:
    return NeuronRegistry(
        [
            NeuronEntry(
                NeuronId(0),
                "a",
                NeuronLocator("roi", {"x": 1, "y": 2}),
                frozenset({"opsin+"}),
            ),
            NeuronEntry(NeuronId(1), "b", NeuronLocator("roi", {"x": 3, "y": 4})),
        ]
    )


def test_brian2_structure_has_groups_and_connectivity_after_a_run(qtbot: QtBot) -> None:
    from brian2_universal_neuroseq_plugin.examples import default_project

    from neuroseq.core.runs import RunStatus

    project = default_project()
    network = project.network_of_kind("brian2")
    assert network is not None
    structure = network.structure()
    assert {k: len(v) for k, v in structure.groups.items()} == {
        "P": 10,
        "Pe": 8,
        "Pi": 2,
    }
    assert structure.connectivity is not None
    assert structure.connectivity.static() is None  # not built yet: nothing invented
    assert structure.connectivity.over_time == "Cee / wee"
    handle = project.submit_block(project.compile_run(network.id, 0.02))
    qtbot.waitUntil(
        lambda: handle.status not in (RunStatus.PENDING, RunStatus.RUNNING),
        timeout=WAIT_TIMEOUT_MS * 4,
    )
    matrix = network.structure().connectivity.static()  # type: ignore[union-attr]
    assert matrix is not None and matrix.shape == (10, 10)
    assert np.count_nonzero(matrix) > 0


def _cellpose() -> Segmentation:
    segmentation = np.zeros((20, 20), np.int32)
    segmentation[2:6, 2:6] = 1
    segmentation[10:14, 12:16] = 2
    return Segmentation(
        Path("fov.png"),
        segmentation,
        np.zeros((20, 20, 3), np.uint8),
        None,
        None,
        np.array([1, 2], np.int32),
        None,
    )


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_brian2_connectivity_is_the_runs_synapse_data(
    gui: ProjectWorkspace, qtbot: QtBot
) -> None:
    from brian2_universal_neuroseq_plugin.examples import default_project

    gui.update_project(default_project())
    network = gui.project.network_of_kind("brian2")
    assert network is not None
    gui.run_controller.run_on_network(0.02, network.id)
    qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS * 4)
    gui.selection.set_network_id(network.id)
    view = gui.network_structure_view
    assert "Connectivity" in view.tab_titles()
    selected = gui.selection.data(gui.project, "synapse")
    assert isinstance(selected, SynapseData)
    # Same data as the heatmap showed before this view existed.
    np.testing.assert_array_equal(gui.heatmap_widget.data, selected.values.T)
    # Without a selected data set: the network's own weights over time.
    gui.selection.set_synapse(None)
    gui.data_views.show_network_structure()
    assert view.connectivity_source == "over_time"
    # The Heatmap view action still shows it (now in the structure view).
    gui._auto_show_widget(gui.heatmap_widget)
    assert view.tabs.currentWidget() is gui.heatmap_widget
    assert not view.isHidden()
