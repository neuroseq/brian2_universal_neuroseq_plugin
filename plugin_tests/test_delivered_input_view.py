"""The data view's Delivered input lane, the input designer's own time axis,
Run for… with repeat and Run selection (handoff delivered_input)."""

from __future__ import annotations

import numpy as np
import pytest
from brian2_universal_neuroseq_plugin.adapter import require_brian2_network
from brian2_universal_neuroseq_plugin.examples.networks.default_project import (
    default_project,
)
from pytestqt.qtbot import QtBot

from neuroseq.core.capabilities import StateContinuity
from neuroseq.data import InputData
from neuroseq.project_workspace import ProjectWorkspace
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout
from tests.wait_timeout import WAIT_TIMEOUT_MS


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def _chip(gui: ProjectWorkspace, *, auto_complete: bool) -> FakeNetwork:
    network = FakeNetwork(
        n_neurons=10,
        name="Chip",
        capabilities=spiking_capabilities(StateContinuity.CONTINUOUS),
        auto_complete=auto_complete,
        readout_factory=threshold_readout(0.5),
    )
    gui.project.add_network(network)
    gui.project.set_active_network(network.id)
    gui.update_project(gui.project)
    return network


def test_a_run_stores_its_input_and_the_lane_shows_it(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    gui.update_project(default_project())
    network = require_brian2_network(gui.project)
    gui.run_controller.run_on_network(0.05)
    qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS)
    qtbot.waitUntil(
        lambda: gui.delivered_input_widget.input is not None, timeout=WAIT_TIMEOUT_MS
    )
    group = gui.project.experiments[gui.project.session_group_name(network.id)]
    (stored,) = [d for d in group.data if isinstance(d, InputData)]
    lane = gui.delivered_input_widget
    assert lane.input is stored
    assert lane.group == group.name
    assert "'stimulus'" in lane.label.text() and "1 run(s)" in lane.label.text()
    # The design's first 50 ms, in the network's units (1 a.u. = 1 here).
    np.testing.assert_allclose(
        stored.dense()[:, :10], gui.project.stim_arrays["stimulus"].values[:50]
    )
    # The traces overlay what the network received.
    gui.trace_widget.set_stim_overlay_enabled(True)
    overlay = gui.trace_widget._stim_overlay_array
    assert overlay is not None and overlay.values.shape[0] == 50
