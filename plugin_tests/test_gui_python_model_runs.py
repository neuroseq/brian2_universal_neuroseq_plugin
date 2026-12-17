"""Running Python-model networks (external simulate functions) from the GUI.

Before the substrate refactor these ran through a dedicated worker and the
"add experiment data" dialog; now they use the same run path as Brian2
(ProjectWorkspace._run_on_network) and store results in the network's data
group.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import brian2_universal_neuroseq_plugin.gui.editing
import numpy as np
import pytest
from brian2_universal_neuroseq_plugin.adapter import require_brian2_network
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot

import neuroseq
import neuroseq.network_gui_registry
import neuroseq.run_controller
import neuroseq.substrates.python_model.gui.params_editor
from neuroseq.data import Experiment
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.substrates.python_model.adapter import add_python_model_network
from neuroseq.substrates.python_model.network import PythonModelNetwork
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _experiment(name: str, seconds: float) -> Experiment:
    n = max(2, round(seconds / 0.01))
    trace = TraceData("v", np.ones((1, n), np.float32), np.arange(1), "mV", 0.01)
    return Experiment(name, seconds, [0.0, seconds], [trace])


def _wire(gui: ProjectWorkspace, simulate) -> PythonModelNetwork:
    network = add_python_model_network(
        gui.project, "neuroseq:sinus_offset", activate=True
    )
    network.simulator, network.simulate_function = None, simulate
    return network


def _blocking(block: threading.Event, name: str, calls: list | None = None):
    def simulate(stims_dict, simulation_time, params, progress):
        if calls is not None:
            calls.append(1)
        progress(0.0)
        while not block.is_set():
            time.sleep(0.05)
            progress(0.0)
        return _experiment(name, simulation_time)

    return simulate


def _set_simulation_time(
    monkeypatch: MonkeyPatch, seconds: float, repeat: bool = False
) -> None:
    monkeypatch.setattr(
        neuroseq.run_controller,
        "ask_run_duration",
        lambda *a, **k: (seconds, repeat),
    )


def _wait_idle(qtbot: QtBot, gui: ProjectWorkspace) -> None:
    qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS)


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    try:
        widget.close()
    except RuntimeError:
        return
    qtbot.waitUntil(
        lambda: (
            widget._background_job.worker_thread is None
            or not widget._background_job.worker_thread.isRunning()
        ),
        timeout=WAIT_TIMEOUT_MS,
    )


# Dispatch ---------------------------------------------------------------------------


def test_run_on_runs_the_python_model_even_if_not_active(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch, test_project: Project
) -> None:
    gui.update_project(test_project)
    calls: list[float] = []

    def simulate(stims_dict, seconds, params=None):
        calls.append(seconds)
        return _experiment("x", seconds)

    network = _wire(gui, simulate)
    gui.project.set_active_network(require_brian2_network(gui.project).id)
    _set_simulation_time(monkeypatch, 0.2)
    gui.run_controller.run_for(network.id)  # Run ▸ Run on ▸ <model>
    _wait_idle(qtbot, gui)
    assert calls == [pytest.approx(0.2)]
    assert gui.project.session_group_name(network.id) in gui.project.experiments


# Editing and loading ---------------------------------------------------------------


def _choose_file(monkeypatch: MonkeyPatch, path: Path) -> None:
    monkeypatch.setattr(
        neuroseq.network_gui_registry.QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *a, **k: (str(path), "Python (*.py)"),
    )


# Background-job behaviour -------------------------------------------------------------


def test_brian2_edit_button_adds_or_replaces_the_model(
    gui: ProjectWorkspace, monkeypatch: MonkeyPatch
) -> None:
    class _Replacement:
        # Stand-in for the edited B2Model; btn_edit_clicked asks its size.
        def get_defined_neuron_count(self) -> int:
            return 0

    replacement = _Replacement()

    class _Dialog:
        def __init__(self, *args, **kwargs):
            self.b2model = replacement

        def exec(self) -> bool:
            return True

    monkeypatch.setattr(
        brian2_universal_neuroseq_plugin.gui.editing, "ModelEditorDialog", _Dialog
    )
    monkeypatch.setattr(gui, "update_project", lambda project: None)
    monkeypatch.setattr(gui.project, "update_limits", lambda: None)
    gui.btn_edit_clicked()
    assert require_brian2_network(gui.project).model is replacement
