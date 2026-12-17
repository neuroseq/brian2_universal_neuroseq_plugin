from __future__ import annotations

import numpy as np
from brian2_universal_neuroseq_plugin.adapter import require_brian2_network
from pytestqt.qtbot import QtBot
from qtpy import QtCore

from neuroseq.console_widget import ConsoleWidget
from neuroseq.project import Project
from tests.wait_timeout import WAIT_TIMEOUT_MS


def test_console(qtbot: QtBot, test_project: Project) -> None:
    signals: list[bool] = []
    console = ConsoleWidget()
    qtbot.addWidget(console)
    console.show()
    qtbot.waitUntil(lambda: console.isVisible(), timeout=WAIT_TIMEOUT_MS)
    console.console_command_entered.connect(lambda: signals.append(True))
    assert "np" in console.namespace()
    assert "plt" in console.namespace()
    # brian2 and the model come with a project's Brian2 network
    assert "b2" not in console.namespace()
    assert console.namespace()["project"] is None
    # start with a valid project
    console.set_project(test_project)
    assert "np" in console.namespace()
    assert "b2" in console.namespace()
    assert console.namespace()["model"] is require_brian2_network(test_project).model
    assert console.namespace()["project"] is not None
    # define a new variable in the console namespace
    console.input.setText("x = 5")
    qtbot.keyPress(console.input, QtCore.Qt.Key.Key_Enter)
    assert console.namespace()["x"] == 5
    assert len(signals) == 1
    # modify a stim array in the project in a valid way
    target_a = np.ones((5, 20))
    console.input.setText("project.stim_arrays['stimulus'].values = np.ones((5,20))")
    qtbot.keyPress(console.input, QtCore.Qt.Key.Key_Enter)
    assert np.allclose(test_project.stim_arrays["stimulus"].values, target_a)
    assert len(signals) == 2


def _run_sequential_pulse_snippet(
    initial_shape: tuple[int, int], dt: float
) -> np.ndarray:
    """Mirror the snippet's logic against a fresh array — single-space
    snippet indentation isn't valid Python, so we transcribe it here."""
    sa = type("StimArray", (), {})()
    sa.values = np.zeros(initial_shape, dtype=np.float32)
    sa.dt = dt

    pulse_n = int(round(0.100 / sa.dt))
    gap_n = int(round(0.018 / sa.dt))
    n_neurons = sa.values.shape[1]
    total_n = n_neurons * (pulse_n + gap_n)
    amp = 1.0
    new_len = max(sa.values.shape[0], total_n)
    sa.values = np.zeros((new_len, n_neurons), dtype=sa.values.dtype)
    for i in range(n_neurons):
        t0 = i * (pulse_n + gap_n)
        sa.values[t0 : t0 + pulse_n, i] = amp
    return sa.values
