from __future__ import annotations

from pathlib import Path
from types import MethodType
from typing import Any

import brian2 as b2
import numpy as np
import pytest
from brian2_universal_neuroseq_plugin.adapter import require_brian2_network
from brian2_universal_neuroseq_plugin.examples import default_project
from brian2_universal_neuroseq_plugin.model_editor import EditableSynapseTree
from brian2_universal_neuroseq_plugin.model_editor import ModelEditorDialog
from numpy.testing import assert_allclose
from pytest import MonkeyPatch
from pytest import approx
from pytestqt.qtbot import QtBot
from qtpy import QtCore
from qtpy import QtWidgets

import neuroseq
import neuroseq.devices.syscon2.gui.panel as syscon2_panel_module
import neuroseq.run_controller
import neuroseq.stimulation.stim
import neuroseq.stimulation.stim_editor
from neuroseq.data import Experiment
from neuroseq.data import InputData
from neuroseq.data import InputSegment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.gui import Gui
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.project_workspace import ToolbarProgressWidget
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.segmentation import Segmentation
from neuroseq.stimulation.dynamic_input.dynamic_input_controller import (
    DynamicInputController,
)
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _wait_for_brian2_simulation(qtbot: QtBot, gui: ProjectWorkspace) -> None:
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)


def _settings_page(gui: ProjectWorkspace, title: str) -> tuple[Any, Any]:
    """Open Settings… on ``title`` (exec shows it in tests)."""
    dialog = gui.open_settings(title)
    return dialog, dialog.page_widgets[title]


def test_plot_ram_limits_are_set_in_the_settings_dialog(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    refreshed: list[bool] = []
    gui._update_data = lambda **_kwargs: refreshed.append(True)  # type: ignore[method-assign]
    dialog, general = _settings_page(gui, "General")
    general.spn_trace_ram.setValue(512)
    assert gui.settings.max_ram_trace_plot_matrix == 512
    brian2 = dialog.page_widgets["Brian2 model"]
    brian2.spn_synapse_ram.setValue(0)
    assert gui.settings.max_ram_synapse_plot_matrix == 0
    assert brian2.spn_synapse_ram.text() == "no limit"
    dialog.accept()
    assert refreshed  # the shown data follows the new limits


def _find_action(menu: QtWidgets.QMenu, text: str) -> QtWidgets.QAction:
    return next(a for a in menu.actions() if a.text().replace("&", "") == text)


def _make_gui_cellpose_result(
    mapping: dict[int, int] | None = None,
) -> Segmentation:
    segmentation = np.array(
        [
            [0, 0, 1],
            [0, 2, 2],
            [-1, -1, -1],
        ],
        dtype=np.int32,
    )
    return Segmentation(
        image_path=Path("cellpose.png"),
        label_image=segmentation,
        overlay_image=np.zeros((3, 3, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        roi_ids=np.array([0, 1, 2], dtype=np.int32),
        stimulus_to_roi=mapping,
    )


def _add_detach_panel_test_data(
    gui: ProjectWorkspace,
) -> tuple[TraceData, SpikeData, SynapseData]:
    trace_data = TraceData(
        name="trace",
        traces=np.arange(12, dtype=np.float32).reshape(3, 4),
        indices=np.arange(3, dtype=np.uint32),
        units="mV",
        dt=0.001,
    )
    spike_data = SpikeData(
        name="spikes",
        spike_indices=np.array([0, 1, 2], dtype=np.uint32),
        spike_times=np.array([0.001, 0.002, 0.003], dtype=np.float32),
    )
    synapse_data = SynapseData(
        name="synapses",
        values=np.arange(18, dtype=np.float32).reshape(3, 3, 2),
        timestamps=np.array([0.0, 0.001], dtype=np.float32),
    )
    project = Project()
    project.project_section = "Section"
    project.project_name = "Project"
    project.add_experiment(
        Experiment(
            name="Experiment",
            duration=0.004,
            timepoints=[],
            data=[trace_data, spike_data, synapse_data],
        )
    )
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _make_gui_cellpose_result()
    )
    gui.update_project(project)
    gui.selection.set_trace("Experiment :: trace")
    gui._apply_trace_selection("Experiment :: trace")
    gui.selection.set_spike("Experiment :: spikes")
    gui._apply_spike_selection("Experiment :: spikes")
    gui.selection.set_synapse("Experiment :: synapses")
    gui.set_synapse("Experiment :: synapses")
    gui.selection.set_any_data("Experiment :: trace [trace]")
    gui.console_widget.input.history = ["project"]
    gui.console_widget.output.setPlainText(">>> project\n<Project>")
    return trace_data, spike_data, synapse_data


def test_closing_the_main_window_closes_static_input_designer(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.update_project(default_project())
    gui.static_input_controller.open_pattern_designer()
    dialog = gui.static_input_controller._pattern_dialog
    assert dialog is not None
    assert dialog.isVisible()

    gui._close_confirmed = True
    gui.close()

    assert not dialog.isVisible()
    assert gui.static_input_controller._pattern_dialog is None


def test_replacing_the_project_discards_static_input_designer(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.update_project(default_project())
    gui.static_input_controller.open_pattern_designer()
    dialog = gui.static_input_controller._pattern_dialog
    assert dialog is not None

    gui.update_project(default_project())

    assert not dialog.isVisible()
    assert gui.static_input_controller._pattern_dialog is None
    gui._close_confirmed = True


def test_closing_the_main_window_closes_dynamic_input_routine_dialogs(
    qtbot: QtBot,
) -> None:
    """The routine dialogs (and their own plot/heatmap popups) are created
    without a Qt parent - see DynamicInputController._show_routine_dialog's docstring -
    so closing the main window would otherwise leave them open as orphaned
    windows: findChildren() never finds them, since they were never made
    Qt children of the main window in the first place."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.update_project(default_project())

    gui.dynamic_input_controller.open_dynamic_input_designer()
    selector = gui.dynamic_input_controller._routine_selector_dialog
    assert selector is not None
    selector.cmb_routine.setCurrentText(DynamicInputController.RHEOBASE_ROUTINE)
    selector._on_continue()
    dialog = gui.dynamic_input_controller._rheobase_dialog
    assert dialog is not None
    assert dialog.isVisible()

    gui._close_confirmed = True
    gui.close()

    assert not dialog.isVisible()
    assert gui.dynamic_input_controller._rheobase_dialog is None


def _make_timed_project(n_timepoints: int, dt: float = 0.01) -> Project:
    project = Project()
    traces = TraceData(
        name="trace",
        traces=np.zeros((2, n_timepoints), dtype=np.float32),
        indices=np.arange(2, dtype=np.uint32),
        units="mV",
        dt=dt,
    )
    project.add_experiment(
        Experiment(
            name="exp",
            duration=n_timepoints * dt,
            timepoints=[],
            data=[traces],
        )
    )
    return project


def _delivered(values: np.ndarray, name: str = "stim") -> InputData:
    """An input delivered on 3 neurons from t = 0 (one run)."""
    return InputData(
        name,
        "nS",
        0.001,
        (0, 1, 2),
        [InputSegment(0.0, np.asarray(values, np.float32), "run1", name)],
    )


def _stim_trace_overlay_project(
    delivered: np.ndarray | None = None,
) -> tuple[Project, TraceData]:
    """A design array and a data group whose traces came with the input
    ``delivered`` (zeros by default)."""
    project = Project()
    project.add_stim_array(
        StimArray(
            "stim",
            StimType.Excitation,
            np.zeros((10, 3), dtype=np.float32),
            "mV",
            0.001,
        )
    )
    trace_data = TraceData(
        name="traces",
        traces=np.zeros((3, 10), dtype=np.float32),
        indices=np.arange(3, dtype=np.uint32),
        units="mV",
        dt=0.001,
    )
    values = np.zeros((10, 3), np.float32) if delivered is None else delivered
    project.add_experiment(
        Experiment(
            name="Experiment",
            duration=0.01,
            timepoints=[0.01],
            data=[trace_data, _delivered(values)],
        )
    )
    return project, trace_data


def _overlay_values(widget) -> np.ndarray:
    assert widget._stim_overlay_graphic is not None
    return np.asarray(widget._stim_overlay_graphic.data.value)


def _all_data_trace_overlay_gui(qtbot: QtBot) -> tuple[ProjectWorkspace, Project]:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    delivered = np.zeros((10, 3), np.float32)
    delivered[2:4, 1] = 3.0
    project, _ = _stim_trace_overlay_project(delivered)
    gui.update_project(project)
    gui._apply_trace_selection("Experiment :: traces")
    gui.selection.set_any_data("Experiment :: traces [trace]")
    gui._view_actions[gui.data_widget].trigger()  # show the All data panel
    assert gui.data_widget.trace_widget.n_neurons == 3
    return gui, project


def test_gui_simulate_and_playback(
    monkeypatch: MonkeyPatch, qtbot: QtBot, test_project: Project, tmp_config_dir
) -> None:
    gui = ProjectWorkspace()
    gui.load_project(test_project)
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    assert gui.heatmap_widget.idx == 0
    # The run bar shows the active network\'s clock (no "Continue" wording).
    assert gui.run_bar.state.clock_head_s == 0
    assert gui.run_bar.action_run.text() == "Run"
    simulation_time_s = 0.2
    # mock getText to return the desired simulation time
    monkeypatch.setattr(
        neuroseq.run_controller,
        "ask_run_duration",
        lambda *a, **k: (simulation_time_s, False),
    )
    simulation_time_ms = simulation_time_s * 1000
    gui.run_controller.run_for()
    _wait_for_brian2_simulation(qtbot, gui)
    assert len(gui.selection.options(gui.project, "synapse")) == 1
    assert gui.selection.options(gui.project, "synapse")[0] == "Brian2 model :: Ce / we"
    assert len(gui.selection.options(gui.project, "trace")) == 1
    assert gui.selection.options(gui.project, "trace")[0] == "Brian2 model :: P / v"
    assert len(gui.selection.options(gui.project, "spike")) == 1
    assert gui.selection.options(gui.project, "spike")[0] == "Brian2 model :: P"
    assert gui.heatmap_widget.data is not None
    assert gui.heatmap_widget.timestamps is not None
    n_timesteps = gui.heatmap_widget.timestamps.size
    gui.time_slider.toggle_pause()
    qtbot.waitUntil(lambda: gui.heatmap_widget.idx > 0, timeout=WAIT_TIMEOUT_MS)
    # pause and then continue playback
    gui.time_slider.toggle_pause()
    gui.time_slider.toggle_pause()
    qtbot.waitUntil(
        lambda: gui.heatmap_widget.idx == n_timesteps - 1,
        timeout=WAIT_TIMEOUT_MS,
    )
    assert gui.run_bar.state.clock_head_s > 0
    assert gui.run_bar.lbl_clock.text().startswith("clock ")
    assert gui.trace_widget.timeline is not None
    assert gui.stim_editor.stim_widget.timeline.t == approx(simulation_time_ms, rel=2)
    assert gui.trace_widget.timeline.t == approx(simulation_time_ms, rel=2)
    assert gui.spike_widget.timeline.t == approx(simulation_time_ms, rel=2)
    assert gui.heatmap_widget.idx == n_timesteps - 1
    gui.time_slider.skip_to_start()
    assert gui.stim_editor.stim_widget.timeline.t == approx(0, rel=2)
    assert gui.trace_widget.timeline.t == approx(0, rel=2)
    assert gui.spike_widget.timeline.t == approx(0, rel=2)
    assert gui.heatmap_widget.idx == 0
    gui.time_slider.skip_to_end()
    assert gui.stim_editor.stim_widget.timeline.t == approx(simulation_time_ms, rel=2)
    assert gui.trace_widget.timeline.t == approx(simulation_time_ms, rel=2)
    assert gui.spike_widget.timeline.t == approx(simulation_time_ms, rel=2)
    assert gui.heatmap_widget.idx == n_timesteps - 1
    gui.time_slider.stop()
    assert gui.stim_editor.stim_widget.timeline.t == approx(0, rel=2)
    assert gui.trace_widget.timeline.t == approx(0, rel=2)
    assert gui.spike_widget.timeline.t == approx(0, rel=2)
    assert gui.heatmap_widget.idx == 0


class _MainThreadCancelTrigger(QtCore.QObject):
    """Relay ``BackgroundIOWorker.progress`` (emitted on the worker thread)
    into a ``canceled`` emission that runs on the main thread, the way a
    real Cancel-button click would.

    Connecting the worker's cross-thread signal straight to a plain lambda
    (as this test used to) runs that lambda - and therefore its
    ``progress_dialog.canceled.emit()`` call, and everything ``_on_cancel``
    does in response, including direct QWidget mutations - on whichever
    thread emits ``progress``. Qt's AutoConnection can only auto-queue a
    cross-thread call onto a *QObject* receiver's own thread; a bare
    function/lambda has no thread affinity for it to detect, so PyQt just
    runs it synchronously, in-thread, instead. A bound method of a QObject
    living on the main thread (this class) gives AutoConnection something
    to detect, so it correctly queues the call onto the main thread instead
    - avoiding a background-thread QWidget mutation that is undefined
    behaviour in Qt and has been observed to hang/crash intermittently on
    macOS CI specifically (never reproduced on Linux, which tends to
    tolerate the violation silently)."""

    def __init__(self, progress_dialog: ToolbarProgressWidget) -> None:
        super().__init__()
        self._progress_dialog = progress_dialog

    @QtCore.Slot(int)
    def trigger(self, _value: int) -> None:
        self._progress_dialog.canceled.emit()


def test_gui_simulate_and_cancel(
    monkeypatch: MonkeyPatch, qtbot: QtBot, test_project: Project
) -> None:
    gui = ProjectWorkspace()
    gui.load_project(test_project)
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    monkeypatch.setattr(
        neuroseq.run_controller, "ask_run_duration", lambda *a, **k: (1.0, False)
    )

    gui.run_controller.run_for()
    assert gui._background_job.worker is not None
    # cancel simulation on first progress update
    cancel_trigger = _MainThreadCancelTrigger(gui.progress_dialog)
    gui._background_job.worker.progress.connect(cancel_trigger.trigger)

    _wait_for_brian2_simulation(qtbot, gui)

    assert require_brian2_network(gui.project).model.cancel_requested is True
    assert gui._background_job.worker is None
    # isHidden() (this widget's own state) is the reliable signal that
    # cancel()/hide() worked - see the comment in
    # test_simulation_progress_is_embedded_in_view_toolbar for why
    # isVisible() isn't asserted here.
    assert gui.progress_dialog.isHidden()
    assert QtWidgets.QApplication.overrideCursor() is None


def test_file_menu_shortcuts_are_disabled_during_a_running_io_task(
    qtbot: QtBot, test_project: Project
) -> None:
    """Regression test for #556: ``_set_io_actions_enabled`` used to only
    disable the File menu/toolbar/tab bar *containers*.  Disabling a QMenu
    or QToolBar greys it out and blocks mouse clicks, but each QAction it
    holds keeps its own ``enabled`` flag - so a Qt.WindowShortcut such as
    Ctrl+N/Ctrl+O/Ctrl+E kept firing even while the File menu looked
    disabled, letting a user open/switch tabs while a Brian2 simulation
    (or any other IO task) was still running for the previously active
    tab."""
    gui = ProjectWorkspace()
    gui.load_project(test_project)
    qtbot.addWidget(gui)

    actions = gui._iter_menu_actions(gui.menu_file)
    assert any(a.shortcut().toString() == "Ctrl+N" for a in actions)
    assert all(a.isEnabled() for a in actions)

    gui._set_io_actions_enabled(False)
    assert gui.menu_file.isEnabled() is False
    assert all(not a.isEnabled() for a in gui._iter_menu_actions(gui.menu_file))

    gui._set_io_actions_enabled(True)
    assert gui.menu_file.isEnabled() is True
    assert all(a.isEnabled() for a in gui._iter_menu_actions(gui.menu_file))

    # The Network and Data menus and the Project tree change the project
    # too: blocked during IO, then back to what they were.
    network_actions = gui._iter_menu_actions(gui.menu_network)
    before = [a.isEnabled() for a in network_actions]
    some = network_actions[0]
    some.setEnabled(False)  # disabled for its own reason
    before[0] = False
    gui._set_io_actions_enabled(False)
    assert not any(a.isEnabled() for a in network_actions)
    assert not any(a.isEnabled() for a in gui._iter_menu_actions(gui.menu_data))
    assert not gui.project_tree.isEnabled()
    assert not gui.menu_network.isEnabled()  # cannot open: no aboutToShow refresh
    gui._set_io_actions_enabled(True)
    assert [a.isEnabled() for a in network_actions] == before
    assert gui.project_tree.isEnabled()

    # Dynamic menu entries rebuilt while gated do not break the restore.
    gui._set_io_actions_enabled(False)
    add_menu = next(
        a.menu() for a in gui.menu_network.actions() if a.menu() is not None
    )
    add_menu.clear()  # deletes the gated QActions
    gui._set_io_actions_enabled(True)
    assert gui.menu_network.isEnabled() and gui.project_tree.isEnabled()


def test_brian2_simulation_finish_updates_only_its_workspace(
    monkeypatch: MonkeyPatch,
    qtbot: QtBot,
    test_project: Project,
) -> None:
    gui = Gui(test_project)
    qtbot.addWidget(gui)
    workspace = gui.active_workspace
    monkeypatch.setattr(
        neuroseq.run_controller, "ask_run_duration", lambda *a, **k: (0.2, False)
    )
    workspace.run_controller.run_for()
    other = gui._add_workspace(default_project())
    _wait_for_brian2_simulation(qtbot, workspace)
    assert float(require_brian2_network(test_project).model.network.t) > 0
    assert len(workspace.selection.options(workspace.project, "trace")) > 0
    assert gui.active_workspace is other
    assert len(other.selection.options(other.project, "trace")) == 0
    test_project.dirty = False


def test_simulation_progress_is_embedded_in_view_toolbar(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.show()
    qtbot.waitUntil(gui.isVisible, timeout=WAIT_TIMEOUT_MS)

    assert gui.progress_dialog.parentWidget() is gui.toolbar_view
    assert isinstance(gui.progress_dialog.progress_bar, QtWidgets.QProgressBar)
    assert not isinstance(gui.progress_dialog, QtWidgets.QDialog)
    assert gui.progress_dialog.progress_bar.width() == 100
    assert gui.progress_dialog.cancel_button.width() == 58
    layout = gui.progress_dialog.layout()
    assert layout is not None
    assert layout.itemAt(0).widget() is gui.progress_dialog.progress_bar
    assert layout.itemAt(1).widget() is gui.progress_dialog.cancel_button
    assert layout.itemAt(2).widget() is gui.progress_dialog.label

    gui.progress_dialog.setLabelText("Simulating Brian2...")
    gui.progress_dialog.setCancelButtonText("Cancel")
    gui.progress_dialog.setValue(42)
    gui.progress_dialog.show()
    # show() is deferred under the offscreen QPA plugin used in tests, so
    # wait for it to actually land before asserting on it.
    qtbot.waitUntil(gui.progress_dialog.isVisible, timeout=WAIT_TIMEOUT_MS)

    assert gui.progress_dialog.isVisible()
    assert gui.progress_dialog.value() == 42
    assert gui.progress_dialog.cancel_button.isVisible()

    gui.progress_dialog.reset()
    # isHidden() (this widget's own state) is the reliable signal that
    # reset()/hide() worked. isVisible() also asks whether every ancestor is
    # visible, and for a widget embedded via QWidgetAction in a QToolBar that
    # composite state can lag isHidden() under the offscreen QPA plugin used
    # in tests - not something reset() controls, so it isn't asserted here.
    assert gui.progress_dialog.isHidden()


def test_gui_new(tmp_path: Path, monkeypatch: MonkeyPatch, qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    project = default_project()
    # GUI loads default model if no model file is provided:
    assert (
        require_brian2_network(gui.project).model.parameters.keys()
        == require_brian2_network(project).model.parameters.keys()
    )
    assert (
        require_brian2_network(gui.project).model.neurongroups.keys()
        == require_brian2_network(project).model.neurongroups.keys()
    )
    assert (
        require_brian2_network(gui.project).model.synapses.keys()
        == require_brian2_network(project).model.synapses.keys()
    )
    assert (
        require_brian2_network(gui.project).model.monitors.keys()
        == require_brian2_network(project).model.monitors.keys()
    )
    # File -> New also loads the default model:
    gui.btn_new_clicked()
    assert (
        require_brian2_network(gui.project).model.parameters.keys()
        == require_brian2_network(project).model.parameters.keys()
    )
    assert (
        require_brian2_network(gui.project).model.neurongroups.keys()
        == require_brian2_network(project).model.neurongroups.keys()
    )
    assert (
        require_brian2_network(gui.project).model.synapses.keys()
        == require_brian2_network(project).model.synapses.keys()
    )
    assert (
        require_brian2_network(gui.project).model.monitors.keys()
        == require_brian2_network(project).model.monitors.keys()
    )


def test_gui_open(
    monkeypatch: MonkeyPatch, qtbot: QtBot, tmp_path: Path, test_project: Project
) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    project = test_project
    project_path = tmp_path / "model.nseq"
    project.save(
        project_path,
        SaveLoadOptions(
            include_stim_arrays=True,
            include_model=True,
            include_simulation_data=False,
            include_experimental_data=False,
        ),
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *args: (f"{project_path}", True),
    )
    gui.btn_open_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert require_brian2_network(gui.project).model.parameters is not None
    assert list(require_brian2_network(gui.project).model.parameters.keys()) == list(
        require_brian2_network(project).model.parameters.keys()
    )
    assert list(require_brian2_network(gui.project).model.neurongroups.keys()) == list(
        require_brian2_network(project).model.neurongroups.keys()
    )
    assert list(require_brian2_network(gui.project).model.synapses.keys()) == list(
        require_brian2_network(project).model.synapses.keys()
    )
    assert list(require_brian2_network(gui.project).model.monitors.keys()) == list(
        require_brian2_network(project).model.monitors.keys()
    )


def test_gui_open_adds_to_recent_projects(
    monkeypatch: MonkeyPatch, qtbot: QtBot, tmp_path: Path, test_project: Project
) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    project_path = tmp_path / "model.nseq"
    test_project.save(
        project_path,
        SaveLoadOptions(
            include_stim_arrays=True,
            include_model=True,
            include_simulation_data=False,
            include_experimental_data=False,
        ),
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *args: (f"{project_path}", True),
    )
    gui.btn_open_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert gui.settings.recent_projects[0] == str(project_path.resolve())


def test_gui_save_adds_to_recent_projects(
    tmp_path: Path, monkeypatch: MonkeyPatch, qtbot: QtBot, project_ornstein: Project
) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    gui.update_project(project_ornstein)
    filename_without_extension = tmp_path / "saved"
    filename = filename_without_extension.with_suffix(".nseq")
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *args: (f"{filename_without_extension}", True),
    )
    gui.btn_save_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert gui.settings.recent_projects[0] == str(filename.resolve())


class MockSaveLoadOptionsDialog:
    options = SaveLoadOptions(
        include_stim_arrays=True,
        include_model=True,
        include_simulation_data=True,
        include_experimental_data=True,
    )

    def __init__(self, *args, **kwargs) -> None:
        pass

    def exec(self) -> bool:
        return True


def test_gui_save(
    tmp_path: Path, monkeypatch: MonkeyPatch, qtbot: QtBot, project_ornstein: Project
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    gui.update_project(project_ornstein)
    filename_without_extension = tmp_path / "test"
    # the gui will add the .nseq extension automatically
    filename = filename_without_extension.with_suffix(".nseq")
    assert not filename.exists()

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("save options dialog should not be shown")

    monkeypatch.setattr(
        neuroseq.project_workspace, "SaveLoadOptionsDialog", _fail_if_called
    )
    # mock getSaveFileName to return the desired filename
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *args: (f"{filename_without_extension}", True),
    )
    gui.btn_save_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)
    assert filename.exists()
    assert gui.project.filepath == filename
    assert str(filename) in gui.windowTitle()
    loaded_model = Project(filename)
    assert loaded_model.filepath == gui.project.filepath
    assert (
        require_brian2_network(project_ornstein).model.neurongroups.keys()
        == require_brian2_network(loaded_model).model.neurongroups.keys()
    )
    assert (
        require_brian2_network(project_ornstein).model.synapses.keys()
        == require_brian2_network(loaded_model).model.synapses.keys()
    )
    assert (
        require_brian2_network(project_ornstein).model.monitors.keys()
        == require_brian2_network(loaded_model).model.monitors.keys()
    )


def test_gui_save_quick_save_skips_dialogs_when_filepath_set(
    tmp_path: Path, monkeypatch: MonkeyPatch, qtbot: QtBot, project_ornstein: Project
) -> None:
    """Once a project has a file path, plain Save (Ctrl+S) writes straight
    back to it without showing the options or file-picker dialogs."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    gui.update_project(project_ornstein)

    filename = tmp_path / "existing.nseq"
    gui.project.save(filename, SaveLoadOptions(True, True, True, True))
    gui.project.filepath = filename
    assert filename.exists()

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("dialog should not be shown for a quick save")

    monkeypatch.setattr(
        neuroseq.project_workspace, "SaveLoadOptionsDialog", _fail_if_called
    )
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", _fail_if_called)

    gui.btn_save_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)
    assert gui.project.filepath == filename


def test_gui_save_as_uses_all_options_without_options_dialog(
    tmp_path: Path, monkeypatch: MonkeyPatch, qtbot: QtBot, project_ornstein: Project
) -> None:
    """Save As prompts for a destination and includes every project component."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    gui.update_project(project_ornstein)

    original_filename = tmp_path / "existing.nseq"
    gui.project.save(original_filename, SaveLoadOptions(True, True, True, True))
    gui.project.filepath = original_filename

    new_filename_without_extension = tmp_path / "saved_as"
    new_filename = new_filename_without_extension.with_suffix(".nseq")
    assert not new_filename.exists()

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("save options dialog should not be shown")

    monkeypatch.setattr(
        neuroseq.project_workspace, "SaveLoadOptionsDialog", _fail_if_called
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *args: (f"{new_filename_without_extension}", True),
    )

    gui.btn_save_as_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)
    assert new_filename.exists()
    assert gui.project.filepath == new_filename
    # the original file must be untouched by the Save As
    assert original_filename.exists()


def test_gui_import(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    qtbot: QtBot,
    project_ornstein: Project,
    test_project: Project,
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    # create a nseq file to import from
    project = test_project
    model_path = tmp_path / "model.nseq"
    project.save(
        model_path,
        SaveLoadOptions(
            include_stim_arrays=True,
            include_model=True,
            include_simulation_data=False,
            include_experimental_data=False,
        ),
    )
    gui.update_project(project_ornstein)
    # mock getOpenFileName to return the desired filename
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *args: (f"{model_path}", True),
    )
    MockSaveLoadOptionsDialog.options.include_stim_arrays = True
    MockSaveLoadOptionsDialog.options.include_model = False
    MockSaveLoadOptionsDialog.options.include_simulation_data = False
    MockSaveLoadOptionsDialog.options.include_experimental_data = False
    monkeypatch.setattr(
        neuroseq.project_workspace,
        "SaveLoadOptionsDialog",
        MockSaveLoadOptionsDialog,
    )
    gui.btn_import_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)
    # b2model is not modified
    assert (
        require_brian2_network(project_ornstein).model.neurongroups.keys()
        == require_brian2_network(gui.project).model.neurongroups.keys()
    )
    assert (
        require_brian2_network(project_ornstein).model.synapses.keys()
        == require_brian2_network(gui.project).model.synapses.keys()
    )
    assert (
        require_brian2_network(project_ornstein).model.monitors.keys()
        == require_brian2_network(gui.project).model.monitors.keys()
    )
    # but stim arrays are imported
    assert gui.project.stim_arrays.keys() == project.stim_arrays.keys()


def _bind_import_helpers(fake_gui: Any) -> Any:
    """Give a SimpleNamespace GUI double the real import-completion helpers."""
    if not hasattr(fake_gui, "import_folders"):
        fake_gui.import_folders = None
    fake_gui._complete_import = MethodType(ProjectWorkspace._complete_import, fake_gui)
    fake_gui.complete_stimulus_import = MethodType(
        ProjectWorkspace.complete_stimulus_import, fake_gui
    )
    return fake_gui


class _RemapFakeGui:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.last_segmentation_import: Segmentation | None = None

    def update_limits(self) -> None:
        pass


def _cellpose_result_with_mapping(
    mapping: dict[int, int] | None,
) -> Segmentation:
    return Segmentation(
        image_path=Path("dummy.png"),
        label_image=np.zeros((2, 2), dtype=np.int32),
        overlay_image=np.zeros((2, 2, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        stimulus_to_roi=mapping,
    )


def test_gui_checkpoints(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    qtbot: QtBot,
    project_ornstein: Project,
    qmessagebox_calls: list,
) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    # The run bar shows the active network\'s clock (no "Continue" wording).
    assert gui.run_bar.state.clock_head_s == 0
    assert gui.run_bar.action_run.text() == "Run"
    assert len(qmessagebox_calls) == 0
    gui.run_controller.restore_checkpoint()
    assert len(qmessagebox_calls) == 1
    assert qmessagebox_calls[0]["name"] == "information"
    assert "no checkpoints" in qmessagebox_calls[0]["title"].lower()
    # create a checkpoint - mock getItem to return the desired checkpoint name
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getItem", lambda *args, **kwargs: ("test", True)
    )
    gui.update_project(project_ornstein)
    gui.run_controller.store_checkpoint()
    assert "test" in require_brian2_network(gui.project).model.checkpoints
    # simulate
    simulation_time = 0.1
    monkeypatch.setattr(
        neuroseq.run_controller,
        "ask_run_duration",
        lambda *a, **k: (simulation_time, False),
    )
    gui.run_controller.run_for()
    _wait_for_brian2_simulation(qtbot, gui)
    assert gui.run_bar.state.clock_head_s > 0
    assert gui.run_bar.lbl_clock.text().startswith("clock ")
    assert require_brian2_network(gui.project).model.network["M"].t[-1] == approx(
        simulation_time, rel=1e-2
    )
    # restore checkpoint, keeping a copy of the results it will overwrite
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *args, **kwargs: QtWidgets.QMessageBox.StandardButton.Yes,
    )
    gui.run_controller.restore_checkpoint()
    assert "Brian2 model (before restore)" in gui.project.experiments
    # The run bar shows the active network\'s clock (no "Continue" wording).
    assert gui.run_bar.state.clock_head_s == 0
    assert gui.run_bar.action_run.text() == "Run"
    assert len(require_brian2_network(gui.project).model.network["M"].t) == 0


def test_gui_edit_stim_with_console(qtbot: QtBot, project_ornstein: Project) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    n_neurons = 20
    n_timestamps = 100
    dt = 10 * b2.ms
    stim = np.zeros((n_timestamps, n_neurons))
    assert project_ornstein.stim_arrays == {}
    project_ornstein.add_stim_array(
        StimArray("stim", StimType.Excitation, stim, "mV", dt)
    )
    gui.update_project(project_ornstein)
    stim_editor = gui.stim_editor
    stim_console = gui.console_widget
    assert stim_editor.stims_dict is not None
    # set all stimuli to 1: StimWidget and model stimuli updated
    stim_console.input.setText("project.stim_arrays['stim'].values[:,:] = 1")
    qtbot.keyPress(stim_console.input, QtCore.Qt.Key.Key_Enter)
    stim[:, :] = 1
    assert_allclose(gui.project.stim_arrays["stim"].values, stim)
    assert stim_editor.stim_widget.n_neurons == n_neurons
    # assign random valid stim array with different shape, StimWidget and model updated
    stim_console.input.setText(
        "project.stim_arrays['stim'].values = np.random.rand(127, 83)"
    )
    qtbot.keyPress(stim_console.input, QtCore.Qt.Key.Key_Enter)
    assert gui.project.stim_arrays["stim"].values.shape == (127, 83)
    assert stim_editor.stim_widget.n_neurons == 83


def test_gui_synapse_ram_limit(
    monkeypatch: MonkeyPatch,
    qtbot: QtBot,
    qmessagebox_calls: list,
    tmp_config_dir,
    test_project: Project,
) -> None:
    gui = ProjectWorkspace()
    gui.load_project(test_project)
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    assert gui.heatmap_widget.idx == 0
    simulation_time = 0.1
    # mock getText to return the desired simulation time
    monkeypatch.setattr(
        neuroseq.run_controller,
        "ask_run_duration",
        lambda *a, **k: (simulation_time, False),
    )
    gui.run_controller.run_for()
    _wait_for_brian2_simulation(qtbot, gui)
    assert gui.heatmap_widget.data is not None
    assert gui.heatmap_widget.timestamps is not None
    n_timesteps = gui.heatmap_widget.timestamps.size
    assert n_timesteps == 1000
    for limit_mb, expected in ((1, 334), (2, 500), (0, 1000)):  # 0: no limit
        dialog, page = _settings_page(gui, "Brian2 model")
        page.spn_synapse_ram.setValue(limit_mb)
        dialog.accept()
        assert gui.heatmap_widget.timestamps.size == expected


def test_gui_brian2_backend(
    monkeypatch: MonkeyPatch, qtbot: QtBot, tmp_config_dir
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    assert b2.prefs.codegen.target == "numpy"
    dialog, page = _settings_page(gui, "Brian2 model")
    page.cmb_backend.activated.emit(page.cmb_backend.findText("cython"))
    assert b2.prefs.codegen.target == "cython"
    page.cmb_backend.activated.emit(page.cmb_backend.findText("numpy"))
    assert b2.prefs.codegen.target == "numpy"
    dialog.accept()
    # it also opens if the stored value is somehow invalid
    gui.settings.plugin_settings = {"brian2": {"codegen_target": "invalid"}}
    dialog, page = _settings_page(gui, "Brian2 model")
    page.cmb_backend.activated.emit(page.cmb_backend.findText("numpy"))
    assert b2.prefs.codegen.target == "numpy"
    dialog.accept()


def test_a_run_never_pads_the_design(
    monkeypatch: MonkeyPatch,
    qtbot: QtBot,
    tmp_config_dir,
) -> None:
    """A run past the protocol gets no input after it; the input designer's
    array keeps its own length (there is no padding setting any more)."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    _dialog, general = _settings_page(gui, "General")
    assert not hasattr(general, "spn_padding")
    rows = gui.stim_editor.stim_widget.n_timestamps
    protocol = gui.project.protocol_duration_seconds()
    monkeypatch.setattr(
        neuroseq.run_controller,
        "ask_run_duration",
        lambda *a, **k: (protocol + 0.1, False),
    )
    gui.run_controller.run_for()
    _wait_for_brian2_simulation(qtbot, gui)
    assert gui.stim_editor.stim_widget.n_timestamps == rows
    assert gui.heatmap_widget.timestamps is not None
    assert gui.heatmap_widget.timestamps[-1] == approx(protocol + 0.1, rel=0.05)


def test_gui_restore_settings_on_restart(
    monkeypatch: MonkeyPatch, qtbot: QtBot, tmp_config_dir
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    # change all settings
    dialog, brian2 = _settings_page(gui, "Brian2 model")
    brian2.cmb_backend.activated.emit(brian2.cmb_backend.findText("cython"))
    brian2.spn_synapse_ram.setValue(512)
    dialog.accept()
    assert b2.prefs.codegen.target == "cython"
    assert gui.settings.max_ram_synapse_plot_matrix == 512

    # close gui and reopen to check if settings were saved and reloaded correctly
    gui.close()

    gui2 = ProjectWorkspace()
    qtbot.addWidget(gui2)
    with qtbot.waitExposed(gui2, timeout=WAIT_TIMEOUT_MS):
        gui2.show()
    assert b2.prefs.codegen.target == "cython"
    assert gui2.settings.max_ram_synapse_plot_matrix == 512


def test_gui_playback_speed(
    monkeypatch: MonkeyPatch,
    qtbot: QtBot,
    qmessagebox_calls: list,
    test_project: Project,
) -> None:
    gui = ProjectWorkspace()
    gui.load_project(test_project)
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    assert gui.time_slider.relative_playback_speed == pytest.approx(0.25)
    # mock getItem to return the desired playback speed
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *args: ("2.6743", True)
    )
    gui.btn_playback_speed_clicked()
    assert gui.time_slider.relative_playback_speed == pytest.approx(2.6743)
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *args: ("0.1234", True)
    )
    gui.btn_playback_speed_clicked()
    assert gui.time_slider.relative_playback_speed == pytest.approx(0.1234)
    # pressing cancel should not change the playback speed
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *args: ("1.0", False))
    gui.btn_playback_speed_clicked()
    assert gui.time_slider.relative_playback_speed == pytest.approx(0.1234)
    # invalid input should show an error message and not change the playback speed
    assert len(qmessagebox_calls) == 0
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *args: ("0.0", True))
    gui.btn_playback_speed_clicked()
    assert gui.time_slider.relative_playback_speed == pytest.approx(0.1234)
    assert len(qmessagebox_calls) == 1
    assert qmessagebox_calls[0]["name"] == "critical"
    assert "invalid input" in qmessagebox_calls[0]["title"].lower()


class MockAddExperimentDataDialog:
    append_to_experiment = False
    network_choice = None

    def __init__(self, *args, **kwargs) -> None:
        pass

    def exec(self) -> bool:
        return True


def test_integration_modeleditor_delete_restore(
    qtbot: QtBot, qmessagebox_calls: list, test_project: Project
) -> None:
    gui = ProjectWorkspace()
    gui.load_project(test_project)
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()

    gui.btn_edit_clicked()

    modeleditor = gui.findChild(ModelEditorDialog)

    qtbot.addWidget(modeleditor)
    qtbot.waitUntil(modeleditor.isVisible, timeout=WAIT_TIMEOUT_MS)

    assert require_brian2_network(gui.project).model is not modeleditor.b2model

    # find synapse tree
    synapsetree = modeleditor.findChild(EditableSynapseTree)

    assert "Ce" in modeleditor.b2model.synapses

    # delete Ce synapse by triggering the remove signal
    ce_synapse_element = synapsetree.findItems(
        "Ce",
        QtCore.Qt.MatchFlag.MatchExactly | QtCore.Qt.MatchFlag.MatchRecursive,
        0,
    )[0]

    with qtbot.waitSignal(
        ce_synapse_element.param.sigRemoved, raising=True, timeout=WAIT_TIMEOUT_MS
    ):
        ce_synapse_element.param.remove()

    # assert Ce is gone from the model in the model editor, but still in the GUI model
    assert "Ce" not in modeleditor.b2model.synapses
    assert "Ce" in require_brian2_network(gui.project).model.synapses

    # accept: the rebuild now succeeds by pruning the monitor / initial
    # condition that depended on the deleted Ce synapse (this previously raised
    # a "model rebuilding error" and forced a cancel).
    qtbot.mouseClick(
        modeleditor.button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok),
        QtCore.Qt.MouseButton.LeftButton,
    )
    qtbot.waitUntil(lambda: not modeleditor.isVisible(), timeout=WAIT_TIMEOUT_MS)

    # no error dialog was shown
    assert len(qmessagebox_calls) == 0

    # the edited model rebuilt without Ce (and its orphaned dependents), and the
    # network assembled cleanly
    edited = modeleditor.b2model
    assert "Ce" not in edited.synapses
    assert "Ce" not in edited.initials
    assert not any(m.get("source") == "Ce" for m in edited.monitors.values())
    assert "Ce" not in [obj.name for obj in edited.network.objects]


def test_warn_if_cellpose_model_mismatch(qmessagebox_calls: list) -> None:
    project = default_project()  # model has 10 neurons

    class _FakeGui:
        def __init__(self, project: Project) -> None:
            self.project = project

    fake = _FakeGui(project)

    def _cellpose_with(n_cells: int) -> Segmentation:
        return Segmentation(
            image_path=Path("dummy.png"),
            label_image=np.zeros((2, 2), dtype=np.int32),
            overlay_image=np.zeros((2, 2, 3), dtype=np.uint8),
            trace_data=None,
            spike_data=None,
            roi_ids=np.arange(n_cells, dtype=np.int32),
            stimulus_to_roi=None,
        )

    # no cellpose data -> no warning
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", None
    )
    ProjectWorkspace._warn_if_segmentation_model_mismatch(fake)  # type: ignore[arg-type]
    assert len(qmessagebox_calls) == 0

    # matching counts (10 cells, 10 neurons) -> no warning
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_with(10)
    )
    ProjectWorkspace._warn_if_segmentation_model_mismatch(fake)  # type: ignore[arg-type]
    assert len(qmessagebox_calls) == 0

    # mismatch (25 cells vs 10 neurons) -> warning
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_with(25)
    )
    ProjectWorkspace._warn_if_segmentation_model_mismatch(fake)  # type: ignore[arg-type]
    assert len(qmessagebox_calls) == 1
    assert qmessagebox_calls[0]["name"] == "warning"
    assert "mismatch" in qmessagebox_calls[0]["title"].lower()
    assert "10" in qmessagebox_calls[0]["text"]
    assert "25" in qmessagebox_calls[0]["text"]

    # 25 segmented ROIs but a mapping that picks 10 of them as neurons -> the
    # neuron count is the mapping's size, so no warning
    mapped = _cellpose_with(25)
    mapped.stimulus_to_roi = {i: i for i in range(10)}
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", mapped
    )
    ProjectWorkspace._warn_if_segmentation_model_mismatch(fake)  # type: ignore[arg-type]
    assert len(qmessagebox_calls) == 1


def test_gui_export_dialog_opens_on_the_current_input_array(
    monkeypatch: MonkeyPatch, qtbot: QtBot, test_project: Project
) -> None:
    """#588: the stimulation export dialog preselects the input array open
    in the editor, not the first one created."""
    test_project.add_stim_array(
        StimArray(
            "second_stim",
            StimType.Excitation,
            np.zeros((100, 3), dtype=np.float32),
            "nS",
            0.001,
        )
    )
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.load_project(test_project)
    gui.stim_editor.selection.set_input("second_stim")
    opened: list[str] = []

    class RecordingDialog(syscon2_panel_module.StimulationGeneratorDialog):
        def exec(self) -> int:
            opened.append(self.stim_combo.currentText())
            return 0

    monkeypatch.setattr(
        syscon2_panel_module, "StimulationGeneratorDialog", RecordingDialog
    )

    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getItem", lambda *args, **kwargs: ("SysCon2", True)
    )
    gui.btn_export_light_stimulus_clicked()

    assert opened == ["second_stim"]


def test_import_keeps_a_running_routine_settings_and_selected_stim(qtbot, monkeypatch):
    from neuroseq.devices.syscon2.export_service import SysconExportSettings
    from neuroseq.stimulation.dynamic_input.rheobase_dialog import RheobaseDialog

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    project = default_project()
    gui.update_project(project)
    # Use a second array to detect an accidental reset to the first one on import.
    original = next(iter(project.stim_arrays.values()))
    selected = StimArray(
        "probe_array",
        original.stim_type,
        np.zeros_like(original.values),
        original.units,
        original.dt,
    )
    project.add_stim_array(selected)
    gui.stim_editor.set_project(project, stim_to_select=selected.name)
    dialog = RheobaseDialog(gui.stim_editor)
    gui.dynamic_input_controller._rheobase_dialog = dialog
    dialog._running = True
    dialog._awaiting_simulation = True
    settings = SysconExportSettings(config_text="config")
    gui.device_tools["syscon2"].tool._export_settings = settings
    monkeypatch.setattr(
        neuroseq.project_workspace,
        "AddExperimentDataDialog",
        MockAddExperimentDataDialog,
    )
    recording = Experiment("new_recording", 1.0, [], [SpikeData("spikes", [0], [0.2])])

    gui._append_experimental_data(recording)

    assert "new_recording" in project.experiments
    assert gui.dynamic_input_controller._rheobase_dialog is dialog
    assert dialog._running and dialog._awaiting_simulation
    assert gui.device_tools["syscon2"].tool.export_settings is settings
    assert gui.stim_editor.current_stim_modifier.stim_array is selected
    gui.update_project(default_project())
    assert gui.dynamic_input_controller._rheobase_dialog is None
    assert gui.device_tools["syscon2"].tool.export_settings is None
    gui._close_confirmed = True


def test_main_menu_export_uses_stored_folder_and_settings(qtbot, monkeypatch, tmp_path):
    """The menu SysCon2 export opens the same generator as the panel's "Export with settings…":
    last-used folder, remembered settings and target power, and it stores
    the chosen folder for next time."""
    from neuroseq.devices.syscon2.export_service import SysconExportSettings

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.load_project(default_project())
    panel = gui.device_tools["syscon2"].tool
    stored = tmp_path / "stored"
    chosen = tmp_path / "chosen"
    panel._settings.set_plugin_setting("syscon2", "export_directory", str(stored))
    settings = SysconExportSettings(config_text="config", target_power_mw=12.0)
    panel._show_export_settings(settings)
    seen: dict[str, object] = {}

    class RecordingDialog(syscon2_panel_module.StimulationGeneratorDialog):
        def apply_settings(self, applied):
            seen["settings"] = applied

        def exec(self):
            seen["folder"] = self.output_folder
            seen["power"] = self.target_power_spin.value()
            self.output_folder = chosen
            return 0

    monkeypatch.setattr(
        syscon2_panel_module, "StimulationGeneratorDialog", RecordingDialog
    )
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getItem", lambda *args, **kwargs: ("SysCon2", True)
    )

    gui.btn_export_light_stimulus_clicked()

    assert seen == {"settings": settings, "folder": stored, "power": 12.0}
    assert panel._settings.plugin_setting("syscon2", "export_directory") == str(chosen)
    gui._close_confirmed = True


def _gui_chip(project, continuity=None):
    """A fake spiking network standing in for a neuromorphic chip (refactor 09)."""
    from neuroseq.core.capabilities import StateContinuity
    from tests.fake_network import FakeNetwork
    from tests.fake_network import spiking_capabilities
    from tests.fake_network import threshold_readout

    network = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(continuity or StateContinuity.EPISODIC),
        readout_factory=threshold_readout(0.5),
    )
    project.add_network(network)
    return network


def _routine_inputs(project, network) -> list:
    """The inputs stored in the network's routine data groups."""
    return [
        d
        for name, group in project.experiments.items()
        if group.network_id == network.id and "rheobase" in name
        for d in group.data
        if isinstance(d, InputData)
    ]


def test_hardware_rheobase_stores_its_probes_as_delivered_input(qtbot):
    """A routine's probes are delivered on their own: the design array is
    never written, and each probe is stored (in the network's units) with
    the routine's data."""
    from neuroseq.stimulation.dynamic_input.rheobase_dialog import RheobaseDialog

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    project = default_project()
    gui.update_project(project)
    design = gui.stim_editor.current_stim_modifier.stim_array.values.copy()
    from neuroseq.core.capabilities import StateContinuity

    # A chip keeping its state: each probe runs from its clock, after the last.
    network = _gui_chip(project, StateContinuity.CONTINUOUS)
    # Routines run on the active network (UI phase 07).
    project.set_active_network(network.id)
    dialog = RheobaseDialog(gui.stim_editor)
    qtbot.addWidget(dialog)
    dialog.refresh()
    assert dialog.runs_on.label.text() == "Chip (fake)"
    dialog.cmb_sweeping_strategy.setCurrentText(
        dialog.FIXED_DURATION_VARYING_AMPLITUDE_STRATEGY
    )
    dialog.spn_repeats.setValue(1)
    dialog.spn_tolerance.setValue(0.3)
    dialog.start()
    for _ in range(20):
        if not dialog._running:
            break
        network.complete()
    assert not dialog._running
    np.testing.assert_array_equal(
        gui.stim_editor.current_stim_modifier.stim_array.values, design
    )
    (delivered,) = _routine_inputs(project, network)
    assert len(delivered.segments) == len(dialog._samples)
    # One pulse per probe on the probed neuron, one after the other.
    pulses = np.flatnonzero(np.diff((delivered.dense()[:, 0] > 0).astype(int)) == 1)
    assert len(pulses) == len(dialog._samples)
    project.dirty = False


def test_hardware_rheobase_stores_no_probe_that_was_never_delivered(qtbot):
    from neuroseq.stimulation.dynamic_input.rheobase_dialog import RheobaseDialog

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    project = default_project()
    gui.update_project(project)
    design = gui.stim_editor.current_stim_modifier.stim_array.values.copy()
    network = _gui_chip(project)
    # Routines run on the active network (UI phase 07).
    project.set_active_network(network.id)
    dialog = RheobaseDialog(gui.stim_editor)
    qtbot.addWidget(dialog)
    dialog.refresh()
    assert dialog.runs_on.label.text() == "Chip (fake)"
    dialog.start()
    dialog.stop()  # before the network ran the first probe
    np.testing.assert_array_equal(
        gui.stim_editor.current_stim_modifier.stim_array.values, design
    )
    assert _routine_inputs(project, network) == []
    project.dirty = False


def test_refused_hardware_rheobase_leaves_the_design(qtbot):
    from neuroseq.stimulation.dynamic_input.rheobase_dialog import RheobaseDialog

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    project = default_project()
    gui.update_project(project)
    before = gui.stim_editor.current_stim_modifier.stim_array.values.copy()
    assert np.any(before)
    network = _gui_chip(project)
    # Routines run on the active network (UI phase 07).
    project.set_active_network(network.id)
    dialog = RheobaseDialog(gui.stim_editor)
    qtbot.addWidget(dialog)
    dialog.refresh()
    assert dialog.runs_on.label.text() == "Chip (fake)"
    dialog.spn_min_amplitude.setValue(0.0)  # refused: a probe needs amplitude > 0
    dialog.start()
    assert not dialog._running
    np.testing.assert_array_equal(
        gui.stim_editor.current_stim_modifier.stim_array.values, before
    )
    project.dirty = False


def _open_getting_started_from_file(qtbot, tmp_path, monkeypatch) -> ProjectWorkspace:
    """A saved project with an input array and a Cellpose segmentation,
    opened in a shown workspace, as a collaborator does before importing."""
    from brian2_universal_neuroseq_plugin.examples.networks.getting_started_project import (
        getting_started_project,
    )

    path = tmp_path / "project.nseq"
    getting_started_project().save(path, SaveLoadOptions(True, True, True, True))
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    gui.load_project(Project(path), new_tab=False)
    monkeypatch.setattr(
        neuroseq.project_workspace,
        "AddExperimentDataDialog",
        MockAddExperimentDataDialog,
    )
    return gui


def _calcium_recording(project: Project) -> Experiment:
    n_cells = biological_network_ops.segmentation_cell_count(project)
    traces = np.random.default_rng(0).random((n_cells, 300))
    return Experiment(
        "calcium",
        10.0,
        [],
        [
            TraceData("dff", traces, np.arange(n_cells, dtype=np.uint32), "", 1 / 30),
            SpikeData(
                "spikes", np.array([0, 1], dtype=np.uint32), np.array([0.5, 1.0])
            ),
        ],
    )


def _import_patch_clamp(gui, tmp_path, monkeypatch, *, pxp_then_escape: bool):
    """Import a patch-clamp recording as a new data group "patch": a CSV file
    (the dialog accepts itself) or one wave of a .pxp session that the user
    then dismisses with Escape, which rejects the dialog."""
    import neuroseq.importers.patch_clamp_data_output_import_dialog as module
    from neuroseq.importers.importer_patch_clamp_data import IgorPxpLoadReport
    from neuroseq.importers.importer_patch_clamp_data import IgorWave

    values = np.linspace(-70, 20, 2000)
    if pxp_then_escape:
        path = tmp_path / "recording.pxp"
        path.write_bytes(b"fake")
        wave = IgorWave("vm", values, 1e-4, "mV", "s", "ibw")
        monkeypatch.setattr(module, "is_pxp_file", lambda _: True)
        monkeypatch.setattr(
            module,
            "load_igor_pxp_file",
            lambda _: IgorPxpLoadReport(waves={"root/vm": wave}, skipped=[]),
        )
    else:
        path = tmp_path / "patch.csv"
        path.write_text("vm\n" + "\n".join(str(v) for v in values))

    def run(dialog):
        dialog._load_file(str(path))
        dialog.new_experiment_name_edit.setText("patch")
        if pxp_then_escape:
            dialog.pxp_wave_list.setCurrentRow(0)
        dialog._import_file()
        if pxp_then_escape:
            assert not dialog.result()  # the session keeps the dialog open
            dialog.reject()
        return dialog.result()

    monkeypatch.setattr(module.PatchClampDataOutputImportDialog, "exec", run)
    gui.btn_import_patch_clamp_output_clicked()


def _assert_inputs_and_data_shown(gui: ProjectWorkspace, *groups: str) -> None:
    editor = gui.stim_editor
    assert gui.selection.options(gui.project, "input") == ["stimulus"]
    assert gui.selection.input == "stimulus"
    assert editor.stim_widget.graphic is not None
    traces = gui.selection.options(gui.project, "trace")
    for group in groups:
        assert any(label.startswith(f"{group} ::") for label in traces), traces
