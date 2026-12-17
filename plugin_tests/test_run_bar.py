"""The run bar (UI phase 02): RunBarState (Qt-free) and the RunBar widget."""

from __future__ import annotations

import pytest
from brian2_universal_neuroseq_plugin.adapter import add_brian2_network
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.data import InputData
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.run_bar_state import BUSY
from neuroseq.run_bar_state import RunBarState
from neuroseq.substrates.biological_network.adapter import biological_network
from neuroseq.workspace_menus import refresh_network_actions
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout
from tests.test_biological_network_adapter import _pulse_project
from tests.wait_timeout import WAIT_TIMEOUT_MS

# RunBarState ------------------------------------------------------------------


def test_brian2_is_checkpointable_and_offers_no_mode_choice() -> None:
    project = Project()
    network = add_brian2_network(project)
    state = RunBarState.from_project(project)
    assert state.network_id == network.id and state.can_run
    assert state.checkpointable
    assert state.modes == () and state.mode == ExecutionMode.DIRECT
    assert state.clock_text == "clock 0 s"
    busy = RunBarState.from_project(project, busy=True)
    assert not busy.can_run and busy.why_not == BUSY


def test_set_execution_mode_is_saved_and_refused_for_single_mode_networks(
    tmp_path,
) -> None:
    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    project.dirty = False
    project.set_execution_mode(network.id, "direct")
    assert network.execution_mode == "direct" and project.dirty
    brian2 = add_brian2_network(project)
    with pytest.raises(ValueError):
        project.set_execution_mode(brian2.id, "handoff")


# RunBar in the workspace ------------------------------------------------------
@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def test_run_on_a_fake_network_runs_the_whole_protocol(
    qtbot: QtBot, gui: ProjectWorkspace, test_project: Project
) -> None:
    gui.update_project(test_project)
    fake = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=threshold_readout(0.5),
    )
    gui.project.add_network(fake)
    gui.project.set_active_network(fake.id)
    gui.update_project(gui.project)
    assert gui.run_bar.action_run.isEnabled()
    gui.run_bar.action_run.trigger()  # no duration asked
    qtbot.waitUntil(lambda: len(fake.submitted) == 1, timeout=WAIT_TIMEOUT_MS)
    window = fake.submitted[0].request.window_s
    assert window[1] - window[0] == pytest.approx(
        gui.project.protocol_duration_seconds()
    )
    # From the network's clock, delivering the protocol from its start.
    assert block_request_span(fake) == (
        0.0,
        pytest.approx(gui.project.protocol_duration_seconds()),
    )


def _all_texts(menu: QtWidgets.QMenu) -> list[str]:
    texts = []
    for action in menu.actions():
        texts.append(action.text().replace("&", ""))
        if action.menu() is not None:
            texts.extend(_all_texts(action.menu()))
    return texts


def test_no_visible_simulation_wording_where_any_network_is_meant(
    gui: ProjectWorkspace,
) -> None:
    texts = [
        t
        for menu in (
            gui.menu_file,
            gui.menu_network,
            gui.menu_run,
            gui.menu_data,
            gui.menu_routines,
        )
        for t in _all_texts(menu)
    ]
    texts += [a.text() for a in gui.run_bar.actions()]
    texts += [a.text() for a in gui.toolbar_file.actions()]
    from neuroseq.example_projects import example_projects

    titles = {name for section in example_projects.values() for name in section}
    assert not [t for t in texts if "simulat" in t.lower() and t not in titles]
    # Brian2-only places may keep it (its Settings page).
    assert _all_texts(gui.menu_settings)[0] == "Settings…"
    dialog = gui.open_settings("Brian2 model")
    form = dialog.page_widgets["Brian2 model"].layout()
    assert (
        form.itemAt(0, form.ItemRole.LabelRole).widget().text() == "Simulation backend"
    )
    dialog.accept()


def test_checkpoint_actions_follow_the_capabilities(gui: ProjectWorkspace) -> None:
    gui.update_project(Project())
    refresh_network_actions(gui)
    assert not gui.action_store_checkpoint.isEnabled()
    add_brian2_network(gui.project)
    refresh_network_actions(gui)
    assert gui.action_store_checkpoint.isEnabled()
    assert gui.action_restore_checkpoint.isEnabled()


def test_the_brian2_python_model_example_runs(qtbot: QtBot) -> None:
    from brian2_universal_neuroseq_plugin.examples import brian2_python_model_project

    from neuroseq.core.runs import RunStatus

    project = brian2_python_model_project()
    network = project.active_network()
    assert network is not None and network.substrate == "python_model"
    block = project.compile_run(network.id, 0.05)
    assert block.report.ok, block.report.summary()
    handle = project.submit_block(block)
    qtbot.waitUntil(
        lambda: handle.status not in (RunStatus.PENDING, RunStatus.RUNNING),
        timeout=WAIT_TIMEOUT_MS * 4,
    )
    group = project.experiments[project.session_group_name(network.id)]
    assert {d.name for d in group.data if not isinstance(d, InputData)} == {
        "trace_example",
        "spike_example",
        "heatmap_example",
    }
    # The run stored what it delivered next to its data.
    assert {d.name for d in group.data if isinstance(d, InputData)} == {"stimulus"}


def block_request_span(network: FakeNetwork) -> tuple[float, float]:
    return tuple(network.submitted[0].request.protocol_span_s)  # type: ignore[return-value]
