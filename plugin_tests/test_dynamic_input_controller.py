import numpy as np
from brian2_universal_neuroseq_plugin.examples import default_project
from qtpy import QtWidgets

from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.stimulation.dynamic_input.rheobase_dialog import RheobaseDialog
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.stimulation.stim_editor import StimEditor
from neuroseq.visualization_support.constrained_pan_zoom_controller import (
    ConstrainedPanZoomController,
)


def _two_array_project() -> Project:
    project = Project()
    for name in ("a", "b"):
        project.add_stim_array(
            StimArray(name, StimType.Excitation, np.zeros((50, 2)), "nS", 0.001)
        )
    return project


def _editor(qtbot, project: Project) -> StimEditor:
    editor = StimEditor(ConstrainedPanZoomController(), None, QtWidgets.QToolBar())
    qtbot.addWidget(editor)
    editor.set_project(project, stim_to_select="b")
    return editor


def test_workspace_refresh_keeps_running_routine_and_spares_new_project(
    qtbot,
) -> None:
    """Data Manager deletes, imports and model edits refresh the same project
    and must not end a running routine; replacing the project ends it before
    the editor switches, so its trim never reaches the new project's array."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.update_project(default_project())
    controller = gui.dynamic_input_controller
    controller._show_routine_dialog("_rheobase_dialog", RheobaseDialog)
    dialog = controller._rheobase_dialog
    assert dialog is not None
    dialog._running = True

    gui.update_project(gui.project)

    assert controller._rheobase_dialog is dialog
    assert dialog._running

    new_project = default_project()
    lengths = {
        name: stim.values.shape[0] for name, stim in new_project.stim_arrays.items()
    }
    gui.update_project(new_project)

    assert controller._rheobase_dialog is None
    assert {
        name: stim.values.shape[0] for name, stim in new_project.stim_arrays.items()
    } == lengths
    assert gui.stim_editor.selection.lock_reason("input") is None
    gui._close_confirmed = True
    gui.close()
