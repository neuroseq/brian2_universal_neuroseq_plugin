from __future__ import annotations

from typing import Any

import numpy as np
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

import neuroseq
import neuroseq.stimulation.stim
import neuroseq.stimulation.stim_editor
from neuroseq.project import Project
from neuroseq.stimulation.stim import DrawStim
from neuroseq.stimulation.stim import DrawStimType
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim_editor import StimEditor
from neuroseq.stimulation.stim_pad_dialog import StimPadDialog
from neuroseq.visualization_support.constrained_pan_zoom_controller import (
    ConstrainedPanZoomController,
)
from neuroseq.workspace_selection import WorkspaceSelection
from tests.wait_timeout import WAIT_TIMEOUT_MS


class MockStimIntensityDialog:
    draw_stim = DrawStim(DrawStimType.Constant, 1.0, 1.0)
    draw_stim_length = 1
    # Set by __init__ each time the dialog is constructed, so a test can
    # assert what choose_stim_intensity() passed in without keeping a
    # reference to the (never-stored) dialog instance itself.
    received_draw_stim_length: int | None = None
    received_dt_seconds: float | None = None

    def __init__(
        self,
        draw_stim,
        stim_units,
        stim_type,
        draw_stim_length,
        dt_seconds,
        parent=None,
    ):
        MockStimIntensityDialog.received_draw_stim_length = draw_stim_length
        MockStimIntensityDialog.received_dt_seconds = dt_seconds

    def exec(self) -> bool:
        return True


def _make_ramp_editor(qtbot: QtBot) -> tuple[StimEditor, Project]:
    project = Project()
    project.stim_arrays = {
        "a": StimArray(
            "a",
            neuroseq.stimulation.stim.StimType.Excitation,
            np.zeros((200, 4)),
            "mV",
            0.001,
        )
    }
    workspace_selection = WorkspaceSelection()
    toolbar = QtWidgets.QToolBar()
    controller = ConstrainedPanZoomController()
    stim_editor = StimEditor(controller, workspace_selection, toolbar)
    qtbot.addWidget(stim_editor)
    stim_editor.show()
    qtbot.waitUntil(lambda: stim_editor.isVisible(), timeout=WAIT_TIMEOUT_MS)
    stim_editor.set_project(project)
    stim_editor.draw_stim = DrawStim(DrawStimType.Linear, 0.0, 1.0)
    stim_editor.draw_stim_length = 4
    return stim_editor, project


def _answer_pad_dialog(
    monkeypatch: MonkeyPatch, text: str, *, to_end_time: bool = False
) -> list[StimPadDialog]:
    """Make the next Pad dialogs accept ``text`` in the chosen mode."""
    shown: list[StimPadDialog] = []

    def fake_exec(dialog: StimPadDialog) -> QtWidgets.QDialog.DialogCode:
        shown.append(dialog)
        (dialog.radio_end_time if to_end_time else dialog.radio_add).setChecked(True)
        (dialog.edit_end_time if to_end_time else dialog.edit_add).setText(text)
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(StimPadDialog, "exec", fake_exec)
    return shown


def _make_editor_for_project(qtbot: QtBot, project: Project) -> StimEditor:
    workspace_selection = WorkspaceSelection()
    toolbar = QtWidgets.QToolBar()
    controller = ConstrainedPanZoomController()
    stim_editor = StimEditor(controller, workspace_selection, toolbar)
    qtbot.addWidget(stim_editor)
    stim_editor.set_project(project)
    return stim_editor


def test_clear_stim_array_confirmation_parents_to_active_window(
    qtbot: QtBot, monkeypatch: MonkeyPatch
):
    """The confirmation must be parented to whichever window is actually
    active, not to the StimEditor itself: it is also shown from a routine
    dialog's "Clear input array" button, and those dialogs are deliberately
    created without a Qt parent (see DynamicInputController._show_routine_dialog's
    docstring) - a box parented to self would hand focus back to the main
    window once closed, leaving the parentless routine dialog behind it."""
    from brian2_universal_neuroseq_plugin.examples import default_project

    project = default_project()
    stim_editor = _make_editor_for_project(qtbot, project)
    fake_active_window = QtWidgets.QWidget()
    qtbot.addWidget(fake_active_window)
    monkeypatch.setattr(
        QtWidgets.QApplication, "activeWindow", lambda: fake_active_window
    )
    captured_parents = []

    def fake_question(parent, *args, **kwargs):
        captured_parents.append(parent)
        return QtWidgets.QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", fake_question)

    stim_editor.clear_stim_array()

    assert captured_parents == [fake_active_window]


def test_clear_stim_array_confirmation_falls_back_to_self(
    qtbot: QtBot, monkeypatch: MonkeyPatch
):
    from brian2_universal_neuroseq_plugin.examples import default_project

    project = default_project()
    stim_editor = _make_editor_for_project(qtbot, project)
    monkeypatch.setattr(QtWidgets.QApplication, "activeWindow", lambda: None)
    captured_parents = []

    def fake_question(parent, *args, **kwargs):
        captured_parents.append(parent)
        return QtWidgets.QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", fake_question)

    stim_editor.clear_stim_array()

    assert captured_parents == [stim_editor]


def _routine_combo_items(selector: Any) -> list[str]:
    return [
        selector.cmb_routine.itemText(i) for i in range(selector.cmb_routine.count())
    ]


def _pad_test_editor(qtbot: QtBot) -> tuple[StimEditor, Project]:
    project = Project()
    for name in ("a", "b"):
        project.add_stim_array(
            StimArray(
                name,
                neuroseq.stimulation.stim.StimType.Excitation,
                np.zeros((125, 1)),
                "mV",
                0.001,
            )
        )
    editor = StimEditor(ConstrainedPanZoomController(), None, QtWidgets.QToolBar())
    qtbot.addWidget(editor)
    editor.set_project(project, stim_to_select="a")
    return editor, project
