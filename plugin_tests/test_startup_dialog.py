from __future__ import annotations

import io

from brian2_universal_neuroseq_plugin.adapter import require_brian2_network
from PIL import Image
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq import startup_dialog
from neuroseq.gui_settings import GuiSettings
from neuroseq.project import Project
from neuroseq.startup_dialog import StartupDialog


def _asymmetric_test_image_bytes() -> bytes:
    """An image already at ``_BRAIN_ICON_HEIGHT``, so ``scaledToHeight()`` is
    a no-op and mirroring can be tested via exact pixel equality, without
    smooth-resampling artifacts that could make mirror-then-scale and
    scale-then-mirror differ by a pixel or two for the real bundled art."""
    height = startup_dialog._BRAIN_ICON_HEIGHT
    image = Image.new("RGBA", (height * 2, height), (0, 0, 0, 0))
    image.putpixel((0, 0), (255, 0, 0, 255))
    image.putpixel((image.width - 1, 0), (0, 0, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_startup_dialog_new_project_button_creates_a_blank_project_with_5s_stim(
    qtbot: QtBot, tmp_config_dir
) -> None:
    dialog = StartupDialog(GuiSettings())
    qtbot.addWidget(dialog)

    dialog.btn_new.click()

    assert isinstance(dialog.chosen_project, Project)
    assert require_brian2_network(dialog.chosen_project).model.neurongroups == {}
    # #584: a blank 5 s input array to draw on straight away.
    assert list(dialog.chosen_project.stim_arrays) == ["stimulus"]
    stim = dialog.chosen_project.stim_arrays["stimulus"]
    assert stim.values.shape == (5000, 10)
    assert stim.dt == 0.001
    assert not stim.values.any()
    assert dialog.chosen_project.max_time_secs == 5.0
    assert not dialog.chosen_project.dirty
    assert dialog.chosen_filename is None
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
