from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner


class FakeGui:
    last_instance: FakeGui | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.filename = kwargs.get("filename", args[0] if args else None)
        self.shown = False
        FakeGui.last_instance = self

    def show(self) -> None:
        self.shown = True


class FakeQApplication:
    instances: list[FakeQApplication] = []

    def __init__(self, *args: Any) -> None:
        FakeQApplication.instances.append(self)
        self.window_icon: Any = None
        self.quit_called = False
        self.exec_called = False

    def exec(self) -> None:
        self.exec_called = True

    def quit(self) -> None:
        self.quit_called = True

    def processEvents(self) -> None:
        pass

    def setWindowIcon(self, icon: Any) -> None:
        self.window_icon = icon


class FakeSplash:
    def __init__(self) -> None:
        self.closed = False
        self.finished_with: Any | None = None

    def hide(self) -> None:
        pass

    def show(self) -> None:
        pass

    def finish(self, gui: Any) -> None:
        self.finished_with = gui

    def close(self) -> None:
        self.closed = True


class FakeGuiSettings:
    def __init__(self) -> None:
        self.theme = "retro"


class FakeStartupDialog:
    """Stands in for the real StartupDialog: accepts immediately with a
    fixed filename chosen, unless a test overrides its class attributes."""

    accepts: bool = True
    chosen_filename: str | None = "/fake/chosen_project.nseq"
    chosen_project: Any | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.chosen_filename = type(self).chosen_filename
        self.chosen_project = type(self).chosen_project

    def exec(self) -> bool:
        return type(self).accepts


@pytest.fixture()
def loading_splash(monkeypatch: pytest.MonkeyPatch) -> FakeSplash:
    splash = FakeSplash()
    monkeypatch.setattr("neuroseq.__main__._show_loading_splash", lambda app: splash)
    return splash


@pytest.fixture()
def cli_runner_fake_gui(
    monkeypatch: pytest.MonkeyPatch, loading_splash: FakeSplash
) -> CliRunner:
    FakeGui.last_instance = None
    FakeStartupDialog.accepts = True
    FakeStartupDialog.chosen_filename = "/fake/chosen_project.nseq"
    FakeStartupDialog.chosen_project = None
    monkeypatch.setattr("neuroseq.gui.Gui", FakeGui)
    monkeypatch.setattr("qtpy.QtWidgets.QApplication", FakeQApplication)
    monkeypatch.setattr("neuroseq.gui_settings.GuiSettings", FakeGuiSettings)
    monkeypatch.setattr("neuroseq.startup_dialog.StartupDialog", FakeStartupDialog)
    monkeypatch.setattr("neuroseq.theme.apply_app_theme", lambda *a, **k: None)
    monkeypatch.setattr(
        "neuroseq.__main__._install_interrupt_handlers", lambda app: None
    )
    return CliRunner()


class FakeTimerSignal:
    def __init__(self) -> None:
        self.callback: Any | None = None

    def connect(self, callback: Any) -> None:
        self.callback = callback


class FakeTimer:
    def __init__(self, parent: Any) -> None:
        self.parent = parent
        self.interval: int | None = None
        self.started = False
        self.timeout = FakeTimerSignal()

    def setInterval(self, interval: int) -> None:
        self.interval = interval

    def start(self) -> None:
        self.started = True


class FakeSignalModule:
    SIGINT = 2
    SIGTERM = 15

    def __init__(self) -> None:
        self.handlers: dict[int, Any] = {}

    def signal(self, signum: int, handler: Any) -> None:
        self.handlers[signum] = handler


def test_startup_paints_before_scientific_imports_and_defers_workspace() -> None:
    # A fresh interpreter matters: conftest has already imported the full GUI.
    script = """
import sys
from neuroseq import __main__ as entry

assert 'numpy' not in sys.modules
show_splash = entry._show_loading_splash
apps = []

def cancel_welcome(self):
    assert 'neuroseq.gui' not in sys.modules
    assert 'fastplotlib' not in sys.modules
    return False

def check_splash(app):
    assert 'brian2' not in sys.modules
    assert 'matplotlib' not in sys.modules
    splash = show_splash(app)
    assert splash.isVisible()
    # Keep a reference so we can check cleanup after cancelling the welcome.
    app.loading_splash = splash
    apps.append(app)

    # The welcome screen must not import project/model assembly or plots.
    from neuroseq import startup_dialog
    assert 'neuroseq.project' not in sys.modules
    assert 'neuroseq.gui' not in sys.modules
    assert 'fastplotlib' not in sys.modules
    startup_dialog.StartupDialog.exec = cancel_welcome
    return splash

entry._show_loading_splash = check_splash
entry.main.main(args=[], standalone_mode=False)

assert not apps[0].loading_splash.isVisible()
assert 'neuroseq.gui' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
