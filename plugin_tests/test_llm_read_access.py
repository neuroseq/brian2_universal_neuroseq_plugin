from __future__ import annotations

import json
from pathlib import Path

import brian2 as b2
import numpy as np
from brian2_universal_neuroseq_plugin.adapter import add_brian2_network
from brian2_universal_neuroseq_plugin.adapter import require_brian2_network

from neuroseq.llm.read_access import PRIVATE_DATA_NOTICE
from neuroseq.llm.read_access import PRIVATE_PROJECT_SECTIONS
from neuroseq.llm.read_access import ReadAccess
from neuroseq.project import Project
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType


def test_project_reads_values_and_units_without_modifying_project():
    project = Project()
    add_brian2_network(project)
    require_brian2_network(project).model.parameters["voltage"] = 5 * b2.mV
    require_brian2_network(project).model.neurongroups["cells"] = {
        "equation": "dv/dt = -v / tau : volt"
    }
    values = np.arange(12, dtype=np.float32).reshape(4, 3)
    project.stim_arrays["input"] = StimArray(
        "input", StimType.Excitation, values, "mV", 0.001
    )
    reader = ReadAccess(project)

    def read(path, **kwargs):
        return json.loads(reader.execute({"kind": "project", "path": path, **kwargs}))

    assert "model" in read([])["keys"]
    assert (
        read(["model", "neurongroups", "cells", "equation"])["value"]
        == "dv/dt = -v / tau : volt"
    )
    voltage = read(["model", "parameters", "voltage"])
    assert voltage["values"] == [0.005]
    assert "units" in voltage
    page = read(["stim_arrays", "input", "values"], offset=4, limit=3)
    assert page["shape"] == [4, 3]
    assert page["values"] == [4, 5, 6]
    np.testing.assert_array_equal(project.stim_arrays["input"].values, values)
    assert "error" in read(["__dict__"])


class ScriptedBackend:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def stream_chat(self, messages, **kwargs):
        self.calls.append(list(messages))
        yield from next(self.replies)


PLUGIN_SOURCE = """PLUGIN_ID = "chat_test_plugin"
PLUGIN_NAME = "Chat test plugin"

def render_analysis(widget, data, neuron_slice, time_slice):
    widget.clear()
"""


class ConfirmStub:
    def __init__(self, accept: bool) -> None:
        self.accept = accept
        self.calls: list[tuple[Path, str, str | None]] = []

    def __call__(self, target: Path, content: str, previous: str | None) -> bool:
        self.calls.append((target, content, previous))
        return self.accept


def _write_request(path="custom.py", content=PLUGIN_SOURCE, **extra):
    return {"kind": "analysis_plugin", "path": path, "content": content, **extra}


def _plugin_chat_widget(qtbot, monkeypatch, accept):
    from neuroseq.llm import chat_widget

    monkeypatch.setattr(
        chat_widget.ChatWidget, "reload_backend", lambda self, *args: None
    )
    confirm = ConfirmStub(accept=accept)
    monkeypatch.setattr(
        chat_widget.ChatWidget,
        "_confirm_plugin_write",
        lambda self, *args: confirm(*args),
    )
    widget = chat_widget.ChatWidget()
    qtbot.addWidget(widget)
    widget._backend = ScriptedBackend(
        [
            [
                "```json\n",
                json.dumps(
                    {
                        "neuroseq_write": {
                            "kind": "analysis_plugin",
                            "path": "from_chat.py",
                            "content": PLUGIN_SOURCE,
                        }
                    }
                ),
                "\n```",
            ],
            ["Done."],
        ]
    )
    return widget, confirm


def test_private_data_hides_experimental_sections_but_keeps_model():
    project = Project()
    add_brian2_network(project)
    require_brian2_network(project).model.parameters["voltage"] = 5 * b2.mV
    project.stim_arrays["input"] = StimArray(
        "input", StimType.Excitation, np.ones((4, 3), np.float32), "mV", 0.001
    )
    reader = ReadAccess(project, private_data=True)

    def read(path):
        return json.loads(reader.execute({"kind": "project", "path": path}))

    for section in PRIVATE_PROJECT_SECTIONS:
        assert read([section]) == {"error": PRIVATE_DATA_NOTICE}
    assert read(["stim_arrays", "input", "values"]) == {"error": PRIVATE_DATA_NOTICE}
    assert read(["model", "parameters", "voltage"])["values"] == [0.005]
    listed = read([])
    assert "experiments" in listed["keys"]

    shared = ReadAccess(project)
    shared_read = json.loads(
        shared.execute({"kind": "project", "path": ["stim_arrays", "input", "values"]})
    )
    assert shared_read["shape"] == [4, 3]
