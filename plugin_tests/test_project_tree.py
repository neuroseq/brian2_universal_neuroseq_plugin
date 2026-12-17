"""The Project tree widget: selecting, data actions and network actions."""

from __future__ import annotations

import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.data import Experiment
from neuroseq.network_gui_registry import add_unavailable_reason
from neuroseq.project import Project
from neuroseq.project_tree import ProjectTree
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from neuroseq.workspace_selection import WorkspaceSelection


def _answer_question(monkeypatch: pytest.MonkeyPatch, confirmed: bool) -> None:
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *args: (
            QtWidgets.QMessageBox.StandardButton.Yes
            if confirmed
            else QtWidgets.QMessageBox.StandardButton.No
        ),
    )


def _answer_text(monkeypatch: pytest.MonkeyPatch, text: str, ok: bool = True) -> None:
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: (text, ok))


def _project(test_experiments: list[Experiment]) -> Project:
    project = Project()
    first, second = test_experiments
    project.experiments = {
        "first": first,
        "empty": Experiment("Empty recording", 1.0, [], []),
        "second": second,
    }
    return project


def _tree(qtbot: QtBot, project: Project) -> ProjectTree:
    tree = ProjectTree(WorkspaceSelection())
    qtbot.addWidget(tree)
    tree.set_project(project)
    return tree


def _select(tree: ProjectTree, *node_ids: str) -> None:
    model = tree.view.selectionModel()
    model.clearSelection()
    for node_id in node_ids:
        index = tree.index_of(node_id)
        assert index.isValid(), node_id
        model.select(index, QtCore.QItemSelectionModel.SelectionFlag.Select)


def _dataset_id(project: Project, group: str, index: int) -> str:
    from neuroseq.project_tree_model import dataset_node_id

    return dataset_node_id(group, project.experiments[group].data[index])


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def test_networks_are_added_renamed_activated_and_removed(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    gui.update_project(Project())
    tree = gui.project_tree
    gui.show_networks()
    assert tree.require_node("section:networks").children == []
    brian2 = tree.add_network("brian2")
    assert brian2 is not None
    assert gui.selection.network_id == brian2.id
    # One Brian2 network per project (D6): the menu entry is greyed out.
    assert add_unavailable_reason(gui.project, "brian2") is not None
    menu = tree.context_menu(tree.require_node("section:networks"))
    add_menu = menu.actions()[0].menu()
    labels = {a.text(): a.isEnabled() for a in add_menu.actions()}
    assert labels["Brian2 model"] is False and labels["Biological network…"] is True
    assert tree.add_network("brian2") is None

    _answer_text(monkeypatch, "Network A")
    biological_network = tree.add_network("biological_network")
    assert (
        isinstance(biological_network, BiologicalNetwork)
        and biological_network.name == "Network A"
    )

    node = tree.require_node(f"network:{biological_network.id}")
    _answer_text(monkeypatch, "Network B")
    tree.rename(node)
    assert biological_network.name == "Network B"
    tree.make_active(tree.require_node(f"network:{biological_network.id}"))
    assert gui.project.active_network_id == biological_network.id
    assert tree.require_node(f"network:{biological_network.id}").bold
    index = tree.index_of(f"network:{biological_network.id}")
    assert tree.model.itemFromIndex(index).font().bold()

    _answer_question(monkeypatch, True)
    tree.remove_network(tree.require_node(f"network:{brian2.id}"))
    assert brian2.id not in gui.project.networks
    assert len(tree.require_node("section:networks").children) == 1
