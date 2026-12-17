from __future__ import annotations

import zipfile
from pathlib import Path

import brian2 as b2
import numpy as np
import pytest
from brian2_universal_neuroseq_plugin.adapter import add_brian2_network
from brian2_universal_neuroseq_plugin.adapter import brian2_network
from brian2_universal_neuroseq_plugin.adapter import require_brian2_network
from brian2_universal_neuroseq_plugin.examples import default_project
from numpy.testing import assert_allclose

from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.segmentation import Segmentation
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.python_model.adapter import add_python_model_network


def _make_experiment(
    name="test_experiment", n_neurons=12, n_timestamps=37, dt=0.1
) -> Experiment:
    trace_data = TraceData(
        name="test_trace",
        traces=np.random.rand(n_neurons, n_timestamps).astype(np.float32),
        indices=np.arange(0, n_neurons, dtype=np.uint32),
        units="mV",
        dt=dt,
    )
    spike_data = SpikeData(
        name="test_spike",
        spike_indices=np.array([1, 4, 5]),
        spike_times=np.array([0.1, 0.6, 0.99]),
    )
    return Experiment(name, n_timestamps * dt, [], [trace_data, spike_data])


def test_update_limits_normalizes_quantity_values_to_float() -> None:
    project = Project()
    project.experiments["legacy"] = Experiment("legacy", 2.0 * b2.second, [], [])
    project.stim_arrays["legacy_stim"] = StimArray(
        "legacy_stim",
        StimType.Excitation,
        np.zeros((8, 3), dtype=np.float32),
        "nS",
        0.5 * b2.second,
    )
    project.update_limits()

    assert isinstance(project.max_time_secs, float)
    assert project.max_time_secs == pytest.approx(4.0)
    assert project.max_neurons == 3


# split trace and spike assertions for partial overlap behavior.


# split trace and spike assertions for partial overlap behavior.


def test_save_load(
    project_nmda: Project, tmp_path: Path, test_experiment: Experiment
) -> None:
    tmp_file = tmp_path / "project.nseq"
    assert project_nmda.filepath is None

    # simulate for 1 second, save checkpoint, then simulate for another second
    project_nmda.run_network(0.1)
    require_brian2_network(project_nmda).model.store("after_0.1s")
    project_nmda.run_network(0.1)

    # add some experimental data
    project_nmda.add_experiment(test_experiment)

    # save project including everything
    save_options = SaveLoadOptions(True, True, True, True)
    project_nmda.save(tmp_file, save_options)
    assert project_nmda.filepath == tmp_file

    reconstructed_project = Project(tmp_file)
    assert reconstructed_project.filepath == tmp_file

    assert (
        require_brian2_network(reconstructed_project).model.seed
        == require_brian2_network(project_nmda).model.seed
    )
    assert (
        require_brian2_network(reconstructed_project).model.network["neurons"].dt
        == require_brian2_network(project_nmda).model.network["neurons"].dt
    )

    # synapses
    for neurongroupname in ["neuron_input", "neurons"]:
        for var in require_brian2_network(project_nmda).model.network.get_states()[
            neurongroupname
        ]:
            assert_allclose(
                getattr(
                    require_brian2_network(reconstructed_project).model.network[
                        neurongroupname
                    ],
                    var,
                ),
                getattr(
                    require_brian2_network(project_nmda).model.network[neurongroupname],
                    var,
                ),
                verbose=True,
            )

    assert_allclose(
        require_brian2_network(reconstructed_project).model.network["neurons"].g,
        require_brian2_network(project_nmda).model.network["neurons"].g,
        verbose=True,
    )
    assert_allclose(
        require_brian2_network(project_nmda).model.network["S"].g,
        require_brian2_network(reconstructed_project).model.network["S"].g,
    )

    # test synapses
    for var in require_brian2_network(project_nmda).model.network.get_states()["S"]:
        assert_allclose(
            getattr(
                require_brian2_network(reconstructed_project).model.network["S"], var
            ),
            getattr(require_brian2_network(project_nmda).model.network["S"], var),
            verbose=True,
        )

    for name in ["M", "Mn"]:
        for var in require_brian2_network(project_nmda).model.network.get_states()[
            name
        ]:
            assert_allclose(
                getattr(
                    require_brian2_network(reconstructed_project).model.network[name],
                    var,
                ),
                getattr(require_brian2_network(project_nmda).model.network[name], var),
                verbose=True,
            )

    assert (
        require_brian2_network(reconstructed_project).model.parameters
        == require_brian2_network(project_nmda).model.parameters
    )

    # simulation data at save time is restored
    assert (
        len(require_brian2_network(reconstructed_project).model.network["M"].t) == 2000
    )
    assert require_brian2_network(reconstructed_project).model.network["M"].t[
        -1
    ] == pytest.approx(0.2, abs=0.001)
    assert_allclose(
        require_brian2_network(project_nmda).model.network["M"].g,
        require_brian2_network(reconstructed_project).model.network["M"].g,
    )
    assert_allclose(
        require_brian2_network(project_nmda).model.network["Mn"].g,
        require_brian2_network(reconstructed_project).model.network["Mn"].g,
    )

    # as are checkpoints
    assert len(require_brian2_network(reconstructed_project).model.checkpoints) == 2
    assert (
        "after_0.1s" in require_brian2_network(reconstructed_project).model.checkpoints
    )
    require_brian2_network(reconstructed_project).model.restore("after_0.1s")
    assert (
        len(require_brian2_network(reconstructed_project).model.network["M"].t) == 1000
    )
    assert require_brian2_network(reconstructed_project).model.network["M"].t[
        -1
    ] == pytest.approx(0.1, abs=0.001)

    # as well as experimental data, and the simulated data stored in the
    # Brian2 network's data group
    assert sorted(reconstructed_project.experiments) == ["Brian2 model", "test_exp"]
    simulated = reconstructed_project.experiments["Brian2 model"]
    assert simulated.network_id == require_brian2_network(reconstructed_project).id
    assert len(simulated.runs) == 2
    assert simulated.kinds["S / g"] == "synaptic_weight"
    exp = reconstructed_project.experiments["test_exp"]
    assert exp.duration == pytest.approx(test_experiment.duration)
    assert len(exp.timepoints) == 3
    assert len(exp.data) == 2
    loaded_trace_data = exp.data[0]
    test_trace_data = test_experiment.data[0]
    assert isinstance(loaded_trace_data, TraceData)
    assert isinstance(test_trace_data, TraceData)
    assert loaded_trace_data.name == test_trace_data.name
    assert loaded_trace_data.units == test_trace_data.units
    assert loaded_trace_data.dt == pytest.approx(test_trace_data.dt)
    assert np.allclose(loaded_trace_data.traces, test_trace_data.traces)
    loaded_spike_data = exp.data[1]
    test_spike_data = test_experiment.data[1]
    assert isinstance(loaded_spike_data, SpikeData)
    assert isinstance(test_spike_data, SpikeData)
    assert loaded_spike_data.name == test_spike_data.name
    assert np.allclose(loaded_spike_data.spike_indices, test_spike_data.spike_indices)
    assert np.allclose(loaded_spike_data.spike_times, test_spike_data.spike_times)

    # and simulations can be continued: run for 1s so that both models have run for 0.2s from the same initial conditions
    reconstructed_project.run_network(0.1)
    assert_allclose(
        require_brian2_network(project_nmda).model.network["M"].g,
        require_brian2_network(reconstructed_project).model.network["M"].g,
    )
    assert_allclose(
        require_brian2_network(project_nmda).model.network["Mn"].g,
        require_brian2_network(reconstructed_project).model.network["Mn"].g,
    )


def test_save_load_without_simulation(tmp_path: Path) -> None:
    project = default_project()
    assert require_brian2_network(project).model.must_be_rebuilt is True
    assert [
        obj.name for obj in require_brian2_network(project).model.network.objects
    ] == []

    tmp_file = tmp_path / "nosim.nseq"
    project.save(tmp_file, SaveLoadOptions(True, True, True, True))

    with zipfile.ZipFile(tmp_file) as zf:
        assert "b2_stored_state.pkl" not in zf.namelist()

    reconstructed_project = Project(tmp_file)
    assert require_brian2_network(reconstructed_project).model.checkpoints == []
    assert reconstructed_project.filepath == tmp_file
    reconstructed_project.run_network(0.01)


def test_a_run_leaves_the_protocol_unchanged() -> None:
    """A run cuts its block from the protocol; the design arrays are not
    padded to the run (or the clock)."""
    arr = np.random.rand(100, 30)
    project = default_project()
    project.stim_arrays["stim"] = StimArray(
        "stim", StimType.Excitation, arr.copy(), "mS", dt=0.001
    )
    project.run_network(1.5)
    project.run_network(0.01)
    assert project.stim_arrays["stim"].values.shape == (100, 30)
    assert np.allclose(project.stim_arrays["stim"].values, arr)


def test_trimming_a_stim_keeps_stored_simulated_data() -> None:
    """Simulated data is stored in the network's data group, so trimming a
    stim array no longer hides it (before the substrate refactor the live
    "Simulation" view was windowed to the stim length)."""
    project = default_project()
    project.run_network(0.05)
    trace_name = project.get_data_names(TraceData)[0]
    assert trace_name.startswith("Brian2 model :: ")
    full = project.get_data(trace_name, TraceData)
    assert full is not None
    full_samples = full.traces.shape[1]

    for name, stim_array in project.stim_arrays.items():
        n_rows = round(0.02 / stim_array.dt)
        project.replace_stim_values(name, stim_array.values[:n_rows])
    after_trim = project.get_data(trace_name, TraceData)
    assert after_trim is not None
    assert after_trim.traces.shape[1] == full_samples


def test_trace_read_budget_downsamples_time_to_fit_ram() -> None:
    """Simulated traces are decimated in time to fit max_ram_trace_plot_matrix.

    Mirrors the synapse-plot RAM budget: the neuron axis is preserved and only
    the time axis is strided, with dt scaled up to match. Non-destructive --
    a larger budget yields the full-resolution trace again.
    """
    project = default_project()
    # 100 neurons for 0.3 s at 0.1 ms recording => ~1.1 MB trace, enough to
    # exceed a 1 MB budget and trigger downsampling (the simulation cost is per
    # time step, so many neurons for a short time keeps it quick).
    require_brian2_network(project).model.define_neuronnumber("P", 100)
    project.run_network(0.3)
    trace_name = project.get_data_names(TraceData)[0]

    project.max_ram_trace_plot_matrix = 0  # no limit
    full = project.get_data(trace_name, TraceData)
    assert full is not None
    n_neurons, n_time = full.traces.shape
    assert full.traces.nbytes > 1024 * 1024  # exceeds the 1 MB budget below

    project.max_ram_trace_plot_matrix = 1
    budgeted = project.get_data(trace_name, TraceData)
    assert budgeted is not None
    # Neuron axis untouched; time strided down; result fits the budget.
    assert budgeted.traces.shape[0] == n_neurons
    assert budgeted.traces.shape[1] < n_time
    assert budgeted.traces.nbytes <= 1024 * 1024
    # dt scales with the stride, and the array is a contiguous copy (so the
    # full-resolution monitor buffer is not pinned by a strided view).
    assert budgeted.dt > full.dt
    assert budgeted.traces.flags["C_CONTIGUOUS"]

    # Raising the budget again returns the full-resolution trace.
    project.max_ram_trace_plot_matrix = 0
    restored = project.get_data(trace_name, TraceData)
    assert restored is not None
    assert restored.traces.shape[1] == n_time


def test_pad_stim_arrays_to_neuron_count() -> None:
    arr = np.random.rand(100, 30)
    project = default_project()
    project.stim_arrays["stim"] = StimArray(
        "stim", StimType.Excitation, arr.copy(), "mS", dt=0.001
    )
    # widen the neuron axis: new columns are zero, existing data preserved
    project.pad_stim_arrays_to_neuron_count(50)
    widened = project.stim_arrays["stim"]
    assert widened.values.shape == (100, 50)
    assert np.allclose(widened.values[:, :30], arr)
    assert np.max(widened.values[:, 30:]) == pytest.approx(0)
    # never shrinks: a smaller target is a no-op
    project.pad_stim_arrays_to_neuron_count(10)
    assert project.stim_arrays["stim"].values.shape == (100, 50)


def test_resize_stim_arrays_to_neuron_count_grows_and_trims() -> None:
    arr = np.random.rand(100, 30)
    project = default_project()
    project.stim_arrays["stim"] = StimArray(
        "stim", StimType.Excitation, arr.copy(), "mS", dt=0.001
    )
    # grow to 50 (trailing zeros, existing data preserved)
    project.resize_stim_arrays_to_neuron_count(50)
    assert project.stim_arrays["stim"].values.shape == (100, 50)
    assert np.allclose(project.stim_arrays["stim"].values[:, :30], arr)
    # trim back to 10 (the reported case: neuron count reduced -> array cut)
    project.resize_stim_arrays_to_neuron_count(10)
    assert project.stim_arrays["stim"].values.shape == (100, 10)
    assert np.allclose(project.stim_arrays["stim"].values, arr[:, :10])


def test_a_run_reaches_every_neuron_without_resizing_the_protocol() -> None:
    # Editing the neuron count up used to crash the run with an out-of-bounds
    # stim index. The block is widened to the network's channels at delivery;
    # the protocol keeps its own channel count.
    project = default_project()
    model = require_brian2_network(project).model
    stim_names = list(project.stim_arrays.keys())
    assert stim_names, "default project is expected to define stim arrays"
    original_width = project.stim_arrays[stim_names[0]].values.shape[1]

    new_count = original_width + 17
    model.functions["neurongroups"]["P"]["neuronnumber"]["modify"](new_count)
    assert model.get_defined_neuron_count() == new_count

    project.run_network(0.01)

    for name in stim_names:
        assert project.stim_arrays[name].values.shape[1] == original_width
    assert new_count == model.network["P"].N


def test_stim_array_padding() -> None:
    arr = np.random.rand(1000, 30)
    project = default_project()
    project.stim_arrays["stim"] = StimArray(
        "stim", StimType.Excitation, arr, "mS", dt=0.001
    )
    assert project.stim_arrays["stim"].values.shape == (1000, 30)
    # pad to 1.2s
    project.pad_stim_arrays(1.2)
    new_stim_array = project.stim_arrays["stim"]
    assert new_stim_array.values.shape[0] == pytest.approx(1200, abs=1)
    assert np.allclose(new_stim_array.values[0 : arr.shape[0], :], arr)
    assert np.max(new_stim_array.values[1000:, :]) == pytest.approx(0)
    # pad to 2s
    project.pad_stim_arrays(2)
    new_stim_array = project.stim_arrays["stim"]
    assert new_stim_array.values.shape[0] == pytest.approx(2000, abs=1)
    assert np.allclose(new_stim_array.values[0 : arr.shape[0], :], arr)
    assert np.max(new_stim_array.values[1000:, :]) == pytest.approx(0)


def test_stim_array_trimming(project_ornstein: Project) -> None:
    arr = np.random.rand(1000, 30)
    # make that last 100 values (0.1s) zero
    arr[900:, :] = 0
    project_ornstein.stim_arrays["stim"] = StimArray(
        "stim", StimType.Excitation, arr, "mS", dt=0.001
    )
    assert project_ornstein.stim_arrays["stim"].values.shape == (1000, 30)
    assert np.sum(project_ornstein.stim_arrays["stim"].values[900:, :]) == 0
    # last 0.1 seconds have no non-zero stimuli
    assert project_ornstein.trim_stim_array_would_delete_data(1.0) is False
    assert project_ornstein.trim_stim_array_would_delete_data(0.901) is False
    assert project_ornstein.trim_stim_array_would_delete_data(0.899) is True
    assert project_ornstein.trim_stim_array_would_delete_data(0.95) is False
    assert project_ornstein.trim_stim_array_would_delete_data(0.5) is True
    assert project_ornstein.trim_stim_array_would_delete_data(0) is True


def _cellpose_data_with_mapping(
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


def test_issues_with_appending_experimental_data_valid(
    project_nmda: Project, make_trace_data, make_spike_data
) -> None:
    experiment = Experiment(
        "exp",
        1.0,
        [0.0, 0.5, 1.0],
        [
            make_trace_data(n_neurons=5, n_timestamps=1000, dt=0.001),
            make_spike_data(n_neurons=5, max_time_secs=1.0),
        ],
    )
    project_nmda.add_experiment(experiment)
    # number of neurons and dt match, so no issues appending this data
    assert (
        project_nmda.issues_with_appending_experimental_data(
            "exp",
            [
                make_trace_data(n_neurons=5, n_timestamps=100, dt=0.001),
                make_spike_data(n_neurons=5, max_time_secs=0.10),
            ],
        )
        == ""
    )


def test_issues_with_appending_experimental_data_invalid(
    project_nmda: Project, make_trace_data, make_spike_data
) -> None:
    experiment = Experiment(
        "exp",
        1.0,
        [0.0, 0.5, 1.0],
        [
            make_trace_data(n_neurons=5, n_timestamps=1000, dt=0.001),
            make_spike_data(n_neurons=5, max_time_secs=1.0),
        ],
    )
    project_nmda.add_experiment(experiment)

    # experiment doesn't exist
    assert "exist" in project_nmda.issues_with_appending_experimental_data(
        "nonexistent_exp",
        [],
    )

    # data names match but types do not
    assert "data" in project_nmda.issues_with_appending_experimental_data(
        "exp",
        [
            make_spike_data(name="test_traces", n_neurons=5, max_time_secs=0.20),
            make_spike_data(n_neurons=5, max_time_secs=0.20),
        ],
    )

    # data names don't match
    assert "name" in project_nmda.issues_with_appending_experimental_data(
        "exp",
        [
            make_trace_data(n_neurons=5, n_timestamps=100, dt=0.001, name="wrong_name"),
            make_spike_data(n_neurons=5, max_time_secs=0.10),
        ],
    )

    # number of neurons is now allowed to mismatch with current data with replacing

    # dt doesn't match
    assert "dt" in project_nmda.issues_with_appending_experimental_data(
        "exp",
        [
            make_trace_data(n_neurons=5, n_timestamps=100, dt=0.002),
            make_spike_data(n_neurons=5, max_time_secs=0.10),
        ],
    )


def test_load_project_without_b2_model_json(tmp_path: Path) -> None:
    """A stim-only .nseq (no serialized b2_model) must load, not KeyError 'seed'."""
    import zipfile as _zf

    project = Project()
    project.add_stim_array(
        StimArray(
            "s", StimType.External, np.ones((8, 3), dtype=np.float32), "pA", 0.001
        )
    )
    filepath = tmp_path / "stim_only.nseq"
    project.save(filepath, SaveLoadOptions(True, True, True, True))

    # Strip the serialized model to simulate a stim-array-only archive.
    stripped = tmp_path / "stim_only_stripped.nseq"
    with _zf.ZipFile(filepath, "r") as src, _zf.ZipFile(stripped, "w") as dst:
        for item in src.infolist():
            if item.filename not in {"b2_model.json", "b2_stored_state.pkl"}:
                dst.writestr(item, src.read(item.filename))

    loaded = Project(stripped)
    assert "s" in loaded.stim_arrays
    assert loaded.stim_arrays["s"].values.shape == (8, 3)
    # Without a serialized model the project loads without a Brian2 network
    # (it used to get an empty default model).
    assert brian2_network(loaded) is None


def _cellpose_result_with_mapping(
    mapping: dict[int, int] | None,
) -> Segmentation:
    return Segmentation(
        image_path=Path("cellpose.png"),
        label_image=np.zeros((4, 4), dtype=np.int32),
        overlay_image=np.zeros((4, 4, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        stimulus_to_roi=mapping,
    )


def test_fresh_and_loaded_projects_start_clean() -> None:
    """No unsaved-changes prompt should fire for a project nobody has

    touched yet (issue #535)."""
    assert Project().dirty is False
    assert default_project().dirty is False


def test_mark_dirty_and_save_roundtrip(tmp_path: Path) -> None:
    project = default_project()
    assert project.dirty is False

    project.mark_dirty()
    assert project.dirty is True

    project.save(tmp_path / "project.nseq", SaveLoadOptions(True, True, True, True))
    assert project.dirty is False

    reloaded = Project(tmp_path / "project.nseq")
    assert reloaded.dirty is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.add_stim_array(
            StimArray("s", StimType.Excitation, np.zeros((10, 2)), "mV", dt=0.001)
        ),
        lambda p: p.pad_stim_arrays(1.0),
        lambda p: p.pad_stim_arrays_to_neuron_count(5),
        lambda p: p.resize_stim_arrays_to_neuron_count(5),
        lambda p: p.loop_stim_arrays(2),
        lambda p: p.add_experiment(
            Experiment(
                "e",
                1.0,
                [],
                [TraceData("e_trace", np.zeros((1, 10)), np.array([0]), "mV", 0.1)],
            )
        ),
        lambda p: p.run_network(0.01),
    ],
)
def test_mutating_methods_mark_the_project_dirty(mutate) -> None:
    project = default_project()
    project.stim_arrays["stim"] = StimArray(
        "stim", StimType.Excitation, np.zeros((10, 2)), "mV", dt=0.001
    )
    assert project.dirty is False

    mutate(project)

    assert project.dirty is True


def test_import_project_marks_dirty(tmp_path: Path) -> None:
    saved = default_project()
    saved.add_stim_array(
        StimArray("s", StimType.Excitation, np.zeros((10, 2)), "mV", dt=0.001)
    )
    tmp_file = tmp_path / "source.nseq"
    saved.save(tmp_file, SaveLoadOptions(True, True, True, True))

    project = default_project()
    assert project.dirty is False
    project.import_project(tmp_file, SaveLoadOptions(True, True, True, True))
    assert project.dirty is True


def test_checkpoint_store_and_restore_mark_the_project_dirty() -> None:
    project = default_project()
    assert project.dirty is False
    project.store_checkpoint("a")
    assert project.dirty is True
    project.dirty = False
    project.restore_checkpoint("a")
    assert project.dirty is True


def test_save_keeps_dirty_when_project_changes_during_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = default_project()
    project.mark_dirty()
    original_write = Project._write_project_zip

    def _write_while_user_edits(self, filepath, options):
        original_write(self, filepath, options)
        self.mark_dirty()

    monkeypatch.setattr(Project, "_write_project_zip", _write_while_user_edits)
    project.save(tmp_path / "p.nseq", SaveLoadOptions(True, True, False, False))
    assert project.dirty is True
    monkeypatch.undo()
    project.save(tmp_path / "p.nseq", SaveLoadOptions(True, True, False, False))
    assert project.dirty is False


def test_exported_simulated_traces_ignore_the_plotting_ram_budget() -> None:
    project = default_project()
    require_brian2_network(project).model.define_neuronnumber("P", 100)
    project.run_network(0.3)
    trace_name = project.get_data_names(TraceData)[0]
    project.max_ram_trace_plot_matrix = 1  # plots are downsampled
    budgeted = project.get_data(trace_name, TraceData)
    full = project.get_full_resolution_trace(trace_name)
    assert budgeted is not None and full is not None
    assert full.traces.shape[1] > budgeted.traces.shape[1]
    assert project.data_duration_seconds(trace_name) == pytest.approx(0.3)
    assert project.data_duration_seconds("Missing :: x") == 0.0


def test_save_does_not_leave_save_checkpoint_in_live_network(tmp_path: Path) -> None:
    from brian2_universal_neuroseq_plugin.examples.neurons.single_lif_neuron import (
        single_lif_neuron,
    )
    from brian2_universal_neuroseq_plugin.model import B2Model

    from neuroseq.utils import save_store_name

    project = single_lif_neuron()
    project.run_network(0.01)
    project.save(tmp_path / "p.nseq", SaveLoadOptions(True, True, True, True))
    project.run_network(0.01)
    model = require_brian2_network(project).model

    assert save_store_name not in model.network._stored_state
    # What the model editor does: the copy must not rewind to save time.
    copy_model = B2Model.from_dict(model.to_dict(), dict(model.network._stored_state))
    assert copy_model.get_sim_time_secs() != pytest.approx(0.01)


def test_import_project_without_simulation_data_drops_checkpoints(
    tmp_path: Path,
) -> None:
    from brian2_universal_neuroseq_plugin.examples.neurons.single_lif_neuron import (
        single_lif_neuron,
    )

    path = tmp_path / "sim.nseq"
    source = single_lif_neuron()
    source.run_network(0.01)
    assert require_brian2_network(source).model.checkpoints
    source.save(path, SaveLoadOptions(True, True, True, True))

    project = Project()
    project.import_project(path, SaveLoadOptions(True, True, False, True))
    network = brian2_network(project)
    assert network is not None
    model = network.model

    assert model.checkpoints == []
    assert not model.has_simulation_data()
    project.run_network(0.01)
    assert model.checkpoints == ["Initial state"]
    model.restore("Initial state")


def _trimmed_project_with_history() -> tuple[Project, StimArray]:
    from neuroseq.project_history import ProjectCommand
    from neuroseq.stimulation.stim_array_modifier import TrimReversibleAction

    project = Project()
    add_brian2_network(project)
    values = np.zeros((100, 2))
    values[50:, 0] = 1.0
    project.add_stim_array(StimArray("s", StimType.Excitation, values, "nA", 0.01))
    stim = project.stim_arrays["s"]
    action = TrimReversibleAction(project, 0.5, None, "s")
    action(stim, None)
    project.history.record_applied(
        ProjectCommand(
            "trim", lambda: action(stim, None), lambda: action.undo(stim, None)
        )
    )
    assert project.history.can_undo()
    return project, stim


def test_a_run_longer_than_the_protocol_keeps_the_history() -> None:
    project, stim = _trimmed_project_with_history()

    project.run_network(0.8)  # longer than the trimmed 0.5 s array

    assert stim.values.shape[0] == 50  # the design is not padded
    assert project.history.can_undo()


def test_run_simulation_without_padding_keeps_history() -> None:
    project, stim = _trimmed_project_with_history()
    require_brian2_network(project).model.get_defined_neuron_count = lambda: 0  # type: ignore[method-assign]
    require_brian2_network(project).model.run_simulation = lambda *a, **k: None  # type: ignore[method-assign]

    project.run_network(0.1)

    assert stim.values.shape[0] == 50
    assert project.history.can_undo()


def test_new_network_creates_any_substrate_with_unique_default_names() -> None:
    project = Project()
    brian2 = project.new_network("brian2")
    assert brian2.substrate == "brian2" and brian2.name == "Brian2 model"
    # The first runnable network becomes active; later ones only on request.
    assert project.active_network_id == brian2.id
    first = project.new_network("biological_network")
    second = project.new_network("biological_network")
    assert (first.name, second.name) == ("Biological network", "Biological network (2)")
    assert project.active_network_id == brian2.id
    recorded = project.new_network("recorded", {"n_neurons": 3}, name="Patch")
    assert recorded.name == "Patch" and len(recorded.neurons()) == 3
    chip = project.new_network("biological_network", activate=True)
    assert (
        project.active_network_id == chip.id and chip.name == "Biological network (3)"
    )
    assert list(project.networks) == [
        brian2.id,
        first.id,
        second.id,
        recorded.id,
        chip.id,
    ]


def test_new_network_refuses_unknown_and_full_substrates() -> None:
    project = Project()
    with pytest.raises(ValueError, match="Unknown substrate"):
        project.new_network("no_such_substrate")
    project.new_network("brian2")
    with pytest.raises(ValueError, match="at most"):
        project.new_network("brian2")


def test_substrate_helpers_activate_only_when_asked() -> None:
    project = Project()
    brian2 = add_brian2_network(project)
    python = add_python_model_network(project, "neuroseq:sinus_offset")
    assert project.active_network_id == brian2.id
    assert python.name == "Python model (sinus_offset)"
    other = add_python_model_network(project, "neuroseq:sinus_offset", activate=True)
    assert project.active_network_id == other.id
