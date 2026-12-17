import zipfile
from pathlib import Path

import numpy as np
import pytest
from brian2 import get_dimensions
from brian2 import metre
from brian2 import second
from numpy.testing import assert_allclose

from neuroseq import io
from neuroseq.data import Data
from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType


def assert_equal(original: Data, loaded: Data) -> None:
    assert type(original) is type(loaded)
    if isinstance(original, TraceData):
        assert isinstance(loaded, TraceData)
        assert original.name == loaded.name
        assert np.allclose(original.traces, loaded.traces)
        assert np.allclose(original.indices, loaded.indices)
        assert original.units == loaded.units
        assert original.dt == loaded.dt
        if original.raw_roi_ids is None:
            assert loaded.raw_roi_ids is None
        else:
            assert np.allclose(original.raw_roi_ids, loaded.raw_roi_ids)
    elif isinstance(original, SpikeData):
        assert isinstance(loaded, SpikeData)
        assert original.name == loaded.name
        assert np.allclose(original.spike_indices, loaded.spike_indices)
        assert np.allclose(original.spike_times, loaded.spike_times)
        if original.raw_roi_ids is None:
            assert loaded.raw_roi_ids is None
        else:
            assert np.allclose(original.raw_roi_ids, loaded.raw_roi_ids)
    elif isinstance(original, SynapseData):
        assert isinstance(loaded, SynapseData)
        assert original.name == loaded.name
        assert np.allclose(original.values, loaded.values)
        assert np.allclose(original.timestamps, loaded.timestamps)
    else:
        raise ValueError(f"Unsupported data object type: {type(original)}")


def _save_and_reload_json(data: dict, tmp_path: Path) -> dict:
    tmp_file = tmp_path / "test.nseq"
    data_key = "data"
    with zipfile.ZipFile(tmp_file, "w", zipfile.ZIP_DEFLATED) as zf:
        io.append_to_zip(data, data_key, zf)
    with zipfile.ZipFile(tmp_file, "r", zipfile.ZIP_DEFLATED) as zf:
        return io.load_from_zip(data_key, zf)


def test_quantity_json(tmp_path: Path) -> None:
    q = np.array([[1, 2, 3], [4, 5, 6]]) * (metre / second)

    d = {"a": q, "b": 3.13 * 1 / second}

    read = _save_and_reload_json(d, tmp_path)

    assert list(d.keys()) == list(read.keys())
    assert d["b"] == read["b"]
    assert d["a"].shape == read["a"].shape
    assert (
        get_dimensions(d["a"])._str_representation()
        == get_dimensions(read["a"])._str_representation()
    )
    assert_allclose(np.array(d["a"]), np.array(read["a"]))


def test_stim_array_json_normalizes_quantity_dt_to_float(tmp_path: Path) -> None:
    d = {
        "s": StimArray(
            "name",
            StimType.External,
            np.random.random_sample((10, 5)),
            "mV",
            0.01 * second,
        )
    }

    read = _save_and_reload_json(d, tmp_path)

    assert isinstance(read["s"].dt, float)
    assert read["s"].dt == pytest.approx(0.01)


def test_trace_data_json_normalizes_quantity_dt_to_float(tmp_path: Path) -> None:
    d = {
        "s": TraceData(
            "name",
            np.random.random_sample((10, 5)),
            np.arange(4, 14, dtype=np.uint32),
            "mV",
            0.02 * second,
        )
    }

    read = _save_and_reload_json(d, tmp_path)

    assert isinstance(read["s"].dt, float)
    assert read["s"].dt == pytest.approx(0.02)


def test_experiment_json_normalizes_quantity_times_to_float(tmp_path: Path) -> None:
    d = {
        "e": Experiment(
            "name",
            10.0 * second,
            [0.0 * second, 2.5 * second, 5.0 * second],
            [],
        )
    }

    read = _save_and_reload_json(d, tmp_path)

    assert isinstance(read["e"].duration, float)
    assert read["e"].duration == pytest.approx(10.0)
    assert all(isinstance(t, float) for t in read["e"].timepoints)
    assert np.allclose(read["e"].timepoints, [0.0, 2.5, 5.0])


def _cellpose_result_for_io(display_range: tuple[int, int] | None):
    from neuroseq.segmentation import Segmentation

    return Segmentation(
        image_path=Path("fov.png"),
        label_image=np.zeros((4, 4), dtype=np.int32),
        overlay_image=np.zeros((4, 4, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        background_image=np.full((4, 4, 3), 90, dtype=np.uint8),
        display_range=display_range,
    )
