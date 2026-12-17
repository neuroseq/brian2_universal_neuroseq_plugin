from __future__ import annotations

import numpy as np

from neuroseq.data import TraceData
from neuroseq.visualization_support.trace_comparison import array_labels


def _trace(name: str, ids, n_samples: int, dt: float, units: str = "dF/F"):
    ids = np.asarray(ids)
    traces = np.arange(len(ids) * n_samples, dtype=np.float32).reshape(
        len(ids), n_samples
    )
    return TraceData(name, traces, ids, units, dt)


def test_array_labels_use_experiment_names_for_repeats() -> None:
    assert array_labels(["Rep 1 :: dF/F", "Rep 2 :: dF/F"]) == ["Rep 1", "Rep 2"]
    # Different data names or a single array keep full names.
    assert array_labels(["A :: x", "B :: y"]) == ["A :: x", "B :: y"]
    assert array_labels(["A :: x"]) == ["A :: x"]
    # Simulated data is an ordinary data group (named after its network).
    assert array_labels(["Brian2 model :: n / v", "A :: n / v"]) == [
        "Brian2 model",
        "A",
    ]


# -- Concatenation -----------------------------------------------------------


# -- Axis linking ------------------------------------------------------------
