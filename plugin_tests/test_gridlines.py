import brian2 as b2
import numpy as np
import pytest

from neuroseq.visualization_support.gridlines import GridLines


def _max_x(gridlines: GridLines) -> float:
    positions = gridlines.gridline_10samples.geometry.positions.data
    return float(np.max(positions[:, 0]))


def _max_y(gridlines: GridLines) -> float:
    positions = gridlines.gridline_10samples.geometry.positions.data
    return float(np.max(positions[:, 1]))


def test_gridlines_update_time_extent_accepts_quantity() -> None:
    gridlines = GridLines(n_neurons=4, time_ms=1000.0)
    gridlines.update_time_extent(1.27 * b2.ksecond)
    assert _max_x(gridlines) == pytest.approx(1270.0)


def test_gridlines_set_current_time_extent_accepts_quantity() -> None:
    gridlines = GridLines(n_neurons=4, time_ms=1000.0)
    gridlines.set_current_time_extent(1.0 * b2.ksecond)
    assert not gridlines.gridline_1sample.visible
    assert gridlines.gridline_10samples.visible
    assert gridlines.gridline_100samples.visible
    assert gridlines.gridline_1000samples.visible
