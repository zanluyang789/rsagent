import numpy as np

from agent.tools.lidar_ecology import _nan_box_mean


def test_nan_box_mean_suppresses_single_surface_spike() -> None:
    surface = np.zeros((5, 5), dtype="float64")
    surface[2, 2] = 90.0

    smoothed = _nan_box_mean(surface, radius=1)

    assert smoothed.shape == surface.shape
    assert smoothed[2, 2] == 10.0
    assert smoothed[0, 0] == 0.0


def test_nan_box_mean_ignores_nodata_cells() -> None:
    surface = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, np.nan, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )

    smoothed = _nan_box_mean(surface, radius=1)

    assert np.isfinite(smoothed).all()
    assert np.allclose(smoothed, 1.0)
