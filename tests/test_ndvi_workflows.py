from types import SimpleNamespace

import pytest

from agent.registry import NeedsInputError
from agent.tools.gis import _detect_ndvi_bands


def test_ndvi_band_detection_uses_rgb_color_metadata_and_fourth_band() -> None:
    source = SimpleNamespace(
        name="tile_multispectral.tif",
        count=4,
        descriptions=(None, None, None, "Near Infrared"),
        colorinterp=(
            SimpleNamespace(name="red"),
            SimpleNamespace(name="green"),
            SimpleNamespace(name="blue"),
            SimpleNamespace(name="undefined"),
        ),
    )

    nir, red, origin = _detect_ndvi_bands(source, {})

    assert (nir, red) == (4, 1)
    assert origin == "band_metadata"


def test_ndvi_band_detection_prefers_explicit_parameters() -> None:
    source = SimpleNamespace(
        name="tile.tif",
        count=4,
        descriptions=(None, None, None, None),
        colorinterp=(),
    )

    assert _detect_ndvi_bands(source, {"nir_band": 4, "red_band": 3}) == (
        4,
        3,
        "task_parameters",
    )


def test_ndvi_band_detection_requests_input_when_metadata_is_ambiguous() -> None:
    source = SimpleNamespace(
        name="ambiguous.tif",
        count=4,
        descriptions=(None, None, None, None),
        colorinterp=(),
    )

    with pytest.raises(NeedsInputError, match="red_band 和 nir_band"):
        _detect_ndvi_bands(source, {})
