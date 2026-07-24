from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Point

from agent.config import Settings
from agent.registry import ToolContext
from agent.schemas import TaskRequest
from agent.tools import lidar_ecology


def test_crop_growth_can_use_relative_quantile_classification(
    tmp_path: Path,
    monkeypatch,
) -> None:
    polygons = gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0)],
        crs="EPSG:3857",
    )
    captured: dict[str, gpd.GeoDataFrame] = {}
    monkeypatch.setattr(lidar_ecology, "_imports", lambda: (gpd, np, None))
    monkeypatch.setattr(gpd, "read_file", lambda _source: polygons.copy())
    monkeypatch.setattr(
        lidar_ecology,
        "_zonal_height_values",
        lambda _polygons, _path, _arguments: (
            [
                np.array([0.8, 1.0]),
                np.array([1.8, 2.0]),
                np.array([2.8, 3.0]),
            ],
            "EPSG:3857",
            {
                "height_scale": 1.0,
                "height_offset": 0.0,
                "height_unit": "m",
                "height_scale_source": "identity",
                "raw_min": 0.8,
                "raw_max": 3.0,
                "conversion_basis": None,
                "all_touched": True,
            },
            [],
        ),
    )
    monkeypatch.setattr(
        lidar_ecology,
        "_write_vector",
        lambda frame, _output: captured.setdefault("result", frame.copy()),
    )
    monkeypatch.setattr(lidar_ecology, "_package_shapefile", lambda _output: None)
    context = ToolContext(
        task=TaskRequest(prompt="作物长势相对分级"),
        output_dir=str(tmp_path / "output"),
        node_id="growth",
        settings=Settings(output_root=tmp_path / "state"),
    )

    result = lidar_ecology.vegetation_zonal_metrics(
        context,
        {"polygons": "/data/crops.shp", "height": "/data/chm.tif"},
        {
            "classification_metric": "mean_height",
            "classification_method": "quantile",
            "quantiles": [1 / 3, 2 / 3],
            "class_labels": ["较差", "一般", "良好"],
            "class_field": "growth_cls",
        },
    )

    assert captured["result"]["growth_cls"].tolist() == ["较差", "一般", "良好"]
    assert result.metrics["classification_method"] == "quantile"
    assert result.metrics["class_counts"] == {"较差": 1, "一般": 1, "良好": 1}
    assert result.metrics["class_thresholds"] == [1.5666666666666667, 2.2333333333333334]
    assert any("分位数自适应分级" in item for item in result.warnings)
