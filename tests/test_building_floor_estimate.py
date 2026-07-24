from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Point

from agent.config import Settings
from agent.registry import ToolContext
from agent.schemas import TaskRequest
from agent.tools import lidar_ecology


def test_building_floor_estimate_preserves_nonfinite_heights(
    tmp_path: Path,
    monkeypatch,
) -> None:
    buildings = gpd.GeoDataFrame(
        {"avg_h_m": [6.0, np.nan, np.inf, 30.0]},
        geometry=[Point(index, 0) for index in range(4)],
        crs="EPSG:3857",
    )
    captured: dict[str, gpd.GeoDataFrame] = {}
    monkeypatch.setattr(lidar_ecology, "_imports", lambda: (gpd, np, None))
    monkeypatch.setattr(gpd, "read_file", lambda _source: buildings.copy())
    monkeypatch.setattr(
        lidar_ecology,
        "_write_vector",
        lambda frame, _output: captured.setdefault("result", frame.copy()),
    )
    monkeypatch.setattr(lidar_ecology, "_package_shapefile", lambda _output: None)
    context = ToolContext(
        task=TaskRequest(prompt="建筑楼层反演"),
        output_dir=str(tmp_path / "output"),
        node_id="floors",
        settings=Settings(output_root=tmp_path / "state"),
    )

    result = lidar_ecology.building_floor_estimate(
        context,
        {"input": "/data/building_height.shp"},
        {
            "height_field": "avg_h_m",
            "floor_height_m": 3.0,
            "low_max_floors": 3,
            "mid_max_floors": 9,
            "format": "shp",
        },
    )

    output = captured["result"]
    assert output["floors"].tolist() == [2, 0, 0, 10]
    assert output["floor_cls"].tolist() == ["低层", "无有效高度", "无有效高度", "高层"]
    assert output["height_ok"].tolist() == [1, 0, 0, 1]
    assert result.metrics["valid_height_count"] == 2
    assert result.metrics["invalid_height_count"] == 2
    assert result.metrics["height_coverage_ratio"] == 0.5
    assert result.metrics["class_counts"] == {"低层": 1, "高层": 1}
    assert result.metrics["class_ratios"] == {"低层": 0.5, "高层": 0.5}
    assert any("无有效高度" in warning for warning in result.warnings)
