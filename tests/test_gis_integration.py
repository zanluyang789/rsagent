from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from agent.config import Settings
from agent.service import AnalysisAgent


def settings(tmp_path: Path) -> Settings:
    return Settings(
        output_root=tmp_path / "output",
        model_registry_path=tmp_path / "models.json",
        deepseek_api_key=None,
        allowed_data_roots=[tmp_path],
    )


def test_chained_vector_postprocessing(tmp_path: Path) -> None:
    source = tmp_path / "building.gpkg"
    gdf = gpd.GeoDataFrame(
        {"name": ["small", "large"]},
        geometry=[box(0, 0, 10, 10), box(20, 20, 50, 50)],
        crs="EPSG:3857",
    )
    gdf.to_file(source, driver="GPKG")
    agent = AnalysisAgent(settings(tmp_path))
    result = agent.handle(
        {
            "taskId": "vector-chain",
            "messageContent": {
                "prompt": "检查并修复拓扑，然后进行矢量平滑，去除400平米以下图斑，增加面积字段",
                "inputs": [{"id": "building", "uri": str(source), "kind": "vector"}],
            },
        }
    )
    assert result.status == "completed"
    assert [node.tool for node in result.plan.nodes] == [
        "vector_repair",
        "vector_smooth",
        "vector_filter_area",
        "vector_add_area",
    ]
    final_vector = next(artifact for artifact in result.artifacts if artifact.title == "带面积字段的矢量")
    output = gpd.read_file(final_vector.uri)
    assert len(output) == 1
    assert "area_m2" in output.columns


def test_ndvi_workflow(tmp_path: Path) -> None:
    source = tmp_path / "multispectral.tif"
    red = np.array([[10, 10, 30], [10, 20, 10]], dtype="float32")
    nir = np.array([[10, 20, 30], [30, 40, 90]], dtype="float32")
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=2,
        dtype="float32",
        crs="EPSG:3857",
        transform=from_origin(0, 20, 10, 10),
    ) as dst:
        dst.write(red, 1)
        dst.write(nir, 2)
    agent = AnalysisAgent(settings(tmp_path))
    result = agent.handle(
        {
            "taskId": "ndvi",
            "messageContent": {
                "prompt": "进行 NDVI 作物长势分析",
                "inputs": [
                    {
                        "id": "image",
                        "uri": str(source),
                        "kind": "raster",
                        "bands": {"red": 1, "nir": 2},
                    }
                ],
            },
        }
    )
    assert result.status == "completed"
    metric = result.metrics["n1"]
    assert sum(metric["class_pixel_count"].values()) == 6
    assert metric["class_area_m2"]["长势良好"] > 0


def test_overlay_uses_buffer_role(tmp_path: Path) -> None:
    target = tmp_path / "target.gpkg"
    mask = tmp_path / "mask.gpkg"
    gpd.GeoDataFrame({"id": [1, 2]}, geometry=[box(0, 0, 10, 10), box(100, 100, 110, 110)], crs="EPSG:3857").to_file(target, driver="GPKG")
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(-5, -5, 20, 20)], crs="EPSG:3857").to_file(mask, driver="GPKG")
    agent = AnalysisAgent(settings(tmp_path))
    result = agent.handle(
        {
            "taskId": "overlay",
            "messageContent": {
                "prompt": "套合我上传的缓冲区矢量，去除缓冲区以外的图斑",
                "inputs": [
                    {"id": "building", "uri": str(target), "role": "building", "kind": "vector"},
                    {"id": "buffer", "uri": str(mask), "role": "buffer", "kind": "vector"},
                ],
            },
        }
    )
    assert result.status == "completed"
    output_artifact = next(artifact for artifact in result.artifacts if artifact.title == "空间套合结果")
    assert len(gpd.read_file(output_artifact.uri)) == 1
