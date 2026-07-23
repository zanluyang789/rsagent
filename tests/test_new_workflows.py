from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from agent.config import Settings
from agent.models import ModelRegistry, ModelSpec
from agent.planner import Planner
from agent.schemas import TaskRequest
from agent.service import AnalysisAgent
from agent.tools import build_tool_registry


def planner_with(*capabilities: str) -> Planner:
    specs = [
        ModelSpec(id=f"model-{index}", title=capability, capabilities=[capability])
        for index, capability in enumerate(capabilities)
    ]
    return Planner(Settings(output_root=Path("outputs")), build_tool_registry(), ModelRegistry(specs))


def test_building_size_workflow_outputs_shp_and_stats() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "building-size",
            "messageContent": {
                "prompt": "提取下介休建筑物，按大、中、小三个尺寸给建筑物分级，写进shp里面，并给出统计结果",
                "inputs": [{"id": "optical", "uri": "/data/jiexiu.tif", "role": "optical", "kind": "raster"}],
                "parameters": {"building_size_thresholds": [200, 1000]},
            },
        }
    )
    plan = planner_with("building_instance_segmentation").plan(task)
    tools = [node.tool for node in plan.nodes]
    assert "model_inference" in tools
    assert "vector_size_classify" in tools
    assert tools[-1] == "vector_stats"
    classify = next(node for node in plan.nodes if node.tool == "vector_size_classify")
    assert classify.arguments["measure"] == "area"
    assert classify.arguments["format"] == "shp"


def test_two_tifs_in_one_directory_plan_without_requesting_separate_asset_ids() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "two-tif-overlap",
            "messageContent": {
                "prompt": "检查文件夹内两个TIF是否有相交区，并计算相交面积",
                "inputs": [{"id": "data_input_dir1", "uri": "/data/two-tifs", "kind": "directory"}],
            },
        }
    )

    plan = planner_with().plan(task)

    assert not plan.missing_requirements
    assert [node.tool for node in plan.nodes] == ["raster_overlap_area"]
    assert plan.nodes[0].inputs["input"] == "asset:data_input_dir1"
    assert all(node.tool != "categorical_mask_to_vector" for node in plan.nodes)


def test_building_size_workflow_uses_adaptive_area_thresholds_when_omitted() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "building-size-auto",
            "messageContent": {
                "prompt": "提取建筑物，按大中小分类并统计数量",
                "inputs": [{"id": "optical", "uri": "/data/jiexiu.tif", "role": "optical", "kind": "raster"}],
            },
        }
    )

    plan = planner_with("building_instance_segmentation").plan(task)
    classify = next(node for node in plan.nodes if node.tool == "vector_size_classify")

    assert not plan.missing_requirements
    assert classify.arguments["classification_method"] == "quantile"
    assert classify.arguments["quantiles"] == [1 / 3, 2 / 3]
    assert "small_max" not in classify.arguments
    assert "medium_max" not in classify.arguments


def test_deepseek_empty_building_thresholds_are_normalized_to_quantiles() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "normalize-building-thresholds",
            "messageContent": {
                "prompt": "建筑物按面积大中小分类",
                "inputs": [{"id": "building", "uri": "/data/building.shp", "kind": "vector"}],
                "workflow": {
                    "name": "adaptive-building-size",
                    "missing_requirements": [
                        "建筑大中小分类的面积阈值（small_max 和 medium_max）未提供，需业务方确定",
                        "尺寸分类节点缺少 small_max 或 medium_max",
                    ],
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "vector_size_classify",
                            "inputs": {"input": "asset:building"},
                            "arguments": {
                                "measure": "area",
                                "small_max": None,
                                "medium_max": None,
                                "field": "size_cls",
                            },
                        }
                    ],
                },
            },
        }
    )

    plan = planner_with().plan(task)

    assert not plan.missing_requirements
    assert plan.nodes[0].arguments["classification_method"] == "quantile"


def test_adaptive_area_classification_calculates_thresholds_from_features(tmp_path: Path) -> None:
    source = tmp_path / "adaptive-buildings.gpkg"
    gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[box(0, 0, 10, 10), box(20, 0, 40, 25), box(50, 0, 100, 40)],
        crs="EPSG:3857",
    ).to_file(source, driver="GPKG")
    result = AnalysisAgent(_settings(tmp_path)).handle(
        {
            "taskId": "adaptive-area-execution",
            "messageContent": {
                "prompt": "自动建筑面积分类",
                "inputs": [{"id": "building", "uri": str(source), "kind": "vector"}],
                "workflow": {
                    "name": "adaptive-area-execution",
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "vector_size_classify",
                            "inputs": {"input": "asset:building"},
                            "arguments": {"measure": "area", "classification_method": "quantile", "format": "shp"},
                        }
                    ],
                },
            },
        }
    )

    assert result.status == "completed"
    assert result.metrics["n1"]["classification_method"] == "quantile"
    assert result.metrics["n1"]["class_counts"] == {"小型": 1, "中型": 1, "大型": 1}
    assert result.metrics["n1"]["thresholds"][0] < result.metrics["n1"]["thresholds"][1]


def test_vector_merge_accepts_singular_input_key_with_a_list(tmp_path: Path) -> None:
    first = tmp_path / "highest.gpkg"
    second = tmp_path / "lowest.gpkg"
    gpd.GeoDataFrame({"kind": ["最高点"]}, geometry=[Point(0, 10)], crs="EPSG:3857").to_file(first, driver="GPKG")
    gpd.GeoDataFrame({"kind": ["最低点"]}, geometry=[Point(0, 0)], crs="EPSG:3857").to_file(second, driver="GPKG")
    result = AnalysisAgent(_settings(tmp_path)).handle(
        {
            "taskId": "merge-input-alias",
            "messageContent": {
                "prompt": "合并最高点和最低点",
                "inputs": [
                    {"id": "high", "uri": str(first), "kind": "vector"},
                    {"id": "low", "uri": str(second), "kind": "vector"},
                ],
                "workflow": {
                    "name": "merge-input-alias",
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "vector_merge",
                            "inputs": {"input": ["asset:high", "asset:low"]},
                            "arguments": {},
                        }
                    ],
                },
            },
        }
    )

    assert result.status == "completed"
    assert result.metrics["n1"]["feature_count"] == 2


def test_roi_folder_is_clipped_before_building_model() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "roi-building",
            "messageContent": {
                "prompt": "文件夹内有待预测的影像和ROIshp数据，提取ROI内的建筑物",
                "inputs": [
                    {"id": "folder", "uri": "/data/folder", "role": "imagery_folder", "kind": "directory"},
                    {"id": "roi", "uri": "/data/folder/roi.shp", "role": "roi", "kind": "vector"},
                ],
            },
        }
    )
    plan = planner_with("building_instance_segmentation").plan(task)
    assert plan.nodes[0].tool == "raster_clip_to_roi"
    model = next(node for node in plan.nodes if node.tool == "model_inference")
    assert model.inputs["input"] == "node:n1"
    assert model.depends_on == ["n1"]


def test_multimodal_tiling_then_ingest_plan() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "tiles",
            "messageContent": {
                "prompt": "东营 lidar、sar、光学数据对应裁图，1024尺寸，只裁共同重叠区并入库",
                "inputs": [
                    {"id": "optical", "uri": "/data/o.tif", "role": "optical", "kind": "raster"},
                    {"id": "sar", "uri": "/data/s.tif", "role": "sar", "kind": "raster"},
                    {"id": "lidar", "uri": "/data/l.tif", "role": "lidar_dsm", "kind": "raster"},
                ],
            },
        }
    )
    plan = planner_with().plan(task)
    assert [node.tool for node in plan.nodes] == ["multimodal_overlap_tile", "catalog_ingest_manifest"]
    assert plan.nodes[0].arguments["tile_size"] == 1024
    assert plan.nodes[1].inputs["manifest"] == "node:n1#artifact:0"


def test_las_multimodal_tiling_uses_registered_pdal_job() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "las-tiles",
            "messageContent": {
                "prompt": "东营 lidar、sar、光学数据对应裁图，1024尺寸，只裁共同重叠区并入库",
                "inputs": [
                    {"id": "optical", "uri": "/data/o.tif", "role": "optical", "kind": "raster"},
                    {"id": "sar", "uri": "/data/s.tif", "role": "sar", "kind": "raster"},
                    {"id": "lidar", "uri": "/data/l.laz", "role": "lidar", "kind": "pointcloud"},
                ],
            },
        }
    )
    plan = planner_with("multimodal_overlap_tiling").plan(task)
    assert [node.tool for node in plan.nodes] == ["model_inference", "catalog_ingest_manifest"]
    assert plan.nodes[0].arguments["capability"] == "multimodal_overlap_tiling"
    assert plan.nodes[0].inputs == {
        "optical": "asset:optical",
        "sar": "asset:sar",
        "lidar": "asset:lidar",
    }


def test_density_and_optimization_toolbox_composition() -> None:
    density_task = TaskRequest.from_message(
        {
            "taskId": "density",
            "messageContent": {
                "prompt": "提取下介休建筑物，并调用密度图渲染工具箱渲染结果",
                "inputs": [{"id": "image", "uri": "/data/a.tif", "kind": "raster"}],
            },
        }
    )
    density_plan = planner_with("building_instance_segmentation", "building_density_render").plan(density_task)
    inference_nodes = [node for node in density_plan.nodes if node.tool == "model_inference"]
    assert [node.arguments["capability"] for node in inference_nodes] == [
        "building_instance_segmentation",
        "building_density_render",
    ]
    assert inference_nodes[1].inputs["input"] == f"node:{inference_nodes[0].id}"

    optimize_task = TaskRequest.from_message(
        {
            "taskId": "optimize",
            "messageContent": {
                "prompt": "提取下介休建筑物，并调用矢量优化工具箱，输出个shp",
                "inputs": [{"id": "image", "uri": "/data/a.tif", "kind": "raster"}],
            },
        }
    )
    optimize_plan = planner_with("building_instance_segmentation", "building_vector_optimization").plan(optimize_task)
    assert [node.arguments.get("capability") for node in optimize_plan.nodes if node.tool == "model_inference"] == [
        "building_instance_segmentation",
        "building_vector_optimization",
    ]
    assert optimize_plan.nodes[-1].tool == "vector_export"


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        output_root=tmp_path / "output",
        model_registry_path=tmp_path / "models.json",
        allowed_data_roots=[tmp_path],
    )


def _write_raster(path: Path, value: float, size: int = 512) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=from_origin(0, size, 1, 1),
        nodata=0,
    ) as dst:
        dst.write(np.full((size, size), value, dtype="float32"), 1)


def test_roi_clip_and_multimodal_tiles_execute(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    optical = image_dir / "optical.tif"
    sar = tmp_path / "sar.tif"
    lidar = tmp_path / "lidar.tif"
    _write_raster(optical, 1)
    _write_raster(sar, 2)
    _write_raster(lidar, 3)
    roi = image_dir / "roi.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 256, 256, 512)], crs="EPSG:3857").to_file(roi, driver="GPKG")

    agent = AnalysisAgent(_settings(tmp_path))
    clip_result = agent.handle(
        {
            "taskId": "clip-exec",
            "messageContent": {
                "prompt": "执行 ROI 裁剪",
                "inputs": [
                    {"id": "folder", "uri": str(image_dir), "kind": "directory"},
                    {"id": "roi", "uri": str(roi), "kind": "vector"},
                ],
                "workflow": {
                    "name": "clip",
                    "nodes": [{"id": "n1", "tool": "raster_clip_to_roi", "inputs": {"source": "asset:folder", "roi": "asset:roi"}}],
                },
            },
        }
    )
    assert clip_result.status == "completed"
    assert clip_result.metrics["n1"]["clipped_count"] == 1

    tile_result = agent.handle(
        {
            "taskId": "tile-exec",
            "messageContent": {
                "prompt": "执行多源切片",
                "inputs": [
                    {"id": "optical", "uri": str(optical), "kind": "raster"},
                    {"id": "sar", "uri": str(sar), "kind": "raster"},
                    {"id": "lidar", "uri": str(lidar), "kind": "raster"},
                ],
                "workflow": {
                    "name": "tile",
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "multimodal_overlap_tile",
                            "inputs": {"optical": "asset:optical", "sar": "asset:sar", "lidar": "asset:lidar"},
                            "arguments": {"tile_size": 256}
                        }
                    ],
                },
            },
        }
    )
    assert tile_result.status == "completed"
    assert tile_result.metrics["n1"]["tile_count"] == 4
    manifest = next(artifact for artifact in tile_result.artifacts if artifact.title == "多源切片入库清单")
    assert Path(manifest.uri).exists()

    ingest_result = agent.handle(
        {
            "taskId": "tile-ingest-needs-endpoint",
            "messageContent": {
                "prompt": "执行多源切片并入库",
                "inputs": [
                    {"id": "optical", "uri": str(optical), "kind": "raster"},
                    {"id": "sar", "uri": str(sar), "kind": "raster"},
                    {"id": "lidar", "uri": str(lidar), "kind": "raster"},
                ],
                "workflow": {
                    "name": "tile-ingest",
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "multimodal_overlap_tile",
                            "inputs": {"optical": "asset:optical", "sar": "asset:sar", "lidar": "asset:lidar"},
                            "arguments": {"tile_size": 256},
                        },
                        {
                            "id": "n2",
                            "tool": "catalog_ingest_manifest",
                            "depends_on": ["n1"],
                            "inputs": {"manifest": "node:n1#artifact:0"},
                        },
                    ],
                },
            },
        }
    )
    assert ingest_result.status == "needs_input"
    assert any("SYSTEM_INGEST_ENDPOINT" in item for item in ingest_result.missing_requirements)
    assert any(artifact.title == "多源切片入库清单" for artifact in ingest_result.artifacts)


def test_two_rasters_in_directory_overlap_area_executes(tmp_path: Path) -> None:
    image_dir = tmp_path / "two-tifs"
    image_dir.mkdir()
    for name, origin_x in (("first.tif", 0), ("second.tif", 50)):
        with rasterio.open(
            image_dir / name,
            "w",
            driver="GTiff",
            width=100,
            height=100,
            count=1,
            dtype="uint8",
            crs="EPSG:3857",
            transform=from_origin(origin_x, 100, 1, 1),
        ) as destination:
            destination.write(np.ones((100, 100), dtype="uint8"), 1)

    result = AnalysisAgent(_settings(tmp_path)).handle(
        {
            "taskId": "two-tif-overlap-exec",
            "messageContent": {
                "prompt": "计算目录内两个TIF的相交区面积",
                "inputs": [{"id": "folder", "uri": str(image_dir), "kind": "directory"}],
                "workflow": {
                    "name": "overlap",
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "raster_overlap_area",
                            "inputs": {"input": "asset:folder"},
                            "arguments": {"area_crs": "EPSG:3857", "format": "gpkg"},
                        }
                    ],
                },
            },
        }
    )

    assert result.status == "completed"
    assert result.metrics["n1"]["raster_count"] == 2
    assert result.metrics["n1"]["overlap"] is True
    assert abs(result.metrics["n1"]["overlap_area_m2"] - 5000.0) < 1e-6
    overlap = next(artifact for artifact in result.artifacts if artifact.title == "两景影像相交区")
    assert Path(overlap.uri).exists()


def test_building_area_classes_and_density_render_execute(tmp_path: Path) -> None:
    source = tmp_path / "buildings.gpkg"
    gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[box(0, 0, 10, 10), box(20, 0, 40, 25), box(50, 0, 100, 40)],
        crs="EPSG:3857",
    ).to_file(source, driver="GPKG")
    agent = AnalysisAgent(_settings(tmp_path))
    result = agent.handle(
        {
            "taskId": "class-density",
            "messageContent": {
                "prompt": "执行建筑分级与密度图",
                "inputs": [{"id": "building", "uri": str(source), "kind": "vector"}],
                "workflow": {
                    "name": "class-density",
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "vector_size_classify",
                            "inputs": {"input": "asset:building"},
                            "arguments": {"measure": "area", "small_max": 200, "medium_max": 1000, "format": "shp"}
                        },
                        {
                            "id": "n2",
                            "tool": "vector_density_render",
                            "depends_on": ["n1"],
                            "inputs": {"input": "node:n1"},
                            "arguments": {"cell_size": 5, "bandwidth": 15}
                        }
                    ]
                }
            }
        }
    )
    assert result.status == "completed"
    assert result.metrics["n1"]["class_counts"] == {"小型": 1, "中型": 1, "大型": 1}
    classified = next(artifact for artifact in result.artifacts if artifact.title == "目标尺寸分类结果")
    output = gpd.read_file(classified.uri)
    assert set(output["size_cls"]) == {"小型", "中型", "大型"}
    package = next(artifact for artifact in result.artifacts if artifact.title == "Shapefile 成果包")
    assert Path(package.uri).exists()
    assert any(artifact.title == "建筑密度渲染图" for artifact in result.artifacts)
