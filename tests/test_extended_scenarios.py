from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from agent.config import Settings
from agent.models import ModelRegistry, ModelSpec
from agent.planner import Planner
from agent.schemas import TaskRequest
from agent.service import AnalysisAgent
from agent.tools import build_tool_registry


def _planner(*capabilities: str) -> Planner:
    specs = [ModelSpec(id=f"m-{index}", title=capability, capabilities=[capability]) for index, capability in enumerate(capabilities)]
    return Planner(Settings(output_root=Path("outputs")), build_tool_registry(), ModelRegistry(specs))


def _task(prompt: str, inputs: list[dict], parameters: dict | None = None) -> TaskRequest:
    return TaskRequest.from_message(
        {"taskId": "scenario", "messageContent": {"prompt": prompt, "inputs": inputs, "parameters": parameters or {}}}
    )


def test_river_road_water_quality_plans() -> None:
    river = _task(
        "提取下河道水体，分析下最宽处和最窄处，提取下河道中心线、边界线",
        [{"id": "optical", "uri": "/data/river.tif", "role": "optical", "kind": "raster"}],
    )
    river_plan = _planner("water_body_segmentation").plan(river)
    assert [node.tool for node in river_plan.nodes] == [
        "model_inference",
        "vector_centerline",
        "vector_width_analysis",
        "vector_boundary_lines",
    ]
    assert not river_plan.missing_requirements

    road = _task(
        "对这个道路的提取结果shp，提取下道路的中心线",
        [{"id": "road", "uri": "/data/road.shp", "role": "road", "kind": "vector"}],
    )
    road_plan = _planner().plan(road)
    assert [node.tool for node in road_plan.nodes] == ["vector_centerline"]

    quality = _task(
        "分析下水质，给出最差的位置几个点，生成个点shp",
        [{"id": "multispectral", "uri": "/data/water.tif", "role": "multispectral", "kind": "raster"}],
        {"worse_direction": "high", "worst_count": 5},
    )
    quality_plan = _planner("water_quality_retrieval").plan(quality)
    assert [node.tool for node in quality_plan.nodes] == ["model_inference", "raster_extreme_points"]


def test_lidar_height_and_multi_target_optimization_plans() -> None:
    building = _task(
        "提取下介休建筑物，结合lidar数据，计算下介休建筑物的平均高度",
        [
            {"id": "optical", "uri": "/data/jiexiu.tif", "role": "optical", "kind": "raster"},
            {"id": "ndsm", "uri": "/data/jiexiu_ndsm.tif", "role": "lidar_ndsm", "kind": "raster"},
        ],
    )
    building_plan = _planner("building_instance_segmentation").plan(building)
    assert [node.tool for node in building_plan.nodes] == ["model_inference", "vector_surface_height_stats"]
    assert building_plan.nodes[-1].arguments["statistic"] == "mean"

    forest = _task(
        "提取下介休林地，结合lidar数据，计算下林地的最高高度",
        [
            {"id": "optical", "uri": "/data/jiexiu.tif", "role": "optical", "kind": "raster"},
            {"id": "chm", "uri": "/data/chm.tif", "role": "lidar_chm", "kind": "raster"},
        ],
    )
    forest_plan = _planner("forest_segmentation").plan(forest)
    assert [node.tool for node in forest_plan.nodes] == ["model_inference", "vector_surface_height_stats"]
    assert forest_plan.nodes[-1].arguments["statistic"] == "max"

    optimize = _task(
        "提取下介休林地、东营水体、日照房屋，都做下矢量优化",
        [
            {"id": "jiexiu", "uri": "/data/jiexiu.tif", "role": "介休光学", "kind": "raster"},
            {"id": "dongying", "uri": "/data/dongying.tif", "role": "东营光学", "kind": "raster"},
            {"id": "rizhao", "uri": "/data/rizhao.tif", "role": "日照光学", "kind": "raster"},
        ],
    )
    optimize_plan = _planner("forest_segmentation", "water_body_segmentation", "building_instance_segmentation").plan(optimize)
    inference_inputs = {
        node.arguments["capability"]: node.inputs["input"]
        for node in optimize_plan.nodes
        if node.tool == "model_inference"
    }
    assert inference_inputs == {
        "forest_segmentation": "asset:jiexiu",
        "water_body_segmentation": "asset:dongying",
        "building_instance_segmentation": "asset:rizhao",
    }
    assert sum(node.tool == "vector_export" for node in optimize_plan.nodes) == 3


def test_ecology_agriculture_flood_and_floor_plans() -> None:
    canopy = _task(
        "提取东营林地，结合 lidar 生成 CHM，统计平均树高、最高树高，郁闭度分级出图",
        [
            {"id": "optical", "uri": "/data/forest.tif", "role": "东营光学", "kind": "raster"},
            {"id": "dsm", "uri": "/data/dsm.tif", "role": "lidar_dsm", "kind": "raster"},
            {"id": "dtm", "uri": "/data/dtm.tif", "role": "lidar_dtm", "kind": "raster"},
        ],
        {"canopy_height_threshold": 2, "canopy_closure_thresholds": [0.3, 0.7]},
    )
    canopy_plan = _planner("forest_segmentation").plan(canopy)
    assert [node.tool for node in canopy_plan.nodes] == ["model_inference", "raster_surface_difference", "vegetation_zonal_metrics"]

    slope = _task(
        "提取介休耕地，结合 lidar 坡度分析，按 <15°/15-25°/>25° 三级分类，统计各级面积并出 shp",
        [
            {"id": "optical", "uri": "/data/crop.tif", "role": "介休光学", "kind": "raster"},
            {"id": "dtm", "uri": "/data/dtm.tif", "role": "lidar_dtm", "kind": "raster"},
        ],
    )
    slope_plan = _planner("cultivated_land_segmentation").plan(slope)
    assert any(node.tool == "cropland_slope_classify" for node in slope_plan.nodes)

    flood = _task(
        "提取水体，结合 DEM 圈定 50 年一遇淹没范围，叠加建筑物做受影响房屋统计",
        [
            {"id": "optical", "uri": "/data/optical.tif", "role": "optical", "kind": "raster"},
            {"id": "dem", "uri": "/data/dem.tif", "role": "dem", "kind": "raster"},
            {"id": "buildings", "uri": "/data/buildings.shp", "role": "building", "kind": "vector"},
        ],
        {"flood_level_m": 12.5},
    )
    flood_plan = _planner("water_body_segmentation").plan(flood)
    assert [node.tool for node in flood_plan.nodes][-3:] == ["dem_connected_inundation", "vector_clip", "vector_stats"]

    floors = _task(
        "提取建筑物，结合 lidar 反演楼层，输出带层数属性的 shp 并统计高层/多层/低层占比",
        [
            {"id": "optical", "uri": "/data/building.tif", "role": "optical", "kind": "raster"},
            {"id": "ndsm", "uri": "/data/ndsm.tif", "role": "lidar_ndsm", "kind": "raster"},
        ],
        {"floor_height_m": 3.0, "low_max_floors": 3, "mid_max_floors": 6},
    )
    floor_plan = _planner("building_instance_segmentation").plan(floors)
    assert any(node.tool == "building_floor_estimate" for node in floor_plan.nodes)

    default_floors = _task(
        "提取建筑物，结合 lidar 反演楼层并统计高层/多层/低层占比",
        [
            {"id": "optical", "uri": "/data/building.tif", "role": "optical", "kind": "raster"},
            {"id": "ndsm", "uri": "/data/ndsm.tif", "role": "lidar_ndsm", "kind": "raster"},
        ],
    )
    default_floor_plan = _planner("building_instance_segmentation").plan(default_floors)
    default_floor_node = next(node for node in default_floor_plan.nodes if node.tool == "building_floor_estimate")
    assert default_floor_node.arguments["floor_height_m"] == 3.0
    assert default_floor_node.arguments["low_max_floors"] == 3
    assert default_floor_node.arguments["mid_max_floors"] == 9
    assert not default_floor_plan.missing_requirements


def test_lai_biomass_crop_growth_strata_and_missing_inputs() -> None:
    inversion = _task(
        "林地提取后结合 lidar 反演叶面积指数（LAI）、生物量并估算碳储量",
        [
            {"id": "optical", "uri": "/data/forest.tif", "role": "multispectral", "kind": "raster"},
            {"id": "lidar", "uri": "/data/forest.laz", "role": "lidar", "kind": "pointcloud"},
        ],
        {"biomass_field": "bio_mg_ha", "biomass_is_density": True},
    )
    inversion_plan = _planner("forest_segmentation", "lai_inversion", "biomass_estimation").plan(inversion)
    capabilities = [node.arguments.get("capability") for node in inversion_plan.nodes if node.tool == "model_inference"]
    assert capabilities == ["forest_segmentation", "lai_inversion", "biomass_estimation"]
    assert any(node.tool == "forest_carbon_stock" for node in inversion_plan.nodes)

    growth = _task(
        "农田结合 lidar 估算作物株高、长势分级",
        [
            {"id": "optical", "uri": "/data/crop.tif", "role": "optical", "kind": "raster"},
            {"id": "chm", "uri": "/data/crop_chm.tif", "role": "lidar_chm", "kind": "raster"},
        ],
        {"crop_growth_thresholds": [0.5, 1.0]},
    )
    growth_plan = _planner("cultivated_land_segmentation").plan(growth)
    assert any(node.tool == "vegetation_zonal_metrics" for node in growth_plan.nodes)

    strata = _task(
        "区分乔木/灌木/草地（基于 lidar 高度分层）",
        [{"id": "chm", "uri": "/data/chm.tif", "role": "lidar_chm", "kind": "raster"}],
        {"vegetation_height_thresholds": [0.5, 3.0]},
    )
    strata_plan = _planner().plan(strata)
    assert [node.tool for node in strata_plan.nodes] == ["raster_height_strata"]

    missing_quality = _planner("water_quality_retrieval").plan(
        _task("分析水质并给出最差位置点", [{"id": "image", "uri": "/data/a.tif", "kind": "raster"}])
    )
    assert any("worse_direction" in item for item in missing_quality.missing_requirements)

    missing_flood = _planner("water_body_segmentation").plan(
        _task(
            "提取水体，结合DEM圈定50年一遇淹没范围",
            [
                {"id": "image", "uri": "/data/a.tif", "role": "optical", "kind": "raster"},
                {"id": "dem", "uri": "/data/dem.tif", "role": "dem", "kind": "raster"},
            ],
        )
    )
    assert any("flood_level_m" in item for item in missing_flood.missing_requirements)


def _settings(tmp_path: Path) -> Settings:
    return Settings(output_root=tmp_path / "out", model_registry_path=tmp_path / "models.json", allowed_data_roots=[tmp_path])


def _write_raster(path: Path, data: np.ndarray) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=str(data.dtype),
        crs="EPSG:3857",
        transform=from_origin(0, data.shape[0], 1, 1),
        nodata=-9999,
    ) as dst:
        dst.write(data, 1)


def test_centerline_width_boundary_and_extreme_points_execute(tmp_path: Path) -> None:
    river = tmp_path / "river.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 100, 20)], crs="EPSG:3857").to_file(river, driver="GPKG")
    quality = tmp_path / "quality.tif"
    values = np.arange(10_000, dtype="float32").reshape(100, 100)
    _write_raster(quality, values)
    agent = AnalysisAgent(_settings(tmp_path))
    result = agent.handle(
        {
            "taskId": "advanced-vector",
            "messageContent": {
                "prompt": "中心线宽度边界和极值点",
                "inputs": [
                    {"id": "river", "uri": str(river), "kind": "vector"},
                    {"id": "quality", "uri": str(quality), "kind": "raster"},
                ],
                "workflow": {
                    "name": "advanced",
                    "nodes": [
                        {"id": "n1", "tool": "vector_centerline", "inputs": {"input": "asset:river"}, "arguments": {"resolution": 1, "min_branch_length": 3}},
                        {"id": "n2", "tool": "vector_width_analysis", "depends_on": ["n1"], "inputs": {"polygons": "asset:river", "centerline": "node:n1"}, "arguments": {"sample_interval": 5}},
                        {"id": "n3", "tool": "vector_boundary_lines", "inputs": {"input": "asset:river"}},
                        {"id": "n4", "tool": "raster_extreme_points", "inputs": {"input": "asset:quality"}, "arguments": {"worse_direction": "high", "count": 3, "min_separation_pixels": 10}},
                    ],
                },
            },
        }
    )
    assert result.status == "completed", (result.error, result.missing_requirements, result.warnings)
    assert result.metrics["n2"]["maximum_width_m"] > 15
    assert result.metrics["n4"]["point_count"] == 3


def test_chm_vegetation_slope_and_floor_tools_execute(tmp_path: Path) -> None:
    polygons = tmp_path / "areas.gpkg"
    gpd.GeoDataFrame({"id": [1, 2]}, geometry=[box(0, 0, 50, 100), box(50, 0, 100, 100)], crs="EPSG:3857").to_file(polygons, driver="GPKG")
    dsm = tmp_path / "dsm.tif"
    dtm = tmp_path / "dtm.tif"
    surface = np.full((100, 100), 15, dtype="float32")
    surface[:, 50:] = 30
    ground = np.zeros((100, 100), dtype="float32")
    ground += np.linspace(0, 30, 100, dtype="float32")[:, None]
    _write_raster(dsm, surface + ground)
    _write_raster(dtm, ground)
    agent = AnalysisAgent(_settings(tmp_path))
    result = agent.handle(
        {
            "taskId": "lidar-ecology",
            "messageContent": {
                "prompt": "CHM植被结构坡度和楼层",
                "inputs": [
                    {"id": "polygons", "uri": str(polygons), "kind": "vector"},
                    {"id": "dsm", "uri": str(dsm), "kind": "raster"},
                    {"id": "dtm", "uri": str(dtm), "kind": "raster"},
                ],
                "workflow": {
                    "name": "lidar",
                    "nodes": [
                        {"id": "n1", "tool": "raster_surface_difference", "inputs": {"surface": "asset:dsm", "ground": "asset:dtm"}},
                        {"id": "n2", "tool": "vegetation_zonal_metrics", "depends_on": ["n1"], "inputs": {"polygons": "asset:polygons", "height": "node:n1"}, "arguments": {"cover_height_threshold": 10, "class_thresholds": [0.3, 0.7]}},
                        {"id": "n3", "tool": "cropland_slope_classify", "inputs": {"cropland": "asset:polygons", "dem": "asset:dtm"}, "arguments": {"slope_thresholds": [15, 25]}},
                        {"id": "n4", "tool": "vector_surface_height_stats", "inputs": {"polygons": "asset:polygons", "surface": "asset:dsm", "ground": "asset:dtm"}, "arguments": {"statistic": "mean", "field": "avg_h_m"}},
                        {"id": "n5", "tool": "building_floor_estimate", "depends_on": ["n4"], "inputs": {"input": "node:n4"}, "arguments": {"height_field": "avg_h_m", "floor_height_m": 3, "low_max_floors": 3, "mid_max_floors": 6}},
                    ],
                },
            },
        }
    )
    assert result.status == "completed", (result.error, result.missing_requirements, result.warnings)
    assert result.metrics["n1"]["valid_pixel_count"] > 0
    assert result.metrics["n2"]["overall_max_height_m"] >= 29
    assert result.metrics["n5"]["class_counts"] == {"高层": 1, "多层": 1}


def test_uint8_building_ndsm_is_automatically_converted_from_decimeters(tmp_path: Path) -> None:
    buildings = tmp_path / "buildings.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:3857").to_file(
        buildings,
        driver="GPKG",
    )
    ndsm = tmp_path / "N-DSM-all.tif"
    height_dn = np.full((10, 10), 180, dtype="uint8")
    height_dn[0, 0] = 220
    with rasterio.open(
        ndsm,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(0, 10, 1, 1),
    ) as destination:
        destination.write(height_dn, 1)
    agent = AnalysisAgent(_settings(tmp_path))
    result = agent.handle(
        {
            "taskId": "uint8-building-ndsm",
            "messageContent": {
                "prompt": "结合 N-DSM 统计建筑最高高度",
                "inputs": [
                    {"id": "buildings", "uri": str(buildings), "kind": "vector"},
                    {"id": "ndsm", "uri": str(ndsm), "role": "lidar_ndsm", "kind": "raster"},
                ],
                "workflow": {
                    "name": "uint8-height",
                    "nodes": [
                        {
                            "id": "height",
                            "tool": "vector_surface_height_stats",
                            "inputs": {"polygons": "asset:buildings", "surface": "asset:ndsm"},
                            "arguments": {"statistic": "max", "input_is_height": True},
                        }
                    ],
                },
            },
        }
    )

    assert result.status == "completed", (result.error, result.missing_requirements, result.warnings)
    assert result.metrics["height"]["overall_max_m"] == 22.0
    assert result.metrics["height"]["height_scale"] == 0.1
    assert result.metrics["height"]["height_scale_source"] == "inferred_uint8_decimeter"
    assert "220→22.0m" in result.metrics["height"]["conversion_basis"]
    assert any("自动高度单位换算" in warning for warning in result.warnings)


def test_connected_inundation_and_carbon_execute(tmp_path: Path) -> None:
    dem = tmp_path / "dem.tif"
    _write_raster(dem, np.zeros((20, 20), dtype="float32"))
    water = tmp_path / "water.gpkg"
    forest = tmp_path / "biomass.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:3857").to_file(water, driver="GPKG")
    gpd.GeoDataFrame({"bio_mg_ha": [100.0]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:3857").to_file(forest, driver="GPKG")
    agent = AnalysisAgent(_settings(tmp_path))
    result = agent.handle(
        {
            "taskId": "flood-carbon",
            "messageContent": {
                "prompt": "淹没与碳储量",
                "inputs": [
                    {"id": "dem", "uri": str(dem), "kind": "raster"},
                    {"id": "water", "uri": str(water), "kind": "vector"},
                    {"id": "forest", "uri": str(forest), "kind": "vector"},
                ],
                "workflow": {
                    "name": "flood-carbon",
                    "nodes": [
                        {"id": "n1", "tool": "dem_connected_inundation", "inputs": {"dem": "asset:dem", "water": "asset:water"}, "arguments": {"flood_level_m": 1}},
                        {"id": "n2", "tool": "forest_carbon_stock", "inputs": {"input": "asset:forest"}, "arguments": {"biomass_field": "bio_mg_ha", "biomass_is_density": True, "carbon_fraction": 0.47}},
                    ],
                },
            },
        }
    )
    assert result.status == "completed", (result.error, result.missing_requirements, result.warnings)
    assert result.metrics["n1"]["inundated_area_m2"] == 400
    assert abs(result.metrics["n2"]["total_carbon_mg"] - 0.47) < 1e-6
