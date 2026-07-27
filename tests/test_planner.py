from pathlib import Path

from agent.config import Settings
from agent.models import ModelRegistry, ModelSpec
from agent.planner import Planner
from agent.schemas import TaskRequest, WorkflowPlan
from agent.tools import build_tool_registry


def planner() -> Planner:
    settings = Settings(output_root=Path("outputs"), deepseek_api_key=None)
    return Planner(settings, build_tool_registry(), ModelRegistry([]))


def test_rule_plan_area_filter() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "t1",
            "messageContent": {
                "prompt": "去除400平米以下的图斑",
                "inputs": [{"id": "building", "uri": "/data/building.shp", "kind": "vector"}],
            },
        }
    )
    plan = planner().plan(task)
    assert plan.nodes[0].tool == "vector_filter_area"
    assert plan.nodes[0].arguments["min_area"] == 400


def test_ndvi_requires_band_metadata() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "t2",
            "messageContent": {
                "prompt": "计算 NDVI",
                "inputs": [{"id": "image", "uri": "/data/a.tif", "kind": "raster"}],
            },
        }
    )
    plan = planner().plan(task)
    assert "近红外" in plan.missing_requirements[0]


def test_rule_plan_vector_total_area() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "area-total",
            "messageContent": {
                "prompt": "对这个 shp 计算下总面积",
                "inputs": [{"id": "parcel", "uri": "/data/parcel.shp", "kind": "vector"}],
            },
        }
    )

    plan = planner().plan(task)

    assert not plan.missing_requirements
    assert plan.nodes[0].tool == "vector_stats"


def test_explicit_workflow() -> None:
    task = TaskRequest(
        prompt="执行",
        workflow={
            "name": "x",
            "nodes": [{"id": "n1", "tool": "inspect_asset", "inputs": {"input": "asset:a"}}],
        },
    )
    plan = planner().plan(task)
    assert plan.nodes[0].tool == "inspect_asset"


def test_raster_inspect_metrics_to_vector_buffer_is_rewritten() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "raster-center-buffer",
            "messageContent": {
                "prompt": "以影像中心点生成5km缓冲区",
                "inputs": [{"id": "image", "uri": "/data/image.tif", "kind": "raster"}],
                "workflow": {
                    "name": "center-buffer",
                    "nodes": [
                        {"id": "inspect", "tool": "inspect_asset", "inputs": {"input": "asset:image"}},
                        {
                            "id": "buffer",
                            "tool": "vector_buffer",
                            "depends_on": ["inspect"],
                            "inputs": {"input": "node:inspect#metrics"},
                            "arguments": {"distance": 5000},
                        },
                    ],
                },
            },
        }
    )

    plan = planner().plan(task)

    assert plan.nodes[1].tool == "raster_center_buffer"
    assert plan.nodes[1].inputs == {"input": "asset:image"}
    assert plan.nodes[1].arguments["distance"] == 5000
    assert not plan.missing_requirements


def test_unknown_asset_reference_becomes_missing_requirement() -> None:
    task = TaskRequest(
        prompt="对我上传的 shp 增加面积字段",
        workflow={
            "name": "area",
            "nodes": [
                {
                    "id": "n1",
                    "tool": "vector_add_area",
                    "inputs": {"input": "asset:0"},
                    "arguments": {"field": "area_m2"},
                }
            ],
        },
    )

    plan = planner().plan(task)

    assert any("asset:0" in item and "请上传对应数据后重试" in item for item in plan.missing_requirements)


def test_unsolicited_vector_optimization_is_removed_and_dependencies_are_rewired() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "no-optimization-requested",
            "messageContent": {
                "prompt": "从多组影像提取建筑和道路并输出矢量",
                "inputs": [{"id": "image", "uri": "/data/images", "kind": "directory"}],
            },
        }
    )
    plan = WorkflowPlan.model_validate(
        {
            "name": "building-road",
            "nodes": [
                {"id": "building", "tool": "categorical_mask_to_vector", "inputs": {"input": "asset:image"}, "arguments": {"class_value": 1}},
                {"id": "road", "tool": "categorical_mask_to_vector", "inputs": {"input": "asset:image"}, "arguments": {"class_value": 2}},
                {
                    "id": "opt_building",
                    "tool": "model_inference",
                    "depends_on": ["building"],
                    "inputs": {"input": "node:building"},
                    "arguments": {"capability": "building_vector_optimization"},
                },
                {
                    "id": "opt_road",
                    "tool": "model_inference",
                    "depends_on": ["road"],
                    "inputs": {"input": "node:road"},
                    "arguments": {"capability": "vector_optimization"},
                },
                {
                    "id": "merge",
                    "tool": "vector_merge",
                    "depends_on": ["opt_building", "opt_road"],
                    "inputs": {"input": ["node:opt_building", "node:opt_road"]},
                },
            ],
        }
    )

    Planner._remove_unsolicited_vector_optimization(task, plan)

    assert [node.id for node in plan.nodes] == ["building", "road", "merge"]
    assert plan.nodes[-1].inputs["input"] == ["node:building", "node:road"]
    assert plan.nodes[-1].depends_on == ["building", "road"]


def test_unrequested_building_road_merge_becomes_separate_exports() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "separate-classes",
            "messageContent": {
                "prompt": "从多组影像提取建筑和道路并输出矢量",
                "inputs": [{"id": "mask", "uri": "/data/mask.tif", "kind": "raster"}],
            },
        }
    )
    plan = WorkflowPlan.model_validate(
        {
            "name": "separate-classes",
            "nodes": [
                {"id": "building", "tool": "categorical_mask_to_vector", "inputs": {"input": "asset:mask"}, "arguments": {"class_value": 1, "class_name": "建筑"}},
                {"id": "road", "tool": "categorical_mask_to_vector", "inputs": {"input": "asset:mask"}, "arguments": {"class_value": 2, "class_name": "道路"}},
                {"id": "merge", "tool": "vector_merge", "depends_on": ["building", "road"], "inputs": {"input": ["node:building#artifacts", "node:road#artifacts"]}},
                {"id": "export", "tool": "vector_export", "depends_on": ["merge"], "inputs": {"input": "node:merge#artifacts"}, "arguments": {"format": "shp"}},
            ],
        }
    )

    Planner._separate_unrequested_class_outputs(task, plan)

    assert [node.tool for node in plan.nodes] == [
        "categorical_mask_to_vector",
        "categorical_mask_to_vector",
        "vector_export",
        "vector_export",
    ]
    assert plan.nodes[2].inputs["input"] == "node:building"
    assert plan.nodes[3].inputs["input"] == "node:road"


def test_artifact_lists_are_limited_to_batch_aware_tools() -> None:
    plan = WorkflowPlan.model_validate(
        {
            "name": "artifact-selectors",
            "nodes": [
                {"id": "model", "tool": "model_inference", "inputs": {"input": "asset:images"}, "arguments": {"capability": "landcover_classification"}},
                {"id": "building", "tool": "categorical_mask_to_vector", "depends_on": ["model"], "inputs": {"input": "node:model#artifacts"}, "arguments": {"class_value": 1}},
                {"id": "export", "tool": "vector_export", "depends_on": ["building"], "inputs": {"input": "node:building#artifacts"}, "arguments": {"format": "shp"}},
            ],
        }
    )

    Planner._normalize_single_artifact_inputs(plan)

    assert plan.nodes[1].inputs["input"] == "node:model#artifacts"
    assert plan.nodes[2].inputs["input"] == "node:building"


def test_deepseek_two_tif_directory_plan_is_replaced_with_overlap_tool() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "directory-overlap",
            "messageContent": {
                "prompt": "检查两个TIF数据是否有相交区并计算面积",
                "inputs": [{"id": "data_input_dir1", "uri": "/data/two-tifs", "kind": "directory"}],
            },
        }
    )
    plan = WorkflowPlan.model_validate(
        {
            "name": "bad-deepseek-plan",
            "missing_requirements": ["当前仅有一个资产ID，无法区分两个TIF"],
            "assumptions": ["假设有效像元值为1"],
            "nodes": [
                {"id": "n1", "tool": "categorical_mask_to_vector", "inputs": {"input": "asset:data_input_dir1"}, "arguments": {"class_value": 1}}
            ],
        }
    )

    Planner._normalize_raster_overlap_workflow(task, plan)

    assert not plan.missing_requirements
    assert [node.tool for node in plan.nodes] == ["raster_overlap_area"]
    assert plan.nodes[0].inputs["input"] == "asset:data_input_dir1"
    assert all("有效像元值为1" not in item for item in plan.assumptions)


def test_mixed_optical_ndsm_directory_is_bound_to_forest_height_workflow(tmp_path: Path) -> None:
    optical = tmp_path / "Tile_9_wgs84.tif"
    ndsm = tmp_path / "N-DSM-all.tif"
    optical.write_bytes(b"not-a-real-raster")
    ndsm.write_bytes(b"not-a-real-raster")
    (tmp_path / "Tile_9_wgs84.tif.aux.xml").write_text("<xml/>", encoding="utf-8")
    (tmp_path / "N-DSM-all.tif.ovr").write_bytes(b"overview")
    task = TaskRequest.from_message(
        {
            "taskId": "forest-directory-height",
            "messageContent": {
                "prompt": "提取林地，结合lidar数据，计算林地最高高度",
                "inputs": [{"id": "data_input_dir1", "uri": str(tmp_path), "kind": "directory"}],
            },
        }
    )
    settings = Settings(output_root=tmp_path / "outputs", deepseek_api_key=None)
    models = ModelRegistry(
        [
            ModelSpec(
                id="all-class",
                title="七分类",
                capabilities=["forest_segmentation"],
                output_kind="raster",
            )
        ]
    )

    plan = Planner(settings, build_tool_registry(), models).plan(task)

    discovered = [asset for asset in task.inputs if asset.metadata.get("discovered_from_directory")]
    assert {(Path(asset.uri).name, asset.role) for asset in discovered} == {
        ("Tile_9_wgs84.tif", "optical"),
        ("N-DSM-all.tif", "lidar_ndsm"),
    }
    assert [node.tool for node in plan.nodes] == [
        "model_inference",
        "categorical_mask_to_vector",
        "vector_surface_height_stats",
    ]
    by_id = {asset.id: asset for asset in task.inputs}
    optical_id = plan.nodes[0].inputs["input"].removeprefix("asset:")
    assert Path(by_id[optical_id].uri).name == "Tile_9_wgs84.tif"
    assert plan.nodes[1].inputs["input"] == "node:forest_model#artifacts"
    height_node = plan.nodes[2]
    surface_id = height_node.inputs["surface"].removeprefix("asset:")
    assert Path(by_id[surface_id].uri).name == "N-DSM-all.tif"
    assert height_node.inputs["polygons"] == "node:forest_vector"
    assert height_node.arguments["input_is_height"] is True
    assert not plan.missing_requirements


def test_plain_optical_tile_directory_remains_one_batch_asset(tmp_path: Path) -> None:
    for index in range(5):
        (tmp_path / f"Tile_{index}.tif").write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "optical-batch",
            "messageContent": {
                "prompt": "提取影像中的建筑、道路",
                "inputs": [{"id": "data_input_dir1", "uri": str(tmp_path), "kind": "directory"}],
            },
        }
    )

    Planner._enrich_directory_assets(task)

    assert len(task.inputs) == 1
    assert task.inputs[0].kind.value == "directory"
    assert task.inputs[0].metadata["discovered_raster_roles"] == ["optical"]
    assert task.inputs[0].metadata["discovered_raster_count"] == 5


def test_mixed_directory_stages_every_optical_tile_before_forest_model(tmp_path: Path) -> None:
    for index in range(3):
        (tmp_path / f"Tile_{index}_wgs84.tif").write_bytes(b"not-a-real-raster")
    (tmp_path / "N-DSM-all.tif").write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "mixed-optical-batch-height",
            "messageContent": {
                "prompt": "提取林地，结合lidar数据，计算林地最高高度",
                "inputs": [{"id": "data_input_dir1", "uri": str(tmp_path), "kind": "directory"}],
            },
        }
    )
    settings = Settings(output_root=tmp_path / "outputs", deepseek_api_key=None)
    models = ModelRegistry(
        [ModelSpec(id="all-class", title="七分类", capabilities=["forest_segmentation"], output_kind="raster")]
    )

    plan = Planner(settings, build_tool_registry(), models).plan(task)

    assert [node.tool for node in plan.nodes] == [
        "raster_stage_collection",
        "model_inference",
        "categorical_mask_to_vector",
        "vector_surface_height_stats",
    ]
    staged_inputs = plan.nodes[0].inputs["rasters"]
    assert len(staged_inputs) == 3
    by_id = {asset.id: asset for asset in task.inputs}
    assert {
        Path(by_id[value.removeprefix("asset:")].uri).name for value in staged_inputs
    } == {
        "Tile_0_wgs84.tif",
        "Tile_1_wgs84.tif",
        "Tile_2_wgs84.tif",
    }
    assert plan.nodes[1].inputs["input"] == "node:forest_optical_batch"
    assert plan.nodes[1].depends_on == ["forest_optical_batch"]
    assert not plan.missing_requirements


def test_separate_optical_directory_and_ndsm_file_use_batch_directory_directly(tmp_path: Path) -> None:
    optical_dir = tmp_path / "optical"
    optical_dir.mkdir()
    for index in range(3):
        (optical_dir / f"Tile_{index}.tif").write_bytes(b"not-a-real-raster")
    ndsm = tmp_path / "N-DSM-all.tif"
    ndsm.write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "separate-optical-directory-height",
            "messageContent": {
                "prompt": "提取林地，结合lidar数据，计算林地最高高度",
                "inputs": [
                    {"id": "data_input_dir1", "uri": str(optical_dir), "kind": "directory"},
                    {"id": "data_input_dir2", "uri": str(ndsm), "kind": "raster"},
                ],
            },
        }
    )
    settings = Settings(output_root=tmp_path / "outputs", deepseek_api_key=None)
    models = ModelRegistry(
        [ModelSpec(id="all-class", title="七分类", capabilities=["forest_segmentation"], output_kind="raster")]
    )

    plan = Planner(settings, build_tool_registry(), models).plan(task)

    assert [node.tool for node in plan.nodes] == [
        "model_inference",
        "categorical_mask_to_vector",
        "vector_surface_height_stats",
    ]
    assert plan.nodes[0].inputs["input"] == "asset:data_input_dir1"
    assert plan.nodes[2].inputs["surface"] == "asset:data_input_dir2"
    assert plan.nodes[2].arguments["input_is_height"] is True
    assert not plan.missing_requirements


def test_separate_optical_and_ndsm_directories_are_bound_automatically(tmp_path: Path) -> None:
    optical_dir = tmp_path / "optical"
    height_dir = tmp_path / "height"
    optical_dir.mkdir()
    height_dir.mkdir()
    for index in range(2):
        (optical_dir / f"Tile_{index}.tif").write_bytes(b"not-a-real-raster")
    (height_dir / "N-DSM-all.tif").write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "separate-optical-height-directories",
            "messageContent": {
                "prompt": "提取林地，结合lidar数据，计算林地最高高度",
                "inputs": [
                    {"id": "data_input_dir1", "uri": str(optical_dir), "kind": "directory"},
                    {"id": "data_input_dir2", "uri": str(height_dir), "kind": "directory"},
                ],
            },
        }
    )
    settings = Settings(output_root=tmp_path / "outputs", deepseek_api_key=None)
    models = ModelRegistry(
        [ModelSpec(id="all-class", title="七分类", capabilities=["forest_segmentation"], output_kind="raster")]
    )

    plan = Planner(settings, build_tool_registry(), models).plan(task)

    assert [node.tool for node in plan.nodes] == [
        "model_inference",
        "categorical_mask_to_vector",
        "vector_surface_height_stats",
    ]
    assert plan.nodes[0].inputs["input"] == "asset:data_input_dir1"
    surface_ref = plan.nodes[2].inputs["surface"]
    surface_id = surface_ref.removeprefix("asset:")
    surface = next(asset for asset in task.inputs if asset.id == surface_id)
    assert Path(surface.uri).name == "N-DSM-all.tif"
    assert plan.nodes[2].arguments["input_is_height"] is True
    assert not plan.missing_requirements


def test_mixed_directory_building_floor_plan_uses_only_optical_inputs_and_defaults(tmp_path: Path) -> None:
    (tmp_path / "Tile_12_wgs84.tif").write_bytes(b"not-a-real-raster")
    (tmp_path / "Tile_9_wgs84.tif").write_bytes(b"not-a-real-raster")
    (tmp_path / "N-DSM-all.tif").write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "building-floor-directory",
            "messageContent": {
                "prompt": "提取建筑物，结合 lidar 反演楼层，输出带层数属性的 shp 并统计高层/多层/低层占比",
                "inputs": [{"id": "data_input_dir1", "uri": str(tmp_path), "kind": "directory"}],
            },
        }
    )
    settings = Settings(output_root=tmp_path / "outputs", deepseek_api_key=None)
    models = ModelRegistry(
        [
            ModelSpec(
                id="all-class",
                title="七分类",
                capabilities=["building_instance_segmentation"],
                output_kind="raster",
            )
        ]
    )

    plan = Planner(settings, build_tool_registry(), models).plan(task)

    assert [node.tool for node in plan.nodes] == [
        "raster_stage_collection",
        "model_inference",
        "categorical_mask_to_vector",
        "vector_surface_height_stats",
        "building_floor_estimate",
    ]
    by_id = {asset.id: asset for asset in task.inputs}
    staged = plan.nodes[0].inputs["rasters"]
    assert {
        Path(by_id[value.removeprefix("asset:")].uri).name for value in staged
    } == {
        "Tile_12_wgs84.tif",
        "Tile_9_wgs84.tif",
    }
    assert all("N-DSM" not in Path(by_id[value.removeprefix("asset:")].uri).name for value in staged)
    assert plan.nodes[1].inputs["input"] == "node:building_optical_batch"
    assert plan.nodes[3].arguments["statistic"] == "mean"
    assert plan.nodes[3].arguments["auto_height_scale"] is True
    assert plan.nodes[3].arguments["all_touched"] is True
    assert plan.nodes[4].arguments["floor_height_m"] == 3.0
    assert plan.nodes[4].arguments["low_max_floors"] == 3
    assert plan.nodes[4].arguments["mid_max_floors"] == 9
    assert any("探索性默认值" in item for item in plan.assumptions)
    assert not plan.missing_requirements


def test_valid_floor_defaults_are_not_blocking_requirements() -> None:
    task = TaskRequest(prompt="反演楼层")
    plan = WorkflowPlan.model_validate(
        {
            "name": "floor-defaults",
            "nodes": [
                {
                    "id": "floor",
                    "tool": "building_floor_estimate",
                    "inputs": {"input": "asset:buildings"},
                    "arguments": {
                        "height_field": "avg_h_m",
                        "floor_height_m": 3.0,
                        "low_max_floors": 3,
                        "mid_max_floors": 9,
                    },
                }
            ],
            "missing_requirements": [
                "平均层高（floor_height_m）未由用户指定，暂用默认值3.0米，需用户确认",
                "低层/多层/高层分类标准未由用户指定，暂用默认值3层/9层，需用户确认",
            ],
        }
    )

    Planner._accept_default_floor_parameters(task, plan)

    assert not plan.missing_requirements
    assert any("不再阻断任务" in item for item in plan.assumptions)


def test_mixed_directory_forest_closure_plan_uses_defaults_without_blocking(tmp_path: Path) -> None:
    (tmp_path / "Tile_12_wgs84.tif").write_bytes(b"not-a-real-raster")
    (tmp_path / "Tile_9_wgs84.tif").write_bytes(b"not-a-real-raster")
    (tmp_path / "N-DSM-all.tif").write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "forest-closure-directory",
            "messageContent": {
                "prompt": "提取林地，结合 lidar 生成 CHM，统计平均树高、最高树高，郁闭度分级出图",
                "inputs": [{"id": "data_input_dir1", "uri": str(tmp_path), "kind": "directory"}],
            },
        }
    )
    settings = Settings(output_root=tmp_path / "outputs", deepseek_api_key=None)
    models = ModelRegistry(
        [
            ModelSpec(
                id="all-class",
                title="七分类",
                capabilities=["forest_segmentation"],
                output_kind="raster",
            )
        ]
    )

    plan = Planner(settings, build_tool_registry(), models).plan(task)

    assert [node.tool for node in plan.nodes] == [
        "raster_stage_collection",
        "model_inference",
        "categorical_mask_to_vector",
        "vegetation_zonal_metrics",
    ]
    by_id = {asset.id: asset for asset in task.inputs}
    staged = plan.nodes[0].inputs["rasters"]
    assert {
        Path(by_id[value.removeprefix("asset:")].uri).name for value in staged
    } == {
        "Tile_12_wgs84.tif",
        "Tile_9_wgs84.tif",
    }
    structure = plan.nodes[-1]
    assert structure.inputs["height"].startswith("asset:data_input_dir1_lidar_ndsm")
    assert structure.arguments["cover_height_threshold"] == 2.0
    assert structure.arguments["class_thresholds"] == [0.4, 0.7]
    assert structure.arguments["auto_height_scale"] is True
    assert not plan.missing_requirements
    assert any("0.4/0.7" in item for item in plan.assumptions)


def test_valid_canopy_defaults_are_not_blocking_requirements() -> None:
    task = TaskRequest(prompt="林地郁闭度分级出图")
    plan = WorkflowPlan.model_validate(
        {
            "name": "closure-defaults",
            "nodes": [
                {
                    "id": "closure",
                    "tool": "vegetation_zonal_metrics",
                    "inputs": {
                        "polygons": "asset:forest",
                        "height": "asset:chm",
                    },
                    "arguments": {
                        "cover_height_threshold": 2.0,
                        "classification_metric": "closure",
                        "class_thresholds": [0.4, 0.7],
                        "class_labels": ["低", "中", "高"],
                    },
                }
            ],
            "missing_requirements": [
                "郁闭度分级所需的 cover_height_threshold（2米）和 "
                "class_thresholds（0.4, 0.7）为默认值，用户未指定，需确认是否适用本地树种和物候期。"
            ],
        }
    )

    Planner._accept_executable_default_parameters(task, plan)

    assert not plan.missing_requirements
    assert any("探索性口径" in item for item in plan.assumptions)


def test_critical_flood_level_is_not_removed_by_default_policy() -> None:
    task = TaskRequest(prompt="计算50年一遇淹没范围")
    requirement = "DEM不能独立推出50年一遇水位，请提供 flood_level_m"
    plan = WorkflowPlan.model_validate(
        {
            "name": "flood",
            "nodes": [],
            "missing_requirements": [requirement],
        }
    )

    Planner._accept_executable_default_parameters(task, plan)

    assert plan.missing_requirements == [requirement]


def _cropland_directory_planner(tmp_path: Path) -> Planner:
    settings = Settings(output_root=tmp_path / "outputs", deepseek_api_key=None)
    models = ModelRegistry(
        [
            ModelSpec(
                id="all-class",
                title="七分类",
                capabilities=["cultivated_land_segmentation"],
                output_kind="raster",
            )
        ]
    )
    return Planner(settings, build_tool_registry(), models)


def test_mixed_directory_cropland_slope_uses_only_dtm_for_terrain(tmp_path: Path) -> None:
    source = tmp_path / "slope"
    source.mkdir()
    for filename in ("Tile_9_wgs84.tif", "Tile_12_wgs84.tif", "terrain_DTM.tif"):
        (source / filename).write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "cropland-slope",
            "messageContent": {
                "prompt": "提取Tile数据里面的耕地，结合 lidar 坡度分析，按 <15°/15-25°/>25° 三级分类，统计各级面积并出 shp",
                "inputs": [{"id": "data_input_dir1", "uri": str(source), "kind": "directory"}],
            },
        }
    )

    plan = _cropland_directory_planner(tmp_path).plan(task)

    assert [node.tool for node in plan.nodes] == [
        "raster_stage_collection",
        "model_inference",
        "categorical_mask_to_vector",
        "cropland_slope_classify",
    ]
    by_id = {asset.id: asset for asset in task.inputs}
    staged = plan.nodes[0].inputs["rasters"]
    assert {
        Path(by_id[value.removeprefix("asset:")].uri).name for value in staged
    } == {
        "Tile_9_wgs84.tif",
        "Tile_12_wgs84.tif",
    }
    slope = plan.nodes[-1]
    assert Path(by_id[slope.inputs["dem"].removeprefix("asset:")].uri).name == "terrain_DTM.tif"
    assert slope.arguments["slope_thresholds"] == [15, 25]
    assert not plan.missing_requirements


def test_cropland_slope_does_not_treat_ndsm_as_ground_dem(tmp_path: Path) -> None:
    source = tmp_path / "ndsm-only"
    source.mkdir()
    (source / "Tile_9_wgs84.tif").write_bytes(b"not-a-real-raster")
    (source / "N-DSM-all.tif").write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "cropland-slope-no-dem",
            "messageContent": {
                "prompt": "提取Tile数据里面的耕地，结合 lidar 坡度分析，按15和25度分类",
                "inputs": [{"id": "data_input_dir1", "uri": str(source), "kind": "directory"}],
            },
        }
    )

    plan = _cropland_directory_planner(tmp_path).plan(task)

    assert all(node.tool != "cropland_slope_classify" for node in plan.nodes)
    assert any("只有 nDSM/CHM" in item for item in plan.missing_requirements)


def test_cropland_slope_uses_smoothed_dsm_as_explicit_fallback(tmp_path: Path) -> None:
    source = tmp_path / "dsm-fallback"
    source.mkdir()
    (source / "Tile_9_wgs84.tif").write_bytes(b"not-a-real-raster")
    (source / "surface_DSM.tif").write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "cropland-slope-dsm",
            "messageContent": {
                "prompt": "提取Tile数据里面的耕地，结合 lidar 坡度分析，按15和25度分类",
                "inputs": [{"id": "data_input_dir1", "uri": str(source), "kind": "directory"}],
            },
        }
    )

    plan = _cropland_directory_planner(tmp_path).plan(task)

    slope = next(node for node in plan.nodes if node.tool == "cropland_slope_classify")
    assert slope.arguments["surface_fallback"] is True
    assert slope.arguments["surface_smoothing_m"] == 10.0
    assert slope.arguments["surface_smoothing_passes"] == 2
    assert any("DSM估算" in item for item in plan.assumptions)
    assert not plan.missing_requirements


def test_mixed_directory_uses_precomputed_ndvi_inside_cropland(tmp_path: Path) -> None:
    source = tmp_path / "precomputed-ndvi"
    source.mkdir()
    for filename in ("Tile_9_wgs84.tif", "Tile_12_wgs84.tif", "Tile_NDVI.tif"):
        (source / filename).write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "cropland-ndvi",
            "messageContent": {
                "prompt": "提取Tile数据里面的耕地，结合Tile数据NDVI数据开展分析，分析耕地作物长势，统计并出 shp",
                "inputs": [{"id": "data_input_dir1", "uri": str(source), "kind": "directory"}],
            },
        }
    )

    plan = _cropland_directory_planner(tmp_path).plan(task)

    assert [node.tool for node in plan.nodes] == [
        "raster_stage_collection",
        "model_inference",
        "categorical_mask_to_vector",
        "cropland_ndvi_classify",
    ]
    by_id = {asset.id: asset for asset in task.inputs}
    ndvi = plan.nodes[-1]
    assert Path(by_id[ndvi.inputs["ndvi"].removeprefix("asset:")].uri).name == "Tile_NDVI.tif"
    assert ndvi.arguments["ndvi_thresholds"] == [0.2, 0.5]
    assert not plan.missing_requirements


def test_optical_directory_calculates_ndvi_before_cropland_classification(tmp_path: Path) -> None:
    source = tmp_path / "multispectral"
    source.mkdir()
    for filename in ("Tile_9_multispectral.tif", "Tile_12_multispectral.tif"):
        (source / filename).write_bytes(b"not-a-real-raster")
    task = TaskRequest.from_message(
        {
            "taskId": "cropland-calculate-ndvi",
            "messageContent": {
                "prompt": "提取Tile数据里面的耕地，结合Tile数据NDVI开展分析，统计并出 shp",
                "inputs": [{"id": "data_input_dir1", "uri": str(source), "kind": "directory"}],
            },
        }
    )

    plan = _cropland_directory_planner(tmp_path).plan(task)

    assert [node.tool for node in plan.nodes] == [
        "model_inference",
        "categorical_mask_to_vector",
        "raster_ndvi",
        "cropland_ndvi_classify",
    ]
    assert plan.nodes[2].arguments["auto_detect_bands"] is True
    assert "cropland_ndvi_calculate" in plan.nodes[0].depends_on
    assert plan.nodes[3].inputs["ndvi"] == "node:cropland_ndvi_calculate#artifacts"
    assert not plan.missing_requirements
