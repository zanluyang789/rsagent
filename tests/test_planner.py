from pathlib import Path

from agent.config import Settings
from agent.models import ModelRegistry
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
