from pathlib import Path

from agent.config import Settings
from agent.models import ModelRegistry
from agent.planner import Planner
from agent.schemas import TaskRequest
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
