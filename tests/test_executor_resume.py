from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point

from agent.config import Settings
from agent.executor import WorkflowExecutor
from agent.models import ModelRegistry
from agent.registry import ToolRegistry, ToolSpec
from agent.schemas import Artifact, AssetKind, TaskRequest, ToolResult, WorkflowPlan


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        output_root=tmp_path / "state",
        allowed_data_roots=[tmp_path],
        resume_enabled=True,
    )


def _register(registry: ToolRegistry, tool_id: str, handler) -> None:
    registry.register(
        ToolSpec(id=tool_id, title=tool_id, description=tool_id),
        handler,
    )


def test_executor_reuses_successful_node_checkpoint(tmp_path: Path) -> None:
    source = tmp_path / "input.tif"
    source.write_bytes(b"input")
    output_dir = tmp_path / "output"
    calls = {"count": 0}
    tools = ToolRegistry()

    def execute_once(context, _inputs, _arguments):
        calls["count"] += 1
        output = Path(context.output_dir) / "result.txt"
        output.write_text("done", encoding="utf-8")
        return ToolResult(
            artifacts=[
                Artifact(
                    id="result",
                    uri=str(output),
                    kind=AssetKind.table,
                )
            ],
            metrics={"call_count": calls["count"]},
        )

    _register(tools, "checkpoint_tool", execute_once)
    plan = WorkflowPlan.model_validate(
        {
            "name": "checkpoint",
            "nodes": [
                {
                    "id": "n1",
                    "tool": "checkpoint_tool",
                    "inputs": {"input": "asset:image"},
                }
            ],
        }
    )

    def task(task_id: str, resume: bool = True) -> TaskRequest:
        return TaskRequest.from_message(
            {
                "taskId": task_id,
                "messageContent": {
                    "prompt": "执行相同任务",
                    "inputs": [
                        {
                            "id": "image",
                            "uri": str(source),
                            "kind": "raster",
                        }
                    ],
                    "outputDir": str(output_dir),
                    "parameters": {"resume": resume},
                },
            }
        )

    executor = WorkflowExecutor(_settings(tmp_path), tools, ModelRegistry([]))
    first = executor.execute(task("first"), plan)
    second = executor.execute(task("second"), plan)

    assert first.status == "completed"
    assert second.status == "completed"
    assert calls["count"] == 1
    assert second.metrics["n1"]["resumed_from_checkpoint"] is True
    assert (output_dir / ".agent-checkpoints" / "n1.json").is_file()

    forced = executor.execute(task("forced", resume=False), plan)

    assert forced.status == "completed"
    assert calls["count"] == 2


def test_legacy_building_height_recovery_skips_expensive_ancestors(tmp_path: Path) -> None:
    optical = tmp_path / "Tile_12_wgs84.tif"
    ndsm = tmp_path / "N-DSM-all.tif"
    optical.write_bytes(b"optical")
    ndsm.write_bytes(b"height")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    height_path = output_dir / "building_height_height_stats.shp"
    gpd.GeoDataFrame(
        {"avg_h_m": [6.0, float("nan"), 30.0]},
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0)],
        crs="EPSG:3857",
    ).to_file(height_path, encoding="utf-8")
    (output_dir / "error.log").write_text("后续重试任务被取消", encoding="utf-8")
    staged = output_dir / "stage" / "rasters"
    staged.mkdir(parents=True)
    (staged / optical.name).write_bytes(optical.read_bytes())

    calls = {
        "stage": 0,
        "model": 0,
        "vector": 0,
        "height": 0,
        "floors": 0,
    }
    tools = ToolRegistry()

    def forbidden(name: str):
        def handler(_context, _inputs, _arguments):
            calls[name] += 1
            raise AssertionError(f"{name} should have been skipped")

        return handler

    for tool_id, name in (
        ("raster_stage_collection", "stage"),
        ("model_inference", "model"),
        ("categorical_mask_to_vector", "vector"),
        ("vector_surface_height_stats", "height"),
    ):
        _register(tools, tool_id, forbidden(name))

    def floors(context, inputs, _arguments):
        calls["floors"] += 1
        assert Path(inputs["input"].uri) == height_path
        output = Path(context.output_dir) / "building_floors_building_floors.shp"
        output.write_bytes(b"floor-result")
        return ToolResult(
            artifacts=[
                Artifact(
                    id="floors",
                    uri=str(output),
                    kind=AssetKind.vector,
                )
            ],
            metrics={"completed_from_height_checkpoint": True},
        )

    _register(tools, "building_floor_estimate", floors)
    plan = WorkflowPlan.model_validate(
        {
            "name": "building floors",
            "nodes": [
                {
                    "id": "stage",
                    "tool": "raster_stage_collection",
                    "inputs": {"rasters": ["asset:optical"]},
                },
                {
                    "id": "model",
                    "tool": "model_inference",
                    "depends_on": ["stage"],
                },
                {
                    "id": "vector",
                    "tool": "categorical_mask_to_vector",
                    "depends_on": ["model"],
                },
                {
                    "id": "building_height",
                    "tool": "vector_surface_height_stats",
                    "depends_on": ["vector"],
                    "inputs": {"surface": "asset:ndsm"},
                    "arguments": {
                        "field": "avg_h_m",
                        "format": "shp",
                    },
                },
                {
                    "id": "building_floors",
                    "tool": "building_floor_estimate",
                    "depends_on": ["building_height"],
                    "inputs": {"input": "node:building_height"},
                },
            ],
        }
    )
    task = TaskRequest.from_message(
        {
            "taskId": "resume-floor",
            "messageContent": {
                "prompt": "从已有建筑高度反演楼层",
                "inputs": [
                    {
                        "id": "optical",
                        "uri": str(optical),
                        "kind": "raster",
                    },
                    {
                        "id": "ndsm",
                        "uri": str(ndsm),
                        "kind": "raster",
                    },
                ],
                "outputDir": str(output_dir),
            },
        }
    )

    result = WorkflowExecutor(
        _settings(tmp_path),
        tools,
        ModelRegistry([]),
    ).execute(task, plan)

    assert result.status == "completed"
    assert calls == {
        "stage": 0,
        "model": 0,
        "vector": 0,
        "height": 0,
        "floors": 1,
    }
    assert result.metrics["building_height"]["resumed_from_legacy_artifact"] is True
    assert result.metrics["building_floors"]["completed_from_height_checkpoint"] is True
