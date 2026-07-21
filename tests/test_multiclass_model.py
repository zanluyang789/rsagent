from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin

from agent.config import Settings
from agent.models import ModelRegistry, ModelSpec
from agent.planner import Planner
from agent.schemas import AssetKind, TaskRequest
from agent.service import AnalysisAgent
from agent.tools import build_tool_registry


def multiclass_spec() -> ModelSpec:
    return ModelSpec(
        id="all-class",
        title="七分类",
        capabilities=["building_instance_segmentation", "forest_segmentation"],
        runtime="kubernetes_job",
        image="registry/all-class:v1",
        output_kind=AssetKind.raster,
        platforms=["x86_64", "aarch64"],
        accelerators=["cpu", "npu"],
        metadata={
            "class_values": {
                "building_instance_segmentation": {"value": 1, "name": "建筑"},
                "forest_segmentation": {"value": 4, "name": "林地"},
            }
        },
    )


def test_planner_inserts_class_mask_vectorization() -> None:
    settings = Settings(output_root=Path("outputs"), deepseek_api_key=None)
    planner = Planner(settings, build_tool_registry(), ModelRegistry([multiclass_spec()]))
    task = TaskRequest.from_message(
        {
            "taskId": "building-mask",
            "messageContent": {
                "prompt": "从航空影像提取建筑物",
                "inputs": [{"id": "optical", "uri": "/data/input.tif", "role": "optical", "kind": "raster"}],
            },
        }
    )

    plan = planner.plan(task)

    assert [node.tool for node in plan.nodes[:2]] == ["model_inference", "categorical_mask_to_vector"]
    assert plan.nodes[1].arguments["class_value"] == 1
    assert plan.nodes[1].arguments["class_name"] == "建筑"


def test_same_all_class_model_runs_once_per_task(tmp_path: Path) -> None:
    class FakeKubernetesRuntime:
        def __init__(self) -> None:
            self.calls = 0

        def run_model_job(self, spec, values, output_dir) -> None:
            self.calls += 1
            result_dir = output_dir / "out_single"
            result_dir.mkdir(parents=True)
            (result_dir / "mask.tif").write_bytes(b"mask")

    fake = FakeKubernetesRuntime()
    spec = multiclass_spec().model_copy(update={"output_globs": ["out_single/*.tif"]})
    registry = ModelRegistry([spec], kubernetes_runtime=fake)  # type: ignore[arg-type]
    inputs = {"input": {"uri": "/41/share/input.tif"}}

    first = registry.run(spec, "task-1", tmp_path / "first", inputs, {})
    second = registry.run(spec, "task-1", tmp_path / "second", inputs, {})

    assert fake.calls == 1
    assert first.artifacts[0].uri == second.artifacts[0].uri
    assert second.metrics["model_cache_hit"] is True


def test_categorical_mask_to_vector_extracts_only_requested_value(tmp_path: Path) -> None:
    mask_path = tmp_path / "mask.tif"
    data = np.array([[0, 1, 1], [0, 1, 2], [4, 4, 2]], dtype="uint8")
    with rasterio.open(
        mask_path,
        "w",
        driver="GTiff",
        width=3,
        height=3,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(0, 30, 10, 10),
    ) as destination:
        destination.write(data, 1)
    settings = Settings(
        output_root=tmp_path / "output",
        model_registry_path=tmp_path / "models.json",
        allowed_data_roots=[tmp_path],
    )
    result = AnalysisAgent(settings).handle(
        {
            "taskId": "mask-vector",
            "messageContent": {
                "prompt": "提取建筑",
                "inputs": [{"id": "mask", "uri": str(mask_path), "kind": "raster"}],
                "workflow": {
                    "name": "mask-vector",
                    "nodes": [
                        {
                            "id": "n1",
                            "tool": "categorical_mask_to_vector",
                            "inputs": {"input": "asset:mask"},
                            "arguments": {"class_value": 1, "class_name": "建筑"},
                        }
                    ],
                },
            },
        }
    )

    assert result.status == "completed"
    output = gpd.read_file(result.artifacts[0].uri)
    assert set(output["class_id"]) == {1}
    assert result.metrics["n1"]["pixel_count"] == 3
