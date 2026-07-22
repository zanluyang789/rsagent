from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin

from agent.config import Settings
from agent.models import ModelRegistry, ModelSpec
from agent.planner import Planner
from agent.registry import ToolContext
from agent.schemas import Artifact, AssetKind, TaskRequest
from agent.service import AnalysisAgent
from agent.tools import build_tool_registry
from agent.tools.classified_mask import categorical_mask_to_vector


def multiclass_spec() -> ModelSpec:
    return ModelSpec(
        id="all-class",
        title="七分类",
        capabilities=["landcover_classification", "building_instance_segmentation", "forest_segmentation"],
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
    assert plan.nodes[1].inputs["input"] == "node:n1#artifacts"
    assert plan.nodes[1].arguments["class_value"] == 1
    assert plan.nodes[1].arguments["class_name"] == "建筑"


def test_planner_passes_all_multiclass_artifacts_to_explicit_vectorizers() -> None:
    settings = Settings(output_root=Path("outputs"), deepseek_api_key=None)
    planner = Planner(settings, build_tool_registry(), ModelRegistry([multiclass_spec()]))
    task = TaskRequest.from_message(
        {
            "taskId": "multi-scene-explicit",
            "messageContent": {
                "prompt": "对多景影像分别提取建筑和道路",
                "inputs": [{"id": "images", "uri": "/data/images", "kind": "directory"}],
                "workflow": {
                    "name": "multi-scene-explicit",
                    "nodes": [
                        {
                            "id": "model",
                            "tool": "model_inference",
                            "inputs": {"input": "asset:images"},
                            "arguments": {"capability": "landcover_classification"},
                        },
                        {
                            "id": "building",
                            "tool": "categorical_mask_to_vector",
                            "depends_on": ["model"],
                            "inputs": {"input": "node:model"},
                            "arguments": {"class_value": 1, "class_name": "建筑"},
                        },
                        {
                            "id": "road",
                            "tool": "categorical_mask_to_vector",
                            "depends_on": ["model"],
                            "inputs": {"input": "node:model"},
                            "arguments": {"class_value": 2, "class_name": "道路"},
                        },
                    ],
                },
            },
        }
    )

    plan = planner.plan(task)

    vectorizers = [node for node in plan.nodes if node.tool == "categorical_mask_to_vector"]
    assert len(vectorizers) == 2
    assert all(node.inputs["input"] == "node:model#artifacts" for node in vectorizers)


def test_planner_detects_existing_mask_by_raster_content_not_path(tmp_path: Path) -> None:
    mask_path = tmp_path / "ordinary-raster-name.tif"
    data = np.array([[0, 1, 1], [0, 2, 1], [4, 4, 0]], dtype="uint8")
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
    settings = Settings(output_root=tmp_path / "output", deepseek_api_key=None)
    planner = Planner(settings, build_tool_registry(), ModelRegistry([multiclass_spec()]))
    task = TaskRequest.from_message(
        {
            "taskId": "existing-mask",
            "messageContent": {
                "prompt": "提取建筑物",
                "inputs": [{"id": "input", "uri": str(mask_path), "kind": "raster"}],
            },
        }
    )

    plan = planner.plan(task)

    assert [node.tool for node in plan.nodes] == ["categorical_mask_to_vector"]
    assert plan.nodes[0].inputs["input"] == "asset:input"
    assert plan.nodes[0].arguments["class_value"] == 1
    assert any("经内容检查为已分类掩膜" in item for item in plan.assumptions)


def test_planner_does_not_treat_single_band_optical_image_as_mask(tmp_path: Path) -> None:
    image_path = tmp_path / "single-band-optical.tif"
    data = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype="uint8")
    with rasterio.open(
        image_path,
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
    settings = Settings(output_root=tmp_path / "output", deepseek_api_key=None)
    planner = Planner(settings, build_tool_registry(), ModelRegistry([multiclass_spec()]))
    task = TaskRequest.from_message(
        {
            "taskId": "raw-optical",
            "messageContent": {
                "prompt": "提取建筑物",
                "inputs": [{"id": "input", "uri": str(image_path), "kind": "raster"}],
            },
        }
    )

    plan = planner.plan(task)

    assert [node.tool for node in plan.nodes[:2]] == ["model_inference", "categorical_mask_to_vector"]


def test_planner_traces_existing_mask_through_inspection_node(tmp_path: Path) -> None:
    mask_path = tmp_path / "checked-before-use.tif"
    data = np.array([[0, 1], [4, 0]], dtype="uint8")
    with rasterio.open(
        mask_path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(0, 20, 10, 10),
    ) as destination:
        destination.write(data, 1)
    settings = Settings(output_root=tmp_path / "output", deepseek_api_key=None)
    planner = Planner(settings, build_tool_registry(), ModelRegistry([multiclass_spec()]))
    task = TaskRequest.from_message(
        {
            "taskId": "inspected-mask",
            "messageContent": {
                "prompt": "提取建筑物",
                "inputs": [{"id": "input", "uri": str(mask_path), "kind": "raster"}],
                "workflow": {
                    "name": "inspected-mask",
                    "nodes": [
                        {"id": "n1", "tool": "inspect_asset", "inputs": {"input": "asset:input"}},
                        {
                            "id": "n2",
                            "tool": "model_inference",
                            "depends_on": ["n1"],
                            "inputs": {"input": "node:n1"},
                            "arguments": {"capability": "building_instance_segmentation"},
                        },
                    ],
                },
            },
        }
    )

    plan = planner.plan(task)

    assert [item.tool for item in plan.nodes] == ["inspect_asset", "categorical_mask_to_vector"]
    assert plan.nodes[1].inputs["input"] == "asset:input"


def test_landcover_plan_reuses_existing_mask_for_explicit_classes(tmp_path: Path) -> None:
    mask_path = tmp_path / "classified.tif"
    data = np.array([[0, 1, 1], [4, 4, 0]], dtype="uint8")
    with rasterio.open(
        mask_path,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(0, 20, 10, 10),
    ) as destination:
        destination.write(data, 1)
    settings = Settings(output_root=tmp_path / "output", deepseek_api_key=None)
    planner = Planner(settings, build_tool_registry(), ModelRegistry([multiclass_spec()]))
    task = TaskRequest.from_message(
        {
            "taskId": "reuse-all-classes",
            "messageContent": {
                "prompt": "提取全部分类矢量",
                "inputs": [{"id": "input", "uri": str(mask_path), "kind": "raster"}],
                "workflow": {
                    "name": "reuse-all-classes",
                    "nodes": [
                        {
                            "id": "model",
                            "tool": "model_inference",
                            "inputs": {"input": "asset:input"},
                            "arguments": {"capability": "landcover_classification"},
                        },
                        {
                            "id": "building",
                            "tool": "categorical_mask_to_vector",
                            "depends_on": ["model"],
                            "inputs": {"input": "node:model"},
                            "arguments": {"class_value": 1, "class_name": "建筑"},
                        },
                        {
                            "id": "forest",
                            "tool": "categorical_mask_to_vector",
                            "depends_on": ["model"],
                            "inputs": {"input": "node:model"},
                            "arguments": {"class_value": 4, "class_name": "林地"},
                        },
                    ],
                },
            },
        }
    )

    plan = planner.plan(task)

    assert [node.tool for node in plan.nodes] == ["categorical_mask_to_vector", "categorical_mask_to_vector"]
    assert all(node.inputs["input"] == "asset:input" for node in plan.nodes)
    assert all(not node.depends_on for node in plan.nodes)


def test_verified_raster_crs_does_not_block_centerline_plan(tmp_path: Path) -> None:
    image_path = tmp_path / "georeferenced.tif"
    data = np.array([[10, 20], [30, 40]], dtype="uint8")
    with rasterio.open(
        image_path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:4490",
        transform=from_origin(116, 40, 0.001, 0.001),
    ) as destination:
        destination.write(data, 1)
    settings = Settings(output_root=tmp_path / "output", deepseek_api_key=None)
    planner = Planner(settings, build_tool_registry(), ModelRegistry([multiclass_spec()]))
    requirement = "输入影像的CRS未知，中心线使用EPSG:4547，需确认影像实际CRS是否匹配"
    task = TaskRequest.from_message(
        {
            "taskId": "verified-crs",
            "messageContent": {
                "prompt": "提取道路中心线",
                "inputs": [{"id": "input", "uri": str(image_path), "kind": "raster"}],
                "workflow": {
                    "name": "verified-crs",
                    "missing_requirements": [requirement],
                    "nodes": [
                        {
                            "id": "centerline",
                            "tool": "vector_centerline",
                            "inputs": {"input": "asset:input"},
                            "arguments": {"working_crs": "EPSG:4547"},
                        }
                    ],
                },
            },
        }
    )

    plan = planner.plan(task)

    assert task.inputs[0].crs == "EPSG:4490"
    assert not plan.missing_requirements
    assert "working_crs" not in plan.nodes[0].arguments
    assert any("无需人工确认" in item for item in plan.assumptions)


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


def test_categorical_mask_to_vector_processes_every_model_raster(tmp_path: Path) -> None:
    masks: list[Path] = []
    for index, origin_x in enumerate((0, 100), start=1):
        mask_path = tmp_path / f"scene_{index}.tif"
        data = np.array([[0, 1], [1, 0]], dtype="uint8")
        with rasterio.open(
            mask_path,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype="uint8",
            crs="EPSG:3857",
            transform=from_origin(origin_x, 20, 10, 10),
        ) as destination:
            destination.write(data, 1)
        masks.append(mask_path)

    settings = Settings(output_root=tmp_path / "output", allowed_data_roots=[tmp_path])
    task = TaskRequest(prompt="提取全部影像中的建筑")
    context = ToolContext(task=task, output_dir=str(tmp_path / "output"), node_id="buildings", settings=settings)
    artifacts = [Artifact(id=path.stem, uri=str(path), kind=AssetKind.raster) for path in masks]

    result = categorical_mask_to_vector(
        context,
        {"input": artifacts},
        {"class_value": 1, "class_name": "建筑", "format": "gpkg"},
    )

    output = gpd.read_file(result.artifacts[0].uri)
    assert set(output["source"]) == {"scene_1.tif", "scene_2.tif"}
    assert result.metrics["source_mask_count"] == 2
    assert result.metrics["pixel_count"] == 4
    assert sum(item["pixel_count"] for item in result.metrics["per_source"]) == 4
