from __future__ import annotations

from pathlib import Path
from typing import Any

from ..registry import ToolContext
from ..schemas import Artifact, AssetKind, ToolResult
from .gis import _package_shapefile, _uri, _write_vector


def _prepare_model_inputs(spec: Any, inputs: dict[str, Any], prepared_root: Path) -> dict[str, Any]:
    required_format = str(spec.metadata.get("required_input_format") or "").lower().lstrip(".")
    if required_format != "shp":
        return inputs
    prepared = dict(inputs)
    for key in spec.metadata.get("vector_input_keys") or ["input"]:
        if key not in prepared:
            continue
        source = Path(_uri(prepared[key]))
        if source.is_dir():
            candidates = sorted(source.rglob("*.shp"))
            if len(candidates) != 1:
                raise ValueError(f"模型 {spec.id} 要求一个 Shapefile 输入，但目录中找到 {len(candidates)} 个：{source}")
            source = candidates[0]
        if source.suffix.lower() == ".shp":
            prepared[key] = Artifact(id=f"{key}_shp", uri=str(source), kind=AssetKind.vector)
            continue
        if source.suffix.lower() not in {".gpkg", ".geojson", ".json"}:
            raise ValueError(f"模型 {spec.id} 要求 Shapefile 输入，无法转换：{source}")
        try:
            import geopandas as gpd
        except ImportError as exc:
            raise RuntimeError("模型输入转 Shapefile 需要 geopandas") from exc
        prepared_root.mkdir(parents=True, exist_ok=True)
        output = prepared_root / f"{key}.shp"
        _write_vector(gpd.read_file(source), output)
        prepared[key] = Artifact(id=f"{key}_shp", uri=str(output), kind=AssetKind.vector)
    return prepared


def model_inference(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
    capability = arguments.get("capability")
    if not capability:
        raise ValueError("model_inference requires capability")
    if context.model_registry is None:
        raise RuntimeError("model registry is not configured")
    model_id = arguments.get("model_id")
    accelerator = str(arguments.get("accelerator") or context.settings.accelerator)
    spec = context.model_registry.select(
        capability=str(capability),
        arch=context.settings.machine_arch,
        accelerator=accelerator,
        model_id=str(model_id) if model_id else None,
    )
    model_output = Path(context.output_dir) / context.node_id / spec.id
    prepared_root = Path(context.output_dir) / "_model_inputs" / context.node_id
    inputs = _prepare_model_inputs(spec, inputs, prepared_root)
    parameters = {key: value for key, value in arguments.items() if key not in {"capability", "model_id", "accelerator"}}
    result = context.model_registry.run(spec, context.task.task_id, model_output, inputs, parameters)
    artifact_uris = {artifact.uri for artifact in result.artifacts}
    for artifact in list(result.artifacts):
        if Path(artifact.uri).suffix.lower() != ".shp":
            continue
        packaged = _package_shapefile(Path(artifact.uri))
        if packaged and packaged.uri not in artifact_uris:
            result.artifacts.append(packaged)
            artifact_uris.add(packaged.uri)
    result.metrics.setdefault("capability", capability)
    result.metrics.setdefault("accelerator", accelerator)
    if spec.metadata.get("defaults"):
        result.metrics.setdefault("toolbox_defaults", spec.metadata["defaults"])
    return result
