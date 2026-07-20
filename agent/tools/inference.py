from __future__ import annotations

from pathlib import Path
from typing import Any

from ..registry import ToolContext
from ..schemas import ToolResult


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
    parameters = {key: value for key, value in arguments.items() if key not in {"capability", "model_id", "accelerator"}}
    result = context.model_registry.run(spec, context.task.task_id, model_output, inputs, parameters)
    result.metrics.setdefault("capability", capability)
    result.metrics.setdefault("accelerator", accelerator)
    return result
