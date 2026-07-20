from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class AssetKind(str, Enum):
    raster = "raster"
    vector = "vector"
    pointcloud = "pointcloud"
    table = "table"
    model = "model"
    directory = "directory"
    unknown = "unknown"


class Asset(BaseModel):
    id: str
    uri: str
    role: str = "input"
    kind: AssetKind = AssetKind.unknown
    media_type: str | None = None
    crs: str | None = None
    bands: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def infer_kind_from_uri(self) -> "Asset":
        if self.kind != AssetKind.unknown:
            return self
        path = Path(self.uri)
        if path.exists() and path.is_dir():
            self.kind = AssetKind.directory
            return self
        suffix = path.suffix.lower()
        if suffix in {".shp", ".gpkg", ".geojson", ".json"}:
            self.kind = AssetKind.vector
        elif suffix in {".las", ".laz", ".copc"}:
            self.kind = AssetKind.pointcloud
        elif suffix in {".tif", ".tiff", ".img", ".vrt", ".jp2"}:
            self.kind = AssetKind.raster
        return self


class TaskRequest(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt: str
    inputs: list[Asset] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    output_dir: str | None = None
    workflow: dict[str, Any] | None = None
    callback: dict[str, Any] = Field(default_factory=dict)
    raw_message: dict[str, Any] = Field(default_factory=dict, exclude=True)

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt cannot be blank")
        return value

    @classmethod
    def from_message(cls, message: dict[str, Any]) -> "TaskRequest":
        content = message.get("messageContent") or message.get("content") or message.get("data") or {}
        if not isinstance(content, dict):
            content = {"prompt": str(content)}

        prompt = (
            content.get("prompt")
            or content.get("query")
            or content.get("instruction")
            or content.get("userMessage")
            or message.get("prompt")
            or message.get("query")
        )
        inputs = content.get("inputs") or message.get("inputs") or []
        if not inputs:
            inputs = cls._legacy_inputs(content)

        task = cls(
            task_id=str(message.get("taskId") or content.get("taskId") or uuid.uuid4()),
            prompt=prompt or "执行显式工作流",
            inputs=inputs,
            parameters=content.get("parameters") or message.get("parameters") or {},
            output_dir=content.get("outputDir") or content.get("output_dir") or message.get("outputDir"),
            workflow=content.get("workflow") or message.get("workflow"),
            callback=content.get("callback") or message.get("callback") or {},
            raw_message=message,
        )
        return task

    @staticmethod
    def _legacy_inputs(content: dict[str, Any]) -> list[dict[str, Any]]:
        assets: list[dict[str, Any]] = []
        for key, value in content.items():
            upper = key.upper()
            if not value or not (upper.startswith("DATA_INPUT") or upper.endswith("_PATH")):
                continue
            uri = str(value)
            path = Path(uri)
            suffix = Path(uri).suffix.lower()
            kind = "directory" if path.exists() and path.is_dir() else (
                "vector" if suffix in {".shp", ".gpkg", ".geojson", ".json"} else (
                    "pointcloud" if suffix in {".las", ".laz", ".copc"} else "raster"
                )
            )
            assets.append({"id": key.lower(), "uri": uri, "role": key.lower(), "kind": kind})
        return assets


class WorkflowNode(BaseModel):
    id: str
    tool: str
    depends_on: list[str] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    arguments: dict[str, Any] = Field(default_factory=dict)
    title: str | None = None


class ToolDevelopmentRequest(BaseModel):
    id: str
    title: str
    description: str
    reason: str
    input_kinds: list[str] = Field(default_factory=list)
    output_kinds: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    requirements: list[str] = Field(default_factory=list)
    acceptance_tests: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def validate_tool_id(cls, value: str) -> str:
        if not value.startswith("generated."):
            raise ValueError("generated tool id must start with 'generated.'")
        if not all(part.replace("_", "").replace("-", "").isalnum() for part in value.split(".")):
            raise ValueError("generated tool id contains unsupported characters")
        return value


class WorkflowPlan(BaseModel):
    name: str
    summary: str = ""
    intents: list[str] = Field(default_factory=list)
    nodes: list[WorkflowNode]
    missing_requirements: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    tool_requests: list[ToolDevelopmentRequest] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_graph(self) -> "WorkflowPlan":
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("workflow node ids must be unique")
        known = set(ids)
        for node in self.nodes:
            unknown = set(node.depends_on) - known
            if unknown:
                raise ValueError(f"node {node.id} has unknown dependencies: {sorted(unknown)}")
            if node.id in node.depends_on:
                raise ValueError(f"node {node.id} depends on itself")
        return self


class Artifact(BaseModel):
    id: str
    uri: str
    kind: AssetKind = AssetKind.unknown
    media_type: str | None = None
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    success: bool = True
    artifacts: list[Artifact] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class TaskResult(BaseModel):
    task_id: str
    status: Literal["completed", "failed", "needs_input"]
    started_at: str
    finished_at: str
    plan: WorkflowPlan | None = None
    artifacts: list[Artifact] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list, serialization_alias="missingRequirements")
    error: str | None = None

    @staticmethod
    def now() -> str:
        return datetime.now(timezone.utc).isoformat()
