from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field

from .schemas import TaskRequest, ToolResult


class NeedsInputError(RuntimeError):
    """Raised when a task can continue after the user supplies data or configuration."""


class ToolSpec(BaseModel):
    id: str
    title: str
    description: str
    categories: list[str] = Field(default_factory=list)
    input_kinds: list[str] = Field(default_factory=list)
    output_kinds: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    requirements: list[str] = Field(default_factory=list)
    version: str = "1.0.0"


@dataclass(slots=True)
class ToolContext:
    task: TaskRequest
    output_dir: str
    node_id: str
    settings: Any
    model_registry: Any = None
    progress: Callable[[int, str, str, dict[str, Any] | None], None] | None = None
    node_results: dict[str, ToolResult] = field(default_factory=dict)


ToolCallable = Callable[[ToolContext, dict[str, Any], dict[str, Any]], ToolResult]


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolCallable] = {}

    def register(self, spec: ToolSpec, handler: ToolCallable) -> None:
        if spec.id in self._specs:
            raise ValueError(f"tool already registered: {spec.id}")
        self._specs[spec.id] = spec
        self._handlers[spec.id] = handler

    def contains(self, tool_id: str) -> bool:
        return tool_id in self._specs

    def spec(self, tool_id: str) -> ToolSpec:
        try:
            return self._specs[tool_id]
        except KeyError as exc:
            raise KeyError(f"unknown tool: {tool_id}") from exc

    def execute(
        self,
        tool_id: str,
        context: ToolContext,
        inputs: dict[str, Any],
        arguments: dict[str, Any],
    ) -> ToolResult:
        if tool_id not in self._handlers:
            raise KeyError(f"unknown tool: {tool_id}")
        result = self._handlers[tool_id](context, inputs, arguments)
        if not isinstance(result, ToolResult):
            result = ToolResult.model_validate(result)
        return result

    def catalog(self) -> list[dict[str, Any]]:
        return [spec.model_dump() for spec in self._specs.values()]

    def ids(self) -> set[str]:
        return set(self._specs)
