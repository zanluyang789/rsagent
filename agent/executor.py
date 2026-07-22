from __future__ import annotations

import re
import traceback
from pathlib import Path
from typing import Any, Callable

from .config import Settings
from .models import ModelRegistry
from .registry import NeedsInputError, ToolContext, ToolRegistry
from .report import generate_report
from .schemas import Artifact, TaskRequest, TaskResult, ToolResult, WorkflowPlan


ProgressCallback = Callable[[int, str, str, dict[str, Any] | None], None]


class WorkflowExecutor:
    def __init__(self, settings: Settings, tools: ToolRegistry, models: ModelRegistry) -> None:
        self.settings = settings
        self.tools = tools
        self.models = models

    def execute(self, task: TaskRequest, plan: WorkflowPlan, progress: ProgressCallback | None = None) -> TaskResult:
        started = TaskResult.now()
        if plan.missing_requirements:
            if progress:
                progress(100, "needs_input", "缺少任务执行所需的数据或参数", {"missingRequirements": plan.missing_requirements})
            return TaskResult(
                task_id=task.task_id,
                status="needs_input",
                started_at=started,
                finished_at=TaskResult.now(),
                plan=plan,
                warnings=plan.missing_requirements,
                missing_requirements=plan.missing_requirements,
            )
        output_dir = self._task_output_dir(task)
        output_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, ToolResult] = {}
        ordered = self._topological_order(plan)
        current_node = None
        try:
            for index, node in enumerate(ordered):
                current_node = node
                start_progress = 5 + int(index / max(len(ordered), 1) * 85)
                if progress:
                    progress(start_progress, "running", node.title or node.tool, {"nodeId": node.id, "tool": node.tool})
                resolved_inputs = self._resolve(node.inputs, task, results)
                context = ToolContext(
                    task=task,
                    output_dir=str(output_dir),
                    node_id=node.id,
                    settings=self.settings,
                    model_registry=self.models,
                    progress=progress,
                    node_results=results,
                )
                results[node.id] = self.tools.execute(node.tool, context, resolved_inputs, node.arguments)
            if progress:
                progress(92, "running", "正在生成结构化分析报告", None)
            artifacts, metrics, warnings = generate_report(task, plan, results, output_dir)
            if progress:
                progress(100, "completed", "分析任务完成", {"artifactCount": len(artifacts)})
            return TaskResult(
                task_id=task.task_id,
                status="completed",
                started_at=started,
                finished_at=TaskResult.now(),
                plan=plan,
                artifacts=artifacts,
                metrics=metrics,
                warnings=warnings,
                missing_requirements=plan.missing_requirements,
            )
        except NeedsInputError as exc:
            plan.missing_requirements = list(dict.fromkeys([*plan.missing_requirements, str(exc)]))
            artifacts, metrics, warnings = generate_report(task, plan, results, output_dir)
            warning = str(exc)
            warnings = list(dict.fromkeys([*warnings, warning]))
            if progress:
                progress(100, "needs_input", warning, {"missingRequirements": [warning]})
            return TaskResult(
                task_id=task.task_id,
                status="needs_input",
                started_at=started,
                finished_at=TaskResult.now(),
                plan=plan,
                artifacts=artifacts,
                metrics=metrics,
                warnings=warnings,
                missing_requirements=plan.missing_requirements,
            )
        except Exception as exc:
            node_error = (
                f"节点 {current_node.id}（{current_node.title or current_node.tool}）执行失败：{exc}"
                if current_node is not None
                else str(exc)
            )
            error_path = output_dir / "error.log"
            artifacts: list[Artifact] = []
            warnings: list[str] = []
            progress_extra: dict[str, Any] = {}
            try:
                error_path.write_text(traceback.format_exc(), encoding="utf-8")
                artifacts.append(Artifact(id="error_log", uri=str(error_path), media_type="text/plain"))
                progress_extra["errorLog"] = str(error_path)
            except OSError as log_exc:
                warning = f"错误日志无法写入 {error_path}：{log_exc}；已保留原始任务错误"
                warnings.append(warning)
                progress_extra["errorLogWriteError"] = str(log_exc)
            if progress:
                progress(100, "failed", node_error, progress_extra)
            return TaskResult(
                task_id=task.task_id,
                status="failed",
                started_at=started,
                finished_at=TaskResult.now(),
                plan=plan,
                artifacts=artifacts,
                warnings=warnings,
                error=node_error,
            )

    def _task_output_dir(self, task: TaskRequest) -> Path:
        if task.output_dir:
            requested = Path(task.output_dir).expanduser().resolve()
            allowed = [root.expanduser().resolve() for root in self.settings.allowed_data_roots]
            if not any(requested == root or requested.is_relative_to(root) for root in allowed):
                raise PermissionError(f"output directory is outside AGENT_ALLOWED_DATA_ROOTS: {requested}")
            return requested
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", task.task_id)
        return self.settings.output_root.resolve() / safe_id

    @staticmethod
    def _topological_order(plan: WorkflowPlan) -> list[Any]:
        by_id = {node.id: node for node in plan.nodes}
        remaining = set(by_id)
        ordered = []
        completed: set[str] = set()
        while remaining:
            ready = sorted(node_id for node_id in remaining if set(by_id[node_id].depends_on) <= completed)
            if not ready:
                raise ValueError("workflow graph contains a cycle")
            for node_id in ready:
                ordered.append(by_id[node_id])
                completed.add(node_id)
                remaining.remove(node_id)
        return ordered

    def _resolve(self, value: Any, task: TaskRequest, results: dict[str, ToolResult]) -> Any:
        if isinstance(value, dict):
            return {key: self._resolve(item, task, results) for key, item in value.items()}
        if isinstance(value, list):
            return [self._resolve(item, task, results) for item in value]
        if isinstance(value, str) and value.startswith("asset:"):
            asset_id = value.split(":", 1)[1]
            for asset in task.inputs:
                if asset.id == asset_id:
                    return asset
            raise KeyError(f"unknown asset reference: {asset_id}")
        if isinstance(value, str) and value.startswith("node:"):
            reference = value.split(":", 1)[1]
            node_id, _, selector = reference.partition("#")
            if node_id not in results:
                raise KeyError(f"node result is not available: {node_id}")
            result = results[node_id]
            if selector == "metrics":
                return result.metrics
            if selector == "artifacts":
                return result.artifacts
            if selector.startswith("artifact:"):
                index = int(selector.split(":", 1)[1])
                return result.artifacts[index]
            if result.artifacts:
                return result.artifacts[0]
            if isinstance(result.metrics, dict):
                for key in ("path", "uri"):
                    if result.metrics.get(key):
                        return result.metrics[key]
            return result.metrics
        return value
