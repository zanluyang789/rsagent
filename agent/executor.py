from __future__ import annotations

import hashlib
import json
import math
import re
import traceback
from pathlib import Path
from typing import Any, Callable

from .config import Settings
from .models import ModelRegistry
from .registry import NeedsInputError, ToolContext, ToolRegistry
from .report import generate_report
from .schemas import Artifact, AssetKind, TaskRequest, TaskResult, ToolResult, WorkflowNode, WorkflowPlan


ProgressCallback = Callable[[int, str, str, dict[str, Any] | None], None]
CHECKPOINT_SCHEMA_VERSION = 1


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
        ordered = self._topological_order(plan)
        task_resume_value = task.parameters.get("resume", True)
        task_resume_enabled = (
            task_resume_value
            if isinstance(task_resume_value, bool)
            else str(task_resume_value).strip().lower() not in {"0", "false", "no", "off"}
        )
        resume_enabled = self.settings.resume_enabled and task_resume_enabled
        resumed = self._load_resume_results(task, plan, output_dir) if resume_enabled else {}
        results: dict[str, ToolResult] = dict(resumed)
        required_nodes = self._required_nodes(plan, set(resumed))
        current_node = None
        try:
            for index, node in enumerate(ordered):
                if node.id in resumed:
                    if progress:
                        progress(
                            5 + int(index / max(len(ordered), 1) * 85),
                            "running",
                            f"从检查点恢复：{node.title or node.tool}",
                            {"nodeId": node.id, "tool": node.tool, "resumed": True},
                        )
                    continue
                if node.id not in required_nodes:
                    if progress:
                        progress(
                            5 + int(index / max(len(ordered), 1) * 85),
                            "running",
                            f"已由下游检查点覆盖，跳过：{node.title or node.tool}",
                            {"nodeId": node.id, "tool": node.tool, "skipped": True},
                        )
                    continue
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
                if resume_enabled:
                    self._save_checkpoint(task, node, results[node.id], output_dir)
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

    def _load_resume_results(
        self,
        task: TaskRequest,
        plan: WorkflowPlan,
        output_dir: Path,
    ) -> dict[str, ToolResult]:
        resumed: dict[str, ToolResult] = {}
        for node in plan.nodes:
            checkpoint = output_dir / ".agent-checkpoints" / f"{node.id}.json"
            if not checkpoint.is_file():
                continue
            try:
                payload = json.loads(checkpoint.read_text(encoding="utf-8"))
                if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                    continue
                if payload.get("fingerprint") != self._node_fingerprint(task, node):
                    continue
                result = ToolResult.model_validate(payload["result"])
                if not self._result_artifacts_exist(result):
                    continue
                result.metrics.setdefault("resumed_from_checkpoint", True)
                resumed[node.id] = result
            except (OSError, ValueError, KeyError, TypeError):
                continue

        legacy = self._recover_legacy_building_height(task, plan, output_dir)
        for node_id, result in legacy.items():
            if node_id in resumed:
                continue
            resumed[node_id] = result
            node = next(node for node in plan.nodes if node.id == node_id)
            self._save_checkpoint(task, node, result, output_dir)
        return resumed

    def _save_checkpoint(
        self,
        task: TaskRequest,
        node: WorkflowNode,
        result: ToolResult,
        output_dir: Path,
    ) -> None:
        checkpoint_dir = output_dir / ".agent-checkpoints"
        checkpoint = checkpoint_dir / f"{node.id}.json"
        temporary = checkpoint.with_suffix(".json.tmp")
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "node_id": node.id,
            "tool": node.tool,
            "fingerprint": self._node_fingerprint(task, node),
            "result": result.model_dump(mode="json"),
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        try:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            temporary.write_text(serialized, encoding="utf-8")
            temporary.replace(checkpoint)
        except OSError:
            try:
                if temporary.exists():
                    temporary.unlink()
            except OSError:
                pass
            try:
                checkpoint.write_text(serialized, encoding="utf-8")
            except OSError:
                pass

    def _node_fingerprint(self, task: TaskRequest, node: WorkflowNode) -> str:
        assets: list[dict[str, Any]] = []
        for asset in sorted(task.inputs, key=lambda item: item.id):
            identity: dict[str, Any] = {
                "id": asset.id,
                "uri": asset.uri,
                "role": asset.role,
                "kind": asset.kind.value,
            }
            path = Path(asset.uri)
            try:
                stat = path.stat()
                identity["size"] = stat.st_size
                identity["mtime_ns"] = stat.st_mtime_ns
            except OSError:
                pass
            assets.append(identity)
        payload: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "node": node.model_dump(mode="json"),
            "assets": assets,
        }
        if node.tool == "model_inference":
            payload["models"] = [
                spec.model_dump(mode="json")
                for spec in self.models.specs
            ]
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _result_artifacts_exist(result: ToolResult) -> bool:
        for artifact in result.artifacts:
            uri = str(artifact.uri)
            if "://" in uri:
                continue
            if not Path(uri).exists():
                return False
        return True

    @staticmethod
    def _required_nodes(plan: WorkflowPlan, resumed: set[str]) -> set[str]:
        by_id = {node.id: node for node in plan.nodes}
        consumers: dict[str, set[str]] = {node.id: set() for node in plan.nodes}
        for node in plan.nodes:
            for dependency in node.depends_on:
                consumers[dependency].add(node.id)
        sinks = [node.id for node in plan.nodes if not consumers[node.id]]
        required: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in resumed or node_id in required:
                return
            required.add(node_id)
            for dependency in by_id[node_id].depends_on:
                visit(dependency)

        for sink in sinks:
            visit(sink)
        return required

    @staticmethod
    def _recover_legacy_building_height(
        task: TaskRequest,
        plan: WorkflowPlan,
        output_dir: Path,
    ) -> dict[str, ToolResult]:
        """Recover the height vector left by pre-checkpoint floor-conversion failures."""
        error_path = output_dir / "error.log"
        if not error_path.is_file():
            return {}
        try:
            previous_error = error_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return {}
        known_floor_failure = (
            "building_floors" in previous_error
            or "Cannot convert non-finite values" in previous_error
            or "建筑楼层反演" in previous_error
        )

        floor_dependencies = {
            dependency
            for node in plan.nodes
            if node.tool == "building_floor_estimate"
            for dependency in node.depends_on
        }
        recovered: dict[str, ToolResult] = {}
        for node in plan.nodes:
            if node.id not in floor_dependencies or node.tool != "vector_surface_height_stats":
                continue
            suffix = str(node.arguments.get("format", "shp"))
            suffix = suffix if suffix.startswith(".") else f".{suffix}"
            vector_path = output_dir / f"{node.id}_height_stats{suffix}"
            if suffix.lower() == ".shp" and not all(
                vector_path.with_suffix(required).is_file()
                for required in (".shp", ".shx", ".dbf")
            ):
                continue
            if suffix.lower() != ".shp" and not vector_path.is_file():
                continue
            if not known_floor_failure and not WorkflowExecutor._legacy_height_matches_inputs(
                task,
                plan,
                output_dir,
                node,
                vector_path,
            ):
                continue
            try:
                import geopandas as gpd

                frame = gpd.read_file(vector_path)
                height_field = str(node.arguments.get("field", "height_m"))
                if height_field not in frame.columns:
                    continue
                valid_count = 0
                for value in frame[height_field]:
                    try:
                        valid_count += int(math.isfinite(float(value)))
                    except (TypeError, ValueError):
                        continue
            except (ImportError, OSError, ValueError, TypeError):
                continue
            artifacts = [
                Artifact(
                    id=vector_path.stem,
                    uri=str(vector_path),
                    kind=AssetKind.vector,
                    title="从上次失败任务恢复的建筑高度结果",
                )
            ]
            archive = vector_path.with_suffix(".zip")
            if archive.is_file():
                artifacts.append(
                    Artifact(
                        id=f"{vector_path.stem}_zip",
                        uri=str(archive),
                        kind=AssetKind.vector,
                        media_type="application/zip",
                        title="恢复的建筑高度 Shapefile 成果包",
                    )
                )
            recovered[node.id] = ToolResult(
                artifacts=artifacts,
                metrics={
                    "feature_count": len(frame),
                    "valid_feature_count": valid_count,
                    "field": height_field,
                    "resumed_from_legacy_artifact": True,
                },
                warnings=[
                    "检测到上次任务已完成建筑高度统计，仅楼层转换失败；"
                    "本次从已有高度矢量续跑并跳过影像汇集、模型预测和矢量化"
                ],
            )
        return recovered

    @staticmethod
    def _legacy_height_matches_inputs(
        task: TaskRequest,
        plan: WorkflowPlan,
        output_dir: Path,
        height_node: WorkflowNode,
        height_path: Path,
    ) -> bool:
        """Conservatively match old outputs to current source files without a checkpoint."""
        assets = {asset.id: asset for asset in task.inputs}
        checks = 0

        def asset_references(value: Any) -> list[str]:
            if isinstance(value, dict):
                return [
                    reference
                    for item in value.values()
                    for reference in asset_references(item)
                ]
            if isinstance(value, list):
                return [
                    reference
                    for item in value
                    for reference in asset_references(item)
                ]
            if isinstance(value, str) and value.startswith("asset:"):
                return [value.split(":", 1)[1]]
            return []

        try:
            height_mtime = height_path.stat().st_mtime_ns
        except OSError:
            return False
        for asset_id in asset_references(height_node.inputs.get("surface")):
            asset = assets.get(asset_id)
            if asset is None:
                return False
            source = Path(asset.uri)
            try:
                if source.stat().st_mtime_ns > height_mtime:
                    return False
            except OSError:
                return False
            checks += 1

        for stage_node in plan.nodes:
            if stage_node.tool != "raster_stage_collection":
                continue
            stage_dir = output_dir / stage_node.id / "rasters"
            for asset_id in asset_references(stage_node.inputs):
                asset = assets.get(asset_id)
                if asset is None:
                    return False
                source = Path(asset.uri)
                candidate = stage_dir / source.name
                if not candidate.is_file() and stage_dir.is_dir():
                    candidate = next(
                        (
                            item
                            for item in stage_dir.iterdir()
                            if item.is_file() and item.name.endswith(f"_{source.name}")
                        ),
                        candidate,
                    )
                try:
                    if not candidate.is_file() or candidate.stat().st_size != source.stat().st_size:
                        return False
                except OSError:
                    return False
                checks += 1
        return checks > 0
