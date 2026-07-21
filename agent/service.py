from __future__ import annotations

import json
import logging
import signal
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .config import Settings
from .executor import WorkflowExecutor
from .docker_runtime import DockerRuntime
from .kubernetes_runtime import KubernetesJobRuntime
from .kafka_bus import KafkaBus
from .models import ModelRegistry
from .planner import Planner
from .schemas import TaskRequest, TaskResult
from .state import TaskStore
from .tool_forge import ToolForge, ToolForgeError
from .tools import build_tool_registry

LOGGER = logging.getLogger(__name__)


class AnalysisAgent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.ensure_directories()
        self.tools = build_tool_registry()
        self.docker_runtime = DockerRuntime(settings)
        self.kubernetes_runtime = KubernetesJobRuntime(settings)
        self.models = ModelRegistry.load(settings.model_registry_path, self.docker_runtime, self.kubernetes_runtime)
        self.tool_forge = ToolForge(settings, self.tools, self.docker_runtime)
        self.loaded_generated_tools = self.tool_forge.load_existing() if settings.generated_tools_enabled else []
        self.planner = Planner(settings, self.tools, self.models)
        self.executor = WorkflowExecutor(settings, self.tools, self.models)

    def handle(self, message: dict[str, Any], progress: Any = None) -> TaskResult:
        task = TaskRequest.from_message(message)
        if progress:
            progress(1, "accepted", "任务已接收，正在识别意图", None)
        plan = self.planner.plan(task)
        created_tools: list[dict[str, Any]] = []
        rounds = 0
        while plan.tool_requests and rounds < self.settings.generated_tool_max_rounds:
            if not self.settings.generated_tools_enabled:
                plan.missing_requirements.append("规划需要新工具，但 GENERATED_TOOLS_ENABLED 未开启")
                plan.tool_requests = []
                break
            requests = list(plan.tool_requests)
            plan.tool_requests = []
            for index, request in enumerate(requests, 1):
                if progress:
                    progress(
                        2,
                        "developing_tool",
                        f"正在开发缺失工具：{request.title}",
                        {
                            "toolId": request.id,
                            "reason": request.reason,
                            "acceptanceTests": request.acceptance_tests,
                            "index": index,
                            "total": len(requests),
                        },
                    )
                try:
                    manifest = self.tool_forge.create_and_register(request, task)
                    created_tools.append(manifest)
                    if progress:
                        progress(
                            3,
                            "developing_tool",
                            f"工具测试通过并已注册：{request.title}",
                            {
                                "toolId": request.id,
                                "developmentPlan": manifest.get("development_plan", []),
                                "manifest": manifest.get("tool_dir"),
                            },
                        )
                except Exception as exc:
                    plan.missing_requirements.append(f"自动开发工具 {request.id} 失败：{exc}")
            if plan.missing_requirements:
                break
            rounds += 1
            plan = self.planner.plan(task)
        if plan.tool_requests:
            plan.missing_requirements.append(
                f"达到自动工具开发轮次上限 {self.settings.generated_tool_max_rounds}，仍有未实现工具："
                + ", ".join(request.id for request in plan.tool_requests)
            )
        if created_tools:
            plan.assumptions.append(
                "本任务自动开发并通过隔离测试的工具："
                + ", ".join(str(item.get("tool_spec", {}).get("id", "unknown")) for item in created_tools)
            )
        if progress:
            progress(
                4,
                "planning",
                "工作流规划完成" if not plan.missing_requirements else "缺少必要输入，任务等待补充",
                {"intents": plan.intents, "missingRequirements": plan.missing_requirements},
            )
        return self.executor.execute(task, plan, progress)


class KafkaAgentService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.agent = AnalysisAgent(settings)
        self.bus = KafkaBus(settings)
        self.store = TaskStore(settings.output_root / ".agent-state.sqlite3")
        self.running = True

    def run(self) -> None:
        signal.signal(signal.SIGINT, self._stop)
        signal.signal(signal.SIGTERM, self._stop)
        LOGGER.info(
            "Agent listening topic=%s, result_topic=%s, arch=%s, models=%s",
            self.settings.kafka_request_topic,
            self.settings.kafka_result_topic,
            self.settings.machine_arch,
            len(self.agent.models.specs),
        )
        try:
            for _, message in self.bus.messages():
                if not self.running:
                    break
                self._handle_message(message)
        finally:
            self.store.close()
            self.bus.close()

    def _handle_message(self, message: dict[str, Any]) -> None:
        task_id = str(message.get("taskId") or (message.get("messageContent") or {}).get("taskId") or "unknown")
        message_type = str(message.get("messageType", "analysis_task")).lower()
        if message_type not in {"analysis_task", "task", "request", "rs_analysis"}:
            LOGGER.info("Ignoring messageType=%s taskId=%s", message_type, task_id)
            self.bus.commit()
            return
        previous = self.store.get(task_id) if task_id != "unknown" else None
        if previous and previous.get("status") == "completed":
            previous["duplicate"] = True
            self.bus.publish_result(task_id, previous)
            self.bus.commit()
            return

        def progress(value: int, status: str, info: str, extra: dict[str, Any] | None) -> None:
            self.bus.publish_progress(task_id, value, status, info, extra)

        try:
            result = self.agent.handle(message, progress)
            payload = result.model_dump(mode="json", by_alias=True)
        except ValidationError as exc:
            payload = {
                "task_id": task_id,
                "status": "failed",
                "error": "invalid task message",
                "validation_errors": exc.errors(include_url=False),
            }
            self.bus.publish_progress(task_id, 100, "failed", "任务消息格式错误", {"error": str(exc)})
        except Exception as exc:
            LOGGER.exception("Task failed before execution taskId=%s", task_id)
            payload = {"task_id": task_id, "status": "failed", "error": str(exc)}
            self.bus.publish_progress(task_id, 100, "failed", str(exc), None)
        self.store.put(task_id, str(payload.get("status", "failed")), payload)
        self.bus.publish_result(task_id, payload)
        self.bus.commit()

    def _stop(self, *_: Any) -> None:
        self.running = False


def run_message_file(path: Path, settings: Settings) -> TaskResult:
    message = json.loads(path.read_text(encoding="utf-8"))
    agent = AnalysisAgent(settings)

    def log_progress(value: int, status: str, info: str, extra: dict[str, Any] | None) -> None:
        LOGGER.info("%s%% %s %s %s", value, status, info, extra or "")

    return agent.handle(message, log_progress)
