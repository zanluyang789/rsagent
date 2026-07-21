from __future__ import annotations

import ast
import json
import logging
import os
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import Settings
from .kafka_bus import KafkaBus
from .schemas import TaskResult
from .service import AnalysisAgent


LOGGER = logging.getLogger(__name__)
PROMPT_ENV_NAMES = ("AGENT_PROMPT", "TASK_PROMPT", "USER_PROMPT", "ANALYSIS_PROMPT", "PROMPT", "QUERY")
VECTOR_SUFFIXES = {".shp", ".gpkg", ".geojson", ".json"}
VECTOR_PROMPT_TERMS = ("shp", "矢量", "图斑", "建筑物", "道路", "河道", "水体", "林地", "耕地", "面积")


def _descriptor_path(value: str) -> str:
    """Extract a path from the platform's JSON/Python-dict asset descriptor."""
    text = str(value).strip()
    if not (text.startswith("{") and text.endswith("}")):
        return text
    decoded: Any = None
    try:
        decoded = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        try:
            decoded = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
    if isinstance(decoded, Mapping):
        for key in ("path", "uri", "filePath", "file", "value"):
            if decoded.get(key):
                return str(decoded[key]).strip()
    return text


def _normalize_platform_input(value: str, prompt: str) -> tuple[str, list[str]]:
    path_text = _descriptor_path(value)
    path = Path(path_text).expanduser()
    if not path.exists():
        return path_text, [f"平台输入路径不存在或未挂载：{path_text}"]
    if not path.is_dir():
        return str(path), []
    if not any(term in prompt.lower() for term in VECTOR_PROMPT_TERMS):
        return str(path), []
    try:
        candidates = sorted(
            item for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() in VECTOR_SUFFIXES
        )
    except OSError as exc:
        return str(path), [f"无法读取平台输入目录 {path}：{exc}"]
    shapefiles = [item for item in candidates if item.suffix.lower() == ".shp"]
    if len(shapefiles) == 1:
        return str(shapefiles[0]), []
    if len(candidates) == 1:
        return str(candidates[0]), []
    if not candidates:
        return str(path), [f"输入目录中没有找到矢量文件（shp/gpkg/geojson）：{path}"]
    names = "、".join(str(item.relative_to(path)) for item in candidates[:10])
    return str(path), [f"输入目录中有多个矢量文件，无法自动选择：{names}；请指定具体文件"]


def platform_job_requested(env: Mapping[str, str] | None = None) -> bool:
    values = env if env is not None else os.environ
    mode = values.get("AGENT_RUN_MODE", "auto").strip().lower()
    if mode in {"kafka", "service", "consumer"}:
        return False
    if mode in {"platform_job", "job", "toolbox", "once"}:
        return True
    has_task_identity = bool(values.get("KAFKA_TASK_ID") or values.get("AI_TASK_ID") or values.get("YC_TASK_ID"))
    has_job_io = bool(values.get("DATA_OUTPUT_DIR") or any(key.startswith("DATA_INPUT") for key in values))
    return has_task_identity and has_job_io


def build_platform_message(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    values = env if env is not None else os.environ
    task_id = values.get("KAFKA_TASK_ID") or values.get("AI_TASK_ID") or values.get("YC_TASK_ID") or str(uuid.uuid4())
    prompt = next((values[name].strip() for name in PROMPT_ENV_NAMES if values.get(name, "").strip()), "")
    content: dict[str, Any] = {"prompt": prompt}
    input_requirements: list[str] = []
    for key in sorted(values):
        if key.startswith("DATA_INPUT") and values.get(key):
            normalized, requirements = _normalize_platform_input(values[key], prompt)
            content[key] = normalized
            input_requirements.extend(requirements)
    if input_requirements:
        content["_platform_missing_requirements"] = list(dict.fromkeys(input_requirements))
    output_dir = values.get("DATA_OUTPUT_DIR") or values.get("PATH_OUTPUT")
    if output_dir:
        content["outputDir"] = output_dir
    parameters: dict[str, Any] = {}
    if values.get("AGENT_PARAMETERS_JSON"):
        decoded = json.loads(values["AGENT_PARAMETERS_JSON"])
        if not isinstance(decoded, dict):
            raise ValueError("AGENT_PARAMETERS_JSON 必须是 JSON 对象")
        parameters.update(decoded)
    for name in ("AI_TASK_ID", "YC_TASK_ID", "YC_PROJECT_ID", "ENTRY_POINT"):
        if values.get(name):
            parameters.setdefault(name.lower(), values[name])
    if parameters:
        content["parameters"] = parameters
    return {"messageType": "analysis_task", "taskId": task_id, "messageContent": content}


class PlatformJobReporter:
    def __init__(self, settings: Settings, task_id: str) -> None:
        self.settings = settings
        self.task_id = task_id
        self.progress_topic = settings.kafka_progress_topic
        self.result_topic = os.getenv("KAFKA_RESULT_TOPIC") or os.getenv("KAFKA_TOPIC") or settings.kafka_result_topic
        self.producer: Any = None
        try:
            from kafka import KafkaProducer

            self.producer = KafkaProducer(
                bootstrap_servers=settings.kafka_bootstrap_servers,
                acks="all",
                retries=5,
                value_serializer=lambda value: json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"),
            )
        except Exception as exc:
            LOGGER.warning("Kafka 回传初始化失败，将仅输出到日志：%s", exc)

    def progress(self, value: int, status: str, info: str, extra: dict[str, Any] | None) -> None:
        content = {
            "progress": max(0, min(100, int(value))),
            "runningStatus": status,
            "runningInfo": info,
            "success": 1 if status == "completed" else 0,
            **(extra or {}),
        }
        self._send(self.progress_topic, KafkaBus._message("progress", self.task_id, content))

    def result(self, payload: dict[str, Any]) -> None:
        self._send(self.result_topic, KafkaBus._message("result", self.task_id, payload))

    def close(self) -> None:
        if self.producer is not None:
            self.producer.flush(timeout=10)
            self.producer.close(timeout=10)

    def _send(self, topic: str, message: dict[str, Any]) -> None:
        if self.producer is None or not topic:
            LOGGER.info("Platform JOB message: %s", json.dumps(message, ensure_ascii=False, default=str))
            return
        try:
            self.producer.send(topic, value=message, key=self.task_id.encode("utf-8")).get(timeout=30)
        except Exception as exc:
            LOGGER.error("Kafka 回传失败 topic=%s taskId=%s: %s", topic, self.task_id, exc)


def run_platform_job(settings: Settings) -> int:
    message = build_platform_message()
    task_id = str(message["taskId"])
    reporter = PlatformJobReporter(settings, task_id)
    content = message["messageContent"]
    prompt = str(content.get("prompt", "")).strip()
    input_requirements = content.pop("_platform_missing_requirements", [])
    try:
        missing: list[str] = list(input_requirements)
        if not prompt:
            missing.insert(0, "缺少自然语言任务参数；请在工具箱全局变量中配置 AGENT_PROMPT")
        if missing:
            now = TaskResult.now()
            reporter.progress(100, "needs_input", missing[0], {"missingRequirements": missing})
            result = TaskResult(
                task_id=task_id,
                status="needs_input",
                started_at=now,
                finished_at=TaskResult.now(),
                warnings=missing,
                missing_requirements=missing,
            )
        else:
            result = AnalysisAgent(settings).handle(message, reporter.progress)
        payload = result.model_dump(mode="json", by_alias=True)
        reporter.result(payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str), flush=True)
        return 0 if result.status in {"completed", "needs_input"} else 1
    except Exception as exc:
        LOGGER.exception("平台 JOB 执行失败 taskId=%s", task_id)
        payload = {
            "task_id": task_id,
            "status": "failed",
            "error": str(exc),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        reporter.progress(100, "failed", str(exc), None)
        reporter.result(payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
        return 1
    finally:
        reporter.close()
