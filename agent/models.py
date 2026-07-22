from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .schemas import Artifact, AssetKind, ToolResult
from .docker_runtime import DockerRuntime
from .kubernetes_runtime import KubernetesJobRuntime


class ModelSpec(BaseModel):
    id: str
    title: str
    capabilities: list[str]
    runtime: Literal["command", "http", "docker_job", "docker_service", "kubernetes_job"] = "command"
    command: list[str] = Field(default_factory=list)
    endpoint: str | None = None
    method: Literal["POST"] = "POST"
    classes: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)
    platforms: list[str] = Field(default_factory=lambda: ["x86_64", "aarch64"])
    accelerators: list[str] = Field(default_factory=lambda: ["cpu"])
    priority: int = 0
    timeout_seconds: int = 86_400
    environment: dict[str, str] = Field(default_factory=dict)
    output_kind: AssetKind = AssetKind.vector
    output_media_type: str | None = None
    output_globs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    image: str | None = None
    container_name: str | None = None
    docker_command: list[str] = Field(default_factory=list)
    docker_args: list[str] = Field(default_factory=list)
    container_environment: dict[str, str] = Field(default_factory=dict)
    volumes: list[str] = Field(default_factory=list)
    ports: list[str] = Field(default_factory=list)
    network: str | None = None
    healthcheck_url: str | None = None
    startup_timeout_seconds: int = 180
    restart_policy: str = "unless-stopped"
    pull_policy: Literal["if_not_present", "always", "never"] = "if_not_present"
    recreate_on_change: bool = False
    adopt_existing: bool = False


class ModelRegistry:
    def __init__(
        self,
        specs: list[ModelSpec] | None = None,
        docker_runtime: DockerRuntime | None = None,
        kubernetes_runtime: KubernetesJobRuntime | None = None,
    ) -> None:
        self.specs = specs or []
        self.docker_runtime = docker_runtime
        self.kubernetes_runtime = kubernetes_runtime
        self._task_cache: dict[str, ToolResult] = {}

    @classmethod
    def load(
        cls,
        path: Path,
        docker_runtime: DockerRuntime | None = None,
        kubernetes_runtime: KubernetesJobRuntime | None = None,
    ) -> "ModelRegistry":
        if not path.exists():
            return cls([], docker_runtime, kubernetes_runtime)
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("models", payload) if isinstance(payload, dict) else payload
        return cls([ModelSpec.model_validate(item) for item in items], docker_runtime, kubernetes_runtime)

    def capabilities(self) -> list[str]:
        return sorted({cap for spec in self.specs for cap in spec.capabilities})

    def planning_catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "id": spec.id,
                "title": spec.title,
                "capabilities": spec.capabilities,
                "runtime": spec.runtime,
                "output_kind": spec.output_kind.value,
                "metadata": {
                    key: spec.metadata[key]
                    for key in ("mask_band", "class_values", "algorithm", "defaults", "required_input_format")
                    if key in spec.metadata
                },
            }
            for spec in self.specs
        ]

    def select(self, capability: str, arch: str, accelerator: str = "auto", model_id: str | None = None) -> ModelSpec:
        candidates = [s for s in self.specs if capability in s.capabilities and (not model_id or s.id == model_id)]
        candidates = [s for s in candidates if not s.platforms or arch in s.platforms]
        if accelerator != "auto":
            candidates = [s for s in candidates if accelerator in s.accelerators]
        if not candidates:
            suffix = f", model_id={model_id}" if model_id else ""
            raise LookupError(f"no registered model for capability={capability}, arch={arch}, accelerator={accelerator}{suffix}")

        preference = [accelerator] if accelerator != "auto" else ["npu", "cuda", "cpu"]

        def score(spec: ModelSpec) -> tuple[int, int]:
            accelerator_score = max((len(preference) - preference.index(a) for a in spec.accelerators if a in preference), default=0)
            return accelerator_score, spec.priority

        return sorted(candidates, key=score, reverse=True)[0]

    def run(
        self,
        spec: ModelSpec,
        task_id: str,
        output_dir: Path,
        inputs: dict[str, Any],
        parameters: dict[str, Any],
    ) -> ToolResult:
        cache_key = self._cache_key(spec, task_id, inputs, parameters)
        cached = self._task_cache.get(cache_key)
        if cached is not None:
            copied = ToolResult.model_validate(cached.model_dump(mode="python"))
            copied.metrics["model_cache_hit"] = True
            return copied
        output_dir.mkdir(parents=True, exist_ok=True)
        if spec.runtime == "command":
            result = self._run_command(spec, task_id, output_dir, inputs, parameters)
            return self._remember(cache_key, result)
        if spec.runtime in {"docker_job", "docker_service"}:
            if self.docker_runtime is None:
                raise RuntimeError("Docker model runtime is not configured")
            values = self._template_values(task_id, output_dir, inputs, parameters)
            if spec.runtime == "docker_job":
                self.docker_runtime.run_model_job(spec, values, output_dir)
                artifacts = self._discover_outputs(spec, output_dir)
                log_path = output_dir / f"{spec.id}.docker.log"
                if log_path.exists():
                    artifacts.append(Artifact(id=f"{spec.id}_docker_log", uri=str(log_path), kind=AssetKind.table, media_type="text/plain"))
                result = ToolResult(artifacts=artifacts, metrics={"model_id": spec.id, "runtime": "docker_job"})
                return self._remember(cache_key, result)
            self.docker_runtime.ensure_model_service(spec, values)
            result = self._run_http(spec, task_id, output_dir, inputs, parameters)
            result.metrics.setdefault("runtime", "docker_service")
            result.metrics.setdefault("container_name", spec.container_name)
            return self._remember(cache_key, result)
        if spec.runtime == "kubernetes_job":
            if self.kubernetes_runtime is None:
                raise RuntimeError("Kubernetes model runtime is not configured")
            values = self._template_values(task_id, output_dir, inputs, parameters)
            self.kubernetes_runtime.run_model_job(spec, values, output_dir)
            artifacts = self._discover_outputs(spec, output_dir)
            log_path = output_dir / f"{spec.id}.kubernetes.log"
            if log_path.exists():
                artifacts.append(
                    Artifact(
                        id=f"{spec.id}_kubernetes_log",
                        uri=str(log_path),
                        kind=AssetKind.table,
                        media_type="text/plain",
                    )
                )
            if not any(artifact.kind == spec.output_kind for artifact in artifacts):
                raise RuntimeError(
                    f"model Kubernetes Job {spec.id} completed but no output matched {spec.output_globs} in {output_dir}"
                )
            result = ToolResult(artifacts=artifacts, metrics={"model_id": spec.id, "runtime": "kubernetes_job"})
            return self._remember(cache_key, result)
        result = self._run_http(spec, task_id, output_dir, inputs, parameters)
        return self._remember(cache_key, result)

    def _remember(self, cache_key: str, result: ToolResult) -> ToolResult:
        self._task_cache[cache_key] = ToolResult.model_validate(result.model_dump(mode="python"))
        return result

    def _cache_key(self, spec: ModelSpec, task_id: str, inputs: dict[str, Any], parameters: dict[str, Any]) -> str:
        payload = {
            "model": spec.id,
            "task": task_id,
            "inputs": {key: self._value_to_uri(value) for key, value in sorted(inputs.items())},
            "parameters": parameters,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)

    def _run_command(
        self,
        spec: ModelSpec,
        task_id: str,
        output_dir: Path,
        inputs: dict[str, Any],
        parameters: dict[str, Any],
    ) -> ToolResult:
        if not spec.command:
            raise ValueError(f"model {spec.id} has no command")
        values = self._template_values(task_id, output_dir, inputs, parameters)
        command = [self._render_token(token, values) for token in spec.command]
        environment = os.environ.copy()
        environment.update({key: self._render_token(value, values) for key, value in spec.environment.items()})
        completed = subprocess.run(
            command,
            shell=False,
            cwd=spec.metadata.get("working_directory") or None,
            env=environment,
            capture_output=True,
            text=True,
            timeout=spec.timeout_seconds,
            check=False,
        )
        log_path = output_dir / f"{spec.id}.log"
        log_path.write_text(
            f"COMMAND: {command!r}\nEXIT_CODE: {completed.returncode}\n\nSTDOUT:\n{completed.stdout}\n\nSTDERR:\n{completed.stderr}",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise RuntimeError(f"model {spec.id} failed with exit code {completed.returncode}; see {log_path}")
        artifacts = self._discover_outputs(spec, output_dir)
        artifacts.append(Artifact(id=f"{spec.id}_log", uri=str(log_path), kind=AssetKind.table, media_type="text/plain"))
        return ToolResult(
            artifacts=artifacts,
            metrics={"model_id": spec.id, "exit_code": completed.returncode},
            details={"stdout_tail": completed.stdout[-2000:]},
        )

    def _run_http(
        self,
        spec: ModelSpec,
        task_id: str,
        output_dir: Path,
        inputs: dict[str, Any],
        parameters: dict[str, Any],
    ) -> ToolResult:
        if not spec.endpoint:
            raise ValueError(f"model {spec.id} has no endpoint")
        payload = json.dumps(
            {
                "taskId": task_id,
                "modelId": spec.id,
                "inputs": {k: self._value_to_uri(v) for k, v in inputs.items()},
                "parameters": parameters,
                "outputDir": str(output_dir),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(spec.endpoint, data=payload, method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=spec.timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
        return ToolResult.model_validate(result)

    def _template_values(
        self,
        task_id: str,
        output_dir: Path,
        inputs: dict[str, Any],
        parameters: dict[str, Any],
    ) -> dict[str, str]:
        return {
            "task_id": task_id,
            "output_dir": str(output_dir),
            **{f"input:{key}": self._value_to_uri(value) for key, value in inputs.items()},
            **{f"param:{key}": str(value) for key, value in parameters.items()},
        }

    @staticmethod
    def _value_to_uri(value: Any) -> str:
        if hasattr(value, "uri"):
            return str(value.uri)
        if isinstance(value, dict) and "uri" in value:
            return str(value["uri"])
        return str(value)

    @staticmethod
    def _render_token(token: str, values: dict[str, str]) -> str:
        pattern = re.compile(r"\{([^{}]+)\}")

        def replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in values:
                raise ValueError(f"missing command template value: {key}")
            return values[key]

        return pattern.sub(replace, token)

    @staticmethod
    def _discover_outputs(spec: ModelSpec, output_dir: Path) -> list[Artifact]:
        artifacts: list[Artifact] = []
        seen: set[Path] = set()
        for pattern in spec.output_globs:
            for path in output_dir.glob(pattern):
                if not path.is_file() or path in seen:
                    continue
                seen.add(path)
                artifacts.append(
                    Artifact(
                        id=f"{spec.id}_{len(artifacts) + 1}",
                        uri=str(path),
                        kind=spec.output_kind,
                        media_type=spec.output_media_type,
                    )
                )
        return artifacts
