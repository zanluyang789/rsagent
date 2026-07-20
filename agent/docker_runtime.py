from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from .config import Settings

LOGGER = logging.getLogger(__name__)


class DockerRuntimeError(RuntimeError):
    pass


class DockerRuntime:
    """Runs trusted model containers and isolated generated-tool containers.

    The Docker socket is intentionally never mounted into child containers.
    Only this orchestrator process can talk to the host Docker daemon.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def require_enabled(self) -> None:
        if not self.settings.docker_enabled:
            raise DockerRuntimeError("Docker runtime is disabled; set AGENT_DOCKER_ENABLED=true")

    def check_available(self) -> None:
        self.require_enabled()
        completed = self._run(["version", "--format", "{{.Server.Version}}"], timeout=30, check=False)
        if completed.returncode != 0 or not completed.stdout.strip():
            raise DockerRuntimeError(f"Docker daemon is unavailable: {completed.stderr.strip()}")

    def run_model_job(
        self,
        spec: Any,
        values: dict[str, str],
        output_dir: Path,
    ) -> subprocess.CompletedProcess[str]:
        self.require_enabled()
        if not spec.image:
            raise DockerRuntimeError(f"docker_job model {spec.id} has no image")
        self._pull_if_needed(spec.image, spec.pull_policy)
        name = self._container_name(f"rs-job-{spec.id}-{values['task_id']}")
        command = ["run", "--rm", "--name", name, "--label", "rs.agent.managed=true", "--label", f"rs.model.id={spec.id}"]
        network = spec.network or "none"
        command += ["--network", network]
        command += self._common_model_mounts(spec, values)
        command += self._environment_args(spec.container_environment, values)
        command += list(spec.docker_args)
        command.append(spec.image)
        command += [self._render(token, values) for token in spec.docker_command]
        completed = self._run(command, timeout=spec.timeout_seconds, check=False)
        log_path = output_dir / f"{spec.id}.docker.log"
        log_path.write_text(
            f"COMMAND: {command!r}\nEXIT_CODE: {completed.returncode}\n\nSTDOUT:\n{completed.stdout}\n\nSTDERR:\n{completed.stderr}",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise DockerRuntimeError(f"model container {spec.id} failed with exit code {completed.returncode}; see {log_path}")
        return completed

    def ensure_model_service(self, spec: Any, values: dict[str, str]) -> None:
        self.require_enabled()
        if not spec.image or not spec.container_name:
            raise DockerRuntimeError(f"docker_service model {spec.id} requires image and container_name")
        desired_hash = self._service_hash(spec, values)
        inspection = self._inspect(spec.container_name)
        if inspection:
            labels = inspection.get("Config", {}).get("Labels") or {}
            if labels.get("rs.agent.managed") != "true" and not spec.adopt_existing:
                raise DockerRuntimeError(
                    f"container name {spec.container_name} is already used by an unmanaged container; "
                    "use runtime=http for externally managed services or set adopt_existing=true"
                )
            existing_hash = labels.get("rs.model.config-hash")
            if existing_hash and existing_hash != desired_hash:
                if not spec.recreate_on_change:
                    raise DockerRuntimeError(
                        f"service {spec.container_name} configuration changed; set recreate_on_change=true or replace it manually"
                    )
                self._run(["rm", "-f", spec.container_name], timeout=60)
                inspection = None
        if inspection:
            if not inspection.get("State", {}).get("Running", False):
                self._run(["start", spec.container_name], timeout=60)
        else:
            self._pull_if_needed(spec.image, spec.pull_policy)
            command = [
                "run",
                "-d",
                "--name",
                spec.container_name,
                "--restart",
                spec.restart_policy,
                "--network",
                spec.network or self.settings.docker_network,
                "--label",
                "rs.agent.managed=true",
                "--label",
                f"rs.model.id={spec.id}",
                "--label",
                f"rs.model.config-hash={desired_hash}",
            ]
            command += self._common_model_mounts(spec, values)
            command += self._environment_args(spec.container_environment, values)
            for port in spec.ports:
                command += ["-p", self._render(port, values)]
            command += list(spec.docker_args)
            command.append(spec.image)
            command += [self._render(token, values) for token in spec.docker_command]
            self._run(command, timeout=spec.startup_timeout_seconds)
        self._wait_for_service(spec)

    def test_generated_tool(self, tool_dir: Path) -> None:
        self.require_enabled()
        host_tool_dir = self.host_path_for(tool_dir)
        command = self._generated_security_args()
        command += ["-v", f"{host_tool_dir}:/tool:ro", "-e", "PYTHONPATH=/tool", self.settings.generated_tool_image]
        command += ["python", "-m", "unittest", "discover", "-s", "/tool", "-p", "test_tool.py", "-v"]
        completed = self._run(command, timeout=self.settings.generated_tool_timeout_seconds, check=False)
        (tool_dir / "test.log").write_text(
            f"EXIT_CODE: {completed.returncode}\n\nSTDOUT:\n{completed.stdout}\n\nSTDERR:\n{completed.stderr}",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise DockerRuntimeError(f"generated tool tests failed: {completed.stderr[-2000:] or completed.stdout[-2000:]}")

    def run_generated_tool(self, tool_dir: Path, request_path: Path, result_path: Path, output_dir: Path) -> None:
        self.require_enabled()
        if not self.settings.docker_data_mount:
            raise DockerRuntimeError("generated tools require AGENT_DOCKER_DATA_MOUNT with an absolute host bind source")
        host_tool_dir = self.host_path_for(tool_dir)
        host_output_dir = self.host_path_for(output_dir)
        data_source, data_target, _ = self._parse_mount(self.settings.docker_data_mount)
        if not Path(data_source).is_absolute():
            raise DockerRuntimeError("AGENT_DOCKER_DATA_MOUNT source must be an absolute host path for generated-tool isolation")
        request_in_container = self._container_path_for(request_path)
        result_in_container = self._container_path_for(result_path)
        output_in_container = self._container_path_for(output_dir)
        command = self._generated_security_args()
        command += [
            "-v",
            f"{data_source}:{data_target}:ro",
            "-v",
            f"{host_output_dir}:{output_in_container}:rw",
            "-v",
            f"{host_tool_dir}:/tool:ro",
            self.settings.generated_tool_image,
            "python",
            "/app/agent/generated_runner.py",
            "--module",
            "/tool/tool_impl.py",
            "--request",
            request_in_container,
            "--result",
            result_in_container,
        ]
        completed = self._run(command, timeout=self.settings.generated_tool_timeout_seconds, check=False)
        log_path = output_dir / "generated-tool.log"
        log_path.write_text(
            f"EXIT_CODE: {completed.returncode}\n\nSTDOUT:\n{completed.stdout}\n\nSTDERR:\n{completed.stderr}",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise DockerRuntimeError(f"generated tool execution failed; see {log_path}")
        if not result_path.exists():
            raise DockerRuntimeError(f"generated tool did not create result file: {result_path}")

    def host_path_for(self, container_path: Path) -> Path:
        if not self.settings.docker_data_mount:
            raise DockerRuntimeError("AGENT_DOCKER_DATA_MOUNT is not configured")
        source, target, _ = self._parse_mount(self.settings.docker_data_mount)
        path = container_path.resolve()
        target_path = Path(target)
        try:
            relative = path.relative_to(target_path)
        except ValueError as exc:
            raise DockerRuntimeError(f"path {path} is outside shared Docker data target {target_path}") from exc
        return Path(source) / relative

    def _container_path_for(self, path: Path) -> str:
        if not self.settings.docker_data_mount:
            raise DockerRuntimeError("AGENT_DOCKER_DATA_MOUNT is not configured")
        _, target, _ = self._parse_mount(self.settings.docker_data_mount)
        path = path.resolve()
        target_path = Path(target).resolve()
        try:
            relative = path.relative_to(target_path)
        except ValueError as exc:
            raise DockerRuntimeError(
                f"generated tool paths must be below the shared Docker target {target_path}: {path}"
            ) from exc
        return str(target_path / relative).replace("\\", "/")

    def _generated_security_args(self) -> list[str]:
        return [
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(self.settings.generated_tool_pids_limit),
            "--memory",
            self.settings.generated_tool_memory,
            "--cpus",
            self.settings.generated_tool_cpus,
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=256m",
        ]

    def _common_model_mounts(self, spec: Any, values: dict[str, str]) -> list[str]:
        mounts: list[str] = []
        defaults = [self.settings.docker_data_mount, self.settings.docker_model_mount]
        for mount in [item for item in defaults if item] + list(spec.volumes):
            mounts += ["-v", self._render(str(mount), values)]
        return mounts

    @staticmethod
    def _environment_args(environment: dict[str, str], values: dict[str, str]) -> list[str]:
        args: list[str] = []
        for key, value in environment.items():
            args += ["-e", f"{key}={DockerRuntime._render(value, values)}"]
        return args

    def _pull_if_needed(self, image: str, policy: str | None) -> None:
        policy = policy or self.settings.docker_pull_policy
        if policy == "never":
            return
        if policy == "always":
            self._run(["pull", image], timeout=900)
            return
        inspection = self._run(["image", "inspect", image], timeout=30, check=False)
        if inspection.returncode != 0:
            self._run(["pull", image], timeout=900)

    def _wait_for_service(self, spec: Any) -> None:
        deadline = time.monotonic() + spec.startup_timeout_seconds
        health_url = spec.healthcheck_url
        last_error = ""
        while time.monotonic() < deadline:
            inspection = self._inspect(spec.container_name)
            if not inspection or not inspection.get("State", {}).get("Running", False):
                last_error = "container is not running"
                time.sleep(1)
                continue
            if not health_url:
                return
            try:
                request = urllib.request.Request(health_url, method="GET")
                with urllib.request.urlopen(request, timeout=5) as response:
                    if response.status < 500:
                        return
            except Exception as exc:
                last_error = str(exc)
            time.sleep(1)
        logs = self._run(["logs", "--tail", "100", spec.container_name], timeout=30, check=False)
        raise DockerRuntimeError(
            f"model service {spec.container_name} did not become healthy: {last_error}; logs: {logs.stdout[-2000:]} {logs.stderr[-2000:]}"
        )

    def _inspect(self, container_name: str) -> dict[str, Any] | None:
        completed = self._run(["container", "inspect", container_name], timeout=30, check=False)
        if completed.returncode != 0:
            return None
        payload = json.loads(completed.stdout)
        return payload[0] if payload else None

    def _service_hash(self, spec: Any, values: dict[str, str]) -> str:
        payload = {
            "image": spec.image,
            "command": [DockerRuntime._render(item, values) for item in spec.docker_command],
            "args": spec.docker_args,
            "volumes": spec.volumes,
            "environment": spec.container_environment,
            "network": spec.network,
            "ports": spec.ports,
            "default_data_mount": self.settings.docker_data_mount,
            "default_model_mount": self.settings.docker_model_mount,
        }
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _container_name(value: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_.-]", "-", value)[:120]

    @staticmethod
    def _render(value: str, values: dict[str, str]) -> str:
        pattern = re.compile(r"\{([^{}]+)\}")

        def replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in values:
                raise DockerRuntimeError(f"missing Docker template value: {key}")
            return str(values[key])

        return pattern.sub(replace, value)

    @staticmethod
    def _parse_mount(value: str) -> tuple[str, str, str | None]:
        parts = value.rsplit(":", 2)
        if len(parts) == 3 and parts[-1] in {"ro", "rw", "z", "Z", "cached", "delegated"}:
            return parts[0], parts[1], parts[2]
        if len(parts) >= 2:
            return ":".join(parts[:-1]), parts[-1], None
        raise DockerRuntimeError(f"invalid Docker mount; expected source:target[:mode]: {value}")

    def _run(
        self,
        arguments: list[str],
        timeout: int,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        command = [self.settings.docker_binary, *arguments]
        LOGGER.debug("Docker command: %r", command)
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        if check and completed.returncode != 0:
            raise DockerRuntimeError(f"Docker command failed ({completed.returncode}): {completed.stderr.strip()}")
        return completed
