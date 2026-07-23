from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .config import Settings


class KubernetesRuntimeError(RuntimeError):
    pass


class KubernetesJobRuntime:
    """Submit and monitor trusted, registered model Jobs through the in-cluster API."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        host = os.getenv("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
        port = os.getenv("KUBERNETES_SERVICE_PORT_HTTPS") or os.getenv("KUBERNETES_SERVICE_PORT", "443")
        self.base_url = os.getenv("AGENT_KUBERNETES_API", f"https://{host}:{port}").rstrip("/")
        self.token_path = Path(os.getenv("AGENT_KUBERNETES_TOKEN_FILE", "/var/run/secrets/kubernetes.io/serviceaccount/token"))
        self.ca_path = Path(os.getenv("AGENT_KUBERNETES_CA_FILE", "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"))
        namespace_path = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace")
        detected_namespace = namespace_path.read_text(encoding="utf-8").strip() if namespace_path.exists() else "default"
        self.namespace = os.getenv("AGENT_KUBERNETES_NAMESPACE", detected_namespace)

    def require_enabled(self) -> None:
        if not self.settings.kubernetes_enabled:
            raise KubernetesRuntimeError("Kubernetes model runtime is disabled; set AGENT_KUBERNETES_ENABLED=true")
        if not self.token_path.exists():
            raise KubernetesRuntimeError(f"Kubernetes service-account token is unavailable: {self.token_path}")

    def run_model_job(self, spec: Any, values: dict[str, str], output_dir: Path) -> None:
        self.require_enabled()
        if not spec.image:
            raise KubernetesRuntimeError(f"kubernetes_job model {spec.id} has no image")
        config = dict(spec.metadata.get("kubernetes") or {})
        namespace = str(config.get("namespace") or self.namespace)
        job_name = self._job_name(spec.id, values["task_id"])
        manifest = self._job_manifest(spec, values, job_name, config)
        self._request_json("POST", f"/apis/batch/v1/namespaces/{namespace}/jobs", manifest)
        try:
            self._wait(namespace, job_name, int(spec.timeout_seconds), output_dir, spec.id)
        except Exception:
            try:
                self._request_json(
                    "DELETE",
                    f"/apis/batch/v1/namespaces/{namespace}/jobs/{job_name}",
                    {"kind": "DeleteOptions", "apiVersion": "v1", "propagationPolicy": "Background"},
                )
            except Exception:
                pass
            raise

    def _job_manifest(self, spec: Any, values: dict[str, str], job_name: str, config: dict[str, Any]) -> dict[str, Any]:
        env = [
            {"name": key, "value": self._render(str(value), values)}
            for key, value in spec.container_environment.items()
        ]
        volume_mounts: list[dict[str, Any]] = []
        volumes: list[dict[str, Any]] = []
        for index, item in enumerate(config.get("host_paths") or []):
            name = str(item.get("name") or f"host-path-{index}")
            volume_mounts.append({"name": name, "mountPath": str(item["mount_path"]), "readOnly": bool(item.get("read_only", False))})
            volumes.append(
                {
                    "name": name,
                    "hostPath": {
                        "path": str(item["host_path"]),
                        "type": str(item.get("type") or "Directory"),
                    },
                }
            )
        self._validate_mounted_paths(env, volume_mounts)
        shm = config.get("shm")
        if shm:
            volume_mounts.append({"name": "dshm", "mountPath": str(shm.get("mount_path") or "/dev/shm")})
            empty_dir: dict[str, Any] = {"medium": "Memory"}
            if shm.get("size_limit"):
                empty_dir["sizeLimit"] = str(shm["size_limit"])
            volumes.append({"name": "dshm", "emptyDir": empty_dir})

        container: dict[str, Any] = {
            "name": "model",
            "image": spec.image,
            "imagePullPolicy": {"if_not_present": "IfNotPresent", "always": "Always", "never": "Never"}[spec.pull_policy],
            "env": env,
            "resources": config.get("resources") or {},
            "volumeMounts": volume_mounts,
        }
        if config.get("security_context"):
            container["securityContext"] = config["security_context"]
        if config.get("command"):
            container["command"] = [self._render(str(item), values) for item in config["command"]]
        if config.get("args"):
            container["args"] = [self._render(str(item), values) for item in config["args"]]

        pod_spec: dict[str, Any] = {
            "restartPolicy": "Never",
            "serviceAccountName": str(config.get("service_account_name") or "default"),
            "containers": [container],
            "volumes": volumes,
        }
        if config.get("node_selector"):
            pod_spec["nodeSelector"] = config["node_selector"]
        if config.get("tolerations"):
            pod_spec["tolerations"] = config["tolerations"]
        if config.get("image_pull_secrets"):
            pod_spec["imagePullSecrets"] = [{"name": str(name)} for name in config["image_pull_secrets"]]

        job_spec: dict[str, Any] = {
            "backoffLimit": int(config.get("backoff_limit", 0)),
            "template": {
                "metadata": {"labels": {"rs.agent.managed": "true", "rs.model.id": spec.id}},
                "spec": pod_spec,
            },
        }
        ttl = config.get("ttl_seconds_after_finished", 3600)
        if ttl is not None:
            job_spec["ttlSecondsAfterFinished"] = int(ttl)
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": job_name,
                "labels": {"rs.agent.managed": "true", "rs.model.id": spec.id, "rs.task.id": self._label(values["task_id"])},
            },
            "spec": job_spec,
        }

    @staticmethod
    def _validate_mounted_paths(environment: list[dict[str, str]], volume_mounts: list[dict[str, Any]]) -> None:
        """Reject model Jobs whose declared input/output paths are invisible inside the child Pod."""
        path_variables = {
            "DATA_INPUT_DIR1",
            "DATA_INPUT_DIR2",
            "DATA_INPUT_DIR3",
            "DATA_INPUT_DIR4",
            "DATA_OUTPUT_DIR",
            "PATH_OUTPUT",
            "PATH_WORKING",
        }
        mount_paths = [Path(str(item["mountPath"])) for item in volume_mounts if item.get("mountPath")]
        missing: list[str] = []
        for item in environment:
            name = str(item.get("name") or "")
            value = str(item.get("value") or "")
            if name not in path_variables or not value.startswith("/"):
                continue
            path = Path(value)
            if not any(path == mount or path.is_relative_to(mount) for mount in mount_paths):
                missing.append(f"{name}={value}")
        if missing:
            visible = ", ".join(str(path) for path in mount_paths) or "<none>"
            raise KubernetesRuntimeError(
                "模型 Kubernetes Job 的路径未被卷挂载覆盖："
                f"{', '.join(missing)}；当前可见挂载：{visible}。"
                "请在模型 metadata.kubernetes.host_paths 中增加对应 host_path/mount_path"
            )

    def _wait(self, namespace: str, job_name: str, timeout: int, output_dir: Path, model_id: str) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self._request_json("GET", f"/apis/batch/v1/namespaces/{namespace}/jobs/{job_name}")
            status = job.get("status") or {}
            if int(status.get("succeeded") or 0) > 0:
                log_path = output_dir / f"{model_id}.kubernetes.log"
                try:
                    self._write_pod_log(namespace, job_name, log_path)
                except Exception as exc:
                    log_path.write_text(f"Job succeeded, but Pod logs could not be read: {exc}\n", encoding="utf-8")
                return
            if int(status.get("failed") or 0) > 0:
                log_path = output_dir / f"{model_id}.kubernetes.log"
                self._write_pod_log(namespace, job_name, log_path)
                conditions = status.get("conditions") or []
                detail = "; ".join(str(item.get("message") or item.get("reason") or "failed") for item in conditions)
                raise KubernetesRuntimeError(f"model Kubernetes Job {job_name} failed: {detail}; see {log_path}")
            time.sleep(self.settings.kubernetes_poll_seconds)
        raise KubernetesRuntimeError(f"model Kubernetes Job {job_name} timed out after {timeout}s")

    def _write_pod_log(self, namespace: str, job_name: str, path: Path) -> None:
        query = urllib.parse.urlencode({"labelSelector": f"job-name={job_name}"})
        pods = self._request_json("GET", f"/api/v1/namespaces/{namespace}/pods?{query}")
        items = pods.get("items") or []
        if not items:
            path.write_text("No Pod was found for the model Job.\n", encoding="utf-8")
            return
        pod_name = str(items[0]["metadata"]["name"])
        log = self._request_text("GET", f"/api/v1/namespaces/{namespace}/pods/{pod_name}/log?timestamps=true")
        path.write_text(log, encoding="utf-8")

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        raw = self._request(method, path, payload)
        return json.loads(raw) if raw else {}

    def _request_text(self, method: str, path: str) -> str:
        return self._request(method, path, None)

    def _request(self, method: str, path: str, payload: dict[str, Any] | None) -> str:
        token = self.token_path.read_text(encoding="utf-8").strip()
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json", "Content-Type": "application/json"},
        )
        context = ssl.create_default_context(cafile=str(self.ca_path)) if self.ca_path.exists() else ssl.create_default_context()
        try:
            with urllib.request.urlopen(request, timeout=30, context=context) as response:
                return response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise KubernetesRuntimeError(f"Kubernetes API {method} {path} failed ({exc.code}): {body[-2000:]}") from exc

    @staticmethod
    def _render(value: str, values: dict[str, str]) -> str:
        pattern = re.compile(r"\{([^{}]+)\}")

        def replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in values:
                raise KubernetesRuntimeError(f"missing Kubernetes template value: {key}")
            return str(values[key])

        return pattern.sub(replace, value)

    @staticmethod
    def _job_name(model_id: str, task_id: str) -> str:
        base = re.sub(r"[^a-z0-9-]", "-", f"rs-{model_id}-{task_id}".lower()).strip("-")
        base = re.sub(r"-+", "-", base)[:48].rstrip("-")
        return f"{base}-{uuid.uuid4().hex[:8]}"

    @staticmethod
    def _label(value: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_.-]", "-", value)[:63].strip("-_.")
        return cleaned or "task"
