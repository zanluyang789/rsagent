from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path


def _split(value: str | None, default: list[str] | None = None) -> list[str]:
    if not value:
        return list(default or [])
    return [item.strip() for item in value.split(",") if item.strip()]


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    kafka_bootstrap_servers: list[str] = field(default_factory=list)
    kafka_request_topic: str = "rs.analysis.request"
    kafka_progress_topic: str = "rs.analysis.progress"
    kafka_result_topic: str = "rs.analysis.result"
    kafka_group_id: str = "rs-analysis-agent-v1"
    output_root: Path = Path("./outputs")
    model_registry_path: Path = Path("./config/models.json")
    deepseek_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    planner_timeout_seconds: int = 60
    task_timeout_seconds: int = 86_400
    accelerator: str = "auto"
    allowed_data_roots: list[Path] = field(default_factory=list)
    log_level: str = "INFO"
    docker_enabled: bool = False
    docker_binary: str = "docker"
    docker_network: str = "rs-analysis-net"
    docker_data_mount: str | None = None
    docker_model_mount: str | None = None
    docker_pull_policy: str = "if_not_present"
    kubernetes_enabled: bool = False
    kubernetes_poll_seconds: float = 2.0
    generated_tools_enabled: bool = False
    generated_tools_root: Path = Path("./generated-tools")
    generated_tool_image: str = "rs-analysis-agent:0.4.0-arm64"
    generated_tool_timeout_seconds: int = 600
    generated_tool_memory: str = "2g"
    generated_tool_cpus: str = "2"
    generated_tool_pids_limit: int = 256
    generated_tool_max_rounds: int = 1
    system_ingest_endpoint: str | None = None
    system_ingest_token: str | None = None
    resume_enabled: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS") or os.getenv("KAFKA_SERVER_IP_PORT")
        output_root = Path(os.getenv("AGENT_OUTPUT_ROOT", "/data/output" if os.name != "nt" else "./outputs"))
        allowed = [Path(p).expanduser() for p in _split(os.getenv("AGENT_ALLOWED_DATA_ROOTS"))]
        if not allowed:
            allowed = [output_root, Path("/data") if os.name != "nt" else Path.cwd()]
        generated_root = Path(
            os.getenv(
                "GENERATED_TOOLS_ROOT",
                "/data/generated-tools" if os.name != "nt" else str(output_root.parent / "generated-tools"),
            )
        )
        return cls(
            kafka_bootstrap_servers=_split(bootstrap, ["localhost:9092"]),
            kafka_request_topic=os.getenv("KAFKA_REQUEST_TOPIC", "rs.analysis.request"),
            kafka_progress_topic=os.getenv("KAFKA_PROGRESS_TOPIC") or os.getenv("KAFKA_TOPIC", "rs.analysis.progress"),
            kafka_result_topic=os.getenv("KAFKA_RESULT_TOPIC", "rs.analysis.result"),
            kafka_group_id=os.getenv("KAFKA_GROUP_ID", "rs-analysis-agent-v1"),
            output_root=output_root,
            model_registry_path=Path(os.getenv("MODEL_REGISTRY_PATH", "./config/models.json")),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY"),
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            planner_timeout_seconds=int(os.getenv("PLANNER_TIMEOUT_SECONDS", "60")),
            task_timeout_seconds=int(os.getenv("TASK_TIMEOUT_SECONDS", "86400")),
            accelerator=os.getenv("AGENT_ACCELERATOR", "auto").lower(),
            allowed_data_roots=allowed,
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            docker_enabled=_bool(os.getenv("AGENT_DOCKER_ENABLED"), False),
            docker_binary=os.getenv("AGENT_DOCKER_BINARY", "docker"),
            docker_network=os.getenv("AGENT_DOCKER_NETWORK", "rs-analysis-net"),
            docker_data_mount=os.getenv("AGENT_DOCKER_DATA_MOUNT"),
            docker_model_mount=os.getenv("AGENT_DOCKER_MODEL_MOUNT"),
            docker_pull_policy=os.getenv("AGENT_DOCKER_PULL_POLICY", "if_not_present"),
            kubernetes_enabled=_bool(os.getenv("AGENT_KUBERNETES_ENABLED"), False),
            kubernetes_poll_seconds=float(os.getenv("AGENT_KUBERNETES_POLL_SECONDS", "2")),
            generated_tools_enabled=_bool(os.getenv("GENERATED_TOOLS_ENABLED"), False),
            generated_tools_root=generated_root,
            generated_tool_image=os.getenv("GENERATED_TOOL_IMAGE", "rs-analysis-agent:0.4.0-arm64"),
            generated_tool_timeout_seconds=int(os.getenv("GENERATED_TOOL_TIMEOUT_SECONDS", "600")),
            generated_tool_memory=os.getenv("GENERATED_TOOL_MEMORY", "2g"),
            generated_tool_cpus=os.getenv("GENERATED_TOOL_CPUS", "2"),
            generated_tool_pids_limit=int(os.getenv("GENERATED_TOOL_PIDS_LIMIT", "256")),
            generated_tool_max_rounds=int(os.getenv("GENERATED_TOOL_MAX_ROUNDS", "1")),
            system_ingest_endpoint=os.getenv("SYSTEM_INGEST_ENDPOINT"),
            system_ingest_token=os.getenv("SYSTEM_INGEST_TOKEN"),
            resume_enabled=_bool(os.getenv("AGENT_RESUME_ENABLED"), True),
        )

    @property
    def machine_arch(self) -> str:
        value = platform.machine().lower()
        return {"arm64": "aarch64", "amd64": "x86_64"}.get(value, value)

    def ensure_directories(self) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        if self.generated_tools_enabled:
            self.generated_tools_root.mkdir(parents=True, exist_ok=True)
