import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from agent.config import Settings
from agent.docker_runtime import DockerRuntime


def completed(command: list[str] | None = None, stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command or [], 0, stdout=stdout, stderr="")


def test_docker_job_builds_safe_argument_array(tmp_path: Path) -> None:
    settings = Settings(
        docker_enabled=True,
        docker_data_mount="/srv/data:/data",
        docker_model_mount="/srv/models:/models:ro",
    )
    runtime = DockerRuntime(settings)
    runtime._run = Mock(side_effect=[completed(stdout="[]"), completed()])  # type: ignore[method-assign]
    spec = SimpleNamespace(
        id="demo",
        image="example/model:v1",
        pull_policy="if_not_present",
        network=None,
        volumes=[],
        container_environment={"OUTPUT": "{output_dir}"},
        docker_args=["--gpus", "all"],
        docker_command=["python", "infer.py", "--input", "{input:input}"],
        timeout_seconds=60,
    )
    output = tmp_path / "out"
    output.mkdir()
    runtime.run_model_job(spec, {"task_id": "t1", "output_dir": "/data/output/t1", "input:input": "/data/a.tif"}, output)
    docker_run = runtime._run.call_args_list[1].args[0]
    assert docker_run[:3] == ["run", "--rm", "--name"]
    assert "--network" in docker_run and "none" in docker_run
    assert "/srv/data:/data" in docker_run
    assert docker_run[-5:] == ["example/model:v1", "python", "infer.py", "--input", "/data/a.tif"]


def test_service_is_created_and_reused_on_network() -> None:
    settings = Settings(docker_enabled=True, docker_network="rs-analysis-net", docker_data_mount="/srv/data:/data")
    runtime = DockerRuntime(settings)
    runtime._pull_if_needed = Mock()  # type: ignore[method-assign]
    runtime._inspect = Mock(side_effect=[None, {"State": {"Running": True}, "Config": {"Labels": {"rs.agent.managed": "true"}}}])  # type: ignore[method-assign]
    runtime._run = Mock(return_value=completed(stdout="container-id"))  # type: ignore[method-assign]
    spec = SimpleNamespace(
        id="service",
        image="example/service:v1",
        container_name="rs-service-v1",
        docker_command=["python", "server.py"],
        docker_args=[],
        volumes=[],
        container_environment={},
        network=None,
        ports=[],
        restart_policy="unless-stopped",
        pull_policy="if_not_present",
        recreate_on_change=False,
        adopt_existing=False,
        startup_timeout_seconds=5,
        healthcheck_url=None,
        endpoint="http://rs-service-v1:8080/infer",
    )
    runtime.ensure_model_service(spec, {"task_id": "t1", "output_dir": "/data/output/t1"})
    command = runtime._run.call_args.args[0]
    assert command[:3] == ["run", "-d", "--name"]
    assert "rs-analysis-net" in command
    assert "rs.agent.managed=true" in command
