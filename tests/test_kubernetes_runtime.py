from pathlib import Path
from types import SimpleNamespace

from agent.config import Settings
from agent.kubernetes_runtime import KubernetesJobRuntime, KubernetesRuntimeError


def test_ascend_job_manifest_matches_registered_resources(tmp_path: Path) -> None:
    runtime = KubernetesJobRuntime(Settings(kubernetes_enabled=True))
    spec = SimpleNamespace(
        id="all-class",
        image="registry/all-class:v1",
        pull_policy="if_not_present",
        container_environment={
            "DATA_INPUT_DIR1": "{input:input}",
            "DATA_OUTPUT_DIR": "{output_dir}",
            "ENTRY_POINT": "all",
        },
        metadata={
            "kubernetes": {
                "node_selector": {"gpu.type": "node42"},
                "resources": {
                    "limits": {"cpu": "16", "memory": "32Gi", "huawei.com/Ascend910": "1"},
                    "requests": {"cpu": "16", "memory": "32Gi", "huawei.com/Ascend910": "1"},
                },
                "host_paths": [
                    {
                        "name": "shared-data",
                        "host_path": "/home/share",
                        "mount_path": "/41/share",
                        "type": "DirectoryOrCreate",
                    }
                ],
                "shm": {"mount_path": "/dev/shm"},
            }
        },
    )

    manifest = runtime._job_manifest(
        spec,
        {"task_id": "t1", "input:input": "/41/share/input.tif", "output_dir": "/41/share/output"},
        "rs-all-class-t1",
        spec.metadata["kubernetes"],
    )

    pod = manifest["spec"]["template"]["spec"]
    container = pod["containers"][0]
    environment = {item["name"]: item["value"] for item in container["env"]}
    assert pod["nodeSelector"] == {"gpu.type": "node42"}
    assert container["resources"]["limits"]["huawei.com/Ascend910"] == "1"
    assert environment["DATA_INPUT_DIR1"] == "/41/share/input.tif"
    assert environment["DATA_OUTPUT_DIR"] == "/41/share/output"
    assert any(item["mountPath"] == "/41/share" for item in container["volumeMounts"])
    assert any(item["mountPath"] == "/dev/shm" for item in container["volumeMounts"])


def test_unmounted_model_input_path_is_rejected_before_job_submission() -> None:
    environment = [
        {"name": "DATA_INPUT_DIR1", "value": "/41/bao1/input.tif"},
        {"name": "DATA_OUTPUT_DIR", "value": "/41/share/output"},
    ]
    mounts = [{"name": "shared-data", "mountPath": "/41/share"}]

    try:
        KubernetesJobRuntime._validate_mounted_paths(environment, mounts)
    except KubernetesRuntimeError as exc:
        message = str(exc)
    else:
        raise AssertionError("expected an unmounted model input to be rejected")

    assert "DATA_INPUT_DIR1=/41/bao1/input.tif" in message
    assert str(Path("/41/share")) in message


def test_multiple_model_data_mounts_cover_input_and_output_paths() -> None:
    environment = [
        {"name": "DATA_INPUT_DIR1", "value": "/41/bao1/input.tif"},
        {"name": "DATA_OUTPUT_DIR", "value": "/41/share/output"},
        {"name": "PATH_WORKING", "value": "/41/share/output/working"},
    ]
    mounts = [
        {"name": "shared-data", "mountPath": "/41/share"},
        {"name": "bao1-data", "mountPath": "/41/bao1"},
    ]

    KubernetesJobRuntime._validate_mounted_paths(environment, mounts)
