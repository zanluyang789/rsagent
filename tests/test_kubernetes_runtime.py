from pathlib import Path
from types import SimpleNamespace

from agent.config import Settings
from agent.kubernetes_runtime import KubernetesJobRuntime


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
