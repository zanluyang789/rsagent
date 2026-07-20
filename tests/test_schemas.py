from agent.schemas import AssetKind, TaskRequest


def test_parse_current_message() -> None:
    task = TaskRequest.from_message(
        {
            "messageType": "analysis_task",
            "taskId": "t-1",
            "messageContent": {
                "prompt": "检查拓扑",
                "inputs": [{"id": "a", "uri": "/data/a.shp", "kind": "vector"}],
            },
        }
    )
    assert task.task_id == "t-1"
    assert task.inputs[0].kind == AssetKind.vector


def test_parse_legacy_paths() -> None:
    task = TaskRequest.from_message(
        {
            "taskId": "legacy",
            "messageContent": {"prompt": "海岸线变化", "DATA_INPUT_DIR1": "/data/old.tif"},
        }
    )
    assert task.inputs[0].id == "data_input_dir1"
    assert task.inputs[0].kind == AssetKind.raster
