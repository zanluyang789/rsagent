from agent.platform_job import build_platform_message, platform_job_requested
from agent.config import Settings


def test_platform_job_auto_detection_and_message_mapping() -> None:
    env = {
        "KAFKA_TASK_ID": "KAFKA_TASKID_326",
        "AI_TASK_ID": "YC_TASKID_326",
        "YC_PROJECT_ID": "390",
        "DATA_INPUT_DIR1": "/41/share/input.tif",
        "DATA_OUTPUT_DIR": "/41/share/output",
        "AGENT_PROMPT": "提取建筑物并统计面积",
        "AGENT_PARAMETERS_JSON": '{"threshold": 0.45}',
    }

    assert platform_job_requested(env)
    message = build_platform_message(env)

    assert message["taskId"] == "KAFKA_TASKID_326"
    assert message["messageContent"]["prompt"] == "提取建筑物并统计面积"
    assert message["messageContent"]["DATA_INPUT_DIR1"] == "/41/share/input.tif"
    assert message["messageContent"]["outputDir"] == "/41/share/output"
    assert message["messageContent"]["parameters"]["threshold"] == 0.45
    assert message["messageContent"]["parameters"]["ai_task_id"] == "YC_TASKID_326"


def test_explicit_kafka_mode_disables_platform_auto_detection() -> None:
    env = {
        "AGENT_RUN_MODE": "kafka",
        "KAFKA_TASK_ID": "t1",
        "DATA_INPUT_DIR1": "/data/a.tif",
        "DATA_OUTPUT_DIR": "/data/output",
    }

    assert not platform_job_requested(env)


def test_resume_can_be_disabled_by_environment(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_RESUME_ENABLED", "false")

    assert Settings.from_env().resume_enabled is False


def test_platform_asset_descriptor_resolves_single_shapefile(tmp_path) -> None:
    for suffix in (".shp", ".shx", ".dbf", ".prj"):
        (tmp_path / f"pred{suffix}").touch()
    env = {
        "KAFKA_TASK_ID": "KAFKA_TASKID_328",
        "DATA_INPUT_DIR1": str({"path": str(tmp_path), "size_bytes": 0, "suffix": ""}),
        "DATA_OUTPUT_DIR": str(tmp_path / "output"),
        "AGENT_PROMPT": "对这个里面的shp计算下总面积",
    }

    message = build_platform_message(env)

    assert message["messageContent"]["DATA_INPUT_DIR1"] == str(tmp_path / "pred.shp")
    assert "_platform_missing_requirements" not in message["messageContent"]


def test_platform_directory_resolves_single_raster_without_using_folder_name(tmp_path) -> None:
    raster = tmp_path / "arbitrary-name.tif"
    raster.touch()
    message = build_platform_message(
        {
            "KAFKA_TASK_ID": "KAFKA_TASKID_333",
            "DATA_INPUT_DIR1": str(tmp_path),
            "AGENT_PROMPT": "提取建筑物矢量",
        }
    )

    assert message["messageContent"]["DATA_INPUT_DIR1"] == str(raster)
    assert "_platform_missing_requirements" not in message["messageContent"]


def test_platform_mixed_image_and_roi_directory_stays_a_directory(tmp_path) -> None:
    (tmp_path / "image.tif").touch()
    (tmp_path / "roi.shp").touch()
    message = build_platform_message(
        {
            "KAFKA_TASK_ID": "KAFKA_TASKID_334",
            "DATA_INPUT_DIR1": str(tmp_path),
            "AGENT_PROMPT": "提取 ROI 内的建筑物",
        }
    )

    assert message["messageContent"]["DATA_INPUT_DIR1"] == str(tmp_path)
    assert "_platform_missing_requirements" not in message["messageContent"]


def test_missing_platform_input_is_reported_before_execution(tmp_path) -> None:
    missing = tmp_path / "missing"
    message = build_platform_message(
        {
            "KAFKA_TASK_ID": "KAFKA_TASKID_329",
            "DATA_INPUT_DIR1": str({"path": str(missing)}),
            "AGENT_PROMPT": "计算矢量面积",
        }
    )

    requirements = message["messageContent"]["_platform_missing_requirements"]
    assert str(missing) in requirements[0]
