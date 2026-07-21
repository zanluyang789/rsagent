from agent.platform_job import build_platform_message, platform_job_requested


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
