from agent.kafka_bus import KafkaBus


def test_legacy_compatible_result_envelope() -> None:
    message = KafkaBus._message("result", "t1", {"status": "completed"})
    assert message["messageType"] == "result"
    assert message["taskId"] == "t1"
    assert message["messageKey"] == ["status"]
    assert message["messageContent"]["status"] == "completed"
