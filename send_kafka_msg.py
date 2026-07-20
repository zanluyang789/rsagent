from __future__ import annotations

import os
import sys

try:
    from MessageClient.ProgressMessageSender import ProgressMessageSender
except ImportError:
    try:
        from ProgressMessageSender import ProgressMessageSender
    except ImportError:
        ProgressMessageSender = None  # type: ignore[assignment]


def send(progress: int | str, status: str, info: str) -> None:
    bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS") or os.getenv("KAFKA_SERVER_IP_PORT", "")
    topic = os.getenv("KAFKA_PROGRESS_TOPIC") or os.getenv("KAFKA_TOPIC", "")
    task_id = os.getenv("KAFKA_TASK_ID")
    if ProgressMessageSender is None:
        print(f"[Log Only] {progress}% - {status} - {info}")
        return
    try:
        sender = ProgressMessageSender(bootstrap_servers, topic, task_id)
        if sender.is_none():
            print("Kafka sender is unavailable; progress was only logged.")
            return
        sender.send(
            {
                "progress": int(progress),
                "runningStatus": status,
                "runningInfo": info,
                "success": 1 if status == "completed" else 0,
            }
        )
        print(f"进度消息已发送：{info}")
    except Exception as exc:
        print(f"进度消息发送失败：{exc}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("usage: send_kafka_msg.py <progress> <status> <info>")
    send(sys.argv[1], sys.argv[2], sys.argv[3])
