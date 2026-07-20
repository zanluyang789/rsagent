"""Legacy-compatible Kafka progress sender.

New code should use ``agent.kafka_bus.KafkaBus``. This class is kept because
existing model shell scripts import it directly.
"""

from __future__ import annotations

import json
import time
import uuid
from copy import deepcopy
from typing import Any


class ProgressMessageSender:
    def __init__(self, bootstrap_servers: str | list[str] = "", topic: str = "", taskId: str | None = None):
        try:
            from kafka import KafkaProducer

            self.producer = KafkaProducer(
                bootstrap_servers=bootstrap_servers,
                acks="all",
                retries=5,
                value_serializer=lambda value: json.dumps(value, ensure_ascii=False).encode("utf-8"),
            )
        except Exception as exc:
            self.producer = None
            print(f"failed to create sender: {exc}")
        self.topic = topic
        self.taskId = taskId or str(uuid.uuid4())
        self.msg_dict_default = {
            "messageType": "progress",
            "sendTime": "0000-00-00 00:00:00",
            "taskId": self.taskId,
        }

    def _build_msg_dict(self, msg_dict: dict[str, Any]) -> dict[str, Any]:
        message = deepcopy(self.msg_dict_default)
        message["messageKey"] = list(msg_dict.keys())
        message["messageContent"] = dict(msg_dict)
        message["sendTime"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        return message

    @staticmethod
    def _check_basic_message(message_dict: dict[str, Any]) -> dict[str, Any]:
        message_dict.setdefault("progress", 0)
        message_dict.setdefault("runningStatus", "unknown")
        message_dict.setdefault("runningInfo", "null")
        return message_dict

    def is_none(self) -> bool:
        return self.producer is None

    def get_task_id(self) -> str | None:
        return self.taskId if self.producer is not None else None

    def send(self, message_dict: dict[str, Any]) -> None:
        if self.producer is None:
            return
        message = self._build_msg_dict(self._check_basic_message(message_dict))
        self.producer.send(self.topic, value=message, key=self.taskId.encode("utf-8")).get(timeout=30)

    @staticmethod
    def calc_progress_value(index: int, total: int, min_value: int = 0, max_value: int = 100) -> int:
        if total <= 0:
            return min_value
        return int(index / total * (max_value - min_value) + min_value)
