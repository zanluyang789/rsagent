from __future__ import annotations

import json
import logging
import time
from typing import Any, Iterator

from .config import Settings

LOGGER = logging.getLogger(__name__)


class KafkaBus:
    def __init__(self, settings: Settings) -> None:
        try:
            from kafka import KafkaConsumer, KafkaProducer
        except ImportError as exc:
            raise RuntimeError("Kafka 模式需要安装 kafka-python-ng") from exc
        self.settings = settings
        self.producer = KafkaProducer(
            bootstrap_servers=settings.kafka_bootstrap_servers,
            acks="all",
            retries=5,
            value_serializer=lambda value: json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"),
        )
        self.consumer = KafkaConsumer(
            settings.kafka_request_topic,
            bootstrap_servers=settings.kafka_bootstrap_servers,
            group_id=settings.kafka_group_id,
            enable_auto_commit=False,
            auto_offset_reset="earliest",
            value_deserializer=lambda value: json.loads(value.decode("utf-8")),
            max_poll_interval_ms=max(settings.task_timeout_seconds * 1000 + 60_000, 300_000),
        )

    def messages(self) -> Iterator[tuple[Any, dict[str, Any]]]:
        for record in self.consumer:
            if not isinstance(record.value, dict):
                LOGGER.warning("Ignoring non-object Kafka message at offset %s", record.offset)
                self.consumer.commit()
                continue
            yield record, record.value

    def publish_progress(
        self,
        task_id: str,
        progress: int,
        status: str,
        info: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        content = {
            "progress": max(0, min(100, int(progress))),
            "runningStatus": status,
            "runningInfo": info,
            "success": 1 if status == "completed" else 0,
            **(extra or {}),
        }
        message = self._message("progress", task_id, content)
        self.producer.send(self.settings.kafka_progress_topic, value=message, key=task_id.encode("utf-8")).get(timeout=30)

    def publish_result(self, task_id: str, payload: dict[str, Any]) -> None:
        message = self._message("result", task_id, payload)
        self.producer.send(self.settings.kafka_result_topic, value=message, key=task_id.encode("utf-8")).get(timeout=30)

    def commit(self) -> None:
        self.consumer.commit()

    def close(self) -> None:
        try:
            self.producer.flush(timeout=10)
            self.producer.close(timeout=10)
        finally:
            self.consumer.close()

    @staticmethod
    def _message(message_type: str, task_id: str, content: dict[str, Any]) -> dict[str, Any]:
        return {
            "messageType": message_type,
            "sendTime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "taskId": task_id,
            "messageKey": list(content.keys()),
            "messageContent": content,
        }
