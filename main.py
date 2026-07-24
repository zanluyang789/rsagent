from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from agent.config import Settings
from agent.platform_job import platform_job_requested, run_platform_job
from agent.service import KafkaAgentService, run_message_file


def main() -> int:
    parser = argparse.ArgumentParser(description="遥感智能分析 Agent")
    parser.add_argument("--once", type=Path, help="离线执行一条 JSON 任务消息，不连接 Kafka")
    parser.add_argument("--platform-job", action="store_true", help="从平台全局环境变量读取并执行一次任务")
    parser.add_argument("--print-config", action="store_true", help="打印非敏感运行配置")
    args = parser.parse_args()
    settings = Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    if args.print_config:
        print(
            json.dumps(
                {
                    "kafka_bootstrap_servers": settings.kafka_bootstrap_servers,
                    "kafka_request_topic": settings.kafka_request_topic,
                    "kafka_progress_topic": settings.kafka_progress_topic,
                    "kafka_result_topic": settings.kafka_result_topic,
                    "output_root": str(settings.output_root),
                    "model_registry_path": str(settings.model_registry_path),
                    "deepseek_enabled": bool(settings.deepseek_api_key),
                    "accelerator": settings.accelerator,
                    "machine_arch": settings.machine_arch,
                    "docker_enabled": settings.docker_enabled,
                    "docker_network": settings.docker_network,
                    "kubernetes_enabled": settings.kubernetes_enabled,
                    "kubernetes_namespace": os.getenv("AGENT_KUBERNETES_NAMESPACE", "auto"),
                    "resume_enabled": settings.resume_enabled,
                    "generated_tools_enabled": settings.generated_tools_enabled,
                    "generated_tools_root": str(settings.generated_tools_root),
                    "system_ingest_enabled": bool(settings.system_ingest_endpoint),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.once:
        result = run_message_file(args.once, settings)
        print(result.model_dump_json(indent=2))
        return 0 if result.status in {"completed", "needs_input"} else 1
    if args.platform_job or platform_job_requested(os.environ):
        return run_platform_job(settings)
    KafkaAgentService(settings).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
