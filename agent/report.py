from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import Artifact, AssetKind, TaskRequest, ToolResult, WorkflowPlan


def generate_report(
    task: TaskRequest,
    plan: WorkflowPlan,
    results: dict[str, ToolResult],
    output_dir: Path,
) -> tuple[list[Artifact], dict[str, Any], list[str]]:
    metrics = {node_id: result.metrics for node_id, result in results.items() if result.metrics}
    details = {node_id: result.details for node_id, result in results.items() if result.details}
    warnings = list(dict.fromkeys(plan.assumptions + [warning for result in results.values() for warning in result.warnings]))
    artifacts: list[Artifact] = []
    seen_artifacts: set[str] = set()
    for result in results.values():
        for artifact in result.artifacts:
            key = str(Path(artifact.uri))
            if key in seen_artifacts:
                continue
            seen_artifacts.add(key)
            artifacts.append(artifact)
    payload = {
        "taskId": task.task_id,
        "request": task.prompt,
        "intents": plan.intents,
        "summary": plan.summary,
        "inputs": [asset.model_dump(mode="json") for asset in task.inputs],
        "workflow": plan.model_dump(mode="json"),
        "metrics": metrics,
        "details": details,
        "warnings": warnings,
        "artifacts": [artifact.model_dump(mode="json") for artifact in artifacts],
    }
    json_path = output_dir / "report.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    lines = [
        f"# 遥感智能分析报告：{plan.name}",
        "",
        "## 任务说明",
        "",
        task.prompt,
        "",
        "## 数据输入",
        "",
    ]
    if task.inputs:
        lines.extend([f"- {asset.id}：{asset.uri}（{asset.kind.value}，角色：{asset.role}）" for asset in task.inputs])
    else:
        lines.append("- 无文件输入")
    lines.extend(["", "## 方法与流程", ""])
    for index, node in enumerate(plan.nodes, 1):
        lines.append(f"{index}. {node.title or node.tool}（工具：`{node.tool}`）")
    lines.extend(["", "## 结果指标", ""])
    if metrics:
        for node_id, node_metrics in metrics.items():
            title = next((node.title or node.tool for node in plan.nodes if node.id == node_id), node_id)
            lines.append(f"### {title}")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(node_metrics, ensure_ascii=False, indent=2, default=str))
            lines.append("```")
            lines.append("")
    else:
        lines.append("本任务未产生数值指标。")
    lines.extend(["", "## 成果文件", ""])
    if artifacts:
        lines.extend([f"- {artifact.title or artifact.id}：`{artifact.uri}`" for artifact in artifacts])
    else:
        lines.append("- 无空间成果文件")
    lines.extend(["", "## 质量说明与限制", ""])
    if warnings:
        lines.extend([f"- {warning}" for warning in warnings])
    else:
        lines.append("- 自动检查未发现需要额外说明的问题；最终精度仍受输入数据和解译模型精度约束。")
    markdown_path = output_dir / "report.md"
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report_artifacts = [
        Artifact(id="report_json", uri=str(json_path), kind=AssetKind.table, media_type="application/json", title="结构化报告"),
        Artifact(id="report_markdown", uri=str(markdown_path), kind=AssetKind.table, media_type="text/markdown", title="分析报告"),
    ]
    return artifacts + report_artifacts, metrics, warnings
