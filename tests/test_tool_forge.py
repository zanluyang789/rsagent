from pathlib import Path

import pytest

from agent.config import Settings
from agent.models import ModelRegistry
from agent.planner import Planner
from agent.schemas import TaskRequest
from agent.service import AnalysisAgent
from agent.tool_forge import ToolForge, ToolForgeError
from agent.tools import build_tool_registry


def test_static_policy_accepts_contract() -> None:
    ToolForge.validate_source(
        "def run(payload):\n    return {'success': True, 'artifacts': [], 'metrics': {}, 'warnings': [], 'details': {}}\n",
        "tool_impl.py",
    )


def test_static_policy_rejects_process_execution() -> None:
    with pytest.raises(ToolForgeError, match="denied import"):
        ToolForge.validate_source("import subprocess\ndef run(payload):\n    return subprocess.run(['x'])\n", "tool_impl.py")


def test_planner_allows_pending_generated_tool(tmp_path: Path) -> None:
    task = TaskRequest(
        prompt="执行新工具",
        workflow={
            "name": "generated",
            "nodes": [{"id": "n1", "tool": "generated.custom_index", "inputs": {}}],
            "tool_requests": [
                {
                    "id": "generated.custom_index",
                    "title": "自定义指数",
                    "description": "计算业务自定义指数",
                    "reason": "现有工具没有该公式",
                    "input_kinds": ["raster"],
                    "output_kinds": ["raster"],
                    "acceptance_tests": ["合成栅格结果正确"]
                }
            ]
        },
    )
    planner = Planner(Settings(output_root=tmp_path), build_tool_registry(), ModelRegistry([]))
    plan = planner.plan(task)
    assert plan.tool_requests[0].id == "generated.custom_index"
    assert plan.nodes[0].tool == "generated.custom_index"


def test_disabled_tool_generation_returns_needs_input(tmp_path: Path) -> None:
    settings = Settings(
        output_root=tmp_path / "out",
        model_registry_path=tmp_path / "models.json",
        allowed_data_roots=[tmp_path],
        generated_tools_enabled=False,
    )
    result = AnalysisAgent(settings).handle(
        {
            "taskId": "generated-disabled",
            "messageContent": {
                "prompt": "执行新工具",
                "workflow": {
                    "name": "generated",
                    "nodes": [{"id": "n1", "tool": "generated.custom_index", "inputs": {}}],
                    "tool_requests": [
                        {
                            "id": "generated.custom_index",
                            "title": "自定义指数",
                            "description": "计算指数",
                            "reason": "缺失工具"
                        }
                    ]
                }
            }
        }
    )
    assert result.status == "needs_input"
    assert result.warnings == ["规划需要新工具，但 GENERATED_TOOLS_ENABLED 未开启"]
