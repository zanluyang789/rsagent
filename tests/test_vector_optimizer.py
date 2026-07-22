from pathlib import Path

from agent.config import Settings
from agent.models import ModelRegistry
from agent.planner import Planner
from agent.schemas import TaskRequest
from agent.tools import build_tool_registry


ROOT = Path(__file__).resolve().parents[1]


def test_site_vector_optimizer_registration() -> None:
    registry = ModelRegistry.load(ROOT / "config" / "models.json")
    spec = next(item for item in registry.specs if item.id == "cangling-vector-optimize-v1.3")

    assert spec.runtime == "kubernetes_job"
    assert spec.image == "192.168.100.41:5005/cangling/rs-algos:v1.3"
    assert set(spec.capabilities) == {"building_vector_optimization", "vector_optimization"}
    assert spec.container_environment["ENTRY_POINT"] == "vector_optimize"
    assert spec.container_environment["VO_SIMPLIFY_TOL"] == "10"
    assert spec.container_environment["VO_FILL_HOLES"] == "true"
    assert spec.container_environment["VO_MIN_AREA"] == "100"
    assert spec.metadata["required_input_format"] == "shp"


def test_rule_planner_prefers_registered_optimizer_for_smoothing() -> None:
    settings = Settings(
        output_root=Path("outputs"),
        model_registry_path=ROOT / "config" / "models.json",
        deepseek_api_key=None,
    )
    registry = ModelRegistry.load(settings.model_registry_path)
    planner = Planner(settings, build_tool_registry(), registry)
    task = TaskRequest.from_message(
        {
            "taskId": "external-smoothing",
            "messageContent": {
                "prompt": "这个矢量平滑效果不明显，调用道格拉斯工具箱优化",
                "inputs": [{"id": "input", "uri": "/41/share/input.shp", "kind": "vector"}],
            },
        }
    )

    plan = planner.plan(task)

    assert not plan.missing_requirements
    assert plan.nodes[0].tool == "model_inference"
    assert plan.nodes[0].arguments["capability"] == "vector_optimization"
    assert any("容差10米" in item for item in plan.assumptions)
