import sys
from pathlib import Path

from agent.models import ModelRegistry, ModelSpec
from agent.schemas import AssetKind


def test_auto_prefers_npu_then_priority() -> None:
    registry = ModelRegistry(
        [
            ModelSpec(id="cpu", title="cpu", capabilities=["x"], accelerators=["cpu"], priority=999),
            ModelSpec(id="npu", title="npu", capabilities=["x"], accelerators=["npu"], priority=1),
        ]
    )
    assert registry.select("x", "x86_64", "auto").id == "npu"
    assert registry.select("x", "x86_64", "cpu").id == "cpu"


def test_command_adapter_discovers_artifact(tmp_path: Path) -> None:
    script = tmp_path / "model.py"
    script.write_text(
        "from pathlib import Path\nimport sys\nout=Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); (out/'result.txt').write_text(sys.argv[2], encoding='utf-8')\n",
        encoding="utf-8",
    )
    spec = ModelSpec(
        id="command-model",
        title="command",
        capabilities=["demo"],
        command=[sys.executable, str(script), "{output_dir}", "{param:value}"],
        output_kind=AssetKind.table,
        output_globs=["*.txt"],
    )
    result = ModelRegistry([spec]).run(spec, "t1", tmp_path / "out", {}, {"value": "ok"})
    assert result.metrics["model_id"] == "command-model"
    assert Path(result.artifacts[0].uri).read_text(encoding="utf-8") == "ok"
