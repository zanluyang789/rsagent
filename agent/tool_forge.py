from __future__ import annotations

import ast
import hashlib
import json
import re
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .config import Settings
from .docker_runtime import DockerRuntime, DockerRuntimeError
from .registry import ToolContext, ToolRegistry, ToolSpec
from .schemas import Artifact, AssetKind, TaskRequest, ToolDevelopmentRequest, ToolResult


class ToolForgeError(RuntimeError):
    pass


class GeneratedSource(BaseModel):
    tool_id: str
    development_plan: list[str]
    dependencies: list[str] = Field(default_factory=list)
    code: str
    tests: str
    design_notes: list[str] = Field(default_factory=list)


class ToolForge:
    ALLOWED_DEPENDENCIES = {
        "numpy",
        "pandas",
        "geopandas",
        "shapely",
        "pyproj",
        "rasterio",
        "pydantic",
    }
    DENIED_IMPORTS = {
        "subprocess",
        "socket",
        "requests",
        "urllib",
        "httpx",
        "ftplib",
        "telnetlib",
        "ctypes",
        "multiprocessing",
    }
    DENIED_CALLS = {"eval", "exec", "compile", "__import__", "input", "breakpoint"}
    DENIED_ATTRIBUTES = {
        "system",
        "popen",
        "fork",
        "forkpty",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "unlink",
        "remove",
        "removedirs",
        "rmdir",
        "rmtree",
    }

    def __init__(
        self,
        settings: Settings,
        registry: ToolRegistry,
        docker_runtime: DockerRuntime,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.docker_runtime = docker_runtime

    def load_existing(self) -> list[str]:
        if not self.settings.generated_tools_root.exists():
            return []
        manifests: dict[str, tuple[float, Path, dict[str, Any]]] = {}
        for path in self.settings.generated_tools_root.glob("*/*/manifest.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                tool_id = payload["tool_spec"]["id"]
                candidate = (path.stat().st_mtime, path, payload)
                if tool_id not in manifests or candidate[0] > manifests[tool_id][0]:
                    manifests[tool_id] = candidate
            except Exception:
                continue
        loaded: list[str] = []
        for tool_id, (_, path, payload) in manifests.items():
            if self.registry.contains(tool_id):
                continue
            self._register(Path(payload.get("tool_dir") or path.parent), payload)
            loaded.append(tool_id)
        return loaded

    def create_and_register(self, request: ToolDevelopmentRequest, task: TaskRequest) -> dict[str, Any]:
        if self.registry.contains(request.id):
            return {"tool_id": request.id, "status": "already_registered"}
        if not self.settings.generated_tools_enabled:
            raise ToolForgeError("generated tools are disabled; set GENERATED_TOOLS_ENABLED=true")
        if not self.settings.deepseek_api_key:
            raise ToolForgeError("tool generation requires DEEPSEEK_API_KEY")
        try:
            self.docker_runtime.check_available()
        except DockerRuntimeError as exc:
            raise ToolForgeError(str(exc)) from exc
        generated = self._generate_source(request, task)
        if generated.tool_id != request.id:
            raise ToolForgeError(f"generated tool id mismatch: requested {request.id}, got {generated.tool_id}")
        unknown_dependencies = sorted(set(generated.dependencies) - self.ALLOWED_DEPENDENCIES)
        if unknown_dependencies:
            raise ToolForgeError(f"generated tool requested unapproved dependencies: {unknown_dependencies}")
        code = self._strip_fence(generated.code)
        tests = self._strip_fence(generated.tests)
        self.validate_source(code, "tool_impl.py")
        self.validate_source(tests, "test_tool.py")
        digest = hashlib.sha256((code + "\n---TESTS---\n" + tests).encode("utf-8")).hexdigest()[:16]
        safe_id = request.id.replace(".", "_")
        parent = self.settings.generated_tools_root / safe_id
        target = parent / digest
        if target.exists() and (target / "manifest.json").exists():
            payload = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
            self._register(target, payload)
            return payload
        parent.mkdir(parents=True, exist_ok=True)
        staging = self.settings.generated_tools_root / f".staging-{safe_id}-{uuid.uuid4().hex[:8]}"
        staging.mkdir(parents=True, exist_ok=False)
        (staging / "tool_impl.py").write_text(code, encoding="utf-8")
        (staging / "test_tool.py").write_text(tests, encoding="utf-8")
        (staging / "development-plan.json").write_text(
            json.dumps(
                {
                    "tool_request": request.model_dump(mode="json"),
                    "development_plan": generated.development_plan,
                    "design_notes": generated.design_notes,
                    "dependencies": generated.dependencies,
                    "source_task_id": task.task_id,
                    "source_prompt": task.prompt,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        try:
            self.docker_runtime.test_generated_tool(staging)
        except DockerRuntimeError as exc:
            raise ToolForgeError(str(exc)) from exc
        tool_spec = ToolSpec(
            id=request.id,
            title=request.title,
            description=request.description,
            categories=["generated", "sandboxed"],
            input_kinds=request.input_kinds,
            output_kinds=request.output_kinds,
            parameters=request.parameters,
            requirements=request.requirements,
            version=f"0.0.0+{digest}",
        )
        manifest = {
            "tool_spec": tool_spec.model_dump(mode="json"),
            "tool_dir": str(target),
            "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
            "tests_sha256": hashlib.sha256(tests.encode("utf-8")).hexdigest(),
            "development_plan": generated.development_plan,
            "design_notes": generated.design_notes,
            "dependencies": generated.dependencies,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_task_id": task.task_id,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.rename(target)
        manifest["tool_dir"] = str(target)
        (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        self._register(target, manifest)
        return manifest

    def _register(self, tool_dir: Path, manifest: dict[str, Any]) -> None:
        spec = ToolSpec.model_validate(manifest["tool_spec"])
        if self.registry.contains(spec.id):
            return

        def execute(context: ToolContext, inputs: dict[str, Any], arguments: dict[str, Any]) -> ToolResult:
            node_output = Path(context.output_dir) / context.node_id / "generated"
            node_output.mkdir(parents=True, exist_ok=True)
            request_path = node_output / "request.json"
            result_path = node_output / "result.json"
            request_path.write_text(
                json.dumps(
                    {
                        "task_id": context.task.task_id,
                        "tool_id": spec.id,
                        "inputs": self._jsonable(inputs),
                        "arguments": self._jsonable(arguments),
                        "output_dir": str(node_output),
                    },
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
            self.docker_runtime.run_generated_tool(tool_dir, request_path, result_path, node_output)
            result = ToolResult.model_validate_json(result_path.read_text(encoding="utf-8"))
            result.details.setdefault("generated_tool", {})
            result.details["generated_tool"].update(
                {"tool_id": spec.id, "version": spec.version, "manifest": str(tool_dir / "manifest.json")}
            )
            audit_files = [
                ("development-plan.json", "自动工具开发计划"),
                ("tool_impl.py", "自动生成的工具源码"),
                ("test_tool.py", "自动生成的工具测试"),
                ("test.log", "隔离测试日志"),
                ("manifest.json", "生成工具清单"),
            ]
            for filename, title in audit_files:
                path = tool_dir / filename
                if path.exists() and not any(artifact.uri == str(path) for artifact in result.artifacts):
                    result.artifacts.append(
                        Artifact(
                            id=f"{spec.id.replace('.', '_')}_{path.stem}",
                            uri=str(path),
                            kind=AssetKind.table,
                            media_type="application/json" if path.suffix == ".json" else "text/plain",
                            title=title,
                        )
                    )
            return result

        self.registry.register(spec, execute)

    def _generate_source(self, request: ToolDevelopmentRequest, task: TaskRequest) -> GeneratedSource:
        system = """你是遥感/GIS Python 工具开发器。输出严格 JSON，不要 Markdown 包裹。
生成的工具在断网、只读根文件系统、低权限 Docker 容器中执行。只能使用 Python 标准库以及 numpy、pandas、geopandas、shapely、pyproj、rasterio、pydantic。
禁止 subprocess、socket、requests、urllib、httpx、ctypes、multiprocessing、eval、exec、compile、__import__，禁止删除文件。
代码必须定义 run(payload: dict) -> dict。payload 包含 task_id、tool_id、inputs、arguments、output_dir；输入资产通常是带 uri 字段的对象。
返回结构必须兼容：{"success":true,"artifacts":[],"metrics":{},"warnings":[],"details":{}}。所有输出只能写入 payload['output_dir']。
测试必须使用 unittest，可在 tempfile.TemporaryDirectory 中构造小型合成数据，至少覆盖正常路径和一个参数/数据边界。
JSON 结构：{"tool_id":"generated.xxx","development_plan":["..."],"dependencies":["geopandas"],"code":"完整 Python 源码","tests":"完整 unittest 源码","design_notes":["..."]}"""
        payload = json.dumps(
            {
                "task": {"task_id": task.task_id, "prompt": task.prompt, "parameters": task.parameters},
                "tool_request": request.model_dump(mode="json"),
                "available_dependency_versions_are_managed_by_runtime": True,
            },
            ensure_ascii=False,
        )
        body = json.dumps(
            {
                "model": self.settings.deepseek_model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": payload}],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        http_request = urllib.request.Request(
            f"{self.settings.deepseek_base_url}/chat/completions",
            data=body,
            method="POST",
            headers={"Authorization": f"Bearer {self.settings.deepseek_api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(http_request, timeout=max(self.settings.planner_timeout_seconds, 120)) as response:
            response_body = json.loads(response.read().decode("utf-8"))
        content = response_body["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
        return GeneratedSource.model_validate_json(content)

    @classmethod
    def validate_source(cls, source: str, filename: str = "generated.py") -> None:
        try:
            tree = ast.parse(source, filename=filename)
        except SyntaxError as exc:
            raise ToolForgeError(f"generated source has syntax error: {exc}") from exc
        has_run = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run":
                has_run = True
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in cls.DENIED_IMPORTS:
                        raise ToolForgeError(f"denied import in generated source: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = (node.module or "").split(".", 1)[0]
                if module in cls.DENIED_IMPORTS:
                    raise ToolForgeError(f"denied import in generated source: {node.module}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in cls.DENIED_CALLS:
                    raise ToolForgeError(f"denied call in generated source: {node.func.id}")
                if isinstance(node.func, ast.Attribute) and node.func.attr in cls.DENIED_ATTRIBUTES:
                    raise ToolForgeError(f"denied attribute call in generated source: {node.func.attr}")
        if filename == "tool_impl.py" and not has_run:
            raise ToolForgeError("generated tool implementation must define run(payload)")

    @staticmethod
    def _strip_fence(value: str) -> str:
        value = value.strip()
        if value.startswith("```"):
            value = re.sub(r"^```(?:python)?\s*|\s*```$", "", value)
        return value.strip() + "\n"

    @classmethod
    def _jsonable(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: cls._jsonable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._jsonable(item) for item in value]
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, Path):
            return str(value)
        return value
