from __future__ import annotations

import argparse
import importlib.util
import json
import traceback
from pathlib import Path

from agent.schemas import ToolResult


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    try:
        specification = importlib.util.spec_from_file_location("generated_tool_impl", args.module)
        if specification is None or specification.loader is None:
            raise RuntimeError(f"cannot load generated module: {args.module}")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        run = getattr(module, "run", None)
        if not callable(run):
            raise TypeError("generated module must define run(payload: dict) -> dict")
        payload = json.loads(args.request.read_text(encoding="utf-8"))
        result = ToolResult.model_validate(run(payload))
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
