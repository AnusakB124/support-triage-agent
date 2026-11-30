"""UTF-8 output shared by the CLI and evaluation runner."""

import json
from pathlib import Path

from triage.schemas import RunResult


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_outputs(directory: Path, result: RunResult, trace: dict) -> None:
    write_json(directory / "result.json", result.model_dump(mode="json"))
    write_json(directory / "trace.json", trace)
