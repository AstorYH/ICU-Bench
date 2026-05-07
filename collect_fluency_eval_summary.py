#!/usr/bin/env python3
"""
Collect top-level fluency_eval_summary fields from eval JSON files.

Default usage:
  python collect_fluency_eval_summary.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_INPUT_DIR = "tmp/qwen_qwen_ga_diff_adapter_output"
DEFAULT_OUTPUT_PATH = "tmp/qwen_qwen_ga_diff_adapter_output.json"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"Expected top-level object in {path}, got {type(data).__name__}")
    return data


def _dump_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def collect_fluency_summaries(input_dir: Path) -> dict[str, Any]:
    files = sorted(p for p in input_dir.rglob("*.json") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .json files found under {input_dir}")

    records: list[dict[str, Any]] = []
    missing_summary: list[str] = []
    for path in files:
        data = _load_json(path)
        full_path = str(path.resolve())
        summary = data.get("fluency_eval_summary")
        if summary is None:
            missing_summary.append(full_path)
            continue
        if not isinstance(summary, dict):
            raise TypeError(f"fluency_eval_summary must be object in {path}")
        records.append(
            {
                "path": full_path,
                "relative_path": str(path.relative_to(input_dir)),
                "fluency_eval_summary": summary,
            }
        )

    return {
        "input_dir": str(input_dir.resolve()),
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_json_files": len(files),
        "summary_file_count": len(records),
        "missing_summary_count": len(missing_summary),
        "missing_summary_paths": missing_summary,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path(DEFAULT_INPUT_DIR))
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUTPUT_PATH))
    args = parser.parse_args()

    result = collect_fluency_summaries(args.input_dir)
    _dump_json(args.out, result)
    print(f"[saved] {args.out}")
    print(f"[summary] collected {result['summary_file_count']}/{result['total_json_files']} files")
    if result["missing_summary_count"]:
        print(f"[warning] missing fluency_eval_summary: {result['missing_summary_count']}")


if __name__ == "__main__":
    main()
