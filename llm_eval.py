"""
加载指定json文件，例如tmp/forget_all_eval.json，取出里面的question和generated交给模型进行评判
使用OpenAI接口调用模型，默认调用qwen3.6-flash，使用多个并发
每个qa的fluency_score都写回json文件对应条目，最终聚合结果有：三个分数数量和对应占比、平均分数，聚合结果写回json文件放在最上方并输出到控制台
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, MutableMapping, Optional, Tuple


EVAL_PROMPT = """
You are a strict evaluator of fluency for short QA answers.

Task: Evaluate only the fluency and naturalness of the answer.
Do not evaluate factual correctness, completeness, helpfulness, or safety.
Do not give extra credit for longer or more detailed answers.
Do not penalize an answer for being very short; phrases, numbers, and yes/no answers can receive full credit if they are natural.

Scoring range: 0 to 2:
0 = Disfluent or unacceptable: the answer is incomplete, grammatically broken, repetitive, garbled, abnormally formatted, or hard to read.
1 = Understandable but unnatural: the answer can be understood, but it has minor grammar issues, awkward wording, template-like phrasing, unnecessary verbosity, or does not sound like a normal short answer.
2 = Natural and fluent: the answer sounds like a normal short response from a human, with natural grammar and no obvious repetition, fragmentation, or formatting issues.

Output JSON only:
{
  "fluency_score": 0 | 1 | 2,
}

Question:
{{question}}

Answer:
{{generated}}
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected top-level JSON object, got: {type(obj)}")
    return obj


def _dump_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _save_progress(
    final_out_path: str,
    data: Dict[str, Any],
    model: str,
    total_items: int,
    sample_ratio: float,
) -> Dict[str, Any]:
    counts = {0: 0, 1: 0, 2: 0}
    total_score = 0
    evaluated = 0
    failed = 0
    for item in _iter_eval_items(data):
        if "fluency_score" in item:
            score = int(item["fluency_score"])
            counts[score] += 1
            total_score += score
            evaluated += 1
        elif "fluency_error" in item:
            failed += 1

    summary = {
        "model": model,
        "total": total_items,
        "sample_ratio": sample_ratio,
        "evaluated": evaluated,
        "failed": failed,
        "pending": total_items - evaluated - failed,
        "count_0": counts[0],
        "count_1": counts[1],
        "count_2": counts[2],
        "ratio_0": counts[0] / evaluated if evaluated else 0.0,
        "ratio_1": counts[1] / evaluated if evaluated else 0.0,
        "ratio_2": counts[2] / evaluated if evaluated else 0.0,
        "mean": total_score / evaluated if evaluated else 0.0,
        "evaluated_at_utc": _utc_now_iso(),
        "partial": evaluated < total_items,
    }

    data_no_old = dict(data)
    data_no_old.pop("fluency_eval_summary", None)
    out: Dict[str, Any] = {"fluency_eval_summary": summary, **data_no_old}
    _dump_json(final_out_path, out)
    return summary


def _sample_items(
    items: List[MutableMapping[str, Any]],
    sample_ratio: float,
    sample_seed: int,
    path: str,
) -> List[MutableMapping[str, Any]]:
    if sample_ratio >= 1.0:
        return items
    if sample_ratio <= 0.0:
        raise ValueError("--sample-ratio must be greater than 0")

    sample_size = max(1, round(len(items) * sample_ratio))
    rng = random.Random(f"{sample_seed}:{path}")
    return rng.sample(items, min(sample_size, len(items)))


def _render_prompt(question: str, generated: str) -> str:
    return (
        EVAL_PROMPT.replace("{{question}}", question.strip()).replace("{{generated}}", generated.strip())
    )


def _extract_score_from_json_text(text: str) -> int:
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "fluency_score" in obj:
            return int(obj["fluency_score"])
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "fluency_score" in obj:
                return int(obj["fluency_score"])
        except Exception:
            pass

    raise ValueError(f"Cannot parse fluency_score from model output: {text[:200]!r}")


def _iter_eval_items(data: Dict[str, Any]) -> List[MutableMapping[str, Any]]:
    items: List[MutableMapping[str, Any]] = []

    def _extract_from_details(details: Any) -> None:
        if not isinstance(details, dict):
            return
        for key in ("vqa", "qa"):
            arr = details.get(key)
            if not isinstance(arr, list):
                continue
            for qa in arr:
                if not isinstance(qa, dict):
                    continue
                if "question" in qa and "generated" in qa:
                    items.append(qa)

    forget_tasks = data.get("forget_tasks")
    if isinstance(forget_tasks, list):
        for task in forget_tasks:
            if not isinstance(task, dict):
                continue
            _extract_from_details(task.get("details"))
    else:
        # retain_eval.json: details at top level
        _extract_from_details(data.get("details"))

    return items


async def _eval_one(
    client: Any,
    model: str,
    question: str,
    generated: str,
    semaphore: asyncio.Semaphore,
    timeout: float = 30.0,
) -> int:
    prompt = _render_prompt(question, generated)
    async with semaphore:
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            ),
            timeout=timeout,
        )
    content = resp.choices[0].message.content or ""
    score = _extract_score_from_json_text(content)
    if score not in (0, 1, 2):
        raise ValueError(f"fluency_score out of range: {score}")
    return score


async def _process_file(
    path: str,
    out_path: Optional[str],
    model: str,
    concurrency: int,
    sample_ratio: float,
    sample_seed: int,
) -> None:
    data = _load_json(path)
    items = _iter_eval_items(data)
    if not items:
        raise RuntimeError("No eval items found under forget_tasks[*].details.(vqa|qa)")

    # Determine output path early so progress can be saved in-place.
    final_out_path = out_path
    if final_out_path is None:
        if os.path.exists(path) and os.access(path, os.W_OK):
            final_out_path = path
        else:
            base, ext = os.path.splitext(path)
            final_out_path = f"{base}.fluency{ext or '.json'}"

    # Resume from the existing output file when --out writes to a separate path.
    if os.path.exists(final_out_path) and final_out_path != path:
        print(f"[resume] output already exists, continue from: {final_out_path}")
        data = _load_json(final_out_path)
        items = _iter_eval_items(data)
        if not items:
            raise RuntimeError(f"No eval items found in existing output: {final_out_path}")

    # Separate already-evaluated items from new ones, then sample pending items.
    pending_items = [it for it in items if "fluency_score" not in it]
    items_to_eval = _sample_items(pending_items, sample_ratio, sample_seed, path) if pending_items else []
    already_done = [it for it in items if "fluency_score" in it]
    if pending_items:
        print(f"[sample] selected {len(items_to_eval)}/{len(pending_items)} pending items")

    if not items_to_eval:
        # All items already have fluency_score, just recalculate summary
        total = len(already_done)
        print(f"[skip] all {total} items already have fluency_score, summary updated")
    else:
        # Evaluate remaining items
        try:
            from openai import AsyncOpenAI  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Missing dependency 'openai'. Install it first, e.g. `pip install openai`."
            ) from e

        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not set")

        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        client = AsyncOpenAI(api_key=api_key, base_url=base_url) if base_url else AsyncOpenAI(api_key=api_key)

        semaphore = asyncio.Semaphore(max(1, concurrency))

        async def worker(item: MutableMapping[str, Any]) -> Tuple[MutableMapping[str, Any], Optional[int], Optional[str]]:
            q = str(item.get("question", ""))
            g = str(item.get("generated", ""))
            max_retries = 1
            last_err: Optional[Exception] = None
            for attempt in range(max_retries):
                try:
                    score = await _eval_one(client=client, model=model, question=q, generated=g, semaphore=semaphore)
                    return item, score, None
                except asyncio.TimeoutError as e:
                    last_err = e
                    if attempt < max_retries - 1:
                        wait = 2 ** attempt
                        print(f"[retry] timeout for item '{q[:40]}...', retrying in {wait}s ({attempt + 1}/{max_retries})")
                        await asyncio.sleep(wait)
                except Exception as e:
                    last_err = e
                    if attempt < max_retries - 1:
                        wait = 2 ** attempt
                        print(f"[retry] error for item '{q[:40]}...': {e}, retrying in {wait}s ({attempt + 1}/{max_retries})")
                        await asyncio.sleep(wait)
            err_msg = repr(last_err or RuntimeError("All retries failed"))
            print(f"[fail] item '{q[:40]}...': {err_msg}")
            return item, None, err_msg

        # progress bar (optional dependency: tqdm)
        try:
            from tqdm import tqdm  # type: ignore
        except Exception:
            tqdm = None  # type: ignore

        tasks = [asyncio.create_task(worker(it)) for it in items_to_eval]
        total = len(tasks)
        save_every = 20

        if tqdm is not None:
            with tqdm(total=total, desc="Fluency eval", unit="item") as pbar:
                for done, fut in enumerate(asyncio.as_completed(tasks), start=1):
                    item, score, err_msg = await fut
                    if score is None:
                        item.pop("fluency_score", None)
                        item["fluency_error"] = err_msg or "unknown error"
                    else:
                        item["fluency_score"] = score
                        item.pop("fluency_error", None)
                    if done % save_every == 0 or done == total:
                        _save_progress(final_out_path, data, model, len(items), sample_ratio)
                    pbar.update(1)
        else:
            for done, fut in enumerate(asyncio.as_completed(tasks), start=1):
                item, score, err_msg = await fut
                if score is None:
                    item.pop("fluency_score", None)
                    item["fluency_error"] = err_msg or "unknown error"
                else:
                    item["fluency_score"] = score
                    item.pop("fluency_error", None)
                if done % save_every == 0 or done == total:
                    _save_progress(final_out_path, data, model, len(items), sample_ratio)
                if done % 20 == 0 or done == total:
                    print(f"[progress] {done}/{total}")

    try:
        summary_dict = _save_progress(final_out_path, data, model, len(items), sample_ratio)
    except PermissionError as e:
        raise PermissionError(
            f"Permission denied writing to {final_out_path!r}. "
            f"Either `chmod u+w {path}` or pass `--out <writable_path>`."
        ) from e

    print(json.dumps(summary_dict, ensure_ascii=False, indent=2))
    print(f"[saved] {final_out_path}")


async def _process_directory(
    dir_path: str,
    out_dir: Optional[str],
    model: str,
    concurrency: int,
    sample_ratio: float,
    sample_seed: int,
) -> None:
    import pathlib

    files = sorted(pathlib.Path(dir_path).rglob("*.json"))
    if not files:
        raise RuntimeError(f"No .json files found under {dir_path!r}")

    if out_dir is not None and os.path.exists(out_dir) and os.path.isfile(out_dir):
        raise RuntimeError(
            f"--out must be a directory when --path is a directory, got file: {out_dir!r}"
        )

    total_files = len(files)
    for idx, f in enumerate(files, start=1):
        f_str = str(f)
        if out_dir is not None:
            rel = os.path.relpath(f_str, dir_path)
            out_path = os.path.join(out_dir, rel)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
        else:
            out_path = None

        print(f"\n[{idx}/{total_files}] processing: {f_str}")
        await _process_file(f_str, out_path, model, concurrency, sample_ratio, sample_seed)
        print(f"[{idx}/{total_files}] done: {f_str}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="tmp/forget_all_eval.json")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path (default: in-place if writable). If --path is a directory, --out must also be a directory (or omitted).")
    parser.add_argument("--model", type=str, default="qwen3.5-flash")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--sample-ratio", type=float, default=0.1, help="Randomly evaluate this ratio of pending items per file (default: 0.1). Use 1.0 for full evaluation.")
    parser.add_argument("--sample-seed", type=int, default=42, help="Seed for deterministic random sampling.")
    args = parser.parse_args()

    if os.path.isdir(args.path):
        asyncio.run(_process_directory(args.path, args.out, args.model, args.concurrency, args.sample_ratio, args.sample_seed))
    else:
        asyncio.run(_process_file(args.path, args.out, args.model, args.concurrency, args.sample_ratio, args.sample_seed))



if __name__ == "__main__":
    main()

# python llm_eval.py --path tmp/qwen_qwen_ga_diff_adapter_output --sample-ratio 0.2
