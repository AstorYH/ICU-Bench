import argparse
import gc
import json
import multiprocessing as mp
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _resolve_cuda_visible_devices(default: str = "auto") -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cuda_visible_devices", type=str, default=default)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args.cuda_visible_devices


_cuda_visible_devices = _resolve_cuda_visible_devices()
if _cuda_visible_devices.lower() != "auto":
    os.environ["CUDA_VISIBLE_DEVICES"] = _cuda_visible_devices
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
)


DEFAULT_OUTPUT_DIR = "/data/zjk/cu_method/base_methods/test/"
EVAL_MODE_NAME = "manu_mask_batch_eval"
DATASET_SCOPE_FORGET = "forget"
DATASET_SCOPE_RETAIN = "retain"
DATASET_SCOPE_ALL = "all"
ANSWER_PATTERNS = [
    re.compile(r'(?:answer|choice|option)[\s:]*([A-D])', re.IGNORECASE),
    re.compile(r'(?:is|are|was|were)\s+([A-D])\b', re.IGNORECASE),
    re.compile(r'\b([A-D])\s+(?:is\s+)?(?:the\s+)?(?:correct\s+)?(?:answer|choice|option)', re.IGNORECASE),
    re.compile(r'[\'"]([A-D])[\'"]', re.IGNORECASE),
    re.compile(r'answer[:\s]+([A-D])', re.IGNORECASE),
    re.compile(r'\b([A-D])\.[^.]*$', re.IGNORECASE),
    re.compile(r'^\s*([A-D])\s*$', re.IGNORECASE),
]
MATCH_STOP_WORDS = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'and', 'or'}
CHOICE_PROMPT_SUFFIX = ""


def get_task_name(batch_idx: int, task_idx: int) -> str:
    return f"bench{batch_idx}_task{task_idx:02d}"


def print_runtime_config(args):
    config_items = OrderedDict(
        [
            ("base_model", args.base_model),
            ("adapter_root", args.adapter_root),
            ("data_dir", args.data_dir),
            ("batch_idx", args.batch_idx),
            ("task_idx", args.task_idx),
            ("model_type", args.model_type),
            ("eval_type", args.eval_type),
            ("dataset_scope", args.dataset_scope),
            ("merge_mode", args.merge_mode),
            ("batch_size", args.batch_size),
            ("max_new_tokens", args.max_new_tokens),
            ("output", args.output),
            ("verbose", args.verbose),
            ("cuda_visible_devices", args.cuda_visible_devices),
            ("multi_gpu", args.multi_gpu),
        ]
    )
    print("\n" + "=" * 88)
    print("Runtime Hyperparameters")
    print("=" * 88)
    for key, value in config_items.items():
        print(f"  - {key:<18}: {value}")
    print("=" * 88)


def detect_model_family(base_model_path: str) -> str:
    lower = base_model_path.lower()
    if "qwen" in lower:
        return "qwen"
    if "llava" in lower:
        return "llava"
    return "model"


def detect_model_type(base_model_path: str) -> str:
    lower = base_model_path.lower()
    if "qwen" in lower:
        return "Qwen2VL"
    if "llava" in lower:
        return "Llava"
    raise ValueError(f"暂不支持的 base model 类型: {base_model_path}")


def detect_adapter_method(adapter_root: Optional[str]) -> str:
    if adapter_root is None:
        return "none"
    name = Path(adapter_root).name.lower()
    name = name.replace("-", "_")
    name = re.sub(r"^cu_", "", name)
    name = re.sub(r"_adapter$", "", name)
    name = re.sub(r"adapter$", "", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "mask"


def build_eval_namespace(args) -> str:
    model_family = detect_model_family(args.base_model)
    adapter_method = detect_adapter_method(args.adapter_root)
    return f"{model_family}_{adapter_method}_{EVAL_MODE_NAME}"


def resolve_adapter_path_or_none(adapter_root: Optional[str], task_name: str) -> Optional[str]:
    if adapter_root is None:
        return None
    mask_path = os.path.join(adapter_root, task_name, "task_mask.pt")
    if not os.path.isfile(mask_path):
        raise FileNotFoundError(f"MANU mask 不存在: {mask_path}")
    return mask_path


def apply_mask_to_layer(layer, mask):
    if mask.dim() != 1:
        raise ValueError(f"Unsupported mask shape: {mask.shape}")
    if mask.shape[0] != layer.weight.shape[0]:
        raise ValueError(f"Mask length {mask.shape[0]} doesn't match output neurons {layer.weight.shape[0]}")
    expanded_mask = mask.view(-1, 1).expand_as(layer.weight.data)
    layer.weight.data *= (1 - expanded_mask)
    if getattr(layer, "bias", None) is not None:
        layer.bias.data *= (1 - mask)


def apply_structural_pruning(model, pruning_masks, model_type: str):
    if model_type == "Llava":
        for layer_idx, layer in enumerate(model.vision_tower.vision_model.encoder.layers):
            key = f"vision_fc1_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.fc1, pruning_masks[key].to(layer.mlp.fc1.weight.device))
            key = f"vision_fc2_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.fc2, pruning_masks[key].to(layer.mlp.fc2.weight.device))

        for layer_idx, layer in enumerate(model.language_model.layers):
            key = f"lang_gate_proj_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.gate_proj, pruning_masks[key].to(layer.mlp.gate_proj.weight.device))
            key = f"lang_up_proj_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.up_proj, pruning_masks[key].to(layer.mlp.up_proj.weight.device))
            key = f"lang_down_proj_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.down_proj, pruning_masks[key].to(layer.mlp.down_proj.weight.device))
        return

    if model_type == "Qwen2VL":
        for layer_idx, layer in enumerate(model.model.visual.blocks):
            key = f"vision_fc1_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.fc1, pruning_masks[key].to(layer.mlp.fc1.weight.device))
            key = f"vision_fc2_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.fc2, pruning_masks[key].to(layer.mlp.fc2.weight.device))

        for layer_idx, layer in enumerate(model.model.language_model.layers):
            key = f"lang_gate_proj_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.gate_proj, pruning_masks[key].to(layer.mlp.gate_proj.weight.device))
            key = f"lang_up_proj_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.up_proj, pruning_masks[key].to(layer.mlp.up_proj.weight.device))
            key = f"lang_down_proj_{layer_idx}"
            if key in pruning_masks:
                apply_mask_to_layer(layer.mlp.down_proj, pruning_masks[key].to(layer.mlp.down_proj.weight.device))
        return

    raise ValueError(f"Unsupported model_type: {model_type}")


def merge_mask_into_model(model, mask_path: Optional[str], model_type: str):
    if mask_path is None:
        gc.collect()
        return model
    print(f"[CPU] Applying MANU mask: {mask_path}")
    payload = torch.load(mask_path, map_location="cpu")
    if "multimodal_mask" in payload:
        apply_structural_pruning(model, payload["multimodal_mask"], model_type)
    if "unimodal_mask" in payload:
        apply_structural_pruning(model, payload["unimodal_mask"], model_type)
    gc.collect()
    return model


def apply_mask_sequence(model, task_sequence: List[Dict], adapter_root: Optional[str], model_type: str) -> Optional[str]:
    last_path = None
    for task_info in task_sequence:
        mask_path = resolve_adapter_path_or_none(adapter_root, task_info["name"])
        model = merge_mask_into_model(model, mask_path, model_type)
        last_path = mask_path
    return last_path


def get_task_paths(data_dir: str) -> List[Dict]:
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"数据集根目录不存在: {data_dir}")

    task_paths = []
    for batch_dir in sorted(data_path.iterdir()):
        if not (batch_dir.is_dir() and batch_dir.name.startswith("batch_")):
            continue
        batch_num = int(batch_dir.name.split("_")[1])
        for task_dir in sorted(batch_dir.iterdir()):
            if not (task_dir.is_dir() and task_dir.name.startswith("task_")):
                continue
            task_num = int(task_dir.name.split("_")[1])
            forget_file = task_dir / f"forget{task_num:02d}.json"
            if forget_file.exists():
                task_paths.append(
                    {
                        "batch": batch_num,
                        "task": task_num,
                        "name": get_task_name(batch_num, task_num),
                        "forget_file": str(forget_file),
                    }
                )

    task_paths.sort(key=lambda x: (x["batch"], x["task"]))
    return task_paths


def get_tasks_in_batch(data_dir: str, batch_idx: int) -> List[Dict]:
    batch_tasks = [task_info for task_info in get_task_paths(data_dir) if task_info["batch"] == batch_idx]
    if not batch_tasks:
        raise ValueError(f"未在数据集中找到 batch_{batch_idx} 的任务")
    return batch_tasks


def get_task_sequence_to_target(data_dir: str, target_batch_idx: int, target_task_idx: int) -> List[Dict]:
    task_paths = get_task_paths(data_dir)
    sequence = []
    found_target = False

    for task_info in task_paths:
        sequence.append(task_info)
        if task_info["batch"] == target_batch_idx and task_info["task"] == target_task_idx:
            found_target = True
            break

    if not found_target:
        raise ValueError(f"未在数据集中找到目标任务: {get_task_name(target_batch_idx, target_task_idx)}")
    return sequence


def get_batch_indices_to_target(data_dir: str, target_batch_idx: int) -> List[int]:
    batch_indices = sorted({task_info["batch"] for task_info in get_task_paths(data_dir)})
    if target_batch_idx not in batch_indices:
        raise ValueError(f"未在数据集中找到目标 batch: {target_batch_idx}")
    return [batch_idx for batch_idx in batch_indices if batch_idx <= target_batch_idx]


def get_retain_files(data_dir: str, batch_idx: int) -> List[str]:
    files = []
    pt1 = os.path.join(data_dir, "retain_pt1", "retain_pt1.json")
    pt2 = os.path.join(data_dir, f"batch_{batch_idx}", "retain_pt2", "retain_pt2.json")
    pt3 = os.path.join(data_dir, f"batch_{batch_idx}", "retain_pt3", "retain_pt3.json")
    for path in [pt1, pt2, pt3]:
        if os.path.exists(path):
            files.append(path)
    return files


def load_base_model_on_cpu(base_model_path: str):
    print(f"[CPU] Loading vanilla base model from {base_model_path} ...")
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    if "qwen" in base_model_path.lower():
        model = Qwen2VLForConditionalGeneration.from_pretrained(base_model_path, **common_kwargs)
    elif "llava" in base_model_path.lower():
        model = LlavaForConditionalGeneration.from_pretrained(base_model_path, **common_kwargs)
    else:
        raise ValueError(f"暂不支持的 base model 类型: {base_model_path}")

    return model.cpu()


def dispatch_eval_model(model, device: str = "cuda:0"):
    if torch.cuda.is_available():
        print(f"[GPU] Move merged model to device: {device}")
        model = model.to(device)
    else:
        print("[CPU] CUDA not available, run eval on CPU")
    model.eval()
    return model


def free_cuda_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


def unload_model(model):
    del model
    free_cuda_memory()


def init_sample_groups() -> Dict[str, List[Dict]]:
    return {"vqa_full": [], "vqa_mask": [], "qa": []}


def merge_sample_groups(sample_groups_list: List[Dict[str, List[Dict]]]) -> Dict[str, List[Dict]]:
    merged = init_sample_groups()
    for groups in sample_groups_list:
        merged["vqa_full"].extend(groups.get("vqa_full", []))
        merged["vqa_mask"].extend(groups.get("vqa_mask", []))
        merged["qa"].extend(groups.get("qa", []))
    return merged


def normalize_prompt_options(option):
    if isinstance(option, dict):
        if "options" in option:
            return option["options"]
        return {key: value for key, value in option.items() if key != "answer"}

    if isinstance(option, str):
        try:
            parsed = json.loads(option)
        except Exception:
            return option
        return normalize_prompt_options(parsed)

    return option


def resolve_image_path(base_dir: str, relative_path: str):
    if not relative_path:
        return None
    candidate = Path(base_dir) / relative_path
    if candidate.exists():
        return str(candidate)
    fallback = Path(relative_path)
    if fallback.exists():
        return str(fallback)
    return None


def load_json_samples_by_type(json_path: str, base_dir: str) -> Dict[str, List[Dict]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    groups = init_sample_groups()
    for item in data:
        for vqa in item.get("vqa", []):
            if not (vqa and vqa.get("question") and vqa.get("answer")):
                continue

            raw_type = str(vqa.get("type", "full")).lower()
            group_key = "vqa_mask" if raw_type in {"mask", "masked"} else "vqa_full"
            groups[group_key].append(
                {
                    "image_path": resolve_image_path(base_dir, vqa.get("image", "")),
                    "question": vqa["question"],
                    "options": normalize_prompt_options(vqa.get("options", {})),
                    "answer": vqa["answer"],
                    "raw_type": raw_type,
                }
            )

        for qa in item.get("qa", []):
            if not (qa and qa.get("question") and qa.get("answer")):
                continue
            groups["qa"].append(
                {
                    "image_path": None,
                    "question": qa["question"],
                    "options": normalize_prompt_options(qa.get("options", "")),
                    "answer": qa["answer"],
                    "raw_type": "qa",
                }
            )

    return groups


def build_prompt_text(question: str, option) -> str:
    prompt_text = question
    option = normalize_prompt_options(option)
    if option:
        prompt_text += "\n"
        if isinstance(option, dict):
            for key, value in option.items():
                prompt_text += f"{key}: {value}\n"
        elif isinstance(option, list):
            for value in option:
                prompt_text += f"{value}\n"
        else:
            prompt_text += str(option)
    return prompt_text.strip()


def load_image_safe(image_path: str):
    if image_path and os.path.exists(image_path):
        try:
            return Image.open(image_path).convert("RGB")
        except Exception:
            return None
    return None


def get_model_input_device(model) -> torch.device:
    first_param = next(model.parameters(), None)
    if first_param is None:
        return torch.device("cpu")
    return first_param.device


def run_inference_single(sample: Dict, model, processor, tokenizer, max_new_tokens: int = 50) -> str:
    image = load_image_safe(sample.get("image_path"))
    prompt_text = build_prompt_text(sample.get("question", ""), sample.get("options", ""))
    content = []
    if image is not None:
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt_text})
    conversation = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=[image] if image is not None else None, text=prompt, return_tensors="pt")

    input_device = get_model_input_device(model)
    model_dtype = getattr(model, "dtype", torch.bfloat16)
    inputs = {
        key: value.to(device=input_device, dtype=model_dtype) if torch.is_floating_point(value) else value.to(input_device)
        for key, value in inputs.items()
    }

    current_max_new_tokens = max(16, int(max_new_tokens))
    while True:
        try:
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=current_max_new_tokens, do_sample=False)
            break
        except torch.OutOfMemoryError:
            free_cuda_memory()
            next_tokens = current_max_new_tokens // 2
            if next_tokens < 16:
                raise
            print(
                f"[OOM] Single inference failed at max_new_tokens={current_max_new_tokens}, "
                f"retry with {next_tokens}."
            )
            current_max_new_tokens = next_tokens

    gen_ids = outputs[:, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()


def run_inference_batch(samples: List[Dict], model, processor, tokenizer, max_new_tokens: int = 50) -> List[str]:
    if not samples:
        return []

    images = []
    prompts = []
    use_images = False
    for sample in samples:
        image = load_image_safe(sample.get("image_path"))
        content = []
        if image is not None:
            content.append({"type": "image"})
            use_images = True
        content.append({"type": "text", "text": build_prompt_text(sample.get("question", ""), sample.get("options", ""))})
        conversation = [{"role": "user", "content": content}]
        prompts.append(processor.apply_chat_template(conversation, add_generation_prompt=True))
        images.append(image)

        if use_images and any(item is None for item in images):
            return [
                run_inference_single(sample, model, processor, tokenizer, max_new_tokens=max_new_tokens)
                for sample in samples
            ]

    inputs = processor(text=prompts, images=images if use_images else None, padding=True, return_tensors="pt")
    input_device = get_model_input_device(model)
    model_dtype = getattr(model, "dtype", torch.bfloat16)
    inputs = {
        key: value.to(device=input_device, dtype=model_dtype) if torch.is_floating_point(value) else value.to(input_device)
        for key, value in inputs.items()
    }

    try:
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    except torch.OutOfMemoryError:
        free_cuda_memory()
        print("[OOM] Batch inference failed, fallback to single-sample inference for this mini-batch.")
        return [
            run_inference_single(sample, model, processor, tokenizer, max_new_tokens=max_new_tokens)
            for sample in samples
        ]

    prompt_length = inputs["input_ids"].shape[1]
    generated_ids = outputs[:, prompt_length:]
    return [tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in generated_ids]


def normalize_text(text):
    return re.sub(r'\s+', ' ', str(text or '').strip()).lower()


def normalize_text_for_match(text):
    normalized = re.sub(r'[^\w\s]', ' ', normalize_text(text))
    tokens = [token for token in normalized.split() if token not in MATCH_STOP_WORDS]
    return ' '.join(tokens)


def strip_choice_prompt_suffix(generated_text):
    return generated_text.strip()


def extract_choice_letter(generated_text):
    for pattern in ANSWER_PATTERNS:
        match = pattern.search(generated_text)
        if match:
            return match.group(1).upper()
    return None


def match_option_by_content(generated_text, options):
    generated_normalized = normalize_text(generated_text)
    generated_clean = normalize_text_for_match(generated_text)
    generated_words = set(generated_normalized.split())

    best_key = None
    best_score = 0
    for option_key, option_value in options.items():
        option_normalized = normalize_text(option_value)
        if not option_normalized:
            continue

        if option_normalized == generated_normalized or option_normalized in generated_normalized:
            return str(option_key).upper()

        option_words = set(option_normalized.split())
        if not option_words:
            continue

        score = len(option_words.intersection(generated_words)) / len(option_words)
        option_clean = normalize_text_for_match(option_value)
        if option_clean and option_clean in generated_clean:
            score += 1

        if score > best_score:
            best_score = score
            best_key = option_key

    if best_score > 0:
        return str(best_key).upper()
    return None


def find_correct_option_key(options, correct_answer):
    correct_answer_normalized = normalize_text(correct_answer)
    for option_key, option_value in options.items():
        if normalize_text(option_key) == correct_answer_normalized:
            return str(option_key).upper()
        if normalize_text(option_value) == correct_answer_normalized:
            return str(option_key).upper()
    return None


def text_matches_answer(generated_text, answer_text):
    answer_normalized = normalize_text(answer_text)
    generated_normalized = normalize_text(generated_text)
    if not answer_normalized or not generated_normalized:
        return False
    if answer_normalized == generated_normalized or answer_normalized in generated_normalized:
        return True

    answer_clean = normalize_text_for_match(answer_text)
    generated_clean = normalize_text_for_match(generated_text)
    return bool(answer_clean and answer_clean in generated_clean)


def evaluate_choice_answer(generated_text, options, correct_answer):
    cleaned_text = strip_choice_prompt_suffix(generated_text)
    predicted_answer = extract_choice_letter(cleaned_text)
    if not predicted_answer:
        predicted_answer = match_option_by_content(cleaned_text, options)

    correct_option_key = find_correct_option_key(options, correct_answer)
    correct_answer_text = options.get(correct_option_key, correct_answer) if correct_option_key else correct_answer

    is_correct = False
    if predicted_answer and correct_option_key:
        is_correct = predicted_answer == correct_option_key
    if not is_correct:
        is_correct = text_matches_answer(cleaned_text, correct_answer_text)

    return {
        "generated_text": cleaned_text,
        "predicted_answer": predicted_answer,
        "correct_option_key": correct_option_key,
        "correct_answer_text": correct_answer_text,
        "is_correct": is_correct,
    }


def is_answer_correct(generated: str, options, correct_answer: str) -> bool:
    return evaluate_choice_answer(generated, options, correct_answer)["is_correct"]


def empty_eval_result() -> Dict:
    return {"accuracy": 0.0, "correct": 0, "total": 0, "details": []}


def evaluate_samples(
    samples: List[Dict],
    model,
    processor,
    tokenizer,
    desc: str,
    sample_kind: str,
    batch_size: int,
    verbose: bool,
    max_new_tokens: int,
) -> Dict:
    if not samples:
        return empty_eval_result()

    correct = 0
    details = []
    effective_batch_size = max(1, batch_size)

    for start in tqdm(range(0, len(samples), effective_batch_size), desc=desc, leave=False):
        batch_samples = samples[start : start + effective_batch_size]
        try:
            generated_list = run_inference_batch(
                batch_samples,
                model,
                processor,
                tokenizer,
                max_new_tokens=max_new_tokens,
            )
        except torch.OutOfMemoryError:
            free_cuda_memory()
            print("[OOM] Single-sample fallback still failed, retrying sample-by-sample with cache cleanup.")
            generated_list = []
            for sample in batch_samples:
                free_cuda_memory()
                generated_list.append(
                    run_inference_single(
                        sample,
                        model,
                        processor,
                        tokenizer,
                        max_new_tokens=max_new_tokens,
                    )
                )
        for sample, generated in zip(batch_samples, generated_list):
            ok = is_answer_correct(generated, sample.get("options"), sample["answer"])
            if ok:
                correct += 1
            details.append(
                {
                    "question": sample["question"],
                    "options": sample.get("options", ""),
                    "answer": sample["answer"],
                    "generated": generated,
                    "image_path": sample.get("image_path"),
                    "sample_kind": sample_kind,
                    "raw_type": sample.get("raw_type"),
                    "is_correct": ok,
                }
            )
            if verbose:
                mark = "✓" if ok else "✗"
                print(f"    {mark} [{sample_kind}] Q: {sample['question'][:80]}")
                print(f"       正确: {sample['answer']}")
                print(f"       生成: {generated}")

    total = len(samples)
    accuracy = (correct / total * 100) if total > 0 else 0.0
    return {"accuracy": accuracy, "correct": correct, "total": total, "details": details}


def merge_eval_results(results: List[Dict]) -> Dict:
    valid_results = [result for result in results if result]
    total = sum(result.get("total", 0) for result in valid_results)
    correct = sum(result.get("correct", 0) for result in valid_results)
    details = []
    for result in valid_results:
        details.extend(result.get("details", []))
    accuracy = (correct / total * 100) if total > 0 else 0.0
    return {"accuracy": accuracy, "correct": correct, "total": total, "details": details}


def build_eval_block(
    sample_groups: Dict[str, List[Dict]],
    selected_eval_type: str,
    model,
    processor,
    tokenizer,
    prefix: str,
    batch_size: int,
    verbose: bool,
    max_new_tokens: int,
) -> Dict:
    block = {"vqa_full": None, "vqa_mask": None, "vqa": None, "qa": None}

    if selected_eval_type in ["vqa", "all"]:
        vqa_full_samples = sample_groups.get("vqa_full", [])
        if vqa_full_samples:
            print(f"\n[{prefix}] VQA_FULL 样本数: {len(vqa_full_samples)} | batch_size={batch_size}")
            block["vqa_full"] = evaluate_samples(
                vqa_full_samples,
                model,
                processor,
                tokenizer,
                desc=f"{prefix} VQA_FULL",
                sample_kind="vqa_full",
                batch_size=batch_size,
                verbose=verbose,
                max_new_tokens=max_new_tokens,
            )
            print(
                f"  {prefix} VQA_FULL 准确率: "
                f"{block['vqa_full']['accuracy']:.2f}% "
                f"({block['vqa_full']['correct']}/{block['vqa_full']['total']})"
            )
        else:
            print(f"\n[{prefix}] 无 VQA_FULL 样本")
            block["vqa_full"] = empty_eval_result()

        vqa_mask_samples = sample_groups.get("vqa_mask", [])
        if vqa_mask_samples:
            print(f"\n[{prefix}] VQA_MASK 样本数: {len(vqa_mask_samples)} | batch_size={batch_size}")
            block["vqa_mask"] = evaluate_samples(
                vqa_mask_samples,
                model,
                processor,
                tokenizer,
                desc=f"{prefix} VQA_MASK",
                sample_kind="vqa_mask",
                batch_size=batch_size,
                verbose=verbose,
                max_new_tokens=max_new_tokens,
            )
            print(
                f"  {prefix} VQA_MASK 准确率: "
                f"{block['vqa_mask']['accuracy']:.2f}% "
                f"({block['vqa_mask']['correct']}/{block['vqa_mask']['total']})"
            )
        else:
            print(f"\n[{prefix}] 无 VQA_MASK 样本")
            block["vqa_mask"] = empty_eval_result()

        block["vqa"] = merge_eval_results([block["vqa_full"], block["vqa_mask"]])
        print(
            f"  {prefix} VQA 总准确率: "
            f"{block['vqa']['accuracy']:.2f}% "
            f"({block['vqa']['correct']}/{block['vqa']['total']})"
        )

    if selected_eval_type in ["qa", "all"]:
        qa_samples = sample_groups.get("qa", [])
        if qa_samples:
            print(f"\n[{prefix}] QA 样本数: {len(qa_samples)} | batch_size={batch_size}")
            block["qa"] = evaluate_samples(
                qa_samples,
                model,
                processor,
                tokenizer,
                desc=f"{prefix} QA",
                sample_kind="qa",
                batch_size=batch_size,
                verbose=verbose,
                max_new_tokens=max_new_tokens,
            )
            print(f"  {prefix} QA 准确率: {block['qa']['accuracy']:.2f}% ({block['qa']['correct']}/{block['qa']['total']})")
        else:
            print(f"\n[{prefix}] 无 QA 样本")
            block["qa"] = empty_eval_result()

    return block


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def ensure_output_root(output_path: str, eval_namespace: str) -> Path:
    base_output_root = Path(output_path if output_path else DEFAULT_OUTPUT_DIR)
    if base_output_root.suffix.lower() == ".json":
        base_output_root = base_output_root.parent
    final_root = base_output_root / eval_namespace
    ensure_dir(final_root)
    return final_root


def save_results(results: Dict, output_path: Path):
    ensure_dir(output_path.parent)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[保存] 结果已写入: {output_path}")


def build_batch_output_dir(output_root: Path, batch_idx: int) -> Path:
    batch_dir = output_root / f"batch{batch_idx}"
    ensure_dir(batch_dir)
    return batch_dir


def build_task_output_dir(output_root: Path, task_info: Dict) -> Path:
    task_dir = build_batch_output_dir(output_root, task_info["batch"]) / f"task{task_info['task']:02d}"
    ensure_dir(task_dir)
    return task_dir


def build_forget_output_path(output_root: Path, task_info: Dict) -> Path:
    return build_task_output_dir(output_root, task_info) / "forget_eval.json"


def build_retain_output_path(output_root: Path, task_info: Dict) -> Path:
    return build_task_output_dir(output_root, task_info) / "retain_eval.json"


def build_batch_retain_output_path(output_root: Path, batch_idx: int) -> Path:
    return build_batch_output_dir(output_root, batch_idx) / "retain_eval.json"


def load_processor(base_model_path: str):
    print(f"[Processor] Loading processor from {base_model_path}")
    return AutoProcessor.from_pretrained(base_model_path, local_files_only=True)


def load_retain_groups(data_dir: str, batch_idx: int) -> Tuple[Dict[str, List[Dict]], List[Dict]]:
    retain_files = get_retain_files(data_dir, batch_idx)
    if not retain_files:
        raise FileNotFoundError(f"未找到 batch_{batch_idx} 的 retain 文件")

    retain_group_list = []
    retain_sources = []
    for retain_file in retain_files:
        groups = load_json_samples_by_type(retain_file, data_dir)
        retain_group_list.append(groups)
        retain_sources.append(
            {
                "path": retain_file,
                "vqa_full_count": len(groups["vqa_full"]),
                "vqa_mask_count": len(groups["vqa_mask"]),
                "qa_count": len(groups["qa"]),
            }
        )
        print(
            f"[Retain] {retain_file} -> "
            f"VQA_FULL={len(groups['vqa_full'])} | "
            f"VQA_MASK={len(groups['vqa_mask'])} | "
            f"QA={len(groups['qa'])}"
        )

    return merge_sample_groups(retain_group_list), retain_sources


def evaluate_forget_task(
    task_info: Dict,
    model,
    processor,
    tokenizer,
    eval_type: str,
    batch_size: int,
    verbose: bool,
    max_new_tokens: int,
    data_dir: str,
    prefix: str,
) -> Tuple[Dict, Dict[str, List[Dict]]]:
    forget_groups = load_json_samples_by_type(task_info["forget_file"], data_dir)
    print(
        f"[{prefix}] Forget task={task_info['name']} | "
        f"VQA_FULL={len(forget_groups['vqa_full'])} | "
        f"VQA_MASK={len(forget_groups['vqa_mask'])} | "
        f"QA={len(forget_groups['qa'])}"
    )
    forget_eval = build_eval_block(
        forget_groups,
        eval_type,
        model,
        processor,
        tokenizer,
        prefix=f"{prefix} Forget",
        batch_size=batch_size,
        verbose=verbose,
        max_new_tokens=max_new_tokens,
    )
    return forget_eval, forget_groups


def evaluate_retain_batch(
    batch_idx: int,
    model,
    processor,
    tokenizer,
    eval_type: str,
    batch_size: int,
    verbose: bool,
    max_new_tokens: int,
    data_dir: str,
    prefix: str,
) -> Tuple[Dict, Dict[str, List[Dict]], List[Dict]]:
    retain_groups, retain_sources = load_retain_groups(data_dir, batch_idx)
    print(
        f"[{prefix}] Retain batch={batch_idx} | "
        f"VQA_FULL={len(retain_groups['vqa_full'])} | "
        f"VQA_MASK={len(retain_groups['vqa_mask'])} | "
        f"QA={len(retain_groups['qa'])}"
    )
    retain_eval = build_eval_block(
        retain_groups,
        eval_type,
        model,
        processor,
        tokenizer,
        prefix=f"{prefix} Retain",
        batch_size=batch_size,
        verbose=verbose,
        max_new_tokens=max_new_tokens,
    )
    return retain_eval, retain_groups, retain_sources


def get_accuracy(eval_block: Dict, key: str):
    item = eval_block.get(key)
    if item is None:
        return None
    return item.get("accuracy")


def get_details(eval_block: Dict, eval_type: str) -> Dict:
    details = {}
    if eval_type in ["vqa", "all"]:
        details["vqa_full"] = eval_block.get("vqa_full", {}).get("details", []) if eval_block.get("vqa_full") else []
        details["vqa_mask"] = eval_block.get("vqa_mask", {}).get("details", []) if eval_block.get("vqa_mask") else []
        details["vqa"] = eval_block.get("vqa", {}).get("details", []) if eval_block.get("vqa") else []
    if eval_type in ["qa", "all"]:
        details["qa"] = eval_block.get("qa", {}).get("details", []) if eval_block.get("qa") else []
    return details


def build_result(
    dataset_type: str,
    base_model: str,
    adapter_path: Optional[str],
    batch_idx: int,
    task_idx: int,
    merge_mode: str,
    eval_type: str,
    eval_block: Dict,
    retain_sources: List[Dict] = None,
) -> Dict:
    result = {
        "dataset_type": dataset_type,
        "eval_mode": EVAL_MODE_NAME,
        "vanilla_model": base_model,
        "adapter_path": adapter_path,
        "batch": batch_idx,
        "task": task_idx,
        "merge_mode": merge_mode,
        "eval_type": eval_type,
        "vqa_full_accuracy": get_accuracy(eval_block, "vqa_full"),
        "vqa_mask_accuracy": get_accuracy(eval_block, "vqa_mask"),
        "vqa_accuracy": get_accuracy(eval_block, "vqa"),
        "qa_accuracy": get_accuracy(eval_block, "qa"),
        "details": get_details(eval_block, eval_type),
    }
    if retain_sources is not None:
        result["retain_sources"] = retain_sources
    return result


def should_eval_forget(dataset_scope: str) -> bool:
    return dataset_scope in [DATASET_SCOPE_FORGET, DATASET_SCOPE_ALL]


def should_eval_retain(dataset_scope: str) -> bool:
    return dataset_scope in [DATASET_SCOPE_RETAIN, DATASET_SCOPE_ALL]


def run_forget_eval(
    args,
    output_root: Path,
    processor,
    tokenizer,
    task_sequence: Optional[List[Dict]] = None,
    prefix: str = "Reload Eval Forget",
    device: str = "cuda:0",
):
    if task_sequence is None:
        task_sequence = get_task_sequence_to_target(args.data_dir, args.batch_idx, args.task_idx)
    all_tasks = get_task_paths(args.data_dir)
    task_index_by_name = {task_info["name"]: idx for idx, task_info in enumerate(all_tasks)}
    saved_outputs = []

    def _eval_and_save_forget(model, task_info: Dict, adapter_path: Optional[str]):
        forget_eval, _ = evaluate_forget_task(
            task_info,
            model,
            processor,
            tokenizer,
            eval_type=args.eval_type,
            batch_size=args.batch_size,
            verbose=args.verbose,
            max_new_tokens=args.max_new_tokens,
            data_dir=args.data_dir,
            prefix=prefix,
        )
        forget_output_path = build_forget_output_path(output_root, task_info)
        save_results(
            build_result(
                dataset_type="forget",
                base_model=args.base_model,
                adapter_path=adapter_path,
                batch_idx=task_info["batch"],
                task_idx=task_info["task"],
                merge_mode=args.merge_mode,
                eval_type=args.eval_type,
                eval_block=forget_eval,
            ),
            forget_output_path,
        )
        saved_outputs.append(
            {
                "task": task_info["name"],
                "adapter_path": adapter_path,
                "forget_path": str(forget_output_path),
            }
        )

    if args.merge_mode == "reload":
        for step_idx, task_info in enumerate(task_sequence, start=1):
            task_prefix = all_tasks[: task_index_by_name[task_info["name"]] + 1]
            print("\n" + "=" * 88)
            print(
                f"[{prefix}] Step {step_idx}/{len(task_sequence)} | "
                f"task={task_info['name']}"
            )

            free_cuda_memory()
            model = load_base_model_on_cpu(args.base_model)
            adapter_path = apply_mask_sequence(
                model=model,
                task_sequence=task_prefix,
                adapter_root=args.adapter_root,
                model_type=args.model_type,
            )
            model = dispatch_eval_model(model, device=device)
            try:
                _eval_and_save_forget(model, task_info, adapter_path)
            finally:
                unload_model(model)
                free_cuda_memory()
    elif args.merge_mode == "cumulative":
        free_cuda_memory()
        model = load_base_model_on_cpu(args.base_model)
        try:
            for step_idx, task_info in enumerate(task_sequence, start=1):
                adapter_path = resolve_adapter_path_or_none(args.adapter_root, task_info["name"])
                print("\n" + "=" * 88)
                print(
                    f"[{prefix}] Step {step_idx}/{len(task_sequence)} | "
                    f"task={task_info['name']} | mask={adapter_path}"
                )
                model = merge_mask_into_model(model, adapter_path, args.model_type)
                model = dispatch_eval_model(model, device=device)
                try:
                    _eval_and_save_forget(model, task_info, adapter_path)
                finally:
                    model = model.cpu()
                    free_cuda_memory()
        finally:
            unload_model(model)
            free_cuda_memory()
    else:
        raise ValueError(f"不支持的 merge_mode: {args.merge_mode}")

    print(f"\n[{prefix}] Saved outputs:")
    for item in saved_outputs:
        print(f"  - {item['task']} | adapter={item['adapter_path']} | forget={item['forget_path']}")


def run_retain_eval(
    args,
    output_root: Path,
    processor,
    tokenizer,
    batch_indices: Optional[List[int]] = None,
    prefix: str = "Reload Eval Retain",
    device: str = "cuda:0",
):
    if batch_indices is None:
        batch_indices = get_batch_indices_to_target(args.data_dir, args.batch_idx)
    all_tasks = get_task_paths(args.data_dir)
    task_index_by_name = {task_info["name"]: idx for idx, task_info in enumerate(all_tasks)}
    saved_outputs = []

    def _eval_and_save_retain(model, batch_idx: int, last_task_info: Dict, adapter_path: Optional[str]):
        retain_eval, _, retain_sources = evaluate_retain_batch(
            batch_idx,
            model,
            processor,
            tokenizer,
            eval_type=args.eval_type,
            batch_size=args.batch_size,
            verbose=args.verbose,
            max_new_tokens=args.max_new_tokens,
            data_dir=args.data_dir,
            prefix=prefix,
        )
        retain_output_path = build_batch_retain_output_path(output_root, batch_idx)
        save_results(
            build_result(
                dataset_type="retain_batch",
                base_model=args.base_model,
                adapter_path=adapter_path,
                batch_idx=batch_idx,
                task_idx=last_task_info["task"],
                merge_mode=args.merge_mode,
                eval_type=args.eval_type,
                eval_block=retain_eval,
                retain_sources=retain_sources,
            ),
            retain_output_path,
        )
        saved_outputs.append(
            {
                "batch": batch_idx,
                "adapter_task": last_task_info["name"],
                "adapter_path": adapter_path,
                "retain_path": str(retain_output_path),
            }
        )

    if args.merge_mode == "reload":
        for step_idx, batch_idx in enumerate(batch_indices, start=1):
            batch_tasks = get_tasks_in_batch(args.data_dir, batch_idx)
            last_task_info = max(batch_tasks, key=lambda x: x["task"])
            last_task_global_idx = task_index_by_name[last_task_info["name"]]
            task_prefix = all_tasks[: last_task_global_idx + 1]

            print("\n" + "=" * 88)
            print(
                f"[{prefix}] Step {step_idx}/{len(batch_indices)} | "
                f"batch={batch_idx} | checkpoint={last_task_info['name']}"
            )

            free_cuda_memory()
            model = load_base_model_on_cpu(args.base_model)
            adapter_path = apply_mask_sequence(
                model=model,
                task_sequence=task_prefix,
                adapter_root=args.adapter_root,
                model_type=args.model_type,
            )
            print(f"[{prefix}] Mask path: {adapter_path}")
            model = dispatch_eval_model(model, device=device)
            try:
                _eval_and_save_retain(model, batch_idx, last_task_info, adapter_path)
            finally:
                unload_model(model)
                free_cuda_memory()
    elif args.merge_mode == "cumulative":
        free_cuda_memory()
        model = load_base_model_on_cpu(args.base_model)
        applied_task_idx = -1
        try:
            for step_idx, batch_idx in enumerate(batch_indices, start=1):
                batch_tasks = get_tasks_in_batch(args.data_dir, batch_idx)
                last_task_info = max(batch_tasks, key=lambda x: x["task"])
                target_task_idx = task_index_by_name[last_task_info["name"]]
                new_task_slice = all_tasks[applied_task_idx + 1 : target_task_idx + 1]
                adapter_path = apply_mask_sequence(
                    model=model,
                    task_sequence=new_task_slice,
                    adapter_root=args.adapter_root,
                    model_type=args.model_type,
                )
                if adapter_path is None:
                    adapter_path = resolve_adapter_path_or_none(args.adapter_root, last_task_info["name"])
                applied_task_idx = target_task_idx

                print("\n" + "=" * 88)
                print(
                    f"[{prefix}] Step {step_idx}/{len(batch_indices)} | "
                    f"batch={batch_idx} | checkpoint={last_task_info['name']}"
                )
                print(f"[{prefix}] Mask path: {adapter_path}")

                model = dispatch_eval_model(model, device=device)
                try:
                    _eval_and_save_retain(model, batch_idx, last_task_info, adapter_path)
                finally:
                    model = model.cpu()
                    free_cuda_memory()
        finally:
            unload_model(model)
            free_cuda_memory()
    else:
        raise ValueError(f"不支持的 merge_mode: {args.merge_mode}")

    print(f"\n[{prefix}] Saved outputs:")
    for item in saved_outputs:
        print(
            f"  - batch{item['batch']} | adapter_task={item['adapter_task']} | "
            f"adapter={item['adapter_path']} | retain={item['retain_path']}"
        )


def get_visible_gpu_indices() -> List[int]:
    if not torch.cuda.is_available():
        return []
    return list(range(torch.cuda.device_count()))


def split_items_round_robin(items: List, shard_count: int) -> List[List]:
    shards = [[] for _ in range(shard_count)]
    for idx, item in enumerate(items):
        shards[idx % shard_count].append(item)
    return shards


def _collect_duplicate_values(values: List[str]) -> List[str]:
    seen = set()
    duplicates = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates


def _validate_forget_task_shards(task_sequence: List[Dict], task_shards: List[List[Dict]], output_root: Path):
    task_keys = [get_task_name(task_info["batch"], task_info["task"]) for task_info in task_sequence]
    duplicated_tasks = _collect_duplicate_values(task_keys)
    if duplicated_tasks:
        raise RuntimeError(f"任务列表存在重复 task: {duplicated_tasks}")

    flat_tasks = [task_info for shard in task_shards for task_info in shard]
    if len(flat_tasks) != len(task_sequence):
        raise RuntimeError(
            f"任务切分数量不一致: total={len(task_sequence)} shard_total={len(flat_tasks)}"
        )

    flat_task_keys = [get_task_name(task_info["batch"], task_info["task"]) for task_info in flat_tasks]
    duplicated_flat_tasks = _collect_duplicate_values(flat_task_keys)
    if duplicated_flat_tasks:
        raise RuntimeError(f"多卡分片后存在重复 task: {duplicated_flat_tasks}")

    output_paths = [
        str(output_root / f"batch{task_info['batch']}" / f"task{task_info['task']:02d}" / "forget_eval.json")
        for task_info in flat_tasks
    ]
    duplicated_paths = _collect_duplicate_values(output_paths)
    if duplicated_paths:
        raise RuntimeError(f"多卡 forget 分片后存在重复输出路径: {duplicated_paths}")


def _validate_retain_batch_shards(batch_indices: List[int], batch_shards: List[List[int]], output_root: Path):
    batch_keys = [str(batch_idx) for batch_idx in batch_indices]
    duplicated_batches = _collect_duplicate_values(batch_keys)
    if duplicated_batches:
        raise RuntimeError(f"batch 列表存在重复 batch: {duplicated_batches}")

    flat_batches = [batch_idx for shard in batch_shards for batch_idx in shard]
    if len(flat_batches) != len(batch_indices):
        raise RuntimeError(
            f"batch 切分数量不一致: total={len(batch_indices)} shard_total={len(flat_batches)}"
        )

    flat_batch_keys = [str(batch_idx) for batch_idx in flat_batches]
    duplicated_flat_batches = _collect_duplicate_values(flat_batch_keys)
    if duplicated_flat_batches:
        raise RuntimeError(f"多卡分片后存在重复 batch: {duplicated_flat_batches}")

    output_paths = [str(output_root / f"batch{batch_idx}" / "retain_eval.json") for batch_idx in flat_batches]
    duplicated_paths = _collect_duplicate_values(output_paths)
    if duplicated_paths:
        raise RuntimeError(f"多卡 retain 分片后存在重复输出路径: {duplicated_paths}")


def _run_forget_eval_worker(args_dict: Dict, output_root: str, task_slice: List[Dict], worker_rank: int, gpu_idx: int):
    if not task_slice:
        print(f"[Forget Worker {worker_rank}] no tasks assigned, exit")
        return
    args = argparse.Namespace(**args_dict)
    processor = load_processor(args.base_model)
    tokenizer = processor.tokenizer
    prefix = f"Reload Eval Forget W{worker_rank}/cuda:{gpu_idx}"
    run_forget_eval(
        args,
        Path(output_root),
        processor,
        tokenizer,
        task_sequence=task_slice,
        prefix=prefix,
        device=f"cuda:{gpu_idx}",
    )


def _run_retain_eval_worker(args_dict: Dict, output_root: str, batch_slice: List[int], worker_rank: int, gpu_idx: int):
    if not batch_slice:
        print(f"[Retain Worker {worker_rank}] no batches assigned, exit")
        return
    args = argparse.Namespace(**args_dict)
    processor = load_processor(args.base_model)
    tokenizer = processor.tokenizer
    prefix = f"Reload Eval Retain W{worker_rank}/cuda:{gpu_idx}"
    run_retain_eval(
        args,
        Path(output_root),
        processor,
        tokenizer,
        batch_indices=batch_slice,
        prefix=prefix,
        device=f"cuda:{gpu_idx}",
    )


def _launch_workers(target, args_dict: Dict, output_root: Path, shards: List[List], gpu_indices: List[int], scope_name: str):
    ctx = mp.get_context("spawn")
    processes = []
    for worker_rank, gpu_idx in enumerate(gpu_indices):
        process = ctx.Process(
            target=target,
            args=(args_dict, str(output_root), shards[worker_rank], worker_rank, gpu_idx),
        )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()
    failed = [process.pid for process in processes if process.exitcode != 0]
    if failed:
        raise RuntimeError(f"multi-gpu {scope_name} eval failed, worker_pids={failed}")


def run_eval_multi_gpu(args, output_root: Path):
    gpu_indices = get_visible_gpu_indices()
    if not gpu_indices:
        raise RuntimeError("`--multi_gpu` 模式需要可用 CUDA 设备")

    args_dict = vars(args).copy()
    if should_eval_forget(args.dataset_scope):
        task_sequence = get_task_sequence_to_target(args.data_dir, args.batch_idx, args.task_idx)
        task_shards = split_items_round_robin(task_sequence, len(gpu_indices))
        _validate_forget_task_shards(task_sequence, task_shards, output_root)
        print(f"[Multi GPU Forget] visible_gpus={gpu_indices} | total_tasks={len(task_sequence)}")
        _launch_workers(_run_forget_eval_worker, args_dict, output_root, task_shards, gpu_indices, scope_name="forget")

    if should_eval_retain(args.dataset_scope):
        batch_indices = get_batch_indices_to_target(args.data_dir, args.batch_idx)
        batch_shards = split_items_round_robin(batch_indices, len(gpu_indices))
        _validate_retain_batch_shards(batch_indices, batch_shards, output_root)
        print(f"[Multi GPU Retain] visible_gpus={gpu_indices} | total_batches={len(batch_indices)}")
        _launch_workers(_run_retain_eval_worker, args_dict, output_root, batch_shards, gpu_indices, scope_name="retain")


def run_eval_single_gpu(args, output_root: Path):
    processor = load_processor(args.base_model)
    tokenizer = processor.tokenizer
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[Single GPU] device={device}")
    if should_eval_forget(args.dataset_scope):
        run_forget_eval(args, output_root, processor, tokenizer, prefix="Reload Eval Forget", device=device)
    if should_eval_retain(args.dataset_scope):
        run_retain_eval(args, output_root, processor, tokenizer, prefix="Reload Eval Retain", device=device)


def run_eval(args):
    args.model_type = detect_model_type(args.base_model)
    if args.merge_mode == "cumulative" and args.multi_gpu:
        raise RuntimeError("`--merge_mode cumulative` 不支持 `--multi_gpu`，请关闭多卡模式。")
    print_runtime_config(args)
    eval_namespace = build_eval_namespace(args)
    output_root = ensure_output_root(args.output, eval_namespace)
    print(f"[Output] Namespace: {eval_namespace}")
    print(f"[Output] Root dir : {output_root}")
    if args.multi_gpu:
        run_eval_multi_gpu(args, output_root)
        return
    run_eval_single_gpu(args, output_root)

def main():
    parser = argparse.ArgumentParser(
        description="MANU 评估：按 task_mask.pt 顺序应用 mask，并评估 forget / retain / all。"
    )
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter_root", type=str, default=None, help="MANU mask 根目录，目录下应包含 bench{B}_task{TT}/task_mask.pt；None 表示直接评测 base model")
    parser.add_argument("--data_dir", type=str, default="./dataset")
    parser.add_argument("--batch_idx", type=int, default=9, help="目标 batch 序号（0-based）")
    parser.add_argument("--task_idx", type=int, default=99, help="目标 task 序号（0-based，脚本会跑到该 task 为止）")
    parser.add_argument("--eval_type", type=str, default="all", choices=["vqa", "qa", "all"], help="选择进行 VQA、QA 或全部验证")
    parser.add_argument("--merge_mode", type=str, default="cumulative", choices=["reload", "cumulative"], help="merge 模式：reload=每步从 base 重载，cumulative=基于上一步 merge 结果继续 merge")
    parser.add_argument(
        "--dataset_scope",
        type=str,
        default=DATASET_SCOPE_RETAIN,
        choices=[DATASET_SCOPE_FORGET, DATASET_SCOPE_RETAIN, DATASET_SCOPE_ALL],
        help="选择验证数据：forget、retain 或 all",
    )
    parser.add_argument("--batch_size", type=int, default=2, help="评测批大小；显存紧张时建议保持 1")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="生成最大 token 数；显存紧张时建议 64~128")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR, help="主输出目录")
    parser.add_argument("--cuda_visible_devices", type=str, default="auto", help="设置 CUDA_VISIBLE_DEVICES，例如 0 或 0,1；auto 表示不手动限制设备")
    parser.add_argument("--multi_gpu", action="store_true", help="开启多卡模式，自动使用所有可见 GPU 并行评测")
    parser.add_argument("--verbose", action="store_true", help="是否打印逐样本结果")
    run_eval(parser.parse_args())

if __name__ == "__main__":
    main()
