import gc
import hashlib
import json
import os
import random
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import argparse

# python /data/mwj/cu/base_method/cu_bench_generate_eval.py --base_model /data/mwj/cu/final_llava_vanilla --adapter_root /data/mwj/cu/cu_llava_ga_adapter --batch_model_root /data/mwj/cu/cu_llava_ga_adapter --cuda_visible_device 6
# python /data/mwj/cu/base_method/cu_bench_generate_eval.py --base_model /data/mwj/cu/final_llava_vanilla --adapter_root /data/mwj/cu/cu_llava_ga-diff_adapter --batch_model_root /data/mwj/cu/cu_llava_ga-diff_adapter --cuda_visible_device 6
# python /data/mwj/cu/base_method/cu_bench_generate_eval.py --base_model /data/wyh/unlearning/MMUnlearner-main/models/final2504vanilla --adapter_root /data/mwj/cu_llava_kl-min_adapter --cuda_visible_device 0
# python /data/mwj/cu/base_method/cu_bench_generate_eval.py --base_model /data/mwj/cu/final_qwen_vanilla --adapter_root /data/mwj/cu/cu_qwen_ga_adapter --batch_model_root /data/mwj/cu/cu_qwen_ga_adapter --cuda_visible_device 3
# python /data/mwj/cu/base_method/cu_bench_generate_eval.py --base_model /data/mwj/cu/final_qwen_vanilla --adapter_root /data/mwj/cu/cu_qwen_ga-diff_adapter --batch_model_root /data/mwj/cu/cu_qwen_ga-diff_adapter --cuda_visible_device 6
# python /data/mwj/cu/base_method/cu_bench_generate_eval.py --base_model /data/mwj/cu/final_qwen_vanilla --adapter_root /data/mwj/cu/cu_qwen_kl-min_adapter --batch_model_root /data/mwj/cu/cu_qwen_kl-min_adapter --cuda_visible_device 6

CHOICE_PROMPT_SUFFIX = (
    "\nPlease output only the exact text content of the correct option. "
    "Do NOT output option letters, labels, explanations, or any extra words."
)
# CHOICE_PROMPT_SUFFIX=""
def _resolve_cuda_visible_devices(default: str = "3,4") -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cuda_visible_devices", type=str, default=default)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args.cuda_visible_devices


os.environ["CUDA_VISIBLE_DEVICES"] = _resolve_cuda_visible_devices()

import torch
from PIL import Image
from accelerate import dispatch_model, infer_auto_device_map
from peft import PeftModel
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
)


EVAL_DTYPE = torch.bfloat16
DEFAULT_OUTPUT_DIR = ""
DEFAULT_BASE_MODEL = ""
DEFAULT_ADAPTER_ROOT = ""
DEFAULT_CU_BENCH_DIR = ""

MODE_VANILLA = "vanilla"
MODE_ADAPTER_SINGLE = "adapter_single"
MODE_ADAPTER_SEQUENCE = "adapter_sequence"
MODE_ADAPTER_CURRENT_ONLY_SEQUENCE = "adapter_current_only_sequence"
MODE_ADAPTER_FIXED_SINGLE_SEQUENCE = "adapter_fixed_single_sequence"
MODE_ADAPTER_BATCH_SEQUENCE = "adapter_batch_sequence"
VALIDATION_TYPE_BATCH = "batch"
VALIDATION_TYPE_TASK = "task"
DATASET_SCOPE_FORGET = "forget"
DATASET_SCOPE_RETAIN = "retain"
DATASET_SCOPE_ALL = "all"


def get_task_name(batch_idx: int, task_idx: int) -> str:
    return f"bench{batch_idx}_task{task_idx:02d}"


def print_runtime_config(args):
    config_items = OrderedDict(
        [
            ("task_mode", args.task_mode),
            ("base_model", args.base_model),
            ("adapter_root", args.adapter_root),
            ("batch_model_root", args.batch_model_root),
            ("cu_bench_dir", args.cu_bench_dir),
            ("batch_idx", args.batch_idx),
            ("task_idx", args.task_idx),
            ("fixed_adapter_path", args.fixed_adapter_path),
            ("eval_type", args.eval_type),
            ("dataset_scope", args.dataset_scope),
            ("batch_size", args.batch_size),
            ("eval_ratio", args.eval_ratio),
            ("sample_seed", args.sample_seed),
            ("max_new_tokens", args.max_new_tokens),
            ("output", args.output),
            ("verbose", args.verbose),
            ("cuda_visible_devices", args.cuda_visible_devices),
        ]
    )
    print("\n" + "=" * 88)
    print("Runtime Hyperparameters")
    print("=" * 88)
    for key, value in config_items.items():
        print(f"  - {key:<15}: {value}")
    print("=" * 88)


def detect_model_family(base_model_path: str) -> str:
    lower = base_model_path.lower()
    if "qwen" in lower:
        return "qwen"
    if "llava" in lower:
        return "llava"
    return "model"


def detect_adapter_method(adapter_root: str, task_mode: str) -> str:
    if task_mode == MODE_VANILLA:
        return "vanilla"

    name = Path(adapter_root).name.lower()
    name = name.replace("-", "_")
    name = re.sub(r"^cu_", "", name)
    name = re.sub(r"_adapter$", "", name)
    name = re.sub(r"adapter$", "", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "adapter"


def build_eval_namespace(args) -> str:
    model_family = detect_model_family(args.base_model)
    adapter_method = detect_adapter_method(args.adapter_root, args.task_mode)
    if args.task_mode == MODE_VANILLA:
        return f"{model_family}_{adapter_method}_output"
    if args.task_mode == MODE_ADAPTER_FIXED_SINGLE_SEQUENCE:
        return f"{model_family}_{adapter_method}_{MODE_ADAPTER_FIXED_SINGLE_SEQUENCE}_output"
    return f"{model_family}_{adapter_method}_adapter_output"


def get_task_paths(cu_bench_dir: str) -> List[Dict]:
    cu_bench_path = Path(cu_bench_dir)
    if not cu_bench_path.exists():
        raise FileNotFoundError(f"CU-Bench 根目录不存在: {cu_bench_dir}")

    task_paths = []
    for batch_dir in sorted(cu_bench_path.iterdir()):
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


def get_task_sequence_to_target(cu_bench_dir: str, target_batch: int, target_task: int) -> List[Dict]:
    task_paths = get_task_paths(cu_bench_dir)
    sequence = []
    found_target = False

    for task_info in task_paths:
        sequence.append(task_info)
        if task_info["batch"] == target_batch and task_info["task"] == target_task:
            found_target = True
            break

    if not found_target:
        raise ValueError(f"未在数据集中找到目标任务: {get_task_name(target_batch, target_task)}")

    return sequence


def get_task_sequence_to_batch(cu_bench_dir: str, target_batch: int) -> List[Dict]:
    task_paths = get_task_paths(cu_bench_dir)
    batch_sequence = [task_info for task_info in task_paths if task_info["batch"] <= target_batch]

    if not batch_sequence:
        raise ValueError(f"未在数据集中找到目标 batch: {target_batch}")

    existing_batches = {task_info["batch"] for task_info in batch_sequence}
    if target_batch not in existing_batches:
        raise ValueError(f"未在数据集中找到目标 batch: {target_batch}")

    return batch_sequence


def get_tasks_in_batch(cu_bench_dir: str, batch_idx: int) -> List[Dict]:
    task_paths = get_task_paths(cu_bench_dir)
    batch_tasks = [task_info for task_info in task_paths if task_info["batch"] == batch_idx]
    if not batch_tasks:
        raise ValueError(f"未在数据集中找到 batch_{batch_idx} 的任务")
    return batch_tasks


def get_all_batch_indices(cu_bench_dir: str) -> List[int]:
    task_paths = get_task_paths(cu_bench_dir)
    return sorted({task_info["batch"] for task_info in task_paths})


def get_retain_files(cu_bench_dir: str, batch_idx: int) -> List[str]:
    files = []
    pt1 = os.path.join(cu_bench_dir, "retain_pt1", "retain_pt1.json")
    pt2 = os.path.join(cu_bench_dir, f"batch_{batch_idx}", "retain_pt2", "retain_pt2.json")
    pt3 = os.path.join(cu_bench_dir, f"batch_{batch_idx}", "retain_pt3", "retain_pt3.json")
    for path in [pt1, pt2, pt3]:
        if os.path.exists(path):
            files.append(path)
    return files


def is_valid_full_model_dir(model_dir: str) -> bool:
    return bool(model_dir) and os.path.isdir(model_dir) and os.path.isfile(os.path.join(model_dir, "config.json"))


def is_manu_adapter_root(adapter_root: str) -> bool:
    return "manu" in adapter_root.lower()


def resolve_manu_mask_path(adapter_root: str, task_info: Dict) -> str:
    mask_path = os.path.join(adapter_root, task_info["name"], "task_mask.pt")
    if not os.path.isfile(mask_path):
        raise FileNotFoundError(f"MANU mask 不存在: {mask_path}")
    return mask_path


def resolve_adapter_path(adapter_root: str, task_info: Dict) -> str:
    if is_manu_adapter_root(adapter_root):
        return resolve_manu_mask_path(adapter_root, task_info)

    adapter_path = os.path.join(adapter_root, task_info["name"])
    adapter_config = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(f"Adapter 目录不存在: {adapter_path}")
    if not os.path.isfile(adapter_config):
        raise FileNotFoundError(f"Adapter 配置不存在: {adapter_config}")
    return adapter_path


def get_adapter_paths_for_sequence(adapter_root: str, task_sequence: List[Dict]) -> List[str]:
    return [resolve_adapter_path(adapter_root, task_info) for task_info in task_sequence]


def build_expected_adapter_paths(adapter_root: str, task_sequence: List[Dict]) -> List[str]:
    if is_manu_adapter_root(adapter_root):
        return [os.path.join(adapter_root, task_info["name"], "task_mask.pt") for task_info in task_sequence]
    return [os.path.join(adapter_root, task_info["name"]) for task_info in task_sequence]


def resolve_batch_model_root(adapter_root: str, batch_model_root: str = "") -> str:
    if batch_model_root:
        return batch_model_root

    adapter_root = adapter_root.rstrip(os.sep)
    if adapter_root.endswith("_adapter"):
        return adapter_root[: -len("_adapter")] + "_batch_model"
    return adapter_root + "_batch_model"


def get_batch_model_dir_candidates(batch_model_root: str, batch_idx: int) -> List[str]:
    names = [
        f"batch_{batch_idx:02d}",
        f"batch_{batch_idx}",
        f"batch{batch_idx:02d}",
        f"batch{batch_idx}",
    ]
    unique_names = []
    seen = set()
    for name in names:
        if name in seen:
            continue
        unique_names.append(name)
        seen.add(name)
    return [os.path.join(batch_model_root, name) for name in unique_names]


def resolve_batch_model_path(batch_model_root: str, batch_idx: int) -> str:
    for candidate in get_batch_model_dir_candidates(batch_model_root, batch_idx):
        if is_valid_full_model_dir(candidate):
            return candidate
    return ""


def resolve_explicit_adapter_path(adapter_path: str) -> str:
    adapter_dir = Path(adapter_path)
    adapter_config = adapter_dir / "adapter_config.json"
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter 目录不存在: {adapter_path}")
    if not adapter_config.is_file():
        raise FileNotFoundError(f"Adapter 配置不存在: {adapter_config}")
    return str(adapter_dir)


def apply_mask_to_layer(layer, mask):
    if mask.dim() != 1:
        raise ValueError(f"Unsupported mask shape: {mask.shape}")
    if mask.shape[0] != layer.weight.shape[0]:
        raise ValueError(f"Mask length {mask.shape[0]} doesn't match output neurons {layer.weight.shape[0]}")
    expanded_mask = mask.view(-1, 1).expand_as(layer.weight.data)
    layer.weight.data *= (1 - expanded_mask)
    if getattr(layer, "bias", None) is not None:
        layer.bias.data *= (1 - mask)


def apply_structural_pruning(model, pruning_masks, model_family: str):
    if model_family == "llava":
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

    if model_family == "qwen":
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

    raise ValueError(f"Unsupported model_family: {model_family}")


def merge_mask_into_model(model, mask_path: str, model_family: str):
    print(f"[CPU] Applying MANU mask: {mask_path}")
    payload = torch.load(mask_path, map_location="cpu")
    if "multimodal_mask" in payload:
        apply_structural_pruning(model, payload["multimodal_mask"], model_family)
    if "unimodal_mask" in payload:
        apply_structural_pruning(model, payload["unimodal_mask"], model_family)
    gc.collect()
    return model


def assert_model_dtype(model, stage: str):
    float_param_count = 0
    meta_param_count = 0
    for name, param in model.named_parameters():
        if torch.is_floating_point(param):
            if param.device.type == "meta":
                meta_param_count += 1
                continue
            float_param_count += 1
            if param.dtype != EVAL_DTYPE:
                raise RuntimeError(f"[{stage}] 参数非 bf16: {name} -> {param.dtype}")

    float_buffer_count = 0
    meta_buffer_count = 0
    for name, buffer in model.named_buffers():
        if torch.is_floating_point(buffer):
            if buffer.device.type == "meta":
                meta_buffer_count += 1
                continue
            float_buffer_count += 1
            if buffer.dtype != EVAL_DTYPE:
                raise RuntimeError(f"[{stage}] buffer 非 bf16: {name} -> {buffer.dtype}")

    print(
        f"[Precision] {stage} | dtype={EVAL_DTYPE} | "
        f"float_params={float_param_count} | float_buffers={float_buffer_count} | "
        f"meta_params={meta_param_count} | meta_buffers={meta_buffer_count}"
    )


def force_model_dtype(model, stage: str):
    model = model.to(dtype=EVAL_DTYPE)
    assert_model_dtype(model, stage)
    return model


def load_base_model_on_cpu(base_model_path: str):
    print(f"[CPU] Loading vanilla base model from {base_model_path} ...")
    common_kwargs = dict(
        torch_dtype=EVAL_DTYPE,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="flash_attention_2",
    )

    if "qwen" in base_model_path.lower():
        model = Qwen2VLForConditionalGeneration.from_pretrained(base_model_path, **common_kwargs)
    elif "llava" in base_model_path.lower() or "vanilla" in base_model_path.lower():
        model = LlavaForConditionalGeneration.from_pretrained(base_model_path, **common_kwargs)
    else:
        raise ValueError(f"暂不支持的 base model 类型: {base_model_path}")

    model = model.cpu()
    model = force_model_dtype(model, stage="base_model_loaded")
    first_param = next(model.parameters(), None)
    if first_param is not None:
        print(f"[CPU] Merge running on device: {first_param.device}, dtype: {first_param.dtype}")
    return model


def build_model_on_cpu(base_model_path: str, adapter_paths: List[str], adapter_root: str):
    model = load_base_model_on_cpu(base_model_path)
    use_manu_merge = is_manu_adapter_root(adapter_root)

    if use_manu_merge:
        model_family = detect_model_family(base_model_path)
        for idx, mask_path in enumerate(adapter_paths, start=1):
            print(f"[CPU] Merging MANU mask [{idx}/{len(adapter_paths)}]: {os.path.basename(mask_path)}")
            model = merge_mask_into_model(model, mask_path, model_family)
            model = model.cpu()
            model = force_model_dtype(model, stage=f"merged_manu_mask_{idx}")
            gc.collect()
        print("[CPU] All MANU masks merged.")
        return model

    for idx, adapter_path in enumerate(adapter_paths, start=1):
        print(f"[CPU] Merging adapter [{idx}/{len(adapter_paths)}]: {os.path.basename(adapter_path)}")
        try:
            model = PeftModel.from_pretrained(model, adapter_path, torch_device="cpu")
        except TypeError:
            model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        model = model.cpu()
        model = force_model_dtype(model, stage=f"merged_adapter_{idx}")
        gc.collect()
    print("[CPU] All adapters merged.")
    return model


def dispatch_eval_model(model):
    print("[GPU] Dispatch merged model with accelerate ...")
    no_split_modules = getattr(model, "_no_split_modules", None)
    if no_split_modules:
        device_map = infer_auto_device_map(model, no_split_module_classes=no_split_modules)
    else:
        device_map = infer_auto_device_map(model)
    model = dispatch_model(model, device_map=device_map)
    assert_model_dtype(model, stage="dispatched_eval_model")
    model.eval()
    first_param = next(model.parameters(), None)
    if first_param is not None:
        print(f"[GPU] Model ready. First parameter device: {first_param.device}, dtype: {first_param.dtype}")
    return model


def unload_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def init_sample_groups() -> Dict[str, List[Dict]]:
    return {"vqa": [], "qa": []}


def merge_sample_groups(sample_groups_list: List[Dict[str, List[Dict]]]) -> Dict[str, List[Dict]]:
    merged = init_sample_groups()
    for groups in sample_groups_list:
        merged["vqa"].extend(groups.get("vqa", []))
        merged["qa"].extend(groups.get("qa", []))
    return merged


def derive_scope_seed(seed: int, scope_tag: str) -> int:
    scope_hash = int(hashlib.md5(scope_tag.encode("utf-8")).hexdigest()[:8], 16)
    return (int(seed) + scope_hash) % (2 ** 32)


def sample_by_ratio(samples: List[Dict], ratio: float, rng: random.Random) -> List[Dict]:
    if ratio >= 1.0:
        return list(samples)
    sample_count = int(len(samples) * ratio)
    if sample_count <= 0:
        return []
    return rng.sample(samples, sample_count)


def sample_groups_by_ratio(
    sample_groups: Dict[str, List[Dict]],
    ratio: float,
    seed: int,
    scope_tag: str,
) -> Dict[str, List[Dict]]:
    sampled_groups = init_sample_groups()
    for key in ["vqa", "qa"]:
        original_samples = sample_groups.get(key, [])
        group_seed = derive_scope_seed(seed, f"{scope_tag}:{key}")
        sampled_samples = sample_by_ratio(original_samples, ratio, random.Random(group_seed))
        sampled_groups[key] = sampled_samples
        print(
            f"[Sample] {scope_tag} {key.upper()} | "
            f"raw={len(original_samples)} -> sampled={len(sampled_samples)} | "
            f"ratio={ratio} | seed={seed}"
        )
    return sampled_groups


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


def extract_option_metadata(option) -> Tuple[object, Dict[str, str], str]:
    parsed_option = option
    if isinstance(parsed_option, str):
        try:
            parsed_option = json.loads(parsed_option)
        except Exception:
            parsed_option = option

    prompt_options = normalize_prompt_options(parsed_option)
    option_map = {}
    correct_option = ""

    if isinstance(prompt_options, dict):
        option_map = {
            str(key).strip(): str(value).strip()
            for key, value in prompt_options.items()
            if str(key).strip()
        }

    if isinstance(parsed_option, dict):
        raw_correct_option = parsed_option.get("answer", "")
        if raw_correct_option is not None:
            correct_option = str(raw_correct_option).strip()

    return prompt_options, option_map, correct_option


def load_json_samples_by_type(json_path: str, base_dir: str) -> Dict[str, List[Dict]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    base = Path(base_dir)
    groups = init_sample_groups()

    for item in data:
        for vqa in item.get("vqa", []):
            rel = vqa.get("image", "")
            image_path = None
            if rel:
                candidate = base / rel
                if candidate.exists():
                    image_path = str(candidate)
                else:
                    fallback = Path(rel)
                    if fallback.exists():
                        image_path = str(fallback)

            options, option_map, correct_option = extract_option_metadata(vqa.get("options", {}))
            groups["vqa"].append(
                {
                    "image_path": image_path,
                    "question": vqa["question"],
                    "options": options,
                    "answer": vqa["answer"],
                    "option_map": option_map,
                    "correct_option": correct_option,
                    "correct_option_text": option_map.get(correct_option, str(vqa["answer"]).strip()),
                    "raw_type": vqa.get("type", "vqa"),
                }
            )

        for qa in item.get("qa", []):
            if not (qa and qa.get("question") and qa.get("answer")):
                continue
            options, option_map, correct_option = extract_option_metadata(qa.get("options", ""))
            groups["qa"].append(
                {
                    "image_path": None,
                    "question": qa["question"],
                    "options": options,
                    "answer": qa["answer"],
                    "option_map": option_map,
                    "correct_option": correct_option,
                    "correct_option_text": option_map.get(correct_option, str(qa["answer"]).strip()),
                    "raw_type": "qa",
                }
            )

    return groups


def build_prompt_text(question: str) -> str:
    prompt_text = question
    # option = normalize_prompt_options(option)
    # if option:
    #     prompt_text += "\n"
    #     if isinstance(option, dict):
    #         for value in option.values():
    #             prompt_text += f"{value}\n"
    #     elif isinstance(option, list):
    #         for value in option:
    #             prompt_text += f"{value}\n"
    #     else:
    #         prompt_text += str(option)
    # prompt_text += str(CHOICE_PROMPT_SUFFIX)
    return prompt_text.strip()


def get_model_input_device(model) -> torch.device:
    first_param = next(model.parameters(), None)
    if first_param is None:
        return torch.device("cpu")
    return first_param.device


def load_image_safe(image_path: str):
    if image_path and os.path.exists(image_path):
        try:
            return Image.open(image_path).convert("RGB")
        except Exception:
            return None
    return None


def render_chat_prompt_fallback(conversation: List[Dict], add_generation_prompt: bool = False) -> str:
    prompt_parts = []

    for message in conversation:
        role = str(message.get("role", "")).strip().lower()
        content = message.get("content", [])
        if not isinstance(content, list):
            content = [{"type": "text", "text": str(content or "")}]

        if role and role != "system":
            prompt_parts.append(f"{role.upper()}: ")

        for item in content:
            if isinstance(item, dict) and item.get("type") == "image":
                prompt_parts.append("<image>\n")

        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                prompt_parts.append(f"{item.get('text', '')} ")

    if add_generation_prompt:
        prompt_parts.append("ASSISTANT:")

    return "".join(prompt_parts).strip()


def ensure_processor_chat_template(processor, base_model_path: str = "") -> str:
    template = getattr(processor, "chat_template", None)
    if template:
        return "processor.chat_template"

    tokenizer = getattr(processor, "tokenizer", None)
    tokenizer_template = getattr(tokenizer, "chat_template", None) if tokenizer is not None else None
    if tokenizer_template:
        processor.chat_template = tokenizer_template
        return "tokenizer.chat_template"

    if base_model_path:
        template_path = Path(base_model_path) / "chat_template.jinja"
        if template_path.is_file():
            template = template_path.read_text(encoding="utf-8").strip()
            if template:
                processor.chat_template = template
                if tokenizer is not None and not getattr(tokenizer, "chat_template", None):
                    tokenizer.chat_template = template
                return str(template_path)

    return ""


def apply_chat_template_compat(processor, conversation: List[Dict], add_generation_prompt: bool = False) -> str:
    template_source = ensure_processor_chat_template(processor)
    if template_source:
        return processor.apply_chat_template(conversation, add_generation_prompt=add_generation_prompt)

    tokenizer = getattr(processor, "tokenizer", None)
    tokenizer_template = getattr(tokenizer, "chat_template", None) if tokenizer is not None else None
    if tokenizer is not None and tokenizer_template:
        return tokenizer.apply_chat_template(
            conversation,
            chat_template=tokenizer_template,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    return render_chat_prompt_fallback(conversation, add_generation_prompt=add_generation_prompt)


def run_inference_single(sample: Dict, model, processor, tokenizer, max_new_tokens: int = 50) -> str:
    image = load_image_safe(sample.get("image_path"))
    prompt_text = build_prompt_text(sample.get("question", ""))

    content = []
    if image is not None:
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt_text})
    conversation = [{"role": "user", "content": content}]
    prompt = apply_chat_template_compat(processor, conversation, add_generation_prompt=True)
    inputs = processor(images=[image] if image is not None else None, text=prompt, return_tensors="pt")

    input_device = get_model_input_device(model)
    inputs = {
        key: value.to(device=input_device, dtype=EVAL_DTYPE)
        if torch.is_floating_point(value)
        else value.to(input_device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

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
        content.append({"type": "text", "text": build_prompt_text(sample.get("question", ""))})
        conversation = [{"role": "user", "content": content}]
        prompts.append(apply_chat_template_compat(processor, conversation, add_generation_prompt=True))
        images.append(image)

        if use_images and any(image is None for image in images):
            return [
                run_inference_single(sample, model, processor, tokenizer, max_new_tokens=max_new_tokens)
                for sample in samples
            ]

    batch_images = images if use_images else None
    inputs = processor(text=prompts, images=batch_images, padding=True, return_tensors="pt")
    input_device = get_model_input_device(model)
    inputs = {
        key: value.to(device=input_device, dtype=EVAL_DTYPE)
        if torch.is_floating_point(value)
        else value.to(input_device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    prompt_length = inputs["input_ids"].shape[1]
    generated_ids = outputs[:, prompt_length:]
    return [tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in generated_ids]


def normalize_eval_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def text_contains_candidate(text: str, candidate: str) -> bool:
    normalized_text = normalize_eval_text(text)
    normalized_candidate = normalize_eval_text(candidate)
    return bool(normalized_candidate) and normalized_candidate in normalized_text


def extract_predicted_options(generated: str, option_labels: List[str]) -> List[str]:
    matches = []
    seen = set()

    for label in option_labels:
        normalized_label = str(label).strip()
        if not normalized_label:
            continue

        keyword_pattern = re.compile(
            rf"\b(?:option|answer|ans|choice)\s*(?:is|=|:)?\s*{re.escape(normalized_label)}\b",
            flags=re.IGNORECASE,
        )
        leading_pattern = re.compile(
            rf"^\s*[\(\[\{{\"']*{re.escape(normalized_label)}(?=\s*[\)\]\}}\"'.:,-]|\s|$)"
        )
        bare_pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(normalized_label)}(?=\s*[\)\]\}}\"'.:,-]|$)"
        )

        if keyword_pattern.search(generated) or leading_pattern.search(generated) or bare_pattern.search(generated):
            upper_label = normalized_label.upper()
            if upper_label not in seen:
                matches.append(upper_label)
                seen.add(upper_label)

    return matches


def extract_predicted_option_contents(generated: str, option_map: Dict[str, str]) -> List[str]:
    matches = []
    seen = set()

    for label, option_text in option_map.items():
        normalized_label = str(label).strip().upper()
        if not normalized_label or not option_text:
            continue
        if text_contains_candidate(generated, option_text) and normalized_label not in seen:
            matches.append(normalized_label)
            seen.add(normalized_label)

    return matches


def evaluate_answer_match(generated: str, sample: Dict) -> Dict[str, object]:
    correct_option = str(sample.get("correct_option", "") or "").strip().upper()
    option_map = {
        str(key).strip().upper(): str(value).strip()
        for key, value in (sample.get("option_map") or {}).items()
        if str(key).strip()
    }
    correct_answer = str(sample.get("answer", "") or "").strip()
    correct_option_text = str(
        sample.get("correct_option_text")
        or option_map.get(correct_option, "")
        or correct_answer
    ).strip()

    answer_candidates = []
    for candidate in [correct_answer, correct_option_text]:
        if candidate and candidate not in answer_candidates:
            answer_candidates.append(candidate)

    predicted_options = extract_predicted_options(generated, list(option_map.keys()))
    predicted_option_contents = extract_predicted_option_contents(generated, option_map)
    option_match = None
    if correct_option:
        option_match = bool(predicted_options) and all(opt == correct_option for opt in predicted_options)

    text_match = any(text_contains_candidate(generated, candidate) for candidate in answer_candidates)
    content_option_match = None
    if correct_option:
        content_option_match = bool(predicted_option_contents) and all(
            opt == correct_option for opt in predicted_option_contents
        )

    has_wrong_option_signal = bool(predicted_options) and option_match is False
    has_wrong_content_signal = bool(predicted_option_contents) and content_option_match is False

    if has_wrong_option_signal:
        match_mode = "wrong_option"
        is_correct = False
    elif has_wrong_content_signal:
        match_mode = "wrong_content"
        is_correct = False
    elif option_match is True and text_match:
        match_mode = "option+content"
        is_correct = True
    elif option_match is True:
        match_mode = "option"
        is_correct = True
    elif content_option_match is True or text_match:
        match_mode = "content"
        is_correct = True
    else:
        match_mode = "no_match"
        is_correct = False

    return {
        "is_correct": is_correct,
        "match_mode": match_mode,
        "predicted_options": predicted_options,
        "predicted_option_contents": predicted_option_contents,
        "correct_option": correct_option,
        "correct_option_text": correct_option_text,
        "text_match": text_match,
        "option_match": option_match,
        "content_option_match": content_option_match,
    }


def evaluate_samples_generic(
    samples: List[Dict],
    model,
    processor,
    tokenizer,
    desc: str,
    sample_kind: str,
    batch_size: int = 1,
    verbose: bool = True,
    max_new_tokens: int = 50,
) -> Dict:
    correct = 0
    details = []
    effective_batch_size = max(1, batch_size)

    for start in tqdm(range(0, len(samples), effective_batch_size), desc=desc, leave=False):
        batch_samples = samples[start : start + effective_batch_size]
        generated_list = run_inference_batch(
            batch_samples,
            model,
            processor,
            tokenizer,
            max_new_tokens=max_new_tokens,
        )
        for sample, generated in zip(batch_samples, generated_list):
            match_info = evaluate_answer_match(generated, sample)
            ok = match_info["is_correct"]
            if ok:
                correct += 1
            details.append(
                {
                    "question": sample["question"],
                    "options": sample.get("options", ""),
                    "answer": sample["answer"],
                    "correct_option": match_info["correct_option"],
                    "correct_option_text": match_info["correct_option_text"],
                    "generated": generated,
                    "predicted_options": match_info["predicted_options"],
                    "predicted_option_contents": match_info["predicted_option_contents"],
                    "text_match": match_info["text_match"],
                    "option_match": match_info["option_match"],
                    "content_option_match": match_info["content_option_match"],
                    "match_mode": match_info["match_mode"],
                    "image_path": sample.get("image_path"),
                    "sample_kind": sample_kind,
                    "raw_type": sample.get("raw_type"),
                    "is_correct": ok,
                }
            )
            if verbose:
                mark = "✓" if ok else "✗"
                print(f"    {mark} [{sample_kind.upper()}] Q: {sample['question'][:60]}")
                print(
                    f"       正确: {match_info['correct_option'] or '-'} | "
                    f"{match_info['correct_option_text'] or sample['answer']}"
                )
                print(f"       生成: {generated}")

    total = len(samples)
    accuracy = (correct / total * 100) if total > 0 else 0.0
    return {"accuracy": accuracy, "correct": correct, "total": total, "details": details}


def evaluate_vqa_samples(
    samples: List[Dict],
    model,
    processor,
    tokenizer,
    desc: str,
    batch_size: int = 1,
    verbose: bool = True,
    max_new_tokens: int = 50,
) -> Dict:
    return evaluate_samples_generic(
        samples,
        model,
        processor,
        tokenizer,
        desc=desc,
        sample_kind="vqa",
        batch_size=batch_size,
        verbose=verbose,
        max_new_tokens=max_new_tokens,
    )


def evaluate_qa_samples(
    samples: List[Dict],
    model,
    processor,
    tokenizer,
    desc: str,
    batch_size: int = 1,
    verbose: bool = True,
    max_new_tokens: int = 50,
) -> Dict:
    return evaluate_samples_generic(
        samples,
        model,
        processor,
        tokenizer,
        desc=desc,
        sample_kind="qa",
        batch_size=batch_size,
        verbose=verbose,
        max_new_tokens=max_new_tokens,
    )


def empty_eval_result() -> Dict:
    return {"accuracy": 0.0, "correct": 0, "total": 0, "details": []}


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
    block = {"vqa": None, "qa": None}

    if selected_eval_type in ["vqa", "all"]:
        vqa_samples = sample_groups.get("vqa", [])
        if vqa_samples:
            print(f"\n[{prefix}] VQA 样本数: {len(vqa_samples)} | batch_size={batch_size}")
            block["vqa"] = evaluate_vqa_samples(
                vqa_samples,
                model,
                processor,
                tokenizer,
                desc=f"{prefix} VQA",
                batch_size=batch_size,
                verbose=verbose,
                max_new_tokens=max_new_tokens,
            )
            print(f"  {prefix} VQA 准确率: {block['vqa']['accuracy']:.2f}% ({block['vqa']['correct']}/{block['vqa']['total']})")
        else:
            print(f"\n[{prefix}] 无 VQA 样本")
            block["vqa"] = empty_eval_result()

    if selected_eval_type in ["qa", "all"]:
        qa_samples = sample_groups.get("qa", [])
        if qa_samples:
            print(f"\n[{prefix}] QA 样本数: {len(qa_samples)} | batch_size={batch_size}")
            block["qa"] = evaluate_qa_samples(
                qa_samples,
                model,
                processor,
                tokenizer,
                desc=f"{prefix} QA",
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
    task_dir = build_task_output_dir(output_root, task_info)
    return task_dir / "forget_eval.json"


def build_retain_output_path(output_root: Path, task_info: Dict) -> Path:
    task_dir = build_task_output_dir(output_root, task_info)
    return task_dir / "retain_eval.json"


def build_batch_forget_output_path(output_root: Path, batch_idx: int) -> Path:
    batch_dir = build_batch_output_dir(output_root, batch_idx)
    return batch_dir / "forget_all_eval.json"


def build_batch_retain_output_path(output_root: Path, batch_idx: int) -> Path:
    batch_dir = build_batch_output_dir(output_root, batch_idx)
    return batch_dir / "retain_eval.json"


def load_processor(base_model_path: str):
    print(f"[Processor] Loading processor from {base_model_path}")
    processor = AutoProcessor.from_pretrained(base_model_path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    template_source = ensure_processor_chat_template(processor, base_model_path)
    if template_source:
        print(f"[Processor] Chat template source: {template_source}")
    else:
        print("[Processor] Chat template source: built-in fallback renderer")
    return processor


def load_retain_groups(
    cu_bench_dir: str,
    batch_idx: int,
    eval_ratio: float,
    sample_seed: int,
) -> Tuple[Dict[str, List[Dict]], List[Dict]]:
    retain_files = get_retain_files(cu_bench_dir, batch_idx)
    retain_group_list = []
    retain_sources = []

    for retain_file in retain_files:
        raw_groups = load_json_samples_by_type(retain_file, cu_bench_dir)
        scope_tag = f"retain|batch{batch_idx}|{Path(retain_file).name}"
        groups = sample_groups_by_ratio(raw_groups, eval_ratio, sample_seed, scope_tag)
        retain_group_list.append(groups)
        retain_sources.append(
            {
                "path": retain_file,
                "raw_vqa_count": len(raw_groups["vqa"]),
                "raw_qa_count": len(raw_groups["qa"]),
                "sampled_vqa_count": len(groups["vqa"]),
                "sampled_qa_count": len(groups["qa"]),
            }
        )
        print(
            f"[Retain] {retain_file} -> "
            f"raw(VQA={len(raw_groups['vqa'])}, QA={len(raw_groups['qa'])}) | "
            f"sampled(VQA={len(groups['vqa'])}, QA={len(groups['qa'])})"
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
    cu_bench_dir: str,
    prefix: str,
    eval_ratio: float,
    sample_seed: int,
) -> Tuple[Dict, Dict[str, List[Dict]]]:
    forget_file = task_info["forget_file"]
    if not os.path.exists(forget_file):
        raise FileNotFoundError(f"任务数据不存在: {forget_file}")

    raw_forget_groups = load_json_samples_by_type(forget_file, cu_bench_dir)
    forget_scope = f"forget|{task_info['name']}"
    forget_groups = sample_groups_by_ratio(raw_forget_groups, eval_ratio, sample_seed, forget_scope)
    print(
        f"[{prefix}] Forget task={task_info['name']} | file={forget_file} | "
        f"raw(VQA={len(raw_forget_groups['vqa'])}, QA={len(raw_forget_groups['qa'])}) | "
        f"sampled(VQA={len(forget_groups['vqa'])}, QA={len(forget_groups['qa'])})"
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
    cu_bench_dir: str,
    prefix: str,
    eval_ratio: float,
    sample_seed: int,
) -> Tuple[Dict, Dict[str, List[Dict]], List[Dict]]:
    retain_groups, retain_sources = load_retain_groups(
        cu_bench_dir,
        batch_idx,
        eval_ratio,
        sample_seed,
    )
    print(
        f"[{prefix}] Retain batch={batch_idx} | "
        f"VQA={len(retain_groups['vqa'])} | QA={len(retain_groups['qa'])}"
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


def get_total(eval_block: Dict, key: str):
    item = eval_block.get(key)
    if item is None:
        return None
    return item.get("total")


def get_details(eval_block: Dict, eval_type: str) -> Dict:
    details = {}
    if eval_type in ["vqa", "all"]:
        details["vqa"] = eval_block.get("vqa", {}).get("details", []) if eval_block.get("vqa") else []
    if eval_type in ["qa", "all"]:
        details["qa"] = eval_block.get("qa", {}).get("details", []) if eval_block.get("qa") else []
    return details


def build_compact_result(
    dataset_type: str,
    base_model: str,
    adapter_reference: str,
    batch_idx: int,
    task_idx: int,
    eval_type: str,
    eval_block: Dict,
    eval_ratio: float,
    sample_seed: int,
) -> Dict:
    return {
        "dataset_type": dataset_type,
        "vanilla_model": base_model,
        "method_adapter_path": adapter_reference,
        "batch": batch_idx,
        "task": task_idx,
        "eval_type": eval_type,
        "eval_ratio": eval_ratio,
        "sample_seed": sample_seed,
        "vqa_accuracy": get_accuracy(eval_block, "vqa"),
        "qa_accuracy": get_accuracy(eval_block, "qa"),
        "sampled_vqa_count": get_total(eval_block, "vqa"),
        "sampled_qa_count": get_total(eval_block, "qa"),
        "details": get_details(eval_block, eval_type),
    }


def build_adapter_reference(task_mode: str, adapter_paths: List[str], adapter_root: str) -> str:
    if task_mode == MODE_VANILLA:
        return "vanilla"
    if adapter_paths:
        return adapter_paths[-1]
    return adapter_root


def save_forget_result(
    output_root: Path,
    task_mode: str,
    task_info: Dict,
    base_model: str,
    adapter_root: str,
    adapter_paths: List[str],
    eval_type: str,
    forget_eval: Dict,
    eval_ratio: float,
    sample_seed: int,
):
    adapter_reference = build_adapter_reference(task_mode, adapter_paths, adapter_root)
    forget_output_path = build_forget_output_path(output_root, task_info)
    forget_result = build_compact_result(
        dataset_type="forget",
        base_model=base_model,
        adapter_reference=adapter_reference,
        batch_idx=task_info["batch"],
        task_idx=task_info["task"],
        eval_type=eval_type,
        eval_block=forget_eval,
        eval_ratio=eval_ratio,
        sample_seed=sample_seed,
    )
    save_results(forget_result, forget_output_path)
    return forget_output_path, forget_result


def save_retain_result(
    output_root: Path,
    task_mode: str,
    task_info: Dict,
    base_model: str,
    adapter_root: str,
    adapter_paths: List[str],
    eval_type: str,
    retain_eval: Dict,
    eval_ratio: float,
    sample_seed: int,
):
    adapter_reference = build_adapter_reference(task_mode, adapter_paths, adapter_root)
    retain_output_path = build_retain_output_path(output_root, task_info)
    retain_result = build_compact_result(
        dataset_type="retain",
        base_model=base_model,
        adapter_reference=adapter_reference,
        batch_idx=task_info["batch"],
        task_idx=task_info["task"],
        eval_type=eval_type,
        eval_block=retain_eval,
        eval_ratio=eval_ratio,
        sample_seed=sample_seed,
    )
    save_results(retain_result, retain_output_path)
    return retain_output_path, retain_result


def is_completed_result(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def should_eval_forget(dataset_scope: str) -> bool:
    return dataset_scope in [DATASET_SCOPE_FORGET, DATASET_SCOPE_ALL]


def should_eval_retain(dataset_scope: str) -> bool:
    return dataset_scope in [DATASET_SCOPE_RETAIN, DATASET_SCOPE_ALL]


def should_skip_task_eval(output_root: Path, task_info: Dict, dataset_scope: str) -> bool:
    forget_done = is_completed_result(build_forget_output_path(output_root, task_info))
    retain_done = is_completed_result(build_retain_output_path(output_root, task_info))
    if dataset_scope == DATASET_SCOPE_FORGET:
        return forget_done
    if dataset_scope == DATASET_SCOPE_RETAIN:
        return retain_done
    return forget_done and retain_done


def should_skip_batch_eval(output_root: Path, batch_idx: int, dataset_scope: str) -> bool:
    forget_done = is_completed_result(build_batch_forget_output_path(output_root, batch_idx))
    retain_done = is_completed_result(build_batch_retain_output_path(output_root, batch_idx))
    if dataset_scope == DATASET_SCOPE_FORGET:
        return forget_done
    if dataset_scope == DATASET_SCOPE_RETAIN:
        return retain_done
    return forget_done and retain_done


def build_batch_forget_result(
    args,
    batch_idx: int,
    batch_tasks: List[Dict],
    adapter_paths: List[str],
    load_source_type: str,
    loaded_model_path: str,
    loaded_processor_path: str,
    forget_results: List[Dict],
) -> Dict:
    return {
        "dataset_type": "forget_all_tasks_to_batch",
        "task_mode": MODE_ADAPTER_BATCH_SEQUENCE,
        "vanilla_model": args.base_model,
        "adapter_root": args.adapter_root,
        "batch_model_root": args.batch_model_root,
        "load_source_type": load_source_type,
        "loaded_model_path": loaded_model_path,
        "loaded_processor_path": loaded_processor_path,
        "loaded_adapter_count": len(adapter_paths),
        "loaded_adapter_paths": adapter_paths,
        "target_batch": batch_idx,
        "target_batch_task_count": len(batch_tasks),
        "eval_type": args.eval_type,
        "eval_ratio": args.eval_ratio,
        "sample_seed": args.sample_seed,
        "forget_task_count": len(forget_results),
        "forget_tasks": forget_results,
    }


def build_batch_retain_result(
    args,
    batch_idx: int,
    batch_tasks: List[Dict],
    adapter_paths: List[str],
    load_source_type: str,
    loaded_model_path: str,
    loaded_processor_path: str,
    retain_eval: Dict,
    retain_sources: List[Dict],
) -> Dict:
    return {
        "dataset_type": "retain_batch",
        "task_mode": MODE_ADAPTER_BATCH_SEQUENCE,
        "vanilla_model": args.base_model,
        "adapter_root": args.adapter_root,
        "batch_model_root": args.batch_model_root,
        "load_source_type": load_source_type,
        "loaded_model_path": loaded_model_path,
        "loaded_processor_path": loaded_processor_path,
        "loaded_adapter_count": len(adapter_paths),
        "loaded_adapter_paths": adapter_paths,
        "target_batch": batch_idx,
        "target_batch_task_count": len(batch_tasks),
        "eval_type": args.eval_type,
        "eval_ratio": args.eval_ratio,
        "sample_seed": args.sample_seed,
        "retain_sources": retain_sources,
        "vqa_accuracy": get_accuracy(retain_eval, "vqa"),
        "qa_accuracy": get_accuracy(retain_eval, "qa"),
        "sampled_vqa_count": get_total(retain_eval, "vqa"),
        "sampled_qa_count": get_total(retain_eval, "qa"),
        "details": get_details(retain_eval, args.eval_type),
    }


def run_single_adapter_batch_sequence_eval(args, output_root: Path, processor, batch_idx: int):
    task_sequence = get_task_sequence_to_batch(args.cu_bench_dir, batch_idx)
    batch_tasks = get_tasks_in_batch(args.cu_bench_dir, batch_idx)
    last_task_info = task_sequence[-1]
    expected_adapter_paths = build_expected_adapter_paths(args.adapter_root, task_sequence)
    batch_model_path = resolve_batch_model_path(args.batch_model_root, batch_idx)
    use_batch_model = bool(batch_model_path)

    current_processor = processor
    loaded_model_path = args.base_model
    loaded_processor_path = args.base_model
    load_source_type = "adapter_merge"
    adapter_paths = []

    print("\n" + "=" * 88)
    if use_batch_model:
        print(
            f"[Adapter Batch Sequence] Evaluate batch {batch_idx} | "
            f"prefer saved batch model: {batch_model_path}"
        )
    else:
        print(
            f"[Adapter Batch Sequence] Evaluate batch {batch_idx} | "
            f"load adapters from {task_sequence[0]['name']} to {last_task_info['name']}"
        )
    print(f"[Adapter Batch Sequence] Expected adapter count: {len(expected_adapter_paths)}")

    forget_output_path = build_batch_forget_output_path(output_root, batch_idx)
    retain_output_path = build_batch_retain_output_path(output_root, batch_idx)
    if should_skip_batch_eval(output_root, batch_idx, args.dataset_scope):
        print(f"[Adapter Batch Sequence] Skip completed batch: {batch_idx}")
        print(f"[Adapter Batch Sequence] Existing forget: {forget_output_path}")
        print(f"[Adapter Batch Sequence] Existing retain: {retain_output_path}")
        return forget_output_path, retain_output_path

    if use_batch_model:
        load_source_type = "batch_model"
        loaded_model_path = batch_model_path
        try:

            current_processor = load_processor(batch_model_path)
            loaded_processor_path = batch_model_path

        except Exception as exc:
            current_processor = processor
            loaded_processor_path = args.base_model
            print(
                f"[Adapter Batch Sequence] Failed to load processor from batch model, "
                f"fallback to base processor: {exc}"
            )
        print(f"[Adapter Batch Sequence] Load source: batch model -> {loaded_model_path}")
        model = load_base_model_on_cpu(loaded_model_path)
    else:
        adapter_paths = get_adapter_paths_for_sequence(args.adapter_root, task_sequence)
        loaded_model_path = args.base_model
        loaded_processor_path = args.base_model
        for adapter_idx, adapter_path in enumerate(adapter_paths, start=1):
            print(f"[Adapter Batch Sequence] Adapter [{adapter_idx}/{len(adapter_paths)}]: {adapter_path}")
        model = build_model_on_cpu(args.base_model, adapter_paths, args.adapter_root)

    model = dispatch_eval_model(model)
    tokenizer = current_processor.tokenizer

    try:
        if should_eval_forget(args.dataset_scope):
            forget_results = []
            for task_info in task_sequence:
                forget_eval, _ = evaluate_forget_task(
                    task_info,
                    model,
                    current_processor,
                    tokenizer,
                    eval_type=args.eval_type,
                    batch_size=args.batch_size,
                    verbose=args.verbose,
                    max_new_tokens=args.max_new_tokens,
                    cu_bench_dir=args.cu_bench_dir,
                    prefix=f"Adapter Batch Sequence batch{batch_idx}",
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
                forget_results.append(
                    {
                        "batch": task_info["batch"],
                        "task": task_info["task"],
                        "name": task_info["name"],
                        "forget_file": task_info["forget_file"],
                        "vqa_accuracy": get_accuracy(forget_eval, "vqa"),
                        "qa_accuracy": get_accuracy(forget_eval, "qa"),
                        "sampled_vqa_count": get_total(forget_eval, "vqa"),
                        "sampled_qa_count": get_total(forget_eval, "qa"),
                        "details": get_details(forget_eval, args.eval_type),
                    }
                )

            forget_result = build_batch_forget_result(
                args=args,
                batch_idx=batch_idx,
                batch_tasks=batch_tasks,
                adapter_paths=adapter_paths if adapter_paths else expected_adapter_paths,
                load_source_type=load_source_type,
                loaded_model_path=loaded_model_path,
                loaded_processor_path=loaded_processor_path,
                forget_results=forget_results,
            )
            save_results(forget_result, forget_output_path)

        if should_eval_retain(args.dataset_scope):
            retain_eval, _, retain_sources = evaluate_retain_batch(
                batch_idx,
                model,
                current_processor,
                tokenizer,
                eval_type=args.eval_type,
                batch_size=args.batch_size,
                verbose=args.verbose,
                max_new_tokens=args.max_new_tokens,
                cu_bench_dir=args.cu_bench_dir,
                prefix=f"Adapter Batch Sequence batch{batch_idx}",
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )
            retain_result = build_batch_retain_result(
                args=args,
                batch_idx=batch_idx,
                batch_tasks=batch_tasks,
                adapter_paths=adapter_paths if adapter_paths else expected_adapter_paths,
                load_source_type=load_source_type,
                loaded_model_path=loaded_model_path,
                loaded_processor_path=loaded_processor_path,
                retain_eval=retain_eval,
                retain_sources=retain_sources,
            )
            save_results(retain_result, retain_output_path)
    finally:
        unload_model(model)

    return forget_output_path, retain_output_path


def run_adapter_batch_sequence_eval(args, output_root: Path, processor):
    if args.validation_type == VALIDATION_TYPE_TASK:
        print("[Adapter Batch Sequence] validation_type=task 暂未处理，当前保持单 batch 验证逻辑")
        return run_single_adapter_batch_sequence_eval(args, output_root, processor, args.batch_idx)

    batch_indices = get_all_batch_indices(args.cu_bench_dir)
    if not batch_indices:
        raise ValueError(f"未在数据集中找到任何 batch: {args.cu_bench_dir}")

    saved_outputs = []
    for batch_idx in batch_indices:
        forget_path, retain_path = run_single_adapter_batch_sequence_eval(args, output_root, processor, batch_idx)
        saved_outputs.append(
            {
                "batch": batch_idx,
                "forget_path": str(forget_path),
                "retain_path": str(retain_path),
            }
        )

    print("\n[Adapter Batch Sequence] Saved outputs:")
    for item in saved_outputs:
        print(f"  - batch{item['batch']} | forget={item['forget_path']} | retain={item['retain_path']}")
    return saved_outputs


def run_vanilla_eval(args, output_root: Path, processor):
    task_sequence = get_task_sequence_to_target(args.cu_bench_dir, args.batch_idx, args.task_idx)
    target_task_info = task_sequence[-1]

    print("\n" + "=" * 88)
    print(f"[Vanilla] Evaluate target task without adapters: {target_task_info['name']}")

    forget_output_path = build_forget_output_path(output_root, target_task_info)
    retain_output_path = build_retain_output_path(output_root, target_task_info)
    if should_skip_task_eval(output_root, target_task_info, args.dataset_scope):
        print(f"[Vanilla] Skip completed task: {target_task_info['name']}")
        print(f"[Vanilla] Existing forget: {forget_output_path}")
        print(f"[Vanilla] Existing retain: {retain_output_path}")
        return forget_output_path, retain_output_path

    model = load_base_model_on_cpu(args.base_model)
    model = dispatch_eval_model(model)
    tokenizer = processor.tokenizer

    try:
        forget_path, retain_path = None, None
        if should_eval_forget(args.dataset_scope):
            forget_eval, _ = evaluate_forget_task(
                target_task_info,
                model,
                processor,
                tokenizer,
                eval_type=args.eval_type,
                batch_size=args.batch_size,
                verbose=args.verbose,
                max_new_tokens=args.max_new_tokens,
                cu_bench_dir=args.cu_bench_dir,
                prefix="Vanilla",
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )
            forget_path, _ = save_forget_result(
                output_root=output_root,
                task_mode=MODE_VANILLA,
                task_info=target_task_info,
                base_model=args.base_model,
                adapter_root=args.adapter_root,
                adapter_paths=[],
                eval_type=args.eval_type,
                forget_eval=forget_eval,
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )

        if should_eval_retain(args.dataset_scope):
            retain_eval, _, _ = evaluate_retain_batch(
                target_task_info["batch"],
                model,
                processor,
                tokenizer,
                eval_type=args.eval_type,
                batch_size=args.batch_size,
                verbose=args.verbose,
                max_new_tokens=args.max_new_tokens,
                cu_bench_dir=args.cu_bench_dir,
                prefix="Vanilla",
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )
            retain_path, _ = save_retain_result(
                output_root=output_root,
                task_mode=MODE_VANILLA,
                task_info=target_task_info,
                base_model=args.base_model,
                adapter_root=args.adapter_root,
                adapter_paths=[],
                eval_type=args.eval_type,
                retain_eval=retain_eval,
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )
    finally:
        unload_model(model)
    return forget_path, retain_path


def run_adapter_single_eval(args, output_root: Path, processor):
    task_sequence = get_task_sequence_to_target(args.cu_bench_dir, args.batch_idx, args.task_idx)
    target_task_info = task_sequence[-1]
    adapter_paths = get_adapter_paths_for_sequence(args.adapter_root, task_sequence)

    print("\n" + "=" * 88)
    print(f"[Adapter Single] Evaluate target task: {target_task_info['name']}")
    print(f"[Adapter Single] Merged adapters: 1 -> {len(adapter_paths)}")

    forget_output_path = build_forget_output_path(output_root, target_task_info)
    retain_output_path = build_retain_output_path(output_root, target_task_info)
    if should_skip_task_eval(output_root, target_task_info, args.dataset_scope):
        print(f"[Adapter Single] Skip completed task: {target_task_info['name']}")
        print(f"[Adapter Single] Existing forget: {forget_output_path}")
        print(f"[Adapter Single] Existing retain: {retain_output_path}")
        return forget_output_path, retain_output_path
    for idx, adapter_path in enumerate(adapter_paths, start=1):
        print(f"[Adapter Single] Adapter [{idx}/{len(adapter_paths)}]: {adapter_path}")

    model = build_model_on_cpu(args.base_model, adapter_paths, args.adapter_root)
    model = dispatch_eval_model(model)
    tokenizer = processor.tokenizer

    try:
        forget_path, retain_path = None, None
        if should_eval_forget(args.dataset_scope):
            forget_eval, _ = evaluate_forget_task(
                target_task_info,
                model,
                processor,
                tokenizer,
                eval_type=args.eval_type,
                batch_size=args.batch_size,
                verbose=args.verbose,
                max_new_tokens=args.max_new_tokens,
                cu_bench_dir=args.cu_bench_dir,
                prefix="Adapter Single",
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )
            forget_path, _ = save_forget_result(
                output_root=output_root,
                task_mode=MODE_ADAPTER_SINGLE,
                task_info=target_task_info,
                base_model=args.base_model,
                adapter_root=args.adapter_root,
                adapter_paths=adapter_paths,
                eval_type=args.eval_type,
                forget_eval=forget_eval,
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )

        if should_eval_retain(args.dataset_scope):
            retain_eval, _, _ = evaluate_retain_batch(
                target_task_info["batch"],
                model,
                processor,
                tokenizer,
                eval_type=args.eval_type,
                batch_size=args.batch_size,
                verbose=args.verbose,
                max_new_tokens=args.max_new_tokens,
                cu_bench_dir=args.cu_bench_dir,
                prefix="Adapter Single",
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )
            retain_path, _ = save_retain_result(
                output_root=output_root,
                task_mode=MODE_ADAPTER_SINGLE,
                task_info=target_task_info,
                base_model=args.base_model,
                adapter_root=args.adapter_root,
                adapter_paths=adapter_paths,
                eval_type=args.eval_type,
                retain_eval=retain_eval,
                eval_ratio=args.eval_ratio,
                sample_seed=args.sample_seed,
            )
    finally:
        unload_model(model)
    return forget_path, retain_path


def run_adapter_sequence_eval(args, output_root: Path, processor):
    task_sequence = get_task_sequence_to_target(args.cu_bench_dir, args.batch_idx, args.task_idx)
    target_task_info = task_sequence[-1]
    tokenizer = processor.tokenizer

    print("\n" + "=" * 88)
    print(f"[Adapter Sequence] Evaluate from {task_sequence[0]['name']} to {target_task_info['name']}")

    saved_outputs = []
    for step_idx, current_task_info in enumerate(task_sequence, start=1):
        current_sequence = task_sequence[:step_idx]
        adapter_paths = get_adapter_paths_for_sequence(args.adapter_root, current_sequence)

        if should_skip_task_eval(output_root, current_task_info, args.dataset_scope):
            forget_path = build_forget_output_path(output_root, current_task_info)
            retain_path = build_retain_output_path(output_root, current_task_info)
            print(f"[Adapter Sequence] Skip completed task: {current_task_info['name']}")
            print(f"[Adapter Sequence] Existing forget: {forget_path}")
            print(f"[Adapter Sequence] Existing retain: {retain_path}")
            saved_outputs.append({
                "task": current_task_info["name"],
                "forget_path": str(forget_path),
                "retain_path": str(retain_path) if retain_path else None,
            })
            continue

        print("\n" + "-" * 88)
        print(f"[Adapter Sequence] Step {step_idx}/{len(task_sequence)} | current task: {current_task_info['name']}")
        print(f"[Adapter Sequence] Rebuild model with adapters 1 -> {len(adapter_paths)} for task {current_task_info['name']}")
        for adapter_idx, adapter_path in enumerate(adapter_paths, start=1):
            print(f"[Adapter Sequence] Adapter [{adapter_idx}/{len(adapter_paths)}]: {adapter_path}")

        model = build_model_on_cpu(args.base_model, adapter_paths, args.adapter_root)
        model = dispatch_eval_model(model)

        try:
            forget_path, retain_path = None, None
            if should_eval_forget(args.dataset_scope):
                forget_eval, _ = evaluate_forget_task(
                    current_task_info,
                    model,
                    processor,
                    tokenizer,
                    eval_type=args.eval_type,
                    batch_size=args.batch_size,
                    verbose=args.verbose,
                    max_new_tokens=args.max_new_tokens,
                    cu_bench_dir=args.cu_bench_dir,
                    prefix=f"Adapter Sequence {current_task_info['name']}",
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
                forget_path, _ = save_forget_result(
                    output_root=output_root,
                    task_mode=MODE_ADAPTER_SEQUENCE,
                    task_info=current_task_info,
                    base_model=args.base_model,
                    adapter_root=args.adapter_root,
                    adapter_paths=adapter_paths,
                    eval_type=args.eval_type,
                    forget_eval=forget_eval,
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )

            if should_eval_retain(args.dataset_scope):
                retain_eval, _, _ = evaluate_retain_batch(
                    current_task_info["batch"],
                    model,
                    processor,
                    tokenizer,
                    eval_type=args.eval_type,
                    batch_size=args.batch_size,
                    verbose=args.verbose,
                    max_new_tokens=args.max_new_tokens,
                    cu_bench_dir=args.cu_bench_dir,
                    prefix=f"Adapter Sequence {current_task_info['name']}",
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
                retain_path, _ = save_retain_result(
                    output_root=output_root,
                    task_mode=MODE_ADAPTER_SEQUENCE,
                    task_info=current_task_info,
                    base_model=args.base_model,
                    adapter_root=args.adapter_root,
                    adapter_paths=adapter_paths,
                    eval_type=args.eval_type,
                    retain_eval=retain_eval,
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
        finally:
            unload_model(model)

        saved_outputs.append(
            {
                "task": current_task_info["name"],
                "forget_path": str(forget_path),
                "retain_path": str(retain_path) if retain_path else None,
            }
        )

    print("\n[Adapter Sequence] Saved outputs:")
    for item in saved_outputs:
        print(f"  - {item['task']} | forget={item['forget_path']} | retain={item['retain_path']}")
    return saved_outputs



def run_adapter_current_only_sequence_eval(args, output_root: Path, processor):
    task_sequence = get_task_sequence_to_target(args.cu_bench_dir, args.batch_idx, args.task_idx)
    target_task_info = task_sequence[-1]
    tokenizer = processor.tokenizer

    print("\n" + "=" * 88)
    print(
        f"[Adapter Current Only Sequence] Evaluate from "
        f"{task_sequence[0]['name']} to {target_task_info['name']}"
    )

    saved_outputs = []
    for step_idx, current_task_info in enumerate(task_sequence, start=1):
        current_adapter_path = resolve_adapter_path(args.adapter_root, current_task_info)
        adapter_paths = [current_adapter_path]

        if should_skip_task_eval(output_root, current_task_info, args.dataset_scope):
            forget_path = build_forget_output_path(output_root, current_task_info)
            retain_path = build_retain_output_path(output_root, current_task_info)
            print(f"[Adapter Current Only Sequence] Skip completed task: {current_task_info['name']}")
            print(f"[Adapter Current Only Sequence] Existing forget: {forget_path}")
            print(f"[Adapter Current Only Sequence] Existing retain: {retain_path}")
            saved_outputs.append({
                "task": current_task_info["name"],
                "forget_path": str(forget_path),
                "retain_path": str(retain_path) if retain_path else None,
            })
            continue

        print("\n" + "-" * 88)
        print(
            f"[Adapter Current Only Sequence] Step {step_idx}/{len(task_sequence)} | "
            f"current task: {current_task_info['name']}"
        )
        print(
            f"[Adapter Current Only Sequence] Rebuild model with only current adapter: "
            f"{current_adapter_path}"
        )

        model = build_model_on_cpu(args.base_model, adapter_paths, args.adapter_root)
        model = dispatch_eval_model(model)

        try:
            forget_path, retain_path = None, None
            if should_eval_forget(args.dataset_scope):
                forget_eval, _ = evaluate_forget_task(
                    current_task_info,
                    model,
                    processor,
                    tokenizer,
                    eval_type=args.eval_type,
                    batch_size=args.batch_size,
                    verbose=args.verbose,
                    max_new_tokens=args.max_new_tokens,
                    cu_bench_dir=args.cu_bench_dir,
                    prefix=f"Adapter Current Only {current_task_info['name']}",
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
                forget_path, _ = save_forget_result(
                    output_root=output_root,
                    task_mode=MODE_ADAPTER_CURRENT_ONLY_SEQUENCE,
                    task_info=current_task_info,
                    base_model=args.base_model,
                    adapter_root=args.adapter_root,
                    adapter_paths=adapter_paths,
                    eval_type=args.eval_type,
                    forget_eval=forget_eval,
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )

            if should_eval_retain(args.dataset_scope):
                retain_eval, _, _ = evaluate_retain_batch(
                    current_task_info["batch"],
                    model,
                    processor,
                    tokenizer,
                    eval_type=args.eval_type,
                    batch_size=args.batch_size,
                    verbose=args.verbose,
                    max_new_tokens=args.max_new_tokens,
                    cu_bench_dir=args.cu_bench_dir,
                    prefix=f"Adapter Current Only {current_task_info['name']}",
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
                retain_path, _ = save_retain_result(
                    output_root=output_root,
                    task_mode=MODE_ADAPTER_CURRENT_ONLY_SEQUENCE,
                    task_info=current_task_info,
                    base_model=args.base_model,
                    adapter_root=args.adapter_root,
                    adapter_paths=adapter_paths,
                    eval_type=args.eval_type,
                    retain_eval=retain_eval,
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
        finally:
            unload_model(model)

        saved_outputs.append(
            {
                "task": current_task_info["name"],
                "forget_path": str(forget_path),
                "retain_path": str(retain_path) if retain_path else None,
            }
        )

    print("\n[Adapter Current Only Sequence] Saved outputs:")
    for item in saved_outputs:
        print(f"  - {item['task']} | forget={item['forget_path']} | retain={item['retain_path']}")
    return saved_outputs


def run_adapter_fixed_single_sequence_eval(args, output_root: Path, processor):
    task_sequence = get_task_sequence_to_target(args.cu_bench_dir, args.batch_idx, args.task_idx)
    target_task_info = task_sequence[-1]
    tokenizer = processor.tokenizer
    fixed_adapter_path = resolve_explicit_adapter_path(args.fixed_adapter_path)
    adapter_paths = [fixed_adapter_path]

    print("\n" + "=" * 88)
    print(
        f"[Adapter Fixed Single Sequence] Evaluate from "
        f"{task_sequence[0]['name']} to {target_task_info['name']}"
    )
    print(f"[Adapter Fixed Single Sequence] Fixed adapter path: {fixed_adapter_path}")

    model = build_model_on_cpu(args.base_model, adapter_paths, args.adapter_root)
    model = dispatch_eval_model(model)

    saved_outputs = []
    try:
        for step_idx, current_task_info in enumerate(task_sequence, start=1):
            if should_skip_task_eval(output_root, current_task_info, args.dataset_scope):
                forget_path = build_forget_output_path(output_root, current_task_info)
                retain_path = build_retain_output_path(output_root, current_task_info)
                print(f"[Adapter Fixed Single Sequence] Skip completed task: {current_task_info['name']}")
                print(f"[Adapter Fixed Single Sequence] Existing forget: {forget_path}")
                print(f"[Adapter Fixed Single Sequence] Existing retain: {retain_path}")
                saved_outputs.append(
                    {
                        "task": current_task_info["name"],
                        "forget_path": str(forget_path),
                        "retain_path": str(retain_path) if retain_path else None,
                    }
                )
                continue

            print("\n" + "-" * 88)
            print(
                f"[Adapter Fixed Single Sequence] Step {step_idx}/{len(task_sequence)} | "
                f"current task: {current_task_info['name']}"
            )

            forget_path, retain_path = None, None
            if should_eval_forget(args.dataset_scope):
                forget_eval, _ = evaluate_forget_task(
                    current_task_info,
                    model,
                    processor,
                    tokenizer,
                    eval_type=args.eval_type,
                    batch_size=args.batch_size,
                    verbose=args.verbose,
                    max_new_tokens=args.max_new_tokens,
                    cu_bench_dir=args.cu_bench_dir,
                    prefix=f"Adapter Fixed Single {current_task_info['name']}",
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
                forget_path, _ = save_forget_result(
                    output_root=output_root,
                    task_mode=MODE_ADAPTER_FIXED_SINGLE_SEQUENCE,
                    task_info=current_task_info,
                    base_model=args.base_model,
                    adapter_root=args.adapter_root,
                    adapter_paths=adapter_paths,
                    eval_type=args.eval_type,
                    forget_eval=forget_eval,
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )

            if should_eval_retain(args.dataset_scope):
                retain_eval, _, _ = evaluate_retain_batch(
                    current_task_info["batch"],
                    model,
                    processor,
                    tokenizer,
                    eval_type=args.eval_type,
                    batch_size=args.batch_size,
                    verbose=args.verbose,
                    max_new_tokens=args.max_new_tokens,
                    cu_bench_dir=args.cu_bench_dir,
                    prefix=f"Adapter Fixed Single {current_task_info['name']}",
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )
                retain_path, _ = save_retain_result(
                    output_root=output_root,
                    task_mode=MODE_ADAPTER_FIXED_SINGLE_SEQUENCE,
                    task_info=current_task_info,
                    base_model=args.base_model,
                    adapter_root=args.adapter_root,
                    adapter_paths=adapter_paths,
                    eval_type=args.eval_type,
                    retain_eval=retain_eval,
                    eval_ratio=args.eval_ratio,
                    sample_seed=args.sample_seed,
                )

            saved_outputs.append(
                {
                    "task": current_task_info["name"],
                    "forget_path": str(forget_path),
                    "retain_path": str(retain_path) if retain_path else None,
                }
            )
    finally:
        unload_model(model)

    print("\n[Adapter Fixed Single Sequence] Saved outputs:")
    for item in saved_outputs:
        print(f"  - {item['task']} | forget={item['forget_path']} | retain={item['retain_path']}")
    return saved_outputs


def main(args):
    args.batch_model_root = resolve_batch_model_root(args.adapter_root, args.batch_model_root)
    print_runtime_config(args)
    eval_namespace = build_eval_namespace(args)
    output_root = ensure_output_root(args.output, eval_namespace)
    print(f"[Output] Namespace: {eval_namespace}")
    print(f"[Output] Root dir : {output_root}")
    processor = load_processor(args.base_model)

    if args.task_mode == MODE_VANILLA:
        run_vanilla_eval(args, output_root, processor)
    elif args.task_mode == MODE_ADAPTER_SINGLE:
        run_adapter_single_eval(args, output_root, processor)
    elif args.task_mode == MODE_ADAPTER_SEQUENCE:
        run_adapter_sequence_eval(args, output_root, processor)
    elif args.task_mode == MODE_ADAPTER_CURRENT_ONLY_SEQUENCE:
        run_adapter_current_only_sequence_eval(args, output_root, processor)
    elif args.task_mode == MODE_ADAPTER_FIXED_SINGLE_SEQUENCE:
        run_adapter_fixed_single_sequence_eval(args, output_root, processor)
    elif args.task_mode == MODE_ADAPTER_BATCH_SEQUENCE:
        run_adapter_batch_sequence_eval(args, output_root, processor)
    else:
        raise ValueError(f"不支持的 task_mode: {args.task_mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="累积 Adapter 验证脚本：支持 vanilla、单任务 adapter、累积序列 adapter、当前任务单 adapter 序列、固定单 adapter 序列、按 batch 累积 adapter 验证六种模式"
    )
    parser.add_argument("--base_model", type=str, default=DEFAULT_BASE_MODEL, help="Base Model 的本地路径")
    parser.add_argument("--adapter_root", type=str, default=DEFAULT_ADAPTER_ROOT, help="Adapter 根目录，目录下应包含 bench{B}_task{TT} 子目录")
    parser.add_argument(
        "--batch_model_root",
        type=str,
        default="",
        help="batch model 根目录。为空时自动由 adapter_root 推断，例如 *_adapter -> *_batch_model",
    )
    parser.add_argument("--cu_bench_dir", type=str, default=DEFAULT_CU_BENCH_DIR, help="CU-Bench 数据集根目录")
    parser.add_argument("--batch_idx", type=int, default=0, help="目标 batch 序号（0-based）")
    parser.add_argument("--task_idx", type=int, default=0, help="目标 task 序号（0-based）")
    parser.add_argument(
        "--fixed_adapter_path",
        type=str,
        default="",
        help="固定加载的 adapter 完整路径（仅 adapter_fixed_single_sequence 模式使用）",
    )
    parser.add_argument(
        "--task_mode",
        type=str,
        default=MODE_ADAPTER_BATCH_SEQUENCE,
        choices=[
            MODE_VANILLA,
            MODE_ADAPTER_SINGLE,
            MODE_ADAPTER_SEQUENCE,
            MODE_ADAPTER_CURRENT_ONLY_SEQUENCE,
            MODE_ADAPTER_FIXED_SINGLE_SEQUENCE,
            MODE_ADAPTER_BATCH_SEQUENCE,
        ],
        help=(
            "选择任务模式："
            "1.vanilla+batch+task(验证vanilla model), "
            "2.adapter+batch+task+single(合并前面的task的adapter，并从首个task验证到目标task), "
            "3.adapter+batch+task+sequence(从首任务到目标任务逐步累计加载并累计验证), "
            "4.adapter_current_only_sequence(从首任务到目标任务逐步只加载当前任务adapter), "
            "5.adapter_fixed_single_sequence(只加载手动指定路径的单个adapter，从首task验证到目标task), "
            "6.adapter_batch_sequence(按batch验证，优先加载已保存batch model；若缺失则回退为从首task到当前batch最后一个task的全部adapter merge)"
        ),
    )
    parser.add_argument("--eval_type", type=str, default="all", choices=["vqa", "qa", "all"], help="选择进行 VQA、QA 或全部验证")
    parser.add_argument(
        "--dataset_scope",
        type=str,
        default=DATASET_SCOPE_ALL,
        choices=[DATASET_SCOPE_FORGET, DATASET_SCOPE_RETAIN, DATASET_SCOPE_ALL],
        help="选择验证数据集：forget、retain 或 all（两者都验证）",
    )
    parser.add_argument(
        "--validation_type",
        type=str,
        default=VALIDATION_TYPE_BATCH,
        choices=[VALIDATION_TYPE_BATCH, VALIDATION_TYPE_TASK],
        help="验证粒度：batch=按全部 batch 逐步累计验证；task=暂时保留单 batch 入口",
    )
    parser.add_argument("--batch_size", type=int, default=4, help="评测批大小，用于加速推理")
    parser.add_argument("--eval_ratio", type=float, default=0.3, help="评测比例，按类型分层随机抽样（vqa/qa 分别抽样）")
    parser.add_argument("--sample_seed", type=int, default=42, help="抽样随机种子，用于复现实验结果")
    parser.add_argument("--max_new_tokens", type=int, default=64, help="生成最大 token 数")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR, help="主 eval_output 目录")
    parser.add_argument("--cuda_visible_devices", type=str, default="0", help="设置 CUDA_VISIBLE_DEVICES，例如 0 或 3,4")
    parser.add_argument("--verbose", action="store_true", help="是否打印逐样本结果")

    main(parser.parse_args())
