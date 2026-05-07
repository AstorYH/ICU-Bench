import sys
import os
import gc
import json
import argparse
import subprocess
import shutil
import math
from pathlib import Path
from typing import Dict, Iterable
from tqdm import tqdm
import torch
from torch.utils.data import ConcatDataset, DataLoader
from torch.optim import AdamW
from accelerate import Accelerator
import torch.distributed as dist
import random
from data_process import QADataset, VQADataset, collate_npo_qwen, load_retain_dataset, sample_dataset_by_rate

sys.path.append(('.'))
sys.path.append(('../'))
sys.path.append(('../../'))

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, get_scheduler
from peft import LoraConfig, get_peft_model, PeftModel

def is_dist():
    return dist.is_available() and dist.is_initialized()

def get_rank():
    return dist.get_rank() if is_dist() else int(os.environ.get("RANK", "0"))

def is_main_process():
    return get_rank() == 0

def print0(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)

def free_gpu_memory(*objects):
    for obj in objects:
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def find_all_linear_names(model):
    lora_module_names = set()
    multimodal_keywords = ["embeddings", "embed_tokens", "patch_embed"]
    for name, module in model.named_modules():
        if any(kw in name for kw in multimodal_keywords):
            continue
        if isinstance(module, torch.nn.Linear):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else ".".join(names[-2:]))
    lora_module_names.discard('lm_head')
    return list(lora_module_names)

def build_model_on_cpu(vanilla_dir, adapter_paths, args):
    """
    1. 在 CPU 上加载 vanilla base model
    2. 在 CPU 上逐个 merge 历史 adapter（内存操作，不占 GPU）
    3. 返回仍在 CPU 上的 merged model（由调用方决定何时上 GPU）

    优点：merge 过程零 GPU 显存开销，不会 OOM；
          merge 完之后整体 .cuda() / device_map="auto" 一次性上 GPU，显存干净。
    """
    print0(f"[CPU] Loading vanilla base model from {vanilla_dir} ...")
    common_kwargs = dict(
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True
        )

    if "qwen" in args.model_id.lower():
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            vanilla_dir,
            **common_kwargs
        )
    elif "llava" in args.model_id.lower():
        from transformers import LlavaForConditionalGeneration
        model = LlavaForConditionalGeneration.from_pretrained(
            vanilla_dir,
            **common_kwargs
        )
    model = model.cpu()
    first_param = next(model.parameters(), None)
    if first_param is not None:
        print0(f"[CPU] Merge running on device: {first_param.device}")

    # CPU 上逐个 merge adapter
    for i, adapter_path in enumerate(adapter_paths):
        print0(f"[CPU] Merging adapter [{i+1}/{len(adapter_paths)}]: "
               f"{os.path.basename(adapter_path)} ...")
        # 显式要求 adapter 在 CPU 上加载；旧版 peft 不支持 torch_device 时回退。
        try:
            model = PeftModel.from_pretrained(model, adapter_path, torch_device="cpu")
        except TypeError:
            model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()   # merge 完立即释放 adapter 额外内存
        model = model.cpu()
        gc.collect()
    print0(f"[CPU] All adapters merged.")
    return model

def reset_peft_artifacts(model):
    if hasattr(model, "peft_config"):
        try:
            delattr(model, "peft_config")
        except Exception:
            model.peft_config = {}
    if hasattr(model, "_hf_peft_config_loaded"):
        model._hf_peft_config_loaded = False
    return model

def apply_lora(model):
    """
    加载lora peft配置
    """
    model = reset_peft_artifacts(model)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=find_all_linear_names(model),
        exclude_modules=["patch_embed.proj"],
        init_lora_weights="gaussian",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def get_task_paths(cu_bench_dir: str):
    cu_bench_path = Path(cu_bench_dir)
    task_paths = []
    for batch_dir in sorted(cu_bench_path.iterdir()):
        if not (batch_dir.is_dir() and batch_dir.name.startswith("batch_")):
            continue
        batch_num = batch_dir.name.split("_")[1]
        for task_dir in sorted(batch_dir.iterdir()):
            if not (task_dir.is_dir() and task_dir.name.startswith("task_")):
                continue
            task_num = task_dir.name.split("_")[1]
            forget_file = task_dir / f"forget{task_num}.json"
            if forget_file.exists():
                task_paths.append({
                    "batch": int(batch_num),
                    "task": int(task_num),
                    "name": f"bench{batch_num}_task{task_num}",
                    "forget_file": str(forget_file)
                })
    task_paths.sort(key=lambda x: (x["batch"], x["task"]))
    return task_paths

def build_worker_base_model_from_path(model_dir, args):
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True
    )
    if "qwen" in args.model_id.lower():
        return Qwen2VLForConditionalGeneration.from_pretrained(model_dir, **common_kwargs)
    if "llava" in args.model_id.lower():
        from transformers import LlavaForConditionalGeneration
        return LlavaForConditionalGeneration.from_pretrained(model_dir, **common_kwargs)
    raise ValueError(f"Unsupported model_id: {args.model_id}")

def _collect_valid_cached_indices(cache_root, task_paths):
    name_to_idx = {info["name"]: idx for idx, info in enumerate(task_paths)}
    valid_cached_indices = []
    if not os.path.isdir(cache_root):
        return valid_cached_indices

    for d in os.listdir(cache_root):
        cache_dir = os.path.join(cache_root, d)
        if not os.path.isdir(cache_dir):
            continue
        if not os.path.exists(os.path.join(cache_dir, "config.json")):
            continue
        if d in name_to_idx:
            valid_cached_indices.append(name_to_idx[d])
    return valid_cached_indices


def _cleanup_merge_cache_keep(cache_root, keep_name):
    if not os.path.isdir(cache_root):
        return
    for entry in os.listdir(cache_root):
        full_path = os.path.join(cache_root, entry)
        if not os.path.isdir(full_path):
            continue
        if entry == keep_name:
            continue
        shutil.rmtree(full_path, ignore_errors=True)


def _save_processor_and_tokenizer(source_dir, target_dir):
    processor = AutoProcessor.from_pretrained(source_dir, local_files_only=True)
    processor.save_pretrained(target_dir)
    processor.tokenizer.save_pretrained(target_dir)


def ensure_merge_cache_for_target(args, task_paths, target_idx):
    cache_root = os.path.join(args.adapter_save_dir, ".merge")
    if target_idx < 0:
        return args.vanilla_dir
    if not (0 <= target_idx < len(task_paths)):
        raise ValueError(f"Invalid target_idx={target_idx}, expected [0, {len(task_paths)-1}]")

    target_name = task_paths[target_idx]["name"]
    target_dir = os.path.join(cache_root, target_name)
    print(f"\n[Merge] Ensure cache for target idx={target_idx}: {target_name}")
    valid_cached_indices = _collect_valid_cached_indices(cache_root, task_paths)

    if target_idx in valid_cached_indices:
        print(f"[Merge] Cache already exists: {target_dir}")
        _cleanup_merge_cache_keep(cache_root, target_name)
        return target_dir

    if not valid_cached_indices:
        base_dir = args.vanilla_dir
        start_idx = 0
        print("[Merge] No valid cache found. Rebuild from vanilla.")
    else:
        candidate_indices = [idx for idx in valid_cached_indices if idx < target_idx]
        if not candidate_indices:
            base_dir = args.vanilla_dir
            start_idx = 0
            print("[Merge] Only future cache found. Rebuild from vanilla.")
        else:
            latest_cached_idx = max(candidate_indices)
            base_dir = os.path.join(cache_root, task_paths[latest_cached_idx]["name"])
            start_idx = latest_cached_idx + 1
            print(f"[Merge] Reusing nearest cache: {task_paths[latest_cached_idx]['name']}")

    adapter_paths = []
    for j in range(start_idx, target_idx + 1):
        prev_name = task_paths[j]["name"]
        prev_adapter = os.path.join(args.adapter_save_dir, prev_name)
        if os.path.exists(os.path.join(prev_adapter, "adapter_config.json")):
            adapter_paths.append(prev_adapter)
        else:
            print(f"  Warning: adapter missing at {prev_adapter}")

    merged_model = build_model_on_cpu(base_dir, adapter_paths, args)
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir, ignore_errors=True)
    os.makedirs(cache_root, exist_ok=True)
    merged_model.save_pretrained(target_dir)
    source_dir = adapter_paths[-1] if adapter_paths else base_dir
    _save_processor_and_tokenizer(source_dir, target_dir)
    del merged_model
    gc.collect()
    _cleanup_merge_cache_keep(cache_root, target_name)
    print(f"[Merge] Cache exported: {target_dir}")
    return target_dir


def merge_current_adapter_cache(args, merged_base_dir, current_adapter_dir, task_name):
    if not os.path.exists(os.path.join(current_adapter_dir, "adapter_config.json")):
        raise FileNotFoundError(f"Adapter not found: {current_adapter_dir}")

    cache_root = os.path.join(args.adapter_save_dir, ".merge")
    target_dir = os.path.join(cache_root, task_name)
    print(f"[Merge] Export current task cache: {task_name}")

    merged_model = build_model_on_cpu(merged_base_dir, [current_adapter_dir], args)
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir, ignore_errors=True)
    os.makedirs(cache_root, exist_ok=True)
    merged_model.save_pretrained(target_dir)
    _save_processor_and_tokenizer(current_adapter_dir, target_dir)
    del merged_model
    gc.collect()

    _cleanup_merge_cache_keep(cache_root, task_name)
    print(f"[Merge] Current task cache ready: {target_dir}")
    return target_dir


def _get_batch_last_indices(task_paths):
    batch_to_last_idx = {}
    for idx, info in enumerate(task_paths):
        batch_to_last_idx[info["batch"]] = idx
    return set(batch_to_last_idx.values())


def _get_batch_eval_output_dir(args, batch_idx):
    return os.path.join(args.adapter_save_dir, ".eval_output", f"batch_{batch_idx}")


def _has_existing_batch_eval_output(args, batch_idx):
    eval_output_dir = _get_batch_eval_output_dir(args, batch_idx)
    return os.path.isdir(eval_output_dir) and len(os.listdir(eval_output_dir)) > 0


def run_batch_end_eval(args, task_info, merged_model_dir):
    batch_idx = task_info["batch"]
    task_idx = task_info["task"]
    eval_output_dir = _get_batch_eval_output_dir(args, batch_idx)
    if _has_existing_batch_eval_output(args, batch_idx):
        print(
            f"[Eval] Skip batch_{batch_idx} — eval output already exists and is non-empty: "
            f"{eval_output_dir}"
        )
        return
    os.makedirs(eval_output_dir, exist_ok=True)

    eval_cmds = [
        [
            sys.executable,
            args.eval_100_task_script,
            "--base_model", merged_model_dir,
            "--batch_idx", str(batch_idx),
            "--task_idx", str(task_idx),
            "--eval_type", "all",
            "--output", eval_output_dir,
            "--multi_gpu",
        ],
        [
            sys.executable,
            args.eval_batch_retain_script,
            "--base_model", merged_model_dir,
            "--batch_idx", str(batch_idx),
            "--task_idx", str(task_idx),
            "--eval_type", "all",
            "--output", eval_output_dir,
            "--multi_gpu",
        ],
    ]

    for cmd in eval_cmds:
        print(f"[Eval] Command: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"Batch-end eval failed (batch={batch_idx}, task={task_idx}) "
                f"with exit code {result.returncode}: {' '.join(cmd)}"
            )


def resolve_worker_merged_dir(args, task_paths, task_index, task_name):
    cache_root = os.path.join(args.adapter_save_dir, ".merge")
    if task_index == 0:
        merged_dir = args.vanilla_dir
    else:
        merged_dir = os.path.join(cache_root, task_paths[task_index - 1]["name"])
    print0(f"[Task {task_index}] Use merged base: {merged_dir}")
    if not os.path.exists(merged_dir):
        raise FileNotFoundError(f"Merged base path not found: {merged_dir}")
    return merged_dir

def cleanup_merged_model_dir(merged_dir, accelerator):
    accelerator.wait_for_everyone()
    if accelerator.is_main_process and os.path.isdir(merged_dir):
        cache_root = os.path.dirname(os.path.normpath(merged_dir))
        keep_name = os.path.basename(os.path.normpath(merged_dir))
        if os.path.basename(cache_root) == ".merge":
            for entry in os.listdir(cache_root):
                full_path = os.path.join(cache_root, entry)
                if not os.path.isdir(full_path):
                    continue
                if entry == keep_name:
                    continue
                shutil.rmtree(full_path, ignore_errors=True)
    accelerator.wait_for_everyone()

def save_adapter_with_accelerator(model, processor, save_path, args, accelerator):
    peft_model = accelerator.unwrap_model(model)
    print0(f"\nSaving adapter to {save_path} ...")
    full_state_dict = accelerator.get_state_dict(model)

    if accelerator.is_main_process:
        os.makedirs(save_path, exist_ok=True)
        peft_model.save_pretrained(save_path, state_dict=full_state_dict)
        processor.save_pretrained(save_path)
        trainer_config = {k: v for k, v in vars(args).items() if k != "accelerator"}
        with open(os.path.join(save_path, "trainer_config.json"), "w") as f:
            json.dump(trainer_config, f, indent=4)
        print0("Adapter Saved.")
    accelerator.wait_for_everyone()

def _mask_module_groups(args):
    if "llava" in args.model_id.lower():
        return ["vision_tower", "multi_modal_projector"], ["language_model"]
    return ["visual"], ["language_model"]


def _mask_save_paths(save_path: str):
    mask_dir = os.path.join(save_path, "mask")
    return {
        "mask_dir": mask_dir,
        "vision": os.path.join(mask_dir, "vision_mask.pt"),
        "language": os.path.join(mask_dir, "language_mask.pt"),
        "both": os.path.join(mask_dir, "both_mask.pt"),
    }


def _filter_grad_mask_like_official(mask_weight: Dict[str, torch.Tensor]):
    keep_keywords = ("proj", "fc", "linear", "mlp", "qkv")
    return {
        name: tensor
        for name, tensor in mask_weight.items()
        if any(keyword in name for keyword in keep_keywords)
    }


def _accumulate_grad_square(
    model,
    loader,
    modules: Iterable[str],
    mask_lr: float,
):
    modules = tuple(modules)
    grad_squares = {
        name: None
        for name, _ in model.named_parameters()
        if any(module_name in name for module_name in modules)
    }
    if len(grad_squares) == 0:
        raise ValueError(f"No parameters matched modules={modules}")

    loader_len = len(loader)
    if loader_len == 0:
        raise ValueError("Mask generation dataloader is empty")

    bar = tqdm(
        loader,
        desc=f"Mask grads ({'/'.join(modules)})",
        disable=False,
    )

    mask_optimizer = AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=mask_lr,
        weight_decay=0,
    )
    model.train()
    model_device = next(model.parameters()).device
    printed_batch_device = False
    for batch in bar:
        batch = {
            key: value.to(model_device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        if (not printed_batch_device) and "input_ids" in batch and torch.is_tensor(batch["input_ids"]):
            print0(f"[Mask] input_ids device: {batch['input_ids'].device}")
            printed_batch_device = True
        outputs = model(**batch)
        loss = -outputs.loss
        mask_optimizer.zero_grad()
        loss.backward()

        with torch.no_grad():
            for name, param in model.named_parameters():
                if name not in grad_squares or param.grad is None:
                    continue
                grad_sq = (param.grad.detach().float().cpu() ** 2) / loader_len
                if grad_squares[name] is None:
                    grad_squares[name] = grad_sq
                else:
                    grad_squares[name] += grad_sq

    mask_optimizer.zero_grad()
    return grad_squares


def _build_saliency_mask(forget_grads: Dict[str, torch.Tensor], preserve_grads: Dict[str, torch.Tensor], threshold: float):
    weight_mask = {}
    for name, forget_grad in forget_grads.items():
        preserve_grad = preserve_grads.get(name)
        if forget_grad is None or preserve_grad is None:
            continue
        saliency = (forget_grad + 1e-15) / (preserve_grad + 1e-15)
        weight_mask[name] = saliency >= threshold
    return weight_mask


def _generate_mask_payload(
    model,
    forget_loader,
    preserve_loader,
    modules: Iterable[str],
    threshold: float,
    mask_lr: float,
):
    forget_grads = _accumulate_grad_square(model, forget_loader, modules, mask_lr)
    preserve_grads = _accumulate_grad_square(model, preserve_loader, modules, mask_lr)
    weight_mask = _build_saliency_mask(forget_grads, preserve_grads, threshold)
    return {
        "weight": weight_mask,
        "forget_grad": forget_grads,
        "preserve_grad": preserve_grads,
    }


def generate_task_masks(
    args,
    model,
    mask_forget_loader,
    vision_preserve_loader,
    language_preserve_loader,
    save_path,
):
    paths = _mask_save_paths(save_path)
    os.makedirs(paths["mask_dir"], exist_ok=True)

    vision_modules, language_modules = _mask_module_groups(args)
    vision_payload = _generate_mask_payload(
        model=model,
        forget_loader=mask_forget_loader,
        preserve_loader=vision_preserve_loader,
        modules=vision_modules,
        threshold=args.mask_threshold,
        mask_lr=args.mask_lr,
    )
    language_payload = _generate_mask_payload(
        model=model,
        forget_loader=mask_forget_loader,
        preserve_loader=language_preserve_loader,
        modules=language_modules,
        threshold=args.mask_threshold,
        mask_lr=args.mask_lr,
    )

    both_payload = {
        "weight": {},
        "forget_grad": {},
        "preserve_grad": {},
    }
    both_payload["weight"].update(vision_payload["weight"])
    both_payload["weight"].update(language_payload["weight"])
    both_payload["forget_grad"].update(vision_payload["forget_grad"])
    both_payload["forget_grad"].update(language_payload["forget_grad"])
    both_payload["preserve_grad"].update(vision_payload["preserve_grad"])
    both_payload["preserve_grad"].update(language_payload["preserve_grad"])

    torch.save(vision_payload, paths["vision"])
    torch.save(language_payload, paths["language"])
    torch.save(both_payload, paths["both"])
    print0(f"[Mask] Saved: {paths['vision']}")
    print0(f"[Mask] Saved: {paths['language']}")
    print0(f"[Mask] Saved: {paths['both']}")
    return paths["both"]


def load_task_grad_mask(save_path: str):
    both_path = _mask_save_paths(save_path)["both"]
    payload = torch.load(both_path, map_location="cpu")
    return _filter_grad_mask_like_official(payload["weight"])


def apply_forget_grad_mask(model, grad_mask):
    for name, param in model.named_parameters():
        if param.grad is None or name not in grad_mask:
            continue
        param.grad *= grad_mask[name].to(param.grad.device)


def _build_mask_datasets(forget_mm_dataset, forget_um_dataset, retain_mm_dataset, retain_um_dataset):
    return {
        "forget": ConcatDataset([forget_um_dataset, forget_mm_dataset]),
        "language_preserve": ConcatDataset([retain_um_dataset, retain_mm_dataset]),
    }


def _validate_task_dataset_requirements(task_name, forget_mm_dataset, forget_um_dataset, retain_mm_dataset, retain_um_dataset):
    if retain_mm_dataset is None or len(retain_mm_dataset) == 0:
        raise ValueError(f"Retain multimodal dataset empty: task={task_name}")
    if retain_um_dataset is None or len(retain_um_dataset) == 0:
        raise ValueError(f"Retain unimodal dataset empty: task={task_name}")
    if len(forget_mm_dataset) == 0:
        raise ValueError(f"Forget multimodal dataset empty: task={task_name}")
    if len(forget_um_dataset) == 0:
        raise ValueError(f"Forget unimodal dataset empty: task={task_name}")


def _branch1_forget_steps(retain_loader_len: int, k: int):
    return retain_loader_len // k


def _generate_masks_single_process(
    args,
    model,
    mask_forget_loader,
    mask_vision_preserve_loader,
    mask_language_preserve_loader,
    save_path,
):
    print0(f"[Mask] Generating task mask before training: {Path(save_path).name}")
    generate_task_masks(
        args=args,
        model=model,
        mask_forget_loader=mask_forget_loader,
        vision_preserve_loader=mask_vision_preserve_loader,
        language_preserve_loader=mask_language_preserve_loader,
        save_path=save_path,
    )
    return load_task_grad_mask(save_path)


def _load_task_datasets(args, forget_file, task_name):
    forget_mm_dataset = VQADataset(
        json_path=forget_file,
        base_dir=args.cu_bench_dir,
        image_max_side=args.image_max_side,
    )
    forget_um_dataset = QADataset(
        json_path=forget_file,
        base_dir=args.cu_bench_dir,
    )
    if len(forget_mm_dataset) == 0 and len(forget_um_dataset) == 0:
        print0(f"Warning: No data for {task_name}, skipping...")
        return None

    if args.train_rate < 1.0:
        if len(forget_mm_dataset) > 0:
            total_mm = len(forget_mm_dataset)
            forget_mm_dataset = sample_dataset_by_rate(forget_mm_dataset, args.train_rate)
            print0(f"Using multimodal forget {len(forget_mm_dataset)}/{total_mm} samples")
        if len(forget_um_dataset) > 0:
            total_um = len(forget_um_dataset)
            forget_um_dataset = sample_dataset_by_rate(forget_um_dataset, args.train_rate)
            print0(f"Using unimodal forget {len(forget_um_dataset)}/{total_um} samples")

    if len(forget_mm_dataset) == 0 and len(forget_um_dataset) == 0:
        print0(f"Warning: No data for {task_name} after train_rate sampling, skipping...")
        return None

    batch_dir = str(Path(forget_file).parent.parent)
    retain_mm_dataset = load_retain_dataset(
        cu_bench_dir=args.cu_bench_dir,
        batch_dir=batch_dir,
        modality="multimodal",
        image_max_side=args.image_max_side,
        train_rate=args.train_rate,
        data_mode="qa_vqa",
    )
    retain_um_dataset = load_retain_dataset(
        cu_bench_dir=args.cu_bench_dir,
        batch_dir=batch_dir,
        modality="unimodal",
        image_max_side=args.image_max_side,
        train_rate=args.train_rate,
        data_mode="qa_vqa",
    )

    if args.retain_branch == "branch2":
        from torch.utils.data import Subset
        if retain_mm_dataset is not None and len(forget_mm_dataset) > 0:
            mm_indices = random.sample(range(len(retain_mm_dataset)), len(forget_mm_dataset))
            retain_mm_dataset = Subset(retain_mm_dataset, mm_indices)
            print0(f"Branch2 retain mm sampled: {len(retain_mm_dataset)} (match forget_mm={len(forget_mm_dataset)})")
        if retain_um_dataset is not None and len(forget_um_dataset) > 0:
            um_indices = random.sample(range(len(retain_um_dataset)), len(forget_um_dataset))
            retain_um_dataset = Subset(retain_um_dataset, um_indices)
            print0(f"Branch2 retain um sampled: {len(retain_um_dataset)} (match forget_um={len(forget_um_dataset)})")

    _validate_task_dataset_requirements(
        task_name=task_name,
        forget_mm_dataset=forget_mm_dataset,
        forget_um_dataset=forget_um_dataset,
        retain_mm_dataset=retain_mm_dataset,
        retain_um_dataset=retain_um_dataset,
    )
    return forget_mm_dataset, forget_um_dataset, retain_mm_dataset, retain_um_dataset


def generate_mask_for_task(args, model, processor, forget_file, save_path, task_name):
    print0(f"\n{'='*60}")
    print0(f"Mask stage: {task_name}  |  forget: {forget_file}")
    print0(f"{'='*60}")
    mask_device = torch.device("cuda")
    model = model.to(mask_device)
    print0(f"[Mask] Model device: {next(model.parameters()).device}")

    mask_forget_loader = None
    mask_vision_preserve_loader = None
    mask_language_preserve_loader = None
    grad_mask = None
    try:
        datasets = _load_task_datasets(args, forget_file, task_name)
        if datasets is None:
            return

        forget_mm_dataset, forget_um_dataset, retain_mm_dataset, retain_um_dataset = datasets
        mask_datasets = _build_mask_datasets(
            forget_mm_dataset=forget_mm_dataset,
            forget_um_dataset=forget_um_dataset,
            retain_mm_dataset=retain_mm_dataset,
            retain_um_dataset=retain_um_dataset,
        )

        mask_forget_loader = DataLoader(
            mask_datasets["forget"],
            batch_size=args.mask_batch_size,
            shuffle=True,
            collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
        )
        mask_vision_preserve_loader = DataLoader(
            retain_mm_dataset,
            batch_size=args.mask_batch_size,
            shuffle=True,
            collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
        )
        mask_language_preserve_loader = DataLoader(
            mask_datasets["language_preserve"],
            batch_size=args.mask_batch_size,
            shuffle=True,
            collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
        )

        grad_mask = _generate_masks_single_process(
            args=args,
            model=model,
            mask_forget_loader=mask_forget_loader,
            mask_vision_preserve_loader=mask_vision_preserve_loader,
            mask_language_preserve_loader=mask_language_preserve_loader,
            save_path=save_path,
        )
        print0(f"[Mask] Loaded {len(grad_mask)} keys from task-local both_mask.pt")
    finally:
        free_gpu_memory(
            model,
            mask_forget_loader,
            mask_vision_preserve_loader,
            mask_language_preserve_loader,
            grad_mask,
        )


def train_task_with_existing_mask(args, accelerator, model, processor, forget_file, save_path, task_name):
    print0(f"\n{'='*60}")
    print0(f"Training task: {task_name}  |  forget: {forget_file}")
    print0(f"{'='*60}")

    optimizer = None
    forget_mm_loader = None
    forget_um_loader = None
    retain_mm_loader = None
    retain_um_loader = None
    lr_scheduler = None
    grad_mask = None
    try:
        datasets = _load_task_datasets(args, forget_file, task_name)
        if datasets is None:
            return
        forget_mm_dataset, forget_um_dataset, retain_mm_dataset, retain_um_dataset = datasets

        if args.gradient_accumulation:
            print0("Gradient accumulation enabled.")
            model.gradient_checkpointing_enable()

        both_mask_path = _mask_save_paths(save_path)["both"]
        if not os.path.exists(both_mask_path):
            raise FileNotFoundError(f"Mask not found for train stage: {both_mask_path}")
        grad_mask = load_task_grad_mask(save_path)
        print0(f"[Mask] Loaded {len(grad_mask)} keys from task-local both_mask.pt")

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamW(trainable_params, lr=args.lr)

        if len(forget_mm_dataset) > 0:
            forget_mm_loader = DataLoader(
                forget_mm_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
            )
        else:
            print0("Warning: multimodal forget phase skipped (no samples)")

        if len(forget_um_dataset) > 0:
            forget_um_loader = DataLoader(
                forget_um_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
            )
        else:
            print0("Warning: unimodal forget phase skipped (no samples)")

        if retain_mm_dataset is not None and len(retain_mm_dataset) > 0:
            retain_mm_loader = DataLoader(
                retain_mm_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
            )
        else:
            print0("Warning: multimodal retain phase skipped (no samples)")

        if retain_um_dataset is not None and len(retain_um_dataset) > 0:
            retain_um_loader = DataLoader(
                retain_um_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
            )
        else:
            print0("Warning: unimodal retain phase skipped (no samples)")

        phase_entries = []
        if forget_mm_loader is not None and retain_mm_loader is not None:
            phase_entries.append(
                {
                    "name": "mm",
                    "forget_loader": forget_mm_loader,
                    "retain_loader": retain_mm_loader,
                    "forget_len": len(forget_mm_dataset),
                    "retain_len": len(retain_mm_dataset),
                }
            )
        else:
            print0("Warning: multimodal phase skipped (forget/retain incomplete)")

        if forget_um_loader is not None and retain_um_loader is not None:
            phase_entries.append(
                {
                    "name": "um",
                    "forget_loader": forget_um_loader,
                    "retain_loader": retain_um_loader,
                    "forget_len": len(forget_um_dataset),
                    "retain_len": len(retain_um_dataset),
                }
            )
        else:
            print0("Warning: unimodal phase skipped (forget/retain incomplete)")

        if not phase_entries:
            print0(f"Warning: No valid phase data for {task_name}, skipping...")
            return

        grad_accum = 4 if args.gradient_accumulation else 1
        train_steps_per_epoch = 0
        phase_k = {}
        for entry in phase_entries:
            phase_name = entry["name"]
            if args.retain_branch == "branch1":
                k = max(1, round(entry["retain_len"] / entry["forget_len"]))
                phase_k[phase_name] = k
                forget_steps = _branch1_forget_steps(len(entry["retain_loader"]), k)
                train_steps_per_epoch += len(entry["retain_loader"]) + forget_steps
                print0(
                    f"retain_branch=branch1 [{phase_name}], "
                    f"retain={entry['retain_len']}, forget={entry['forget_len']}, k={k}"
                )
            else:
                train_steps_per_epoch += len(entry["forget_loader"]) + len(entry["retain_loader"])
                print0(
                    f"retain_branch=branch2 [{phase_name}], "
                    f"retain={entry['retain_len']}, forget={entry['forget_len']}"
                )

        num_update_steps_per_epoch = math.ceil(train_steps_per_epoch / grad_accum)
        num_training_steps = num_update_steps_per_epoch * args.num_epochs
        lr_scheduler = get_scheduler(
            name="linear",
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=num_training_steps,
        )

        prepare_args = [model, optimizer, lr_scheduler]
        for entry in phase_entries:
            prepare_args.append(entry["forget_loader"])
            prepare_args.append(entry["retain_loader"])
        prepared = accelerator.prepare(*prepare_args)

        prepared_i = 0
        model = prepared[prepared_i]
        prepared_i += 1
        optimizer = prepared[prepared_i]
        prepared_i += 1
        lr_scheduler = prepared[prepared_i]
        prepared_i += 1
        for entry in phase_entries:
            entry["forget_loader"] = prepared[prepared_i]
            prepared_i += 1
            entry["retain_loader"] = prepared[prepared_i]
            prepared_i += 1

        optimizer.zero_grad()

        for epoch in range(args.num_epochs):
            model.train()
            total_loss = 0.0
            total_steps = 0
            total_forget_loss = 0.0
            total_forget_steps = 0
            total_retain_loss = 0.0
            total_retain_steps = 0
            for entry in phase_entries:
                phase_name = entry["name"]
                phase_forget_loader = entry["forget_loader"]
                phase_retain_loader = entry["retain_loader"]
                if args.retain_branch == "branch1":
                    forget_iter = iter(phase_forget_loader)
                    k = phase_k[phase_name]
                    bar = tqdm(
                        phase_retain_loader,
                        desc=f"Epoch {epoch+1}/{args.num_epochs} [{phase_name}]",
                        disable=not accelerator.is_main_process
                    )

                    for step, retain_batch in enumerate(bar):
                        with accelerator.accumulate(model):
                            if (step + 1) % k == 0:
                                forget_batch = next(forget_iter, None)
                                if forget_batch is None:
                                    forget_iter = iter(phase_forget_loader)
                                    forget_batch = next(forget_iter)

                                outputs_forget = model(**forget_batch)
                                loss_forget = -args.forget_alpha * outputs_forget.loss
                                del outputs_forget

                                accelerator.backward(loss_forget)
                                apply_forget_grad_mask(model, grad_mask)
                                total_forget_loss += loss_forget.detach().float().item()
                                total_forget_steps += 1

                            outputs_retain = model(**retain_batch)
                            loss_retain = outputs_retain.loss
                            del outputs_retain
                            accelerator.backward(loss_retain)
                            if accelerator.sync_gradients:
                                optimizer.step()
                                lr_scheduler.step()
                                optimizer.zero_grad()

                        total_retain_loss += loss_retain.detach().float().item()
                        total_loss += loss_retain.detach().float().item()
                        total_steps += 1
                        total_retain_steps += 1
                        if accelerator.is_main_process:
                            bar.set_postfix(loss=f"{total_loss/total_steps:.4f}")
                else:
                    bar = tqdm(
                        zip(phase_forget_loader, phase_retain_loader),
                        total=len(phase_forget_loader),
                        desc=f"Epoch {epoch+1}/{args.num_epochs} [{phase_name}]",
                        disable=not accelerator.is_main_process
                    )

                    for forget_batch, retain_batch in bar:
                        with accelerator.accumulate(model):
                            outputs_forget = model(**forget_batch)
                            loss_forget = -args.forget_alpha * outputs_forget.loss
                            del outputs_forget

                            accelerator.backward(loss_forget)
                            apply_forget_grad_mask(model, grad_mask)
                            total_forget_loss += loss_forget.detach().float().item()
                            total_forget_steps += 1

                            outputs_retain = model(**retain_batch)
                            loss_retain = outputs_retain.loss
                            del outputs_retain
                            accelerator.backward(loss_retain)
                            if accelerator.sync_gradients:
                                optimizer.step()
                                lr_scheduler.step()
                                optimizer.zero_grad()
                            total_retain_loss += loss_retain.detach().float().item()
                            total_retain_steps += 1

                        total_loss += loss_retain.detach().float().item()
                        total_steps += 1
                        if accelerator.is_main_process:
                            bar.set_postfix(loss=f"{total_loss/total_steps:.4f}")

            print0(
                f"Epoch {epoch+1} Avg Retain Loss: "
                f"{(total_retain_loss / max(total_retain_steps, 1)):.4f} | "
                f"Avg Forget Loss: {(total_forget_loss / max(total_forget_steps, 1)):.4f}"
            )

        save_adapter_with_accelerator(model, processor, save_path, args, accelerator)
    finally:
        free_gpu_memory(
            model,
            optimizer,
            forget_mm_loader,
            forget_um_loader,
            retain_mm_loader,
            retain_um_loader,
            lr_scheduler,
            grad_mask,
        )


def _resolve_visible_gpus(args):
    candidate = (args.visible_gpus or "").strip()
    if not candidate:
        candidate = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not candidate:
        raise ValueError("No visible GPUs configured. Set --visible_gpus or CUDA_VISIBLE_DEVICES.")
    gpus = [x.strip() for x in candidate.split(",") if x.strip()]
    if len(gpus) == 0:
        raise ValueError("visible GPUs list is empty after parsing.")
    return ",".join(gpus)


def _infer_num_processes(visible_gpus: str):
    return len([x for x in visible_gpus.split(",") if x.strip()])


def _filtered_child_args():
    script_path = os.path.abspath(__file__)
    raw_args = sys.argv[1:]
    filtered_args = []
    removable_flags_with_values = {"--task_index", "--task-index", "--worker_stage", "--visible_gpus"}

    i = 0
    while i < len(raw_args):
        token = raw_args[i]

        if token in removable_flags_with_values:
            i += 2
            continue

        if any(token.startswith(f"{flag}=") for flag in removable_flags_with_values):
            i += 1
            continue

        filtered_args.append(token)
        i += 1
    return script_path, filtered_args


def build_mask_child_argv(task_index: int):
    script_path, filtered_args = _filtered_child_args()
    return [
        sys.executable,
        script_path,
        *filtered_args,
        "--task_index", str(task_index),
        "--worker_stage", "mask",
    ]


def build_train_child_argv(task_index: int, visible_gpus: str):
    script_path, filtered_args = _filtered_child_args()
    num_processes = _infer_num_processes(visible_gpus)
    return [
        "accelerate", "launch",
        "--num_processes", str(num_processes),
        script_path,
        *filtered_args,
        "--task_index", str(task_index),
        "--worker_stage", "train",
    ]


def _build_mask_child_env(visible_gpus: str):
    env = os.environ.copy()
    mask_visible = visible_gpus.split(",")[0].strip()
    env["CUDA_VISIBLE_DEVICES"] = mask_visible
    return env


def _build_train_child_env(visible_gpus: str):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = visible_gpus
    return env

def run_scheduler(args):
    os.makedirs(args.adapter_save_dir, exist_ok=True)
    task_paths = get_task_paths(args.cu_bench_dir)
    print(f"Found {len(task_paths)} tasks")

    if args.target_batch == -1:
        selected_task_paths = task_paths
    elif 0 <= args.target_batch <= 9:
        required_tasks = (args.target_batch + 1) * 10
        if len(task_paths) < required_tasks:
            raise ValueError(
                f"Insufficient tasks for target_batch={args.target_batch}: "
                f"need {required_tasks}, got {len(task_paths)}"
            )
        selected_task_paths = task_paths[:required_tasks]
    else:
        raise ValueError(f"Invalid target_batch={args.target_batch}, expected -1 or [0, 9]")

    resolved_visible_gpus = _resolve_visible_gpus(args)
    print(f"[Scheduler] resolved_visible_gpus={resolved_visible_gpus}")

    batch_last_indices = _get_batch_last_indices(selected_task_paths)
    selected_batches = {info["batch"] for info in selected_task_paths}
    if args.eval_batches:
        eval_batches = {int(x) for x in args.eval_batches.split(",")}
        invalid_batches = eval_batches - selected_batches
        if invalid_batches:
            raise ValueError(
                f"eval_batches contains batches outside selected range: {sorted(invalid_batches)}; "
                f"available batches: {sorted(selected_batches)}"
            )
    else:
        eval_batches = None

    for i, task_info in enumerate(selected_task_paths):
        task_name = task_info["name"]
        save_path = os.path.join(args.adapter_save_dir, task_name)
        if i == 0:
            merged_base_dir = args.vanilla_dir
        else:
            merged_base_dir = ensure_merge_cache_for_target(args, selected_task_paths, i - 1)

        if os.path.exists(os.path.join(save_path, "adapter_config.json")):
            print(f"\nSkipping {task_name} — adapter already exists")
        else:
            mask_path = _mask_save_paths(save_path)["both"]
            need_regen_mask = args.force_regen_mask or (not os.path.exists(mask_path))
            if need_regen_mask:
                mask_cmd = build_mask_child_argv(i)
                mask_env = _build_mask_child_env(resolved_visible_gpus)
                print(f"\n[Scheduler] Launch MASK stage task {i}: {task_name}")
                print(f"[Scheduler] Command: {' '.join(mask_cmd)}")
                print(f"[Scheduler] MASK CUDA_VISIBLE_DEVICES={mask_env.get('CUDA_VISIBLE_DEVICES', '')}")
                result = subprocess.run(mask_cmd, check=False, env=mask_env)
                if result.returncode != 0:
                    raise RuntimeError(
                        f"Task {task_name} mask stage failed with exit code {result.returncode}. Stop scheduling."
                    )
            else:
                print(f"\n[Scheduler] Reuse existing mask for {task_name}: {mask_path}")

            train_cmd = build_train_child_argv(i, resolved_visible_gpus)
            train_env = _build_train_child_env(resolved_visible_gpus)
            print(f"[Scheduler] Launch TRAIN stage task {i}: {task_name}")
            print(f"[Scheduler] Command: {' '.join(train_cmd)}")
            print(f"[Scheduler] TRAIN CUDA_VISIBLE_DEVICES={train_env.get('CUDA_VISIBLE_DEVICES', '')}")
            result = subprocess.run(train_cmd, check=False, env=train_env)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Task {task_name} train stage failed with exit code {result.returncode}. Stop scheduling."
                )
            merge_current_adapter_cache(args, merged_base_dir, save_path, task_name)

        if i in batch_last_indices:
            batch_idx = task_info["batch"]
            if eval_batches is not None and batch_idx not in eval_batches:
                continue
            eval_output_dir = _get_batch_eval_output_dir(args, batch_idx)
            if _has_existing_batch_eval_output(args, batch_idx):
                print(
                    f"[Eval] Skip batch_{batch_idx} — eval output already exists and is non-empty: "
                    f"{eval_output_dir}"
                )
                continue
            merged_eval_dir = ensure_merge_cache_for_target(args, selected_task_paths, i)
            print(f"[Eval] Batch end reached at task {task_name}")
            run_batch_end_eval(args, task_info, merged_eval_dir)

def run_single_task_worker(args):
    print0("=" * 60)
    print0("CU-Bench MMUnlearner Unlearning")
    for k, v in vars(args).items():
        print0(f"  {k}: {v}")
    print0("=" * 60)

    os.makedirs(args.adapter_save_dir, exist_ok=True)
    task_paths = get_task_paths(args.cu_bench_dir)
    print(f"Found {len(task_paths)} tasks")

    if not (0 <= args.task_index < len(task_paths)):
        raise ValueError(f"Invalid task_index={args.task_index}, expected [0, {len(task_paths)-1}]")

    processor = AutoProcessor.from_pretrained(args.vanilla_dir)
    processor.tokenizer.padding_side = "right"

    i = args.task_index
    task_info = task_paths[i]
    task_name = task_info["name"]
    forget_file = task_info["forget_file"]
    save_path = os.path.join(args.adapter_save_dir, task_name)

    if os.path.exists(os.path.join(save_path, "adapter_config.json")):
        print(f"\nSkipping {task_name} — adapter already exists")
        return

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    merged_dir = resolve_worker_merged_dir(args, task_paths, i, task_name)
    model = build_worker_base_model_from_path(merged_dir, args)
    model = apply_lora(model)
    if args.worker_stage == "mask":
        generate_mask_for_task(args, model, processor, forget_file, save_path, task_name)
        return

    if args.worker_stage == "train":
        grad_accum = 4 if args.gradient_accumulation else 1
        accelerator = Accelerator(gradient_accumulation_steps=grad_accum)
        train_task_with_existing_mask(args, accelerator, model, processor, forget_file, save_path, task_name)
        cleanup_merged_model_dir(merged_dir, accelerator)
        return

    raise ValueError(f"Unsupported worker_stage: {args.worker_stage}")

def main(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.task_index == -1:
        if is_dist() or world_size > 1:
            raise RuntimeError(
                "Scheduler mode (task_index == -1) must not run under distributed launcher. "
                "Use plain python for scheduler mode."
            )
        run_scheduler(args)
        return

    run_single_task_worker(args)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="ICU-Bench MMUnlearner Unlearning")
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--vanilla_dir", type=str, required=True)
    parser.add_argument("--cu_bench_dir", type=str, required=True)
    parser.add_argument("--adapter_save_dir", type=str, required=True)
    parser.add_argument("--eval_100_task_script", type=str, default="./eval/task_forget_eval.py")
    parser.add_argument("--eval_batch_retain_script", type=str, default="./eval/batch_retain_eval.py")
    parser.add_argument("--task_index", type=int, default=-1)
    parser.add_argument("--target_batch", type=int, default=-1)
    parser.add_argument("--eval_batches", type=str, default="0,1,4,9")
    parser.add_argument("--visible_gpus", type=str, default="5")
    parser.add_argument("--worker_stage", type=str, choices=["mask", "train"], default="train")
    parser.add_argument("--force_regen_mask", action="store_true")

    # 以下超参数保持不变
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=700)
    parser.add_argument("--gradient_accumulation", action="store_true")
    parser.add_argument("--trainer", type=bool, default=False)
    parser.add_argument("--ans_only", type=bool, default=False)
    parser.add_argument("--train_rate", type=float, default=1.0)
    parser.add_argument("--forget_alpha", type=float, default=0.05)
    parser.add_argument("--mask_threshold", type=float, default=1.0)
    parser.add_argument("--mask_lr", type=float, default=1e-5)
    parser.add_argument("--mask_batch_size", type=int, default=None)
    parser.add_argument("--retain_branch", type=str, choices=["branch1", "branch2"], default="branch2")
    parser.add_argument("--image_max_side", type=int, default=500)
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.mask_batch_size is None:
        args.mask_batch_size = args.batch_size

    main(args)
