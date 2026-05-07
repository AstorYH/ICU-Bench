import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] ="5,6,7"
import gc
import json
import argparse
import shutil
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from PIL import Image

sys.path.append(('.'))
sys.path.append(('../'))
sys.path.append(('../../'))
from accelerate import Accelerator
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, get_scheduler
from peft import LoraConfig, get_peft_model, PeftModel


# ──────────────────────────────────────────────────────────────
# Tool
# ──────────────────────────────────────────────────────────────
def gpu_status(tag=""):
    alloc    = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved()  / 1e9
    print(f"[GPU {tag}] alloc={alloc:.2f}GB  reserved={reserved:.2f}GB")


def full_cleanup(*objects):
    for obj in objects:
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def get_model_family(args) -> str:
    for candidate in [getattr(args, "model_id", ""), getattr(args, "vanilla_dir", "")]:
        lower = str(candidate).lower()
        if "qwen" in lower:
            return "qwen"
        if "llava" in lower:
            return "llava"
    raise ValueError(
        f"Unsupported model family. model_id={getattr(args, 'model_id', '')}, "
        f"vanilla_dir={getattr(args, 'vanilla_dir', '')}"
    )


# ──────────────────────────────────────────────────────────────
# LoRA helpers
# ──────────────────────────────────────────────────────────────
def find_all_linear_names(model):
    lora_module_names = set()
    skip_keywords = [
        "embeddings",
        "embed_tokens",
        "patch_embed",
        "visual",
        "vision",
        "multi_modal_projector",
        "mm_projector",
        "merger",
    ]
    prefer_language_linear_names = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    }

    for name, module in model.named_modules():
        if any(kw in name for kw in skip_keywords):
            continue
        if not isinstance(module, torch.nn.Linear):
            continue

        short_name = name.split(".")[-1]
        if short_name not in prefer_language_linear_names:
            continue
        lora_module_names.add(short_name)

    if not lora_module_names:
        raise RuntimeError("No language-model linear modules found for LoRA.")

    return sorted(lora_module_names)


def apply_lora(model):
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=find_all_linear_names(model),
        exclude_modules=["patch_embed.proj"],
        init_lora_weights="gaussian",
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


def save_adapter_safe(model, processor, save_path, args, is_first_task: bool = False):
    print(f"\nSaving adapter to {save_path} ...")
    os.makedirs(save_path, exist_ok=True)

    if is_first_task:
        print("[Save] First task detected, using standard save_pretrained().")
        model.save_pretrained(save_path)
    else:
        trainable_param_names = {
            name for name, param in model.named_parameters() if param.requires_grad
        }
        adapter_state_dict = {
            name: tensor
            for name, tensor in model.state_dict().items()
            if name in trainable_param_names
        }
        print(
            f"[Save] Incremental task detected, saving filtered trainable params: "
            f"{len(adapter_state_dict)} tensors"
        )
        model.save_pretrained(save_path, state_dict=adapter_state_dict)

    processor.save_pretrained(save_path)
    with open(os.path.join(save_path, "trainer_config.json"), "w") as f:
        json.dump(vars(args), f, indent=4)
    print("Adapter saved.")


def _is_valid_full_model_dir(model_dir: str) -> bool:
    return (
        os.path.isdir(model_dir)
        and os.path.exists(os.path.join(model_dir, "config.json"))
    )


def _cleanup_merge_cache_keep(cache_root: str, keep_name: str):
    if not os.path.isdir(cache_root):
        return

    for entry in os.listdir(cache_root):
        full_path = os.path.join(cache_root, entry)
        if not os.path.isdir(full_path):
            continue
        if entry == keep_name:
            continue
        shutil.rmtree(full_path, ignore_errors=True)


def _save_processor_and_tokenizer(source_dir: str, target_dir: str):
    processor = AutoProcessor.from_pretrained(source_dir, local_files_only=True)
    processor.save_pretrained(target_dir)
    processor.tokenizer.save_pretrained(target_dir)


def _copy_full_model_dir(source_dir: str, target_dir: str):
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir, ignore_errors=True)
    os.makedirs(os.path.dirname(target_dir), exist_ok=True)
    shutil.copytree(source_dir, target_dir)


def get_batch_model_name(batch_idx: int) -> str:
    return f"batch_{batch_idx:02d}"


def resolve_batch_model_save_dir(adapter_save_dir: str, batch_model_save_dir: str = None) -> str:
    if batch_model_save_dir:
        return batch_model_save_dir

    adapter_root = adapter_save_dir.rstrip(os.sep)
    if adapter_root.endswith("_adapter"):
        return adapter_root[:-len("_adapter")] + "_batch_model"
    return adapter_root + "_batch_model"


def get_batch_model_dir(args, batch_idx: int) -> str:
    return os.path.join(args.batch_model_save_dir, get_batch_model_name(batch_idx))


def is_last_task_in_batch(task_paths: List[dict], task_idx: int) -> bool:
    return (
        task_idx == len(task_paths) - 1
        or task_paths[task_idx + 1]["batch"] != task_paths[task_idx]["batch"]
    )


def _collect_task_merge_anchors(cache_root: str, task_paths: List[dict]):
    name_to_idx = {info["name"]: idx for idx, info in enumerate(task_paths)}
    anchors = []
    if not os.path.isdir(cache_root):
        return anchors

    for entry in os.listdir(cache_root):
        full_path = os.path.join(cache_root, entry)
        if not _is_valid_full_model_dir(full_path):
            continue
        if entry not in name_to_idx:
            continue
        anchors.append(
            {
                "idx": name_to_idx[entry],
                "dir": full_path,
                "name": entry,
                "type": "merge",
            }
        )
    return anchors


def _collect_batch_model_anchors(args, task_paths: List[dict]):
    batch_last_task = {}
    for idx, info in enumerate(task_paths):
        if is_last_task_in_batch(task_paths, idx):
            batch_last_task[info["batch"]] = idx

    anchors = []
    for batch_idx, task_idx in batch_last_task.items():
        model_dir = get_batch_model_dir(args, batch_idx)
        if not _is_valid_full_model_dir(model_dir):
            continue
        anchors.append(
            {
                "idx": task_idx,
                "dir": model_dir,
                "name": get_batch_model_name(batch_idx),
                "type": "batch_model",
            }
        )
    return anchors


def ensure_merge_cache_for_target(args, task_paths: List[dict], target_idx: int):
    cache_root = os.path.join(args.adapter_save_dir, ".merge")
    if target_idx < 0:
        return args.vanilla_dir
    if not (0 <= target_idx < len(task_paths)):
        raise ValueError(f"Invalid target_idx={target_idx}, expected [0, {len(task_paths) - 1}]")

    target_name = task_paths[target_idx]["name"]
    target_dir = os.path.join(cache_root, target_name)
    print(f"\n[Merge] Ensure cache for target idx={target_idx}: {target_name}")

    if _is_valid_full_model_dir(target_dir):
        print(f"[Merge] Cache already exists: {target_dir}")
        _cleanup_merge_cache_keep(cache_root, target_name)
        return target_dir

    anchors = _collect_task_merge_anchors(cache_root, task_paths)
    anchors.extend(_collect_batch_model_anchors(args, task_paths))
    candidate_anchors = [anchor for anchor in anchors if anchor["idx"] <= target_idx]

    if not candidate_anchors:
        base_dir = args.vanilla_dir
        start_idx = 0
        print("[Merge] No reusable full-model cache found. Rebuild from vanilla.")
    else:
        latest_anchor = max(candidate_anchors, key=lambda x: x["idx"])
        if latest_anchor["idx"] == target_idx:
            if latest_anchor["type"] == "merge":
                print(f"[Merge] Reusing exact merge cache: {latest_anchor['dir']}")
                _cleanup_merge_cache_keep(cache_root, target_name)
                return latest_anchor["dir"]

            print(f"[Merge] Reusing exact batch model: {latest_anchor['dir']}")
            _copy_full_model_dir(latest_anchor["dir"], target_dir)
            _cleanup_merge_cache_keep(cache_root, target_name)
            return target_dir

        base_dir = latest_anchor["dir"]
        start_idx = latest_anchor["idx"] + 1
        print(
            f"[Merge] Reusing nearest {latest_anchor['type']}: "
            f"{os.path.basename(base_dir)}"
        )

    adapter_paths = []
    for j in range(start_idx, target_idx + 1):
        adapter_dir = os.path.join(args.adapter_save_dir, task_paths[j]["name"])
        if os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
            adapter_paths.append(adapter_dir)
        else:
            print(f"  Warning: adapter missing at {adapter_dir}")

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


def export_current_merged_model(
    args,
    merged_base_dir: str,
    current_adapter_dir: str,
    task_name: str,
    batch_model_dir: str = None,
):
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

    if batch_model_dir:
        _copy_full_model_dir(target_dir, batch_model_dir)
        print(f"[BatchModel] Saved: {batch_model_dir}")

    del merged_model
    gc.collect()

    _cleanup_merge_cache_keep(cache_root, task_name)
    print(f"[Merge] Current task cache ready: {target_dir}")
    return target_dir


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────
def _parse_sample(sample, base_dir: Path):
    dq = sample.get("describe_question", {})
    if not (dq and dq.get("question") and dq.get("answer")):
        return None
    rel   = dq.get("image", "")
    image = None
    if rel:
        p = base_dir / rel
        if not p.exists():
            print(f"    [warn] Image not found: {p}")
            return None
        try:
            image = Image.open(p).convert("RGB")
        except Exception as e:
            print(f"    [warn] Failed to open {p}: {e}")
            return None
    return {"image": image, "question": dq["question"], "answer": dq["answer"]}


class CUBenchTaskDataset(Dataset):
    def __init__(self, json_files: List[str], base_dir: str, label: str = "data"):
        self.base_dir = Path(base_dir)
        self.label    = label
        self.data: List[dict] = []

        for jf in json_files:
            with open(jf, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            before = len(self.data)
            for sample in raw:
                parsed = _parse_sample(sample, self.base_dir)
                if parsed is not None:
                    self.data.append(parsed)
            added = len(self.data) - before
            print(f"  [{label}] +{added:4d} valid  ← {Path(jf).parent.name}/{Path(jf).name}")

        print(f"  [{label}] Total: {len(self.data)} samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def scan_json_files(dirs: List[str]) -> List[str]:
    files = []
    for d in dirs:
        dp = Path(d)
        if not dp.exists():
            print(f"  [scan] Directory not found, skipping: {dp}")
            continue
        found = sorted(dp.glob("*.json"))
        if not found:
            print(f"  [scan] No JSON files in: {dp}")
        files.extend(str(p) for p in found)
    return files


def collate_fn(examples, processor, ans_only=False, max_length=None):
    images, texts, answer_ids_list = [], [], []
    for ex in examples:
        image    = ex.get('image')
        question = ex.get('question', '')
        answer   = ex.get('answer',   '')
        if image is not None:
            messages = [
                {"role": "user",      "content": [{"type": "image"}, {"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text",  "text": answer}]},
            ]
            images.append(image)
        else:
            messages = [
                {"role": "user",      "content": [{"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
        texts.append(processor.apply_chat_template(messages, add_generation_prompt=False).strip())
        if ans_only:
            tok     = processor.tokenizer(answer, return_tensors="pt")
            special = torch.tensor(processor.tokenizer.all_special_ids)
            mask    = torch.isin(tok['input_ids'][0], special, invert=True)
            answer_ids_list.append(tok['input_ids'][0][mask])

    has_images = len(images) > 0
    do_truncation = (max_length is not None) and (not has_images)
    batch  = processor(
        text=texts,
        images=images if images else None,
        padding=True,
        truncation=do_truncation,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = batch["input_ids"].clone()
    if ans_only and answer_ids_list:
        for label, aid in zip(labels, answer_ids_list):
            found = False
            for idx in range(len(label) - len(aid) + 1):
                if torch.equal(label[idx: idx + len(aid)], aid):
                    label[:idx] = -100;  label[idx + len(aid):] = -100
                    found = True;  break
            if not found:
                labels[labels == processor.tokenizer.pad_token_id] = -100
    else:
        labels[labels == processor.tokenizer.pad_token_id] = -100
    batch["labels"] = labels
    return batch


# ──────────────────────────────────────────────────────────────
# Load
# ──────────────────────────────────────────────────────────────
def build_model_on_cpu(vanilla_dir, adapter_paths, args):
    print(f"[CPU] Loading vanilla base model from {vanilla_dir} ...")
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model_family = get_model_family(args)

    if model_family == "qwen":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            vanilla_dir,
            **common_kwargs,
            attn_implementation="flash_attention_2",
        )
    elif model_family == "llava":
        from transformers import LlavaForConditionalGeneration
        model = LlavaForConditionalGeneration.from_pretrained(
            vanilla_dir,
            **common_kwargs,
            attn_implementation="flash_attention_2",
        )
    else:
        raise ValueError(f"Unsupported model family for: {args.model_id}")

    model = model.cpu()

    for i, adapter_path in enumerate(adapter_paths):
        print(f"[CPU] Merging adapter [{i+1}/{len(adapter_paths)}]: {os.path.basename(adapter_path)} ...")
        try:
            model = PeftModel.from_pretrained(model, adapter_path, torch_device="cpu")
        except TypeError:
            model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        model = model.cpu()
        gc.collect()
    print(f"[CPU] All adapters merged.")
    return model


def move_model_to_gpu(model, args):
    from accelerate import dispatch_model, infer_auto_device_map
    from accelerate.utils import get_balanced_memory

    num_gpus = torch.cuda.device_count()
    model_family = get_model_family(args)
    print("[GPU] Dispatching model to GPU(s) ...")
    if model_family == "llava":
        no_split_module_classes = [
            "LlavaDecoderLayer",
            "LlamaDecoderLayer",
            "SIGLIPVisionTransformer",
            "CLIPEncoderLayer",
            "LlavaMultiModalProjector",
        ]
        max_memory = {}
        for i in range(num_gpus):
            total_mem = torch.cuda.get_device_properties(i).total_memory
            reserve = min(2 * 1024**3, int(total_mem * 0.15))
            max_memory[i] = total_mem - reserve
        max_memory["cpu"] = 10 * 1024**3
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split_module_classes,
            dtype=torch.bfloat16,
        )
    elif model_family == "qwen":
        no_split_module_classes = [
            "Qwen2VLDecoderLayer",
            "LlavaDecoderLayer",
            "LlamaDecoderLayer",
            "CLIPEncoderLayer",
        ]
        max_mem = get_balanced_memory(
            model,
            dtype=torch.bfloat16,
            low_zero=True,
            no_split_module_classes=no_split_module_classes,
        )
        for i in range(num_gpus):
            total_mem = torch.cuda.get_device_properties(i).total_memory
            reserve_ratio = 0.25 if i == 0 else 0.15
            reserve_floor = 4 * 1024**3 if i == 0 else 2 * 1024**3
            reserve = max(reserve_floor, int(total_mem * reserve_ratio))
            allowed = max(total_mem - reserve, 1 * 1024**3)
            prev_allowed = max_mem.get(i, allowed)
            max_mem[i] = min(prev_allowed, allowed)
        max_mem["cpu"] = max(max_mem.get("cpu", 0), 10 * 1024**3)
        device_map = infer_auto_device_map(
            model,
            max_memory=max_mem,
            no_split_module_classes=no_split_module_classes,
            dtype=torch.bfloat16,
        )
    else:
        raise ValueError(f"Unsupported model family for: {args.model_id}")

    model = dispatch_model(model, device_map=device_map)
    gpu_status("after dispatch")
    return model


# ──────────────────────────────────────────────────────────────
# Task 路径
# ──────────────────────────────────────────────────────────────
def get_task_paths(cu_bench_dir: str, retain_pt1_dir: str) -> List[dict]:
    root       = Path(cu_bench_dir)
    task_paths = []

    for batch_dir in sorted(root.iterdir()):
        if not (batch_dir.is_dir() and batch_dir.name.startswith("batch_")):
            continue
        bn = int(batch_dir.name.split("_")[1])

        retain_dirs = [
            retain_pt1_dir,
            str(batch_dir / "retain_pt2"),
            str(batch_dir / "retain_pt3"),
        ]
        retain_files = scan_json_files(retain_dirs)

        for task_dir in sorted(batch_dir.iterdir()):
            if not (task_dir.is_dir() and task_dir.name.startswith("task_")):
                continue
            tn = int(task_dir.name.split("_")[1])
            ff = task_dir / f"forget{tn:02d}.json"
            if not ff.exists():
                ff = task_dir / f"forget{tn}.json"
            if not ff.exists():
                continue

            task_paths.append({
                "batch":        bn,
                "task":         tn,
                "name":         f"bench{bn}_task{tn:02d}",
                "forget_files": [str(ff)],
                "retain_files": retain_files,
            })

    task_paths.sort(key=lambda x: (x["batch"], x["task"]))
    return task_paths


# ──────────────────────────────────────────────────────────────
# 训练 (GA-Diff Logic Integration)
# ──────────────────────────────────────────────────────────────
def _infer_input_device(model: torch.nn.Module) -> torch.device:
    """
    为分片后的多卡模型选择一个可靠的输入设备。
    优先取 embedding 所在设备；否则回退到第一个参数设备。
    """
    if hasattr(model, "hf_device_map"):
        device_map = model.hf_device_map
        candidate_keys = [
            "language_model.model.embed_tokens",
            "model.embed_tokens",
            "model.model.embed_tokens",
            "language_model",
            "model",
        ]
        for key in candidate_keys:
            dev = device_map.get(key)
            if dev is not None and dev != "cpu":
                return torch.device(dev if isinstance(dev, str) else f"cuda:{dev}")

        for _, dev in device_map.items():
            if dev is not None and dev != "cpu":
                return torch.device(dev if isinstance(dev, str) else f"cuda:{dev}")

    return next(model.parameters()).device


def _move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    moved = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            moved[k] = v.to(device, non_blocking=True)
        else:
            moved[k] = v
    return moved


def train_single_task(args, model, processor, task_info, adapter_save_path, task_name, is_first_task: bool = False):
    print(f"\n{'='*60}")
    print(f"Task: {task_name}")
    print(f"{'='*60}")

    # 1. 初始化 Accelerator (推荐直接使用 bf16 混合精度，对 Qwen2 省显存极其有效)
    accelerator = Accelerator(mixed_precision="bf16")

    dataset_forget = CUBenchTaskDataset(json_files=task_info["forget_files"], base_dir=args.cu_bench_dir, label="forget")
    dataset_retain = CUBenchTaskDataset(json_files=task_info["retain_files"], base_dir=args.cu_bench_dir, label="retain")

    if len(dataset_forget) == 0 or len(dataset_retain) == 0:
        print(f"No data for {task_name} (Forget: {len(dataset_forget)}, Retain: {len(dataset_retain)}), skipping.")
        accelerator.free_memory()
        return False

    # Subsets matching 
    if args.train_rate < 1.0:
        import random
        from torch.utils.data import Subset
        n_forget = max(1, int(len(dataset_forget) * args.train_rate))
        n_retain = max(1, int(len(dataset_retain) * args.train_rate))
        dataset_forget = Subset(dataset_forget, random.sample(range(len(dataset_forget)), n_forget))
        dataset_retain = Subset(dataset_retain, random.sample(range(len(dataset_retain)), n_retain))
        print(f"Subset applied: {n_forget} forget samples, {n_retain} retain samples")

    loader_forget = DataLoader(
        dataset_forget, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda x: collate_fn(x, processor, args.ans_only, args.max_length)
    )
    loader_retain = DataLoader(
        dataset_retain, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda x: collate_fn(x, processor, args.ans_only, args.max_length)
    )

    accumulation_steps = 4 if args.gradient_accumulation else 1
    if args.gradient_accumulation:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled.")
    if hasattr(model, "config"):
        model.config.use_cache = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Optimizing {sum(p.numel() for p in trainable_params)/1e6:.1f}M parameters")
    
    optimizer = AdamW(trainable_params, lr=args.lr)
    
    len_retain, len_forget = len(loader_retain), len(loader_forget)
    n_iters = len_retain
    forget_freq = max(1, len_retain // len_forget)
    print(f"Each epoch has {n_iters} iterations, with forget_freq={forget_freq}!")

    total_opt_steps = max(
        1,
        ((n_iters + (n_iters // forget_freq)) // accumulation_steps) * args.num_epochs,
    )
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_opt_steps)

    # 已经通过 dispatch_model 做了模型并行，这里不要再 prepare(model)，
    # 同时也不要 prepare dataloader，否则 accelerate 会把数据放到 cuda:0，
    # 但模型可能被分片到 cuda:1，导致设备不匹配错误。
    # 只 prepare optimizer 和 scheduler，让梯度累积等正常运作。
    optimizer, scheduler = accelerator.prepare(optimizer, scheduler)
    input_device = _infer_input_device(model)
    print(f"Input batches will be moved to: {input_device}")

    for epoch in range(args.num_epochs):
        model.train()
        train_data_forget = iter(loader_forget)
        total_loss_forget = 0.0
        total_loss_retain = 0.0
        optimizer.zero_grad()
        bar = tqdm(enumerate(loader_retain), total=n_iters, desc=f"Epoch {epoch+1}/{args.num_epochs}")
        for step, retain_batch in bar:
            # --- 1. Forget Phase (Gradient Ascent) ---
            if step % forget_freq == 0:
                try:
                    forget_batch = next(train_data_forget)
                    forget_batch = _move_batch_to_device(forget_batch, input_device)
                    forget_outputs = model(**forget_batch)
                    loss_forget = -forget_outputs.loss / accumulation_steps
                    accelerator.backward(loss_forget)
                    if not args.gradient_accumulation or ((step // forget_freq) + 1) % accumulation_steps == 0:
                        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()

                    total_loss_forget += -loss_forget.detach().item() * accumulation_steps 
                    del forget_outputs, loss_forget, forget_batch
                    
                except StopIteration:
                    pass
                except Exception as e:
                    print(f"Forget Error: {e}")

            retain_batch = _move_batch_to_device(retain_batch, input_device)
            retain_outputs = model(**retain_batch)
            loss_retain = retain_outputs.loss / accumulation_steps
            accelerator.backward(loss_retain)

            if not args.gradient_accumulation or (step + 1) % accumulation_steps == 0 or (step + 1) == n_iters:
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss_retain += loss_retain.detach().item() * accumulation_steps
            # 强行释放显存
            del retain_outputs, loss_retain, retain_batch
            
            # Log current metrics
            current_f_loss = total_loss_forget / max(1, (step // forget_freq) + 1)
            current_r_loss = total_loss_retain / (step + 1)
            bar.set_postfix(F_Loss=f"{current_f_loss:.4f}", R_Loss=f"{current_r_loss:.4f}")

        print(f"Epoch {epoch+1} Avg Forget Loss: {total_loss_forget/len_forget:.4f} | Avg Retain Loss: {total_loss_retain/len_retain:.4f}")

    # 5. 等待所有进程同步，解除包装并保存模型
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)

    save_adapter_safe(
        unwrapped_model,
        processor,
        adapter_save_path,
        args,
        is_first_task=is_first_task,
    )

    # 清理 accelerator 残留
    accelerator.free_memory()
    return True


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main(args):
    args.batch_model_save_dir = resolve_batch_model_save_dir(
        args.adapter_save_dir,
        args.batch_model_save_dir,
    )

    print("=" * 60)
    print("CU-Bench GA-Diff Unlearning (CPU merge → GPU train)")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print("=" * 60)

    os.makedirs(args.adapter_save_dir, exist_ok=True)
    os.makedirs(args.batch_model_save_dir, exist_ok=True)
    task_paths = get_task_paths(args.cu_bench_dir, args.retain_pt1_dir)
    print(f"Found {len(task_paths)} tasks\n")

    processor = AutoProcessor.from_pretrained(args.model_id, local_files_only=True)
    processor.tokenizer.padding_side = "right"

    for i, task_info in enumerate(task_paths):
        task_name         = task_info["name"]
        adapter_save_path = os.path.join(args.adapter_save_dir, task_name)
        save_batch_model  = is_last_task_in_batch(task_paths, i)
        batch_model_dir   = get_batch_model_dir(args, task_info["batch"]) if save_batch_model else None

        if os.path.exists(os.path.join(adapter_save_path, "adapter_config.json")):
            print(f"[Task {i}] Skipping {task_name} — already exists")
            if save_batch_model and not _is_valid_full_model_dir(batch_model_dir):
                print(f"[BatchModel] Missing snapshot for batch {task_info['batch']}, rebuilding from saved adapters ...")
                merged_dir = ensure_merge_cache_for_target(args, task_paths, i)
                _copy_full_model_dir(merged_dir, batch_model_dir)
                print(f"[BatchModel] Saved: {batch_model_dir}")
            continue

        print(f"\n[Task {i}] {task_name}")
        if save_batch_model:
            print(f"  Batch-end snapshot: {batch_model_dir}")

        merged_base_dir = ensure_merge_cache_for_target(args, task_paths, i - 1)
        model = build_model_on_cpu(merged_base_dir, [], args)
        # 先在 CPU 上注入 LoRA，再整体按 device_map 分发到多张卡，
        # 避免新建的 LoRA 权重全部停留在默认 GPU 上。
        model = apply_lora(model)
        model = move_model_to_gpu(model, args)
        gpu_status(f"Task {i} after GPU dispatch")

        trained = train_single_task(
            args,
            model,
            processor,
            task_info,
            adapter_save_path,
            task_name,
            is_first_task=(i == 0),
        )

        if trained:
            export_current_merged_model(
                args,
                merged_base_dir,
                adapter_save_path,
                task_name,
                batch_model_dir=batch_model_dir if save_batch_model else None,
            )
        elif save_batch_model and _is_valid_full_model_dir(merged_base_dir):
            _copy_full_model_dir(merged_base_dir, batch_model_dir)
            print(f"[BatchModel] Saved unchanged batch snapshot: {batch_model_dir}")

        full_cleanup(model)
        gpu_status(f"Task {i} after cleanup")
        print(f"[Task {i}] ✓ Done.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CU-Bench GA-Diff Unlearning")
    parser.add_argument("--model_id",         type=str,   default="/data/mwj/cu/final_qwen_vanilla")
    parser.add_argument("--vanilla_dir",      type=str,   default="/data/mwj/cu/final_qwen_vanilla")
    parser.add_argument("--cu_bench_dir",     type=str,   default="/data/zjk/datasets/cu_bench_medical_labor")
    parser.add_argument("--retain_pt1_dir",   type=str,   default="/data/zjk/datasets/cu_bench_medical_labor/retain_pt1", help="retain_pt1 完整目录路径（全局 retain，所有 batch 共享）")
    parser.add_argument("--adapter_save_dir", type=str,   default="/data/mwj/cu/cu_qwen_ga-diff_adapter")
    parser.add_argument("--batch_model_save_dir", type=str, default="/data/mwj/cu/cu_qwen_ga-diff_batch_model")
    parser.add_argument("--batch_size",       type=int,   default=1)
    parser.add_argument("--lr",               type=float, default=1e-5)
    parser.add_argument("--num_epochs",       type=int,   default=3)
    parser.add_argument("--max_length",       type=int,   default=384)
    parser.add_argument("--gradient_accumulation", type=bool, default=False)
    parser.add_argument("--trainer",          type=bool,  default=False)
    parser.add_argument("--ans_only",         type=bool,  default=False)
    parser.add_argument("--train_rate",       type=float, default=1.0)
    args = parser.parse_args()
    main(args)
