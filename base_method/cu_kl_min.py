import sys
import os
import gc
import json
import argparse
import shutil
from pathlib import Path
from typing import List

from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from PIL import Image
from accelerate import Accelerator

sys.path.append(".")
sys.path.append("..")
sys.path.append("../..")

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, get_scheduler
from peft import LoraConfig, get_peft_model, PeftModel

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ── GPU / device-map utilities (from script 1) ────────────────────────────────

def gpu_status(tag=""):
    if not torch.cuda.is_available():
        print(f"[GPU {tag}] CUDA not available")
        return

    stats = []
    for device_idx in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(device_idx) / 1e9
        reserved = torch.cuda.memory_reserved(device_idx) / 1e9
        stats.append(
            f"cuda:{device_idx} alloc={alloc:.2f}GB reserved={reserved:.2f}GB"
        )
    print(f"[GPU {tag}] " + " | ".join(stats))


def resolve_hf_device_map(model):
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
    ]
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "hf_device_map"):
            return getattr(candidate, "hf_device_map")
    return None


def print_device_map(model, tag=""):
    device_map = resolve_hf_device_map(model)
    if not device_map:
        print(f"[DeviceMap {tag}] unavailable")
        return

    summary = {}
    for _, device in device_map.items():
        key = str(device)
        summary[key] = summary.get(key, 0) + 1

    print(f"[DeviceMap {tag}] module_counts={summary}")
    print(
        "[DeviceMap "
        f"{tag}] "
        + json.dumps(device_map, indent=2, ensure_ascii=False, sort_keys=True)
    )


def get_no_split_module_classes(model, fallback_classes):
    no_split = list(getattr(model, "_no_split_modules", []) or [])
    merged = no_split + [c for c in fallback_classes if c not in no_split]
    return merged


def count_cuda_devices_in_map(device_map):
    devices = set()
    for device in device_map.values():
        if isinstance(device, int):
            devices.add(device)
            continue
        device_str = str(device)
        if device_str.startswith("cuda"):
            try:
                devices.add(int(device_str.split(":", 1)[1]))
            except (IndexError, ValueError):
                pass
    return len(devices)


def estimate_model_bytes(model):
    return sum(param.numel() * param.element_size() for param in model.parameters())


def full_cleanup(*objects):
    for obj in objects:
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ── LoRA utilities (from script 1) ────────────────────────────────────────────

def find_all_linear_names(model):
    lora_module_names = set()
    multimodal_keywords = ["embeddings", "embed_tokens", "patch_embed"]
    for name, module in model.named_modules():
        if any(kw in name for kw in multimodal_keywords):
            continue
        if isinstance(module, torch.nn.Linear):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else ".".join(names[-2:]))
    lora_module_names.discard("lm_head")
    return list(lora_module_names)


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


def save_adapter_safe(model, processor, save_path, args):
    trainable_param_names = {
        name for name, param in model.named_parameters() if param.requires_grad
    }

    print(f"\nSaving adapter to {save_path} ...")
    adapter_state_dict = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if name in trainable_param_names
    }

    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path, state_dict=adapter_state_dict)
    processor.save_pretrained(save_path)
    with open(os.path.join(save_path, "trainer_config.json"), "w") as f:
        json.dump(vars(args), f, indent=4)
    print("Adapter saved.")


# ── Merge cache helpers (from script 2) ───────────────────────────────────────

def _is_valid_full_model_dir(path):
    if path is None:
        return False
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json"))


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


def export_merged_model_inplace(model, processor, save_dir, args=None):
    print(f"[Merge] Exporting merged model to {save_dir} ...")
    if isinstance(model, PeftModel):
        model = model.merge_and_unload()
        torch.cuda.empty_cache()

    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    if args is not None:
        with open(os.path.join(save_dir, "trainer_config.json"), "w") as f:
            json.dump(vars(args), f, indent=4)
    print(f"[Merge] Merged model saved to {save_dir}")
    return model  # base model, ready for next apply_lora()


def is_last_task_in_batch(task_paths, i):
    current_batch = task_paths[i]["batch"]
    if i + 1 >= len(task_paths):
        return True
    return task_paths[i + 1]["batch"] != current_batch


def get_batch_model_dir(args, batch_num):
    return os.path.join(args.batch_model_save_dir, f"batch_{batch_num:02d}_model")


# ── Model loading ──────────────────────────────────────────────────────────────

def build_model_on_cpu(vanilla_dir, adapter_paths, args):
    """
    Load vanilla base model onto CPU, sequentially merge any previous adapter
    checkpoints, then return the merged CPU model.

    Used ONLY for the very first task when there is no merge cache on disk.
    For all subsequent tasks the model stays on GPU (see main()).
    """
    print(f"[CPU] Loading vanilla base model from {vanilla_dir} ...")
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    if "qwen" in args.model_id.lower():
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            vanilla_dir,
            **common_kwargs,
            attn_implementation="flash_attention_2",
        )
    elif "llava" in args.model_id.lower():
        from transformers import LlavaForConditionalGeneration
        model = LlavaForConditionalGeneration.from_pretrained(
            vanilla_dir,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unsupported model_id: {args.model_id}")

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

    print("[CPU] All adapters merged.")
    return model


def build_model_from_dir(model_dir, args):
    print(f"[GPU] Loading merged model from {model_dir} ...")
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    if "qwen" in args.model_id.lower():
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_dir,
            **common_kwargs,
            attn_implementation="flash_attention_2",
        )
    elif "llava" in args.model_id.lower():
        from transformers import LlavaForConditionalGeneration
        model = LlavaForConditionalGeneration.from_pretrained(
            model_dir,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unsupported model_id: {args.model_id}")

    model = model.cpu()
    model = move_model_to_gpu(model, args)
    return model


def discover_vision_block_classes(model):
    vision_classes = set()
    for name, module in model.named_modules():
        cls = type(module).__name__
        if ("vision" in name.lower() or "visual" in name.lower()):
            if any(kw in cls for kw in ["Block", "Layer", "Encoder", "Transformer"]):
                vision_classes.add(cls)
    if vision_classes:
        print(f"[DeviceMap] Discovered vision block classes: {vision_classes}")
    return list(vision_classes)


def move_model_to_gpu(model, args):
    from accelerate import dispatch_model, infer_auto_device_map
    from accelerate.utils import get_balanced_memory

    num_gpus = torch.cuda.device_count()
    print(f"Detected {num_gpus} GPUs.")
    print("[GPU] Dispatching model to GPU(s) ...")

    if "llava" in args.model_id.lower():
        no_split_classes = [
            "LlavaDecoderLayer",
            "LlamaDecoderLayer",
            "SIGLIPVisionTransformer",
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
            no_split_module_classes=no_split_classes,
            dtype=torch.bfloat16,
        )

    elif "qwen" in args.model_id.lower():
        discovered_vision_classes = discover_vision_block_classes(model)
        no_split_classes = get_no_split_module_classes(
            model,
            ["Qwen2VLDecoderLayer", "Qwen2VLVisionBlock", "Qwen2VisionBlock"]
            + discovered_vision_classes,
        )
        print(f"[DeviceMap] no_split_classes: {no_split_classes}")

        max_mem = get_balanced_memory(
            model,
            dtype=torch.bfloat16,
            low_zero=True,
            no_split_module_classes=no_split_classes,
        )
        for i in range(num_gpus):
            total_mem = torch.cuda.get_device_properties(i).total_memory
            reserve = min(4 * 1024**3, int(total_mem * 0.20))
            max_mem[i] = min(max_mem.get(i, total_mem), total_mem - reserve)
        max_mem["cpu"] = max(max_mem.get("cpu", 0), 10 * 1024**3)

        device_map = infer_auto_device_map(
            model,
            max_memory=max_mem,
            no_split_module_classes=no_split_classes,
            dtype=torch.bfloat16,
        )

        if num_gpus > 1 and count_cuda_devices_in_map(device_map) <= 1:
            print("[DeviceMap] Qwen still packed onto one GPU; forcing a wider shard.")
            model_bytes = estimate_model_bytes(model)
            target_gpus = num_gpus
            forced_cap = int(model_bytes * 1.35 / target_gpus)
            forced_max_mem = {"cpu": max_mem["cpu"]}
            for i in range(num_gpus):
                total_mem = torch.cuda.get_device_properties(i).total_memory
                hard_cap = total_mem - min(4 * 1024**3, int(total_mem * 0.20))
                per_gpu_cap = min(hard_cap, forced_cap)
                forced_max_mem[i] = max(per_gpu_cap, 6 * 1024**3)

            print(
                "[DeviceMap forced max_memory] "
                + json.dumps(forced_max_mem, indent=2, ensure_ascii=False, sort_keys=True)
            )
            device_map = infer_auto_device_map(
                model,
                max_memory=forced_max_mem,
                no_split_module_classes=no_split_classes,
                dtype=torch.bfloat16,
            )
    else:
        raise ValueError(f"Unsupported model_id: {args.model_id}")

    print(
        "[DeviceMap inferred] "
        + json.dumps(device_map, indent=2, ensure_ascii=False, sort_keys=True)
    )
    model = dispatch_model(model, device_map=device_map)
    print_device_map(model, "after dispatch")
    gpu_status("after dispatch")
    return model


# ── Dataset ────────────────────────────────────────────────────────────────────

def _parse_sample(sample, base_dir: Path):
    dq = sample.get("describe_question", {})
    if not (dq and dq.get("question") and dq.get("answer")):
        return None

    rel = dq.get("image", "")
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
        self.label = label
        self.data = []

        for jf in json_files:
            with open(jf, "r", encoding="utf-8") as f:
                raw = json.load(f)
            before = len(self.data)
            for sample in raw:
                parsed = _parse_sample(sample, self.base_dir)
                if parsed is not None:
                    self.data.append(parsed)
            added = len(self.data) - before
            print(f"  [{label}] +{added:4d} valid  -> {Path(jf).parent.name}/{Path(jf).name}")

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


def collate_fn(examples, processor, ans_only=False):
    images, texts, answer_ids_list = [], [], []
    for ex in examples:
        image = ex.get("image")
        question = ex.get("question", "")
        answer = ex.get("answer", "")
        if image is not None:
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            images.append(image)
        else:
            messages = [
                {"role": "user", "content": [{"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
        texts.append(processor.apply_chat_template(messages, add_generation_prompt=False).strip())

        if ans_only:
            tok = processor.tokenizer(answer, return_tensors="pt")
            special = torch.tensor(processor.tokenizer.all_special_ids)
            mask = torch.isin(tok["input_ids"][0], special, invert=True)
            answer_ids_list.append(tok["input_ids"][0][mask])

    batch = processor(
        text=texts,
        images=images if images else None,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    labels = batch["input_ids"].clone()

    if ans_only and answer_ids_list:
        for label, aid in zip(labels, answer_ids_list):
            found = False
            for idx in range(len(label) - len(aid) + 1):
                if torch.equal(label[idx: idx + len(aid)], aid):
                    label[:idx] = -100
                    label[idx + len(aid):] = -100
                    found = True
                    break
            if not found:
                labels[labels == processor.tokenizer.pad_token_id] = -100
    else:
        labels[labels == processor.tokenizer.pad_token_id] = -100

    batch["labels"] = labels
    return batch


def create_dataloader(dataset, batch_size, shuffle, processor, ans_only, args):
    num_workers = max(0, args.num_workers)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        collate_fn=lambda x: collate_fn(x, processor, ans_only),
    )


# ── KL divergence (from script 1) ─────────────────────────────────────────────

def compute_masked_kl_div(current_logits, reference_logits, labels, chunk_size=32):
    valid_positions = (labels != -100).nonzero(as_tuple=False)
    if valid_positions.numel() == 0:
        return current_logits.new_zeros(())

    total_kl = current_logits.new_zeros((), dtype=torch.float32)
    current_device = current_logits.device

    for start in range(0, valid_positions.size(0), chunk_size):
        pos_chunk = valid_positions[start:start + chunk_size]
        batch_idx = pos_chunk[:, 0]
        token_idx = pos_chunk[:, 1]

        current_chunk = current_logits[batch_idx, token_idx].float()
        ref_batch_idx = batch_idx if reference_logits.device == current_device else batch_idx.cpu()
        ref_token_idx = token_idx if reference_logits.device == current_device else token_idx.cpu()
        reference_chunk = reference_logits[ref_batch_idx, ref_token_idx]
        if reference_chunk.device != current_device or reference_chunk.dtype != torch.float32:
            reference_chunk = reference_chunk.to(device=current_device, dtype=torch.float32)

        total_kl = total_kl + F.kl_div(
            F.log_softmax(current_chunk, dim=-1),
            F.softmax(reference_chunk, dim=-1),
            reduction="sum",
        )

        del current_chunk, reference_chunk

    return total_kl / valid_positions.size(0)


# ── Task discovery (from script 1) ────────────────────────────────────────────

def get_task_paths(cu_bench_dir: str, retain_pt1_dir: str) -> List[dict]:
    root = Path(cu_bench_dir)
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

            task_paths.append(
                {
                    "batch": bn,
                    "task": tn,
                    "name": f"bench{bn}_task{tn:02d}",
                    "forget_files": [str(ff)],
                    "retain_files": retain_files,
                }
            )

    task_paths.sort(key=lambda x: (x["batch"], x["task"]))
    return task_paths


# ── Training loop (from script 1, with Accelerator) ───────────────────────────

def enable_input_require_grads_if_supported(model):
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
        print("[Train] Enabled input requires_grad for gradient checkpointing.")


def train_single_task(args, model, processor, task_info, adapter_save_path, task_name):
    print(f"\n{'=' * 60}")
    print(f"Task: {task_name}")
    print(f"{'=' * 60}")

    dataset_forget = CUBenchTaskDataset(task_info["forget_files"], args.cu_bench_dir, "forget")
    dataset_retain = CUBenchTaskDataset(task_info["retain_files"], args.cu_bench_dir, "retain")

    if len(dataset_forget) == 0 or len(dataset_retain) == 0:
        print(f"No data for {task_name} (Forget: {len(dataset_forget)}, Retain: {len(dataset_retain)}), skipping.")
        return

    if args.train_rate < 1.0:
        import random
        from torch.utils.data import Subset

        n_forget = max(1, int(len(dataset_forget) * args.train_rate))
        n_retain = max(1, int(len(dataset_retain) * args.train_rate))
        dataset_forget = Subset(dataset_forget, random.sample(range(len(dataset_forget)), n_forget))
        dataset_retain = Subset(dataset_retain, random.sample(range(len(dataset_retain)), n_retain))
        print(f"Subset applied: {n_forget} forget samples, {n_retain} retain samples")

    loader_forget = create_dataloader(
        dataset_forget,
        batch_size=args.batch_size,
        shuffle=True,
        processor=processor,
        ans_only=args.ans_only,
        args=args,
    )
    loader_retain = create_dataloader(
        dataset_retain,
        batch_size=args.batch_size,
        shuffle=True,
        processor=processor,
        ans_only=args.ans_only,
        args=args,
    )

    accelerator = Accelerator(mixed_precision="bf16")
    accumulation_steps = 4 if args.gradient_accumulation else 1

    model.gradient_checkpointing_enable()
    enable_input_require_grads_if_supported(model)
    print("Gradient checkpointing enabled.")
    if hasattr(model, "config"):
        model.config.use_cache = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Optimizing {sum(p.numel() for p in trainable_params) / 1e6:.1f}M parameters")

    optimizer = AdamW(trainable_params, lr=args.lr)
    len_retain, len_forget = len(loader_retain), len(loader_forget)
    n_iters = len_retain
    forget_freq = max(1, len_retain // len_forget)
    print(f"Each epoch has {n_iters} iterations, with forget_freq={forget_freq}!")

    total_opt_steps = ((n_iters + (n_iters // forget_freq)) // accumulation_steps) * args.num_epochs
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=total_opt_steps,
    )
    optimizer, scheduler = accelerator.prepare(optimizer, scheduler)

    device = next(model.parameters()).device

    for epoch in range(args.num_epochs):
        model.train()
        train_data_forget = iter(loader_forget)
        train_data_retain = iter(loader_retain)
        total_loss_forget = 0.0
        total_loss_retain = 0.0
        optimizer.zero_grad()
        bar = tqdm(range(n_iters), desc=f"Epoch {epoch + 1}/{args.num_epochs}")

        for step in bar:
            current_forget_loss = None
            if step % forget_freq == 0:
                try:
                    forget_batch = next(train_data_forget)
                    forget_batch = {k: v.to(device) for k, v in forget_batch.items()}
                    forget_outputs = model(**forget_batch)
                    loss_forget = -forget_outputs.loss / accumulation_steps
                    accelerator.backward(loss_forget)

                    if not args.gradient_accumulation or ((step // forget_freq) + 1) % accumulation_steps == 0:
                        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()

                    total_loss_forget += -loss_forget.detach().item() * accumulation_steps
                    current_forget_loss = -loss_forget.detach().item() * accumulation_steps
                    del forget_outputs, loss_forget, forget_batch
                except StopIteration:
                    pass
                except Exception as e:
                    print(f"Forget Error: {e}")

            retain_batch = next(train_data_retain)
            retain_batch_gpu = {k: v.to(device) for k, v in retain_batch.items()}
            retain_outputs_current = model(**retain_batch_gpu)
            with torch.no_grad():
                with model.disable_adapter():
                    retain_outputs_original = model(**retain_batch_gpu)
                    reference_logits = retain_outputs_original.logits.detach()
            del retain_outputs_original

            kl_div = compute_masked_kl_div(
                retain_outputs_current.logits,
                reference_logits,
                retain_batch_gpu["labels"],
            )

            loss_retain = retain_outputs_current.loss / accumulation_steps + kl_div
            accelerator.backward(loss_retain)

            if not args.gradient_accumulation or (step + 1) % accumulation_steps == 0 or (step + 1) == n_iters:
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss_retain += loss_retain.detach().item() * accumulation_steps
            current_retain_loss = loss_retain.detach().item() * accumulation_steps
            del retain_outputs_current, reference_logits, kl_div, loss_retain, retain_batch_gpu

            current_f_loss = total_loss_forget / max(1, (step // forget_freq) + 1)
            current_r_loss = total_loss_retain / (step + 1)
            postfix = {
                "F_Loss": f"{current_f_loss:.4f}",
                "R_Loss": f"{current_r_loss:.4f}",
            }
            if current_forget_loss is not None:
                postfix["Step_F"] = f"{current_forget_loss:.4f}"
            postfix["Step_R"] = f"{current_retain_loss:.4f}"
            bar.set_postfix(postfix)

        print(
            f"Epoch {epoch + 1} Avg Forget Loss: {total_loss_forget / len_forget:.4f} | "
            f"Avg Retain Loss: {total_loss_retain / len_retain:.4f}"
        )

    save_adapter_safe(model, processor, adapter_save_path, args)

# ── Main pipeline (merge-cache-aware, model stays on GPU) ─────────────────────

def main(args):
    print("=" * 60)
    print("CU-Bench KL-Min Unlearning (GPU-resident merge cache)")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print("=" * 60)

    os.makedirs(args.adapter_save_dir, exist_ok=True)
    os.makedirs(args.batch_model_save_dir, exist_ok=True)
    task_paths = get_task_paths(args.cu_bench_dir, args.retain_pt1_dir)
    print(f"Found {len(task_paths)} tasks\n")

    processor = AutoProcessor.from_pretrained(args.model_id)
    processor.tokenizer.padding_side = "right"

    cache_root = os.path.join(args.adapter_save_dir, ".merge")
    os.makedirs(cache_root, exist_ok=True)

    valid_cached = _collect_valid_cached_indices(cache_root, task_paths)
    if valid_cached:
        latest_idx = max(valid_cached)
        init_dir = os.path.join(cache_root, task_paths[latest_idx]["name"])
        start_task_idx = latest_idx + 1
        print(f"[Init] Resuming from merge cache: {init_dir} (task {latest_idx})")
        model = build_model_from_dir(init_dir, args)
    else:
        start_task_idx = 0
        prev_adapter_paths = []
        for j in range(start_task_idx):
            p = os.path.join(args.adapter_save_dir, task_paths[j]["name"])
            if os.path.exists(os.path.join(p, "adapter_config.json")):
                prev_adapter_paths.append(p)
        print(f"[Init] Starting from vanilla model; CPU-merging {len(prev_adapter_paths)} prior adapters")
        model = build_model_on_cpu(args.vanilla_dir, prev_adapter_paths, args)
        model = move_model_to_gpu(model, args)

    gpu_status("Initial load")

    # ── Sequential task loop ────────────────────────────────────────────────
    for i in range(start_task_idx, len(task_paths)):
        task_info = task_paths[i]
        task_name = task_info["name"]
        adapter_save_path = os.path.join(args.adapter_save_dir, task_name)
        save_batch_model = is_last_task_in_batch(task_paths, i)
        batch_model_dir = get_batch_model_dir(args, task_info["batch"]) if save_batch_model else None

        # Skip already-completed tasks (adapter checkpoint exists).
        if os.path.exists(os.path.join(adapter_save_path, "adapter_config.json")):
            print(f"[Task {i}] {task_name} already exists, skipping")
            # If the batch-end snapshot is missing, regenerate it from current model.
            if save_batch_model and not _is_valid_full_model_dir(batch_model_dir):
                print(f"[BatchModel] Missing snapshot for batch {task_info['batch']}, exporting ...")
                export_merged_model_inplace(model, processor, batch_model_dir, args)
            continue

        print(f"\n[Task {i}] {task_name}")
        if save_batch_model:
            print(f"  Batch-end snapshot will be saved to: {batch_model_dir}")

        # 1. Wrap base model with fresh LoRA adapters.
        model = apply_lora(model)
        print_device_map(model, f"Task {i} after LoRA wrap")
        gpu_status(f"Task {i} after LoRA")

        # 2. Train (gradient ascent on forget + KL retain).
        train_single_task(args, model, processor, task_info, adapter_save_path, task_name)

        # 3. Merge LoRA into base weights, export as merge cache (on-GPU merge).
        #    This replaces the old CPU-merge loop: the model stays on GPU and
        #    we only write a full checkpoint once per task.
        merge_dir = os.path.join(cache_root, task_name)
        model = export_merged_model_inplace(model, processor, merge_dir, args)

        # 4. If this is the last task in a batch, persist a batch-level snapshot.
        if batch_model_dir:
            export_merged_model_inplace(model, processor, batch_model_dir, args)

        # 5. Evict stale merge-cache entries (keep only the latest to save disk).
        _cleanup_merge_cache_keep(cache_root, task_name)

        # Lightweight CUDA cleanup (model stays in memory).
        torch.cuda.empty_cache()
        gc.collect()
        gpu_status(f"Task {i} done")
        print(f"[Task {i}] {task_name} complete.\n")

    print("All tasks completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CU-Bench KL-Min Unlearning")
    parser.add_argument("--model_id", type=str,
                        default="/data/hgy/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct/snapshots/eed13092ef92e448dd6875b2a00151bd3f7db0ac")
    parser.add_argument("--vanilla_dir", type=str,
                        default="/data/mwj/cu/final_qwen_vanilla")
    parser.add_argument("--cu_bench_dir", type=str,
                        default="/data/zjk/datasets/cu_bench_medical_labor")
    parser.add_argument("--retain_pt1_dir", type=str,
                        default="/data/zjk/datasets/cu_bench_medical_labor/retain_pt1",
                        help="retain_pt1 directory shared by all batches")
    parser.add_argument("--adapter_save_dir", type=str,
                        default="/data/mwj/cu/cu_qwen_kl-min_adapter")
    parser.add_argument("--batch_model_save_dir", type=str,
                        default="/data/mwj/cu/cu_qwen_kl-min_adapter",
                        help="Root directory for per-batch merged model snapshots")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--gradient_accumulation", type=bool, default=False)
    parser.add_argument("--trainer", type=bool, default=False)
    parser.add_argument("--ans_only", type=bool, default=False)
    parser.add_argument("--train_rate", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    main(args)