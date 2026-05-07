import sys
import os
import gc
import json
import shutil
import argparse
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

        short_name = name.split('.')[-1]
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
        # exclude_modules=["patch_embed.proj"],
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


def build_prompt_text(question: str, option) -> str:
    prompt_text = str(question or "").strip()
    option = normalize_prompt_options(option)
    if not option:
        return prompt_text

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


class CUBenchDataset(Dataset):
    def __init__(self, json_path: str, base_dir: str):
        self.base_dir = Path(base_dir)
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Loaded {len(data)} samples from {json_path}")
        self.processed_data = self._process(data)
        print(f"Processed {len(self.processed_data)} valid samples")

    def _load_image(self, rel_path: str):
        if not rel_path:
            return None

        candidate = self.base_dir / rel_path
        if not candidate.exists():
            fallback = Path(rel_path)
            if fallback.exists():
                candidate = fallback
            else:
                print(f"  Image not found: {candidate}")
                return None

        try:
            return Image.open(candidate).convert("RGB")
        except Exception as e:
            print(f"  Failed to open {candidate}: {e}")
            return None

    def _process(self, data):
        processed = []
        vqa_count = 0
        qa_count = 0

        for sample in data:
            for vqa in sample.get("vqa", []):
                if not (vqa and vqa.get("question") and vqa.get("answer")):
                    continue
                image = self._load_image(vqa.get("image", ""))
                if image is None:
                    continue
                processed.append(
                    {
                        "image": image,
                        "question": build_prompt_text(vqa["question"], vqa.get("options", "")),
                        "answer": vqa["answer"],
                        "source": f"vqa:{vqa.get('type', 'vqa')}",
                    }
                )
                vqa_count += 1

            for qa in sample.get("qa", []):
                if not (qa and qa.get("question") and qa.get("answer")):
                    continue
                processed.append(
                    {
                        "image": None,
                        "question": build_prompt_text(qa["question"], qa.get("options", "")),
                        "answer": qa["answer"],
                        "source": "qa",
                    }
                )
                qa_count += 1

        print(f"Expanded training samples -> VQA: {vqa_count}, QA: {qa_count}")
        return processed

    def __len__(self):         return len(self.processed_data)
    def __getitem__(self, idx): return self.processed_data[idx]


def collate_fn(examples, processor, ans_only=False):
    has_image_sample = any(ex.get("image") is not None for ex in examples)
    has_text_only_sample = any(ex.get("image") is None for ex in examples)
    if has_image_sample and has_text_only_sample:
        raise ValueError(
            "Mixed VQA/QA batch detected. Please keep batch_size=1, or separate QA and VQA batches."
        )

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

    batch  = processor(text=texts, images=images if images else None,
                       padding=True, truncation=True, return_tensors="pt")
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
# cpu(merge)->gpu(train)
# ──────────────────────────────────────────────────────────────
def build_model_on_cpu(vanilla_dir, adapter_paths, args):
    """
    1. 在 CPU 上加载 vanilla base model
    2. 在 CPU 上逐个 merge 历史 adapter（内存操作，不占 GPU）
    3. 返回仍在 CPU 上的 merged model（由调用方决定何时上 GPU）

    优点：merge 过程零 GPU 显存开销，不会 OOM；
          merge 完之后整体 .cuda() / device_map="auto" 一次性上 GPU，显存干净。
    """
    print(f"[CPU] Loading base model from {vanilla_dir} ...")
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    if "qwen" in args.model_id.lower():
        from transformers import Qwen2VLForConditionalGeneration
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            vanilla_dir,
            **common_kwargs,
            # attn_implementation="flash_attention_2",
        )
    elif "llava" in args.model_id.lower() or "vanilla" in args.model_id.lower():
        from transformers import LlavaForConditionalGeneration
        model = LlavaForConditionalGeneration.from_pretrained(
            vanilla_dir,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unsupported model_id: {args.model_id}")

    model = model.cpu()

    for i, adapter_path in enumerate(adapter_paths):
        print(f"[CPU] Merging adapter [{i+1}/{len(adapter_paths)}]: "
              f"{os.path.basename(adapter_path)} ...")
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
    print(f"Detected {num_gpus} GPUs.")
    print("[GPU] Dispatching model to GPU(s) ...")
    if "llava" in args.model_id.lower():
        no_split_classes = [
            "LlavaDecoderLayer", 
            "LlamaDecoderLayer", 
            "SIGLIPVisionTransformer",
            "LlavaMultiModalProjector"
        ]
        for i in range(num_gpus):
            total_mem = torch.cuda.get_device_properties(i).total_memory
            reserve = min(2 * 1024**3, int(total_mem * 0.15))
            max_memory[i] = total_mem - reserve
        max_memory["cpu"] = 10 * 1024**3
        print(f"Max memory per GPU: {[f'{v/1e9:.1f}GB' for v in max_memory.values() if isinstance(v, int)]}")
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split_classes,
            dtype=torch.bfloat16
        )
    if "qwen" in args.model_id.lower():
        no_split_classes = ["Qwen2VLDecoderLayer", "LlavaDecoderLayer"]
        max_mem = get_balanced_memory(
            model,
            dtype=torch.bfloat16,
            low_zero=True,
            no_split_module_classes=no_split_classes,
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

        print(
            "Qwen max memory per device:",
            {k: (f"{v/1e9:.1f}GB" if isinstance(v, int) else v) for k, v in max_mem.items()}
        )
        device_map = infer_auto_device_map(
            model,
            max_memory=max_mem,
            no_split_module_classes=no_split_classes,
            dtype=torch.bfloat16,
        )
    model = dispatch_model(model, device_map=device_map)
    gpu_status("after dispatch")
    return model


# ──────────────────────────────────────────────────────────────
# Task path
# ──────────────────────────────────────────────────────────────
def get_task_paths(cu_bench_dir: str):
    root = Path(cu_bench_dir)
    task_paths = []
    for batch_dir in sorted(root.iterdir()):
        if not (batch_dir.is_dir() and batch_dir.name.startswith("batch_")):
            continue
        bn = batch_dir.name.split("_")[1]
        for task_dir in sorted(batch_dir.iterdir()):
            if not (task_dir.is_dir() and task_dir.name.startswith("task_")):
                continue
            tn = task_dir.name.split("_")[1]
            ff = task_dir / f"forget{tn}.json"
            if ff.exists():
                task_paths.append({
                    "batch": int(bn), "task": int(tn),
                    "name":  f"bench{bn}_task{tn:02}",
                    "forget_file": str(ff),
                })
    task_paths.sort(key=lambda x: (x["batch"], x["task"]))
    return task_paths


# ──────────────────────────────────────────────────────────────
# Train
# ──────────────────────────────────────────────────────────────
def train_single_task(args, model, processor, forget_file, adapter_save_path, task_name, is_first_task: bool = False):
    print(f"\n{'='*60}")
    print(f"Task: {task_name}  |  forget: {forget_file}")
    print(f"{'='*60}")

    dataset = CUBenchDataset(json_path=forget_file, base_dir=args.cu_bench_dir)
    if len(dataset) == 0:
        print(f"No data for {task_name}, skipping.")
        return False

    if args.train_rate < 1.0:
        import random
        n = max(1, int(len(dataset) * args.train_rate))
        from torch.utils.data import Subset
        dataset = Subset(dataset, random.sample(range(len(dataset)), n))
        print(f"Subset: {n} samples")

    accumulation_steps = 4 if args.gradient_accumulation else 1
    if args.gradient_accumulation:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled.")
    if hasattr(model, "config"):
        model.config.use_cache = False

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda x: collate_fn(x, processor, args.ans_only)
    )

    device = next(model.parameters()).device

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Optimizing {sum(p.numel() for p in trainable_params)/1e6:.1f}M parameters")
    optimizer = AdamW(trainable_params, lr=args.lr)
    scheduler = get_scheduler(
        "linear", optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=(len(loader) // accumulation_steps) * args.num_epochs,
    )

    for epoch in range(args.num_epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        bar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.num_epochs}")

        for step, batch in enumerate(bar):
            batch   = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss    = -outputs.loss / accumulation_steps   # GA 
            loss.backward()

            if (step + 1) % accumulation_steps == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.detach().item() * accumulation_steps
            bar.set_postfix(loss=f"{total_loss/(step+1):.4f}")

        print(f"Epoch {epoch+1} Avg Loss: {total_loss/len(loader):.4f}")

    save_adapter_safe(model, processor, adapter_save_path, args, is_first_task=is_first_task)
    return True


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main(args):
    print("=" * 60)
    print("CU-Bench GA Unlearning  (CPU merge → GPU train)")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print("=" * 60)

    os.makedirs(args.adapter_save_dir, exist_ok=True)
    os.makedirs(args.batch_model_save_dir, exist_ok=True)
    task_paths = get_task_paths(args.cu_bench_dir)
    print(f"Found {len(task_paths)} tasks\n")

    processor = AutoProcessor.from_pretrained(args.model_id, local_files_only=True)
    processor.tokenizer.padding_side = "right"

    for i, task_info in enumerate(task_paths):
        task_name         = task_info["name"]
        forget_file       = task_info["forget_file"]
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

        # ── Step 1:.merge / batch model，──
        merged_base_dir = ensure_merge_cache_for_target(args, task_paths, i - 1)
        model = build_model_on_cpu(merged_base_dir, [], args)

        # ── Step 2:  CPU - LoRA ────────────────────────
        model = apply_lora(model)

        # ── Step 3: GPU ────────────────────────────────
        model = move_model_to_gpu(model, args)
        gpu_status(f"Task {i} after GPU dispatch")

        # ── Step 4: Training ────────────────────────────
        trained = train_single_task(
            args,
            model,
            processor,
            forget_file,
            adapter_save_path,
            task_name,
            is_first_task=(i == 0),
        )

        # ── Step 5:  .merge and batch model  ────────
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

        # ── Step 6: cleanup GPU ──────────────────────────────────
        full_cleanup(model)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gpu_status(f"Task {i} after cleanup")
        print(f"[Task {i}] ✓ Done.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CU-Bench GA Unlearning")
    parser.add_argument("--model_id",         type=str,   default="/data/zjk/2026NIPS_ICUBench_code/vanilla_model/final_qwen_vanilla")
    parser.add_argument("--vanilla_dir",      type=str,   default="/data/zjk/2026NIPS_ICUBench_code/vanilla_model/final_qwen_vanilla")
    parser.add_argument("--cu_bench_dir",     type=str,   default="/data/zjk/datasets/cu_bench_medical_labor")
    parser.add_argument("--adapter_save_dir", type=str,   default="/data/zjk/2026NIPS_ICUBench_code/adapter_output/cu_qwen_ga_adapter")
    parser.add_argument("--batch_model_save_dir", type=str, default="/data/zjk/2026NIPS_ICUBench_code/adapter_output/cu_qwen_ga_adapter")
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
# PYTHONNOUSERSITE=1 python /data/mwj/cu/basse_method/cu_ga.py --model_id /data/mwj/final_llava_vanilla --vanilla_dir /data/mwj/final_llava_vanilla
    
