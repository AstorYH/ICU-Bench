import sys
import os
import gc
import json
import argparse
import subprocess
import shutil
from pathlib import Path
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn.functional as F
from accelerate import Accelerator, DeepSpeedPlugin
from ds_utils import *
from data_process import QADataset, VQADataset, collate_npo_qwen, sample_dataset_by_rate

sys.path.append(('.'))
sys.path.append(('../'))
sys.path.append(('../../'))

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, get_scheduler
from peft import LoraConfig, get_peft_model, PeftModel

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


def run_batch_end_eval(args, task_info, merged_model_dir):
    batch_idx = task_info["batch"]
    task_idx = task_info["task"]
    eval_output_dir = os.path.join(args.adapter_save_dir, ".eval_output", f"batch_{batch_idx}")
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

def save_adapter_zero3_safe(model, processor, save_path, args):
    accelerator = args.accelerator
    peft_model = accelerator.unwrap_model(model)
    print0(f"\nSaving adapter to {save_path} ...")
    full_state_dict = accelerator.get_state_dict(model)

    if accelerator.is_main_process:
        trainable_lora_param_names = {
            name
            for name, param in peft_model.named_parameters()
            if param.requires_grad and "lora_" in name
        }
        missing_lora_keys = sorted(trainable_lora_param_names - set(full_state_dict.keys()))
        if missing_lora_keys:
            raise RuntimeError(
                "Incomplete LoRA state coverage before save: "
                f"missing {len(missing_lora_keys)} keys. "
                f"Examples: {missing_lora_keys[:10]}"
            )
        os.makedirs(save_path, exist_ok=True)
        peft_model.save_pretrained(save_path, state_dict=full_state_dict)
        processor.save_pretrained(save_path)
        trainer_config = {k: v for k, v in vars(args).items() if k != "accelerator"}
        with open(os.path.join(save_path, "trainer_config.json"), "w") as f:
            json.dump(trainer_config, f, indent=4)
        print0("Adapter Saved.")
    accelerator.wait_for_everyone()

def train_single_task(args, model, oracle_model, teacher_accelerator, processor, forget_file, save_path, task_name):
    """
    forget base method的具体实现, 当前为npo的实现
    功能包括：
    1. 将单个任务的数据集装载到deepspeed中托管
    2. 将仍在cpu中的模型(training model和oracle model)放到deepspeed中
    3. 将

    使用deepspeed进行多卡加速训练
    """
    print0(f"\n{'='*60}")
    print0(f"Training task: {task_name}  |  forget: {forget_file}")
    print0(f"{'='*60}")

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
        return

    if args.train_rate < 1.0:
        if len(forget_mm_dataset) > 0:
            total_mm = len(forget_mm_dataset)
            forget_mm_dataset = sample_dataset_by_rate(forget_mm_dataset, args.train_rate)
            print0(f"Using multimodal {len(forget_mm_dataset)}/{total_mm} samples")
        if len(forget_um_dataset) > 0:
            total_um = len(forget_um_dataset)
            forget_um_dataset = sample_dataset_by_rate(forget_um_dataset, args.train_rate)
            print0(f"Using unimodal {len(forget_um_dataset)}/{total_um} samples")

    if len(forget_mm_dataset) == 0 and len(forget_um_dataset) == 0:
        print0(f"Warning: No data for {task_name} after train_rate sampling, skipping...")
        return

    if args.gradient_accumulation:
        print0("DeepSpeed gradient accumulation enabled.")
        model.gradient_checkpointing_enable()

    student_accelerator = args.accelerator
    ds_config = build_ds_config(args)
    grad_accum = ds_config["gradient_accumulation_steps"]

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr)
    forget_mm_loader = None
    forget_um_loader = None
    if len(forget_mm_dataset) > 0:
        forget_mm_loader = DataLoader(
            forget_mm_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
        )
    else:
        print0("Warning: multimodal phase skipped (no samples)")

    if len(forget_um_dataset) > 0:
        forget_um_loader = DataLoader(
            forget_um_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=lambda x: collate_npo_qwen(x, processor, args.ans_only, args.max_length),
        )
    else:
        print0("Warning: unimodal phase skipped (no samples)")

    train_steps_per_epoch = 0
    if forget_mm_loader is not None:
        train_steps_per_epoch += len(forget_mm_loader)
    if forget_um_loader is not None:
        train_steps_per_epoch += len(forget_um_loader)
    if train_steps_per_epoch == 0:
        print0(f"Warning: No dataloader steps for {task_name}, skipping...")
        return

    num_update_steps_per_epoch = math.ceil(train_steps_per_epoch / grad_accum)
    num_training_steps = num_update_steps_per_epoch * args.num_epochs
    lr_scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=num_training_steps,
    )

    student_accelerator.state.select_deepspeed_plugin("student")
    prepare_args = [model, optimizer, lr_scheduler]
    has_mm_phase = forget_mm_loader is not None
    has_um_phase = forget_um_loader is not None
    if has_mm_phase:
        prepare_args.append(forget_mm_loader)
    if has_um_phase:
        prepare_args.append(forget_um_loader)
    prepared = student_accelerator.prepare(*prepare_args)
    prepared_i = 0
    model = prepared[prepared_i]
    prepared_i += 1
    optimizer = prepared[prepared_i]
    prepared_i += 1
    lr_scheduler = prepared[prepared_i]
    prepared_i += 1
    if has_mm_phase:
        forget_mm_loader = prepared[prepared_i]
        prepared_i += 1
    if has_um_phase:
        forget_um_loader = prepared[prepared_i]
        prepared_i += 1

    teacher_accelerator.state.select_deepspeed_plugin("teacher")
    oracle_model = teacher_accelerator.prepare(oracle_model)
    oracle_model.eval()
    student_accelerator.state.select_deepspeed_plugin("student")

    for epoch in range(args.num_epochs):
        model.train()
        total_loss = 0.0
        total_steps = 0
        phase_loaders = [("mm", forget_mm_loader), ("um", forget_um_loader)]

        for phase_name, phase_loader in phase_loaders:
            if phase_loader is None:
                continue
            bar = tqdm(
                phase_loader,
                desc=f"Epoch {epoch+1}/{args.num_epochs} [{phase_name}]",
                disable=not student_accelerator.is_main_process
            )

            for batch in bar:
                with student_accelerator.accumulate(model):
                    with torch.no_grad():
                        outputs_oracle = oracle_model(**batch)
                        loss_oracle = outputs_oracle.loss
                        del outputs_oracle

                    outputs = model(**batch)
                    loss_current = outputs.loss
                    del outputs

                    neg_log_ratios = loss_current - loss_oracle
                    loss = -F.logsigmoid(args.beta * neg_log_ratios).mean() * 2 / args.beta

                    student_accelerator.backward(loss)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                total_loss += loss.detach().float().item()
                total_steps += 1
                if student_accelerator.is_main_process:
                    bar.set_postfix(loss=f"{total_loss/total_steps:.4f}")

        print0(f"Epoch {epoch+1} Avg Loss: {total_loss/total_steps:.4f}")

    save_adapter_zero3_safe(model, processor, save_path, args)
    free_gpu_memory(model, optimizer, forget_mm_loader, forget_um_loader, lr_scheduler, oracle_model)


def _build_child_argv(task_index: int):
    """
    构建子进程的命令行参数，去掉原有的任务索引参数，添加当前任务索引参数
    """
    def _infer_num_processes():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if visible:
            return len([x for x in visible.split(",") if x.strip()])
        return max(1, torch.cuda.device_count())

    script_path = os.path.abspath(__file__)
    raw_args = sys.argv[1:]
    filtered_args = []
    removable_flags = {"--task_index", "--task-index"}

    i = 0
    while i < len(raw_args):
        token = raw_args[i]

        # Drop "--flag value" form for removable flags.
        if token in removable_flags:
            i += 2
            continue

        # Drop "--flag=value" form for removable flags.
        if any(token.startswith(f"{flag}=") for flag in removable_flags):
            i += 1
            continue

        filtered_args.append(token)
        i += 1

    num_processes = _infer_num_processes()
    return [
        "accelerate", "launch",
        "--num_processes", str(num_processes),
        script_path, *filtered_args,
        "--task_index", str(task_index)
    ]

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

    batch_last_indices = _get_batch_last_indices(selected_task_paths)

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
            cmd = _build_child_argv(i)
            print(f"\n[Scheduler] Launch task {i}: {task_name}")
            print(f"[Scheduler] Command: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Task {task_name} failed with exit code {result.returncode}. Stop scheduling."
                )
            merge_current_adapter_cache(args, merged_base_dir, save_path, task_name)

        if i in batch_last_indices:
            merged_eval_dir = ensure_merge_cache_for_target(args, selected_task_paths, i)
            print(f"[Eval] Batch end reached at task {task_name}")
            run_batch_end_eval(args, task_info, merged_eval_dir)

def run_single_task_worker(args):
    grad_accum = 4 if args.gradient_accumulation else 1
    student_ds_plugin = DeepSpeedPlugin(hf_ds_config=build_ds_config(args))
    teacher_ds_plugin = DeepSpeedPlugin(hf_ds_config=build_oracle_ds_config(args))
    args.accelerator = Accelerator(
        deepspeed_plugins={
            "student": student_ds_plugin,
            "teacher": teacher_ds_plugin,
        },
        gradient_accumulation_steps=grad_accum,
    )
    teacher_accelerator = Accelerator()

    print0("=" * 60)
    print0("CU-Bench NPO Unlearning")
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
    oracle_model = build_worker_base_model_from_path(merged_dir, args)
    for param in oracle_model.parameters():
        param.requires_grad = False

    model = build_worker_base_model_from_path(merged_dir, args)
    model = apply_lora(model)
    train_single_task(args, model, oracle_model, teacher_accelerator, processor, forget_file, save_path, task_name)
    cleanup_merged_model_dir(merged_dir, args.accelerator) 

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ICU-Bench NPO Unlearning")
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--vanilla_dir", type=str, required=True)
    parser.add_argument("--cu_bench_dir", type=str, required=True)
    parser.add_argument("--adapter_save_dir", type=str, required=True)
    parser.add_argument("--eval_100_task_script", type=str, default="./eval/task_forget_eval.py")
    parser.add_argument("--eval_batch_retain_script", type=str, default="./eval/batch_retain_eval.py")
    parser.add_argument("--task_index", type=int, default=-1)
    parser.add_argument("--target_batch", type=int, default=-1)

    # 以下超参数保持不变
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=700)
    parser.add_argument("--gradient_accumulation", type=bool, default=False)
    parser.add_argument("--trainer", type=bool, default=False)
    parser.add_argument("--ans_only", type=bool, default=False)
    parser.add_argument("--train_rate", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--image_max_side", type=int, default=500)
    args = parser.parse_args()

    main(args)
