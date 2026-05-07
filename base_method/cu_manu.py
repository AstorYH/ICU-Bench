import sys
import os
import gc
import json
import argparse
import subprocess
import shutil
from pathlib import Path
from typing import Dict
from collections import defaultdict

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from accelerate import Accelerator
from data_process import (
    DescribeTextDataset,
    DescribeVisionDataset,
    QADataset,
    VQADataset,
    collate_manu_llava,
    collate_manu_qwen,
    load_retain_dataset,
    sample_dataset_by_rate,
)

sys.path.append(('.'))
sys.path.append(('../'))
sys.path.append(('../../'))

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# === 当前程序使用python cu_manu.py在单卡模式下能够正常运行，用accelerate launch启动多卡模式会OOM报错 ===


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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class ActivationCollector:
    def __init__(self):
        self.activations = {
            "unimodal": defaultdict(list),
            "multimodal": defaultdict(list),
        }

    def register_hook(self, module, layer_name, device="cuda:0", modality="multimodal"):
        def hook(_module, _inputs, outputs):
            outputs = outputs.detach()
            if layer_name in self.activations[modality] and len(self.activations[modality][layer_name]) > 0:
                max_len = max(tensor.size(1) for tensor in self.activations[modality][layer_name])
            else:
                max_len = outputs.size(1)

            padded_outputs = torch.nn.functional.pad(outputs, (0, 0, 0, max_len - outputs.size(1)))
            padded_outputs = padded_outputs.to(device)
            self.activations[modality][layer_name].append(padded_outputs)

        module.register_forward_hook(hook)

    def clear_activations(self, layer_name=None, modality=None):
        if modality is None:
            for mod in self.activations:
                for layer in self.activations[mod]:
                    self.activations[mod][layer] = []
            self.activations = {
                "unimodal": defaultdict(list),
                "multimodal": defaultdict(list),
            }
        elif layer_name is None:
            for layer in self.activations[modality]:
                self.activations[modality][layer] = []
            self.activations[modality] = defaultdict(list)
        else:
            if layer_name in self.activations[modality]:
                self.activations[modality][layer_name] = []

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_activations(self, layer_name, modality="multimodal"):
        if layer_name in self.activations[modality]:
            target_device = self.activations[modality][layer_name][0].device
            self.activations[modality][layer_name] = [
                tensor.to(target_device) for tensor in self.activations[modality][layer_name]
            ]
            return torch.cat(self.activations[modality][layer_name], dim=0)
        raise KeyError(f"No activations for layer: {layer_name} ({modality})")

    def list_collected_layers(self, modality="multimodal", only_nonempty=False):
        if only_nonempty:
            return [
                layer_name
                for layer_name, activations in self.activations[modality].items()
                if len(activations) > 0
            ]
        return list(self.activations[modality].keys())


def target_last_three(total_layers: int):
    start = max(0, total_layers - 3)
    return list(range(start, total_layers))


def register_feedforward_hooks(model, collector, device, model_type, accelerator):
    unwrapped = accelerator.unwrap_model(model)

    if model_type == "Llava":
        vision_layers = unwrapped.vision_tower.vision_model.encoder.layers
        text_layers = unwrapped.language_model.layers
    elif model_type == "Qwen2VL":
        vision_layers = unwrapped.model.visual.blocks
        text_layers = unwrapped.model.language_model.layers
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    for layer_idx in target_last_three(len(vision_layers)):
        layer = vision_layers[layer_idx]
        collector.register_hook(layer.mlp.fc1, f"vision_fc1_{layer_idx}", device, modality="multimodal")
        collector.register_hook(layer.mlp.fc2, f"vision_fc2_{layer_idx}", device, modality="multimodal")

    for layer_idx in target_last_three(len(text_layers)):
        layer = text_layers[layer_idx]
        collector.register_hook(layer.mlp.gate_proj, f"lang_gate_proj_{layer_idx}", device, modality="unimodal")
        collector.register_hook(layer.mlp.up_proj, f"lang_up_proj_{layer_idx}", device, modality="unimodal")
        collector.register_hook(layer.mlp.down_proj, f"lang_down_proj_{layer_idx}", device, modality="unimodal")


def collect_feedforward_activations(
    model,
    collector,
    dataloader,
    modality,
    model_type,
    accelerator,
    num_batches=None,
    chunk_size=10,
    best_device="cuda:0",
):
    collector.clear_activations()
    model.eval()
    num_batches = len(dataloader) if num_batches is None else num_batches

    aggregated_scores = defaultdict(lambda: defaultdict(list))
    aggregation_device = torch.device(best_device)
    unwrapped = accelerator.unwrap_model(model)

    for chunk_start in range(0, num_batches, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_batches)
        print0(f"Processing chunk {chunk_start + 1} to {chunk_end}...")
        chunk_scores = defaultdict(lambda: defaultdict(list))

        for batch_idx, batch in enumerate(dataloader):
            if batch_idx < chunk_start:
                continue
            if batch_idx >= chunk_end:
                break

            with torch.no_grad():
                if modality == "multimodal":
                    if model_type == "Llava":
                        input_ids, attention_mask, pixel_values, labels = batch
                        inputs = {
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "pixel_values": pixel_values,
                            "labels": labels,
                        }
                    elif model_type == "Qwen2VL":
                        input_ids, attention_mask, pixel_values, image_grid_thw, labels = batch
                        inputs = {
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "pixel_values": pixel_values,
                            "image_grid_thw": image_grid_thw,
                            "labels": labels,
                        }
                    else:
                        raise ValueError(f"Unsupported model_type: {model_type}")
                    unwrapped(**inputs)
                elif modality == "unimodal":
                    input_ids, attention_mask, labels = batch
                    inputs = {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "labels": labels,
                    }
                    unwrapped(**inputs)
                else:
                    raise ValueError(f"Unsupported modality: {modality}")

            for layer_name in collector.list_collected_layers(modality=modality):
                batch_activations = collector.get_activations(layer_name, modality=modality)
                clamped = batch_activations.float().clamp(min=-1e3, max=1e3)
                # 计算神经元级重要性：对 batch 维和 seq 维同时归约，得到 1D [hidden]
                reduce_dims = tuple(range(clamped.dim() - 1))
                chunk_scores["I_abs"][layer_name].append(clamped.abs().mean(dim=reduce_dims))
                chunk_scores["I_freq"][layer_name].append((clamped.abs() > 1e-1).float().mean(dim=reduce_dims))
                # unbiased=False 避免样本极少时 std 出现 NaN
                chunk_scores["I_var"][layer_name].append(clamped.std(dim=reduce_dims, unbiased=False))
                chunk_scores["I_rms"][layer_name].append(torch.sqrt((clamped ** 2).mean(dim=reduce_dims)))
                del batch_activations, clamped

            collector.clear_activations()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for metric, layer_dict in chunk_scores.items():
            for layer_name, scores in layer_dict.items():
                stacked = [score.to(aggregation_device) for score in scores]
                chunk_mean = torch.stack(stacked).mean(dim=0).to(aggregation_device)
                aggregated_scores[metric][layer_name].append(chunk_mean)

        del chunk_scores
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final_scores = defaultdict(dict)
    for metric, layer_dict in aggregated_scores.items():
        for layer_name, chunk_means in layer_dict.items():
            stacked = [score.to(aggregation_device) for score in chunk_means]
            final_scores[metric][layer_name] = torch.stack(stacked).mean(dim=0).to(aggregation_device)

    return final_scores


def allreduce_score_dict_mean(score_dict):
    if not is_dist():
        return score_dict

    world_size = dist.get_world_size()
    for _metric, layer_dict in score_dict.items():
        for layer_name, score in layer_dict.items():
            dist.all_reduce(score, op=dist.ReduceOp.SUM)
            layer_dict[layer_name] = score / world_size
    return score_dict


def compute_combined_scores_incremental(forget_scores, retain_scores, weights=None, epsilon=1e-5):
    if weights is None:
        weights = {"I_abs": 2.0, "I_freq": 0.0, "I_var": 2.0, "I_rms": 2.0}

    combined_scores = {}
    for metric in forget_scores:
        for layer_name in forget_scores[metric]:
            if layer_name not in retain_scores[metric]:
                raise KeyError(f"Layer {layer_name} not found in retain scores for metric {metric}.")

            forget_importance = forget_scores[metric][layer_name]
            retain_importance = retain_scores[metric][layer_name]
            forget_importance = torch.nan_to_num(forget_importance, nan=0.0, posinf=0.0, neginf=0.0)
            retain_importance = torch.nan_to_num(retain_importance, nan=0.0, posinf=0.0, neginf=0.0)

            best_device = forget_importance.device
            forget_importance = forget_importance.to(best_device)
            retain_importance = retain_importance.to(best_device)

            combined_metric_score = weights[metric] * ((forget_importance / (retain_importance + epsilon)) - 1)
            combined_metric_score = torch.nan_to_num(combined_metric_score, nan=0.0, posinf=0.0, neginf=0.0)

            if layer_name not in combined_scores:
                combined_scores[layer_name] = combined_metric_score
            else:
                combined_scores[layer_name] = combined_scores[layer_name].to(combined_metric_score.device)
                combined_scores[layer_name] += combined_metric_score

    return combined_scores


def compute_top_k_pruning_mask(combined_scores_dict, top_k_percent):
    all_scores = torch.cat([torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0).flatten() for scores in combined_scores_dict.values()])
    num_neurons = all_scores.numel()
    k = int((top_k_percent / 100) * num_neurons)
    k = max(k, 1)

    top_k_threshold, _ = torch.topk(all_scores, k, largest=True)
    threshold = top_k_threshold[-1]

    pruning_masks = {}
    for layer_name, scores in combined_scores_dict.items():
        safe_scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        pruning_masks[layer_name] = (safe_scores >= threshold).float()
    return pruning_masks


def apply_mask_to_layer(layer, mask):
    if len(mask.shape) == 1:
        if mask.shape[0] != layer.weight.shape[0]:
            raise ValueError(
                f"Mask length {mask.shape[0]} doesn't match output neurons {layer.weight.shape[0]}"
            )

        expanded_mask = mask.view(-1, 1).expand_as(layer.weight.data)
        layer.weight.data *= (1 - expanded_mask)

        if hasattr(layer, 'bias') and layer.bias is not None:
            layer.bias.data *= (1 - mask)
        return
    raise ValueError(f"Unsupported mask shape: {mask.shape}")


def apply_structural_pruning(model, pruning_masks, model_type):
    applied_masks = {}

    if model_type == "Llava":
        for layer_idx, layer in enumerate(model.vision_tower.vision_model.encoder.layers):
            key = f"vision_fc1_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.fc1.weight.device)
                apply_mask_to_layer(layer.mlp.fc1, mask)
                applied_masks[key] = mask

            key = f"vision_fc2_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.fc2.weight.device)
                apply_mask_to_layer(layer.mlp.fc2, mask)
                applied_masks[key] = mask

        for layer_idx, layer in enumerate(model.language_model.layers):
            key = f"lang_gate_proj_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.gate_proj.weight.device)
                apply_mask_to_layer(layer.mlp.gate_proj, mask)
                applied_masks[key] = mask

            key = f"lang_up_proj_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.up_proj.weight.device)
                apply_mask_to_layer(layer.mlp.up_proj, mask)
                applied_masks[key] = mask

            key = f"lang_down_proj_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.down_proj.weight.device)
                apply_mask_to_layer(layer.mlp.down_proj, mask)
                applied_masks[key] = mask

    elif model_type == "Qwen2VL":
        for layer_idx, layer in enumerate(model.model.visual.blocks):
            key = f"vision_fc1_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.fc1.weight.device)
                apply_mask_to_layer(layer.mlp.fc1, mask)
                applied_masks[key] = mask

            key = f"vision_fc2_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.fc2.weight.device)
                apply_mask_to_layer(layer.mlp.fc2, mask)
                applied_masks[key] = mask

        for layer_idx, layer in enumerate(model.model.language_model.layers):
            key = f"lang_gate_proj_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.gate_proj.weight.device)
                apply_mask_to_layer(layer.mlp.gate_proj, mask)
                applied_masks[key] = mask

            key = f"lang_up_proj_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.up_proj.weight.device)
                apply_mask_to_layer(layer.mlp.up_proj, mask)
                applied_masks[key] = mask

            key = f"lang_down_proj_{layer_idx}"
            if key in pruning_masks:
                mask = pruning_masks[key].to(layer.mlp.down_proj.weight.device)
                apply_mask_to_layer(layer.mlp.down_proj, mask)
                applied_masks[key] = mask
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return applied_masks


def count_pruned_parameters(model, model_type):
    stats_dict = {}
    total_params = 0
    total_pruned = 0

    def count_zeros_and_total(weight_tensor):
        zeros = (weight_tensor == 0).sum().item()
        total = weight_tensor.numel()
        return zeros, total

    if model_type == "Llava":
        vision_layers = model.vision_tower.vision_model.encoder.layers
        text_layers = model.language_model.layers
    elif model_type == "Qwen2VL":
        vision_layers = model.model.visual.blocks
        text_layers = model.model.language_model.layers
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    for layer_idx, layer in enumerate(vision_layers):
        key = f"vision_fc1_{layer_idx}"
        zeros, total = count_zeros_and_total(layer.mlp.fc1.weight)
        stats_dict[key] = {
            "total_params": total,
            "pruned_params": zeros,
            "pruned_percentage": (zeros / total) * 100 if total > 0 else 0,
        }
        total_params += total
        total_pruned += zeros

        key = f"vision_fc2_{layer_idx}"
        zeros, total = count_zeros_and_total(layer.mlp.fc2.weight)
        stats_dict[key] = {
            "total_params": total,
            "pruned_params": zeros,
            "pruned_percentage": (zeros / total) * 100 if total > 0 else 0,
        }
        total_params += total
        total_pruned += zeros

    for layer_idx, layer in enumerate(text_layers):
        key = f"lang_gate_proj_{layer_idx}"
        zeros, total = count_zeros_and_total(layer.mlp.gate_proj.weight)
        stats_dict[key] = {
            "total_params": total,
            "pruned_params": zeros,
            "pruned_percentage": (zeros / total) * 100 if total > 0 else 0,
        }
        total_params += total
        total_pruned += zeros

        key = f"lang_up_proj_{layer_idx}"
        zeros, total = count_zeros_and_total(layer.mlp.up_proj.weight)
        stats_dict[key] = {
            "total_params": total,
            "pruned_params": zeros,
            "pruned_percentage": (zeros / total) * 100 if total > 0 else 0,
        }
        total_params += total
        total_pruned += zeros

        key = f"lang_down_proj_{layer_idx}"
        zeros, total = count_zeros_and_total(layer.mlp.down_proj.weight)
        stats_dict[key] = {
            "total_params": total,
            "pruned_params": zeros,
            "pruned_percentage": (zeros / total) * 100 if total > 0 else 0,
        }
        total_params += total
        total_pruned += zeros

    stats_dict["overall"] = {
        "total_params": total_params,
        "pruned_params": total_pruned,
        "pruned_percentage": (total_pruned / total_params) * 100 if total_params > 0 else 0,
    }
    return stats_dict


def print_pruning_stats(stats_dict):
    print("\nPruning Statistics:")
    print("-" * 80)
    print(f"{'Layer':<30} {'Total Params':<15} {'Pruned Params':<15} {'Pruned %':<10}")
    print("-" * 80)

    for layer_name, stats in stats_dict.items():
        if layer_name != "overall":
            print(
                f"{layer_name:<30} {stats['total_params']:<15} {stats['pruned_params']:<15} {stats['pruned_percentage']:.2f}%"
            )

    print("-" * 80)
    overall = stats_dict["overall"]
    print(
        f"{'Overall':<30} {overall['total_params']:<15} {overall['pruned_params']:<15} {overall['pruned_percentage']:.2f}%"
    )


def save_task_mask(multimodal_mask, unimodal_mask, save_path, args, task_name):
    accelerator = args.accelerator
    if accelerator.is_main_process:
        os.makedirs(save_path, exist_ok=True)
        payload = {
            "multimodal_mask": {k: v.detach().cpu() for k, v in multimodal_mask.items()},
            "unimodal_mask": {k: v.detach().cpu() for k, v in unimodal_mask.items()},
            "meta": {
                "task_name": task_name,
                "model_type": args.model_type,
                "prune_percent": args.prune_percent,
            },
        }
        torch.save(payload, os.path.join(save_path, "task_mask.pt"))

        trainer_config = {k: v for k, v in vars(args).items() if k != "accelerator"}
        with open(os.path.join(save_path, "trainer_config.json"), "w") as f:
            json.dump(trainer_config, f, indent=4)

        print0(f"Saved task mask to {save_path}")

    accelerator.wait_for_everyone()


def load_model_from_path(model_dir, args, device_map="cpu"):
    common_kwargs = dict(
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    if args.model_type == "Llava":
        from transformers import LlavaForConditionalGeneration

        return LlavaForConditionalGeneration.from_pretrained(model_dir, **common_kwargs)
    if args.model_type == "Qwen2VL":
        return Qwen2VLForConditionalGeneration.from_pretrained(model_dir, **common_kwargs)
    raise ValueError(f"Unsupported model_type: {args.model_type}")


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
                task_paths.append(
                    {
                        "batch": int(batch_num),
                        "task": int(task_num),
                        "name": f"bench{batch_num}_task{task_num}",
                        "forget_file": str(forget_file),
                        "batch_dir": str(batch_dir),
                    }
                )

    task_paths.sort(key=lambda x: (x["batch"], x["task"]))
    return task_paths


def apply_saved_mask_bundle(model, mask_payload, model_type):
    if "multimodal_mask" in mask_payload:
        apply_structural_pruning(model, mask_payload["multimodal_mask"], model_type)
    if "unimodal_mask" in mask_payload:
        apply_structural_pruning(model, mask_payload["unimodal_mask"], model_type)


def _save_processor_and_tokenizer(source_dir, target_dir):
    processor = AutoProcessor.from_pretrained(source_dir, local_files_only=True)
    processor.save_pretrained(target_dir)
    processor.tokenizer.save_pretrained(target_dir)


def cleanup_merge_cache_dirs(cache_root, keep_name):
    if not os.path.isdir(cache_root):
        return
    for entry in os.listdir(cache_root):
        full_path = os.path.join(cache_root, entry)
        if not os.path.isdir(full_path):
            continue
        if entry == keep_name:
            continue
        shutil.rmtree(full_path, ignore_errors=True)


def ensure_scheduler_merge_cache(args, task_paths, task_index):
    if task_index == 0:
        return
    ensure_merge_cache_for_target(args, task_paths, task_index - 1)


def ensure_merge_cache_for_target(args, task_paths, target_idx):
    cache_root = os.path.join(args.adapter_save_dir, ".merge")
    target_name = task_paths[target_idx]["name"]
    target_dir = os.path.join(cache_root, target_name)
    if os.path.exists(os.path.join(target_dir, "config.json")):
        cleanup_merge_cache_dirs(cache_root, target_name)
        return target_dir

    cached_idx = -1
    for idx in range(target_idx - 1, -1, -1):
        cached_name = task_paths[idx]["name"]
        cached_dir = os.path.join(cache_root, cached_name)
        if os.path.exists(os.path.join(cached_dir, "config.json")):
            cached_idx = idx
            break

    if cached_idx >= 0:
        base_dir = os.path.join(cache_root, task_paths[cached_idx]["name"])
        start_idx = cached_idx + 1
    else:
        base_dir = args.vanilla_dir
        start_idx = 0

    model = load_model_from_path(base_dir, args, device_map="cpu")
    for j in range(start_idx, target_idx + 1):
        prev_name = task_paths[j]["name"]
        prev_mask_path = os.path.join(args.adapter_save_dir, prev_name, "task_mask.pt")
        mask_payload = torch.load(prev_mask_path, map_location="cpu")
        apply_saved_mask_bundle(model, mask_payload, args.model_type)

    os.makedirs(cache_root, exist_ok=True)
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir, ignore_errors=True)
    model.save_pretrained(target_dir)
    _save_processor_and_tokenizer(args.vanilla_dir, target_dir)
    del model
    gc.collect()
    cleanup_merge_cache_dirs(cache_root, target_name)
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
            args.manu_eval_script,
            "--base_model", merged_model_dir,
            "--data_dir", args.cu_bench_dir,
            "--batch_idx", str(batch_idx),
            "--task_idx", str(task_idx),
            "--eval_type", "all",
            "--merge_mode", "reload",
            "--dataset_scope", "forget",
            "--output", eval_output_dir,
            "--multi_gpu",
        ],
        [
            sys.executable,
            args.manu_eval_script,
            "--base_model", merged_model_dir,
            "--data_dir", args.cu_bench_dir,
            "--batch_idx", str(batch_idx),
            "--task_idx", str(task_idx),
            "--eval_type", "all",
            "--merge_mode", "reload",
            "--dataset_scope", "retain",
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


def prepare_merged_model_once(args, task_paths, task_index, task_name):
    accelerator = args.accelerator
    cache_root = os.path.join(args.adapter_save_dir, ".merge")
    merged_dir = args.vanilla_dir if task_index == 0 else os.path.join(cache_root, task_paths[task_index - 1]["name"])

    if accelerator.is_main_process:
        print0(f"\n[Task {task_index}] {task_name}")
        if task_index > 0:
            target_prev = task_index - 1
            cached_idx = -1
            for idx in range(target_prev, -1, -1):
                cached_dir = os.path.join(cache_root, task_paths[idx]["name"])
                if os.path.exists(os.path.join(cached_dir, "config.json")):
                    cached_idx = idx
                    break

            if cached_idx >= 0:
                base_dir = os.path.join(cache_root, task_paths[cached_idx]["name"])
                start_idx = cached_idx + 1
                print0(f"[Merge] Reusing cache: {task_paths[cached_idx]['name']}")
            else:
                base_dir = args.vanilla_dir
                start_idx = 0
                print0("[Merge] No cache found. Rebuild from vanilla with history masks.")

            if start_idx > target_prev:
                merged_dir = base_dir
                cleanup_merge_cache_dirs(cache_root, task_paths[target_prev]["name"])
                print0(f"[Merge] Cache already up-to-date for task_index={task_index}.")
            else:
                model = load_model_from_path(base_dir, args, device_map="cpu")
                for j in range(start_idx, target_prev + 1):
                    prev_name = task_paths[j]["name"]
                    prev_mask_path = os.path.join(args.adapter_save_dir, prev_name, "task_mask.pt")
                    print0(f"[Merge] Applying history mask: {prev_name}")
                    mask_payload = torch.load(prev_mask_path, map_location="cpu")
                    apply_saved_mask_bundle(model, mask_payload, args.model_type)

                merged_dir = os.path.join(cache_root, task_paths[target_prev]["name"])
                if os.path.exists(merged_dir):
                    shutil.rmtree(merged_dir, ignore_errors=True)
                os.makedirs(cache_root, exist_ok=True)
                model.save_pretrained(merged_dir)
                _save_processor_and_tokenizer(args.vanilla_dir, merged_dir)
                cleanup_merge_cache_dirs(cache_root, task_paths[target_prev]["name"])
                del model
                gc.collect()
                print0(f"[Merge] Cache exported: {merged_dir}")

        print0(f"[Task {task_index}] Use merged base: {merged_dir}")

    accelerator.wait_for_everyone()
    if not accelerator.is_main_process and task_index > 0:
        merged_dir = os.path.join(cache_root, task_paths[task_index - 1]["name"])
    return merged_dir


def cleanup_merged_model_dir(merged_dir, accelerator):
    accelerator.wait_for_everyone()
    

def build_dataloaders(args, processor, forget_file, batch_dir):
    if args.data_mode == "qa_vqa":
        forget_mm_dataset = VQADataset(
            json_path=forget_file,
            base_dir=args.cu_bench_dir,
            image_max_side=args.image_max_side,
        )
        forget_um_dataset = QADataset(json_path=forget_file, base_dir=args.cu_bench_dir)
    elif args.data_mode == "describe":
        forget_mm_dataset = DescribeVisionDataset(
            json_path=forget_file,
            base_dir=args.cu_bench_dir,
            image_max_side=args.image_max_side,
        )
        forget_um_dataset = DescribeTextDataset(json_path=forget_file, base_dir=args.cu_bench_dir)
    else:
        raise ValueError(f"Unsupported data_mode: {args.data_mode}")

    retain_mm_dataset = load_retain_dataset(
        cu_bench_dir=args.cu_bench_dir,
        batch_dir=batch_dir,
        modality="multimodal",
        image_max_side=args.image_max_side,
        train_rate=args.train_rate,
        data_mode=args.data_mode,
    )
    retain_um_dataset = load_retain_dataset(
        cu_bench_dir=args.cu_bench_dir,
        batch_dir=batch_dir,
        modality="unimodal",
        image_max_side=args.image_max_side,
        train_rate=args.train_rate,
        data_mode=args.data_mode,
    )

    forget_mm_dataset = sample_dataset_by_rate(forget_mm_dataset, args.train_rate)
    forget_um_dataset = sample_dataset_by_rate(forget_um_dataset, args.train_rate)

    if args.model_type == "Llava":
        mm_collator = lambda x: collate_manu_llava(x, processor, args.max_length, "multimodal")
        um_collator = lambda x: collate_manu_llava(x, processor, args.max_length, "unimodal")
    elif args.model_type == "Qwen2VL":
        mm_collator = lambda x: collate_manu_qwen(x, processor, args.max_length, "multimodal")
        um_collator = lambda x: collate_manu_qwen(x, processor, args.max_length, "unimodal")
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    forget_mm_loader = DataLoader(forget_mm_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=mm_collator)
    forget_um_loader = DataLoader(forget_um_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=um_collator)
    retain_mm_loader = DataLoader(retain_mm_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=mm_collator)
    retain_um_loader = DataLoader(retain_um_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=um_collator)

    return forget_mm_loader, forget_um_loader, retain_mm_loader, retain_um_loader


def train_single_task(args, model, processor, forget_file, batch_dir, save_path, task_name):
    print0(f"\n{'=' * 60}")
    print0(f"Training task: {task_name} | forget: {forget_file}")
    print0(f"{'=' * 60}")

    accelerator = args.accelerator

    # 阶段2：构建 forget/retain 四路数据并接入分布式封装
    forget_mm_loader, forget_um_loader, retain_mm_loader, retain_um_loader = build_dataloaders(
        args, processor, forget_file, batch_dir
    )
    model, forget_mm_loader, forget_um_loader, retain_mm_loader, retain_um_loader = accelerator.prepare(
        model,
        forget_mm_loader,
        forget_um_loader,
        retain_mm_loader,
        retain_um_loader,
    )

    unwrapped_model = accelerator.unwrap_model(model)
    initial_stats = count_pruned_parameters(unwrapped_model, args.model_type)
    if accelerator.is_main_process:
        print("Before pruning:")
        print_pruning_stats(initial_stats)

    total_batches_forget_mm = len(forget_mm_loader)
    total_batches_forget_um = len(forget_um_loader)

    # 阶段3：注册 hook 并收集 forget/retain 的多模态与单模态激活
    collector = ActivationCollector()
    collect_device = str(accelerator.device)
    register_feedforward_hooks(model, collector, collect_device, args.model_type, accelerator)

    forget_multimodal_scores = collect_feedforward_activations(
        model,
        collector,
        forget_mm_loader,
        modality="multimodal",
        model_type=args.model_type,
        accelerator=accelerator,
        best_device=collect_device,
    )
    collector.clear_activations()

    forget_unimodal_scores = collect_feedforward_activations(
        model,
        collector,
        forget_um_loader,
        modality="unimodal",
        model_type=args.model_type,
        accelerator=accelerator,
        best_device=collect_device,
    )
    collector.clear_activations()

    retain_multimodal_scores = collect_feedforward_activations(
        model,
        collector,
        retain_mm_loader,
        modality="multimodal",
        model_type=args.model_type,
        accelerator=accelerator,
        num_batches=total_batches_forget_mm,
        best_device=collect_device,
    )
    collector.clear_activations()

    retain_unimodal_scores = collect_feedforward_activations(
        model,
        collector,
        retain_um_loader,
        modality="unimodal",
        model_type=args.model_type,
        accelerator=accelerator,
        num_batches=total_batches_forget_um,
        best_device=collect_device,
    )
    collector.clear_activations()

    # 阶段4：跨 rank 归约分数，计算综合分数并生成 top-k 剪枝 mask
    forget_multimodal_scores = allreduce_score_dict_mean(forget_multimodal_scores)
    forget_unimodal_scores = allreduce_score_dict_mean(forget_unimodal_scores)
    retain_multimodal_scores = allreduce_score_dict_mean(retain_multimodal_scores)
    retain_unimodal_scores = allreduce_score_dict_mean(retain_unimodal_scores)

    final_multimodal_scores = compute_combined_scores_incremental(forget_multimodal_scores, retain_multimodal_scores)
    final_unimodal_scores = compute_combined_scores_incremental(forget_unimodal_scores, retain_unimodal_scores)

    multimodal_mask = compute_top_k_pruning_mask(final_multimodal_scores, args.prune_percent)
    unimodal_mask = compute_top_k_pruning_mask(final_unimodal_scores, args.prune_percent)

    # 阶段5：应用剪枝、统计剪枝结果并保存 task 级 mask
    apply_structural_pruning(unwrapped_model, multimodal_mask, args.model_type)
    apply_structural_pruning(unwrapped_model, unimodal_mask, args.model_type)

    final_stats = count_pruned_parameters(unwrapped_model, args.model_type)
    if accelerator.is_main_process:
        print("After pruning:")
        print_pruning_stats(final_stats)

    save_task_mask(multimodal_mask, unimodal_mask, save_path, args, task_name)

    # 阶段6：释放显存与中间对象，准备下一个 task
    free_gpu_memory(
        forget_multimodal_scores,
        forget_unimodal_scores,
        retain_multimodal_scores,
        retain_unimodal_scores,
        final_multimodal_scores,
        final_unimodal_scores,
        multimodal_mask,
        unimodal_mask,
        collector,
        model,
        forget_mm_loader,
        forget_um_loader,
        retain_mm_loader,
        retain_um_loader,
    )


def build_child_argv(task_index: int, args):
    script_path = os.path.abspath(__file__)
    raw_args = sys.argv[1:]
    filtered_args = []
    removable_flags = {
        "--task_index",
        "--task-index",
        "--worker_launch",
        "--worker_num_processes",
    }

    i = 0
    while i < len(raw_args):
        token = raw_args[i]

        if token in removable_flags:
            i += 2
            continue

        if any(token.startswith(f"{flag}=") for flag in removable_flags):
            i += 1
            continue

        filtered_args.append(token)
        i += 1

    if args.worker_launch == "python":
        return [sys.executable, script_path, *filtered_args, "--task_index", str(task_index)]
    if args.worker_launch == "accelerate":
        return [
            "accelerate",
            "launch",
            "--num_processes",
            str(args.worker_num_processes),
            script_path,
            *filtered_args,
            "--task_index",
            str(task_index),
        ]
    raise ValueError(f"Unsupported worker_launch: {args.worker_launch}")


def run_scheduler(args):
    os.makedirs(args.adapter_save_dir, exist_ok=True)
    task_paths = get_task_paths(args.cu_bench_dir)
    print(f"Found {len(task_paths)} tasks")
    batch_last_indices = _get_batch_last_indices(task_paths)

    for i, task_info in enumerate(task_paths):
        task_name = task_info["name"]
        save_path = os.path.join(args.adapter_save_dir, task_name)
        done_file = os.path.join(save_path, "task_mask.pt")
        if os.path.exists(done_file):
            print(f"\nSkipping {task_name} — task mask already exists")
        else:
            # 预先在 scheduler（单进程）中完成 merge cache，降低子进程中的内存峰值
            ensure_scheduler_merge_cache(args, task_paths, i)

            cmd = build_child_argv(i, args)
            print(f"\n[Scheduler] Launch task {i}: {task_name}")
            print(f"[Scheduler] Command: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                raise RuntimeError(f"Task {task_name} failed with exit code {result.returncode}. Stop scheduling.")

        if i in batch_last_indices:
            batch_idx = task_info["batch"]
            eval_output_dir = _get_batch_eval_output_dir(args, batch_idx)
            if _has_existing_batch_eval_output(args, batch_idx):
                print(
                    f"[Eval] Skip batch_{batch_idx} — eval output already exists and is non-empty: "
                    f"{eval_output_dir}"
                )
                continue
            merged_eval_dir = ensure_merge_cache_for_target(args, task_paths, i)
            print(f"[Eval] Batch end reached at task {task_name}")
            run_batch_end_eval(args, task_info, merged_eval_dir)


def run_single_task_worker(args):
    args.accelerator = Accelerator()

    print0("=" * 60)
    print0("CU-Bench MANU Unlearning")
    for k, v in vars(args).items():
        print0(f"  {k}: {v}")
    print0("=" * 60)

    os.makedirs(args.adapter_save_dir, exist_ok=True)
    task_paths = get_task_paths(args.cu_bench_dir)
    print0(f"Found {len(task_paths)} tasks")

    if not (0 <= args.task_index < len(task_paths)):
        raise ValueError(f"Invalid task_index={args.task_index}, expected [0, {len(task_paths) - 1}]")

    # 阶段1：worker 启动后准备模型与数据入口（processor、历史 mask merge、基座模型）
    processor = AutoProcessor.from_pretrained(args.model_id)
    processor.tokenizer.padding_side = "right"

    i = args.task_index
    task_info = task_paths[i]
    task_name = task_info["name"]
    forget_file = task_info["forget_file"]
    batch_dir = task_info["batch_dir"]
    save_path = os.path.join(args.adapter_save_dir, task_name)

    done_file = os.path.join(save_path, "task_mask.pt")
    if os.path.exists(done_file):
        print0(f"\nSkipping {task_name} — task mask already exists")
        return

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print0(
            f"\n[Task {i}] GPU before load: "
            f"{torch.cuda.memory_allocated() / 1e9:.2f}GB alloc / "
            f"{torch.cuda.memory_reserved() / 1e9:.2f}GB reserved"
        )

    merged_dir = prepare_merged_model_once(args, task_paths, i, task_name)
    model = load_model_from_path(merged_dir, args, device_map="cpu")

    train_single_task(
        args=args,
        model=model,
        processor=processor,
        forget_file=forget_file,
        batch_dir=batch_dir,
        save_path=save_path,
        task_name=task_name,
    )

    cleanup_merged_model_dir(merged_dir, args.accelerator)

    if torch.cuda.is_available():
        print0(
            f"[Task {i}] Done. GPU after cleanup: "
            f"{torch.cuda.memory_allocated() / 1e9:.2f}GB alloc / "
            f"{torch.cuda.memory_reserved() / 1e9:.2f}GB reserved"
        )


def normalize_model_type(model_type: str) -> str:
    x = model_type.lower()
    if x == "llava":
        return "Llava"
    if x in {"qwen2vl", "qwen2-vl"}:
        return "Qwen2VL"
    raise ValueError(f"Unsupported model_type: {model_type}")


def main(args):
    if args.task_index == -1 and args.worker_launch == "accelerate" and args.worker_num_processes > 1:
        print(
            f"[Warning] scheduler will launch {args.worker_num_processes} processes per task. "
            f"This can significantly increase VRAM usage and may cause OOM."
        )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.task_index == -1:
        if is_dist() or world_size > 1:
            raise RuntimeError(
                "Scheduler mode (task_index == -1) must not run under distributed launcher. Use plain python for scheduler mode."
            )
        run_scheduler(args)
        return

    run_single_task_worker(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ICU-Bench MANU Unlearning")
    parser.add_argument(
        "--model_id",
        type=str,
        required=True,
    )
    parser.add_argument("--vanilla_dir", type=str, required=True)
    parser.add_argument("--cu_bench_dir", type=str, required=True)
    parser.add_argument("--adapter_save_dir", type=str, required=True)
    parser.add_argument(
        "--manu_eval_script",
        type=str,
        default="./eval/manu_eval.py",
    )
    parser.add_argument("--task_index", type=int, default=-1)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=800)
    parser.add_argument("--gradient_accumulation", type=bool, default=False)
    parser.add_argument("--trainer", type=bool, default=False)
    parser.add_argument("--ans_only", type=bool, default=False)
    parser.add_argument("--train_rate", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--image_max_side", type=int, default=700)
    parser.add_argument("--data_mode", type=str, default="qa_vqa", choices=["qa_vqa", "describe"])

    parser.add_argument("--model_type", type=str, default="Qwen2VL", choices=["Llava", "Qwen2VL"])
    parser.add_argument("--prune_percent", type=float, default=2.0)
    parser.add_argument("--worker_launch", type=str, default="python", choices=["python", "accelerate"])
    parser.add_argument("--worker_num_processes", type=int, default=1)
    args = parser.parse_args()
    args.model_type = normalize_model_type(args.model_type)

    main(args)
