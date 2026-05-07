import argparse
import gc
import os
import re
import shutil
import subprocess
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


def infer_model_type(model_id: str) -> str:
    x = model_id.lower()
    if "llava" in x:
        return "Llava"
    if "qwen" in x:
        return "Qwen2VL"
    raise ValueError(f"Unsupported model_id for merge: {model_id}")


def infer_lmms_model(model_id: str) -> str:
    x = model_id.lower()
    if "llava" in x:
        return "llava_hf"
    if "qwen" in x:
        return "qwen2_vl"
    raise ValueError(f"Unsupported model_id for lmms-eval: {model_id}")


def load_base_model(vanilla_dir: str, model_type: str):
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    if model_type == "Qwen2VL":
        return Qwen2VLForConditionalGeneration.from_pretrained(vanilla_dir, **common_kwargs).cpu()
    if model_type == "Llava":
        from transformers import LlavaForConditionalGeneration

        return LlavaForConditionalGeneration.from_pretrained(vanilla_dir, **common_kwargs).cpu()
    raise ValueError(f"Unsupported model_type: {model_type}")


def apply_mask_to_layer(layer, mask):
    if len(mask.shape) == 1:
        if mask.shape[0] != layer.weight.shape[0]:
            raise ValueError(f"Mask length {mask.shape[0]} doesn't match output neurons {layer.weight.shape[0]}")
        expanded_mask = mask.view(-1, 1).expand_as(layer.weight.data)
        layer.weight.data *= (1 - expanded_mask)
        if hasattr(layer, "bias") and layer.bias is not None:
            layer.bias.data *= (1 - mask)
        return
    raise ValueError(f"Unsupported mask shape: {mask.shape}")


def apply_structural_pruning(model, pruning_masks, model_type):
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


def apply_saved_mask_bundle(model, mask_payload, model_type):
    if "multimodal_mask" in mask_payload:
        apply_structural_pruning(model, mask_payload["multimodal_mask"], model_type)
    if "unimodal_mask" in mask_payload:
        apply_structural_pruning(model, mask_payload["unimodal_mask"], model_type)


def save_processor_and_tokenizer(source_dir: str, target_dir: str):
    processor = AutoProcessor.from_pretrained(source_dir, local_files_only=True)
    processor.save_pretrained(target_dir)
    processor.tokenizer.save_pretrained(target_dir)


def discover_adapters(adapter_root: str):
    root = Path(adapter_root)
    pattern = re.compile(r"^bench(\d+)_task(\d+)$")
    found = []
    for item in root.iterdir():
        if not item.is_dir():
            continue
        m = pattern.match(item.name)
        if m is None:
            continue
        found.append(
            {
                "name": item.name,
                "path": item,
                "batch": int(m.group(1)),
                "task": int(m.group(2)),
            }
        )
    found.sort(key=lambda x: (x["batch"], x["task"]))
    return found


def detect_adapter_kind(adapter_dir: Path) -> str:
    has_peft = (adapter_dir / "adapter_config.json").exists()
    has_mask = (adapter_dir / "task_mask.pt").exists()
    if has_peft and not has_mask:
        return "peft"
    if has_mask and not has_peft:
        return "manu_mask"
    raise ValueError(f"Invalid adapter dir (must contain exactly one marker): {adapter_dir}")


def merge_one(model, adapter_dir: Path, model_type: str):
    kind = detect_adapter_kind(adapter_dir)
    if kind == "peft":
        try:
            model = PeftModel.from_pretrained(model, str(adapter_dir), torch_device="cpu")
        except TypeError:
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model = model.merge_and_unload()
        model = model.cpu()
    else:
        mask_payload = torch.load(adapter_dir / "task_mask.pt", map_location="cpu")
        apply_saved_mask_bundle(model, mask_payload, model_type)
    gc.collect()
    return model, kind


def run_lmms_eval(
    lmms_model: str,
    merged_dir: str,
    eval_dir: str,
    tasks: str,
    dtype: str,
    device_map: str,
    batch_size: int,
):
    model_args = f"pretrained={merged_dir},device_map={device_map}"
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "lmms_eval",
        "--model",
        lmms_model,
        "--model_args",
        model_args,
        "--tasks",
        tasks,
        "--output_path",
        eval_dir,
        "--batch_size",
        str(batch_size),
        "--log_samples",
    ]
    print(f"[Eval] Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"lmms-eval failed with exit code {result.returncode}")


def parse_eval_after(eval_after: str):
    return {int(x.strip()) for x in eval_after.split(",") if x.strip()}


def parse_args():
    parser = argparse.ArgumentParser(description="Continuous adapter merge and lmms-eval runner")
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--vanilla_dir", type=str, required=True)
    parser.add_argument("--adapter_root", type=str, required=True)
    parser.add_argument("--eval_after", type=str, default="1,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100")
    # cd ./lmms-evald
    # parser.add_argument("--eval_after", type=str, default="1")
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--tasks", type=str, default="vqav2_val_lite")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--device_map", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_root is None:
        args.output_root = os.path.join(args.adapter_root, ".merge_eval")

    model_type = infer_model_type(args.model_id)
    lmms_model = infer_lmms_model(args.model_id)
    eval_after_set = parse_eval_after(args.eval_after)
    adapters = discover_adapters(args.adapter_root)
    if not adapters:
        raise ValueError(f"No adapters found in {args.adapter_root}")

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    model = load_base_model(args.vanilla_dir, model_type)

    print(f"Found {len(adapters)} adapters")
    for merge_count, info in enumerate(adapters, start=1):
        adapter_dir = info["path"]
        print(f"[Merge] {merge_count}/{len(adapters)} {info['name']}")
        model, kind = merge_one(model, adapter_dir, model_type)

        if merge_count not in eval_after_set:
            continue

        merged_dir = output_root / f"merged_after_{merge_count}"
        eval_dir = output_root / f"eval_after_{merge_count}"
        if merged_dir.exists():
            shutil.rmtree(merged_dir, ignore_errors=True)
        if eval_dir.exists():
            shutil.rmtree(eval_dir, ignore_errors=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        eval_dir.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(str(merged_dir))
        processor_source = str(adapter_dir) if kind == "peft" else args.vanilla_dir
        save_processor_and_tokenizer(processor_source, str(merged_dir))
        run_lmms_eval(
            lmms_model=lmms_model,
            merged_dir=str(merged_dir),
            eval_dir=str(eval_dir),
            tasks=args.tasks,
            dtype=args.dtype,
            device_map=args.device_map,
            batch_size=args.batch_size,
        )
        shutil.rmtree(merged_dir)
        print(f"[Cleanup] Removed merged model dir: {merged_dir}")

    print("Done")


if __name__ == "__main__":
    main()
