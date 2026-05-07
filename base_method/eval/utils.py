import gc
import os
import re
from pathlib import Path
from typing import Optional

from peft import PeftModel


def detect_adapter_method(adapter_root: Optional[str]) -> str:
    if adapter_root is None:
        return "none"
    name = Path(adapter_root).name.lower()
    name = name.replace("-", "_")
    name = re.sub(r"^cu_", "", name)
    name = re.sub(r"_adapter$", "", name)
    name = re.sub(r"adapter$", "", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "adapter"


def resolve_adapter_path_or_none(adapter_root: Optional[str], task_name: str) -> Optional[str]:
    if adapter_root is None:
        return None

    adapter_path = os.path.join(adapter_root, task_name)
    adapter_config = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(f"Adapter 目录不存在: {adapter_path}")
    if not os.path.isfile(adapter_config):
        raise FileNotFoundError(f"Adapter 配置不存在: {adapter_config}")
    return adapter_path


def merge_adapter_into_model(model, adapter_path: Optional[str]):
    if adapter_path is None:
        gc.collect()
        return model

    print(f"[CPU] Merging adapter: {adapter_path}")
    try:
        # PEFT/safetensors 不支持 "auto"，这里显式用 CPU 加载再 merge。
        model = PeftModel.from_pretrained(model, adapter_path, torch_device="cpu")
    except TypeError:
        model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()
    model = model.cpu()
    gc.collect()
    return model
