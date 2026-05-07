"""
部署deepspeed进行分布式训练
"""
import math
import os
import deepspeed
import torch.distributed as dist


def is_dist():
    """
    判断当前是否已进入分布式训练模式
    """
    return dist.is_available() and dist.is_initialized()


def get_rank():
    """
    判断当前的GPU rankid并返回
    """
    return dist.get_rank() if is_dist() else int(os.environ.get("RANK", "0"))


def is_main_process():
    """
    判断是否为主进程
    """
    return get_rank() == 0


def print0(*args, **kwargs):
    """
    只在主进程打印训练信息，避免重复打印
    """
    if is_main_process():
        print(*args, **kwargs)


def build_ds_config(args):
    """
    deepspeed分布式训练config参数设置
    """
    grad_accum = 4 if args.gradient_accumulation else 1
    return {
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": 3,
            # "offload_optimizer": {
            #     "device": "cpu",
            #     "pin_memory": True,
            # },
            # "offload_param": {
            #     "device": "cpu",
            #     "pin_memory": True,
            # },
            "allgather_partitions": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "contiguous_gradients": True,
            "stage3_prefetch_bucket_size": "auto",
            "stage3_param_persistence_threshold": "auto",
            "stage3_gather_16bit_weights_on_model_save": True
        },
        "gradient_accumulation_steps": grad_accum,
        "gradient_clipping": 1.0,
        "train_micro_batch_size_per_gpu": args.batch_size,
        "steps_per_print": 50,
        "wall_clock_breakdown": False,
    }

def build_oracle_ds_config(args):
    return {
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": 3,
            "offload_param": {
                "device": "cpu",
                "pin_memory": True,
            },
            "contiguous_gradients": True,
            "overlap_comm": False
        },
        "train_micro_batch_size_per_gpu": args.batch_size,
        "steps_per_print": 0,
        "wall_clock_breakdown": False,
    }
