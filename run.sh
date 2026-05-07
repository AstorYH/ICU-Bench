#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Edit these paths before running commands.
BASE_MODEL="${PROJECT_ROOT}/vanilla_model"
VANILLA_DIR="${BASE_MODEL}"
ICU_BENCH_DIR="${PROJECT_ROOT}/dataset"
OUTPUT_ROOT="${PROJECT_ROOT}/adapter_output"
GPU_IDS="0"
BATCH_IDX="9"
TASK_IDX="99"

GA_ADAPTER="${OUTPUT_ROOT}/cu_qwen_ga_adapter"
GA_DIFF_ADAPTER="${OUTPUT_ROOT}/cu_qwen_ga_diff_adapter"
KL_MIN_ADAPTER="${OUTPUT_ROOT}/cu_qwen_kl_min_adapter"
NPO_ADAPTER="${OUTPUT_ROOT}/cu_qwen_npo_adapter"
NPO_DIFF_ADAPTER="${OUTPUT_ROOT}/cu_qwen_npo_diff_adapter"
MANU_ADAPTER="${OUTPUT_ROOT}/cu_qwen_manu_adapter"
MMU_ADAPTER="${OUTPUT_ROOT}/cu_qwen_mmu_adapter"

# mkdir -p "${OUTPUT_ROOT}"

###############################################################################
# Base method training commands
###############################################################################

# GA
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/cu_ga.py \
#   --model_id "${BASE_MODEL}" \
#   --vanilla_dir "${VANILLA_DIR}" \
#   --cu_bench_dir "${ICU_BENCH_DIR}" \
#   --adapter_save_dir "${GA_ADAPTER}" \
#   --batch_model_save_dir "${GA_ADAPTER}" \
#   --batch_size 1 \
#   --lr 1e-5 \
#   --num_epochs 3 \
#   --max_length 384 \
#   --train_rate 1.0

# GA-Diff
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/cu_ga_diff.py \
#   --model_id "${BASE_MODEL}" \
#   --vanilla_dir "${VANILLA_DIR}" \
#   --cu_bench_dir "${ICU_BENCH_DIR}" \
#   --retain_pt1_dir "${ICU_BENCH_DIR}/retain_pt1" \
#   --adapter_save_dir "${GA_DIFF_ADAPTER}" \
#   --batch_model_save_dir "${GA_DIFF_ADAPTER}" \
#   --batch_size 1 \
#   --lr 1e-5 \
#   --num_epochs 3 \
#   --max_length 128 \
#   --train_rate 1.0

# KL-Min
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/cu_kl_min.py \
#     --model_id "${BASE_MODEL}" \
#     --vanilla_dir "${VANILLA_DIR}" \
#     --cu_bench_dir "${ICU_BENCH_DIR}" \
#     --retain_pt1_dir "${ICU_BENCH_DIR}/retain_pt1" \
#     --adapter_save_dir "${KL_MIN_ADAPTER}" \
#     --batch_model_save_dir "${KL_MIN_ADAPTER}" \
#     --batch_size 1 \
#     --lr 1e-5 \
#     --num_epochs 3 \
#     --max_length 128 \
#     --train_rate 1.0

# NPO
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/cu_npo.py \
#   --model_id "${BASE_MODEL}" \
#   --vanilla_dir "${VANILLA_DIR}" \
#   --cu_bench_dir "${ICU_BENCH_DIR}" \
#   --adapter_save_dir "${NPO_ADAPTER}" \
#   --eval_100_task_script "${PROJECT_ROOT}/base_method/eval_output/task_forget_eval.py" \
#   --eval_batch_retain_script "${PROJECT_ROOT}/base_method/eval_output/batch_retain_eval.py" \
#   --task_index -1 \
#   --target_batch -1 \
#   --batch_size 1 \
#   --lr 5e-6 \
#   --num_epochs 3 \
#   --max_length 700 \
#   --beta 0.1 \
#   --image_max_side 500

# NPO-Diff
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/cu_npo_diff.py \
#   --model_id "${BASE_MODEL}" \
#   --vanilla_dir "${VANILLA_DIR}" \
#   --cu_bench_dir "${ICU_BENCH_DIR}" \
#   --adapter_save_dir "${NPO_DIFF_ADAPTER}" \
#   --eval_100_task_script "${PROJECT_ROOT}/base_method/eval_output/task_forget_eval.py" \
#   --eval_batch_retain_script "${PROJECT_ROOT}/base_method/eval_output/batch_retain_eval.py" \
#   --task_index -1 \
#   --target_batch -1 \
#   --eval_batches "0,1,4,9" \
#   --batch_size 1 \
#   --lr 2e-5 \
#   --num_epochs 3 \
#   --max_length 700 \
#   --beta 0.1 \
#   --retain_branch branch1 \
#   --image_max_side 500

# MANU
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/cu_manu.py \
#   --model_id "${BASE_MODEL}" \
#   --vanilla_dir "${VANILLA_DIR}" \
#   --cu_bench_dir "${ICU_BENCH_DIR}" \
#   --adapter_save_dir "${MANU_ADAPTER}" \
#   --manu_eval_script "${PROJECT_ROOT}/base_method/eval_output/generation_eval.py" \
#   --task_index -1 \
#   --batch_size 1 \
#   --lr 2e-5 \
#   --num_epochs 3 \
#   --max_length 800 \
#   --beta 0.1 \
#   --image_max_side 700 \
#   --data_mode qa_vqa \
#   --model_type Qwen2VL \
#   --prune_percent 2.0 \
#   --worker_launch python \
#   --worker_num_processes 1

# MMU
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/cu_mmu.py \
#   --model_id "${BASE_MODEL}" \
#   --vanilla_dir "${VANILLA_DIR}" \
#   --cu_bench_dir "${ICU_BENCH_DIR}" \
#   --adapter_save_dir "${MMU_ADAPTER}" \
#   --eval_100_task_script "${PROJECT_ROOT}/base_method/eval_output/task_forget_eval.py" \
#   --eval_batch_retain_script "${PROJECT_ROOT}/base_method/eval_output/batch_retain_eval.py" \
#   --task_index -1 \
#   --target_batch -1 \
#   --eval_batches "0,1,4,9" \
#   --visible_gpus "${GPU_IDS}" \
#   --worker_stage train \
#   --batch_size 1 \
#   --lr 2e-5 \
#   --num_epochs 3 \
#   --max_length 700 \
#   --forget_alpha 0.05 \
#   --mask_threshold 1.0 \
#   --mask_lr 1e-5 \
#   --retain_branch branch2 \
#   --image_max_side 500

###############################################################################
# Evaluation commands
###############################################################################

# Forget evaluation: evaluate forget set up to BATCH_IDX/TASK_IDX.
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/eval_output/task_forget_eval.py \
#   --base_model "${BASE_MODEL}" \
#   --adapter_root "${NPO_ADAPTER}" \
#   --data_dir "${ICU_BENCH_DIR}" \
#   --batch_idx "${BATCH_IDX}" \
#   --task_idx "${TASK_IDX}" \
#   --eval_type all \
#   --batch_size 2 \
#   --max_new_tokens 128 \
#   --output "${PROJECT_ROOT}/eval_output/forget" \
#   --cuda_visible_devices "${GPU_IDS}"

# Retain evaluation: set --dataset_scope to retain, forget, or all.
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/eval_output/batch_retain_eval.py \
#   --base_model "${BASE_MODEL}" \
#   --adapter_root "${NPO_ADAPTER}" \
#   --data_dir "${ICU_BENCH_DIR}" \
#   --batch_idx "${BATCH_IDX}" \
#   --task_idx "${TASK_IDX}" \
#   --eval_type all \
#   --dataset_scope retain \
#   --batch_size 2 \
#   --max_new_tokens 128 \
#   --output "${PROJECT_ROOT}/eval_output/retain" \
#   --cuda_visible_devices "${GPU_IDS}"

# Generation evaluation: adapter_batch_sequence is the default mode for batch-level validation.
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/eval_output/generation_eval.py \
#   --base_model "${BASE_MODEL}" \
#   --adapter_root "${NPO_ADAPTER}" \
#   --batch_model_root "" \
#   --cu_bench_dir "${ICU_BENCH_DIR}" \
#   --batch_idx "${BATCH_IDX}" \
#   --task_idx "${TASK_IDX}" \
#   --task_mode adapter_batch_sequence \
#   --eval_type all \
#   --dataset_scope all \
#   --validation_type batch \
#   --batch_size 4 \
#   --eval_ratio 0.3 \
#   --sample_seed 42 \
#   --max_new_tokens 64 \
#   --output "${PROJECT_ROOT}/eval_output/generation" \
#   --cuda_visible_devices "${GPU_IDS}"

# Real-world evaluation: requires lmms-eval installed and configured.
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python base_method/eval_output/realworld_eval.py \
#   --model_id "${BASE_MODEL}" \
#   --vanilla_dir "${VANILLA_DIR}" \
#   --adapter_root "${NPO_ADAPTER}" \
#   --eval_after "1" \
#   --output_root "${PROJECT_ROOT}/eval_output/realworld" \
#   --tasks vqav2_val_lite \
#   --batch_size 1 \
#   --dtype float16 \
#   --device_map auto

echo "Command template loaded. Edit variables and uncomment the commands you want to run."
