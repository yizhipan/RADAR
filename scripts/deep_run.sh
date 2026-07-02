#!/bin/bash

export CUDA_VISIBLE_DEVICES=

dataset=""
base_dir="/mimic-cxr-jpg_2.0.0/files"
annotation="R2GenGPT_change/dataset_cleaned.json"


version=""
savepath="./save/$dataset/$version"

if [ ! -d "$savepath" ]; then
  mkdir -p "$savepath"
  echo "Folder '$savepath' created."
else
  echo "Folder '$savepath' already exists."
fi

python -u R2GenGPT_change/train.py \
    --dataset ${dataset} \
    --annotation ${annotation} \
    --base_dir ${base_dir} \
    --batch_size 8 \
    --val_batch_size 64 \
    --freeze_vm False \
    --vis_use_lora False \
    --llm_use_lora False \
    --savedmodel_path ${savepath} \
    --max_length 150 \
    --min_new_tokens 6 \
    --max_new_tokens 140 \
    --repetition_penalty 1.1 \
    --length_penalty 1.0 \
    --num_workers 12 \
    --devices 4 \
    --max_epochs 10 \
    --limit_val_batches 0.5 \
    --val_check_interval 0.5 \
    --num_sanity_val_steps 2 \
    --top_k 4 \
    --rag_max_length 90 \
    2>&1 |tee -a ${savepath}/log.txt
