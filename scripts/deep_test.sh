#!/bin/bash

export CUDA_VISIBLE_DEVICES=

dataset=""
base_dir="/mimic-cxr-jpg_2.0.0/files"
annotation="dataset_cleaned.json"
delta_file=""


version=""
savepath="./save/${dataset}/${version}"

mkdir -p "${savepath}"


python -u /R2GenGPT_change/train.py \
    --test \
    --dataset "${dataset}" \
    --annotation "${annotation}" \
    --base_dir "${base_dir}" \
    --delta_file "${delta_file}" \
    --test_batch_size 128 \
    --max_length 150 \
    --min_new_tokens 6 \
    --max_new_tokens 140 \
    --repetition_penalty 1.1 \
    --length_penalty 1.0 \
    --freeze_vm False \
    --vis_use_lora False \
    --savedmodel_path "${savepath}" \
    --num_workers 12 \
    --devices 1 \
    --top_k 4 \
    --rag_max_length 90 \
    2>&1 | tee -a "${savepath}/Test_log.txt"
