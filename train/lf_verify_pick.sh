#!/bin/bash
# Task 2B.5 bước 6: chấm verify trên dev cho mọi checkpoint LoRA, in độ chính xác; chọn cái cao nhất rồi gộp thủ công:
#   llamafactory-cli export model_name_or_path=Qwen/Qwen3-VL-4B-Instruct adapter_name_or_path=<ckpt> template=qwen3_vl_nothink \
#     finetuning_type=lora export_dir=train/ckpt/qwen_verify
# Chạy từ gốc repo, env-lf đã bật.
set -e
for c in train/ckpt/qwen_verify_lora/checkpoint-*; do
  llamafactory-cli train competitors/lf_predict.yaml model_name_or_path=Qwen/Qwen3-VL-4B-Instruct adapter_name_or_path=$c \
    finetuning_type=lora template=qwen3_vl_nothink dataset_dir=train/verify media_dir=. eval_dataset=verify_dev \
    image_max_pixels=147456 max_new_tokens=8 per_device_eval_batch_size=8 output_dir=$c/pred_dev > $c/pred_dev.log 2>&1
  echo "$c $(~/work/env/bin/python train/verify_data.py score $c/pred_dev/generated_predictions.jsonl)"
done | tee train/ckpt/qwen_verify_pick.txt
