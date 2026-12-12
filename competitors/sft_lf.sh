#!/bin/bash
# Task 2B.6 bước 6: SFT LoRA một đối thủ bằng LLaMA-Factory trong ngân sách ~9,4 GPU-giờ của Ours-train, rồi chọn checkpoint theo
# đúng % trên dev (eval_vi), không theo loss. max_steps tính từ lần đo thử 15 bước (ghi trong plan.md, Tiến độ bước 6).
#   bash competitors/sft_lf.sh <tên> <mô hình> <template> <max_steps> <save_steps>
#   tmux new -d -s sft_ps  "bash competitors/sft_lf.sh panoseeker Qwen/Qwen3-VL-4B-Instruct qwen3_vl_nothink 2700 900"
#   tmux new -d -s sft_hvs "bash competitors/sft_lf.sh hvs humanoid-vstar/HVS-3B-sft-only qwen2_vl 2250 750 'quantization_bit=4 quantization_method=bnb'"
# Đối số 6 (tuỳ chọn): khoá LLaMA-Factory thêm cho cả train lẫn chấm, vd QLoRA 4-bit (D8: HVS-3B bf16 OOM ở bộ mã hoá ảnh
# Qwen2.5-VL với ảnh 2048×1024); adapter QLoRA chấm trên đúng mô hình gốc đã lượng tử hoá như lúc train.
# Dữ liệu: python competitors/<tên>.py train|dev (out/competitors/<tên>_sft_{train,dev}.json). Tiến độ: tail out/competitors/sft.log ;
# log train train/ckpt/<tên>_sft.log. Chạy lại: train tiếp từ checkpoint cuối (save_only_model=false giữ optimizer), bỏ qua
# checkpoint đã chấm.
N=$1 M=$2 T=$3 STEPS=$4 SAVE=$5 X=$6
cd ~/work/ViPanoSeek
export HF_HOME=$HOME/work/.hf PATH=$HOME/work/env-lf/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=$HOME/work/env/bin/python O=out/competitors C=train/ckpt/${N}_sft
last=$(ls -d $C/checkpoint-* 2>/dev/null | sort -V | tail -1)
start=$(date +%s)
llamafactory-cli train competitors/lf_sft.yaml model_name_or_path=$M template=$T dataset_dir=$O media_dir=. \
  dataset=${N}_sft_train output_dir=$C max_steps=$STEPS save_steps=$SAVE save_only_model=false $X \
  ${last:+resume_from_checkpoint=$last} >> $C.log 2>&1
echo "$N sft exit $? sec $(( $(date +%s) - start ))${last:+ (tiếp từ $last)}" >> $O/sft.log
for c in $(ls -d $C/checkpoint-* | sort -V); do
  [ -f $c/score_dev.txt ] && continue
  s=$(date +%s)
  llamafactory-cli train competitors/lf_predict.yaml model_name_or_path=$M adapter_name_or_path=$c finetuning_type=lora \
    template=$T dataset_dir=$O media_dir=. eval_dataset=${N}_sft_dev max_new_tokens=128 $X \
    output_dir=$c/pred_dev > $c/pred_dev.log 2>&1
  $P competitors/common.py dev lf $c/pred_dev/generated_predictions.jsonl $c/pred_dev.jsonl > /dev/null
  (cd pipeline && $P eval_vi.py --ann ../mix/dev.jsonl --pred ../$c/pred_dev.jsonl --name ${N}_sft --out ../$c/score_dev.json > ../$c/score_dev.txt 2>&1)
  echo "$c $(grep '| ALL' $c/score_dev.txt) sec $(( $(date +%s) - s ))" >> $O/sft.log
done
