#!/bin/bash
# Verifier v2 (25/10, sau test lần 1; mọi lựa chọn trên dev): sinh dữ liệu (toàn cảnh + tile, ALL, giữ EGO) -> đo thử tốc độ ->
# LoRA với số bước tính từ ngân sách -> chọn checkpoint trên dev -> gộp vào train/ckpt/qwen_verify_v2.
# Ngân sách như đối thủ: detector 4,44 + verifier v2 (sinh dữ liệu + đo thử + LoRA + chọn) <= 9,4 GPU-giờ.
# tmux: verify2. Tiến độ: tail train/verify_v2.log
cd ~/work/ViPanoSeek
export HF_HOME=$HOME/work/.hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K=$HOME/work P=$K/env/bin/python LF=$K/env-lf/bin/llamafactory-cli L=train/verify_v2.log C=train/ckpt/qwen_verify_v2_lora
BUDGET=$((94 * 360)) DET=$((444 * 36)) PICK=1800  # giây: 9,4 giờ, detector 4,44 giờ, để dành chọn checkpoint 30 phút
log() { echo "$(date '+%F %T') $*" >> $L; }
t=$(date +%s)
$P train/verify_data.py --model train/ckpt/gdino_mix --fast --v2 >> $L 2>&1 || { log "sinh dữ liệu LỖI"; exit 1; }
GEN=$(( $(date +%s) - t + ${GEN_EXTRA:-0} )); log "sinh dữ liệu sec $GEN (gồm ${GEN_EXTRA:-0} s của lần chạy dở trước)"
t=$(date +%s)
rm -rf /tmp/v2probe
$LF train train/lf_verify_v2.yaml max_steps=20 save_steps=100000 max_samples=240 logging_steps=5 output_dir=/tmp/v2probe > /tmp/v2probe.log 2>&1
PROBE=$(( $(date +%s) - t ))
SPS=$(python3 -c "import json; print(json.load(open('/tmp/v2probe/train_results.json'))['train_runtime'] / 20)")
STEPS=$(python3 -c "print(int(($BUDGET - $DET - $GEN - $PROBE - $PICK - 300) / ($SPS * 1.05)))")  # 300 s nạp mô hình, 5% dư
log "đo thử sec $PROBE, $SPS giây/bước -> $STEPS bước, lưu mỗi $((STEPS / 3))"
t=$(date +%s)
$LF train train/lf_verify_v2.yaml max_steps=$STEPS save_steps=$((STEPS / 3)) > train/lf_verify_v2.log 2>&1 || { log "LoRA LỖI"; exit 1; }
log "LoRA sec $(( $(date +%s) - t ))"
t=$(date +%s)
best= bacc=0
for c in $(ls -d $C/checkpoint-* | sort -V); do
  $LF train competitors/lf_predict.yaml model_name_or_path=Qwen/Qwen3-VL-4B-Instruct adapter_name_or_path=$c finetuning_type=lora \
    template=qwen3_vl_nothink dataset_dir=train/verify_v2 media_dir=. eval_dataset=verify_dev image_max_pixels=294912 \
    max_new_tokens=24 per_device_eval_batch_size=8 output_dir=$c/pred_dev > $c/pred_dev.log 2>&1
  s=$($P train/verify_data.py score $c/pred_dev/generated_predictions.jsonl)
  log "$c dev $s"
  a=$(echo "$s" | awk '{print $2}')  # "acc 0.7570 n 1812"
  python3 -c "import sys; sys.exit(0 if $a > $bacc else 1)" && best=$c bacc=$a
done
log "chọn checkpoint sec $(( $(date +%s) - t )), tốt nhất $best ($bacc)"
cat > /tmp/v2export.yaml <<EOF
model_name_or_path: Qwen/Qwen3-VL-4B-Instruct
adapter_name_or_path: $best
template: qwen3_vl_nothink
finetuning_type: lora
export_dir: train/ckpt/qwen_verify_v2
EOF
$LF export /tmp/v2export.yaml >> $L 2>&1 && log "gộp xong -> train/ckpt/qwen_verify_v2"
