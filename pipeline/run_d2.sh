#!/bin/bash
# Feedback D2 (29/10): bảng 2×2 {GDINO-tiny gốc, gdino_mix đã fine-tune} × {không, có verifier v2} trên test S1–S6, cùng cấu
# hình v3 (20 view, ảnh GDINO 800, bỏ luật quan hệ, giữ lọc hướng, ngưỡng 0,20). Ô gdino_mix + verifier = ours_train_v3 (đã
# có); script chạy ba ô còn lại. Chỉ chẩn đoán, không đổi cấu hình chính. Bộ nào đã có file kết quả thì bỏ qua.
#   results/mix_<S>_d2_raw_nover.json  results/mix_<S>_d2_ft_nover.json  results/mix_<S>_d2_raw_ver.json
# tmux: d2. Tiến độ: tail out/test/run.log
cd ~/work/ViPanoSeek
export HF_HOME=$HOME/work/.hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$PWD K=$HOME/work T=out/test
P=$K/env/bin/python
log() { echo "$(date '+%F %T') $*" >> $T/run.log; }
mkdir -p $T

for cell in "d2_raw_nover v3_noverify grounding-dino-tiny" "d2_ft_nover v3_noverify $R/train/ckpt/gdino_mix" \
            "d2_raw_ver ours_train_v3 grounding-dino-tiny"; do
  set -- $cell
  for s in S1 S2 S3 S4 S5 S6; do
    [ -f results/mix_${s}_$1.json ] && continue
    t=$(date +%s)
    (cd pipeline && $P eval_vi.py --method $2 --name $1 --ann ../mix/suites/${s}_test.jsonl --model $3 > ../$T/$1_$s.log 2>&1)
    log "$1 $s exit $? sec $(( $(date +%s) - t )) $(grep '| ALL |' $T/$1_$s.log)"
  done
done
log "d2 xong"
