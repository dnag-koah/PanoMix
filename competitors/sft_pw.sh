#!/bin/bash
# Task 2B.6 bước 6: SFT QLoRA 4-bit PanoWorld (competitors/panoworld_sft.py, train.py gốc) trong ngân sách ~9,4 GPU-giờ, GPU
# giới hạn ~13 GB (dùng chung), rồi chọn checkpoint theo đúng % dev (train.py chế độ đánh giá -> panoworld.from_log -> eval_vi).
# tmux: sft_pw. Tiến độ: tail out/competitors/sft.log ; log train train/ckpt/panoworld_sft.log
# Đo thử 23/10: train 22,7 giây/bước, đỉnh GPU 11,1 GB; chấm 1,32 giây/câu (~46 phút mỗi checkpoint).
# 1 080 bước ≈ 6,8 giờ (≈ 0,48 epoch) + chấm 3 checkpoint ~2,4 giờ -> ~9,2-9,6 GPU-giờ. Chạy lại: train tiếp từ checkpoint cuối
# (train.py resume_from_checkpoint=true), bỏ qua checkpoint đã chấm.
cd ~/work/ViPanoSeek
export HF_HOME=$HOME/work/.hf PATH=$HOME/work/env/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=out/competitors C=train/ckpt/panoworld_sft STEPS=${1:-1080} SAVE=${2:-360}
start=$(date +%s)
python competitors/panoworld_sft.py train $STEPS $SAVE >> $C.log 2>&1
echo "panoworld sft exit $? sec $(( $(date +%s) - start ))" >> $O/sft.log
for c in $(ls -d $C/checkpoint-* | sort -V); do
  [ -f $c/score_dev.txt ] && continue
  s=$(date +%s)
  python competitors/panoworld_sft.py eval $c > $c/eval_dev.log 2>&1
  python competitors/common.py dev panoworld $c/eval_dev.log $c/pred_dev.jsonl > /dev/null
  (cd pipeline && python eval_vi.py --ann ../mix/dev.jsonl --pred ../$c/pred_dev.jsonl --name panoworld_sft --out ../$c/score_dev.json > ../$c/score_dev.txt 2>&1)
  echo "$c $(grep '| ALL |' $c/score_dev.txt) sec $(( $(date +%s) - s ))" >> $O/sft.log
done
