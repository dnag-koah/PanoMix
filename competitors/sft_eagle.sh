#!/bin/bash
# Task 2B.6 bước 6: SFT LoRA "chỉ đáp án cuối" EAGLE-360 (train/eagle_sft.py, env-eagle, giữ Rolling RoPE) trong ngân sách ~9,4
# GPU-giờ, rồi chọn checkpoint theo đúng % dev: mỗi checkpoint gộp LoRA (8,3 GB, xoá ngay sau khi chấm vì ổ đĩa còn ít) ->
# eval.py đã vá (vLLM, cùng giao thức zero-shot) trên dev chia phần 300 câu -> common.py eagle360 -> eval_vi.
# tmux: sft_eagle. Tiến độ: tail out/competitors/sft.log ; log train train/ckpt/eagle360_sft.log
# Đo thử 22/10: train 11 giây/bước, đỉnh GPU 15,7 GB; sau 15 bước mô hình đã trả lời ngay lượt 1; chấm ~0,5 giây/câu.
# 2 550 bước ≈ 8,1 giờ + chấm 3 checkpoint ~25 phút mỗi cái -> ~9,4 GPU-giờ. Chạy lại: train tiếp từ checkpoint cuối,
# bỏ qua checkpoint đã chấm.
cd ~/work/ViPanoSeek
export HF_HOME=$HOME/work/.hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$PWD O=out/competitors C=train/ckpt/eagle360_sft STEPS=${1:-2550} SAVE=${2:-850}
E=$HOME/work/env-eagle/bin/python P=$HOME/work/env/bin/python
start=$(date +%s)
$E train/eagle_sft.py train --max_steps $STEPS --save_steps $SAVE --out $C >> $C.log 2>&1
echo "eagle360 sft exit $? sec $(( $(date +%s) - start ))" >> $O/sft.log
$P -c "import json; d = json.load(open('$O/eagle360_dev.json')); [json.dump(d[k:k + 300], open('$C/dev_%04d.json' % k, 'w')) for k in range(0, len(d), 300)]"
for c in $(ls -d $C/checkpoint-* | sort -V); do
  [ -f $c/score_dev.txt ] && continue
  s=$(date +%s)
  rm -rf $C/merged && $E train/eagle_sft.py merge $c $C/merged > $c/merge.log 2>&1
  (cd repos/EAGLE-360 && for f in $R/$C/dev_*.json; do
     before=$(ls eval_*.json 2>/dev/null)
     $E eval.py --model $R/$C/merged --test_file $f --pano_dir $R >> $R/$c/eval_dev.log 2>&1
     new=$(comm -13 <(echo "$before") <(ls eval_*.json 2>/dev/null) | head -1)
     [ -n "$new" ] && mv "$new" $R/$c/eval_$(basename $f)
   done)
  rm -rf $C/merged
  $P competitors/common.py dev eagle360 "$(ls $c/eval_dev_*.json | paste -sd,)" $c/pred_dev.jsonl > /dev/null
  (cd pipeline && $P eval_vi.py --ann ../mix/dev.jsonl --pred ../$c/pred_dev.jsonl --name eagle360_sft --out ../$c/score_dev.json > ../$c/score_dev.txt 2>&1)
  echo "$c $(grep '| ALL |' $c/score_dev.txt) sec $(( $(date +%s) - s ))" >> $O/sft.log
done
