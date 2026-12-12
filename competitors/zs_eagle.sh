#!/bin/bash
# EAGLE-360 zero-shot trên dev (Task 2B.6 bước 5), chia phần 50 câu: mỗi phần một lần eval.py (engine mới, tránh bộ nhớ
# tích tụ qua nhiều câu: phần 300 câu hết bộ nhớ ở câu 194 dù chạy riêng câu đó thì qua), ghi eval_*.json riêng;
# phần nào lỗi chỉ mất phần đó; chạy lại script thì bỏ qua phần đã có kết quả. tmux: eagle
# Tiến độ: ls out/competitors/eagle_parts/*.done ; log từng phần out/competitors/eagle_parts/part_*.log
cd ~/work/ViPanoSeek
R=$PWD O=out/competitors D=out/competitors/eagle_parts
export HF_HOME=~/work/.hf
P=~/work/env/bin/python
mkdir -p $D
$P competitors/eagle360.py dev > /dev/null
$P -c "
import json; d = json.load(open('$O/eagle360_dev.json'))
import os
for k in range(0, len(d), 50):
    if 300 <= k < 600 and os.path.exists('$D/keep_0300_0599.eval.json'): continue  # đã chạy xong ở lần chia 300 câu
    json.dump(d[k:k + 50], open('$D/part_%04d.json' % k, 'w'))"
cd repos/EAGLE-360
(patch -p1 -R -f -s --dry-run < "$R/competitors/eagle360_eval.patch" > /dev/null 2>&1 || patch -p1 -f -s < "$R/competitors/eagle360_eval.patch")
start=$(date +%s)
for f in $R/$D/part_*.json; do
  [ -f "${f%.json}.done" ] && continue
  before=$(ls eval_*.json 2>/dev/null)
  ~/work/env-eagle/bin/python eval.py --model Sansjudge/eagle360_qwen3vl_grpo --test_file "$f" --pano_dir "$R" > "${f%.json}.log" 2>&1
  new=$(comm -13 <(echo "$before") <(ls eval_*.json 2>/dev/null) | head -1)
  [ -n "$new" ] && mv "$new" "${f%.json}.eval.json" && touch "${f%.json}.done"
done
cd $R
echo "eagle360 xong $(ls $D/*.done | wc -l)/$(ls $D/part_*.json | grep -vc eval) phần (+ keep 300-599), quá dài: $(grep -c PROMPT_TOO_LONG $D/part_*.log | awk -F: '{s+=$2} END {print s}'), sec $(( $(date +%s) - start ))" >> $O/zs.log
E=$(ls $D/*.eval.json | paste -sd,)
$P competitors/common.py dev eagle360 "$E" $O/eagle360_zs_dev_pred.jsonl
$P -c "import json,collections; P=[json.loads(l) for l in open('$O/eagle360_zs_dev_pred.jsonl')]; c=collections.Counter(p['status'] for p in P); print(dict(c), 'invalid %.1f%%' % (100*c['invalid']/len(P)))" > $O/score_eagle360_zs_dev.txt
(cd pipeline && $P eval_vi.py --ann ../mix/dev.jsonl --pred ../$O/eagle360_zs_dev_pred.jsonl --name eagle360_zs --out ../$O/score_eagle360_zs_dev.json >> ../$O/score_eagle360_zs_dev.txt 2>&1)
