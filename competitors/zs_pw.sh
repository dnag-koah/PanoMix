#!/bin/bash
# PanoWorld 8-bit zero-shot trên dev (Task 2B.6 bước 5) -> chuyển dự đoán + chấm. tmux: zs_pw
# Chạy sau EAGLE: tmux new -d -s zs_pw "while tmux has-session -t eagle; do sleep 60; done; bash competitors/zs_pw.sh"
cd ~/work/ViPanoSeek
export HF_HOME=~/work/.hf PATH=~/work/env/bin:$PATH
O=out/competitors
CK=$(python -c 'from huggingface_hub import snapshot_download as s; print(s("wcccp/PanoWorld", local_files_only=True))')
CMD=$(python -c "import sys; sys.path.insert(0, 'competitors'); import panoworld; print(panoworld.run_cmd('dev', '$CK', int8=True))")
start=$(date +%s)
bash -c "$CMD"
echo "panoworld exit $? sec $(( $(date +%s) - start ))" >> $O/zs.log
python competitors/common.py dev panoworld $O/panoworld_dev.log $O/panoworld_zs_dev_pred.jsonl
python -c "import json, collections; P = [json.loads(l) for l in open('$O/panoworld_zs_dev_pred.jsonl')]; c = collections.Counter(p['status'] for p in P); print(dict(c), 'invalid %.1f%%' % (100 * c['invalid'] / len(P)))" > $O/score_panoworld_zs_dev.txt
(cd pipeline && python eval_vi.py --ann ../mix/dev.jsonl --pred ../$O/panoworld_zs_dev_pred.jsonl --name panoworld_zs --out ../$O/score_panoworld_zs_dev.json >> ../$O/score_panoworld_zs_dev.txt 2>&1)
