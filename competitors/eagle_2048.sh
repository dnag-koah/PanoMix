#!/bin/bash
# Đối chứng độ phân giải cho EAGLE-360 SFT (feedback A3 29/10 cho S4; feedback D4 29/10 cho các bộ còn lại): processor gốc của
# EAGLE nhận panorama ở độ phân giải gốc, panorama lớn vượt max_model_len 12 288 nên không có đáp án (S4: 305/600). Ở đây
# panorama lớn hơn 2048×1024 được thu về 2048×1024 như các đối thủ khác (common.IMAGE_MAX_PIXELS); ảnh nhỏ hơn giữ nguyên.
# Cùng checkpoint-2550 đã chọn trên dev, cùng eval.py đã vá. Không train lại. Kết quả: results/mix_<S>_eagle360_sft2048.json.
#   bash competitors/eagle_2048.sh            # S1 S2 S3 S5 S6 (S4 đã chạy 29/10)
#   bash competitors/eagle_2048.sh S4         # bộ bất kỳ; bộ đã có file kết quả thì bỏ qua
# Ổ server gần đầy: bản gộp LoRA (8,3 GB) để trong /dev/shm (RAM), xoá khi xong. Tiến độ: tail out/test/run.log
cd ~/work/ViPanoSeek
export HF_HOME=$HOME/work/.hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$PWD K=$HOME/work O=out/competitors T=out/test
P=$K/env/bin/python E=$K/env-eagle/bin/python
M=/dev/shm/eagle360_sft_merged N=eagle360_sft2048
SUITES=${*:-S1 S2 S3 S5 S6}
log() { echo "$(date '+%F %T') $*" >> $T/run.log; }
mkdir -p data/eagle_2048

for s in $SUITES; do
  [ -f results/mix_${s}_$N.json ] && continue
  D=$T/${N}_$s
  mkdir -p $D
  [ -f $O/eagle360_$s.json ] || $P competitors/eagle360.py $s > /dev/null
  $P - $s <<'EOF'
import json, sys
from PIL import Image
sys.path.insert(0, "competitors")
from common import IMAGE_MAX_PIXELS
Image.MAX_IMAGE_PIXELS = None
s = sys.argv[1]
d = json.load(open(f"out/competitors/eagle360_{s}.json"))
big = 0
for x in d:
    im = Image.open(x["panoramic_image"])
    if im.width * im.height <= IMAGE_MAX_PIXELS:
        continue
    big += 1
    out = "data/eagle_2048/" + x["panoramic_image"].replace("/", "_").rsplit(".", 1)[0] + ".jpg"
    try:
        open(out).close()
    except FileNotFoundError:
        im.convert("RGB").resize((2048, 1024), Image.LANCZOS).save(out, quality=95)
    x["panoramic_image"] = out
print(f"{s}: thu nhỏ {big}/{len(d)} panorama")
json.dump(d, open(f"out/competitors/eagle360_{s}_2048.json", "w"), indent=1)
for k in range(0, len(d), 300):
    json.dump(d[k:k + 300], open(f"out/test/eagle360_sft2048_{s}/part_{k:04d}.json", "w"))
sys.exit(3 if big == 0 else 0)
EOF
  if [ $? = 3 ]; then  # không panorama nào lớn hơn 2048×1024: đầu vào y hệt lần chạy gốc, dùng lại kết quả
    cp results/mix_${s}_eagle360_sft.json results/mix_${s}_$N.json; log "$N $s không ảnh lớn, chép eagle360_sft"; continue
  fi
  log "$N $s ảnh 2048 xong"

  [ -f $M/config.json ] || $E train/eagle_sft.py merge train/ckpt/eagle360_sft/checkpoint-2550 $M > $T/eagle_merge2048.log 2>&1
  t=$(date +%s)
  (cd repos/EAGLE-360 && for f in $R/$D/part_*.json; do
     [ -f ${f%.json}.done ] && continue
     before=$(ls eval_*.json 2>/dev/null)
     $E eval.py --model $M --test_file $f --pano_dir $R > ${f%.json}.log 2>&1
     new=$(comm -13 <(echo "$before") <(ls eval_*.json 2>/dev/null) | head -1)
     [ -n "$new" ] && mv "$new" ${f%.json}.eval.json && touch ${f%.json}.done
   done)
  $P competitors/common.py $s eagle360 "$(ls $D/*.eval.json | paste -sd,)" $T/${N}_$s.jsonl > /dev/null
  (cd pipeline && $P eval_vi.py --ann ../mix/suites/${s}_test.jsonl --pred ../$T/${N}_$s.jsonl --name $N > ../$T/${N}_$s.score.txt 2>&1)
  log "$N $s sec $(( $(date +%s) - t )) $(grep '| ALL |' $T/${N}_$s.score.txt)"
done
rm -rf $M
