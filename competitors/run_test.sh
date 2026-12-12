#!/bin/bash
# Task 2B.7 bước 6: chạy test MỘT LẦN cho mọi dòng trên S1–S6 (mix/suites/S*_test.jsonl), tuần tự; chấm bằng eval_vi, ghi
# results/mix_<S>_<tên>.json. Bước nào đã có file kết quả thì bỏ qua (chạy lại script = chạy tiếp). tmux: test.
# Tiến độ: tail out/test/run.log . Ngưỡng find/geo đã chốt ở bước 5; checkpoint đối thủ đã chọn trên dev ở Task 2B.6 bước 6.
cd ~/work/ViPanoSeek
export HF_HOME=$HOME/work/.hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$PWD K=$HOME/work O=out/competitors T=out/test
P=$K/env/bin/python LF=$K/env-lf/bin/llamafactory-cli E=$K/env-eagle/bin/python
SUITES="S1 S2 S3 S4 S5 S6"
mkdir -p $T results
log() { echo "$(date '+%F %T') $*" >> $T/run.log; }
res() { echo results/mix_$1_$2.json; }
score() {  # score <S> <tên> <pred.jsonl>
  (cd pipeline && $P eval_vi.py --ann ../mix/suites/$1_test.jsonl --pred ../$3 --name $2 > ../$T/$2_$1.score.txt 2>&1)
  log "$2 $1 $(grep '| ALL |' $T/$2_$1.score.txt)"
}

# 1. Mình (find trên mọi dòng; --fast như lúc train/chỉnh ngưỡng). ours_train_v2*: test lần 2 (Task 2B.8 bước 5, 26/10);
# ours_train_v3: test lần 3 (Task 2B.9 bước 3, 27/10), không --fast (detector 20 view, ảnh 800, chọn trên dev)
for m in ours_train ours_train_norel ours_train_noverify ours_train_noego ours_zero detector ours_train_v2 ours_train_v2_norel ours_train_v3; do
  case $m in ours_train*) mod=$R/train/ckpt/gdino_mix ;; *) mod=grounding-dino-tiny ;; esac
  case $m in ours_train_v3) fast= ;; *) fast=--fast ;; esac
  for s in $SUITES; do
    [ -f $(res $s $m) ] && continue
    t=$(date +%s)
    (cd pipeline && $P eval_vi.py --method $m --ann ../mix/suites/${s}_test.jsonl --model $mod $fast > ../$T/${m}_$s.log 2>&1)
    log "$m $s exit $? sec $(( $(date +%s) - t )) $(grep '| ALL |' $T/${m}_$s.log)"
  done
done

# 2. PanoSeeker-like và HVS-3B (LLaMA-Factory sinh đáp án; SFT = adapter checkpoint đã chọn, như lúc chấm dev)
lf() {  # lf <tên> <đối thủ> <mô hình> <template> <khoá thêm...>
  local name=$1 c=$2 m=$3 tp=$4; shift 4
  for s in $SUITES; do
    [ -f $(res $s $name) ] && continue
    t=$(date +%s)
    $P competitors/$c.py $s > /dev/null
    $LF train competitors/lf_predict.yaml model_name_or_path=$m template=$tp dataset_dir=$O media_dir=. \
      eval_dataset=${c}_sft_$s output_dir=$T/${name}_$s "$@" > $T/${name}_$s.log 2>&1
    log "$name $s exit $? sec $(( $(date +%s) - t ))"
    $P competitors/common.py $s lf $T/${name}_$s/generated_predictions.jsonl $T/${name}_$s.jsonl > /dev/null && score $s $name $T/${name}_$s.jsonl
  done
}
lf panoseeker_zs panoseeker Qwen/Qwen3-VL-4B-Instruct qwen3_vl_nothink
lf panoseeker_sft panoseeker Qwen/Qwen3-VL-4B-Instruct qwen3_vl_nothink \
  adapter_name_or_path=train/ckpt/panoseeker_sft/checkpoint-2700 finetuning_type=lora max_new_tokens=128
lf hvs_zs hvs humanoid-vstar/HVS-3B-sft-only qwen2_vl
lf hvs_sft hvs humanoid-vstar/HVS-3B-sft-only qwen2_vl \
  adapter_name_or_path=train/ckpt/hvs_sft/checkpoint-2250 finetuning_type=lora max_new_tokens=128 quantization_bit=4 quantization_method=bnb

# 3. VLM ERP (vLLM server, như competitors/zs_erp.sh)
if ls $(for s in $SUITES; do res $s vlm_erp_zs; done) > /dev/null 2>&1; then :; else
  export CUDA_HOME=$K/env-vllm/lib/python3.11/site-packages/nvidia/cu13
  (PATH=$CUDA_HOME/bin:$K/env-vllm/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-VL-4B-Instruct --port 8000 --trust_remote_code --max-model-len 8192 --gpu-memory-utilization 0.9 \
    --attention-backend FLASH_ATTN --limit-mm-per-prompt '{"image": 1}' > $T/vllm.log 2>&1 &)
  until curl -sf localhost:8000/v1/models > /dev/null; do sleep 10; done
  for s in $SUITES; do
    [ -f $(res $s vlm_erp_zs) ] && continue
    t=$(date +%s)
    $K/env-vllm/bin/python competitors/vlm_erp.py $s qwen Qwen/Qwen3-VL-4B-Instruct > $T/vlm_erp_zs_$s.log 2>&1
    log "vlm_erp_zs $s exit $? sec $(( $(date +%s) - t ))"
    score $s vlm_erp_zs $O/vlm_erp_Qwen_Qwen3-VL-4B-Instruct_${s}_pred.jsonl
  done
  pkill -f "[a]pi_server --model"
fi

# 4. EAGLE-360 (eval.py đã vá; zero-shot nhiều lượt chia phần 50 câu như zs_eagle.sh, SFT trả lời lượt 1 chia phần 300 câu)
eagle() {  # eagle <tên> <mô hình> <cỡ phần> <S>
  local name=$1 m=$2 n=$3 s=$4 D=$T/$1_$4
  mkdir -p $D
  $P -c "import json; d = json.load(open('$O/eagle360_$s.json')); [json.dump(d[k:k + $n], open('$D/part_%04d.json' % k, 'w')) for k in range(0, len(d), $n)]"
  (cd repos/EAGLE-360 && for f in $R/$D/part_*.json; do
     [ -f ${f%.json}.done ] && continue
     before=$(ls eval_*.json 2>/dev/null)
     $E eval.py --model $m --test_file $f --pano_dir $R > ${f%.json}.log 2>&1
     new=$(comm -13 <(echo "$before") <(ls eval_*.json 2>/dev/null) | head -1)
     [ -n "$new" ] && mv "$new" ${f%.json}.eval.json && touch ${f%.json}.done
   done)
  $P competitors/common.py $s eagle360 "$(ls $D/*.eval.json | paste -sd,)" $T/${name}_$s.jsonl > /dev/null && score $s $name $T/${name}_$s.jsonl
}
for s in $SUITES; do $P competitors/eagle360.py $s > /dev/null; done
for s in $SUITES; do
  [ -f $(res $s eagle360_zs) ] && continue
  t=$(date +%s); eagle eagle360_zs Sansjudge/eagle360_qwen3vl_grpo 50 $s; log "eagle360_zs $s sec $(( $(date +%s) - t ))"
done
M=train/ckpt/eagle360_sft/merged
for s in $SUITES; do
  [ -f $(res $s eagle360_sft) ] && continue
  [ -f $M/config.json ] || $E train/eagle_sft.py merge train/ckpt/eagle360_sft/checkpoint-2550 $M > $T/eagle_merge.log 2>&1
  t=$(date +%s); eagle eagle360_sft $R/$M 300 $s; log "eagle360_sft $s sec $(( $(date +%s) - t ))"
done
rm -rf $M  # 8,3 GB

# 5. PanoWorld (zero-shot 8-bit như zs_pw.sh; SFT = gốc 4-bit + adapter, như lúc chấm dev)
CK=$($P -c 'from huggingface_hub import snapshot_download as s; print(s("wcccp/PanoWorld", local_files_only=True))')
for s in $SUITES; do
  if [ ! -f $(res $s panoworld_zs) ]; then
    t=$(date +%s)
    PATH=$K/env/bin:$PATH bash -c "$($P -c "import sys; sys.path.insert(0, 'competitors'); import panoworld; print(panoworld.run_cmd('$s', '$CK', int8=True))")"
    log "panoworld_zs $s exit $? sec $(( $(date +%s) - t ))"
    $P competitors/common.py $s panoworld $O/panoworld_$s.log $T/panoworld_zs_$s.jsonl > /dev/null && score $s panoworld_zs $T/panoworld_zs_$s.jsonl
  fi
  if [ ! -f $(res $s panoworld_sft) ]; then
    t=$(date +%s)
    $P competitors/panoworld.py $s > /dev/null
    PATH=$K/env/bin:$PATH $P competitors/panoworld_sft.py eval train/ckpt/panoworld_sft/checkpoint-1080 all $s > $T/panoworld_sft_$s.log 2>&1
    log "panoworld_sft $s exit $? sec $(( $(date +%s) - t ))"
    $P competitors/common.py $s panoworld $T/panoworld_sft_$s.log $T/panoworld_sft_$s.jsonl > /dev/null && score $s panoworld_sft $T/panoworld_sft_$s.jsonl
  fi
done
log "xong"
