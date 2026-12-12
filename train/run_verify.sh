# Task 2B.5 bước 6 trên server: sinh mẫu verifier -> LoRA Qwen3-VL-4B -> chấm dev từng checkpoint.
# Chạy: tmux new -d -s verify "bash train/run_verify.sh"
set -e
cd ~/work/ViPanoSeek
export HF_HOME=~/work/.hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
~/work/env/bin/python train/verify_data.py --fast > train/verify_data.log 2>&1
export PATH=~/work/env-lf/bin:$PATH
llamafactory-cli train train/lf_verify.yaml > train/lf_verify.log 2>&1
bash train/lf_verify_pick.sh > train/lf_verify_pick.log 2>&1
