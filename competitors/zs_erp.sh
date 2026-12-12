cd ~/work/ViPanoSeek
export HF_HOME=~/work/.hf CUDA_HOME=~/work/env-vllm/lib/python3.11/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:~/work/env-vllm/bin:$PATH
start=$(date +%s)
(VLLM_USE_FLASHINFER_SAMPLER=0 python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-VL-4B-Instruct --port 8000 --trust_remote_code --max-model-len 8192 --gpu-memory-utilization 0.9 --attention-backend FLASH_ATTN --limit-mm-per-prompt '{"image": 1}' &) && until curl -sf localhost:8000/v1/models >/dev/null; do sleep 10; done && python competitors/vlm_erp.py dev qwen Qwen/Qwen3-VL-4B-Instruct > out/competitors/vlm_erp_zs_dev.log 2>&1
echo "vlm_erp exit $? sec $(( $(date +%s) - start ))" >> out/competitors/zs.log
pkill -f "[a]pi_server --model"  # [a]: không khớp chính lệnh pkill
