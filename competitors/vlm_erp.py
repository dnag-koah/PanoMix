"""VLM zero-shot trên cả ảnh ERP (Qwen3-VL gốc, Claude): ảnh ERP (đã cuộn theo heading) thu về 2048x1024 + lệnh + 4 dạng đáp án; không train.

Quy ước góc: của mình (prompt nói rõ yaw 0 giữa ảnh, dương phải). `to_input` trả prompt + đường dẫn ảnh, `load_image` mở và thu ảnh
về SIZE (= common.IMAGE_MAX_PIXELS, ruling 25). `run(split, ask, out)` gọi `ask(prompt, ảnh PIL) -> văn bản` cho từng dòng rồi ghi
dự đoán qua common.write_pred. `ask` dựng sẵn: `openai_ask` (vLLM OpenAI server cho Qwen3-VL), `claude_ask` (API Anthropic).

    python competitors/vlm_erp.py <split>                                   # chỉ ghi out/competitors/vlm_erp_<split>.jsonl
    python competitors/vlm_erp.py <split> qwen <model> [url] | claude <model>  # chạy và ghi out/competitors/vlm_erp_<model>_<split>_pred.jsonl
"""
import base64, io, json, os, time, urllib.request

from PIL import Image

from common import FORMS, IMAGE_MAX_PIXELS, OUT, ROOT, cli, rolled, rows, write_pred

SIZE = (2048, 1024)
assert SIZE[0] * SIZE[1] == IMAGE_MAX_PIXELS


def to_input(row):
    row = rolled(row)  # heading ở giữa ảnh (ruling 22)
    return {"id": row["id"], "image": row["image"], "size": list(SIZE),
            "prompt": f"This is an equirectangular 360-degree panorama. Command: {row['command']}\n{FORMS}"}


def load_image(row):
    p = row["image"] if os.path.isabs(row["image"]) else os.path.join(ROOT, row["image"])
    return Image.open(p).convert("RGB").resize(SIZE, Image.BICUBIC)


def _jpeg64(im):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode()


def openai_ask(model, url="http://localhost:8000/v1"):
    def ask(prompt, im):
        body = {"model": model, "temperature": 0, "max_tokens": 256, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg64(im)}}, {"type": "text", "text": prompt}]}]}
        req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"]
    return ask


def claude_ask(model):
    import anthropic
    client = anthropic.Anthropic()

    def ask(prompt, im):
        r = client.messages.create(model=model, max_tokens=1024, messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg64(im)}},
            {"type": "text", "text": prompt}]}])
        return "".join(b.text for b in r.content if b.type == "text")
    return ask


def run(split, ask, out):
    """Mỗi dòng: to_input -> ask -> văn bản thô; lỗi gọi mô hình thì bỏ id đó (write_pred ghi invalid)."""
    R, raw, sec = rows(split), {}, {}
    for r in R:
        inp, t = to_input(r), time.time()
        try:
            raw[r["id"]] = ask(inp["prompt"], load_image(inp))
        except Exception as e:  # noqa: BLE001 - một lệnh lỗi không được dừng cả lượt chạy
            print(r["id"], "lỗi:", e)
        sec[r["id"]] = time.time() - t
    return write_pred(R, raw, out, sec)


def run_cmd(split, ckpt):
    # Qwen3-VL: vLLM OpenAI server (cùng kiểu repos/hstar/vagen/inference/deploy.sh); Claude: ckpt là tên model API (không cần server).
    # --max-model-len 8192: mặc định 262k của Qwen3-VL không vừa KV cache trên 16 GB; ảnh ERP 2048x1024 + prompt ~2-3k token.
    # Server không có CUDA toolkit: FlashInfer tự biên dịch kernel bị lỗi -> tắt (sampler mặc định, attention FLASH_ATTN);
    # vLLM 0.32 vẫn cần CUDA_HOME trỏ tới nvcc cài qua pip (nvidia/cu13), đặt ở script chạy (20/10).
    return (f"(VLLM_USE_FLASHINFER_SAMPLER=0 python -m vllm.entrypoints.openai.api_server --model {ckpt} --port 8000 "
            f"--trust_remote_code --max-model-len 8192 --gpu-memory-utilization 0.9 --attention-backend FLASH_ATTN "
            f"--limit-mm-per-prompt '{{\"image\": 1}}' &) && until curl -sf localhost:8000/v1/models >/dev/null; do sleep 10; done && "
            f"python competitors/vlm_erp.py {split} qwen {ckpt}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 2:
        cli("vlm_erp", to_input)
    else:
        split, kind, model = sys.argv[1:4]
        ask = openai_ask(model, *sys.argv[4:5]) if kind == "qwen" else claude_ask(model)
        print(run(split, ask, os.path.join(ROOT, OUT, f"vlm_erp_{model.replace('/', '_')}_{split}_pred.jsonl")))
