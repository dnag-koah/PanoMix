"""Đo đỉnh VRAM 1 bước LoRA (forward + backward) của Qwen3-VL để chọn độ phân giải trước khi train (D8).

Chạy trên server: python train/vram_probe.py
Mặc định thử 3 ca: Ours-train (8 tile 384px), ERP 1024x512, ERP 2048x1024. Ảnh giả (màu xám), chỉ đo bộ nhớ.
"""
import argparse

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

CASES = {"ours_8tiles": (8, 384, 384), "erp_1024": (1, 1024, 512), "erp_2048": (1, 2048, 1024)}


def step(model, proc, n, w, h):
    imgs = [Image.new("RGB", (w, h), (128, 128, 128)) for _ in range(n)]
    msgs = [{"role": "user", "content": [{"type": "image"}] * n + [{"type": "text", "text": "Vật nào là cái ghế đỏ?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "3"}]}]
    text = proc.apply_chat_template(msgs, tokenize=False)
    # ponytail: max_pixels đặt bằng đúng kích thước ảnh để processor không tự thu nhỏ (giống image_max_pixels lúc train)
    inp = proc(text=[text], images=imgs, return_tensors="pt", images_kwargs={"max_pixels": w * h}).to(model.device)
    torch.cuda.reset_peak_memory_stats()
    model(**inp, labels=inp["input_ids"]).loss.backward()
    model.zero_grad(set_to_none=True)
    return inp["input_ids"].shape[1], torch.cuda.max_memory_allocated() / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--q4", action="store_true", help="QLoRA: nạp mô hình 4-bit")
    a = ap.parse_args()
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    print(f"GPU trống trước khi nạp: {free:.1f}/{total:.1f} GiB")
    proc = AutoProcessor.from_pretrained(a.model)
    q = {}
    if a.q4:
        from transformers import BitsAndBytesConfig
        q["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                      bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", **q)
    print(f"Sau khi nạp mô hình: {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.train()  # from_pretrained trả về eval(); HF chỉ bật gradient checkpointing khi self.training
    for c in a.cases:
        err = None
        try:
            toks, peak = step(model, proc, *CASES[c])
            print(f"{c:12s} tokens={toks:6d} peak={peak:5.1f}/{total:.1f} GiB  {'OK' if peak < total - 1 else 'SÁT'}")
        except torch.cuda.OutOfMemoryError as e:
            err = str(e).split("\n")[0][:200]
        if err:  # ngoài khối except để traceback (giữ activation) được giải phóng trước ca sau
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"{c:12s} OOM: {err}")


if __name__ == "__main__":
    main()
