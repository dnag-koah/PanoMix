"""Task 2B.6 bước 6: SFT LoRA "chỉ đáp án cuối" cho EAGLE-360, giữ Rolling RoPE (người dùng chọn 22/10).

Chạy trong env-eagle: transformers 4.57.0 đã vá panoramic (repos/EAGLE-360/patches, install.sh), torch 2.8, peft 0.17.1,
accelerate 1.10.1. LLaMA-Factory không dùng được: env-lf là transformers 5.6, không có kiểu ảnh `panoramic_image`.
- Mẫu = đúng hội thoại lượt 1 của eval.py (SYSTEM_PROMPT đã vá bằng competitors/eagle360_eval.patch + panoramic_image + câu hỏi
  của eagle360.make_sft), đáp án `<think>\n</think>\n<answer>{common.answer_text}</answer>`: mô hình học trả lời ngay lượt 1.
  Chỉ tính loss trên phần đáp án.
- Attention sdpa: mô hình đã vá chỉ áp Rolling RoPE (mặt nạ xoay theo head chỉ có ở eager, modeling_qwen3_vl.py:719-742),
  giống vLLM lúc chấm.
- Ảnh lớn hơn 2048×1024 thu về 2048×1024 khi train (bộ nhớ; ~2% ảnh train/dev); lúc chấm eval.py giữ ảnh gốc như zero-shot.
- Siêu tham số như Ours-train và competitors/lf_sft.yaml: LoRA r 16, alpha 32 (mặc định LLaMA-Factory), mọi lớp tuyến tính phần
  chữ, phần thị giác đóng băng, lr 1e-4 cosine, warmup 0,03, batch 1 × tích luỹ 8, gradient checkpointing, bf16, seed 0.

    python train/eagle_sft.py train --max_steps N --save_steps K --out train/ckpt/eagle360_sft [--max_samples M]
    python train/eagle_sft.py merge <checkpoint> <thư mục ra>   # gộp LoRA để eval.py (vLLM) nạp
"""
import argparse
import glob
import os
import sys

import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "competitors"), os.path.join(ROOT, "repos", "EAGLE-360")]
import common  # noqa: E402
import eagle360  # noqa: E402
from eval import SYSTEM_PROMPT  # noqa: E402  (eval.py đã vá; import không kéo vllm)

CKPT = "Sansjudge/eagle360_qwen3vl_grpo"
MAX_PIXELS = 2048 * 1024
LORA_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def messages(question, image):
    """Lượt 1 của eval.py (eval.py:387-393)."""
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "panoramic_image", "panoramic_image": image},
                                         {"type": "text", "text": question}]}]


class SFTData(torch.utils.data.Dataset):
    def __init__(self, rows, proc):
        self.rows, self.proc = rows, proc

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        s = eagle360.make_sft(self.rows[i])
        q = s["conversations"][0]["value"].replace("<panoramic_image>", "").strip()  # như eval.get_question
        a = s["conversations"][1]["value"] + "<|im_end|>\n"
        im = Image.open(os.path.join(ROOT, s["panoramic_image"])).convert("RGB")
        if im.width * im.height > MAX_PIXELS:
            im = im.resize((2048, 1024), Image.BICUBIC)
        prompt = self.proc.apply_chat_template(messages(q, im), tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[prompt + a], panoramic_images=[im], return_tensors="pt")
        n_ans = len(self.proc.tokenizer(a, add_special_tokens=False)["input_ids"])
        labels = enc["input_ids"].clone()
        labels[:, :-n_ans] = -100
        return dict(enc, labels=labels)


def load_base():
    from transformers import Qwen3VLForConditionalGeneration
    return Qwen3VLForConditionalGeneration.from_pretrained(CKPT, dtype=torch.bfloat16, attn_implementation="sdpa")


def train(a):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Trainer, TrainingArguments
    proc = AutoProcessor.from_pretrained(CKPT)
    rows = common.rows("train")[: a.max_samples]
    model = load_base().cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGET))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=1, gradient_accumulation_steps=8,
                             learning_rate=1e-4, lr_scheduler_type="cosine", warmup_ratio=0.03, max_steps=a.max_steps,
                             bf16=True, logging_steps=a.logging_steps, save_strategy="steps", save_steps=a.save_steps,
                             seed=0, report_to="none", remove_unused_columns=False, dataloader_num_workers=4)
    last = sorted(glob.glob(os.path.join(a.out, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    Trainer(model=model, args=args, train_dataset=SFTData(rows, proc), data_collator=lambda b: b[0]).train(
        resume_from_checkpoint=last[-1] if last else None)


def merge(ckpt, out):
    from peft import PeftModel
    from transformers import AutoProcessor
    PeftModel.from_pretrained(load_base(), ckpt).merge_and_unload().save_pretrained(out)
    AutoProcessor.from_pretrained(CKPT).save_pretrained(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "merge"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--max_steps", type=int)
    ap.add_argument("--save_steps", type=int)
    ap.add_argument("--out", default="train/ckpt/eagle360_sft")
    ap.add_argument("--max_samples", type=int)
    ap.add_argument("--logging_steps", type=int, default=20)
    a = ap.parse_args()
    os.chdir(ROOT)
    train(a) if a.cmd == "train" else merge(*a.args)
