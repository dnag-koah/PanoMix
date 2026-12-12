"""PanoWorld mức thấp (Task 2B.6 bước 6): QLoRA 4-bit, chạy train.py gốc của repos/PanoWorld/train_copy (cùng system prompt,
ERP adapter đã train của checkpoint, bộ dữ liệu, collator, sinh đáp án + log `[eval-sample]`), không sửa repos/ tại chỗ.
- bf16 ~17,5 GB không vừa 16 GB. 8-bit như lúc zero-shot (người dùng chọn trước, 23/10) OOM ngay bước train đầu (15,44 GiB) ->
  4-bit nf4 (thị giác, lm_head bf16) qua panoworld_int8.load_model_int8, dùng đủ GPU (bỏ giới hạn 13 GB của lần đầu: giới hạn
  không đổi phép tính, lần đầu chỉ dùng 11 GB).
- LoRA như các đối thủ khác (competitors/lf_sft.yaml): r 16, alpha 32, mọi lớp tuyến tính phần chữ (kể cả lớp linear-attention
  của Qwen3.5), thị giác + ERP adapter đóng băng, lr 1e-4 cosine, warmup 0,03, batch 1 × tích luỹ 8, seed 0. Mức gốc của họ
  là full fine-tune lr 1e-6 (config.yaml), không vừa 16 GB.
- Chấm checkpoint: cùng train.py ở chế độ chỉ đánh giá trên out/competitors/panoworld_dev.jsonl, gốc 4-bit + adapter (như lúc train).

    python competitors/panoworld_sft.py train <max_steps> <save_steps> [max_samples]   # ra train/ckpt/panoworld_sft/
    python competitors/panoworld_sft.py eval <checkpoint> [max_samples|all] [split]   # log [eval-sample] ra stdout; split mặc định dev
"""
import os
import sys

import torch

import panoworld_int8 as P8

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "train", "ckpt", "panoworld_sft")


def load_model_lora(cfg, adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import BitsAndBytesConfig
    model = P8.load_model_int8(cfg, BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["visual", "lm_head"]))
    for p in model.parameters():
        p.requires_grad_(False)
    if adapter:
        return PeftModel.from_pretrained(model, adapter)
    model.enable_input_require_grads()
    names = [n for n, m in model.named_modules() if "language_model" in n and isinstance(m, torch.nn.Linear)]
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=names))
    model.print_trainable_parameters()
    return model


def tail_loss_trainer(base):
    """Trainer chỉ tính logits cho đoạn cuối có nhãn: SupervisedDataset (data/data.py:505-508) che mọi token trừ đáp án ở cuối,
    nên `logits_to_keep` = số token có nhãn + 1 cho đúng loss như tính trên cả chuỗi, mà không phải dựng logits
    chuỗi ~2k token × từ vựng ~248k (fp32 ~2 GB; bản 4-bit giới hạn 13 GB OOM ở đây, 23/10). Batch 1 nên không có đệm."""
    import torch.nn.functional as F

    class TailLossTrainer(base):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            n = int((labels != -100).sum(1).max()) + 1
            out = model(**inputs, logits_to_keep=n)
            tgt = labels[:, -(n - 1):]
            loss = F.cross_entropy(out.logits[:, :-1].float().flatten(0, 1), tgt.flatten(), ignore_index=-100, reduction="sum")
            loss = loss / (num_items_in_batch if num_items_in_batch is not None else (tgt != -100).sum())
            return (loss, out) if return_outputs else loss
    return TailLossTrainer


def write_cfg(mode, steps=0, save=0, max_samples=None, split="dev"):
    """config/config_sft_<mode>.yaml từ config.yaml gốc (như panoworld.run_cmd)."""
    import yaml
    from huggingface_hub import snapshot_download
    c = yaml.safe_load(open("config/config.yaml"))
    c["model"]["name_or_path"] = snapshot_download("wcccp/PanoWorld", local_files_only=True)
    c["data"].update(train_jsonl="../../../out/competitors/panoworld_train.jsonl", train_max_samples=max_samples,
                     eval_max_samples=max_samples, eval_shuffle=False,
                     eval_jsonl=f"../../../out/competitors/panoworld_{split}.jsonl", image_root="../../..")
    c["run"].update(do_train=mode == "train", do_eval=mode == "eval", resume_from_checkpoint=True)
    c["training"].update(output_dir=OUT if mode == "train" else os.path.join(OUT, "eval_tmp"), seed=0,
                         per_device_train_batch_size=1, gradient_accumulation_steps=8, learning_rate=1e-4, weight_decay=0.0,
                         warmup_steps=0.03, lr_scheduler_type="cosine", max_steps=steps or -1, save_steps=save or 500,
                         save_total_limit=None, eval_strategy="no", load_best_model_at_end=False, deepspeed=None,
                         report_to="none", dataloader_num_workers=4, per_device_eval_batch_size=1, logging_steps=20)
    path = f"config/config_sft_{mode}.yaml"
    yaml.safe_dump(c, open(path, "w"))
    return path


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    adapter = os.path.abspath(rest[0]) if mode == "eval" else None
    os.chdir(P8.REPO)
    sys.path.insert(0, P8.REPO)
    cfg = (write_cfg(mode, *map(int, rest)) if mode == "train" else
           write_cfg(mode, 0, 0, int(rest[1]) if len(rest) > 1 and rest[1] != "all" else None, *rest[2:3]))
    sys.argv = ["train.py", "--config", cfg]
    import train
    train.load_model = lambda c: load_model_lora(c, adapter)
    train.set_model = lambda c, m: None  # LoRA đã gắn trong load_model_4bit
    train.safe_save_model_for_hf_trainer = lambda trainer, output_dir, **kw: trainer.save_model(output_dir)  # chỉ adapter
    _TA = train.TrainingArguments

    def training_args(**kw):  # transformers 5.20 bỏ warmup_ratio (train.py viết cho 5.5): đổi ra số bước
        r = kw.pop("warmup_ratio", None) or 0
        if r and kw.get("max_steps", -1) > 0:
            kw["warmup_steps"] = int(r * kw["max_steps"])
        return _TA(**kw)
    train.TrainingArguments = training_args
    train.Trainer = tail_loss_trainer(train.Trainer)  # chỉ dùng khi train (chế độ eval dùng GenerationEvalTrainer)
    train.main()
