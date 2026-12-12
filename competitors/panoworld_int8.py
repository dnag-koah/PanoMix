"""PanoWorld (9,4B) trên GPU 16 GB: chạy repos/PanoWorld/train_copy/train.py gốc (cùng prompt, ERP adapter, sinh đáp án,
log `[eval-sample]` cho panoworld.from_log), chỉ thay load_model: nạp 8-bit bitsandbytes (bf16 ~17,5 GB không vừa),
phần thị giác và lm_head giữ bf16, attention sdpa (không có flash-attn). Không sửa repos/ tại chỗ.

    python competitors/panoworld_int8.py <config yaml, tương đối train_copy/>   # xem panoworld.run_cmd(..., int8=True)
"""
import os
import sys

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repos", "PanoWorld", "train_copy")


# Checkpoint wcccp/PanoWorld (lưu bằng transformers 5.5) đặt tên model.language_model.language_model.* và
# model.language_model.visual.*. transformers 5.20 tự chèn "language_model." vào tên phần chữ (quy tắc qwen3_5_text trong
# conversion_mapping.py) SAU key_mapping, nên phần chữ đổi về "model." (để nó chèn lại đúng một lớp), phần thị giác về
# "model.visual.". Đã thử 21/10: thiếu 0 tham số, thừa đúng 9 tensor erp_* (nạp riêng bên dưới).
KEY_MAPPING = {r"^model\.language_model\.language_model\.": "model.",
               r"^model\.language_model\.visual\.": "model.visual."}
ERP = ("erp_output_adapter", "erp_patch_adapter", "erp_merger_adapter")


def load_model_int8(cfg, quant=None):
    """`quant`: BitsAndBytesConfig khác (QLoRA 4-bit ở competitors/panoworld_sft.py); mặc định 8-bit."""
    import glob
    import torch
    from safetensors.torch import load_file
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    import utils
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        cfg.model.name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0},
        key_mapping=KEY_MAPPING, output_loading_info=True,
        quantization_config=quant or BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"]))
    assert not info["missing_keys"], f"thiếu {len(info['missing_keys'])} tham số, vd {info['missing_keys'][:3]}"
    utils.attach_erp_adapter(model, cfg.erp)  # như utils.load_model gốc: adapter khởi tạo mới...
    # ...nhưng checkpoint có adapter đã train (erp_*); utils.load_model gốc bỏ mất, ở đây nạp lại.
    sd = {k: v for f in glob.glob(f"{cfg.model.name_or_path}/*.safetensors") for k, v in load_file(f).items() if k.startswith(ERP)}
    for n in ERP:
        if hasattr(model, n):
            mod = getattr(model, n)
            own = {k[len(n) + 1:]: v for k, v in sd.items() if k.startswith(n + ".")}
            res = mod.load_state_dict(own, strict=True)
            mod.to(device="cuda:0", dtype=torch.bfloat16)
            print(f"[panoworld_int8] {n}: nạp {len(own)} tensor từ checkpoint", res, flush=True)
    print("[panoworld_int8] unexpected:", [k for k in info["unexpected_keys"] if not k.startswith(ERP)][:5], flush=True)
    model._hf_peft_config_loaded = True  # Trainer chặn mô hình lượng tử hóa không có adapter; ở đây chỉ đánh giá, không train
    return model


if __name__ == "__main__":
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    sys.argv = ["train.py", "--config", sys.argv[1]]
    import train
    train.load_model = load_model_int8
    _TA = train.TrainingArguments

    def training_args(**kw):  # transformers 5.20 bỏ warmup_ratio (train.py gốc viết cho 5.5); chỉ đánh giá nên vô hại
        kw.pop("warmup_ratio", None)
        return _TA(**kw)
    train.TrainingArguments = training_args
    train.main()
