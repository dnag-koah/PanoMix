"""HVS-3B (Humanoid Visual Search, Qwen2.5-VL-3B; repos/hstar, checkpoint HVS-3B-sft-only).

Đầu vào gốc: task dict của H*Bench (data/hstar_bench/hos_bench/*/annotation.json, đọc ở vagen/env/hstar/env.py:65-90, 171-190):
`{"task": "Find the ice cream fridge", "yaw": [lo, hi], "pitch": [lo, hi]}` + ảnh ERP cùng thư mục. Quy ước góc KHÁC của mình:
H* dùng yaw trong [0, 360) (env.py normalize_angle; submit(yaw,pitch) cũng [0,360)), khoảng yaw lo > hi nghĩa là vắt qua 0°.
`to_input` đổi yaw của mình sang [0, 360) (lo = (yaw - xfov/2) % 360, hi = (yaw + xfov/2) % 360); chiều giữ nguyên (dương sang phải,
pitch dương lên). Ngược lại `common.parse_answer` đưa yaw [0, 360) về [-180, 180).
Lệch giao thức: H* gốc là đa lượt (nhìn khung phối cảnh, rotate/submit) và không có NONE/ASK/ALL. PanoMix chấm một lượt trên cả ảnh
ERP, nên SFT/zero-shot ở đây là một lượt: user = ERP + lệnh + 4 dạng đáp án, assistant = `<think></think><answer>..</answer>`
(giữ khung think/answer của hos_sft). Số H*Bench đa lượt gốc vẫn lấy từ experiments/hstar_baseline.py hoặc VAGEN riêng.
"""
from common import FORMS, answer_text, export, export_sharegpt, lf_predict_cmd, rolled, sharegpt

SYSTEM = ("You are a robot and perform object searching tasks according to instructions. You see one equirectangular "
          "360-degree image of the whole scene and must report where the target is.")


def prompt(row):
    return (f"Human Instruction: {row['command']}\n{FORMS}\n"
            "First give your thought process in <think></think>, then the answer in <answer></answer>.")


def to_input(row):
    row = rolled(row)  # heading ở giữa ảnh (ruling 22)
    d = {"id": row["id"], "task": row["command"], "image": row["image"], "yaw": None, "pitch": None, "prompt": prompt(row)}
    if row["targets"]:
        y, p, w, h = row["targets"][0]
        d["yaw"] = [(y - w / 2) % 360, (y + w / 2) % 360]
        d["pitch"] = [max(-90.0, p - h / 2), min(90.0, p + h / 2)]
    return d


def make_sft(row):
    row = rolled(row)
    return sharegpt(row, SYSTEM, prompt(row), f"<think></think><answer>{answer_text(row)}</answer>")


def run_cmd(split, ckpt, adapter=None):
    # hstar/README.md dòng 89-90: SFT bằng LLaMA-Factory (hos_sft); HVS-3B = Qwen2.5-VL-3B -> template qwen2_vl.
    # Mức cao thêm GRPO VAGEN (README dòng 92-124, scripts/examples/masked_grpo/hstar/free_think/run.sh) ở bước 6.
    return lf_predict_cmd("hvs", split, ckpt, "qwen2_vl", adapter)


if __name__ == "__main__":
    import sys
    print(export("hvs", sys.argv[1], to_input), export_sharegpt("hvs", sys.argv[1], make_sft))
