"""PanoSeeker-like: bản tái hiện (không phải mô hình công bố) trên Qwen3-VL, theo repos/APRS.

Repo APRS chỉ có bộ dữ liệu/môi trường (aprs/dataset.py, aprs/environment.py) và SAM3 (panoseeker/), KHÔNG có mã SFT/GRPO hay prompt
của PanoSeeker. Vì vậy đây là SFT Qwen3-VL-4B một lượt (mức thấp) và SFT + GRPO Qwen3-VL-8B (mức cao); bài viết ghi rõ "tái hiện".
Đầu vào `to_input` = một dòng jsonl mà `APRSDataset._iter_jsonl` (aprs/dataset.py:131-153) đọc được:
`id, image, instruction, category, width, height, init_theta, init_phi, target_theta, target_phi, box_x, box_y, box_w, box_h`
(hộp chuẩn hoá [0,1], góc trên-trái). Quy ước góc: KHÔNG khác (aprs/geometry.py:10-17: theta = 360*xn - 180, phi = 90 - 180*yn,
tức theta 0 giữa ảnh, dương sang phải, phi dương lên). Hộp xấp xỉ từ BFOV (w = xfov/360, h = yfov/180, bỏ méo ERP).
SFT: ShareGPT một lượt cho LLaMA-Factory (template qwen3_vl_nothink).
"""
from common import FORMS, answer_text, export, export_sharegpt, lf_predict_cmd, rolled, sharegpt

SYSTEM = "You are given one equirectangular 360-degree image. Find the object described by the instruction."


def prompt(row):
    return f"Instruction: {row['command']}\n{FORMS}"


def to_input(row):
    row = rolled(row)  # heading ở giữa ảnh (ruling 22) -> init_theta = 0
    y, p, w, h = row["targets"][0] if row["targets"] else (0.0, 0.0, 0.0, 0.0)
    bw, bh = w / 360.0, h / 180.0
    clip = lambda v: min(max(v, 0.0), 1.0)
    return {"id": row["id"], "image": row["image"], "instruction": row["command"], "category": row["type"],
            "width": 2048, "height": 1024, "init_theta": row.get("heading", 0.0), "init_phi": 0.0,
            "target_theta": y, "target_phi": p,
            "box_x": clip((y + 180.0) / 360.0 - bw / 2), "box_y": clip((90.0 - p) / 180.0 - bh / 2),
            "box_w": bw, "box_h": bh, "prompt": prompt(row)}


def make_sft(row):
    row = rolled(row)
    return sharegpt(row, SYSTEM, prompt(row), answer_text(row))


def run_cmd(split, ckpt, adapter=None):
    # Không có lệnh gốc: dùng LLaMA-Factory như hstar/README.md dòng 89-90. Qwen3-VL-*-Instruct -> template qwen3_vl_nothink
    # (qwen3_vl dành cho bản Thinking: thêm khối <think> rỗng vào nhãn SFT mà bản Instruct không có).
    return lf_predict_cmd("panoseeker", split, ckpt, "qwen3_vl_nothink", adapter)


if __name__ == "__main__":
    import sys
    print(export("panoseeker", sys.argv[1], to_input), export_sharegpt("panoseeker", sys.argv[1], make_sft))
