"""EAGLE-360 (Qwen3-VL + Rolling RoPE, repos/EAGLE-360).

Đầu vào: test.json của eval.py (eval.py:353-357, 320-332): mỗi mục có `panoramic_image`, `question` (hoặc
`conversations` kiểu ShareGPT với `<panoramic_image>`), `metadata.{azimuth_degrees, elevation_degrees, bbox_*}`.
Quy ước góc: KHÔNG khác của mình. eval.py:109-113 "azimuth in [-180, 180], 0 is forward, positive is right",
"elevation positive is up", và rotate_panorama_and_crop (eval.py:58-79) dùng u = arctan2 -> x ảnh = u/2pi + 0.5,
tức azimuth 0 ở giữa ảnh, dương sang phải, giống pipeline/geo.py. Không phải đổi gì.
Mô hình gốc trả lời `<answer>- Azimuth: X°\n- Elevation: Y°</answer>` (eval.py:155-160); `common.parse_answer` đọc được khuôn này.
Lệch so với repo gốc (ruling 21, không sửa repos/ tại chỗ): competitors/eagle360_eval.patch (a) thêm `id`, `responses` vào mỗi
mục `detailed_results` (eval.py:504-526 gốc chỉ giữ pred_az/pred_el của bộ trích xuất chặt) và (b) thay lời nhắc lượt cuối
FINAL_TURN_PROMPT_TEMPLATE (eval.py:155-160, ép Azimuth/Elevation) bằng lời nhắc cho phép 4 dạng đáp án (common.FORMS), và (c) thêm
vào mục "# Response Format" của SYSTEM_PROMPT câu cho phép 4 dạng trong <answer> (tên tham số azimuth/elevation của công cụ giữ nguyên:
đó là đầu vào công cụ, cùng quy ước góc với mình).
Ảnh vào là ảnh đã cuộn theo heading (common.rolled). Đọc dự đoán bằng `from_eval_json` rồi `common.write_pred`; MỘT bộ đọc chung `common.parse_answer` cho mọi đối thủ (khuôn Azimuth/Elevation chỉ là phương án
cuối, trên phần <answer>). Repo chỉ có eval.py, không có mã train: SFT "chỉ đáp án cuối" (mức thấp) dùng bản ghi `make_sft` với trainer ngoài
(giả định ms-swift/LLaMA-Factory, chọn ở bước 6); GRPO mức cao dùng thưởng = score_one, chưa có trong repo.
"""
import json

from common import FORMS, answer_text, center_bfov, cli, rolled


def question(row):
    return (f"This is a 360-degree panoramic image. I need to locate: {row['command']}. "
            f"Give your final answer inside <answer></answer>.\n{FORMS}")


def to_input(row):
    row = rolled(row)  # heading ở giữa ảnh (ruling 22)
    y, p, w, h = center_bfov(row)
    return {"id": row["id"], "panoramic_image": row["image"], "image_id": row["scene"], "question": question(row),
            "metadata": {"object_label": row["command"], "azimuth_degrees": y, "elevation_degrees": p,
                         "bbox_width_degrees": w, "bbox_height_degrees": h,
                         "bbox_diagonal_degrees": (w * w + h * h) ** 0.5}}


def make_sft(row):
    """Một bản ghi SFT chỉ-đáp-án-cuối: think rỗng + answer (eval.py:303-309 chấp nhận `conversations` + `<panoramic_image>`)."""
    row = rolled(row)
    return {"id": row["id"], "panoramic_image": row["image"],
            "conversations": [{"from": "human", "value": "<panoramic_image>\n" + question(row)},
                              {"from": "gpt", "value": f"<think>\n</think>\n<answer>{answer_text(row)}</answer>"}]}


def from_eval_json(path):
    """File kết quả của eval.py ĐÃ VÁ (eagle360_eval.patch) -> {id: văn bản thô} cho common.write_pred.
    Lấy câu trả lời cuối có <answer> trong `responses`, không có thì lấy câu cuối. Mẫu eval.py bỏ qua (thiếu ảnh/câu hỏi)
    không có trong file: write_pred ghi chúng là invalid (không bỏ dòng)."""
    with open(path, encoding="utf8") as f:
        res = json.load(f)["detailed_results"]
    out = {}
    for r in res:
        resp = r["responses"]
        out[r["id"]] = next((x for x in reversed(resp) if "<answer>" in x), resp[-1] if resp else "")
    return out


PATCH = "competitors/eagle360_eval.patch"


def run_cmd(split, ckpt):
    # README.md "Running Evaluation": eval.py --model --test_file --pano_dir; ảnh = {pano_dir}/{panoramic_image}.
    # eval.py gốc không lưu văn bản thô/id và ép lượt cuối trả Azimuth/Elevation, nên vá bằng PATCH trước (idempotent:
    # nếu vá ngược áp được thì đã vá rồi). Dùng `patch`, không dùng `git apply`: trên server repos/ nằm trong repo git
    # ViPanoSeek, `git apply` chạy từ thư mục con lặng lẽ bỏ qua eval.py (20/10). Kết quả: repos/EAGLE-360/eval_<model>_<time>.json -> from_eval_json.
    return (f"python competitors/eagle360.py {split} && R=$PWD && cd repos/EAGLE-360 && "
            f"(patch -p1 -R -f -s --dry-run < \"$R/{PATCH}\" >/dev/null 2>&1 || patch -p1 -f -s < \"$R/{PATCH}\") && "
            f"python eval.py --model {ckpt} --test_file \"$R/out/competitors/eagle360_{split}.json\" --pano_dir \"$R\"")


if __name__ == "__main__":
    cli("eagle360", to_input, jsonl=False)
