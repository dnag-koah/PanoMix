"""PanoWorld (Qwen3.5-VL + ERP adapter, repos/PanoWorld/train_copy).

Đầu vào: jsonl kiểu PanoSpace-Bench (xem data/panospace/test.jsonl, train_copy/data/data.py:_collect_images / _build_messages_from_record):
`item_id, scene_id, task_id, answer_format, image_path, image_paths, question, answer, answer_text, options, metadata`.
Bản ghi không có `messages` thì `question` là lượt user, `answer`/`answer_text` là lượt assistant.
Quy ước góc: KHÔNG khác. System prompt của họ (config/system_prompts/erp_mutilmodal_prompts.txt) ghi tâm ảnh = hướng trước,
yaw dương sang phải, yaw trong [-180, 180), pitch dương lên; BFOV = [yaw, pitch, x_fov, y_fov] (answer của PanoSpace-Bench cũng trong [-180, 180)).
`answer_format` đặt "free_text" (không dùng "bfov_regression") để trainer của họ không cố parse BFOV; dự đoán lấy từ train.log
(eval_print_predictions: true) bằng `from_log` rồi `common.write_pred` (parse_answer + cộng heading). `parse_answer` đọc luôn dạng gốc "[yaw=.., pitch=.., ..]".
"""
import json
import re

from common import FORMS, answer_text, cli, rolled


def to_input(row):
    row = rolled(row)  # heading ở giữa ảnh (ruling 22)
    q = (f"Find: {row['command']}. In this ERP image, give the direction of the target "
         f"(a BFOV [yaw, pitch, x_fov, y_fov] may be reduced to its centre).\n{FORMS}")
    a = answer_text(row)
    return {"item_id": row["id"], "scene_id": row["scene"], "task_id": "referring_grounding_bfov",
            "answer_format": "free_text", "image_path": row["image"], "image_paths": [], "question": q,
            "answer": a, "answer_text": a, "options": [],
            "metadata": {"target_ref": row["command"], "target_bfov": row["targets"][0] if row["targets"] else None}}


def make_sft(row):
    """Một dòng train_jsonl (cùng khung với to_input; dòng đánh giá và dòng train khác nhau chỉ ở cách dùng answer_text)."""
    return to_input(row)


def from_log(path):
    """train.log (eval_print_predictions: true) -> {item_id: pred_raw} cho common.write_pred. Dòng in ở
    train_copy/utils.py:733-821: `[eval-sample] item_id=<id> task_id=.. type=.. pred_raw=<chuỗi JSON> pred_extracted=..`;
    bản chạy thật (21/10) có thêm `rank=0 ` trước item_id, không có task_id."""
    out = {}
    with open(path, encoding="utf8", errors="replace") as f:
        for line in f:
            m = re.search(r"\[eval-sample\] (?:\S+ )*?item_id=(\S+) .*?pred_raw=", line)
            if m:
                out[m.group(1)] = json.JSONDecoder().raw_decode(line, m.end())[0]
    return out


def run_cmd(split, ckpt, int8=False):
    # README.md mục "2. Run PanoSpace-Bench Inference" (dòng ~123-152): sửa config/config.yaml
    # (model.name_or_path, data.eval_jsonl, data.image_root, run.do_train=false, run.do_eval=true) rồi bash train.sh.
    # Mức thấp/cao: mục "3. Train PanoWorld" (run.do_train=true, data.train_jsonl=out/competitors/panoworld_train.jsonl).
    # int8=True (D8, 20/10): bf16 ~17,5 GB không vừa 16 GB -> competitors/panoworld_int8.py (train.py gốc, nạp 8-bit), không
    # deepspeed/wandb, batch đánh giá 1; log -> out/competitors/panoworld_{split}.log cho from_log.
    extra = ("c['training'].update(deepspeed=None, report_to='none', per_device_eval_batch_size=1); " if int8 else "")
    patch = (f"import yaml; c = yaml.safe_load(open('config/config.yaml')); c['model']['name_or_path'] = '{ckpt}'; "
             f"c['data'].update(eval_jsonl='../../../out/competitors/panoworld_{split}.jsonl', image_root='../../..'); "
             f"c['run'].update(do_train=False, do_eval=True); {extra}yaml.safe_dump(c, open('config/config_{split}.yaml', 'w'))")
    prep = f"python competitors/panoworld.py {split} && (cd repos/PanoWorld/train_copy && python -c \"{patch}\")"
    if int8:
        return f"{prep} && python competitors/panoworld_int8.py config/config_{split}.yaml > out/competitors/panoworld_{split}.log 2>&1"
    return f"{prep} && cd repos/PanoWorld/train_copy && GPU_DEVICES=0 GPU_NUM=1 CONFIG_PATH=config/config_{split}.yaml bash train.sh"


if __name__ == "__main__":
    cli("panoworld", to_input)
