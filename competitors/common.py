"""Chung cho các đối thủ: đáp án chuẩn, đọc đáp án mô hình, prompt 4 dạng, ghi file đầu vào.

Quy ước góc (cùng pipeline/geo.py): yaw 0 ở giữa ảnh ERP, dương sang phải, [-180, 180); pitch dương hướng lên.
parse_answer đưa mọi yaw về [-180, 180) nên đầu ra kiểu [0, 360) (H*) vẫn chấm được bằng eval_vi.score_one.

Hướng robot (ruling 22): mọi đối thủ nhận ảnh ERP đã CUỘN NGANG để `heading` nằm giữa ảnh (`rolled`), cả train lẫn test;
đáp án SFT trừ heading (`shift_targets`), `write_pred` cộng heading lại vào yaw dự đoán. Ảnh cuộn cache ở data/mix_rolled/<id>_<heading>.jpg.

Độ phân giải (ruling 25): mọi VLM nhận ảnh tối đa IMAGE_MAX_PIXELS = 2048×1024 điểm ảnh: `image_max_pixels` trong
lf_predict.yaml/lf_sft.yaml (HVS-3B, PanoSeeker-like), vlm_erp.SIZE, PanoWorld config.yaml gốc đã đặt max_pixels 2097160 (≈ bằng).
EAGLE-360 giữ bộ xử lý `panoramic_image` riêng của họ (Rolling RoPE, eval.py:303-311 không có tham số độ phân giải) — không đổi.
"""
import json
import os
import re

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "out/competitors"  # tương đối gốc repo, dấu / để lệnh chạy trên Linux; không commit
ROLLED = "data/mix_rolled"  # ảnh ERP đã cuộn theo heading; không commit
IMAGE_MAX_PIXELS = 2048 * 1024

FORMS = (
    "Angles are in degrees: yaw is 0 at the centre of the equirectangular image (the robot's forward direction), "
    "positive to the right, in [-180, 180); "
    "pitch is positive upward. Answer with exactly one of these four forms and nothing else:\n"
    "1. (yaw, pitch) - the direction of the single object that matches the command, e.g. (35.0, -5.0);\n"
    "2. ALL: (yaw1, pitch1); (yaw2, pitch2) - when the command asks for every instance, list the direction of each;\n"
    "3. ASK - when several different objects match and the command does not say which one;\n"
    "4. NONE - when no such object is in the image."
)

_N = r"[-+]?\d+(?:\.\d+)?"
_K = r"(?:[A-Za-z_]+\s*=\s*)?"  # PanoWorld in "[yaw=-84.2, pitch=-1.0, ...]"
_BF = re.compile(rf"[\[(]\s*{_K}({_N})\s*,\s*{_K}({_N})(?:\s*,\s*{_K}({_N})\s*,\s*{_K}({_N}))?\s*[\])]")


_AZ = re.compile(rf"azimuth[:\s=]+({_N})", re.I)  # khuôn "Azimuth: X / Elevation: Y" gốc của EAGLE-360 (eval.py:155-160)
_EL = re.compile(rf"elevation[:\s=]+({_N})", re.I)


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _bfov(m):
    v = [float(x) if x is not None else 0.0 for x in m.groups()]
    return [wrap180(v[0]), max(-90.0, min(90.0, v[1])), v[2], v[3]]


def parse_answer(text):
    """text -> {"status": one|all|ask|none|invalid, "targets": [{"bfov": [yaw, pitch, xfov, yfov]}]}; không bao giờ ném lỗi."""
    bad = {"status": "invalid", "targets": []}
    try:
        if not isinstance(text, str):
            return bad
        t = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()  # think không được rò vào đáp án
        if re.search(r"<think>", t, re.I):  # think chưa đóng (bị cắt): không có đáp án
            return bad
        m = re.search(r"<answer>(.*?)(?:</answer>|\Z)", t, re.S | re.I)  # <answer> thiếu thẻ đóng vẫn đọc
        t = (m.group(1) if m else t).strip()
        t = re.sub(r"^[1-4]\.\s+", "", t)  # mô hình chép số thứ tự lựa chọn của FORMS: "4. NONE" (Qwen3-VL-4B gốc, 20/10)
        t = t.replace("°", "")  # "(170.0°, -28.0°)": EAGLE-360, HVS-3B (21/10)
        up = t.upper()
        if re.match(r"\W*NONE\b", up):
            return {"status": "none", "targets": []}
        if re.match(r"\W*ASK\b", up):
            return {"status": "ask", "targets": []}
        ms = list(_BF.finditer(t))
        if not ms:  # cuối cùng mới thử khuôn Azimuth/Elevation, chỉ trên phần đáp án
            a, e = _AZ.search(t), _EL.search(t)
            if a and e:
                return {"status": "one", "targets": [{"bfov": [wrap180(float(a.group(1))), max(-90.0, min(90.0, float(e.group(1)))), 0.0, 0.0]}]}
            return bad
        if re.match(r"\W*ALL\b", up):
            return {"status": "all", "targets": [{"bfov": _bfov(m)} for m in ms]}
        return {"status": "one", "targets": [{"bfov": _bfov(ms[0])}]}
    except Exception:
        return bad


def answer_text(row):
    """Đáp án chuẩn cho SFT; parse_answer(answer_text(r)) trả đúng r["expect"]."""
    e = row["expect"]
    pt = lambda b: f"({wrap180(b[0]):.1f}, {b[1]:.1f})"
    if e == "one":
        return pt(row["targets"][0])
    if e == "all":
        return "ALL: " + "; ".join(pt(b) for b in row["targets"])
    return e.upper()


def rows(split):
    """split: train | dev | S1..S6 -> các dòng của mix/."""
    p = os.path.join(ROOT, "mix", f"{split}.jsonl" if split in ("train", "dev") else os.path.join("suites", f"{split}_test.jsonl"))
    return [json.loads(l) for l in open(p, encoding="utf8") if l.strip()]


def shift_targets(row):
    """Bản sao `row` với yaw đích trừ heading (khung ảnh đã cuộn: heading ở giữa ảnh), heading = 0."""
    h = row.get("heading") or 0.0
    return dict(row, heading=0.0, targets=[[wrap180(t[0] - h)] + list(t[1:]) for t in row["targets"]])


def rolled(row):
    """`shift_targets(row)` + ảnh ERP cuộn ngang để cột của yaw = heading thành cột giữa. heading 0 -> ảnh gốc.
    Ảnh tạo khi cần, cache {ROLLED}/<id>_<heading>.jpg (đường dẫn trả về tương đối gốc repo)."""
    h = row.get("heading") or 0.0
    if not h:
        return dict(row)
    path = f"{ROLLED}/{row['id']}_{h:.2f}.jpg"  # khoá theo id + heading: build lại không dùng nhầm ảnh cuộn cũ
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        with Image.open(os.path.join(ROOT, row["image"])) as im:
            a = np.asarray(im.convert("RGB"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        Image.fromarray(np.roll(a, -round(h / 360.0 * a.shape[1]), axis=1)).save(full, quality=95)
    return dict(shift_targets(row), image=path)


def write_pred(rows, raw_by_id, path, sec_by_id=None):
    """Bộ ghi dự đoán chung cho mọi đối thủ: `raw_by_id` {id: văn bản thô của mô hình} -> jsonl {id, status, targets[, sec]}
    theo thứ tự `rows`. id thiếu -> status invalid (không bỏ dòng); yaw dự đoán (trong khung đã cuộn) cộng heading của dòng."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for r in rows:
            p = parse_answer(raw_by_id[r["id"]]) if r["id"] in raw_by_id else {"status": "invalid", "targets": []}
            h = r.get("heading") or 0.0
            for t in p["targets"]:
                t["bfov"][0] = wrap180(t["bfov"][0] + h)
            d = {"id": r["id"], **p}
            if sec_by_id and r["id"] in sec_by_id:
                d["sec"] = sec_by_id[r["id"]]
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return path


def center_bfov(row):
    return row["targets"][0] if row["targets"] else [0.0, 0.0, 0.0, 0.0]


def export(name, split, fn, jsonl=True):
    """Ghi fn(row) của cả split ra out/competitors/{name}_{split}.json[l]; trả đường dẫn (tương đối gốc repo)."""
    path = f"{OUT}/{name}_{split}.{'jsonl' if jsonl else 'json'}"
    os.makedirs(os.path.join(ROOT, OUT), exist_ok=True)
    data = [fn(r) for r in rows(split)]
    with open(os.path.join(ROOT, path), "w", encoding="utf8") as f:
        if jsonl:
            f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in data)
        else:
            json.dump(data, f, ensure_ascii=False, indent=1)
    return path


def cli(name, fn, jsonl=True):
    """`python competitors/<name>.py <split>` ghi file đầu vào của đối thủ cho split đó."""
    import sys
    print(export(name, sys.argv[1], fn, jsonl))


def sharegpt(row, system, human, gpt):
    """Bản ghi ShareGPT của LLaMA-Factory (cùng khung data/hstar_train/hos-sft/hos_sft_sharegpt.jsonl)."""
    return {"id": row["id"], "conversations": [{"from": "human", "value": "<image>\n" + human}, {"from": "gpt", "value": gpt}],
            "images": [row["image"]], "system": system}


def export_sharegpt(name, split, fn):
    """Ghi out/competitors/{name}_sft_{split}.json + dataset_info.json cho LLaMA-Factory (dataset_dir=out/competitors, media_dir=.)."""
    path = export(f"{name}_sft", split, fn, jsonl=False)
    info_path = os.path.join(ROOT, OUT, "dataset_info.json")
    info = {}
    if os.path.exists(info_path):
        with open(info_path, encoding="utf8") as f:
            info = json.load(f)
    info[f"{name}_sft_{split}"] = {
        "file_name": os.path.basename(path), "formatting": "sharegpt",
        "columns": {"messages": "conversations", "images": "images", "system": "system"},
        "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}
    with open(info_path, "w", encoding="utf8") as f:
        json.dump(info, f, indent=1)
    return path


def lf_sft_cmd(name, ckpt, template, out):
    """LLaMA-Factory SFT LoRA trên out/competitors/{name}_sft_train.json (dev để chọn checkpoint); khung competitors/lf_sft.yaml."""
    return (f"python competitors/{name}.py train && python competitors/{name}.py dev && llamafactory-cli train competitors/lf_sft.yaml "
            f"model_name_or_path={ckpt} template={template} dataset_dir={OUT} media_dir=. dataset={name}_sft_train "
            f"eval_dataset={name}_sft_dev output_dir={out}")


def lf_predict_cmd(name, split, ckpt, template, adapter=None):
    """LLaMA-Factory 0.9.x: sinh đáp án trên một split. Dùng competitors/lf_predict.yaml, các khoá còn lại ghi đè dạng key=value
    sau đường dẫn YAML (chỉ chạy được theo thứ tự này); tập dữ liệu qua `eval_dataset=` (không phải `dataset=`).
    `ckpt` phải là checkpoint đã gộp; nếu là LoRA chưa gộp thì ckpt = mô hình gốc và truyền `adapter` = thư mục LoRA.
    Kết quả out/competitors/{name}_pred_{split}/generated_predictions.jsonl -> common.from_lf_predictions."""
    lora = f" adapter_name_or_path={adapter} finetuning_type=lora" if adapter else ""
    return (f"python competitors/{name}.py {split} && llamafactory-cli train competitors/lf_predict.yaml "
            f"model_name_or_path={ckpt}{lora} template={template} dataset_dir={OUT} media_dir=. "
            f"eval_dataset={name}_sft_{split} output_dir={OUT}/{name}_pred_{split}")


def from_lf_predictions(path, rows):
    """generated_predictions.jsonl của LLaMA-Factory ({prompt, predict, label}, cùng thứ tự `rows` = rows(split)) -> {id: văn bản}.
    Không có id trong file nên ghép theo thứ tự và kiểm: số dòng bằng nhau và label mỗi dòng là đáp án của đúng dòng đó
    (bắt LLaMA-Factory bỏ/xáo mẫu)."""
    with open(path, encoding="utf8") as f:
        preds = [json.loads(l) for l in f if l.strip()]
    assert len(preds) == len(rows), f"{len(preds)} dự đoán cho {len(rows)} dòng: LLaMA-Factory đã bỏ mẫu?"
    for p, r in zip(preds, rows):
        assert parse_answer(p["label"]) == parse_answer(answer_text(shift_targets(r))), f"label lệch ở {r['id']}: {p['label']!r}"
    return {r["id"]: p["predict"] for p, r in zip(preds, rows)}


def main(argv=None):
    """python competitors/common.py <split> <lf|eagle360|panoworld> <file kết quả> <out.jsonl>: ghi dự đoán qua write_pred."""
    import sys
    split, kind, src, out = argv or sys.argv[1:]
    R = rows(split)
    if kind == "lf":
        raw = from_lf_predictions(src, R)
    elif kind == "eagle360":  # src có thể là nhiều file eval_*.json ngăn bởi dấu phẩy (chạy chia phần, zs_eagle.sh)
        from eagle360 import from_eval_json
        raw = {k: v for f in src.split(",") for k, v in from_eval_json(f).items()}
    else:
        from panoworld import from_log
        raw = from_log(src)
    print(write_pred(R, raw, out))


if __name__ == "__main__":
    main()
