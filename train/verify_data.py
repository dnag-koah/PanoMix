"""Dữ liệu fine-tune VLM xác minh: ứng viên của detector -> tile có đánh số -> đáp án 3 / ASK / NONE.

Khớp lúc chạy (ruling 24): find(verify_backend="qwen:..") đưa verifier MỌI ứng viên còn lại sau lọc hướng/quan hệ/ABSENT_THR,
nên `cands` ở đây nên lấy cùng cách. Dòng expect "all" bị bỏ (find xử lý "tất cả" bằng phân tích lệnh, không qua verifier).

    python train/verify_data.py --model train/ckpt/gdino_mix --fast [--n 20]
ghi train/verify/{train,dev}.json (ShareGPT) + dataset_info.json cho LLaMA-Factory (dataset_dir=train/verify, media_dir=.).
"""
import argparse, collections, functools, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "pipeline"), os.path.join(ROOT, "experiments")]
from geo import point_in_bfov  # noqa: E402
from verify import qwen_prompt, tiles, v2_inputs  # noqa: E402


def make_sample(row, cands, out_dir=os.path.join(HERE, "verify_tiles"), v2=False):
    """cands: kết quả propose() -> {"images": [.jpg], "prompt": str, "answer": str}.
    v1: tile từng ứng viên; dòng expect "all" -> None. v2 (25/10): ảnh toàn cảnh có khung đánh số + tile 320 px; dòng "all"
    -> "ALL: i,j" (các ứng viên trúng đích; không trúng cái nào -> NONE)."""
    if row["expect"] == "all" and not v2:
        return None
    hit = [i for i, c in enumerate(cands, 1) if any(point_in_bfov(c["bfov"][0], c["bfov"][1], t) for t in row.get("targets", []))]
    if row["expect"] == "ask":
        ans = "ASK"
    elif not hit:
        ans = "NONE"
    elif row["expect"] == "all":
        ans = "ALL: " + ",".join(map(str, hit))
    else:
        ans = str(hit[0])  # ponytail: dedupe nên chỉ một ứng viên trúng; nếu nhiều thì lấy cái điểm cao nhất
    img = os.path.join(ROOT, row["image"])
    prompt, ims = (v2_inputs(img, row["command"], cands, row.get("heading") or 0.0) if v2
                   else (qwen_prompt(row["command"], len(cands)), tiles(img, cands)))
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, im in enumerate(ims, 0 if v2 else 1):  # v2: ảnh 0 là toàn cảnh
        paths.append(os.path.join(out_dir, f"{row['id']}_{i}.jpg"))
        im.save(paths[-1], quality=90)
    return {"images": paths, "prompt": prompt, "answer": ans}


def rows_for_verifier(rows, v2=False):
    """v1 bỏ EGO (tile không cho biết vật ở phía nào của robot) và dòng "all". v2 giữ cả hai: ảnh toàn cảnh cuộn theo hướng robot
    cho biết phía, và verifier v2 có đáp án ALL."""
    return rows if v2 else [r for r in rows if r["expect"] != "all" and r["type"] != "EGO"]


def sharegpt(s):
    return {"conversations": [{"from": "human", "value": s["prompt"]}, {"from": "gpt", "value": s["answer"]}],
            "images": [os.path.relpath(p, ROOT).replace(os.sep, "/") for p in s["images"]]}


def main():
    from find import ABSENT_THR
    from propose import propose
    import detector_baseline as db
    import panospace_baseline as ps
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "ckpt", "gdino_mix"))
    ap.add_argument("--fast", action="store_true", help="như eval_vi --fast: VIEWS_FAST, ảnh 512")
    ap.add_argument("--n", type=int, help="chỉ lấy n dòng mỗi tập, để chạy thử")
    ap.add_argument("--out")
    ap.add_argument("--v2", action="store_true", help="verifier v2: toàn cảnh + tile, có ALL, giữ EGO (mặc định ra train/verify_v2)")
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, "verify_v2" if a.v2 else "verify")
    if a.fast:
        db.VIEWS = db.VIEWS_FAST
    # ponytail: project_panorama (repos/EAGLE-360) đọc lại ảnh ERP mỗi view/tile (~13 lần/dòng) -> cache 2 ảnh gần nhất.
    # Chỉ trong tiến trình này; ảnh trả về không bị sửa tại chỗ (cvtColor tạo mảng mới).
    import cv2
    cv2.imread = functools.lru_cache(maxsize=2)(cv2.imread)
    detect = ps.load_box_detector(a.fast, a.model)
    info = {}
    for split in ("train", "dev"):
        rows = rows_for_verifier([json.loads(l) for l in open(os.path.join(ROOT, "mix", f"{split}.jsonl"), encoding="utf8")],
                                 a.v2)[:a.n]
        part = os.path.join(a.out, f"{split}.part.jsonl")  # mỗi dòng xử lý xong ghi ngay -> chạy lại thì làm tiếp
        os.makedirs(a.out, exist_ok=True)
        done = {json.loads(l)["id"] for l in open(part, encoding="utf8")} if os.path.exists(part) else set()
        with open(part, "a", encoding="utf8") as f:
            for k, r in enumerate(rows):
                if r["id"] in done:
                    continue
                # ponytail: cụm từ = cả câu lệnh (như lúc train detector), không qua parse() bằng Claude cho ~16k câu;
                # lúc chạy find dùng cmd.target nên tập ứng viên lúc chạy có thể nhiều vật nhiễu hơn.
                cands = [c for c in propose(os.path.join(ROOT, r["image"]), r["command"], detect) if c["score"] >= ABSENT_THR]
                # không còn ứng viên -> lúc chạy find trả "none" luôn, không gọi verifier: ghi null để bỏ
                smp = sharegpt(make_sample(r, cands, os.path.join(a.out, "tiles", split), a.v2)) if cands else None
                # ứng viên ghi kèm: lần sau dựng lại mẫu không phải chạy lại detector
                f.write(json.dumps({"id": r["id"], "sample": smp, "cands": cands}, ensure_ascii=False) + "\n")
                f.flush()
                if k % 500 == 0:
                    print(split, k, len(rows), flush=True)
        ids = {r["id"] for r in rows}
        got = [x for x in map(json.loads, open(part, encoding="utf8")) if x["id"] in ids]
        out = [x["sample"] for x in got if x["sample"]]
        json.dump(out, open(os.path.join(a.out, f"{split}.json"), "w", encoding="utf8"), ensure_ascii=False)
        info[f"verify_{split}"] = {"file_name": f"{split}.json", "formatting": "sharegpt",
                                   "columns": {"messages": "conversations", "images": "images"}}
        print(split, "rows", len(rows), "samples", len(out), "skip (không ứng viên)", len(got) - len(out),
              "answers", dict(collections.Counter(s["conversations"][1]["value"] for s in out)), flush=True)
    json.dump(info, open(os.path.join(a.out, "dataset_info.json"), "w"), indent=1)


def score_predictions(path):
    """generated_predictions.jsonl của LLaMA-Factory -> độ chính xác verify (đáp án sau parse_choice khớp nhãn)."""
    from verify import parse_choice
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    key = lambda t: (lambda c: (c.reason, c.choice, tuple(c.picks)))(parse_choice(t, 99, allow_all=True))  # noqa: E731
    return sum(key(r["predict"]) == key(r["label"]) for r in rows) / len(rows), len(rows)


if __name__ == "__main__":
    if sys.argv[1:2] == ["score"]:  # python train/verify_data.py score <generated_predictions.jsonl>
        print("acc %.4f n %d" % score_predictions(sys.argv[2]))
    else:
        main()
