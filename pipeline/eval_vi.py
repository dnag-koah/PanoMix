"""Chấm pipeline trên ViPanoSeek-Bench hoặc PanoMix.
    python eval_vi.py --method hybrid --split dev --fast
    python eval_vi.py --compare ../results/vi_test_detector.json ../results/vi_test_hybrid.json
    python eval_vi.py --method hybrid --ann ../mix/suites/S3_test.jsonl --img-root ..   # -> results/mix_S3_hybrid.json
    python eval_vi.py --ann ../mix/suites/S3_test.jsonl --pred ../out/x.jsonl --name eagle360_train
`--ann`: dùng MỌI dòng của file; chỉ lọc theo trường `split` khi `--split` được nêu rõ.
Không có `--ann`: đọc bench_vi/annotations.jsonl và lọc `--split` (mặc định dev), ghi results/vi_*.json như cũ.
`--pred`: chấm file dự đoán jsonl {id, status, targets, sec?} (không chạy find); mọi id của ann phải có
dự đoán và ngược lại. Tên phương pháp ở file ra: `--name` (tự do, vd tên đối thủ), mặc định `--method`.
Có `--ann`/`--pred` thì file ra là results/mix_<bộ>_<tên>.json (bộ = tên file ann bỏ `_test`), hoặc `--out`.
"""
import argparse, json, math, os, sys, time

from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from geo import point_in_bfov  # noqa: E402

BENCH = os.path.join(HERE, "..", "bench_vi")
METHODS = {
    "detector": dict(use_relation=False, use_ego=False, use_verify=False),
    "hybrid": dict(),
    "hybrid_norel": dict(use_relation=False),
    "hybrid_noverify": dict(use_verify=False),
    "hybrid_noego": dict(use_ego=False),
    # Ours-train: chạy với --model train/ckpt/gdino_mix (detector đã fine-tune); verifier Qwen LoRA (Task 2B.5 bước 6)
    "ours_train": dict(verify_backend="qwen:" + os.path.join(HERE, "..", "train", "ckpt", "qwen_verify")),
}
# Task 2B.7 bước 6: ablation của Ours-train (detector + verifier đã train, chạy với --model train/ckpt/gdino_mix) và Ours-zero bằng
# Qwen3-VL-4B gốc thay Claude (không có API key, người dùng chọn 24/10; chạy với detector zero-shot mặc định)
METHODS.update({f"ours_train_{k}": dict(METHODS["ours_train"], **v) for k, v in
                {"norel": dict(use_relation=False), "noverify": dict(use_verify=False), "noego": dict(use_ego=False)}.items()})
METHODS["ours_zero"] = dict(verify_backend="qwen:Qwen/Qwen3-VL-4B-Instruct", verify_all=False)
# Ours-train v2 (25/10, sau test lần 1, chọn trên dev): verifier v2 (toàn cảnh + tile, có ALL; train/run_verify_v2.sh).
# Nạp thẳng adapter LoRA (= checkpoint-987, tốt nhất trên dev): transformers + peft tự nạp mô hình gốc; bước gộp lỗi vì đầy đĩa
METHODS["ours_train_v2"] = dict(verify_backend="qwen2:" + os.path.join(HERE, "..", "train", "ckpt", "qwen_verify_v2_lora"))
METHODS["ours_train_v2_norel"] = dict(METHODS["ours_train_v2"], use_relation=False)
# Ours-train v3 (27/10, Task 2B.9, chọn trên dev bằng opt_dev.py): v2 bỏ quan hệ, chạy KHÔNG --fast = detector 20 view, ảnh vào
# GDINO 800 (mặc định processor), ABSENT_THR 0,20 ("full800" của opt_dev, dev 77,49). Test lần ba.
METHODS["ours_train_v3"] = METHODS["ours_train_v2_norel"]
# Feedback D2 (29/10): bảng 2×2 {GDINO gốc, gdino_mix} × {không, có verifier v2}, cùng cấu hình v3 (20 view, 800, bỏ quan hệ,
# giữ lọc hướng). Ô có verifier: ours_train_v3; ô không verifier: v3_noverify. Detector chọn bằng --model, tên file bằng --name.
METHODS["v3_noverify"] = dict(METHODS["ours_train_v3"], use_verify=False)


def hit(c, targets):
    return any(point_in_bfov(c["bfov"][0], c["bfov"][1], t) for t in targets)


def score_one(row, res):
    e, s, got = row["expect"], res["status"], res["targets"]
    if e == "one":
        return s == "one" and bool(got) and hit(got[0], row["targets"])
    if e == "all":
        return (s == "all" and all(any(point_in_bfov(c["bfov"][0], c["bfov"][1], t) for c in got) for t in row["targets"])
                and all(hit(c, row["targets"]) for c in got))
    return s == e


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    b01 = sum(x and not y for x, y in zip(a, b))
    b10 = sum(y and not x for x, y in zip(a, b))
    return 1.0 if b01 + b10 == 0 else binomtest(b01, b01 + b10, 0.5).pvalue


def report(rows):
    print("| type | n | đúng % (CI95) |\n|---|---|---|")
    for t in sorted({r["type"] for r in rows}) + ["ALL"]:
        s = [r["ok"] for r in rows if t == "ALL" or r["type"] == t]
        lo, hi = wilson(sum(s), len(s))
        print(f"| {t} | {len(s)} | {100 * sum(s) / len(s):.1f} ({100 * lo:.1f}–{100 * hi:.1f}) |")


def load_rows(ann=None, split=None):
    """ann=None: bench_vi, lọc split (mặc định dev). Có ann: mọi dòng, chỉ lọc khi split được nêu."""
    data = [json.loads(l) for l in open(ann or os.path.join(BENCH, "annotations.jsonl"), encoding="utf8") if l.strip()]
    split = split or (None if ann else "dev")
    return [r for r in data if r["split"] == split] if split else data


def suite_of(ann, split="dev"):
    """S3_test.jsonl -> S3; dev.jsonl -> dev; không ann -> split."""
    return os.path.basename(ann).split(".")[0].replace("_test", "") if ann else split


def img_root_of(ann, img_root=None):
    """--img-root nếu có; không thì gốc repo khi có --ann (ảnh PanoMix tính từ gốc repo), bench_vi khi không."""
    return img_root or (os.path.normpath(os.path.join(HERE, "..")) if ann else BENCH)


def score_pred(data, preds):
    """Chấm các dòng `preds` (jsonl của đối thủ) theo `data`; id phải khớp hai chiều."""
    P = {p["id"]: p for p in preds}
    dup = [i for i in P if sum(p["id"] == i for p in preds) > 1] if len(P) != len(preds) else []
    assert not dup, f"id trùng trong file dự đoán, đầu tiên: {dup[:5]}"
    ids = {r["id"] for r in data}
    miss = [r["id"] for r in data if r["id"] not in P]
    assert not miss, f"thiếu dự đoán cho {len(miss)} id, đầu tiên: {miss[:5]}"
    extra = sorted(set(P) - ids)
    assert not extra, f"dự đoán thừa {len(extra)} id không có trong ann, đầu tiên: {extra[:5]}"
    out = []
    for r in data:
        p = P[r["id"]]
        res = dict(status=p.get("status", "invalid"), targets=p.get("targets") or [])
        out.append(dict(id=r["id"], type=r["type"], expect=r["expect"], status=res["status"], ok=score_one(r, res),
                        targets=res["targets"], say=p.get("say", ""), **({"sec": p["sec"]} if "sec" in p else {})))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--split")
    ap.add_argument("--ann")
    ap.add_argument("--img-root", help="mặc định: gốc repo nếu có --ann (đường dẫn ảnh PanoMix tính từ gốc repo), không thì bench_vi")
    ap.add_argument("--pred")
    ap.add_argument("--name")
    ap.add_argument("--out")
    ap.add_argument("--model", default="grounding-dino-tiny")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args(argv)
    if a.compare:
        A, B = (json.load(open(f, encoding="utf8"))["rows"] for f in a.compare)
        assert [r["id"] for r in A] == [r["id"] for r in B], "hai file phải cùng tập lệnh"
        print("McNemar p =", mcnemar([r["ok"] for r in A], [r["ok"] for r in B]))
        return
    data = load_rows(a.ann, a.split)
    img_root = img_root_of(a.ann, a.img_root)
    name = a.name or a.method
    assert name, "cần --method hoặc --name"
    mix = bool(a.ann or a.pred)
    if mix:
        path = a.out or os.path.join(HERE, "..", "results", f"mix_{suite_of(a.ann, a.split or 'dev')}_{name}.json")
    else:
        path = a.out or os.path.join(HERE, "..", "results", f"vi_{a.split or 'dev'}_{a.method}_{a.model}{'_fast' if a.fast else ''}.json")
    t0 = time.time()
    if a.pred:
        out = score_pred(data, [json.loads(l) for l in open(a.pred, encoding="utf8") if l.strip()])
    else:
        assert a.method, "cần --method (hoặc --pred)"
        import detector_baseline as db
        import panospace_baseline as ps
        from find import find
        if a.fast:
            db.VIEWS = db.VIEWS_FAST
        detect = ps.load_box_detector(a.fast, a.model)
        out = []
        for k, r in enumerate(data):
            t1 = time.time()
            res = find(os.path.join(img_root, r["image"]), r["command"], detect, heading=r["heading"], **METHODS[a.method])
            ok = score_one(r, res)
            out.append(dict(id=r["id"], type=r["type"], expect=r["expect"], status=res["status"], ok=ok,
                            targets=res["targets"], say=res["say"], sec=time.time() - t1))
            print(f"[{k + 1}/{len(data)}] {r['type']:8s} {r['expect']:4s}->{res['status']:4s} {'Y' if ok else '-'} {r['command']}", flush=True)
    report(out)
    json.dump(dict(rows=out, sec_total=time.time() - t0), open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
