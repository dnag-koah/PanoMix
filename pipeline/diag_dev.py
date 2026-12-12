"""Chẩn đoán Ours-train trên mix/dev.jsonl (25/10, sau test lần 1): so vài biến thể của find và đo độ phủ ứng viên của detector,
CHỈ trên dev. propose/verify nhớ trong tiến trình như tune_dev.py nên các biến thể sau gần như miễn phí.
    cd pipeline && python diag_dev.py --model <train/ckpt/gdino_mix>   -> out/ours/diag.log, out/ours/diag_<biến thể>.json
"""
import argparse, json, os, time

import eval_vi as E  # noqa: E402 (thêm experiments/ vào sys.path)
import detector_baseline as db
import find as F
import panospace_baseline as ps
from geo import in_ego, point_in_bfov
from parse import parse
from tune_dev import OUT, acc, memo

VARIANTS = {"base": {}, "norel": dict(use_relation=False), "allv": dict(all_verify=True),
            "norel_allv": dict(use_relation=False, all_verify=True)}


def coverage(data, root, detect):
    """Dòng expect "one": có ứng viên (sau ngưỡng + lọc hướng, trước lọc quan hệ) trúng đích không -> trần của verifier."""
    by = {}
    for r in data:
        if r["expect"] != "one":
            continue
        img, cmd = os.path.join(root, r["image"]), parse(r["command"])
        cands = [c for c in F.propose(img, cmd.target, detect) if c["score"] >= F.ABSENT_THR]
        if cmd.ego:
            cands = [c for c in cands if in_ego(c["bfov"], r["heading"], cmd.ego)]
        hit = any(point_in_bfov(c["bfov"][0], c["bfov"][1], t) for c in cands for t in r["targets"])
        by.setdefault(r["type"], []).append(hit)
    return {t: round(100 * sum(v) / len(v), 1) for t, v in sorted(by.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", default="ours_train", help="phương pháp gốc trong eval_vi.METHODS, vd ours_train_v2")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args()
    ann = os.path.join(E.HERE, "..", "mix", "dev.jsonl")
    data, root = E.load_rows(ann, None), E.img_root_of(ann, None)
    db.VIEWS = db.VIEWS_FAST
    detect = ps.load_box_detector(True, a.model)
    F.propose = memo(F.propose, lambda img, phrase, det, k=10: (img, phrase, k))
    F.verify = memo(F.verify, lambda img, cmd, cands, backend="claude", heading=0.0: (img, cmd, tuple(tuple(c["bfov"]) for c in cands), backend, heading))
    log = open(os.path.join(OUT, "diag.log"), "a", encoding="utf8")
    for name in a.variants.split(","):
        kw = VARIANTS[name]
        name = f"{a.method}_{name}"
        t, out = time.time(), []
        for r in data:
            res = F.find(os.path.join(root, r["image"]), r["command"], detect, heading=r["heading"],
                         **dict(E.METHODS[a.method], **kw))
            out.append(dict(id=r["id"], type=r["type"], expect=r["expect"], status=res["status"], ok=E.score_one(r, res),
                            targets=res["targets"]))
        s, by = acc(out)
        line = f"{name}: {s:.2f}% {by} ({time.time() - t:.0f} s)"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        json.dump(out, open(os.path.join(OUT, f"diag_{name}.json"), "w", encoding="utf8"), ensure_ascii=False)
    line = f"độ phủ ứng viên (dòng one): {coverage(data, root, detect)}"
    print(line, flush=True)
    log.write(line + "\n")


if __name__ == "__main__":
    main()
