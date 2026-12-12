"""Task 2B.9 (27/10, sau test lần 3): trần detector so với verifier của Ours-train v3 trên dev (dữ liệu như opt_dev.py), để chọn
hướng tiếp lên 80% mà không nhìn test. Mỗi dòng: chạy find v3 (full800, ABSENT_THR 0,20, bỏ quan hệ) và lưu 30 ứng viên đầu (sau
lọc hướng). "Trần" = độ đúng nếu verifier hoàn hảo trên ứng viên (k, ngưỡng): one = có ứng viên trúng đích; none = đúng (verifier
trả NONE); all = mọi đích có ứng viên; ask = >= 2 ứng viên trúng đích. Không chạy lại verifier cho (k, ngưỡng) khác.
    cd pipeline && python oracle_dev.py --model ../train/ckpt/gdino_mix   -> out/ours/oracle_dev.json, oracle_dev.log
"""
import argparse, json, os, time

import eval_vi as E  # noqa: E402 (thêm experiments/ vào sys.path)
import detector_baseline as db
import find as F
import panospace_baseline as ps
from geo import in_ego, point_in_bfov
from opt_dev import SUITE
from tune_dev import OUT, memo

GRID = [(10, 0.20), (20, 0.20), (20, 0.10), (30, 0.05)]


def ceiling(r, cands, k, thr):
    c = [x for x in cands[:k] if x["score"] >= thr]
    hits = [[point_in_bfov(x["bfov"][0], x["bfov"][1], t) for t in r["targets"]] for x in c]
    if r["expect"] == "none":
        return True
    if r["expect"] == "one":
        return any(any(h) for h in hits)
    if r["expect"] == "all":
        return all(any(h[i] for h in hits) for i in range(len(r["targets"])))
    return sum(any(h) for h in hits) >= 2  # ask


def report(rows, note):
    """Theo loại và theo bộ: v3 thật, trần ở từng (k, ngưỡng)."""
    def mean(v):
        return round(100 * sum(v) / max(len(v), 1), 1)
    keys = ["v3"] + [f"k{k}@{t}" for k, t in GRID]
    for name, group in [("loại", lambda r: r["type"]), ("bộ", lambda r: SUITE[r["type"]] + ("" if not r["train"] else "+train"))]:
        by = {}
        for r in rows:
            by.setdefault(group(r), []).append(r)
        note(f"| {name} | n | " + " | ".join(keys) + " |")
        for g, rs in sorted(by.items()):
            note(f"| {g} | {len(rs)} | {mean([r['ok'] for r in rs])} | " +
                 " | ".join(str(mean([r['ceil'][i] for r in rs])) for i in range(len(GRID))) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mix = os.path.join(E.HERE, "..", "mix")
    data = [r for r in E.load_rows(os.path.join(mix, "dev.jsonl")) if r["type"] in SUITE]
    data += [dict(r, train=True) for r in E.load_rows(os.path.join(mix, "train.jsonl")) if r["type"] == "HOS"]
    root = E.img_root_of(os.path.join(mix, "dev.jsonl"))
    for r in data:
        F.parse(r["command"])
    db.VIEWS = db.VIEWS_FULL  # = eval_vi không --fast (ours_train_v3)
    detect = ps.load_box_detector(False, a.model)
    top = memo(F.propose, lambda img, phrase, det, k=10: (img, phrase))
    F.propose = lambda img, phrase, det, k=10: top(img, phrase, det, k=30)[:k]  # dedupe tham lam: k đầu của 30 = gọi với k
    log = open(os.path.join(OUT, "oracle_dev.log"), "a", encoding="utf8")

    def note(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    note(f"== oracle_dev ours_train_v3, {len(data)} dòng, {time.strftime('%F %T')}")
    t, rows = time.time(), []
    for i, r in enumerate(data):
        img = os.path.join(root, r["image"])
        res = F.find(img, r["command"], detect, heading=r["heading"], **E.METHODS["ours_train_v3"])
        cmd = F.parse(r["command"])
        cands = F.propose(img, cmd.target, detect, k=30)
        if cmd.ego:
            cands = [c for c in cands if in_ego(c["bfov"], r["heading"], cmd.ego)]
        rows.append(dict(id=r["id"], type=r["type"], expect=r["expect"], train=r.get("train", False), status=res["status"],
                         ok=E.score_one(r, res), got=res["targets"], gt=r["targets"], cands=cands,
                         ceil=[ceiling(r, cands, k, thr) for k, thr in GRID]))
        if i % 200 == 0:
            print(f"[{i}/{len(data)}] {time.time() - t:.0f} s", flush=True)
    report(rows, note)
    json.dump(rows, open(os.path.join(OUT, "oracle_dev.json"), "w", encoding="utf8"), ensure_ascii=False)
    note(f"({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
