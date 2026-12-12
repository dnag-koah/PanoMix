"""Task 2B.7 bước 5: chỉnh ABSENT_THR và TOL cho Ours-train trên mix/dev.jsonl, như Task 3.6 bước 5: mỗi lần đổi MỘT tham số,
giữ nếu đúng % dev tăng (bằng thì giữ cũ), tối đa 10 lần, ghi từng lần vào out/ours/tune.log.
CLOSE không chỉnh: nhánh verifier Qwen của find.py không dùng nó. propose/verify được nhớ trong tiến trình (detector không phụ
thuộc ngưỡng vì k cố định; verifier theo đúng tập ứng viên), nên lần sau chỉ tính phần mới.
    cd pipeline && python tune_dev.py --model <train/ckpt/gdino_mix>
    cd pipeline && python tune_dev.py --model <train/ckpt/gdino_mix> --method ours_train_v2   # -> out/ours/dev_tuned_ours_train_v2.json
"""
import argparse, json, os, time

import eval_vi as E  # noqa: E402 (thêm experiments/ vào sys.path)
import detector_baseline as db
import find as F
import geo
import panospace_baseline as ps

# (tham số, các giá trị thử theo thứ tự); giá trị đầu đã tăng thì bỏ giá trị sau
STEPS = [("ABSENT_THR", [0.25, 0.35]), ("near_k", [2.0, 1.0]), ("opposite_min", [120, 150]), ("ego_half", [75, 45]),
         ("on_high", [1.0]), ("on_low", [0.5])]
MAX_TRIES = 10
# --resume: lượt 1 dùng hết STEPS sau 7 lần mà lần cuối vẫn tăng -> đi tiếp theo hướng đã tăng, dùng nốt số lần còn lại
REFINE = [("ABSENT_THR", [0.20]), ("opposite_min", [105]), ("on_low", [0.75])]
# Ours-train v2 (26/10): bắt đầu từ ngưỡng đã chỉnh cho v1, thử hai phía quanh mỗi giá trị
STEPS_V2 = [("ABSENT_THR", [0.15, 0.25]), ("near_k", [2.0, 1.0]), ("opposite_min", [90, 120]), ("ego_half", [60, 90]),
            ("on_high", [1.0]), ("on_low", [0.75])]
OUT = os.path.join(E.HERE, "..", "out", "ours")


def memo(fn, key):
    seen = {}

    def wrapped(*a, **kw):
        k = key(*a, **kw)
        if k not in seen:
            seen[k] = fn(*a, **kw)
        return seen[k]
    return wrapped


def get(p):
    return F.ABSENT_THR if p == "ABSENT_THR" else geo.TOL[p]


def put(p, v):
    if p == "ABSENT_THR":
        F.ABSENT_THR = v
    else:
        geo.TOL[p] = v


def run(data, root, detect, kw):
    out = []
    for r in data:
        res = F.find(os.path.join(root, r["image"]), r["command"], detect, heading=r["heading"], **kw)
        out.append(dict(id=r["id"], type=r["type"], expect=r["expect"], status=res["status"], ok=E.score_one(r, res),
                        targets=res["targets"], say=res["say"]))
    return out


def acc(rows):
    by = {}
    for r in rows:
        by.setdefault(r["type"], []).append(r["ok"])
    return 100 * sum(r["ok"] for r in rows) / len(rows), {t: round(100 * sum(v) / len(v), 1) for t, v in sorted(by.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ann", default=os.path.join(E.HERE, "..", "mix", "dev.jsonl"))
    ap.add_argument("--resume", action="store_true", help="bắt đầu từ ngưỡng và số lần đã lưu ở dev_tuned.json, thử REFINE")
    ap.add_argument("--method", default="ours_train", help="phương pháp trong eval_vi.METHODS; khác ours_train thì thử STEPS_V2")
    a = ap.parse_args()
    kw = E.METHODS[a.method]
    steps, tries = (STEPS, 0) if a.method == "ours_train" else (STEPS_V2, 0)
    saved = os.path.join(OUT, "dev_tuned.json" if a.method == "ours_train" else f"dev_tuned_{a.method}.json")
    if a.resume:
        prev = json.load(open(saved, encoding="utf8"))
        put("ABSENT_THR", prev["ABSENT_THR"])
        geo.TOL.update(prev["TOL"])
        steps, tries = REFINE, prev["tries"]
    os.makedirs(OUT, exist_ok=True)
    data, root = E.load_rows(a.ann, None), E.img_root_of(a.ann, None)
    db.VIEWS = db.VIEWS_FAST
    detect = ps.load_box_detector(True, a.model)
    F.propose = memo(F.propose, lambda img, phrase, det, k=10: (img, phrase, k))
    F.verify = memo(F.verify, lambda img, cmd, cands, backend="claude", heading=0.0: (img, cmd, tuple(tuple(c["bfov"]) for c in cands), backend, heading))
    log = open(os.path.join(OUT, "tune.log"), "a", encoding="utf8")

    def note(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    t = time.time()
    best_rows = run(data, root, detect, kw)
    best, by = acc(best_rows)
    note(f"{a.method} mốc ABSENT_THR={F.ABSENT_THR} TOL={geo.TOL}: {best:.2f}% {by} ({time.time() - t:.0f} s)")
    for p, values in steps:
        for v in values:
            if tries == MAX_TRIES:
                break
            tries += 1
            old = get(p)
            put(p, v)
            t = time.time()
            rows = run(data, root, detect, kw)
            s, by = acc(rows)
            keep = s > best
            note(f"lần {tries}: {p} {old} -> {v}: {best:.2f}% -> {s:.2f}% {'GIỮ' if keep else 'bỏ'} {by} ({time.time() - t:.0f} s)")
            if keep:
                best, best_rows = s, rows
                break
            put(p, old)
    note(f"chốt ABSENT_THR={F.ABSENT_THR} TOL={geo.TOL}: {best:.2f}% sau {tries} lần")
    t = time.time()
    s, by = acc(run(data, root, detect, dict(kw, use_relation=False)))  # để so: cùng ngưỡng, bỏ luật quan hệ
    note(f"  cùng ngưỡng, bỏ luật quan hệ: {s:.2f}% {by} ({time.time() - t:.0f} s)")
    json.dump(dict(rows=best_rows, ABSENT_THR=F.ABSENT_THR, TOL=geo.TOL, tries=tries), open(saved, "w", encoding="utf8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
