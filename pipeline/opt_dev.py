"""Task 2B.9 (hướng A, 26/10): chỉnh các nút LÚC CHẠY của Ours-train v2 bỏ quan hệ trên dev, không train lại.
Điểm chọn = trung bình 6 bộ như test (mix/suites): S1 UNIQ · S2 ALLO · S3 EGO+MULTIHOP · S4 HOS · S5 NONE+PRESENT · S6 MULTI
(dòng PW không có trong test nên bỏ). S4 dev chỉ 20 câu nên gộp thêm 165 câu HOS của train: detector chưa thấy chúng (det_rows
bỏ H*), verifier v2 thì đã thấy -> S4 nghiêng lạc quan, log ghi riêng HOS dev. Mỗi nút thử mọi giá trị, giữ giá trị tốt nhất nếu
hơn mốc >= MARGIN điểm (lọc nhiễu), lần lượt theo KNOBS. propose/verify nhớ trong tiến trình như tune_dev.py.
    cd pipeline && python opt_dev.py --model ../train/ckpt/gdino_mix   -> out/ours/opt_dev.log, out/ours/opt_dev.json
    lượt 2 (26/10 tối): --start '{"det": "full800"}' --knobs thr,det2   (ABSENT_THR cho detector mới; ảnh 1024 / FoV 75)
"""
import argparse, json, os, time

import eval_vi as E  # noqa: E402 (thêm experiments/ vào sys.path)
import detector_baseline as db
import find as F
import panospace_baseline as ps
from tune_dev import OUT, memo

SUITE = {"UNIQ": "S1", "ALLO": "S2", "EGO": "S3", "MULTIHOP": "S3", "HOS": "S4", "NONE": "S5", "PRESENT": "S5", "MULTI": "S6"}
# detector: (view, ảnh vào GDINO: 512 như lúc chỉnh ngưỡng / None = 800 mặc định của processor / 1024, cỡ view chiếu, FoV view)
DET = {"fast": (db.VIEWS_FAST, 512, 640, 100), "fast800": (db.VIEWS_FAST, None, 640, 100), "full": (db.VIEWS_FULL, 512, 640, 100),
       "full800": (db.VIEWS_FULL, None, 640, 100), "full1024": (db.VIEWS_FULL, 1024, 1024, 100),
       "full800f75": (db.VIEWS_FULL, None, 640, 75)}  # ảnh H* rộng 3840–5760 px: view 1024 / FoV 75 có thêm chi tiết thật
KNOBS = {"det": ("det", ["fast", "fast800", "full", "full800"]), "phrase": ("phrase", ["target", "command"]),
         "all_thr": ("all_thr", [None, 0.15, 0.10]), "all_k": ("all_k", [10, 20]), "vote": ("vote", [1, 3]),
         "thr": ("thr", [0.15, 0.25, 0.30]), "det2": ("det", ["full1024", "full800f75"])}
BASE = dict(det="fast", phrase="target", all_thr=None, all_k=10, vote=1, thr=0.20)
MARGIN = 0.3


def suite_score(rows):
    """(trung bình 6 bộ, {bộ: %}, % HOS chỉ dev)."""
    by = {}
    for r in rows:
        by.setdefault(SUITE[r["type"]], []).append(r["ok"])
    s = {k: round(100 * sum(v) / len(v), 2) for k, v in sorted(by.items())}
    hos = [r["ok"] for r in rows if r["type"] == "HOS" and not r.get("train")]
    return sum(s.values()) / len(s), s, round(100 * sum(hos) / max(len(hos), 1), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", default="ours_train_v2_norel")
    ap.add_argument("--start", default="{}", help="JSON ghi đè BASE, vd cấu hình đã chốt ở lượt trước")
    ap.add_argument("--knobs", default="det,phrase,all_thr,all_k,vote")
    a = ap.parse_args()
    mix = os.path.join(E.HERE, "..", "mix")
    data = [r for r in E.load_rows(os.path.join(mix, "dev.jsonl")) if r["type"] in SUITE]
    data += [dict(r, train=True) for r in E.load_rows(os.path.join(mix, "train.jsonl")) if r["type"] == "HOS"]
    root = E.img_root_of(os.path.join(mix, "dev.jsonl"))
    for r in data:  # lệnh chưa có trong parse_cache thì lỗi ngay ở đây (gọi API), không phải sau nửa giờ
        F.parse(r["command"])
    dets = {}  # nạp khi cần (GPU dùng chung, mỗi detector ~0,7 GB)
    cur = {}
    F.propose = memo(F.propose, lambda img, phrase, det, k=10: (cur["det"], img, phrase, k))
    F.verify = memo(F.verify, lambda img, cmd, cands, backend="claude", heading=0.0: (img, cmd, tuple(tuple(c["bfov"]) for c in cands), backend, heading))
    log = open(os.path.join(OUT, "opt_dev.log"), "a", encoding="utf8")

    def note(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    def run(cfg):
        cur.update(cfg)
        db.VIEWS, rz, db.SIZE, db.FOV = DET[cfg["det"]]
        if rz not in dets:
            dets[rz] = ps.load_box_detector(rz == 512, a.model, res=rz)
        F.ABSENT_THR = cfg["thr"]
        kw = dict(E.METHODS[a.method], **{k: v for k, v in cfg.items() if k not in ("det", "thr")})
        t, out = time.time(), []
        for r in data:
            res = F.find(os.path.join(root, r["image"]), r["command"], dets[rz], heading=r["heading"], **kw)
            out.append(dict(id=r["id"], type=r["type"], expect=r["expect"], status=res["status"], ok=E.score_one(r, res),
                            targets=res["targets"], train=r.get("train", False)))
        m, s, hos = suite_score(out)
        note(f"  {cfg}: TB {m:.2f} {s} HOS-dev {hos} ({time.time() - t:.0f} s)")
        return m, out

    note(f"== {a.method}, {len(data)} dòng ({sum(r.get('train', False) for r in data)} HOS train), MARGIN {MARGIN}")
    cfg = dict(BASE, **json.loads(a.start))
    best, best_rows = run(cfg)
    for knob, values in (KNOBS[k] for k in a.knobs.split(",") if k):  # --knobs "": chỉ chạy cấu hình --start
        res = {cfg[knob]: (best, best_rows)}
        for v in values:
            if v not in res:
                res[v] = run(dict(cfg, **{knob: v}))
        top = max(res, key=lambda v: res[v][0])
        if top != cfg[knob] and res[top][0] >= best + MARGIN:
            cfg[knob], (best, best_rows) = top, res[top]
            note(f"{knob}: GIỮ {top} -> TB {best:.2f}")
        else:
            note(f"{knob}: giữ {cfg[knob]} (tốt nhất {top} {res[top][0]:.2f})")
    note(f"chốt {cfg}: TB {best:.2f}")
    json.dump(dict(cfg=cfg, score=best, rows=best_rows), open(os.path.join(OUT, "opt_dev.json"), "w", encoding="utf8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
