"""Cùng baseline detector, chấm trên H*Bench HOS với tiêu chí thành công của hstar/vagen/env/hstar/env.py
(yaw_tolerance=30, pitch_tolerance=20 mặc định). Nhìn toàn panorama một lượt (giao thức ERP như EAGLE-360/PanoWorld),
nên vị trí bắt đầu không ảnh hưởng: tỉ lệ theo task = tỉ lệ theo episode.

    python hstar_baseline.py --n 600 --fast
"""
import argparse, glob, json, math, os, random, re, time
import numpy as np
import torch
import detector_baseline as db

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "hstar_bench", "hos_bench")
YAW_TOL, PITCH_TOL = 30, 20


def target_ranges(t):
    """Sao chép reset() trong env.py: nới khoảng mục tiêu tối thiểu ±30° yaw, ±20° pitch."""
    y0, y1 = t["yaw"]
    if y0 > y1:
        y1 += 360
    if y1 - y0 < 2 * YAW_TOL:
        c = (y0 + y1) / 2; y0, y1 = c - YAW_TOL, c + YAW_TOL
    p0, p1 = t["pitch"]
    if p1 - p0 < 2 * PITCH_TOL:
        c = (p0 + p1) / 2; p0, p1 = max(-90, c - PITCH_TOL), min(90, c + PITCH_TOL)
    return y0 % 360, y1 % 360, p0, p1


def success(yaw, pitch, rng, strict):
    y0, y1, p0, p1 = rng
    yaw = round(yaw) % 360; pitch = round(pitch)  # env ép int khi submit
    if y0 > y1:  # vắt qua 0°: env.py gốc KHÔNG kiểm pitch ở nhánh này
        ok_yaw = yaw >= y0 or yaw <= y1
        return ok_yaw and (p0 <= pitch <= p1 if strict else True)
    return y0 <= yaw <= y1 and p0 <= pitch <= p1


def to_phrase(task):
    return re.sub(r"^(please\s+)?(find|locate|search for|look for|where is|go to)\s+", "", task.strip(), flags=re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    db.add_view_args(ap)
    ap.add_argument("--model", default="grounding-dino-tiny")
    a = ap.parse_args()
    db.self_check()
    assert success(10, 0, (350, 20, -10, 10), True) and not success(10, 50, (350, 20, -10, 10), True)
    assert success(10, 50, (350, 20, -10, 10), False)  # đúng hành vi env.py gốc
    res, tag = db.apply_view_args(a)
    torch.set_num_threads(os.cpu_count())
    tasks = []
    for f in sorted(glob.glob(os.path.join(DATA, "*", "annotation.json"))):
        d = os.path.dirname(f)
        img = [p for p in os.listdir(d) if p.lower().endswith((".png", ".jpg", ".jpeg"))][0]
        for t in json.load(open(f, encoding="utf8")):
            tasks.append(dict(t, image=os.path.join(d, img)))
    random.Random(0).shuffle(tasks)
    tasks = tasks[: a.n]
    detect = db.load_detector(a.model, res)
    rows, t0 = [], time.time()
    for k, t in enumerate(tasks):
        views = [db.project_panorama(t["image"], az, el, db.FOV, db.SIZE) for az, el in db.VIEWS]
        dets = []
        for b in range(0, len(views), 4):
            dets += detect(views[b:b + 4], to_phrase(t["task"]))
        j = int(np.argmax([d[0] for d in dets]))
        az, el = db.pixel_to_angles(dets[j][1], dets[j][2], *db.VIEWS[j])
        rng = target_ranges(t)
        rows.append(dict(task=t["task"], level=t["level"], pred_yaw=az % 360, pred_pitch=el,
                         ok=success(az, el, rng, False), ok_strict=success(az, el, rng, True)))
        print(f"[{k+1}/{len(tasks)}] {t['task'][:45]:45s} ok={'Y' if rows[-1]['ok'] else '-'} "
              f"acc={np.mean([r['ok'] for r in rows])*100:.1f} {(time.time()-t0)/(k+1):.1f}s", flush=True)
    n = len(rows); acc = np.mean([r["ok"] for r in rows])
    s = dict(n=n, fast=a.fast, views=len(db.VIEWS), res=res, fov=db.FOV, hos_success=acc * 100, ci95=196 * math.sqrt(acc * (1 - acc) / n),
             hos_success_strict_pitch=np.mean([r["ok_strict"] for r in rows]) * 100,
             sec_per_task=(time.time() - t0) / n)
    print(json.dumps(s, indent=1))
    json.dump(dict(summary=s, rows=rows), open(os.path.join(os.path.dirname(__file__), "..", "results",
              f"hstar_hos_{a.model}{tag}_n{n}.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
