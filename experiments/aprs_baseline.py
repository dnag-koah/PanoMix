"""Baseline detector trên APRS test (Seek to Segment, 2607.02497). Chỉ chấm phần định vị của SR:
tâm dự đoán cách tâm box GT < tau = 0.3 rad (aprs/config.py SUCCESS_TAU_RAD). Không chấm mask (dữ liệu công khai
không có mask), nên đây là CẬN TRÊN của SR thật (SR thật còn đòi IoU>=0.5).

    python aprs_baseline.py --n 200 --fast
"""
import argparse, json, math, os, random, re, time
import numpy as np
import pandas as pd
import torch
import detector_baseline as db

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "aprs")
TAU_DEG = math.degrees(0.3)

EGO_RE = [(r"\bturn (slightly )?left\b|\bon (your|the) left\b", "left", -90),
          (r"\bturn (slightly )?right\b|\bon (your|the) right\b", "right", 90),
          (r"\bturn around\b|\bbehind you\b", "back", 180)]


def ego_offset(text):
    """Độ lệch hướng (độ) mà lệnh nhắc tới so với hướng ban đầu, None nếu lệnh không nói hướng."""
    for pat, _, off in EGO_RE:
        if re.search(pat, text, re.I):
            return off
    return None


def in_sector(yaw, heading, off, half=60):
    return abs((yaw - heading - off + 180) % 360 - 180) <= half


def ego_indices(idx, descs):
    """Chỉ giữ lệnh có nói hướng: lệnh không nói hướng chạy --ego cho kết quả y hệt bản thường."""
    return [i for i in idx if ego_offset(descs[i]) is not None]


def load_partial(path, idx):
    """Kết quả dở của lượt bị ngắt (Kaggle cắt 12 giờ) -> (rows đã có, các chỉ số còn phải chạy)."""
    if not os.path.exists(path):
        return [], list(idx)
    rows = json.load(open(path, encoding="utf8"))["rows"]
    done = {r["i"] for r in rows}
    return rows, [i for i in idx if i not in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--model", default="grounding-dino-tiny")
    ap.add_argument("--ego", action="store_true")
    a = ap.parse_args()
    db.self_check()
    if a.fast:
        db.VIEWS = db.VIEWS_FAST
    torch.set_num_threads(os.cpu_count())
    d = pd.read_parquet(os.path.join(DATA, "data", "test.parquet"))
    idx = random.Random(0).sample(range(len(d)), a.n)
    if a.ego:  # so cặp (McNemar) với bản thường theo cột i
        idx = ego_indices(idx, d.Description.tolist())
    detect = db.load_detector(a.model, 512 if a.fast else None)
    if a.ego:
        import panospace_baseline as ps
        detect_boxes = ps.load_box_detector(a.fast, a.model)
    name = f"aprs_{a.model}{'_fast' if a.fast else ''}{'_ego' if a.ego else ''}"
    res_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    partial = os.path.join(res_dir, f"{name}_partial.json")
    rows, todo = load_partial(partial, idx)
    print(f"đã có {len(rows)} mẫu từ lượt trước, còn {len(todo)}", flush=True)
    t0 = time.time()
    for k, i in enumerate(todo):
        r = d.iloc[i]
        img = os.path.join(DATA, r.image_path)
        if not os.path.exists(img):
            from huggingface_hub import hf_hub_download
            hf_hub_download("FudanCVL/APRS_dataset", r.image_path, repo_type="dataset", local_dir=DATA)
        views = [db.project_panorama(img, az, el, db.FOV, db.SIZE) for az, el in db.VIEWS]
        off = ego_offset(r.Description) if a.ego else None
        if off is None:
            dets = []
            for b in range(0, len(views), 4):
                dets += detect(views[b:b + 4], r.Description)
            j = int(np.argmax([x[0] for x in dets]))
            az, el = db.pixel_to_angles(dets[j][1], dets[j][2], *db.VIEWS[j])
        else:
            cands = [ps.center(c) for c in ps.candidates(img, r.Description, detect_boxes)]
            heading = 0.0 if pd.isna(r.Pt_Theta) else float(r.Pt_Theta)
            az, el = next((c for c in cands if in_sector(c[0], heading, off)), cands[0])
        dist = db.great_circle_dist(az, el, r.Box_Theta, r.Box_Phi)
        # điểm dự đoán có nằm trong box GT (theo toạ độ ERP) không
        x = (az / 360 + 0.5) % 1; y = 0.5 - el / 180
        inbox = r.Box_X_Norm <= x <= r.Box_X_Norm + r.Box_W_Norm and r.Box_Y_Norm <= y <= r.Box_Y_Norm + r.Box_H_Norm
        rows.append(dict(i=int(i), cat=r.Category, desc=r.Description, dist=dist, ok=dist < TAU_DEG, inbox=bool(inbox)))
        print(f"[{len(rows)}/{len(idx)}] {r.Category:8s} {r.Description[:45]:45s} dist={dist:6.1f} ok={'Y' if dist < TAU_DEG else '-'} "
              f"acc={np.mean([x['ok'] for x in rows])*100:.1f} {(time.time()-t0)/(k+1):.1f}s", flush=True)
        if len(rows) % 25 == 0:
            json.dump(dict(rows=rows), open(partial, "w", encoding="utf8"), ensure_ascii=False)
    pos = {i: k for k, i in enumerate(idx)}
    rows.sort(key=lambda x: pos[x["i"]])
    s = dict(n=len(rows), loc_sr=np.mean([x["ok"] for x in rows]) * 100, inbox=np.mean([x["inbox"] for x in rows]) * 100,
             by_cat={c: [len(v), round(np.mean(v) * 100, 1)] for c in sorted({x["cat"] for x in rows})
                     for v in [[x["ok"] for x in rows if x["cat"] == c]]})
    print(json.dumps(s, indent=1))
    json.dump(dict(summary=s, rows=rows), open(os.path.join(res_dir, f"{name}_n{len(rows)}.json"), "w", encoding="utf8"),
              indent=1, ensure_ascii=False)
    if os.path.exists(partial):
        os.remove(partial)


if __name__ == "__main__":
    main()
