"""Training-free baseline cho EAGLE-360 test set: cắt panorama thành nhiều view phối cảnh,
chạy detector mở (Grounding DINO / OWLv2) với nhãn vật, lấy box điểm cao nhất, đổi tâm box về
(azimuth, elevation) rồi chấm bằng đúng metric của EAGLE-360 eval.py. Chạy được trên CPU.

    python detector_baseline.py --n 50 --model grounding-dino-tiny
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "repos", "EAGLE-360"))
from eval import project_panorama, great_circle_dist, is_in_bfov, determine_face  # metric gốc của EAGLE-360

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "eagle360_test")
FOV, SIZE = 100, 640
# 8 hướng ngang × 2 tầng (ngang, chúc xuống) + 4 view ngước lên: phủ gần hết mặt cầu.
VIEWS_FULL = [(az, el) for el in (0, -45) for az in range(-180, 180, 45)] + [(az, 50) for az in (-135, -45, 45, 135)]
# ponytail: 8 view một tầng chúc -15° (FoV 100 phủ el -65..+35, ~95% vật trong test set); bỏ sót vật trên trần/sát chân.
VIEWS_FAST = [(az, -15) for az in range(-180, 180, 45)]
VIEWS = VIEWS_FULL


def pixel_to_angles(px, py, view_az, view_el, fov=None, size=None):
    """Nghịch đảo của rotate_panorama_and_crop trong EAGLE-360: pixel trên view -> (az, el) độ."""
    fov, size = fov or FOV, size or SIZE  # đọc lúc gọi, để ablation đổi FOV có hiệu lực
    u, v = math.radians(view_az), -math.radians(view_el)
    y_axis = np.array([np.cos(v) * np.sin(u), np.cos(v) * np.cos(u), -np.sin(v)])
    x_axis = np.cross(y_axis, [0., 0., 1.])
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1., 0., 0.])
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, y_axis)
    t = math.tan(math.radians(fov) / 2)
    xp, yp = (px / size - 0.5) * 2 * t, (py / size - 0.5) * 2 * t
    ray = xp * x_axis + y_axis - yp * z_axis
    ray /= np.linalg.norm(ray)
    return math.degrees(math.atan2(ray[0], ray[1])), math.degrees(math.asin(np.clip(ray[2], -1, 1)))


def load_detector(name, res=None):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    mid = {"grounding-dino-tiny": "IDEA-Research/grounding-dino-tiny",
           "grounding-dino-base": "IDEA-Research/grounding-dino-base",
           "owlv2": "google/owlv2-base-patch16-ensemble"}[name]
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).eval().to(DEVICE)
    if res and not name.startswith("owl"):  # Grounding DINO mặc định resize cạnh ngắn 800px
        proc.image_processor.size = {"shortest_edge": res, "longest_edge": res}

    @torch.no_grad()
    def detect(images, label):
        """Trả về list (score, cx, cy) — box tốt nhất của từng ảnh."""
        if name.startswith("owl"):
            inp = proc(text=[[label]] * len(images), images=images, return_tensors="pt", truncation=True, max_length=16, padding="max_length").to(DEVICE)
            out = model(**inp)
            res = proc.image_processor.post_process_object_detection(out, threshold=0.0, target_sizes=[(SIZE, SIZE)] * len(images))
        else:
            inp = proc(images=images, text=[label.lower().rstrip(".") + "."] * len(images), return_tensors="pt").to(DEVICE)
            out = model(**inp)
            res = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.0, text_threshold=0.0,
                                                              target_sizes=[(SIZE, SIZE)] * len(images))
        best = []
        for r in res:
            if len(r["scores"]) == 0:
                best.append((0.0, SIZE / 2, SIZE / 2)); continue
            i = int(r["scores"].argmax()); x1, y1, x2, y2 = r["boxes"][i].tolist()
            best.append((float(r["scores"][i]), (x1 + x2) / 2, (y1 + y2) / 2))
        return best
    return detect


def add_view_args(ap):
    ap.add_argument("--fast", action="store_true", help="8 view, ảnh vào detector 512px")
    ap.add_argument("--views", type=int, choices=[8, 20], help="ablation: số view (ghi đè --fast)")
    ap.add_argument("--res", type=int, help="ablation: cạnh ảnh vào Grounding DINO, px (OWLv2 bỏ qua)")
    ap.add_argument("--fov", type=int, help="ablation: FoV mỗi view, độ")


def apply_view_args(a):
    """Đặt VIEWS/FOV theo tham số; trả về (res cho load_detector, hậu tố tên file kết quả)."""
    global VIEWS, FOV
    VIEWS = VIEWS_FAST if a.fast else VIEWS_FULL
    if a.views:
        VIEWS = VIEWS_FAST if a.views == 8 else VIEWS_FULL
    if a.fov:
        FOV = a.fov
    res = a.res or (512 if a.fast else None)
    tag = ("_fast" if a.fast else "") + "".join(f"_{k}{v}" for k, v in (("v", a.views), ("r", a.res), ("f", a.fov)) if v)
    return res, tag


def self_check():
    for az, el in [(0, 0), (90, -30), (-170, 45), (45, 0)]:
        a, e = pixel_to_angles(SIZE / 2, SIZE / 2, az, el)
        assert great_circle_dist(a, e, az, el) < 1e-6, (az, el, a, e)
    # pixel lệch phải phải tăng azimuth, pixel lệch trên phải tăng elevation (cùng quy ước với EAGLE)
    a, _ = pixel_to_angles(SIZE * 0.9, SIZE / 2, 0, 0); assert a > 0
    _, e = pixel_to_angles(SIZE / 2, SIZE * 0.1, 0, 0); assert e > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model", default="grounding-dino-tiny")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip", type=int, default=0, help="bỏ qua k mẫu đầu (chạy tiếp lượt bị ngắt)")
    add_view_args(ap)
    a = ap.parse_args()
    self_check()
    res, tag = apply_view_args(a)
    torch.set_num_threads(os.cpu_count())
    items = json.load(open(os.path.join(DATA, "test.json"), encoding="utf8"))[a.skip: a.n]
    detect = load_detector(a.model, res)
    rows, t0 = [], time.time()
    for k, it in enumerate(items):
        m = it["metadata"]; label = m["object_label"]
        pano = os.path.join(DATA, it["panoramic_image"])
        views = [project_panorama(pano, az, el, FOV, SIZE) for az, el in VIEWS]
        dets = []
        for b in range(0, len(views), 4):
            dets += detect(views[b:b + 4], label)
        j = int(np.argmax([d[0] for d in dets]))
        pa, pe = pixel_to_angles(dets[j][1], dets[j][2], *VIEWS[j])
        dist = great_circle_dist(m["azimuth_degrees"], m["elevation_degrees"], pa, pe)
        ok = is_in_bfov(pa, pe, m["azimuth_degrees"], m["elevation_degrees"], m["bbox_diagonal_degrees"])
        rows.append(dict(id=it["id"], label=label, face=determine_face(m["azimuth_degrees"], m["elevation_degrees"]),
                         score=dets[j][0], pred_az=pa, pred_el=pe, dist=dist, in_bfov=ok))
        acc = np.mean([r["in_bfov"] for r in rows]) * 100
        print(f"[{k+1}/{len(items)}] {label[:40]:40s} dist={dist:6.1f} bfov={'Y' if ok else '-'}  acc={acc:.1f}  "
              f"{(time.time()-t0)/(k+1):.1f}s/mẫu", flush=True)
    d = np.array([r["dist"] for r in rows]); acc = np.mean([r["in_bfov"] for r in rows])
    n = len(rows); ci = 1.96 * math.sqrt(acc * (1 - acc) / n)
    summary = dict(model=a.model, fast=a.fast, views=len(VIEWS), res=res, fov=FOV, n=n, acc=acc * 100, ci95=ci * 100, mean_gcd=float(d.mean()),
                   gcd_at_50=float((d < 50).mean() * 100), sec_per_sample=(time.time() - t0) / n,
                   by_face={f: float(np.mean([r["in_bfov"] for r in rows if r["face"] == f]) * 100)
                            for f in sorted({r["face"] for r in rows})})
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    out = a.out or os.path.join(os.path.dirname(__file__), "..", "results",
                                f"eagle_{a.model}{tag}_n{n}.json")
    json.dump(dict(summary=summary, rows=rows), open(out, "w", encoding="utf8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
