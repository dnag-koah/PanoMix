"""Dữ liệu fine-tune detector: mỗi dòng PanoMix `expect == "one"` (trừ H*, xem det_rows) x mỗi view của VIEWS_FAST có thấy vật
-> (ảnh view phối cảnh, khung, câu lệnh), ghi dạng COCO vào train/det/{train,dev}.json.

    python train/det_data.py [--n 20]    # --n: giới hạn số dòng train (dev lấy n//4) để chạy thử
"""
import argparse, json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import detector_baseline as db  # noqa: E402


def bfov_to_view_box(bfov, view_az, view_el, fov=None, size=None):
    """Nghịch đảo pixel_to_angles: lưới 3x3 điểm trên BFOV -> pixel trên view -> khung bao (x1, y1, x2, y2).
    None khi một điểm nằm sau view hoặc phần khung nằm trong ảnh < 50% diện tích khung."""
    fov, size = fov or db.FOV, size or db.SIZE
    u, v = math.radians(view_az), -math.radians(view_el)
    y_ax = np.array([np.cos(v) * np.sin(u), np.cos(v) * np.cos(u), -np.sin(v)])
    x_ax = np.cross(y_ax, [0., 0., 1.])
    if np.linalg.norm(x_ax) < 1e-6:
        x_ax = np.array([1., 0., 0.])
    x_ax /= np.linalg.norm(x_ax)
    z_ax = np.cross(x_ax, y_ax)
    t = math.tan(math.radians(fov) / 2)
    yaw, pitch, xf, yf = bfov
    xs, ys = [], []
    for dy in (-xf / 2, 0, xf / 2):
        for dp in (-yf / 2, 0, yf / 2):
            a, e = math.radians(yaw + dy), math.radians(pitch + dp)
            ray = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])
            depth = ray @ y_ax
            if depth <= 1e-3:
                return None
            xs.append((ray @ x_ax / depth / (2 * t) + 0.5) * size)
            ys.append((-(ray @ z_ax) / depth / (2 * t) + 0.5) * size)
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, size), min(y2, size)
    if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) < 0.5 * (x2 - x1) * (y2 - y1):
        return None
    return cx1, cy1, cx2, cy2


def det_rows(rows):
    """Dòng dùng cho detector: expect one, bỏ H* (hộp 60x40 độ tổng hợp quanh điểm submit, không phải khung vật thật).
    H* vẫn dùng cho dữ liệu verifier (chỉ cần tâm nằm trong hộp)."""
    return [r for r in rows if r["expect"] == "one" and r.get("source") != "hstar"]


def build_split(rows, out_dir, name):
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "object"}]}
    os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    for r in rows:
        pano = os.path.join(ROOT, r["image"])
        for k, (az, el) in enumerate(db.VIEWS_FAST):
            box = bfov_to_view_box(r["targets"][0], az, el)
            if box is None:
                continue
            fn = f"{name}/{r['id']}_{k}.jpg"
            db.project_panorama(pano, az, el, db.FOV, db.SIZE).save(os.path.join(out_dir, fn), quality=92)
            i = len(coco["images"]) + 1
            coco["images"].append({"id": i, "file_name": fn, "width": db.SIZE, "height": db.SIZE, "caption": r["command"]})
            coco["annotations"].append({"id": i, "image_id": i, "category_id": 1, "iscrowd": 0, "area": (box[2] - box[0]) * (box[3] - box[1]),
                                        "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]]})
    json.dump(coco, open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf8"), ensure_ascii=False)
    return len(coco["images"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, help="chỉ lấy n dòng train (dev: n//4), để chạy thử")
    ap.add_argument("--out", default=os.path.join(HERE, "det"))
    a = ap.parse_args()
    for name, cap in (("train", a.n), ("dev", a.n // 4 if a.n else None)):
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "mix", f"{name}.jsonl"), encoding="utf8")]
        rows = det_rows(rows)[:cap]
        print(name, "rows:", len(rows), "-> view samples:", build_split(rows, a.out, name))


if __name__ == "__main__":
    main()
