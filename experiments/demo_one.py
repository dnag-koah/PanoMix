"""Chạy detector trên MỘT mẫu rồi vẽ ra ảnh để tự xem bằng mắt.
Xanh lá = đáp án (ground truth) của benchmark; đỏ = ứng viên số 1 của detector; cam = ứng viên 2-5.

    python demo_one.py --bench eagle --idx 0
    python demo_one.py --bench aprs --idx 3
    python demo_one.py --bench hstar --idx 10
    python demo_one.py --bench panospace --idx 5
    python demo_one.py --image D:/anh360/phong_khach.jpg --query "water bottle"   # ảnh 360 của bạn, câu tiếng Anh

Ảnh kết quả lưu ở results/demo_<...>.jpg. Thêm --full để dùng 20 view (chậm hơn, phủ cả trần/sàn).
"""
import argparse, glob, json, os, sys
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "results")
sys.path.insert(0, HERE)
import detector_baseline as db  # noqa: E402
import panospace_baseline as ps  # noqa: E402


def load_sample(bench, idx):
    """-> (đường dẫn ảnh ERP, câu truy vấn tiếng Anh, danh sách BFOV đáp án)."""
    if bench == "eagle":
        it = json.load(open(os.path.join(DATA, "eagle360_test", "test.json"), encoding="utf8"))[idx]
        m = it["metadata"]
        gt = [m["azimuth_degrees"], m["elevation_degrees"], m["bbox_width_degrees"], m["bbox_height_degrees"]]
        return os.path.join(DATA, "eagle360_test", it["panoramic_image"]), m["object_label"], [gt]
    if bench == "aprs":
        import pandas as pd
        r = pd.read_parquet(os.path.join(DATA, "aprs", "data", "test.parquet")).iloc[idx]
        img = os.path.join(DATA, "aprs", r.image_path)
        if not os.path.exists(img):
            from huggingface_hub import hf_hub_download
            hf_hub_download("FudanCVL/APRS_dataset", r.image_path, repo_type="dataset", local_dir=os.path.join(DATA, "aprs"))
        gt = [(r.Box_X_Norm + r.Box_W_Norm / 2 - 0.5) * 360, (0.5 - r.Box_Y_Norm - r.Box_H_Norm / 2) * 180,
              r.Box_W_Norm * 360, r.Box_H_Norm * 180]
        return img, r.Description, [gt]
    if bench == "hstar":
        import hstar_baseline as hb
        tasks = []
        for f in sorted(glob.glob(os.path.join(DATA, "hstar_bench", "hos_bench", "*", "annotation.json"))):
            d = os.path.dirname(f)
            img = [p for p in os.listdir(d) if p.lower().endswith((".png", ".jpg", ".jpeg"))][0]
            tasks += [dict(t, image=os.path.join(d, img)) for t in json.load(open(f, encoding="utf8"))]
        t = tasks[idx]
        y0, y1, p0, p1 = hb.target_ranges(t)  # vùng chấm đúng của H*Bench (đã nới ±30° yaw, ±20° pitch)
        w = (y1 - y0) % 360
        return t["image"], hb.to_phrase(t["task"]), [[db_wrap(y0 + w / 2), (p0 + p1) / 2, w, p1 - p0]]
    if bench == "panospace":
        items = [json.loads(l) for l in open(os.path.join(DATA, "panospace", "test.jsonl"), encoding="utf8")]
        it = [x for x in items if x["task_id"] == "referring_grounding_bfov"][idx]
        img = os.path.join(DATA, "panospace", it["image_path"])
        if not os.path.exists(img):
            from huggingface_hub import hf_hub_download
            hf_hub_download("wcccp/PanoSpace-Bench", it["image_path"], repo_type="dataset", local_dir=os.path.join(DATA, "panospace"))
        return img, it["metadata"]["target_ref"], [it["answer"]]
    raise ValueError(bench)


def db_wrap(a):
    return (a + 180) % 360 - 180


def draw_bfov(d, b, W, H, color, width, label=None):
    """Vẽ BFOV lên ảnh ERP (chia đôi nếu vắt qua mép trái/phải)."""
    x1 = (b[0] - b[2] / 2 + 180) / 360 * W
    x2 = (b[0] + b[2] / 2 + 180) / 360 * W
    y1 = (90 - (b[1] + b[3] / 2)) / 180 * H
    y2 = (90 - (b[1] - b[3] / 2)) / 180 * H
    for dx in (-W, 0, W):
        if x2 + dx > 0 and x1 + dx < W:
            d.rectangle([x1 + dx, y1, x2 + dx, y2], outline=color, width=width)
    if label:
        cx = ((b[0] + 180) / 360 * W) % W
        d.rectangle([cx - 12, y1 - 26, cx + 12, y1 - 2], fill=color)
        d.text((cx - 4, y1 - 22), label, fill="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["eagle", "aprs", "hstar", "panospace"])
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--image")
    ap.add_argument("--query")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if a.image:
        img, query, gts = a.image, a.query, []
        tag = os.path.splitext(os.path.basename(a.image))[0]
    else:
        img, query, gts = load_sample(a.bench, a.idx)
        tag = f"{a.bench}_{a.idx}"
    if a.query:
        query = a.query
    db.VIEWS = db.VIEWS_FULL if a.full else db.VIEWS_FAST
    print(f"ảnh: {img}\ntruy vấn: {query}\nđang chạy detector ({len(db.VIEWS)} view, CPU khoảng 20-60 giây)...", flush=True)
    detect = ps.load_box_detector(not a.full)
    cands = [(s, ps.box_to_bfov(v, box)) for s, v, box in ps.candidates(img, query, detect)]
    top = []
    for s, b in cands:  # bỏ box trùng giữa các view chồng nhau
        if all(db.great_circle_dist(b[0], b[1], t[1][0], t[1][1]) > 5 for t in top):
            top.append((s, b))
        if len(top) == 5:
            break
    im = Image.open(img).convert("RGB")
    im = im.resize((2048, 1024))
    d = ImageDraw.Draw(im)
    W, H = im.size
    for g in gts:
        draw_bfov(d, g, W, H, (0, 200, 0), 5)
    for i, (s, b) in enumerate(reversed(top)):
        k = len(top) - i
        draw_bfov(d, b, W, H, (230, 0, 0) if k == 1 else (255, 140, 0), 4 if k == 1 else 2, str(k))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"demo_{tag}.jpg")
    im.save(path, quality=90)
    for k, (s, b) in enumerate(top, 1):
        hit = any(abs(db_wrap(b[0] - g[0])) <= g[2] / 2 and abs(b[1] - g[1]) <= g[3] / 2 for g in gts)
        print(f"  #{k} điểm={s:.2f} yaw={b[0]:7.1f} pitch={b[1]:6.1f}" + (f"  {'TRÚNG' if hit else 'trượt'}" if gts else ""))
    if gts:
        print(f"  đáp án: yaw={gts[0][0]:7.1f} pitch={gts[0][1]:6.1f}")
    print("đã lưu:", os.path.abspath(path))


if __name__ == "__main__":
    main()
