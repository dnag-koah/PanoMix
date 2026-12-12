"""Baseline detector trên PanoSpace-Bench (benchmark của PanoWorld), 3 task giải được bằng detector + hình học:
  referring_grounding_bfov : BFOV [yaw, pitch, x_fov, y_fov], chấm bằng _bfov_iou gốc của PanoWorld (train_copy/utils.py)
  absolute_direction_mc    : yaw của vật -> ô hướng (front/right/... hoặc front-right/...)
  relative_direction_mc    : hiệu yaw target - reference -> left/right/back-left/back-right/opposite
Ranh giới ô hướng suy từ metadata của test.jsonl (code sinh câu hỏi không có trong repo).

    python panospace_baseline.py --task referring_grounding_bfov --n 100 --fast
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
import detector_baseline as db

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "panospace")
sys.path.insert(0, os.path.join(HERE, "..", "repos", "PanoWorld", "train_copy"))
from utils import _bfov_iou  # metric gốc của PanoWorld


def wrap180(a):
    return (a + 180) % 360 - 180


def candidates(img, phrase, detect_boxes):
    """Mọi box (top-5 mỗi view) trên mọi view, điểm giảm dần -> [(score, view, box)]."""
    views = [db.project_panorama(img, az, el, db.FOV, db.SIZE) for az, el in db.VIEWS]
    out = []
    for b in range(0, len(views), 4):
        for k, dets in enumerate(detect_boxes(views[b:b + 4], phrase)):
            out += [(s, db.VIEWS[b + k], box) for s, box in dets]
    return sorted(out, key=lambda c: -c[0])


def best_box(img, phrase, detect_boxes):
    return candidates(img, phrase, detect_boxes)[0]


def center(c):
    _, view, box = c
    return db.pixel_to_angles((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, *view)


def box_to_bfov(view, box):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    yaw, pitch = db.pixel_to_angles(cx, cy, *view)
    pts = [db.pixel_to_angles(x, y, *view) for x in (x1, cx, x2) for y in (y1, cy, y2)]
    dy = [wrap180(a - yaw) for a, _ in pts]
    ps = [p for _, p in pts]
    return [yaw, pitch, max(dy) - min(dy), max(ps) - min(ps)]


def abs_sector(yaw, options):
    y = yaw % 360
    names = {o["text"] for o in options}
    if "front-right" in names:
        lab = ["front-right", "back-right", "back-left", "front-left"][int(y // 90)]
    else:
        lab = ["front", "right", "back", "left"][int(((y + 45) % 360) // 90)]
    return lab


REL_CENTERS = {"right": 55, "back-right": 120, "opposite": 180, "back-left": -120, "left": -55}


def rel_sector(delta):
    return min(REL_CENTERS, key=lambda k: abs(wrap180(delta - REL_CENTERS[k])))


def gdino_top(outputs, sizes, k=5):
    """Như post_process_grounded_object_detection(threshold=0, text_threshold=0) rồi lấy top-k theo điểm, nhưng bỏ phần
    giải mã nhãn chữ cho cả 900 khung (chiếm ~2/3 thời gian chạy detector). sizes: [(h, w)] -> [[(score, (x1, y1, x2, y2))]]."""
    scores = outputs.logits.float().sigmoid().max(-1).values
    cx, cy, w, h = outputs.pred_boxes.float().unbind(-1)
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    out = []
    for sc, bx, (H, W) in zip(scores, boxes, sizes):
        top = sc.argsort(descending=True)[:k].tolist()
        out.append([(float(sc[i]), tuple((bx[i] * bx.new_tensor([W, H, W, H])).tolist())) for i in top] or [(0.0, (0, 0, 1, 1))])
    return out


def load_box_detector(fast, name="grounding-dino-tiny", res=None):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    ids = {"grounding-dino-tiny": "IDEA-Research/grounding-dino-tiny",
           "grounding-dino-base": "IDEA-Research/grounding-dino-base",
           "owlv2": "google/owlv2-base-patch16-ensemble"}
    if name not in ids and not os.path.isdir(name):  # tên lạ = đường dẫn checkpoint cục bộ (vd train/ckpt/gdino_mix)
        raise FileNotFoundError(f"detector '{name}' không phải tên có sẵn {list(ids)} và không phải thư mục checkpoint")
    mid = ids.get(name, name)
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).eval().to(db.DEVICE)
    if (fast or res) and not name.startswith("owl"):  # res: cỡ ảnh vào GDINO đặt riêng (vd 1024, pipeline/opt_dev.py)
        proc.image_processor.size = {"shortest_edge": res or 512, "longest_edge": res or 512}

    @torch.no_grad()
    def detect(images, label):
        sizes = [(db.SIZE, db.SIZE)] * len(images)
        if name.startswith("owl"):
            inp = proc(text=[[label]] * len(images), images=images, return_tensors="pt", truncation=True, max_length=16, padding="max_length").to(db.DEVICE)
            res = proc.image_processor.post_process_object_detection(model(**inp), threshold=0.0, target_sizes=sizes)
        else:
            inp = proc(images=images, text=[label.lower().rstrip(".") + "."] * len(images), return_tensors="pt").to(db.DEVICE)
            return gdino_top(model(**inp), sizes)
        out = []
        for r in res:
            order = r["scores"].argsort(descending=True)[:5].tolist()
            out.append([(float(r["scores"][i]), tuple(r["boxes"][i].tolist())) for i in order] or [(0.0, (0, 0, 1, 1))])
        return out
    return detect


def self_check():
    assert abs_sector(135, [{"text": "front-right"}]) == "back-right"
    assert abs_sector(90, [{"text": "front"}]) == "right" and abs_sector(-10, [{"text": "front"}]) == "front"
    assert rel_sector(-60) == "left" and rel_sector(175) == "opposite" and rel_sector(-175) == "opposite"
    assert abs(_bfov_iou([10, 0, 20, 20], [10, 0, 20, 20]) - 1) < 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--model", default="grounding-dino-tiny")
    a = ap.parse_args()
    db.self_check(); self_check()
    if a.fast:
        db.VIEWS = db.VIEWS_FAST
    torch.set_num_threads(os.cpu_count())
    items = [json.loads(l) for l in open(os.path.join(DATA, "test.jsonl"), encoding="utf8")]
    items = [x for x in items if x["task_id"] == a.task]
    items = random.Random(0).sample(items, min(a.n, len(items)))
    detect = load_box_detector(a.fast, a.model)
    rows, t0 = [], time.time()
    from huggingface_hub import hf_hub_download
    for k, it in enumerate(items):
        img = os.path.join(DATA, it["image_path"])
        if not os.path.exists(img):
            hf_hub_download("wcccp/PanoSpace-Bench", it["image_path"], repo_type="dataset", local_dir=DATA)
        md = it["metadata"]
        if a.task == "referring_grounding_bfov":
            _, view, box = best_box(img, md["target_ref"], detect)
            pred = box_to_bfov(view, box)
            score = _bfov_iou(pred, it["answer"]); ok = score >= 0.5
            rows.append(dict(id=it["item_id"], iou=score, ok=ok, pred=pred, gt=it["answer"]))
            msg = f"iou={score:.2f}"
        elif a.task == "absolute_direction_mc":
            _, view, box = best_box(img, md["target_ref"], detect)
            yaw = db.pixel_to_angles((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, *view)[0]
            lab = abs_sector(yaw, it["options"]); ok = lab == it["answer_text"]
            rows.append(dict(id=it["item_id"], pred_yaw=yaw % 360, gt_yaw=md["yaw_deg"], pred=lab, gt=it["answer_text"], ok=ok))
            msg = f"yaw={yaw % 360:6.1f}/{md['yaw_deg']:6.1f} {lab}"
        else:
            tgt = center(best_box(img, md["target_ref"], detect))
            # vật mốc phải là vật KHÁC vật đích: bỏ ứng viên cách vật đích < 10°
            refs = [center(c) for c in candidates(img, md["reference_ref"], detect)]
            ref = next((r for r in refs if db.great_circle_dist(*r, *tgt) > 10), refs[0])
            delta = wrap180(tgt[0] - ref[0]); lab = rel_sector(delta); ok = lab == it["answer_text"]
            rows.append(dict(id=it["item_id"], delta=delta, gt_delta=md["delta_yaw_deg"], pred=lab, gt=it["answer_text"], ok=ok))
            msg = f"d={delta:7.1f}/{md['delta_yaw_deg']:7.1f} {lab}"
        acc = np.mean([r["ok"] for r in rows]) * 100
        print(f"[{k+1}/{len(items)}] {msg} gt={it['answer_text'][:22]} ok={'Y' if rows[-1]['ok'] else '-'} "
              f"acc={acc:.1f} {(time.time()-t0)/(k+1):.1f}s", flush=True)
    s = dict(task=a.task, n=len(rows), acc=np.mean([r["ok"] for r in rows]) * 100)
    if a.task == "referring_grounding_bfov":
        s["mIoU"] = float(np.mean([r["iou"] for r in rows]) * 100)
    print(json.dumps(s, indent=1))
    out = os.path.join(HERE, "..", "results", f"panospace_{a.task}_{a.model}{'_fast' if a.fast else ''}_n{len(rows)}.json")
    json.dump(dict(summary=s, rows=rows), open(out, "w", encoding="utf8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
