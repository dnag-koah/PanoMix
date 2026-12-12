"""Chuyển APRS, H*Bench, EAGLE-360, PanoSpace (và hos_sft để train) sang một định dạng dòng chung cho PanoMix.
Dòng: id, image (tương đối gốc repo), scene, split, command, type, expect, heading, targets=[BFOV], distractors, source.
BFOV = [yaw, pitch, x_fov, y_fov] độ, yaw 0 = giữa ERP, dương sang phải (pipeline/geo.py).

    python mix/convert.py
"""
import collections, glob, gzip, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "pipeline")]
from geo import wrap180  # noqa: E402
from hstar_baseline import target_ranges  # noqa: E402

DATA = os.path.join(ROOT, "data")


def rel(*p):
    return "/".join(("data",) + p)


def row(id, image, scene, split, command, type, heading, bfov, source):
    return dict(id=id, image=image, scene=scene, split=split, command=command, type=type, expect="one",
                heading=heading, targets=[[float(v) for v in bfov]], distractors=[], source=source)


def box_px_to_bfov(x, y, w, h, W, H):
    return [wrap180((x + w / 2) / W * 360 - 180), 90 - (y + h / 2) / H * 180, w / W * 360, h / H * 180]


def range_to_bfov(yaw_rng, pitch_rng):
    y0, y1 = yaw_rng
    if y0 > y1:  # vắt qua 0°
        y1 += 360
    p0, p1 = pitch_rng
    return [wrap180((y0 + y1) / 2), (p0 + p1) / 2, y1 - y0, p1 - p0]


def aprs_rows(split):
    import pandas as pd
    d = pd.read_parquet(os.path.join(DATA, "aprs", "data", f"{split}.parquet"))
    return [row(f"aprs_{split}_{i}", rel("aprs", r.image_path), r.Filename, split, r.Description, r.Category,
                0.0 if pd.isna(r.Pt_Theta) else float(r.Pt_Theta),
                box_px_to_bfov(r.Box_X, r.Box_Y, r.Box_W, r.Box_H, r.Img_W, r.Img_H), "aprs")
            for i, r in enumerate(d.itertuples())]


def _image_in(d):
    return sorted(p for p in os.listdir(d) if p.lower().endswith((".png", ".jpg", ".jpeg")))[0]


def hstar_rows():
    out = []
    for f in sorted(glob.glob(os.path.join(DATA, "hstar_bench", "hos_bench", "*", "annotation.json")),
                    key=lambda p: int(os.path.basename(os.path.dirname(p)))):
        d = os.path.dirname(f); n = os.path.basename(d)
        for k, t in enumerate(json.load(open(f, encoding="utf8"))):
            y0, y1, p0, p1 = target_ranges(t)
            out.append(row(f"hstar_{n}_{k}", rel("hstar_bench", "hos_bench", n, _image_in(d)), n, "test", t["task"],
                           "HOS", 0, range_to_bfov((y0, y1), (p0, p1)), "hstar"))
    return out


def eagle_rows():
    out = []
    for it in json.load(open(os.path.join(DATA, "eagle360_test", "test.json"), encoding="utf8")):
        m = it["metadata"]
        out.append(row(f"eagle_{it['id']}", rel("eagle360_test", it["panoramic_image"]), it["image_id"], "test",
                       m["object_label"], "EAGLE", 0,
                       [m["azimuth_degrees"], m["elevation_degrees"], m["bbox_width_degrees"], m["bbox_height_degrees"]],
                       "eagle360"))
    return out


def panospace_rows():
    out = []
    for l in open(os.path.join(DATA, "panospace", "test.jsonl"), encoding="utf8"):
        it = json.loads(l)
        if it["task_id"] != "referring_grounding_bfov":
            continue
        # scene_id đã là tên ảnh gốc (không có hậu tố biến thể); cắt trước "__" sẽ chỉ còn "commons"
        out.append(row(f"ps_{it['item_id']}", rel("panospace", it["image_path"]), it["scene_id"], "test",
                       it["metadata"]["target_ref"], "PS_REF", 0, it["answer"], "panospace"))
    return out


def hstar_train_rows():
    """hos_sft: đích chỉ là submit(yaw,pitch) cuối quỹ đạo (yaw [0,360) như H*Bench); ảnh ERP lấy từ hos_sft_panorama.
    `scene` có tiền tố hstarT_ vì số cảnh train trùng tên thư mục hos_bench nhưng là panorama khác."""
    pano = os.path.join(DATA, "hstar_train", "hos_sft_panorama_x", "hos_sft_panorama")
    seen, out = set(), []
    for l in open(os.path.join(DATA, "hstar_train", "hos-sft", "hos_sft_sharegpt.jsonl"), encoding="utf8"):
        x = json.loads(l)
        m = re.search(r"<answer>submit\((-?[\d.]+),\s*(-?[\d.]+)\)</answer>", x["conversations"][-1]["value"])
        scene = os.path.basename(x["images"][0]).split("_")[0]
        jpg = sorted(glob.glob(os.path.join(pano, scene, "*.jpg")))
        cmd = re.search(r"Human Instruction:\s*(.*)", x["conversations"][0]["value"]).group(1).strip()
        if not (m and jpg) or (scene, cmd) in seen:
            continue
        seen.add((scene, cmd))
        out.append(row(f"hstarT_{scene}_{len(out)}", rel("hstar_train", "hos_sft_panorama_x", "hos_sft_panorama", scene,
                       os.path.basename(jpg[0])), f"hstarT_{scene}", "train", cmd, "HOS", 0,
                       [wrap180(float(m[1])), float(m[2]), 60, 40], "hstar"))
    return out


PW_META = os.path.join(DATA, "panoworld_meta", "metadata")
PW_IMG = os.path.join(DATA, "panoworld_img", "images")
PW_CACHE = os.path.join(DATA, "mix_cache")


def pw_bfov(bbox, W=2048, H=1024):
    """bbox_erp = [x0,y0,x1,y1] pixel trên ERP W×H (mask_rle.size = [1024,2048]); x1 < x0 nghĩa là hộp vắt qua mép trái/phải."""
    x0, y0, x1, y1 = bbox
    return box_px_to_bfov(x0, y0, (x1 - x0) % W if x1 < x0 else x1 - x0, y1 - y0, W, H)


def pw_candidates(seed=0):
    """Mỗi panorama ngoài trời PanoWorld -> tối đa 1 thực thể có tên `identify` duy nhất trong ảnh (chọn ngẫu nhiên theo seed).
    Trả list dict(tar, name, scene, command, bfov); cache ở data/mix_cache/ vì đọc 1.3 GB metadata mất vài phút."""
    cache = os.path.join(PW_CACHE, f"pw_candidates_seed{seed}.jsonl")
    if os.path.exists(cache):
        return [json.loads(l) for l in open(cache, encoding="utf8")]
    out = []
    for f in sorted(glob.glob(os.path.join(PW_META, "outdoor-*.jsonl.gz"))):
        for l in gzip.open(f, "rt", encoding="utf8"):
            x = json.loads(l)
            names = collections.Counter(((e.get("semantic") or {}).get("identify") or "").strip().lower() for e in x["entities"])
            ok = [e for e in x["entities"] if (n := ((e.get("semantic") or {}).get("identify") or "").strip().lower())
                  and names[n] == 1 and e["bbox_erp"][3] > e["bbox_erp"][1] and e["bbox_erp"][2] != e["bbox_erp"][0]]
            if not ok:
                continue
            e = random.Random(f"{seed}:{x['scene_id']}").choice(sorted(ok, key=lambda e: e["entity_id"]))
            idx = int(re.search(r"outdoor_(\d+)\.json", x["_source_json"]).group(1))
            out.append(dict(tar=(idx - 1) // 1000, name=os.path.basename(x["released_image_path"]), scene=x["scene_id"],
                            command="find the " + e["semantic"]["identify"].strip(), bfov=pw_bfov(e["bbox_erp"])))
    os.makedirs(PW_CACHE, exist_ok=True)
    with open(cache, "w", encoding="utf8") as fh:
        fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in out)
    return out


def pw_video(scene_id):
    """Khoá video: khung 360x có hậu tố _frame_N (bỏ đi); nguồn khác scene_id đã là mã đoạn video."""
    return re.sub(r"_frame_\d+$", "", scene_id)


def panoworld_train_rows(max_n=10000, seed=0, all_frames=False):
    """Hàng train PanoWorld (ngoài trời, "find the X"): chỉ panorama đã tải về data/panoworld_img/images (mix/fetch_panoworld.py).
    `scene` = pw_<khoá video>, MỘT dòng mỗi video (khung đầu theo tên ảnh), id = pw_<tên ảnh>. all_frames=True trả mọi khung
    đã tải (chỉ để kiểm rò rỉ theo video, không dùng để train)."""
    have = sorted((c for c in pw_candidates(seed) if os.path.exists(os.path.join(PW_IMG, c["name"]))), key=lambda c: c["name"])
    if not all_frames:
        first = {}
        for c in have:
            first.setdefault(pw_video(c["scene"]), c)
        have = list(first.values())
        random.Random(seed).shuffle(have)
        have = have[:max_n]
    return [row("pw_" + os.path.splitext(c["name"])[0], rel("panoworld_img", "images", c["name"]), "pw_" + pw_video(c["scene"]),
                "train", c["command"], "PW", 0, c["bfov"], "panoworld") for c in have]


if __name__ == "__main__":
    assert box_px_to_bfov(0, 0, 1920, 960, 1920, 960) == [0, 0, 360, 180]
    for n, f in dict(aprs_test=lambda: aprs_rows("test"), aprs_train=lambda: aprs_rows("train"), hstar=hstar_rows,
                     eagle=eagle_rows, panospace=panospace_rows, hstar_train=hstar_train_rows,
                     panoworld_train=panoworld_train_rows).items():
        print(n, len(f()))
