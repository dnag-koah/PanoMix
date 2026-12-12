import collections, glob, json, math, os, random, re
import pytest
from conftest import ROOT

os.sys.path.insert(0, os.path.join(ROOT, "mix"))
import convert as cv  # noqa: E402
from geo import point_in_bfov  # noqa: E402
import hstar_baseline as hb  # noqa: E402

DATA = os.path.join(ROOT, "data")


def need(*p):
    if not os.path.exists(os.path.join(DATA, *p)):
        pytest.skip("thiếu dữ liệu " + "/".join(p))


def test_box_px_to_bfov_aprs_row():
    b = cv.box_px_to_bfov(1070, 490, 164, 149, 1920, 960)
    assert b == pytest.approx([36.0, -15.84, 30.75, 27.94], abs=0.05)


def test_box_px_to_bfov_seam():
    b = cv.box_px_to_bfov(3557, 1069, 285, 215, 3840, 2048)
    assert b == pytest.approx([166.82, -13.41, 26.72, 18.90], abs=0.05)


def test_range_to_bfov_wrap():
    assert cv.range_to_bfov([350, 10], [-5, 5]) == pytest.approx([0, 0, 20, 10])
    assert cv.range_to_bfov([341.2, 0.0], [-20.2, -7.8]) == pytest.approx([-9.4, -14.0, 18.8, 12.4], abs=1e-6)


def test_hstar_bfov_matches_success():
    need("hstar_bench", "hos_bench")
    rnd = random.Random(0); tot = agree = 0
    for f in glob.glob(os.path.join(DATA, "hstar_bench", "hos_bench", "*", "annotation.json")):
        for t in json.load(open(f, encoding="utf8")):
            rng = hb.target_ranges(t); b = cv.range_to_bfov(rng[:2], rng[2:])
            for _ in range(200):
                y, p = rnd.uniform(-180, 180), rnd.uniform(-90, 90)
                tot += 1; agree += point_in_bfov(y, p, b) == hb.success(y, p, rng, True)
    assert agree / tot >= 0.98


def test_aprs_rows():
    need("aprs", "data", "test.parquet")
    r = cv.aprs_rows("test")
    assert len(r) == 2559
    assert collections.Counter(x["type"] for x in r) == {"UNIQ": 1023, "ALLO": 1021, "EGO": 367, "MULTIHOP": 148}
    assert all(math.isfinite(x["heading"]) for x in r)
    assert all(x["split"] == "test" and x["source"] == "aprs" for x in r)


def test_counts():
    need("eagle360_test", "test.json"); need("panospace", "test.jsonl"); need("hstar_bench", "hos_bench")
    e, p, h = cv.eagle_rows(), cv.panospace_rows(), cv.hstar_rows()
    assert (len(e), len(p), len(h)) == (360, 250, 600)
    ids = [x["id"] for x in e + p + h]
    assert len(set(ids)) == len(ids)
    for x in e + p + h:
        assert len(x["targets"][0]) == 4 and x["expect"] == "one" and x["distractors"] == []


def test_hstar_train_rows():
    need("hstar_train", "hos-sft", "hos_sft_sharegpt.jsonl"); need("hstar_train", "hos_sft_panorama_x")
    r = cv.hstar_train_rows()
    pairs = set()
    for l in open(os.path.join(DATA, "hstar_train", "hos-sft", "hos_sft_sharegpt.jsonl"), encoding="utf8"):
        x = json.loads(l)
        if not re.search(r"<answer>submit\(", x["conversations"][-1]["value"]):
            continue
        s = os.path.basename(x["images"][0]).split("_")[0]
        if glob.glob(os.path.join(DATA, "hstar_train", "hos_sft_panorama_x", "*", s, "*.jpg")):
            pairs.add((s, re.search(r"Human Instruction:\s*(.*)", x["conversations"][0]["value"]).group(1).strip()))
    assert len(r) == len(pairs) == 187
    assert len({x["id"] for x in r}) == len(r)
    for x in r:
        assert len(x["targets"][0]) == 4 and x["split"] == "train" and x["type"] == "HOS"
        assert os.path.exists(os.path.join(ROOT, x["image"]))
    assert not {x["scene"] for x in cv.hstar_rows()} & {x["scene"] for x in r}


def test_all_images_exist():
    need("aprs", "data", "test.parquet"); need("eagle360_test", "test.json"); need("panospace", "test.jsonl"); need("hstar_bench", "hos_bench")
    miss = [x["image"] for x in cv.aprs_rows("test") + cv.eagle_rows() + cv.panospace_rows() + cv.hstar_rows()
            if not os.path.exists(os.path.join(ROOT, x["image"]))]
    assert not miss, f"{len(miss)} ảnh thiếu, vd {miss[:2]}"


def test_pw_bfov():
    assert cv.pw_bfov([807, 464, 840, 508]) == pytest.approx([-35.2, 4.56, 5.80, 7.73], abs=0.05)  # lon_lat = (-35.19°, 4.52°)
    b = cv.pw_bfov([2014, 350, 16, 426])  # x1 < x0: hộp vắt qua mép ERP; lon_lat = 178.4°, 21.4°
    assert b == pytest.approx([178.4, 21.8, 8.79, 13.4], abs=0.1)


def test_panoworld_train_rows():
    if not os.path.isdir(os.path.join(DATA, "panoworld_img", "images")):
        pytest.skip("chưa tải ảnh PanoWorld")
    r = cv.panoworld_train_rows(max_n=50)
    assert 0 < len(r) <= 50
    assert len({x["scene"] for x in r}) == len(r) == len({x["id"] for x in r})  # một dòng mỗi video, id duy nhất
    for x in r:
        assert x["split"] == "train" and x["type"] == "PW" and x["source"] == "panoworld" and x["command"].startswith("find the ")
        assert -180 <= x["targets"][0][0] < 180 and os.path.exists(os.path.join(ROOT, x["image"]))


def test_pw_video():
    assert cv.pw_video("019cc67f-512f-4b8a-96ef-81f806c86ce1_frame_000002") == "019cc67f-512f-4b8a-96ef-81f806c86ce1"
    assert cv.pw_video("--Cm_rSOl6g_85s_95s") == "--Cm_rSOl6g_85s_95s"
