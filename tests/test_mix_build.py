import collections, os
import numpy as np
import pytest
from PIL import Image
from conftest import ROOT

os.sys.path.insert(0, os.path.join(ROOT, "mix"))
import importlib.util  # noqa: E402

# nạp theo đường dẫn: tên "build" có thể trùng gói `build` đã cài trong site-packages
_spec = importlib.util.spec_from_file_location("mix_build", os.path.join(ROOT, "mix", "build.py"))
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)


def test_assign_suite():
    got = {t: bd.assign_suite({"type": t}) for t in ["EAGLE", "PS_REF", "UNIQ", "ALLO", "EGO", "MULTIHOP", "HOS"]}
    assert got == dict(EAGLE="S1", PS_REF="S1", UNIQ="S1", ALLO="S2", EGO="S3", MULTIHOP="S3", HOS="S4")
    assert bd.assign_suite({"type": "X"}) is None


def test_split_dev_by_scene():
    rows = [{"id": i, "scene": f"s{i % 20}"} for i in range(100)]
    tr, dev = bd.split_dev(rows)
    assert len(tr) + len(dev) == 100
    assert len({r["scene"] for r in dev}) == 2 and len({r["scene"] for r in tr}) == 18
    assert not {r["scene"] for r in tr} & {r["scene"] for r in dev}
    assert bd.split_dev(rows) == (tr, dev)  # seed 0 cố định


def test_leak_finds_scene_and_hash(tmp_path):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (64, 128), dtype=np.uint8)
    Image.fromarray(arr).save(tmp_path / "a.png")
    Image.fromarray(arr).save(tmp_path / "b.png")  # cùng nội dung, khác tên
    Image.fromarray(rng.integers(0, 256, (64, 128), dtype=np.uint8)).save(tmp_path / "c.png")
    r = lambda i, img, scene: {"id": i, "image": str(tmp_path / img), "scene": scene}
    assert bd.leak([r(1, "a.png", "x")], [r(2, "c.png", "x")]) == {"x"}  # chung scene (ảnh khác)
    assert bd.leak([r(1, "a.png", "x")], [r(2, "b.png", "y")]) == {str(tmp_path / "a.png")}  # chung ảnh, khác tên
    assert bd.leak([r(1, "a.png", "x")], [r(2, "c.png", "y")]) == set()


def test_leak_chain(tmp_path):
    base = np.full((64, 128), 100, dtype=np.uint8)
    for n, off in dict(a=0, b=5, c=10, far=100).items():  # a-b, b-c cách 5/255 (< 8/255), a-c cách 10/255
        Image.fromarray(base + off).save(tmp_path / f"{n}.png")
    r = lambda i, img, **k: dict({"id": i, "image": str(tmp_path / img), "scene": img, "source": "aprs"}, **k)
    got = bd.leak([r(1, "b.png"), r(2, "c.png"), r(3, "far.png")], [r(4, "a.png")])
    assert got == {str(tmp_path / "b.png"), str(tmp_path / "c.png")}  # c bị cờ qua chuỗi dù a-c >= thr
    pw = [r(1, "b.png", source="panoworld", scene="pw_v"), r(2, "far.png", source="panoworld", scene="pw_v")]
    assert "pw_v" in bd.leak(pw, [r(4, "a.png")])  # một khung bị cờ -> cả video


def test_built_suites():
    d = os.path.join(ROOT, "mix", "suites")
    if not os.path.exists(os.path.join(d, "S4_test.jsonl")):
        pytest.skip("chưa chạy mix/build.py")
    n = {s: sum(1 for _ in open(os.path.join(d, f"{s}_test.jsonl"), encoding="utf8")) for s in ["S1", "S2", "S3", "S4"]}
    assert n == dict(S1=600, S2=600, S3=515, S4=600)


def test_built_ids_unique_and_one_pw_per_scene():
    d = os.path.join(ROOT, "mix")
    if not (os.path.exists(os.path.join(d, "train.jsonl")) and os.path.exists(os.path.join(d, "dev.jsonl"))):
        pytest.skip("chưa chạy mix/build.py")
    import json
    rows = [json.loads(l) for f in ("train.jsonl", "dev.jsonl") for l in open(os.path.join(d, f), encoding="utf8")]
    assert len({r["id"] for r in rows}) == len(rows)
    pw = collections.Counter(r["scene"] for r in rows if r["source"] == "panoworld")
    assert pw and max(pw.values()) == 1


def test_split_dev_keeps_near_duplicate_panoramas_together(tmp_path):
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, (64, 128), dtype=np.uint8)
    Image.fromarray(arr).save(tmp_path / "a.png")
    Image.fromarray(np.clip(arr.astype(int) + 2, 0, 255).astype(np.uint8)).save(tmp_path / "b.png")  # gần trùng a, khác scene
    rows = [{"id": "a", "scene": "sa", "image": str(tmp_path / "a.png")}, {"id": "b", "scene": "sb", "image": str(tmp_path / "b.png")}]
    for i in range(18):
        Image.fromarray(rng.integers(0, 256, (64, 128), dtype=np.uint8)).save(tmp_path / f"o{i}.png")
        rows.append({"id": f"o{i}", "scene": f"s{i}", "image": str(tmp_path / f"o{i}.png")})
    for seed in range(20):
        tr, dev = bd.split_dev(rows, seed=seed)
        side = {r["id"]: k for k, part in enumerate((tr, dev)) for r in part}
        assert side["a"] == side["b"]
    assert bd.scene_key({"scene": "pw_CM17PtoRSUc_14.0_24.0"}) == bd.scene_key({"scene": "pw_CM17PtoRSUc_30.0_40.0"}) == "pw_yt_CM17PtoRSUc"
    assert bd.scene_key({"scene": "pw_-8EUHRbTIg8_28"}) == bd.scene_key({"scene": "pw_-8EUHRbTIg8_12s_20s"}) == "pw_yt_-8EUHRbTIg8"
    assert bd.scene_key({"scene": "pw_USA__017e2341-4b84-4731-a76e-dc4b86c55747"}) == "pw_USA__017e2341-4b84-4731-a76e-dc4b86c55747"


def test_leak_flags_train_row_with_same_path_as_test(tmp_path):
    Image.fromarray(np.full((64, 128), 7, np.uint8)).save(tmp_path / "a.png")
    r = lambda i, scene: {"id": i, "image": str(tmp_path / "a.png"), "scene": scene}
    assert bd.leak([r(1, "x")], [r(2, "y")]) == {str(tmp_path / "a.png")}
