import json, os, random
from conftest import ROOT

os.sys.path.insert(0, os.path.join(ROOT, "mix"))
import absent_multi as am  # noqa: E402

B = [0.0, 0.0, 10.0, 10.0]


def test_canon():
    assert am.canon("Couch") == "sofa" and am.canon("Chairs") == "chair" and am.canon("shoes") == "shoes"


def test_absent_never_present():
    objs = [("sofa", B), ("chair", B)]
    got = {am.make_absent("a.jpg", objs, ["couch", "chair", "lamp"], random.Random(s))["command"] for s in range(50)}
    assert all(c.endswith(("lamp", "lamp?", "lamp here?", "lamps")) for c in got)
    r = am.make_absent("a.jpg", objs, ["couch", "chair", "lamp"], random.Random(0))
    assert (r["expect"], r["targets"], r["type"]) == ("none", [], "NONE")


def test_absent_none_when_vocab_exhausted():
    assert am.make_absent("a.jpg", [("sofa", B), ("chair", B)], ["couch", "chair"], random.Random(0)) is None


def test_multi_needs_two():
    assert am.make_multi("a.jpg", [("chair", B)], random.Random(0), "ask") is None
    objs = [("chair", [i, 0, 5, 5]) for i in range(3)] + [("lamp", B)]
    r = am.make_multi("a.jpg", objs, random.Random(0), "ask")
    assert len(r["targets"]) == 3 and r["expect"] == "ask" and r["type"] == "MULTI" and r["command"] == "find the chair"
    r = am.make_multi("a.jpg", objs, random.Random(0), "all")
    assert r["expect"] == "all" and r["command"] == "find all the chairs"


def test_multi_skips_synonym_siblings():
    objs = [("cup", B), ("cup", B), ("wine glass", B), ("wine glass", B)]
    assert make_multi_none(objs)
    assert am.make_multi("a.jpg", objs + [("chair", B), ("chair", B)], random.Random(0), "ask")["command"] == "find the chair"


def make_multi_none(objs):
    return am.make_multi("a.jpg", objs, random.Random(0), "ask") is None


def test_load_reviewed(tmp_path, monkeypatch):
    rows = lambda sp, n: [dict(id=f"s5_{sp}_{i}", suite="S5", split=sp) for i in range(n)]
    for name, rr in (("train", rows("train", 2)), ("test", rows("test", 3))):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rr))
    monkeypatch.setattr(am, "TRAIN", str(tmp_path / "train.jsonl"))
    monkeypatch.setattr(am, "TEST", str(tmp_path / "test.jsonl"))
    monkeypatch.setattr(am, "REVIEW_CSV", str(tmp_path / "review.csv"))
    ids = lambda: sorted(r["id"] for r in am.load_reviewed())
    assert ids() == ["s5_train_0", "s5_train_1"]  # chưa có review.csv
    (tmp_path / "review.csv").write_text("id,suite,command,keep\ns5_test_0,S5,x,\ns5_test_1,S5,x,1\ns5_test_2,S5,x,0\n")
    assert ids() == ["s5_test_1", "s5_train_0", "s5_train_1"]
    monkeypatch.setattr(am, "TEST", str(tmp_path / "missing.jsonl"))
    try:
        am.load_reviewed()
        assert False
    except FileNotFoundError:
        pass


def test_present_control_same_template():
    objs = [("chair", [i, 0, 5, 5]) for i in range(2)] + [("lamp", [30, 5, 8, 8]), ("couch", [90, 0, 40, 20])]
    voc = ["chair", "lamp", "sofa", "tv"]
    r = am.make_present("a.jpg", objs, voc, random.Random(0), am.TEMPLATES[1])
    assert r["type"] == "PRESENT" and r["expect"] == "one" and len(r["targets"]) == 1
    assert r["command"] in ("where is the lamp?", "where is the sofa?")  # chair có 2 cái: không phải đối chứng
    r = am.make_present("a.jpg", objs, voc, random.Random(0), am.TEMPLATES[3])
    assert r["expect"] == "all" and r["command"].startswith("find all the ") and len(r["targets"]) == 1
    assert am.make_present("a.jpg", [("chair", B), ("chair", B)], voc, random.Random(0), am.TEMPLATES[0]) is None
    assert am.template(r["command"]) == am.TEMPLATES[3] and am.template("is there an oven here?") == am.TEMPLATES[2]


def test_pandora_xfov_is_longitude_span():
    import math
    b = am.pandora_bfov([0.0, math.radians(60), 30.0, 20.0, 0.0])
    assert abs(b[2] - 60.0) < 1e-9  # w tiếp tuyến 30 ở vĩ độ 60 -> 60 độ kinh độ
    assert am.pandora_bfov([0.0, math.radians(89.9), 100.0, 20.0, 0.0])[2] == 360.0


def test_generated_templates_do_not_reveal_expect():
    import collections
    if not os.path.exists(am.TRAIN) or not os.path.exists(am.TEST):
        import pytest
        pytest.skip("chưa chạy mix/absent_multi.py")
    for rows in (am._read(am.TRAIN), [r for r in am._read(am.TEST) if r["suite"] == "S5"]):
        m = collections.defaultdict(set)
        for r in rows:
            m[am.template(r["command"])].add(r["expect"])
        assert None not in m and all(len(v) >= 2 for v in m.values()), dict(m)
    test = am._read(am.TEST)
    s5 = collections.Counter((am.template(r["command"]), r["type"]) for r in test if r["suite"] == "S5")
    assert sum(s5.values()) == 300 and all(s5[(t, "NONE")] == s5[(t, "PRESENT")] for t in am.TEMPLATES)
    assert sum(r["suite"] == "S6" for r in test) == 300 and len({r["id"] for r in test}) == len(test)
    train = am._read(am.TRAIN)
    assert sum(r["type"] == "PRESENT" for r in train) == sum(r["type"] == "NONE" for r in train)
    assert len({r["id"] for r in train}) == len(train)


def test_absent_classes_follow_present_distribution():
    voc = ["lamp", "chair", "tv", "bed"]
    slots = [("a.jpg", [("bed", B)], am.TEMPLATES[0], random.Random(i)) for i in range(4)]
    rows = am.match_absent_classes(slots, ["lamp", "lamp", "chair", "tv"], voc)
    assert sorted(am.class_word(r["command"]) for r in rows) == ["chair", "lamp", "lamp", "tv"]  # đúng hạn ngạch
    assert all(r["expect"] == "none" for r in rows)
    assert am.class_word("find all the glasses") == "glass" and am.class_word("is there an oven here?") == "oven"


def test_class_word_baseline_near_chance():
    if not os.path.exists(am.TRAIN) or not os.path.exists(am.TEST):
        import pytest
        pytest.skip("chưa chạy mix/absent_multi.py")
    train, test = am._read(am.TRAIN), am._read(am.TEST)
    tr, te = am.word_baseline(train, test, lambda r: am.class_word(r["command"]))
    assert te <= 0.60 and tr <= 0.60, (tr, te)
    assert am.word_baseline(train, test, lambda r: am.template(r["command"])) == (0.5, 0.5)
