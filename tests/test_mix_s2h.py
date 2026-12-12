import os, sys
from conftest import ROOT

sys.path.insert(0, os.path.join(ROOT, "mix"))
import s2_hard as sh  # noqa: E402

ROW = {"targets": [[10, 0, 8, 8]]}


def test_same_category_needs_known_type_and_a_sibling():
    objs = [("chair", [11, 1, 8, 8]), ("chair", [90, 0, 8, 8]), ("table", [40, 0, 20, 10])]
    cat, others = sh.same_category(ROW, objs)
    assert cat == "chair" and others == [[90, 0, 8, 8]]  # hộp của chính đích bị loại
    assert sh.same_category(ROW, [("chair", [11, 1, 8, 8]), ("table", [40, 0, 20, 10])]) is None  # chỉ 1 cái
    assert sh.same_category(ROW, [("chair", [60, 0, 8, 8]), ("chair", [90, 0, 8, 8])]) is None  # không hộp nào gần đích


def test_load_ids_only_keep_1(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("id,suite,command,keep\na,S2H,x,1\nb,S2H,x,0\nc,S2H,x,\n", encoding="utf8")
    assert sh.load_ids(str(p)) == {"a"}
    assert sh.load_ids(str(tmp_path / "none.csv")) == set()
