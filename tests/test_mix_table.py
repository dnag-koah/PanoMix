import importlib.util, json, os
import pytest
from conftest import ROOT
import eval_vi as E

# nạp theo đường dẫn, như test_mix_build: tránh trùng tên gói đã cài
_spec = importlib.util.spec_from_file_location("mix_table", os.path.join(ROOT, "mix", "table.py"))
tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb)

T = [[10, 0, 10, 10]]
OK = {"status": "one", "targets": [{"bfov": [12, 1, 4, 4]}]}
BAD = {"status": "one", "targets": [{"bfov": [60, 0, 4, 4]}]}


def ann_rows(n=4):
    return [dict(id=f"r{i}", image="x.jpg", command="c", type="UNIQ", expect="one", heading=0, targets=T, split="test") for i in range(n)]


def write_jsonl(p, rows):
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")


def write_res(d, suite, method, oks, sec=1.0):
    rows = [dict(id=f"r{i}", type="UNIQ", ok=ok, sec=sec) for i, ok in enumerate(oks)]
    (d / f"mix_{suite}_{method}.json").write_text(json.dumps(dict(rows=rows, sec_total=sec * len(rows))), encoding="utf8")


def test_table_two_methods_cell_75(tmp_path):
    write_res(tmp_path, "S1", "ours", [True, True, True, False])
    write_res(tmp_path, "S1", "base", [True, False, False, False], sec=2.0)
    md = tb.build_table(str(tmp_path), ours="ours")
    lines = md.splitlines()
    assert [l.split("|")[1].strip() for l in lines[2:4]] == ["base", "ours"]
    assert "75.0 (" in [l for l in lines if l.startswith("| ours")][0]
    assert lines[2].endswith("| 2.00 |") and lines[3].endswith("| 1.00 |")
    assert "McNemar" in md and "S1" in lines[0]


def test_s2h_column_is_s2_subset_not_in_tb(tmp_path):
    write_res(tmp_path, "S1", "m", [True, True, True, True])
    write_res(tmp_path, "S2", "m", [True, False, False, False])
    md = tb.build_table(str(tmp_path), s2h={"r1", "r2"})
    head, row = md.splitlines()[0], [l for l in md.splitlines() if l.startswith("| m")][0]
    assert "| S1 | S2 | S2H | TB (S1–S2) |" in head
    assert row.split(" | ")[3].startswith("0.0")  # S2H = r1, r2 đều sai
    assert row.split(" | ")[4] == "62.5"  # TB = (100 + 25) / 2, không tính S2H
    assert "S2H" not in tb.build_table(str(tmp_path)).splitlines()[0]  # không có id -> không có cột


def test_table_mcnemar_skipped_when_ids_differ(tmp_path):
    write_res(tmp_path, "S1", "ours", [True] * 4)
    write_res(tmp_path, "S1", "base", [True] * 3)
    assert "khác tập lệnh" in tb.build_table(str(tmp_path), ours="ours")


def test_table_ignores_dev_and_macro_average(tmp_path):
    write_res(tmp_path, "S1", "m", [True, True, True, True])
    write_res(tmp_path, "S2", "m", [False, False, False, False])
    write_res(tmp_path, "dev", "m", [False])
    row = [l for l in tb.build_table(str(tmp_path)).splitlines() if l.startswith("| m")][0]
    assert "50.0" in row and "dev" not in row


def test_pred_missing_id_asserts(tmp_path):
    with pytest.raises(AssertionError, match="thiếu dự đoán.*r3"):
        E.score_pred(ann_rows(), [dict(id=f"r{i}", **OK) for i in range(3)])


def test_pred_extra_id_asserts():
    with pytest.raises(AssertionError, match="thừa.*zz"):
        E.score_pred(ann_rows(), [dict(id=f"r{i}", **OK) for i in range(4)] + [dict(id="zz", **OK)])


def test_pred_invalid_scores_wrong():
    rows = E.score_pred(ann_rows(2), [dict(id="r0", status="invalid"), dict(id="r1", status="one", targets=[], sec=3)])
    assert [r["ok"] for r in rows] == [False, False] and rows[1]["sec"] == 3


def test_ann_pred_end_to_end(tmp_path, monkeypatch):
    ann = tmp_path / "S3_test.jsonl"
    write_jsonl(ann, ann_rows())
    pred = tmp_path / "p.jsonl"
    write_jsonl(pred, [dict(id=f"r{i}", **(OK if i < 3 else BAD), sec=0.5) for i in range(4)])
    out = tmp_path / "o.json"
    E.main(["--ann", str(ann), "--pred", str(pred), "--name", "eagle_train", "--out", str(out)])
    d = json.load(open(out, encoding="utf8"))
    assert [r["ok"] for r in d["rows"]] == [True, True, True, False] and d["sec_total"] >= 0
    assert E.suite_of(str(ann)) == "S3" and E.suite_of("mix/dev.jsonl") == "dev" and E.suite_of(None, "test") == "test"


def test_load_rows_split_rules(tmp_path):
    rows = ann_rows(3)
    rows[0]["split"] = "dev"
    ann = tmp_path / "a.jsonl"
    write_jsonl(ann, rows)
    assert len(E.load_rows(str(ann))) == 3                      # --ann: mọi dòng
    assert [r["id"] for r in E.load_rows(str(ann), "dev")] == ["r0"]  # --split nêu rõ thì lọc


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "bench_vi", "annotations.jsonl")), reason="chưa có bench_vi")
def test_load_rows_default_is_bench_dev():
    rows = E.load_rows()
    assert rows and {r["split"] for r in rows} == {"dev"}


def test_tb_only_over_common_suites(tmp_path):
    write_res(tmp_path, "S1", "full", [True] * 4)
    write_res(tmp_path, "S2", "full", [False] * 4)
    write_res(tmp_path, "S1", "part", [True, True, False, False])
    lines = tb.build_table(str(tmp_path)).splitlines()
    assert "TB (S1)" in lines[0]
    assert "| 100.0 |" in [l for l in lines if l.startswith("| full")][0]  # không bị kéo xuống bởi S2
    assert "| 50.0 |" in [l for l in lines if l.startswith("| part")][0]


def test_tb_dash_when_no_common_suite(tmp_path):
    write_res(tmp_path, "S1", "a", [True] * 4)
    write_res(tmp_path, "S2", "b", [True] * 4)
    lines = tb.build_table(str(tmp_path)).splitlines()
    assert lines[0].count("TB") == 1 and "TB (" not in lines[0]
    assert all("| – | " in l.rsplit("|", 3)[0] + "| " or " – |" in l for l in lines[2:4])


def test_tb_range_label(tmp_path):
    for s in ("S1", "S2", "S3"):
        write_res(tmp_path, s, "m", [True] * 4)
    assert "TB (S1–S3)" in tb.build_table(str(tmp_path)).splitlines()[0]


def test_mcnemar_default_skips_own_variants_and_vs_override(tmp_path):
    write_res(tmp_path, "S1", "ours_train", [True, True, True, False])
    write_res(tmp_path, "S1", "ours_zero", [True] * 4)       # biến thể của mình, tốt nhất nhưng bị loại
    write_res(tmp_path, "S1", "hybrid_norel", [True] * 4)
    write_res(tmp_path, "S1", "eagle", [True, False, False, False])
    write_res(tmp_path, "S1", "hvs", [False] * 4)
    md = tb.build_table(str(tmp_path), ours="ours_train")
    assert "vs eagle (" in md and "vs ours_zero" not in md and "vs hybrid" not in md
    md = tb.build_table(str(tmp_path), ours="ours_train", vs="hvs, hybrid")
    assert "vs hybrid_norel (" in md


def test_empty_rows_file_is_skipped(tmp_path):
    write_res(tmp_path, "S1", "ours", [True] * 4)
    write_res(tmp_path, "S2", "ours", [])
    write_res(tmp_path, "S2", "base", [True] * 4)
    md = tb.build_table(str(tmp_path), ours="ours")
    assert "S2" in md.splitlines()[0] and "McNemar S2" not in md and "McNemar S1" not in md


def test_pred_duplicate_id_asserts():
    with pytest.raises(AssertionError, match="trùng.*r0"):
        E.score_pred(ann_rows(2), [dict(id="r0", **OK), dict(id="r0", **OK), dict(id="r1", **OK)])


def test_sec_dash_when_preds_have_no_sec(tmp_path):
    rows = E.score_pred(ann_rows(2), [dict(id="r0", status="none"), dict(id="r1", status="none")])
    assert all("sec" not in r for r in rows)
    (tmp_path / "mix_S1_eagle.json").write_text(json.dumps(dict(rows=[dict(r, ok=True) for r in rows])), encoding="utf8")
    write_res(tmp_path, "S1", "ours", [True, False], sec=2.0)
    lines = {l.split(" | ")[0][2:]: l for l in tb.build_table(str(tmp_path)).splitlines() if l.startswith("| ") and "phương" not in l}
    assert lines["eagle"].endswith("| – |") and lines["ours"].endswith("| 2.00 |")


def test_img_root_defaults_to_repo_root_with_ann():
    assert os.path.samefile(E.img_root_of("mix/suites/S1_test.jsonl"), ROOT)
    assert E.img_root_of(None) == E.BENCH and E.img_root_of("x.jsonl", "/imgs") == "/imgs"
