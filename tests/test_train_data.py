import json, os
import numpy as np
import pytest
from PIL import Image
from conftest import ROOT

os.sys.path.insert(0, os.path.join(ROOT, "train"))
import det_data as dd  # noqa: E402
import verify_data as vd  # noqa: E402
import detector_baseline as db  # noqa: E402
from geo import gc  # noqa: E402
from verify import parse_choice  # noqa: E402


def test_view_box_roundtrip():
    x1, y1, x2, y2 = dd.bfov_to_view_box([30, -10, 20, 15], 45, -15)
    a, e = db.pixel_to_angles((x1 + x2) / 2, (y1 + y2) / 2, 45, -15)
    assert gc(a, e, 30, -10) < 1


def test_view_box_behind_is_none():
    assert dd.bfov_to_view_box([180, 0, 10, 10], 0, -15) is None


def test_view_box_mostly_outside_is_none():
    assert dd.bfov_to_view_box([50, -15, 20, 20], 0, -15) is None  # tâm ở mép FoV, nửa ngoài ảnh
    assert dd.bfov_to_view_box([0, -15, 30, 30], 0, -15) is not None


@pytest.fixture
def erp(tmp_path):
    p = tmp_path / "erp.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 128, 3), dtype=np.uint8)).save(p)
    return str(p)


def test_make_sample_answers(erp, tmp_path):
    cands = [{"score": 1, "bfov": [b, 0, 10, 10]} for b in (-90, 0, 90)]
    row = {"id": "r", "image": erp, "command": "x", "expect": "one", "targets": [[0, 0, 20, 20]]}
    out = tmp_path / "t"
    s = vd.make_sample(row, cands, out)
    assert s["answer"] == "2" and len(s["images"]) == 3 and all(os.path.exists(p) for p in s["images"])
    assert s["prompt"].count("<image>") == 3 and "x" in s["prompt"]
    assert vd.make_sample({**row, "expect": "all", "targets": [[-90, 0, 20, 20], [90, 0, 20, 20]]}, cands, out) is None
    assert "ALL" not in s["prompt"]
    assert vd.make_sample({**row, "expect": "ask"}, cands, out)["answer"] == "ASK"
    assert vd.make_sample({**row, "targets": [[180, 0, 20, 20]]}, cands, out)["answer"] == "NONE"
    assert vd.make_sample({**row, "expect": "none", "targets": []}, cands, out)["answer"] == "NONE"


def test_parse_choice():
    assert parse_choice("2", 3).choice == 2
    assert parse_choice("ASK", 3).ambiguous
    c = parse_choice("7", 3)
    assert c.choice is None and not c.ambiguous and c.reason == "invalid"
    c = parse_choice("NONE", 3)
    assert c.choice is None and c.reason == "none"
    assert parse_choice("ALL:1,4", 4).reason == "invalid"  # verifier không có đáp án ALL (ruling 24)
    assert parse_choice("không biết", 3).reason == "invalid"
    # verifier v2
    assert parse_choice("ALL: 3,1", 4, allow_all=True).picks == [1, 3]
    assert parse_choice("ALL: 1,5", 4, allow_all=True).reason == "invalid"


def test_make_sample_v2(erp, tmp_path):
    cands = [{"score": 1, "bfov": [b, 0, 10, 10]} for b in (-90, 0, 175)]  # ứng viên 3 vắt qua mép khi vẽ
    row = {"id": "r", "image": erp, "command": "x", "expect": "one", "targets": [[0, 0, 20, 20]], "heading": 30.0}
    s = vd.make_sample(row, cands, tmp_path / "t", v2=True)
    assert s["answer"] == "2" and len(s["images"]) == 4 and s["prompt"].count("<image>") == 4 and "ALL" in s["prompt"]
    assert Image.open(s["images"][0]).size == (768, 384)  # ảnh toàn cảnh có khung đánh số
    both = {**row, "expect": "all", "targets": [[-90, 0, 20, 20], [175, 0, 20, 20]]}
    assert vd.make_sample(both, cands, tmp_path / "t", v2=True)["answer"] == "ALL: 1,3"
    assert vd.make_sample({**both, "targets": [[60, 0, 5, 5]]}, cands, tmp_path / "t", v2=True)["answer"] == "NONE"
    assert len(vd.rows_for_verifier([row, both, {**row, "type": "EGO"}], v2=True)) == 3
    from verify import overview  # khung sát mép phải (vắt qua mép) và sát cực dưới: không được lỗi
    edge = [{"bfov": [179.9, -89.5, 0.4, 3]}, {"bfov": [-180, 89.9, 50, 2]}, {"bfov": [0, 0, 0, 0]}]
    assert overview(erp, edge, heading=0.0).size == (768, 384)


def test_load_box_detector_unknown_name_raises():
    import panospace_baseline as ps
    with pytest.raises(FileNotFoundError, match="no/such/ckpt"):
        ps.load_box_detector(True, "no/such/ckpt")


def test_det_rows_skip_hstar_synthetic_boxes():
    rows = [dict(id=i, expect=e, source=s) for i, (e, s) in enumerate([("one", "aprs"), ("one", "hstar"), ("none", "pandora"), ("one", "panoworld")])]
    assert [r["id"] for r in dd.det_rows(rows)] == [0, 3]


def test_gdino_caption_and_target():
    import train_gdino as tg
    assert tg.caption("Find the 2.5 m lamp. Left?") == "find the 2,5 m lamp, left."
    assert tg.to_target([100, 200, 50, 100], 640, 640) == [125 / 640, 250 / 640, 50 / 640, 100 / 640]


def test_gdino_total_loss_drops_broken_enc_ce():
    import train_gdino as tg
    d = {"loss_ce": 1.0, "loss_bbox": 1.0, "loss_giou": 1.0, "loss_ce_enc": 5e4, "loss_bbox_enc": 1.0,
         "loss_ce_0": 1.0, "cardinality_error": 9.0}
    assert tg.total_loss(d) == 2 + 5 + 2 + 5 + 2


def test_verifier_rows_and_sharegpt():
    rows = [{"expect": "all", "type": "MULTI"}, {"expect": "one", "type": "EGO"}, {"expect": "ask", "type": "MULTI"}]
    assert vd.rows_for_verifier(rows) == [rows[2]]
    s = vd.sharegpt({"images": [os.path.join(ROOT, "train", "verify", "a_1.jpg")], "prompt": "Ứng viên 1: <image>\nx", "answer": "1"})
    assert s["images"] == ["train/verify/a_1.jpg"] and s["conversations"][1] == {"from": "gpt", "value": "1"}
    assert s["conversations"][0]["value"].count("<image>") == len(s["images"])


def test_score_predictions(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [{"predict": "2", "label": "2"}, {"predict": "NONE.", "label": "NONE"},
                                                    {"predict": "ASK", "label": "1"}, {"predict": "xx", "label": "ASK"}]))
    assert vd.score_predictions(str(p)) == (0.5, 4)


def test_gdino_top_matches_hf_post_process():
    """gdino_top bỏ phần giải mã nhãn nhưng phải cho đúng điểm và khung như post_process_grounded_object_detection."""
    import torch
    from types import SimpleNamespace
    from panospace_baseline import gdino_top
    try:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny", local_files_only=True)
    except Exception:
        pytest.skip("không có processor GDINO trong cache")
    g = torch.Generator().manual_seed(0)
    out = SimpleNamespace(logits=torch.randn(2, 900, 256, generator=g) * 3, pred_boxes=torch.rand(2, 900, 4, generator=g) * 0.5 + 0.1)
    ids = proc.tokenizer(["a red chair."] * 2, return_tensors="pt").input_ids
    out.logits[..., ids.shape[1]:] = float("-inf")  # như mô hình thật: ngoài độ dài câu là -inf
    sizes = [(640, 640), (480, 320)]
    ref = proc.post_process_grounded_object_detection(out, ids, threshold=0.0, text_threshold=0.0, target_sizes=sizes)
    for r, mine in zip(ref, gdino_top(out, sizes)):
        order = r["scores"].argsort(descending=True)[:5]
        assert [s for s, _ in mine] == pytest.approx(r["scores"][order].tolist())
        assert [x for _, b in mine for x in b] == pytest.approx(r["boxes"][order].flatten().tolist(), abs=1e-3)
