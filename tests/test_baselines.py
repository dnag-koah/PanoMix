import detector_baseline as db
import panospace_baseline as ps


def test_projection_roundtrip():
    db.self_check()


def test_panospace_sectors_and_bfov_iou():
    ps.self_check()


def test_ablation_args_set_views_fov_res_and_tag(monkeypatch):
    import argparse
    monkeypatch.setattr(db, "VIEWS", db.VIEWS_FULL)
    monkeypatch.setattr(db, "FOV", db.FOV)
    ap = argparse.ArgumentParser()
    db.add_view_args(ap)
    assert db.apply_view_args(ap.parse_args([])) == (None, "") and len(db.VIEWS) == 20 and db.FOV == 100
    assert db.apply_view_args(ap.parse_args(["--fast"])) == (512, "_fast") and len(db.VIEWS) == 8
    res, tag = db.apply_view_args(ap.parse_args(["--views", "20", "--fov", "120"]))
    assert (res, tag, len(db.VIEWS), db.FOV) == (None, "_v20_f120", 20, 120)
    assert db.apply_view_args(ap.parse_args(["--res", "512"])) == (512, "_r512")


def test_pixel_to_angles_follows_fov(monkeypatch):
    # pixel ở mép phải view: lệch tan(fov/2) -> với FoV 120 phải lệch đúng 60°
    monkeypatch.setattr(db, "FOV", 120)
    a, _ = db.pixel_to_angles(db.SIZE, db.SIZE / 2, 0, 0)
    assert abs(a - 60) < 1e-6
