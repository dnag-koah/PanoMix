import aprs_baseline as ab


def test_ego_offset():
    assert ab.ego_offset("turn right to find the illuminated wooden reading table") == 90
    assert ab.ego_offset("Turn slightly left, and look for the plant") == -90
    assert ab.ego_offset("the round wooden table") is None


def test_in_sector_wraps():
    assert ab.in_sector(-175, 10, 180)
    assert not ab.in_sector(0, 0, 90)


def test_ego_only_keeps_directional_commands():
    descs = ["turn right to find the table", "the round wooden table", "behind you is a plant"]
    assert ab.ego_indices(range(3), descs) == [0, 2]


def test_resume_skips_done_samples(tmp_path):
    import json
    p = tmp_path / "aprs_x_partial.json"
    assert ab.load_partial(str(p), [5, 7, 9]) == ([], [5, 7, 9])
    p.write_text(json.dumps({"rows": [{"i": 7, "ok": True}]}), encoding="utf8")
    rows, todo = ab.load_partial(str(p), [5, 7, 9])
    assert rows == [{"i": 7, "ok": True}] and todo == [5, 9]
