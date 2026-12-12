import eval_vi as E

T = [[10, 0, 10, 10]]


def test_score_one():
    assert E.score_one({"expect": "one", "targets": T}, {"status": "one", "targets": [{"bfov": [12, 1, 4, 4]}]})
    assert not E.score_one({"expect": "one", "targets": T}, {"status": "one", "targets": [{"bfov": [60, 0, 4, 4]}]})


def test_score_all_needs_every_target_and_no_extra():
    T2 = [[10, 0, 10, 10], [50, 0, 10, 10]]
    hit = {"status": "all", "targets": [{"bfov": [10, 0, 4, 4]}, {"bfov": [50, 0, 4, 4]}]}
    extra = {"status": "all", "targets": hit["targets"] + [{"bfov": [120, 0, 4, 4]}]}
    assert E.score_one({"expect": "all", "targets": T2}, hit)
    assert not E.score_one({"expect": "all", "targets": T2}, extra)


def test_score_ask_and_none():
    assert E.score_one({"expect": "ask", "targets": T}, {"status": "ask", "targets": []})
    assert E.score_one({"expect": "none", "targets": []}, {"status": "none", "targets": []})


def test_mcnemar_identical_is_one():
    assert E.mcnemar([True, False], [True, False]) == 1.0


def test_score_one_empty_targets_is_wrong():
    assert not E.score_one({"expect": "one", "targets": T}, {"status": "one", "targets": []})
