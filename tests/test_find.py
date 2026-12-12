import find as F
from parse import Command
from verify import Choice

TABLE = {"score": 0.8, "bfov": [0, -20, 40, 20]}
ON_TABLE = {"score": 0.6, "bfov": [2, -8, 4, 10]}
ON_TABLE_2 = {"score": 0.6, "bfov": [-8, -8, 4, 10]}
ON_FLOOR = {"score": 0.7, "bfov": [60, -40, 4, 8]}


def setup(monkeypatch, bottles, cmd=None, choice=None):
    monkeypatch.setattr(F, "parse", lambda s: cmd or Command(target="water bottle", anchor="table", relation="on"))
    monkeypatch.setattr(F, "propose", lambda img, phrase, det, k=10: [TABLE] if phrase == "table" else bottles)
    monkeypatch.setattr(F, "verify", lambda img, c, cands, backend="claude", **kw: choice)


def test_relation_picks_bottle_on_table(monkeypatch):
    setup(monkeypatch, [ON_FLOOR, ON_TABLE])
    r = F.find("x.jpg", "tìm chai nước trên bàn", None)
    assert r["status"] == "one" and r["targets"] == [ON_TABLE]


def test_no_bottle_on_table_means_none(monkeypatch):
    setup(monkeypatch, [ON_FLOOR])
    assert F.find("x.jpg", "tìm chai nước trên bàn", None)["status"] == "none"


def test_two_equal_bottles_ask_when_vlm_says_ambiguous(monkeypatch):
    setup(monkeypatch, [ON_TABLE, ON_TABLE_2], choice=Choice(choice=None, ambiguous=True))
    r = F.find("x.jpg", "tìm chai nước trên bàn", None)
    assert r["status"] == "ask" and len(r["targets"]) == 2 and "?" in r["say"]


def test_want_all_returns_every_match(monkeypatch):
    setup(monkeypatch, [ON_TABLE, ON_TABLE_2], cmd=Command(target="water bottle", anchor="table", relation="on", want_all=True))
    assert F.find("x.jpg", "tìm tất cả chai nước trên bàn", None)["status"] == "all"


def test_want_all_uses_verifier_v2_picks(monkeypatch):
    setup(monkeypatch, [ON_TABLE, ON_TABLE_2, ON_FLOOR], cmd=Command(target="water bottle", want_all=True))
    seen = []

    def fake(img, c, cands, backend="claude", **kw):
        seen.append((backend, len(cands), kw.get("heading")))
        return Choice(picks=[1, 3], reason="all")
    monkeypatch.setattr(F, "verify", fake)
    r = F.find("x.jpg", "tìm tất cả chai nước", None, heading=45.0, verify_backend="qwen2:/ck")
    assert r["status"] == "all" and r["targets"] == [ON_TABLE, ON_FLOOR] and seen == [("qwen2:/ck", 3, 45.0)]
    monkeypatch.setattr(F, "verify", lambda img, c, cands, backend="claude", **kw: Choice(reason="none"))
    assert F.find("x.jpg", "tìm tất cả chai nước", None, verify_backend="qwen2:/ck")["status"] == "none"


def test_want_all_verified_per_candidate(monkeypatch):
    setup(monkeypatch, [ON_TABLE, ON_TABLE_2], cmd=Command(target="water bottle", want_all=True))
    # verifier xem từng ứng viên một: giữ cái trả "1"
    monkeypatch.setattr(F, "verify", lambda img, c, cands, backend="claude", **kw: Choice(choice=1) if cands == [ON_TABLE_2] else Choice(reason="none"))
    r = F.find("x.jpg", "tìm tất cả chai nước", None, verify_backend="qwen:/ck", all_verify=True)
    assert r["status"] == "all" and r["targets"] == [ON_TABLE_2]
    monkeypatch.setattr(F, "verify", lambda img, c, cands, backend="claude", **kw: Choice(reason="none"))
    assert F.find("x.jpg", "tìm tất cả chai nước", None, verify_backend="qwen:/ck", all_verify=True)["status"] == "none"


def test_ablation_without_relation_takes_top_score(monkeypatch):
    setup(monkeypatch, [ON_FLOOR, ON_TABLE])
    r = F.find("x.jpg", "tìm chai nước trên bàn", None, use_relation=False, use_verify=False)
    assert r["targets"] == [ON_FLOOR]


def test_qwen_backend_sees_all_candidates(monkeypatch):
    setup(monkeypatch, [ON_FLOOR, ON_TABLE], cmd=Command(target="water bottle"))  # điểm khác xa: nhánh Claude không gọi VLM
    seen = []

    def fake(img, c, cands, backend="claude", **kw):
        seen.append((backend, len(cands)))
        return Choice(choice=2)
    monkeypatch.setattr(F, "verify", fake)
    r = F.find("x.jpg", "tìm chai nước", None, verify_backend="qwen:/ck")
    assert seen == [("qwen:/ck", 2)] and r["status"] == "one" and r["targets"] == [ON_TABLE]
    monkeypatch.setattr(F, "verify", lambda img, c, cands, backend="claude", **kw: Choice(reason="none"))
    assert F.find("x.jpg", "tìm chai nước", None, verify_backend="qwen:/ck")["status"] == "none"
    monkeypatch.setattr(F, "verify", lambda img, c, cands, backend="claude", **kw: Choice(ambiguous=True))
    assert F.find("x.jpg", "tìm chai nước", None, verify_backend="qwen:/ck")["status"] == "ask"
    seen.clear()
    monkeypatch.setattr(F, "verify", fake)
    assert F.find("x.jpg", "tìm chai nước", None)["targets"] == [ON_FLOOR] and seen == []  # Claude: chỉ khi ngang điểm
    # Ours-zero bằng Qwen gốc (verify_all=False): như nhánh Claude, điểm khác xa thì không gọi VLM
    assert F.find("x.jpg", "tìm chai nước", None, verify_backend="qwen:/base", verify_all=False)["targets"] == [ON_FLOOR]
    assert seen == []


def test_ours_train_method_threads_backend():
    import eval_vi as E
    assert E.METHODS["ours_train"]["verify_backend"].startswith("qwen:")
    assert E.METHODS["ours_train_norel"] == dict(E.METHODS["ours_train"], use_relation=False)
    assert E.METHODS["ours_zero"]["verify_all"] is False and E.METHODS["ours_zero"]["verify_backend"].startswith("qwen:")


def test_vote_maps_permuted_answers_back(monkeypatch):
    setup(monkeypatch, [ON_TABLE, ON_TABLE_2, ON_FLOOR], cmd=Command(target="water bottle"))
    # verifier luôn chọn ON_FLOOR dù nó đứng ở vị trí nào -> sau khi đổi về số gốc, cả 3 phiếu trùng nhau
    monkeypatch.setattr(F, "verify", lambda img, c, cands, backend="claude", **kw: Choice(choice=cands.index(ON_FLOOR) + 1))
    r = F.find("x.jpg", "tìm chai nước", None, verify_backend="qwen2:/ck", vote=3)
    assert r["status"] == "one" and r["targets"] == [ON_FLOOR]
    # thiên lệch vị trí: luôn chọn số 1 -> ba phiếu khác nhau, hoà thì thứ tự gốc thắng
    monkeypatch.setattr(F, "verify", lambda img, c, cands, backend="claude", **kw: Choice(choice=1))
    assert F.find("x.jpg", "tìm chai nước", None, verify_backend="qwen2:/ck", vote=3)["targets"] == [ON_TABLE]
    # hai phiếu ALL cùng tập (đổi về số gốc) thắng một phiếu NONE
    calls = []

    def fake(img, c, cands, backend="claude", **kw):
        calls.append(1)
        return Choice(reason="none") if len(calls) == 2 else Choice(picks=sorted(cands.index(x) + 1 for x in (ON_TABLE, ON_FLOOR)))
    monkeypatch.setattr(F, "verify", fake)
    monkeypatch.setattr(F, "parse", lambda s: Command(target="water bottle", want_all=True))
    r = F.find("x.jpg", "tìm tất cả chai nước", None, verify_backend="qwen2:/ck", vote=3)
    assert r["status"] == "all" and r["targets"] == [ON_TABLE, ON_FLOOR] and len(calls) == 3


def test_phrase_and_all_threshold_knobs(monkeypatch):
    seen = []
    monkeypatch.setattr(F, "parse", lambda s: Command(target="water bottle", want_all=True))
    monkeypatch.setattr(F, "propose", lambda img, phrase, det, k=10: seen.append((phrase, k)) or [ON_TABLE, {"score": 0.15, "bfov": [90, 0, 5, 5]}])
    assert len(F.find("x.jpg", "find all bottles", None, use_verify=False)["targets"]) == 1  # 0,15 < ABSENT_THR
    assert len(F.find("x.jpg", "find all bottles", None, use_verify=False, phrase="command", all_thr=0.1, all_k=20)["targets"]) == 2
    assert seen == [("water bottle", 10), ("find all bottles", 20)]


def test_opt_dev_suite_score_weights_suites_like_test():
    from opt_dev import suite_score
    rows = [dict(id=i, type=t, ok=o) for i, t, o in [("a", "UNIQ", 1), ("b", "EGO", 0), ("c", "MULTIHOP", 1), ("h", "HOS", 1),
                                                    ("d", "HOS", 0), ("e", "ALLO", 1), ("f", "NONE", 1), ("g", "MULTI", 0)]]
    rows[3]["train"] = True  # HOS của train: tính vào S4, không vào HOS dev
    m, s, hos_dev = suite_score(rows)
    assert s == {"S1": 100, "S2": 100, "S3": 50, "S4": 50, "S5": 100, "S6": 0} and hos_dev == 0 and abs(m - 400 / 6) < 1e-9


def test_oracle_dev_ceiling_per_expect():
    from oracle_dev import ceiling
    t1, t2 = [0, 0, 20, 20], [90, 0, 20, 20]
    c = [dict(score=0.9, bfov=[0, 0, 10, 10]), dict(score=0.15, bfov=[90, 0, 10, 10]), dict(score=0.8, bfov=[-90, 0, 10, 10])]
    assert ceiling(dict(expect="one", targets=[t1]), c, 10, 0.2)
    assert not ceiling(dict(expect="one", targets=[t2]), c, 10, 0.2) and ceiling(dict(expect="one", targets=[t2]), c, 10, 0.1)
    assert not ceiling(dict(expect="all", targets=[t1, t2]), c, 10, 0.2) and ceiling(dict(expect="all", targets=[t1, t2]), c, 2, 0.1)
    assert not ceiling(dict(expect="ask", targets=[t1, t2]), c, 1, 0.1) and ceiling(dict(expect="ask", targets=[t1, t2]), c, 3, 0.1)
    assert ceiling(dict(expect="none", targets=[]), c, 10, 0.2)
