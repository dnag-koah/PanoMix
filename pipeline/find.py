"""find(): lệnh tiếng Việt + panorama -> kết quả cho robot.
Thứ tự: tách lệnh -> ứng viên -> lọc hướng -> lọc quan hệ -> ngưỡng -> (VLM nếu còn nhiều ứng viên ngang nhau) -> quyết định."""
from geo import RELATIONS, in_ego, wrap180
from parse import parse
from propose import propose
from verify import Choice, verify

# ponytail: hai hằng số chỉnh trên tập dev (Task 3.6, bước 2), không chỉnh trên test.
ABSENT_THR = 0.20   # điểm detector dưới mức này coi như không có vật (0,30 -> 0,20: Task 2B.7 bước 5, Ours-train trên mix/dev)
CLOSE = 0.05        # chênh điểm dưới mức này coi như ngang nhau -> cần VLM


def side_vi(yaw, heading):
    d = wrap180(yaw - heading)
    return "phía trước" if abs(d) <= 45 else "phía sau" if abs(d) >= 135 else "bên phải" if d > 0 else "bên trái"


def find(img, command_vi, detect, heading=0.0, use_relation=True, use_ego=True, use_verify=True, verify_backend="claude",
         verify_all=None, all_verify=False, phrase="target", all_thr=None, all_k=10, vote=1):
    """verify_backend "claude": VLM chỉ khi còn ứng viên ngang điểm (Ours-zero). "qwen:<ckpt>" (Ours-train, ruling 24): verifier
    đã fine-tune xem MỌI ứng viên còn lại (như lúc train, train/verify_data.py) và quyết định số / NONE / ASK.
    verify_all: mặc định True với "qwen:", False với "claude"; Ours-zero trên test (24/10, không có API key) = Qwen3-VL gốc
    với verify_all=False, tức đúng luồng Ours-zero, chỉ thay Claude bằng Qwen chưa fine-tune.
    all_verify (thử trên dev 25/10): lệnh "tất cả" hỏi verifier TỪNG ứng viên (1 tile), chỉ giữ ứng viên được trả "1"; mặc định
    nhánh này trả mọi ứng viên vượt ngưỡng (không qua verifier) nên báo nhầm khi vật không có.
    Nút lúc chạy của Task 2B.9 (chọn trên dev, không train lại): phrase "command" đưa detector nguyên câu lệnh như lúc fine-tune
    detector và lúc sinh dữ liệu verifier (mặc định: cụm `target` đã tách); all_thr / all_k: ngưỡng và số ứng viên riêng cho lệnh
    "tất cả"; vote > 1: hỏi verifier với thứ tự ứng viên đảo, lấy đáp án nhiều phiếu (xem `_vote`)."""
    if verify_all is None:
        verify_all = verify_backend.startswith(("qwen:", "qwen2:"))
    cmd = parse(command_vi)
    cands = propose(img, command_vi if phrase == "command" else cmd.target, detect, k=all_k if cmd.want_all else 10)
    if use_ego and cmd.ego:
        cands = [c for c in cands if in_ego(c["bfov"], heading, cmd.ego)]
    if use_relation and cmd.anchor and cmd.relation:
        anchors = [a for a in propose(img, cmd.anchor, detect, k=5) if a["score"] >= ABSENT_THR]
        rel = RELATIONS[cmd.relation]
        cands = [c for c in cands if any(rel(c["bfov"], a["bfov"]) for a in anchors)]
    thr = all_thr if cmd.want_all and all_thr is not None else ABSENT_THR
    cands = [c for c in cands if c["score"] >= thr]
    if not cands:
        return {"status": "none", "targets": [], "say": "Em không tìm thấy vật đó."}
    if cmd.want_all:
        if use_verify and verify_backend.startswith("qwen2:"):  # verifier v2 trả "ALL: 1,3" / một số / NONE
            ch = _vote(img, command_vi, cands, verify_backend, heading, vote)
            cands = [cands[i - 1] for i in ch.picks] or ([cands[ch.choice - 1]] if ch.choice else (cands if ch.ambiguous else []))
        elif all_verify and use_verify:
            cands = [c for c in cands if verify(img, command_vi, [c], backend=verify_backend, heading=heading).choice == 1]
        if not cands:
            return {"status": "none", "targets": [], "say": "Em không tìm thấy vật đó."}
        return {"status": "all", "targets": cands, "say": f"Em thấy {len(cands)} vật."}
    if use_verify and verify_all:
        return _decide(_vote(img, command_vi, cands, verify_backend, heading, vote), cands, heading)
    top = [c for c in cands if cands[0]["score"] - c["score"] < CLOSE]
    if len(top) == 1 or not use_verify:
        return {"status": "one", "targets": [cands[0]], "say": f"Ở {side_vi(cands[0]['bfov'][0], heading)}."}
    return _decide(verify(img, command_vi, top, backend=verify_backend, heading=heading), top, heading)


def _vote(img, command_vi, cands, backend, heading, n):
    """n = 1: một lần hỏi. n > 1: thêm thứ tự đảo ngược và xoay vòng (tối đa 3 thứ tự khác nhau), đổi đáp án về số gốc, lấy đáp án
    nhiều phiếu nhất; hoà thì thứ tự gốc thắng. Giảm thiên lệch theo vị trí ứng viên."""
    k = len(cands)
    orders = list(dict.fromkeys(tuple(o) for o in (range(k), range(k - 1, -1, -1), [*range(1, k), 0])))[:n]
    keys = []
    for o in orders:
        ch = verify(img, command_vi, [cands[i] for i in o], backend=backend, heading=heading)
        keys.append(("ask",) if ch.ambiguous else ("all", tuple(sorted(o[i - 1] + 1 for i in ch.picks))) if ch.picks
                    else ("one", o[ch.choice - 1] + 1) if ch.choice else ("none",))
    best = max(keys, key=keys.count)
    return {"ask": lambda: Choice(ambiguous=True, reason="ask"), "all": lambda: Choice(picks=list(best[1]), reason="all"),
            "one": lambda: Choice(choice=best[1]), "none": lambda: Choice(reason="none")}[best[0]]()


def _decide(ch, top, heading):
    if ch.ambiguous:
        where = ", ".join(f"số {i} ở {side_vi(c['bfov'][0], heading)}" for i, c in enumerate(top, 1))
        return {"status": "ask", "targets": top, "say": f"Em thấy {len(top)} vật giống nhau: {where}. Anh/chị muốn cái nào?"}
    if ch.choice is None or not 1 <= ch.choice <= len(top):
        return {"status": "none", "targets": [], "say": "Em không tìm thấy vật đó."}
    t = top[ch.choice - 1]
    return {"status": "one", "targets": [t], "say": f"Ở {side_vi(t['bfov'][0], heading)}."}
