"""Bảng chính PanoMix: phương pháp × S1..S6 từ results/mix_<bộ>_<phương pháp>.json.
    python mix/table.py --ours ours_train [--dir results]
Ô = % đúng (CI95 Wilson); TB = trung bình CHỈ trên các bộ mà MỌI phương pháp đều có (không CI; tiêu đề
ghi bộ nào, "–" nếu không có bộ chung); giây/lệnh = trung bình trên các dòng có `sec` ("–" nếu không dòng nào có). Cuối bảng: McNemar giữa --ours
và đối thủ tốt nhất (đúng nhiều nhất) ở từng bộ, chỉ khi hai bên cùng danh sách id. Đối thủ ứng viên:
--vs PREFIX[,PREFIX..] (tên phương pháp bắt đầu bằng một tiền tố); mặc định mọi phương pháp trừ tên bắt đầu
bằng "ours" hoặc "hybrid" (không phân biệt hoa thường), tức bỏ biến thể của chính mình. Bộ `dev` bị bỏ.
Cột S2H (S2-khó, mix/s2_hard.py) là lát con của S2 lọc theo id đã kiểm tay; không tính vào TB (đã nằm trong S2).
"""
import argparse, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from eval_vi import mcnemar, wilson  # noqa: E402

SUITES = [f"S{i}" for i in range(1, 7)]


def load(d):
    """{phương pháp: {bộ: rows}}; tên file mix_<bộ>_<phương pháp>.json (phương pháp có thể chứa '_')."""
    R = {}
    for f in glob.glob(os.path.join(d, "mix_*.json")):
        m = re.fullmatch(r"mix_([^_]+)_(.+)\.json", os.path.basename(f))
        rows = json.load(open(f, encoding="utf8"))["rows"] if m and m[1] in SUITES else None
        if rows:  # file rỗng bị bỏ
            R.setdefault(m[2], {})[m[1]] = rows
    return R


def acc(rows):
    return sum(r["ok"] for r in rows) / len(rows)


def build_table(d, ours=None, vs=None, s2h=None):
    R = load(d)
    for v in R.values():
        sub = [r for r in v.get("S2", []) if r["id"] in (s2h or ())]
        if sub:
            v["S2H"] = sub
    cols = [s for s in SUITES[:2] + ["S2H"] + SUITES[2:] if any(s in v for v in R.values())]
    common = [s for s in cols if s != "S2H" and all(s in v for v in R.values())]
    idx = [SUITES.index(c) for c in common]
    lab = (common[0] if len(common) == 1 else f"{common[0]}–{common[-1]}" if idx == list(range(idx[0], idx[-1] + 1))
           else ",".join(common)) if common else ""
    out = ["| phương pháp | " + " | ".join(cols + [f"TB ({lab})" if common else "TB", "giây/lệnh"]) + " |", "|---" * (len(cols) + 3) + "|"]
    for m in sorted(R):
        cells = []
        for s in cols:
            rows = R[m].get(s)
            if not rows:
                cells.append("–")
                continue
            k, n = sum(r["ok"] for r in rows), len(rows)
            lo, hi = wilson(k, n)
            cells.append(f"{100 * k / n:.1f} ({100 * lo:.1f}–{100 * hi:.1f})")
        allr = [r for rows in R[m].values() for r in rows]
        tb = f"{100 * sum(acc(R[m][s]) for s in common) / len(common):.1f}" if common else "–"
        secs = [r["sec"] for r in allr if "sec" in r]  # dự đoán đối thủ không có sec -> "–", không lấy trung bình số 0
        out.append(f"| {m} | " + " | ".join(cells) + f" | {tb} | {f'{sum(secs) / len(secs):.2f}' if secs else '–'} |")
    out.append("")
    if ours not in R:
        out.append(f"McNemar: không có phương pháp --ours={ours!r}")
        return "\n".join(out)
    pre = tuple(p.strip().lower() for p in vs.split(",")) if vs else ("ours", "hybrid")
    cand = (lambda m: m.lower().startswith(pre)) if vs else (lambda m: not m.lower().startswith(pre))
    for s in cols:
        others = {m: v[s] for m, v in R.items() if m != ours and s in v and cand(m)}
        if s not in R[ours] or not others:
            continue
        best = max(sorted(others), key=lambda m: acc(others[m]))
        A, B = R[ours][s], others[best]
        if [r["id"] for r in A] != [r["id"] for r in B]:
            out.append(f"- McNemar {s}: {ours} vs {best}: bỏ qua (khác tập lệnh)")
        else:
            out.append(f"- McNemar {s}: {ours} ({100 * acc(A):.1f}) vs {best} ({100 * acc(B):.1f}), n={len(A)}, "
                       f"p = {mcnemar([r['ok'] for r in A], [r['ok'] for r in B]):.4f}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--ours")
    ap.add_argument("--vs", help="tiền tố tên đối thủ ứng viên, cách nhau dấu phẩy (mặc định: trừ ours*/hybrid*)")
    a = ap.parse_args(argv)
    sys.path.insert(0, HERE)
    from s2_hard import load_ids
    print(build_table(a.dir, a.ours, a.vs, load_ids()))


if __name__ == "__main__":
    main()
