"""Lát "S2-khó": lệnh S2 (quan hệ) mà ảnh có ≥ 2 vật cùng loại với vật đích, nên phải dùng quan hệ mới chọn đúng.
    python mix/s2_hard.py
Loại vật đích lấy từ hộp PANDORA gần tâm đích nhất (< 5°) trên ảnh APRS test đã khớp PANDORA (Task 2B.1).
Ra: mix/s2h_candidates.jsonl, ảnh kiểm mix/review/S2H/<id>.jpg (xanh = đích, đỏ = vật cùng loại khác),
mix/review/s2hard.csv (id,suite,command,keep; đã có keep thì không ghi đè). Kiểm: python mix/review_app.py --set s2h
"""
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "pipeline")]
import absent_multi as am  # noqa: E402
from geo import gc  # noqa: E402

CANDS = os.path.join(HERE, "s2h_candidates.jsonl")
CSV = os.path.join(HERE, "review", "s2hard.csv")
NEAR = 5.0  # độ: tâm đích APRS phải cách hộp PANDORA < NEAR mới coi là biết loại


def same_category(row, objs):
    """(loại, [BFOV vật cùng loại khác đích]) nếu biết loại đích và có ≥ 1 vật cùng loại khác; không thì None."""
    y, p = row["targets"][0][:2]
    near = [o for o in objs if gc(y, p, o[1][0], o[1][1]) < NEAR]
    if not near:
        return None
    cat, box = min(near, key=lambda o: gc(y, p, o[1][0], o[1][1]))
    others = [b for c, b in objs if am.canon(c) == am.canon(cat) and b is not box]
    return (cat, others) if others else None


def candidates():
    a2p = {a: p for a, p, _ in json.load(open(am.MATCH))["pairs"]}
    objs = am.objects_by_image()
    out = []
    for l in open(os.path.join(HERE, "suites", "S2_test.jsonl"), encoding="utf8"):
        r = json.loads(l)
        p = a2p.get(os.path.basename(r["image"]))
        hit = same_category(r, objs[p]) if p else None
        if hit:
            out.append(dict(r, cat=hit[0], others=hit[1]))
    return out


def load_ids(path=CSV):
    """id các lệnh S2-khó đã kiểm (keep == 1); chưa có csv thì tập rỗng."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf8", newline="") as f:
        return {r["id"] for r in csv.DictReader(f) if (r.get("keep") or "").strip() == "1"}


def main():
    import review
    rows = candidates()
    with open(CANDS, "w", encoding="utf8") as f:
        f.writelines(json.dumps(dict(r, expect="one", suite="S2H"), ensure_ascii=False) + "\n" for r in rows)
    os.makedirs(os.path.join(HERE, "review", "S2H"), exist_ok=True)
    for r in rows:
        boxes = [(b, (255, 0, 0)) for b in r["others"]] + [(r["targets"][0], (0, 255, 0))]
        review.draw(dict(r, expect=f"{r['cat']} x{len(r['others']) + 1}"), boxes).save(
            os.path.join(HERE, "review", "S2H", r["id"] + ".jpg"), quality=85)
    filled = False
    if os.path.exists(CSV):
        with open(CSV, encoding="utf8", newline="") as f:
            filled = any((x.get("keep") or "").strip() for x in csv.DictReader(f))
    if filled:
        print("s2hard.csv đã có keep, giữ nguyên")
    else:
        with open(CSV, "w", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "suite", "command", "keep"])
            w.writerows((r["id"], "S2H", r["command"], "") for r in rows)
    print(len(rows), "lệnh S2-khó ->", os.path.join(HERE, "review", "S2H"))


if __name__ == "__main__":
    main()
