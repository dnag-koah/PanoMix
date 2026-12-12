"""Ghép PanoMix: bộ test S1-S4 (+S5/S6 nếu đã kiểm tay), train chung, dev, kiểm rò rỉ.

    cd mix && ../.venv/Scripts/python.exe build.py
Ra: mix/suites/S{n}_test.jsonl, mix/train.jsonl, mix/dev.jsonl, mix/stats.md
"""
import collections, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert as cv  # noqa: E402

ROOT = cv.ROOT
SUITE = dict(EAGLE="S1", PS_REF="S1", UNIQ="S1", ALLO="S2", EGO="S3", MULTIHOP="S3", HOS="S4")
S1_PER_SOURCE, S2_N = 200, 600
THUMB_CACHE = os.path.join(cv.PW_CACHE, "thumbs.npz")


def assign_suite(row):
    return SUITE.get(row["type"])


def scene_key(r):
    """Khoá panorama khi tách dev: scene, riêng PanoWorld lấy YouTube id (bỏ hậu tố đoạn `_14.0_24.0`, `_28`, `_12s_20s`)."""
    m = re.fullmatch(r"pw_([A-Za-z0-9_-]{11})(?:_\d+(?:\.\d+)?s?)+", r["scene"])
    return "pw_yt_" + m.group(1) if m else r["scene"]


def split_dev(rows, frac=0.1, seed=0, cache=None, thr=8 / 255):
    """Tách theo panorama: trả (train, dev). Nhóm = thành phần liên thông nối các dòng cùng `scene_key` HOẶC cùng thành phần
    ảnh thu nhỏ (như leak(), ảnh gần trùng); dev chứa round(frac * số nhóm) nhóm (tối thiểu 1). Dòng không có `image` chỉ theo scene."""
    ab = lambda r: os.path.join(ROOT, r["image"])
    imgs = sorted({ab(r) for r in rows if "image" in r})
    comp = components(imgs, cache, thr) if len(imgs) > 1 else {}
    par = {}

    def f(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for r in rows:
        if "image" in r and ab(r) in comp:
            par[f("c%d" % comp[ab(r)])] = f("s" + scene_key(r))
    groups = sorted({f("s" + scene_key(r)) for r in rows})
    random.Random(seed).shuffle(groups)
    dev = set(groups[:max(1, round(frac * len(groups)))])
    return [r for r in rows if f("s" + scene_key(r)) not in dev], [r for r in rows if f("s" + scene_key(r)) in dev]


def thumb(path):
    """Ảnh xám 32×16 (BOX) dạng vector 512 uint8; draft() giải mã JPEG ở độ phân giải thấp cho nhanh (dùng thống nhất mọi ảnh)."""
    with Image.open(path) as im:
        im.draft("L", (128, 64))
        return np.asarray(im.convert("L").resize((32, 16), Image.BOX), dtype=np.uint8).ravel()


def thumbs(paths, cache=None):
    have = {}
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        have = dict(zip(z["paths"].tolist(), z["t"]))
    todo = [p for p in dict.fromkeys(paths) if p not in have]
    if todo:
        with ThreadPoolExecutor(8) as ex:
            have.update(zip(todo, ex.map(thumb, todo)))
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache, paths=np.array(list(have)), t=np.stack(list(have.values())))
    return {p: have[p] for p in paths}


def leak(train, test, cache=None, thr=8 / 255):
    """Khoá phía TRAIN gây rò rỉ: `scene` chung với test, và `image` (đường dẫn trong dòng, tính từ gốc repo) của mọi ảnh train
    nằm cùng thành phần liên thông với một ảnh test trong đồ thị ảnh (cạnh = ảnh thu nhỏ 32×16 xám có sai khác tuyệt đối trung bình
    < thr; nối cả train-train nên bắt được chuỗi khung hình A_test-B_train-C_train). Với dòng PanoWorld bị cờ, thêm cả `scene`
    (= video) để loại mọi dòng của video đó. Loại dòng train r nếu r["scene"] hoặc r["image"] nằm trong kết quả."""
    out = {r["scene"] for r in train} & {r["scene"] for r in test}
    ab = lambda r: os.path.join(ROOT, r["image"])
    te = {ab(r) for r in test}
    paths = sorted({ab(r) for r in train} | te)
    if te and train:
        comp = components(paths, cache, thr)
        bad = {comp[p] for p in te}
        flagged = {p for p in paths if comp[p] in bad}  # gồm cả ảnh test: dòng train cùng đường dẫn với test cũng bị cờ
        for r in train:
            if ab(r) in flagged:
                out.add(r["image"])
                if r.get("source") == "panoworld":
                    out.add(r["scene"])
    return out


def components(paths, cache=None, thr=8 / 255):
    """{đường dẫn: mã thành phần} trên đồ thị ảnh: cạnh khi ảnh thu nhỏ 32×16 xám có sai khác tuyệt đối trung bình < thr."""
    t = thumbs(paths, cache)
    X = np.stack([t[p] for p in paths]).astype(np.float32)
    order = np.argsort(X.mean(1), kind="stable")  # MAD >= |chênh trung bình| nên chỉ so các cặp có trung bình gần nhau
    X, paths = X[order], [paths[i] for i in order]
    m = X.mean(1)
    parent = list(range(len(paths)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(0, len(paths), 1000):
        hi = np.searchsorted(m, m[min(i + 999, len(paths) - 1)] + thr * 255, side="right")
        d = cdist(X[i:i + 1000], X[i:hi], "cityblock") / (255 * X.shape[1])
        for a, b in zip(*np.nonzero(d < thr)):
            parent[find(i + a)] = find(i + b)
    return {p: find(i) for i, p in enumerate(paths)}


def aprs_leak_hist(train, test, cache=None):
    """Cỡ (số ảnh) các thành phần chứa ảnh test và ảnh APRS train -> {cỡ: số thành phần}."""
    ab = lambda r: os.path.join(ROOT, r["image"])
    tr, te = {ab(r) for r in train if r["source"] == "aprs"}, {ab(r) for r in test}
    comp = components(sorted(tr | te), cache)
    by = collections.defaultdict(set)
    for p, c in comp.items():
        by[c].add(p)
    return collections.Counter(len(v) for v in by.values() if v & te and v & tr)


def sample_tests():
    rnd = random.Random(0)
    aprs = cv.aprs_rows("test")
    by = lambda rows, t: [r for r in rows if r["type"] == t]
    pick = lambda rows, n: rnd.sample(rows, min(n, len(rows)))
    parts = [pick(cv.eagle_rows(), S1_PER_SOURCE), pick(cv.panospace_rows(), S1_PER_SOURCE), pick(by(aprs, "UNIQ"), S1_PER_SOURCE),
             pick(by(aprs, "ALLO"), S2_N), by(aprs, "EGO") + by(aprs, "MULTIHOP"), cv.hstar_rows()]
    return [dict(r, suite=assign_suite(r)) for p in parts for r in p]


def reviewed():
    """S5/S6 (Task 2B.4): rows có `suite` S5/S6 và `split` test/train; vắng module hoặc review.csv thì bỏ qua."""
    try:
        import absent_multi
        return absent_multi.load_reviewed()
    except (ImportError, FileNotFoundError):
        return []


def dump(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def table(rows, key):
    c = collections.Counter((key(r), r["source"], r["expect"]) for r in rows)
    return "| " + " | ".join(["bộ", "nguồn", "expect", "số lệnh"]) + " |\n|---|---|---|---|\n" + "".join(
        f"| {k[0]} | {k[1]} | {k[2]} | {n} |\n" for k, n in sorted(c.items()))


def main():
    rev = reviewed()
    test = sample_tests() + [r for r in rev if r["split"] == "test"]
    train = cv.aprs_rows("train") + cv.hstar_train_rows() + cv.panoworld_train_rows() + [r for r in rev if r["split"] == "train"]
    bad = leak(train + cv.panoworld_train_rows(all_frames=True), test, THUMB_CACHE)  # mọi khung PW đã tải, để bắt cờ theo video
    hist = aprs_leak_hist(train, test, THUMB_CACHE)
    dropped = collections.Counter(r["source"] for r in train if r["scene"] in bad or r["image"] in bad)
    train = [r for r in train if r["scene"] not in bad and r["image"] not in bad]
    train, dev = split_dev(train, cache=THUMB_CACHE)
    assert not leak(train + dev, test, THUMB_CACHE), "còn rò rỉ train/dev -> test"
    for s in sorted({r["suite"] for r in test}):
        dump(os.path.join(HERE, "suites", f"{s}_test.jsonl"), [r for r in test if r["suite"] == s])
    dump(os.path.join(HERE, "train.jsonl"), train)
    dump(os.path.join(HERE, "dev.jsonl"), dev)
    with open(os.path.join(HERE, "stats.md"), "w", encoding="utf8") as f:
        f.write("# PanoMix: thống kê\n\n## Test (số lệnh theo bộ × nguồn × expect)\n\n" + table(test, lambda r: r["suite"]))
        f.write("\n## Train và dev (theo nguồn × expect)\n\n" + table(train, lambda r: "train") + table(dev, lambda r: "dev").split("\n", 2)[2])
        f.write("\n## Loại vì rò rỉ (dòng train/dev trùng scene hoặc ảnh với test)\n\n"
                + ("".join(f"- {s}: {n}\n" for s, n in sorted(dropped.items())) or "Không có.\n"))
        bins = [(2, 2), (3, 3), (4, 4), (5, 9), (10, 49), (50, 10 ** 9)]
        f.write("\n### Cỡ thành phần rò rỉ APRS (thành phần có ảnh test và ảnh APRS train; cỡ = số ảnh train + test)\n\n"
                "| cỡ | số thành phần |\n|---|---|\n" + "".join(
                    f"| {lo if lo == hi else f'{lo}–{hi}' if hi < 10 ** 9 else f'≥ {lo}'} | {sum(n for k, n in hist.items() if lo <= k <= hi)} |\n"
                    for lo, hi in bins))
        try:
            import absent_multi as am
            f.write("\n## S5/S6 theo mẫu câu × expect (ruling 23)\n\n| phần | bộ | mẫu câu | loại | expect | số lệnh |\n|---|---|---|---|---|---|\n")
            for part, rows in (("test (ứng viên, chưa kiểm tay)", am._read(am.TEST)), ("train + dev", train + dev)):
                c = collections.Counter((r["suite"], am.template(r["command"]), r["type"], r["expect"]) for r in rows if r.get("suite") in ("S5", "S6"))
                f.write("".join(f"| {part} | {k[0]} | `{k[1]}` | {k[2]} | {k[3]} | {n} |\n" for k, n in sorted(c.items())))
            s5tr, s5te = am._read(am.TRAIN), am._read(am.TEST)
            f.write("\n### Luật chỉ-chữ trên S5 (none vs có mặt; fit trên train S5, ngẫu nhiên = 0,50)\n\n| đoán theo | train | test (ứng viên) |\n|---|---|---|\n")
            for name, key in (("tên loại (canon)", lambda r: am.class_word(r["command"])), ("mẫu câu", lambda r: am.template(r["command"]))):
                a, b = am.word_baseline(s5tr, s5te, key)
                f.write(f"| {name} | {a:.3f} | {b:.3f} |\n")
        except (ImportError, FileNotFoundError):
            pass
        f.write("\n## Ghi chú\n\n- Đích train H* là hộp tổng hợp 60×40 độ quanh điểm `submit` (hos_sft không có hộp thật); detector không"
                " train trên các dòng này (train/det_data.det_rows).\n"
                "- S1 phải báo **theo từng nguồn** (EAGLE-360 / PanoSpace / APRS UNIQ) bên cạnh số gộp: EAGLE-360, PanoWorld và HVS đã"
                " được train trên miền benchmark của chính họ, và hos_sft (train H*) có một ảnh trùng hệt ảnh test H*"
                " (đã loại ở trên, nhưng cho thấy độ gần miền).\n"
                "- S5 test = 150 vắng mặt (NONE) + 150 đối chứng có mặt (PRESENT) cùng phân bố mẫu câu; báo balanced accuracy và theo mẫu câu.\n"
                "- Đối thủ nhận ảnh ERP đã cuộn để hướng robot (heading) ở giữa ảnh (competitors/common.rolled), cả train lẫn test.\n"
                "- Dev tách theo panorama: nhóm theo scene (PanoWorld theo YouTube id) và theo thành phần ảnh gần trùng (như rò rỉ).\n"
                "- Các bộ dựa PANDORA (S5/S6) chỉ có ảnh trong nhà.\n"
                "- PanoWorld train: ngoài trời, câu `find the X`, mỗi video một dòng (khung đầu); mọi khung đã tải của video đều được kiểm rò rỉ.\n"
                "- Rò rỉ: đồ thị ảnh (sai khác trung bình < 8/255 trên ảnh 32×16 xám), loại mọi ảnh train cùng thành phần liên thông với ảnh test.\n")


if __name__ == "__main__":
    main()
