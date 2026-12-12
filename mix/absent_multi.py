"""S5 (vật vắng mặt -> expect "none", cộng đối chứng có mặt type PRESENT -> "one"/"all" cùng mẫu câu, ruling 23) và
S6 (nhiều vật cùng loại -> expect "ask"/"all") từ PANDORA (nhãn cầu, trong nhà). S5 test = 150 vắng mặt + 150 đối chứng.

PANDORA bbox = [lon_rad, lat_rad, w_độ, h_độ, góc_xoay_độ]; lon dương sang phải (yaw), lat dương lên (pitch)
(đã kiểm với hộp đích APRS: `verify_conversion`). Góc xoay trong mặt phẳng bị bỏ qua.

    python mix/absent_multi.py        # sinh mix/s56_test_candidates.jsonl, mix/s56_train.jsonl, in tỷ lệ khớp quy đổi
Sau đó: python mix/review.py, người dùng điền keep trong mix/review/review.csv; build.py gọi load_reviewed().
"""
import collections, csv, json, math, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert as cv  # noqa: E402
from geo import wrap180  # noqa: E402

TEST = os.path.join(HERE, "s56_test_candidates.jsonl")
TRAIN = os.path.join(HERE, "s56_train.jsonl")
REVIEW_CSV = os.path.join(HERE, "review", "review.csv")
PANDORA = os.path.join(cv.DATA, "pandora", "PANDORA")
MATCH = os.path.join(cv.ROOT, ".superpowers", "sdd", "plan", "scratch", "match_test.json")
SYN = json.load(open(os.path.join(HERE, "synonyms.json"), encoding="utf8"))
PLURAL = {"clothes", "shoes"}  # PANDORA đã đặt tên số nhiều
# Mẫu câu S5 (ruling 23): dùng chung cho dòng vắng mặt (none) và đối chứng có mặt (one; "find all" -> all 1 đích),
# để mẫu câu không lộ đáp án. "find all the {cs}" thêm vào để "find all" không luôn là "all".
TEMPLATES = ["find the {c}", "where is the {c}?", "is there {a} {c} here?", "find all the {cs}"]
MAX_MULTI = 8  # ponytail: quá 8 vật thì người kiểm không đếm nổi; nới nếu cần


def _sing(n):
    n = re.sub(r"\s+", " ", n.strip().lower())
    if n in PLURAL or n.endswith("ss"):
        return n
    if n.endswith("ies"):
        return n[:-3] + "y"
    if re.search(r"(ch|sh|x|s)es$", n):
        return n[:-2]
    return n[:-1] if n.endswith("s") else n


def canon(name):
    n = _sing(name)
    return SYN.get(n, n)


def _plural(c):
    return c if c in PLURAL else c + ("es" if re.search(r"(ch|sh|x|s)$", c) else "s")


def objects_by_image(source="pandora"):
    """ảnh (tên tệp PANDORA) -> [(tên loại, BFOV [yaw, pitch, x_fov, y_fov] độ)] của mọi vật (train + test)."""
    assert source == "pandora"
    out = {}
    for s in ("train", "test"):
        d = json.load(open(os.path.join(PANDORA, "annotations", s + ".json"), encoding="utf8"))
        name, img = {c["id"]: c["name"] for c in d["categories"]}, {i["id"]: i["file_name"] for i in d["images"]}
        for i in img.values():
            out.setdefault(i, [])
        for a in d["annotations"]:
            out[img[a["image_id"]]].append((name[a["category_id"]], pandora_bfov(a["bbox"])))
    return out


def pandora_bfov(bbox):
    """PANDORA [lon_rad, lat_rad, w, h, xoay] -> BFOV của mình. w là FOV trên mặt phẳng tiếp tuyến; x_fov của mình là span KINH ĐỘ
    (geo.point_in_bfov) nên giãn 1/cos(lat), chặn ở 360 (cos chặn dưới 0,1 gần cực)."""
    lon, lat, w, h, _ = bbox
    return [wrap180(math.degrees(lon)), math.degrees(lat), min(360.0, float(w) / max(math.cos(lat), 0.1)), float(h)]


def vocab_of(objs_by_img, min_images=5):
    c = collections.Counter(n for objs in objs_by_img.values() for n in {n for n, _ in objs})
    return sorted(n for n, k in c.items() if k >= min_images)


def _base(image, command, expect, targets, type_):
    return dict(image=image, command=command, type=type_, expect=expect, heading=0.0,
                targets=targets, distractors=[], source="pandora")


def _fmt(tpl, c):
    return tpl.format(c=c, cs=_plural(c), a="an" if c[0] in "aeiou" else "a")


def template(command):
    """Câu lệnh S5/S6 -> mẫu câu sinh ra nó (để kiểm mẫu câu không lộ expect)."""
    for pre, tpl in (("find all the ", TEMPLATES[3]), ("find the ", TEMPLATES[0]), ("where is the ", TEMPLATES[1]), ("is there ", TEMPLATES[2])):
        if command.startswith(pre):
            return tpl
    return None


def class_word(command):
    """Câu lệnh S5 -> tên loại (canon) trong câu."""
    pat = re.escape(template(command)).replace(r"\{c\}", "(.+)").replace(r"\{cs\}", "(.+)").replace(r"\{a\}", "an?")
    return canon(re.fullmatch(pat, command).group(1))


def absent_cands(objs, vocab):
    here = {canon(n) for n, _ in objs}
    return sorted({canon(c) for c in vocab} - here)


def make_absent(image, objs, vocab, rng, tpl=None, weights=None):
    """weights {loại: trọng số}: rút loại vắng mặt theo trọng số (dùng để khớp phân bố loại của đối chứng có mặt);
    mọi trọng số của loại hợp lệ bằng 0 thì rút đều."""
    cand = absent_cands(objs, vocab)
    if not cand:
        return None
    w = [weights.get(c, 0) for c in cand] if weights else []
    c = rng.choices(cand, w)[0] if any(w) else rng.choice(cand)
    return _base(image, _fmt(tpl or rng.choice(TEMPLATES), c), "none", [], "NONE")


def match_absent_classes(slots, present_classes, vocab):
    """slots [(ảnh, objs, tpl, rng)] theo thứ tự -> dòng vắng mặt có loại rút theo phân bố loại của đối chứng có mặt cùng phần
    (rút không hoàn lại theo hạn ngạch = số đối chứng mỗi loại; hết hạn ngạch hợp lệ thì theo tần suất), để luật chỉ-chữ
    "đoán expect theo tên loại" không hơn ngẫu nhiên. Ảnh ít loại hợp lệ được xếp trước cho dễ khớp."""
    freq = collections.Counter(present_classes)
    quota = collections.Counter(freq)
    order = sorted(range(len(slots)), key=lambda i: (len(absent_cands(slots[i][1], vocab)), i))
    out = [None] * len(slots)
    for i in order:
        image, objs, tpl, rng = slots[i]
        cand = absent_cands(objs, vocab)
        left = {c: quota[c] for c in cand if quota[c] > 0}
        r = make_absent(image, objs, vocab, rng, tpl, left or {c: freq[c] for c in cand})
        quota[class_word(r["command"])] -= 1
        out[i] = r
    return out


def word_baseline(train, test, key):
    """Luật chỉ-chữ trên S5: expect đa số (none / có mặt) theo key(dòng), fit trên train -> (độ chính xác train, test)."""
    lab = lambda r: r["expect"] == "none"
    tr, te = [r for r in train if r["suite"] == "S5"], [r for r in test if r["suite"] == "S5"]
    votes = collections.defaultdict(collections.Counter)
    for r in tr:
        votes[key(r)][lab(r)] += 1
    top = collections.Counter(lab(r) for r in tr).most_common(1)[0][0]
    pred = lambda r: votes[key(r)].most_common(1)[0][0] if key(r) in votes else top
    acc = lambda rows: sum(pred(r) == lab(r) for r in rows) / len(rows)
    return acc(tr), acc(te)


def make_present(image, objs, vocab, rng, tpl):
    """Đối chứng có mặt (ruling 23): loại vật trong vocab có ĐÚNG 1 cái trong ảnh (gộp đồng nghĩa nên cup + wine glass là 2),
    cùng mẫu câu với dòng vắng mặt -> expect one (mẫu "find all" -> all, 1 đích)."""
    g = collections.defaultdict(list)
    for n, b in objs:
        g[canon(n)].append(b)
    cand = sorted(c for c, v in g.items() if len(v) == 1 and c in {canon(v) for v in vocab})
    if not cand:
        return None
    c = rng.choice(cand)
    return _base(image, _fmt(tpl, c), "all" if tpl == TEMPLATES[3] else "one", [list(g[c][0])], "PRESENT")


def make_multi(image, objs, rng, mode):
    g = collections.defaultdict(list)
    for n, b in objs:
        g[_sing(n)].append(b)  # nhóm theo tên số ít, không gộp đồng nghĩa (tránh gộp cup với wine glass)
    cc = collections.Counter(canon(c) for c in g)  # loại có anh em đồng nghĩa trong ảnh (cup/wine glass) thì bỏ: đích mơ hồ
    cand = sorted(c for c, v in g.items() if 2 <= len(v) <= MAX_MULTI and cc[canon(c)] == 1)
    if not cand:
        return None
    c = rng.choice(cand)
    cmd, expect = ("find the " + c, "ask") if mode == "ask" else ("find all the " + _plural(c), "all")
    return _base(image, cmd, expect, [list(b) for b in g[c]], "MULTI")


def _ang(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def matched_pairs():
    """[(tên PANDORA, Filename APRS)] đã khớp ảnh thu nhỏ ở Task 2B.1 (mỗi ảnh PANDORA một Filename)."""
    pairs = {}
    for a, p, _ in json.load(open(MATCH))["pairs"]:
        pairs.setdefault(p, a)
    return sorted(pairs.items())


def verify_conversion(objs_by_img, pairs, thr=5.0):
    """Dòng APRS test có ảnh khớp PANDORA: khoảng cách (độ) từ tâm đích APRS tới hộp PANDORA gần nhất. -> (số dòng, tỷ lệ < thr, trung vị)."""
    a2p = {a: p for p, a in pairs}
    ds = []
    for r in cv.aprs_rows("test"):
        L = objs_by_img.get(a2p.get(r["scene"]))
        if L:
            t = r["targets"][0]
            ds.append(min(math.hypot(_ang(b[0], t[0]), b[1] - t[1]) for _, b in L))
    ds.sort()
    return len(ds), sum(d < thr for d in ds) / len(ds), ds[len(ds) // 2]


def build(n_test=300, seed=0):
    """Test: ảnh APRS test khớp PANDORA (scene = Filename APRS), mẫu seed; train: ảnh PANDORA không khớp ảnh test nào (mỗi bộ một dòng/ảnh)."""
    obi = objects_by_image()
    voc = vocab_of(obi)
    pairs = matched_pairs()
    matched = {p for p, _ in pairs}
    stem = lambda f: os.path.splitext(f)[0]
    out = {"test": [], "train": []}

    # S5: đối chứng có mặt trước, rồi loại vắng mặt rút theo phân bố loại của đối chứng cùng phần (match_absent_classes).
    # Test: khe chẵn vắng mặt, khe lẻ đối chứng, cặp khe (2i, 2i+1) cùng mẫu câu. Train: mỗi ảnh một cặp cùng mẫu câu.
    for split, items in (("test", [(f"data/aprs/test/{a}", img, a) for img, a in random.Random(f"{seed}:S5").sample(pairs, len(pairs))]),
                         ("train", [(f"data/pandora/PANDORA/images/{img}", img, img) for img in sorted(obi) if img not in matched])):
        rows, slots, n = [], [], 0
        for k, (path, img, name) in enumerate(items):
            if split == "test" and n >= n_test:
                break
            rng = random.Random(f"{seed}:S5:{img}")
            meta = dict(scene=name if split == "test" else "pandora_" + stem(img), split=split, suite="S5")
            tpl = TEMPLATES[(n // 2 if split == "test" else k) % len(TEMPLATES)]
            pres = make_present(path, obi[img], voc, rng, tpl) if split == "train" or n % 2 else None
            want_abs = split == "train" or n % 2 == 0
            if (want_abs and not absent_cands(obi[img], voc)) or (pres is None and (split == "train" or n % 2)):
                continue
            if want_abs:
                slots.append((path, obi[img], tpl, rng))
                rows.append(dict(meta, id=f"s5_{split[:2]}_{stem(name)}", slot=len(slots) - 1))
            if pres:
                rows.append(dict(pres, **meta, id=f"s5_{split[:2]}_{stem(name)}_p"))
            n += 1
        absent = match_absent_classes(slots, [class_word(r["command"]) for r in rows if "slot" not in r], voc)
        out[split] += [dict(absent[r.pop("slot")], **r) if "slot" in r else r for r in rows]
    for img, aprs in random.Random(f"{seed}:S6").sample(pairs, len(pairs)):  # S6: như cũ
        if sum(r["suite"] == "S6" for r in out["test"]) >= n_test:
            break
        k = sum(r["suite"] == "S6" for r in out["test"])
        r = make_multi(f"data/aprs/test/{aprs}", obi[img], random.Random(f"{seed}:S6:{img}"), "ask" if k % 2 == 0 else "all")
        if r:
            out["test"].append(dict(r, id=f"s6_te_{stem(aprs)}", scene=aprs, split="test", suite="S6"))
    for k, img in enumerate(f for f in sorted(obi) if f not in matched):
        r = make_multi(f"data/pandora/PANDORA/images/{img}", obi[img], random.Random(f"{seed}:S6:{img}"), "ask" if k % 2 == 0 else "all")
        if r:
            out["train"].append(dict(r, id=f"s6_tr_{stem(img)}", scene="pandora_" + stem(img), split="train", suite="S6"))
    return out


def _read(p):
    return [json.loads(l) for l in open(p, encoding="utf8")]


def load_reviewed():
    """Phẳng: mọi dòng train S5/S6 + dòng test có keep == 1 trong review.csv (chưa có csv thì không có dòng test)."""
    train, test = _read(TRAIN), _read(TEST)
    keep = set()
    if os.path.exists(REVIEW_CSV):
        with open(REVIEW_CSV, encoding="utf8", newline="") as f:
            keep = {r["id"] for r in csv.DictReader(f) if r["keep"].strip() == "1"}
    return train + [r for r in test if r["id"] in keep]


if __name__ == "__main__":
    if os.path.exists(REVIEW_CSV):
        with open(REVIEW_CSV, encoding="utf8", newline="") as f:
            assert not any((r.get("keep") or "").strip() for r in csv.DictReader(f)), "review.csv đã có keep: không sinh lại"
    obi = objects_by_image()
    n, rate, med = verify_conversion(obi, matched_pairs())
    print(f"quy đổi: {n} dòng APRS test khớp, {rate:.1%} có hộp PANDORA cách tâm đích < 5 độ, trung vị {med:.2f} độ")
    o = build()
    for split, p in (("test", TEST), ("train", TRAIN)):
        with open(p, "w", encoding="utf8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in o[split])
        print(split, sorted(collections.Counter((r["suite"], r["type"], r["expect"]) for r in o[split]).items()))
