# Độ chính xác verifier trên dev qua đúng đường verify.py (từng mẫu, transformers env chính), dùng tile đã lưu.
# Chạy trên server (env chính): python train/verify_dev.py > train/ckpt/qwen_verify_dev_verifypy.txt
import sys, json, collections
sys.path[:0] = ["pipeline", "experiments", "train"]
from PIL import Image
import verify
part = [json.loads(l) for l in open("train/verify/dev.part.jsonl")]
rows = {json.loads(l)["id"]: json.loads(l) for l in open("mix/dev.jsonl")}
ok = collections.Counter(); tot = collections.Counter()
cat = lambda t: t if t in ("NONE", "ASK", "1") else "2+"
with open("train/ckpt/qwen_verify_dev_verifypy.jsonl", "w") as f:
    for p in part:
        if not p["sample"]:
            continue
        imgs, lab = p["sample"]["images"], p["sample"]["conversations"][1]["value"]
        verify.tiles = lambda img, cands, imgs=imgs: [Image.open(x).convert("RGB") for x in imgs]
        r = rows[p["id"]]
        ch = verify.verify(r["image"], r["command"], [None] * len(imgs), backend="qwen:train/ckpt/qwen_verify")
        mine = "ASK" if ch.ambiguous else "NONE" if ch.reason == "none" else str(ch.choice) if ch.choice else "INVALID"
        tot[cat(lab)] += 1; ok[cat(lab)] += mine == lab
        f.write(json.dumps({"id": p["id"], "label": lab, "pred": mine}) + "\n")
print("acc %.4f n %d" % (sum(ok.values()) / sum(tot.values()), sum(tot.values())), {k: round(ok[k] / tot[k], 3) for k in tot})
