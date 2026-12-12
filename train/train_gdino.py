"""Fine-tune Grounding DINO-tiny trên train/det (Task 2B.5 bước 5), dùng loss có sẵn của GroundingDinoForObjectDetection.
Mỗi epoch chấm dev: acc@1 (khung điểm cao nhất IoU >= 0,5 với khung đúng) và recall@5; giữ checkpoint acc@1 tốt nhất.

    python train/det_data.py                    # tạo train/det/{train,dev}.json trước
    python train/train_gdino.py [--epochs 3] [--n 64]   # --n: chạy thử với n ảnh mỗi tập
    python train/train_gdino.py --eval IDEA-Research/grounding-dino-tiny   # chỉ chấm dev (mốc zero-shot)
"""
import argparse, json, os, re, time

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

HERE = os.path.dirname(os.path.abspath(__file__))


def caption(cmd):
    """Câu lệnh -> một nhãn duy nhất cho GDINO: '.' và '?' là dấu tách lớp (SPECIAL_TOKENS), nên đổi dấu bên trong thành ','."""
    return re.sub(r"[.?]", ",", cmd.lower().strip().rstrip(".?")) + "."


def to_target(bbox, w, h):
    """bbox COCO (x, y, w, h) pixel -> (cx, cy, w, h) chuẩn hoá [0, 1] như loss DETR cần."""
    x, y, bw, bh = bbox
    return [(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]


class Det(Dataset):
    def __init__(self, root, name, n=None):
        coco = json.load(open(os.path.join(root, f"{name}.json"), encoding="utf8"))
        box = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
        self.root, self.items = root, [(im, box[im["id"]]) for im in coco["images"]][:n]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im, bbox = self.items[i]
        return Image.open(os.path.join(self.root, im["file_name"])).convert("RGB"), caption(im["caption"]), bbox


# ponytail: bỏ loss_ce_enc (bản HF 5.20 cho ~5e4 trên mẫu đầu, át mọi loss khác); giữ box/giou của encoder.
# Hệ số theo GroundingDinoForObjectDetectionLoss; "_<i>" là loss phụ từng lớp decoder (auxiliary_loss).
WEIGHTS = {"loss_ce": 2.0, "loss_bbox": 5.0, "loss_giou": 2.0}


def total_loss(loss_dict):
    base = {k: re.sub(r"_(enc|\d+)$", "", k) for k in loss_dict}
    return sum(v * WEIGHTS[base[k]] for k, v in loss_dict.items() if k != "loss_ce_enc" and base[k] in WEIGHTS)


def collate(proc, batch):
    imgs, caps, boxes = zip(*batch)
    inp = proc(images=list(imgs), text=list(caps), return_tensors="pt", padding=True)
    inp["labels"] = [{"class_labels": torch.tensor([0]), "boxes": torch.tensor([to_target(b, *im.size)])} for im, b in zip(imgs, boxes)]
    inp["xyxy"] = torch.tensor([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes])
    inp["sizes"] = [im.size[::-1] for im in imgs]
    return inp


@torch.no_grad()
def evaluate(model, proc, loader, dev):
    model.eval()
    hit1 = hit5 = n = 0
    for inp in loader:
        gt, sizes = inp.pop("xyxy"), inp.pop("sizes")
        inp.pop("labels")
        inp = inp.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inp)
        out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
        res = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.0, text_threshold=0.0, target_sizes=sizes)
        for r, g in zip(res, gt):
            top = r["boxes"][r["scores"].argsort(descending=True)[:5]].cpu()
            iou = box_iou(top, g[None]).squeeze(1) if len(top) else torch.zeros(1)
            hit1 += bool(iou[0] >= 0.5)
            hit5 += bool((iou >= 0.5).any())
            n += 1
    model.train()
    return {"acc1": hit1 / n, "recall5": hit5 / n, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "det"))
    ap.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--out", default=os.path.join(HERE, "ckpt", "gdino_mix"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=2)  # bs 4 ở 800 px OOM trên 16 GB, bs 2 đỉnh ~9,7 GiB
    ap.add_argument("--accum", type=int, default=4, help="tích lũy gradient: batch hiệu dụng = bs * accum")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-backbone", type=float, default=2e-6)
    ap.add_argument("--n", type=int, help="chỉ lấy n ảnh mỗi tập, để chạy thử")
    ap.add_argument("--eval", metavar="CKPT", help="chỉ chấm dev với checkpoint này")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    proc = AutoProcessor.from_pretrained(a.eval or a.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(a.eval or a.model).to(dev)
    model.config.auxiliary_loss = True  # loss phụ ở mọi lớp decoder như bản gốc GDINO
    col = lambda b: collate(proc, b)  # noqa: E731
    dl_dev = DataLoader(Det(a.data, "dev", a.n), a.bs, num_workers=8, collate_fn=col)
    if a.eval:
        print(json.dumps(evaluate(model, proc, dl_dev, dev)))
        return
    dl = DataLoader(Det(a.data, "train", a.n), a.bs, shuffle=True, num_workers=8, collate_fn=col, drop_last=True)
    bb = [p for n_, p in model.named_parameters() if "backbone" in n_]
    rest = [p for n_, p in model.named_parameters() if "backbone" not in n_]
    opt = torch.optim.AdamW([{"params": rest, "lr": a.lr}, {"params": bb, "lr": a.lr_backbone}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.lr_backbone], total_steps=a.epochs * (len(dl) // a.accum), pct_start=0.05)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    log = open(a.out + ".log", "a", encoding="utf8")
    best, t0 = evaluate(model, proc, dl_dev, dev), time.time()
    print("epoch 0 (zero-shot)", best, file=log, flush=True)
    best = best["acc1"]
    model.train()
    for ep in range(1, a.epochs + 1):
        for step, inp in enumerate(dl):
            inp.pop("xyxy"), inp.pop("sizes")
            labels = [{k: v.to(dev) for k, v in t.items()} for t in inp.pop("labels")]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = total_loss(model(**inp.to(dev), labels=labels).loss_dict)
            (loss / a.accum).backward()
            if (step + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{len(dl)} loss {loss.item():.4f} {(time.time() - t0) / 3600:.2f} h "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", file=log, flush=True)
        m = evaluate(model, proc, dl_dev, dev)
        print(f"epoch {ep}", m, f"{(time.time() - t0) / 3600:.2f} GPU-h", file=log, flush=True)
        if m["acc1"] > best:
            best = m["acc1"]
            model.save_pretrained(a.out), proc.save_pretrained(a.out)
            print("  saved", a.out, file=log, flush=True)


if __name__ == "__main__":
    main()
