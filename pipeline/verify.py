"""Xác minh: mỗi ứng viên thành một ảnh nhìn thẳng vào nó, có đánh số; VLM chọn số khớp lệnh."""
import base64, io, os, re, sys
from typing import Optional

import anthropic
from PIL import ImageDraw
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from detector_baseline import project_panorama  # noqa: E402

MODEL = "claude-opus-5-5"


class Choice(BaseModel):
    choice: Optional[int] = None
    ambiguous: bool = False
    reason: str = ""
    picks: list[int] = []  # verifier v2: "ALL: 1,3" cho lệnh "tất cả"


def tiles(img_path, cands, size=384):
    out = []
    for i, c in enumerate(cands, 1):
        y, p, xf, yf = c["bfov"]
        im = project_panorama(img_path, y, p, min(max(xf, yf) * 2.5 + 20, 120), size)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 40, 28], fill="black")
        d.text((10, 6), str(i), fill="white")
        out.append(im)
    return out


def overview(img_path, cands, heading=0.0, size=(768, 384)):
    """Verifier v2 (25/10): ảnh ERP thu nhỏ, cuộn để hướng robot ở giữa, vẽ khung + số của từng ứng viên (cùng số với tile),
    để verifier thấy vị trí tương đối giữa các vật và phía nào của robot. Khung vắt qua mép trái/phải vẽ thành hai phần."""
    import numpy as np
    from PIL import Image
    from geo import wrap180
    W, H = size
    with Image.open(img_path) as im:
        im = im.convert("RGB").resize(size)
    shift = round(heading / 360.0 * W) % W
    if shift:
        im = Image.fromarray(np.roll(np.asarray(im), -shift, axis=1))
    from PIL import ImageFont
    d, font = ImageDraw.Draw(im), ImageFont.load_default(size=18)
    for i, c in enumerate(cands, 1):
        y, p, xf, yf = c["bfov"]
        cx, cy = (wrap180(y - heading) + 180) / 360 * W, (90 - p) / 180 * H
        hw, hh = max(xf / 360 * W, 6) / 2, max(yf / 180 * H, 6) / 2
        y0, y1 = min(max(cy - hh, 0), H - 1), max(min(cy + hh, H - 1), 0)  # vật sát cực trên/dưới vẫn có khung
        y0, y1 = min(y0, y1), max(y0, y1)
        for off in (-W, 0, W):  # phần vắt qua mép
            x0, x1 = max(cx - hw + off, 0), min(cx + hw + off, W - 1)
            if x1 > x0:
                d.rectangle([x0, y0, x1, y1], outline="yellow", width=3)
        tx, ty = min(max(cx - hw, 0), W - 30), max(y0 - 26, 0)
        d.rectangle([tx, ty, tx + 28, ty + 24], fill="black")
        d.text((tx + 8, ty + 2), str(i), fill="yellow", font=font)
    return im


def b64(im):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode()


def _claude(img_path, command_vi, cands):
    content = []
    for i, im in enumerate(tiles(img_path, cands), 1):
        content += [{"type": "text", "text": f"Ứng viên {i}:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64(im)}}]
    content.append({"type": "text", "text":
        f'Lệnh của người dùng: "{command_vi}". Mỗi ảnh nhìn thẳng vào một ứng viên, vật nằm ở giữa ảnh. '
        "Chọn số của ứng viên khớp lệnh vào choice. Nếu không ứng viên nào khớp, choice = null. "
        "Nếu từ hai ứng viên trở lên khớp như nhau và lệnh không phân biệt được, ambiguous = true."})
    resp = anthropic.Anthropic().messages.parse(model=MODEL, max_tokens=4000,
                                                messages=[{"role": "user", "content": content}], output_format=Choice)
    if resp.stop_reason == "refusal":
        raise RuntimeError("model từ chối")
    return resp.parsed_output


def qwen_prompt(command, k):
    """Prompt cho Qwen đã fine-tune; "<image>" đánh dấu chỗ từng tile (cũng là định dạng LLaMA-Factory)."""
    tiles_txt = "".join(f"Ứng viên {i}: <image>\n" for i in range(1, k + 1))
    return (tiles_txt + f'Lệnh của người dùng: "{command}". Mỗi ảnh nhìn thẳng vào một ứng viên, vật nằm ở giữa ảnh. '
            "Trả lời đúng một dòng: số ứng viên khớp lệnh (vd 3); "
            "ASK nếu từ hai ứng viên khớp như nhau mà lệnh không phân biệt được; NONE nếu không ứng viên nào khớp.")


def qwen_prompt_v2(command, k):
    """Verifier v2: ảnh toàn cảnh có khung đánh số + tile từng ứng viên; thêm đáp án ALL cho lệnh "tất cả"."""
    tiles_txt = "".join(f"Ứng viên {i}: <image>\n" for i in range(1, k + 1))
    return ("Toàn cảnh 360° (hướng robot ở giữa ảnh), khung vàng đánh số là các ứng viên: <image>\n" + tiles_txt +
            f'Lệnh của người dùng: "{command}". Mỗi ảnh ứng viên nhìn thẳng vào vật đó. '
            "Trả lời đúng một dòng: số ứng viên khớp lệnh (vd 3); ALL: các số khớp (vd ALL: 1,3) nếu lệnh muốn mọi vật như thế; "
            "ASK nếu từ hai ứng viên khớp như nhau mà lệnh không phân biệt được; NONE nếu không ứng viên nào khớp.")


def parse_choice(text, k, allow_all=False):
    t = text.strip().strip(".").upper()
    bad = Choice(reason="invalid")
    if t == "NONE":
        return Choice(reason="none")
    if t == "ASK":
        return Choice(ambiguous=True, reason="ask")
    if re.fullmatch(r"\d+", t):
        return Choice(choice=int(t)) if 1 <= int(t) <= k else bad
    m = re.fullmatch(r"ALL:\s*(\d+(?:\s*,\s*\d+)*)", t) if allow_all else None
    if m:  # verifier v2
        picks = sorted({int(x) for x in m.group(1).split(",")})
        return Choice(picks=picks, reason="all") if all(1 <= x <= k for x in picks) else bad
    return bad  # v1 không có ALL: lệnh "tất cả" do find xử lý bằng phân tích lệnh (ruling 24)


_QWEN = {}  # đường dẫn checkpoint -> (processor, model)


TILE_V2 = 320  # verifier v2: tile nhỏ hơn v1 (384) để thêm ảnh toàn cảnh 768×384 mà tổng token mỗi mẫu tăng ít (ngân sách GPU-giờ)


def v2_inputs(img_path, command, cands, heading=0.0):
    """(prompt, ảnh) của verifier v2, dùng chung cho dữ liệu train (train/verify_data.py --v2) và lúc chạy."""
    return qwen_prompt_v2(command, len(cands)), [overview(img_path, cands, heading)] + tiles(img_path, cands, TILE_V2)


def _qwen(path, img_path, command, cands, v2=False, heading=0.0):
    # ponytail: từng mẫu (không theo lô); đã kiểm 20/10 với train/ckpt/qwen_verify: dev 0,790 (train/verify_dev.py).
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if path not in _QWEN:
        _QWEN[path] = (AutoProcessor.from_pretrained(path),
                       AutoModelForImageTextToText.from_pretrained(path, torch_dtype="auto", device_map="auto").eval())
    proc, model = _QWEN[path]
    prompt, ims = v2_inputs(img_path, command, cands, heading) if v2 else (qwen_prompt(command, len(cands)), tiles(img_path, cands))
    parts = prompt.split("<image>")
    content = []
    for txt, im in zip(parts, ims):
        content += [{"type": "text", "text": txt}, {"type": "image", "image": im}]
    content.append({"type": "text", "text": parts[-1]})
    inp = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                   tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=24, do_sample=False)
    text = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return parse_choice(text, len(cands), allow_all=v2)


def verify(img_path, command, cands, backend="claude", heading=0.0):
    """backend "qwen:<ckpt>" verifier v1 (tile), "qwen2:<ckpt>" verifier v2 (toàn cảnh + tile, có ALL), còn lại Claude."""
    if backend.startswith("qwen2:"):
        return _qwen(backend[6:], img_path, command, cands, v2=True, heading=heading)
    if backend.startswith("qwen:"):
        return _qwen(backend[5:], img_path, command, cands)
    return _claude(img_path, command, cands)
