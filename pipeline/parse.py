"""Tách lệnh tìm vật tiếng Việt thành cấu trúc, bằng Claude. Có cache: chạy lại không tốn tiền, kết quả lặp lại được."""
import json, os
from typing import Literal, Optional

import anthropic
from pydantic import BaseModel

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parse_cache.jsonl")
MODEL = "claude-opus-5-5"


class Command(BaseModel):
    target: str
    anchor: Optional[str] = None
    relation: Optional[Literal["on", "under", "near", "left_of", "right_of", "opposite"]] = None
    ego: Optional[Literal["front", "back", "left", "right"]] = None
    want_all: bool = False


PROMPT = """Bạn chuyển lệnh tìm vật tiếng Việt của robot thành cấu trúc.
- target: tên vật cần tìm, dịch sang tiếng Anh, giữ thuộc tính (màu, kích thước, chất liệu). Ví dụ "chai nước xanh" -> "blue water bottle".
- anchor + relation: chỉ khi lệnh nói vật nằm ở đâu so với vật khác. "trên bàn" -> anchor "table", relation "on"; "cạnh/gần/bên cạnh" -> "near"; "dưới" -> "under"; "bên trái của X" -> "left_of"; "bên phải của X" -> "right_of"; "đối diện X" -> "opposite".
- ego: chỉ khi lệnh nói theo hướng của robot: "bên trái em/quay trái" -> "left", "bên phải" -> "right", "phía sau/sau lưng" -> "back", "phía trước" -> "front".
- want_all: true nếu lệnh muốn mọi vật thỏa mãn ("tất cả", "những", "các ... đâu hết").
Lệnh: {cmd}"""


def _cache():
    if not os.path.exists(CACHE):
        return {}
    return {r["cmd"]: r["out"] for r in map(json.loads, open(CACHE, encoding="utf8"))}


def parse(cmd: str) -> Command:
    hit = _cache().get(cmd)
    if hit is not None:
        return Command(**hit)
    resp = anthropic.Anthropic().messages.parse(
        model=MODEL,
        max_tokens=4000,
        messages=[{"role": "user", "content": PROMPT.format(cmd=cmd)}],
        output_format=Command,
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"model từ chối lệnh: {cmd}")
    out = resp.parsed_output
    with open(CACHE, "a", encoding="utf8") as f:
        f.write(json.dumps({"cmd": cmd, "out": out.model_dump()}, ensure_ascii=False) + "\n")
    return out
