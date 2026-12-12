import json
import parse as P


def test_parse_reads_cache_without_calling_api(tmp_path, monkeypatch):
    cache = tmp_path / "c.jsonl"
    out = {"target": "water bottle", "anchor": "table", "relation": "on", "ego": None, "want_all": False}
    cache.write_text(json.dumps({"cmd": "tìm chai nước trên bàn", "out": out}, ensure_ascii=False) + "\n", encoding="utf8")
    monkeypatch.setattr(P, "CACHE", str(cache))
    monkeypatch.setattr(P.anthropic, "Anthropic", lambda: (_ for _ in ()).throw(AssertionError("không được gọi API")))
    c = P.parse("tìm chai nước trên bàn")
    assert c.anchor == "table" and c.relation == "on" and not c.want_all
