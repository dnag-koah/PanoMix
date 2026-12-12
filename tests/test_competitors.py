"""Task 2B.6: adapter vào/ra cho đối thủ. Không tải model, không gọi API."""
import json
import os

import pytest
from conftest import ROOT

os.sys.path.insert(0, os.path.join(ROOT, "competitors"))
import common  # noqa: E402
import eagle360, hvs, panoseeker, panoworld, vlm_erp  # noqa: E402,E401

ROWS = {
    "one": dict(id="r1", image="data/x/a.jpg", scene="a", split="dev", command="Bathtub in front of the window",
                type="ALLO", expect="one", heading=0.0, targets=[[-86.4375, -46.3125, 71.25, 30.375]]),
    "all": dict(id="r2", image="data/x/b.jpg", scene="b", split="dev", command="find all the persons",
                type="MULTI", expect="all", heading=0.0, targets=[[10, 0, 20, 20], [-170.0, 5.5, 20, 20]]),
    "ask": dict(id="r3", image="data/x/c.jpg", scene="c", split="dev", command="find the window",
                type="MULTI", expect="ask", heading=0.0, targets=[[10, 0, 20, 20], [50, 0, 20, 20]]),
    "none": dict(id="r4", image="data/x/d.jpg", scene="d", split="dev", command="find the tv",
                 type="NONE", expect="none", heading=0.0, targets=[]),
}
MODS = [eagle360, hvs, panoseeker, panoworld]


def test_parse_answer():
    p = common.parse_answer
    assert p("NONE") == {"status": "none", "targets": []}
    assert p("ASK")["status"] == "ask"
    r = p("(200, 10)")
    assert r["status"] == "one" and r["targets"][0]["bfov"] == [-160, 10, 0, 0]
    r = p("ALL: (10, 0); (50, 0)")
    assert r["status"] == "all" and [t["bfov"] for t in r["targets"]] == [[10, 0, 0, 0], [50, 0, 0, 0]]
    r = p("[12, 1, 4, 4]")
    assert r["status"] == "one" and r["targets"][0]["bfov"] == [12, 1, 4, 4]
    assert p("tôi không chắc") == {"status": "invalid", "targets": []}
    assert p("[yaw=-84.2, pitch=-1.0, x_fov=27.6, y_fov=26.0]")["targets"][0]["bfov"] == [-84.2, -1.0, 27.6, 26.0]
    assert p("<think>x</think><answer>(30.5, -4)</answer>")["targets"][0]["bfov"] == [30.5, -4, 0, 0]
    for bad in (None, 5, "", "ALL:", "(1,)", "\x00"):
        assert p(bad)["status"] == "invalid"


def test_parse_think_and_native():
    p = common.parse_answer
    # think không được rò vào đáp án (công bằng giữa các đối thủ)
    assert p("<think>azimuth 30, elevation 5 (10, 20)</think><answer>NONE</answer>")["status"] == "none"
    assert p("<think>azimuth 30, elevation 5</think><answer>NONE</answer>") == {"status": "none", "targets": []}
    assert p("<think>maybe (10, 20)</think>") == {"status": "invalid", "targets": []}
    # khuôn Azimuth/Elevation gốc của EAGLE-360: chỉ là phương án cuối
    r = p("<answer>The object is located at:\n- Azimuth: 30°\n- Elevation: 5°</answer>")
    assert r["status"] == "one" and r["targets"][0]["bfov"] == [30, 5, 0, 0]
    assert p("Azimuth: 30, Elevation: 5")["targets"][0]["bfov"] == [30, 5, 0, 0]
    assert p("Azimuth: 200, Elevation: 5")["targets"][0]["bfov"][0] == -160
    assert p("<answer>(10, 20) azimuth: 30 elevation: 5</answer>")["targets"][0]["bfov"] == [10, 20, 0, 0]
    assert p("<answer>ASK azimuth: 30 elevation: 5</answer>")["status"] == "ask"
    assert p("Azimuth: 30")["status"] == "invalid"


@pytest.mark.parametrize("kind", list(ROWS))
def test_answer_roundtrip(kind):
    row = ROWS[kind]
    txt = common.answer_text(row)
    res = common.parse_answer(txt)
    assert res["status"] == row["expect"]
    if kind == "one":
        assert txt == "(-86.4, -46.3)"
        assert res["targets"][0]["bfov"][:2] == [-86.4, -46.3]
    if kind == "all":
        assert txt == "ALL: (10.0, 0.0); (-170.0, 5.5)"
        assert len(res["targets"]) == 2
    if kind in ("ask", "none"):
        assert txt == kind.upper()


@pytest.mark.parametrize("mod", MODS + [vlm_erp], ids=lambda m: m.__name__)
def test_prompt_lists_four_forms(mod):
    blob = json.dumps(mod.to_input(ROWS["one"]), ensure_ascii=False)
    for form in ("(yaw, pitch)", "ALL:", "ASK", "NONE"):
        assert form in blob


@pytest.mark.parametrize("mod", MODS, ids=lambda m: m.__name__)
@pytest.mark.parametrize("kind", list(ROWS))
def test_competitor_io(mod, kind):
    row = ROWS[kind]
    inp, sft = mod.to_input(row), mod.make_sft(row)
    assert isinstance(inp, dict) and isinstance(sft, dict)
    assert common.answer_text(row) in json.dumps(sft, ensure_ascii=False)
    cmd = mod.run_cmd("dev", "/ckpt/m")
    assert isinstance(cmd, str) and "/ckpt/m" in cmd


def test_formats():
    row = ROWS["one"]
    e = eagle360.to_input(row)  # test.json của EAGLE-360
    assert {"id", "panoramic_image", "question", "metadata"} <= set(e)
    assert {"azimuth_degrees", "elevation_degrees"} <= set(e["metadata"])
    assert e["metadata"]["azimuth_degrees"] == pytest.approx(-86.4375)
    assert "<panoramic_image>" in json.dumps(eagle360.make_sft(row))

    p = panoworld.to_input(row)  # jsonl kiểu PanoSpace-Bench
    assert p["task_id"] == "referring_grounding_bfov" and p["image_path"] == row["image"]
    assert {"item_id", "question", "answer", "answer_text", "options"} <= set(p)
    s = panoworld.make_sft(row)
    assert s["answer_text"] == "(-86.4, -46.3)" and s["image_path"] == row["image"]

    h = hvs.to_input(row)  # task dict của H*Bench: yaw trong [0, 360)
    assert {"task", "yaw", "pitch", "image"} <= set(h)
    assert 0 <= h["yaw"][0] < 360 and 0 <= h["yaw"][1] < 360 and h["yaw"][0] == pytest.approx((-86.4375 - 35.625) % 360)
    sh = hvs.make_sft(row)  # ShareGPT của LLaMA-Factory
    assert sh["conversations"][0]["from"] == "human" and sh["conversations"][-1]["from"] == "gpt"
    assert sh["images"] == [row["image"]] and "system" in sh

    a = panoseeker.to_input(row)  # dòng jsonl của APRSDataset._iter_jsonl
    assert {"id", "image", "instruction", "category", "width", "height", "init_theta", "init_phi",
            "target_theta", "target_phi", "box_x", "box_y", "box_w", "box_h"} <= set(a)
    assert a["target_theta"] == pytest.approx(-86.4375) and 0 <= a["box_x"] <= 1
    assert panoseeker.make_sft(row)["images"] == [row["image"]]


def test_hvs_wrap_yaw():
    t = hvs.to_input(dict(ROWS["one"], targets=[[5, 0, 20, 20]]))
    assert t["yaw"] == [355.0, 15.0]  # lo > hi: vắt qua 0°, như annotation.json / env.py của H*


def test_vlm_erp(tmp_path):
    from PIL import Image
    Image.new("RGB", (4000, 2000)).save(tmp_path / "e.jpg")
    row = dict(ROWS["one"], image=str(tmp_path / "e.jpg"))
    inp = vlm_erp.to_input(row)
    assert inp["image"] == row["image"] and "Bathtub" in inp["prompt"] and inp["size"] == [2048, 1024]
    assert vlm_erp.load_image(row).size == (2048, 1024)
    assert "Qwen/Qwen3-VL-8B-Instruct" in vlm_erp.run_cmd("dev", "Qwen/Qwen3-VL-8B-Instruct")


def test_hvs_pitch_clamped():
    t = hvs.to_input(dict(ROWS["one"], targets=[[0, 85, 20, 30]]))
    assert t["pitch"] == [70.0, 90.0]


def test_from_eval_json(tmp_path):
    f = tmp_path / "eval.json"
    f.write_text(json.dumps({"detailed_results": [
        {"id": "a", "responses": ["<think>azimuth 1, elevation 2</think><answer>NONE</answer>"]},
        {"id": "b", "responses": ["<tool_call>x</tool_call>", "<think>t</think><answer>ALL: (10, 0); (50, 0)</answer>", "tail"]},
        {"id": "c", "responses": ["<think>t</think><answer>- Azimuth: 12\n- Elevation: -3</answer>"]},
        {"id": "d", "responses": []}]}), encoding="utf8")
    raw = eagle360.from_eval_json(str(f))
    rows = [dict(ROWS["none"], id=i) for i in "abcde"]  # "e": eval.py bỏ qua mẫu -> invalid, không mất dòng
    got = [json.loads(l) for l in open(common.write_pred(rows, raw, str(tmp_path / "p.jsonl")), encoding="utf8")]
    assert [(g["id"], g["status"]) for g in got] == [("a", "none"), ("b", "all"), ("c", "one"), ("d", "invalid"), ("e", "invalid")]
    assert len(got[1]["targets"]) == 2 and "sec" not in got[0]


def test_eagle_patch_and_cmd():
    cmd = eagle360.run_cmd("dev", "/ckpt/m")
    assert "patch -p1 -R -f -s --dry-run" in cmd and "eagle360_eval.patch" in cmd and "eval.py --model /ckpt/m" in cmd
    patch = os.path.join(ROOT, "competitors", "eagle360_eval.patch")
    txt = open(patch, encoding="utf8", newline="").read()
    assert "'responses': all_responses" in txt and "ASK" in txt
    src = os.path.join(ROOT, "repos", "EAGLE-360", "eval.py")
    if not os.path.exists(src):
        pytest.skip("repos/EAGLE-360 không có trên máy này")
    import subprocess
    r = subprocess.run(["git", "apply", "--check", patch], cwd=os.path.dirname(src), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("mod", [hvs, panoseeker], ids=lambda m: m.__name__)
def test_llamafactory_cmd(mod):
    cmd = mod.run_cmd("dev", "/ckpt/m")
    # YAML trước, key=value sau; tập dữ liệu qua eval_dataset
    assert cmd.index("lf_predict.yaml") < cmd.index("model_name_or_path=/ckpt/m")
    assert "eval_dataset=" in cmd and " dataset=" not in cmd and "adapter_name_or_path" not in cmd
    assert "adapter_name_or_path=/lora/x finetuning_type=lora" in mod.run_cmd("dev", "/ckpt/m", "/lora/x")
    assert os.path.exists(os.path.join(ROOT, "competitors", "lf_predict.yaml"))


def _erp(path, w=256, h=128):
    import numpy as np
    from PIL import Image
    a = np.zeros((h, w, 3), np.uint8)
    a[:, :, 0] = np.arange(w)[None, :]  # cột x có màu đỏ = x: dò được cột sau khi cuộn
    Image.fromarray(a).save(path)
    return a


def test_heading_roll_roundtrip(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    a = _erp(tmp_path / "e.png")
    monkeypatch.setattr(common, "ROLLED", str(tmp_path / "rolled"))
    h, t = 98.0, -86.4375
    row = dict(ROWS["one"], image=str(tmp_path / "e.png"), heading=h, targets=[[t, -46.3125, 71.25, 30.375]])
    r = common.rolled(row)
    assert r["heading"] == 0 and r["targets"][0][0] == pytest.approx(common.wrap180(t - h))
    b = np.asarray(Image.open(r["image"]))
    W = a.shape[1]
    col = round((h + 180) / 360 * W)  # cột của yaw = heading trên ảnh gốc
    assert abs(int(np.median(b[:, W // 2, 0])) - col) <= 2  # ảnh cuộn lưu JPEG: sai lệch màu nhỏ
    # mô hình trả đích trong khung đã cuộn -> write_pred cộng heading lại
    out = common.write_pred([row], {row["id"]: common.answer_text(r)}, str(tmp_path / "p.jsonl"), {row["id"]: 1.5})
    p = json.loads(open(out, encoding="utf8").read())
    assert p["status"] == "one" and p["targets"][0]["bfov"][0] == pytest.approx(t, abs=0.06) and p["sec"] == 1.5
    for mod in MODS + [vlm_erp]:  # mọi đối thủ dùng ảnh đã cuộn, đáp án SFT trong khung đã cuộn
        inp = mod.to_input(row)
        assert r["image"] in (inp.get("image"), inp.get("panoramic_image"), inp.get("image_path"))
        if mod is not vlm_erp:
            assert common.answer_text(r) in json.dumps(mod.make_sft(row), ensure_ascii=False)
    assert common.rolled(dict(row, heading=0.0))["image"] == row["image"]  # heading 0: ảnh gốc
    assert common.rolled(dict(row, heading=-30.0))["image"] != r["image"]  # cùng id, heading khác: không dùng lại ảnh cuộn cũ


def test_write_pred_missing_is_invalid(tmp_path):
    rows = [dict(ROWS["none"], id="a"), dict(ROWS["none"], id="b", heading=-90.0)]
    out = common.write_pred(rows, {"b": "(100, 0)"}, str(tmp_path / "p.jsonl"))
    got = [json.loads(l) for l in open(out, encoding="utf8")]
    assert [g["status"] for g in got] == ["invalid", "one"] and got[1]["targets"][0]["bfov"][0] == pytest.approx(10.0)


def test_from_lf_predictions_join(tmp_path):
    rows = [ROWS["one"], ROWS["none"], ROWS["ask"]]
    f = tmp_path / "g.jsonl"
    put = lambda rr: f.write_text("".join(json.dumps({"prompt": "p", "predict": "NONE", "label": "<answer>" + common.answer_text(r) + "</answer>"}) + "\n"
                                          for r in rr), encoding="utf8")
    put(rows)
    assert common.from_lf_predictions(str(f), rows) == {"r1": "NONE", "r4": "NONE", "r3": "NONE"}
    put(rows[:2])  # LLaMA-Factory bỏ một mẫu
    with pytest.raises(AssertionError):
        common.from_lf_predictions(str(f), rows)
    put([rows[0], rows[2], rows[1]])  # xáo thứ tự
    with pytest.raises(AssertionError):
        common.from_lf_predictions(str(f), rows)


def test_panoworld_from_log(tmp_path):
    f = tmp_path / "train.log"
    f.write_text('noise\n[eval-sample] item_id=s5_te_1 task_id=referring_grounding_bfov type=choice pred_raw="ALL: (1, 2); (3, 4)" '
                 'pred_extracted=null gold_raw="NONE" gold_extracted=null correct=null note="gold key not parsable"\n'
                 '[eval-sample] item_id=x2 task_id=t type=bfov pred_raw="[yaw=1, pitch=2, x=3, y=4] \\"q\\"" pred_extracted=null\n'
                 '[eval-sample] rank=0 item_id=aprs_train_36 type=choice pred_raw="(-148.6, -15.6)" pred_extracted=null '
                 'gold_raw="(-153.5, -23.2)" gold_extracted=null correct=null\n',
                 encoding="utf8")
    got = panoworld.from_log(str(f))
    assert got == {"s5_te_1": "ALL: (1, 2); (3, 4)", "x2": '[yaw=1, pitch=2, x=3, y=4] "q"',
                   "aprs_train_36": "(-148.6, -15.6)"}


def test_parse_truncated_think_and_open_answer():
    p = common.parse_answer
    assert p("<think>the lamp is at (10, 20) and")["status"] == "invalid"  # think bị cắt
    assert p("<think>a</think><think>b (1, 2)")["status"] == "invalid"
    assert p("<answer>NONE") == {"status": "none", "targets": []}
    assert p("<think>x</think><answer>(30, -4)")["targets"][0]["bfov"] == [30, -4, 0, 0]


def test_image_max_pixels_everywhere():
    for y in ("lf_predict.yaml", "lf_sft.yaml"):
        assert "image_max_pixels: 2097152" in open(os.path.join(ROOT, "competitors", y), encoding="utf8").read()
    assert common.IMAGE_MAX_PIXELS == 2097152 == vlm_erp.SIZE[0] * vlm_erp.SIZE[1]


def test_vlm_erp_run(tmp_path, monkeypatch):
    _erp(tmp_path / "e.png")
    row = dict(ROWS["one"], image=str(tmp_path / "e.png"))
    monkeypatch.setattr(vlm_erp, "rows", lambda split: [row, dict(ROWS["none"], image=str(tmp_path / "e.png"))])
    seen = []

    def ask(prompt, im):
        seen.append(im.size)
        if len(seen) == 2:
            raise RuntimeError("timeout")
        return "<answer>(12.0, 3.0)</answer>"
    got = [json.loads(l) for l in open(vlm_erp.run("dev", ask, str(tmp_path / "p.jsonl")), encoding="utf8")]
    assert seen == [(2048, 1024)] * 2 and [g["status"] for g in got] == ["one", "invalid"] and "sec" in got[0]


def test_parse_answer_strips_option_number():
    # Qwen3-VL-4B gốc chép số thứ tự lựa chọn của FORMS (20/10: 239/2039 câu dev là "4. NONE")
    assert common.parse_answer("4. NONE")["status"] == "none"
    assert common.parse_answer("3. ASK")["status"] == "ask"
    assert common.parse_answer("1. (35.0, -5.0)")["targets"][0]["bfov"][:2] == [35.0, -5.0]
    assert common.parse_answer("2. ALL: (10, 0); (50, 0)")["status"] == "all"


def test_parse_answer_degree_sign():
    # EAGLE-360 zero-shot (21/10): "<answer>The chair opposite the bed is located at (170.0°, -28.0°).</answer>"
    got = common.parse_answer("<answer>The chair opposite the bed is located at (170.0°, -28.0°).</answer>")
    assert got["status"] == "one" and got["targets"][0]["bfov"][:2] == [170.0, -28.0]
    assert common.parse_answer("Azimuth: -12.5°\nElevation: 3°")["targets"][0]["bfov"][:2] == [-12.5, 3.0]
