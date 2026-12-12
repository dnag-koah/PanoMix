"""Tải ảnh ngoài trời PanoWorld (wcccp/Pano_dataset) từng tar một, chỉ giữ panorama có ứng viên train, xoá tar sau khi trích.
Dừng khi đủ N panorama hoặc đã tải 15 GB. Dữ liệu tar là không tin cậy: chỉ đọc byte của tệp thường, tự ghi ra tên đã làm sạch.

    python mix/fetch_panoworld.py [N=10000] [GB=15]
"""
import os, shutil, sys, tarfile
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as cv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
GB = float(sys.argv[2]) if len(sys.argv) > 2 else 15
TMP = os.path.join(cv.DATA, "panoworld_img", "tmp")
os.makedirs(cv.PW_IMG, exist_ok=True)


def extract(tar_path, want):
    got = 0
    with tarfile.open(tar_path) as t:
        for m in t:
            n = m.name
            if not m.isfile() or n.startswith(("/", "\\\\")) or ".." in n.split("/") or os.path.basename(n) not in want:
                continue
            dst = os.path.join(cv.PW_IMG, os.path.basename(n))
            with t.extractfile(m) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
            try:
                Image.open(dst).verify()
                got += 1
            except Exception:
                os.remove(dst)
    return got


cand = cv.pw_candidates()
by_tar = {}
for c in cand:
    by_tar.setdefault(c["tar"], {})[c["name"]] = c
total = sum(os.path.exists(os.path.join(cv.PW_IMG, c["name"])) for c in cand)
dl = 0.0
for k in sorted(by_tar, key=lambda k: (k * 37) % 273):  # rải đều 273 tar (nhiều nguồn: 360x, outdoor, panoeu, panox)
    if total >= N or dl >= GB:
        break
    os.makedirs(TMP, exist_ok=True)
    p = hf_hub_download("wcccp/Pano_dataset", f"images/outdoor-{k:06d}.tar", repo_type="dataset", local_dir=TMP)
    dl += os.path.getsize(p) / 1e9
    want = {n for n in by_tar[k] if not os.path.exists(os.path.join(cv.PW_IMG, n))}
    total += extract(p, set(sorted(want)[: N - total])
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"tar {k}: tổng {total} ảnh, đã tải {dl:.2f} GB", flush=True)
print(f"XONG {total} ảnh, {dl:.2f} GB")
