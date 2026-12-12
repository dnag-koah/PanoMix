"""Hình học trên mặt cầu cho BFOV [yaw, pitch, x_fov, y_fov] (độ).
Quy ước: yaw 0 = giữa ảnh ERP, dương sang phải; pitch dương hướng lên."""
import math


def wrap180(a):
    return (a + 180) % 360 - 180


def gc(y1, p1, y2, p2):
    y1, p1, y2, p2 = map(math.radians, (y1, p1, y2, p2))
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(y1 - y2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def point_in_bfov(yaw, pitch, b):
    return abs(wrap180(yaw - b[0])) <= b[2] / 2 and abs(pitch - b[1]) <= b[3] / 2


def h_overlap(t, a):
    return abs(wrap180(t[0] - a[0])) <= (t[2] + a[2]) / 2


# ponytail: luật hình học thô; các hằng số chỉnh trên tập dev (Task 3.6, bước 2). Dev < 80% với ALLO thì thêm depth.
# Task 2B.7 bước 5 (Ours-train trên mix/dev, pipeline/tune_dev.py): on_low 0,25 -> 0,5, opposite_min 135 -> 105, ego_half 60 -> 75
TOL = {"on_low": 0.5, "on_high": 0.5, "near_k": 1.5, "side_max": 90, "opposite_min": 105, "ego_half": 75}


def on(t, a):
    bottom, a_top = t[1] - t[3] / 2, a[1] + a[3] / 2
    return h_overlap(t, a) and a[1] - TOL["on_low"] * a[3] <= bottom <= a_top + TOL["on_high"] * t[3]


def under(t, a):
    return h_overlap(t, a) and t[1] + t[3] / 2 <= a[1]


def near(t, a):
    return gc(t[0], t[1], a[0], a[1]) <= TOL["near_k"] * max(t[2], t[3], a[2], a[3])


def left_of(t, a):
    return -TOL["side_max"] < wrap180(t[0] - a[0]) < 0


def right_of(t, a):
    return 0 < wrap180(t[0] - a[0]) < TOL["side_max"]


def opposite(t, a):
    return abs(wrap180(t[0] - a[0])) >= TOL["opposite_min"]


RELATIONS = {"on": on, "under": under, "near": near, "left_of": left_of, "right_of": right_of, "opposite": opposite}
EGO = {"front": 0, "right": 90, "back": 180, "left": -90}


def in_ego(t, heading, side):
    return abs(wrap180(t[0] - heading - EGO[side])) <= TOL["ego_half"]


def dedupe(cands, k=10):
    """Bỏ box trùng giữa các view chồng nhau: tâm gần hơn nửa kích thước của box nhỏ hơn."""
    out = []
    for s, b in cands:
        if all(gc(b[0], b[1], o[0], o[1]) > min(max(b[2], b[3]), max(o[2], o[3])) / 2 for _, o in out):
            out.append((s, b))
            if len(out) == k:
                break
    return out
