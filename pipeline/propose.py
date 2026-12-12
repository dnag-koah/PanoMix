"""Ứng viên cho một cụm từ: detector trên mọi view, đổi sang BFOV, gộp box trùng giữa các view."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from panospace_baseline import box_to_bfov, candidates  # noqa: E402
from geo import dedupe  # noqa: E402


def propose(img, phrase, detect, k=10):
    raw = [(s, box_to_bfov(view, box)) for s, view, box in candidates(img, phrase, detect)]
    return [{"score": s, "bfov": b} for s, b in dedupe(raw, k)]
