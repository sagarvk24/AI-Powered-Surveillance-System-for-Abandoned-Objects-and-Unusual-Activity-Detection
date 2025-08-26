import math
from typing import List
from datetime import timedelta


def sec_to_hhmmss(sec: float) -> str:
    if sec < 0:
        sec = 0
    td = timedelta(seconds=sec)
    base = str(td)
    if "." not in base:
        base += ".000000"
    hhmmss, micros = base.split(".")
    return f"{hhmmss}.{micros[:3]}"


def iou_xyxy(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    union = area_a + area_b - inter + 1e-6
    return inter / union


def center_xyxy(b: List[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = b
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def l2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def parse_class_list(s: str) -> List[int]:
    vals = []
    for part in s.split(","):
        part = part.strip()
        if part:
            vals.append(int(part))
    return sorted(set(vals))


def ema_bbox(prev: list[float] | None, cur: list[float], alpha: float) -> list[float]:
    if prev is None:
        return list(cur)
    return [
        alpha * prev[0] + (1 - alpha) * cur[0],
        alpha * prev[1] + (1 - alpha) * cur[1],
        alpha * prev[2] + (1 - alpha) * cur[2],
        alpha * prev[3] + (1 - alpha) * cur[3],
    ]
