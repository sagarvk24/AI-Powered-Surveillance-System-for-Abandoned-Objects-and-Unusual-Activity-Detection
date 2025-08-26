import math
from typing import List, Tuple


def parse_points(line: str) -> List[Tuple[float, float]]:
    if not line:
        return []
    pts = []
    for p in line.split(";"):
        x, y = p.strip().split(",")
        pts.append((float(x), float(y)))
    return pts


def point_in_poly(pt: Tuple[float, float], poly: List[Tuple[float, float]]) -> bool:
    if not poly or len(poly) < 3:
        return True
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1
        )
        if cond:
            inside = not inside
    return inside


def seg_side(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def dir_okay(a: Tuple[float, float], b: Tuple[float, float], allow: str) -> bool:
    dx, dy = b[0] - a[0], b[1] - a[1]
    if allow == "any":
        return True
    if allow == "L2R":
        return dx > 0
    if allow == "R2L":
        return dx < 0
    if allow == "T2B":
        return dy > 0
    if allow == "B2T":
        return dy < 0
    return True


def heading_variance(pos_hist: List[Tuple[float, Tuple[float, float]]], window_s: float) -> float:
    if len(pos_hist) < 3:
        return 0.0
    t_end = pos_hist[-1][0]
    pts = [p for p in pos_hist if p[0] >= t_end - window_s]
    if len(pts) < 3:
        return 0.0
    angs = []
    for (_, (x0, y0)), (_, (x1, y1)) in zip(pts[:-1], pts[1:]):
        angs.append(math.atan2(y1 - y0, x1 - x0))
    if len(angs) < 2:
        return 0.0
    for i in range(1, len(angs)):
        while angs[i] - angs[i - 1] > math.pi:
            angs[i] -= 2 * math.pi
        while angs[i] - angs[i - 1] < -math.pi:
            angs[i] += 2 * math.pi
    mu = sum(angs) / len(angs)
    var = sum((a - mu) ** 2 for a in angs) / max(1, len(angs) - 1) # type: ignore
    return var
