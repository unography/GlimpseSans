from __future__ import annotations

import math
import string
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from fontTools.colorLib.builder import ColorPaletteType, buildCOLR, buildCPAL
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables as ot

from glimpsesans import spec, tasks
from glimpsesans.spec import (
    ASCENT,
    BADGE_CAP_H,
    BADGE_LEFT_GAP,
    BADGE_PAD_X,
    BADGE_RADIUS,
    BADGE_RIGHT_GAP,
    BADGE_STROKE,
    BADGE_TRACKING,
    BADGE_Y0,
    BADGE_Y1,
    BASE_FONT_PATH,
    BODY_INK_DARK,
    BODY_INK_IDX,
    BODY_INK_LIGHT,
    CHARSET,
    DESCENT,
    FONT_VERSION,
    HORIZ_BLEED,
    REDACT_Y0,
    REDACT_Y1,
    UNDERLINE_Y0,
    UNDERLINE_Y1,
    FamilySpec,
    FontContext,
    PaletteQuad,
    PaletteRGBA,
)

Point = Tuple[float, float]
Contour = List[Point]
LayersMap = Dict[str, List[Tuple[str, int]]]

FG_COLOR_INDEX = 0xFFFF
_BADGE_CENTER_Y = BADGE_Y0 + ((BADGE_Y1 - BADGE_Y0) - BADGE_CAP_H) / 2.0


def _signed_area(pts: Sequence[Point]) -> float:
    return sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(pts, list(pts[1:]) + [pts[0]])
    )


def _orient(pts: Sequence[Point], clockwise: bool = True) -> Contour:
    area = _signed_area(pts)
    if clockwise:
        return list(pts) if area < 0 else list(reversed(pts))
    return list(pts) if area > 0 else list(reversed(pts))


def _rect(x0: float, y0: float, x1: float, y1: float, clockwise: bool = True) -> Contour:
    return _orient([(x0, y0), (x0, y1), (x1, y1), (x1, y0)], clockwise=clockwise)


def _arc_points(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    deg_start: float,
    deg_end: float,
    steps: int,
) -> List[Point]:
    pts: List[Point] = []
    for i in range(steps + 1):
        a = math.radians(deg_start + (deg_end - deg_start) * (i / steps))
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    return pts


def _rrect(
    x: float,
    y: float,
    w: float,
    h: float,
    r: float,
    n: int = 8,
    clockwise: bool = True,
) -> Contour:
    r = max(0.0, min(r, w / 2.0, h / 2.0))
    if r == 0.0:
        return _rect(x, y, x + w, y + h, clockwise=clockwise)
    pts: List[Point] = []
    for cx, cy, a0 in (
        (x + w - r, y + h - r, 0.0),
        (x + r, y + h - r, 90.0),
        (x + r, y + r, 180.0),
        (x + w - r, y + r, 270.0),
    ):
        pts.extend(_arc_points(cx, cy, r, r, a0, a0 + 90.0, n))
    return _orient(pts, clockwise=clockwise)


def _d_shape(x0: float, y0: float, x1: float, y1: float, r: float, n: int = 10) -> Contour:
    r = min(r, (y1 - y0) / 2.0, x1 - x0)
    pts: List[Point] = [(x0, y0), (x0, y1)]
    pts.extend(_arc_points(x1 - r, y1 - r, r, r, 90.0, 0.0, n))
    pts.extend(_arc_points(x1 - r, y0 + r, r, r, 0.0, -90.0, n))
    return pts


def _stroke_spine(spine: Sequence[Point], half_w: float) -> Contour:
    left: List[Point] = []
    right: List[Point] = []
    n_sp = len(spine)
    for i in range(n_sp):
        if i == 0:
            dx, dy = spine[1][0] - spine[0][0], spine[1][1] - spine[0][1]
        elif i == n_sp - 1:
            dx, dy = spine[-1][0] - spine[-2][0], spine[-1][1] - spine[-2][1]
        else:
            dx1, dy1 = spine[i][0] - spine[i - 1][0], spine[i][1] - spine[i - 1][1]
            dx2, dy2 = spine[i + 1][0] - spine[i][0], spine[i + 1][1] - spine[i][1]
            l1 = math.hypot(dx1, dy1) or 1.0
            l2 = math.hypot(dx2, dy2) or 1.0
            dx, dy = dx1 / l1 + dx2 / l2, dy1 / l1 + dy2 / l2
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        left.append((spine[i][0] + nx * half_w, spine[i][1] + ny * half_w))
        right.append((spine[i][0] - nx * half_w, spine[i][1] - ny * half_w))
    return _orient(left + list(reversed(right)), clockwise=True)


def _rotate_180(contours: Sequence[Contour], w: float, h: float) -> List[Contour]:
    return [_orient([(w - x, h - y) for x, y in c], clockwise=(_signed_area(c) < 0)) for c in contours]


def _round_pts(pts: Sequence[Point]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for x, y in pts:
        rp = (round(x), round(y))
        if not out or rp != out[-1]:
            out.append(rp)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _draw_contours(contours: Sequence[Contour]) -> object:
    pen = TTGlyphPen(None)
    for contour in contours:
        pts = _round_pts(contour)
        if len(pts) < 3:
            continue
        pen.moveTo(pts[0])
        for p in pts[1:]:
            pen.lineTo(p)
        pen.closePath()
    return pen.glyph()


def _translate_contours(contours: Sequence[Contour], dx: float, dy: float) -> List[Contour]:
    return [[(x + dx, y + dy) for x, y in c] for c in contours]


def _letter_contours(ch: str, cap_h: float, sw: float) -> Tuple[float, List[Contour]]:
    h = float(cap_h)
    s = float(sw)
    sb = s * 0.9032258
    sx = h / 330.0
    if ch == "A":
        w = 248.0 * sx
        cx = w / 2.0
        apex_hw = s * 0.54
        leg_w = s * 1.04
        bar_y0 = h * 0.255
        bar_y1 = bar_y0 + sb
        outer = _orient([
            (0.0, 0.0),
            (cx - apex_hw, h),
            (cx + apex_hw, h),
            (w, 0.0),
            (w - leg_w, 0.0),
            (w - leg_w - (cx - apex_hw) * (bar_y0 / h), bar_y0),
            (leg_w + (cx - apex_hw) * (bar_y0 / h), bar_y0),
            (leg_w, 0.0),
        ], clockwise=True)
        inner_y_top = h - s * 1.12
        inner_lx = leg_w + (cx - apex_hw) * (bar_y1 / h)
        inner_rx = w - inner_lx
        inner = _orient([
            (inner_lx, bar_y1),
            (cx, inner_y_top),
            (inner_rx, bar_y1),
        ], clockwise=False)
        return w, [outer, inner]

    if ch == "B":
        w = 232.0 * sx
        wt = 216.0 * sx
        sp = s * 0.88
        mid_y = h * 0.525
        y_split0 = mid_y - sp * 0.5
        y_split1 = mid_y + sp * 0.5
        rt_out = (h - y_split0) / 2.0
        rb_out = y_split1 / 2.0
        rt_in = max(6.0 * sx, rt_out - sp)
        rb_in = max(6.0 * sx, rb_out - sp)
        outer = _orient(
            [(0.0, 0.0), (0.0, h)]
            + _arc_points(wt - rt_out, h - rt_out, rt_out, rt_out, 90.0, 0.0, 8)
            + _arc_points(wt - rt_out, y_split0 + rt_out, rt_out, rt_out, 0.0, -72.0, 6)
            + _arc_points(w - rb_out, y_split1 - rb_out, rb_out, rb_out, 72.0, 0.0, 6)
            + _arc_points(w - rb_out, rb_out, rb_out, rb_out, 0.0, -90.0, 8),
            clockwise=True,
        )
        top_hole = _orient(_d_shape(s, y_split1, wt - sp, h - sp, rt_in, 8), clockwise=False)
        bot_hole = _orient(_d_shape(s, sp, w - sp, y_split0, rb_in, 8), clockwise=False)
        return w, [outer, top_hole, bot_hole]

    if ch == "C":
        w = 228.0 * sx
        sc = s - 2.0 * sx
        ro = 110.0 * sx
        ri = ro - sc
        gap_y0, gap_y1 = 104.0 * sx, h - 104.0 * sx
        c_pts: List[Point] = [(w, gap_y1)]
        c_pts.extend(_arc_points(w - ro, h - ro, ro, ro, 0.0, 90.0, 8))
        c_pts.extend(_arc_points(ro, h - ro, ro, ro, 90.0, 180.0, 8))
        c_pts.extend(_arc_points(ro, ro, ro, ro, 180.0, 270.0, 8))
        c_pts.extend(_arc_points(w - ro, ro, ro, ro, 270.0, 360.0, 8))
        c_pts.extend([(w, gap_y0), (w - sc, gap_y0)])
        c_pts.extend(_arc_points(w - sc - ri, sc + ri, ri, ri, 0.0, -90.0, 8))
        c_pts.extend(_arc_points(sc + ri, sc + ri, ri, ri, -90.0, -180.0, 8))
        c_pts.extend(_arc_points(sc + ri, h - sc - ri, ri, ri, 180.0, 90.0, 8))
        c_pts.extend(_arc_points(w - sc - ri, h - sc - ri, ri, ri, 90.0, 0.0, 8))
        c_pts.append((w - sc, gap_y1))
        return w, [_orient(c_pts, clockwise=True)]

    if ch == "D":
        w = 238.0 * sx
        sd = s - 2.0 * sx
        r_d = 130.0 * sx
        return w, [
            _orient(_d_shape(0.0, 0.0, w, h, r_d, 10), clockwise=True),
            _orient(_d_shape(sd, sd, w - sd, h - sd, r_d - sd, 10), clockwise=False),
        ]

    if ch == "E":
        w = 212.0 * sx
        mid0, mid1 = (h - sb) / 2.0, (h + sb) / 2.0
        return w, [_orient([
            (0.0, 0.0), (0.0, h), (w, h), (w, h - sb), (s, h - sb), (s, mid1),
            (w - 22.0 * sx, mid1), (w - 22.0 * sx, mid0), (s, mid0), (s, sb), (w, sb), (w, 0.0),
        ], clockwise=True)]

    if ch == "F":
        w = 200.0 * sx
        mid0, mid1 = (h - sb) / 2.0 - 12.0 * sx, (h + sb) / 2.0 - 12.0 * sx
        return w, [_orient([
            (0.0, 0.0), (0.0, h), (w, h), (w, h - sb), (s, h - sb), (s, mid1),
            (w - 24.0 * sx, mid1), (w - 24.0 * sx, mid0), (s, mid0), (s, 0.0),
        ], clockwise=True)]

    if ch == "G":
        w = 244.0 * sx
        sg = s - 2.0 * sx
        ro_g = 112.0 * sx
        ri_g = ro_g - sg
        g_pts: List[Point] = [(w, h - 108.0 * sx)]
        g_pts.extend(_arc_points(w - ro_g, h - ro_g, ro_g, ro_g, 0.0, 90.0, 8))
        g_pts.extend(_arc_points(ro_g, h - ro_g, ro_g, ro_g, 90.0, 180.0, 8))
        g_pts.extend(_arc_points(ro_g, ro_g, ro_g, ro_g, 180.0, 270.0, 8))
        g_pts.extend(_arc_points(w - ro_g, ro_g, ro_g, ro_g, 270.0, 360.0, 8))
        g_pts.extend([(w, 188.0 * sx), (122.0 * sx, 188.0 * sx), (122.0 * sx, 132.0 * sx), (w - sg, 132.0 * sx)])
        g_pts.extend(_arc_points(w - sg - ri_g, sg + ri_g, ri_g, ri_g, 0.0, -90.0, 8))
        g_pts.extend(_arc_points(sg + ri_g, sg + ri_g, ri_g, ri_g, -90.0, -180.0, 8))
        g_pts.extend(_arc_points(sg + ri_g, h - sg - ri_g, ri_g, ri_g, 180.0, 90.0, 8))
        g_pts.extend(_arc_points(w - sg - ri_g, h - sg - ri_g, ri_g, ri_g, 90.0, 0.0, 8))
        g_pts.append((w - sg, h - 108.0 * sx))
        return w, [_orient(g_pts, clockwise=True)]

    if ch == "H":
        w = 238.0 * sx
        mid0, mid1 = (h - sb) / 2.0, (h + sb) / 2.0
        return w, [_orient([
            (0.0, 0.0), (0.0, h), (s, h), (s, mid1), (w - s, mid1), (w - s, h),
            (w, h), (w, 0.0), (w - s, 0.0), (w - s, mid0), (s, mid0), (s, 0.0),
        ], clockwise=True)]

    if ch == "I":
        w = 66.0 * sx
        return w, [_rect(0.0, 0.0, w, h, clockwise=True)]

    if ch == "J":
        w = 192.0 * sx
        sj = s - 2.0 * sx
        r_out = 96.0 * sx
        r_in = max(8.0 * sx, r_out - sj)
        pts: List[Point] = [(w - sj, h), (w, h)]
        pts.extend(_arc_points(w - r_out, r_out, r_out, r_out, 0.0, -90.0, 8))
        pts.extend(_arc_points(r_out, r_out, r_out, r_out, -90.0, -180.0, 8))
        pts.extend([(0.0, 114.0 * sx), (sj, 114.0 * sx)])
        pts.extend(_arc_points(sj + r_in, sj + r_in, r_in, r_in, 180.0, 270.0, 8))
        pts.extend(_arc_points(w - sj - r_in, sj + r_in, r_in, r_in, 270.0, 360.0, 8))
        return w, [_orient(pts, clockwise=True)]

    if ch == "K":
        w = 238.0 * sx
        stem = _rect(0.0, 0.0, s, h, clockwise=True)
        upper = _orient([
            (s - 2.0 * sx, h * 0.36),
            (w - 72.0 * sx, h),
            (w - 6.0 * sx, h),
            (s - 2.0 * sx, h * 0.16),
        ], clockwise=True)
        lower = _orient([
            (84.0 * sx, h * 0.56),
            (142.0 * sx, h * 0.62),
            (w, 0.0),
            (w - 68.0 * sx, 0.0),
        ], clockwise=True)
        return w, [stem, upper, lower]

    if ch == "L":
        w = 198.0 * sx
        return w, [_orient([(0.0, 0.0), (0.0, h), (s, h), (s, s), (w, s), (w, 0.0)], clockwise=True)]

    if ch == "M":
        w = 284.0 * sx
        sm = s * 0.92
        cx = w / 2.0
        return w, [_orient([
            (0.0, 0.0), (0.0, h), (68.0 * sx, h),
            (cx, 128.0 * sx), (w - 68.0 * sx, h),
            (w, h), (w, 0.0), (w - sm, 0.0),
            (w - sm, h - 102.0 * sx), (cx + 22.0 * sx, 30.0 * sx),
            (cx - 22.0 * sx, 30.0 * sx), (sm, h - 102.0 * sx),
            (sm, 0.0),
        ], clockwise=True)]

    if ch == "N":
        w = 240.0 * sx
        sn = 56.0 * sx
        return w, [_orient([
            (0.0, 0.0), (0.0, h), (70.0 * sx, h), (w - sn, 104.0 * sx), (w - sn, h),
            (w, h), (w, 0.0), (w - 70.0 * sx, 0.0), (sn, h - 104.0 * sx), (sn, 0.0),
        ], clockwise=True)]

    if ch == "O":
        w = 244.0 * sx
        so = s - 2.0 * sx
        r_o = 114.0 * sx
        return w, [
            _rrect(0.0, 0.0, w, h, r_o, n=9, clockwise=True),
            _rrect(so, so, w - 2.0 * so, h - 2.0 * so, r_o - so, n=9, clockwise=False),
        ]

    if ch == "P":
        w = 228.0 * sx
        sp = 56.0 * sx
        bowl_y0 = 112.0 * sx
        r_out = (h - bowl_y0) / 2.0
        r_in = max(8.0 * sx, r_out - sp)
        p_outer = _orient(
            [(0.0, 0.0), (0.0, h)]
            + _arc_points(w - r_out, h - r_out, r_out, r_out, 90.0, 0.0, 9)
            + _arc_points(w - r_out, bowl_y0 + r_out, r_out, r_out, 0.0, -90.0, 9)
            + [(s, bowl_y0), (s, 0.0)],
            clockwise=True,
        )
        p_inner = _orient(_d_shape(s, bowl_y0 + sp, w - sp, h - sp, r_in, 9), clockwise=False)
        return w, [p_outer, p_inner]

    if ch == "Q":
        w = 244.0 * sx
        so = s - 2.0 * sx
        r_o = 114.0 * sx
        outer = _rrect(0.0, 0.0, w, h, r_o, n=9, clockwise=True)
        inner = _rrect(so, so, w - 2.0 * so, h - 2.0 * so, r_o - so, n=9, clockwise=False)
        tail = _orient([
            (128.0 * sx, 92.0 * sx),
            (182.0 * sx, 108.0 * sx),
            (w + 10.0 * sx, -6.0 * sx),
            (w - 46.0 * sx, -6.0 * sx),
        ], clockwise=True)
        return w + 10.0 * sx, [outer, inner, tail]

    if ch == "R":
        w = 238.0 * sx
        bw = 226.0 * sx
        sp = 56.0 * sx
        bowl_y0 = 112.0 * sx
        r_out = (h - bowl_y0) / 2.0
        r_in = max(8.0 * sx, r_out - sp)
        r_outer = _orient(
            [(0.0, 0.0), (0.0, h)]
            + _arc_points(bw - r_out, h - r_out, r_out, r_out, 90.0, 0.0, 9)
            + _arc_points(bw - r_out, bowl_y0 + r_out, r_out, r_out, 0.0, -90.0, 9)
            + [(s, bowl_y0), (s, 0.0)],
            clockwise=True,
        )
        r_inner = _orient(_d_shape(s, bowl_y0 + sp, bw - sp, h - sp, r_in, 9), clockwise=False)
        r_leg = _orient([(108.0 * sx, bowl_y0 + 18.0 * sx), (168.0 * sx, bowl_y0 + 18.0 * sx), (w, 0.0), (w - 66.0 * sx, 0.0)], clockwise=True)
        return w, [r_outer, r_inner, r_leg]

    if ch == "S":
        s_spine = (
            _arc_points(108.0 * sx, h - 87.0 * sx, 72.0 * sx, 58.0 * sx, 28.0, 225.0, 14)
            + _arc_points(108.0 * sx, 91.0 * sx, 76.0 * sx, 62.0 * sx, 45.0, -152.0, 14)
        )
        raw = _stroke_spine(s_spine, 28.5 * sx)
        s_min_x = min(pt[0] for pt in raw)
        s_max_x = max(pt[0] for pt in raw)
        return round(s_max_x - s_min_x, 1), [_orient([(pt[0] - s_min_x, pt[1]) for pt in raw], clockwise=True)]

    if ch == "T":
        w = 224.0 * sx
        cx = w / 2.0
        half_s = s / 2.0
        return w, [_orient([
            (0.0, h), (w, h), (w, h - sb), (cx + half_s, h - sb),
            (cx + half_s, 0.0), (cx - half_s, 0.0), (cx - half_s, h - sb), (0.0, h - sb),
        ], clockwise=True)]

    if ch == "U":
        w = 236.0 * sx
        su = s - 2.0 * sx
        r_out = w / 2.0
        r_in = max(8.0 * sx, r_out - su)
        pts = [(0.0, h), (su, h)]
        pts.extend(_arc_points(w / 2.0, r_out, r_in, r_in, 180.0, 360.0, 10))
        pts.extend([(w - su, h), (w, h)])
        pts.extend(_arc_points(w / 2.0, r_out, r_out, r_out, 0.0, -180.0, 10))
        return w, [_orient(pts, clockwise=True)]

    if ch == "V":
        w = 248.0 * sx
        cx = w / 2.0
        return w, [_orient([
            (0.0, h), (66.0 * sx, h), (cx, 84.0 * sx), (w - 66.0 * sx, h),
            (w, h), (cx + 33.0 * sx, 0.0), (cx - 33.0 * sx, 0.0),
        ], clockwise=True)]

    if ch == "W":
        w = 326.0 * sx
        cx = w / 2.0
        return w, [_orient([
            (0.0, h), (62.0 * sx, h), (94.0 * sx, 98.0 * sx),
            (cx - 26.0 * sx, h), (cx + 26.0 * sx, h),
            (w - 94.0 * sx, 98.0 * sx), (w - 62.0 * sx, h), (w, h),
            (w - 62.0 * sx, 0.0), (w - 118.0 * sx, 0.0), (cx, 206.0 * sx),
            (118.0 * sx, 0.0), (62.0 * sx, 0.0),
        ], clockwise=True)]

    if ch == "X":
        w = 236.0 * sx
        d1 = _orient([(0.0, h), (68.0 * sx, h), (w, 0.0), (w - 68.0 * sx, 0.0)], clockwise=True)
        d2 = _orient([(w - 68.0 * sx, h), (w, h), (68.0 * sx, 0.0), (0.0, 0.0)], clockwise=True)
        return w, [d1, d2]

    if ch == "Y":
        w = 236.0 * sx
        cx = w / 2.0
        hs = s / 2.0
        return w, [_orient([
            (0.0, h), (68.0 * sx, h), (cx, 178.0 * sx), (w - 68.0 * sx, h),
            (w, h), (cx + hs, 118.0 * sx), (cx + hs, 0.0),
            (cx - hs, 0.0), (cx - hs, 118.0 * sx),
        ], clockwise=True)]

    if ch == "Z":
        w = 216.0 * sx
        return w, [_orient([
            (0.0, h), (w, h), (w, h - sb), (82.0 * sx, sb),
            (w, sb), (w, 0.0), (0.0, 0.0), (0.0, sb),
            (w - 82.0 * sx, h - sb), (0.0, h - sb),
        ], clockwise=True)]

    if ch == "0":
        w = 220.0 * sx
        so = s - 4.0 * sx
        r_o = 104.0 * sx
        outer = _rrect(0.0, 0.0, w, h, r_o, n=9, clockwise=True)
        inner = _rrect(so, so, w - 2.0 * so, h - 2.0 * so, r_o - so, n=9, clockwise=False)
        slash = _orient([
            (w - 58.0 * sx, h - 42.0 * sx),
            (w - 30.0 * sx, h - 62.0 * sx),
            (58.0 * sx, 42.0 * sx),
            (30.0 * sx, 62.0 * sx),
        ], clockwise=True)
        return w, [outer, inner, slash]

    if ch == "1":
        w = 148.0 * sx
        return w, [_orient([
            (18.0 * sx, h - 54.0 * sx), (86.0 * sx, h), (w, h),
            (w, 0.0), (w - s, 0.0), (w - s, h - 76.0 * sx), (18.0 * sx, h - 114.0 * sx),
        ], clockwise=True)]

    if ch == "2":
        w = 216.0 * sx
        spine = (
            _arc_points(108.0 * sx, h - 92.0 * sx, 76.0 * sx, 62.0 * sx, 165.0, -24.0, 14)
            + [(44.0 * sx, 30.0 * sx)]
        )
        curve = _stroke_spine(spine, 28.5 * sx)
        base = _rect(0.0, 0.0, w, sb, clockwise=True)
        return w, [curve, base]

    if ch == "3":
        w = 214.0 * sx
        top_arc = _arc_points(102.0 * sx, h - 84.0 * sx, 74.0 * sx, 56.0 * sx, 162.0, -90.0, 14)
        bot_arc = _arc_points(106.0 * sx, 84.0 * sx, 78.0 * sx, 56.0 * sx, 90.0, -162.0, 14)
        top_r = _stroke_spine(top_arc, 27.5 * sx)
        bot_r = _stroke_spine(bot_arc, 27.5 * sx)
        mid_cap = _rect(84.0 * sx, h * 0.5 - sb * 0.45, 134.0 * sx, h * 0.5 + sb * 0.45, clockwise=True)
        min_x = min(min(pt[0] for pt in c) for c in (top_r, bot_r, mid_cap))
        max_x = max(max(pt[0] for pt in c) for c in (top_r, bot_r, mid_cap))
        shifted = _translate_contours([top_r, bot_r, mid_cap], -min_x, 0.0)
        return round(max_x - min_x, 1), shifted

    if ch == "4":
        w = 232.0 * sx
        bar_y0 = 86.0 * sx
        bar_y1 = bar_y0 + sb
        stem_x0 = w - 82.0 * sx
        stem_x1 = stem_x0 + s
        outer = _orient([
            (0.0, bar_y0), (0.0, bar_y1 + 2.0 * sx), (stem_x0 - 20.0 * sx, h),
            (stem_x1, h), (stem_x1, bar_y1), (w, bar_y1), (w, bar_y0),
            (stem_x1, bar_y0), (stem_x1, 0.0), (stem_x0, 0.0), (stem_x0, bar_y0),
        ], clockwise=True)
        hole = _orient([
            (58.0 * sx, bar_y1),
            (stem_x0, h - 76.0 * sx),
            (stem_x0, bar_y1),
        ], clockwise=False)
        return w, [outer, hole]

    if ch == "5":
        w = 216.0 * sx
        top_bar = _rect(14.0 * sx, h - sb, w - 6.0 * sx, h, clockwise=True)
        left_stem = _rect(14.0 * sx, 146.0 * sx, 14.0 * sx + sb, h, clockwise=True)
        bowl_spine = _arc_points(106.0 * sx, 102.0 * sx, 78.0 * sx, 74.0 * sx, 138.0, -155.0, 18)
        bowl = _stroke_spine(bowl_spine, 28.0 * sx)
        min_x = min(min(pt[0] for pt in c) for c in (top_bar, left_stem, bowl))
        max_x = max(max(pt[0] for pt in c) for c in (top_bar, left_stem, bowl))
        shifted = _translate_contours([top_bar, left_stem, bowl], -min_x, 0.0)
        return round(max_x - min_x, 1), shifted

    if ch == "6":
        w = 224.0 * sx
        s6 = s - 5.0 * sx
        bowl_h = 200.0 * sx
        r_b = 98.0 * sx
        bowl_o = _rrect(0.0, 0.0, w, bowl_h, r_b, n=9, clockwise=True)
        bowl_i = _rrect(s6, s6 * 0.9, w - 2.0 * s6, bowl_h - 1.8 * s6, max(8.0 * sx, r_b - s6), n=9, clockwise=False)
        stem_spine = _arc_points(116.0 * sx, 128.0 * sx, 86.0 * sx, 174.0 * sx, 184.0, 76.0, 18)
        stem = _stroke_spine(stem_spine, 28.0 * sx)
        min_x = min(min(pt[0] for pt in c) for c in (bowl_o, bowl_i, stem))
        max_x = max(max(pt[0] for pt in c) for c in (bowl_o, bowl_i, stem))
        shifted = _translate_contours([bowl_o, bowl_i, stem], -min_x, 0.0)
        return round(max_x - min_x, 1), shifted

    if ch == "7":
        w = 212.0 * sx
        return w, [_orient([
            (0.0, h), (w, h), (w, h - sb), (104.0 * sx, 0.0),
            (38.0 * sx, 0.0), (w - 72.0 * sx, h - sb), (0.0, h - sb),
        ], clockwise=True)]

    if ch == "8":
        w = 224.0 * sx
        s8 = s - 6.0 * sx
        yt_b = 148.0 * sx
        yb_t = 194.0 * sx
        wt = 204.0 * sx
        dx = (w - wt) / 2.0
        top_o = _rrect(dx, yt_b, wt, h - yt_b, 86.0 * sx, n=8, clockwise=True)
        top_i = _rrect(dx + s8, yt_b + s8 * 0.85, wt - 2.0 * s8, (h - yt_b) - s8 * 1.7, max(6.0 * sx, 86.0 * sx - s8), n=8, clockwise=False)
        bot_o = _rrect(0.0, 0.0, w, yb_t, 92.0 * sx, n=8, clockwise=True)
        bot_i = _rrect(s8, s8 * 0.85, w - 2.0 * s8, yb_t - s8 * 1.7, max(6.0 * sx, 92.0 * sx - s8), n=8, clockwise=False)
        return w, [top_o, top_i, bot_o, bot_i]

    if ch == "9":
        w, c6 = _letter_contours("6", cap_h, sw)
        return w, _rotate_180(c6, w, h)

    if ch == "-":
        w = 152.0 * sx
        mid0, mid1 = (h - sb) / 2.0, (h + sb) / 2.0
        return w, [_rect(0.0, mid0, w, mid1, clockwise=True)]

    if ch == "_":
        w = 184.0 * sx
        return w, [_rect(0.0, 0.0, w, sb, clockwise=True)]

    if ch == " ":
        return h * 0.45, []

    raise KeyError(f"Unsupported badge character: {ch!r}")


def _build_badge_alphabet() -> Dict[str, Tuple[float, List[Contour]]]:
    return {
        ch: _letter_contours(ch, float(BADGE_CAP_H), float(BADGE_STROKE))
        for ch in string.ascii_uppercase + string.digits + "-_ "
    }


def _layout_label_contours(
    label: str,
    alphabet: Dict[str, Tuple[float, List[Contour]]],
) -> Tuple[float, List[Contour]]:
    cursor_x = 0.0
    contours: List[Contour] = []
    for idx, ch in enumerate(label):
        if ch not in alphabet:
            raise KeyError(f"Badge alphabet missing char {ch!r} for label {label!r}")
        cw, ctrs = alphabet[ch]
        if ctrs:
            contours.extend(_translate_contours(ctrs, cursor_x, 0.0))
        cursor_x += cw
        if idx + 1 < len(label):
            cursor_x += BADGE_TRACKING
    return cursor_x, contours


def _is_pair_pos_lookup(lookup: ot.Lookup) -> Tuple[bool, List[ot.PairPos]]:
    if not lookup.SubTable:
        return False, []
    if lookup.LookupType == 2:
        return True, list(lookup.SubTable)
    if lookup.LookupType == 9 and lookup.SubTable[0].ExtensionLookupType == 2:
        return True, [st.ExtSubTable for st in lookup.SubTable]
    return False, []


def _merge_pairpos_subtables_to_format2(
    subs: Sequence[ot.PairPos],
    styled_variants: Dict[str, List[str]],
    glyph_order_map: Dict[str, int],
) -> ot.PairPos:
    vf1 = subs[0].ValueFormat1
    vf2 = subs[0].ValueFormat2
    for s in subs:
        if s.ValueFormat1 != vf1 or s.ValueFormat2 != vf2:
            raise ValueError("Mismatched ValueFormats inside PairPos lookup")

    def _xadv(vr) -> int:
        return (getattr(vr, "XAdvance", 0) or 0) if vr is not None else 0

    all_left: set[str] = set()
    all_right: set[str] = set()
    layers_data: List[Tuple[set[str], Dict[str, Dict[str, int]]]] = []
    for s in reversed(subs):
        cov = set(s.Coverage.glyphs)
        all_left |= cov
        row_map: Dict[str, Dict[str, int]] = {}
        if s.Format == 1:
            for g, ps in zip(s.Coverage.glyphs, s.PairSet):
                d: Dict[str, int] = {}
                for pvr in ps.PairValueRecord:
                    d[pvr.SecondGlyph] = _xadv(pvr.Value1)
                    all_right.add(pvr.SecondGlyph)
                row_map[g] = d
        elif s.Format == 2:
            c1 = s.ClassDef1.classDefs
            c2 = s.ClassDef2.classDefs
            all_right |= set(c2.keys())
            for g in cov:
                c2_recs = s.Class1Record[c1.get(g, 0)].Class2Record
                d = {}
                for r, cl2 in c2.items():
                    if cl2 < len(c2_recs):
                        v = _xadv(c2_recs[cl2].Value1)
                        if v:
                            d[r] = v
                row_map[g] = d
        else:
            raise ValueError(f"Unsupported PairPos format: {s.Format}")
        layers_data.append((cov, row_map))

    effective: Dict[str, Dict[str, int]] = {g: {} for g in all_left}
    for cov, row_map in layers_data:
        for g in cov:
            target = effective[g]
            for r, v in row_map.get(g, {}).items():
                if v:
                    target[r] = v
                else:
                    target.pop(r, None)

    row_sig_to_c1: Dict[Tuple[Tuple[str, int], ...], int] = {(): 0}
    c1_map: Dict[str, int] = {}
    c1_rows: List[Dict[str, int]] = [{}]
    for g in sorted(all_left, key=lambda x: glyph_order_map.get(x, 1_000_000)):
        row = effective[g]
        sig = tuple(sorted(row.items()))
        if sig not in row_sig_to_c1:
            row_sig_to_c1[sig] = len(c1_rows)
            c1_rows.append(row)
        cl = row_sig_to_c1[sig]
        if cl != 0:
            c1_map[g] = cl

    col_sig_to_c2: Dict[Tuple[Tuple[int, int], ...], int] = {(): 0}
    c2_map: Dict[str, int] = {}
    c2_cols: List[Dict[int, int]] = [{}]
    for r in sorted(all_right, key=lambda x: glyph_order_map.get(x, 1_000_000)):
        col_items = sorted((cl1, c1_rows[cl1][r]) for cl1 in range(1, len(c1_rows)) if r in c1_rows[cl1])
        sig = tuple(col_items)
        if sig not in col_sig_to_c2:
            col_sig_to_c2[sig] = len(c2_cols)
            c2_cols.append(dict(col_items))
        cl2 = col_sig_to_c2[sig]
        if cl2 != 0:
            c2_map[r] = cl2

    cov_glyphs = set(all_left)
    for base_g in list(all_left):
        for sg in styled_variants.get(base_g, ()):
            cov_glyphs.add(sg)
            if base_g in c1_map:
                c1_map[sg] = c1_map[base_g]
    for base_g in list(c2_map.keys()):
        cl2 = c2_map[base_g]
        for sg in styled_variants.get(base_g, ()):
            c2_map[sg] = cl2

    sub = ot.PairPos()
    sub.Format = 2
    sub.ValueFormat1 = vf1
    sub.ValueFormat2 = vf2
    sub.Coverage = ot.Coverage()
    sub.Coverage.glyphs = sorted(cov_glyphs, key=lambda x: glyph_order_map[x])
    sub.ClassDef1 = ot.ClassDef()
    sub.ClassDef1.classDefs = c1_map
    sub.ClassDef2 = ot.ClassDef()
    sub.ClassDef2.classDefs = c2_map
    sub.Class1Count = len(c1_rows)
    sub.Class2Count = len(c2_cols)
    sub.Class1Record = []
    for cl1 in range(sub.Class1Count):
        c1rec = ot.Class1Record()
        c2_records: List[ot.Class2Record] = []
        for cl2 in range(sub.Class2Count):
            c2rec = ot.Class2Record()
            val = c2_cols[cl2].get(cl1, 0)
            if vf1:
                vr1 = ot.ValueRecord()
                if val:
                    vr1.XAdvance = val
                elif vf1 == 4:
                    vr1.XAdvance = 0
                c2rec.Value1 = vr1
            else:
                c2rec.Value1 = None
            c2rec.Value2 = ot.ValueRecord() if vf2 else None
            c2_records.append(c2rec)
        c1rec.Class2Record = c2_records
        sub.Class1Record.append(c1rec)
    return sub


def preserve_kerning(font: TTFont, family_suffixes: Tuple[str, ...]) -> None:
    if "GPOS" not in font:
        return
    glyph_order_map = font.getReverseGlyphMap(rebuild=True)
    glyph_set = set(glyph_order_map.keys())
    styled_variants: Dict[str, List[str]] = defaultdict(list)
    for g in glyph_set:
        for sfx in family_suffixes:
            if g.endswith(sfx):
                base_g = g[: -len(sfx)]
                if base_g in glyph_set:
                    styled_variants[base_g].append(g)
                break
    for lookup in font["GPOS"].table.LookupList.Lookup:
        if not lookup.SubTable:
            continue
        effective_type = lookup.SubTable[0].ExtensionLookupType if lookup.LookupType == 9 else lookup.LookupType
        if effective_type < 4:
            lookup.LookupFlag |= 8
        is_pair, subs = _is_pair_pos_lookup(lookup)
        if is_pair and all(s.ValueFormat1 == 4 and s.ValueFormat2 == 0 for s in subs):
            lookup.LookupType = 2
            lookup.SubTable = [_merge_pairpos_subtables_to_format2(subs, styled_variants, glyph_order_map)]
            lookup.SubTableCount = 1


def _rgba_tuple(rgba: Sequence[int]) -> Tuple[float, float, float, float]:
    return (rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0, rgba[3] / 255.0)


def _build_palettes(
    families: Sequence[FamilySpec],
    total_entries: int,
    extra_palettes: Sequence[Tuple[str, PaletteRGBA, Tuple[PaletteQuad, ...]]] = (),
) -> Tuple[List[List[Tuple[float, float, float, float]]], List[ColorPaletteType]]:
    pad = (0.0, 0.0, 0.0, 0.0)
    light_pal: List[Tuple[float, float, float, float]] = [pad] * total_entries
    dark_pal: List[Tuple[float, float, float, float]] = [pad] * total_entries
    used: set[int] = set()

    def _assign(
        idx: int,
        light_rgba: Tuple[float, float, float, float],
        dark_rgba: Tuple[float, float, float, float],
    ) -> None:
        if idx in used:
            raise ValueError(f"CPAL index collision at {idx}")
        used.add(idx)
        light_pal[idx] = light_rgba
        dark_pal[idx] = dark_rgba

    _assign(BODY_INK_IDX, _rgba_tuple(BODY_INK_LIGHT), _rgba_tuple(BODY_INK_DARK))
    for fam in families:
        for slot_i, idx in enumerate((fam.ink_idx, fam.underline_idx, fam.pill_bg_idx, fam.pill_fg_idx)):
            _assign(idx, _rgba_tuple(fam.light[slot_i]), _rgba_tuple(fam.dark[slot_i]))

    if len(used) != total_entries:
        raise RuntimeError(f"Expected {total_entries} CPAL entries, assigned {len(used)}")

    palettes: List[List[Tuple[float, float, float, float]]] = [light_pal, dark_pal]
    palette_types: List[ColorPaletteType] = [
        ColorPaletteType.USABLE_WITH_LIGHT_BACKGROUND,
        ColorPaletteType.USABLE_WITH_DARK_BACKGROUND,
    ]
    both_bg = ColorPaletteType.USABLE_WITH_LIGHT_BACKGROUND | ColorPaletteType.USABLE_WITH_DARK_BACKGROUND
    for slug, body_ink, family_quads in extra_palettes:
        if len(family_quads) != len(families):
            raise ValueError(f"Palette {slug!r} has {len(family_quads)} family quads, expected {len(families)}")
        pal: List[Tuple[float, float, float, float]] = [pad] * total_entries
        pal[BODY_INK_IDX] = _rgba_tuple(body_ink)
        for fam, quad in zip(families, family_quads):
            for slot_i, idx in enumerate((fam.ink_idx, fam.underline_idx, fam.pill_bg_idx, fam.pill_fg_idx)):
                pal[idx] = _rgba_tuple(quad[slot_i])
        palettes.append(pal)
        palette_types.append(both_bg)
    return palettes, palette_types


def _init_gsub_table(font: TTFont) -> None:
    gsub_tbl = font["GSUB"] = newTable("GSUB")
    gsub = gsub_tbl.table = ot.GSUB()
    gsub.Version = 0x00010000

    lookup_list = ot.LookupList()
    lookup_list.Lookup = []
    lookup_list.LookupCount = 0
    gsub.LookupList = lookup_list

    calt_feat = ot.Feature()
    calt_feat.FeatureParams = None
    calt_feat.LookupListIndex = []
    calt_feat.LookupCount = 0
    calt_rec = ot.FeatureRecord()
    calt_rec.FeatureTag = "calt"
    calt_rec.Feature = calt_feat

    feat_list = ot.FeatureList()
    feat_list.FeatureRecord = [calt_rec]
    feat_list.FeatureCount = 1
    gsub.FeatureList = feat_list

    script_records: List[ot.ScriptRecord] = []
    for tag in ("DFLT", "latn"):
        lsys = ot.LangSys()
        lsys.LookupOrder = None
        lsys.ReqFeatureIndex = 0xFFFF
        lsys.FeatureIndex = [0]
        lsys.FeatureCount = 1
        script = ot.Script()
        script.DefaultLangSys = lsys
        script.LangSysRecord = []
        script.LangSysCount = 0
        srec = ot.ScriptRecord()
        srec.ScriptTag = tag
        srec.Script = script
        script_records.append(srec)

    script_list = ot.ScriptList()
    script_list.ScriptRecord = script_records
    script_list.ScriptCount = len(script_records)
    gsub.ScriptList = script_list


def _prune_gpos(font: TTFont, kept: set[str]) -> None:
    if "GPOS" not in font:
        return
    gpos = font["GPOS"].table
    if gpos.LookupList is None:
        return
    for lookup in gpos.LookupList.Lookup:
        new_subs = []
        for raw_st in lookup.SubTable:
            is_ext = lookup.LookupType == 9
            eff_type = raw_st.ExtensionLookupType if is_ext else lookup.LookupType
            st = raw_st.ExtSubTable if is_ext else raw_st
            keep_st = True
            if eff_type == 2:
                if st.Format == 1:
                    new_cov = []
                    new_ps = []
                    for g, ps in zip(st.Coverage.glyphs, st.PairSet):
                        if g not in kept:
                            continue
                        pvrs = [pvr for pvr in ps.PairValueRecord if pvr.SecondGlyph in kept]
                        if pvrs:
                            ps.PairValueRecord = pvrs
                            ps.PairValueCount = len(pvrs)
                            new_cov.append(g)
                            new_ps.append(ps)
                    st.Coverage.glyphs = new_cov
                    st.PairSet = new_ps
                    st.PairSetCount = len(new_ps)
                    keep_st = bool(new_cov)
                elif st.Format == 2:
                    st.Coverage.glyphs = [g for g in st.Coverage.glyphs if g in kept]
                    st.ClassDef1.classDefs = {g: c for g, c in st.ClassDef1.classDefs.items() if g in kept}
                    st.ClassDef2.classDefs = {g: c for g, c in st.ClassDef2.classDefs.items() if g in kept}
                    keep_st = bool(st.Coverage.glyphs)
            elif eff_type == 4:
                m_pairs = [(g, r) for g, r in zip(st.MarkCoverage.glyphs, st.MarkArray.MarkRecord) if g in kept]
                b_pairs = [(g, r) for g, r in zip(st.BaseCoverage.glyphs, st.BaseArray.BaseRecord) if g in kept]
                st.MarkCoverage.glyphs = [g for g, _ in m_pairs]
                st.MarkArray.MarkRecord = [r for _, r in m_pairs]
                st.MarkArray.MarkCount = len(m_pairs)
                st.BaseCoverage.glyphs = [g for g, _ in b_pairs]
                st.BaseArray.BaseRecord = [r for _, r in b_pairs]
                st.BaseArray.BaseCount = len(b_pairs)
                keep_st = bool(m_pairs and b_pairs)
            elif eff_type == 5:
                m_pairs = [(g, r) for g, r in zip(st.MarkCoverage.glyphs, st.MarkArray.MarkRecord) if g in kept]
                l_pairs = [(g, r) for g, r in zip(st.LigatureCoverage.glyphs, st.LigatureArray.LigatureAttach) if g in kept]
                st.MarkCoverage.glyphs = [g for g, _ in m_pairs]
                st.MarkArray.MarkRecord = [r for _, r in m_pairs]
                st.MarkArray.MarkCount = len(m_pairs)
                st.LigatureCoverage.glyphs = [g for g, _ in l_pairs]
                st.LigatureArray.LigatureAttach = [r for _, r in l_pairs]
                st.LigatureArray.LigatureCount = len(l_pairs)
                keep_st = bool(m_pairs and l_pairs)
            elif eff_type == 6:
                m1_pairs = [(g, r) for g, r in zip(st.Mark1Coverage.glyphs, st.Mark1Array.MarkRecord) if g in kept]
                m2_pairs = [(g, r) for g, r in zip(st.Mark2Coverage.glyphs, st.Mark2Array.Mark2Record) if g in kept]
                st.Mark1Coverage.glyphs = [g for g, _ in m1_pairs]
                st.Mark1Array.MarkRecord = [r for _, r in m1_pairs]
                st.Mark1Array.MarkCount = len(m1_pairs)
                st.Mark2Coverage.glyphs = [g for g, _ in m2_pairs]
                st.Mark2Array.Mark2Record = [r for _, r in m2_pairs]
                st.Mark2Array.Mark2Count = len(m2_pairs)
                keep_st = bool(m1_pairs and m2_pairs)
            if keep_st:
                new_subs.append(raw_st)
        lookup.SubTable = new_subs
        lookup.SubTableCount = len(new_subs)


def _prune_orphaned_glyphs(font: TTFont) -> List[str]:
    glyf = font["glyf"]
    hmtx = font["hmtx"]
    order = list(font.getGlyphOrder())
    order_set = set(order)
    cmap = font.getBestCmap() or {}
    kept: set[str] = {".notdef"} | (set(cmap.values()) & order_set)
    queue = list(kept)
    while queue:
        gname = queue.pop()
        if gname not in glyf.glyphs:
            continue
        glyph = glyf[gname]
        if glyph.isComposite():
            for comp in glyph.components:
                cname = comp.glyphName
                if cname not in kept and cname in glyf.glyphs:
                    kept.add(cname)
                    queue.append(cname)
    removed = order_set - kept
    if not removed:
        return order
    order = [g for g in order if g in kept]
    for gname in removed:
        glyf.glyphs.pop(gname, None)
        hmtx.metrics.pop(gname, None)
    _prune_gpos(font, kept)
    if "GDEF" in font and font["GDEF"].table.GlyphClassDef is not None:
        font["GDEF"].table.GlyphClassDef.classDefs = {
            g: c for g, c in font["GDEF"].table.GlyphClassDef.classDefs.items() if g in kept
        }
    font.setGlyphOrder(order)
    glyf.glyphOrder = order
    font.getReverseGlyphMap(rebuild=True)
    return order


def _build_gdef(
    font: TTFont,
    order: Sequence[str],
    mark_glyphs: Iterable[str],
) -> None:
    prev_defs: Dict[str, int] = {}
    prev_covs: List[List[str]] = []
    order_set = set(order)
    if "GDEF" in font:
        prev_gdef = font["GDEF"].table
        if prev_gdef.GlyphClassDef is not None:
            prev_defs = dict(prev_gdef.GlyphClassDef.classDefs)
        if prev_gdef.MarkGlyphSetsDef is not None and prev_gdef.MarkGlyphSetsDef.Coverage:
            for cov in prev_gdef.MarkGlyphSetsDef.Coverage:
                prev_covs.append([g for g in cov.glyphs if g in order_set])
    existing_marks = {g for g, cls in prev_defs.items() if cls == 3 and g in order_set}
    all_marks = existing_marks | set(mark_glyphs)
    new_defs: Dict[str, int] = {g: (3 if g in all_marks else 1) for g in order}

    gdef_tbl = font["GDEF"] = newTable("GDEF")
    gdef = gdef_tbl.table = ot.GDEF()
    gdef.Version = 0x00010002
    gcd = ot.GlyphClassDef()
    gcd.classDefs = new_defs
    gdef.GlyphClassDef = gcd
    gdef.AttachList = None
    gdef.LigCaretList = None
    gdef.MarkAttachClassDef = None
    msd = ot.MarkGlyphSetsDef()
    msd.MarkSetTableFormat = 1
    msd.Coverage = []
    for glyphs in prev_covs:
        cov = ot.Coverage()
        cov.glyphs = glyphs
        msd.Coverage.append(cov)
    msd.MarkSetCount = len(msd.Coverage)
    gdef.MarkGlyphSetsDef = msd


def build_font(ctx: FontContext, model: dict) -> TTFont:
    vspec = spec.visual_spec_from_model(model)
    compiler = tasks.get_compiler(vspec.task)
    fam_map = {fam.key: fam for fam in vspec.families}
    family_suffixes = tuple(f".{fam.key}" for fam in vspec.families)

    font = TTFont(str(BASE_FONT_PATH), recalcTimestamp=False)
    for tag in ("GSUB", "fpgm", "prep", "cvt ", "meta", "gasp"):
        if tag in font:
            del font[tag]

    order = _prune_orphaned_glyphs(font)
    glyf = font["glyf"]
    hmtx = font["hmtx"]
    seen = set(order)

    for g in order:
        glyf[g].removeHinting()

    layers: LayersMap = {}

    def put_glyph(name: str, glyph: object, advance: int) -> None:
        if name not in seen:
            order.append(name)
            seen.add(name)
        glyf.glyphs[name] = glyph
        hmtx.metrics[name] = (max(0, round(advance)), 0)

    def make_composite(component_name: str) -> object:
        pen = TTGlyphPen(glyf)
        pen.addComponent(component_name, (1, 0, 0, 1, 0, 0))
        return pen.glyph()

    def make_empty() -> object:
        return TTGlyphPen(None).glyph()

    for ch in CHARSET:
        base_g = ctx.g(ch)
        if glyf[base_g].numberOfContours != 0:
            layers[base_g] = [(base_g, FG_COLOR_INDEX)]

    if vspec.style_underline_chars:
        ul_bars: Dict[int, str] = {}

        def get_ul_bar(w: int) -> str:
            if w not in ul_bars:
                name = f"_ul_{w}"
                bar = _rect(-HORIZ_BLEED, UNDERLINE_Y0, w + HORIZ_BLEED, UNDERLINE_Y1, clockwise=True)
                put_glyph(name, _draw_contours([bar]), 0)
                ul_bars[w] = name
            return ul_bars[w]

        for ch in CHARSET:
            base_g = ctx.g(ch)
            w = hmtx.metrics[base_g][0]
            is_blank = (ch == " ") or (glyf[base_g].numberOfContours == 0)
            for fam in vspec.families:
                styled_name = f"{base_g}.{fam.key}"
                bg_glyph = get_ul_bar(w)
                if is_blank:
                    layers[styled_name] = [(bg_glyph, fam.underline_idx)]
                    put_glyph(styled_name, make_empty(), w)
                else:
                    layers[styled_name] = [(bg_glyph, fam.underline_idx), (base_g, fam.ink_idx)]
                    put_glyph(styled_name, make_composite(base_g), w)

        for base_g in ctx.latin_ner_cmap.values():
            w = hmtx.metrics[base_g][0]
            for fam in vspec.families:
                styled_name = f"{base_g}.{fam.key}"
                if styled_name in seen:
                    continue
                layers[styled_name] = [(get_ul_bar(w), fam.underline_idx), (base_g, fam.ink_idx)]
                put_glyph(styled_name, make_composite(base_g), w)

    if vspec.style_redact_chars:
        rdct_bgs: Dict[int, str] = {}

        def get_rdct_bg(adv: int) -> str:
            if adv not in rdct_bgs:
                name = f"_rdct_w{adv}"
                bar = _rect(-HORIZ_BLEED, REDACT_Y0, adv + HORIZ_BLEED, REDACT_Y1, clockwise=True)
                put_glyph(name, _draw_contours([bar]), 0)
                rdct_bgs[adv] = name
            return rdct_bgs[adv]

        for ch in CHARSET:
            base_g = ctx.g(ch)
            adv = hmtx.metrics[base_g][0]
            bg_glyph = get_rdct_bg(adv)
            for fam in vspec.families:
                rdct_g = f"{base_g}.rdct_{fam.key}"
                if rdct_g in seen:
                    continue
                layers[rdct_g] = [(bg_glyph, fam.underline_idx)]
                put_glyph(rdct_g, make_composite(bg_glyph), adv)

        for base_g in ctx.latin_ner_cmap.values():
            adv = hmtx.metrics[base_g][0]
            bg_glyph = get_rdct_bg(adv)
            for fam in vspec.families:
                rdct_g = f"{base_g}.rdct_{fam.key}"
                if rdct_g in seen:
                    continue
                layers[rdct_g] = [(bg_glyph, fam.underline_idx)]
                put_glyph(rdct_g, make_composite(bg_glyph), adv)

    alphabet = _build_badge_alphabet()
    pill_h = BADGE_Y1 - BADGE_Y0
    pill_bg_cache: Dict[int, str] = {}

    def get_pill_bg(pill_w: int) -> str:
        if pill_w not in pill_bg_cache:
            name = f"_bpill_{pill_w}"
            pill_contour = _rrect(BADGE_LEFT_GAP, BADGE_Y0, pill_w, pill_h, BADGE_RADIUS, n=8, clockwise=True)
            put_glyph(name, _draw_contours([pill_contour]), 0)
            pill_bg_cache[pill_w] = name
        return pill_bg_cache[pill_w]

    for badge in vspec.badges:
        fam = fam_map[badge.family]
        label_w, raw_contours = _layout_label_contours(badge.label, alphabet)
        pill_w = round(label_w + 2 * BADGE_PAD_X)
        adv = BADGE_LEFT_GAP + pill_w + BADGE_RIGHT_GAP
        label_contours = _translate_contours(
            raw_contours,
            BADGE_LEFT_GAP + (pill_w - label_w) / 2.0,
            _BADGE_CENTER_Y,
        )
        label_g = f"_blbl_{badge.glyph_name}"
        put_glyph(label_g, _draw_contours(label_contours), 0)
        bg_color_idx = fam.underline_idx if badge.solid else fam.pill_bg_idx
        layers[badge.glyph_name] = [(get_pill_bg(pill_w), bg_color_idx), (label_g, fam.pill_fg_idx)]
        put_glyph(badge.glyph_name, make_composite(label_g), adv)

    all_marks = set(compiler.collect_mark_glyph_names(model))
    for mark_g in sorted(all_marks, key=lambda g: (1 if g.startswith("xb_") else 0, g)):
        if mark_g not in seen:
            put_glyph(mark_g, make_empty(), 0)

    font.setGlyphOrder(order)
    glyf.glyphOrder = order
    glyph_map = font.getReverseGlyphMap(rebuild=True)

    for gname in order:
        g = glyf[gname]
        g.recalcBounds(glyf)
        adv = hmtx.metrics[gname][0]
        lsb = getattr(g, "xMin", 0) if g.numberOfContours else 0
        hmtx.metrics[gname] = (adv, lsb)

    hhea = font["hhea"]
    os2 = font["OS/2"]
    hhea.ascent = ASCENT
    hhea.descent = DESCENT
    hhea.lineGap = 0
    os2.sTypoAscender = ASCENT
    os2.sTypoDescender = DESCENT
    os2.sTypoLineGap = 0
    os2.usWinAscent = ASCENT
    os2.usWinDescent = abs(DESCENT)

    font["COLR"] = buildCOLR(layers, version=0, glyphMap=glyph_map)
    palettes, palette_types = _build_palettes(
        vspec.families,
        vspec.cpal_entry_count,
        extra_palettes=vspec.extra_palettes,
    )
    font["CPAL"] = buildCPAL(palettes, paletteTypes=palette_types)

    _build_gdef(font, order, all_marks)
    _init_gsub_table(font)
    rdct_suffixes = tuple(f".rdct_{fam.key}" for fam in vspec.families) if vspec.style_redact_chars else ()
    kern_suffixes = (family_suffixes if vspec.style_underline_chars else ()) + rdct_suffixes
    if kern_suffixes:
        preserve_kerning(font, kern_suffixes)

    compiler.attach_tables(font, model, base_cmap=ctx.cmap)

    name_table = font["name"]
    name_table.names = [r for r in name_table.names if r.nameID in (0, 13, 14)]
    records = {
        1: vspec.font_name,
        2: "Regular",
        3: f"{vspec.ps_name}-{FONT_VERSION}",
        4: vspec.font_name,
        5: f"Version {FONT_VERSION}",
        6: f"{vspec.ps_name}-Regular",
    }
    for name_id, value in records.items():
        name_table.setName(value, name_id, 3, 1, 0x409)
        name_table.setName(value, name_id, 1, 0, 0)

    font["post"].formatType = 2.0
    font["head"].fontRevision = 0.1
    return font
