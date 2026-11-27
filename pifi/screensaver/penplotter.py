"""Mechanical X-Y pen plotter screensaver drawing algorithmic geometric art.

Inspired by AxiDraw / HP-7475A flatbed plotters and pioneers of algorithmic
plotter art (Vera Molnár, Manfred Mohr, Frieder Nake), this screensaver
renders razor-sharp 1px two-pen geometric drawings onto dark archival card
stock with a visible mechanical X-Y gantry, pen rack swaps, hold pauses, and
vertical paper-feed sheet changes.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver

Point = tuple[float, float]
Stroke = tuple[int, list[Point]]  # (layer: 1=primary | 2=accent, polyline)


@dataclass(frozen=True)
class ArchivalPalette:
    """Dark archival card stock and dual fountain/gel pen ink colors."""

    name: str
    card_bg: tuple[int, int, int]
    primary_ink: tuple[int, int, int]
    accent_ink: tuple[int, int, int]


PALETTES: tuple[ArchivalPalette, ...] = (
    ArchivalPalette(
        name='Midnight Indigo',
        card_bg=(8, 12, 22),
        primary_ink=(245, 232, 200),
        accent_ink=(235, 165, 55),
    ),
    ArchivalPalette(
        name='Obsidian Charcoal',
        card_bg=(12, 11, 10),
        primary_ink=(240, 225, 205),
        accent_ink=(235, 72, 48),
    ),
    ArchivalPalette(
        name='Deep Spruce Slate',
        card_bg=(8, 16, 15),
        primary_ink=(215, 240, 220),
        accent_ink=(238, 142, 58),
    ),
    ArchivalPalette(
        name='Deep Oxblood Night',
        card_bg=(18, 9, 12),
        primary_ink=(245, 224, 195),
        accent_ink=(72, 200, 195),
    ),
)

PROGRAMS: tuple[str, ...] = (
    'contours',
    'flow_field',
    'hitomezashi',
    'hilbert',
    'guilloche',
    'molnar',
)

# Plotter hardware tones (machined dark chassis & brushed steel rails)
_BED_DARK = (4, 4, 6)
_RAIL_STEEL = (25, 29, 36)
_BRACKET_STEEL = (54, 59, 70)
_SLOT_EMPTY = (16, 18, 24)
_RUNNER_EDGE = (78, 86, 102)
_RUNNER_CORE = (158, 170, 188)
_GANTRY_RAIL = np.array([152.0, 164.0, 184.0], dtype=np.float32)
_CARRIAGE_CORNER = np.array([50.0, 56.0, 68.0], dtype=np.float32)
_CARRIAGE_SIDE = np.array([124.0, 134.0, 152.0], dtype=np.float32)
_NIB_DOWN = np.array([255.0, 250.0, 222.0], dtype=np.float32)
_NIB_UP = (128, 144, 166)
_SWAP_FLASH = (255, 238, 190)


def _bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Standard 8-connected Bresenham line yielding crisp 1px integer pixels."""
    points: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return points


def _stroke_length(pts: list[Point]) -> float:
    total = 0.0
    for i in range(len(pts) - 1):
        total += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
    return total


def _optimize_stroke_order(
    strokes: list[list[Point]],
    start_pos: Point,
    allow_reverse: bool = True,
) -> list[list[Point]]:
    """Greedy nearest-neighbor ordering to minimize wasteful pen-up travel."""
    if len(strokes) <= 1:
        return strokes
    remaining = list(strokes)
    ordered: list[list[Point]] = []
    cx, cy = start_pos
    while remaining:
        best_idx = 0
        best_rev = False
        best_d2 = float('inf')
        for idx, pts in enumerate(remaining):
            d_start = (pts[0][0] - cx) ** 2 + (pts[0][1] - cy) ** 2
            if d_start < best_d2:
                best_d2 = d_start
                best_idx = idx
                best_rev = False
            if allow_reverse and len(pts) > 1:
                d_end = (pts[-1][0] - cx) ** 2 + (pts[-1][1] - cy) ** 2
                if d_end < best_d2:
                    best_d2 = d_end
                    best_idx = idx
                    best_rev = True
        chosen = remaining.pop(best_idx)
        if best_rev:
            chosen = list(reversed(chosen))
        ordered.append(chosen)
        cx, cy = chosen[-1]
    return ordered


def _hilbert_d2xy(n: int, d: int) -> tuple[int, int]:
    """Convert 1D Hilbert index d into 2D grid coordinates (x, y) in [0, n)."""
    x = 0
    y = 0
    t = d
    s = 1
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


def _chain_segments(
    segments: list[tuple[Point, Point]],
    tol: float = 1e-2,
) -> list[list[Point]]:
    """Chain unordered marching-squares edge segments into continuous polylines."""
    if not segments:
        return []

    def qkey(p: Point) -> tuple[int, int]:
        return (int(round(p[0] / tol)), int(round(p[1] / tol)))

    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for idx, (a, b) in enumerate(segments):
        ka = qkey(a)
        kb = qkey(b)
        if ka == kb:
            continue
        adj.setdefault(ka, []).append((idx, 1))
        adj.setdefault(kb, []).append((idx, 0))

    used = [False] * len(segments)
    chains: list[list[Point]] = []

    def extend_from(start_pt: Point, direction_end: Point, seg_idx: int) -> list[Point]:
        pts: list[Point] = [start_pt, direction_end]
        used[seg_idx] = True
        while True:
            k = qkey(pts[-1])
            nxt: tuple[int, int] | None = None
            for cand_idx, end_side in adj.get(k, ()):
                if not used[cand_idx]:
                    nxt = (cand_idx, end_side)
                    break
            if nxt is None:
                break
            c_idx, end_side = nxt
            used[c_idx] = True
            sa, sb = segments[c_idx]
            pts.append(sb if end_side == 1 else sa)
        return pts

    # First trace open chains from degree-1 endpoints, then remaining closed loops.
    for edges in adj.values():
        if len(edges) != 1:
            continue
        seg_idx, end_side = edges[0]
        if used[seg_idx]:
            continue
        sa, sb = segments[seg_idx]
        start_pt, next_pt = (sa, sb) if end_side == 1 else (sb, sa)
        chains.append(extend_from(start_pt, next_pt, seg_idx))

    for seg_idx, (sa, sb) in enumerate(segments):
        if used[seg_idx]:
            continue
        if qkey(sa) == qkey(sb):
            used[seg_idx] = True
            continue
        forward = extend_from(sa, sb, seg_idx)
        # Also extend backward from sa if open
        k_start = qkey(forward[0])
        backward_extra: list[Point] = []
        while True:
            nxt_b: tuple[int, int] | None = None
            for cand_idx, end_side in adj.get(k_start, ()):
                if not used[cand_idx]:
                    nxt_b = (cand_idx, end_side)
                    break
            if nxt_b is None:
                break
            c_idx, end_side = nxt_b
            used[c_idx] = True
            ca, cb = segments[c_idx]
            prev_pt = cb if end_side == 1 else ca
            backward_extra.append(prev_pt)
            k_start = qkey(prev_pt)
        if backward_extra:
            backward_extra.reverse()
            forward = backward_extra + forward
        chains.append(forward)

    # Simplify tiny sub-pixel vertices while preserving loop closure
    simplified: list[list[Point]] = []
    for chain in chains:
        if len(chain) < 2:
            continue
        out: list[Point] = [chain[0]]
        for pt in chain[1:-1]:
            if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) >= 0.75:
                out.append(pt)
        out.append(chain[-1])
        if _stroke_length(out) >= 4.0:
            simplified.append(out)
    return simplified


def _marching_squares(
    field: NDArray[np.floating],
    level: float,
    x_offset: float,
    y_offset: float,
) -> list[list[Point]]:
    """Extract smooth iso-contour polylines at `level` from a 2D scalar field."""
    rows, cols = field.shape
    segments: list[tuple[Point, Point]] = []

    def interp(v0: float, v1: float) -> float:
        denom = v1 - v0
        if abs(denom) < 1e-6:
            return 0.5
        t = (level - v0) / denom
        return 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)

    for r in range(rows - 1):
        y0 = y_offset + r
        y1 = y0 + 1.0
        for c in range(cols - 1):
            v00 = float(field[r, c])
            v10 = float(field[r, c + 1])
            v11 = float(field[r + 1, c + 1])
            v01 = float(field[r + 1, c])

            code = (
                (1 if v00 >= level else 0)
                | (2 if v10 >= level else 0)
                | (4 if v11 >= level else 0)
                | (8 if v01 >= level else 0)
            )
            if code == 0 or code == 15:
                continue

            x0 = x_offset + c
            x1 = x0 + 1.0
            # Edge midpoints: top(0), right(1), bottom(2), left(3)
            top = (x0 + interp(v00, v10), y0)
            right = (x1, y0 + interp(v10, v11))
            bottom = (x0 + interp(v01, v11), y1)
            left = (x0, y0 + interp(v00, v01))

            if code in (1, 14):
                segments.append((left, top))
            elif code in (2, 13):
                segments.append((top, right))
            elif code in (3, 12):
                segments.append((left, right))
            elif code in (4, 11):
                segments.append((right, bottom))
            elif code == 5:
                center = 0.25 * (v00 + v10 + v11 + v01)
                if center >= level:
                    segments.append((left, bottom))
                    segments.append((top, right))
                else:
                    segments.append((left, top))
                    segments.append((right, bottom))
            elif code in (6, 9):
                segments.append((top, bottom))
            elif code in (7, 8):
                segments.append((left, bottom))
            elif code == 10:
                center = 0.25 * (v00 + v10 + v11 + v01)
                if center >= level:
                    segments.append((left, top))
                    segments.append((right, bottom))
                else:
                    segments.append((left, bottom))
                    segments.append((top, right))

    return _chain_segments(segments)


def _generate_contours(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
) -> list[Stroke]:
    """Program 1: Constant-gradient twin-peak topography -> marching-squares iso-contours."""
    pw = max(6, x1 - x0)
    ph = max(6, y1 - y0)
    xs = np.linspace(0.0, 1.0, pw + 1, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, ph + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    # Two clearly separated peaks across the 2:1 bed forming a figure-8 saddle & twin summits.
    left_high = rng.random() < 0.5
    p1x = rng.uniform(0.24, 0.33)
    p1y = rng.uniform(0.32, 0.68)
    p2x = rng.uniform(0.67, 0.77)
    if p1y < 0.5:
        p2y = rng.uniform(0.50, 0.70)
    else:
        p2y = rng.uniform(0.30, 0.50)

    a1 = 1.0 if left_high else rng.uniform(0.84, 0.94)
    a2 = rng.uniform(0.84, 0.94) if left_high else 1.0

    # Smooth-cone radial distance gives nearly constant |grad Z| so contour rings
    # stay evenly spaced (~2.5-3.5px apart) with zero bunched walls!
    aspect = float(pw) / max(1.0, float(ph))
    r1 = np.sqrt(((gx - p1x) * aspect * 0.55) ** 2 + (gy - p1y) ** 2 + 0.018)
    r2 = np.sqrt(((gx - p2x) * aspect * 0.55) ** 2 + (gy - p2y) ** 2 + 0.018)
    slope1 = rng.uniform(1.26, 1.44)
    slope2 = rng.uniform(1.26, 1.44)
    h1 = a1 - slope1 * r1
    h2 = a2 - slope2 * r2

    # Smooth-max (log-sum-exp) blends the two hills into a realistic saddle pass.
    k_blend = 7.5
    m_max = np.maximum(h1, h2)
    field = m_max + (1.0 / k_blend) * np.log(
        np.exp(k_blend * (h1 - m_max)) + np.exp(k_blend * (h2 - m_max))
    )

    # Subtle low-frequency topographic undulation for natural hand-surveyed curves.
    w_ph1 = rng.uniform(0.0, math.tau)
    w_ph2 = rng.uniform(0.0, math.tau)
    field = field + 0.042 * np.sin(5.2 * gx + w_ph1) * np.cos(3.8 * gy + w_ph2)

    # Shift floor cleanly above 0 and apply a smooth margin roll-off
    # so every outer contour loop closes organically without flat border clipping.
    field = np.clip(field - float(np.percentile(field, 18)), 0.0, None)
    nx = 2.0 * gx - 1.0
    ny = 2.0 * gy - 1.0
    r_env = np.clip(1.0 - (nx**4 + ny**4), 0.0, 1.0) ** 0.55
    field = field * r_env

    fmax = float(np.max(field))
    if fmax > 1e-6:
        field = field / fmax

    levels = [0.16, 0.34, 0.52, 0.70, 0.87] if ph >= 18 else [0.22, 0.50, 0.78]
    index_levels = {2, 4} if len(levels) == 5 else {1}

    primary_chains: list[list[Point]] = []
    accent_chains: list[list[Point]] = []

    for lvl_idx, lvl in enumerate(levels):
        chains = _marching_squares(field, lvl, float(x0), float(y0))
        if lvl_idx in index_levels:
            accent_chains.extend(chains)
        else:
            primary_chains.extend(chains)

    # Crisp tiny summit cross-ticks at the two main peaks in accent ink.
    tick_r = 1.0 if ph >= 18 else 0.75
    peaks: list[tuple[float, float]] = []
    mid_c = (pw + 1) // 2
    left_sub = field[:, :mid_c]
    right_sub = field[:, mid_c:]
    if left_sub.size > 0:
        ly, lx = divmod(int(np.argmax(left_sub)), left_sub.shape[1])
        peaks.append((float(x0 + lx), float(y0 + ly)))
    if right_sub.size > 0:
        ry, rx = divmod(int(np.argmax(right_sub)), right_sub.shape[1])
        peaks.append((float(x0 + mid_c + rx), float(y0 + ry)))

    for px, py in peaks:
        accent_chains.append([(px - tick_r, py), (px + tick_r, py)])
        accent_chains.append([(px, py - tick_r), (px, py + tick_r)])

    start_ref = (float(x0), float((y0 + y1) * 0.5))
    primary_ordered = _optimize_stroke_order(primary_chains, start_ref, allow_reverse=True)
    accent_ordered = _optimize_stroke_order(accent_chains, start_ref, allow_reverse=True)

    strokes: list[Stroke] = [(1, pts) for pts in primary_ordered]
    strokes.extend((2, pts) for pts in accent_ordered)
    return strokes


def _generate_flow_field(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
) -> list[Stroke]:
    """Program 2: Curl vector field with collision-checked streamline spacing."""
    pw = max(6, x1 - x0)
    ph = max(6, y1 - y0)
    w_span = float(pw)
    h_span = float(ph)

    # Smooth divergence-free stream function psi(u, v) -> curl gives laminar flow + eddies
    kx1 = rng.uniform(1.6, 2.5)
    ky1 = rng.uniform(1.4, 2.3)
    ph1 = rng.uniform(0.0, math.tau)
    kx2 = rng.uniform(2.4, 3.6)
    ky2 = rng.uniform(1.8, 2.8)
    ph2 = rng.uniform(0.0, math.tau)
    drift_angle = rng.uniform(-0.45, 0.45)
    drift_strength = rng.uniform(0.55, 0.95)
    vx_drift = math.cos(drift_angle) * drift_strength
    vy_drift = math.sin(drift_angle) * drift_strength

    # Optional gentle vortex dipole
    ec1x = rng.uniform(0.24, 0.42)
    ec1y = rng.uniform(0.28, 0.72)
    ec2x = rng.uniform(0.58, 0.78)
    ec2y = 1.0 - ec1y + rng.uniform(-0.12, 0.12)
    vortex_sign = 1.0 if rng.random() < 0.5 else -1.0
    vortex_amp = rng.uniform(0.28, 0.42)

    def psi(u: float, v: float) -> float:
        # u in [0, 2], v in [0, 1] (aspect-faithful)
        val = (
            0.55 * math.sin(kx1 * u + ph1) * math.cos(ky1 * v + ph1 * 0.5)
            + 0.25 * math.cos(kx2 * u - ky2 * v + ph2)
            + vx_drift * v
            - vy_drift * u
        )
        d1 = (u - ec1x * 2.0) ** 2 + (v - ec1y) ** 2
        d2 = (u - ec2x * 2.0) ** 2 + (v - ec2y) ** 2
        val += vortex_sign * vortex_amp * (math.exp(-d1 * 5.2) - math.exp(-d2 * 5.2))
        return val

    eps = 1e-3

    def velocity(px: float, py: float) -> tuple[float, float, float]:
        u = 2.0 * (px - x0) / w_span
        v = (py - y0) / h_span
        dpsi_dv = (psi(u, v + eps) - psi(u, v - eps)) / (2.0 * eps)
        dpsi_du = (psi(u + eps, v) - psi(u - eps, v)) / (2.0 * eps)
        vx = dpsi_dv
        vy = -dpsi_du
        mag = math.hypot(vx, vy)
        if mag < 1e-5:
            return (1.0, 0.0, 0.0)
        return (vx / mag, vy / mag, mag)

    # Collision-checked streamline placement (guaranteed clean dark gaps)
    scale = max(0.6, pw / 54.0)
    d_sep = max(2.2, 2.9 * scale)
    d_test = max(1.8, 2.25 * scale)
    cell = d_sep
    grid_occ: dict[tuple[int, int], list[Point]] = {}

    def is_too_close(px: float, py: float, min_dist: float) -> bool:
        gx = int(math.floor(px / cell))
        gy = int(math.floor(py / cell))
        md2 = min_dist * min_dist
        for ny in range(gy - 1, gy + 2):
            for nx in range(gx - 1, gx + 2):
                for ox, oy in grid_occ.get((nx, ny), ()):
                    if (ox - px) ** 2 + (oy - py) ** 2 < md2:
                        return True
        return False

    def register_points(pts: list[Point]) -> None:
        for px, py in pts:
            key = (int(math.floor(px / cell)), int(math.floor(py / cell)))
            grid_occ.setdefault(key, []).append((px, py))

    def trace_dir(sx: float, sy: float, sign: float) -> tuple[list[Point], float]:
        pts: list[Point] = []
        px, py = sx, sy
        step = 0.72
        max_steps = int(72 * scale)
        speed_sum = 0.0
        for s_idx in range(max_steps):
            vx, vy, mag = velocity(px, py)
            vx *= sign
            vy *= sign
            # RK2 midpoint step
            mx = px + 0.5 * step * vx
            my = py + 0.5 * step * vy
            mvx, mvy, _ = velocity(mx, my)
            nx = px + step * mvx * sign
            ny = py + step * mvy * sign
            if nx < x0 or nx > x1 or ny < y0 or ny > y1:
                break
            if is_too_close(nx, ny, d_test):
                break
            # Self-loop guard
            self_hit = False
            if s_idx > 7:
                for prev_x, prev_y in pts[:-6]:
                    if (prev_x - nx) ** 2 + (prev_y - ny) ** 2 < (d_test * 0.9) ** 2:
                        self_hit = True
                        break
            if self_hit:
                break
            pts.append((nx, ny))
            speed_sum += mag
            px, py = nx, ny
        return pts, speed_sum

    # Jittered candidate seed grid spanning the printable card
    seeds: list[Point] = []
    n_cols = max(5, int(pw / (d_sep * 0.95)))
    n_rows = max(3, int(ph / (d_sep * 0.95)))
    for r in range(n_rows):
        for c in range(n_cols):
            sx = x0 + (c + 0.5 + rng.uniform(-0.32, 0.32)) * (w_span / n_cols)
            sy = y0 + (r + 0.5 + rng.uniform(-0.32, 0.32)) * (h_span / n_rows)
            seeds.append((max(float(x0), min(float(x1), sx)), max(float(y0), min(float(y1), sy))))
    rng.shuffle(seeds)

    curves: list[tuple[float, list[Point]]] = []
    min_len = max(5.5, 11.5 * scale)

    for sx, sy in seeds:
        if is_too_close(sx, sy, d_sep):
            continue
        fwd, s_fwd = trace_dir(sx, sy, 1.0)
        bwd, s_bwd = trace_dir(sx, sy, -1.0)
        bwd.reverse()
        full = bwd + [(sx, sy)] + fwd
        length = _stroke_length(full)
        if length < min_len:
            continue
        register_points(full)
        avg_speed = (s_fwd + s_bwd) / max(1, len(full) - 1)
        # Keep smooth decimated vertices (~1.0px apart)
        decimated: list[Point] = [full[0]]
        for pt in full[1:-1]:
            if math.hypot(pt[0] - decimated[-1][0], pt[1] - decimated[-1][1]) >= 1.0:
                decimated.append(pt)
        decimated.append(full[-1])
        # Weight by both speed and length so highlight streams are long, sweeping ribbons
        curves.append((avg_speed * (length**0.85), decimated))

    if not curves:
        return [(1, [(float(x0), float((y0 + y1) / 2)), (float(x1), float((y0 + y1) / 2))])]

    # Select 3-4 well-spaced high-velocity highlight ribbons for Accent ink.
    ranked = sorted(range(len(curves)), key=lambda i: curves[i][0], reverse=True)
    target_accents = 4 if pw >= 40 else 2
    accent_indices: set[int] = set()
    accent_midpoints: list[Point] = []
    min_accent_sep = max(4.5, ph * 0.24)

    for idx in ranked:
        if len(accent_indices) >= target_accents:
            break
        pts = curves[idx][1]
        mid = pts[len(pts) // 2]
        if all(math.hypot(mid[0] - ax, mid[1] - ay) >= min_accent_sep for ax, ay in accent_midpoints):
            accent_indices.add(idx)
            accent_midpoints.append(mid)
    # Guarantee at least 2 accents if possible
    for idx in ranked:
        if len(accent_indices) >= min(2, len(curves)):
            break
        accent_indices.add(idx)

    primary_raw = [curves[i][1] for i in range(len(curves)) if i not in accent_indices]
    accent_raw = [curves[i][1] for i in range(len(curves)) if i in accent_indices]

    start_ref = (float(x0), float(y0))
    primary_ordered = _optimize_stroke_order(primary_raw, start_ref, allow_reverse=True)
    accent_ordered = _optimize_stroke_order(accent_raw, start_ref, allow_reverse=True)

    strokes: list[Stroke] = [(1, pts) for pts in primary_ordered]
    strokes.extend((2, pts) for pts in accent_ordered)
    return strokes


def _generate_hitomezashi(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
) -> list[Stroke]:
    """Program 3: Mathematical Hitomezashi / Sashiko orthogonal stitch labyrinth."""
    pw = max(6, x1 - x0)
    ph = max(6, y1 - y0)
    # 3px pitch gives crisp 1px stitches with 2px dark corridors & rich emergent zones.
    pitch = 3

    n_cols = max(3, pw // pitch + 1)
    n_rows = max(3, ph // pitch + 1)
    # Keep at most 18 cols x 9 rows on 64x32 so margins stay balanced
    span_x = (n_cols - 1) * pitch
    span_y = (n_rows - 1) * pitch
    ox = x0 + (pw - span_x) // 2
    oy = y0 + (ph - span_y) // 2

    def balanced_bits(count: int) -> list[int]:
        bits = [rng.randint(0, 1) for _ in range(count)]
        # Avoid degenerate all-equal or strictly alternating monotony
        if count >= 4 and (sum(bits) == 0 or sum(bits) == count):
            bits[count // 2] ^= 1
            bits[count // 3] ^= 1
        return bits

    row_bits = balanced_bits(n_rows)
    col_bits = balanced_bits(n_cols)

    strokes: list[Stroke] = []

    # Layer 1: Horizontal stitch runs in serpentine (boustrophedon) sewing motion
    for r in range(n_rows):
        y = float(oy + r * pitch)
        bit = row_bits[r]
        cols_iter = range(n_cols - 1) if r % 2 == 0 else range(n_cols - 2, -1, -1)
        for c in cols_iter:
            if (c & 1) == bit:
                xa = float(ox + c * pitch)
                xb = float(ox + (c + 1) * pitch)
                if r % 2 == 0:
                    strokes.append((1, [(xa, y), (xb, y)]))
                else:
                    strokes.append((1, [(xb, y), (xa, y)]))

    # Layer 2: Vertical stitch runs in serpentine column order in Accent ink
    for c in range(n_cols):
        x = float(ox + c * pitch)
        bit = col_bits[c]
        rows_iter = range(n_rows - 1) if c % 2 == 0 else range(n_rows - 2, -1, -1)
        for r in rows_iter:
            if (r & 1) == bit:
                ya = float(oy + r * pitch)
                yb = float(oy + (r + 1) * pitch)
                if c % 2 == 0:
                    strokes.append((2, [(x, ya), (x, yb)]))
                else:
                    strokes.append((2, [(x, yb), (x, ya)]))

    return strokes


def _generate_hilbert(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
) -> list[Stroke]:
    """Program 4: Tiled 2:1 order-3 Hilbert space-filling curve + nested accent diagonals."""
    pw = max(6, x1 - x0)
    ph = max(6, y1 - y0)

    # Order 3 (two 8x8 blocks = 16x8) at 3px pitch fits 45x21 inside 56x28 at 64x32!
    # For smaller displays (32x16), fall back cleanly to order 2 (two 4x4 blocks = 8x4).
    if pw >= 45 and ph >= 21:
        n = 8
        pitch = 3
    elif pw >= 21 and ph >= 9:
        n = 4
        pitch = 3
    else:
        n = 4
        pitch = max(2, min(pw // 7, ph // 3))

    cols = 2 * n
    rows = n
    span_x = (cols - 1) * pitch
    span_y = (rows - 1) * pitch
    ox = x0 + (pw - span_x) // 2
    oy = y0 + (ph - span_y) // 2

    flip_y = rng.random() < 0.5
    reverse_path = rng.random() < 0.5

    def to_px(gx: int, gy: int) -> Point:
        py_grid = (rows - 1 - gy) if flip_y else gy
        return (float(ox + gx * pitch), float(oy + py_grid * pitch))

    # Build continuous single-stroke 2:1 Hilbert path:
    # Block 0 starts at (0, 0) and ends at (n-1, 0); Block 1 starts at (n, 0)!
    grid_pts: list[tuple[int, int]] = []
    for block in (0, 1):
        for d in range(n * n):
            hx, hy = _hilbert_d2xy(n, d)
            grid_pts.append((block * n + hx, hy))

    pixel_path = [to_px(gx, gy) for gx, gy in grid_pts]
    if reverse_path:
        pixel_path.reverse()

    strokes: list[Stroke] = [(1, pixel_path)]

    # Layer 2 (Accent ink):
    # 1) Highlight structural inter-quadrant Hilbert bridges directly on the lattice
    # 2) Crisp 45° diagonal accent slashes nestled inside symmetric U-turn pockets
    #    (stays strictly inside hollow 2x2 pocket interiors — zero corridor clutter!)
    accent_raw: list[list[Point]] = []
    if n == 8:
        # Quadrant bridge indices within each 64-node block + grand central bridge
        bridge_pairs = [
            (15, 16),
            (31, 32),
            (47, 48),
            (63, 64),
            (64 + 15, 64 + 16),
            (64 + 31, 64 + 32),
            (64 + 47, 64 + 48),
        ]
        for ia, ib in bridge_pairs:
            accent_raw.append([to_px(*grid_pts[ia]), to_px(*grid_pts[ib])])

        # Select symmetric nested U-turn pockets (every 8th step is a clean 1x1 U-cup)
        cup_offsets = [0, 12, 20, 28, 36, 44, 52, 60]
        for block in (0, 1):
            base = block * 64
            for cup in cup_offsets:
                p0 = grid_pts[base + cup]
                p2 = grid_pts[base + cup + 2]
                # Ensure it's an exact unit diagonal (1x1 Hilbert cell)
                if abs(p2[0] - p0[0]) == 1 and abs(p2[1] - p0[1]) == 1:
                    accent_raw.append([to_px(*p0), to_px(*p2)])
    else:
        # Order 2 accents: central bridge + 4 corner cup diagonals
        accent_raw.append([to_px(*grid_pts[15]), to_px(*grid_pts[16])])
        for base in (0, 16):
            for cup in (0, 12):
                p0 = grid_pts[base + cup]
                p2 = grid_pts[base + cup + 2]
                if abs(p2[0] - p0[0]) == 1 and abs(p2[1] - p0[1]) == 1:
                    accent_raw.append([to_px(*p0), to_px(*p2)])

    accent_ordered = _optimize_stroke_order(
        accent_raw, (float(ox), float(oy)), allow_reverse=True
    )
    strokes.extend((2, pts) for pts in accent_ordered)
    return strokes


def _generate_guilloche(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
) -> list[Stroke]:
    """Program 5: Banknote-precision 2:1 harmonic guilloché / epitrochoid rosette."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    rx = 0.47 * (x1 - x0)
    ry = 0.46 * (y1 - y0)

    variant = rng.choice(('banknote_rosette', 'lissajous_2_5', 'lissajous_3_4', 'currency_wave'))
    steps = 180 if (x1 - x0) >= 36 else 96

    def sample_wave_ring(
        r_base: float,
        r_amp: float,
        petals: int,
        phase: float,
        n_steps: int,
    ) -> list[Point]:
        pts: list[Point] = []
        for i in range(n_steps + 1):
            t = math.tau * i / n_steps
            rad = r_base + r_amp * math.cos(petals * t + phase)
            pts.append((cx + rx * rad * math.cos(t), cy + ry * rad * math.sin(t)))
        return pts

    strokes: list[Stroke] = []

    if variant == 'banknote_rosette':
        # True Swiss-banknote multi-wave guilloché: counter-phased scalloped oval
        # shells forming open geometric eye-cartouches, woven by a quadrature ribbon.
        petals = rng.choice((6, 8))
        rot = rng.uniform(0.0, math.pi / petals)
        outer = sample_wave_ring(0.83, 0.16, petals, rot, steps)
        inner = sample_wave_ring(0.55, 0.16, petals, rot + math.pi, steps)
        weave = sample_wave_ring(0.69, 0.21, petals, rot + math.pi * 0.5, steps)
        core = sample_wave_ring(0.24, 0.04, petals // 2, rot, steps // 2)
        strokes.append((1, outer))
        strokes.append((1, inner))
        strokes.append((2, weave))
        strokes.append((2, core))
    elif variant == 'lissajous_2_5':
        # Wide 2:5 harmonic ribbon spanning the full 2:1 bed + phase-shifted accent twin
        phi_x = rng.uniform(0.45, 0.95)
        pts1: list[Point] = []
        pts2: list[Point] = []
        for i in range(steps + 1):
            t = math.tau * i / steps
            pts1.append((cx + rx * math.sin(2.0 * t + phi_x), cy + ry * math.sin(5.0 * t)))
            pts2.append((
                cx + rx * 0.80 * math.sin(2.0 * t + phi_x + 0.55),
                cy + ry * 0.80 * math.sin(5.0 * t + 0.34),
            ))
        strokes.append((1, pts1))
        strokes.append((2, pts2))
    elif variant == 'lissajous_3_4':
        # Clean 3:4 currency harmonograph + complementary shifted ribbon
        phi_x = rng.uniform(0.35, 0.85)
        pts1 = []
        pts2 = []
        for i in range(steps + 1):
            t = math.tau * i / steps
            pts1.append((cx + rx * math.sin(3.0 * t + phi_x), cy + ry * math.sin(4.0 * t)))
            pts2.append((
                cx + rx * 0.78 * math.sin(3.0 * t + phi_x + 0.62),
                cy + ry * 0.78 * math.sin(4.0 * t + 0.38),
            ))
        strokes.append((1, pts1))
        strokes.append((2, pts2))
    else:
        # Horizontal banknote figure-8 / braided guilloché ribbon (2:3 + nested 1:2 wave)
        phi = rng.uniform(0.25, 0.65)
        pts1 = []
        pts1b = []
        pts2 = []
        for i in range(steps + 1):
            t = math.tau * i / steps
            pts1.append((cx + rx * math.sin(2.0 * t + phi), cy + ry * math.sin(3.0 * t)))
            pts1b.append((
                cx + rx * 0.84 * math.sin(2.0 * t + phi + 0.42),
                cy + ry * 0.84 * math.sin(3.0 * t + 0.28),
            ))
            pts2.append((
                cx + rx * 0.94 * math.cos(t),
                cy + ry * 0.68 * math.sin(2.0 * t + phi * 0.5),
            ))
        strokes.append((1, pts1))
        strokes.append((1, pts1b))
        strokes.append((2, pts2))

    # Decimate densely sampled parametric curves to clean ~0.9px chords
    cleaned: list[Stroke] = []
    for layer, pts in strokes:
        out: list[Point] = [pts[0]]
        for pt in pts[1:-1]:
            if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) >= 0.9:
                out.append(pt)
        out.append(pts[-1])
        cleaned.append((layer, out))
    return cleaned


def _generate_molnar(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
) -> list[Stroke]:
    """Program 6: Vera Molnár progressive order-to-disorder angled hatch / chevron field."""
    pw = max(6, x1 - x0)
    ph = max(6, y1 - y0)

    style = rng.choice(('interruptions', 'chevrons'))
    strokes: list[Stroke] = []

    if style == 'interruptions':
        # Homage to Vera Molnár's "Interruptions" (1968–69): crisp parallel diagonal
        # hatches on the left smoothly devolving into angular turbulence on the right.
        cols = 11 if pw >= 44 else max(4, pw // 5)
        rows = 5 if ph >= 20 else max(3, ph // 5)
        dx = (pw - 4.0) / max(1, cols - 1)
        dy = (ph - 4.0) / max(1, rows - 1)
        ox = x0 + 2.0
        oy = y0 + 2.0

        base_angle = rng.choice((math.radians(64.0), math.radians(116.0), math.radians(82.0)))
        half_len = max(1.3, min(dx, dy) * 0.44)

        # Pick 1-2 small negative-space "interruption" omissions on the right half
        void_cx = rng.uniform(0.55, 0.85)
        void_cy = rng.uniform(0.25, 0.75)

        accent_specs: list[tuple[float, float, float]] = []

        # Order column-by-column left->right so the viewer watches order become chaos!
        for c in range(cols):
            u = c / max(1, cols - 1)
            chaos = u**1.55
            rows_iter = range(rows) if c % 2 == 0 else range(rows - 1, -1, -1)
            for r in rows_iter:
                v = r / max(1, rows - 1)
                # Subtle Molnár interruption gap
                if cols >= 8 and math.hypot(u - void_cx, (v - void_cy) * 0.75) < 0.13:
                    continue

                angle = base_angle + rng.uniform(-1.32, 1.32) * chaos
                jx = rng.uniform(-1.15, 1.15) * chaos * (dx / 5.0)
                jy = rng.uniform(-1.05, 1.05) * chaos * (dy / 5.0)
                gx = max(float(x0 + 1), min(float(x1 - 1), ox + c * dx + jx))
                gy = max(float(y0 + 1), min(float(y1 - 1), oy + r * dy + jy))

                ca = math.cos(angle) * half_len
                sa = math.sin(angle) * half_len
                strokes.append((1, [(gx - ca, gy - sa), (gx + ca, gy + sa)]))

                # Keep leftmost columns pure & disciplined; emerge accent counter-hatches
                # across the transition into progressive disorder on the middle-to-right.
                in_band = u >= 0.24 and abs((u - 0.36) - 0.52 * v) < 0.22
                if in_band or (u > 0.64 and rng.random() < 0.42):
                    accent_specs.append((gx, gy, angle + math.pi * 0.5 + rng.uniform(-0.22, 0.22) * chaos))

        # Layer 2: Crisp contrasting counter-hatches in Accent ink
        counter_len = half_len * 0.86
        for gx, gy, c_ang in accent_specs:
            ca = math.cos(c_ang) * counter_len
            sa = math.sin(c_ang) * counter_len
            strokes.append((2, [(gx - ca, gy - sa), (gx + ca, gy + sa)]))
    else:
        # Open angular chevron array: wide airy 7x4 grid of crisp open V-chevrons
        # transitioning from strict left-aligned chevrons to playful turbulence on the right,
        # with cleanly offset non-clumping Accent echo chevrons!
        cols = 7 if pw >= 44 else max(4, pw // 7)
        rows = 4 if ph >= 20 else max(2, ph // 6)
        dx = (pw - 6.0) / max(1, cols - 1)
        dy = (ph - 5.0) / max(1, rows - 1)
        ox = x0 + 3.0
        oy = y0 + 2.5
        arm = max(1.8, min(dx * 0.42, dy * 0.48))

        accent_chevrons: list[list[Point]] = []

        for c in range(cols):
            u = c / max(1, cols - 1)
            chaos = u**1.55
            rows_iter = range(rows) if c % 2 == 0 else range(rows - 1, -1, -1)
            for r in rows_iter:
                angle = rng.uniform(-1.30, 1.30) * chaos
                spread = math.radians(44.0 + rng.uniform(-10.0, 14.0) * chaos)
                jx = rng.uniform(-1.2, 1.2) * chaos * (dx / 7.5)
                jy = rng.uniform(-1.0, 1.0) * chaos * (dy / 6.5)
                gx = max(float(x0 + 2), min(float(x1 - 2), ox + c * dx + jx))
                gy = max(float(y0 + 2), min(float(y1 - 2), oy + r * dy + jy))

                tip_x = gx + math.cos(angle) * (arm * 0.45)
                tip_y = gy + math.sin(angle) * (arm * 0.45)
                p_top = (
                    tip_x - math.cos(angle - spread) * arm,
                    tip_y - math.sin(angle - spread) * arm,
                )
                p_bot = (
                    tip_x - math.cos(angle + spread) * arm,
                    tip_y - math.sin(angle + spread) * arm,
                )
                strokes.append((1, [p_top, (tip_x, tip_y), p_bot]))

                # Parallel offset echo chevron (>> rhythm) emerging from middle-to-right
                # shifted cleanly along the chevron axis so lines stay crisp & separate!
                if u >= 0.25 and ((c + r) % 2 == 0 or u > 0.72):
                    shift = 2.4 if pw >= 44 else 1.8
                    etx = tip_x + math.cos(angle) * shift
                    ety = tip_y + math.sin(angle) * shift
                    e_arm = arm * 0.90
                    ep1 = (
                        etx - math.cos(angle - spread) * e_arm,
                        ety - math.sin(angle - spread) * e_arm,
                    )
                    ep2 = (
                        etx - math.cos(angle + spread) * e_arm,
                        ety - math.sin(angle + spread) * e_arm,
                    )
                    accent_chevrons.append([ep1, (etx, ety), ep2])

        for pts in accent_chevrons:
            strokes.append((2, pts))

    return strokes


class PenPlotter(Screensaver):
    """Mechanical X-Y pen plotter drawing algorithmic geometric art stroke by stroke."""

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        plot_speed = Config.get('screensavers.configs.pen_plotter.plot_speed', 1.0)
        self._plot_speed: float = 1.0 if plot_speed is None else max(0.2, float(plot_speed))
        hold_duration = Config.get('screensavers.configs.pen_plotter.hold_duration', 5.0)
        self._hold_duration: float = 5.0 if hold_duration is None else max(0.5, float(hold_duration))

    @classmethod
    def get_id(cls) -> str:
        return 'pen_plotter'

    @classmethod
    def get_name(cls) -> str:
        return 'Pen Plotter'

    @classmethod
    def get_description(cls) -> str:
        return 'Mechanical X-Y pen plotter drawing algorithmic geometric art stroke by stroke.'

    def _setup(self) -> None:
        w, h = self._width, self._height
        self._rng = random.Random()

        # Simulation timestep (fallback to 30 FPS when tick_sleep=0 in headless tests)
        self._dt: float = float(self._tick_sleep) if self._tick_sleep and self._tick_sleep > 0 else 0.033

        # Layout geometry: 64x32 primary (60x30 exact 2:1 archival card + left pen rack)
        if w >= 48:
            self._rack_x = 1
            self._home_x = 2
            self._card_x0 = 3
            self._card_x1 = w - 2
        else:
            self._rack_x = 0
            self._home_x = 1
            self._card_x0 = 2
            self._card_x1 = max(2, w - 1)

        self._card_y0 = 1 if h >= 12 else 0
        self._card_y1 = (h - 2) if h >= 12 else (h - 1)
        self._home_y = h // 2

        # Two pen rack dock slots along the left margin
        self._slot1_y = max(self._card_y0 + 1, int(round(h * 0.31)))
        self._slot2_y = min(self._card_y1 - 1, int(round(h * 0.69)))
        if self._slot2_y <= self._slot1_y:
            self._slot2_y = min(h - 1, self._slot1_y + 2)

        # Drawable art margin inside archival card stock
        margin_x = 3 if (self._card_x1 - self._card_x0) >= 40 else 2
        margin_y = 2 if (self._card_y1 - self._card_y0) >= 20 else 1
        self._art_x0 = min(self._card_x1, self._card_x0 + margin_x)
        self._art_x1 = max(self._art_x0, self._card_x1 - margin_x)
        self._art_y0 = min(self._card_y1, self._card_y0 + margin_y)
        self._art_y1 = max(self._art_y0, self._card_y1 - margin_y)

        # Preallocated buffers (zero per-frame heap churn)
        self._canvas_rgb: NDArray[np.uint8] = np.zeros((h, w, 3), dtype=np.uint8)
        self._frame_buf: NDArray[np.uint8] = np.zeros((h, w, 3), dtype=np.uint8)
        self._ink_p: NDArray[np.uint8] = np.zeros((h, w), dtype=np.uint8)
        self._ink_a: NDArray[np.uint8] = np.zeros((h, w), dtype=np.uint8)
        self._feed_old_card: NDArray[np.uint8] | None = None
        self._feed_new_card: NDArray[np.uint8] | None = None

        # Non-repeating shuffle bags for programs & archival card palettes
        self._program_bag: list[str] = []
        self._last_program: str | None = None
        self._palette_bag: list[int] = []
        self._last_palette_idx: int | None = None

        # Gantry kinematics & state machine
        self._pen_x: float = float(self._home_x)
        self._pen_y: float = float(self._home_y)
        self._pen_down: bool = False
        self._active_pen: int = 0  # 0=none, 1=primary, 2=accent
        self._state: str = 'PICKUP_PEN1'
        self._state_timer: float = 0.0
        self._swap_flash_slot: int = 0

        self._palette: ArchivalPalette = PALETTES[0]
        self._next_palette_idx: int = 0
        self._current_program: str = PROGRAMS[0]
        self._strokes: list[Stroke] = []
        self._stroke_idx: int = 0
        self._seg_idx: int = 0
        self._seg_pos: float = 0.0
        self._last_stamped_px: tuple[int, int] | None = None
        self._stroke_visited: set[tuple[int, int]] = set()
        self._edition_draw_speed: float = 22.0

        self._start_edition()

    def _next_from_bag(
        self,
        bag: list[str],
        items: tuple[str, ...],
        last_item: str | None,
    ) -> str:
        if not bag:
            bag.extend(items)
            self._rng.shuffle(bag)
            if last_item is not None and len(bag) > 1 and bag[-1] == last_item:
                bag[0], bag[-1] = bag[-1], bag[0]
        return bag.pop()

    def _next_palette_from_bag(self) -> int:
        if not self._palette_bag:
            self._palette_bag.extend(range(len(PALETTES)))
            self._rng.shuffle(self._palette_bag)
            if (
                self._last_palette_idx is not None
                and len(self._palette_bag) > 1
                and self._palette_bag[-1] == self._last_palette_idx
            ):
                self._palette_bag[0], self._palette_bag[-1] = (
                    self._palette_bag[-1],
                    self._palette_bag[0],
                )
        idx = self._palette_bag.pop()
        self._last_palette_idx = idx
        return idx

    def _paint_blank_bed(self, target: NDArray[np.uint8], palette: ArchivalPalette) -> None:
        """Render recessed plotter chassis, brushed rails, and fresh archival card stock."""
        w, h = self._width, self._height
        target[:, :] = _BED_DARK

        # Top & bottom brushed steel guide rails spanning card width
        if h >= 12:
            target[0, self._card_x0 : self._card_x1 + 1] = _RAIL_STEEL
            target[h - 1, self._card_x0 : self._card_x1 + 1] = _RAIL_STEEL

        # Fresh archival card stock with subtle crisp 1px paper-edge catchlight
        cx0, cx1 = self._card_x0, self._card_x1
        cy0, cy1 = self._card_y0, self._card_y1
        target[cy0 : cy1 + 1, cx0 : cx1 + 1] = palette.card_bg

        edge = (
            min(255, palette.card_bg[0] + 4),
            min(255, palette.card_bg[1] + 4),
            min(255, palette.card_bg[2] + 5),
        )
        target[cy0, cx0 : cx1 + 1] = edge
        target[cy1, cx0 : cx1 + 1] = edge
        target[cy0 : cy1 + 1, cx0] = edge
        target[cy0 : cy1 + 1, cx1] = edge

        # Dock clips along far-left chassis wall (64x32 layout)
        if w >= 48:
            target[self._slot1_y, 0] = _BRACKET_STEEL
            target[self._slot2_y, 0] = _BRACKET_STEEL

    def _build_program_strokes(self, program: str) -> list[Stroke]:
        ax0, ay0, ax1, ay1 = self._art_x0, self._art_y0, self._art_x1, self._art_y1
        if program == 'contours':
            strokes = _generate_contours(ax0, ay0, ax1, ay1, self._rng)
        elif program == 'flow_field':
            strokes = _generate_flow_field(ax0, ay0, ax1, ay1, self._rng)
        elif program == 'hitomezashi':
            strokes = _generate_hitomezashi(ax0, ay0, ax1, ay1, self._rng)
        elif program == 'hilbert':
            strokes = _generate_hilbert(ax0, ay0, ax1, ay1, self._rng)
        elif program == 'guilloche':
            strokes = _generate_guilloche(ax0, ay0, ax1, ay1, self._rng)
        else:
            strokes = _generate_molnar(ax0, ay0, ax1, ay1, self._rng)

        # Ensure Layer 1 strokes precede Layer 2 strokes cleanly for single two-pen swap
        layer1 = [s for s in strokes if s[0] == 1 and len(s[1]) >= 2]
        layer2 = [s for s in strokes if s[0] == 2 and len(s[1]) >= 2]
        ordered = layer1 + layer2
        if not ordered:
            ordered = [(1, [(float(ax0), float(ay0)), (float(ax1), float(ay1))])]
        return ordered

    def _start_edition(
        self,
        program_name: str | None = None,
        palette_idx: int | None = None,
    ) -> None:
        """Initialize a new algorithmic plotter edition on fresh archival card stock."""
        if program_name is None:
            program = self._next_from_bag(self._program_bag, PROGRAMS, self._last_program)
        else:
            program = program_name
        self._last_program = program
        self._current_program = program

        if palette_idx is None:
            p_idx = self._next_palette_from_bag()
        else:
            p_idx = palette_idx % len(PALETTES)
            self._last_palette_idx = p_idx
        self._palette = PALETTES[p_idx]

        # Clear persistent canvas and ink buffers
        self._ink_p.fill(0)
        self._ink_a.fill(0)
        self._paint_blank_bed(self._canvas_rgb, self._palette)

        self._strokes = self._build_program_strokes(program)
        self._stroke_idx = 0
        self._seg_idx = 0
        self._seg_pos = 0.0
        self._last_stamped_px = None
        self._stroke_visited.clear()

        # Pace total plotting duration cleanly into ~15-19s at plot_speed=1.0 (64x32)
        total_draw_px = sum(_stroke_length(pts) for _, pts in self._strokes)
        total_travel_px = 0.0
        px, py = float(self._home_x), float(self._slot1_y)
        for _, pts in self._strokes:
            total_travel_px += math.hypot(pts[0][0] - px, pts[0][1] - py)
            px, py = pts[-1]
        # Solve: total_draw_px / v + total_travel_px / (2.6 * v) = target_sec
        target_sec = 16.5 if self._width >= 48 else 11.0
        stroke_overhead = len(self._strokes) * 0.025
        eff_dist = total_draw_px + total_travel_px / 2.6
        base_v = eff_dist / max(4.0, target_sec - 1.6 - stroke_overhead)
        min_v = 14.0 if self._width >= 48 else 8.0
        max_v = 52.0 if self._width >= 48 else 26.0
        self._edition_draw_speed = max(min_v, min(max_v, base_v))

        # Begin by moving carriage from home to Pen 1 slot (or directly to Layer 2 if no L1)
        self._pen_down = False
        self._active_pen = 0
        self._swap_flash_slot = 0
        first_layer = self._strokes[0][0]
        self._state = 'PICKUP_PEN1' if first_layer == 1 else 'SWAP_TO_SLOT2'
        self._state_timer = 0.0

    def _stamp_pixel(self, ix: int, iy: int, layer: int) -> None:
        """Deposit crisp 1px ink with realistic fountain/gel overlap buildup."""
        if not (
            self._card_x0 <= ix <= self._card_x1 and self._card_y0 <= iy <= self._card_y1
        ):
            return
        if (ix, iy) in self._stroke_visited:
            return
        self._stroke_visited.add((ix, iy))

        if layer == 1:
            p_hits = min(2, int(self._ink_p[iy, ix]) + 1)
            self._ink_p[iy, ix] = p_hits
            a_hits = int(self._ink_a[iy, ix])
        else:
            a_hits = min(2, int(self._ink_a[iy, ix]) + 1)
            self._ink_a[iy, ix] = a_hits
            p_hits = int(self._ink_p[iy, ix])

        bg = self._palette.card_bg
        pr = self._palette.primary_ink
        ac = self._palette.accent_ink

        if p_hits > 0 and a_hits > 0:
            # Layered dual-ink intersection: accent overprints primary with luminous sheen
            r = min(255, int((0.28 * pr[0] + 0.72 * ac[0]) * 1.07))
            g = min(255, int((0.28 * pr[1] + 0.72 * ac[1]) * 1.07))
            b = min(255, int((0.28 * pr[2] + 0.72 * ac[2]) * 1.07))
        elif p_hits > 0:
            alpha = 0.86 if p_hits == 1 else 1.0
            inv = 1.0 - alpha
            r = int(bg[0] * inv + pr[0] * alpha)
            g = int(bg[1] * inv + pr[1] * alpha)
            b = int(bg[2] * inv + pr[2] * alpha)
        else:
            alpha = 0.90 if a_hits == 1 else 1.0
            inv = 1.0 - alpha
            r = int(bg[0] * inv + ac[0] * alpha)
            g = int(bg[1] * inv + ac[1] * alpha)
            b = int(bg[2] * inv + ac[2] * alpha)

        self._canvas_rgb[iy, ix, 0] = r
        self._canvas_rgb[iy, ix, 1] = g
        self._canvas_rgb[iy, ix, 2] = b

    def _stamp_line(self, x0: float, y0: float, x1: float, y1: float, layer: int) -> None:
        ix0, iy0 = int(round(x0)), int(round(y0))
        ix1, iy1 = int(round(x1)), int(round(y1))
        for px, py in _bresenham(ix0, iy0, ix1, iy1):
            if self._last_stamped_px != (px, py):
                self._stamp_pixel(px, py, layer)
                self._last_stamped_px = (px, py)

    def _move_toward(self, tx: float, ty: float, max_step: float) -> bool:
        """Advance carriage linearly toward (tx, ty); returns True upon arrival."""
        dx = tx - self._pen_x
        dy = ty - self._pen_y
        dist = math.hypot(dx, dy)
        if dist <= max_step or dist < 1e-6:
            self._pen_x = tx
            self._pen_y = ty
            return True
        scale = max_step / dist
        self._pen_x += dx * scale
        self._pen_y += dy * scale
        return False

    def _advance_kinematics(self, dt: float) -> None:
        draw_speed = self._edition_draw_speed * self._plot_speed
        travel_speed = draw_speed * 2.6
        rack_target_x = float(self._home_x)

        if self._state == 'PICKUP_PEN1':
            self._pen_down = False
            arrived = self._move_toward(rack_target_x, float(self._slot1_y), travel_speed * dt)
            if arrived:
                self._state = 'PICKUP_PEN1_FLASH'
                self._state_timer = 0.22
                self._swap_flash_slot = 1

        elif self._state == 'PICKUP_PEN1_FLASH':
            self._state_timer -= dt * self._plot_speed
            if self._state_timer <= 0.0:
                self._active_pen = 1
                self._swap_flash_slot = 0
                self._state = 'TRAVEL'

        elif self._state == 'TRAVEL':
            self._pen_down = False
            if self._stroke_idx >= len(self._strokes):
                self._state = 'DOCK_FINAL'
                return
            layer, pts = self._strokes[self._stroke_idx]
            if layer != self._active_pen:
                self._state = 'SWAP_TO_SLOT1' if self._active_pen == 1 else 'SWAP_TO_SLOT2'
                return
            sx, sy = pts[0]
            if self._move_toward(sx, sy, travel_speed * dt):
                self._pen_down = True
                self._seg_idx = 0
                self._seg_pos = 0.0
                self._last_stamped_px = None
                self._stroke_visited.clear()
                self._stamp_pixel(int(round(sx)), int(round(sy)), layer)
                self._last_stamped_px = (int(round(sx)), int(round(sy)))
                self._state = 'DRAW'

        elif self._state == 'DRAW':
            self._pen_down = True
            layer, pts = self._strokes[self._stroke_idx]
            budget = draw_speed * dt

            while budget > 1e-6 and self._seg_idx < len(pts) - 1:
                ax, ay = pts[self._seg_idx]
                bx, by = pts[self._seg_idx + 1]
                seg_len = math.hypot(bx - ax, by - ay)
                if seg_len < 1e-6:
                    self._seg_idx += 1
                    self._seg_pos = 0.0
                    continue

                prev_x, prev_y = self._pen_x, self._pen_y
                rem = seg_len - self._seg_pos
                if budget >= rem:
                    self._pen_x, self._pen_y = bx, by
                    self._stamp_line(prev_x, prev_y, bx, by, layer)
                    budget -= rem
                    self._seg_idx += 1
                    self._seg_pos = 0.0
                else:
                    self._seg_pos += budget
                    frac = self._seg_pos / seg_len
                    nx = ax + (bx - ax) * frac
                    ny = ay + (by - ay) * frac
                    self._pen_x, self._pen_y = nx, ny
                    self._stamp_line(prev_x, prev_y, nx, ny, layer)
                    budget = 0.0

            if self._seg_idx >= len(pts) - 1:
                self._pen_down = False
                self._stroke_idx += 1
                if self._stroke_idx >= len(self._strokes):
                    self._state = 'DOCK_FINAL'
                else:
                    next_layer = self._strokes[self._stroke_idx][0]
                    if next_layer != self._active_pen:
                        self._state = 'SWAP_TO_SLOT1'
                    else:
                        self._state = 'TRAVEL'

        elif self._state == 'SWAP_TO_SLOT1':
            self._pen_down = False
            if self._move_toward(rack_target_x, float(self._slot1_y), travel_speed * dt):
                self._state = 'SWAP_DOCK1'
                self._state_timer = 0.24
                self._swap_flash_slot = 1

        elif self._state == 'SWAP_DOCK1':
            self._state_timer -= dt * self._plot_speed
            if self._state_timer <= 0.0:
                self._active_pen = 0
                self._swap_flash_slot = 0
                self._state = 'SWAP_TO_SLOT2'

        elif self._state == 'SWAP_TO_SLOT2':
            self._pen_down = False
            if self._move_toward(rack_target_x, float(self._slot2_y), travel_speed * dt):
                self._state = 'SWAP_GRAB2'
                self._state_timer = 0.28
                self._swap_flash_slot = 2

        elif self._state == 'SWAP_GRAB2':
            self._state_timer -= dt * self._plot_speed
            if self._state_timer <= 0.0:
                self._active_pen = 2
                self._swap_flash_slot = 0
                self._state = 'TRAVEL'

        elif self._state == 'DOCK_FINAL':
            self._pen_down = False
            target_y = float(self._slot2_y if self._active_pen == 2 else self._slot1_y)
            if self._move_toward(rack_target_x, target_y, travel_speed * dt):
                self._swap_flash_slot = self._active_pen
                self._state = 'DOCK_FINAL_FLASH'
                self._state_timer = 0.20

        elif self._state == 'DOCK_FINAL_FLASH':
            self._state_timer -= dt * self._plot_speed
            if self._state_timer <= 0.0:
                self._active_pen = 0
                self._swap_flash_slot = 0
                self._state = 'PARK_HOME'

        elif self._state == 'PARK_HOME':
            self._pen_down = False
            if self._move_toward(float(self._home_x), float(self._home_y), travel_speed * dt):
                self._state = 'HOLD'
                self._state_timer = self._hold_duration

        elif self._state == 'HOLD':
            self._pen_down = False
            self._state_timer -= dt
            if self._state_timer <= 0.0:
                # Prepare smooth vertical paper feed to next archival stock palette
                self._next_palette_idx = self._next_palette_from_bag()
                cy0, cy1 = self._card_y0, self._card_y1
                cx0, cx1 = self._card_x0, self._card_x1
                self._feed_old_card = self._canvas_rgb[cy0 : cy1 + 1, cx0 : cx1 + 1].copy()
                temp_bed = np.zeros_like(self._canvas_rgb)
                self._paint_blank_bed(temp_bed, PALETTES[self._next_palette_idx])
                self._feed_new_card = temp_bed[cy0 : cy1 + 1, cx0 : cx1 + 1].copy()
                self._state = 'PAPER_FEED'
                self._state_timer = 0.0

        elif self._state == 'PAPER_FEED':
            self._pen_down = False
            feed_duration = 1.0
            self._state_timer += dt
            if self._state_timer >= feed_duration:
                self._feed_old_card = None
                self._feed_new_card = None
                self._start_edition(palette_idx=self._next_palette_idx)

    def _render_pen_rack(self, frame: NDArray[np.uint8], palette: ArchivalPalette) -> None:
        """Draw the compact 2-slot pen rack showing docked vs active pens."""
        rx = self._rack_x
        h = self._height
        slots = (
            (1, self._slot1_y, palette.primary_ink),
            (2, self._slot2_y, palette.accent_ink),
        )
        tall_cap = self._width >= 48 and h >= 20
        for slot_id, sy, ink in slots:
            is_flashing = self._swap_flash_slot == slot_id
            if is_flashing:
                frame[sy, rx] = _SWAP_FLASH
                if tall_cap:
                    if sy - 1 >= 1:
                        frame[sy - 1, rx] = ink
                    if sy + 1 < h - 1:
                        frame[sy + 1, rx] = ink
            elif self._active_pen != slot_id:
                # Pen is docked in the rack
                frame[sy, rx] = ink
                if tall_cap:
                    barrel = (int(ink[0] * 0.52), int(ink[1] * 0.52), int(ink[2] * 0.52))
                    if sy - 1 >= 1:
                        frame[sy - 1, rx] = barrel
                    if sy + 1 < h - 1:
                        frame[sy + 1, rx] = barrel
            else:
                # Pen currently loaded in carriage — show dark empty cradle
                frame[sy, rx] = _SLOT_EMPTY

    def _render_gantry(self, frame: NDArray[np.uint8]) -> None:
        """Composite the slender vertical steel gantry rail and 3x3 carriage head."""
        w, h = self._width, self._height
        gx = max(0, min(w - 1, int(round(self._pen_x))))
        gy = max(0, min(h - 1, int(round(self._pen_y))))
        parked = self._state in ('HOLD', 'PAPER_FEED')

        # 1) Slender vertical gantry bar blended delicately over the card
        rail_alpha = 0.14 if parked else 0.22
        y_top = 1 if h >= 12 else 0
        y_bot = (h - 1) if h >= 12 else h
        col = frame[y_top:y_bot, gx].astype(np.float32)
        col = col * (1.0 - rail_alpha) + _GANTRY_RAIL * rail_alpha
        frame[y_top:y_bot, gx] = np.clip(col, 0, 255).astype(np.uint8)

        # Top & bottom rail runner blocks anchoring the gantry to the plotter rails
        if h >= 12:
            for ry in (0, h - 1):
                if gx - 1 >= 0:
                    frame[ry, gx - 1] = _RUNNER_EDGE
                frame[ry, gx] = _RUNNER_CORE if not parked else _RUNNER_EDGE
                if gx + 1 < w:
                    frame[ry, gx + 1] = _RUNNER_EDGE

        # 2) Compact 3x3 metallic carriage head centered at (gx, gy)
        if parked:
            # Quiet parked carriage along the left home rail (card 100% unobstructed)
            for dy in (-1, 0, 1):
                ny = gy + dy
                if 0 <= ny < h:
                    frame[ny, gx] = (72, 78, 92) if dy != 0 else (112, 120, 136)
            return

        # Active carriage corners & cardinal actuator housing
        for dy in (-1, 0, 1):
            ny = gy + dy
            if not (0 <= ny < h):
                continue
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = gx + dx
                if not (0 <= nx < w):
                    continue
                is_diag = dx != 0 and dy != 0
                alpha = 0.36 if is_diag else 0.70
                target_col = _CARRIAGE_CORNER if is_diag else _CARRIAGE_SIDE
                # Subtle pen-cartridge color indicator on upper carriage shoulder
                if dx == 0 and dy == -1 and self._active_pen in (1, 2):
                    ink = (
                        self._palette.primary_ink
                        if self._active_pen == 1
                        else self._palette.accent_ink
                    )
                    target_col = np.array(
                        [
                            0.55 * _CARRIAGE_SIDE[0] + 0.45 * ink[0],
                            0.55 * _CARRIAGE_SIDE[1] + 0.45 * ink[1],
                            0.55 * _CARRIAGE_SIDE[2] + 0.45 * ink[2],
                        ],
                        dtype=np.float32,
                    )
                cur = frame[ny, nx].astype(np.float32)
                blended = cur * (1.0 - alpha) + target_col * alpha
                frame[ny, nx] = np.clip(blended, 0, 255).astype(np.uint8)

        # Exact pen nib at (gx, gy)
        if self._swap_flash_slot != 0:
            frame[gy, gx] = _SWAP_FLASH
        elif self._pen_down:
            ink = (
                self._palette.primary_ink
                if self._active_pen == 1
                else self._palette.accent_ink
            )
            nib = (
                min(255, int(0.80 * _NIB_DOWN[0] + 0.20 * ink[0])),
                min(255, int(0.80 * _NIB_DOWN[1] + 0.20 * ink[1])),
                min(255, int(0.80 * _NIB_DOWN[2] + 0.20 * ink[2])),
            )
            frame[gy, gx] = nib
        else:
            frame[gy, gx] = _NIB_UP

    def _compose_paper_feed(self, frame: NDArray[np.uint8]) -> None:
        """Render smooth eased vertical paper feed sliding old sheet out and fresh sheet in."""
        if self._feed_old_card is None or self._feed_new_card is None:
            return
        cy0, cy1 = self._card_y0, self._card_y1
        cx0, cx1 = self._card_x0, self._card_x1
        card_h = cy1 - cy0 + 1
        gap = 2
        total_shift = card_h + gap

        t = max(0.0, min(1.0, self._state_timer / 1.0))
        # Smoothstep ease-in-out
        eased = t * t * (3.0 - 2.0 * t)
        shift = int(round(eased * total_shift))

        # Dark platen under the moving sheet + subtle roller grip marks
        frame[cy0 : cy1 + 1, cx0 : cx1 + 1] = (3, 3, 5)
        if card_h >= 10:
            roller_y = cy0 + card_h // 2
            frame[roller_y, cx0 + 4 : cx1 - 3 : 8] = (18, 20, 26)

        # Old completed card sliding downward out of the bed
        if shift < card_h:
            visible = card_h - shift
            frame[cy0 + shift : cy1 + 1, cx0 : cx1 + 1] = self._feed_old_card[:visible, :]

        # Fresh archival card feeding in from the top behind a crisp 2px platen gap
        new_rows = shift - gap
        if new_rows > 0:
            vis_new = min(card_h, new_rows)
            frame[cy0 : cy0 + vis_new, cx0 : cx1 + 1] = self._feed_new_card[
                card_h - vis_new :, :
            ]

    def _tick(self) -> None:
        self._advance_kinematics(self._dt)

        # Base frame from persistent canvas (fast 6KB copy)
        np.copyto(self._frame_buf, self._canvas_rgb)

        if self._state == 'PAPER_FEED':
            self._compose_paper_feed(self._frame_buf)
            active_palette = (
                PALETTES[self._next_palette_idx]
                if self._state_timer >= 0.5
                else self._palette
            )
            self._render_pen_rack(self._frame_buf, active_palette)
        else:
            self._render_pen_rack(self._frame_buf, self._palette)

        self._render_gantry(self._frame_buf)
        self._led_frame_player.play_frame(self._frame_buf)
