import math
import random
from collections import deque
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver


# Subterranean cell types
_CELL_SKY = 0
_CELL_DIRT = 1
_CELL_TUNNEL = 2
_CELL_BEDROCK = 3
_CELL_GEODE = 4
_CELL_FOSSIL = 5
_CELL_RELIC = 6

_INF_DIST = 30000


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _shift_rgb_hue(
    rgb: tuple[float, float, float],
    hue_shift: float,
    sat_scale: float = 1.0,
    val_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Rotate an RGB 0-255 color's hue smoothly for endless procedural strata."""
    if abs(hue_shift) < 1e-4 and abs(sat_scale - 1.0) < 1e-4 and abs(val_scale - 1.0) < 1e-4:
        return rgb
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    diff = mx - mn
    if diff < 1e-6:
        h = 0.0
    elif mx == r:
        h = (((g - b) / diff) % 6.0) / 6.0
    elif mx == g:
        h = (((b - r) / diff) + 2.0) / 6.0
    else:
        h = (((r - g) / diff) + 4.0) / 6.0
    s = 0.0 if mx < 1e-6 else diff / mx
    v = mx
    nr, ng, nb = hsv_to_rgb(
        (h + hue_shift) % 1.0,
        max(0.0, min(1.0, s * sat_scale)),
        max(0.0, min(1.0, v * val_scale)),
    )
    return (nr * 255.0, ng * 255.0, nb * 255.0)


def _lerp_rgb(
    c0: tuple[float, float, float],
    c1: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    u = max(0.0, min(1.0, t))
    inv = 1.0 - u
    return (
        c0[0] * inv + c1[0] * u,
        c0[1] * inv + c1[1] * u,
        c0[2] * inv + c1[2] * u,
    )


class _StratumWorld:
    """Self-contained subterranean stratum & living ant colony state."""

    def __init__(
        self,
        w: int,
        h: int,
        surface_y: int,
        biome_idx: int,
        biome: dict[str, Any],
        num_ants: int,
        dig_speed: float,
        rng: random.Random,
    ):
        self.w = w
        self.h = h
        self.surface_y = surface_y
        self.biome_idx = biome_idx
        self.biome = biome
        self.dig_speed = dig_speed
        self.rng = rng

        self.small = (w < 48) or (h < 24)
        self.entrance_x = max(4, min(w - 5, w // 2 + rng.randint(-2, 2)))
        self.bedrock_y = h - (2 if h >= 24 else 1)

        self.cell = np.full((h, w), _CELL_DIRT, dtype=np.uint8)
        self.cell[:surface_y, :] = _CELL_SKY
        self.cell[self.bedrock_y:, :] = _CELL_BEDROCK

        self.soil_base_rgb = np.zeros((h, w, 3), dtype=np.float64)
        self.root_mask = np.zeros((h, w), dtype=bool)
        self.magma_mask = np.zeros((h, w), dtype=bool)
        self.wetness = np.zeros((h, w), dtype=np.float64)
        self.tunnel_age = np.zeros((h, w), dtype=np.float32)
        self.rim_mask = np.zeros((h, w), dtype=bool)
        self.floor_mask = np.zeros((h, w), dtype=bool)

        self.mound_height = np.zeros(w, dtype=np.float64)
        self.mound_dirt_total = 0.0
        self.grass_var = np.array([rng.uniform(-0.14, 0.14) for _ in range(w)], dtype=np.float64)

        self.wildflowers: list[dict[str, Any]] = []
        self.surface_food: list[dict[str, Any]] = []
        self.geodes: list[dict[str, Any]] = []
        self.fossil: dict[str, Any] | None = None
        self.relic: dict[str, Any] | None = None
        self.mushrooms: list[dict[str, Any]] = []
        self.dust_particles: list[dict[str, Any]] = []
        self.chambers: list[tuple[int, int]] = []
        self.dig_tips: list[dict[str, Any]] = []

        self.food_vault: dict[str, Any] = {'cx': 0, 'cy': 0, 'cells': [], 'stash': []}
        self.fungus_garden: dict[str, Any] = {'cx': 0, 'cy': 0, 'cells': [], 'biomass': 0.55, 'nodes': []}
        self.queen: dict[str, Any] = {'cx': 0, 'cy': 0, 'phase': 0.0, 'eggs': []}

        self.ants: list[dict[str, Any]] = []
        self.nav_dirty = True
        self.dist_surface = np.full((h, w), _INF_DIST, dtype=np.int16)
        self.dist_vault = np.full((h, w), _INF_DIST, dtype=np.int16)
        self.dist_fungus = np.full((h, w), _INF_DIST, dtype=np.int16)
        self.dist_queen = np.full((h, w), _INF_DIST, dtype=np.int16)
        self.tip_dists: list[np.ndarray] = []

        self.age = 0.0
        self.dug_count = 0
        self.initial_dirt_count = 1
        self.next_food_drop = rng.uniform(1.8, 3.6)
        self.next_mushroom_check = rng.uniform(5.0, 8.0)

        # Build terrain texture, organic starter nest, treasures, flora, and colony
        self._build_soil_and_roots()
        self._build_mound_and_flora()
        self._carve_starter_nest()
        self._place_treasures()
        self._init_dig_tips()
        self.initial_dirt_count = max(1, int(np.count_nonzero(self.cell == _CELL_DIRT)))
        self._seed_surface_food()
        self._spawn_colony(num_ants)
        self.rebuild_navigation()

    def _build_soil_and_roots(self):
        """Vectorized stratified earth generation with wavy horizons, pebbles & roots."""
        w, h, sy = self.w, self.h, self.surface_y
        rng = self.rng
        np_rng = np.random.default_rng(rng.randint(1, 2**31 - 1))
        layers = [np.array(c, dtype=np.float64) for c in self.biome['soil_layers']]
        sub_h = max(1, h - sy)

        p1 = rng.uniform(0.0, 2.0 * math.pi)
        p2 = rng.uniform(0.0, 2.0 * math.pi)
        p3 = rng.uniform(0.0, 2.0 * math.pi)

        yy, xx = np.mgrid[sy:h, 0:w].astype(np.float64)
        wave_amp = 0.45 if self.small else 0.90
        wave = (
            1.35 * np.sin(xx * 0.15 + p1)
            + 0.75 * np.cos(xx * 0.31 + p2)
            + 0.45 * np.sin((xx + yy) * 0.21 + p3)
        ) * wave_amp

        # Slightly wavy bedrock top edge on hero display
        if not self.small:
            bed_bump = (np.sin(xx[0, :] * 0.24 + p2) > 0.35)
            self.cell[self.bedrock_y - 1, bed_bump] = _CELL_BEDROCK

        depth = np.clip((yy - sy + wave) / float(sub_h), 0.0, 0.999)
        sub_rgb = np.zeros((sub_h, w, 3), dtype=np.float64)

        # Distinct Terraria-like strata bands:
        # 0.00..0.24 Topsoil Loam -> 0.24..0.56 Ochre Clay -> 0.56..0.88 Umber Sandstone -> Bedrock
        m0 = depth < 0.26
        m1 = (depth >= 0.26) & (depth < 0.58)
        m2 = depth >= 0.58

        u0 = np.clip(depth / 0.26, 0.0, 1.0)[:, :, np.newaxis]
        u1 = np.clip((depth - 0.26) / 0.32, 0.0, 1.0)[:, :, np.newaxis]
        u2 = np.clip((depth - 0.58) / 0.34, 0.0, 1.0)[:, :, np.newaxis]

        band0 = layers[0] * (1.0 - u0 * 0.35) + layers[1] * (u0 * 0.35)
        band1 = layers[1] * (1.0 - u1 * 0.25) + layers[2] * (u1 * 0.25)
        band2 = layers[2] * (1.0 - u2 * 0.32) + layers[3] * (u2 * 0.32)

        sub_rgb[m0] = band0[m0]
        sub_rgb[m1] = band1[m1]
        sub_rgb[m2] = band2[m2]

        # Override bedrock cells cleanly
        bed_mask = (self.cell[sy:h, :] == _CELL_BEDROCK)
        sub_rgb[bed_mask] = layers[3]

        # Subtle sedimentary banding & granular pixel-art texture
        grain = np_rng.uniform(0.90, 1.10, size=(sub_h, w, 1))
        sub_rgb *= grain

        # Sedimentary striations in deep sandstone
        sand_rows = (yy > sy + sub_h * 0.54) & (~bed_mask) & ((yy.astype(np.int32) % 3) == 0)
        sub_rgb[sand_rows] *= 0.89

        # Tiny scattered pebbles in clay/sandstone
        peb_mask = (np_rng.random((sub_h, w)) < 0.05) & (yy > sy + 1) & (~bed_mask)
        if np.any(peb_mask):
            peb_col = np.array(self.biome['pebble'], dtype=np.float64)
            sub_rgb[peb_mask] = sub_rgb[peb_mask] * 0.42 + peb_col * 0.58

        # Organic glowing magma fissures in volcanic obsidian bedrock
        if self.biome['kind'] == 'volcanic':
            fissure_field = (
                np.sin(xx * 0.37 + p1)
                + 0.72 * np.cos(xx * 0.83 + yy * 1.45 + p2)
                + 0.55 * np.sin((xx - yy) * 0.62 + p3)
            )
            self.magma_mask[sy:h, :] = bed_mask & (fissure_field > 1.38)

        self.soil_base_rgb[sy:h, :, :] = sub_rgb

        # Root tendrils reaching down from the grass crust into upper topsoil
        num_roots = 8 if not self.small else 3
        root_col = self.biome['root']
        for _ in range(num_roots):
            rx = rng.randint(2, w - 3)
            if abs(rx - self.entrance_x) <= 4:
                continue
            rlen = rng.randint(3, 6) if not self.small else rng.randint(2, 3)
            ry = sy + 1
            for step in range(rlen):
                if ry >= self.bedrock_y - 1:
                    break
                if 0 <= rx < w:
                    self.root_mask[ry, rx] = True
                    fade = 1.0 - step / max(1.0, float(rlen + 1))
                    mix = 0.62 * fade + 0.22
                    self.soil_base_rgb[ry, rx, 0] = self.soil_base_rgb[ry, rx, 0] * (1.0 - mix) + root_col[0] * mix
                    self.soil_base_rgb[ry, rx, 1] = self.soil_base_rgb[ry, rx, 1] * (1.0 - mix) + root_col[1] * mix
                    self.soil_base_rgb[ry, rx, 2] = self.soil_base_rgb[ry, rx, 2] * (1.0 - mix) + root_col[2] * mix
                ry += 1
                if rng.random() < 0.45:
                    rx = max(1, min(w - 2, rx + rng.choice([-1, 1])))

    def _build_mound_and_flora(self):
        w = self.w
        rng = self.rng
        ex = self.entrance_x

        # Pointed sandy anthill shoulders flanking the entrance doorway
        span = 3 if not self.small else 2
        for dx in range(-span, span + 1):
            x = ex + dx
            if 0 <= x < w and dx != 0:
                d = abs(dx)
                if not self.small:
                    base_h = 1.25 if d == 1 else (0.72 if d == 2 else 0.30)
                else:
                    base_h = 0.80 if d == 1 else 0.30
                self.mound_height[x] = base_h

        # Swaying wildflowers along the grass crust (avoiding anthill)
        flower_pal = self.biome['flowers']
        step = 8 if not self.small else 7
        for fx in range(3, w - 3, step):
            x = max(1, min(w - 2, fx + rng.randint(-2, 2)))
            if abs(x - ex) <= span + 2:
                continue
            self.wildflowers.append({
                'x': x,
                'color': rng.choice(flower_pal),
                'phase': rng.uniform(0.0, 2.0 * math.pi),
                'speed': rng.uniform(1.6, 2.8),
                'height': 2 if (not self.small and rng.random() < 0.42) else 1,
                'growth': 1.0,
                'is_sprout': False,
            })

    def _carve_cell(self, x: int, y: int, age: float = 12.0):
        if 0 < x < self.w - 1 and self.surface_y <= y < self.bedrock_y:
            if self.cell[y, x] == _CELL_DIRT:
                self.cell[y, x] = _CELL_TUNNEL
                self.tunnel_age[y, x] = age

    def _carve_oval(self, cx: int, cy: int, rx: float, ry: float, age: float = 14.0) -> list[tuple[int, int]]:
        carved: list[tuple[int, int]] = []
        x0 = max(1, int(math.floor(cx - rx)))
        x1 = min(self.w - 2, int(math.ceil(cx + rx)))
        y0 = max(self.surface_y + 1, int(math.floor(cy - ry)))
        y1 = min(self.bedrock_y - 1, int(math.ceil(cy + ry)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                nd = ((x - cx) / max(0.5, rx)) ** 2 + ((y - cy) / max(0.5, ry)) ** 2
                if nd <= 1.05:
                    self._carve_cell(x, y, age)
                    if self.cell[y, x] == _CELL_TUNNEL:
                        carved.append((x, y))
        return carved

    def _carve_curved_path(self, x0: int, y0: int, x1: int, y1: int, bow_x: float = 0.0, bow_y: float = 0.0):
        """Carve a graceful quadratic-curved 1px gallery connecting two points."""
        mx = (x0 + x1) * 0.5 + bow_x
        my = (y0 + y1) * 0.5 + bow_y
        steps = max(8, int(math.hypot(x1 - x0, y1 - y0) * 2.4))
        prev_x, prev_y = x0, y0
        self._carve_cell(prev_x, prev_y)
        for i in range(1, steps + 1):
            t = i / float(steps)
            inv = 1.0 - t
            fx = inv * inv * x0 + 2.0 * inv * t * mx + t * t * x1
            fy = inv * inv * y0 + 2.0 * inv * t * my + t * t * y1
            nx = max(1, min(self.w - 2, int(round(fx))))
            ny = max(self.surface_y, min(self.bedrock_y - 1, int(round(fy))))
            # Ensure 4-connectivity so ants can always walk through!
            if nx != prev_x and ny != prev_y:
                self._carve_cell(nx, prev_y)
            self._carve_cell(nx, ny)
            prev_x, prev_y = nx, ny

    def _carve_starter_nest(self):
        """Pre-seed an organic, asymmetrical starter nest with rich galleries."""
        w, h, sy = self.w, self.h, self.surface_y
        ex = self.entrance_x
        rng = self.rng

        self.cell[sy, ex] = _CELL_TUNNEL
        self.tunnel_age[sy, ex] = 20.0

        self._spur_ends: list[tuple[int, int, float, float]] = []

        if self.small:
            hub_y = min(self.bedrock_y - 4, sy + 3)
            self._carve_curved_path(ex, sy, ex, hub_y, bow_x=rng.choice([-1.2, 1.2]))

            v_cx = max(5, int(w * 0.26))
            v_cy = min(self.bedrock_y - 3, sy + 4)
            f_cx = min(w - 6, int(w * 0.74))
            f_cy = min(self.bedrock_y - 3, sy + 5)
            q_cx = ex
            q_cy = min(self.bedrock_y - 2, h - 4)

            v_cells = self._carve_oval(v_cx, v_cy, 1.8, 1.1)
            f_cells = self._carve_oval(f_cx, f_cy, 1.8, 1.1)
            q_cells = self._carve_oval(q_cx, q_cy, 2.6, 1.3)

            self._carve_curved_path(ex, hub_y, v_cx, v_cy, bow_y=-0.8)
            self._carve_curved_path(ex, hub_y, f_cx, f_cy, bow_y=0.6)
            self._carve_curved_path(ex, hub_y, q_cx, q_cy, bow_x=rng.choice([-1.5, 1.5]))

            sp1 = (max(3, v_cx - 3), min(self.bedrock_y - 2, v_cy + 1))
            sp2 = (min(w - 4, f_cx + 3), min(self.bedrock_y - 2, f_cy + 1))
            self._carve_curved_path(v_cx - 1, v_cy, sp1[0], sp1[1])
            self._carve_curved_path(f_cx + 1, f_cy, sp2[0], sp2[1])
            self._spur_ends = [
                (sp1[0], sp1[1], -1.0, 0.4),
                (sp2[0], sp2[1], 1.0, 0.4),
                (q_cx - 2, q_cy, -0.8, 0.2),
            ]
        else:
            # Asymmetrical organic curves for hero 64x32!
            hub_x = ex + rng.choice([-2, -1, 1, 2])
            hub_y = sy + max(5, int((h - sy) * 0.26))  # ~12-13
            self._carve_curved_path(ex, sy, hub_x, hub_y, bow_x=rng.uniform(-2.2, 2.2))

            # Food Vault chamber (upper-left, higher up)
            v_cx = max(11, int(w * rng.uniform(0.26, 0.32)))
            v_cy = sy + max(5, int((h - sy) * rng.uniform(0.22, 0.28)))
            v_cells = self._carve_oval(v_cx, v_cy, 3.3, 1.65)
            self._carve_curved_path(hub_x, hub_y - 2, v_cx + 3, v_cy, bow_y=-1.4)

            # Fungus Garden chamber (mid-right, slightly deeper for natural asymmetry!)
            f_cx = min(w - 12, int(w * rng.uniform(0.68, 0.74)))
            f_cy = sy + max(7, int((h - sy) * rng.uniform(0.30, 0.38)))
            f_cells = self._carve_oval(f_cx, f_cy, 3.4, 1.75)
            self._carve_curved_path(hub_x, hub_y, f_cx - 3, f_cy, bow_y=1.2)

            # Deep Royal Queen Chamber & Nursery (slightly offset, wide vaulted cavern!)
            q_cx = max(18, min(w - 18, ex + rng.randint(-4, 3)))
            q_cy = min(self.bedrock_y - 4, sy + int((h - sy) * 0.67))
            q_cells = self._carve_oval(q_cx, q_cy, 4.9, 2.15)
            self._carve_curved_path(hub_x, hub_y, q_cx, q_cy - 1, bow_x=rng.choice([-3.4, 3.4]))

            # 4 sweeping starter spurs pointing toward the 4 quadrants so diggers fan out immediately!
            sp_ul = (max(8, v_cx - 6), min(self.bedrock_y - 5, v_cy + 2))
            sp_ur = (min(w - 9, f_cx + 6), min(self.bedrock_y - 5, f_cy + 1))
            sp_dl = (max(10, q_cx - 9), min(self.bedrock_y - 3, q_cy + 1))
            sp_dr = (min(w - 11, q_cx + 9), min(self.bedrock_y - 3, q_cy))
            self._carve_curved_path(v_cx - 3, v_cy, sp_ul[0], sp_ul[1], bow_y=1.2)
            self._carve_curved_path(f_cx + 3, f_cy, sp_ur[0], sp_ur[1], bow_y=-1.0)
            self._carve_curved_path(q_cx - 4, q_cy, sp_dl[0], sp_dl[1], bow_y=-1.2)
            self._carve_curved_path(q_cx + 4, q_cy, sp_dr[0], sp_dr[1], bow_y=1.1)

            self._spur_ends = [
                (sp_ul[0], sp_ul[1], -0.85, 0.50),
                (sp_ur[0], sp_ur[1], 0.85, 0.50),
                (sp_dl[0], sp_dl[1], -0.80, 0.35),
                (sp_dr[0], sp_dr[1], 0.80, 0.35),
                (v_cx, max(sy + 2, v_cy - 2), -0.60, -0.35),
                (f_cx, max(sy + 2, f_cy - 2), 0.60, -0.35),
            ]

        self.chambers = [(v_cx, v_cy), (f_cx, f_cy), (q_cx, q_cy)]

        # Initialize Food Vault with starter golden seeds & berry pile on floor
        v_floor_y = max((p[1] for p in v_cells), default=v_cy)
        v_floor = sorted([c for c in v_cells if c[1] == v_floor_y], key=lambda p: abs(p[0] - v_cx))
        seed_colors = [(255, 224, 68), (255, 196, 52), (255, 86, 106), (255, 238, 142)]
        stash: list[tuple[int, int, tuple[float, float, float]]] = []
        for idx, pos in enumerate(v_floor[: (4 if not self.small else 2)]):
            stash.append((pos[0], pos[1], seed_colors[idx % len(seed_colors)]))
        if not self.small and v_floor:
            stash.append((v_floor[0][0], v_floor[0][1] - 1, (255, 236, 98)))
        self.food_vault = {'cx': v_cx, 'cy': v_cy, 'cells': v_cells, 'stash': stash}

        # Initialize Cultivated Fungus Garden with glowing emerald-cyan coral nodes
        f_floor_y = max((p[1] for p in f_cells), default=f_cy)
        f_nodes: list[dict[str, Any]] = []
        for x, y in f_cells:
            if y == f_floor_y and abs(x - f_cx) <= (2 if not self.small else 1):
                f_nodes.append({'x': x, 'y': y, 'phase': rng.uniform(0.0, 6.28), 'tier': 0})
            elif not self.small and y == f_floor_y - 1 and abs(x - f_cx) <= 1:
                f_nodes.append({'x': x, 'y': y, 'phase': rng.uniform(0.0, 6.28), 'tier': 1})
        self.fungus_garden = {'cx': f_cx, 'cy': f_cy, 'cells': f_cells, 'biomass': 0.55, 'nodes': f_nodes}

        # Initialize Queen & pulsing pearlescent nursery eggs
        q_floor_y = max((p[1] for p in q_cells), default=q_cy)
        eggs: list[dict[str, Any]] = []
        egg_offsets = [(-2, 0), (-1, 0)] if self.small else [(-4, 0), (-3, 0), (-3, -1), (-2, 0), (-2, -1)]
        for dx, dy in egg_offsets:
            ex_p, ey_p = q_cx + dx, q_floor_y + dy
            if 0 < ex_p < w - 1 and sy < ey_p < self.bedrock_y and self.cell[ey_p, ex_p] == _CELL_TUNNEL:
                eggs.append({'x': ex_p, 'y': ey_p, 'phase': rng.uniform(0.0, 6.28)})
        self.queen = {
            'cx': q_cx + (1 if not self.small else 0),
            'cy': q_floor_y,
            'phase': rng.uniform(0.0, 6.28),
            'eggs': eggs,
        }

    def _can_place_treasure(self, offsets: list[tuple[int, int]], cx: int, cy: int) -> bool:
        for dx, dy in offsets:
            x, y = cx + dx, cy + dy
            if x < 2 or x >= self.w - 2 or y < self.surface_y + 3 or y >= self.bedrock_y - 1:
                return False
            if self.cell[y, x] != _CELL_DIRT:
                return False
            for ny in range(y - 1, y + 2):
                for nx in range(x - 1, x + 2):
                    if 0 <= nx < self.w and 0 <= ny < self.h:
                        if self.cell[ny, nx] in (_CELL_GEODE, _CELL_FOSSIL, _CELL_RELIC):
                            return False
        return True

    def _place_treasures(self):
        """Hide sparkling geodes, a pale fossil, and buried gold coins in the soil."""
        w, h, sy = self.w, self.h, self.surface_y
        rng = self.rng
        geode_pals = self.biome['geodes']

        if self.small:
            g_shape = [(0, 0), (1, 0), (0, 1)]
            for cx, cy in [(3, h - 6), (4, h - 5), (5, h - 6)]:
                if self._can_place_treasure(g_shape, cx, cy):
                    cells = []
                    for i, (dx, dy) in enumerate(g_shape):
                        self.cell[cy + dy, cx + dx] = _CELL_GEODE
                        cells.append((cx + dx, cy + dy, i == 0))
                    main_c, hi_c, glow_c = geode_pals[0]
                    self.geodes.append({
                        'cx': cx, 'cy': cy, 'cells': cells,
                        'main': main_c, 'hi': hi_c, 'glow': glow_c,
                        'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                    })
                    break
            r_shape = [(0, 0), (1, 0)]
            for cx, cy in [(w - 5, h - 5), (w - 6, h - 4), (w - 5, h - 4)]:
                if self._can_place_treasure(r_shape, cx, cy):
                    cells = []
                    for i, (dx, dy) in enumerate(r_shape):
                        self.cell[cy + dy, cx + dx] = _CELL_RELIC
                        cells.append((cx + dx, cy + dy, i == 0))
                    self.relic = {
                        'cx': cx, 'cy': cy, 'cells': cells,
                        'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                    }
                    break
            return

        # Hero 64x32+ treasures — placed in exciting outer/deep zones so diggers discover them progressively!
        # 1) Left Crystal Geode (Amethyst / primary)
        g1_shape = [(0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (2, 0), (0, 1)]
        g1_candidates = [
            (rng.randint(5, 9), sy + int((h - sy) * rng.uniform(0.42, 0.56)))
            for _ in range(18)
        ] + [(6, sy + 12), (7, sy + 13), (8, sy + 11)]
        for cx, cy in g1_candidates:
            if self._can_place_treasure(g1_shape, cx, cy):
                cells = []
                for idx, (dx, dy) in enumerate(g1_shape):
                    self.cell[cy + dy, cx + dx] = _CELL_GEODE
                    cells.append((cx + dx, cy + dy, idx in (1, 3)))
                main_c, hi_c, glow_c = geode_pals[0]
                self.geodes.append({
                    'cx': cx, 'cy': cy, 'cells': cells,
                    'main': main_c, 'hi': hi_c, 'glow': glow_c,
                    'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                })
                break

        # 2) Right Crystal Geode (Emerald / secondary)
        g2_shape = [(-1, -1), (0, -1), (-1, 0), (0, 0), (1, 0), (0, 1), (1, 1)]
        g2_candidates = [
            (w - rng.randint(6, 10), sy + int((h - sy) * rng.uniform(0.44, 0.60)))
            for _ in range(18)
        ] + [(w - 7, sy + 13), (w - 8, sy + 14), (w - 6, sy + 12)]
        for cx, cy in g2_candidates:
            if self._can_place_treasure(g2_shape, cx, cy):
                cells = []
                for idx, (dx, dy) in enumerate(g2_shape):
                    self.cell[cy + dy, cx + dx] = _CELL_GEODE
                    cells.append((cx + dx, cy + dy, idx in (0, 4)))
                main_c, hi_c, glow_c = geode_pals[1]
                self.geodes.append({
                    'cx': cx, 'cy': cy, 'cells': cells,
                    'main': main_c, 'hi': hi_c, 'glow': glow_c,
                    'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                })
                break

        # 3) Deep Pale Fossil (alternating spiral ammonite & tiny dinosaur skeleton!)
        if self.biome_idx % 2 == 0:
            f_shape = [
                (-1, -1), (0, -1), (1, -1),
                (-2, 0), (2, 0),
                (-2, 1), (0, 1), (1, 1),
                (-1, 2), (0, 2),
            ]
            hi_indices = {0, 1, 6, 7}
        else:
            f_shape = [
                (-2, -1), (-1, -1), (1, -1), (3, -1),
                (-1, 0), (0, 0), (1, 0), (2, 0), (3, 0),
                (0, 1), (2, 1),
            ]
            hi_indices = {0, 1, 5, 7}

        f_candidates = [
            (rng.randint(10, 18), self.bedrock_y - rng.randint(4, 5))
            for _ in range(18)
        ] + [(13, self.bedrock_y - 4), (15, self.bedrock_y - 4), (11, self.bedrock_y - 5)]
        for cx, cy in f_candidates:
            if self._can_place_treasure(f_shape, cx, cy):
                cells = []
                for idx, (dx, dy) in enumerate(f_shape):
                    self.cell[cy + dy, cx + dx] = _CELL_FOSSIL
                    cells.append((cx + dx, cy + dy, idx in hi_indices))
                self.fossil = {
                    'cx': cx, 'cy': cy, 'cells': cells,
                    'discovered': False, 'reveal': 0.0,
                }
                break

        # 4) Buried Gold Coins / Ancient Relic (deep right-center)
        r_shape = [(0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (2, 0)]
        r_candidates = [
            (w - rng.randint(13, 20), self.bedrock_y - rng.randint(4, 5))
            for _ in range(18)
        ] + [(w - 16, self.bedrock_y - 4), (w - 14, self.bedrock_y - 4)]
        for cx, cy in r_candidates:
            if self._can_place_treasure(r_shape, cx, cy):
                cells = []
                for idx, (dx, dy) in enumerate(r_shape):
                    self.cell[cy + dy, cx + dx] = _CELL_RELIC
                    cells.append((cx + dx, cy + dy, idx in (1, 3)))
                self.relic = {
                    'cx': cx, 'cy': cy, 'cells': cells,
                    'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                }
                break

    def _init_dig_tips(self):
        """Seed active outward digging expedition fronts across all quadrants."""
        self.dig_tips = []
        # Assign each starter spur an explicit nearby treasure target so every wonder gets breached!
        treasure_list: list[tuple[int, int]] = []
        for g in self.geodes:
            treasure_list.append((g['cx'], g['cy']))
        if self.fossil is not None:
            treasure_list.append((self.fossil['cx'], self.fossil['cy']))
        if self.relic is not None:
            treasure_list.append((self.relic['cx'], self.relic['cy']))

        for sx, sy_p, hx, hy in self._spur_ends:
            # Find nearest valid tunnel cell if exact spur end wasn't carved
            tx, ty = sx, sy_p
            if self.cell[ty, tx] != _CELL_TUNNEL:
                found = False
                for r in range(1, 5):
                    for dy in range(-r, r + 1):
                        for dx in range(-r, r + 1):
                            nx, ny = tx + dx, ty + dy
                            if 1 <= nx < self.w - 1 and self.surface_y < ny < self.bedrock_y:
                                if self.cell[ny, nx] == _CELL_TUNNEL:
                                    tx, ty = nx, ny
                                    found = True
                                    break
                        if found:
                            break
                    if found:
                        break
            target: tuple[int, int] | None = None
            if treasure_list:
                best = min(treasure_list, key=lambda p: abs(p[0] - tx) + abs(p[1] - ty))
                if abs(best[0] - tx) + abs(best[1] - ty) <= 20:
                    target = best
            self.dig_tips.append({
                'x': tx,
                'y': ty,
                'hx': hx,
                'hy': hy,
                'target': target,
                'steps': 0,
            })

    def _seed_surface_food(self):
        count = 4 if not self.small else 2
        for _ in range(count):
            self.drop_surface_food(landed=True)

    def drop_surface_food(self, landed: bool = False):
        if len(self.surface_food) >= (6 if not self.small else 3):
            return
        rng = self.rng
        ex = self.entrance_x
        margin = 5 if not self.small else 3
        for _ in range(12):
            fx = rng.randint(2, self.w - 3)
            if abs(fx - ex) >= margin and all(abs(fx - it['x']) >= 3 for it in self.surface_food):
                break
        else:
            fx = 3 if rng.random() < 0.5 else self.w - 4

        kind, col = rng.choice([
            ('seed', (255, 224, 68)),
            ('seed', (255, 198, 52)),
            ('berry', (255, 68, 98)),
            ('crumb', (255, 238, 178)),
            ('leaf', (108, 245, 118)),
        ])
        self.surface_food.append({
            'x': float(fx),
            'y': float(self.surface_y - 1) if landed else 0.0,
            'vy': 0.0 if landed else rng.uniform(6.0, 9.5),
            'landed': landed,
            'color': col,
            'kind': kind,
        })

    def _spawn_colony(self, num_ants: int):
        rng = self.rng
        tunnel_coords = list(zip(*np.where(self.cell == _CELL_TUNNEL)))
        if not tunnel_coords:
            return

        area_ratio = (self.w * self.h) / (64.0 * 32.0)
        if area_ratio < 0.5:
            eff_ants = max(6, min(num_ants, int(round(num_ants * max(0.38, area_ratio * 1.45)))))
        else:
            eff_ants = max(4, num_ants)

        num_tips = max(1, len(self.dig_tips))
        digger_counter = 0

        for i in range(eff_ants):
            frac = i / float(max(1, eff_ants))
            if frac < 0.54:
                role = 'digger'
                state = 'seek_dig' if (i % 4 != 0) else 'return_dirt'
                tip_idx = digger_counter % num_tips
                digger_counter += 1
            elif frac < 0.85:
                role = 'forager'
                state = rng.choice(['go_surface', 'forage_surface', 'go_surface'])
                tip_idx = 0
            else:
                role = 'nurse'
                state = rng.choice(['tend_queen', 'visit_vault', 'visit_fungus'])
                tip_idx = 0

            if state == 'forage_surface':
                ax = rng.randint(3, self.w - 4)
                ay = self.surface_y - 1
                cx, cy = ax, ay
            elif role == 'digger' and state == 'seek_dig' and self.dig_tips:
                # Start some diggers already near their assigned outer expedition tips!
                tip = self.dig_tips[tip_idx]
                cx, cy = tip['x'], tip['y']
                ax, ay = cx, cy
            else:
                ry, rx = rng.choice(tunnel_coords)
                cx, cy = int(rx), int(ry)
                ax, ay = cx, cy

            carrying: str | None = 'dirt' if state == 'return_dirt' else None
            cargo_col = self.biome['mound_hi'] if carrying == 'dirt' else (255, 224, 68)

            self.ants.append({
                'role': role,
                'state': state,
                'cx': cx,
                'cy': cy,
                'tx': cx,
                'ty': cy,
                'x': float(ax),
                'y': float(ay),
                'px': float(ax),
                'py': float(ay),
                'progress': 1.0,
                'speed': rng.uniform(4.4, 6.0) * (0.85 if self.small else 1.0),
                'dir_x': rng.choice([-1.0, 1.0]),
                'dir_y': 0.0,
                'carrying': carrying,
                'cargo_color': cargo_col,
                'dig_timer': 0.0,
                'dig_burst': 0,
                'wait_timer': rng.uniform(0.0, 0.25),
                'surface_dir': rng.choice([-1, 1]),
                'drop_side': rng.choice([-1, 1]),
                'tip_idx': tip_idx,
                'tint': rng.uniform(0.90, 1.12),
                'dest': 'vault' if (i % 2 == 0) else 'fungus',
            })

    def _bfs_distance(self, seeds: list[tuple[int, int]]) -> np.ndarray:
        """Compute shortest-path distance through CELL_TUNNEL pixels via BFS."""
        h, w = self.h, self.w
        dist = np.full((h, w), _INF_DIST, dtype=np.int16)
        q: deque[tuple[int, int]] = deque()
        cell = self.cell
        for sx, sy in seeds:
            if 0 <= sx < w and 0 <= sy < h and cell[sy, sx] == _CELL_TUNNEL and dist[sy, sx] == _INF_DIST:
                dist[sy, sx] = 0
                q.append((sx, sy))

        while q:
            x, y = q.popleft()
            nd = int(dist[y, x]) + 1
            if x > 0 and cell[y, x - 1] == _CELL_TUNNEL and dist[y, x - 1] > nd:
                dist[y, x - 1] = nd
                q.append((x - 1, y))
            if x + 1 < w and cell[y, x + 1] == _CELL_TUNNEL and dist[y, x + 1] > nd:
                dist[y, x + 1] = nd
                q.append((x + 1, y))
            if y > 0 and cell[y - 1, x] == _CELL_TUNNEL and dist[y - 1, x] > nd:
                dist[y - 1, x] = nd
                q.append((x, y - 1))
            if y + 1 < h and cell[y + 1, x] == _CELL_TUNNEL and dist[y + 1, x] > nd:
                dist[y + 1, x] = nd
                q.append((x, y + 1))
        return dist

    def _can_dig_step(self, tx: int, ty: int, strict: bool = True) -> bool:
        """Wall-preservation rule so galleries branch cleanly across the whole farm."""
        if tx <= 1 or tx >= self.w - 2 or ty <= self.surface_y + 1 or ty >= self.bedrock_y:
            return False
        if self.cell[ty, tx] != _CELL_DIRT:
            return False

        cell = self.cell
        ortho_t = 0
        diag_t = 0
        near_treasure = False
        for dy in (-1, 0, 1):
            ny = ty + dy
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = tx + dx
                c = cell[ny, nx]
                if c == _CELL_TUNNEL:
                    if dx == 0 or dy == 0:
                        ortho_t += 1
                    else:
                        diag_t += 1
                elif c in (_CELL_GEODE, _CELL_FOSSIL, _CELL_RELIC):
                    near_treasure = True

        if near_treasure:
            return ortho_t >= 1 and (ortho_t + diag_t) <= 5
        total_t = ortho_t + diag_t
        if strict:
            return (ortho_t == 1 and total_t <= 2) or (ortho_t == 1 and total_t == 3 and self.rng.random() < 0.35)
        return ortho_t >= 1 and total_t <= 4

    def _relocate_tip(self, tip: dict[str, Any]):
        """When a digging tip reaches an edge or dead end, branch off a fresh frontier!"""
        rng = self.rng
        # Check for any undiscovered treasure first and branch from the closest tunnel!
        undisc: list[tuple[int, int]] = []
        for g in self.geodes:
            if not g['discovered']:
                undisc.append((g['cx'], g['cy']))
        if self.fossil is not None and not self.fossil['discovered']:
            undisc.append((self.fossil['cx'], self.fossil['cy']))
        if self.relic is not None and not self.relic['discovered']:
            undisc.append((self.relic['cx'], self.relic['cy']))

        ty_arr, tx_arr = np.where(self.cell == _CELL_TUNNEL)
        candidates: list[tuple[int, int]] = []
        for idx in range(len(ty_arr)):
            y = int(ty_arr[idx])
            x = int(tx_arr[idx])
            if y <= self.surface_y + 2 or y >= self.bedrock_y - 1:
                continue
            # Prefer tunnel cells away from entrance shaft that border good fresh dirt
            if abs(x - self.entrance_x) <= 3 and y < self.surface_y + 7:
                continue
            for dx, dy in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                if self._can_dig_step(x + dx, y + dy, strict=True):
                    candidates.append((x, y))
                    break

        if not candidates:
            # Relax to any tunnel bordering dirt
            for idx in range(len(ty_arr)):
                y = int(ty_arr[idx])
                x = int(tx_arr[idx])
                if y <= self.surface_y + 2:
                    continue
                for dx, dy in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                    if self._can_dig_step(x + dx, y + dy, strict=False):
                        candidates.append((x, y))
                        break

        if not candidates:
            return

        if undisc:
            tgt = rng.choice(undisc)
            best = min(candidates, key=lambda p: abs(p[0] - tgt[0]) + abs(p[1] - tgt[1]))
            tip['x'], tip['y'] = best
            tip['target'] = tgt
            ddx = float(tgt[0] - best[0])
            ddy = float(tgt[1] - best[1])
            norm = max(1.0, math.hypot(ddx, ddy))
            tip['hx'], tip['hy'] = ddx / norm, ddy / norm
        else:
            # Prefer branching into the richest untouched dirt pockets (far from other tips!)
            rng.shuffle(candidates)
            sample = candidates[:28]

            def _dirt_richness(pos: tuple[int, int]) -> float:
                px, py = pos
                y0 = max(self.surface_y + 1, py - 2)
                y1 = min(self.bedrock_y, py + 3)
                x0 = max(1, px - 2)
                x1 = min(self.w - 1, px + 3)
                dirt_n = int(np.count_nonzero(self.cell[y0:y1, x0:x1] == _CELL_DIRT))
                tip_sep = min(
                    (abs(px - ot['x']) + abs(py - ot['y']) for ot in self.dig_tips if ot is not tip),
                    default=20,
                )
                return dirt_n * 1.4 + min(14, tip_sep) * 0.85

            best = max(sample, key=_dirt_richness)
            tip['x'], tip['y'] = best
            tip['target'] = None
            # Aim heading directly toward the densest adjacent dirt side!
            bx, by = best
            hx_sum = 0.0
            hy_sum = 0.0
            for dy in range(-2, 3):
                ny = by + dy
                if not (self.surface_y < ny < self.bedrock_y):
                    continue
                for dx in range(-2, 3):
                    nx = bx + dx
                    if 1 <= nx < self.w - 1 and self.cell[ny, nx] == _CELL_DIRT:
                        hx_sum += float(dx)
                        hy_sum += float(dy)
            norm = math.hypot(hx_sum, hy_sum)
            if norm > 0.5:
                tip['hx'] = hx_sum / norm
                tip['hy'] = hy_sum / norm
            else:
                ang = rng.uniform(0.0, 2.0 * math.pi)
                tip['hx'] = math.cos(ang)
                tip['hy'] = math.sin(ang) * 0.65
        tip['steps'] = 0

    def _advance_dig_tip(self, tip: dict[str, Any]) -> tuple[int, int] | None:
        """Advance an active digging front by 1 organic pixel, steering around obstacles."""
        x, y = tip['x'], tip['y']
        rng = self.rng

        # Gather valid adjacent dirt neighbors
        valid: list[tuple[int, int]] = []
        for dx, dy in ((-1, 0), (1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if self._can_dig_step(nx, ny, strict=True):
                valid.append((nx, ny))
        if not valid:
            for dx, dy in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if self._can_dig_step(nx, ny, strict=False):
                    valid.append((nx, ny))
        if not valid:
            self._relocate_tip(tip)
            return None

        # Update heading toward target wonder if still undiscovered
        target = tip['target']
        if target is not None:
            tx_t, ty_t = target
            # Clear target once reached/discovered
            if abs(x - tx_t) + abs(y - ty_t) <= 3:
                tip['target'] = None
            else:
                ddx = float(tx_t - x)
                ddy = float(ty_t - y)
                norm = max(1.0, math.hypot(ddx, ddy))
                tip['hx'] = tip['hx'] * 0.35 + (ddx / norm) * 0.65
                tip['hy'] = tip['hy'] * 0.35 + (ddy / norm) * 0.65
        else:
            # Gentle organic meandering + soft inward bounce near edges
            ang = math.atan2(tip['hy'], tip['hx']) + rng.uniform(-0.38, 0.38)
            tip['hx'] = math.cos(ang)
            tip['hy'] = math.sin(ang) * 0.72
            if x < 5:
                tip['hx'] = abs(tip['hx'])
            elif x > self.w - 6:
                tip['hx'] = -abs(tip['hx'])
            if y < self.surface_y + 4:
                tip['hy'] = abs(tip['hy'])
            elif y > self.bedrock_y - 3:
                tip['hy'] = -abs(tip['hy'])

        # Score candidate cells by alignment with heading + slight preference for unexplored open dirt
        hx, hy = tip['hx'], tip['hy']
        best_cell = max(
            valid,
            key=lambda p: ((p[0] - x) * hx + (p[1] - y) * hy) + rng.uniform(-0.22, 0.22),
        )
        nx, ny = best_cell

        self.cell[ny, nx] = _CELL_TUNNEL
        self.tunnel_age[ny, nx] = 0.0
        self.dug_count += 1
        self.nav_dirty = True
        self._spawn_dig_dust(nx, ny)
        self._check_treasure_discovery(nx, ny)

        tip['x'], tip['y'] = nx, ny
        tip['steps'] += 1

        # Periodically excavate a cozy rounded chamber along a long branch (great for mushrooms!)
        if tip['steps'] >= 5 and rng.random() < 0.22:
            self._maybe_carve_mini_chamber(nx, ny)
            tip['steps'] = 0

        # Branch off to fresh untouched dirt once this gallery reaches good length
        if tip['steps'] >= 11 and tip['target'] is None and rng.random() < 0.35:
            self._relocate_tip(tip)

        return (nx, ny)

    def rebuild_navigation(self):
        """Recompute BFS flow fields & tunnel rim masks whenever terrain changes."""
        h, w = self.h, self.w
        cell = self.cell
        tunnel_mask = (cell == _CELL_TUNNEL)
        dirt_mask = (cell == _CELL_DIRT)

        adj_tunnel = np.zeros((h, w), dtype=bool)
        adj_tunnel[1:, :] |= tunnel_mask[:-1, :]
        adj_tunnel[:-1, :] |= tunnel_mask[1:, :]
        adj_tunnel[:, 1:] |= tunnel_mask[:, :-1]
        adj_tunnel[:, :-1] |= tunnel_mask[:, 1:]
        self.rim_mask = dirt_mask & adj_tunnel

        self.floor_mask = np.zeros((h, w), dtype=bool)
        self.floor_mask[1:, :] = dirt_mask[1:, :] & tunnel_mask[:-1, :]

        self.dist_surface = self._bfs_distance([(self.entrance_x, self.surface_y)])
        self.dist_vault = self._bfs_distance([(self.food_vault['cx'], self.food_vault['cy'])])
        self.dist_fungus = self._bfs_distance([(self.fungus_garden['cx'], self.fungus_garden['cy'])])
        self.dist_queen = self._bfs_distance([(self.queen['cx'], self.queen['cy'])])

        # Per-tip flow fields so diggers fan out evenly across every branch!
        self.tip_dists = [
            self._bfs_distance([(tip['x'], tip['y'])])
            for tip in self.dig_tips
        ]
        self.nav_dirty = False

    def _check_treasure_discovery(self, x: int, y: int):
        """Mark nearby buried wonders discovered when tunnels breach them."""
        for g in self.geodes:
            if not g['discovered']:
                for gx, gy, _ in g['cells']:
                    if abs(gx - x) <= 1 and abs(gy - y) <= 1:
                        g['discovered'] = True
                        self._open_treasure_alcove(g['cells'])
                        break

        if self.fossil is not None and not self.fossil['discovered']:
            for fx, fy, _ in self.fossil['cells']:
                if abs(fx - x) <= 1 and abs(fy - y) <= 1:
                    self.fossil['discovered'] = True
                    self._open_treasure_alcove(self.fossil['cells'])
                    break

        if self.relic is not None and not self.relic['discovered']:
            for rx, ry, _ in self.relic['cells']:
                if abs(rx - x) <= 1 and abs(ry - y) <= 1:
                    self.relic['discovered'] = True
                    self._open_treasure_alcove(self.relic['cells'])
                    break

    def _open_treasure_alcove(self, cells: list[tuple[int, int, bool]]):
        """Carve a crisp 1px scenic viewing cavern framing a newly discovered wonder."""
        for cx, cy, _ in cells:
            for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
                nx, ny = cx + dx, cy + dy
                if (
                    1 < nx < self.w - 2
                    and self.surface_y + 1 < ny < self.bedrock_y
                    and self.cell[ny, nx] == _CELL_DIRT
                    and self.rng.random() < 0.72
                ):
                    self.cell[ny, nx] = _CELL_TUNNEL
                    self.tunnel_age[ny, nx] = 0.0
                    self.dug_count += 1
        self.nav_dirty = True

    def _maybe_carve_mini_chamber(self, cx: int, cy: int):
        """Carve a cute rounded side chamber where bioluminescent mushrooms can grow."""
        if self.small or len(self.chambers) >= 9:
            return
        if cy < self.surface_y + 4 or cy > self.bedrock_y - 3 or cx < 5 or cx > self.w - 6:
            return
        if any((cx - ox) ** 2 + (cy - oy) ** 2 < 46 for ox, oy in self.chambers):
            return
        for dy in range(-2, 3):
            for dx in range(-3, 4):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < self.h and 0 <= nx < self.w:
                    if self.cell[ny, nx] in (_CELL_GEODE, _CELL_FOSSIL, _CELL_RELIC, _CELL_BEDROCK):
                        return
        rx = self.rng.uniform(2.2, 2.8)
        ry = self.rng.uniform(1.25, 1.55)
        self._carve_oval(cx, cy, rx, ry, age=0.0)
        self.chambers.append((cx, cy))
        self.nav_dirty = True

    def _maybe_sprout_mushroom(self):
        """Sprout glowing bioluminescent mushrooms inside spacious excavated chambers."""
        max_mush = 5 if not self.small else 2
        if len(self.mushrooms) >= max_mush:
            return
        candidates: list[tuple[int, int]] = []
        sy = self.surface_y
        # Require slightly more spacious chamber ceiling for crisp 2px toadstools
        for y in range(sy + 4, self.bedrock_y):
            for x in range(3, self.w - 3):
                if (
                    self.cell[y, x] == _CELL_TUNNEL
                    and self.tunnel_age[y, x] > 3.5
                    and self.cell[y + 1, x] in (_CELL_DIRT, _CELL_BEDROCK)
                    and self.cell[y - 1, x] == _CELL_TUNNEL
                    and (self.small or self.cell[y - 2, x] == _CELL_TUNNEL)
                    and (self.cell[y, x - 1] == _CELL_TUNNEL or self.cell[y, x + 1] == _CELL_TUNNEL)
                ):
                    if abs(x - self.entrance_x) <= 3 and y < sy + 8:
                        continue
                    if abs(x - self.queen['cx']) <= 5 and abs(y - self.queen['cy']) <= 2:
                        continue
                    if abs(x - self.food_vault['cx']) <= 3 and abs(y - self.food_vault['cy']) <= 2:
                        continue
                    if abs(x - self.fungus_garden['cx']) <= 3 and abs(y - self.fungus_garden['cy']) <= 2:
                        continue
                    if any(abs(x - m['x']) <= 5 and abs(y - m['y']) <= 3 for m in self.mushrooms):
                        continue
                    candidates.append((x, y))
        if candidates:
            mx, my = self.rng.choice(candidates)
            self.mushrooms.append({
                'x': mx,
                'y': my,
                'cap': self.rng.choice(self.biome['mushrooms']),
                'growth': 0.12,
                'phase': self.rng.uniform(0.0, 6.28),
            })

    def _deposit_mound_dirt(self, x: int):
        """Grow the pointed sandy anthill mound gently when diggers deposit dirt."""
        ex = self.entrance_x
        if 1 <= x < self.w - 1 and x != ex:
            self.mound_dirt_total += 1.0
            d = abs(x - ex)
            if not self.small:
                cap = 2.15 if d == 1 else (1.30 if d == 2 else (0.62 if d == 3 else 0.0))
            else:
                cap = 1.25 if d == 1 else (0.55 if d == 2 else 0.0)
            if cap > 0.0:
                self.mound_height[x] = min(cap, self.mound_height[x] + 0.08)

    def _add_food_to_vault(self, color: tuple[float, float, float]):
        """Stack delivered seeds/berries visibly inside the Food Vault."""
        vault = self.food_vault
        max_pile = 13 if not self.small else 4
        if len(vault['stash']) >= max_pile:
            return
        occupied = {(p[0], p[1]) for p in vault['stash']}
        candidates = []
        for x, y in vault['cells']:
            if (x, y) in occupied:
                continue
            below_solid = (
                y + 1 >= self.h
                or self.cell[y + 1, x] != _CELL_TUNNEL
                or (x, y + 1) in occupied
            )
            if below_solid:
                candidates.append((x, y))
        if candidates:
            candidates.sort(key=lambda p: (-p[1], abs(p[0] - vault['cx'])))
            px, py = candidates[0]
            vault['stash'].append((px, py, color))

    def _feed_fungus_garden(self):
        """Grow the glowing cultivated fungus coral when foragers deliver crumbs/leaves."""
        fg = self.fungus_garden
        fg['biomass'] = min(1.0, fg['biomass'] + 0.09)
        max_nodes = 11 if not self.small else 4
        if len(fg['nodes']) >= max_nodes:
            return
        occupied = {(n['x'], n['y']) for n in fg['nodes']}
        candidates = []
        for x, y in fg['cells']:
            if (x, y) in occupied:
                continue
            if any(abs(x - ox) + abs(y - oy) == 1 for ox, oy in occupied):
                candidates.append((x, y))
        if candidates:
            nx, ny = self.rng.choice(candidates)
            fg['nodes'].append({
                'x': nx,
                'y': ny,
                'phase': self.rng.uniform(0.0, 6.28),
                'tier': 1 if ny < fg['cy'] else 0,
            })

    def _step_toward_field(self, ant: dict[str, Any], field: np.ndarray) -> bool:
        """Move ant one grid cell down the gradient of `field`."""
        cx, cy = ant['cx'], ant['cy']
        cur_d = int(field[cy, cx])
        if cur_d >= _INF_DIST:
            return self._wander_tunnel(ant)

        best_d = cur_d
        best_moves: list[tuple[int, int]] = []
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < self.w and 0 <= ny < self.h and self.cell[ny, nx] == _CELL_TUNNEL:
                d = int(field[ny, nx])
                if d < best_d:
                    best_d = d
                    best_moves = [(nx, ny)]
                elif d == best_d and d < cur_d:
                    best_moves.append((nx, ny))

        if best_moves:
            tx, ty = self.rng.choice(best_moves)
            self._begin_move(ant, tx, ty)
            return True
        return False

    def _wander_tunnel(self, ant: dict[str, Any]) -> bool:
        cx, cy = ant['cx'], ant['cy']
        neighbors: list[tuple[int, int]] = []
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < self.w and self.surface_y <= ny < self.bedrock_y and self.cell[ny, nx] == _CELL_TUNNEL:
                neighbors.append((nx, ny))
        if not neighbors:
            return False
        if len(neighbors) > 1:
            fwd = [
                (nx, ny)
                for nx, ny in neighbors
                if (nx - cx) * ant['dir_x'] + (ny - cy) * ant['dir_y'] >= 0
            ]
            if fwd and self.rng.random() < 0.72:
                neighbors = fwd
        tx, ty = self.rng.choice(neighbors)
        self._begin_move(ant, tx, ty)
        return True

    def _begin_move(self, ant: dict[str, Any], tx: int, ty: int):
        ant['px'] = float(ant['cx'])
        ant['py'] = float(ant['cy'])
        ant['tx'] = tx
        ant['ty'] = ty
        ant['progress'] = 0.0
        dx = float(tx - ant['cx'])
        dy = float(ty - ant['cy'])
        if dx != 0.0 or dy != 0.0:
            ant['dir_x'] = dx
            ant['dir_y'] = dy

    def _surface_ant_y(self, x: float) -> float:
        ix = max(0, min(self.w - 1, int(round(x))))
        mh = self.mound_height[ix]
        return float(self.surface_y - 1) - (mh if mh > 0.45 else 0.0)

    def _spawn_dig_dust(self, x: int, y: int):
        base = self.soil_base_rgb[y, x]
        col = (
            min(255.0, base[0] * 1.45 + 34.0),
            min(255.0, base[1] * 1.45 + 26.0),
            min(255.0, base[2] * 1.40 + 18.0),
        )
        for _ in range(2):
            self.dust_particles.append({
                'x': float(x) + self.rng.uniform(-0.3, 0.3),
                'y': float(y) + self.rng.uniform(-0.2, 0.2),
                'vx': self.rng.uniform(-2.4, 2.4),
                'vy': self.rng.uniform(-2.8, -0.7),
                'age': 0.0,
                'life': self.rng.uniform(0.28, 0.50),
                'color': col,
            })

    def excavated_fraction(self) -> float:
        return self.dug_count / float(self.initial_dirt_count)

    def update(self, dt: float, rain_intensity: float):
        self.age += dt
        rng = self.rng

        self.tunnel_age[self.cell == _CELL_TUNNEL] += dt

        for g in self.geodes:
            if g['discovered'] and g['reveal'] < 1.0:
                g['reveal'] = min(1.0, g['reveal'] + dt * 1.35)
        if self.fossil is not None and self.fossil['discovered'] and self.fossil['reveal'] < 1.0:
            self.fossil['reveal'] = min(1.0, self.fossil['reveal'] + dt * 1.25)
        if self.relic is not None and self.relic['discovered'] and self.relic['reveal'] < 1.0:
            self.relic['reveal'] = min(1.0, self.relic['reveal'] + dt * 1.45)

        for m in self.mushrooms:
            if m['growth'] < 1.0:
                m['growth'] = min(1.0, m['growth'] + dt * 0.28)
        for fl in self.wildflowers:
            if fl['growth'] < 1.0:
                fl['growth'] = min(1.0, fl['growth'] + dt * 0.38)

        self.next_mushroom_check -= dt
        if self.next_mushroom_check <= 0.0:
            self.next_mushroom_check = rng.uniform(5.0, 8.5) if rain_intensity < 0.2 else rng.uniform(2.0, 3.8)
            self._maybe_sprout_mushroom()

        # Rain wets topsoil and percolates softly downward
        if rain_intensity > 0.05:
            wet_row = self.surface_y
            add_wet = dt * 0.48 * rain_intensity
            self.wetness[wet_row, :] = np.minimum(1.0, self.wetness[wet_row, :] + add_wet)
            max_r = min(self.bedrock_y, wet_row + 6)
            for ry in range(max_r - 1, wet_row, -1):
                self.wetness[ry, :] = np.maximum(
                    self.wetness[ry, :],
                    self.wetness[ry - 1, :] * 0.82,
                )
            if len(self.wildflowers) < (11 if not self.small else 5) and rng.random() < dt * 0.35 * rain_intensity:
                sx = rng.randint(2, self.w - 3)
                if abs(sx - self.entrance_x) > 4 and all(abs(sx - fl['x']) >= 3 for fl in self.wildflowers):
                    self.wildflowers.append({
                        'x': sx,
                        'color': (118, 250, 96),
                        'phase': rng.uniform(0.0, 6.28),
                        'speed': rng.uniform(1.8, 2.8),
                        'height': 1,
                        'growth': 0.12,
                        'is_sprout': True,
                    })
        else:
            self.wetness *= max(0.0, 1.0 - dt * 0.045)

        self.next_food_drop -= dt
        if self.next_food_drop <= 0.0:
            self.next_food_drop = rng.uniform(3.0, 5.5)
            self.drop_surface_food(landed=False)

        for item in self.surface_food:
            if not item['landed']:
                item['y'] += item['vy'] * dt
                target_y = float(self.surface_y - 1)
                if item['y'] >= target_y:
                    item['y'] = target_y
                    item['vy'] = 0.0
                    item['landed'] = True

        alive_dust: list[dict[str, Any]] = []
        for dp in self.dust_particles:
            dp['age'] += dt
            if dp['age'] < dp['life']:
                dp['x'] += dp['vx'] * dt
                dp['y'] += dp['vy'] * dt
                dp['vy'] += 14.0 * dt
                alive_dust.append(dp)
        self.dust_particles = alive_dust

        if self.nav_dirty:
            self.rebuild_navigation()

        self._update_ants(dt, rain_intensity)

    def _update_ants(self, dt: float, rain_intensity: float):
        rng = self.rng
        sy = self.surface_y
        ex = self.entrance_x
        dig_mult = self.dig_speed
        num_tips = len(self.dig_tips)

        for ant in self.ants:
            if ant['progress'] < 1.0:
                spd = ant['speed'] * (1.22 if (ant['cy'] < sy and rain_intensity > 0.25) else 1.0)
                if ant['carrying'] is not None:
                    spd *= 0.90
                ant['progress'] = min(1.0, ant['progress'] + spd * dt)
                u = ant['progress']
                ant['x'] = ant['px'] + (ant['tx'] - ant['px']) * u
                ant['y'] = ant['py'] + (ant['ty'] - ant['py']) * u
                if ant['cy'] < sy and ant['ty'] < sy:
                    ant['y'] = self._surface_ant_y(ant['x'])
                if ant['progress'] < 1.0:
                    continue
                ant['cx'] = ant['tx']
                ant['cy'] = ant['ty']
                ant['x'] = float(ant['cx'])
                ant['y'] = self._surface_ant_y(ant['x']) if ant['cy'] < sy else float(ant['cy'])

            if ant['dig_timer'] > 0.0:
                ant['dig_timer'] -= dt * dig_mult
                continue

            if ant['wait_timer'] > 0.0:
                ant['wait_timer'] -= dt
                continue

            role = ant['role']
            state = ant['state']
            cx, cy = ant['cx'], ant['cy']

            # --- DIGGER BEHAVIOR (Outward Branching Expeditions!) ---
            if role == 'digger':
                if state == 'seek_dig':
                    if cy < sy:
                        if cx == ex:
                            self._begin_move(ant, ex, sy)
                        else:
                            self._begin_move(ant, cx + (1 if ex > cx else -1), sy - 1)
                    elif num_tips > 0:
                        t_idx = ant['tip_idx'] % num_tips
                        tip = self.dig_tips[t_idx]
                        if abs(cx - tip['x']) + abs(cy - tip['y']) <= 1:
                            # Dig 2-3 pixels forward along this expedition branch before hauling dirt up!
                            dug_pos = self._advance_dig_tip(tip)
                            if dug_pos is not None:
                                nx, ny = dug_pos
                                ant['dig_burst'] += 1
                                ant['dig_timer'] = rng.uniform(0.10, 0.20)
                                self._begin_move(ant, nx, ny)
                                burst_limit = 3 if not self.small else 2
                                if ant['dig_burst'] >= burst_limit:
                                    ant['dig_burst'] = 0
                                    ant['carrying'] = 'dirt'
                                    ant['cargo_color'] = self.biome['mound_hi']
                                    ant['state'] = 'return_dirt'
                                    ant['drop_side'] = rng.choice([-1, 1])
                            else:
                                # Tip relocated — rebuild nav next tick & march to fresh frontier
                                self.nav_dirty = True
                                self._wander_tunnel(ant)
                        else:
                            field = self.tip_dists[t_idx] if t_idx < len(self.tip_dists) else self.dist_queen
                            if not self._step_toward_field(ant, field):
                                self._wander_tunnel(ant)
                    else:
                        self._wander_tunnel(ant)

                elif state == 'return_dirt':
                    if cy > sy:
                        if not self._step_toward_field(ant, self.dist_surface):
                            self._wander_tunnel(ant)
                    elif cy == sy and cx == ex:
                        self._begin_move(ant, ex, sy - 1)
                    else:
                        side = ant['drop_side']
                        max_d = 2 if not self.small else 1
                        if abs(cx - ex) >= max_d or (rain_intensity > 0.45 and abs(cx - ex) >= 1):
                            self._deposit_mound_dirt(cx)
                            ant['carrying'] = None
                            ant['state'] = 'seek_dig'
                            ant['dig_burst'] = 0
                            # Occasionally rotate to another active dig front so all branches thrive!
                            if num_tips > 1 and rng.random() < 0.35:
                                ant['tip_idx'] = rng.randrange(num_tips)
                            ant['wait_timer'] = rng.uniform(0.06, 0.16)
                        else:
                            nx = max(1, min(self.w - 2, cx + side))
                            self._begin_move(ant, nx, sy - 1)

            # --- FORAGER BEHAVIOR ---
            elif role == 'forager':
                if state == 'go_surface':
                    if cy > sy:
                        if not self._step_toward_field(ant, self.dist_surface):
                            self._wander_tunnel(ant)
                    elif cy == sy and cx == ex:
                        self._begin_move(ant, ex, sy - 1)
                        ant['state'] = 'forage_surface'
                        ant['surface_dir'] = rng.choice([-1, 1])
                    else:
                        ant['state'] = 'forage_surface'

                elif state == 'forage_surface':
                    landed = [it for it in self.surface_food if it['landed']]
                    if rain_intensity > 0.55 and not landed:
                        if cx == ex:
                            self._begin_move(ant, ex, sy)
                            ant['state'] = 'deliver_food'
                        else:
                            self._begin_move(ant, cx + (1 if ex > cx else -1), sy - 1)
                        continue

                    if landed:
                        nearest = min(landed, key=lambda it: abs(it['x'] - cx))
                        fx = int(round(nearest['x']))
                        if abs(fx - cx) <= 1:
                            self.surface_food.remove(nearest)
                            ant['carrying'] = 'food'
                            ant['cargo_color'] = nearest['color']
                            ant['dest'] = 'fungus' if (nearest['kind'] == 'leaf' or rng.random() < 0.42) else 'vault'
                            ant['state'] = 'deliver_food'
                            ant['wait_timer'] = 0.10
                        else:
                            nx = max(1, min(self.w - 2, cx + (1 if fx > cx else -1)))
                            self._begin_move(ant, nx, sy - 1)
                    else:
                        nx = cx + ant['surface_dir']
                        if nx <= 2 or nx >= self.w - 3 or rng.random() < 0.06:
                            ant['surface_dir'] = -ant['surface_dir']
                            nx = max(1, min(self.w - 2, cx + ant['surface_dir']))
                        self._begin_move(ant, nx, sy - 1)

                elif state == 'deliver_food':
                    if cy < sy:
                        if cx == ex:
                            self._begin_move(ant, ex, sy)
                        else:
                            self._begin_move(ant, cx + (1 if ex > cx else -1), sy - 1)
                    else:
                        dest = ant['dest']
                        field = self.dist_fungus if dest == 'fungus' else self.dist_vault
                        if int(field[cy, cx]) <= 2:
                            if ant['carrying'] == 'food':
                                if dest == 'fungus':
                                    self._feed_fungus_garden()
                                else:
                                    self._add_food_to_vault(ant['cargo_color'])
                            ant['carrying'] = None
                            ant['state'] = 'go_surface'
                            ant['wait_timer'] = rng.uniform(0.14, 0.38)
                        else:
                            if not self._step_toward_field(ant, field):
                                self._wander_tunnel(ant)

            # --- NURSE / BUILDER BEHAVIOR ---
            else:
                if cy < sy:
                    if cx == ex:
                        self._begin_move(ant, ex, sy)
                    else:
                        self._begin_move(ant, cx + (1 if ex > cx else -1), sy - 1)
                elif state == 'tend_queen':
                    if int(self.dist_queen[cy, cx]) <= 2:
                        ant['carrying'] = None
                        ant['wait_timer'] = rng.uniform(0.4, 0.9)
                        ant['state'] = rng.choice(['visit_vault', 'visit_fungus', 'tend_queen'])
                        self._wander_tunnel(ant)
                    else:
                        if not self._step_toward_field(ant, self.dist_queen):
                            self._wander_tunnel(ant)
                elif state == 'visit_vault':
                    if int(self.dist_vault[cy, cx]) <= 2:
                        ant['carrying'] = 'food'
                        ant['cargo_color'] = (255, 224, 96)
                        ant['state'] = 'tend_queen'
                        ant['wait_timer'] = rng.uniform(0.2, 0.45)
                    else:
                        if not self._step_toward_field(ant, self.dist_vault):
                            self._wander_tunnel(ant)
                else:
                    if int(self.dist_fungus[cy, cx]) <= 2:
                        ant['carrying'] = 'food'
                        ant['cargo_color'] = (115, 245, 195)
                        ant['state'] = 'tend_queen'
                        ant['wait_timer'] = rng.uniform(0.2, 0.45)
                    else:
                        if not self._step_toward_field(ant, self.dist_fungus):
                            self._wander_tunnel(ant)


class AntFarm(Screensaver):
    """
    Ant Farm — a living subterranean pixel-art ant colony in an endless world.

    Designed as a rich widescreen cross-section (especially at 64x32):
    - Evolving day-to-dusk-to-starry-night sky with drifting sun, crescent moon,
      twinkling stars, wispy clouds, and occasional passing rain showers
    - Lush mossy grass crust with swaying wildflowers, post-rain sprouts,
      growing sandy anthill mound, and dropping seeds/berries/crumbs
    - Stratified earth cross-section (topsoil loam, ochre clay, umber sandstone,
      dark slate bedrock) textured with pebbles, root tendrils, and wet soil darkening
    - Buried underground wonders awaiting discovery: sparkling crystal geodes,
      a pale spiral ammonite / dinosaur fossil, buried gold coins, and sprouting
      bioluminescent cavern mushrooms
    - Autonomous colony of Diggers, Foragers, and Nurses tending a golden Queen
      and pulsing nursery eggs, building a golden Food Vault and glowing Fungus Garden
    - Endless geological descent: once a stratum is richly excavated, the camera
      smoothly scrolls deeper into new subterranean biomes forever
    """

    # Sky keyframes across [0.0, 1.0):
    # (phase, zenith_rgb, horizon_rgb, star_vis, sun_vis, moon_vis, ambient_light)
    _SKY_KEYFRAMES = [
        (0.00, (38, 62, 128), (242, 146, 92), 0.15, 0.55, 0.15, 0.78),   # Rose Dawn
        (0.12, (34, 124, 228), (138, 208, 248), 0.00, 1.00, 0.00, 1.00), # Bright Morning
        (0.34, (44, 134, 232), (168, 214, 238), 0.00, 1.00, 0.00, 1.00), # Sunny Afternoon
        (0.49, (54, 38, 102), (248, 120, 56), 0.18, 0.72, 0.05, 0.80),   # Golden Dusk
        (0.61, (14, 18, 54), (78, 42, 88), 0.74, 0.00, 0.72, 0.46),      # Velvet Twilight
        (0.75, (5, 10, 30), (18, 30, 60), 1.00, 0.00, 1.00, 0.34),       # Starry Night
        (0.90, (16, 22, 62), (118, 68, 98), 0.52, 0.00, 0.52, 0.50),     # Pre-Dawn
        (1.00, (38, 62, 128), (242, 146, 92), 0.15, 0.55, 0.15, 0.78),   # Wrap
    ]

    # Handcrafted geological biomes (cycled & procedurally hue-mutated forever!)
    _BASE_BIOMES: list[dict[str, Any]] = [
        {
            'kind': 'meadow',
            'grass_top': (56, 186, 62),
            'grass_dark': (30, 118, 38),
            'grass_accent': (88, 216, 76),
            'mound': (196, 142, 78),
            'mound_hi': (242, 200, 124),
            'soil_layers': [
                (102, 66, 36),   # Rich dark topsoil loam
                (160, 100, 48),  # Warm ochre terracotta clay
                (108, 56, 34),   # Deep umber sandstone
                (44, 42, 58),    # Dark slate bedrock
            ],
            'tunnel_bg': (13, 8, 8),
            'pebble': (168, 152, 134),
            'root': (76, 52, 28),
            'flowers': [(255, 224, 64), (255, 88, 88), (168, 178, 255), (255, 148, 212)],
            'geodes': [
                ((192, 68, 255), (250, 214, 255), (168, 62, 250)),  # Amethyst
                ((36, 236, 146), (210, 255, 236), (30, 212, 132)),  # Emerald
            ],
            'mushrooms': [(68, 240, 232), (112, 186, 255), (248, 122, 220)],
            'fungus': (46, 232, 172),
        },
        {
            'kind': 'autumn',
            'grass_top': (214, 148, 38),
            'grass_dark': (146, 78, 24),
            'grass_accent': (232, 68, 46),
            'mound': (184, 110, 62),
            'mound_hi': (240, 172, 106),
            'soil_layers': [
                (96, 52, 32),    # Deep cinnamon woodland loam
                (158, 84, 42),   # Burnt sienna clay
                (98, 46, 38),    # Mahogany sandstone
                (48, 36, 52),    # Plum slate bedrock
            ],
            'tunnel_bg': (14, 8, 9),
            'pebble': (174, 142, 124),
            'root': (74, 46, 26),
            'flowers': [(255, 198, 46), (248, 66, 52), (255, 238, 126), (242, 114, 162)],
            'geodes': [
                ((255, 188, 36), (255, 246, 186), (235, 152, 30)),  # Golden Citrine
                ((250, 56, 118), (255, 206, 226), (225, 44, 102)),  # Ruby Garnet
            ],
            'mushrooms': [(255, 192, 74), (92, 242, 218), (255, 122, 172)],
            'fungus': (126, 242, 128),
        },
        {
            'kind': 'crystal',
            'grass_top': (42, 178, 148),
            'grass_dark': (24, 106, 102),
            'grass_accent': (98, 240, 224),
            'mound': (142, 156, 186),
            'mound_hi': (202, 220, 244),
            'soil_layers': [
                (64, 76, 112),   # Cool twilight slate loam
                (82, 102, 156),  # Indigo blue shale
                (88, 56, 130),   # Deep amethyst stone
                (34, 34, 58),    # Obsidian-blue bedrock
            ],
            'tunnel_bg': (8, 10, 19),
            'pebble': (162, 182, 218),
            'root': (78, 118, 136),
            'flowers': [(96, 248, 255), (218, 144, 255), (255, 236, 136), (118, 255, 194)],
            'geodes': [
                ((52, 238, 255), (220, 254, 255), (40, 206, 248)),  # Cyan Quartz
                ((252, 82, 228), (255, 216, 252), (222, 62, 206)),  # Neon Rose Quartz
            ],
            'mushrooms': [(74, 246, 255), (226, 124, 255), (108, 255, 198)],
            'fungus': (62, 238, 252),
        },
        {
            'kind': 'volcanic',
            'grass_top': (122, 152, 46),
            'grass_dark': (70, 88, 30),
            'grass_accent': (236, 124, 42),
            'mound': (142, 96, 68),
            'mound_hi': (206, 146, 98),
            'soil_layers': [
                (92, 64, 48),    # Ash-brown highland topsoil
                (144, 74, 44),   # Rust ironstone
                (78, 56, 54),    # Dark basalt rock
                (38, 28, 34),    # Magma-veined obsidian
            ],
            'tunnel_bg': (13, 9, 9),
            'pebble': (156, 128, 114),
            'root': (102, 66, 38),
            'flowers': [(255, 132, 46), (255, 218, 62), (255, 82, 82), (176, 244, 88)],
            'geodes': [
                ((255, 122, 32), (255, 232, 158), (242, 96, 24)),   # Fire Opal
                ((138, 252, 60), (228, 255, 186), (112, 220, 44)),  # Peridot
            ],
            'mushrooms': [(255, 152, 60), (110, 250, 140), (92, 228, 255)],
            'fungus': (172, 246, 76),
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.04
        self.__time = 0.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h

        cfg_tick = Config.get('screensavers.configs.ant_farm.tick_sleep', None)
        if cfg_tick is not None and float(cfg_tick) > 0:
            self.__dt = float(cfg_tick)
        else:
            ts = self.get_tick_sleep()
            self.__dt = float(ts) if ts and ts > 0 else 0.04

        raw_ants = Config.get('screensavers.configs.ant_farm.num_ants', 24)
        self.__num_ants = max(
            4,
            24 if raw_ants is None else int(raw_ants),
        )
        raw_dig = Config.get('screensavers.configs.ant_farm.dig_speed', 1.0)
        self.__dig_speed = max(
            0.2,
            1.0 if raw_dig is None else float(raw_dig),
        )

        self.__time = 0.0
        self.__surface_y = max(3, min(h - 6, int(round(h * 0.19))))  # 6 on H=32, 3 on H=16
        self.__small = (w < 48) or (h < 24)

        # Day-night cycle: start in crisp sunny morning so frame 60 looks vibrant!
        self.__sky_cycle_duration = 88.0
        self.__sky_phase = 0.12

        # Sky stars & drifting clouds
        self.__stars: list[dict[str, Any]] = []
        sky_h = self.__surface_y
        num_stars = max(6, int(w * sky_h / 24))
        for _ in range(num_stars):
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(0, sky_h - 2))
            if any(abs(sx - st['x']) <= 2 and abs(sy - st['y']) <= 1 for st in self.__stars):
                continue
            self.__stars.append({
                'x': sx,
                'y': sy,
                'color': random.choice([
                    (236, 244, 255),
                    (255, 242, 212),
                    (195, 224, 255),
                ]),
                'base_b': random.uniform(0.42, 0.92),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.6, 3.6),
            })

        self.__clouds: list[dict[str, Any]] = []
        for idx in range(2 if not self.__small else 1):
            self.__clouds.append({
                'x': w * (0.24 + idx * 0.48),
                'y': max(0.8, sky_h * (0.26 + idx * 0.18)),
                'rx': random.uniform(3.0, 4.8) if not self.__small else 2.2,
                'vx': random.uniform(0.75, 1.35),
            })

        # Passing rain shower state
        self.__rain_intensity = 0.0
        self.__rain_target = 0.0
        self.__rain_timer = random.uniform(46.0, 56.0)
        self.__raindrops: list[dict[str, float]] = []

        # Living subterranean stratum + smooth endless descent transition
        self.__biome_idx = 0
        self.__world = self.__make_world(0)
        self.__next_world: _StratumWorld | None = None
        self.__transitioning = False
        self.__transition_t = 0.0
        self.__transition_dur = 4.6

        # Reusable float canvas & subterranean compositing buffers (updated in-place!)
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)
        self.__sub_buf_a = np.zeros((h, w, 3), dtype=np.float64)
        self.__sub_buf_b = np.zeros((h, w, 3), dtype=np.float64)

    def __get_biome(self, idx: int) -> dict[str, Any]:
        n = len(self._BASE_BIOMES)
        base = self._BASE_BIOMES[idx % n]
        epoch = idx // n
        if epoch == 0:
            return base
        rng = random.Random(epoch * 7919 + (idx % n) * 313 + 42)
        h_soil = rng.uniform(0.08, 0.92)
        h_gem = (h_soil + rng.uniform(0.22, 0.55)) % 1.0
        return {
            'kind': base['kind'],
            'grass_top': _shift_rgb_hue(base['grass_top'], h_soil * 0.7),
            'grass_dark': _shift_rgb_hue(base['grass_dark'], h_soil * 0.7),
            'grass_accent': _shift_rgb_hue(base['grass_accent'], h_gem),
            'mound': _shift_rgb_hue(base['mound'], h_soil),
            'mound_hi': _shift_rgb_hue(base['mound_hi'], h_soil),
            'soil_layers': [_shift_rgb_hue(c, h_soil) for c in base['soil_layers']],
            'tunnel_bg': base['tunnel_bg'],
            'pebble': _shift_rgb_hue(base['pebble'], h_soil * 0.4),
            'root': _shift_rgb_hue(base['root'], h_soil * 0.6),
            'flowers': [_shift_rgb_hue(c, h_gem) for c in base['flowers']],
            'geodes': [
                (
                    _shift_rgb_hue(m, h_gem),
                    _shift_rgb_hue(hi, h_gem),
                    _shift_rgb_hue(gl, h_gem),
                )
                for m, hi, gl in base['geodes']
            ],
            'mushrooms': [_shift_rgb_hue(c, h_gem) for c in base['mushrooms']],
            'fungus': _shift_rgb_hue(base['fungus'], h_gem),
        }

    def __make_world(self, biome_idx: int) -> _StratumWorld:
        rng = random.Random(random.randint(1, 10_000_000))
        return _StratumWorld(
            w=self.__w,
            h=self.__h,
            surface_y=self.__surface_y,
            biome_idx=biome_idx,
            biome=self.__get_biome(biome_idx),
            num_ants=self.__num_ants,
            dig_speed=self.__dig_speed,
            rng=rng,
        )

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        self.__sky_phase = (self.__sky_phase + dt / self.__sky_cycle_duration) % 1.0

        self.__update_weather(dt)
        self.__world.update(dt, self.__rain_intensity)

        # Smoothly scroll deeper into a new subterranean biome once this stratum is richly excavated!
        if not self.__transitioning:
            min_age = 68.0 / max(0.5, min(2.0, self.__dig_speed))
            max_age = 82.0 / max(0.5, min(2.0, self.__dig_speed))
            excavated = self.__world.excavated_fraction()
            if (self.__world.age >= min_age and excavated >= 0.24) or self.__world.age >= max_age:
                self.__transitioning = True
                self.__transition_t = 0.0
                self.__biome_idx += 1
                self.__next_world = self.__make_world(self.__biome_idx)
        else:
            self.__transition_t += dt
            if self.__next_world is not None:
                self.__next_world.update(dt, self.__rain_intensity)
            if self.__transition_t >= self.__transition_dur:
                if self.__next_world is not None:
                    self.__world = self.__next_world
                self.__next_world = None
                self.__transitioning = False
                self.__transition_t = 0.0

        # --- RENDER PASSES (all writes go in-place into self.__canvas!) ---
        zenith, horizon, star_vis, sun_vis, moon_vis, ambient = self.__sample_sky_state()
        self.__canvas[:] = 0.0

        self.__render_sky(zenith, horizon, star_vis, sun_vis, moon_vis)

        if not self.__transitioning or self.__next_world is None:
            self.__render_subterranean_world(self.__world, self.__canvas, ambient)
            self.__render_surface_details(self.__world, ambient, alpha=1.0)
        else:
            u = _smoothstep(0.0, 1.0, self.__transition_t / self.__transition_dur)
            sy = self.__surface_y
            sub_h = self.__h - sy

            self.__sub_buf_a[:] = 0.0
            self.__sub_buf_b[:] = 0.0
            self.__render_subterranean_world(self.__world, self.__sub_buf_a, ambient)
            self.__render_subterranean_world(self.__next_world, self.__sub_buf_b, ambient)

            shift = u * float(sub_h)
            ishift = int(math.floor(shift))
            frac = shift - ishift

            # Smooth subpixel vertical geological descent with soft 2px seam blend
            for y in range(sy, self.__h):
                src_f = (y - sy) + shift
                i0 = int(math.floor(src_f))
                i1 = i0 + 1
                for idx_row, weight in ((i0, 1.0 - frac), (i1, frac)):
                    if weight < 1e-4:
                        continue
                    if idx_row < sub_h - 1:
                        self.__canvas[y, :, :] += self.__sub_buf_a[sy + idx_row, :, :] * weight
                    elif idx_row == sub_h - 1:
                        # Feathered geological seam between old bedrock & fresh topsoil
                        mix = (
                            self.__sub_buf_a[sy + sub_h - 1, :, :] * 0.55
                            + self.__sub_buf_b[sy, :, :] * 0.45
                        )
                        self.__canvas[y, :, :] += mix * weight
                    else:
                        ny = sy + min(sub_h - 1, idx_row - sub_h)
                        self.__canvas[y, :, :] += self.__sub_buf_b[ny, :, :] * weight

            self.__render_surface_details(self.__world, ambient, alpha=1.0 - u)
            self.__render_surface_details(self.__next_world, ambient, alpha=u)

        self.__render_rain()

        frame = np.clip(self.__canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    # ------------------------------------------------------------------
    # SKY & WEATHER
    # ------------------------------------------------------------------

    def __sample_sky_state(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float, float]:
        p = self.__sky_phase
        kfs = self._SKY_KEYFRAMES
        for i in range(len(kfs) - 1):
            p0, z0, h0, st0, su0, m0, a0 = kfs[i]
            p1, z1, h1, st1, su1, m1, a1 = kfs[i + 1]
            if p0 <= p <= p1:
                u = _smoothstep(p0, p1, p)
                return (
                    _lerp_rgb(z0, z1, u),
                    _lerp_rgb(h0, h1, u),
                    st0 * (1.0 - u) + st1 * u,
                    su0 * (1.0 - u) + su1 * u,
                    m0 * (1.0 - u) + m1 * u,
                    a0 * (1.0 - u) + a1 * u,
                )
        _, z, h, st, su, m, a = kfs[0]
        return z, h, st, su, m, a

    def __update_weather(self, dt: float):
        for cl in self.__clouds:
            cl['x'] += cl['vx'] * dt
            if cl['x'] > self.__w + cl['rx'] + 4.0:
                cl['x'] = -cl['rx'] - 3.0

        self.__rain_timer -= dt
        if self.__rain_timer <= 0.0:
            if self.__rain_target > 0.0:
                self.__rain_target = 0.0
                self.__rain_timer = random.uniform(42.0, 60.0)
            else:
                self.__rain_target = random.uniform(0.68, 0.92)
                self.__rain_timer = random.uniform(11.0, 15.0)

        self.__rain_intensity += (self.__rain_target - self.__rain_intensity) * min(1.0, dt * 0.85)
        if self.__rain_intensity < 0.01 and self.__rain_target == 0.0:
            self.__rain_intensity = 0.0

        if self.__rain_intensity > 0.05:
            target_drops = max(6, int(self.__w * 0.34 * self.__rain_intensity))
            while len(self.__raindrops) < target_drops:
                self.__raindrops.append({
                    'x': random.uniform(0.0, float(self.__w)),
                    'y': random.uniform(-2.0, float(self.__surface_y)),
                    'speed': random.uniform(14.0, 21.0),
                    'alpha': random.uniform(0.55, 0.95),
                })

        alive: list[dict[str, float]] = []
        for drop in self.__raindrops:
            drop['x'] -= drop['speed'] * 0.24 * dt
            drop['y'] += drop['speed'] * dt
            if drop['y'] < float(self.__surface_y):
                alive.append(drop)
            elif self.__rain_intensity > 0.05:
                drop['x'] = random.uniform(0.0, float(self.__w + 4))
                drop['y'] = random.uniform(-2.0, 0.0)
                alive.append(drop)
        self.__raindrops = alive

    def __render_sky(
        self,
        zenith: tuple[float, float, float],
        horizon: tuple[float, float, float],
        star_vis: float,
        sun_vis: float,
        moon_vis: float,
    ):
        w = self.__w
        sy = self.__surface_y
        now = self.__time
        rain_dim = 1.0 - self.__rain_intensity * 0.38

        for y in range(sy):
            t = y / max(1.0, float(sy - 1))
            r = (zenith[0] * (1.0 - t) + horizon[0] * t) * rain_dim
            g = (zenith[1] * (1.0 - t) + horizon[1] * t) * rain_dim
            b = (zenith[2] * (1.0 - t) + horizon[2] * t) * (1.0 - self.__rain_intensity * 0.22)
            self.__canvas[y, :, 0] = r
            self.__canvas[y, :, 1] = g
            self.__canvas[y, :, 2] = b

        # Twinkling night stars
        eff_stars = star_vis * (1.0 - self.__rain_intensity * 0.80)
        if eff_stars > 0.04:
            for st in self.__stars:
                tw = 0.58 + 0.42 * math.sin(now * st['speed'] + st['phase'])
                b = st['base_b'] * tw * eff_stars
                sx, y_s = st['x'], st['y']
                if 0 <= sx < w and 0 <= y_s < sy:
                    c = st['color']
                    self.__canvas[y_s, sx, 0] += c[0] * b
                    self.__canvas[y_s, sx, 1] += c[1] * b
                    self.__canvas[y_s, sx, 2] += c[2] * b

        # Drifting Sun (day -> golden dusk)
        eff_sun = sun_vis * (1.0 - self.__rain_intensity * 0.72)
        if eff_sun > 0.03:
            arc = max(0.0, min(1.0, (self.__sky_phase - 0.02) / 0.52))
            sun_x = w * (0.14 + arc * 0.72)
            sun_y = max(0.9, (sy - 1.5) - math.sin(arc * math.pi) * max(1.2, sy - 2.3))
            dusk_warm = abs(arc - 0.5) * 2.0
            sun_col = _lerp_rgb((255, 246, 175), (255, 158, 68), dusk_warm ** 1.6)
            self.__draw_celestial_glow(sun_x, sun_y, 1.35 if not self.__small else 0.9, sun_col, eff_sun, crescent=False)

        # Glowing Crescent Moon (kept cleanly framed off-center over twilight/night sky)
        eff_moon = moon_vis * (1.0 - self.__rain_intensity * 0.75)
        if eff_moon > 0.03:
            arc = max(0.0, min(1.0, (self.__sky_phase - 0.54) / 0.42))
            moon_x = w * (0.12 + arc * 0.74)
            moon_y = max(1.0, (sy - 1.7) - math.sin(arc * math.pi) * max(1.0, sy - 2.6))
            self.__draw_celestial_glow(moon_x, moon_y, 1.45 if not self.__small else 0.9, (242, 246, 255), eff_moon, crescent=True)

        # Soft drifting clouds
        cloud_tint = _lerp_rgb(
            (244, 248, 254),
            (68, 80, 108),
            max(star_vis * 0.85, self.__rain_intensity * 0.74),
        )
        if 0.42 <= self.__sky_phase <= 0.58:
            dusk_u = 1.0 - abs(self.__sky_phase - 0.50) / 0.08
            cloud_tint = _lerp_rgb(cloud_tint, (255, 176, 122), dusk_u * 0.68)
        for cl in self.__clouds:
            cx, cy, rx = cl['x'], cl['y'], cl['rx']
            x0 = max(0, int(math.floor(cx - rx - 1)))
            x1 = min(w - 1, int(math.ceil(cx + rx + 1)))
            for y in range(max(0, int(cy - 1)), min(sy, int(cy + 2))):
                dy = (y - cy) * 1.6
                for x in range(x0, x1 + 1):
                    dx = (x - cx) / max(1.0, rx)
                    d2 = dx * dx + dy * dy
                    if d2 < 1.0:
                        a = ((1.0 - d2) ** 1.4) * (0.42 + self.__rain_intensity * 0.25)
                        inv = 1.0 - a
                        self.__canvas[y, x, 0] = self.__canvas[y, x, 0] * inv + cloud_tint[0] * a
                        self.__canvas[y, x, 1] = self.__canvas[y, x, 1] * inv + cloud_tint[1] * a
                        self.__canvas[y, x, 2] = self.__canvas[y, x, 2] * inv + cloud_tint[2] * a

    def __draw_celestial_glow(
        self,
        cx: float,
        cy: float,
        radius: float,
        col: tuple[float, float, float],
        alpha: float,
        crescent: bool,
    ):
        w = self.__w
        sy = self.__surface_y
        halo_r = radius + 2.5
        x0 = max(0, int(math.floor(cx - halo_r)))
        x1 = min(w - 1, int(math.ceil(cx + halo_r)))
        y0 = max(0, int(math.floor(cy - halo_r)))
        y1 = min(sy - 1, int(math.ceil(cy + halo_r)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                d = math.hypot(x - cx, y - cy)
                if d > halo_r:
                    continue
                halo = math.exp(-(d * d) / max(1.5, radius * 2.0)) * (0.26 if crescent else 0.38)
                disk = max(0.0, min(1.0, (radius + 0.35 - d) / 0.80))
                if crescent and disk > 0.0:
                    sd = math.hypot((x - (cx + radius * 0.62)), (y - (cy - radius * 0.14)))
                    cut = max(0.0, min(1.0, (sd - radius * 0.78) / 0.45))
                    disk *= cut
                strength = (halo + disk * 0.96) * alpha
                self.__canvas[y, x, 0] += col[0] * strength
                self.__canvas[y, x, 1] += col[1] * strength
                self.__canvas[y, x, 2] += col[2] * strength

    def __render_rain(self):
        if not self.__raindrops:
            return
        w = self.__w
        sy = self.__surface_y
        for drop in self.__raindrops:
            x = int(round(drop['x']))
            y = int(round(drop['y']))
            a = drop['alpha']
            if 0 <= x < w and 0 <= y < sy:
                self.__canvas[y, x, 0] += 155.0 * a
                self.__canvas[y, x, 1] += 210.0 * a
                self.__canvas[y, x, 2] += 255.0 * a
                # Crisp slanted 2px rain streak
                tx, ty = x + 1, y - 1
                if 0 <= tx < w and 0 <= ty < sy:
                    self.__canvas[ty, tx, 0] += 75.0 * a
                    self.__canvas[ty, tx, 1] += 118.0 * a
                    self.__canvas[ty, tx, 2] += 165.0 * a
            if 0 <= x < w and y == sy - 1 and a > 0.58:
                self.__canvas[sy, x, 0] += 62.0 * a
                self.__canvas[sy, x, 1] += 96.0 * a
                self.__canvas[sy, x, 2] += 132.0 * a

    # ------------------------------------------------------------------
    # SURFACE DETAILS (GRASS, ANTHILL, WILDFLOWERS, SURFACE ANTS & FOOD)
    # ------------------------------------------------------------------

    def __render_surface_details(self, world: _StratumWorld, ambient: float, alpha: float):
        if alpha <= 0.01:
            return
        w = self.__w
        sy = self.__surface_y
        now = self.__time
        biome = world.biome
        light = 0.46 + 0.54 * ambient

        g_top = biome['grass_top']
        g_dark = biome['grass_dark']
        g_acc = biome['grass_accent']
        m_col = biome['mound']
        m_hi = biome['mound_hi']

        # Grass crust row (y = sy) — leave entrance doorway dark!
        for x in range(w):
            if x == world.entrance_x:
                self.__blend_px(self.__canvas, x, sy, biome['tunnel_bg'], alpha)
                continue
            v = world.grass_var[x]
            wet = world.wetness[sy, x]
            lum = (1.0 + v) * light * (1.0 - wet * 0.22)
            # Subtle fallen-leaf / mossy accent flecks along the surface crust
            if (x * 11 + world.biome_idx * 5) % 7 == 0:
                base_g = _lerp_rgb(g_top, g_acc, 0.55)
            else:
                base_g = _lerp_rgb(g_top, g_dark, 0.26)
            self.__blend_px(self.__canvas, x, sy, (base_g[0] * lum, base_g[1] * lum, base_g[2] * lum), alpha)

            if not self.__small and abs(x - world.entrance_x) > 4 and ((x * 7 + world.biome_idx * 3) % 5 == 0):
                self.__blend_px(
                    self.__canvas,
                    x,
                    sy - 1,
                    (g_top[0] * light * 0.85, g_top[1] * light * 0.94, g_top[2] * light * 0.82),
                    alpha * 0.62,
                )

        # Pointed sandy anthill mound flanking the entrance
        for x in range(w):
            mh = world.mound_height[x]
            if mh <= 0.15:
                continue
            wet = world.wetness[sy, x]
            m_lit = light * (1.0 - wet * 0.30)
            self.__blend_px(
                self.__canvas,
                x,
                sy,
                (m_col[0] * m_lit, m_col[1] * m_lit, m_col[2] * m_lit),
                alpha,
            )
            levels = int(math.floor(mh))
            rem = mh - levels
            for lv in range(1, levels + 1):
                py = sy - lv
                if py >= 0:
                    c = m_hi if lv == levels else m_col
                    self.__blend_px(
                        self.__canvas,
                        x,
                        py,
                        (c[0] * m_lit, c[1] * m_lit, c[2] * m_lit),
                        alpha,
                    )
            if rem > 0.25 and (sy - levels - 1) >= 0:
                py = sy - levels - 1
                self.__blend_px(
                    self.__canvas,
                    x,
                    py,
                    (m_hi[0] * m_lit, m_hi[1] * m_lit, m_hi[2] * m_lit),
                    alpha * rem * 0.82,
                )

        # Swaying wildflowers & post-rain sprouts
        for fl in world.wildflowers:
            fx = fl['x']
            growth = fl['growth']
            sway = math.sin(now * fl['speed'] + fl['phase'])
            tip_dx = 1 if sway > 0.68 else (-1 if sway < -0.68 else 0)
            stem_col = (g_top[0] * light * 0.85, g_top[1] * light * 1.05, g_top[2] * light * 0.85)
            fcol = fl['color']
            fl_lit = (
                fcol[0] * (0.60 + 0.40 * ambient),
                fcol[1] * (0.60 + 0.40 * ambient),
                fcol[2] * (0.60 + 0.40 * ambient),
            )
            if fl['height'] >= 2 and growth > 0.55 and sy - 2 >= 0:
                self.__blend_px(self.__canvas, fx, sy - 1, stem_col, alpha * growth)
                self.__blend_px(self.__canvas, max(0, min(w - 1, fx + tip_dx)), sy - 2, fl_lit, alpha * growth)
            elif sy - 1 >= 0:
                self.__blend_px(self.__canvas, fx, sy - 1, fl_lit, alpha * growth)

        # Surface food crumbs / golden seeds / berries
        for item in world.surface_food:
            fx = int(round(item['x']))
            fy = int(round(item['y']))
            c = item['color']
            fl_lit = 0.72 + 0.28 * ambient
            self.__blend_px(self.__canvas, fx, fy, (c[0] * fl_lit, c[1] * fl_lit, c[2] * fl_lit), alpha)

        # Surface-level ants (marching on grass & climbing anthill slopes!)
        for ant in world.ants:
            if ant['y'] < float(sy - 0.1):
                self.__draw_ant(self.__canvas, ant, alpha=alpha, surface=True, ambient=ambient)

    # ------------------------------------------------------------------
    # SUBTERRANEAN CROSS-SECTION RENDERER
    # ------------------------------------------------------------------

    def __render_subterranean_world(self, world: _StratumWorld, target: np.ndarray, ambient: float):
        w, h, sy = self.__w, self.__h, self.__surface_y
        now = self.__time
        biome = world.biome
        cell = world.cell

        # 1. Vectorized stratified soil base + wet topsoil darkening + tunnel rim bevels!
        soil_slice = world.soil_base_rgb[sy:h, :, :]
        wet_factor = (1.0 - world.wetness[sy:h, :] * 0.44)[:, :, np.newaxis]
        sub_light = 0.86 + 0.14 * ambient
        target[sy:h, :, :] = soil_slice * wet_factor * sub_light

        rim = world.rim_mask[sy:h, :]
        target[sy:h, :, :][rim] *= 0.76
        flr = world.floor_mask[sy:h, :]
        target[sy:h, :, :][flr] *= 1.14

        # Volcanic magma veins softly pulsing in obsidian bedrock
        if biome['kind'] == 'volcanic' and np.any(world.magma_mask[sy:h, :]):
            pulse = 0.55 + 0.45 * math.sin(now * 2.1)
            mag = world.magma_mask[sy:h, :]
            target[sy:h, :, 0][mag] = 185.0 + 70.0 * pulse
            target[sy:h, :, 1][mag] = 52.0 + 48.0 * pulse
            target[sy:h, :, 2][mag] = 14.0

        # 2. Fill excavated tunnels with deep warm-dark interior backdrop (maximum ant contrast!)
        tun_mask = (cell[sy:h, :] == _CELL_TUNNEL)
        tbg = biome['tunnel_bg']
        target[sy:h, :, 0][tun_mask] = tbg[0]
        target[sy:h, :, 1][tun_mask] = tbg[1]
        target[sy:h, :, 2][tun_mask] = tbg[2]

        # Subtle overhanging root tendrils inside excavated topsoil tunnels
        root_in_tun = world.root_mask[sy:h, :] & tun_mask
        if np.any(root_in_tun):
            rc = biome['root']
            target[sy:h, :, 0][root_in_tun] = rc[0] * 0.65
            target[sy:h, :, 1][root_in_tun] = rc[1] * 0.65
            target[sy:h, :, 2][root_in_tun] = rc[2] * 0.65

        # 3. Buried & Discovered Underground Wonders!
        for g in world.geodes:
            rev = g['reveal']
            main_c = g['main']
            hi_c = g['hi']
            glow_c = g['glow']
            pulse = 0.80 + 0.20 * math.sin(now * 2.6 + g['phase'])

            if rev > 0.05:
                gr = 3.8 if not self.__small else 2.4
                gx0 = max(0, int(g['cx'] - gr))
                gx1 = min(w - 1, int(g['cx'] + gr))
                gy0 = max(sy, int(g['cy'] - gr))
                gy1 = min(h - 1, int(g['cy'] + gr))
                for py in range(gy0, gy1 + 1):
                    for px in range(gx0, gx1 + 1):
                        if cell[py, px] == _CELL_GEODE:
                            continue
                        d = math.hypot(px - g['cx'], py - g['cy'])
                        if d <= gr:
                            atten = ((1.0 - d / gr) ** 1.55) * rev * pulse
                            mult = 0.56 if cell[py, px] == _CELL_TUNNEL else 0.22
                            target[py, px, 0] += glow_c[0] * atten * mult
                            target[py, px, 1] += glow_c[1] * atten * mult
                            target[py, px, 2] += glow_c[2] * atten * mult

            for gx, gy, is_hi in g['cells']:
                vis = 0.34 + 0.66 * rev
                sparkle = (0.82 + 0.18 * math.sin(now * 4.8 + gx * 1.7 + gy)) if is_hi else pulse
                c = hi_c if (is_hi and rev > 0.20) else main_c
                soil_c = world.soil_base_rgb[gy, gx]
                target[gy, gx, 0] = soil_c[0] * (1.0 - vis) + c[0] * vis * sparkle
                target[gy, gx, 1] = soil_c[1] * (1.0 - vis) + c[1] * vis * sparkle
                target[gy, gx, 2] = soil_c[2] * (1.0 - vis) + c[2] * vis * sparkle

        # Pale Fossil (spiral ammonite / dino skeleton)
        if world.fossil is not None:
            fos = world.fossil
            rev = fos['reveal']
            vis = 0.44 + 0.56 * rev
            for fx, fy, is_hi in fos['cells']:
                bone = (242.0, 232.0, 202.0) if is_hi else (194.0, 178.0, 148.0)
                soil_c = world.soil_base_rgb[fy, fx]
                target[fy, fx, 0] = soil_c[0] * (1.0 - vis) + bone[0] * vis
                target[fy, fx, 1] = soil_c[1] * (1.0 - vis) + bone[1] * vis
                target[fy, fx, 2] = soil_c[2] * (1.0 - vis) + bone[2] * vis

        # Buried Gold Coins / Ancient Relic
        if world.relic is not None:
            rel = world.relic
            rev = rel['reveal']
            glint = max(0.0, math.sin(now * 3.8 + rel['phase'])) ** 5
            if rev > 0.05:
                for py in range(max(sy, rel['cy'] - 2), min(h, rel['cy'] + 3)):
                    for px in range(max(0, rel['cx'] - 2), min(w, rel['cx'] + 4)):
                        if cell[py, px] == _CELL_TUNNEL:
                            d = math.hypot(px - rel['cx'], py - rel['cy'])
                            if d <= 2.8:
                                a = (1.0 - d / 2.8) * rev * (0.36 + 0.22 * glint)
                                target[py, px, 0] += 255.0 * a
                                target[py, px, 1] += 200.0 * a
                                target[py, px, 2] += 54.0 * a
            for rx, ry, is_hi in rel['cells']:
                vis = 0.38 + 0.62 * rev
                soil_c = world.soil_base_rgb[ry, rx]
                gold = (255.0, 250.0, 200.0) if (is_hi and glint > 0.40 and rev > 0.2) else (
                    (255.0, 218.0, 62.0) if is_hi else (222.0, 162.0, 34.0)
                )
                target[ry, rx, 0] = soil_c[0] * (1.0 - vis) + gold[0] * vis
                target[ry, rx, 1] = soil_c[1] * (1.0 - vis) + gold[1] * vis
                target[ry, rx, 2] = soil_c[2] * (1.0 - vis) + gold[2] * vis

        # 4. Cultivated Fungus Garden (softly glowing emerald-cyan coral chamber!)
        fg = world.fungus_garden
        fg_col = biome['fungus']
        for node in fg['nodes']:
            nx, ny = node['x'], node['y']
            pulse = 0.74 + 0.26 * math.sin(now * 2.2 + node['phase'])
            tier_b = 1.06 if node['tier'] == 1 else 0.78
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    py, px = ny + dy, nx + dx
                    if sy <= py < h and 0 <= px < w and cell[py, px] == _CELL_TUNNEL:
                        if dx == 0 and dy == 0:
                            target[py, px, 0] = fg_col[0] * pulse * tier_b
                            target[py, px, 1] = fg_col[1] * pulse * tier_b
                            target[py, px, 2] = fg_col[2] * pulse * tier_b
                        else:
                            g_a = 0.16 * pulse
                            target[py, px, 0] += fg_col[0] * g_a
                            target[py, px, 1] += fg_col[1] * g_a
                            target[py, px, 2] += fg_col[2] * g_a

        # 5. Food Vault Stash (visible piled golden seeds & berries!)
        for sx, sy_p, scol in world.food_vault['stash']:
            if sy <= sy_p < h and 0 <= sx < w:
                target[sy_p, sx, 0] = scol[0]
                target[sy_p, sx, 1] = scol[1]
                target[sy_p, sx, 2] = scol[2]
                if sy_p - 1 >= sy and cell[sy_p - 1, sx] == _CELL_TUNNEL:
                    target[sy_p - 1, sx, 0] += scol[0] * 0.13
                    target[sy_p - 1, sx, 1] += scol[1] * 0.13
                    target[sy_p - 1, sx, 2] += scol[2] * 0.10

        # 6. Bioluminescent Cavern Mushrooms sprouting in chambers!
        for m in world.mushrooms:
            mx, my = m['x'], m['y']
            gr = m['growth']
            cap = m['cap']
            pulse = (0.76 + 0.24 * math.sin(now * 2.4 + m['phase'])) * gr
            for dy in (-2, -1, 0):
                for dx in (-2, -1, 0, 1, 2):
                    py, px = my + dy, mx + dx
                    if sy <= py < h and 0 <= px < w and cell[py, px] == _CELL_TUNNEL:
                        d = math.hypot(dx, dy + 0.8)
                        if d < 2.2:
                            a = (1.0 - d / 2.2) * 0.30 * pulse
                            target[py, px, 0] += cap[0] * a
                            target[py, px, 1] += cap[1] * a
                            target[py, px, 2] += cap[2] * a
            if gr > 0.35 and my - 1 >= sy and cell[my - 1, mx] == _CELL_TUNNEL:
                target[my, mx, 0] = 178.0 * gr
                target[my, mx, 1] = 205.0 * gr
                target[my, mx, 2] = 198.0 * gr
                target[my - 1, mx, 0] = cap[0] * pulse
                target[my - 1, mx, 1] = cap[1] * pulse
                target[my - 1, mx, 2] = cap[2] * pulse
                # Tiny domed cap shoulder if chamber has space
                if not self.__small and mx + 1 < w and cell[my - 1, mx + 1] == _CELL_TUNNEL:
                    target[my - 1, mx + 1, 0] = cap[0] * pulse * 0.72
                    target[my - 1, mx + 1, 1] = cap[1] * pulse * 0.72
                    target[my - 1, mx + 1, 2] = cap[2] * pulse * 0.72
            else:
                target[my, mx, 0] = cap[0] * pulse
                target[my, mx, 1] = cap[1] * pulse
                target[my, mx, 2] = cap[2] * pulse

        # 7. Royal Nursery Eggs & Golden-Amber Queen!
        q = world.queen
        q_cx, q_cy = q['cx'], q['cy']
        for dy in (-2, -1, 0, 1):
            for dx in (-3, -2, -1, 0, 1, 2, 3):
                py, px = q_cy + dy, q_cx + dx
                if sy <= py < h and 0 <= px < w and cell[py, px] == _CELL_TUNNEL:
                    d = math.hypot(dx * 0.75, dy)
                    if d < 2.8:
                        a = (1.0 - d / 2.8) * 0.16
                        target[py, px, 0] += 255.0 * a
                        target[py, px, 1] += 165.0 * a
                        target[py, px, 2] += 65.0 * a

        for egg in q['eggs']:
            ex_p, ey_p = egg['x'], egg['y']
            p_e = 0.78 + 0.22 * math.sin(now * 2.5 + egg['phase'])
            target[ey_p, ex_p, 0] = 248.0 * p_e
            target[ey_p, ex_p, 1] = 238.0 * p_e
            target[ey_p, ex_p, 2] = 208.0 * p_e

        breath = 0.88 + 0.12 * math.sin(now * 1.9 + q['phase'])
        if self.__small:
            self.__set_px(target, q_cx, q_cy, (255.0 * breath, 188.0 * breath, 52.0 * breath))
            self.__set_px(target, q_cx + 1, q_cy, (238.0 * breath, 128.0 * breath, 32.0 * breath))
        else:
            self.__set_px(target, q_cx - 1, q_cy, (255.0 * breath, 148.0 * breath, 48.0 * breath))
            self.__set_px(target, q_cx, q_cy, (255.0 * breath, 202.0 * breath, 68.0 * breath))
            self.__set_px(target, q_cx + 1, q_cy, (245.0 * breath, 162.0 * breath, 42.0 * breath))
            self.__set_px(target, q_cx + 2, q_cy, (224.0 * breath, 118.0 * breath, 30.0 * breath))
            if q_cy - 1 >= sy and cell[q_cy - 1, q_cx + 1] == _CELL_TUNNEL:
                self.__set_px(target, q_cx + 1, q_cy - 1, (255.0 * breath, 222.0 * breath, 96.0 * breath))

        # 8. Falling digging dust motes
        for dp in world.dust_particles:
            fade = max(0.0, 1.0 - dp['age'] / dp['life'])
            px = int(round(dp['x']))
            py = int(round(dp['y']))
            if 0 <= px < w and sy <= py < h:
                c = dp['color']
                target[py, px, 0] = target[py, px, 0] * (1.0 - fade) + c[0] * fade
                target[py, px, 1] = target[py, px, 1] * (1.0 - fade) + c[1] * fade
                target[py, px, 2] = target[py, px, 2] * (1.0 - fade) + c[2] * fade

        # 9. Living Subterranean Worker Ants!
        for ant in world.ants:
            if ant['y'] >= float(sy - 0.1):
                self.__draw_ant(target, ant, alpha=1.0, surface=False, ambient=ambient)

    def __draw_ant(
        self,
        target: np.ndarray,
        ant: dict[str, Any],
        alpha: float,
        surface: bool,
        ambient: float,
    ):
        """Render a crisp 2-pixel crawling ant silhouette + visible carried cargo."""
        w, h = self.__w, self.__h
        ax, ay = ant['x'], ant['y']
        hx = int(round(ax))
        hy = int(round(ay))
        if hx < 0 or hx >= w or hy < 0 or hy >= h:
            return

        role = ant['role']
        tint = ant['tint']
        lit = (0.74 + 0.26 * ambient) if surface else 1.0

        # High-contrast warm russet/crimson/amber palettes (sharp on both dark tunnels & green grass!)
        if role == 'digger':
            head_c = (255.0 * lit, 114.0 * tint * lit, 42.0 * lit)
            body_c = (168.0 * lit, 44.0 * tint * lit, 22.0 * lit)
        elif role == 'forager':
            head_c = (255.0 * lit, 74.0 * tint * lit, 54.0 * lit)
            body_c = (162.0 * lit, 30.0 * tint * lit, 28.0 * lit)
        else:
            head_c = (255.0 * lit, 168.0 * tint * lit, 62.0 * lit)
            body_c = (176.0 * lit, 82.0 * tint * lit, 26.0 * lit)

        dx = ant['dir_x']
        dy = ant['dir_y']
        step_x = 1 if dx > 0.2 else (-1 if dx < -0.2 else 0)
        step_y = 1 if dy > 0.2 else (-1 if dy < -0.2 else 0)

        if not self.__small:
            bx = hx - step_x
            by = hy if surface else (hy - step_y)
            if 0 <= bx < w and 0 <= by < h:
                self.__blend_px(target, bx, by, body_c, alpha * 0.90)

        self.__blend_px(target, hx, hy, head_c, alpha)

        if ant['carrying'] is not None:
            cc = ant['cargo_color']
            cx_p = hx + step_x
            cy_p = (hy - 1) if surface else (hy + step_y)
            if 0 <= cx_p < w and 0 <= cy_p < h:
                self.__blend_px(target, cx_p, cy_p, (cc[0] * lit, cc[1] * lit, cc[2] * lit), alpha)
            elif hy - 1 >= 0:
                self.__blend_px(target, hx, hy - 1, (cc[0] * lit, cc[1] * lit, cc[2] * lit), alpha)

    def __set_px(self, target: np.ndarray, x: int, y: int, rgb: tuple[float, float, float]):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            target[y, x, 0] = rgb[0]
            target[y, x, 1] = rgb[1]
            target[y, x, 2] = rgb[2]

    def __blend_px(
        self,
        target: np.ndarray,
        x: int,
        y: int,
        rgb: tuple[float, float, float],
        alpha: float,
    ):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            a = max(0.0, min(1.0, alpha))
            inv = 1.0 - a
            target[y, x, 0] = target[y, x, 0] * inv + rgb[0] * a
            target[y, x, 1] = target[y, x, 1] * inv + rgb[1] * a
            target[y, x, 2] = target[y, x, 2] * inv + rgb[2] * a

    @classmethod
    def get_id(cls) -> str:
        return 'ant_farm'

    @classmethod
    def get_name(cls) -> str:
        return 'Ant Farm'

    @classmethod
    def get_description(cls) -> str:
        return 'Living pixel ant colony excavating subterranean worlds'
