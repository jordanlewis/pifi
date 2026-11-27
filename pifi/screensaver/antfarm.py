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

# Hoisted constant colors & lookup tables (avoid per-frame tuple/array allocations)
_BONE_HI: tuple[float, float, float] = (242.0, 232.0, 202.0)
_BONE_LO: tuple[float, float, float] = (194.0, 178.0, 148.0)
_GOLD_FLASH: tuple[float, float, float] = (255.0, 250.0, 200.0)
_GOLD_HI: tuple[float, float, float] = (255.0, 218.0, 62.0)
_GOLD_LO: tuple[float, float, float] = (222.0, 162.0, 34.0)
_SUN_DAY: tuple[float, float, float] = (255.0, 246.0, 175.0)
_SUN_DUSK: tuple[float, float, float] = (255.0, 158.0, 68.0)
_MOON_COL: tuple[float, float, float] = (242.0, 246.0, 255.0)
_CLOUD_DAY: tuple[float, float, float] = (244.0, 248.0, 254.0)
_CLOUD_DARK: tuple[float, float, float] = (68.0, 80.0, 108.0)
_CLOUD_DUSK: tuple[float, float, float] = (255.0, 176.0, 122.0)

_MUSHROOM_GLOW_OFFSETS: tuple[tuple[int, int, float], ...] = tuple(
    (dx, dy, (1.0 - math.hypot(dx, dy + 0.8) / 2.2) * 0.30)
    for dy in (-2, -1, 0)
    for dx in (-2, -1, 0, 1, 2)
    if math.hypot(dx, dy + 0.8) < 2.2
)

_NEIGHBORS_4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_NEIGHBORS_8: tuple[tuple[int, int], ...] = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)

_F32_ZERO = np.float32(0.0)
_F32_ONE = np.float32(1.0)
_F32_255 = np.float32(255.0)
_F32_WET_SOIL = np.float32(0.44)
_F32_WET_GRASS = np.float32(0.22)
_F32_WET_PERC = np.float32(0.82)
_F32_SEAM_A = np.float32(0.55)
_F32_SEAM_B = np.float32(0.45)
_RIM_MULT = 0.76
_FLOOR_MULT = 0.76 * 1.14


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = (x - edge0) / (edge1 - edge0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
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
    u = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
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
        self.sub_h = h - surface_y
        self.biome_idx = biome_idx
        self.biome = biome
        self.dig_speed = dig_speed
        self.rng = rng

        self.small = (w < 48) or (h < 24)
        self.entrance_x = max(4, min(w - 5, w // 2 + rng.randint(-2, 2)))
        self.bedrock_y = h - (2 if h >= 24 else 1)
        self.wet_max_y = min(self.bedrock_y, surface_y + 6)
        self.wet_h = max(0, self.wet_max_y - surface_y)

        self.cell = np.full((h, w), _CELL_DIRT, dtype=np.uint8)
        self.cell[:surface_y, :] = _CELL_SKY
        self.cell[self.bedrock_y:, :] = _CELL_BEDROCK
        self.cell_flat = bytearray(self.cell.tobytes())

        self.soil_base_rgb = np.zeros((h, w, 3), dtype=np.float32)
        self.root_mask = np.zeros((h, w), dtype=bool)
        self.root_flat = bytearray(w * h)
        self.magma_mask = np.zeros((h, w), dtype=bool)
        self.magma_offs: list[int] = []
        self.wetness = np.zeros((h, w), dtype=np.float32)
        self.has_wetness = False
        self.wet_dirty = False
        self._wet_mult_buf = np.ones((max(1, self.wet_h), w, 1), dtype=np.float32)

        # Store timestamp when each tunnel pixel was carved (avoids per-tick tunnel_age += dt!)
        self.tunnel_carved_at = np.full((h, w), -20.0, dtype=np.float32)
        self.rim_mask = np.zeros((h, w), dtype=bool)
        self.floor_mask = np.zeros((h, w), dtype=bool)
        self.tunnel_coords: list[tuple[int, int]] = []

        # Cached subterranean layer (float32) + zero-copy memoryviews
        self.soil_unlit_rgb = np.zeros((self.sub_h, w, 3), dtype=np.float32)
        self.tunnel_layer_rgb = np.zeros((self.sub_h, w, 3), dtype=np.float32)
        self.tunnel_mask_3d = np.zeros((self.sub_h, w, 1), dtype=bool)
        self.sub_cached_rgb = np.zeros((self.sub_h, w, 3), dtype=np.float32)
        self.soil_base_mv: Any = memoryview(self.soil_base_rgb.ravel())
        self.soil_unlit_mv: Any = memoryview(self.soil_unlit_rgb.ravel())
        self.sub_cached_mv: Any = memoryview(self.sub_cached_rgb.ravel())
        self._cached_sub_light = -1.0
        self._cache_ready = False

        tbg = biome['tunnel_bg']
        self.tunnel_bg_tuple: tuple[float, float, float] = (float(tbg[0]), float(tbg[1]), float(tbg[2]))
        self.tunnel_bg_f32 = np.array(self.tunnel_bg_tuple, dtype=np.float32)
        rc = biome['root']
        self.root_tun_tuple: tuple[float, float, float] = (rc[0] * 0.65, rc[1] * 0.65, rc[2] * 0.65)

        self.mound_height: list[float] = [0.0] * w
        self.mound_x_lo = max(0, self.entrance_x - (3 if not self.small else 2))
        self.mound_x_hi = min(w, self.entrance_x + (4 if not self.small else 3))
        self.mound_dirt_total = 0.0
        self.grass_var: list[float] = [rng.uniform(-0.14, 0.14) for _ in range(w)]
        self.grass_base_rgb = np.zeros((w, 3), dtype=np.float32)
        self.grass_cached_row = np.zeros((w, 3), dtype=np.float32)
        self.cached_grass_light = -1.0
        self.grass_blade_xs: list[int] = []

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
        self.vault_render_stash: list[tuple[int, int, int, float, float, float]] = []
        self.fungus_garden: dict[str, Any] = {'cx': 0, 'cy': 0, 'cells': [], 'biomass': 0.55, 'nodes': []}
        self.queen: dict[str, Any] = {'cx': 0, 'cy': 0, 'phase': 0.0, 'eggs': []}
        self.queen_glow_cells: list[tuple[int, int, float, float, float]] = []

        self.ants: list[dict[str, Any]] = []
        self._nav_queue: deque[str | int] = deque()
        self._nav_pending: set[str | int] = set()
        size = w * h
        self.dist_surface: list[int] = [_INF_DIST] * size
        self.dist_vault: list[int] = [_INF_DIST] * size
        self.dist_fungus: list[int] = [_INF_DIST] * size
        self.dist_queen: list[int] = [_INF_DIST] * size
        self.tip_dists: list[list[int]] = []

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
        self._init_static_caches()
        self.rebuild_navigation()
        self._cache_ready = True

    def _build_soil_and_roots(self):
        """Vectorized stratified earth generation with wavy horizons, pebbles & roots."""
        w, h, sy = self.w, self.h, self.surface_y
        rng = self.rng
        np_rng = np.random.default_rng(rng.randint(1, 2**31 - 1))
        layers = [np.array(c, dtype=np.float32) for c in self.biome['soil_layers']]
        sub_h = max(1, h - sy)

        p1 = rng.uniform(0.0, 2.0 * math.pi)
        p2 = rng.uniform(0.0, 2.0 * math.pi)
        p3 = rng.uniform(0.0, 2.0 * math.pi)

        yy, xx = np.mgrid[sy:h, 0:w].astype(np.float32)
        wave_amp = np.float32(0.45 if self.small else 0.90)
        wave = (
            np.float32(1.35) * np.sin(xx * np.float32(0.15) + np.float32(p1))
            + np.float32(0.75) * np.cos(xx * np.float32(0.31) + np.float32(p2))
            + np.float32(0.45) * np.sin((xx + yy) * np.float32(0.21) + np.float32(p3))
        ) * wave_amp

        # Slightly wavy bedrock top edge on hero display
        if not self.small:
            bed_bump = (np.sin(xx[0, :] * np.float32(0.24) + np.float32(p2)) > np.float32(0.35))
            self.cell[self.bedrock_y - 1, bed_bump] = _CELL_BEDROCK
            by_off = (self.bedrock_y - 1) * w
            for bx in range(w):
                if bed_bump[bx]:
                    self.cell_flat[by_off + bx] = _CELL_BEDROCK

        depth = np.clip((yy - np.float32(sy) + wave) / np.float32(sub_h), np.float32(0.0), np.float32(0.999))
        sub_rgb = np.zeros((sub_h, w, 3), dtype=np.float32)

        # Distinct Terraria-like strata bands:
        # 0.00..0.24 Topsoil Loam -> 0.24..0.56 Ochre Clay -> 0.56..0.88 Umber Sandstone -> Bedrock
        m0 = depth < np.float32(0.26)
        m1 = (depth >= np.float32(0.26)) & (depth < np.float32(0.58))
        m2 = depth >= np.float32(0.58)

        u0 = np.clip(depth / np.float32(0.26), _F32_ZERO, _F32_ONE)[:, :, np.newaxis]
        u1 = np.clip((depth - np.float32(0.26)) / np.float32(0.32), _F32_ZERO, _F32_ONE)[:, :, np.newaxis]
        u2 = np.clip((depth - np.float32(0.58)) / np.float32(0.34), _F32_ZERO, _F32_ONE)[:, :, np.newaxis]

        band0 = layers[0] * (_F32_ONE - u0 * np.float32(0.35)) + layers[1] * (u0 * np.float32(0.35))
        band1 = layers[1] * (_F32_ONE - u1 * np.float32(0.25)) + layers[2] * (u1 * np.float32(0.25))
        band2 = layers[2] * (_F32_ONE - u2 * np.float32(0.32)) + layers[3] * (u2 * np.float32(0.32))

        sub_rgb[m0] = band0[m0]
        sub_rgb[m1] = band1[m1]
        sub_rgb[m2] = band2[m2]

        # Override bedrock cells cleanly
        bed_mask = (self.cell[sy:h, :] == _CELL_BEDROCK)
        sub_rgb[bed_mask] = layers[3]

        # Subtle sedimentary banding & granular pixel-art texture
        grain = np_rng.uniform(0.90, 1.10, size=(sub_h, w, 1)).astype(np.float32)
        sub_rgb *= grain

        # Sedimentary striations in deep sandstone
        sand_rows = (yy > np.float32(sy + sub_h * 0.54)) & (~bed_mask) & ((yy.astype(np.int32) % 3) == 0)
        sub_rgb[sand_rows] *= np.float32(0.89)

        # Tiny scattered pebbles in clay/sandstone
        peb_mask = (np_rng.random((sub_h, w)) < 0.05) & (yy > np.float32(sy + 1)) & (~bed_mask)
        if np.any(peb_mask):
            peb_col = np.array(self.biome['pebble'], dtype=np.float32)
            sub_rgb[peb_mask] = sub_rgb[peb_mask] * np.float32(0.42) + peb_col * np.float32(0.58)

        # Organic glowing magma fissures in volcanic obsidian bedrock
        if self.biome['kind'] == 'volcanic':
            fissure_field = (
                np.sin(xx * np.float32(0.37) + np.float32(p1))
                + np.float32(0.72) * np.cos(xx * np.float32(0.83) + yy * np.float32(1.45) + np.float32(p2))
                + np.float32(0.55) * np.sin((xx - yy) * np.float32(0.62) + np.float32(p3))
            )
            mag_sub = bed_mask & (fissure_field > np.float32(1.38))
            self.magma_mask[sy:h, :] = mag_sub
            my_arr, mx_arr = np.where(mag_sub)
            self.magma_offs = [((int(my_arr[i]) + sy) * w + int(mx_arr[i])) * 3 for i in range(len(my_arr))]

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
                    self.root_flat[ry * w + rx] = 1
                    fade = 1.0 - step / max(1.0, float(rlen + 1))
                    mix = 0.62 * fade + 0.22
                    inv_mix = 1.0 - mix
                    off = (ry * w + rx) * 3
                    self.soil_base_mv[off] = self.soil_base_mv[off] * inv_mix + root_col[0] * mix
                    self.soil_base_mv[off + 1] = self.soil_base_mv[off + 1] * inv_mix + root_col[1] * mix
                    self.soil_base_mv[off + 2] = self.soil_base_mv[off + 2] * inv_mix + root_col[2] * mix
                ry += 1
                if rng.random() < 0.45:
                    rx = max(1, min(w - 2, rx + rng.choice([-1, 1])))

    def _build_mound_and_flora(self):
        w = self.w
        rng = self.rng
        ex = self.entrance_x

        # Precompute static grass crust row colors and grass blade positions
        biome = self.biome
        g_top = biome['grass_top']
        g_dark = biome['grass_dark']
        g_acc = biome['grass_accent']
        accent_g = _lerp_rgb(g_top, g_acc, 0.55)
        normal_g = _lerp_rgb(g_top, g_dark, 0.26)
        b_idx = self.biome_idx
        blade_xs: list[int] = []
        for x in range(w):
            v = 1.0 + self.grass_var[x]
            bg = accent_g if ((x * 11 + b_idx * 5) % 7 == 0) else normal_g
            self.grass_base_rgb[x, 0] = bg[0] * v
            self.grass_base_rgb[x, 1] = bg[1] * v
            self.grass_base_rgb[x, 2] = bg[2] * v
            if not self.small and abs(x - ex) > 4 and ((x * 7 + b_idx * 3) % 5 == 0):
                blade_xs.append(x)
        self.grass_blade_xs = blade_xs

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
        flower_pal = biome['flowers']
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

    def _carve_cell(self, x: int, y: int, age: float = 12.0, relax: bool = True) -> bool:
        if 0 < x < self.w - 1 and self.surface_y <= y < self.bedrock_y:
            idx = y * self.w + x
            if self.cell_flat[idx] == _CELL_DIRT:
                if self._cache_ready:
                    self._on_cell_dug(x, y, relax=relax)
                else:
                    self.cell[y, x] = _CELL_TUNNEL
                    self.cell_flat[idx] = _CELL_TUNNEL
                    self.tunnel_carved_at[y, x] = self.age - age
                    self.tunnel_mask_3d[y - self.surface_y, x, 0] = True
                    self.tunnel_coords.append((x, y))
                return True
        return False

    def _carve_oval(self, cx: int, cy: int, rx: float, ry: float, age: float = 14.0) -> list[tuple[int, int]]:
        carved: list[tuple[int, int]] = []
        x0 = max(1, int(math.floor(cx - rx)))
        x1 = min(self.w - 2, int(math.ceil(cx + rx)))
        y0 = max(self.surface_y + 1, int(math.floor(cy - ry)))
        y1 = min(self.bedrock_y - 1, int(math.ceil(cy + ry)))
        inv_rx = 1.0 / max(0.5, rx)
        inv_ry = 1.0 / max(0.5, ry)
        w = self.w
        cell_flat = self.cell_flat
        for y in range(y0, y1 + 1):
            dy_n = ((y - cy) * inv_ry) ** 2
            for x in range(x0, x1 + 1):
                nd = ((x - cx) * inv_rx) ** 2 + dy_n
                if nd <= 1.05:
                    self._carve_cell(x, y, age, relax=False)
                    if cell_flat[y * w + x] == _CELL_TUNNEL:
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

    def _make_fungus_node(self, x: int, y: int, phase: float, tier: int) -> dict[str, Any]:
        w, h, sy = self.w, self.h, self.surface_y
        idx = y * w + x
        nbrs: list[tuple[int, int]] = []
        for dx, dy in _NEIGHBORS_8:
            px, py = x + dx, y + dy
            if sy <= py < h and 0 <= px < w:
                nidx = py * w + px
                nbrs.append((nidx * 3, nidx))
        return {
            'x': x,
            'y': y,
            'phase': phase,
            'tier': tier,
            'idx': idx,
            'off': idx * 3,
            'nbrs': nbrs,
        }

    def _append_vault_stash(self, x: int, y: int, color: tuple[float, float, float]):
        self.food_vault['stash'].append((x, y, color))
        sy = self.surface_y
        w = self.w
        if sy <= y < self.h and 0 <= x < w:
            idx = y * w + x
            up_idx = (idx - w) if (y - 1 >= sy) else -1
            self.vault_render_stash.append((
                idx * 3,
                up_idx * 3 if up_idx >= 0 else -1,
                up_idx,
                float(color[0]),
                float(color[1]),
                float(color[2]),
            ))

    def _carve_starter_nest(self):
        """Pre-seed an organic, asymmetrical starter nest with rich galleries."""
        w, h, sy = self.w, self.h, self.surface_y
        ex = self.entrance_x
        rng = self.rng

        self.cell[sy, ex] = _CELL_TUNNEL
        self.cell_flat[sy * w + ex] = _CELL_TUNNEL
        self.tunnel_carved_at[sy, ex] = -20.0
        self.tunnel_mask_3d[0, ex, 0] = True
        self.tunnel_coords.append((ex, sy))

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
        seed_colors: list[tuple[float, float, float]] = [
            (255.0, 224.0, 68.0),
            (255.0, 196.0, 52.0),
            (255.0, 86.0, 106.0),
            (255.0, 238.0, 142.0),
        ]
        self.food_vault = {'cx': v_cx, 'cy': v_cy, 'cells': v_cells, 'stash': []}
        self.vault_render_stash = []
        for idx, pos in enumerate(v_floor[: (4 if not self.small else 2)]):
            self._append_vault_stash(pos[0], pos[1], seed_colors[idx % len(seed_colors)])
        if not self.small and v_floor:
            self._append_vault_stash(v_floor[0][0], v_floor[0][1] - 1, (255.0, 236.0, 98.0))

        # Initialize Cultivated Fungus Garden with glowing emerald-cyan coral nodes
        f_floor_y = max((p[1] for p in f_cells), default=f_cy)
        f_nodes: list[dict[str, Any]] = []
        for x, y in f_cells:
            if y == f_floor_y and abs(x - f_cx) <= (2 if not self.small else 1):
                f_nodes.append(self._make_fungus_node(x, y, rng.uniform(0.0, 6.28), 0))
            elif not self.small and y == f_floor_y - 1 and abs(x - f_cx) <= 1:
                f_nodes.append(self._make_fungus_node(x, y, rng.uniform(0.0, 6.28), 1))
        self.fungus_garden = {'cx': f_cx, 'cy': f_cy, 'cells': f_cells, 'biomass': 0.55, 'nodes': f_nodes}

        # Initialize Queen & pulsing pearlescent nursery eggs
        q_floor_y = max((p[1] for p in q_cells), default=q_cy)
        eggs: list[dict[str, Any]] = []
        egg_offsets = [(-2, 0), (-1, 0)] if self.small else [(-4, 0), (-3, 0), (-3, -1), (-2, 0), (-2, -1)]
        for dx, dy in egg_offsets:
            ex_p, ey_p = q_cx + dx, q_floor_y + dy
            if 0 < ex_p < w - 1 and sy < ey_p < self.bedrock_y and self.cell_flat[ey_p * w + ex_p] == _CELL_TUNNEL:
                eggs.append({
                    'x': ex_p,
                    'y': ey_p,
                    'phase': rng.uniform(0.0, 6.28),
                    'off': (ey_p * w + ex_p) * 3,
                })
        queen_cx = q_cx + (1 if not self.small else 0)
        self.queen = {
            'cx': queen_cx,
            'cy': q_floor_y,
            'phase': rng.uniform(0.0, 6.28),
            'eggs': eggs,
        }

        # Precompute static warm glow offsets around Queen chamber
        q_glow: list[tuple[int, int, float, float, float]] = []
        for dy in (-2, -1, 0, 1):
            py = q_floor_y + dy
            if sy <= py < h:
                for dx in (-3, -2, -1, 0, 1, 2, 3):
                    px = queen_cx + dx
                    if 0 <= px < w:
                        d = math.hypot(dx * 0.75, dy)
                        if d < 2.8:
                            a = (1.0 - d / 2.8) * 0.16
                            fidx = py * w + px
                            q_glow.append((fidx * 3, fidx, 255.0 * a, 165.0 * a, 65.0 * a))
        self.queen_glow_cells = q_glow

    def _can_place_treasure(self, offsets: list[tuple[int, int]], cx: int, cy: int) -> bool:
        w = self.w
        h = self.h
        cell_flat = self.cell_flat
        for dx, dy in offsets:
            x, y = cx + dx, cy + dy
            if x < 2 or x >= w - 2 or y < self.surface_y + 3 or y >= self.bedrock_y - 1:
                return False
            if cell_flat[y * w + x] != _CELL_DIRT:
                return False
            for ny in range(y - 1, y + 2):
                if 0 <= ny < h:
                    row_off = ny * w
                    for nx in range(x - 1, x + 2):
                        if 0 <= nx < w:
                            c = cell_flat[row_off + nx]
                            if c == _CELL_GEODE or c == _CELL_FOSSIL or c == _CELL_RELIC:
                                return False
        return True

    def _precompute_geode_tables(self, g: dict[str, Any]):
        w, h, sy = self.w, self.h, self.surface_y
        gr = 3.8 if not self.small else 2.4
        cx, cy = g['cx'], g['cy']
        gx0 = max(0, int(cx - gr))
        gx1 = min(w - 1, int(cx + gr))
        gy0 = max(sy, int(cy - gr))
        gy1 = min(h - 1, int(cy + gr))
        cell_flat = self.cell_flat
        glow_cells: list[tuple[int, int, float]] = []
        for py in range(gy0, gy1 + 1):
            row_off = py * w
            for px in range(gx0, gx1 + 1):
                fidx = row_off + px
                if cell_flat[fidx] == _CELL_GEODE:
                    continue
                d = math.hypot(px - cx, py - cy)
                if d <= gr:
                    glow_cells.append((fidx * 3, fidx, (1.0 - d / gr) ** 1.55))
        g['glow_cells'] = glow_cells

        soil_mv = self.soil_base_mv
        render_cells: list[tuple[int, float, float, float, bool, float]] = []
        for gx, gy, is_hi in g['cells']:
            off = (gy * w + gx) * 3
            render_cells.append((
                off,
                soil_mv[off],
                soil_mv[off + 1],
                soil_mv[off + 2],
                is_hi,
                gx * 1.7 + gy,
            ))
        g['render_cells'] = render_cells

    def _precompute_relic_tables(self, rel: dict[str, Any]):
        w, h, sy = self.w, self.h, self.surface_y
        cx, cy = rel['cx'], rel['cy']
        glow_cells: list[tuple[int, int, float]] = []
        for py in range(max(sy, cy - 2), min(h, cy + 3)):
            row_off = py * w
            for px in range(max(0, cx - 2), min(w, cx + 4)):
                d = math.hypot(px - cx, py - cy)
                if d <= 2.8:
                    fidx = row_off + px
                    glow_cells.append((fidx * 3, fidx, 1.0 - d / 2.8))
        rel['glow_cells'] = glow_cells

        soil_mv = self.soil_base_mv
        render_cells: list[tuple[int, float, float, float, bool]] = []
        for rx, ry, is_hi in rel['cells']:
            off = (ry * w + rx) * 3
            render_cells.append((off, soil_mv[off], soil_mv[off + 1], soil_mv[off + 2], is_hi))
        rel['render_cells'] = render_cells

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
                        self.cell_flat[(cy + dy) * w + (cx + dx)] = _CELL_GEODE
                        cells.append((cx + dx, cy + dy, i == 0))
                    main_c, hi_c, glow_c = geode_pals[0]
                    g: dict[str, Any] = {
                        'cx': cx, 'cy': cy, 'cells': cells,
                        'main': main_c, 'hi': hi_c, 'glow': glow_c,
                        'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                    }
                    self._precompute_geode_tables(g)
                    self.geodes.append(g)
                    break
            r_shape = [(0, 0), (1, 0)]
            for cx, cy in [(w - 5, h - 5), (w - 6, h - 4), (w - 5, h - 4)]:
                if self._can_place_treasure(r_shape, cx, cy):
                    cells = []
                    for i, (dx, dy) in enumerate(r_shape):
                        self.cell[cy + dy, cx + dx] = _CELL_RELIC
                        self.cell_flat[(cy + dy) * w + (cx + dx)] = _CELL_RELIC
                        cells.append((cx + dx, cy + dy, i == 0))
                    rel: dict[str, Any] = {
                        'cx': cx, 'cy': cy, 'cells': cells,
                        'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                    }
                    self._precompute_relic_tables(rel)
                    self.relic = rel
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
                    self.cell_flat[(cy + dy) * w + (cx + dx)] = _CELL_GEODE
                    cells.append((cx + dx, cy + dy, idx in (1, 3)))
                main_c, hi_c, glow_c = geode_pals[0]
                g1: dict[str, Any] = {
                    'cx': cx, 'cy': cy, 'cells': cells,
                    'main': main_c, 'hi': hi_c, 'glow': glow_c,
                    'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                }
                self._precompute_geode_tables(g1)
                self.geodes.append(g1)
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
                    self.cell_flat[(cy + dy) * w + (cx + dx)] = _CELL_GEODE
                    cells.append((cx + dx, cy + dy, idx in (0, 4)))
                main_c, hi_c, glow_c = geode_pals[1]
                g2: dict[str, Any] = {
                    'cx': cx, 'cy': cy, 'cells': cells,
                    'main': main_c, 'hi': hi_c, 'glow': glow_c,
                    'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                }
                self._precompute_geode_tables(g2)
                self.geodes.append(g2)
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
        soil_mv = self.soil_base_mv
        for cx, cy in f_candidates:
            if self._can_place_treasure(f_shape, cx, cy):
                cells = []
                render_cells: list[tuple[int, float, float, float, float, float, float]] = []
                for idx, (dx, dy) in enumerate(f_shape):
                    fx, fy = cx + dx, cy + dy
                    self.cell[fy, fx] = _CELL_FOSSIL
                    self.cell_flat[fy * w + fx] = _CELL_FOSSIL
                    is_hi = idx in hi_indices
                    cells.append((fx, fy, is_hi))
                    off = (fy * w + fx) * 3
                    bone = _BONE_HI if is_hi else _BONE_LO
                    render_cells.append((
                        off,
                        soil_mv[off], soil_mv[off + 1], soil_mv[off + 2],
                        bone[0], bone[1], bone[2],
                    ))
                self.fossil = {
                    'cx': cx, 'cy': cy, 'cells': cells,
                    'render_cells': render_cells,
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
                    self.cell_flat[(cy + dy) * w + (cx + dx)] = _CELL_RELIC
                    cells.append((cx + dx, cy + dy, idx in (1, 3)))
                rel2: dict[str, Any] = {
                    'cx': cx, 'cy': cy, 'cells': cells,
                    'discovered': False, 'reveal': 0.0, 'phase': rng.uniform(0.0, 6.28),
                }
                self._precompute_relic_tables(rel2)
                self.relic = rel2
                break

    def _init_dig_tips(self):
        """Seed active outward digging expedition fronts across all quadrants."""
        self.dig_tips = []
        treasure_list: list[tuple[int, int]] = []
        for g in self.geodes:
            treasure_list.append((g['cx'], g['cy']))
        if self.fossil is not None:
            treasure_list.append((self.fossil['cx'], self.fossil['cy']))
        if self.relic is not None:
            treasure_list.append((self.relic['cx'], self.relic['cy']))

        w = self.w
        cell_flat = self.cell_flat
        for sx, sy_p, hx, hy in self._spur_ends:
            tx, ty = sx, sy_p
            if cell_flat[ty * w + tx] != _CELL_TUNNEL:
                found = False
                for r in range(1, 5):
                    for dy in range(-r, r + 1):
                        for dx in range(-r, r + 1):
                            nx, ny = tx + dx, ty + dy
                            if 1 <= nx < w - 1 and self.surface_y < ny < self.bedrock_y:
                                if cell_flat[ny * w + nx] == _CELL_TUNNEL:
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
            ('seed', (255.0, 224.0, 68.0)),
            ('seed', (255.0, 198.0, 52.0)),
            ('berry', (255.0, 68.0, 98.0)),
            ('crumb', (255.0, 238.0, 178.0)),
            ('leaf', (108.0, 245.0, 118.0)),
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
        tunnel_coords = self.tunnel_coords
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
                tip = self.dig_tips[tip_idx]
                cx, cy = tip['x'], tip['y']
                ax, ay = cx, cy
            else:
                rx, ry = rng.choice(tunnel_coords)
                cx, cy = rx, ry
                ax, ay = cx, cy

            carrying: str | None = 'dirt' if state == 'return_dirt' else None
            cargo_col = self.biome['mound_hi'] if carrying == 'dirt' else (255.0, 224.0, 68.0)
            tint = rng.uniform(0.90, 1.12)
            if role == 'digger':
                head_base = (255.0, 114.0 * tint, 42.0)
                body_base = (168.0, 44.0 * tint, 22.0)
            elif role == 'forager':
                head_base = (255.0, 74.0 * tint, 54.0)
                body_base = (162.0, 30.0 * tint, 28.0)
            else:
                head_base = (255.0, 168.0 * tint, 62.0)
                body_base = (176.0, 82.0 * tint, 26.0)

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
                'cargo_color': (float(cargo_col[0]), float(cargo_col[1]), float(cargo_col[2])),
                'dig_timer': 0.0,
                'dig_burst': 0,
                'wait_timer': rng.uniform(0.0, 0.25),
                'surface_dir': rng.choice([-1, 1]),
                'drop_side': rng.choice([-1, 1]),
                'tip_idx': tip_idx,
                'tint': tint,
                'head_base': head_base,
                'body_base': body_base,
                'dest': 'vault' if (i % 2 == 0) else 'fungus',
            })

    # ------------------------------------------------------------------
    # CACHED SUBTERRANEAN LAYER & INCREMENTAL TERRAIN UPDATES
    # ------------------------------------------------------------------

    def _init_static_caches(self):
        """Initialize rim/floor masks, unlit soil layer, and tunnel backdrop layer."""
        h, w, sy = self.h, self.w, self.surface_y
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

        # Bake rim (0.76) and floor (0.76 * 1.14) shading into unlit soil layer
        np.copyto(self.soil_unlit_rgb, self.soil_base_rgb[sy:h, :, :])
        self.soil_unlit_rgb[self.rim_mask[sy:h, :]] *= np.float32(_RIM_MULT)
        self.soil_unlit_rgb[self.floor_mask[sy:h, :]] *= np.float32(1.14)

        # Static tunnel interior layer (tunnel_bg + overhanging root tendrils)
        self.tunnel_layer_rgb[:, :, 0] = self.tunnel_bg_tuple[0]
        self.tunnel_layer_rgb[:, :, 1] = self.tunnel_bg_tuple[1]
        self.tunnel_layer_rgb[:, :, 2] = self.tunnel_bg_tuple[2]
        root_sub = self.root_mask[sy:h, :]
        if np.any(root_sub):
            rt = self.root_tun_tuple
            self.tunnel_layer_rgb[:, :, 0][root_sub] = rt[0]
            self.tunnel_layer_rgb[:, :, 1][root_sub] = rt[1]
            self.tunnel_layer_rgb[:, :, 2][root_sub] = rt[2]

        self.tunnel_mask_3d[:, :, 0] = tunnel_mask[sy:h, :]
        self._cached_sub_light = -1.0

    def ensure_sub_cache(self, sub_light: float):
        """Ensure sub_cached_rgb matches current sub_light and wetness (O(1) steady-state)."""
        if abs(sub_light - self._cached_sub_light) >= 0.0015:
            np.multiply(self.soil_unlit_rgb, np.float32(sub_light), out=self.sub_cached_rgb)
            if self.has_wetness and self.wet_h > 0:
                wh = self.wet_h
                wet_sub = self.wetness[self.surface_y : self.wet_max_y, :]
                wm = self._wet_mult_buf[:wh]
                np.multiply(wet_sub, _F32_WET_SOIL, out=wm[:, :, 0])
                np.subtract(_F32_ONE, wm[:, :, 0], out=wm[:, :, 0])
                self.sub_cached_rgb[:wh] *= wm
            np.copyto(self.sub_cached_rgb, self.tunnel_layer_rgb, where=self.tunnel_mask_3d)
            self._cached_sub_light = sub_light
            self.wet_dirty = False
        elif self.wet_dirty and self.wet_h > 0:
            # Wetness only ever affects the top <= 6 rows below surface_y!
            wh = self.wet_h
            np.multiply(
                self.soil_unlit_rgb[:wh],
                np.float32(self._cached_sub_light),
                out=self.sub_cached_rgb[:wh],
            )
            if self.has_wetness:
                wet_sub = self.wetness[self.surface_y : self.wet_max_y, :]
                wm = self._wet_mult_buf[:wh]
                np.multiply(wet_sub, _F32_WET_SOIL, out=wm[:, :, 0])
                np.subtract(_F32_ONE, wm[:, :, 0], out=wm[:, :, 0])
                self.sub_cached_rgb[:wh] *= wm
            np.copyto(
                self.sub_cached_rgb[:wh],
                self.tunnel_layer_rgb[:wh],
                where=self.tunnel_mask_3d[:wh],
            )
            self.wet_dirty = False

    def _on_cell_dug(self, x: int, y: int, relax: bool = True):
        """Incrementally update terrain, rim/floor bevels, cached RGB, and dists for 1 dug pixel."""
        w = self.w
        h = self.h
        sy = self.surface_y
        idx = y * w + x

        self.cell[y, x] = _CELL_TUNNEL
        self.cell_flat[idx] = _CELL_TUNNEL
        self.tunnel_carved_at[y, x] = self.age
        self.tunnel_coords.append((x, y))
        sub_y = y - sy
        self.tunnel_mask_3d[sub_y, x, 0] = True
        self.rim_mask[y, x] = False
        self.floor_mask[y, x] = False

        # Update dug pixel itself in sub_cached_rgb
        sub_off = (sub_y * w + x) * 3
        sc_mv = self.sub_cached_mv
        if self.root_flat[idx]:
            rt = self.root_tun_tuple
            sc_mv[sub_off] = rt[0]
            sc_mv[sub_off + 1] = rt[1]
            sc_mv[sub_off + 2] = rt[2]
        else:
            tb = self.tunnel_bg_tuple
            sc_mv[sub_off] = tb[0]
            sc_mv[sub_off + 1] = tb[1]
            sc_mv[sub_off + 2] = tb[2]

        # Update rim/floor bevel on the 4 orthogonal dirt neighbors in O(1)
        cell_flat = self.cell_flat
        sb_mv = self.soil_base_mv
        su_mv = self.soil_unlit_mv
        sl = self._cached_sub_light if self._cached_sub_light > 0.0 else 1.0
        has_wet = self.has_wetness
        wet_arr = self.wetness

        for dx, dy in _NEIGHBORS_4:
            nx, ny = x + dx, y + dy
            if sy <= ny < h and 0 <= nx < w:
                nidx = ny * w + nx
                if cell_flat[nidx] == _CELL_DIRT:
                    self.rim_mask[ny, nx] = True
                    if dy == 1:
                        self.floor_mask[ny, nx] = True
                    mult = _FLOOR_MULT if self.floor_mask[ny, nx] else _RIM_MULT
                    b_off = nidx * 3
                    u_off = ((ny - sy) * w + nx) * 3
                    ur = sb_mv[b_off] * mult
                    ug = sb_mv[b_off + 1] * mult
                    ub = sb_mv[b_off + 2] * mult
                    su_mv[u_off] = ur
                    su_mv[u_off + 1] = ug
                    su_mv[u_off + 2] = ub
                    lit = sl * (1.0 - float(wet_arr[ny, nx]) * 0.44) if has_wet else sl
                    sc_mv[u_off] = ur * lit
                    sc_mv[u_off + 1] = ug * lit
                    sc_mv[u_off + 2] = ub * lit

        if not relax:
            return

        # Immediately relax all distance fields at the newly carved cell so ants never see _INF_DIST
        inf = _INF_DIST
        i_l = idx - 1
        i_r = idx + 1
        i_u = idx - w
        i_d = idx + w
        for d_arr in (self.dist_surface, self.dist_vault, self.dist_fungus, self.dist_queen):
            best = d_arr[i_l]
            v = d_arr[i_r]
            if v < best:
                best = v
            v = d_arr[i_u]
            if v < best:
                best = v
            v = d_arr[i_d]
            if v < best:
                best = v
            if best + 1 < inf:
                d_arr[idx] = best + 1

        for d_arr in self.tip_dists:
            best = d_arr[i_l]
            v = d_arr[i_r]
            if v < best:
                best = v
            v = d_arr[i_u]
            if v < best:
                best = v
            v = d_arr[i_d]
            if v < best:
                best = v
            if best + 1 < inf:
                d_arr[idx] = best + 1

    def _relax_carved_cells(self, cells: list[tuple[int, int]]):
        """Fast distance relaxation over a small group of newly carved cells."""
        if not cells:
            return
        w = self.w
        inf = _INF_DIST
        idxs = [y * w + x for x, y in cells]
        all_fields: list[list[int]] = [
            self.dist_surface, self.dist_vault, self.dist_fungus, self.dist_queen,
        ]
        all_fields.extend(self.tip_dists)
        for _ in range(3):
            changed = False
            for d_arr in all_fields:
                for idx in idxs:
                    best = d_arr[idx - 1]
                    v = d_arr[idx + 1]
                    if v < best:
                        best = v
                    v = d_arr[idx - w]
                    if v < best:
                        best = v
                    v = d_arr[idx + w]
                    if v < best:
                        best = v
                    nd = best + 1
                    if nd < d_arr[idx] and nd < inf:
                        d_arr[idx] = nd
                        changed = True
            if not changed:
                break

    # ------------------------------------------------------------------
    # FAST 1D FLAT BFS & STAGGERED NAVIGATION SCHEDULER
    # ------------------------------------------------------------------

    def _bfs_distance_flat(self, seed_x: int, seed_y: int) -> list[int]:
        """Compute shortest-path distance through CELL_TUNNEL pixels via 1D flat BFS."""
        w = self.w
        h = self.h
        inf = _INF_DIST
        dist = [inf] * (w * h)
        cell_flat = self.cell_flat
        tunnel = _CELL_TUNNEL
        if 0 <= seed_x < w and 0 <= seed_y < h:
            sidx = seed_y * w + seed_x
            if cell_flat[sidx] == tunnel:
                dist[sidx] = 0
                q = [sidx]
                q_append = q.append
                # All tunnel cells satisfy 1 <= x <= w-2 and sy <= y <= bedrock_y-1,
                # and border pixels are never _CELL_TUNNEL, so +/-1 and +/-w are always in-bounds!
                for idx in q:
                    nd = dist[idx] + 1
                    n = idx - 1
                    if cell_flat[n] == tunnel and dist[n] == inf:
                        dist[n] = nd
                        q_append(n)
                    n = idx + 1
                    if cell_flat[n] == tunnel and dist[n] == inf:
                        dist[n] = nd
                        q_append(n)
                    n = idx - w
                    if cell_flat[n] == tunnel and dist[n] == inf:
                        dist[n] = nd
                        q_append(n)
                    n = idx + w
                    if cell_flat[n] == tunnel and dist[n] == inf:
                        dist[n] = nd
                        q_append(n)
        return dist

    def _enqueue_nav(self, key: str | int, urgent: bool = False):
        if key not in self._nav_pending:
            self._nav_pending.add(key)
            if urgent:
                self._nav_queue.appendleft(key)
            else:
                self._nav_queue.append(key)
        elif urgent:
            self._nav_queue.remove(key)
            self._nav_queue.appendleft(key)

    def _enqueue_all_landmarks(self):
        for key in ('surface', 'vault', 'fungus', 'queen'):
            self._enqueue_nav(key)

    def _refresh_single_nav(self, key: str | int):
        if key == 'surface':
            self.dist_surface = self._bfs_distance_flat(self.entrance_x, self.surface_y)
        elif key == 'vault':
            self.dist_vault = self._bfs_distance_flat(self.food_vault['cx'], self.food_vault['cy'])
        elif key == 'fungus':
            self.dist_fungus = self._bfs_distance_flat(self.fungus_garden['cx'], self.fungus_garden['cy'])
        elif key == 'queen':
            self.dist_queen = self._bfs_distance_flat(self.queen['cx'], self.queen['cy'])
        elif isinstance(key, int) and 0 <= key < len(self.dig_tips):
            tip = self.dig_tips[key]
            self.tip_dists[key] = self._bfs_distance_flat(tip['x'], tip['y'])

    def rebuild_navigation(self):
        """Full initial BFS computation for all landmarks & digging tips."""
        self.dist_surface = self._bfs_distance_flat(self.entrance_x, self.surface_y)
        self.dist_vault = self._bfs_distance_flat(self.food_vault['cx'], self.food_vault['cy'])
        self.dist_fungus = self._bfs_distance_flat(self.fungus_garden['cx'], self.fungus_garden['cy'])
        self.dist_queen = self._bfs_distance_flat(self.queen['cx'], self.queen['cy'])
        self.tip_dists = [
            self._bfs_distance_flat(tip['x'], tip['y'])
            for tip in self.dig_tips
        ]
        self._nav_queue.clear()
        self._nav_pending.clear()

    def _can_dig_step(self, tx: int, ty: int, strict: bool = True) -> bool:
        """Wall-preservation rule so galleries branch cleanly across the whole farm."""
        w = self.w
        if tx <= 1 or tx >= w - 2 or ty <= self.surface_y + 1 or ty >= self.bedrock_y:
            return False
        cell_flat = self.cell_flat
        idx = ty * w + tx
        if cell_flat[idx] != _CELL_DIRT:
            return False

        ortho_t = 0
        diag_t = 0
        near_treasure = False

        # Check 4 orthogonal neighbors
        for nidx in (idx - 1, idx + 1, idx - w, idx + w):
            c = cell_flat[nidx]
            if c == _CELL_TUNNEL:
                ortho_t += 1
            elif c >= _CELL_GEODE:
                near_treasure = True

        # Check 4 diagonal neighbors
        for nidx in (idx - w - 1, idx - w + 1, idx + w - 1, idx + w + 1):
            c = cell_flat[nidx]
            if c == _CELL_TUNNEL:
                diag_t += 1
            elif c >= _CELL_GEODE:
                near_treasure = True

        total_t = ortho_t + diag_t
        if near_treasure:
            return ortho_t >= 1 and total_t <= 5
        if strict:
            return (ortho_t == 1 and total_t <= 2) or (ortho_t == 1 and total_t == 3 and self.rng.random() < 0.35)
        return ortho_t >= 1 and total_t <= 4

    def _relocate_tip(self, tip: dict[str, Any], tip_idx: int):
        """When a digging tip reaches an edge or dead end, branch off a fresh frontier!"""
        rng = self.rng
        undisc: list[tuple[int, int]] = []
        for g in self.geodes:
            if not g['discovered']:
                undisc.append((g['cx'], g['cy']))
        if self.fossil is not None and not self.fossil['discovered']:
            undisc.append((self.fossil['cx'], self.fossil['cy']))
        if self.relic is not None and not self.relic['discovered']:
            undisc.append((self.relic['cx'], self.relic['cy']))

        sy = self.surface_y
        by = self.bedrock_y
        ex = self.entrance_x
        w = self.w
        cell_flat = self.cell_flat
        dirt = _CELL_DIRT
        can_dig = self._can_dig_step

        def _has_diggable_dir(x: int, y: int, strict: bool) -> bool:
            idx = y * w + x
            if cell_flat[idx - 1] == dirt and can_dig(x - 1, y, strict):
                return True
            if cell_flat[idx + 1] == dirt and can_dig(x + 1, y, strict):
                return True
            if cell_flat[idx - w] == dirt and can_dig(x, y - 1, strict):
                return True
            if cell_flat[idx + w] == dirt and can_dig(x, y + 1, strict):
                return True
            return False

        if undisc:
            tgt = rng.choice(undisc)
            tx_t, ty_t = tgt
            # Sort eligible frontier tunnel cells by distance to target and pick first diggable!
            ordered: list[tuple[int, int, int]] = []
            for x, y in self.tunnel_coords:
                if y <= sy + 2 or y >= by - 1:
                    continue
                if abs(x - ex) <= 3 and y < sy + 7:
                    continue
                idx = y * w + x
                if (
                    cell_flat[idx - 1] == dirt
                    or cell_flat[idx + 1] == dirt
                    or cell_flat[idx - w] == dirt
                    or cell_flat[idx + w] == dirt
                ):
                    ordered.append((abs(x - tx_t) + abs(y - ty_t), x, y))
            ordered.sort()

            best_u: tuple[int, int] | None = None
            for _, x, y in ordered:
                if _has_diggable_dir(x, y, True):
                    best_u = (x, y)
                    break
            if best_u is None:
                for _, x, y in ordered:
                    if _has_diggable_dir(x, y, False):
                        best_u = (x, y)
                        break
            if best_u is None:
                return
            tip['x'], tip['y'] = best_u
            tip['target'] = tgt
            ddx = float(tx_t - best_u[0])
            ddy = float(ty_t - best_u[1])
            norm = max(1.0, math.hypot(ddx, ddy))
            tip['hx'], tip['hy'] = ddx / norm, ddy / norm
        else:
            # Sample up to 28 valid candidates in random order (stops early — zero frame spike!)
            coords = list(self.tunnel_coords)
            rng.shuffle(coords)
            sample: list[tuple[int, int]] = []
            for x, y in coords:
                if y <= sy + 2 or y >= by - 1:
                    continue
                if abs(x - ex) <= 3 and y < sy + 7:
                    continue
                if _has_diggable_dir(x, y, True):
                    sample.append((x, y))
                    if len(sample) >= 28:
                        break
            if not sample:
                for x, y in coords:
                    if y <= sy + 2:
                        continue
                    if _has_diggable_dir(x, y, False):
                        sample.append((x, y))
                        if len(sample) >= 28:
                            break
            if not sample:
                return

            def _dirt_richness(pos: tuple[int, int]) -> float:
                px, py = pos
                y0 = max(sy + 1, py - 2)
                y1 = min(by, py + 3)
                x0 = max(1, px - 2)
                x1 = min(w - 1, px + 3)
                dirt_n = 0
                for yy in range(y0, y1):
                    row_off = yy * w
                    for xx in range(x0, x1):
                        if cell_flat[row_off + xx] == dirt:
                            dirt_n += 1
                tip_sep = min(
                    (abs(px - ot['x']) + abs(py - ot['y']) for ot in self.dig_tips if ot is not tip),
                    default=20,
                )
                return dirt_n * 1.4 + min(14, tip_sep) * 0.85

            best = max(sample, key=_dirt_richness)
            tip['x'], tip['y'] = best
            tip['target'] = None
            bx, by_p = best
            hx_sum = 0.0
            hy_sum = 0.0
            for dy in range(-2, 3):
                ny = by_p + dy
                if not (sy < ny < by):
                    continue
                row_off = ny * w
                for dx in range(-2, 3):
                    nx = bx + dx
                    if 1 <= nx < w - 1 and cell_flat[row_off + nx] == dirt:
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
        self._enqueue_nav(tip_idx, urgent=True)

    def _advance_dig_tip(self, tip: dict[str, Any], tip_idx: int) -> tuple[int, int] | None:
        """Advance an active digging front by 1 organic pixel, steering around obstacles."""
        x, y = tip['x'], tip['y']
        rng = self.rng

        valid: list[tuple[int, int]] = []
        for dx, dy in _NEIGHBORS_4:
            nx, ny = x + dx, y + dy
            if self._can_dig_step(nx, ny, strict=True):
                valid.append((nx, ny))
        if not valid:
            for dx, dy in _NEIGHBORS_4:
                nx, ny = x + dx, y + dy
                if self._can_dig_step(nx, ny, strict=False):
                    valid.append((nx, ny))
        if not valid:
            self._relocate_tip(tip, tip_idx)
            return None

        target = tip['target']
        if target is not None:
            tx_t, ty_t = target
            if abs(x - tx_t) + abs(y - ty_t) <= 3:
                tip['target'] = None
            else:
                ddx = float(tx_t - x)
                ddy = float(ty_t - y)
                norm = max(1.0, math.hypot(ddx, ddy))
                tip['hx'] = tip['hx'] * 0.35 + (ddx / norm) * 0.65
                tip['hy'] = tip['hy'] * 0.35 + (ddy / norm) * 0.65
        else:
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

        hx, hy = tip['hx'], tip['hy']
        best_cell = max(
            valid,
            key=lambda p: ((p[0] - x) * hx + (p[1] - y) * hy) + rng.uniform(-0.22, 0.22),
        )
        nx, ny = best_cell

        # Check if carving (nx, ny) creates a tunnel loop (>= 2 orthogonal tunnel neighbors)
        nidx = ny * self.w + nx
        cf = self.cell_flat
        w = self.w
        ortho_t = (
            (cf[nidx - 1] == _CELL_TUNNEL)
            + (cf[nidx + 1] == _CELL_TUNNEL)
            + (cf[nidx - w] == _CELL_TUNNEL)
            + (cf[nidx + w] == _CELL_TUNNEL)
        )

        self._on_cell_dug(nx, ny)
        self.dug_count += 1
        if tip_idx < len(self.tip_dists):
            self.tip_dists[tip_idx][nidx] = 0
        self._enqueue_nav(tip_idx)
        if ortho_t >= 2:
            self._enqueue_all_landmarks()

        self._spawn_dig_dust(nx, ny)
        self._check_treasure_discovery(nx, ny)

        tip['x'], tip['y'] = nx, ny
        tip['steps'] += 1

        if tip['steps'] >= 5 and rng.random() < 0.22:
            self._maybe_carve_mini_chamber(nx, ny)
            tip['steps'] = 0

        if tip['steps'] >= 11 and tip['target'] is None and rng.random() < 0.35:
            self._relocate_tip(tip, tip_idx)

        return (nx, ny)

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
        w = self.w
        cell_flat = self.cell_flat
        carved: list[tuple[int, int]] = []
        for cx, cy, _ in cells:
            for dx, dy in _NEIGHBORS_4:
                nx, ny = cx + dx, cy + dy
                if (
                    1 < nx < w - 2
                    and self.surface_y + 1 < ny < self.bedrock_y
                    and cell_flat[ny * w + nx] == _CELL_DIRT
                    and self.rng.random() < 0.72
                ):
                    self._on_cell_dug(nx, ny, relax=False)
                    self.dug_count += 1
                    carved.append((nx, ny))
        if carved:
            self._relax_carved_cells(carved)
            self._enqueue_all_landmarks()

    def _maybe_carve_mini_chamber(self, cx: int, cy: int):
        """Carve a cute rounded side chamber where bioluminescent mushrooms can grow."""
        if self.small or len(self.chambers) >= 9:
            return
        if cy < self.surface_y + 4 or cy > self.bedrock_y - 3 or cx < 5 or cx > self.w - 6:
            return
        if any((cx - ox) ** 2 + (cy - oy) ** 2 < 46 for ox, oy in self.chambers):
            return
        w = self.w
        h = self.h
        cell_flat = self.cell_flat
        for dy in range(-2, 3):
            ny = cy + dy
            if 0 <= ny < h:
                row_off = ny * w
                for dx in range(-3, 4):
                    nx = cx + dx
                    if 0 <= nx < w:
                        if cell_flat[row_off + nx] >= _CELL_BEDROCK:
                            return
        rx = self.rng.uniform(2.2, 2.8)
        ry = self.rng.uniform(1.25, 1.55)
        carved = self._carve_oval(cx, cy, rx, ry, age=0.0)
        self.chambers.append((cx, cy))
        self._relax_carved_cells(carved)
        self._enqueue_all_landmarks()

    def _maybe_sprout_mushroom(self):
        """Sprout glowing bioluminescent mushrooms inside spacious excavated chambers."""
        max_mush = 5 if not self.small else 2
        if len(self.mushrooms) >= max_mush:
            return
        candidates: list[tuple[int, int]] = []
        sy = self.surface_y
        by = self.bedrock_y
        w = self.w
        h = self.h
        cell_flat = self.cell_flat
        carved_at = self.tunnel_carved_at
        age_cutoff = self.age - 3.5
        small = self.small
        ex = self.entrance_x
        q_cx, q_cy = self.queen['cx'], self.queen['cy']
        v_cx, v_cy = self.food_vault['cx'], self.food_vault['cy']
        f_cx, f_cy = self.fungus_garden['cx'], self.fungus_garden['cy']

        for x, y in self.tunnel_coords:
            if y < sy + 4 or y >= by or x < 3 or x >= w - 3:
                continue
            if carved_at[y, x] >= age_cutoff:
                continue
            idx = y * w + x
            below = cell_flat[idx + w]
            if (
                (below == _CELL_DIRT or below == _CELL_BEDROCK)
                and cell_flat[idx - w] == _CELL_TUNNEL
                and (small or cell_flat[idx - 2 * w] == _CELL_TUNNEL)
                and (cell_flat[idx - 1] == _CELL_TUNNEL or cell_flat[idx + 1] == _CELL_TUNNEL)
            ):
                if abs(x - ex) <= 3 and y < sy + 8:
                    continue
                if abs(x - q_cx) <= 5 and abs(y - q_cy) <= 2:
                    continue
                if abs(x - v_cx) <= 3 and abs(y - v_cy) <= 2:
                    continue
                if abs(x - f_cx) <= 3 and abs(y - f_cy) <= 2:
                    continue
                if any(abs(x - m['x']) <= 5 and abs(y - m['y']) <= 3 for m in self.mushrooms):
                    continue
                candidates.append((x, y))
        if candidates:
            mx, my = self.rng.choice(candidates)
            glow_cells: list[tuple[int, int, float]] = []
            for dx, dy, base_a in _MUSHROOM_GLOW_OFFSETS:
                px, py = mx + dx, my + dy
                if sy <= py < h and 0 <= px < w:
                    fidx = py * w + px
                    glow_cells.append((fidx * 3, fidx, base_a))
            cap_idx = ((my - 1) * w + mx) if (my - 1 >= sy) else -1
            sh_idx = ((my - 1) * w + mx + 1) if (not small and my - 1 >= sy and mx + 1 < w) else -1
            stem_idx = my * w + mx
            cap = self.rng.choice(self.biome['mushrooms'])
            self.mushrooms.append({
                'x': mx,
                'y': my,
                'cap': (float(cap[0]), float(cap[1]), float(cap[2])),
                'growth': 0.12,
                'phase': self.rng.uniform(0.0, 6.28),
                'glow_cells': glow_cells,
                'stem_off': stem_idx * 3,
                'cap_idx': cap_idx,
                'cap_off': cap_idx * 3 if cap_idx >= 0 else -1,
                'sh_idx': sh_idx,
                'sh_off': sh_idx * 3 if sh_idx >= 0 else -1,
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
                nh = self.mound_height[x] + 0.08
                self.mound_height[x] = cap if nh > cap else nh

    def _add_food_to_vault(self, color: tuple[float, float, float]):
        """Stack delivered seeds/berries visibly inside the Food Vault."""
        vault = self.food_vault
        max_pile = 13 if not self.small else 4
        if len(vault['stash']) >= max_pile:
            return
        occupied = {(p[0], p[1]) for p in vault['stash']}
        w = self.w
        h = self.h
        cell_flat = self.cell_flat
        candidates = []
        for x, y in vault['cells']:
            if (x, y) in occupied:
                continue
            below_solid = (
                y + 1 >= h
                or cell_flat[(y + 1) * w + x] != _CELL_TUNNEL
                or (x, y + 1) in occupied
            )
            if below_solid:
                candidates.append((x, y))
        if candidates:
            candidates.sort(key=lambda p: (-p[1], abs(p[0] - vault['cx'])))
            px, py = candidates[0]
            self._append_vault_stash(px, py, color)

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
            fg['nodes'].append(
                self._make_fungus_node(nx, ny, self.rng.uniform(0.0, 6.28), 1 if ny < fg['cy'] else 0)
            )

    def _step_toward_field(self, ant: dict[str, Any], field: list[int]) -> bool:
        """Move ant one grid cell down the gradient of flat 1D distance `field`."""
        cx, cy = ant['cx'], ant['cy']
        w = self.w
        idx = cy * w + cx
        cur_d = field[idx]
        if cur_d >= _INF_DIST:
            return self._wander_tunnel(ant)

        cell_flat = self.cell_flat
        tunnel = _CELL_TUNNEL
        best_d = cur_d
        bx = cx
        by = cy
        ties: list[tuple[int, int]] | None = None

        nidx = idx - 1
        if cell_flat[nidx] == tunnel:
            d = field[nidx]
            if d < best_d:
                best_d = d
                bx, by = cx - 1, cy
                ties = None
            elif d == best_d and d < cur_d:
                ties = [(bx, by), (cx - 1, cy)]

        nidx = idx + 1
        if cell_flat[nidx] == tunnel:
            d = field[nidx]
            if d < best_d:
                best_d = d
                bx, by = cx + 1, cy
                ties = None
            elif d == best_d and d < cur_d:
                if ties is None:
                    ties = [(bx, by), (cx + 1, cy)]
                else:
                    ties.append((cx + 1, cy))

        nidx = idx - w
        if cell_flat[nidx] == tunnel:
            d = field[nidx]
            if d < best_d:
                best_d = d
                bx, by = cx, cy - 1
                ties = None
            elif d == best_d and d < cur_d:
                if ties is None:
                    ties = [(bx, by), (cx, cy - 1)]
                else:
                    ties.append((cx, cy - 1))

        nidx = idx + w
        if cell_flat[nidx] == tunnel:
            d = field[nidx]
            if d < best_d:
                best_d = d
                bx, by = cx, cy + 1
                ties = None
            elif d == best_d and d < cur_d:
                if ties is None:
                    ties = [(bx, by), (cx, cy + 1)]
                else:
                    ties.append((cx, cy + 1))

        if best_d < cur_d:
            if ties is not None:
                bx, by = self.rng.choice(ties)
            self._begin_move(ant, bx, by)
            return True
        return False

    def _wander_tunnel(self, ant: dict[str, Any]) -> bool:
        cx, cy = ant['cx'], ant['cy']
        w = self.w
        idx = cy * w + cx
        cell_flat = self.cell_flat
        tunnel = _CELL_TUNNEL
        neighbors: list[tuple[int, int]] = []
        if cell_flat[idx - 1] == tunnel:
            neighbors.append((cx - 1, cy))
        if cell_flat[idx + 1] == tunnel:
            neighbors.append((cx + 1, cy))
        if cell_flat[idx - w] == tunnel:
            neighbors.append((cx, cy - 1))
        if cell_flat[idx + w] == tunnel:
            neighbors.append((cx, cy + 1))
        if not neighbors:
            return False
        if len(neighbors) == 1:
            tx, ty = neighbors[0]
            self._begin_move(ant, tx, ty)
            return True
        dx_a = ant['dir_x']
        dy_a = ant['dir_y']
        fwd = [
            (nx, ny)
            for nx, ny in neighbors
            if (nx - cx) * dx_a + (ny - cy) * dy_a >= 0
        ]
        if fwd and self.rng.random() < 0.72:
            neighbors = fwd
        tx, ty = neighbors[0] if len(neighbors) == 1 else self.rng.choice(neighbors)
        self._begin_move(ant, tx, ty)
        return True

    def _begin_move(self, ant: dict[str, Any], tx: int, ty: int):
        cx = ant['cx']
        cy = ant['cy']
        ant['px'] = float(cx)
        ant['py'] = float(cy)
        ant['tx'] = tx
        ant['ty'] = ty
        ant['progress'] = 0.0
        dx = float(tx - cx)
        dy = float(ty - cy)
        if dx != 0.0 or dy != 0.0:
            ant['dir_x'] = dx
            ant['dir_y'] = dy

    def _surface_ant_y(self, x: float) -> float:
        ix = int(x + 0.5)
        if ix < 0:
            ix = 0
        elif ix >= self.w:
            ix = self.w - 1
        mh = self.mound_height[ix]
        return float(self.surface_y - 1) - (mh if mh > 0.45 else 0.0)

    def _spawn_dig_dust(self, x: int, y: int):
        off = (y * self.w + x) * 3
        sb = self.soil_base_mv
        r = sb[off] * 1.45 + 34.0
        g = sb[off + 1] * 1.45 + 26.0
        b = sb[off + 2] * 1.40 + 18.0
        col = (
            255.0 if r > 255.0 else r,
            255.0 if g > 255.0 else g,
            255.0 if b > 255.0 else b,
        )
        rng = self.rng
        for _ in range(2):
            self.dust_particles.append({
                'x': float(x) + rng.uniform(-0.3, 0.3),
                'y': float(y) + rng.uniform(-0.2, 0.2),
                'vx': rng.uniform(-2.4, 2.4),
                'vy': rng.uniform(-2.8, -0.7),
                'age': 0.0,
                'life': rng.uniform(0.28, 0.50),
                'color': col,
            })

    def excavated_fraction(self) -> float:
        return self.dug_count / float(self.initial_dirt_count)

    def update(self, dt: float, rain_intensity: float):
        self.age += dt
        rng = self.rng

        for g in self.geodes:
            if g['discovered'] and g['reveal'] < 1.0:
                nr = g['reveal'] + dt * 1.35
                g['reveal'] = 1.0 if nr > 1.0 else nr
        if self.fossil is not None and self.fossil['discovered'] and self.fossil['reveal'] < 1.0:
            nr = self.fossil['reveal'] + dt * 1.25
            self.fossil['reveal'] = 1.0 if nr > 1.0 else nr
        if self.relic is not None and self.relic['discovered'] and self.relic['reveal'] < 1.0:
            nr = self.relic['reveal'] + dt * 1.45
            self.relic['reveal'] = 1.0 if nr > 1.0 else nr

        for m in self.mushrooms:
            if m['growth'] < 1.0:
                ng = m['growth'] + dt * 0.28
                m['growth'] = 1.0 if ng > 1.0 else ng
        for fl in self.wildflowers:
            if fl['growth'] < 1.0:
                ng = fl['growth'] + dt * 0.38
                fl['growth'] = 1.0 if ng > 1.0 else ng

        self.next_mushroom_check -= dt
        if self.next_mushroom_check <= 0.0:
            self.next_mushroom_check = rng.uniform(5.0, 8.5) if rain_intensity < 0.2 else rng.uniform(2.0, 3.8)
            self._maybe_sprout_mushroom()

        # Rain wets topsoil and percolates softly downward (only touches top <= 6 rows!)
        if rain_intensity > 0.05:
            wet_row = self.surface_y
            wh = self.wet_h
            if wh > 0:
                wet_slice = self.wetness[wet_row : self.wet_max_y, :]
                add_wet = np.float32(dt * 0.48 * rain_intensity)
                wet_slice[0] += add_wet
                np.minimum(wet_slice[0], _F32_ONE, out=wet_slice[0])
                for r in range(wh - 1, 0, -1):
                    np.maximum(wet_slice[r], wet_slice[r - 1] * _F32_WET_PERC, out=wet_slice[r])
                self.has_wetness = True
                self.wet_dirty = True
            if len(self.wildflowers) < (11 if not self.small else 5) and rng.random() < dt * 0.35 * rain_intensity:
                sx = rng.randint(2, self.w - 3)
                if abs(sx - self.entrance_x) > 4 and all(abs(sx - fl['x']) >= 3 for fl in self.wildflowers):
                    self.wildflowers.append({
                        'x': sx,
                        'color': (118.0, 250.0, 96.0),
                        'phase': rng.uniform(0.0, 6.28),
                        'speed': rng.uniform(1.8, 2.8),
                        'height': 1,
                        'growth': 0.12,
                        'is_sprout': True,
                    })
        elif self.has_wetness:
            wet_slice = self.wetness[self.surface_y : self.wet_max_y, :]
            decay = np.float32(max(0.0, 1.0 - dt * 0.045))
            wet_slice *= decay
            self.wet_dirty = True
            if float(wet_slice.max()) < 0.002:
                wet_slice.fill(_F32_ZERO)
                self.has_wetness = False

        self.next_food_drop -= dt
        if self.next_food_drop <= 0.0:
            self.next_food_drop = rng.uniform(3.0, 5.5)
            self.drop_surface_food(landed=False)

        target_food_y = float(self.surface_y - 1)
        for item in self.surface_food:
            if not item['landed']:
                ny = item['y'] + item['vy'] * dt
                if ny >= target_food_y:
                    item['y'] = target_food_y
                    item['vy'] = 0.0
                    item['landed'] = True
                else:
                    item['y'] = ny

        if self.dust_particles:
            alive_dust: list[dict[str, Any]] = []
            grav = 14.0 * dt
            for dp in self.dust_particles:
                na = dp['age'] + dt
                if na < dp['life']:
                    dp['age'] = na
                    dp['x'] += dp['vx'] * dt
                    dp['y'] += dp['vy'] * dt
                    dp['vy'] += grav
                    alive_dust.append(dp)
            self.dust_particles = alive_dust

        # Staggered navigation: run AT MOST ONE fast flat BFS per tick (ZERO frame spikes!)
        if self._nav_queue:
            nav_key = self._nav_queue.popleft()
            self._nav_pending.discard(nav_key)
            self._refresh_single_nav(nav_key)

        self._update_ants(dt, rain_intensity)

    def _update_ants(self, dt: float, rain_intensity: float):
        rng = self.rng
        sy = self.surface_y
        ex = self.entrance_x
        w = self.w
        dig_mult = self.dig_speed
        num_tips = len(self.dig_tips)
        rain_fast = rain_intensity > 0.25
        rain_shelter = rain_intensity > 0.55
        rain_drop_close = rain_intensity > 0.45
        max_drop_d = 2 if not self.small else 1
        burst_limit = 3 if not self.small else 2

        # Compute landed food list once per tick instead of once per forager!
        landed_food: list[dict[str, Any]] | None = None

        for ant in self.ants:
            prog = ant['progress']
            if prog < 1.0:
                spd = ant['speed']
                if rain_fast and ant['cy'] < sy:
                    spd *= 1.22
                if ant['carrying'] is not None:
                    spd *= 0.90
                prog += spd * dt
                if prog < 1.0:
                    ant['progress'] = prog
                    ax = ant['px'] + (ant['tx'] - ant['px']) * prog
                    ant['x'] = ax
                    if ant['cy'] < sy and ant['ty'] < sy:
                        ant['y'] = self._surface_ant_y(ax)
                    else:
                        ant['y'] = ant['py'] + (ant['ty'] - ant['py']) * prog
                    continue
                ant['progress'] = 1.0
                cx = ant['tx']
                cy = ant['ty']
                ant['cx'] = cx
                ant['cy'] = cy
                ax = float(cx)
                ant['x'] = ax
                ant['y'] = self._surface_ant_y(ax) if cy < sy else float(cy)

            dt_dig = ant['dig_timer']
            if dt_dig > 0.0:
                ant['dig_timer'] = dt_dig - dt * dig_mult
                continue

            wt = ant['wait_timer']
            if wt > 0.0:
                ant['wait_timer'] = wt - dt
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
                            dug_pos = self._advance_dig_tip(tip, t_idx)
                            if dug_pos is not None:
                                nx, ny = dug_pos
                                nb = ant['dig_burst'] + 1
                                ant['dig_burst'] = nb
                                ant['dig_timer'] = rng.uniform(0.10, 0.20)
                                self._begin_move(ant, nx, ny)
                                if nb >= burst_limit:
                                    ant['dig_burst'] = 0
                                    ant['carrying'] = 'dirt'
                                    mh_col = self.biome['mound_hi']
                                    ant['cargo_color'] = (float(mh_col[0]), float(mh_col[1]), float(mh_col[2]))
                                    ant['state'] = 'return_dirt'
                                    ant['drop_side'] = rng.choice((-1, 1))
                            else:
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
                        if abs(cx - ex) >= max_drop_d or (rain_drop_close and abs(cx - ex) >= 1):
                            self._deposit_mound_dirt(cx)
                            ant['carrying'] = None
                            ant['state'] = 'seek_dig'
                            ant['dig_burst'] = 0
                            if num_tips > 1 and rng.random() < 0.35:
                                ant['tip_idx'] = rng.randrange(num_tips)
                            ant['wait_timer'] = rng.uniform(0.06, 0.16)
                        else:
                            nx = cx + side
                            if nx < 1:
                                nx = 1
                            elif nx > w - 2:
                                nx = w - 2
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
                        ant['surface_dir'] = rng.choice((-1, 1))
                    else:
                        ant['state'] = 'forage_surface'

                elif state == 'forage_surface':
                    if landed_food is None:
                        landed_food = [it for it in self.surface_food if it['landed']]
                    if rain_shelter and not landed_food:
                        if cx == ex:
                            self._begin_move(ant, ex, sy)
                            ant['state'] = 'deliver_food'
                        else:
                            self._begin_move(ant, cx + (1 if ex > cx else -1), sy - 1)
                        continue

                    if landed_food:
                        nearest = min(landed_food, key=lambda it: abs(it['x'] - cx))
                        fx = int(nearest['x'] + 0.5)
                        if abs(fx - cx) <= 1:
                            self.surface_food.remove(nearest)
                            landed_food.remove(nearest)
                            ant['carrying'] = 'food'
                            ant['cargo_color'] = nearest['color']
                            ant['dest'] = 'fungus' if (nearest['kind'] == 'leaf' or rng.random() < 0.42) else 'vault'
                            ant['state'] = 'deliver_food'
                            ant['wait_timer'] = 0.10
                        else:
                            nx = cx + (1 if fx > cx else -1)
                            if nx < 1:
                                nx = 1
                            elif nx > w - 2:
                                nx = w - 2
                            self._begin_move(ant, nx, sy - 1)
                    else:
                        nx = cx + ant['surface_dir']
                        if nx <= 2 or nx >= w - 3 or rng.random() < 0.06:
                            ant['surface_dir'] = -ant['surface_dir']
                            nx = cx + ant['surface_dir']
                            if nx < 1:
                                nx = 1
                            elif nx > w - 2:
                                nx = w - 2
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
                        if field[cy * w + cx] <= 2:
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
                    if self.dist_queen[cy * w + cx] <= 2:
                        ant['carrying'] = None
                        ant['wait_timer'] = rng.uniform(0.4, 0.9)
                        ant['state'] = rng.choice(('visit_vault', 'visit_fungus', 'tend_queen'))
                        self._wander_tunnel(ant)
                    else:
                        if not self._step_toward_field(ant, self.dist_queen):
                            self._wander_tunnel(ant)
                elif state == 'visit_vault':
                    if self.dist_vault[cy * w + cx] <= 2:
                        ant['carrying'] = 'food'
                        ant['cargo_color'] = (255.0, 224.0, 96.0)
                        ant['state'] = 'tend_queen'
                        ant['wait_timer'] = rng.uniform(0.2, 0.45)
                    else:
                        if not self._step_toward_field(ant, self.dist_vault):
                            self._wander_tunnel(ant)
                else:
                    if self.dist_fungus[cy * w + cx] <= 2:
                        ant['carrying'] = 'food'
                        ant['cargo_color'] = (115.0, 245.0, 195.0)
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
    _SKY_KEYFRAMES = (
        (0.00, (38.0, 62.0, 128.0), (242.0, 146.0, 92.0), 0.15, 0.55, 0.15, 0.78),   # Rose Dawn
        (0.12, (34.0, 124.0, 228.0), (138.0, 208.0, 248.0), 0.00, 1.00, 0.00, 1.00), # Bright Morning
        (0.34, (44.0, 134.0, 232.0), (168.0, 214.0, 238.0), 0.00, 1.00, 0.00, 1.00), # Sunny Afternoon
        (0.49, (54.0, 38.0, 102.0), (248.0, 120.0, 56.0), 0.18, 0.72, 0.05, 0.80),   # Golden Dusk
        (0.61, (14.0, 18.0, 54.0), (78.0, 42.0, 88.0), 0.74, 0.00, 0.72, 0.46),      # Velvet Twilight
        (0.75, (5.0, 10.0, 30.0), (18.0, 30.0, 60.0), 1.00, 0.00, 1.00, 0.34),       # Starry Night
        (0.90, (16.0, 22.0, 62.0), (118.0, 68.0, 98.0), 0.52, 0.00, 0.52, 0.50),     # Pre-Dawn
        (1.00, (38.0, 62.0, 128.0), (242.0, 146.0, 92.0), 0.15, 0.55, 0.15, 0.78),   # Wrap
    )

    # Handcrafted geological biomes (cycled & procedurally hue-mutated forever!)
    _BASE_BIOMES: list[dict[str, Any]] = [
        {
            'kind': 'meadow',
            'grass_top': (56.0, 186.0, 62.0),
            'grass_dark': (30.0, 118.0, 38.0),
            'grass_accent': (88.0, 216.0, 76.0),
            'mound': (196.0, 142.0, 78.0),
            'mound_hi': (242.0, 200.0, 124.0),
            'soil_layers': [
                (102.0, 66.0, 36.0),   # Rich dark topsoil loam
                (160.0, 100.0, 48.0),  # Warm ochre terracotta clay
                (108.0, 56.0, 34.0),   # Deep umber sandstone
                (44.0, 42.0, 58.0),    # Dark slate bedrock
            ],
            'tunnel_bg': (13.0, 8.0, 8.0),
            'pebble': (168.0, 152.0, 134.0),
            'root': (76.0, 52.0, 28.0),
            'flowers': [(255.0, 224.0, 64.0), (255.0, 88.0, 88.0), (168.0, 178.0, 255.0), (255.0, 148.0, 212.0)],
            'geodes': [
                ((192.0, 68.0, 255.0), (250.0, 214.0, 255.0), (168.0, 62.0, 250.0)),  # Amethyst
                ((36.0, 236.0, 146.0), (210.0, 255.0, 236.0), (30.0, 212.0, 132.0)),  # Emerald
            ],
            'mushrooms': [(68.0, 240.0, 232.0), (112.0, 186.0, 255.0), (248.0, 122.0, 220.0)],
            'fungus': (46.0, 232.0, 172.0),
        },
        {
            'kind': 'autumn',
            'grass_top': (214.0, 148.0, 38.0),
            'grass_dark': (146.0, 78.0, 24.0),
            'grass_accent': (232.0, 68.0, 46.0),
            'mound': (184.0, 110.0, 62.0),
            'mound_hi': (240.0, 172.0, 106.0),
            'soil_layers': [
                (96.0, 52.0, 32.0),    # Deep cinnamon woodland loam
                (158.0, 84.0, 42.0),   # Burnt sienna clay
                (98.0, 46.0, 38.0),    # Mahogany sandstone
                (48.0, 36.0, 52.0),    # Plum slate bedrock
            ],
            'tunnel_bg': (14.0, 8.0, 9.0),
            'pebble': (174.0, 142.0, 124.0),
            'root': (74.0, 46.0, 26.0),
            'flowers': [(255.0, 198.0, 46.0), (248.0, 66.0, 52.0), (255.0, 238.0, 126.0), (242.0, 114.0, 162.0)],
            'geodes': [
                ((255.0, 188.0, 36.0), (255.0, 246.0, 186.0), (235.0, 152.0, 30.0)),  # Golden Citrine
                ((250.0, 56.0, 118.0), (255.0, 206.0, 226.0), (225.0, 44.0, 102.0)),  # Ruby Garnet
            ],
            'mushrooms': [(255.0, 192.0, 74.0), (92.0, 242.0, 218.0), (255.0, 122.0, 172.0)],
            'fungus': (126.0, 242.0, 128.0),
        },
        {
            'kind': 'crystal',
            'grass_top': (42.0, 178.0, 148.0),
            'grass_dark': (24.0, 106.0, 102.0),
            'grass_accent': (98.0, 240.0, 224.0),
            'mound': (142.0, 156.0, 186.0),
            'mound_hi': (202.0, 220.0, 244.0),
            'soil_layers': [
                (64.0, 76.0, 112.0),   # Cool twilight slate loam
                (82.0, 102.0, 156.0),  # Indigo blue shale
                (88.0, 56.0, 130.0),   # Deep amethyst stone
                (34.0, 34.0, 58.0),    # Obsidian-blue bedrock
            ],
            'tunnel_bg': (8.0, 10.0, 19.0),
            'pebble': (162.0, 182.0, 218.0),
            'root': (78.0, 118.0, 136.0),
            'flowers': [(96.0, 248.0, 255.0), (218.0, 144.0, 255.0), (255.0, 236.0, 136.0), (118.0, 255.0, 194.0)],
            'geodes': [
                ((52.0, 238.0, 255.0), (220.0, 254.0, 255.0), (40.0, 206.0, 248.0)),  # Cyan Quartz
                ((252.0, 82.0, 228.0), (255.0, 216.0, 252.0), (222.0, 62.0, 206.0)),  # Neon Rose Quartz
            ],
            'mushrooms': [(74.0, 246.0, 255.0), (226.0, 124.0, 255.0), (108.0, 255.0, 198.0)],
            'fungus': (62.0, 238.0, 252.0),
        },
        {
            'kind': 'volcanic',
            'grass_top': (122.0, 152.0, 46.0),
            'grass_dark': (70.0, 88.0, 30.0),
            'grass_accent': (236.0, 124.0, 42.0),
            'mound': (142.0, 96.0, 68.0),
            'mound_hi': (206.0, 146.0, 98.0),
            'soil_layers': [
                (92.0, 64.0, 48.0),    # Ash-brown highland topsoil
                (144.0, 74.0, 44.0),   # Rust ironstone
                (78.0, 56.0, 54.0),    # Dark basalt rock
                (38.0, 28.0, 34.0),    # Magma-veined obsidian
            ],
            'tunnel_bg': (13.0, 9.0, 9.0),
            'pebble': (156.0, 128.0, 114.0),
            'root': (102.0, 66.0, 38.0),
            'flowers': [(255.0, 132.0, 46.0), (255.0, 218.0, 62.0), (255.0, 82.0, 82.0), (176.0, 244.0, 88.0)],
            'geodes': [
                ((255.0, 122.0, 32.0), (255.0, 232.0, 158.0), (242.0, 96.0, 24.0)),   # Fire Opal
                ((138.0, 252.0, 60.0), (228.0, 255.0, 186.0), (112.0, 220.0, 44.0)),  # Peridot
            ],
            'mushrooms': [(255.0, 152.0, 60.0), (110.0, 250.0, 140.0), (92.0, 228.0, 255.0)],
            'fungus': (172.0, 246.0, 76.0),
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

        # Sky stars (flat precomputed tuples) & drifting clouds
        self.__stars: list[tuple[int, float, float, float, float, float, float]] = []
        sky_h = self.__surface_y
        num_stars = max(6, int(w * sky_h / 24))
        star_coords: list[tuple[int, int]] = []
        star_palette = (
            (236.0, 244.0, 255.0),
            (255.0, 242.0, 212.0),
            (195.0, 224.0, 255.0),
        )
        for _ in range(num_stars):
            sx = random.randint(0, w - 1)
            sy_s = random.randint(0, max(0, sky_h - 2))
            if any(abs(sx - ox) <= 2 and abs(sy_s - oy) <= 1 for ox, oy in star_coords):
                continue
            star_coords.append((sx, sy_s))
            c = random.choice(star_palette)
            self.__stars.append((
                (sy_s * w + sx) * 3,
                c[0], c[1], c[2],
                random.uniform(0.42, 0.92),
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(1.6, 3.6),
            ))

        self.__clouds: list[dict[str, float]] = []
        for idx in range(2 if not self.__small else 1):
            rx = random.uniform(3.0, 4.8) if not self.__small else 2.2
            self.__clouds.append({
                'x': w * (0.24 + idx * 0.48),
                'y': max(0.8, sky_h * (0.26 + idx * 0.18)),
                'rx': rx,
                'inv_rx': 1.0 / max(1.0, rx),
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

        # Reusable float32 canvas, scratch buffers & zero-copy memoryviews (updated in-place!)
        sub_h = h - self.__surface_y
        self.__canvas = np.zeros((h, w, 3), dtype=np.float32)
        self.__canvas_mv: Any = memoryview(self.__canvas.ravel())
        self.__sub_buf_a = np.zeros((h, w, 3), dtype=np.float32)
        self.__sub_buf_a_mv: Any = memoryview(self.__sub_buf_a.ravel())
        self.__sub_buf_b = np.zeros((h, w, 3), dtype=np.float32)
        self.__sub_buf_b_mv: Any = memoryview(self.__sub_buf_b.ravel())
        self.__scroll_stack = np.zeros((2 * sub_h + 1, w, 3), dtype=np.float32)
        self.__sky_grad = np.zeros((sky_h, 1, 3), dtype=np.float32)
        self.__sky_grad_mv: Any = memoryview(self.__sky_grad.ravel())
        self.__grass_row_buf = np.zeros((w, 3), dtype=np.float32)
        self.__grass_wet_buf = np.zeros((w, 1), dtype=np.float32)
        self.__sun_glow_cache: tuple[float, float, float, list[tuple[int, float]]] | None = None
        self.__moon_glow_cache: tuple[float, float, float, list[tuple[int, float]]] | None = None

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

        # --- RENDER PASSES (all writes go in-place into float32 self.__canvas!) ---
        zenith, horizon, star_vis, sun_vis, moon_vis, ambient = self.__sample_sky_state()

        self.__render_sky(zenith, horizon, star_vis, sun_vis, moon_vis)

        if not self.__transitioning or self.__next_world is None:
            self.__render_subterranean_world(self.__world, self.__canvas, self.__canvas_mv, ambient)
            self.__render_surface_details(self.__world, ambient, alpha=1.0)
        else:
            u = _smoothstep(0.0, 1.0, self.__transition_t / self.__transition_dur)
            sy = self.__surface_y
            h = self.__h
            sub_h = h - sy

            self.__render_subterranean_world(self.__world, self.__sub_buf_a, self.__sub_buf_a_mv, ambient)
            self.__render_subterranean_world(self.__next_world, self.__sub_buf_b, self.__sub_buf_b_mv, ambient)

            # Vectorized subpixel vertical geological descent with feathered 2px seam!
            stack = self.__scroll_stack
            if sub_h > 1:
                np.copyto(stack[: sub_h - 1], self.__sub_buf_a[sy : h - 1])
            stack[sub_h - 1] = self.__sub_buf_a[h - 1] * _F32_SEAM_A + self.__sub_buf_b[sy] * _F32_SEAM_B
            np.copyto(stack[sub_h : 2 * sub_h], self.__sub_buf_b[sy:h])
            np.copyto(stack[2 * sub_h], self.__sub_buf_b[h - 1])

            shift = u * float(sub_h)
            ishift = int(shift)
            frac = shift - ishift

            if frac < 1e-4:
                np.copyto(self.__canvas[sy:h], stack[ishift : ishift + sub_h])
            else:
                np.multiply(stack[ishift : ishift + sub_h], np.float32(1.0 - frac), out=self.__canvas[sy:h])
                self.__canvas[sy:h] += stack[ishift + 1 : ishift + 1 + sub_h] * np.float32(frac)

            self.__render_surface_details(self.__world, ambient, alpha=1.0 - u)
            self.__render_surface_details(self.__next_world, ambient, alpha=u)

        if self.__raindrops:
            self.__render_rain()

        self.__canvas.clip(_F32_ZERO, _F32_255, out=self.__canvas)
        frame = self.__canvas.astype(np.uint8)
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
                inv = 1.0 - u
                return (
                    (z0[0] * inv + z1[0] * u, z0[1] * inv + z1[1] * u, z0[2] * inv + z1[2] * u),
                    (h0[0] * inv + h1[0] * u, h0[1] * inv + h1[1] * u, h0[2] * inv + h1[2] * u),
                    st0 * inv + st1 * u,
                    su0 * inv + su1 * u,
                    m0 * inv + m1 * u,
                    a0 * inv + a1 * u,
                )
        _, z, h, st, su, m, a = kfs[0]
        return z, h, st, su, m, a

    def __update_weather(self, dt: float):
        w = self.__w
        for cl in self.__clouds:
            nx = cl['x'] + cl['vx'] * dt
            if nx > w + cl['rx'] + 4.0:
                nx = -cl['rx'] - 3.0
            cl['x'] = nx

        self.__rain_timer -= dt
        if self.__rain_timer <= 0.0:
            if self.__rain_target > 0.0:
                self.__rain_target = 0.0
                self.__rain_timer = random.uniform(42.0, 60.0)
            else:
                self.__rain_target = random.uniform(0.68, 0.92)
                self.__rain_timer = random.uniform(11.0, 15.0)

        ri = self.__rain_intensity
        rt = self.__rain_target
        if ri != rt:
            step = dt * 0.85
            if step > 1.0:
                step = 1.0
            ri += (rt - ri) * step
            if ri < 0.01 and rt == 0.0:
                ri = 0.0
            self.__rain_intensity = ri

        if ri > 0.05:
            target_drops = max(6, int(w * 0.34 * ri))
            sy_f = float(self.__surface_y)
            w_f = float(w)
            while len(self.__raindrops) < target_drops:
                self.__raindrops.append({
                    'x': random.uniform(0.0, w_f),
                    'y': random.uniform(-2.0, sy_f),
                    'speed': random.uniform(14.0, 21.0),
                    'alpha': random.uniform(0.55, 0.95),
                })

        if self.__raindrops:
            alive: list[dict[str, float]] = []
            sy_f = float(self.__surface_y)
            w_pad = float(w + 4)
            dx_k = 0.24 * dt
            for drop in self.__raindrops:
                spd = drop['speed']
                drop['x'] -= spd * dx_k
                ny = drop['y'] + spd * dt
                if ny < sy_f:
                    drop['y'] = ny
                    alive.append(drop)
                elif ri > 0.05:
                    drop['x'] = random.uniform(0.0, w_pad)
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
        ri = self.__rain_intensity
        rain_dim = 1.0 - ri * 0.38
        rain_b_dim = 1.0 - ri * 0.22
        mv = self.__canvas_mv

        # Broadcast tiny (sy, 1, 3) float32 gradient into canvas[:sy]
        zr, zg, zb = zenith
        hr, hg, hb = horizon
        inv_sy = 1.0 / (float(sy - 1) if sy > 1 else 1.0)
        g_mv = self.__sky_grad_mv
        for y in range(sy):
            t = y * inv_sy
            inv_t = 1.0 - t
            off = y * 3
            g_mv[off] = (zr * inv_t + hr * t) * rain_dim
            g_mv[off + 1] = (zg * inv_t + hg * t) * rain_dim
            g_mv[off + 2] = (zb * inv_t + hb * t) * rain_b_dim
        self.__canvas[:sy, :, :] = self.__sky_grad

        # Twinkling night stars
        eff_stars = star_vis * (1.0 - ri * 0.80)
        if eff_stars > 0.04:
            sin = math.sin
            for off, sr, sg, sb, base_b, phase, speed in self.__stars:
                b = base_b * (0.58 + 0.42 * sin(now * speed + phase)) * eff_stars
                mv[off] += sr * b
                mv[off + 1] += sg * b
                mv[off + 2] += sb * b

        # Drifting Sun (day -> golden dusk)
        eff_sun = sun_vis * (1.0 - ri * 0.72)
        if eff_sun > 0.03:
            arc = (self.__sky_phase - 0.02) / 0.52
            if arc < 0.0:
                arc = 0.0
            elif arc > 1.0:
                arc = 1.0
            sun_x = w * (0.14 + arc * 0.72)
            sun_y = (sy - 1.5) - math.sin(arc * math.pi) * (sy - 2.3 if sy - 2.3 > 1.2 else 1.2)
            if sun_y < 0.9:
                sun_y = 0.9
            dusk_warm = abs(arc - 0.5) * 2.0
            sun_col = _lerp_rgb(_SUN_DAY, _SUN_DUSK, dusk_warm ** 1.6)
            self.__draw_celestial_glow(sun_x, sun_y, 1.35 if not self.__small else 0.9, sun_col, eff_sun, crescent=False)

        # Glowing Crescent Moon (twilight/night sky)
        eff_moon = moon_vis * (1.0 - ri * 0.75)
        if eff_moon > 0.03:
            arc = (self.__sky_phase - 0.54) / 0.42
            if arc < 0.0:
                arc = 0.0
            elif arc > 1.0:
                arc = 1.0
            moon_x = w * (0.12 + arc * 0.74)
            moon_y = (sy - 1.7) - math.sin(arc * math.pi) * (sy - 2.6 if sy - 2.6 > 1.0 else 1.0)
            if moon_y < 1.0:
                moon_y = 1.0
            self.__draw_celestial_glow(moon_x, moon_y, 1.45 if not self.__small else 0.9, _MOON_COL, eff_moon, crescent=True)

        # Soft drifting clouds
        dark_u = star_vis * 0.85
        r_u = ri * 0.74
        if r_u > dark_u:
            dark_u = r_u
        cloud_tint = _lerp_rgb(_CLOUD_DAY, _CLOUD_DARK, dark_u)
        if 0.42 <= self.__sky_phase <= 0.58:
            dusk_u = 1.0 - abs(self.__sky_phase - 0.50) / 0.08
            cloud_tint = _lerp_rgb(cloud_tint, _CLOUD_DUSK, dusk_u * 0.68)
        cr, cg, cb = cloud_tint
        cloud_alpha_base = 0.42 + ri * 0.25
        w3 = w * 3
        for cl in self.__clouds:
            cx = cl['x']
            cy = cl['y']
            rx = cl['rx']
            inv_rx = cl['inv_rx']
            x0 = int(math.floor(cx - rx - 1.0))
            if x0 < 0:
                x0 = 0
            x1 = int(math.ceil(cx + rx + 1.0))
            if x1 >= w:
                x1 = w - 1
            if x0 > x1:
                continue
            y0 = int(cy - 1.0)
            if y0 < 0:
                y0 = 0
            y1 = int(cy + 2.0)
            if y1 > sy:
                y1 = sy
            for y in range(y0, y1):
                dy = (y - cy) * 1.6
                dy2 = dy * dy
                if dy2 >= 1.0:
                    continue
                row_off = y * w3
                for x in range(x0, x1 + 1):
                    dx = (x - cx) * inv_rx
                    d2 = dx * dx + dy2
                    if d2 < 1.0:
                        a = ((1.0 - d2) ** 1.4) * cloud_alpha_base
                        inv = 1.0 - a
                        off = row_off + x * 3
                        mv[off] = mv[off] * inv + cr * a
                        mv[off + 1] = mv[off + 1] * inv + cg * a
                        mv[off + 2] = mv[off + 2] * inv + cb * a

    def __draw_celestial_glow(
        self,
        cx: float,
        cy: float,
        radius: float,
        col: tuple[float, float, float],
        alpha: float,
        crescent: bool,
    ):
        cache = self.__moon_glow_cache if crescent else self.__sun_glow_cache
        if (
            cache is not None
            and abs(cx - cache[0]) <= 0.08
            and abs(cy - cache[1]) <= 0.08
            and radius == cache[2]
        ):
            patch = cache[3]
        else:
            w = self.__w
            sy = self.__surface_y
            halo_r = radius + 2.5
            halo_r2 = halo_r * halo_r
            x0 = int(math.floor(cx - halo_r))
            if x0 < 0:
                x0 = 0
            x1 = int(math.ceil(cx + halo_r))
            if x1 >= w:
                x1 = w - 1
            y0 = int(math.floor(cy - halo_r))
            if y0 < 0:
                y0 = 0
            y1 = int(math.ceil(cy + halo_r))
            if y1 >= sy:
                y1 = sy - 1

            inv_den = -1.0 / (radius * 2.0 if radius * 2.0 > 1.5 else 1.5)
            halo_k = 0.26 if crescent else 0.38
            r_pad = radius + 0.35
            w3 = w * 3
            sqrt = math.sqrt
            exp = math.exp
            patch = []

            if crescent:
                scx = cx + radius * 0.62
                scy = cy - radius * 0.14
                sr_cut = radius * 0.78
                inv_045 = 1.0 / 0.45
                for y in range(y0, y1 + 1):
                    dy = y - cy
                    dy2 = dy * dy
                    sdy = y - scy
                    sdy2 = sdy * sdy
                    row_off = y * w3
                    for x in range(x0, x1 + 1):
                        dx = x - cx
                        d2 = dx * dx + dy2
                        if d2 > halo_r2:
                            continue
                        d = sqrt(d2)
                        halo = exp(d2 * inv_den) * halo_k
                        disk = (r_pad - d) * 1.25
                        if disk <= 0.0:
                            disk = 0.0
                        else:
                            if disk > 1.0:
                                disk = 1.0
                            sdx = x - scx
                            cut = (sqrt(sdx * sdx + sdy2) - sr_cut) * inv_045
                            if cut <= 0.0:
                                disk = 0.0
                            elif cut < 1.0:
                                disk *= cut
                        patch.append((row_off + x * 3, halo + disk * 0.96))
                self.__moon_glow_cache = (cx, cy, radius, patch)
            else:
                for y in range(y0, y1 + 1):
                    dy = y - cy
                    dy2 = dy * dy
                    row_off = y * w3
                    for x in range(x0, x1 + 1):
                        dx = x - cx
                        d2 = dx * dx + dy2
                        if d2 > halo_r2:
                            continue
                        d = sqrt(d2)
                        halo = exp(d2 * inv_den) * halo_k
                        disk = (r_pad - d) * 1.25
                        if disk <= 0.0:
                            disk = 0.0
                        elif disk > 1.0:
                            disk = 1.0
                        patch.append((row_off + x * 3, halo + disk * 0.96))
                self.__sun_glow_cache = (cx, cy, radius, patch)

        cr, cg, cb = col[0] * alpha, col[1] * alpha, col[2] * alpha
        mv = self.__canvas_mv
        for off, strength in patch:
            mv[off] += cr * strength
            mv[off + 1] += cg * strength
            mv[off + 2] += cb * strength

    def __render_rain(self):
        w = self.__w
        sy = self.__surface_y
        mv = self.__canvas_mv
        w3 = w * 3
        sy_off = sy * w3
        for drop in self.__raindrops:
            x = int(drop['x'] + 0.5)
            y = int(drop['y'] + 0.5)
            a = drop['alpha']
            if 0 <= x < w:
                if 0 <= y < sy:
                    off = y * w3 + x * 3
                    mv[off] += 155.0 * a
                    mv[off + 1] += 210.0 * a
                    mv[off + 2] += 255.0 * a
                    tx = x + 1
                    ty = y - 1
                    if tx < w and ty >= 0:
                        toff = ty * w3 + tx * 3
                        mv[toff] += 75.0 * a
                        mv[toff + 1] += 118.0 * a
                        mv[toff + 2] += 165.0 * a
                if y == sy - 1 and a > 0.58:
                    soff = sy_off + x * 3
                    mv[soff] += 62.0 * a
                    mv[soff + 1] += 96.0 * a
                    mv[soff + 2] += 132.0 * a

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
        mv = self.__canvas_mv
        w3 = w * 3
        full_alpha = alpha >= 0.999

        g_top = biome['grass_top']
        m_col = biome['mound']
        m_hi = biome['mound_hi']

        # 1. Vectorized & cached grass crust row (y = sy) — leave entrance doorway dark!
        if world.has_wetness:
            row_buf = self.__grass_row_buf
            gw = self.__grass_wet_buf
            np.multiply(world.wetness[sy, :], _F32_WET_GRASS, out=gw[:, 0])
            np.subtract(_F32_ONE, gw[:, 0], out=gw[:, 0])
            gw *= np.float32(light)
            np.multiply(world.grass_base_rgb, gw, out=row_buf)
            row_buf[world.entrance_x] = world.tunnel_bg_f32
        else:
            if abs(light - world.cached_grass_light) >= 0.0015:
                np.multiply(world.grass_base_rgb, np.float32(light), out=world.grass_cached_row)
                world.grass_cached_row[world.entrance_x] = world.tunnel_bg_f32
                world.cached_grass_light = light
            row_buf = world.grass_cached_row

        if full_alpha:
            np.copyto(self.__canvas[sy], row_buf)
        else:
            self.__canvas[sy] *= np.float32(1.0 - alpha)
            self.__canvas[sy] += row_buf * np.float32(alpha)

        # Tiny grass blades along y = sy - 1
        if world.grass_blade_xs:
            ba = alpha * 0.62
            inv_ba = 1.0 - ba
            br = g_top[0] * light * 0.85 * ba
            bg = g_top[1] * light * 0.94 * ba
            bb = g_top[2] * light * 0.82 * ba
            blade_row_off = (sy - 1) * w3
            for x in world.grass_blade_xs:
                off = blade_row_off + x * 3
                mv[off] = mv[off] * inv_ba + br
                mv[off + 1] = mv[off + 1] * inv_ba + bg
                mv[off + 2] = mv[off + 2] * inv_ba + bb

        # 2. Pointed sandy anthill mound flanking the entrance (only 6 columns!)
        mound_h = world.mound_height
        has_wet = world.has_wetness
        wet_arr = world.wetness
        mr0, mg0, mb0 = m_col
        mhr, mhg, mhb = m_hi
        sy_row_off = sy * w3
        inv_a = 1.0 - alpha
        for x in range(world.mound_x_lo, world.mound_x_hi):
            mh = mound_h[x]
            if mh <= 0.15:
                continue
            m_lit = light * (1.0 - float(wet_arr[sy, x]) * 0.30) if has_wet else light
            cr, cg, cb = mr0 * m_lit, mg0 * m_lit, mb0 * m_lit
            off = sy_row_off + x * 3
            if full_alpha:
                mv[off] = cr
                mv[off + 1] = cg
                mv[off + 2] = cb
            else:
                mv[off] = mv[off] * inv_a + cr * alpha
                mv[off + 1] = mv[off + 1] * inv_a + cg * alpha
                mv[off + 2] = mv[off + 2] * inv_a + cb * alpha

            levels = int(mh)
            rem = mh - levels
            for lv in range(1, levels + 1):
                py = sy - lv
                if py >= 0:
                    if lv == levels:
                        lr, lg, lb = mhr * m_lit, mhg * m_lit, mhb * m_lit
                    else:
                        lr, lg, lb = cr, cg, cb
                    loff = py * w3 + x * 3
                    if full_alpha:
                        mv[loff] = lr
                        mv[loff + 1] = lg
                        mv[loff + 2] = lb
                    else:
                        mv[loff] = mv[loff] * inv_a + lr * alpha
                        mv[loff + 1] = mv[loff + 1] * inv_a + lg * alpha
                        mv[loff + 2] = mv[loff + 2] * inv_a + lb * alpha

            if rem > 0.25:
                py = sy - levels - 1
                if py >= 0:
                    ra = alpha * rem * 0.82
                    if ra > 1.0:
                        ra = 1.0
                    inv_ra = 1.0 - ra
                    roff = py * w3 + x * 3
                    mv[roff] = mv[roff] * inv_ra + mhr * m_lit * ra
                    mv[roff + 1] = mv[roff + 1] * inv_ra + mhg * m_lit * ra
                    mv[roff + 2] = mv[roff + 2] * inv_ra + mhb * m_lit * ra

        # 3. Swaying wildflowers & post-rain sprouts
        stem_r = g_top[0] * light * 0.85
        stem_g = g_top[1] * light * 1.05
        stem_b = g_top[2] * light * 0.85
        fl_amb = 0.60 + 0.40 * ambient
        sin = math.sin
        sy1_row = (sy - 1) * w3
        sy2_row = (sy - 2) * w3
        for fl in world.wildflowers:
            fx = fl['x']
            growth = fl['growth']
            fa = alpha * growth
            if fa > 1.0:
                fa = 1.0
            inv_fa = 1.0 - fa
            fcol = fl['color']
            fr = fcol[0] * fl_amb * fa
            fg_c = fcol[1] * fl_amb * fa
            fb = fcol[2] * fl_amb * fa
            if fl['height'] >= 2 and growth > 0.55 and sy >= 2:
                sway = sin(now * fl['speed'] + fl['phase'])
                tip_x = fx + (1 if sway > 0.68 else (-1 if sway < -0.68 else 0))
                if tip_x < 0:
                    tip_x = 0
                elif tip_x >= w:
                    tip_x = w - 1
                off1 = sy1_row + fx * 3
                mv[off1] = mv[off1] * inv_fa + stem_r * fa
                mv[off1 + 1] = mv[off1 + 1] * inv_fa + stem_g * fa
                mv[off1 + 2] = mv[off1 + 2] * inv_fa + stem_b * fa
                off2 = sy2_row + tip_x * 3
                mv[off2] = mv[off2] * inv_fa + fr
                mv[off2 + 1] = mv[off2 + 1] * inv_fa + fg_c
                mv[off2 + 2] = mv[off2 + 2] * inv_fa + fb
            elif sy >= 1:
                off1 = sy1_row + fx * 3
                mv[off1] = mv[off1] * inv_fa + fr
                mv[off1 + 1] = mv[off1 + 1] * inv_fa + fg_c
                mv[off1 + 2] = mv[off1 + 2] * inv_fa + fb

        # 4. Surface food crumbs / golden seeds / berries
        food_lit = 0.72 + 0.28 * ambient
        h = self.__h
        for item in world.surface_food:
            fx = int(item['x'] + 0.5)
            fy = int(item['y'] + 0.5)
            if 0 <= fx < w and 0 <= fy < h:
                c = item['color']
                off = fy * w3 + fx * 3
                if full_alpha:
                    mv[off] = c[0] * food_lit
                    mv[off + 1] = c[1] * food_lit
                    mv[off + 2] = c[2] * food_lit
                else:
                    mv[off] = mv[off] * inv_a + c[0] * food_lit * alpha
                    mv[off + 1] = mv[off + 1] * inv_a + c[1] * food_lit * alpha
                    mv[off + 2] = mv[off + 2] * inv_a + c[2] * food_lit * alpha

        # 5. Surface-level ants (marching on grass & climbing anthill slopes!)
        sy_thresh = float(sy - 0.1)
        lit = 0.74 + 0.26 * ambient
        small = self.__small
        body_a = alpha * 0.90
        inv_body_a = 1.0 - body_a
        for ant in world.ants:
            ay = ant['y']
            if ay < sy_thresh:
                hx = int(ant['x'] + 0.5)
                hy = int(ay + 0.5)
                if hx < 0 or hx >= w or hy < 0 or hy >= h:
                    continue
                dx = ant['dir_x']
                step_x = 1 if dx > 0.2 else (-1 if dx < -0.2 else 0)
                if not small:
                    bx = hx - step_x
                    if 0 <= bx < w:
                        bc = ant['body_base']
                        boff = hy * w3 + bx * 3
                        mv[boff] = mv[boff] * inv_body_a + bc[0] * lit * body_a
                        mv[boff + 1] = mv[boff + 1] * inv_body_a + bc[1] * lit * body_a
                        mv[boff + 2] = mv[boff + 2] * inv_body_a + bc[2] * lit * body_a
                hc = ant['head_base']
                hoff = hy * w3 + hx * 3
                if full_alpha:
                    mv[hoff] = hc[0] * lit
                    mv[hoff + 1] = hc[1] * lit
                    mv[hoff + 2] = hc[2] * lit
                else:
                    mv[hoff] = mv[hoff] * inv_a + hc[0] * lit * alpha
                    mv[hoff + 1] = mv[hoff + 1] * inv_a + hc[1] * lit * alpha
                    mv[hoff + 2] = mv[hoff + 2] * inv_a + hc[2] * lit * alpha
                if ant['carrying'] is not None:
                    cc = ant['cargo_color']
                    cx_p = hx + step_x
                    cy_p = hy - 1
                    if 0 <= cx_p < w and 0 <= cy_p < h:
                        coff = cy_p * w3 + cx_p * 3
                    elif hy - 1 >= 0:
                        coff = (hy - 1) * w3 + hx * 3
                    else:
                        continue
                    if full_alpha:
                        mv[coff] = cc[0] * lit
                        mv[coff + 1] = cc[1] * lit
                        mv[coff + 2] = cc[2] * lit
                    else:
                        mv[coff] = mv[coff] * inv_a + cc[0] * lit * alpha
                        mv[coff + 1] = mv[coff + 1] * inv_a + cc[1] * lit * alpha
                        mv[coff + 2] = mv[coff + 2] * inv_a + cc[2] * lit * alpha

    # ------------------------------------------------------------------
    # SUBTERRANEAN CROSS-SECTION RENDERER (CACHED BG + ZERO-COPY MV)
    # ------------------------------------------------------------------

    def __render_subterranean_world(
        self,
        world: _StratumWorld,
        target: np.ndarray,
        mv: Any,
        ambient: float,
    ):
        w = self.__w
        h = self.__h
        sy = self.__surface_y
        now = self.__time
        biome = world.biome
        cell_flat = world.cell_flat
        tunnel = _CELL_TUNNEL
        sin = math.sin
        w3 = w * 3

        # 1 & 2. Copy dirty-tracked cached soil/rim/floor/tunnel backdrop in ~1.5 us!
        sub_light = 0.86 + 0.14 * ambient
        world.ensure_sub_cache(sub_light)
        np.copyto(target[sy:h], world.sub_cached_rgb)

        # Volcanic magma veins softly pulsing in obsidian bedrock
        if world.magma_offs:
            pulse = 0.55 + 0.45 * sin(now * 2.1)
            mr = 185.0 + 70.0 * pulse
            mg = 52.0 + 48.0 * pulse
            for off in world.magma_offs:
                mv[off] = mr
                mv[off + 1] = mg
                mv[off + 2] = 14.0

        # 3. Buried & Discovered Underground Wonders!
        for g in world.geodes:
            rev = g['reveal']
            main_r, main_g, main_b = g['main']
            hi_r, hi_g, hi_b = g['hi']
            pulse = 0.80 + 0.20 * sin(now * 2.6 + g['phase'])

            if rev > 0.05:
                gl_r, gl_g, gl_b = g['glow']
                rp = rev * pulse
                tun_r, tun_g, tun_b = gl_r * rp * 0.56, gl_g * rp * 0.56, gl_b * rp * 0.56
                soil_r, soil_g, soil_b = gl_r * rp * 0.22, gl_g * rp * 0.22, gl_b * rp * 0.22
                for off, fidx, base_a in g['glow_cells']:
                    if cell_flat[fidx] == tunnel:
                        mv[off] += tun_r * base_a
                        mv[off + 1] += tun_g * base_a
                        mv[off + 2] += tun_b * base_a
                    else:
                        mv[off] += soil_r * base_a
                        mv[off + 1] += soil_g * base_a
                        mv[off + 2] += soil_b * base_a

            vis = 0.34 + 0.66 * rev
            inv_vis = 1.0 - vis
            show_hi = rev > 0.20
            now48 = now * 4.8
            for off, sr, sg, sb, is_hi, ph_off in g['render_cells']:
                if is_hi:
                    sp = (0.82 + 0.18 * sin(now48 + ph_off)) * vis
                    if show_hi:
                        mv[off] = sr * inv_vis + hi_r * sp
                        mv[off + 1] = sg * inv_vis + hi_g * sp
                        mv[off + 2] = sb * inv_vis + hi_b * sp
                    else:
                        mv[off] = sr * inv_vis + main_r * sp
                        mv[off + 1] = sg * inv_vis + main_g * sp
                        mv[off + 2] = sb * inv_vis + main_b * sp
                else:
                    vp = pulse * vis
                    mv[off] = sr * inv_vis + main_r * vp
                    mv[off + 1] = sg * inv_vis + main_g * vp
                    mv[off + 2] = sb * inv_vis + main_b * vp

        # Pale Fossil (spiral ammonite / dino skeleton)
        if world.fossil is not None:
            fos = world.fossil
            vis = 0.44 + 0.56 * fos['reveal']
            inv_vis = 1.0 - vis
            for off, sr, sg, sb, br, bg, bb in fos['render_cells']:
                mv[off] = sr * inv_vis + br * vis
                mv[off + 1] = sg * inv_vis + bg * vis
                mv[off + 2] = sb * inv_vis + bb * vis

        # Buried Gold Coins / Ancient Relic
        if world.relic is not None:
            rel = world.relic
            rev = rel['reveal']
            s_g = sin(now * 3.8 + rel['phase'])
            glint = (s_g ** 5) if s_g > 0.0 else 0.0
            if rev > 0.05:
                k = rev * (0.36 + 0.22 * glint)
                kr, kg, kb = 255.0 * k, 200.0 * k, 54.0 * k
                for off, fidx, base_a in rel['glow_cells']:
                    if cell_flat[fidx] == tunnel:
                        mv[off] += kr * base_a
                        mv[off + 1] += kg * base_a
                        mv[off + 2] += kb * base_a
            vis = 0.38 + 0.62 * rev
            inv_vis = 1.0 - vis
            hi_gold = _GOLD_FLASH if (glint > 0.40 and rev > 0.2) else _GOLD_HI
            hr_g, hg_g, hb_g = hi_gold[0] * vis, hi_gold[1] * vis, hi_gold[2] * vis
            lr_g, lg_g, lb_g = _GOLD_LO[0] * vis, _GOLD_LO[1] * vis, _GOLD_LO[2] * vis
            for off, sr, sg, sb, is_hi in rel['render_cells']:
                if is_hi:
                    mv[off] = sr * inv_vis + hr_g
                    mv[off + 1] = sg * inv_vis + hg_g
                    mv[off + 2] = sb * inv_vis + hb_g
                else:
                    mv[off] = sr * inv_vis + lr_g
                    mv[off + 1] = sg * inv_vis + lg_g
                    mv[off + 2] = sb * inv_vis + lb_g

        # 4. Cultivated Fungus Garden (softly glowing emerald-cyan coral chamber!)
        fg_r, fg_g, fg_b = biome['fungus']
        now22 = now * 2.2
        for node in world.fungus_garden['nodes']:
            pulse = 0.74 + 0.26 * sin(now22 + node['phase'])
            if cell_flat[node['idx']] == tunnel:
                tb_k = pulse * (1.06 if node['tier'] == 1 else 0.78)
                off = node['off']
                mv[off] = fg_r * tb_k
                mv[off + 1] = fg_g * tb_k
                mv[off + 2] = fg_b * tb_k
            ga = 0.16 * pulse
            gr_f, gg_f, gb_f = fg_r * ga, fg_g * ga, fg_b * ga
            for noff, nidx in node['nbrs']:
                if cell_flat[nidx] == tunnel:
                    mv[noff] += gr_f
                    mv[noff + 1] += gg_f
                    mv[noff + 2] += gb_f

        # 5. Food Vault Stash (visible piled golden seeds & berries!)
        for off, up_off, up_idx, sr, sg, sb in world.vault_render_stash:
            mv[off] = sr
            mv[off + 1] = sg
            mv[off + 2] = sb
            if up_idx >= 0 and cell_flat[up_idx] == tunnel:
                mv[up_off] += sr * 0.13
                mv[up_off + 1] += sg * 0.13
                mv[up_off + 2] += sb * 0.10

        # 6. Bioluminescent Cavern Mushrooms sprouting in chambers!
        if world.mushrooms:
            now24 = now * 2.4
            for m in world.mushrooms:
                gr = m['growth']
                cr, cg, cb = m['cap']
                pulse = (0.76 + 0.24 * sin(now24 + m['phase'])) * gr
                pr, pg, pb = cr * pulse, cg * pulse, cb * pulse
                for off, fidx, base_a in m['glow_cells']:
                    if cell_flat[fidx] == tunnel:
                        mv[off] += pr * base_a
                        mv[off + 1] += pg * base_a
                        mv[off + 2] += pb * base_a
                cap_idx = m['cap_idx']
                stem_off = m['stem_off']
                if gr > 0.35 and cap_idx >= 0 and cell_flat[cap_idx] == tunnel:
                    mv[stem_off] = 178.0 * gr
                    mv[stem_off + 1] = 205.0 * gr
                    mv[stem_off + 2] = 198.0 * gr
                    cap_off = m['cap_off']
                    mv[cap_off] = pr
                    mv[cap_off + 1] = pg
                    mv[cap_off + 2] = pb
                    sh_idx = m['sh_idx']
                    if sh_idx >= 0 and cell_flat[sh_idx] == tunnel:
                        sh_off = m['sh_off']
                        mv[sh_off] = pr * 0.72
                        mv[sh_off + 1] = pg * 0.72
                        mv[sh_off + 2] = pb * 0.72
                else:
                    mv[stem_off] = pr
                    mv[stem_off + 1] = pg
                    mv[stem_off + 2] = pb

        # 7. Royal Nursery Eggs & Golden-Amber Queen!
        for off, fidx, ar, ag, ab in world.queen_glow_cells:
            if cell_flat[fidx] == tunnel:
                mv[off] += ar
                mv[off + 1] += ag
                mv[off + 2] += ab

        q = world.queen
        now25 = now * 2.5
        for egg in q['eggs']:
            p_e = 0.78 + 0.22 * sin(now25 + egg['phase'])
            off = egg['off']
            mv[off] = 248.0 * p_e
            mv[off + 1] = 238.0 * p_e
            mv[off + 2] = 208.0 * p_e

        q_cx, q_cy = q['cx'], q['cy']
        breath = 0.88 + 0.12 * sin(now * 1.9 + q['phase'])
        q_row = q_cy * w3
        if self.__small:
            if 0 <= q_cx < w:
                o = q_row + q_cx * 3
                mv[o], mv[o + 1], mv[o + 2] = 255.0 * breath, 188.0 * breath, 52.0 * breath
            if 0 <= q_cx + 1 < w:
                o = q_row + (q_cx + 1) * 3
                mv[o], mv[o + 1], mv[o + 2] = 238.0 * breath, 128.0 * breath, 32.0 * breath
        else:
            if 0 <= q_cx - 1 < w:
                o = q_row + (q_cx - 1) * 3
                mv[o], mv[o + 1], mv[o + 2] = 255.0 * breath, 148.0 * breath, 48.0 * breath
            if 0 <= q_cx < w:
                o = q_row + q_cx * 3
                mv[o], mv[o + 1], mv[o + 2] = 255.0 * breath, 202.0 * breath, 68.0 * breath
            if 0 <= q_cx + 1 < w:
                o = q_row + (q_cx + 1) * 3
                mv[o], mv[o + 1], mv[o + 2] = 245.0 * breath, 162.0 * breath, 42.0 * breath
            if 0 <= q_cx + 2 < w:
                o = q_row + (q_cx + 2) * 3
                mv[o], mv[o + 1], mv[o + 2] = 224.0 * breath, 118.0 * breath, 30.0 * breath
            if q_cy - 1 >= sy and 0 <= q_cx + 1 < w and cell_flat[(q_cy - 1) * w + (q_cx + 1)] == tunnel:
                o = (q_cy - 1) * w3 + (q_cx + 1) * 3
                mv[o], mv[o + 1], mv[o + 2] = 255.0 * breath, 222.0 * breath, 96.0 * breath

        # 8. Falling digging dust motes
        for dp in world.dust_particles:
            fade = 1.0 - dp['age'] / dp['life']
            if fade <= 0.0:
                continue
            px = int(dp['x'] + 0.5)
            py = int(dp['y'] + 0.5)
            if 0 <= px < w and sy <= py < h:
                c = dp['color']
                inv_f = 1.0 - fade
                off = py * w3 + px * 3
                mv[off] = mv[off] * inv_f + c[0] * fade
                mv[off + 1] = mv[off + 1] * inv_f + c[1] * fade
                mv[off + 2] = mv[off + 2] * inv_f + c[2] * fade

        # 9. Living Subterranean Worker Ants! (alpha == 1.0, lit == 1.0 fast path!)
        sy_thresh = float(sy - 0.1)
        small = self.__small
        for ant in world.ants:
            ay = ant['y']
            if ay >= sy_thresh:
                hx = int(ant['x'] + 0.5)
                hy = int(ay + 0.5)
                if hx < 0 or hx >= w or hy < 0 or hy >= h:
                    continue
                dx = ant['dir_x']
                dy = ant['dir_y']
                step_x = 1 if dx > 0.2 else (-1 if dx < -0.2 else 0)
                step_y = 1 if dy > 0.2 else (-1 if dy < -0.2 else 0)

                if not small:
                    bx = hx - step_x
                    by = hy - step_y
                    if 0 <= bx < w and 0 <= by < h:
                        bc = ant['body_base']
                        boff = by * w3 + bx * 3
                        mv[boff] = mv[boff] * 0.10 + bc[0] * 0.90
                        mv[boff + 1] = mv[boff + 1] * 0.10 + bc[1] * 0.90
                        mv[boff + 2] = mv[boff + 2] * 0.10 + bc[2] * 0.90

                hc = ant['head_base']
                hoff = hy * w3 + hx * 3
                mv[hoff] = hc[0]
                mv[hoff + 1] = hc[1]
                mv[hoff + 2] = hc[2]

                if ant['carrying'] is not None:
                    cc = ant['cargo_color']
                    cx_p = hx + step_x
                    cy_p = hy + step_y
                    if 0 <= cx_p < w and 0 <= cy_p < h:
                        coff = cy_p * w3 + cx_p * 3
                        mv[coff] = cc[0]
                        mv[coff + 1] = cc[1]
                        mv[coff + 2] = cc[2]
                    elif hy - 1 >= 0:
                        coff = (hy - 1) * w3 + hx * 3
                        mv[coff] = cc[0]
                        mv[coff + 1] = cc[1]
                        mv[coff + 2] = cc[2]

    @classmethod
    def get_id(cls) -> str:
        return 'ant_farm'

    @classmethod
    def get_name(cls) -> str:
        return 'Ant Farm'

    @classmethod
    def get_description(cls) -> str:
        return 'Living pixel ant colony excavating subterranean worlds'
