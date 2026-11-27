import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver

# Preallocated float32 scalar constants (avoids per-frame np.float32() allocations)
_F0 = np.float32(0.0)
_F1 = np.float32(1.0)
_F2 = np.float32(2.0)
_F05 = np.float32(0.5)
_F135 = np.float32(1.35)
_FM035 = np.float32(-0.35)
_FM154 = np.float32(-0.154)
_F044 = np.float32(0.44)
_F078 = np.float32(0.78)
_F0022 = np.float32(0.0022)
_F0571 = np.float32(0.571)
_F255 = np.float32(255.0)
_F058 = np.float32(0.58)
_F125 = np.float32(1.25)
_F024 = np.float32(0.24)
_F048 = np.float32(0.48)
_F032 = np.float32(0.32)
_F052 = np.float32(0.52)
_F22 = np.float32(2.2)
_F025 = np.float32(0.25)
_F055 = np.float32(0.55)
_F075 = np.float32(0.75)
_F014 = np.float32(0.14)
_F086 = np.float32(0.86)
_F022 = np.float32(0.22)
_F034 = np.float32(0.34)
_F008 = np.float32(0.08)
_F045 = np.float32(0.45)
_F26 = np.float32(26.0)
_F44 = np.float32(44.0)
_F74 = np.float32(74.0)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _hash_u32(n: int) -> int:
    """Fast deterministic integer hash for procedural dungeon columns."""
    x = (n * 0x27D4EB2D) & 0xFFFFFFFF
    x ^= (x >> 15)
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= (x >> 13)
    return x


def _hash_float(a: int, b: int = 0) -> float:
    """Deterministic float in [0.0, 1.0) from integer coordinates."""
    x = ((a * 73856093 ^ b * 19349663) * 0x27D4EB2D) & 0xFFFFFFFF
    x ^= (x >> 15)
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= (x >> 13)
    return (x & 0xFFFFFF) * 5.960464477539063e-08


def _shift_rgb_hue(
    rgb: tuple[float, float, float],
    hue_shift: float,
    sat_scale: float = 1.0,
    val_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Rotate an RGB 0-255 color's hue smoothly for endless procedural dungeon mutations."""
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


def _scale_rgb(rgb: tuple[float, float, float], factor: float) -> tuple[float, float, float]:
    return (
        min(255.0, rgb[0] * factor),
        min(255.0, rgb[1] * factor),
        min(255.0, rgb[2] * factor),
    )


class MicroRogue(Screensaver):
    """
    Micro Rogue — an endlessly unfolding 64x32 side-view generative dungeon crawler.

    A tiny animated pixel adventurer strides left-to-right carrying a flickering golden
    torch that casts real-time normal-mapped dynamic lighting across scrolling dungeon
    architecture:
    - Biome 0: Torchlit Stone Crypt (mossy brick arches, chains, cobwebs, sconces, slimes)
    - Biome 1: Bioluminescent Crystal Cavern (stalactites, amethyst & aqua crystals, wisps)
    - Biome 2: Magma Forge & Obsidian Halls (bubbling lava pools with upward glow, bridges, imps)
    - Biome 3: Sunken Flooded Catacombs (rippled water reflection, waterfalls, blue lanterns, wraiths)
    - Biome 4: Ancient Starlit Library (colorful bookshelves, moonlit stained-glass shafts, candles)
    - Biome 5+: Endless procedurally mutated dungeons (hue-shifted eldritch temples, golden vaults,
      frozen caverns, overgrown vine ruins) with bounded O(1) memory.
    """

    # Column metadata bitflags
    _META_WALL = 0
    _META_ARCH = 1
    _META_PILLAR = 2
    _META_FLOOR = 4
    _META_LAVA = 8
    _META_WATER = 16
    _META_WINDOW = 32
    _META_WATERFALL = 64

    # Handcrafted core dungeon biomes (0..4)
    _CORE_BIOMES: list[dict[str, Any]] = [
        {
            'kind': 'crypt',
            'name': 'Stone Crypt',
            'ambient': (0.14, 0.16, 0.27),
            'wall_a': (62.0, 68.0, 88.0),
            'wall_b': (46.0, 52.0, 72.0),
            'mortar': (24.0, 27.0, 42.0),
            'arch': (98.0, 102.0, 122.0),
            'pillar': (112.0, 114.0, 134.0),
            'floor_top': (128.0, 126.0, 138.0),
            'floor_body': (68.0, 70.0, 86.0),
            'accent': (62.0, 122.0, 68.0),       # Crypt moss
            'light_a': (1.42, 0.82, 0.26),       # Warm sconce fire
            'light_b': (1.35, 0.68, 0.20),
            'portal_a': (72.0, 228.0, 255.0),
            'portal_b': (178.0, 86.0, 255.0),
            'enemy_kind': 'slime',
            'enemy_col': (62.0, 232.0, 104.0),
            'enemy_glow': (0.28, 0.85, 0.35),
        },
        {
            'kind': 'crystal',
            'name': 'Crystal Cavern',
            'ambient': (0.07, 0.10, 0.19),
            'wall_a': (30.0, 34.0, 58.0),
            'wall_b': (20.0, 24.0, 44.0),
            'mortar': (14.0, 16.0, 30.0),
            'arch': (50.0, 56.0, 88.0),
            'pillar': (62.0, 68.0, 102.0),
            'floor_top': (82.0, 102.0, 138.0),
            'floor_body': (34.0, 44.0, 72.0),
            'accent': (52.0, 244.0, 238.0),      # Bioluminescent aqua
            'accent_b': (216.0, 72.0, 255.0),    # Amethyst magenta
            'light_a': (0.28, 1.32, 1.42),       # Aqua crystal pool
            'light_b': (1.28, 0.36, 1.48),       # Amethyst crystal pool
            'portal_a': (90.0, 250.0, 240.0),
            'portal_b': (225.0, 96.0, 255.0),
            'enemy_kind': 'wisp',
            'enemy_col': (92.0, 245.0, 255.0),
            'enemy_glow': (0.30, 1.05, 1.25),
        },
        {
            'kind': 'magma',
            'name': 'Magma Forge',
            'ambient': (0.14, 0.08, 0.13),
            'wall_a': (58.0, 48.0, 58.0),
            'wall_b': (40.0, 32.0, 42.0),
            'mortar': (20.0, 16.0, 22.0),
            'arch': (92.0, 78.0, 88.0),
            'pillar': (108.0, 94.0, 104.0),
            'floor_top': (146.0, 134.0, 146.0),
            'floor_body': (62.0, 52.0, 62.0),
            'accent': (255.0, 110.0, 26.0),      # Molten magma core
            'accent_b': (255.0, 230.0, 102.0),   # White-gold magma vein
            'light_a': (1.56, 0.48, 0.13),       # Lava underglow
            'light_b': (1.40, 0.72, 0.22),       # Forge grate glow
            'portal_a': (255.0, 178.0, 62.0),
            'portal_b': (245.0, 62.0, 138.0),
            'enemy_kind': 'imp',
            'enemy_col': (255.0, 92.0, 34.0),
            'enemy_glow': (1.25, 0.42, 0.12),
        },
        {
            'kind': 'sunken',
            'name': 'Sunken Catacombs',
            'ambient': (0.10, 0.17, 0.27),
            'wall_a': (52.0, 74.0, 92.0),
            'wall_b': (36.0, 54.0, 70.0),
            'mortar': (16.0, 28.0, 42.0),
            'arch': (84.0, 108.0, 124.0),
            'pillar': (96.0, 122.0, 136.0),
            'floor_top': (106.0, 134.0, 146.0),
            'floor_body': (38.0, 64.0, 82.0),
            'accent': (72.0, 204.0, 198.0),      # Wet lichen / waterfall foam
            'light_a': (0.36, 1.18, 1.50),       # Ghostly blue lantern
            'light_b': (0.55, 1.32, 1.38),
            'portal_a': (86.0, 245.0, 212.0),
            'portal_b': (78.0, 142.0, 255.0),
            'enemy_kind': 'wraith',
            'enemy_col': (122.0, 232.0, 255.0),
            'enemy_glow': (0.35, 0.95, 1.30),
        },
        {
            'kind': 'library',
            'name': 'Starlit Library',
            'ambient': (0.09, 0.10, 0.20),
            'wall_a': (72.0, 46.0, 34.0),        # Deep mahogany shelf back
            'wall_b': (48.0, 30.0, 24.0),
            'mortar': (26.0, 18.0, 16.0),
            'arch': (108.0, 76.0, 50.0),         # Carved oak ribs
            'pillar': (118.0, 84.0, 56.0),
            'floor_top': (122.0, 96.0, 78.0),    # Polished wood & stone tiles
            'floor_body': (58.0, 42.0, 36.0),
            'accent': (112.0, 178.0, 255.0),     # Moonlight sapphire
            'light_a': (1.35, 0.96, 0.36),       # Floating candle glow
            'light_b': (0.52, 0.86, 1.55),       # Moonlight shaft
            'portal_a': (255.0, 214.0, 102.0),
            'portal_b': (126.0, 152.0, 255.0),
            'enemy_kind': 'tome',
            'enemy_col': (210.0, 118.0, 255.0),
            'enemy_glow': (0.85, 0.45, 1.25),
        },
    ]

    # Curated colorful pixel book-spine palette for Ancient Starlit Library
    _BOOK_PALETTE: list[tuple[float, float, float]] = [
        (196.0, 52.0, 56.0),    # Crimson leather
        (56.0, 118.0, 198.0),   # Royal cobalt
        (54.0, 154.0, 96.0),    # Emerald folio
        (214.0, 168.0, 58.0),   # Gilded ochre
        (146.0, 74.0, 178.0),   # Arcane plum
        (194.0, 178.0, 142.0),  # Aged parchment
        (168.0, 88.0, 48.0),    # Chestnut binding
        (68.0, 162.0, 176.0),   # Teal grimoire
    ]

    # Curated post-cycle mutation recipes (combined with seeded procedural shifts forever)
    _MUTATION_THEMES: list[dict[str, Any]] = [
        {'hue': 0.36, 'light_hue': 0.28, 'sat': 1.15, 'val': 1.02},  # Eldritch Jade / Violet
        {'hue': 0.12, 'light_hue': 0.08, 'sat': 1.18, 'val': 1.08},  # Gilded Pharaoh Vault
        {'hue': 0.56, 'light_hue': 0.52, 'sat': 1.10, 'val': 1.06},  # Frozen Ice Sanctum
        {'hue': 0.78, 'light_hue': 0.72, 'sat': 1.20, 'val': 1.04},  # Void Amethyst Temple
        {'hue': 0.24, 'light_hue': 0.18, 'sat': 1.12, 'val': 1.04},  # Overgrown Emerald Ruins
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0
        self.__walk_speed_mult = 1.0
        self.__biome_duration = 18.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__small = (w < 48) or (h < 24)

        tick_sleep = self.get_tick_sleep()
        if not tick_sleep or tick_sleep <= 0:
            cfg_ts = Config.get('screensavers.configs.micro_rogue.tick_sleep', 0.033)
            tick_sleep = float(cfg_ts) if cfg_ts is not None and float(cfg_ts) > 0 else 0.033
        self.__dt = float(tick_sleep)
        self.__time = 0.0

        cfg_ws = Config.get('screensavers.configs.micro_rogue.walk_speed', 1.0)
        self.__walk_speed_mult = max(0.25, float(cfg_ws if cfg_ws is not None else 1.0))

        cfg_bd = Config.get('screensavers.configs.micro_rogue.biome_duration', 18.0)
        self.__biome_duration = max(6.0, float(cfg_bd if cfg_bd is not None else 18.0))

        # Layout geometry calibrated for razor-sharp 64x32 pixel art, scaling cleanly to 32x16
        self.__floor_y = max(6, min(h - 3, int(round(h * 0.8125))))  # 26 on H=32, 13 on H=16
        self.__ceil_base = max(1, int(round(h * 0.125)))             # 4 on H=32, 2 on H=16
        self.__water_y = min(h - 1, self.__floor_y + 1)              # 27 on H=32 (5 rows), 14 on H=16
        self.__lava_y = min(h - 1, self.__floor_y + (2 if h >= 24 else 1))
        self.__hero_anchor_x = max(6.0, round(w * 0.28))             # 18.0 on W=64, 9.0 on W=32

        # Base walking speed in pixels/sec (scales proportionally with display width)
        self.__base_speed = 10.6 * self.__walk_speed_mult * (w / 64.0)

        # Precompute float32 pixel coordinate grids for fast vectorized lighting
        self.__gx = np.arange(w, dtype=np.float32)[np.newaxis, :]
        self.__gy = np.arange(h, dtype=np.float32)[:, np.newaxis]
        self.__gx3 = self.__gx[np.newaxis, :, :]
        self.__gy3 = self.__gy[np.newaxis, :, :]
        self.__gx1 = np.arange(w, dtype=np.float32)
        self.__gy1 = np.arange(h, dtype=np.float32)
        self.__x_offsets = np.arange(w, dtype=np.int32)

        # Doubled-tail rolling ring buffer for zero-copy slice gathering (bounded O(1) memory!)
        self.__buf_w = max(96, w * 2 + 16)
        self.__buf_tot = self.__buf_w + w
        self.__bg_albedo = np.zeros((h, self.__buf_tot, 3), dtype=np.float32)
        self.__bg_albedo_mv: Any = memoryview(self.__bg_albedo.ravel())
        self.__bg_nx = np.zeros((h, self.__buf_tot), dtype=np.float32)
        self.__bg_nx_mv: Any = memoryview(self.__bg_nx.ravel())
        self.__bg_ny = np.zeros((h, self.__buf_tot), dtype=np.float32)
        self.__bg_ny_mv: Any = memoryview(self.__bg_ny.ravel())
        self.__bg_emissive = np.zeros((h, self.__buf_tot, 3), dtype=np.float32)
        self.__bg_emissive_mv: Any = memoryview(self.__bg_emissive.ravel())
        self.__col_floor_y = np.full(self.__buf_tot, self.__floor_y, dtype=np.int32)
        self.__col_is_gap = np.zeros(self.__buf_tot, dtype=bool)
        self.__col_is_lava = np.zeros(self.__buf_tot, dtype=np.uint8)
        self.__col_window_top = np.full(self.__buf_tot, -1, dtype=np.int32)
        self.__col_window_top_mv: Any = memoryview(self.__col_window_top)
        self.__col_window_bot = np.full(self.__buf_tot, -1, dtype=np.int32)
        self.__col_has_waterfall = np.zeros(self.__buf_tot, dtype=np.uint8)
        self.__col_has_waterfall_mv: Any = memoryview(self.__col_has_waterfall)
        self.__col_wf_top = np.zeros(self.__buf_tot, dtype=np.int32)
        self.__col_wf_top_mv: Any = memoryview(self.__col_wf_top)

        # Reusable float32 frame & scratch buffers (zero per-frame allocations!)
        self.__albedo = np.zeros((h, w, 3), dtype=np.float32)
        self.__albedo_mv: Any = memoryview(self.__albedo.ravel())
        self.__light = np.zeros((h, w, 3), dtype=np.float32)
        self.__light_mv: Any = memoryview(self.__light.ravel())
        self.__emissive = np.zeros((h, w, 3), dtype=np.float32)
        self.__emissive_mv: Any = memoryview(self.__emissive.ravel())
        self.__canvas = np.zeros((h, w, 3), dtype=np.float32)
        self.__canvas_mv: Any = memoryview(self.__canvas.ravel())
        self.__tmp3 = np.empty((h, w, 3), dtype=np.float32)
        self.__frame = np.empty((h, w, 3), dtype=np.uint8)

        # Preallocated 2D scratch buffers (shared across magma/library/warp stages)
        self.__s2d_a = np.empty((h, w), dtype=np.float32)
        self.__s2d_b = np.empty((h, w), dtype=np.float32)
        self.__s2d_c = np.empty((h, w), dtype=np.float32)
        self.__s2d_d = np.empty((h, w), dtype=np.float32)
        self.__s2d_e = np.empty((h, w), dtype=np.float32)
        self.__s2d_f = np.empty((h, w), dtype=np.float32)

        # Preallocated batched dynamic lighting buffers (float32, zero-alloc)
        self.__max_lights = 0
        self.__stat_key: Any = None
        self.__portal_patch: Any = None
        self.__alloc_light_batch(24)

        # Precomputed constants & caches for Magma Forge lava & underglow
        kern = np.array([0.08, 0.16, 0.24, 0.28, 0.24, 0.16, 0.08], dtype=np.float32)
        self.__lava_kernel = (kern / np.sum(kern)).astype(np.float32)
        self.__lava_vert = np.exp(
            -np.maximum(_F0, np.float32(self.__lava_y) - self.__gy)
            / np.float32(9.5 if not self.__small else 5.0)
        ).astype(np.float32)
        lava_h = max(1, h - self.__lava_y)
        ly_arr = np.arange(self.__lava_y, h, dtype=np.float32)[:, np.newaxis]
        self.__lava_phase1 = (self.__gx * np.float32(0.36) + ly_arr * np.float32(0.9)).astype(np.float32)
        self.__lava_phase2 = (self.__gx * np.float32(0.72) - ly_arr * np.float32(1.3)).astype(np.float32)
        self.__lava_phase_shim = (self.__gx1 * np.float32(0.25)).astype(np.float32)
        self.__lava_w1 = np.empty((lava_h, w), dtype=np.float32)
        self.__lava_w2 = np.empty((lava_h, w), dtype=np.float32)
        self.__lava_low = np.empty((lava_h, w), dtype=np.float32)
        self.__lava_high = np.empty((lava_h, w), dtype=np.float32)
        self.__lava_rgb = np.empty((lava_h, w, 3), dtype=np.float32)
        self.__lava_shim = np.empty(w, dtype=np.float32)
        self.__lava_cols_f = np.empty(w, dtype=np.float32)
        self.__lava_base_ug = np.empty((h, w), dtype=np.float32)
        self.__lava_mask3 = np.empty((1, w, 1), dtype=bool)
        self.__lava_cache_key: tuple[int, int] | None = None
        self.__lava_has_any = False
        self.__lava_la_t: tuple[np.float32, np.float32, np.float32] = (_F0, _F0, _F0)
        self.__lava_c_dark_t: tuple[np.float32, np.float32, np.float32] = (_F0, _F0, _F0)
        self.__lava_c_dmd_t: tuple[np.float32, np.float32, np.float32] = (_F0, _F0, _F0)
        self.__lava_c_hot_t: tuple[np.float32, np.float32, np.float32] = (_F0, _F0, _F0)

        # Preallocated caches for Starlit Library moonlight shafts & Waterfalls
        self.__lib_y0 = min(h, self.__ceil_base + 1)
        self.__lib_y1 = min(h, self.__floor_y + 1)
        self.__lib_h = max(1, self.__lib_y1 - self.__lib_y0)
        self.__lib_max_spans = 8
        self.__lib_masks = np.empty((8, self.__lib_h * w), dtype=np.float32)
        self.__lib_shim = np.empty(8, dtype=np.float32)
        self.__lib_shim_mv: Any = memoryview(self.__lib_shim)
        self.__lib_cxs: list[float] = []
        self.__lib_n_spans = 0
        self.__lib_cache_key: tuple[int, int] | None = None
        self.__lib_light_t: tuple[np.float32, np.float32, np.float32] = (_F0, _F0, _F0)
        self.__wf_cache_key: tuple[int, int] | None = None
        self.__wf_cache_data: Any = None
        self.__wf_base_t: tuple[np.float32, np.float32, np.float32] = (_F0, _F0, _F0)
        self.__wf_drop_t: tuple[np.float32, np.float32, np.float32] = (_F0, _F0, _F0)
        self.__water_glint_t: tuple[np.float32, np.float32, np.float32] = (_F0, _F0, _F0)

        # Precomputed constants for Sunken Catacombs rippled water reflection
        water_h = max(0, h - self.__water_y)
        self.__water_h = water_h
        if water_h > 0 and self.__water_y > 1:
            dy_idx = np.arange(water_h, dtype=np.float32)[:, np.newaxis]
            self.__w_src_y = np.clip(
                np.round(self.__water_y - 1.2 - dy_idx * 1.25).astype(np.int32),
                0,
                self.__water_y - 1,
            )
            self.__w_x_base = np.arange(w, dtype=np.int32)[np.newaxis, :]
            self.__w_rip_amp = (0.55 + 0.28 * dy_idx).astype(np.float32)
            self.__w_phase_rip = (dy_idx * np.float32(1.75) + self.__gx * np.float32(0.34)).astype(np.float32)
            self.__w_phase_shim = (self.__gx * np.float32(0.55) - dy_idx * np.float32(2.1)).astype(np.float32)
            self.__w_phase_glint = (self.__gx1 * np.float32(0.65)).astype(np.float32)
            depth_fade = (0.66 - 0.34 * (dy_idx / max(1.0, float(water_h - 1)))).astype(np.float32)[:, :, np.newaxis]
            tint = np.array([0.78, 0.92, 1.06], dtype=np.float32).reshape(1, 1, 3)
            self.__w_fade_tint = (depth_fade * tint).astype(np.float32)
            self.__w_rip = np.empty((water_h, w), dtype=np.float32)
            self.__w_shim = np.empty((water_h, w), dtype=np.float32)
            self.__w_src_x = np.empty((water_h, w), dtype=np.int32)
            self.__w_ref = np.empty((water_h, w, 3), dtype=np.float32)
            self.__w_glint = np.empty(w, dtype=np.float32)

        # Precomputed static colors & Portal Vortex pixel offset LUT
        self.__white_gold32 = np.array([255.0, 246.0, 205.0], dtype=np.float32).reshape(1, 1, 3)
        self.__amb_arr = np.zeros((1, 1, 3), dtype=np.float32)
        self.__portal_a32 = np.zeros((1, 1, 3), dtype=np.float32)
        self.__portal_b32 = np.zeros((1, 1, 3), dtype=np.float32)
        self.__warp_ring_rgb = np.zeros((1, 1, 3), dtype=np.float32)
        self.__water_base = np.zeros((1, 1, 3), dtype=np.float32)
        self.__water_glint_rgb = np.zeros((1, 3), dtype=np.float32)
        self.__build_portal_lut()

        # Biome progression & infinite procedural sequence state
        self.__run_seed = random.randint(1, 999999)
        self.__biome_idx = 0
        self.__biome_order: list[int] = []
        self.__biome: dict[str, Any] = {}

        # World & entity state (reset per biome)
        self.__cam_x = 0.0
        self.__generated_to_wx = -1
        self.__portal_wx = 0.0
        self.__biome_start_time = 0.0

        # Hero state machine
        self.__hero_wx = self.__hero_anchor_x
        self.__hero_state = 'walk'
        self.__hero_state_t = 0.0
        self.__hero_walk_phase = 0.0
        self.__hero_hop_t = -1.0
        self.__hero_hop_dur = 0.34
        self.__hero_hop_h = 2.6 if not self.__small else 1.5
        self.__hero_target_entity: dict[str, Any] | None = None
        self.__hero_y_smooth = float(self.__floor_y)

        # Portal warp transition state
        self.__warp_t = 0.0
        self.__warp_dur = 0.92
        self.__warp_swapped = False
        self.__warp_origin_x = w * 0.72
        self.__warp_origin_y = float(self.__floor_y - (4 if not self.__small else 2))
        self.__arrival_portal_alpha = 0.0
        self.__arrival_portal_wx = 0.0

        # Dynamic world entities & particle pools (bounded lists, pruned behind camera)
        self.__props: list[dict[str, Any]] = []
        self.__chests: list[dict[str, Any]] = []
        self.__enemies: list[dict[str, Any]] = []
        self.__bats: list[dict[str, Any]] = []
        self.__particles: list[dict[str, Any]] = []
        self.__slash_fx: dict[str, Any] | None = None
        self.__motes: list[list[float]] = []

        # Initialize biome 0 immediately with vivid first-frame composition
        self.__init_biome(0, first_boot=True)

    def __alloc_light_batch(self, max_l: int):
        """Allocate/grow preallocated float32 scratch tensors for batched dynamic lighting."""
        h, w = self.__h, self.__w
        self.__max_lights = max_l
        self.__stat_key = None
        self.__b_lx = np.empty((max_l, 1, 1), dtype=np.float32)
        self.__b_ly = np.empty((max_l, 1, 1), dtype=np.float32)
        self.__b_minvr2 = np.empty((max_l, 1, 1), dtype=np.float32)
        self.__b_nscale = np.empty((max_l, 1, 1), dtype=np.float32)
        self.__b_rgb = np.empty((max_l, 3), dtype=np.float32)
        self.__b_lx_mv: Any = memoryview(self.__b_lx.ravel())
        self.__b_ly_mv: Any = memoryview(self.__b_ly.ravel())
        self.__b_minvr2_mv: Any = memoryview(self.__b_minvr2.ravel())
        self.__b_nscale_mv: Any = memoryview(self.__b_nscale.ravel())
        self.__b_rgb_mv: Any = memoryview(self.__b_rgb.ravel())
        self.__b_dx = np.empty((max_l, 1, w), dtype=np.float32)
        self.__b_dx2 = np.empty((max_l, 1, w), dtype=np.float32)
        self.__b_dy = np.empty((max_l, h, 1), dtype=np.float32)
        self.__b_dy2 = np.empty((max_l, h, 1), dtype=np.float32)
        self.__b_u = np.empty((max_l, h, w), dtype=np.float32)
        self.__b_att = np.empty((max_l, h, w), dtype=np.float32)
        self.__b_t1 = np.empty((max_l, h, w), dtype=np.float32)
        self.__b_t2 = np.empty((max_l, h, w), dtype=np.float32)
        self.__b_out = np.empty((h * w, 3), dtype=np.float32)

    def __build_portal_lut(self):
        """Precompute exact ellipse pixel offsets & polar constants for swirling portal vortex."""
        rx = 2.9 if not self.__small else 1.7
        ry = 4.6 if not self.__small else 2.6
        ox_max = int(math.ceil(rx + 1.0))
        oy_max = int(math.ceil(ry + 1.0))
        core: list[tuple[int, int, float, float, float]] = []
        ring: list[tuple[int, int, float, float, float]] = []
        rim: list[tuple[int, int, float]] = []
        for oy in range(-oy_max, oy_max + 1):
            dy = oy / ry
            for ox in range(-ox_max, ox_max + 1):
                dx = ox / rx
                r = math.hypot(dx, dy)
                if r > 1.22:
                    continue
                if r < 0.34:
                    b = 1.0 - r / 0.42
                    core.append((ox, oy, 255.0 * b, 246.0 * b, 212.0 * b))
                elif r <= 1.05:
                    ang = math.atan2(dy, dx)
                    ring.append((ox, oy, ang * 3.0 + r * 5.2, ang * 2.0 - r * 4.0, math.sin(r * math.pi)))
                else:
                    rf = max(0.0, 1.0 - (r - 1.05) / 0.18) * 0.45
                    if rf > 0.0:
                        rim.append((ox, oy, rf))
        self.__portal_core = core
        self.__portal_ring = ring
        self.__portal_rim = rim

    # ------------------------------------------------------------------
    # PROCEDURAL BIOME GENERATOR (5 CORE + INFINITE MUTATIONS)
    # ------------------------------------------------------------------

    def __build_biome_descriptor(self, idx: int) -> dict[str, Any]:
        """Build biome palette, architecture style, and lighting profile for index `idx`."""
        n_core = len(self._CORE_BIOMES)
        if idx < n_core:
            base = self._CORE_BIOMES[idx]
            desc = dict(base)
            desc['index'] = idx
            desc['seed'] = self.__run_seed + idx * 9173
            desc['hue_shift'] = 0.0
            desc['mutated'] = False
            return desc

        # Infinite procedural mutation for idx >= 5
        epoch = idx // n_core
        pos = idx % n_core
        rng = random.Random(self.__run_seed + epoch * 4999 + 131)
        order = list(range(n_core))
        rng.shuffle(order)
        # Prevent repeating the immediately preceding biome's structural archetype
        prev_kind = self.__biome.get('kind') if self.__biome else None
        base_idx = order[pos]
        if prev_kind and self._CORE_BIOMES[base_idx]['kind'] == prev_kind:
            base_idx = order[(pos + 1) % n_core]

        base = self._CORE_BIOMES[base_idx]
        mrng = random.Random(self.__run_seed + idx * 6271 + 77)
        theme = self._MUTATION_THEMES[(idx - n_core) % len(self._MUTATION_THEMES)]
        hue_shift = (theme['hue'] + mrng.uniform(-0.08, 0.08)) % 1.0
        light_shift = (theme['light_hue'] + mrng.uniform(-0.10, 0.10)) % 1.0
        sat_s = float(theme['sat'])
        val_s = float(theme['val'])

        def sh(col: tuple[float, float, float], hs: float = hue_shift) -> tuple[float, float, float]:
            return _shift_rgb_hue(col, hs, sat_s, val_s)

        def sh_light(col: tuple[float, float, float]) -> tuple[float, float, float]:
            scaled = (min(255.0, col[0] * 140.0), min(255.0, col[1] * 140.0), min(255.0, col[2] * 140.0))
            out = _shift_rgb_hue(scaled, light_shift, 1.1, 1.0)
            return (out[0] / 140.0, out[1] / 140.0, out[2] / 140.0)

        amb = base['ambient']
        amb_rgb = _shift_rgb_hue((amb[0] * 255.0, amb[1] * 255.0, amb[2] * 255.0), hue_shift * 0.8)

        desc = dict(base)
        desc['index'] = idx
        desc['seed'] = self.__run_seed + idx * 9173
        desc['hue_shift'] = hue_shift
        desc['mutated'] = True
        desc['ambient'] = (
            max(0.09, min(0.24, amb_rgb[0] / 255.0)),
            max(0.09, min(0.24, amb_rgb[1] / 255.0)),
            max(0.14, min(0.30, amb_rgb[2] / 255.0)),
        )
        for k in ('wall_a', 'wall_b', 'mortar', 'arch', 'pillar', 'floor_top', 'floor_body', 'accent'):
            desc[k] = sh(base[k])
        if 'accent_b' in base:
            desc['accent_b'] = sh(base['accent_b'], (hue_shift + 0.18) % 1.0)
        desc['light_a'] = sh_light(base['light_a'])
        desc['light_b'] = sh_light(base['light_b'])
        desc['portal_a'] = sh(base['portal_a'], light_shift)
        desc['portal_b'] = sh(base['portal_b'], (light_shift + 0.25) % 1.0)
        desc['enemy_col'] = sh(base['enemy_col'], (light_shift + 0.35) % 1.0)
        desc['enemy_glow'] = sh_light(base['enemy_glow'])
        return desc

    def __init_biome(self, idx: int, first_boot: bool = False):
        """Reset scrolling world state and populate the new dungeon biome."""
        self.__biome_idx = idx
        self.__biome = self.__build_biome_descriptor(idx)
        self.__biome_start_time = self.__time

        # Precompute biome float32 color arrays & reset frame caches once per biome
        biome = self.__biome
        amb = biome['ambient']
        self.__amb_arr[0, 0, 0] = amb[0]
        self.__amb_arr[0, 0, 1] = amb[1]
        self.__amb_arr[0, 0, 2] = amb[2]
        pa = biome['portal_a']
        pb = biome['portal_b']
        self.__portal_a32[0, 0, 0] = pa[0]
        self.__portal_a32[0, 0, 1] = pa[1]
        self.__portal_a32[0, 0, 2] = pa[2]
        self.__portal_b32[0, 0, 0] = pb[0]
        self.__portal_b32[0, 0, 1] = pb[1]
        self.__portal_b32[0, 0, 2] = pb[2]
        self.__warp_ring_rgb[0, 0, 0] = pa[0] * 0.45 + 255.0 * 0.55
        self.__warp_ring_rgb[0, 0, 1] = pa[1] * 0.45 + 246.0 * 0.55
        self.__warp_ring_rgb[0, 0, 2] = pa[2] * 0.45 + 205.0 * 0.55
        c_hot = biome.get('accent_b', (255.0, 232.0, 118.0))
        c_mid = biome['accent']
        c_dark = _scale_rgb(c_mid, 0.42)
        self.__lava_c_hot_t = (np.float32(c_hot[0]), np.float32(c_hot[1]), np.float32(c_hot[2]))
        self.__lava_c_dark_t = (np.float32(c_dark[0]), np.float32(c_dark[1]), np.float32(c_dark[2]))
        self.__lava_c_dmd_t = (
            np.float32(c_mid[0] - c_dark[0]),
            np.float32(c_mid[1] - c_dark[1]),
            np.float32(c_mid[2] - c_dark[2]),
        )
        la = biome['light_a']
        self.__lava_la_t = (np.float32(la[0] * 0.85), np.float32(la[1] * 0.85), np.float32(la[2] * 0.85))
        lb = biome['light_b']
        self.__lib_light_t = (np.float32(lb[0] * 0.62), np.float32(lb[1] * 0.66), np.float32(lb[2] * 0.78))
        self.__water_base[0, 0, 0] = amb[0] * 75.0
        self.__water_base[0, 0, 1] = amb[1] * 110.0
        self.__water_base[0, 0, 2] = amb[2] * 125.0
        self.__water_glint_rgb[0, 0] = c_mid[0] * 0.22
        self.__water_glint_rgb[0, 1] = c_mid[1] * 0.26
        self.__water_glint_rgb[0, 2] = c_mid[2] * 0.30
        self.__water_glint_t = (
            np.float32(c_mid[0] * 0.22),
            np.float32(c_mid[1] * 0.26),
            np.float32(c_mid[2] * 0.30),
        )
        if biome['kind'] == 'crystal':
            self.__wf_base_t = (np.float32(c_mid[0] * 0.70), np.float32(c_mid[1] * 0.82), np.float32(c_mid[2] * 0.90))
            self.__wf_drop_t = (np.float32(48.0), np.float32(52.0), np.float32(55.0))
        else:
            self.__wf_base_t = (np.float32(52.0), np.float32(138.0), np.float32(178.0))
            self.__wf_drop_t = (np.float32(90.0), np.float32(82.0), np.float32(68.0))

        self.__stat_key = None
        self.__portal_patch = None
        self.__lava_cache_key = None
        self.__lib_cache_key = None
        self.__wf_cache_key = None
        self.__wf_cache_data = None

        self.__cam_x = 0.0
        self.__generated_to_wx = -1

        # Compute biome corridor length so hero arrives at the swirling portal near biome_duration
        # Reserve ~2.4s for combat/chest beats + portal walk-in
        travel_sec = max(4.5, self.__biome_duration - 2.6)
        corridor_len = max(float(self.__w) * 1.45, self.__base_speed * travel_sec)
        self.__portal_wx = round(self.__hero_anchor_x + corridor_len)

        self.__props = []
        self.__chests = []
        self.__enemies = []
        self.__bats = []
        self.__particles = []
        self.__slash_fx = None

        if first_boot:
            self.__hero_wx = self.__hero_anchor_x
            self.__hero_state = 'walk'
            self.__hero_state_t = 0.0
            self.__arrival_portal_alpha = 0.0
        else:
            self.__hero_wx = max(4.0, self.__hero_anchor_x - (8.0 if not self.__small else 4.0))
            self.__hero_state = 'portal_exit'
            self.__hero_state_t = 0.0
            self.__arrival_portal_wx = max(3.0, self.__hero_wx - 2.0)
            self.__arrival_portal_alpha = 1.0

        self.__hero_hop_t = -1.0
        self.__hero_target_entity = None
        self.__hero_y_smooth = float(self.__floor_y)

        # Ambient floating dust motes / fire embers / arcane spores (flat lists: [x, y, vx, vy, phase, speed])
        self.__motes = []
        n_motes = 14 if not self.__small else 6
        kind = self.__biome['kind']
        for _ in range(n_motes):
            if kind == 'magma':
                vx, vy = random.uniform(-1.5, 2.2), random.uniform(-7.5, -3.2)
            elif kind == 'crystal':
                vx, vy = random.uniform(-1.4, 1.4), random.uniform(-2.0, -0.4)
            elif kind == 'library':
                vx, vy = random.uniform(-0.8, 0.8), random.uniform(-1.2, 0.9)
            else:
                vx, vy = random.uniform(-1.2, 1.2), random.uniform(-1.4, 1.0)
            self.__motes.append([
                random.uniform(0.0, float(self.__w)),
                random.uniform(float(self.__ceil_base + 1), float(self.__floor_y - 1)),
                vx,
                vy,
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(2.0, 4.5),
            ])

        # Generate initial screen + lookahead buffer and seed encounters
        self.__generate_columns_up_to(int(self.__cam_x) + self.__w + 14)
        self.__populate_biome_encounters()

        # Seed a few ceiling cave bats in cavern/crypt/sunken biomes
        if kind in ('crypt', 'crystal', 'sunken'):
            n_bats = 3 if not self.__small else 1
            for i in range(n_bats):
                self.__bats.append({
                    'wx': self.__hero_wx + 22.0 + i * (32.0 if not self.__small else 18.0),
                    'y': float(self.__ceil_base + random.uniform(1.5, 3.8)),
                    'base_y': float(self.__ceil_base + random.uniform(1.5, 3.8)),
                    'vx': random.uniform(-5.5, -2.8) * (self.__w / 64.0),
                    'phase': random.uniform(0.0, 2.0 * math.pi),
                })

    def __populate_biome_encounters(self):
        """Schedule well-paced enemies and treasure chests along the biome corridor."""
        rng = random.Random(self.__biome['seed'] + 4242)
        kind = self.__biome['kind']
        scale = self.__w / 64.0
        min_step = max(14.0, 26.0 * scale)
        max_step = max(20.0, 38.0 * scale)

        # Place the very first encounter early enough that it is on-screen right after
        # a 60-tick warm-up (~2 seconds) so startup looks immediately alive and storytelling!
        cursor_wx = self.__hero_anchor_x + max(18.0, 36.0 * scale)
        portal_margin = max(14.0, 26.0 * scale)
        toggle_chest = (self.__biome_idx % 2 == 1)

        while cursor_wx < self.__portal_wx - portal_margin:
            wx_int = int(round(cursor_wx))
            # Avoid placing chests right over open floor gaps
            is_gap = self.__is_gap_at(wx_int) or self.__is_gap_at(wx_int + 1) or self.__is_gap_at(wx_int - 1)
            if toggle_chest and not is_gap:
                fy = self.__floor_y_at(wx_int)
                self.__chests.append({
                    'wx': float(wx_int),
                    'y': float(fy),
                    'opened': False,
                    'open_t': 0.0,
                    'glint_phase': rng.uniform(0.0, 2.0 * math.pi),
                })
            else:
                fy = self.__floor_y_at(wx_int)
                ekind = self.__biome['enemy_kind']
                floating = ekind in ('wisp', 'imp', 'wraith', 'tome')
                base_y = float(fy - (5 if not self.__small else 3)) if floating else float(fy)
                self.__enemies.append({
                    'kind': ekind,
                    'wx': float(wx_int),
                    'home_wx': float(wx_int),
                    'y': base_y,
                    'base_y': base_y,
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'alive': True,
                    'hp_flash': 0.0,
                    'col': self.__biome['enemy_col'],
                    'glow': self.__biome['enemy_glow'],
                    'patrol_amp': rng.uniform(2.0, 4.5) * scale,
                })
            toggle_chest = not toggle_chest
            cursor_wx += rng.uniform(min_step, max_step)

        # Ensure at least one chest and one enemy in short/custom-duration runs
        if not self.__chests and self.__portal_wx > self.__hero_anchor_x + 28.0 * scale:
            cwx = int(round((self.__hero_anchor_x + self.__portal_wx) * 0.5))
            self.__chests.append({
                'wx': float(cwx),
                'y': float(self.__floor_y),
                'opened': False,
                'open_t': 0.0,
                'glint_phase': 0.0,
            })
        if kind == 'crypt' and len(self.__enemies) == 0:
            ewx = int(round(self.__hero_anchor_x + 24.0 * scale))
            self.__enemies.append({
                'kind': 'slime',
                'wx': float(ewx),
                'home_wx': float(ewx),
                'y': float(self.__floor_y),
                'base_y': float(self.__floor_y),
                'phase': 0.0,
                'alive': True,
                'hp_flash': 0.0,
                'col': self.__biome['enemy_col'],
                'glow': self.__biome['enemy_glow'],
                'patrol_amp': 2.5 * scale,
            })

    # ------------------------------------------------------------------
    # PROCEDURAL SCROLLING ARCHITECTURE COLUMN SYNTHESIZER
    # ------------------------------------------------------------------

    def __bay_width(self) -> int:
        kind = self.__biome['kind']
        if self.__small:
            return 10 if kind in ('magma', 'library') else 8
        if kind == 'library':
            return 20
        return 18 if kind == 'magma' else 16

    def __is_gap_at(self, wx: int) -> bool:
        """Deterministic small floor gap check (hero smoothly hops over these!)."""
        kind = self.__biome['kind']
        if kind not in ('crypt', 'magma'):
            return False
        # Never place gaps near spawn or near the end portal
        if wx < int(self.__hero_anchor_x + 12) or abs(wx - int(self.__portal_wx)) < 16:
            return False
        bay_w = self.__bay_width()
        bay_id = wx // bay_w
        bx = wx % bay_w
        if kind == 'magma':
            # Occasional broken 2-3px bridge gap above molten lava
            if (bay_id % 3 == 2) and (_hash_float(bay_id, self.__biome['seed'] + 9) < 0.75):
                mid = bay_w // 2
                gap_half = 1 if not self.__small else 0
                return abs(bx - mid) <= gap_half
        elif kind == 'crypt':
            # Subtle 2px cracked stone chasm in select bays
            if (bay_id % 4 == 3) and (_hash_float(bay_id, self.__biome['seed'] + 17) < 0.65):
                mid = bay_w // 2
                return mid <= bx <= (mid + (1 if not self.__small else 0))
        return False

    def __floor_y_at(self, wx: int) -> int:
        """Return walkable floor surface row for integer world column `wx`."""
        kind = self.__biome['kind']
        fy = self.__floor_y
        if kind == 'crystal' and not self.__small:
            # Gentle rocky undulation (+0 or -1px shelves), flat near portal
            if abs(wx - int(self.__portal_wx)) < 12:
                return fy
            wave = math.sin(wx * 0.11 + (self.__biome['seed'] % 100) * 0.1)
            return fy - 1 if wave > 0.45 else fy
        return fy

    def __generate_columns_up_to(self, target_wx: int):
        while self.__generated_to_wx < target_wx:
            self.__generated_to_wx += 1
            self.__synthesize_column(self.__generated_to_wx)

    def __synthesize_column(self, wx: int):
        """Synthesize a single dungeon column into the doubled rolling ring buffer."""
        b = wx % self.__buf_w
        h = self.__h
        fy = self.__floor_y_at(wx)
        biome = self.__biome
        kind = biome['kind']
        seed = biome['seed']
        bay_w = self.__bay_width()
        bay_id = wx // bay_w
        bx = wx % bay_w
        small = self.__small

        stride = self.__buf_tot
        stride3 = stride * 3
        alb_mv = self.__bg_albedo_mv
        nx_mv = self.__bg_nx_mv
        ny_mv = self.__bg_ny_mv
        emi_mv = self.__bg_emissive_mv

        # Reset column buffers via flat memoryview
        idx = b
        idx3 = b * 3
        for _ in range(h):
            alb_mv[idx3] = 0.0
            alb_mv[idx3 + 1] = 0.0
            alb_mv[idx3 + 2] = 0.0
            emi_mv[idx3] = 0.0
            emi_mv[idx3 + 1] = 0.0
            emi_mv[idx3 + 2] = 0.0
            nx_mv[idx] = 0.0
            ny_mv[idx] = 0.0
            idx += stride
            idx3 += stride3

        self.__col_floor_y[b] = fy
        is_gap = self.__is_gap_at(wx)
        self.__col_is_gap[b] = is_gap
        self.__col_is_lava[b] = 0
        self.__col_window_top_mv[b] = -1
        self.__col_window_bot[b] = -1
        self.__col_has_waterfall_mv[b] = 0
        self.__col_wf_top_mv[b] = 0

        # Portal zone gets a clean grand stone sanctuary alcove!
        dist_portal = abs(wx - int(self.__portal_wx))
        in_portal_zone = dist_portal <= (7 if not small else 4)

        if kind == 'crypt':
            self.__synth_crypt_col(wx, bx, bay_id, bay_w, fy, is_gap, in_portal_zone,
                                   b, stride, alb_mv, nx_mv, ny_mv, emi_mv, biome, seed)
        elif kind == 'crystal':
            self.__synth_crystal_col(wx, bx, bay_id, bay_w, fy, in_portal_zone,
                                     b, stride, alb_mv, nx_mv, ny_mv, emi_mv, biome, seed)
        elif kind == 'magma':
            self.__synth_magma_col(wx, bx, bay_id, bay_w, fy, is_gap, in_portal_zone,
                                   b, stride, alb_mv, nx_mv, ny_mv, emi_mv, biome, seed)
        elif kind == 'sunken':
            self.__synth_sunken_col(wx, bx, bay_id, bay_w, fy, in_portal_zone,
                                    b, stride, alb_mv, nx_mv, ny_mv, emi_mv, biome, seed)
        else:
            self.__synth_library_col(wx, bx, bay_id, bay_w, fy, in_portal_zone,
                                     b, stride, alb_mv, nx_mv, ny_mv, emi_mv, biome, seed)

        # Grand carved portal archway framing the biome exit
        p_half = 4 if not small else 2
        if dist_portal <= p_half + 1:
            p_top = max(self.__ceil_base + 1, fy - (11 if not small else 6))
            ar, ag, ab = biome['pillar']
            if dist_portal == p_half or dist_portal == p_half + 1:
                fac = 1.05 if dist_portal == p_half else 0.78
                r = min(255.0, ar * fac)
                g = min(255.0, ag * fac)
                bl = min(255.0, ab * fac)
                nvx = -0.85 if wx < self.__portal_wx else 0.85
                for y in range(p_top, fy):
                    i = y * stride + b
                    i3 = i * 3
                    alb_mv[i3] = r
                    alb_mv[i3 + 1] = g
                    alb_mv[i3 + 2] = bl
                    nx_mv[i] = nvx
                    ny_mv[i] = 0.0
            elif dist_portal < p_half:
                # Arched lintel crown over portal vortex
                crown = p_top + (1 if dist_portal >= p_half - 1 else 0)
                if 0 <= crown - 1 < h:
                    i = (crown - 1) * stride + b
                    i3 = i * 3
                    alb_mv[i3] = min(255.0, ar * 1.12)
                    alb_mv[i3 + 1] = min(255.0, ag * 1.12)
                    alb_mv[i3 + 2] = min(255.0, ab * 1.12)
                    ny_mv[i] = 0.75
                if 0 <= crown < h:
                    i = crown * stride + b
                    i3 = i * 3
                    alb_mv[i3] = ar * 0.85
                    alb_mv[i3 + 1] = ag * 0.85
                    alb_mv[i3 + 2] = ab * 0.85
                    ny_mv[i] = 0.90
                # Deep obsidian void recessed behind the swirling vortex
                for y in range(crown + 1, fy):
                    i3 = (y * stride + b) * 3
                    alb_mv[i3] = 10.0
                    alb_mv[i3 + 1] = 10.0
                    alb_mv[i3 + 2] = 18.0
                    emi_mv[i3] = 0.0
                    emi_mv[i3 + 1] = 0.0
                    emi_mv[i3 + 2] = 0.0

        # Mirror head columns to tail so any [start : start + w] view is contiguous!
        if b < self.__w:
            b2 = b + self.__buf_w
            i = b
            i2 = b2
            i3 = b * 3
            i3_2 = b2 * 3
            for _ in range(h):
                alb_mv[i3_2] = alb_mv[i3]
                alb_mv[i3_2 + 1] = alb_mv[i3 + 1]
                alb_mv[i3_2 + 2] = alb_mv[i3 + 2]
                emi_mv[i3_2] = emi_mv[i3]
                emi_mv[i3_2 + 1] = emi_mv[i3 + 1]
                emi_mv[i3_2 + 2] = emi_mv[i3 + 2]
                nx_mv[i2] = nx_mv[i]
                ny_mv[i2] = ny_mv[i]
                i += stride
                i2 += stride
                i3 += stride3
                i3_2 += stride3
            self.__col_floor_y[b2] = fy
            self.__col_is_gap[b2] = is_gap
            self.__col_is_lava[b2] = self.__col_is_lava[b]
            self.__col_window_top_mv[b2] = self.__col_window_top_mv[b]
            self.__col_window_bot[b2] = self.__col_window_bot[b]
            self.__col_has_waterfall_mv[b2] = self.__col_has_waterfall_mv[b]
            self.__col_wf_top_mv[b2] = self.__col_wf_top_mv[b]

    def __fill_brick_wall(
        self,
        wx: int,
        y_start: int,
        y_end: int,
        b: int,
        stride: int,
        alb_mv: Any,
        nx_mv: Any,
        ny_mv: Any,
        biome: dict[str, Any],
        seed: int,
        moss_prob: float = 0.0,
    ):
        """Fill recessed masonry brick courses with mortar grooves & subtle normal bevels."""
        wa0, wa1, wa2 = biome['wall_a']
        wb0, wb1, wb2 = biome['wall_b']
        m0, m1, m2 = biome['mortar']
        ac0, ac1, ac2 = biome['accent']
        course_h = 3 if not self.__small else 2
        brick_w = 5 if not self.__small else 4
        half_bw = brick_w // 2
        seed3 = seed + 3
        seed19 = seed + 19

        y0 = 0 if y_start < 0 else y_start
        y1 = self.__h if y_end > self.__h else y_end
        for y in range(y0, y1):
            row_in_c = y % course_h
            course_id = y // course_h
            stagger = half_bw if (course_id & 1) else 0
            ws = wx + stagger
            bx_in = ws % brick_w
            brick_id = ws // brick_w

            i = y * stride + b
            i3 = i * 3
            is_h_mortar = (row_in_c == course_h - 1)
            if is_h_mortar or bx_in == 0:
                alb_mv[i3] = m0
                alb_mv[i3 + 1] = m1
                alb_mv[i3 + 2] = m2
                nx_mv[i] = 0.0
                ny_mv[i] = 0.35 if is_h_mortar else 0.0
            else:
                v = _hash_float(brick_id * 31 + course_id * 17, seed)
                if v > 0.45:
                    b0, b1, b2 = wa0, wa1, wa2
                else:
                    b0, b1, b2 = wb0, wb1, wb2
                tint = 0.84 + 0.32 * _hash_float(brick_id * 13 + course_id * 7, seed3)
                r = min(255.0, b0 * tint)
                g = min(255.0, b1 * tint)
                bl = min(255.0, b2 * tint)
                if moss_prob > 0.0 and _hash_float(wx * 7 + y * 29, seed19) < moss_prob:
                    r = r * 0.48 + ac0 * 0.52
                    g = g * 0.48 + ac1 * 0.52
                    bl = bl * 0.48 + ac2 * 0.52
                alb_mv[i3] = r
                alb_mv[i3 + 1] = g
                alb_mv[i3 + 2] = bl
                # Subtle chamfered brick normals catch grazing torchlight!
                nx_mv[i] = -0.35 if bx_in == 1 else (0.35 if bx_in == brick_w - 1 else 0.0)
                ny_mv[i] = -0.30 if row_in_c == 0 else 0.15

    def __fill_stone_floor(
        self,
        wx: int,
        fy: int,
        b: int,
        stride: int,
        alb_mv: Any,
        nx_mv: Any,
        ny_mv: Any,
        biome: dict[str, Any],
        seed: int,
        moss_prob: float = 0.0,
    ):
        """Fill solid stone flagstones from fy down to bottom of screen."""
        ft0, ft1, ft2 = biome['floor_top']
        fb0, fb1, fb2 = biome['floor_body']
        m0, m1, m2 = biome['mortar']
        ac0, ac1, ac2 = biome['accent']
        tile_w = 5 if not self.__small else 4
        half_tw = tile_w // 2

        for y in range(max(0, fy), self.__h):
            i = y * stride + b
            i3 = i * 3
            if y == fy:
                # Chamfered top stone bevel catches warm torchlight brilliantly
                if wx % tile_w == 0:
                    alb_mv[i3] = m0
                    alb_mv[i3 + 1] = m1
                    alb_mv[i3 + 2] = m2
                    ny_mv[i] = -0.2
                else:
                    var = 0.90 + 0.20 * _hash_float(wx // tile_w, seed + 51)
                    r = min(255.0, ft0 * var)
                    g = min(255.0, ft1 * var)
                    bl = min(255.0, ft2 * var)
                    if moss_prob > 0.0 and _hash_float(wx * 11, seed + 71) < moss_prob:
                        r = r * 0.55 + ac0 * 0.45
                        g = g * 0.55 + ac1 * 0.45
                        bl = bl * 0.55 + ac2 * 0.45
                    alb_mv[i3] = r
                    alb_mv[i3 + 1] = g
                    alb_mv[i3 + 2] = bl
                    ny_mv[i] = -0.92  # Faces strongly upward toward torch!
            else:
                depth = y - fy
                course = depth >> 1
                stagger = half_tw if (course & 1) else 0
                is_joint = ((wx + stagger) % tile_w == 0) or ((depth & 1) == 0 and depth > 1)
                fade = max(0.35, 1.0 - depth * 0.13)
                if is_joint:
                    alb_mv[i3] = m0 * fade
                    alb_mv[i3 + 1] = m1 * fade
                    alb_mv[i3 + 2] = m2 * fade
                else:
                    vf = (0.85 + 0.28 * _hash_float((wx + stagger) // tile_w + course * 19, seed + 61)) * fade
                    alb_mv[i3] = min(255.0, fb0 * vf)
                    alb_mv[i3 + 1] = min(255.0, fb1 * vf)
                    alb_mv[i3 + 2] = min(255.0, fb2 * vf)
                ny_mv[i] = -0.25

    def __synth_crypt_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        is_gap: bool,
        in_portal_zone: bool,
        b_idx: int,
        stride: int,
        alb_mv: Any,
        nx_mv: Any,
        ny_mv: Any,
        emi_mv: Any,
        biome: dict[str, Any],
        seed: int,
    ):
        """Biome 0: Torchlit Stone Crypt — mossy arches, fluted pillars, chains, cobwebs, sconces."""
        small = self.__small
        pillar_w = 2 if not small else 1
        is_pillar = bx < pillar_w
        span = max(1, bay_w - pillar_w)
        # Semicircular vaulted ceiling arch profile across each bay
        u = ((bx - pillar_w) + 0.5) / float(span) if not is_pillar else 0.0
        arch_lift = math.sin(max(0.0, min(1.0, u)) * math.pi)
        arch_y = int(round(self.__ceil_base + (4.2 if not small else 1.8) * (1.0 - arch_lift)))
        arch_y = max(1, min(fy - 5, arch_y))

        # Recessed brick wall
        self.__fill_brick_wall(wx, arch_y, fy, b_idx, stride, alb_mv, nx_mv, ny_mv, biome, seed, moss_prob=0.14)

        # Ceiling vault stone & arch rib rim
        ar0, ar1, ar2 = biome['arch']
        wb0, wb1, wb2 = biome['wall_b']
        inv_arch = 1.0 / max(1.0, float(arch_y))
        arch_nx = -0.45 if u < 0.45 else (0.45 if u > 0.55 else 0.0)
        for y in range(0, min(fy, arch_y + 1)):
            i = y * stride + b_idx
            i3 = i * 3
            if y == arch_y:
                alb_mv[i3] = min(255.0, ar0 * 1.04)
                alb_mv[i3 + 1] = min(255.0, ar1 * 1.04)
                alb_mv[i3 + 2] = min(255.0, ar2 * 1.04)
                ny_mv[i] = 0.85  # Underside of arch catches warm upward torchlight!
                nx_mv[i] = arch_nx
            else:
                fade = max(0.32, 0.55 + 0.45 * (y * inv_arch))
                alb_mv[i3] = wb0 * fade
                alb_mv[i3 + 1] = wb1 * fade
                alb_mv[i3 + 2] = wb2 * fade
                ny_mv[i] = 0.40

        # Fluted stone pillars separating bays
        if is_pillar and not in_portal_zone:
            p0, p1, p2 = biome['pillar']
            pnx = -0.88 if bx == 0 else 0.78
            body_shade = 0.98 if bx == 0 else 0.72
            cb2 = self.__ceil_base + 2
            fy2 = fy - 2
            for y in range(0, fy):
                shade = 1.10 if (y <= cb2 or y >= fy2) else body_shade
                i = y * stride + b_idx
                i3 = i * 3
                alb_mv[i3] = min(255.0, p0 * shade)
                alb_mv[i3 + 1] = min(255.0, p1 * shade)
                alb_mv[i3 + 2] = min(255.0, p2 * shade)
                nx_mv[i] = pnx
                ny_mv[i] = 0.0
        elif not in_portal_zone:
            # Corner cobwebs tucked delicately beneath arch spandrels
            if not small and ((bx == pillar_w and arch_y + 2 < fy) or (bx == bay_w - 1 and arch_y + 2 < fy)):
                if _hash_float(bay_id, seed + 101) < 0.68:
                    for wy in range(arch_y + 1, min(fy - 4, arch_y + 4)):
                        if (wy + bx) % 2 == 0:
                            i3 = (wy * stride + b_idx) * 3
                            alb_mv[i3] = alb_mv[i3] * 0.45 + 79.75
                            alb_mv[i3 + 1] = alb_mv[i3 + 1] * 0.45 + 82.50
                            alb_mv[i3 + 2] = alb_mv[i3 + 2] * 0.45 + 91.30

            # Hanging iron chains dangling from the arch crown
            mid_bay = pillar_w + span // 2
            if not small and bx == mid_bay - 2 and _hash_float(bay_id, seed + 107) < 0.58:
                chain_len = 5 + int(_hash_float(bay_id, seed + 111) * 5)
                for cy in range(arch_y + 1, min(fy - 7, arch_y + 1 + chain_len)):
                    i = cy * stride + b_idx
                    i3 = i * 3
                    if cy % 2 == 0:
                        alb_mv[i3] = 84.0
                        alb_mv[i3 + 1] = 90.0
                        alb_mv[i3 + 2] = 108.0
                    else:
                        alb_mv[i3] = 46.0
                        alb_mv[i3 + 1] = 50.0
                        alb_mv[i3 + 2] = 64.0
                    nx_mv[i] = -0.5

            # Recessed carved skull alcove in alternate bays
            if not small and (bay_id % 2 == 1) and abs(bx - mid_bay) <= 1:
                sy = fy - 7
                if 2 <= sy < fy - 3:
                    for ny_i in range(sy - 1, sy + 3):
                        i3 = (ny_i * stride + b_idx) * 3
                        alb_mv[i3] = 20.0
                        alb_mv[i3 + 1] = 22.0
                        alb_mv[i3 + 2] = 34.0
                    i = sy * stride + b_idx
                    i3 = i * 3
                    i3_n = ((sy + 1) * stride + b_idx) * 3
                    if bx == mid_bay:
                        alb_mv[i3] = 176.0
                        alb_mv[i3 + 1] = 170.0
                        alb_mv[i3 + 2] = 156.0
                        alb_mv[i3_n] = 128.0
                        alb_mv[i3_n + 1] = 122.0
                        alb_mv[i3_n + 2] = 112.0
                        ny_mv[i] = -0.4
                    else:
                        alb_mv[i3] = 146.0
                        alb_mv[i3 + 1] = 140.0
                        alb_mv[i3 + 2] = 130.0
                        alb_mv[i3_n] = 34.0
                        alb_mv[i3_n + 1] = 30.0
                        alb_mv[i3_n + 2] = 36.0

            # Wall sconce / torch bracket in center of alternating bays (casts live light!)
            if bx == mid_bay and (bay_id % 2 == 0 or small):
                sconce_y = max(arch_y + 3, fy - (9 if not small else 5))
                if sconce_y < fy - 2:
                    i3 = ((sconce_y + 1) * stride + b_idx) * 3
                    alb_mv[i3] = 64.0
                    alb_mv[i3 + 1] = 58.0
                    alb_mv[i3 + 2] = 62.0
                    if sconce_y + 2 < fy:
                        i3 = ((sconce_y + 2) * stride + b_idx) * 3
                        alb_mv[i3] = 48.0
                        alb_mv[i3 + 1] = 44.0
                        alb_mv[i3 + 2] = 50.0
                    self.__props.append({
                        'kind': 'sconce',
                        'wx': float(wx),
                        'y': float(sconce_y),
                        'col': biome['light_a'],
                        'phase': _hash_float(bay_id, seed + 131) * 6.28,
                    })

        # Floor or small cracked chasm gap
        if is_gap:
            for y in range(fy, self.__h):
                i3 = (y * stride + b_idx) * 3
                alb_mv[i3] = 8.0
                alb_mv[i3 + 1] = 9.0
                alb_mv[i3 + 2] = 16.0
        else:
            self.__fill_stone_floor(wx, fy, b_idx, stride, alb_mv, nx_mv, ny_mv, biome, seed, moss_prob=0.16)

    def __synth_crystal_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        in_portal_zone: bool,
        b_idx: int,
        stride: int,
        alb_mv: Any,
        nx_mv: Any,
        ny_mv: Any,
        emi_mv: Any,
        biome: dict[str, Any],
        seed: int,
    ):
        """Biome 1: Bioluminescent Crystal Cavern — stalactites, amethyst & aqua clusters, waterfalls."""
        small = self.__small
        s0 = (seed % 997) * 0.1
        # Multi-octave organic jagged cave ceiling with sharp hanging stalactites
        c_wave = (
            math.sin(wx * 0.16 + s0) * 1.8
            + math.sin(wx * 0.43 + s0 * 2.1) * 1.1
            + math.cos(wx * 0.85 + s0 * 0.7) * 0.8
        )
        stalactite = 0.0
        mod_st = wx % (7 if not small else 5)
        if not in_portal_zone and mod_st == 3:
            stalactite = (3.4 if not small else 1.4) * _hash_float(wx, seed + 21)
        elif not in_portal_zone and mod_st in (2, 4):
            stalactite = (1.5 if not small else 0.5) * _hash_float(wx - 1, seed + 21)

        ceil_y = int(round(self.__ceil_base + (2.0 if not small else 0.8) + c_wave * (0.85 if not small else 0.35) + stalactite))
        ceil_y = max(1, min(fy - (7 if not small else 4), ceil_y))

        # Deep rocky cavern back wall with faint sparkling crystalline mineral veins
        wa0, wa1, wa2 = biome['wall_a']
        wb0, wb1, wb2 = biome['wall_b']
        ac = biome['accent']
        acb = biome.get('accent_b', ac)
        wx_term = wx * 0.25 + s0
        sin = math.sin
        cos = math.cos
        for y in range(ceil_y, fy):
            ang = wx_term + y * 0.35
            sv = sin(ang)
            if sv > 0.0:
                b0, b1, b2 = wa0, wa1, wa2
            else:
                b0, b1, b2 = wb0, wb1, wb2
            grain = 0.82 + 0.30 * _hash_float(wx * 13 + y * 23, seed + 7)
            i = y * stride + b_idx
            i3 = i * 3
            alb_mv[i3] = min(255.0, b0 * grain)
            alb_mv[i3 + 1] = min(255.0, b1 * grain)
            alb_mv[i3 + 2] = min(255.0, b2 * grain)
            nx_mv[i] = 0.35 * cos(ang)
            ny_mv[i] = 0.25 * sv
            if _hash_float(wx * 37 + y * 53, seed + 29) < 0.025:
                f0, f1, f2 = ac if ((wx + y) & 1) == 0 else acb
                emi_mv[i3] = f0 * 0.48
                emi_mv[i3 + 1] = f1 * 0.48
                emi_mv[i3 + 2] = f2 * 0.48

        # Jagged cavern rock ceiling + stalactites
        ar0, ar1, ar2 = biome['arch']
        inv_c = 1.0 / max(1.0, float(ceil_y))
        cnx = -0.35 if (wx & 1) == 0 else 0.35
        for y in range(0, ceil_y + 1):
            fade = max(0.35, 0.50 + 0.50 * (y * inv_c))
            i = y * stride + b_idx
            i3 = i * 3
            alb_mv[i3] = ar0 * fade
            alb_mv[i3 + 1] = ar1 * fade
            alb_mv[i3 + 2] = ar2 * fade
            ny_mv[i] = 0.88 if y == ceil_y else 0.45
            nx_mv[i] = cnx

        # Sparkling subterranean crystal waterfall every ~2 bays
        wf_x = bay_w // 2 + 2
        if not in_portal_zone and (bay_id % 2 == 1) and (bx == wf_x or (not small and bx == wf_x + 1)):
            self.__col_has_waterfall_mv[b_idx] = 1
            self.__col_wf_top_mv[b_idx] = ceil_y + 1

        # Bioluminescent crystal clusters (floor & ceiling) casting colored light pools!
        if not in_portal_zone:
            c_step = 14 if not small else 8
            c_slot = wx % c_step
            cluster_id = wx // c_step
            is_amethyst = (cluster_id % 2 == 1)
            c_col = acb if is_amethyst else ac
            l_col = biome['light_b'] if is_amethyst else biome['light_a']

            if c_slot in (2, 3, 4):
                spire_h = (6 if c_slot == 3 else (3 if c_slot == 2 else 2)) if not small else (3 if c_slot == 3 else 2)
                c0, c1, c2 = c_col
                inv_sh = 1.0 / float(spire_h)
                for dy in range(1, spire_h + 1):
                    cy = fy - dy
                    if cy > ceil_y + 2:
                        frac = dy * inv_sh
                        af = 0.65 + 0.35 * frac
                        ef = 0.38 + 0.62 * frac
                        i3 = (cy * stride + b_idx) * 3
                        alb_mv[i3] = c0 * af
                        alb_mv[i3 + 1] = c1 * af
                        alb_mv[i3 + 2] = c2 * af
                        er = c0 * ef
                        eg = c1 * ef
                        eb = c2 * ef
                        if dy == spire_h:
                            er = min(255.0, er + 92.0)
                            eg = min(255.0, eg + 92.0)
                            eb = min(255.0, eb + 92.0)
                        emi_mv[i3] = er
                        emi_mv[i3 + 1] = eg
                        emi_mv[i3 + 2] = eb
                if c_slot == 3:
                    self.__props.append({
                        'kind': 'crystal',
                        'wx': float(wx),
                        'y': float(fy - spire_h * 0.65),
                        'col': l_col,
                        'phase': _hash_float(cluster_id, seed + 173) * 6.28,
                    })

            if not small and c_slot in (9, 10):
                ch = 4 if c_slot == 9 else 2
                c2_col = ac if is_amethyst else acb
                l2_col = biome['light_a'] if is_amethyst else biome['light_b']
                c0, c1, c2 = c2_col
                for dy in range(1, ch + 1):
                    cy = ceil_y + dy
                    if cy < fy - 6:
                        ef = 0.65 if dy == ch else 0.65 * 0.58
                        i3 = (cy * stride + b_idx) * 3
                        alb_mv[i3] = c0 * 0.80
                        alb_mv[i3 + 1] = c1 * 0.80
                        alb_mv[i3 + 2] = c2 * 0.80
                        emi_mv[i3] = c0 * ef
                        emi_mv[i3 + 1] = c1 * ef
                        emi_mv[i3 + 2] = c2 * ef
                if c_slot == 9:
                    self.__props.append({
                        'kind': 'crystal',
                        'wx': float(wx),
                        'y': float(ceil_y + ch),
                        'col': l2_col,
                        'phase': _hash_float(cluster_id, seed + 199) * 6.28,
                    })

        # Crystalline stone bedrock floor with glowing inlaid mineral veins
        self.__fill_stone_floor(wx, fy, b_idx, stride, alb_mv, nx_mv, ny_mv, biome, seed, moss_prob=0.0)
        if not small and (wx % 5 == 2) and fy + 2 < self.__h:
            v0, v1, v2 = ac if ((wx // 5) % 2 == 0) else acb
            i3 = ((fy + 2) * stride + b_idx) * 3
            emi_mv[i3] = v0 * 0.45
            emi_mv[i3 + 1] = v1 * 0.45
            emi_mv[i3 + 2] = v2 * 0.45

    def __synth_magma_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        is_gap: bool,
        in_portal_zone: bool,
        b_idx: int,
        stride: int,
        alb_mv: Any,
        nx_mv: Any,
        ny_mv: Any,
        emi_mv: Any,
        biome: dict[str, Any],
        seed: int,
    ):
        """Biome 2: Magma Forge & Obsidian Halls — lava pools under bridges, iron chains, furnace grates."""
        small = self.__small
        pier_w = 3 if not small else 2
        is_pier = bx < pier_w
        span = max(1, bay_w - pier_w)
        u = ((bx - pier_w) + 0.5) / float(span) if not is_pier else 0.0

        edge_dist = min(u, 1.0 - u)
        arch_drop = max(0.0, 1.0 - edge_dist * 4.0) * (3.5 if not small else 1.5)
        arch_y = max(1, min(fy - 5, int(round(self.__ceil_base + arch_drop))))

        # Dark obsidian brick back wall
        self.__fill_brick_wall(wx, arch_y, fy, b_idx, stride, alb_mv, nx_mv, ny_mv, biome, seed, moss_prob=0.0)

        # Ceiling obsidian beam & riveted iron cornice
        ar0, ar1, ar2 = biome['arch']
        wb0, wb1, wb2 = biome['wall_b']
        for y in range(0, arch_y + 1):
            i = y * stride + b_idx
            i3 = i * 3
            if y == arch_y:
                alb_mv[i3] = min(255.0, ar0 * 1.08)
                alb_mv[i3 + 1] = min(255.0, ar1 * 1.08)
                alb_mv[i3 + 2] = min(255.0, ar2 * 1.08)
                ny_mv[i] = 0.90
            else:
                alb_mv[i3] = wb0 * 0.60
                alb_mv[i3 + 1] = wb1 * 0.60
                alb_mv[i3 + 2] = wb2 * 0.60
                ny_mv[i] = 0.45

        # Massive obsidian piers extending all the way down through the magma!
        if is_pier and not in_portal_zone:
            p0, p1, p2 = biome['pillar']
            shade = 1.08 if bx == 0 else (0.85 if bx == 1 else 0.65)
            pr = min(255.0, p0 * shade)
            pg = min(255.0, p1 * shade)
            pb = min(255.0, p2 * shade)
            pnx = -0.90 if bx == 0 else (0.85 if bx == pier_w - 1 else 0.0)
            for y in range(0, self.__h):
                i = y * stride + b_idx
                i3 = i * 3
                alb_mv[i3] = pr
                alb_mv[i3 + 1] = pg
                alb_mv[i3 + 2] = pb
                nx_mv[i] = pnx
                ny_mv[i] = 0.0
            if not small and bx == 1:
                for ry in (self.__ceil_base + 3, fy - 4):
                    if 0 <= ry < fy:
                        i3 = (ry * stride + b_idx) * 3
                        alb_mv[i3] = 145.0
                        alb_mv[i3 + 1] = 128.0
                        alb_mv[i3 + 2] = 132.0
        else:
            mid_bay = pier_w + span // 2
            if not small and not in_portal_zone and abs(bx - mid_bay) <= 2:
                g_top = max(arch_y + 3, fy - 11)
                g_bot = fy - 4
                inv_gh = 1.0 / max(1.0, float(g_bot - g_top))
                ac0, ac1, ac2 = biome['accent']
                for gy in range(g_top, g_bot):
                    i3 = (gy * stride + b_idx) * 3
                    if bx == mid_bay or ((gy - g_top) & 1) == 0:
                        alb_mv[i3] = 34.0
                        alb_mv[i3 + 1] = 28.0
                        alb_mv[i3 + 2] = 32.0
                    else:
                        hf = (0.55 + 0.45 * ((gy - g_top) * inv_gh)) * 0.72
                        emi_mv[i3] = min(255.0, ac0 * hf)
                        emi_mv[i3 + 1] = min(255.0, ac1 * hf)
                        emi_mv[i3 + 2] = min(255.0, ac2 * hf)
                        alb_mv[i3] = 40.0
                        alb_mv[i3 + 1] = 20.0
                        alb_mv[i3 + 2] = 16.0
                if bx == mid_bay:
                    self.__props.append({
                        'kind': 'forge_grate',
                        'wx': float(wx),
                        'y': float((g_top + g_bot) * 0.5),
                        'col': biome['light_b'],
                        'phase': _hash_float(bay_id, seed + 223) * 6.28,
                    })

            if not small and not in_portal_zone and bx in (pier_w + 2, bay_w - 3):
                c_len = 6 + int(_hash_float(bay_id * 3 + bx, seed + 229) * 5)
                for cy in range(arch_y + 1, min(fy - 5, arch_y + 1 + c_len)):
                    i = cy * stride + b_idx
                    i3 = i * 3
                    if (cy & 1) == 0:
                        alb_mv[i3] = 96.0
                        alb_mv[i3 + 1] = 86.0
                        alb_mv[i3 + 2] = 92.0
                    else:
                        alb_mv[i3] = 44.0
                        alb_mv[i3 + 1] = 38.0
                        alb_mv[i3 + 2] = 44.0
                    nx_mv[i] = -0.5

        lava_y = self.__lava_y
        if is_pier and not in_portal_zone:
            ft0, ft1, ft2 = biome['floor_top']
            i = fy * stride + b_idx
            i3 = i * 3
            alb_mv[i3] = min(255.0, ft0 * 1.05)
            alb_mv[i3 + 1] = min(255.0, ft1 * 1.05)
            alb_mv[i3 + 2] = min(255.0, ft2 * 1.05)
            ny_mv[i] = -0.90
        else:
            if not is_gap:
                ft0, ft1, ft2 = biome['floor_top']
                fb0, fb1, fb2 = biome['floor_body']
                m0, m1, m2 = biome['mortar']
                for y in range(fy, min(self.__h, lava_y)):
                    i = y * stride + b_idx
                    i3 = i * 3
                    if y == fy:
                        if wx % 4 == 0:
                            alb_mv[i3] = m0
                            alb_mv[i3 + 1] = m1
                            alb_mv[i3 + 2] = m2
                        else:
                            alb_mv[i3] = ft0
                            alb_mv[i3 + 1] = ft1
                            alb_mv[i3 + 2] = ft2
                        ny_mv[i] = -0.92
                    else:
                        alb_mv[i3] = fb0
                        alb_mv[i3 + 1] = fb1
                        alb_mv[i3 + 2] = fb2
                        ny_mv[i] = 0.85
            else:
                for y in range(fy, min(self.__h, lava_y)):
                    i3 = (y * stride + b_idx) * 3
                    alb_mv[i3] = 14.0
                    alb_mv[i3 + 1] = 8.0
                    alb_mv[i3 + 2] = 10.0

            self.__col_is_lava[b_idx] = 1
            for y in range(lava_y, self.__h):
                i3 = (y * stride + b_idx) * 3
                alb_mv[i3] = 30.0
                alb_mv[i3 + 1] = 10.0
                alb_mv[i3 + 2] = 8.0

    def __synth_sunken_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        in_portal_zone: bool,
        b_idx: int,
        stride: int,
        alb_mv: Any,
        nx_mv: Any,
        ny_mv: Any,
        emi_mv: Any,
        biome: dict[str, Any],
        seed: int,
    ):
        """Biome 3: Sunken Flooded Catacombs — ancient wet pillars, waterfalls, lanterns, water reflection."""
        small = self.__small
        pillar_w = 2 if not small else 1
        is_pillar = bx < pillar_w
        span = max(1, bay_w - pillar_w)
        u = ((bx - pillar_w) + 0.5) / float(span) if not is_pillar else 0.0
        arch_lift = math.sin(max(0.0, min(1.0, u)) * math.pi)
        arch_y = max(1, min(fy - 5, int(round(self.__ceil_base + (3.6 if not small else 1.5) * (1.0 - arch_lift)))))

        self.__fill_brick_wall(wx, arch_y, fy, b_idx, stride, alb_mv, nx_mv, ny_mv, biome, seed, moss_prob=0.20)

        ar0, ar1, ar2 = biome['arch']
        wb0, wb1, wb2 = biome['wall_b']
        for y in range(0, arch_y + 1):
            i = y * stride + b_idx
            i3 = i * 3
            if y == arch_y:
                alb_mv[i3] = min(255.0, ar0 * 1.02)
                alb_mv[i3 + 1] = min(255.0, ar1 * 1.02)
                alb_mv[i3 + 2] = min(255.0, ar2 * 1.02)
                ny_mv[i] = 0.85
            else:
                alb_mv[i3] = wb0 * 0.58
                alb_mv[i3 + 1] = wb1 * 0.58
                alb_mv[i3 + 2] = wb2 * 0.58
                ny_mv[i] = 0.40

        if is_pillar and not in_portal_zone:
            p0, p1, p2 = biome['pillar']
            ac0, ac1, ac2 = biome['accent']
            pnx = -0.88 if bx == 0 else 0.78
            body_shade = 0.96 if bx == 0 else 0.68
            cb2 = self.__ceil_base + 2
            for y in range(0, fy + 1):
                shade = 1.08 if (y == fy - 1 or y == cb2) else body_shade
                r = min(255.0, p0 * shade)
                g = min(255.0, p1 * shade)
                bl = min(255.0, p2 * shade)
                if y >= fy - 3:
                    r = r * 0.65 + ac0 * 0.35
                    g = g * 0.65 + ac1 * 0.35
                    bl = bl * 0.65 + ac2 * 0.35
                i = y * stride + b_idx
                i3 = i * 3
                alb_mv[i3] = r
                alb_mv[i3 + 1] = g
                alb_mv[i3 + 2] = bl
                nx_mv[i] = pnx
        elif not in_portal_zone:
            mid_bay = pillar_w + span // 2
            if (bay_id % 2 == 1) and (bx == mid_bay or (not small and bx == mid_bay + 1)):
                wf_top = max(arch_y + 2, fy - (12 if not small else 6))
                if wf_top - 1 >= 0:
                    i3 = ((wf_top - 1) * stride + b_idx) * 3
                    alb_mv[i3] = 22.0
                    alb_mv[i3 + 1] = 34.0
                    alb_mv[i3 + 2] = 44.0
                self.__col_has_waterfall_mv[b_idx] = 1
                self.__col_wf_top_mv[b_idx] = wf_top
            elif bx == mid_bay and (bay_id % 2 == 0 or small):
                lan_y = max(arch_y + 4, fy - (10 if not small else 5))
                for cy in range(arch_y + 1, lan_y):
                    i3 = (cy * stride + b_idx) * 3
                    alb_mv[i3] = 54.0
                    alb_mv[i3 + 1] = 68.0
                    alb_mv[i3 + 2] = 80.0
                self.__props.append({
                    'kind': 'lantern',
                    'wx': float(wx),
                    'y': float(lan_y),
                    'col': biome['light_a'],
                    'phase': _hash_float(bay_id, seed + 307) * 6.28,
                })

        is_step = (wx % 4 != 0) or in_portal_zone
        i = fy * stride + b_idx
        i3 = i * 3
        if is_step:
            ft0, ft1, ft2 = biome['floor_top']
            alb_mv[i3] = ft0 * 0.90
            alb_mv[i3 + 1] = ft1 * 0.90
            alb_mv[i3 + 2] = ft2 * 0.90
            ny_mv[i] = -0.88
        else:
            alb_mv[i3] = 24.0
            alb_mv[i3 + 1] = 56.0
            alb_mv[i3 + 2] = 74.0
            ny_mv[i] = -0.60

        for y in range(self.__water_y, self.__h):
            i3 = (y * stride + b_idx) * 3
            alb_mv[i3] = 14.0
            alb_mv[i3 + 1] = 34.0
            alb_mv[i3 + 2] = 52.0

    def __synth_library_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        in_portal_zone: bool,
        b_idx: int,
        stride: int,
        alb_mv: Any,
        nx_mv: Any,
        ny_mv: Any,
        emi_mv: Any,
        biome: dict[str, Any],
        seed: int,
    ):
        """Biome 4: Ancient Starlit Library — colorful bookshelves, stained-glass windows, floating candles."""
        small = self.__small
        shelf_end = 11 if not small else 5
        win_start = shelf_end + 1
        win_end = bay_w - 1

        ar0, ar1, ar2 = biome['arch']
        wb0, wb1, wb2 = biome['wall_b']
        cb = self.__ceil_base
        for y in range(0, cb + 1):
            i = y * stride + b_idx
            i3 = i * 3
            if y == cb:
                alb_mv[i3] = min(255.0, ar0 * 1.05)
                alb_mv[i3 + 1] = min(255.0, ar1 * 1.05)
                alb_mv[i3 + 2] = min(255.0, ar2 * 1.05)
                ny_mv[i] = 0.85
            else:
                alb_mv[i3] = wb0 * 0.62
                alb_mv[i3 + 1] = wb1 * 0.62
                alb_mv[i3 + 2] = wb2 * 0.62
                ny_mv[i] = 0.40

        if bx in (0, shelf_end) and not in_portal_zone:
            p0, p1, p2 = biome['pillar']
            pf = 1.02 if bx == 0 else 0.86
            pr = min(255.0, p0 * pf)
            pg = min(255.0, p1 * pf)
            pb = min(255.0, p2 * pf)
            pnx = -0.85 if bx == 0 else 0.75
            for y in range(cb, fy):
                i = y * stride + b_idx
                i3 = i * 3
                alb_mv[i3] = pr
                alb_mv[i3 + 1] = pg
                alb_mv[i3 + 2] = pb
                nx_mv[i] = pnx
        elif bx < shelf_end and not in_portal_zone:
            shelf_step = 4 if not small else 3
            mutated = biome.get('mutated', False)
            hue_shift = biome['hue_shift'] * 0.65 if mutated else 0.0
            bnx = -0.25 if (wx & 1) == 0 else 0.25
            books = self._BOOK_PALETTE
            n_books = len(books)
            ar0_92, ar1_92, ar2_92 = ar0 * 0.92, ar1 * 0.92, ar2 * 0.92
            for y in range(cb + 1, fy):
                dy = y - (cb + 1)
                rel = dy % shelf_step
                shelf_row = dy // shelf_step
                i = y * stride + b_idx
                i3 = i * 3
                if rel == shelf_step - 1:
                    alb_mv[i3] = ar0_92
                    alb_mv[i3 + 1] = ar1_92
                    alb_mv[i3 + 2] = ar2_92
                    ny_mv[i] = -0.55
                else:
                    book_hash = _hash_u32(wx * 97 ^ (shelf_row * 313 + seed))
                    empty_gap = (book_hash & 0xF) == 0
                    short_book = (rel == 0) and (((book_hash >> 4) & 3) == 0)
                    if empty_gap or short_book:
                        alb_mv[i3] = 24.0
                        alb_mv[i3 + 1] = 16.0
                        alb_mv[i3 + 2] = 14.0
                    else:
                        bcol = books[(book_hash >> 6) % n_books]
                        if mutated:
                            bcol = _shift_rgb_hue(bcol, hue_shift)
                        shade = 1.06 if rel == 0 else (0.94 if rel == 1 else 0.78)
                        alb_mv[i3] = min(255.0, bcol[0] * shade)
                        alb_mv[i3 + 1] = min(255.0, bcol[1] * shade)
                        alb_mv[i3 + 2] = min(255.0, bcol[2] * shade)
                        nx_mv[i] = bnx
        elif win_start <= bx < win_end and not in_portal_zone:
            win_w = max(1, win_end - win_start)
            wu = ((bx - win_start) + 0.5) / float(win_w)
            arch_curve = math.sin(max(0.0, min(1.0, wu)) * math.pi)
            w_top = cb + 1 + int(round((2.4 if not small else 1.0) * (1.0 - arch_curve)))
            w_bot = max(w_top + 2, fy - (5 if not small else 2))

            self.__fill_brick_wall(wx, cb + 1, fy, b_idx, stride, alb_mv, nx_mv, ny_mv, biome, seed)
            self.__col_window_top_mv[b_idx] = w_top
            self.__col_window_bot[b_idx] = w_bot

            mid_win = win_start + win_w // 2
            mid_wy = w_top + (w_bot - w_top) // 2
            inv_wh = 1.0 / max(1.0, float(w_bot - w_top))
            mutated = biome.get('mutated', False)
            hs5 = biome['hue_shift'] * 0.5 if mutated else 0.0
            for y in range(w_top, w_bot):
                i3 = (y * stride + b_idx) * 3
                if (not small) and (bx == mid_win or y == mid_wy):
                    alb_mv[i3] = 46.0
                    alb_mv[i3 + 1] = 44.0
                    alb_mv[i3 + 2] = 58.0
                    emi_mv[i3] = 0.0
                    emi_mv[i3 + 1] = 0.0
                    emi_mv[i3 + 2] = 0.0
                else:
                    frac_y = (y - w_top) * inv_wh
                    if y == w_top:
                        glass = (128.0, 178.0, 255.0)
                    else:
                        glass = (
                            32.0 + 44.0 * frac_y,
                            68.0 + 78.0 * frac_y,
                            138.0 + 88.0 * frac_y,
                        )
                    if mutated:
                        glass = _shift_rgb_hue(glass, hs5)
                    alb_mv[i3] = 20.0
                    alb_mv[i3 + 1] = 26.0
                    alb_mv[i3 + 2] = 44.0
                    if not small and frac_y < 0.45 and _hash_float(wx * 41 + y * 19, seed + 409) < 0.14:
                        emi_mv[i3] = 225.0
                        emi_mv[i3 + 1] = 238.0
                        emi_mv[i3 + 2] = 255.0
                    else:
                        emi_mv[i3] = glass[0] * 0.78
                        emi_mv[i3 + 1] = glass[1] * 0.78
                        emi_mv[i3 + 2] = glass[2] * 0.78
        else:
            self.__fill_brick_wall(wx, cb + 1, fy, b_idx, stride, alb_mv, nx_mv, ny_mv, biome, seed)

        if not in_portal_zone and bx in (5 if not small else 3, bay_w - 2):
            if _hash_float(bay_id * 7 + bx, seed + 433) < 0.78:
                cy = cb + (5 if not small else 2) + int(_hash_float(bay_id + bx, seed + 439) * (6 if not small else 2))
                self.__props.append({
                    'kind': 'candle',
                    'wx': float(wx),
                    'y': float(min(fy - 4, cy)),
                    'col': biome['light_a'],
                    'phase': _hash_float(bay_id * 11 + bx, seed + 443) * 6.28,
                })

        self.__fill_stone_floor(wx, fy, b_idx, stride, alb_mv, nx_mv, ny_mv, biome, seed, moss_prob=0.0)
        if wx % 3 == 0:
            ft0, ft1, ft2 = biome['floor_top']
            i3 = (fy * stride + b_idx) * 3
            alb_mv[i3] = min(255.0, ft0 * 1.12)
            alb_mv[i3 + 1] = min(255.0, ft1 * 1.12)
            alb_mv[i3 + 2] = min(255.0, ft2 * 1.12)

    # ------------------------------------------------------------------
    # MAIN TICK LOOP (SIMULATION + DYNAMIC LIGHTING + RENDERING)
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        self.__update_simulation(dt)

        # Ensure rolling column buffer covers visible screen + margin
        cam_ix = int(math.floor(self.__cam_x))
        self.__generate_columns_up_to(cam_ix + self.__w + 8)

        # --- RENDER PIPELINE (all mutations write in-place into float32 buffers!) ---
        self.__render_world(cam_ix)

        canvas = self.__canvas
        canvas.clip(_F0, _F255, out=canvas)
        np.copyto(self.__frame, canvas, casting='unsafe')
        self._led_frame_player.play_frame(self.__frame)

    def __update_simulation(self, dt: float):
        w = self.__w
        biome = self.__biome
        kind = biome['kind']
        speed = self.__base_speed

        # Update arrival portal fade-out
        if self.__arrival_portal_alpha > 0.0:
            self.__arrival_portal_alpha = max(0.0, self.__arrival_portal_alpha - dt * 1.1)

        # --- HERO STATE MACHINE ---
        st = self.__hero_state
        self.__hero_state_t += dt

        if st == 'portal_warp':
            self.__warp_t += dt
            mid = self.__warp_dur * 0.48
            if not self.__warp_swapped and self.__warp_t >= mid:
                self.__warp_swapped = True
                self.__init_biome(self.__biome_idx + 1, first_boot=False)
                # Keep warp iris opening smoothly over the fresh biome!
                self.__hero_state = 'portal_warp'
                self.__hero_state_t = 0.0
                self.__warp_origin_x = self.__hero_wx - self.__cam_x
                self.__warp_origin_y = float(self.__floor_y - (4 if not self.__small else 2))
            elif self.__warp_t >= self.__warp_dur:
                self.__hero_state = 'portal_exit'
                self.__hero_state_t = 0.0
                self.__warp_t = 0.0
                self.__warp_swapped = False
            self.__update_particles_and_ambients(dt, 0.0)
            return

        cam_dx = 0.0
        if st == 'portal_exit':
            # Emerge smoothly from left arrival vortex to hero_anchor_x
            target_wx = self.__cam_x + self.__hero_anchor_x
            step = speed * 0.95 * dt
            self.__hero_wx = min(target_wx, self.__hero_wx + step)
            self.__hero_walk_phase += dt * 10.5 * self.__walk_speed_mult
            if self.__hero_wx >= target_wx - 0.15 or self.__hero_state_t > 1.1:
                self.__hero_wx = target_wx
                self.__hero_state = 'walk'
                self.__hero_state_t = 0.0

        elif st == 'portal_enter':
            # Camera holds steady framing the swirling portal; hero strides into it!
            step = speed * 1.05 * dt
            self.__hero_wx += step
            self.__hero_walk_phase += dt * 11.0 * self.__walk_speed_mult
            if self.__hero_wx >= self.__portal_wx - 0.5:
                self.__hero_state = 'portal_warp'
                self.__hero_state_t = 0.0
                self.__warp_t = 0.0
                self.__warp_swapped = False
                self.__warp_origin_x = self.__portal_wx - self.__cam_x
                self.__warp_origin_y = float(self.__floor_y - (4 if not self.__small else 2))
                self.__spawn_portal_burst(self.__portal_wx, float(self.__floor_y - 4))

        elif st == 'windup':
            # Brief heroic anticipation crouch before unleashing sword slash
            if self.__hero_state_t >= 0.11:
                self.__hero_state = 'slash'
                self.__hero_state_t = 0.0
                self.__slash_fx = {
                    'wx': self.__hero_wx + (3.2 if not self.__small else 2.0),
                    'y': self.__hero_y_smooth - (3.0 if not self.__small else 1.8),
                    'age': 0.0,
                    'dur': 0.25,
                }
                # Strike target enemy on peak slash
                ent = self.__hero_target_entity
                if ent is not None and ent.get('alive', False):
                    ent['alive'] = False
                    self.__spawn_enemy_burst(ent['wx'], ent['y'], ent['col'])
                    self.__hero_target_entity = None

        elif st == 'slash':
            if self.__hero_state_t >= 0.24:
                self.__hero_state = 'walk'
                self.__hero_state_t = 0.0

        elif st == 'chest_pause':
            if self.__hero_state_t >= 0.22:
                self.__hero_state = 'walk'
                self.__hero_state_t = 0.0

        else:  # 'walk'
            step = speed * dt
            self.__hero_wx += step
            self.__hero_walk_phase += dt * 10.5 * self.__walk_speed_mult

            # Camera tracks hero cleanly until portal comes into frame on the right
            portal_stop_cam = self.__portal_wx - max(18.0, w * 0.74)
            target_cam = min(portal_stop_cam, self.__hero_wx - self.__hero_anchor_x)
            if target_cam > self.__cam_x:
                cam_dx = target_cam - self.__cam_x
                self.__cam_x = target_cam

            # Trigger automatic hop over upcoming small floor gaps or step-ups!
            if self.__hero_hop_t < 0.0:
                ahead_wx = int(round(self.__hero_wx + 2.0))
                cur_fy = self.__floor_y_at(int(round(self.__hero_wx)))
                next_fy = self.__floor_y_at(ahead_wx)
                if self.__is_gap_at(ahead_wx) or next_fy < cur_fy:
                    self.__hero_hop_t = 0.0

            # Sunken Catacombs: tiny ankle-deep water splash on footfalls!
            if kind == 'sunken' and self.__hero_hop_t < 0.0 and random.random() < dt * 7.5:
                self.__particles.append({
                    'wx': self.__hero_wx - 0.6,
                    'y': float(self.__floor_y),
                    'vx': random.uniform(-3.5, -0.5),
                    'vy': random.uniform(-6.5, -3.2),
                    'g': 22.0,
                    'age': 0.0,
                    'life': random.uniform(0.22, 0.38),
                    'col': (165.0, 232.0, 248.0),
                    'bounce': False,
                })

            # Check for nearby dungeon denizen -> sword slash!
            slash_dist = 6.2 if not self.__small else 3.6
            for ent in self.__enemies:
                if ent['alive']:
                    dist = ent['wx'] - self.__hero_wx
                    if 1.0 <= dist <= slash_dist:
                        self.__hero_state = 'windup'
                        self.__hero_state_t = 0.0
                        self.__hero_target_entity = ent
                        break

            # Check for nearby treasure chest -> pop open with gold coin burst!
            if self.__hero_state == 'walk':
                chest_dist = 4.6 if not self.__small else 2.8
                for ch in self.__chests:
                    if not ch['opened']:
                        dist = ch['wx'] - self.__hero_wx
                        if -0.5 <= dist <= chest_dist:
                            ch['opened'] = True
                            ch['open_t'] = 0.0
                            self.__spawn_chest_coins(ch['wx'], ch['y'] - 2.0)
                            self.__hero_state = 'chest_pause'
                            self.__hero_state_t = 0.0
                            if self.__hero_hop_t < 0.0:
                                self.__hero_hop_t = 0.0  # Joyful tiny hop!
                            break

            # Check if hero has reached the end-of-biome portal approach
            if self.__hero_state == 'walk' and (self.__portal_wx - self.__hero_wx) <= max(14.0, w * 0.44):
                if self.__cam_x >= portal_stop_cam - 0.5:
                    self.__hero_state = 'portal_enter'
                    self.__hero_state_t = 0.0

        # Smooth hero ground-Y tracking & parabolic hop
        if self.__hero_hop_t >= 0.0:
            self.__hero_hop_t += dt
            if self.__hero_hop_t >= self.__hero_hop_dur:
                self.__hero_hop_t = -1.0

        ground_y = float(self.__floor_y_at(int(round(self.__hero_wx))))
        self.__hero_y_smooth += (ground_y - self.__hero_y_smooth) * min(1.0, dt * 14.0)

        # Torch sparks drifting gently backward from hero's torch
        if random.random() < dt * (7.5 if not self.__small else 3.5):
            ty = self.__current_hero_y() - (4.2 if not self.__small else 2.4)
            self.__particles.append({
                'wx': self.__hero_wx + (2.3 if not self.__small else 1.4),
                'y': ty,
                'vx': random.uniform(-4.5, -1.2),
                'vy': random.uniform(-5.5, -2.0),
                'g': -1.0,
                'age': 0.0,
                'life': random.uniform(0.28, 0.58),
                'col': random.choice([(255.0, 224.0, 110.0), (255.0, 148.0, 48.0)]),
                'bounce': False,
            })

        self.__update_particles_and_ambients(dt, cam_dx)

    def __current_hero_y(self) -> float:
        y = self.__hero_y_smooth
        if self.__hero_hop_t >= 0.0:
            u = self.__hero_hop_t / self.__hero_hop_dur
            y -= 4.0 * u * (1.0 - u) * self.__hero_hop_h
        return y

    def __update_particles_and_ambients(self, dt: float, cam_dx: float):
        w = self.__w
        biome = self.__biome
        kind = biome['kind']

        # Update slash effect
        if self.__slash_fx is not None:
            self.__slash_fx['age'] += dt
            if self.__slash_fx['age'] >= self.__slash_fx['dur']:
                self.__slash_fx = None

        # Update chests
        for ch in self.__chests:
            if ch['opened']:
                ch['open_t'] += dt

        # Update dungeon denizens (bouncing slimes, floating wisps/imps/wraiths/tomes)
        for ent in self.__enemies:
            if not ent['alive']:
                continue
            ent['phase'] += dt * (4.2 if ent['kind'] == 'slime' else 3.2)
            if ent['kind'] == 'slime':
                ent['wx'] = ent['home_wx'] + math.sin(ent['phase'] * 0.45) * ent['patrol_amp']
                bounce = abs(math.sin(ent['phase']))
                ent['y'] = ent['base_y'] - bounce * (2.6 if not self.__small else 1.3)
            else:
                ent['wx'] = ent['home_wx'] + math.sin(ent['phase'] * 0.65) * ent['patrol_amp']
                ent['y'] = ent['base_y'] + math.sin(ent['phase'] * 1.15) * (1.6 if not self.__small else 0.8)
                # Subtle trailing spark from fire-imps & arcane tomes
                if ent['kind'] in ('imp', 'tome') and random.random() < dt * 5.0:
                    self.__particles.append({
                        'wx': ent['wx'],
                        'y': ent['y'],
                        'vx': random.uniform(-2.0, 2.0),
                        'vy': random.uniform(-3.5, -1.0),
                        'g': -0.8,
                        'age': 0.0,
                        'life': random.uniform(0.25, 0.45),
                        'col': ent['col'],
                        'bounce': False,
                    })

        # Update fluttering cave bats
        for bat in self.__bats:
            bat['phase'] += dt * 13.0
            bat['wx'] += bat['vx'] * dt
            bat['y'] = bat['base_y'] + math.sin(bat['phase'] * 0.28) * 1.3
            if bat['wx'] < self.__cam_x - 8.0:
                bat['wx'] = self.__cam_x + w + random.uniform(10.0, 36.0)
                bat['base_y'] = float(self.__ceil_base + random.uniform(1.5, 4.2 if not self.__small else 2.2))

        # Magma Forge rising fire sparks + lava bubble pops
        if kind == 'magma' and random.random() < dt * (11.0 if not self.__small else 4.0):
            sx = self.__cam_x + random.uniform(2.0, float(w - 2))
            if self.__col_is_lava[int(sx) % self.__buf_w]:
                self.__particles.append({
                    'wx': sx,
                    'y': float(self.__lava_y),
                    'vx': random.uniform(-2.2, 2.2),
                    'vy': random.uniform(-11.5, -5.5),
                    'g': 5.0,
                    'age': 0.0,
                    'life': random.uniform(0.45, 0.95),
                    'col': random.choice([biome['accent'], biome.get('accent_b', (255.0, 230.0, 110.0))]),
                    'bounce': False,
                })

        # Swirling portal orbiting motes when portal is on screen
        if abs(self.__portal_wx - (self.__cam_x + w * 0.5)) < w * 0.8 and random.random() < dt * 10.0:
            ang = random.uniform(0.0, 2.0 * math.pi)
            rad = random.uniform(2.2, 4.8 if not self.__small else 2.6)
            self.__particles.append({
                'wx': self.__portal_wx + math.cos(ang) * rad * 0.65,
                'y': float(self.__floor_y - (5 if not self.__small else 3)) + math.sin(ang) * rad,
                'vx': -math.sin(ang) * 4.5,
                'vy': math.cos(ang) * 4.5,
                'g': 0.0,
                'age': 0.0,
                'life': random.uniform(0.32, 0.58),
                'col': biome['portal_a'] if random.random() < 0.5 else biome['portal_b'],
                'bounce': False,
            })

        # Update active particles (coins, slash sparkles, sparks, splashes)
        alive_p: list[dict[str, Any]] = []
        floor_f = float(self.__floor_y)
        for p in self.__particles:
            p['age'] += dt
            if p['age'] >= p['life']:
                continue
            p['wx'] += p['vx'] * dt
            p['vy'] += p['g'] * dt
            p['y'] += p['vy'] * dt
            if p['bounce'] and p['y'] >= floor_f:
                p['y'] = floor_f
                p['vy'] = -abs(p['vy']) * 0.42
                p['vx'] *= 0.72
            alive_p.append(p)
        if len(alive_p) > 80:
            alive_p = alive_p[-80:]
        self.__particles = alive_p

        # Update ambient screen-space floating motes (parallax scroll)
        wf = float(w)
        cdx55 = cam_dx * 0.55
        cb_f = float(self.__ceil_base)
        cb_p1 = cb_f + 1.0
        fl_m1 = float(self.__floor_y - 1)
        for m in self.__motes:
            m[0] = (m[0] + m[2] * dt - cdx55) % wf
            ny_m = m[1] + m[3] * dt
            if ny_m < cb_f:
                ny_m = fl_m1
            elif ny_m > fl_m1:
                ny_m = cb_p1
            m[1] = ny_m

        # Prune off-screen world props, chests, and defeated enemies behind camera -> O(1) memory!
        prune_x = self.__cam_x - 24.0
        if self.__props and self.__props[0]['wx'] < prune_x:
            self.__props = [pr for pr in self.__props if pr['wx'] >= prune_x]
        if self.__chests and self.__chests[0]['wx'] < prune_x:
            self.__chests = [ch for ch in self.__chests if ch['wx'] >= prune_x]
        if self.__enemies and self.__enemies[0]['wx'] < prune_x:
            self.__enemies = [en for en in self.__enemies if en['wx'] >= prune_x]

    def __spawn_chest_coins(self, wx: float, y: float):
        """Fountain sparkling gold coins & gems out of an opened treasure chest."""
        count = 13 if not self.__small else 6
        for i in range(count):
            ang = -math.pi * 0.5 + random.uniform(-0.72, 0.72)
            spd = random.uniform(16.0, 26.0) * (self.__h / 32.0)
            col = (255.0, 232.0, 64.0) if i % 4 != 0 else random.choice([
                (255.0, 252.0, 195.0),
                (82.0, 255.0, 215.0),
                (255.0, 88.0, 122.0),
            ])
            self.__particles.append({
                'wx': wx + random.uniform(-1.0, 1.0),
                'y': y,
                'vx': math.cos(ang) * spd,
                'vy': math.sin(ang) * spd,
                'g': 42.0 * (self.__h / 32.0),
                'age': 0.0,
                'life': random.uniform(0.75, 1.25),
                'col': col,
                'bounce': True,
                'crisp': True,
            })

    def __spawn_enemy_burst(self, wx: float, y: float, col: tuple[float, float, float]):
        """Burst defeated dungeon monster into sparkling magical motes."""
        count = 13 if not self.__small else 7
        for i in range(count):
            ang = (i / float(count)) * 2.0 * math.pi + random.uniform(-0.2, 0.2)
            spd = random.uniform(6.0, 16.0) * (self.__h / 32.0)
            p_col = (235.0, 252.0, 255.0) if i % 3 == 0 else col
            self.__particles.append({
                'wx': wx,
                'y': y - 1.5,
                'vx': math.cos(ang) * spd,
                'vy': math.sin(ang) * spd - 3.5,
                'g': 16.0,
                'age': 0.0,
                'life': random.uniform(0.35, 0.65),
                'col': p_col,
                'bounce': False,
            })

    def __spawn_portal_burst(self, wx: float, y: float):
        count = 14 if not self.__small else 7
        for i in range(count):
            ang = (i / float(count)) * 2.0 * math.pi
            spd = random.uniform(8.0, 17.0)
            self.__particles.append({
                'wx': wx,
                'y': y,
                'vx': math.cos(ang) * spd,
                'vy': math.sin(ang) * spd,
                'g': 0.0,
                'age': 0.0,
                'life': random.uniform(0.35, 0.65),
                'col': self.__biome['portal_a'] if i % 2 == 0 else (255.0, 250.0, 225.0),
                'bounce': False,
            })

    # ------------------------------------------------------------------
    # REAL-TIME VECTORIZED DYNAMIC LIGHTING & COMPOSITING PIPELINE
    # ------------------------------------------------------------------

    def __build_static_light_patch(
        self, lx_w: float, ly: float, rad: float, use_normal: bool
    ) -> tuple[int, int, int, int, np.ndarray] | None:
        """Precompute tight world-space attenuation (+ normal-map) patch for a stationary light."""
        r2 = rad * rad
        if r2 <= 1.35:
            return (0, 0, 0, 0, np.empty((0, 0), dtype=np.float32))
        reff = math.sqrt(r2 - 1.35)
        wx0 = max(0, int(math.floor(lx_w - reff)) + 1)
        wx1 = int(math.ceil(lx_w + reff))
        y0 = max(0, int(math.floor(ly - reff)) + 1)
        y1 = min(self.__h, int(math.ceil(ly + reff)))
        if wx0 >= wx1 or y0 >= y1:
            return (0, 0, 0, 0, np.empty((0, 0), dtype=np.float32))
        bw = wx1 - wx0
        if use_normal:
            if (
                wx1 - 1 > self.__generated_to_wx
                or (self.__generated_to_wx - wx0) >= self.__buf_w
                or bw > self.__w
            ):
                return None
        dx = (np.arange(wx0, wx1, dtype=np.float32) - np.float32(lx_w))[np.newaxis, :]
        dy = (self.__gy1[y0:y1] - np.float32(ly))[:, np.newaxis]
        d2 = dx * dx + dy * dy + _F135
        u = np.maximum(_F0, _F1 - d2 * np.float32(1.0 / r2))
        att = u * u
        if use_normal:
            b0 = wx0 % self.__buf_w
            nx_s = self.__bg_nx[y0:y1, b0 : b0 + bw]
            ny_s = self.__bg_ny[y0:y1, b0 : b0 + bw]
            ndotl = ((-dx * nx_s - dy * ny_s) / np.sqrt(d2)).clip(_FM035, _F1)
            att *= _F078 + _F044 * ndotl
        return (y0, y1, wx0, wx1, att.astype(np.float32))

    def __render_world(self, cam_ix: int):
        w = self.__w
        h = self.__h
        now = self.__time
        biome = self.__biome
        kind = biome['kind']
        start = cam_ix % self.__buf_w
        end = start + w

        # 1. Zero-allocation slice copy of scrolling architecture + direct views for normals!
        self.__albedo[:] = self.__bg_albedo[:, start:end, :]
        self.__emissive[:] = self.__bg_emissive[:, start:end, :]
        nx_view = self.__bg_nx[:, start:end]
        ny_view = self.__bg_ny[:, start:end]

        # 2 & 3. Ambient init + animated environmental layers
        light_dirty = False
        if kind == 'magma':
            self.__light[:] = self.__amb_arr
            self.__render_magma_lava_and_underglow(start, end, cam_ix, now, ny_view)
            light_dirty = True
        elif kind == 'library':
            self.__light[:] = self.__amb_arr
            self.__render_library_moonlight_shafts(start, end, cam_ix, now)
            light_dirty = True
        elif kind == 'sunken':
            self.__light[:] = self.__amb_arr
            light_dirty = True
        if kind in ('crystal', 'sunken'):
            self.__render_waterfalls(start, end, cam_ix, now)

        # 4. Collect stationary (cached) & dynamic real-time point lights!
        stat_items: list[tuple[tuple[int, int, int, int, np.ndarray], float, float, float]] = []
        dyn_lights: list[tuple[float, float, float, float, float, float, bool]] = []
        small = self.__small
        sin = math.sin

        # Hero's flickering golden torch (with normal-mapped 3D brick relief!)
        hero_sx = self.__hero_wx - cam_ix
        hero_sy = self.__current_hero_y()
        torch_sx = hero_sx + (3.2 if not small else 1.8)
        torch_sy = hero_sy - (4.4 if not small else 2.6)
        flicker = (
            1.0
            + 0.08 * sin(now * 17.3)
            + 0.05 * sin(now * 29.7 + 1.4)
            + 0.03 * sin(now * 47.1)
        )
        torch_rad = (20.5 if not small else 11.5) * (0.96 + 0.04 * flicker)
        if self.__hero_state != 'portal_warp' or self.__warp_t < self.__warp_dur * 0.48:
            dyn_lights.append((
                torch_sx,
                torch_sy,
                1.74 * flicker,
                1.10 * flicker,
                0.42 * flicker,
                torch_rad,
                True,  # Normal-mapped!
            ))

        # Local biome lights (sconces, crystals, blue lanterns, floating candles, furnace grates)
        w_p14 = w + 14.0
        for pr in self.__props:
            pwx = pr['wx']
            psx = pwx - cam_ix
            if psx < -14.0 or psx > w_p14:
                continue
            pkind = pr['kind']
            ph = pr['phase']
            lc = pr['col']
            if pkind == 'sconce':
                fl = 0.88 + 0.14 * sin(now * 14.0 + ph) + 0.06 * sin(now * 27.0 + ph * 2.0)
                rad = 14.0 if not small else 8.0
                pt = pr.get('_patch')
                if pt is None:
                    pt = self.__build_static_light_patch(pwx, pr['y'], rad, True)
                    if pt is not None:
                        pr['_patch'] = pt
                if pt is not None:
                    stat_items.append((pt, lc[0] * fl, lc[1] * fl, lc[2] * fl))
                else:
                    dyn_lights.append((psx, pr['y'], lc[0] * fl, lc[1] * fl, lc[2] * fl, rad, True))
                self.__draw_flame(psx, pr['y'], now, ph, (255.0, 178.0, 58.0))
            elif pkind == 'crystal':
                pulse = (0.84 + 0.22 * sin(now * 2.8 + ph)) * 0.92
                rad = 11.2 if not small else 6.8
                pt = pr.get('_patch')
                if pt is None:
                    pt = self.__build_static_light_patch(pwx, pr['y'], rad, True)
                    if pt is not None:
                        pr['_patch'] = pt
                if pt is not None:
                    stat_items.append((pt, lc[0] * pulse, lc[1] * pulse, lc[2] * pulse))
                else:
                    dyn_lights.append((psx, pr['y'], lc[0] * pulse, lc[1] * pulse, lc[2] * pulse, rad, True))
            elif pkind == 'lantern':
                sway = sin(now * 2.2 + ph) * 0.6
                pulse = 0.90 + 0.12 * sin(now * 5.2 + ph)
                dyn_lights.append((psx + sway, pr['y'], lc[0] * pulse, lc[1] * pulse, lc[2] * pulse, 15.0 if not small else 8.5, True))
                self.__draw_lantern_sprite(psx + sway, pr['y'], lc)
            elif pkind == 'candle':
                bob = sin(now * 2.4 + ph) * (1.2 if not small else 0.5)
                fl = 0.90 + 0.10 * sin(now * 12.0 + ph)
                cy = pr['y'] + bob
                dyn_lights.append((psx, cy - 1.0, lc[0] * fl, lc[1] * fl, lc[2] * fl, 11.5 if not small else 6.5, False))
                self.__draw_floating_candle(psx, cy, now, ph)
            elif pkind == 'forge_grate':
                fl = (0.82 + 0.20 * sin(now * 5.5 + ph)) * 0.65
                pt = pr.get('_patch')
                if pt is None:
                    pt = self.__build_static_light_patch(pwx, pr['y'], 11.0, False)
                    if pt is not None:
                        pr['_patch'] = pt
                if pt is not None:
                    stat_items.append((pt, lc[0] * fl, lc[1] * fl, lc[2] * fl))
                else:
                    dyn_lights.append((psx, pr['y'], lc[0] * fl, lc[1] * fl, lc[2] * fl, 11.0, False))

        # Chest golden light glow (bright burst when opened!)
        w_p8 = w + 8.0
        for ch in self.__chests:
            cwx = ch['wx']
            csx = cwx - cam_ix
            if -8.0 <= csx <= w_p8:
                if ch['opened']:
                    burst = max(0.28, 1.35 * math.exp(-ch['open_t'] * 1.4))
                    rad = 12.0 if not small else 7.0
                    pt = ch.get('_patch_o')
                    if pt is None:
                        pt = self.__build_static_light_patch(cwx, ch['y'] - 2.0, rad, False)
                        if pt is not None:
                            ch['_patch_o'] = pt
                    if pt is not None:
                        stat_items.append((pt, 1.35 * burst, 1.05 * burst, 0.30 * burst))
                    else:
                        dyn_lights.append((csx, ch['y'] - 2.0, 1.35 * burst, 1.05 * burst, 0.30 * burst, rad, False))
                else:
                    s_gl = sin(now * 3.0 + ch['glint_phase'])
                    glint = 0.25 + (0.15 * s_gl if s_gl > 0.0 else 0.0)
                    pt = ch.get('_patch_c')
                    if pt is None:
                        pt = self.__build_static_light_patch(cwx, ch['y'] - 1.5, 6.5, False)
                        if pt is not None:
                            ch['_patch_c'] = pt
                    if pt is not None:
                        stat_items.append((pt, 0.85 * glint, 0.65 * glint, 0.18 * glint))
                    else:
                        dyn_lights.append((csx, ch['y'] - 1.5, 0.85 * glint, 0.65 * glint, 0.18 * glint, 6.5, False))

        # Living dungeon enemy bioluminescent aura
        w_p10 = w + 10.0
        for ent in self.__enemies:
            if not ent['alive']:
                continue
            esx = ent['wx'] - cam_ix
            if -10.0 <= esx <= w_p10:
                eg = ent['glow']
                pulse = 0.85 + 0.18 * sin(now * 5.5 + ent['phase'])
                dyn_lights.append((esx, ent['y'] - 1.5, eg[0] * pulse, eg[1] * pulse, eg[2] * pulse, 9.5 if not small else 5.5, False))

        # Brief bright silver-cyan flash during sword-slash!
        if self.__slash_fx is not None:
            sfx = self.__slash_fx
            f = 1.0 - sfx['age'] / sfx['dur']
            ssx = sfx['wx'] - cam_ix
            dyn_lights.append((ssx, sfx['y'], 0.85 * f, 1.45 * f, 1.65 * f, 14.0 if not small else 8.0, False))

        # Swirling warp portal intense radial glow!
        portal_sx = self.__portal_wx - cam_ix
        portal_cy = float(self.__floor_y - (5 if not small else 3))
        if -14.0 <= portal_sx <= w_p14:
            pp = (0.88 + 0.16 * sin(now * 6.5)) / 145.0
            pa = biome['portal_a']
            pb = biome['portal_b']
            mix = 0.5 + 0.5 * sin(now * 3.2)
            om = 1.0 - mix
            plr = (pa[0] * mix + pb[0] * om) * pp
            plg = (pa[1] * mix + pb[1] * om) * pp
            plb = (pa[2] * mix + pb[2] * om) * pp
            prad = 18.0 if not small else 10.0
            pt = self.__portal_patch
            if pt is None:
                pt = self.__build_static_light_patch(self.__portal_wx, portal_cy, prad, True)
                if pt is not None:
                    self.__portal_patch = pt
            if pt is not None:
                stat_items.append((pt, plr, plg, plb))
            else:
                dyn_lights.append((portal_sx, portal_cy, plr, plg, plb, prad, True))

        # Arrival portal fading glow on biome entry
        if self.__arrival_portal_alpha > 0.04:
            asx = self.__arrival_portal_wx - cam_ix
            aa = self.__arrival_portal_alpha
            pa = biome['portal_a']
            k_aa = aa / 170.0
            dyn_lights.append((asx, portal_cy, pa[0] * k_aa, pa[1] * k_aa, pa[2] * k_aa, 13.0 * aa + 4.0, False))

        # Accumulate cached stationary + dynamic lights in ONE batched matmul!
        n_stat = len(stat_items)
        n_dyn = len(dyn_lights)
        n_all = n_stat + n_dyn
        if n_all > 0:
            if n_all > self.__max_lights:
                self.__alloc_light_batch(n_all + 8)
            b_rgb_mv = self.__b_rgb_mv
            b_att = self.__b_att

            if n_stat > 0:
                stat_key = (self.__biome_idx, cam_ix, tuple(id(it[0]) for it in stat_items))
                if stat_key != self.__stat_key:
                    self.__stat_key = stat_key
                    b_att[:n_stat].fill(_F0)
                    for i, (pt, _, _, _) in enumerate(stat_items):
                        y0, y1, wx0, wx1, patch = pt
                        if y0 >= y1:
                            continue
                        sx0 = wx0 - cam_ix
                        sx1 = wx1 - cam_ix
                        px0 = 0
                        if sx0 < 0:
                            px0 = -sx0
                            sx0 = 0
                        px1 = wx1 - wx0
                        if sx1 > w:
                            px1 -= (sx1 - w)
                            sx1 = w
                        if sx0 < sx1:
                            b_att[i, y0:y1, sx0:sx1] = patch[:, px0:px1]
                for i, (_, lr, lg, lb) in enumerate(stat_items):
                    i3 = i * 3
                    b_rgb_mv[i3] = lr
                    b_rgb_mv[i3 + 1] = lg
                    b_rgb_mv[i3 + 2] = lb

            if n_dyn > 0:
                b_lx_mv = self.__b_lx_mv
                b_ly_mv = self.__b_ly_mv
                b_minvr2_mv = self.__b_minvr2_mv
                b_nscale_mv = self.__b_nscale_mv

                idx_n = 0
                idx_p = n_dyn - 1
                for lx, ly, lr, lg, lb, rad, use_normal in dyn_lights:
                    if use_normal:
                        i = idx_n
                        idx_n += 1
                        b_nscale_mv[i] = -0.44 / rad
                    else:
                        i = idx_p
                        idx_p -= 1
                    b_lx_mv[i] = lx
                    b_ly_mv[i] = ly
                    b_minvr2_mv[i] = -1.0 / (rad * rad)
                    i3 = (n_stat + i) * 3
                    b_rgb_mv[i3] = lr
                    b_rgb_mv[i3 + 1] = lg
                    b_rgb_mv[i3 + 2] = lb

                n_norm = idx_n
                dx = self.__b_dx[:n_dyn]
                dy = self.__b_dy[:n_dyn]
                dx2 = self.__b_dx2[:n_dyn]
                dy2 = self.__b_dy2[:n_dyn]
                u = self.__b_u[:n_dyn]
                att_dyn = b_att[n_stat:n_all]
                minvr2 = self.__b_minvr2[:n_dyn]

                np.subtract(self.__gx3, self.__b_lx[:n_dyn], out=dx)
                np.subtract(self.__gy3, self.__b_ly[:n_dyn], out=dy)
                np.multiply(dx, dx, out=dx2)
                dx2 *= minvr2
                np.multiply(dy, dy, out=dy2)
                dy2 += _F135
                dy2 *= minvr2
                dy2 += _F1
                np.add(dy2, dx2, out=u)
                np.maximum(u, _F0, out=u)
                np.multiply(u, u, out=att_dyn)

                if n_norm > 0:
                    t1 = self.__b_t1[:n_norm]
                    t2 = self.__b_t2[:n_norm]
                    ns = self.__b_nscale[:n_norm]
                    dxn = dx[:n_norm]
                    dyn = dy[:n_norm]
                    dxn *= ns
                    dyn *= ns
                    np.multiply(dxn, nx_view[np.newaxis, :, :], out=t1)
                    np.multiply(dyn, ny_view[np.newaxis, :, :], out=t2)
                    t1 += t2
                    np.subtract(_F1, u[:n_norm], out=t2)
                    np.sqrt(t2, out=t2)
                    t1 /= t2
                    t1.clip(_FM154, _F044, out=t1)
                    t1 += _F078
                    att_dyn[:n_norm] *= t1

            np.matmul(b_att[:n_all].reshape(n_all, h * w).T, self.__b_rgb[:n_all], out=self.__b_out)
            if light_dirty:
                self.__light += self.__b_out.reshape(h, w, 3)
            else:
                np.add(self.__b_out.reshape(h, w, 3), self.__amb_arr, out=self.__light)
        elif not light_dirty:
            self.__light[:] = self.__amb_arr

        # 5. Draw lit world entities into albedo (before lighting multiply)
        self.__render_chests(cam_ix, now)
        self.__render_bats(cam_ix)
        self.__render_enemies(cam_ix, now)

        # 6. Combine Albedo * Dynamic Light + Emissive into self.__canvas (in-place float32!)
        canvas = self.__canvas
        tmp3 = self.__tmp3
        np.multiply(self.__albedo, self.__light, out=canvas)
        canvas += self.__emissive
        # Soft-knee highlight rolloff: 1 + max(0, x - 195) * 0.0022 == max(1.0, 0.571 + 0.0022 * x)
        np.multiply(canvas, _F0022, out=tmp3)
        tmp3 += _F0571
        np.maximum(tmp3, _F1, out=tmp3)
        canvas /= tmp3

        # 7. Crisp foreground hero & emissive VFX (portals, sword slash arc, coins, sparkles, motes)
        if self.__arrival_portal_alpha > 0.04:
            self.__render_portal_vortex(self.__arrival_portal_wx - cam_ix, portal_cy, now, self.__arrival_portal_alpha)
        if -8.0 <= portal_sx <= w_p8:
            self.__render_portal_vortex(portal_sx, portal_cy, now, 1.0)

        if self.__hero_state != 'portal_warp' or self.__warp_t < self.__warp_dur * 0.48:
            self.__render_hero(hero_sx, hero_sy, now)

        self.__render_slash_fx(cam_ix)
        self.__render_particles(cam_ix)
        self.__render_motes(now)

        # 8. Real-time rippled water reflection in Sunken Flooded Catacombs (bottom 4-5 rows!)
        if kind == 'sunken':
            self.__render_sunken_water_reflection(now, cam_ix)

        # 9. Luminous expanding iris / flash during biome portal warp transition!
        if self.__hero_state == 'portal_warp':
            self.__render_portal_warp_overlay()

    # ------------------------------------------------------------------
    # SPECIAL BIOME EFFECTS (LAVA, MOONLIGHT, WATERFALLS, WATER REFLECTION)
    # ------------------------------------------------------------------

    def __render_magma_lava_and_underglow(
        self, start: int, end: int, cam_ix: int, now: float, ny_view: np.ndarray
    ):
        ckey = (self.__biome_idx, cam_ix)
        if ckey != self.__lava_cache_key:
            self.__lava_cache_key = ckey
            lava_cols = self.__col_is_lava[start:end]
            has_any = bool(np.any(lava_cols))
            self.__lava_has_any = has_any
            if has_any:
                np.not_equal(lava_cols, 0, out=self.__lava_mask3[0, :, 0])
                np.copyto(self.__lava_cols_f, lava_cols)
                glow_x = np.convolve(self.__lava_cols_f, self.__lava_kernel, mode='same')
                ub = self.__s2d_a
                np.maximum(ny_view, _F0, out=ub)
                ub *= _F055
                ub += _F075
                np.multiply(self.__lava_vert, glow_x[np.newaxis, :], out=self.__lava_base_ug)
                self.__lava_base_ug *= ub
        if not self.__lava_has_any:
            return

        h = self.__h
        lava_y = self.__lava_y
        w1 = self.__lava_w1
        w2 = self.__lava_w2

        # Animated bubbling convective magma surface using precomputed phase grids
        np.add(self.__lava_phase1, np.float32(cam_ix * 0.36 + now * 2.6), out=w1)
        np.sin(w1, out=w1)
        w1 *= _F032

        np.add(self.__lava_phase2, np.float32(cam_ix * 0.72 - now * 3.8), out=w2)
        np.cos(w2, out=w2)
        w2 *= _F024

        w1 += w2
        w1 += _F05
        w1.clip(_F0, _F1, out=w1)
        w1[0, :] += _F025
        np.minimum(w1, _F1, out=w1)

        low = self.__lava_low
        high = self.__lava_high
        np.multiply(w1, _F2, out=low)
        np.minimum(low, _F1, out=low)
        np.subtract(w1, _F052, out=high)
        high *= _F22
        high.clip(_F0, _F1, out=high)

        # Blend dark crust -> molten orange -> white-gold veins (per-channel, zero float32 boxing!)
        lrgb = self.__lava_rgb
        d0, d1, d2 = self.__lava_c_dark_t
        m0, m1, m2 = self.__lava_c_dmd_t
        h0, h1, h2 = self.__lava_c_hot_t
        np.multiply(low, m0, out=w1); w1 += d0
        np.subtract(h0, w1, out=w2); w2 *= high; w1 += w2
        lrgb[:, :, 0] = w1
        np.multiply(low, m1, out=w1); w1 += d1
        np.subtract(h1, w1, out=w2); w2 *= high; w1 += w2
        lrgb[:, :, 1] = w1
        np.multiply(low, m2, out=w1); w1 += d2
        np.subtract(h2, w1, out=w2); w2 *= high; w1 += w2
        lrgb[:, :, 2] = w1
        np.copyto(self.__emissive[lava_y:h], lrgb, where=self.__lava_mask3)

        # Shimmering upward crimson-orange underglow from cached cam_ix geometry!
        shim = self.__lava_shim
        np.add(self.__lava_phase_shim, np.float32(cam_ix * 0.25 + now * 4.4), out=shim)
        np.sin(shim, out=shim)
        shim *= _F014
        shim += _F086

        g2d = self.__s2d_b
        tmp = self.__s2d_c
        np.multiply(self.__lava_base_ug, shim[np.newaxis, :], out=g2d)
        la0, la1, la2 = self.__lava_la_t
        lb = self.__light
        np.multiply(g2d, la0, out=tmp); lb[:, :, 0] += tmp
        np.multiply(g2d, la1, out=tmp); lb[:, :, 1] += tmp
        np.multiply(g2d, la2, out=tmp); lb[:, :, 2] += tmp

    def __render_library_moonlight_shafts(self, start: int, end: int, cam_ix: int, now: float):
        ckey = (self.__biome_idx, cam_ix)
        w = self.__w
        ly0 = self.__lib_y0
        ly1 = self.__lib_y1
        lh = self.__lib_h
        if ckey != self.__lib_cache_key:
            self.__lib_cache_key = ckey
            wt_mv = self.__col_window_top_mv
            spans: list[tuple[int, int, int]] = []
            in_span = False
            s0 = 0
            min_wt = 9999
            for x in range(w):
                v = wt_mv[start + x]
                if v >= 0:
                    if not in_span:
                        in_span = True
                        s0 = x
                        min_wt = v
                    elif v < min_wt:
                        min_wt = v
                elif in_span:
                    in_span = False
                    spans.append((s0, x - 1, min_wt))
            if in_span:
                spans.append((s0, w - 1, min_wt))

            n_sp = len(spans)
            self.__lib_n_spans = n_sp
            if n_sp > 0:
                if n_sp > self.__lib_max_spans:
                    self.__lib_max_spans = n_sp + 4
                    self.__lib_masks = np.empty((self.__lib_max_spans, lh * w), dtype=np.float32)
                    self.__lib_shim = np.empty(self.__lib_max_spans, dtype=np.float32)
                    self.__lib_shim_mv = memoryview(self.__lib_shim)
                fy = float(self.__floor_y)
                gx1 = self.__gx1
                gy1 = self.__gy1
                cxs: list[float] = []
                masks3 = self.__lib_masks[:n_sp].reshape(n_sp, lh, w)
                masks3.fill(_F0)
                for k, (x0, x1, wt) in enumerate(spans):
                    cx = 0.5 * (x0 + x1)
                    cxs.append(cx)
                    y0 = ly0 if wt < ly0 else wt
                    if y0 >= ly1:
                        continue
                    half_w = max(1.2, 0.5 * (x1 - x0 + 1))
                    max_dy = float((ly1 - 1) - wt)
                    max_hw = half_w + max_dy * 0.08
                    bx0 = max(0, int(math.floor(cx - max_dy * 0.34 - max_hw)))
                    bx1 = min(w, int(math.ceil(cx + max_hw)) + 1)
                    if bx0 >= bx1:
                        continue
                    bh = ly1 - y0
                    bw = bx1 - bx0
                    dy1 = gy1[y0:ly1] - np.float32(wt)
                    shift_x = np.float32(cx) - dy1 * _F034
                    inv_hw = _F1 / (np.float32(half_w) + dy1 * _F008)
                    inv_span_y = np.float32(1.0 / max(1.0, fy - wt))
                    vert = _F045 + _F055 * np.minimum(_F1, dy1 * inv_span_y)
                    t1 = self.__s2d_b[:bh, :bw]
                    np.subtract(gx1[np.newaxis, bx0:bx1], shift_x[:, np.newaxis], out=t1)
                    t1 *= inv_hw[:, np.newaxis]
                    t1 *= t1
                    np.subtract(_F1, t1, out=t1)
                    np.maximum(t1, _F0, out=t1)
                    t1 *= vert[:, np.newaxis]
                    masks3[k, y0 - ly0 : lh, bx0:bx1] = t1
                self.__lib_cxs = cxs

        n_sp = self.__lib_n_spans
        if n_sp == 0:
            return

        shim_mv = self.__lib_shim_mv
        sin = math.sin
        t16 = now * 1.6
        for k, cx in enumerate(self.__lib_cxs):
            shim_mv[k] = 0.90 + 0.10 * sin(t16 + cx * 0.2)

        beam = self.__s2d_a[:lh, :]
        np.matmul(self.__lib_shim[:n_sp], self.__lib_masks[:n_sp], out=beam.ravel())
        np.minimum(beam, _F125, out=beam)

        tmp = self.__s2d_b[:lh, :]
        lr0, lr1, lr2 = self.__lib_light_t
        lb = self.__light[ly0:ly1]
        np.multiply(beam, lr0, out=tmp); lb[:, :, 0] += tmp
        np.multiply(beam, lr1, out=tmp); lb[:, :, 1] += tmp
        np.multiply(beam, lr2, out=tmp); lb[:, :, 2] += tmp
        emi = self.__emissive[ly0:ly1]
        np.multiply(beam, _F26, out=tmp); emi[:, :, 0] += tmp
        np.multiply(beam, _F44, out=tmp); emi[:, :, 1] += tmp
        np.multiply(beam, _F74, out=tmp); emi[:, :, 2] += tmp

    def __render_waterfalls(self, start: int, end: int, cam_ix: int, now: float):
        ckey = (self.__biome_idx, cam_ix)
        if ckey != self.__wf_cache_key:
            self.__wf_cache_key = ckey
            has_mv = self.__col_has_waterfall_mv
            top_mv = self.__col_wf_top_mv
            w = self.__w
            h = self.__h
            fy = self.__floor_y
            y_end = min(h, fy + 1)
            y_stream_end = min(h, fy - 1)
            xs: list[int] = []
            tops: list[int] = []
            edges: list[float] = []
            foam_entries: list[tuple[int, float, int, int]] = []
            prev_wf = 0
            for x in range(w):
                cur_wf = has_mv[start + x]
                if not cur_wf:
                    prev_wf = 0
                    continue
                ea = 0.48 if prev_wf else 0.78
                prev_wf = 1
                ty = top_mv[start + x]
                if ty < 0:
                    ty = 0
                if ty < y_stream_end:
                    xs.append(x)
                    tops.append(ty)
                    edges.append(ea)
                fy0 = max(ty, fy - 1)
                if fy0 < y_end:
                    foam_entries.append((x, x * 3.1, fy0, y_end))

            if not xs and not foam_entries:
                self.__wf_cache_data = None
            else:
                stream_data = None
                if xs:
                    y0 = min(tops)
                    nrows = y_stream_end - y0
                    ncols = len(xs)
                    xs_f = np.array(xs, dtype=np.float32)[np.newaxis, :]
                    ys_f = self.__gy1[y0:y_stream_end, np.newaxis]
                    p1 = (ys_f * np.float32(1.25) + xs_f * np.float32(2.1)).astype(np.float32)
                    p2 = (ys_f * np.float32(0.85) + xs_f * np.float32(3.7)).astype(np.float32)
                    edge = np.zeros((nrows, ncols), dtype=np.float32)
                    for j in range(ncols):
                        edge[tops[j] - y0 :, j] = edges[j]
                    # Group into contiguous column runs so writes avoid fancy-index copies!
                    runs: list[tuple[int, int, int, int]] = []
                    r_start = 0
                    for j in range(1, ncols):
                        if xs[j] != xs[j - 1] + 1:
                            runs.append((xs[r_start], xs[j - 1] + 1, r_start, j))
                            r_start = j
                    runs.append((xs[r_start], xs[ncols - 1] + 1, r_start, ncols))
                    stream_data = (
                        runs,
                        y0,
                        y_stream_end,
                        p1,
                        p2,
                        edge,
                        np.empty((nrows, ncols), dtype=np.float32),
                        np.empty((nrows, ncols), dtype=np.float32),
                        np.empty((nrows, ncols), dtype=np.float32),
                        np.empty((nrows, ncols, 3), dtype=np.float32),
                    )
                self.__wf_cache_data = (stream_data, foam_entries)

        data = self.__wf_cache_data
        if data is None:
            return

        stream_data, foam_entries = data
        if stream_data is not None:
            runs, y0, y_stream_end, p1, p2, edge, w_flow, w_drop, w_glow, w_rgb = stream_data
            np.subtract(p1, np.float32(now * 17.0), out=w_flow)
            np.sin(w_flow, out=w_flow)
            w_flow *= _F05
            w_flow += _F05

            np.subtract(p2, np.float32(now * 22.0), out=w_drop)
            np.sin(w_drop, out=w_drop)
            np.maximum(w_drop, _F0, out=w_drop)
            np.multiply(w_drop, w_drop, out=w_glow)
            w_drop *= w_glow

            w_flow *= _F044
            w_flow += _F024
            np.multiply(w_drop, _F048, out=w_glow)
            w_glow += w_flow
            w_glow *= edge

            b0, b1, b2 = self.__wf_base_t
            d0, d1, d2 = self.__wf_drop_t
            np.multiply(w_drop, d0, out=w_flow); w_flow += b0; w_flow *= w_glow
            w_rgb[:, :, 0] = w_flow
            np.multiply(w_drop, d1, out=w_flow); w_flow += b1; w_flow *= w_glow
            w_rgb[:, :, 1] = w_flow
            np.multiply(w_drop, d2, out=w_flow); w_flow += b2; w_flow *= w_glow
            w_rgb[:, :, 2] = w_flow
            emi = self.__emissive
            for x0, x1, c0, c1 in runs:
                emi[y0:y_stream_end, x0:x1, :] += w_rgb[:, c0:c1, :]

        if foam_entries:
            emv = self.__emissive_mv
            w = self.__w
            sin = math.sin
            t19 = now * 19.0
            for x, x31, fy0, y_end in foam_entries:
                foam = 0.72 + 0.28 * sin(t19 + x31)
                f0 = 135.0 * foam
                f1 = 218.0 * foam
                f2 = 242.0 * foam
                for y in range(fy0, y_end):
                    idx = (y * w + x) * 3
                    emv[idx] += f0
                    emv[idx + 1] += f1
                    emv[idx + 2] += f2

    def __render_sunken_water_reflection(self, now: float, cam_ix: int):
        """Real-time rippled water reflection along bottom 4-5 rows in Sunken Catacombs!"""
        wy = self.__water_y
        if self.__water_h <= 0 or wy <= 1:
            return
        h, w = self.__h, self.__w

        rip = self.__w_rip
        np.add(self.__w_phase_rip, np.float32(cam_ix * 0.34 + now * 4.2), out=rip)
        np.sin(rip, out=rip)
        rip *= self.__w_rip_amp
        np.rint(rip, out=rip)

        src_x = self.__w_src_x
        np.copyto(src_x, rip, casting='unsafe')
        src_x += self.__w_x_base
        src_x.clip(0, w - 1, out=src_x)

        ref = self.__w_ref
        ref[:] = self.__canvas[self.__w_src_y, src_x, :]

        shim = self.__w_shim
        np.add(self.__w_phase_shim, np.float32(cam_ix * 0.55 + now * 6.5), out=shim)
        np.sin(shim, out=shim)
        shim *= _F022
        shim += _F086

        ref *= self.__w_fade_tint
        ref[:, :, 0] *= shim
        ref[:, :, 1] *= shim
        ref[:, :, 2] *= shim
        ref += self.__water_base

        # Crisp bright surface tension glint along top water row
        glint = self.__w_glint
        np.add(self.__w_phase_glint, np.float32(cam_ix * 0.65 + now * 3.8), out=glint)
        np.sin(glint, out=glint)
        np.maximum(glint, _F0, out=glint)
        glint *= glint
        glint *= glint
        gt = self.__lava_shim
        g0, g1, g2 = self.__water_glint_t
        r0 = ref[0]
        np.multiply(glint, g0, out=gt); r0[:, 0] += gt
        np.multiply(glint, g1, out=gt); r0[:, 1] += gt
        np.multiply(glint, g2, out=gt); r0[:, 2] += gt

        self.__canvas[wy:h, :, :] = ref

    # ------------------------------------------------------------------
    # PIXEL ART SPRITE RENDERERS (HERO, CHESTS, DENIZENS, PROPS, PORTAL)
    # ------------------------------------------------------------------

    def __set_albedo_px(self, x: int, y: int, rgb: tuple[float, float, float], lit_min: float = 0.0):
        w = self.__w
        if 0 <= x < w and 0 <= y < self.__h:
            idx = (y * w + x) * 3
            amv = self.__albedo_mv
            amv[idx] = rgb[0]
            amv[idx + 1] = rgb[1]
            amv[idx + 2] = rgb[2]
            if lit_min > 0.0:
                lmv = self.__light_mv
                if lmv[idx] < lit_min:
                    lmv[idx] = lit_min
                if lmv[idx + 1] < lit_min:
                    lmv[idx + 1] = lit_min
                if lmv[idx + 2] < lit_min:
                    lmv[idx + 2] = lit_min

    def __add_emissive_px(self, x: int, y: int, rgb: tuple[float, float, float]):
        w = self.__w
        if 0 <= x < w and 0 <= y < self.__h:
            idx = (y * w + x) * 3
            emv = self.__emissive_mv
            emv[idx] += rgb[0]
            emv[idx + 1] += rgb[1]
            emv[idx + 2] += rgb[2]

    def __add_canvas_subpixel(self, x: float, y: float, r: float, g: float, b: float):
        w = self.__w
        h = self.__h
        x0 = int(x) if x >= 0.0 else math.floor(x)
        y0 = int(y) if y >= 0.0 else math.floor(y)
        fx = x - x0
        fy = y - y0
        w0 = 1.0 - fx
        h0 = 1.0 - fy
        cmv = self.__canvas_mv
        if 0 <= y0 < h:
            row = y0 * w
            if 0 <= x0 < w:
                wt = w0 * h0
                if wt > 0.02:
                    i = (row + x0) * 3
                    cmv[i] += r * wt
                    cmv[i + 1] += g * wt
                    cmv[i + 2] += b * wt
            x1 = x0 + 1
            if 0 <= x1 < w:
                wt = fx * h0
                if wt > 0.02:
                    i = (row + x1) * 3
                    cmv[i] += r * wt
                    cmv[i + 1] += g * wt
                    cmv[i + 2] += b * wt
        y1 = y0 + 1
        if 0 <= y1 < h:
            row = y1 * w
            if 0 <= x0 < w:
                wt = w0 * fy
                if wt > 0.02:
                    i = (row + x0) * 3
                    cmv[i] += r * wt
                    cmv[i + 1] += g * wt
                    cmv[i + 2] += b * wt
            x1 = x0 + 1
            if 0 <= x1 < w:
                wt = fx * fy
                if wt > 0.02:
                    i = (row + x1) * 3
                    cmv[i] += r * wt
                    cmv[i + 1] += g * wt
                    cmv[i + 2] += b * wt

    def __set_canvas_px(self, x: int, y: int, rgb: tuple[float, float, float]):
        w = self.__w
        if 0 <= x < w and 0 <= y < self.__h:
            idx = (y * w + x) * 3
            cmv = self.__canvas_mv
            cmv[idx] = rgb[0]
            cmv[idx + 1] = rgb[1]
            cmv[idx + 2] = rgb[2]

    def __render_hero(self, sx: float, sy: float, now: float):
        """Render the crisp animated autonomous pixel adventurer directly onto canvas for razor-sharp readability."""
        w = self.__w
        h = self.__h
        cmv = self.__canvas_mv
        hx = int(round(sx))
        stride_idx = int(self.__hero_walk_phase) & 3
        bob = -1 if (self.__hero_state == 'walk' and (stride_idx & 1) and self.__hero_hop_t < 0.0 and not self.__small) else 0
        crouch = 1 if (self.__hero_state == 'windup' and not self.__small) else 0
        hy = int(round(sy)) + bob + crouch

        # High-contrast 16-bit adventurer palette (un-blown-out by close-range torch multiply!)
        helm_hi = (224.0, 236.0, 255.0)
        helm_lo = (118.0, 136.0, 168.0)
        visor_dk = (28.0, 34.0, 52.0)
        face_col = (248.0, 198.0, 148.0)
        tunic_hi = (36.0, 186.0, 212.0)
        tunic_lo = (22.0, 112.0, 138.0)
        cape_hi = (238.0, 42.0, 56.0)
        cape_lo = (148.0, 22.0, 38.0)
        belt_gold = (248.0, 198.0, 62.0)
        boot_col = (84.0, 58.0, 52.0)
        torch_wood = (146.0, 88.0, 42.0)

        if self.__small:
            sp = self.__set_canvas_px
            sp(hx, hy - 3, helm_hi)
            sp(hx, hy - 2, tunic_hi)
            sp(hx - 1, hy - 2, cape_hi)
            flutter = -1 if int(now * 8.0) % 2 == 0 else 0
            sp(hx - 2, hy - 2 + flutter, cape_lo)
            if stride_idx in (0, 2):
                sp(hx, hy - 1, boot_col)
            else:
                sp(hx - 1, hy - 1, boot_col)
                sp(hx + 1, hy - 1, boot_col)
            sp(hx + 1, hy - 2, torch_wood)
            sp(hx + 2, hy - 3, (255.0, 234.0, 128.0))
            return

        # Subtle dark silhouette backdrop right behind hero body so hero pops off bright bricks/books!
        y0 = 0 if hy < 6 else hy - 6
        y1 = h if hy > h else hy
        x0 = 0 if hx < 2 else hx - 2
        x1 = w if hx + 3 > w else hx + 3
        if y0 < y1 and x0 < x1:
            self.__canvas[y0:y1, x0:x1, :] *= _F058

        wave1 = int(round(math.sin(now * 10.5) * 0.6))
        wave2 = int(round(math.sin(now * 10.5 - 1.3) * 0.9))
        hop_lift = -1 if self.__hero_hop_t >= 0.0 else 0
        arm_y = hy - 4 if self.__hero_state == 'chest_pause' else hy - 3
        tip_dx = -1 if math.sin(now * 19.0) < -0.55 else (1 if math.sin(now * 23.0) > 0.65 else 0)
        tip_b = 0.78 + 0.22 * math.sin(now * 28.0)
        tip_col = (255.0 * tip_b, 152.0 * tip_b, 42.0 * tip_b)

        # Fast-path when hero is fully on screen (99%+ of frames): direct memoryview writes, zero function calls!
        if 3 <= hx <= w - 5 and 6 <= hy <= h:
            w3 = w * 3
            base = (hy * w + hx) * 3
            # 1. Flowing crimson cape
            i = base - 4 * w3 - 3; cmv[i] = 238.0; cmv[i + 1] = 42.0; cmv[i + 2] = 56.0
            i = base - 3 * w3 - 3; cmv[i] = 238.0; cmv[i + 1] = 42.0; cmv[i + 2] = 56.0
            i = base + (-3 + hop_lift + (1 if wave1 > 0 else 0)) * w3 - 6; cmv[i] = 238.0; cmv[i + 1] = 42.0; cmv[i + 2] = 56.0
            i = base + (-2 + hop_lift) * w3 - 6; cmv[i] = 148.0; cmv[i + 1] = 22.0; cmv[i + 2] = 38.0
            i = base + (-2 + hop_lift + (1 if wave2 > 0 else 0)) * w3 - 9; cmv[i] = 148.0; cmv[i + 1] = 22.0; cmv[i + 2] = 38.0
            # 2. Helmet & visor + face
            r6 = base - 6 * w3
            cmv[r6 - 3] = 118.0; cmv[r6 - 2] = 136.0; cmv[r6 - 1] = 168.0
            cmv[r6] = 224.0; cmv[r6 + 1] = 236.0; cmv[r6 + 2] = 255.0
            cmv[r6 + 3] = 224.0; cmv[r6 + 4] = 236.0; cmv[r6 + 5] = 255.0
            r5 = base - 5 * w3
            cmv[r5] = 28.0; cmv[r5 + 1] = 34.0; cmv[r5 + 2] = 52.0
            cmv[r5 + 3] = 248.0; cmv[r5 + 4] = 198.0; cmv[r5 + 5] = 148.0
            # 3. Torso tunic & golden belt
            r4 = base - 4 * w3
            cmv[r4] = 36.0; cmv[r4 + 1] = 186.0; cmv[r4 + 2] = 212.0
            cmv[r4 + 3] = 36.0; cmv[r4 + 4] = 186.0; cmv[r4 + 5] = 212.0
            r3 = base - 3 * w3
            cmv[r3] = 22.0; cmv[r3 + 1] = 112.0; cmv[r3 + 2] = 138.0
            cmv[r3 + 3] = 248.0; cmv[r3 + 4] = 198.0; cmv[r3 + 5] = 62.0
            r2 = base - 2 * w3
            cmv[r2] = 22.0; cmv[r2 + 1] = 112.0; cmv[r2 + 2] = 138.0
            cmv[r2 + 3] = 22.0; cmv[r2 + 4] = 112.0; cmv[r2 + 5] = 138.0
            # 4. Stride / hop boots
            r1 = base - w3
            if self.__hero_hop_t >= 0.0:
                cmv[r1 - 3] = 84.0; cmv[r1 - 2] = 58.0; cmv[r1 - 1] = 52.0
                cmv[r2 + 3] = 84.0; cmv[r2 + 4] = 58.0; cmv[r2 + 5] = 52.0
            elif stride_idx == 0:
                cmv[r1 - 3] = 84.0; cmv[r1 - 2] = 58.0; cmv[r1 - 1] = 52.0
                cmv[r1 + 3] = 84.0; cmv[r1 + 4] = 58.0; cmv[r1 + 5] = 52.0
            elif stride_idx == 1:
                cmv[r1] = 84.0; cmv[r1 + 1] = 58.0; cmv[r1 + 2] = 52.0
                cmv[r1 + 3] = 84.0; cmv[r1 + 4] = 58.0; cmv[r1 + 5] = 52.0
            elif stride_idx == 2:
                cmv[r1] = 84.0; cmv[r1 + 1] = 58.0; cmv[r1 + 2] = 52.0
                cmv[r1 + 6] = 84.0; cmv[r1 + 7] = 58.0; cmv[r1 + 8] = 52.0
            else:
                cmv[r1] = 84.0; cmv[r1 + 1] = 58.0; cmv[r1 + 2] = 52.0
            # 5. Outstretched arm + torch stick + dancing golden flame
            ra = (arm_y * w + hx) * 3
            cmv[ra + 6] = 36.0; cmv[ra + 7] = 186.0; cmv[ra + 8] = 212.0
            cmv[ra + 9] = 146.0; cmv[ra + 10] = 88.0; cmv[ra + 11] = 42.0
            rf1 = ra - w3 + 9
            cmv[rf1] = 255.0; cmv[rf1 + 1] = 244.0; cmv[rf1 + 2] = 168.0
            rf2 = ra - 2 * w3 + (3 + tip_dx) * 3
            cmv[rf2] = tip_col[0]; cmv[rf2 + 1] = tip_col[1]; cmv[rf2 + 2] = tip_col[2]
            return

        sp = self.__set_canvas_px
        sp(hx - 1, hy - 4, cape_hi)
        sp(hx - 1, hy - 3, cape_hi)
        sp(hx - 2, hy - 3 + hop_lift + (1 if wave1 > 0 else 0), cape_hi)
        sp(hx - 2, hy - 2 + hop_lift, cape_lo)
        sp(hx - 3, hy - 2 + hop_lift + (1 if wave2 > 0 else 0), cape_lo)
        sp(hx - 1, hy - 6, helm_lo)
        sp(hx, hy - 6, helm_hi)
        sp(hx + 1, hy - 6, helm_hi)
        sp(hx, hy - 5, visor_dk)
        sp(hx + 1, hy - 5, face_col)
        sp(hx, hy - 4, tunic_hi)
        sp(hx + 1, hy - 4, tunic_hi)
        sp(hx, hy - 3, tunic_lo)
        sp(hx + 1, hy - 3, belt_gold)
        sp(hx, hy - 2, tunic_lo)
        sp(hx + 1, hy - 2, tunic_lo)
        if self.__hero_hop_t >= 0.0:
            sp(hx - 1, hy - 1, boot_col)
            sp(hx + 1, hy - 2, boot_col)
        elif stride_idx == 0:
            sp(hx - 1, hy - 1, boot_col)
            sp(hx + 1, hy - 1, boot_col)
        elif stride_idx == 1:
            sp(hx, hy - 1, boot_col)
            sp(hx + 1, hy - 1, boot_col)
        elif stride_idx == 2:
            sp(hx, hy - 1, boot_col)
            sp(hx + 2, hy - 1, boot_col)
        else:
            sp(hx, hy - 1, boot_col)
        sp(hx + 2, arm_y, tunic_hi)
        sp(hx + 3, arm_y, torch_wood)
        sp(hx + 3, arm_y - 1, (255.0, 244.0, 168.0))
        sp(hx + 3 + tip_dx, arm_y - 2, tip_col)

    def __draw_flame(
        self,
        sx: float,
        sy: float,
        now: float,
        phase: float,
        tip_col: tuple[float, float, float],
        is_hero: bool = False,
    ):
        fx = int(round(sx))
        fy = int(round(sy))
        w = self.__w
        h = self.__h
        emv = self.__emissive_mv
        if 0 <= fx < w and 0 <= fy < h:
            idx = (fy * w + fx) * 3
            if is_hero:
                emv[idx] += 255.0
                emv[idx + 1] += 242.0
                emv[idx + 2] += 178.0
            else:
                emv[idx] += 255.0
                emv[idx + 1] += 218.0
                emv[idx + 2] += 118.0
        tip_dx = -1 if math.sin(now * 18.0 + phase) < -0.45 else (1 if math.sin(now * 23.0 + phase) > 0.65 else 0)
        tip_b = 0.72 + 0.28 * math.sin(now * 26.0 + phase)
        tx = fx + tip_dx
        ty = fy - 1
        if 0 <= tx < w and 0 <= ty < h:
            idx = (ty * w + tx) * 3
            emv[idx] += min(255.0, tip_col[0] * tip_b)
            emv[idx + 1] += min(255.0, tip_col[1] * tip_b)
            emv[idx + 2] += min(255.0, tip_col[2] * tip_b)

    def __draw_lantern_sprite(self, sx: float, sy: float, light_col: tuple[float, float, float]):
        lx = int(round(sx))
        w = self.__w
        if lx < 0 or lx >= w:
            return
        ly = int(round(sy))
        h = self.__h
        amv = self.__albedo_mv
        lmv = self.__light_mv
        ym1 = ly - 1
        if 0 <= ym1 < h:
            i = (ym1 * w + lx) * 3
            amv[i] = 64.0; amv[i + 1] = 78.0; amv[i + 2] = 92.0
            if lmv[i] < 0.6: lmv[i] = 0.6
            if lmv[i + 1] < 0.6: lmv[i + 1] = 0.6
            if lmv[i + 2] < 0.6: lmv[i + 2] = 0.6
        yp1 = ly + 1
        if 0 <= yp1 < h:
            i = (yp1 * w + lx) * 3
            amv[i] = 54.0; amv[i + 1] = 68.0; amv[i + 2] = 80.0
            if lmv[i] < 0.6: lmv[i] = 0.6
            if lmv[i + 1] < 0.6: lmv[i + 1] = 0.6
            if lmv[i + 2] < 0.6: lmv[i + 2] = 0.6
        if 0 <= ly < h:
            i = (ly * w + lx) * 3
            emv = self.__emissive_mv
            emv[i] += min(255.0, light_col[0] * 175.0 + 45.0)
            emv[i + 1] += min(255.0, light_col[1] * 175.0 + 55.0)
            emv[i + 2] += min(255.0, light_col[2] * 175.0 + 65.0)

    def __draw_floating_candle(self, sx: float, sy: float, now: float, phase: float):
        cx = int(round(sx))
        w = self.__w
        if cx < 0 or cx >= w:
            return
        cy = int(round(sy))
        h = self.__h
        amv = self.__albedo_mv
        lmv = self.__light_mv
        if 0 <= cy < h:
            i = (cy * w + cx) * 3
            amv[i] = 238.0; amv[i + 1] = 228.0; amv[i + 2] = 198.0
            if lmv[i] < 0.92: lmv[i] = 0.92
            if lmv[i + 1] < 0.92: lmv[i + 1] = 0.92
            if lmv[i + 2] < 0.92: lmv[i + 2] = 0.92
        if not self.__small:
            yp1 = cy + 1
            if 0 <= yp1 < h:
                i = (yp1 * w + cx) * 3
                amv[i] = 206.0; amv[i + 1] = 194.0; amv[i + 2] = 166.0
                if lmv[i] < 0.80: lmv[i] = 0.80
                if lmv[i + 1] < 0.80: lmv[i + 1] = 0.80
                if lmv[i + 2] < 0.80: lmv[i + 2] = 0.80
        ym1 = cy - 1
        if 0 <= ym1 < h:
            fl = 0.85 + 0.15 * math.sin(now * 16.0 + phase)
            i = (ym1 * w + cx) * 3
            emv = self.__emissive_mv
            emv[i] += 255.0 * fl
            emv[i + 1] += 228.0 * fl
            emv[i + 2] += 124.0 * fl

    def __render_chests(self, cam_ix: int, now: float):
        wood = (146.0, 82.0, 38.0)
        wood_dk = (96.0, 52.0, 24.0)
        gold = (252.0, 206.0, 68.0)
        w = self.__w
        h = self.__h
        amv = self.__albedo_mv
        lmv = self.__light_mv
        emv = self.__emissive_mv
        set_alb = self.__set_albedo_px

        for ch in self.__chests:
            cx = int(round(ch['wx'] - cam_ix))
            cy = int(round(ch['y']))
            if cx < -4 or cx > w + 4:
                continue

            if self.__small:
                set_alb(cx, cy - 1, wood, 0.55)
                set_alb(cx + 1, cy - 1, wood, 0.55)
                if ch['opened']:
                    self.__add_emissive_px(cx, cy - 2, (255.0, 224.0, 88.0))
                else:
                    self.__add_emissive_px(cx, cy - 1, (140.0, 110.0, 24.0))
                continue

            # Fast path when chest is fully inside screen bounds
            if 1 <= cx <= w - 3 and 4 <= cy <= h:
                w3 = w * 3
                r1 = ((cy - 1) * w + cx - 1) * 3
                r2 = r1 - w3
                for off, c, lmin in (
                    (r1, wood_dk, 0.45), (r1 + 3, wood, 0.45), (r1 + 6, wood, 0.45), (r1 + 9, wood_dk, 0.45),
                    (r2, gold, 0.55), (r2 + 3, wood, 0.55), (r2 + 6, wood, 0.55), (r2 + 9, gold, 0.55),
                ):
                    amv[off] = c[0]; amv[off + 1] = c[1]; amv[off + 2] = c[2]
                    if lmv[off] < lmin: lmv[off] = lmin
                    if lmv[off + 1] < lmin: lmv[off + 1] = lmin
                    if lmv[off + 2] < lmin: lmv[off + 2] = lmin
                if ch['opened']:
                    r4 = r2 - 2 * w3
                    for off, c in ((r4, wood_dk), (r4 + 3, wood), (r4 + 6, wood), (r4 + 9, wood_dk)):
                        amv[off] = c[0]; amv[off + 1] = c[1]; amv[off + 2] = c[2]
                        if lmv[off] < 0.65: lmv[off] = 0.65
                        if lmv[off + 1] < 0.65: lmv[off + 1] = 0.65
                        if lmv[off + 2] < 0.65: lmv[off + 2] = 0.65
                    glow = max(0.35, 1.0 - ch['open_t'] * 0.25)
                    r3 = r2 - w3
                    emv[r3 + 3] += 255.0 * glow; emv[r3 + 4] += 228.0 * glow; emv[r3 + 5] += 92.0 * glow
                    emv[r3 + 6] += 255.0 * glow; emv[r3 + 7] += 212.0 * glow; emv[r3 + 8] += 72.0 * glow
                else:
                    r3 = r2 - w3
                    for off, c in ((r3, wood_dk), (r3 + 3, gold), (r3 + 6, gold), (r3 + 9, wood_dk)):
                        amv[off] = c[0]; amv[off + 1] = c[1]; amv[off + 2] = c[2]
                        if lmv[off] < 0.55: lmv[off] = 0.55
                        if lmv[off + 1] < 0.55: lmv[off + 1] = 0.55
                        if lmv[off + 2] < 0.55: lmv[off + 2] = 0.55
                    s = math.sin(now * 3.8 + ch['glint_phase'])
                    shimmer = s * s * s if s > 0.0 else 0.0
                    k = 0.35 + 0.65 * shimmer
                    er = 210.0 * k
                    eg = 175.0 * k
                    emv[r2 + 3] += er; emv[r2 + 4] += eg; emv[r2 + 5] += 42.0
                    emv[r2 + 6] += er; emv[r2 + 7] += eg; emv[r2 + 8] += 42.0
                continue

            # Edge-clipped fallback
            set_alb(cx - 1, cy - 1, wood_dk, 0.45)
            set_alb(cx, cy - 1, wood, 0.45)
            set_alb(cx + 1, cy - 1, wood, 0.45)
            set_alb(cx + 2, cy - 1, wood_dk, 0.45)
            set_alb(cx - 1, cy - 2, gold, 0.55)
            set_alb(cx, cy - 2, wood, 0.55)
            set_alb(cx + 1, cy - 2, wood, 0.55)
            set_alb(cx + 2, cy - 2, gold, 0.55)
            if ch['opened']:
                set_alb(cx - 1, cy - 4, wood_dk, 0.65)
                set_alb(cx, cy - 4, wood, 0.65)
                set_alb(cx + 1, cy - 4, wood, 0.65)
                set_alb(cx + 2, cy - 4, wood_dk, 0.65)
                glow = max(0.35, 1.0 - ch['open_t'] * 0.25)
                self.__add_emissive_px(cx, cy - 3, (255.0 * glow, 228.0 * glow, 92.0 * glow))
                self.__add_emissive_px(cx + 1, cy - 3, (255.0 * glow, 212.0 * glow, 72.0 * glow))
            else:
                set_alb(cx - 1, cy - 3, wood_dk, 0.55)
                set_alb(cx, cy - 3, gold, 0.55)
                set_alb(cx + 1, cy - 3, gold, 0.55)
                set_alb(cx + 2, cy - 3, wood_dk, 0.55)
                s = math.sin(now * 3.8 + ch['glint_phase'])
                shimmer = s * s * s if s > 0.0 else 0.0
                k = 0.35 + 0.65 * shimmer
                er = 210.0 * k
                eg = 175.0 * k
                self.__add_emissive_px(cx, cy - 2, (er, eg, 42.0))
                self.__add_emissive_px(cx + 1, cy - 2, (er, eg, 42.0))

    def __render_enemies(self, cam_ix: int, now: float):
        w = self.__w
        for ent in self.__enemies:
            if not ent['alive']:
                continue
            ex = int(round(ent['wx'] - cam_ix))
            ey = int(round(ent['y']))
            if ex < -5 or ex > w + 5:
                continue

            ek = ent['kind']
            col = ent['col']
            dark = _scale_rgb(col, 0.55)
            hi = (min(255.0, col[0] + 90.0), min(255.0, col[1] + 90.0), min(255.0, col[2] + 90.0))

            if self.__small:
                self.__add_emissive_px(ex, ey - 1, _scale_rgb(col, 0.85))
                self.__add_emissive_px(ex + 1, ey - 1, _scale_rgb(col, 0.65))
                self.__add_emissive_px(ex, ey - 2, hi)
                continue

            if ek == 'slime':
                in_air = (ent['base_y'] - ent['y']) > 0.7
                if in_air:
                    self.__set_albedo_px(ex, ey - 3, hi, lit_min=0.9)
                    self.__set_albedo_px(ex + 1, ey - 3, col, lit_min=0.85)
                    self.__set_albedo_px(ex - 1, ey - 2, col, lit_min=0.85)
                    self.__set_albedo_px(ex, ey - 2, dark, lit_min=0.8)
                    self.__set_albedo_px(ex + 1, ey - 2, dark, lit_min=0.8)
                    self.__set_albedo_px(ex + 2, ey - 2, col, lit_min=0.85)
                    for dx in (-1, 0, 1, 2):
                        self.__set_albedo_px(ex + dx, ey - 1, dark, lit_min=0.8)
                    self.__add_emissive_px(ex, ey - 2, (215.0, 255.0, 225.0))
                else:
                    for dx in (-1, 0, 1, 2):
                        self.__set_albedo_px(ex + dx, ey - 1, dark if dx in (-1, 2) else col, lit_min=0.88)
                    self.__set_albedo_px(ex, ey - 2, hi, lit_min=0.95)
                    self.__set_albedo_px(ex + 1, ey - 2, col, lit_min=0.90)
                    self.__add_emissive_px(ex, ey - 1, (220.0, 255.0, 225.0))
                    self.__add_emissive_px(ex - 1, ey - 2, _scale_rgb(col, 0.45))

            elif ek in ('wisp', 'wraith'):
                tail_dx = 1 if math.sin(now * 8.0 + ent['phase']) > 0 else 2
                self.__add_emissive_px(ex, ey - 3, hi)
                self.__add_emissive_px(ex + 1, ey - 3, col)
                self.__add_emissive_px(ex - 1, ey - 2, col)
                self.__add_emissive_px(ex, ey - 2, (235.0, 252.0, 255.0))
                self.__add_emissive_px(ex + 1, ey - 2, col)
                self.__add_emissive_px(ex, ey - 1, _scale_rgb(col, 0.72))
                self.__add_emissive_px(ex + 1, ey - 1, _scale_rgb(col, 0.55))
                self.__add_emissive_px(ex + tail_dx, ey, _scale_rgb(col, 0.40))

            elif ek == 'imp':
                wing = -1 if int(now * 12.0 + ent['phase']) % 2 == 0 else 0
                self.__add_emissive_px(ex - 1, ey - 4, (255.0, 165.0, 48.0))
                self.__add_emissive_px(ex + 1, ey - 4, (255.0, 165.0, 48.0))
                self.__add_emissive_px(ex, ey - 3, (255.0, 245.0, 158.0))
                self.__add_emissive_px(ex + 1, ey - 3, col)
                self.__add_emissive_px(ex - 1, ey - 2, col)
                self.__add_emissive_px(ex, ey - 2, (255.0, 152.0, 44.0))
                self.__add_emissive_px(ex + 1, ey - 2, col)
                self.__add_emissive_px(ex + 2, ey - 3 + wing, (215.0, 56.0, 28.0))
                self.__add_emissive_px(ex, ey - 1, (220.0, 62.0, 24.0))

            else:  # 'tome' — hovering arcane library spellbook!
                flap = -1 if int(now * 9.0 + ent['phase']) % 2 == 0 else 0
                self.__add_emissive_px(ex - 1, ey - 2 + flap, (248.0, 236.0, 185.0))
                self.__add_emissive_px(ex + 2, ey - 2 + flap, (248.0, 236.0, 185.0))
                self.__add_emissive_px(ex, ey - 2, col)
                self.__add_emissive_px(ex + 1, ey - 2, col)
                self.__add_emissive_px(ex, ey - 1, (255.0, 218.0, 96.0))
                self.__add_emissive_px(ex + 1, ey - 1, (255.0, 218.0, 96.0))

    def __render_bats(self, cam_ix: int):
        w = self.__w
        h = self.__h
        amv = self.__albedo_mv
        lmv = self.__light_mv
        emv = self.__emissive_mv
        for bat in self.__bats:
            bx = int(round(bat['wx'] - cam_ix))
            by = int(round(bat['y']))
            if bx < -3 or bx > w + 3:
                continue
            wing_up = math.sin(bat['phase']) > 0.0
            if 0 <= bx < w and 0 <= by < h:
                i = (by * w + bx) * 3
                amv[i] = 56.0
                amv[i + 1] = 44.0
                amv[i + 2] = 74.0
                if lmv[i] < 0.55:
                    lmv[i] = 0.55
                if lmv[i + 1] < 0.55:
                    lmv[i + 1] = 0.55
                if lmv[i + 2] < 0.55:
                    lmv[i + 2] = 0.55
                emv[i] += 145.0
                emv[i + 1] += 52.0
                emv[i + 2] += 62.0
            wy = by - 1 if wing_up else by + 1
            if 0 <= wy < h:
                row = wy * w
                lx = bx - 1
                if 0 <= lx < w:
                    i = (row + lx) * 3
                    amv[i] = 56.0
                    amv[i + 1] = 44.0
                    amv[i + 2] = 74.0
                    if lmv[i] < 0.45:
                        lmv[i] = 0.45
                    if lmv[i + 1] < 0.45:
                        lmv[i + 1] = 0.45
                    if lmv[i + 2] < 0.45:
                        lmv[i + 2] = 0.45
                rx = bx + 1
                if 0 <= rx < w:
                    i = (row + rx) * 3
                    amv[i] = 56.0
                    amv[i + 1] = 44.0
                    amv[i + 2] = 74.0
                    if lmv[i] < 0.45:
                        lmv[i] = 0.45
                    if lmv[i + 1] < 0.45:
                        lmv[i + 1] = 0.45
                    if lmv[i + 2] < 0.45:
                        lmv[i + 2] = 0.45

    def __render_slash_fx(self, cam_ix: int):
        """Render crisp sweeping silver-cyan pixel sword-slash crescent arc!"""
        sfx = self.__slash_fx
        if sfx is None:
            return
        w = self.__w
        h = self.__h
        cmv = self.__canvas_mv
        u = sfx['age'] / sfx['dur']
        cx = sfx['wx'] - cam_ix - (0.8 if not self.__small else 0.4)
        cy = sfx['y']
        rx = 5.4 if not self.__small else 2.8
        ry = 4.6 if not self.__small else 2.4
        fade = math.sin(min(1.0, u) * math.pi)
        head_ang = -1.35 + u * 2.65
        steps = 15 if not self.__small else 8
        inv_steps = 1.0 / float(max(1, steps - 1))
        cos = math.cos
        sin = math.sin
        for i in range(steps):
            frac = i * inv_steps
            ang = head_ang - frac * 1.65
            if ang < -1.45 or ang > 1.30:
                continue
            ca = cos(ang)
            sa = sin(ang)
            px = cx + ca * rx
            py = cy + sa * ry
            b = fade * ((1.0 - frac) ** 1.25)
            if frac < 0.30:
                ix = int(round(px))
                iy = int(round(py))
                if 0 <= ix < w and 0 <= iy < h:
                    idx = (iy * w + ix) * 3
                    b255 = 255.0 * b
                    v0 = cmv[idx] * 0.25 + b255
                    v1 = cmv[idx + 1] * 0.25 + b255
                    v2 = cmv[idx + 2] * 0.25 + b255
                    cmv[idx] = 255.0 if v0 > 255.0 else v0
                    cmv[idx + 1] = 255.0 if v1 > 255.0 else v1
                    cmv[idx + 2] = 255.0 if v2 > 255.0 else v2
            if frac < 0.65:
                self.__add_canvas_subpixel(px, py, 52.0 * b, 224.0 * b, 255.0 * b)
            else:
                self.__add_canvas_subpixel(px, py, 32.0 * b, 138.0 * b, 255.0 * b)
            if frac < 0.55 and not self.__small:
                b72 = b * 0.72
                self.__add_canvas_subpixel(
                    cx + ca * (rx - 1.2),
                    cy + sa * (ry - 1.0),
                    132.0 * b72,
                    238.0 * b72,
                    255.0 * b72,
                )

    def __render_portal_vortex(self, cx: float, cy: float, now: float, alpha: float):
        """Render swirling concentric oval magic portal vortex using precomputed polar LUT."""
        w = self.__w
        h = self.__h
        icx = int(round(cx))
        icy = int(round(cy))
        cmv = self.__canvas_mv
        pa0, pa1, pa2 = self.__biome['portal_a']
        pb0, pb1, pb2 = self.__biome['portal_b']
        dp0 = pa0 - pb0
        dp1 = pa1 - pb1
        dp2 = pa2 - pb2
        t75 = now * 7.5
        t50 = now * 5.0
        sin = math.sin

        for ox, oy, cr, cg, cb in self.__portal_core:
            px = icx + ox
            py = icy + oy
            if 0 <= px < w and 0 <= py < h:
                i = (py * w + px) * 3
                cmv[i] += cr * alpha
                cmv[i + 1] += cg * alpha
                cmv[i + 2] += cb * alpha

        for ox, oy, ph_swirl, ph_m, sin_rpi in self.__portal_ring:
            px = icx + ox
            py = icy + oy
            if 0 <= px < w and 0 <= py < h:
                swirl = 0.5 + 0.5 * sin(ph_swirl - t75)
                ring = sin_rpi * (0.55 + 0.45 * swirl) * alpha
                m = 0.5 + 0.5 * sin(ph_m + t50)
                i = (py * w + px) * 3
                cmv[i] += (pb0 + dp0 * m) * ring
                cmv[i + 1] += (pb1 + dp1 * m) * ring
                cmv[i + 2] += (pb2 + dp2 * m) * ring

        pba0 = pb0 * alpha
        pba1 = pb1 * alpha
        pba2 = pb2 * alpha
        for ox, oy, rf in self.__portal_rim:
            px = icx + ox
            py = icy + oy
            if 0 <= px < w and 0 <= py < h:
                i = (py * w + px) * 3
                cmv[i] += pba0 * rf
                cmv[i + 1] += pba1 * rf
                cmv[i + 2] += pba2 * rf

    def __render_particles(self, cam_ix: int):
        w = self.__w
        h = self.__h
        w_p2 = w + 2.0
        h_p2 = h + 2.0
        cmv = self.__canvas_mv
        add_sp = self.__add_canvas_subpixel
        for p in self.__particles:
            sx = p['wx'] - cam_ix
            sy = p['y']
            if sx < -2.0 or sx > w_p2 or sy < -2.0 or sy > h_p2:
                continue
            b = (1.0 - p['age'] / p['life']) * 1.45
            if b > 1.0:
                b = 1.0
            c0, c1, c2 = p['col']
            if p.get('crisp'):
                px = int(round(sx))
                py = int(round(sy))
                if 0 <= px < w and 0 <= py < h:
                    i = (py * w + px) * 3
                    v0 = cmv[i] * 0.25 + c0 * b
                    v1 = cmv[i + 1] * 0.25 + c1 * b
                    v2 = cmv[i + 2] * 0.25 + c2 * b
                    cmv[i] = 255.0 if v0 > 255.0 else v0
                    cmv[i + 1] = 255.0 if v1 > 255.0 else v1
                    cmv[i + 2] = 255.0 if v2 > 255.0 else v2
            else:
                add_sp(sx, sy, c0 * b, c1 * b, c2 * b)

    def __render_motes(self, now: float):
        kind = self.__biome['kind']
        if kind == 'magma' or kind == 'crystal':
            br, bg, bb = self.__biome['accent']
        elif kind == 'library':
            br, bg, bb = 240.0, 224.0, 158.0
        elif kind == 'sunken':
            br, bg, bb = 128.0, 226.0, 245.0
        else:
            br, bg, bb = 218.0, 198.0, 146.0

        w = self.__w
        cmv = self.__canvas_mv
        sin = math.sin
        for m in self.__motes:
            s = sin(now * m[5] + m[4])
            b = 0.09 + (0.27 * s if s > 0.0 else 0.0)
            r = br * b
            g = bg * b
            bl = bb * b
            x = m[0]
            y = m[1]
            x0 = int(x)
            y0 = int(y)
            fx = x - x0
            fy = y - y0
            w0 = 1.0 - fx
            h0 = 1.0 - fy
            row = y0 * w
            wt = w0 * h0
            if wt > 0.02:
                i = (row + x0) * 3
                cmv[i] += r * wt
                cmv[i + 1] += g * wt
                cmv[i + 2] += bl * wt
            x1 = x0 + 1
            if x1 < w:
                wt = fx * h0
                if wt > 0.02:
                    i = (row + x1) * 3
                    cmv[i] += r * wt
                    cmv[i + 1] += g * wt
                    cmv[i + 2] += bl * wt
            row += w
            wt = w0 * fy
            if wt > 0.02:
                i = (row + x0) * 3
                cmv[i] += r * wt
                cmv[i + 1] += g * wt
                cmv[i + 2] += bl * wt
            if x1 < w:
                wt = fx * fy
                if wt > 0.02:
                    i = (row + x1) * 3
                    cmv[i] += r * wt
                    cmv[i + 1] += g * wt
                    cmv[i + 2] += bl * wt

    def __render_portal_warp_overlay(self):
        """Swirling luminous cyan/violet/gold arcane vortex iris bridging biomes seamlessly."""
        u = max(0.0, min(1.0, self.__warp_t / max(1e-4, self.__warp_dur)))
        peak = math.sin(u * math.pi)
        ox, oy = self.__warp_origin_x, self.__warp_origin_y

        dx = self.__gx - np.float32(ox)
        dy = self.__gy - np.float32(oy)
        max_r = math.hypot(max(ox, self.__w - ox), max(oy, self.__h - oy)) + 3.0

        dist = self.__s2d_a
        ang = self.__s2d_b
        ring = self.__s2d_c
        inside = self.__s2d_d
        swirl = self.__s2d_e
        rays = self.__s2d_f

        np.hypot(dx, dy, out=dist)
        np.arctan2(dy, dx, out=ang)

        iris_r = np.float32(max_r * (peak ** 0.85))
        np.subtract(dist, iris_r, out=ring)
        ring *= np.float32(1.0 / 2.6)
        ring *= ring
        np.negative(ring, out=ring)
        np.exp(ring, out=ring)

        np.subtract(np.float32(iris_r + 1.5), dist, out=inside)
        inside *= np.float32(1.0 / 3.8)
        inside.clip(_F0, _F1, out=inside)
        inside *= np.float32((peak ** 1.25) * 0.94)
        np.minimum(inside, np.float32(0.96), out=inside)

        np.multiply(ang, np.float32(5.0), out=swirl)
        swirl -= np.float32(self.__time * 14.0)
        swirl += dist * np.float32(0.42)
        np.sin(swirl, out=swirl)
        swirl *= _F05
        swirl += _F05

        np.multiply(ang, np.float32(8.0), out=rays)
        rays += np.float32(self.__time * 10.0)
        np.sin(rays, out=rays)
        rays *= _F055
        rays += _F045
        rays.clip(_F0, _F1, out=rays)
        rays *= rays

        inv_cr = np.float32(1.0 / max(4.0, max_r * 0.22))
        dist *= inv_cr
        dist *= dist
        np.negative(dist, out=dist)
        np.exp(dist, out=dist)
        dist *= np.float32(peak * 0.85)

        tmp3 = self.__tmp3
        np.multiply(swirl, np.float32(-0.35 * 0.72), out=ang)
        ang += np.float32(0.80 * 0.72)
        np.multiply(ang[:, :, np.newaxis], self.__portal_b32, out=tmp3)

        swirl *= np.float32(0.65 * 0.72)
        rays *= np.float32(0.30 * 0.72)
        swirl += rays
        swirl += np.float32(0.25 * 0.72)
        tmp3 += swirl[:, :, np.newaxis] * self.__portal_a32
        tmp3 += dist[:, :, np.newaxis] * self.__white_gold32

        canvas = self.__canvas
        tmp3 -= canvas
        tmp3 *= inside[:, :, np.newaxis]
        canvas += tmp3

        ring *= np.float32(peak * 1.25)
        np.multiply(ring[:, :, np.newaxis], self.__warp_ring_rgb, out=tmp3)
        canvas += tmp3

    @classmethod
    def get_id(cls) -> str:
        return 'micro_rogue'

    @classmethod
    def get_name(cls) -> str:
        return 'Micro Rogue'

    @classmethod
    def get_description(cls) -> str:
        return 'Torchlit pixel adventurer exploring endless dungeons'
