import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver

_F32_ZERO = np.float32(0.0)
_F32_ONE = np.float32(1.0)
_F32_255 = np.float32(255.0)

# Hoisted RGB constants (plain float 3-tuples & float32 arrays) to avoid per-frame allocations
_COL_WHITE = (255.0, 255.0, 255.0)
_COL_BIRD_HI = (255.0, 252.0, 246.0)
_COL_BIRD_SHD = (154.0, 178.0, 212.0)
_COL_WINDMILL_WALL = (232.0, 214.0, 186.0)
_COL_WINDMILL_WALL_DK = (232.0 * 0.78, 214.0 * 0.78, 186.0 * 0.78)
_COL_WINDMILL_WIN = (255.0, 212.0, 98.0)
_COL_WINDMILL_SAIL = (250.0, 232.0, 184.0)
_COL_WINDMILL_HUB = (144.0, 76.0, 38.0)
_COL_COTTAGE_WALL = (216.0, 188.0, 152.0)
_COL_COTTAGE_WALL_DK = (216.0 * 0.86, 188.0 * 0.86, 152.0 * 0.86)
_COL_COTTAGE_WIN = (255.0, 218.0, 96.0)
_COL_TREE_TRUNK = (86.0, 52.0, 30.0)
_COL_TOWER_STONE = (204.0, 198.0, 212.0)
_COL_TOWER_STONE_DK = (204.0 * 0.76, 198.0 * 0.76, 212.0 * 0.76)
_COL_TOWER_WIN = (255.0, 222.0, 114.0)
_COL_BEACON = (255.0, 178.0, 46.0)
_COL_WHALE_EYE = (248.0, 255.0, 255.0)
_COL_SISTER_GLOW = (255.0, 206.0, 92.0)
_COL_PAGODA_GLOW = (255.0, 206.0, 88.0)
_COL_ICE_WHITE = (238.0, 252.0, 255.0)
_COL_PORTHOLE = (255.0, 224.0, 108.0)
_COL_LANTERN_BOW = (255.0, 246.0, 194.0)
_COL_MINI_LANTERN = (255.0, 245.0, 185.0)

_FLASH_SKY_RGB = np.array([0.72, 0.88, 1.24], dtype=np.float32)
_FLASH_CLOUD_RGB = np.array([0.78, 0.92, 1.20], dtype=np.float32)
_SEARCHLIGHT_COL = np.array([255.0, 214.0, 108.0], dtype=np.float32)

# Hero airship base colors (float32)
_HERO_ENV_HI = np.array([255.0, 246.0, 222.0], dtype=np.float32)
_HERO_ENV_MID = np.array([232.0, 212.0, 174.0], dtype=np.float32)
_HERO_ENV_RIB = np.array([186.0, 146.0, 86.0], dtype=np.float32)
_HERO_ENV_SHD = np.array([138.0, 110.0, 88.0], dtype=np.float32)
_HERO_CRIMSON = np.array([204.0, 44.0, 48.0], dtype=np.float32)
_HERO_CRIMSON_DK = np.array([134.0, 28.0, 38.0], dtype=np.float32)
_HERO_BRASS = np.array([236.0, 184.0, 74.0], dtype=np.float32)
_HERO_BRASS_DK = np.array([150.0, 106.0, 44.0], dtype=np.float32)
_HERO_WOOD_MID = np.array([106.0, 56.0, 30.0], dtype=np.float32)
_HERO_WOOD_DK = np.array([58.0, 30.0, 18.0], dtype=np.float32)
_HERO_RIGGING = np.array([78.0, 58.0, 46.0], dtype=np.float32)

# Mini airship base colors (float32)
_MINI_ENV_HI = np.array([255.0, 244.0, 218.0], dtype=np.float32)
_MINI_CRIMSON = np.array([202.0, 46.0, 50.0], dtype=np.float32)
_MINI_BRASS = np.array([232.0, 182.0, 74.0], dtype=np.float32)
_MINI_WOOD = np.array([98.0, 52.0, 28.0], dtype=np.float32)

_ICEBERG_PEAKS = ((-0.46, 0.62, 3.0), (0.08, 1.00, 2.3), (0.58, 0.54, 3.2))
_WHALE_N_FRAMES = 24
_WHALE_PHASE_SCALE = _WHALE_N_FRAMES / (2.0 * math.pi)
_TWO_PI = 2.0 * math.pi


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
    """Rotate an RGB (0-255) color's hue smoothly for infinite procedural realms."""
    if abs(hue_shift) < 1e-4 and abs(sat_scale - 1.0) < 1e-4 and abs(val_scale - 1.0) < 1e-4:
        return rgb
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    diff = mx - mn
    if diff < 1e-6:
        h = 0.0
    elif mx == r:
        h = ((g - b) / diff) % 6.0 / 6.0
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


def _trim_sprite(
    rgb: np.ndarray,
    a_base: np.ndarray,
    ox0: int,
    oy0: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Trim empty border rows/cols from a baked float32 sprite and precompute full-alpha buffers."""
    nz = a_base[:, :, 0] > 0.0
    if not np.any(nz):
        z_rgb = np.zeros((1, 1, 3), dtype=np.float32)
        z_a = np.zeros((1, 1, 1), dtype=np.float32)
        return z_rgb, z_a, np.ones((1, 1, 1), dtype=np.float32), z_rgb, ox0, oy0
    ys = np.flatnonzero(nz.any(axis=1))
    xs = np.flatnonzero(nz.any(axis=0))
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    tr_rgb = np.ascontiguousarray(rgb[y0:y1, x0:x1], dtype=np.float32)
    tr_a = np.ascontiguousarray(a_base[y0:y1, x0:x1], dtype=np.float32)
    inv_a = np.ascontiguousarray(_F32_ONE - tr_a, dtype=np.float32)
    premul = np.ascontiguousarray(tr_rgb * tr_a, dtype=np.float32)
    return tr_rgb, tr_a, inv_a, premul, ox0 + x0, oy0 + y0


def _build_hero_airship_templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build static (7, 11, 3) base RGB + alpha + untinted mask for the 64x32 hero airship.

    Coordinates span ox in [-5, +5] (col = ox + 5) and oy in [-4, +2] (row = oy + 4).
    Dynamic elements (tail pennant, pulsing portholes, spinning propeller) are drawn on top.
    """
    rgb = np.zeros((7, 11, 3), dtype=np.float32)
    alpha = np.zeros((7, 11, 1), dtype=np.float32)
    untinted = np.zeros((7, 11), dtype=np.bool_)

    def put(dx: int, dy: int, col: np.ndarray, a: float = 1.0, is_untinted: bool = False):
        r, c = dy + 4, dx + 5
        rgb[r, c] = col
        alpha[r, c, 0] = a
        untinted[r, c] = is_untinted

    # Row dy = -4: ivory crown with brass ribs
    for dx in range(-3, 4):
        put(dx, -4, _HERO_ENV_RIB if dx in (-2, 1) else _HERO_ENV_HI)

    # Row dy = -3: upper hull, crimson tailfin (-5), brass nose (+5)
    for dx in range(-5, 6):
        if dx == -5:
            col = _HERO_CRIMSON
        elif dx == 5:
            col = _HERO_BRASS
        elif dx in (-2, 1):
            col = _HERO_ENV_RIB
        elif dx >= 2:
            col = _HERO_ENV_HI
        else:
            col = _HERO_ENV_MID
        put(dx, -3, col)

    # Row dy = -2: equatorial crimson & brass belt
    for dx in range(-5, 6):
        if dx == -5:
            col = _HERO_CRIMSON_DK
        elif dx == 5 or dx in (-2, 1, 4):
            col = _HERO_BRASS
        else:
            col = _HERO_CRIMSON
        put(dx, -2, col)

    # Row dy = -1: tapered shaded belly + lower tail stabilizer
    for dx in range(-3, 4):
        put(dx, -1, _HERO_ENV_RIB if dx == 3 else _HERO_ENV_SHD)
    put(-4, -1, _HERO_CRIMSON_DK)

    # Row dy = 0: rigging cables + brass chimney stack
    put(-2, 0, _HERO_RIGGING, 0.88)
    put(2, 0, _HERO_RIGGING, 0.88)
    put(-3, 0, _HERO_BRASS_DK)

    # Row dy = +1: gondola hull (portholes at -2, 0, 2 written dynamically) + bow lantern (+5)
    for dx in range(-4, 5):
        if dx in (-2, 0, 2):
            # Mark opaque so inv_a=0 clears background; porthole RGB written right after
            put(dx, 1, _HERO_WOOD_MID)
        elif dx == 4:
            put(dx, 1, _HERO_BRASS_DK)
        else:
            put(dx, 1, _HERO_WOOD_MID)
    put(5, 1, np.array(_COL_LANTERN_BOW, dtype=np.float32), 1.0, True)

    # Row dy = +2: lower wooden gondola keel
    for dx in range(-3, 4):
        put(dx, 2, _HERO_BRASS_DK if dx == 3 else _HERO_WOOD_DK)

    return rgb, alpha, untinted


def _build_mini_airship_templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build static (4, 7, 3) base RGB + alpha + untinted mask for compact displays (32x16).

    Coordinates span ox in [-3, +3] (col = ox + 3) and oy in [-2, +1] (row = oy + 2).
    """
    rgb = np.zeros((4, 7, 3), dtype=np.float32)
    alpha = np.zeros((4, 7, 1), dtype=np.float32)
    untinted = np.zeros((4, 7), dtype=np.bool_)

    def put(dx: int, dy: int, col: np.ndarray, a: float = 1.0, is_untinted: bool = False):
        r, c = dy + 2, dx + 3
        rgb[r, c] = col
        alpha[r, c, 0] = a
        untinted[r, c] = is_untinted

    for dx in range(-2, 3):
        put(dx, -2, _MINI_ENV_HI)
    for dx in range(-3, 4):
        put(dx, -1, _MINI_BRASS if dx == 3 else _MINI_CRIMSON)
    put(-1, 0, _MINI_WOOD, 0.8)
    put(1, 0, _MINI_WOOD, 0.8)
    porthole_arr = np.array(_COL_PORTHOLE, dtype=np.float32)
    for dx in range(-2, 3):
        if dx in (-1, 1):
            put(dx, 1, porthole_arr, 1.0, True)
        else:
            put(dx, 1, _MINI_WOOD)
    put(3, 1, np.array(_COL_MINI_LANTERN, dtype=np.float32), 1.0, True)

    return rgb, alpha, untinted


_HERO_BASE_RGB, _HERO_ALPHA, _HERO_UNTINTED = _build_hero_airship_templates()
_HERO_INV_A = np.ascontiguousarray(_F32_ONE - _HERO_ALPHA, dtype=np.float32)
_HERO_UNTINTED_RGB = np.where(_HERO_UNTINTED[:, :, np.newaxis], _HERO_BASE_RGB, _F32_ZERO)
_HERO_TINTED_MASK = ~_HERO_UNTINTED[:, :, np.newaxis]

_MINI_BASE_RGB, _MINI_ALPHA, _MINI_UNTINTED = _build_mini_airship_templates()
_MINI_INV_A = np.ascontiguousarray(_F32_ONE - _MINI_ALPHA, dtype=np.float32)
_MINI_UNTINTED_RGB = np.where(_MINI_UNTINTED[:, :, np.newaxis], _MINI_BASE_RGB, _F32_ZERO)
_MINI_TINTED_MASK = ~_MINI_UNTINTED[:, :, np.newaxis]


class Airship(Screensaver):
    """
    Airship Odyssey — a steampunk pixel airship sailing endless floating sky realms.

    Designed as a widescreen 64x32 miniature sky-voyage (scaling cleanly to 32x16):
    - Dirigible-meets-galleon airship with brass-ribbed gas envelope, crimson belt,
      fluttering scarlet tail pennant, suspended mahogany gondola with 3 glowing
      golden cabin portholes, spinning brass propeller, forward navigation
      searchlight cone in dark skies, and curling sunlit/moonlit steam puffs.
    - Seamless crossfading panorama across 6 handcrafted sky-realms, then infinite
      procedurally remixed & harmonically palette-mutated sky worlds forever:
        0. Sunlit Cloud Archipelago (floating mossy islands, spinning windmills,
           cottages, waterfalls, gliding sky-birds)
        1. Crimson Canyon Spires (sunset coral/gold sky, red-rock mesas, floating
           sandstone arches with golden rim-lighting, drifting dust motes)
        2. Storm-Lit Sky Fortress (brooding tempest, diagonal silver rain, forked
           lightning rim-lighting floating citadel towers & amber beacon windows)
        3. Starlit Sky-Whale Sea (velvet starry night, crescent moon, majestic
           bioluminescent cyan/violet celestial sky-whales trailing star-motes)
        4. Floating Lantern Fleet (twilight plum sky, rising warm sky-lanterns,
           distant sister sky-ships & illuminated floating pagoda islets)
        5. Aurora Iceberg Skies (polar night with sweeping emerald & magenta
           aurora curtains, faceted floating glacial icebergs, drifting snow)
    """

    _BASE_REALMS: list[dict[str, Any]] = [
        {
            'kind': 'archipelago',
            'sky_top': (16.0, 88.0, 204.0),
            'sky_mid': (68.0, 158.0, 236.0),
            'sky_bot': (246.0, 212.0, 138.0),
            'cloud_top': (255.0, 250.0, 240.0),
            'cloud_bot': (122.0, 154.0, 206.0),
            'cloud_density': 0.92,
            'ship_tint': (1.02, 1.00, 0.96),
            'steam_col': (252.0, 250.0, 244.0),
            'daylight': 1.0,
            'star_vis': 0.0,
            'searchlight': 0.0,
        },
        {
            'kind': 'canyon',
            'sky_top': (46.0, 18.0, 72.0),
            'sky_mid': (194.0, 62.0, 52.0),
            'sky_bot': (255.0, 174.0, 62.0),
            'cloud_top': (134.0, 56.0, 84.0),
            'cloud_bot': (255.0, 162.0, 80.0),
            'cloud_density': 0.68,
            'ship_tint': (1.08, 0.86, 0.74),
            'steam_col': (255.0, 212.0, 172.0),
            'daylight': 0.62,
            'star_vis': 0.14,
            'searchlight': 0.24,
        },
        {
            'kind': 'storm',
            'sky_top': (8.0, 12.0, 28.0),
            'sky_mid': (20.0, 30.0, 54.0),
            'sky_bot': (14.0, 22.0, 44.0),
            'cloud_top': (44.0, 54.0, 82.0),
            'cloud_bot': (12.0, 16.0, 30.0),
            'cloud_density': 0.96,
            'ship_tint': (0.68, 0.76, 0.90),
            'steam_col': (158.0, 174.0, 204.0),
            'daylight': 0.12,
            'star_vis': 0.0,
            'searchlight': 1.0,
        },
        {
            'kind': 'whales',
            'sky_top': (4.0, 6.0, 22.0),
            'sky_mid': (10.0, 18.0, 48.0),
            'sky_bot': (22.0, 42.0, 82.0),
            'cloud_top': (102.0, 128.0, 174.0),
            'cloud_bot': (18.0, 28.0, 58.0),
            'cloud_density': 0.58,
            'ship_tint': (0.76, 0.86, 1.00),
            'steam_col': (180.0, 210.0, 244.0),
            'daylight': 0.14,
            'star_vis': 1.0,
            'searchlight': 0.88,
        },
        {
            'kind': 'lanterns',
            'sky_top': (14.0, 10.0, 38.0),
            'sky_mid': (48.0, 20.0, 66.0),
            'sky_bot': (112.0, 46.0, 72.0),
            'cloud_top': (92.0, 54.0, 96.0),
            'cloud_bot': (36.0, 20.0, 50.0),
            'cloud_density': 0.46,
            'ship_tint': (0.96, 0.80, 0.74),
            'steam_col': (232.0, 194.0, 176.0),
            'daylight': 0.22,
            'star_vis': 0.68,
            'searchlight': 0.64,
        },
        {
            'kind': 'aurora',
            'sky_top': (4.0, 10.0, 24.0),
            'sky_mid': (8.0, 28.0, 48.0),
            'sky_bot': (22.0, 66.0, 86.0),
            'cloud_top': (96.0, 168.0, 188.0),
            'cloud_bot': (16.0, 38.0, 60.0),
            'cloud_density': 0.40,
            'ship_tint': (0.78, 0.94, 0.98),
            'steam_col': (198.0, 236.0, 246.0),
            'daylight': 0.18,
            'star_vis': 0.85,
            'searchlight': 0.86,
        },
    ]

    # Curated tasteful atmospheric sky-harmonies for infinite procedural epochs
    # (prevents garish neon-green daytime skies while giving endless fantasy variety!)
    _PROCEDURAL_SKIES: list[dict[str, Any]] = [
        {   # Rose-Gold Alpine Dawn
            'sky_top': (38.0, 44.0, 118.0),
            'sky_mid': (148.0, 76.0, 128.0),
            'sky_bot': (255.0, 186.0, 124.0),
            'cloud_top': (255.0, 232.0, 224.0),
            'cloud_bot': (138.0, 94.0, 146.0),
            'accent_shift': 0.12,
        },
        {   # Turquoise Lagoon Highlands
            'sky_top': (12.0, 72.0, 138.0),
            'sky_mid': (36.0, 152.0, 178.0),
            'sky_bot': (228.0, 236.0, 182.0),
            'cloud_top': (252.0, 252.0, 242.0),
            'cloud_bot': (92.0, 148.0, 178.0),
            'accent_shift': 0.88,
        },
        {   # Amethyst Dreamscape
            'sky_top': (26.0, 14.0, 68.0),
            'sky_mid': (88.0, 36.0, 126.0),
            'sky_bot': (224.0, 122.0, 154.0),
            'cloud_top': (246.0, 206.0, 236.0),
            'cloud_bot': (98.0, 56.0, 128.0),
            'accent_shift': 0.74,
        },
        {   # Copper-Indigo Mirage
            'sky_top': (18.0, 26.0, 68.0),
            'sky_mid': (94.0, 58.0, 96.0),
            'sky_bot': (242.0, 146.0, 78.0),
            'cloud_top': (252.0, 204.0, 156.0),
            'cloud_bot': (76.0, 54.0, 94.0),
            'accent_shift': 0.08,
        },
        {   # Deep Sapphire-Jade Mystic Night
            'sky_top': (4.0, 14.0, 34.0),
            'sky_mid': (12.0, 44.0, 72.0),
            'sky_bot': (36.0, 102.0, 118.0),
            'cloud_top': (118.0, 186.0, 196.0),
            'cloud_bot': (20.0, 48.0, 74.0),
            'accent_shift': 0.36,
        },
        {   # Crimson-Violet Eclipse
            'sky_top': (24.0, 8.0, 36.0),
            'sky_mid': (92.0, 22.0, 58.0),
            'sky_bot': (206.0, 74.0, 68.0),
            'cloud_top': (218.0, 112.0, 116.0),
            'cloud_bot': (64.0, 22.0, 54.0),
            'accent_shift': 0.62,
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0
        self.__world_x = 0.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__w1 = w - 1
        self.__h1 = h - 1
        self.__stride = w * 3
        self.__scale_x = w / 64.0
        self.__scale_y = h / 32.0

        cfg_tick = Config.get('screensavers.configs.airship.tick_sleep', 0.033)
        tick_sleep = self.get_tick_sleep()
        if cfg_tick is not None and float(cfg_tick) > 0:
            self.__dt = float(cfg_tick)
        elif tick_sleep is not None and tick_sleep > 0:
            self.__dt = float(tick_sleep)
        else:
            self.__dt = 0.033

        cfg_speed = Config.get('screensavers.configs.airship.cruise_speed', 1.0)
        speed_mult = max(0.2, float(cfg_speed) if cfg_speed is not None else 1.0)
        cfg_dur = Config.get('screensavers.configs.airship.realm_duration', 15.0)
        realm_duration = max(4.0, float(cfg_dur) if cfg_dur is not None else 15.0)

        self.__time = 0.0
        self.__cruise_speed = 9.0 * speed_mult * self.__scale_x
        self.__realm_span = self.__cruise_speed * realm_duration
        self.__world_x = 0.0

        # Precomputed float32 coordinate grids & sky/backdrop lookup tables
        gy_f32, gx_f32 = np.mgrid[0:h, 0:w].astype(np.float32)
        self.__gy_i = np.arange(h, dtype=np.int32)[:, np.newaxis]
        self.__x_1d = np.arange(w, dtype=np.float32)

        # Sky gradient row weights (h, 1, 1) float32 for instant realm gradient baking
        yf = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, np.newaxis]
        upper = np.clip(yf * np.float32(2.0), _F32_ZERO, _F32_ONE)
        lower = np.clip((yf - np.float32(0.5)) * np.float32(2.0), _F32_ZERO, _F32_ONE)
        is_upper = yf < np.float32(0.5)
        self.__sky_w_top = np.where(is_upper, _F32_ONE - upper, _F32_ZERO)[:, :, np.newaxis]
        self.__sky_w_mid = np.where(is_upper, upper, _F32_ONE - lower)[:, :, np.newaxis]
        self.__sky_w_bot = np.where(is_upper, _F32_ZERO, lower)[:, :, np.newaxis]
        self.__sky_grad_buf = np.empty((h, 1, 3), dtype=np.float32)

        # Precompute static celestial masks (tight bounding boxes!)
        # 1. Archipelago sun
        sx_a, sy_a = np.float32(w * 0.86), np.float32(h * 0.17)
        sd2_a = (gx_f32 - sx_a) ** 2 + (gy_f32 - sy_a) ** 2
        halo_a = np.exp(-sd2_a / np.float32(max(18.0, (w * 0.14) ** 2))) * np.float32(0.42)
        core_a = np.clip(
            (np.float32(2.4 * self.__scale_y) - np.sqrt(sd2_a)) / np.float32(1.1),
            _F32_ZERO,
            _F32_ONE,
        ) * np.float32(0.95)
        self.__arch_sun_bbox, self.__arch_sun_mask = self.__pack_scalar_mask(halo_a + core_a, 0.002)

        # 2. Canyon sunset sun
        sx_c, sy_c = np.float32(w * 0.72), np.float32(h * 0.62)
        sd2_c = (gx_f32 - sx_c) ** 2 + (gy_f32 - sy_c) ** 2
        sun_r_c = np.float32(max(2.2, 4.2 * self.__scale_y))
        halo_c = np.exp(-sd2_c / np.float32(max(28.0, (w * 0.18) ** 2))) * np.float32(0.48)
        disk_c = np.clip((sun_r_c - np.sqrt(sd2_c)) / np.float32(1.1), _F32_ZERO, _F32_ONE) * np.float32(0.88)
        self.__canyon_sun_bbox, self.__canyon_sun_mask = self.__pack_scalar_mask(halo_c + disk_c, 0.002)

        # Canyon mesa ridge constants
        self.__mesa_inv_scale = np.float32(1.0 / max(1.0, 10.0 * self.__scale_x))
        self.__mesa_min_y = int(h * 0.48)

        # 3. Crescent moon (Starlit Sky-Whale Sea)
        mx_m, my_m = np.float32(w * 0.85), np.float32(h * 0.20)
        mr_m = np.float32(max(1.8, 3.0 * self.__scale_y))
        mdx = gx_f32 - mx_m
        mdy = gy_f32 - my_m
        mdist = np.sqrt(mdx * mdx + mdy * mdy)
        halo_m = np.exp(-(mdist * mdist) / np.float32(max(18.0, (float(mr_m) * 3.4) ** 2))) * np.float32(0.34)
        m_disk = np.clip((mr_m + np.float32(0.45) - mdist) / np.float32(0.9), _F32_ZERO, _F32_ONE)
        s_dist = np.sqrt((mdx + mr_m * np.float32(0.56)) ** 2 + (mdy + mr_m * np.float32(0.14)) ** 2)
        cres = m_disk * np.clip((s_dist - mr_m * np.float32(0.78)) / np.float32(0.75), _F32_ZERO, _F32_ONE)
        self.__moon_bbox, self.__moon_mask = self.__pack_scalar_mask(halo_m + cres * np.float32(0.96), 0.002)

        # 4. Aurora 1D x/y precomputed arrays (avoids 32x redundant 2D trig!)
        aur_nx = self.__x_1d / np.float32(max(1.0, float(w)))
        aur_ny_full = (np.arange(h, dtype=np.float32) / np.float32(max(1.0, float(h))))[:, np.newaxis]
        self.__aur_h = min(h, int(math.ceil(h * 0.88)) + 1)
        self.__aur_ny = np.ascontiguousarray(aur_ny_full[:self.__aur_h], dtype=np.float32)
        self.__aur_vert_mix = np.ascontiguousarray(
            np.clip((np.float32(0.52) - self.__aur_ny) * np.float32(1.75), _F32_ZERO, _F32_ONE)[:, :, np.newaxis],
            dtype=np.float32,
        )
        self.__aur_nx56 = np.ascontiguousarray(aur_nx * np.float32(5.6), dtype=np.float32)
        self.__aur_nx82 = np.ascontiguousarray(aur_nx * np.float32(8.2) + np.float32(1.4), dtype=np.float32)
        self.__aur_nx22 = np.ascontiguousarray(
            aur_nx * np.float32(22.0) + np.sin(aur_nx * np.float32(5.0)) * np.float32(1.6),
            dtype=np.float32,
        )
        self.__aur_nx30 = np.ascontiguousarray(aur_nx * np.float32(30.0) + np.float32(0.8), dtype=np.float32)
        self.__aur_inv_sq1_neg = np.float32(-1.0 / (0.26 * 0.26))
        self.__aur_inv_sq1_pos = np.float32(-1.0 / (0.09 * 0.09))
        self.__aur_inv_sq2_neg = np.float32(-1.0 / (0.20 * 0.20))
        self.__aur_inv_sq2_pos = np.float32(-1.0 / (0.08 * 0.08))
        self.__aur_d1 = np.empty((self.__aur_h, w), dtype=np.float32)
        self.__aur_d2 = np.empty((self.__aur_h, w), dtype=np.float32)
        self.__aur_env = np.empty((self.__aur_h, w), dtype=np.float32)
        self.__aur_tmp = np.empty((self.__aur_h, w), dtype=np.float32)

        # 5. Precomputed volumetric searchlight cone lightmap (integer offset from nose!)
        cone_len = 23.0 * self.__scale_x
        sl_ox1 = int(math.ceil(cone_len)) + 1
        sl_oy0 = int(math.floor(-7.0 * self.__scale_y))
        sl_oy1 = int(math.ceil(8.0 * self.__scale_y)) + 1
        sl_dx = np.arange(0, sl_ox1, dtype=np.float32)[np.newaxis, :]
        sl_dy = np.arange(sl_oy0, sl_oy1, dtype=np.float32)[:, np.newaxis] - sl_dx * np.float32(0.05)
        sl_dist_f = np.clip(sl_dx / np.float32(max(1.0, cone_len)), _F32_ZERO, _F32_ONE)
        sl_half_spread = np.maximum(np.float32(0.55), np.float32(0.72) + sl_dx * np.float32(0.24))
        sl_in_cone = np.exp(-((sl_dy / sl_half_spread) ** 2) * np.float32(1.45))
        sl_beam = sl_in_cone * ((_F32_ONE - sl_dist_f) ** np.float32(1.45)) * np.float32(0.54)
        self.__searchlight_oy0 = sl_oy0
        self.__searchlight_rgb = np.ascontiguousarray(
            sl_beam[:, :, np.newaxis] * _SEARCHLIGHT_COL,
            dtype=np.float32,
        )
        self.__sl_cache_a = -1.0
        self.__sl_scaled = np.empty_like(self.__searchlight_rgb)

        # Scratch matrix for cloud color transform & hero/mini tint caches
        self.__cloud_C = np.empty((2, 3), dtype=np.float32)
        self.__hero_tint_key: tuple[float, float, float] | None = None
        self.__hero_premul = np.empty((7, 11, 3), dtype=np.float32)
        self.__hero_dyn_cols: tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
        ] = (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        self.__mini_tint_key: tuple[float, float, float] | None = None
        self.__mini_premul = np.empty((4, 7, 3), dtype=np.float32)
        self.__mini_dyn_cols: tuple[
            tuple[float, float, float],
            tuple[float, float, float],
        ] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

        # Infinite procedural realm cache (bounded O(1))
        self.__realm_cache: dict[int, dict[str, Any]] = {}
        self.__epoch_orders: dict[int, list[int]] = {}
        self.__epoch_seeds: dict[int, int] = {}

        # Hero airship motion state (anchored gracefully around x~18..21, y~13..16 on 64x32)
        self.__ship_base_x = w * 0.29
        self.__ship_base_y = h * 0.44
        self.__ship_x = self.__ship_base_x
        self.__ship_y = self.__ship_base_y
        self.__ship_vy = 0.0
        self.__prop_phase = 0.0
        self.__steam_timer = 0.0
        # Compact list entries: [x, y, vx, vy, age, life, r]
        self.__steam_puffs: list[list[float]] = []

        # Pre-seed curling steam puffs so frame 0..60 looks immediately alive in flight
        for i in range(6):
            age = i * 0.22
            self.__steam_puffs.append([
                self.__ship_x - (3.0 + age * 8.2) * self.__scale_x,
                self.__ship_y - (0.8 + age * 1.9) * self.__scale_y,
                -7.4 * self.__scale_x,
                -1.6 * self.__scale_y,
                age,
                1.50,
                0.55 + age * 0.55,
            ])

        # Multi-layer parallax clouds (far, midground behind landmarks, wispy foreground in front)
        self.__clouds: list[dict[str, Any]] = []
        self.__clouds_by_layer: list[list[dict[str, Any]]] = [[], [], []]
        n_far = 5 if w >= 48 else 3
        n_mid = 5 if w >= 48 else 3
        n_fg = 3 if w >= 48 else 2
        for i in range(n_far):
            cl: dict[str, Any] = {
                'layer': 0,
                'x': (i + random.uniform(0.0, 0.7)) * (w / float(n_far)),
                'y': random.uniform(h * 0.60, h * 0.90),
                'rx': random.uniform(7.0, 12.0) * self.__scale_x,
                'ry': random.uniform(2.0, 3.4) * self.__scale_y,
                'speed': random.uniform(0.24, 0.36),
                'puffs': random.choice([2, 3]),
            }
            self.__bake_cloud(cl)
            self.__clouds.append(cl)
            self.__clouds_by_layer[0].append(cl)
        for i in range(n_mid):
            cl = {
                'layer': 1,
                'x': (i + random.uniform(0.0, 0.8)) * (w / float(n_mid)),
                'y': random.uniform(h * 0.14, h * 0.76),
                'rx': random.uniform(5.0, 9.2) * self.__scale_x,
                'ry': random.uniform(1.7, 2.8) * self.__scale_y,
                'speed': random.uniform(0.52, 0.72),
                'puffs': random.choice([2, 3]),
            }
            self.__bake_cloud(cl)
            self.__clouds.append(cl)
            self.__clouds_by_layer[1].append(cl)
        for i in range(n_fg):
            cl = {
                'layer': 2,
                'x': (i + 0.5) * (w / float(n_fg)) + random.uniform(-4.0, 4.0),
                'y': random.uniform(h * 0.28, h * 0.88),
                'rx': random.uniform(5.8, 9.8) * self.__scale_x,
                'ry': random.uniform(1.4, 2.2) * self.__scale_y,
                'speed': random.uniform(1.25, 1.55),
                'puffs': 2,
            }
            self.__bake_cloud(cl)
            self.__clouds.append(cl)
            self.__clouds_by_layer[2].append(cl)

        # Well-spaced starfield (fixed Y precomputed into row offsets & bilinear Y weights!)
        # Each entry: [x, depth, rb, gb, bb, phase, speed, y0_row, y1_row, fy, ify, y0_ok, y1_ok]
        self.__stars: list[list[Any]] = []
        n_stars = max(18, int(w * h / 44))
        for _ in range(n_stars):
            tint = random.choice([
                (235.0, 244.0, 255.0),
                (255.0, 244.0, 212.0),
                (186.0, 224.0, 255.0),
                (255.0, 214.0, 236.0),
            ])
            sx_st = random.uniform(0.0, float(w))
            sy_st = random.uniform(0.5, h * 0.72)
            depth_st = random.uniform(0.05, 0.14)
            base_b = random.uniform(0.38, 0.94)
            phase_st = random.uniform(0.0, 2.0 * math.pi)
            speed_st = random.uniform(1.4, 3.4)
            y0_st = math.floor(sy_st)
            fy_st = sy_st - y0_st
            self.__stars.append([
                sx_st,
                depth_st,
                tint[0] * base_b,
                tint[1] * base_b,
                tint[2] * base_b,
                phase_st,
                speed_st,
                y0_st * self.__stride,
                (y0_st + 1) * self.__stride,
                fy_st,
                1.0 - fy_st,
                0 <= y0_st < h,
                0 <= y0_st + 1 < h,
            ])

        # Realm 0: Floating mossy sky-islands (windmill, cottage, tower) + sky-birds
        self.__islands: list[dict[str, Any]] = [
            {
                'x': w * 0.84,
                'y': h * 0.62,
                'w': 13.0 * self.__scale_x,
                'h': 5.8 * self.__scale_y,
                'kind': 'windmill',
                'speed': 0.64,
                'has_waterfall': True,
                'phase': 0.4,
                'baked_hs': None,
            },
            {
                'x': w * 0.36,
                'y': h * 0.78,
                'w': 11.0 * self.__scale_x,
                'h': 4.8 * self.__scale_y,
                'kind': 'cottage',
                'speed': 0.50,
                'has_waterfall': False,
                'phase': 2.1,
                'baked_hs': None,
            },
            {
                'x': w * 1.24,
                'y': h * 0.52,
                'w': 10.5 * self.__scale_x,
                'h': 5.2 * self.__scale_y,
                'kind': 'tower',
                'speed': 0.44,
                'has_waterfall': True,
                'phase': 4.0,
                'baked_hs': None,
            },
        ]
        self.__birds: list[dict[str, float]] = []
        for i in range(4 if w >= 48 else 2):
            self.__birds.append({
                'x': w * (0.68 + i * 0.055),
                'y': h * (0.14 + (i % 2) * 0.065 + i * 0.015),
                'vx': -random.uniform(2.8, 3.8) * self.__scale_x,
                'phase': i * 1.35,
                'speed': random.uniform(7.0, 9.2),
            })

        # Realm 1: Crimson canyon floating sandstone arches & spires
        self.__arches: list[dict[str, Any]] = [
            {
                'x': w * 0.78,
                'y': h * 0.66,
                'w': 16.0 * self.__scale_x,
                'h': 9.0 * self.__scale_y,
                'is_arch': True,
                'speed': 0.68,
                'phase': 0.5,
                'baked_hs': None,
            },
            {
                'x': w * 0.26,
                'y': h * 0.72,
                'w': 8.5 * self.__scale_x,
                'h': 9.0 * self.__scale_y,
                'is_arch': False,
                'speed': 0.52,
                'phase': 2.3,
                'baked_hs': None,
            },
            {
                'x': w * 1.26,
                'y': h * 0.60,
                'w': 14.5 * self.__scale_x,
                'h': 8.5 * self.__scale_y,
                'is_arch': True,
                'speed': 0.62,
                'phase': 4.1,
                'baked_hs': None,
            },
        ]

        # Realm 2: Storm-lit floating fortress towers + lightning
        self.__fortresses: list[dict[str, Any]] = [
            {
                'x': w * 0.76,
                'y': h * 0.66,
                'w': 16.0 * self.__scale_x,
                'h': 10.5 * self.__scale_y,
                'style': 0,
                'speed': 0.56,
                'phase': 0.3,
                'baked_hs': None,
            },
            {
                'x': w * 0.25,
                'y': h * 0.76,
                'w': 11.5 * self.__scale_x,
                'h': 8.5 * self.__scale_y,
                'style': 1,
                'speed': 0.42,
                'phase': 2.4,
                'baked_hs': None,
            },
            {
                'x': w * 1.26,
                'y': h * 0.58,
                'w': 14.0 * self.__scale_x,
                'h': 9.5 * self.__scale_y,
                'style': 0,
                'speed': 0.50,
                'phase': 4.1,
                'baked_hs': None,
            },
        ]
        self.__lightning_alpha = 0.0
        self.__lightning_pts: list[tuple[float, float]] = []
        self.__lightning_fork: list[tuple[float, float]] = []
        self.__next_lightning = 0.4

        # Realm 3: Bioluminescent celestial sky-whales in clean flight lanes (never crowding airship!)
        self.__whales: list[dict[str, Any]] = [
            {
                'x': w * 0.76,
                'y': h * 0.72,  # Hero giant celestial whale gliding serenely below the ship!
                'len': 17.5 * self.__scale_x,
                'h': 2.75 * self.__scale_y,
                'speed': -0.24,
                'phase': 0.3,
                'lane': 'low',
                'hue_off': 0.0,
            },
            {
                'x': w * 0.56,
                'y': h * 0.22,  # Graceful companion whale gliding high under the stars!
                'len': 10.5 * self.__scale_x,
                'h': 1.75 * self.__scale_y,
                'speed': -0.36,
                'phase': 2.7,
                'lane': 'high',
                'hue_off': 0.07,
            },
        ]
        for wh in self.__whales:
            self.__precompute_whale_geom(wh)
        self.__whale_motes: list[dict[str, float]] = []

        # Realm 4: Floating lantern fleet (pagoda islets, sister sky-ships & rising lanterns)
        self.__pagodas: list[dict[str, Any]] = [
            {'x': w * 0.80, 'y': h * 0.74, 'w': 11.0 * self.__scale_x, 'speed': 0.54, 'tiers': 2, 'baked_hs': None},
            {'x': w * 0.42, 'y': h * 0.82, 'w': 9.5 * self.__scale_x, 'speed': 0.44, 'tiers': 2, 'baked_hs': None},
            {'x': w * 1.18, 'y': h * 0.68, 'w': 10.0 * self.__scale_x, 'speed': 0.50, 'tiers': 2, 'baked_hs': None},
        ]
        self.__sister_ships: list[dict[str, Any]] = [
            {'x': w * 0.74, 'y': h * 0.25, 'speed': 0.24, 'kind': 'blimp', 'phase': 0.5},
            {'x': w * 0.46, 'y': h * 0.20, 'speed': 0.32, 'kind': 'junk', 'phase': 2.1},
            {'x': w * 0.96, 'y': h * 0.42, 'speed': 0.38, 'kind': 'junk', 'phase': 4.2},
            {'x': w * 0.14, 'y': h * 0.22, 'speed': 0.28, 'kind': 'blimp', 'phase': 1.3},
        ]
        self.__sister_baked_hs: float | None = None
        self.__sister_sprites: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]] = {}

        # Compact lantern entries: [x, y, vy, speed, sway_p, sway_a, col, baked_hs, scol]
        self.__lanterns: list[list[Any]] = []
        self.__lanterns_bg: list[list[Any]] = []
        self.__lanterns_fg: list[list[Any]] = []
        for _ in range(18 if w >= 48 else 9):
            lx_0 = random.uniform(0.0, float(w))
            ly_0 = random.uniform(0.0, float(h))
            lvy_0 = -random.uniform(1.2, 2.8) * self.__scale_y
            lsp_0 = random.uniform(0.32, 0.90)
            lsw_p = random.uniform(0.0, 2.0 * math.pi)
            lsw_a = random.uniform(0.5, 1.5) * self.__scale_x
            lfg = random.random() < 0.28
            lcol = random.choice([
                (255.0, 176.0, 64.0),
                (255.0, 132.0, 56.0),
                (255.0, 208.0, 98.0),
            ])
            lan: list[Any] = [lx_0, ly_0, lvy_0, lsp_0, lsw_p, lsw_a, lcol, None, lcol]
            self.__lanterns.append(lan)
            if lfg:
                self.__lanterns_fg.append(lan)
            else:
                self.__lanterns_bg.append(lan)

        # Realm 5: Floating crystalline glacial icebergs
        self.__icebergs: list[dict[str, Any]] = [
            {
                'x': w * 0.76,
                'y': h * 0.68,
                'w': 15.0 * self.__scale_x,
                'h': 8.2 * self.__scale_y,
                'speed': 0.60,
                'seed': 1,
                'baked_hs': None,
            },
            {
                'x': w * 0.26,
                'y': h * 0.78,
                'w': 11.0 * self.__scale_x,
                'h': 6.4 * self.__scale_y,
                'speed': 0.46,
                'seed': 2,
                'baked_hs': None,
            },
            {
                'x': w * 1.24,
                'y': h * 0.60,
                'w': 13.0 * self.__scale_x,
                'h': 7.2 * self.__scale_y,
                'speed': 0.54,
                'seed': 3,
                'baked_hs': None,
            },
        ]

        # Shared ambient weather/particle pool (dust motes, rain, snow, stardust)
        # Compact entries: [x, y, speed, phase]
        self.__particles: list[list[float]] = []
        self.__particles_bg: list[list[float]] = []
        self.__particles_fg: list[list[float]] = []
        for _ in range(28 if w >= 48 else 14):
            px_0 = random.uniform(0.0, float(w))
            py_0 = random.uniform(0.0, float(h))
            psp_0 = random.uniform(0.65, 1.45)
            pph_0 = random.uniform(0.0, 2.0 * math.pi)
            pfg = random.random() < 0.48
            p: list[float] = [px_0, py_0, psp_0, pph_0]
            self.__particles.append(p)
            if pfg:
                self.__particles_fg.append(p)
            else:
                self.__particles_bg.append(p)

        # Reusable float32 canvas buffer + zero-copy flat memoryview for fast sparse writes
        self.__canvas = np.zeros((h, w, 3), dtype=np.float32)
        self.__canvas_mv: Any = memoryview(self.__canvas.reshape(-1))

        # Pre-bake all 6 handcrafted base realms (hs=0.0) so runtime has zero first-frame spikes!
        for r_idx in range(len(self._BASE_REALMS)):
            self.__get_realm(r_idx)
        for isl in self.__islands:
            self.__bake_island_sprite(isl, 0.0)
        for ar in self.__arches:
            self.__bake_canyon_arch(ar, 0.0)
        for ft in self.__fortresses:
            self.__bake_storm_fortress(ft, 0.0)
        for wh in self.__whales:
            self.__bake_whale_frames(wh, float(wh['hue_off']))
        self.__bake_sister_sprites(0.0)
        for pg in self.__pagodas:
            self.__bake_pagoda_islet(pg, 0.0)
        for ib in self.__icebergs:
            self.__bake_glacial_iceberg(ib, 0.0)

    # ------------------------------------------------------------------
    # PRECOMPUTATION & SPRITE BAKING HELPERS
    # ------------------------------------------------------------------

    @staticmethod
    def __pack_scalar_mask(
        mask_2d: np.ndarray,
        threshold: float,
    ) -> tuple[tuple[int, int, int, int], np.ndarray]:
        nz = mask_2d > threshold
        if not np.any(nz):
            return (0, 0, 0, 0), np.zeros((0, 0, 1), dtype=np.float32)
        ys = np.flatnonzero(nz.any(axis=1))
        xs = np.flatnonzero(nz.any(axis=0))
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        sub = np.ascontiguousarray(mask_2d[y0:y1, x0:x1, np.newaxis], dtype=np.float32)
        return (y0, y1, x0, x1), sub

    def __bake_cloud(self, cl: dict[str, Any]):
        """Pre-rasterize 4 subpixel x-phases of a cloud into compact float32 stamps."""
        cy = float(cl['y'])
        cy_i = int(math.floor(cy))
        cy_frac = np.float32(cy - cy_i)
        rx = np.float32(max(1.2, float(cl['rx'])))
        ry = np.float32(max(0.9, float(cl['ry'])))
        puffs = int(cl['puffs'])

        ox_min = int(math.floor(-float(rx) * 1.35))
        ox_max = int(math.ceil(float(rx) * 1.55 + 1.0))
        oy_min = int(math.floor(-float(ry) * 1.35))
        oy_max = int(math.ceil(float(ry) * 1.15 + 1.0))

        ox_arr = np.arange(ox_min, ox_max + 1, dtype=np.float32)[np.newaxis, :]
        oy_arr = np.arange(oy_min, oy_max + 1, dtype=np.float32)[:, np.newaxis]
        dy = (oy_arr - cy_frac) / ry
        dy_sq = dy * dy
        dy2_sq = ((dy + np.float32(0.24)) / np.float32(0.82)) ** 2
        dy3_sq = ((dy + np.float32(0.16)) / np.float32(0.78)) ** 2 if puffs >= 3 else None
        shade_full = np.clip(np.float32(0.56) - dy * np.float32(0.48), _F32_ZERO, _F32_ONE)

        phases: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
        for p in range(4):
            fx = np.float32(p * 0.25)
            dx = (ox_arr - fx) / rx
            d = dx * dx + dy_sq
            d2 = ((dx - np.float32(0.52)) / np.float32(0.72)) ** 2 + dy2_sq
            np.minimum(d, d2, out=d)
            if dy3_sq is not None:
                d3 = ((dx + np.float32(0.52)) / np.float32(0.68)) ** 2 + dy3_sq
                np.minimum(d, d3, out=d)
            mask0 = np.clip((_F32_ONE - d) * np.float32(1.45), _F32_ZERO, _F32_ONE)
            nz = mask0 > np.float32(0.002)
            if not np.any(nz):
                z1 = np.zeros((1, 1, 1), dtype=np.float32)
                z2 = np.zeros((1, 1, 2), dtype=np.float32)
                phases.append((0, 0, 0, 0, z1, z2))
                continue
            ys = np.flatnonzero(nz.any(axis=1))
            xs = np.flatnonzero(nz.any(axis=0))
            y0, y1 = int(ys[0]), int(ys[-1]) + 1
            x0, x1 = int(xs[0]), int(xs[-1]) + 1
            m_trim = mask0[y0:y1, x0:x1]
            sh_trim = shade_full[y0:y1, :]
            m_3d = np.ascontiguousarray(m_trim[:, :, np.newaxis], dtype=np.float32)
            w_2c = np.empty((y1 - y0, x1 - x0, 2), dtype=np.float32)
            w_2c[:, :, 0] = m_trim
            w_2c[:, :, 1] = m_trim * sh_trim
            phases.append((ox_min + x0, oy_min + y0, y1 - y0, x1 - x0, m_3d, w_2c))

        cl['cy_i'] = cy_i
        cl['phases'] = phases
        cl['cache_key'] = None
        cache_slots: list[Any] = [None, None, None, None]
        cl['cache_data'] = cache_slots

    def __precompute_whale_geom(self, wh: dict[str, Any]):
        """Precompute static spine contour, cross-sections, and fin samples for a sky-whale."""
        length = max(5.5, float(wh['len']))
        max_r = max(1.1, float(wh['h']))
        ph = float(wh['phase'])
        n_steps = max(10, int(round(length * 1.5)))

        steps: list[tuple[Any, ...]] = []
        for i in range(n_steps + 1):
            s = i / float(n_steps)
            px_off = (0.48 - s) * length
            swim_amp = (0.14 + 0.72 * s * s) * max_r
            swim_ph = ph - s * 4.0
            arch = -0.28 * max_r * math.sin(s * math.pi)
            pulse_ph = ph - s * 5.0

            if s < 0.24:
                u_h = s / 0.24
                rad = max_r * (0.18 + 0.82 * math.sin(u_h * math.pi * 0.5))
            elif s < 0.80:
                u_b = (s - 0.24) / 0.56
                rad = max_r * (1.0 - 0.78 * (u_b ** 1.20))
            else:
                u_t = (s - 0.80) / 0.20
                rad = max_r * (0.22 + 0.88 * (u_t ** 0.85))

            is_fluke = s >= 0.82
            if is_fluke:
                u_f = (s - 0.82) / 0.18
                fluke_span = max_r * (0.25 + 1.05 * u_f) * 0.82
                draw_hub = u_f < 0.45
                body_rows: tuple[tuple[int, int], ...] = ()
            else:
                fluke_span = 0.0
                draw_hub = False
                r_int = max(0, int(math.ceil(rad)))
                inv_rad = 1.0 / max(0.6, rad)
                rows: list[tuple[int, int]] = []
                for oy in range(-r_int, r_int + 1):
                    if abs(oy) > rad + 0.20:
                        continue
                    v_norm = oy * inv_rad
                    if v_norm > 0.30:
                        kind = 2  # glow_cyan * (0.80 + 0.20 * pulse)
                    elif v_norm < -0.22:
                        kind = 0  # body_top
                    else:
                        kind = 1  # body_mid
                    rows.append((oy, kind))
                body_rows = tuple(rows)

            has_dorsal = (0.54 <= s <= 0.62) and (max_r >= 1.8)
            dorsal_oy = -rad - 0.45 if has_dorsal else 0.0
            has_rune = (0.20 < s < 0.72) and (i % 4 == 0)
            rune_ph = i * 1.1 + ph

            steps.append((
                px_off,
                swim_amp,
                swim_ph,
                arch,
                pulse_ph,
                is_fluke,
                fluke_span,
                draw_hub,
                body_rows,
                has_dorsal,
                dorsal_oy,
                has_rune,
                rune_ph,
            ))

        fin_len = max(2.2, max_r * 1.55)
        fin_samples: list[tuple[float, float, float, float, float]] = []
        for k in range(1, int(fin_len) + 2):
            f = k / (fin_len + 1.0)
            fin_samples.append((
                f * fin_len * 1.05,
                f * fin_len * 0.55,
                0.35 * f,
                1.0 - f * 0.22,
                0.86 * (1.0 - f * 0.18),
            ))

        wh['steps'] = tuple(steps)
        wh['rune_steps'] = tuple(
            (st[0], st[1], st[2], st[3], st[12])
            for st in steps
            if st[11]
        )
        wh['fin_samples'] = tuple(fin_samples)
        wh['fin_x_off'] = 0.12 * length
        wh['fin_y_off'] = max_r * 0.65
        wh['eye_x_off'] = 0.30 * length
        wh['eye_y_off'] = -max_r * 0.08
        wh['baked_hs'] = None
        wh['frames'] = ()
        wh['glow_cyan'] = (74.0, 248.0, 255.0)

    def __bake_whale_frames(self, wh: dict[str, Any], hs_w: float):
        """Pre-bake 24 animated swim-cycle frames as exact affine (T, E) sprites (dst = dst*T + E)."""
        length = max(5.5, float(wh['len']))
        max_r = max(1.1, float(wh['h']))
        ph = float(wh['phase'])

        bt_r, bt_g, bt_b = _shift_rgb_hue((44.0, 56.0, 152.0), hs_w)
        bm_r, bm_g, bm_b = _shift_rgb_hue((108.0, 74.0, 224.0), hs_w)
        gc_r, gc_g, gc_b = _shift_rgb_hue((74.0, 248.0, 255.0), hs_w)
        gv_r, gv_g, gv_b = _shift_rgb_hue((222.0, 114.0, 255.0), hs_w)
        er, eg, eb = _COL_WHALE_EYE

        ox_min = int(math.floor(-0.55 * length)) - 2
        ox_max = int(math.ceil(0.52 * length)) + 2
        oy_min = int(math.floor(-max_r * 2.5)) - 2
        oy_max = int(math.ceil(max_r * 2.8)) + 2
        sw = ox_max - ox_min + 1
        sh = oy_max - oy_min + 1

        steps = wh['steps']
        fin_samples = wh['fin_samples']
        fin_x_off = float(wh['fin_x_off'])
        fin_y_off = float(wh['fin_y_off'])
        eye_x_off = float(wh['eye_x_off'])
        eye_y_off = float(wh['eye_y_off'])
        sin = math.sin
        floor = math.floor

        frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
        for k in range(_WHALE_N_FRAMES):
            theta = k * (_TWO_PI / _WHALE_N_FRAMES)
            T = np.ones((sh, sw, 1), dtype=np.float32)
            E = np.zeros((sh, sw, 3), dtype=np.float32)

            def add_local(lx: float, ly: float, r: float, g: float, b: float):
                gx = lx - ox_min
                gy = ly - oy_min
                x0 = floor(gx)
                y0 = floor(gy)
                fx = gx - x0
                fy = gy - y0
                for dy, wy in ((0, 1.0 - fy), (1, fy)):
                    py = y0 + dy
                    if 0 <= py < sh:
                        for dx, wx in ((0, 1.0 - fx), (1, fx)):
                            px = x0 + dx
                            if 0 <= px < sw:
                                wt = wx * wy
                                if wt > 0.01:
                                    E[py, px, 0] += r * wt
                                    E[py, px, 1] += g * wt
                                    E[py, px, 2] += b * wt

            def blend_local(lx: float, ly: float, r: float, g: float, b: float, a: float):
                gx = lx - ox_min
                gy = ly - oy_min
                x0 = floor(gx)
                y0 = floor(gy)
                fx = gx - x0
                fy = gy - y0
                for dy, wy in ((0, 1.0 - fy), (1, fy)):
                    py = y0 + dy
                    if 0 <= py < sh:
                        for dx, wx in ((0, 1.0 - fx), (1, fx)):
                            px = x0 + dx
                            if 0 <= px < sw:
                                aw = wx * wy * a
                                if aw > 0.01:
                                    inv = 1.0 - aw
                                    T[py, px, 0] *= inv
                                    E[py, px, 0] = E[py, px, 0] * inv + r * aw
                                    E[py, px, 1] = E[py, px, 1] * inv + g * aw
                                    E[py, px, 2] = E[py, px, 2] * inv + b * aw

            for (
                px_off,
                swim_amp,
                swim_ph,
                arch,
                pulse_ph,
                is_fluke,
                fluke_span,
                draw_hub,
                body_rows,
                has_dorsal,
                dorsal_oy,
                _has_rune,
                _rune_ph,
            ) in steps:
                # swim_ph = ph - s * 4.0 -> theta + (swim_ph - ph) = theta - s * 4.0
                py_c = sin(theta + swim_ph - ph) * swim_amp + arch
                pulse = 0.82 + 0.18 * sin(theta + pulse_ph - ph)

                gp = 0.15 * pulse
                add_local(px_off, py_c, gc_r * gp, gc_g * gp, gc_b * gp)

                if is_fluke:
                    if draw_hub:
                        blend_local(px_off, py_c, bm_r, bm_g, bm_b, 0.94)
                    blend_local(px_off, py_c - fluke_span, gc_r, gc_g, gc_b, 0.94)
                    blend_local(px_off, py_c + fluke_span, gv_r, gv_g, gv_b, 0.94)
                else:
                    cp = 0.80 + 0.20 * pulse
                    c_r, c_g, c_b = gc_r * cp, gc_g * cp, gc_b * cp
                    for oy, kind in body_rows:
                        if kind == 2:
                            blend_local(px_off, py_c + oy, c_r, c_g, c_b, 0.96)
                        elif kind == 0:
                            blend_local(px_off, py_c + oy, bt_r, bt_g, bt_b, 0.96)
                        else:
                            blend_local(px_off, py_c + oy, bm_r, bm_g, bm_b, 0.96)

                if has_dorsal:
                    blend_local(px_off, py_c + dorsal_oy, gv_r, gv_g, gv_b, 0.85)

            # Sweeping pectoral fin
            fin_y = fin_y_off + sin(theta - 1.4) * 0.35
            fin_wave = sin(theta - 2.2)
            for dx_f, dy_f, wav_f, col_sc, a_sc in fin_samples:
                blend_local(
                    fin_x_off - dx_f,
                    fin_y + dy_f + fin_wave * wav_f,
                    gc_r * col_sc,
                    gc_g * col_sc,
                    gc_b * col_sc,
                    a_sc,
                )

            # Luminous eye
            blend_local(eye_x_off, eye_y_off + sin(theta - 0.6) * 0.20, er, eg, eb, 1.0)

            nz = (T[:, :, 0] < np.float32(0.999)) | (E.max(axis=2) > np.float32(0.05))
            ys = np.flatnonzero(nz.any(axis=1))
            xs = np.flatnonzero(nz.any(axis=0))
            y0, y1 = int(ys[0]), int(ys[-1]) + 1
            x0, x1 = int(xs[0]), int(xs[-1]) + 1
            tr_T = np.ascontiguousarray(T[y0:y1, x0:x1], dtype=np.float32)
            tr_E = np.ascontiguousarray(E[y0:y1, x0:x1], dtype=np.float32)
            tr_1mT = np.ascontiguousarray(_F32_ONE - tr_T, dtype=np.float32)
            frames.append((tr_T, tr_E, tr_1mT, ox_min + x0, oy_min + y0))

        wh['frames'] = tuple(frames)
        wh['glow_cyan'] = (gc_r, gc_g, gc_b)
        wh['baked_hs'] = hs_w

    def __bake_island_sprite(self, isl: dict[str, Any], hs: float):
        """Pre-bake static rock, grass, vines, and building pixels for a floating island."""
        half_w = max(2.5, float(isl['w']) * 0.5)
        rock_h = max(2.0, float(isl['h']))
        phase = float(isl['phase'])
        kind = str(isl['kind'])

        grass_hi = _shift_rgb_hue((98.0, 214.0, 88.0), hs * 0.45)
        grass_dk = _shift_rgb_hue((42.0, 144.0, 62.0), hs * 0.45)
        rock_lit = _shift_rgb_hue((142.0, 114.0, 94.0), hs * 0.35)
        rock_dk = _shift_rgb_hue((78.0, 64.0, 72.0), hs * 0.35)
        vine_col = _shift_rgb_hue((58.0, 168.0, 76.0), hs * 0.45)

        ox_min = min(-int(math.ceil(half_w)) - 1, -4)
        ox_max = max(int(math.ceil(half_w)) + 1, 5)
        oy_min = -6
        oy_max = int(math.ceil(rock_h * 1.15)) + 3
        sw = ox_max - ox_min + 1
        sh = oy_max - oy_min + 1

        rgb = np.zeros((sh, sw, 3), dtype=np.float32)
        a_base = np.zeros((sh, sw, 1), dtype=np.float32)

        def put(ox: int, oy: int, col: tuple[float, float, float], a: float):
            r = oy - oy_min
            c = ox - ox_min
            if 0 <= r < sh and 0 <= c < sw:
                rgb[r, c, 0] = col[0]
                rgb[r, c, 1] = col[1]
                rgb[r, c, 2] = col[2]
                a_base[r, c, 0] = a

        v_len = 2 if self.__h >= 24 else 1
        phase_i = int(phase * 3)
        for ox in range(-int(math.ceil(half_w)), int(math.ceil(half_w)) + 1):
            dx = ox / half_w
            if abs(dx) > 1.0:
                continue
            crag = 0.85 + 0.25 * math.sin(ox * 1.45 + phase)
            depth = max(1, int(round(rock_h * (math.cos(dx * math.pi * 0.5) ** 1.25) * crag)))
            lit = 0.72 if dx > 0.05 else 0.32
            inv_lit = 1.0 - lit
            base_r = rock_dk[0] * inv_lit + rock_lit[0] * lit
            base_g = rock_dk[1] * inv_lit + rock_lit[1] * lit
            base_b = rock_dk[2] * inv_lit + rock_lit[2] * lit
            for oy in range(depth + 1):
                if oy == 0:
                    col = grass_hi if dx > -0.3 else grass_dk
                elif oy == 1 and abs(dx) < 0.78:
                    col = grass_dk if (ox % 2 == 0) else rock_lit
                else:
                    shd = max(0.55, 1.0 - oy * 0.08)
                    col = (base_r * shd, base_g * shd, base_b * shd)
                put(ox, oy, col, 0.98)

            if abs(dx) < 0.65 and (ox + phase_i) % 4 == 0:
                for vy in range(1, v_len + 1):
                    put(ox, depth + vy, vine_col, 0.76 - vy * 0.18)

        if kind == 'windmill':
            wx_off = 1
            th = 4 if self.__h >= 24 else 2
            roof = _shift_rgb_hue((206.0, 62.0, 56.0), hs * 0.4)
            for ty in range(1, th + 1):
                put(wx_off, -ty, roof if ty == th else _COL_WINDMILL_WALL, 0.98)
                if ty < th and self.__w >= 48:
                    put(wx_off - 1, -ty, _COL_WINDMILL_WALL_DK, 0.96)
            if th >= 3:
                put(wx_off, -1, _COL_WINDMILL_WIN, 1.0)
            isl['wm_wx_off'] = wx_off
            isl['wm_th'] = th

        elif kind == 'cottage':
            bx_off = -2
            cw = 4 if self.__w >= 48 else 2
            ch = 2 if self.__h >= 24 else 1
            roof = _shift_rgb_hue((206.0, 66.0, 52.0), hs * 0.4)
            for dx_i in range(cw):
                wcol = _COL_COTTAGE_WALL_DK if dx_i == 0 else _COL_COTTAGE_WALL
                for dy_i in range(1, ch + 1):
                    put(bx_off + dx_i, -dy_i, wcol, 0.98)
            for dx_i in range(-1, cw + 1):
                put(bx_off + dx_i, -ch - 1, roof, 0.98)
            if cw >= 3:
                put(bx_off + 1, -1, _COL_COTTAGE_WIN, 1.0)
                tx = bx_off + cw + 1
                put(tx, -1, _COL_TREE_TRUNK, 1.0)
                put(tx, -2, grass_dk, 1.0)
                put(tx, -3, grass_hi, 1.0)
        else:
            th = 4 if self.__h >= 24 else 2
            cap = _shift_rgb_hue((64.0, 174.0, 156.0), hs * 0.45)
            for ty in range(1, th + 1):
                put(0, -ty, cap if ty == th else _COL_TOWER_STONE, 0.98)
                if ty <= 2 and self.__w >= 48:
                    put(1, -ty, _COL_TOWER_STONE_DK, 0.95)
            put(0, -2, _COL_TOWER_WIN, 1.0)

        isl['sprite'] = _trim_sprite(rgb, a_base, ox_min, oy_min)
        isl['baked_hs'] = hs

    def __bake_canyon_arch(self, ar: dict[str, Any], hs: float):
        """Pre-bake a flat-topped floating sandstone arch or monolith spire."""
        half_w = max(3.0, float(ar['w']) * 0.5)
        arch_h = max(3.5, float(ar['h']))
        is_arch = bool(ar['is_arch'])
        phase = float(ar['phase'])

        rock_dk = _shift_rgb_hue((96.0, 26.0, 38.0), hs * 0.5)
        rock_mid = _shift_rgb_hue((176.0, 58.0, 44.0), hs * 0.5)
        rim_gold = _shift_rgb_hue((255.0, 192.0, 86.0), hs * 0.35)

        top_y_rel = -arch_h * 0.45
        ox_min = -int(math.ceil(half_w))
        ox_max = int(math.ceil(half_w))
        oy_min = int(math.floor(top_y_rel - arch_h * 0.25 - 1.0))
        oy_max = int(math.ceil(arch_h * 0.65))
        sw = ox_max - ox_min + 1
        sh = oy_max - oy_min + 1

        rgb = np.zeros((sh, sw, 3), dtype=np.float32)
        a_base = np.zeros((sh, sw, 1), dtype=np.float32)

        arch_open_top = top_y_rel + max(1.8, arch_h * 0.26)
        for ox in range(ox_min, ox_max + 1):
            dx = ox / half_w
            if abs(dx) > 1.0:
                continue
            if is_arch:
                local_top = top_y_rel + (0.9 * (dx * dx) if abs(dx) > 0.62 else 0.0)
                pillar_weight = 0.45 + 0.65 * math.exp(-((abs(dx) - 0.62) / 0.34) ** 2)
                crag = 0.86 + 0.22 * math.sin(ox * 1.5 + phase)
                local_bot = arch_h * 0.54 * pillar_weight * math.cos(dx * math.pi * 0.46) * crag
            else:
                spire_taper = max(0.0, 1.0 - abs(dx) * 1.15)
                local_top = top_y_rel - arch_h * 0.22 * (
                    1.0 if abs(dx) < 0.45 else max(0.0, 1.0 - (abs(dx) - 0.45) * 2.2)
                )
                local_bot = arch_h * 0.55 * (spire_taper ** 0.8) * (0.88 + 0.2 * math.sin(ox * 1.9))

            lit = 0.68 if dx > -0.10 else 0.24
            inv_lit = 1.0 - lit
            base_r = rock_dk[0] * inv_lit + rock_mid[0] * lit
            base_g = rock_dk[1] * inv_lit + rock_mid[1] * lit
            base_b = rock_dk[2] * inv_lit + rock_mid[2] * lit

            c = ox - ox_min
            for oy in range(oy_min, oy_max + 1):
                if oy < local_top or oy > local_bot:
                    continue
                if is_arch and abs(dx) < 0.42:
                    vault_y = arch_open_top + (dx / 0.42) ** 2 * (arch_h * 0.24)
                    if oy >= vault_y:
                        continue
                r = oy - oy_min
                if (oy - local_top) < 1.1 or (dx > 0.62 and oy < 1.5):
                    rgb[r, c, 0] = rim_gold[0]
                    rgb[r, c, 1] = rim_gold[1]
                    rgb[r, c, 2] = rim_gold[2]
                else:
                    strata = 0.78 + 0.22 * math.sin(oy * 2.1)
                    rgb[r, c, 0] = base_r * strata
                    rgb[r, c, 1] = base_g * strata
                    rgb[r, c, 2] = base_b * strata
                a_base[r, c, 0] = 0.98

        ar['sprite'] = _trim_sprite(rgb, a_base, ox_min, oy_min)
        ar['baked_hs'] = hs

    def __bake_storm_fortress(self, ft: dict[str, Any], hs: float):
        """Pre-bake dark citadel hull + gothic towers + lightning flash delta layer."""
        half_w = max(3.5, float(ft['w']) * 0.5)
        base_h = max(3.0, float(ft['h']) * 0.50)
        phase = float(ft['phase'])

        hull_dk = _shift_rgb_hue((16.0, 20.0, 34.0), hs * 0.5)
        hull_mid = _shift_rgb_hue((30.0, 38.0, 62.0), hs * 0.5)
        hull_rim = _shift_rgb_hue((56.0, 70.0, 104.0), hs * 0.5)
        dk_fl = (8.0, 12.0, 20.0)
        mid_fl = (18.0, 26.0, 44.0)
        rim_fl = (48.0, 70.0, 108.0)

        towers = (
            ((-0.62, 4, 2), (0.0, 7, 3), (0.62, 4, 2))
            if ft['style'] == 0
            else ((-0.44, 6, 3), (0.42, 4, 2))
        )
        t_scale = 1.0 if self.__h >= 24 else 0.55
        w_scale = 1.0 if self.__w >= 48 else 0.6

        ox_min = -int(math.ceil(half_w)) - 2
        ox_max = int(math.ceil(half_w)) + 2
        oy_min = -10
        oy_max = int(math.ceil(base_h * 1.25)) + 2
        sw = ox_max - ox_min + 1
        sh = oy_max - oy_min + 1

        rgb = np.zeros((sh, sw, 3), dtype=np.float32)
        flash_delta = np.zeros((sh, sw, 3), dtype=np.float32)
        a_base = np.zeros((sh, sw, 1), dtype=np.float32)
        rim_flash_mask = np.zeros((sh, sw), dtype=np.bool_)

        def put(
            ox: int,
            oy: int,
            col: tuple[float, float, float],
            fl: tuple[float, float, float],
            a: float,
            is_rim_on_flash: bool = False,
        ):
            r = oy - oy_min
            c = ox - ox_min
            if 0 <= r < sh and 0 <= c < sw:
                rgb[r, c, 0] = col[0]
                rgb[r, c, 1] = col[1]
                rgb[r, c, 2] = col[2]
                flash_delta[r, c, 0] = fl[0]
                flash_delta[r, c, 1] = fl[1]
                flash_delta[r, c, 2] = fl[2]
                a_base[r, c, 0] = a
                rim_flash_mask[r, c] = is_rim_on_flash

        # Hull
        for ox in range(-int(math.ceil(half_w)), int(math.ceil(half_w)) + 1):
            dx = ox / half_w
            if abs(dx) > 1.0:
                continue
            crag = 0.85 + 0.30 * math.sin(ox * 1.9 + phase)
            depth = max(1, int(round(base_h * (math.cos(dx * math.pi * 0.5) ** 1.1) * crag)))
            for oy in range(depth + 1):
                if oy == 0:
                    if ox % 2 == 0:
                        put(ox, oy, hull_rim, rim_fl, 0.98)
                    else:
                        put(ox, oy, hull_mid, mid_fl, 0.98)
                else:
                    put(ox, oy, hull_dk, dk_fl, 0.98)

        # Towers + beacon coordinates
        beacons: list[tuple[int, int, float, bool]] = []
        for rel_x, th_base, tw_base in towers:
            tx_off = int(round(rel_x * half_w))
            th = max(2, int(round(th_base * t_scale)))
            tw = max(1, int(round(tw_base * w_scale)))
            right_ox = (tw + 1) // 2 - 1
            for ox_t in range(-tw // 2, (tw + 1) // 2):
                px_off = tx_off + ox_t
                for ty in range(1, th + 1):
                    if ty == th:
                        put(px_off, -ty, hull_rim, rim_fl, 0.98, False)
                    else:
                        put(px_off, -ty, hull_dk, dk_fl, 0.98, ox_t == right_ox)
            if th >= 4:
                put(tx_off, -th - 1, hull_rim, rim_fl, 0.95, False)
            beacons.append((tx_off, -max(1, th - 1), rel_x, th >= 5))

        # Trim using the same tight bounding box for all layers
        nz = a_base[:, :, 0] > 0.0
        ys = np.flatnonzero(nz.any(axis=1))
        xs = np.flatnonzero(nz.any(axis=0))
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1

        tr_rgb = np.ascontiguousarray(rgb[y0:y1, x0:x1], dtype=np.float32)
        tr_fl = np.ascontiguousarray(flash_delta[y0:y1, x0:x1], dtype=np.float32)
        tr_a = np.ascontiguousarray(a_base[y0:y1, x0:x1], dtype=np.float32)
        tr_inv_a = np.ascontiguousarray(_F32_ONE - tr_a, dtype=np.float32)
        tr_premul = np.ascontiguousarray(tr_rgb * tr_a, dtype=np.float32)
        tr_rim_mask = np.ascontiguousarray(rim_flash_mask[y0:y1, x0:x1])

        ft['sprite'] = (tr_rgb, tr_a, tr_inv_a, tr_premul, ox_min + x0, oy_min + y0)
        ft['flash_delta'] = tr_fl
        ft['rim_mask'] = tr_rim_mask
        ft['hull_rim_base'] = np.array(hull_rim, dtype=np.float32)
        ft['hull_rim_fl'] = np.array(rim_fl, dtype=np.float32)
        ft['beacons'] = tuple(beacons)
        ft['baked_hs'] = hs

    def __bake_sister_sprites(self, hs: float):
        """Pre-bake the 2 distant sister-ship templates (blimp & curved-sail sky-junk)."""
        sil = _shift_rgb_hue((48.0, 26.0, 72.0), hs * 0.4)
        rim = _shift_rgb_hue((176.0, 94.0, 128.0), hs * 0.4)
        sail = _shift_rgb_hue((212.0, 134.0, 118.0), hs * 0.35)
        glow = _COL_SISTER_GLOW
        glow_dk = (glow[0] * 0.85, glow[1] * 0.85, glow[2] * 0.85)

        # Blimp: ox in [-3..3], oy in [-1..2] -> shape (4, 7)
        rgb_b = np.zeros((4, 7, 3), dtype=np.float32)
        a_b = np.zeros((4, 7, 1), dtype=np.float32)
        for ox in range(-3, 4):
            rgb_b[0, ox + 3] = rim
            a_b[0, ox + 3, 0] = 0.90
            rgb_b[1, ox + 3] = sil
            a_b[1, ox + 3, 0] = 0.94
        for ox in (-2, -1, 0, 1, 2):
            rgb_b[3, ox + 3] = sil
            a_b[3, ox + 3, 0] = 0.94
        rgb_b[2, 2] = glow
        a_b[2, 2, 0] = 1.0
        rgb_b[2, 4] = glow
        a_b[2, 4, 0] = 1.0

        # Sky-junk: ox in [-3..3], oy in [-2..1] -> shape (4, 7)
        rgb_j = np.zeros((4, 7, 3), dtype=np.float32)
        a_j = np.zeros((4, 7, 1), dtype=np.float32)
        for ox in range(-3, 4):
            rgb_j[3, ox + 3] = sil
            a_j[3, ox + 3, 0] = 0.96
        for oy in (-2, -1, 0):
            r = oy + 2
            rgb_j[r, 2] = rim
            a_j[r, 2, 0] = 0.90
            rgb_j[r, 3] = sail
            a_j[r, 3, 0] = 0.92
            rgb_j[r, 4] = sil
            a_j[r, 4, 0] = 0.88
        rgb_j[2, 6] = glow
        a_j[2, 6, 0] = 1.0
        rgb_j[2, 0] = glow_dk
        a_j[2, 0, 0] = 1.0

        self.__sister_sprites = {
            'blimp': _trim_sprite(rgb_b, a_b, -3, -1),
            'junk': _trim_sprite(rgb_j, a_j, -3, -2),
        }
        self.__sister_baked_hs = hs

    def __bake_pagoda_islet(self, pg: dict[str, Any], hs: float):
        """Pre-bake a floating pagoda islet with tiered upturned eaves & shrine windows."""
        half_w = max(3.0, float(pg['w']) * 0.5)
        hw_i = int(round(half_w))
        rock = _shift_rgb_hue((52.0, 28.0, 62.0), hs * 0.4)
        rock_rim = _shift_rgb_hue((138.0, 64.0, 92.0), hs * 0.4)
        eave = _shift_rgb_hue((186.0, 64.0, 82.0), hs * 0.35)
        wall = _shift_rgb_hue((78.0, 38.0, 74.0), hs * 0.4)
        glow = _COL_PAGODA_GLOW
        glow95 = (glow[0] * 0.95, glow[1] * 0.95, glow[2] * 0.95)
        glow90 = (glow[0] * 0.90, glow[1] * 0.90, glow[2] * 0.90)

        ox_min = min(-hw_i, -3)
        ox_max = max(hw_i, 3)
        oy_min = -6
        oy_max = max(2, int(round(3.6 * self.__scale_y)) + 1)
        sw = ox_max - ox_min + 1
        sh = oy_max - oy_min + 1
        rgb = np.zeros((sh, sw, 3), dtype=np.float32)
        a_base = np.zeros((sh, sw, 1), dtype=np.float32)

        def put(ox: int, oy: int, col: tuple[float, float, float], a: float):
            r = oy - oy_min
            c = ox - ox_min
            if 0 <= r < sh and 0 <= c < sw:
                rgb[r, c, 0] = col[0]
                rgb[r, c, 1] = col[1]
                rgb[r, c, 2] = col[2]
                a_base[r, c, 0] = a

        for ox in range(-hw_i, hw_i + 1):
            d = max(1, int(round((1.0 - abs(ox) / max(1.0, half_w + 0.5)) * (3.6 * self.__scale_y))))
            for oy in range(d):
                put(ox, oy, rock_rim if oy == 0 else rock, 0.97)

        if self.__h >= 24:
            for ox in (-2, -1, 0, 1, 2):
                put(ox, -1, wall, 0.96)
            put(0, -1, glow, 1.0)
            for ox in (-3, -2, -1, 0, 1, 2, 3):
                put(ox, -2 - (1 if abs(ox) == 3 else 0), eave, 0.98)
            for ox in (-1, 0, 1):
                put(ox, -3, wall, 0.96)
            put(0, -3, glow95, 1.0)
            for ox in (-2, -1, 0, 1, 2):
                put(ox, -4 - (1 if abs(ox) == 2 else 0), eave, 0.98)
            put(0, -5, glow90, 1.0)
        else:
            for ox in (-1, 0, 1):
                put(ox, -1, wall, 0.96)
            put(0, -1, glow, 1.0)
            for ox in (-2, -1, 0, 1, 2):
                put(ox, -2, eave, 0.98)

        pg['sprite'] = _trim_sprite(rgb, a_base, ox_min, oy_min)
        pg['baked_hs'] = hs

    def __bake_glacial_iceberg(self, ib: dict[str, Any], hs: float):
        """Pre-bake faceted crystalline floating glacial iceberg body & spires."""
        half_w = max(3.0, float(ib['w']) * 0.5)
        ice_h = max(3.0, float(ib['h']))
        seed = float(ib['seed'])

        ice_hi = _shift_rgb_hue((152.0, 238.0, 252.0), hs * 0.45)
        ice_mid = _shift_rgb_hue((58.0, 168.0, 204.0), hs * 0.55)
        ice_dk = _shift_rgb_hue((18.0, 64.0, 98.0), hs * 0.60)

        ox_min = -int(math.ceil(half_w))
        ox_max = int(math.ceil(half_w))
        oy_min = -int(math.ceil(ice_h * 0.95)) - 1
        oy_max = int(math.ceil(ice_h * 0.75)) + 1
        sw = ox_max - ox_min + 1
        sh = oy_max - oy_min + 1

        rgb = np.zeros((sh, sw, 3), dtype=np.float32)
        a_base = np.zeros((sh, sw, 1), dtype=np.float32)

        for ox in range(ox_min, ox_max + 1):
            dx = ox / half_w
            if abs(dx) > 1.0:
                continue
            c = ox - ox_min
            keel = max(
                1,
                int(round(ice_h * 0.56 * ((1.0 - abs(dx)) ** 1.15) * (0.85 + 0.24 * math.sin(ox * 2.1 + seed)))),
            )
            for oy in range(keel + 1):
                r = oy - oy_min
                if 0 <= r < sh:
                    if oy == 0:
                        col = ice_hi if dx < 0.1 else ice_mid
                    else:
                        col = ice_mid if (dx < -0.05 and oy <= 2) else ice_dk
                    rgb[r, c, 0] = col[0]
                    rgb[r, c, 1] = col[1]
                    rgb[r, c, 2] = col[2]
                    a_base[r, c, 0] = 0.96

            best_h = 0.0
            best_peak_dx = 0.0
            for p_x, p_h, p_slope in _ICEBERG_PEAKS:
                h_here = max(0.0, 1.0 - abs(dx - p_x) * p_slope) * p_h
                if h_here > best_h:
                    best_h = h_here
                    best_peak_dx = dx - p_x

            peak_sh = int(round(best_h * ice_h * 0.84))
            for ty in range(1, peak_sh + 1):
                r = -ty - oy_min
                if 0 <= r < sh:
                    if ty == peak_sh:
                        col = _COL_ICE_WHITE
                    elif best_peak_dx <= 0.0:
                        col = ice_hi
                    else:
                        col = ice_mid
                    rgb[r, c, 0] = col[0]
                    rgb[r, c, 1] = col[1]
                    rgb[r, c, 2] = col[2]
                    a_base[r, c, 0] = 0.98

        ib['sprite'] = _trim_sprite(rgb, a_base, ox_min, oy_min)
        ib['baked_hs'] = hs

    # ------------------------------------------------------------------
    # INFINITE PROCEDURAL SKY-REALM SYSTEM
    # ------------------------------------------------------------------

    def __build_realm_palettes(self, realm: dict[str, Any]):
        """Precompute all sky gradients and hue-shifted realm colors once per realm."""
        hs = float(realm['hue_shift'])
        sky_top = realm['sky_top']
        sky_mid = realm['sky_mid']
        sky_bot = realm['sky_bot']

        # Precompute exact (h, 1, 3) float32 sky gradient
        realm['sky_grad'] = np.ascontiguousarray(
            self.__sky_w_top * sky_top + self.__sky_w_mid * sky_mid + self.__sky_w_bot * sky_bot,
            dtype=np.float32,
        )
        realm['arch_sun_col'] = np.array(
            _shift_rgb_hue((255.0, 238.0, 168.0), hs * 0.25),
            dtype=np.float32,
        )
        realm['canyon_sun_col'] = np.array(
            _shift_rgb_hue((255.0, 212.0, 108.0), hs * 0.4),
            dtype=np.float32,
        )
        realm['mesa_dark'] = np.array(
            _shift_rgb_hue((92.0, 26.0, 40.0), hs * 0.6),
            dtype=np.float32,
        )
        realm['mesa_rim'] = np.array(
            _shift_rgb_hue((248.0, 134.0, 62.0), hs * 0.5),
            dtype=np.float32,
        )
        realm['moon_col'] = np.array(
            _shift_rgb_hue((232.0, 244.0, 255.0), hs * 0.35),
            dtype=np.float32,
        )
        c_em = np.array(_shift_rgb_hue((36.0, 248.0, 174.0), hs), dtype=np.float32)
        c_mg = np.array(_shift_rgb_hue((224.0, 68.0, 238.0), hs), dtype=np.float32)
        realm['aur_col'] = np.ascontiguousarray(
            (c_em * (_F32_ONE - self.__aur_vert_mix) + c_mg * self.__aur_vert_mix) * np.float32(0.78),
            dtype=np.float32,
        )
        realm['whale_mote_cyan'] = _shift_rgb_hue((112.0, 248.0, 255.0), hs)
        realm['whale_mote_vio'] = _shift_rgb_hue((206.0, 134.0, 255.0), hs)

    def __get_realm(self, idx: int) -> dict[str, Any]:
        idx = max(0, idx)
        cached = self.__realm_cache.get(idx)
        if cached is not None:
            return cached

        n_base = len(self._BASE_REALMS)
        if idx < n_base:
            base = self._BASE_REALMS[idx]
            realm: dict[str, Any] = {
                'index': idx,
                'epoch': 0,
                'kind': base['kind'],
                'sky_top': np.array(base['sky_top'], dtype=np.float32),
                'sky_mid': np.array(base['sky_mid'], dtype=np.float32),
                'sky_bot': np.array(base['sky_bot'], dtype=np.float32),
                'cloud_top': np.array(base['cloud_top'], dtype=np.float32),
                'cloud_bot': np.array(base['cloud_bot'], dtype=np.float32),
                'cloud_density': float(base['cloud_density']),
                'ship_tint': np.array(base['ship_tint'], dtype=np.float32),
                'ship_tint_t': tuple(float(v) for v in base['ship_tint']),
                'steam_col_t': tuple(float(v) for v in base['steam_col']),
                'daylight': float(base['daylight']),
                'star_vis': float(base['star_vis']),
                'searchlight': float(base['searchlight']),
                'hue_shift': 0.0,
            }
        else:
            epoch = idx // n_base
            pos = idx % n_base
            if epoch not in self.__epoch_orders:
                rng = random.Random(epoch * 6151 + 4242)
                order = list(range(n_base))
                rng.shuffle(order)
                prev_last = (n_base - 1) if epoch == 1 else self.__epoch_orders[epoch - 1][-1]
                if order[0] == prev_last:
                    order[0], order[1] = order[1], order[0]
                self.__epoch_orders[epoch] = order
                self.__epoch_seeds[epoch] = rng.randint(1, 100000)

            base_idx = self.__epoch_orders[epoch][pos]
            base = self._BASE_REALMS[base_idx]
            rng = random.Random(self.__epoch_seeds[epoch] + pos * 277)

            # Pick a curated atmospheric sky harmony + gentle hue jitter so every
            # procedural sky looks like a deliberate fantasy painting (never garish neon!)
            sky_preset = self._PROCEDURAL_SKIES[(epoch * 3 + pos) % len(self._PROCEDURAL_SKIES)]
            jitter = rng.uniform(-0.045, 0.045)
            accent_shift = (sky_preset['accent_shift'] + jitter) % 1.0

            is_night_kind = base['kind'] in ('storm', 'whales', 'lanterns', 'aurora')
            val_scale = 0.58 if is_night_kind else 1.0

            sky_top = _shift_rgb_hue(sky_preset['sky_top'], jitter, 1.0, val_scale)
            sky_mid = _shift_rgb_hue(sky_preset['sky_mid'], jitter, 1.0, val_scale)
            sky_bot = _shift_rgb_hue(sky_preset['sky_bot'], jitter, 1.0, 0.72 if is_night_kind else 1.0)
            cloud_top = _shift_rgb_hue(sky_preset['cloud_top'], jitter, 0.95, 0.72 if is_night_kind else 1.0)
            cloud_bot = _shift_rgb_hue(sky_preset['cloud_bot'], jitter, 0.95, 0.65 if is_night_kind else 1.0)

            realm = {
                'index': idx,
                'epoch': epoch,
                'kind': base['kind'],
                'sky_top': np.array(sky_top, dtype=np.float32),
                'sky_mid': np.array(sky_mid, dtype=np.float32),
                'sky_bot': np.array(sky_bot, dtype=np.float32),
                'cloud_top': np.array(cloud_top, dtype=np.float32),
                'cloud_bot': np.array(cloud_bot, dtype=np.float32),
                'cloud_density': float(base['cloud_density']) * rng.uniform(0.85, 1.08),
                'ship_tint': np.array(base['ship_tint'], dtype=np.float32),
                'ship_tint_t': tuple(float(v) for v in base['ship_tint']),
                'steam_col_t': (float(cloud_top[0]), float(cloud_top[1]), float(cloud_top[2])),
                'daylight': float(base['daylight']),
                'star_vis': max(float(base['star_vis']), 0.35 if is_night_kind else 0.08),
                'searchlight': float(base['searchlight']),
                'hue_shift': accent_shift,
            }

        self.__build_realm_palettes(realm)
        self.__realm_cache[idx] = realm
        # Bounded O(1) cache pruning
        if len(self.__realm_cache) > 12:
            min_keep = max(0, idx - 4)
            for k in list(self.__realm_cache.keys()):
                if k < min_keep:
                    del self.__realm_cache[k]
        if len(self.__epoch_orders) > 6:
            min_ep = max(0, (idx // n_base) - 2)
            for ep in list(self.__epoch_orders.keys()):
                if ep < min_ep:
                    del self.__epoch_orders[ep]
                    self.__epoch_seeds.pop(ep, None)
        return realm

    def __current_realm_blend(self) -> tuple[dict[str, Any], dict[str, Any], float]:
        pos = self.__world_x / self.__realm_span
        idx = int(math.floor(pos))
        frac = pos - idx
        blend = _smoothstep(0.74, 1.0, frac)
        return self.__get_realm(idx), self.__get_realm(idx + 1), blend

    @staticmethod
    def __dominant_realm(kind: str, ra: dict[str, Any], rb: dict[str, Any]) -> dict[str, Any]:
        return rb if rb['kind'] == kind else ra

    # ------------------------------------------------------------------
    # SIMULATION TICK
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        dx_world = self.__cruise_speed * dt
        self.__world_x += dx_world

        ra, rb, u = self.__current_realm_blend()
        inv_u = 1.0 - u
        ka = ra['kind']
        kb = rb['kind']
        arch_w = (inv_u if ka == 'archipelago' else 0.0) + (u if kb == 'archipelago' else 0.0)
        canyon_w = (inv_u if ka == 'canyon' else 0.0) + (u if kb == 'canyon' else 0.0)
        storm_w = (inv_u if ka == 'storm' else 0.0) + (u if kb == 'storm' else 0.0)
        whale_w = (inv_u if ka == 'whales' else 0.0) + (u if kb == 'whales' else 0.0)
        lan_w = (inv_u if ka == 'lanterns' else 0.0) + (u if kb == 'lanterns' else 0.0)
        aur_w = (inv_u if ka == 'aurora' else 0.0) + (u if kb == 'aurora' else 0.0)

        self.__update_simulation(dt, dx_world, arch_w, canyon_w, storm_w, whale_w, lan_w, aur_w)

        # Render pipeline — every step mutates self.__canvas in-place!
        # Sky overwrites every pixel of self.__canvas so no zeroing needed.
        self.__render_sky(ra, rb, u)
        self.__render_far_backdrop(ra, rb, u, arch_w, canyon_w, whale_w, aur_w)
        self.__render_clouds(0, ra, rb, u)
        self.__render_clouds(1, ra, rb, u)
        self.__render_midground_realms(ra, rb, arch_w, canyon_w, storm_w, whale_w, lan_w, aur_w)
        self.__render_particles(False, storm_w, canyon_w, aur_w, whale_w)
        self.__render_airship_and_trail(ra, rb, u)
        self.__render_clouds(2, ra, rb, u)
        if lan_w > 0.04:
            dom = self.__dominant_realm('lanterns', ra, rb)
            self.__render_lantern_layer(True, lan_w, dom['hue_shift'])
        self.__render_particles(True, storm_w, canyon_w, aur_w, whale_w)

        np.clip(self.__canvas, _F32_ZERO, _F32_255, out=self.__canvas)
        self._led_frame_player.play_frame(self.__canvas.astype(np.uint8))

    def __update_simulation(
        self,
        dt: float,
        dx_world: float,
        arch_w: float,
        canyon_w: float,
        storm_w: float,
        whale_w: float,
        lan_w: float,
        aur_w: float,
    ):
        w, h = self.__w, self.__h
        wf, hf = float(w), float(h)
        sx, sy = self.__scale_x, self.__scale_y
        now = self.__time
        sin = math.sin

        # Organic bobbing airship flight on gentle updrafts (livelier in storms)
        turb = 1.0 + storm_w * 0.55
        prev_y = self.__ship_y
        self.__ship_x = self.__ship_base_x + sin(now * 0.44) * (2.2 * sx)
        self.__ship_y = (
            self.__ship_base_y
            + sin(now * 1.18) * (1.45 * sy * turb)
            + sin(now * 2.55 + 1.2) * (0.42 * sy * turb)
        )
        self.__ship_vy = (self.__ship_y - prev_y) / max(1e-4, dt)
        self.__prop_phase += dt * (22.0 + storm_w * 8.0)

        # Curling steam puffs trailing gracefully upward & backward from brass chimney
        self.__steam_timer -= dt
        if self.__steam_timer <= 0.0:
            self.__steam_timer = 0.16 if storm_w < 0.4 else 0.12
            chimney_x = self.__ship_x - (3.0 if w >= 48 else 1.5)
            chimney_y = self.__ship_y - (0.6 if h >= 24 else 0.2)
            self.__steam_puffs.append([
                chimney_x,
                chimney_y,
                -(6.8 + random.uniform(0.0, 2.0) + storm_w * 3.5) * sx,
                -(1.7 + random.uniform(0.0, 0.9)) * sy + self.__ship_vy * 0.16,
                0.0,
                random.uniform(1.20, 1.70),
                0.50,
            ])
        next_puffs: list[list[float]] = []
        vx_drag = max(0.85, 1.0 - dt * 0.35)
        now_36 = now * 3.6
        sy_050 = 0.50 * sy
        sy_125 = 1.25 * sy
        for pf in self.__steam_puffs:
            age = pf[4] + dt
            life = pf[5]
            if age < life:
                pf[4] = age
                pf[0] += pf[2] * dt
                pf[1] += (pf[3] + sin(now_36 + age * 4.2) * sy_050) * dt
                pf[2] *= vx_drag
                pf[6] = 0.50 + (age / life) * sy_125
                next_puffs.append(pf)
        self.__steam_puffs = next_puffs[-14:]

        # Stars subtle parallax scroll
        for st in self.__stars:
            st[0] = (st[0] - dx_world * st[1]) % wf

        # Multi-layer clouds
        dx_wind = dx_world * (1.0 + storm_w * 0.55)
        for cl in self.__clouds:
            cl['x'] -= dx_wind * cl['speed']
            margin = cl['rx'] * 1.9 + 3.0
            if cl['x'] < -margin:
                cl['x'] = w + margin + random.uniform(0.0, 8.0 * sx)
                layer = cl['layer']
                if layer == 0:
                    cl['y'] = random.uniform(h * 0.60, h * 0.90)
                elif layer == 1:
                    cl['y'] = random.uniform(h * 0.14, h * 0.78)
                else:
                    cl['y'] = random.uniform(h * 0.26, h * 0.88)
                self.__bake_cloud(cl)

        # Realm 0: Floating mossy sky-islands & birds
        if arch_w > 0.01:
            for isl in self.__islands:
                isl['x'] -= dx_world * isl['speed']
                if isl['x'] < -isl['w'] - 4.0:
                    isl['x'] = w + isl['w'] + random.uniform(4.0, 16.0 * sx)
                    isl['y'] = random.uniform(h * 0.46, h * 0.78)
                    isl['kind'] = random.choice(['windmill', 'cottage', 'tower'])
                    isl['has_waterfall'] = random.random() < 0.72
                    isl['baked_hs'] = None
            now_22 = now * 2.2
            bird_dy_sc = 0.45 * sy * dt
            for b in self.__birds:
                b['x'] += b['vx'] * dt
                b['y'] += sin(now_22 + b['phase']) * bird_dy_sc
                if b['x'] < -4.0:
                    b['x'] = w + random.uniform(3.0, 14.0 * sx)
                    b['y'] = random.uniform(h * 0.10, h * 0.30)

        # Realm 1: Canyon floating sandstone arches & spires
        if canyon_w > 0.01:
            for ar in self.__arches:
                ar['x'] -= dx_world * ar['speed']
                if ar['x'] < -ar['w'] - 4.0:
                    ar['x'] = w + ar['w'] + random.uniform(4.0, 14.0 * sx)
                    ar['y'] = random.uniform(h * 0.56, h * 0.74)

        # Realm 2: Storm fortresses & branching lightning bolts
        self.__lightning_alpha = max(0.0, self.__lightning_alpha - dt * 3.4)
        if storm_w > 0.01:
            for ft in self.__fortresses:
                ft['x'] -= dx_world * ft['speed']
                if ft['x'] < -ft['w'] - 5.0:
                    ft['x'] = w + ft['w'] + random.uniform(4.0, 14.0 * sx)
                    ft['y'] = random.uniform(h * 0.56, h * 0.74)
            if storm_w > 0.25:
                self.__next_lightning -= dt
                if self.__next_lightning <= 0.0:
                    self.__next_lightning = random.uniform(1.1, 2.8)
                    self.__lightning_alpha = 1.0
                    bx = random.uniform(w * 0.48, w * 0.92)
                    by = 0.0
                    pts: list[tuple[float, float]] = [(bx, by)]
                    while by < h * 0.84:
                        by += random.uniform(2.5, 4.5) * sy
                        bx += random.uniform(-2.6, 2.6) * sx
                        pts.append((bx, by))
                    self.__lightning_pts = pts
                    if len(pts) >= 4:
                        fx, fy = pts[len(pts) // 2]
                        fdir = -1.0 if fx > w * 0.65 else 1.0
                        fork: list[tuple[float, float]] = [(fx, fy)]
                        for _ in range(3):
                            fx += fdir * random.uniform(1.6, 3.2) * sx
                            fy += random.uniform(2.0, 3.4) * sy
                            fork.append((fx, fy))
                        self.__lightning_fork = fork
                    else:
                        self.__lightning_fork = []

        # Realm 3: Bioluminescent sky-whales & trailing star-motes
        if whale_w > 0.01:
            mote_prob = dt * 9.0
            now_24 = now * 2.4
            for wh in self.__whales:
                wh['x'] += dx_world * wh['speed']
                if wh['x'] < -wh['len'] * 0.9 - 3.0:
                    wh['x'] = w + wh['len'] * 0.75 + random.uniform(2.0, 8.0 * sx)
                    if wh['lane'] == 'low':
                        wh['y'] = random.uniform(h * 0.68, h * 0.80)
                    else:
                        wh['y'] = random.uniform(h * 0.16, h * 0.27)
                if random.random() < mote_prob:
                    tail_x = wh['x'] - wh['len'] * 0.52
                    tail_y = wh['y'] + sin(now_24 + wh['phase'] - 3.6) * (wh['h'] * 0.55)
                    self.__whale_motes.append({
                        'x': tail_x + random.uniform(-1.0, 1.5),
                        'y': tail_y + random.uniform(-1.2, 1.2),
                        'vx': -random.uniform(3.2, 5.8) * sx,
                        'vy': random.uniform(-0.7, 0.7) * sy,
                        'age': 0.0,
                        'life': random.uniform(1.1, 1.9),
                        'cyan': 1.0 if random.random() < 0.62 else 0.0,
                    })
        if self.__whale_motes:
            next_wm: list[dict[str, float]] = []
            for wm in self.__whale_motes:
                age = wm['age'] + dt
                if age < wm['life']:
                    wm['age'] = age
                    wm['x'] += wm['vx'] * dt
                    wm['y'] += wm['vy'] * dt
                    next_wm.append(wm)
            self.__whale_motes = next_wm[-28:]

        # Realm 4: Floating pagodas, sister airships & rising sky-lanterns
        if lan_w > 0.01:
            for pg in self.__pagodas:
                pg['x'] -= dx_world * pg['speed']
                if pg['x'] < -pg['w'] - 4.0:
                    pg['x'] = w + pg['w'] + random.uniform(4.0, 12.0 * sx)
                    pg['y'] = random.uniform(h * 0.68, h * 0.84)
            for ss in self.__sister_ships:
                ss['x'] -= dx_world * ss['speed']
                if ss['x'] < -10.0:
                    ss['x'] = w + random.uniform(4.0, 14.0 * sx)
                    ss['y'] = random.uniform(h * 0.16, h * 0.44)
            dx_lan = dx_world * 0.52
            h_p2 = float(h + 2.0)
            w_p2 = float(w + 2.0)
            for lan in self.__lanterns:
                lx = lan[0] - dx_lan * lan[3]
                ly = lan[1] + lan[2] * dt
                if ly < -3.0:
                    ly = h_p2
                    lx = random.uniform(0.0, wf)
                if lx < -3.0:
                    lx = w_p2
                lan[0] = lx
                lan[1] = ly

        # Realm 5: Floating glacial icebergs
        if aur_w > 0.01:
            for ib in self.__icebergs:
                ib['x'] -= dx_world * ib['speed']
                if ib['x'] < -ib['w'] - 4.0:
                    ib['x'] = w + ib['w'] + random.uniform(4.0, 14.0 * sx)
                    ib['y'] = random.uniform(h * 0.58, h * 0.78)

        # Shared ambient weather & atmospheric particles
        if storm_w > 0.30:
            dx_p = 24.0 * sx * dt
            dy_p = 34.0 * sy * dt
            for p in self.__particles:
                sp = p[2]
                p[0] = (p[0] - dx_p * sp) % wf
                p[1] = (p[1] + dy_p * sp) % hf
        elif aur_w > 0.30:
            dx_p = 7.5 * sx * dt
            dy_p = 5.2 * sy * dt
            for p in self.__particles:
                sp = p[2]
                p[0] = (p[0] - dx_p * sp) % wf
                p[1] = (p[1] + dy_p * sp) % hf
        elif canyon_w > 0.30:
            dx_p = 11.5 * sx * dt
            amp_p = 1.4 * sy * dt
            t_p = now * 2.2
            for p in self.__particles:
                p[0] = (p[0] - dx_p * p[2]) % wf
                p[1] = (p[1] + sin(t_p + p[3]) * amp_p) % hf
        else:
            dx_p = 8.0 * sx * dt
            amp_p = 0.8 * sy * dt
            t_p = now * 1.6
            for p in self.__particles:
                p[0] = (p[0] - dx_p * p[2]) % wf
                p[1] = (p[1] + sin(t_p + p[3]) * amp_p) % hf

    # ------------------------------------------------------------------
    # RENDER PASSES
    # ------------------------------------------------------------------

    def __render_sky(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        if u <= 0.0:
            self.__canvas[:] = ra['sky_grad']
        elif u >= 1.0:
            self.__canvas[:] = rb['sky_grad']
        else:
            u32 = np.float32(u)
            np.multiply(ra['sky_grad'], _F32_ONE - u32, out=self.__sky_grad_buf)
            self.__sky_grad_buf += rb['sky_grad'] * u32
            self.__canvas[:] = self.__sky_grad_buf

        # Storm lightning sky illumination flash
        if self.__lightning_alpha > 0.04:
            flash = np.float32((self.__lightning_alpha ** 1.8) * 52.0)
            self.__canvas += _FLASH_SKY_RGB * flash

    def __render_far_backdrop(
        self,
        ra: dict[str, Any],
        rb: dict[str, Any],
        u: float,
        arch_w: float,
        canyon_w: float,
        whale_w: float,
        aur_w: float,
    ):
        w, h = self.__w, self.__h
        w1 = self.__w1
        now = self.__time
        mv = self.__canvas_mv
        sin = math.sin

        # 1. Twinkling Starfield (precomputed fixed-Y row offsets + flat memoryview splat)
        star_vis = ra['star_vis'] * (1.0 - u) + rb['star_vis'] * u
        if star_vis > 0.03:
            for st in self.__stars:
                x, _, rb_s, gb_s, bb_s, ph_s, sp_s, row0, row1, fy, ify, y0_ok, y1_ok = st
                b = (0.55 + 0.45 * sin(now * sp_s + ph_s)) * star_vis
                r = rb_s * b
                g = gb_s * b
                bl = bb_s * b
                x0 = int(x)
                fx = x - x0
                ifx = 1.0 - fx
                if x0 < w1:
                    x3 = x0 * 3
                    if y0_ok:
                        i00 = row0 + x3
                        wt = ifx * ify
                        if wt > 0.01:
                            mv[i00] += r * wt
                            mv[i00 + 1] += g * wt
                            mv[i00 + 2] += bl * wt
                        wt = fx * ify
                        if wt > 0.01:
                            i01 = i00 + 3
                            mv[i01] += r * wt
                            mv[i01 + 1] += g * wt
                            mv[i01 + 2] += bl * wt
                    if y1_ok:
                        i10 = row1 + x3
                        wt = ifx * fy
                        if wt > 0.01:
                            mv[i10] += r * wt
                            mv[i10 + 1] += g * wt
                            mv[i10 + 2] += bl * wt
                        wt = fx * fy
                        if wt > 0.01:
                            i11 = i10 + 3
                            mv[i11] += r * wt
                            mv[i11 + 1] += g * wt
                            mv[i11 + 2] += bl * wt
                elif x0 < w:
                    x3 = x0 * 3
                    if y0_ok:
                        wt = ifx * ify
                        if wt > 0.01:
                            i00 = row0 + x3
                            mv[i00] += r * wt
                            mv[i00 + 1] += g * wt
                            mv[i00 + 2] += bl * wt
                    if y1_ok:
                        wt = ifx * fy
                        if wt > 0.01:
                            i10 = row1 + x3
                            mv[i10] += r * wt
                            mv[i10 + 1] += g * wt
                            mv[i10 + 2] += bl * wt

        # 2. Sunlit Archipelago: precomputed warm golden morning sun + soft sun-glow
        if arch_w > 0.03:
            y0, y1, x0, x1 = self.__arch_sun_bbox
            if y0 < y1:
                dom = self.__dominant_realm('archipelago', ra, rb)
                self.__canvas[y0:y1, x0:x1] += self.__arch_sun_mask * (dom['arch_sun_col'] * np.float32(arch_w))

        # 3. Crimson Canyon: precomputed horizon sun + vectorized scrolling red-rock mesa ridge
        if canyon_w > 0.03:
            dom = self.__dominant_realm('canyon', ra, rb)
            y0, y1, x0, x1 = self.__canyon_sun_bbox
            if y0 < y1:
                self.__canvas[y0:y1, x0:x1] += self.__canyon_sun_mask * (dom['canyon_sun_col'] * np.float32(canyon_w))

            scroll = self.__world_x * 0.28
            wx = (self.__x_1d + np.float32(scroll)) * self.__mesa_inv_scale
            step_a = np.floor(wx * np.float32(0.7))
            plat_h = (
                np.float32(0.5) + np.float32(0.5) * np.sin(step_a * np.float32(2.7) + np.float32(0.4))
            ) * (
                np.float32(0.45) + np.float32(0.55) * (np.sin(wx * np.float32(1.15)) > np.float32(-0.15))
            )
            butte = np.maximum(_F32_ZERO, np.sin(wx * np.float32(1.9) + np.float32(1.1)))
            butte = butte * butte * butte
            elev = (np.float32(2.6) + plat_h * np.float32(5.0) + butte * np.float32(3.6)) * np.float32(self.__scale_y)
            top_y = np.clip(np.rint(np.float32(h) - elev).astype(np.int32), self.__mesa_min_y, h - 1)

            y_start = int(top_y.min())
            gy_sub = self.__gy_i[y_start:]
            sub = self.__canvas[y_start:]
            a32 = np.float32(canyon_w * 0.90)
            inv_a32 = _F32_ONE - a32
            m_rim = gy_sub == top_y
            m_dk = gy_sub > top_y
            sub[m_rim] = sub[m_rim] * inv_a32 + dom['mesa_rim'] * a32
            sub[m_dk] = sub[m_dk] * inv_a32 + dom['mesa_dark'] * a32

        # 4. Storm Realm: jagged forked lightning bolts behind the floating fortresses
        if self.__lightning_alpha > 0.06:
            la = self.__lightning_alpha
            hypot = math.hypot
            for bolt, sc in ((self.__lightning_pts, 1.0), (self.__lightning_fork, 0.65)):
                a = la * sc
                r0, g0, b0 = 226.0 * a, 244.0 * a, 255.0 * a
                r1, g1, b1 = 64.0 * a, 128.0 * a, 210.0 * a
                for i in range(len(bolt) - 1):
                    bx0, by0 = bolt[i]
                    bx1, by1 = bolt[i + 1]
                    steps = max(3, int(hypot(bx1 - bx0, by1 - by0) * 1.4))
                    inv_steps = 1.0 / float(steps)
                    ddx = (bx1 - bx0) * inv_steps
                    ddy = (by1 - by0) * inv_steps
                    for s in range(steps + 1):
                        lx = bx0 + ddx * s
                        ly = by0 + ddy * s
                        self.__add_subpixel(lx, ly, r0, g0, b0)
                        self.__add_subpixel(lx - 1.0, ly, r1, g1, b1)
                        self.__add_subpixel(lx + 1.0, ly, r1, g1, b1)

        # 5. Starlit Sky-Whale Sea: precomputed luminous glowing crescent moon
        if whale_w > 0.03:
            y0, y1, x0, x1 = self.__moon_bbox
            if y0 < y1:
                dom = self.__dominant_realm('whales', ra, rb)
                self.__canvas[y0:y1, x0:x1] += self.__moon_mask * (dom['moon_col'] * np.float32(whale_w))

        # 6. Aurora Iceberg Skies: 1D-trig + single-exp in-place float32 northern lights curtains!
        if aur_w > 0.02:
            dom = self.__dominant_realm('aurora', ra, rb)
            scroll_a = self.__world_x * 0.012
            c1 = np.float32(0.28) + np.float32(0.15) * np.sin(self.__aur_nx56 + np.float32(now * 0.42 + scroll_a))
            c2 = np.float32(0.46) + np.float32(0.13) * np.sin(
                self.__aur_nx82 + np.float32(-now * 0.34 + scroll_a * 0.8)
            )
            rays1 = np.clip(
                np.float32(0.42) + np.float32(0.58) * np.sin(self.__aur_nx22 + np.float32(now * 1.15)),
                _F32_ZERO,
                _F32_ONE,
            )
            rays2 = np.clip(
                np.float32(0.38) + np.float32(0.62) * np.sin(self.__aur_nx30 - np.float32(now * 1.35)),
                _F32_ZERO,
                _F32_ONE,
            )
            rays2 *= np.float32(0.72)

            d1 = self.__aur_d1
            d2 = self.__aur_d2
            env = self.__aur_env
            tmp = self.__aur_tmp

            np.subtract(self.__aur_ny, c1, out=d1)
            k1 = np.where(d1 < _F32_ZERO, self.__aur_inv_sq1_neg, self.__aur_inv_sq1_pos)
            np.multiply(d1, d1, out=env)
            env *= k1
            np.exp(env, out=env)
            env *= rays1

            np.subtract(self.__aur_ny, c2, out=d2)
            k2 = np.where(d2 < _F32_ZERO, self.__aur_inv_sq2_neg, self.__aur_inv_sq2_pos)
            np.multiply(d2, d2, out=tmp)
            tmp *= k2
            np.exp(tmp, out=tmp)
            tmp *= rays2

            env += tmp
            np.clip(env, _F32_ZERO, np.float32(1.35), out=env)
            env *= np.float32(aur_w)
            self.__canvas[:self.__aur_h] += dom['aur_col'] * env[:, :, np.newaxis]

    def __render_clouds(self, layer: int, ra: dict[str, Any], rb: dict[str, Any], u: float):
        w, h = self.__w, self.__h
        density = ra['cloud_density'] * (1.0 - u) + rb['cloud_density'] * u
        if density <= 0.03:
            return

        can_cache = (u <= 0.0) and (self.__lightning_alpha <= 0.05)
        if can_cache:
            c_top = ra['cloud_top']
            c_bot = ra['cloud_bot']
            cache_key = (ra['index'], layer)
        else:
            u32 = np.float32(u)
            c_top = ra['cloud_top'] * (_F32_ONE - u32) + rb['cloud_top'] * u32
            c_bot = ra['cloud_bot'] * (_F32_ONE - u32) + rb['cloud_bot'] * u32
            if self.__lightning_alpha > 0.05:
                flash = np.float32(self.__lightning_alpha * 86.0)
                c_top = np.minimum(_F32_255, c_top + _FLASH_CLOUD_RGB * flash)
            cache_key = None

        la = (0.54 if layer == 0 else (0.78 if layer == 1 else 0.30)) * min(1.0, density)
        la32 = np.float32(la)
        C = self.__cloud_C
        C[0] = c_bot * la32
        C[1] = (c_top - c_bot) * la32

        canvas = self.__canvas
        floor = math.floor

        for cl in self.__clouds_by_layer[layer]:
            cx = cl['x']
            cx_i = floor(cx)
            p = int((cx - cx_i) * 4.0 + 0.5)
            if p == 4:
                p = 0
                cx_i += 1

            ox0, oy0, sh, sw, m_3d, w_2c = cl['phases'][p]
            if sh == 0:
                continue

            x_left = cx_i + ox0
            y_top = cl['cy_i'] + oy0
            x0 = 0 if x_left < 0 else x_left
            y0 = 0 if y_top < 0 else y_top
            x1 = x_left + sw
            if x1 > w:
                x1 = w
            y1 = y_top + sh
            if y1 > h:
                y1 = h
            if x0 >= x1 or y0 >= y1:
                continue

            dst = canvas[y0:y1, x0:x1]
            full = (x0 == x_left) and (x1 == x_left + sw) and (y0 == y_top) and (y1 == y_top + sh)

            if can_cache:
                if cl['cache_key'] != cache_key:
                    cl['cache_key'] = cache_key
                    fresh_slots: list[Any] = [None, None, None, None]
                    cl['cache_data'] = fresh_slots
                cache_data: list[Any] = cl['cache_data']
                entry = cache_data[p]
                if entry is None:
                    inv_a = np.ascontiguousarray(_F32_ONE - m_3d * la32, dtype=np.float32)
                    premul = np.ascontiguousarray(w_2c @ C, dtype=np.float32)
                    entry = (inv_a, premul)
                    cache_data[p] = entry
                inv_a, premul = entry
                if full:
                    dst *= inv_a
                    dst += premul
                else:
                    sx0 = x0 - x_left
                    sy0 = y0 - y_top
                    sx1 = sx0 + (x1 - x0)
                    sy1 = sy0 + (y1 - y0)
                    dst *= inv_a[sy0:sy1, sx0:sx1]
                    dst += premul[sy0:sy1, sx0:sx1]
            else:
                if full:
                    dst *= (_F32_ONE - m_3d * la32)
                    dst += w_2c @ C
                else:
                    sx0 = x0 - x_left
                    sy0 = y0 - y_top
                    sx1 = sx0 + (x1 - x0)
                    sy1 = sy0 + (y1 - y0)
                    dst *= (_F32_ONE - m_3d[sy0:sy1, sx0:sx1] * la32)
                    dst += w_2c[sy0:sy1, sx0:sx1] @ C

    def __render_midground_realms(
        self,
        ra: dict[str, Any],
        rb: dict[str, Any],
        arch_w: float,
        canyon_w: float,
        storm_w: float,
        whale_w: float,
        lan_w: float,
        aur_w: float,
    ):
        # Realm 0: Floating Mossy Sky-Islands + Gliding Sky-Birds
        if arch_w > 0.03:
            dom = self.__dominant_realm('archipelago', ra, rb)
            hs = dom['hue_shift']
            for isl in self.__islands:
                self.__draw_floating_island(isl, arch_w, hs)
            self.__draw_sky_birds(arch_w)

        # Realm 1: Crimson Canyon Floating Sandstone Arches & Spires
        if canyon_w > 0.03:
            dom = self.__dominant_realm('canyon', ra, rb)
            hs = dom['hue_shift']
            for ar in self.__arches:
                self.__draw_canyon_arch(ar, canyon_w, hs)

        # Realm 2: Storm-Lit Floating Fortress Towers
        if storm_w > 0.03:
            dom = self.__dominant_realm('storm', ra, rb)
            hs = dom['hue_shift']
            for ft in self.__fortresses:
                self.__draw_storm_fortress(ft, storm_w, hs)

        # Realm 3: Bioluminescent Celestial Sky-Whales + Trailing Star-Motes
        if whale_w > 0.03:
            dom = self.__dominant_realm('whales', ra, rb)
            hs = dom['hue_shift']
            for wh in self.__whales:
                self.__draw_sky_whale(wh, whale_w, hs)
            if self.__whale_motes:
                c_cy = dom['whale_mote_cyan']
                c_vi = dom['whale_mote_vio']
                for wm in self.__whale_motes:
                    fade = (1.0 - wm['age'] / wm['life']) * whale_w
                    col = c_cy if wm['cyan'] > 0.5 else c_vi
                    self.__add_subpixel(wm['x'], wm['y'], col[0] * fade, col[1] * fade, col[2] * fade)

        # Realm 4: Sister Airships/Sky-Junks, Floating Pagoda Islets & Midground Sky-Lanterns
        if lan_w > 0.03:
            dom = self.__dominant_realm('lanterns', ra, rb)
            hs = dom['hue_shift']
            if self.__sister_baked_hs != hs:
                self.__bake_sister_sprites(hs)
            for ss in self.__sister_ships:
                self.__draw_sister_ship(ss, lan_w)
            for pg in self.__pagodas:
                self.__draw_pagoda_islet(pg, lan_w, hs)
            self.__render_lantern_layer(False, lan_w, hs)

        # Realm 5: Floating Crystalline Glacial Icebergs
        if aur_w > 0.03:
            dom = self.__dominant_realm('aurora', ra, rb)
            hs = dom['hue_shift']
            for ib in self.__icebergs:
                self.__draw_glacial_iceberg(ib, aur_w, hs)

    # ------------------------------------------------------------------
    # REALM LANDMARK & CREATURE RENDERERS
    # ------------------------------------------------------------------

    def __blit_sprite(
        self,
        sprite: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int],
        cx_i: int,
        cy_i: int,
        alpha: float,
    ):
        rgb, a_base, inv_a_full, premul_full, ox0, oy0 = sprite
        sh, sw = a_base.shape[0], a_base.shape[1]
        x_left = cx_i + ox0
        y_top = cy_i + oy0
        w, h = self.__w, self.__h

        x0 = 0 if x_left < 0 else x_left
        y0 = 0 if y_top < 0 else y_top
        x1 = x_left + sw
        if x1 > w:
            x1 = w
        y1 = y_top + sh
        if y1 > h:
            y1 = h
        if x0 >= x1 or y0 >= y1:
            return

        dst = self.__canvas[y0:y1, x0:x1]
        full = (x0 == x_left) and (x1 == x_left + sw) and (y0 == y_top) and (y1 == y_top + sh)

        if alpha >= 0.999:
            if full:
                dst *= inv_a_full
                dst += premul_full
            else:
                sx0 = x0 - x_left
                sy0 = y0 - y_top
                sx1 = sx0 + (x1 - x0)
                sy1 = sy0 + (y1 - y0)
                dst *= inv_a_full[sy0:sy1, sx0:sx1]
                dst += premul_full[sy0:sy1, sx0:sx1]
        else:
            a32 = np.float32(alpha)
            if full:
                a = a_base * a32
                dst *= (_F32_ONE - a)
                dst += rgb * a
            else:
                sx0 = x0 - x_left
                sy0 = y0 - y_top
                sx1 = sx0 + (x1 - x0)
                sy1 = sy0 + (y1 - y0)
                a = a_base[sy0:sy1, sx0:sx1] * a32
                dst *= (_F32_ONE - a)
                dst += rgb[sy0:sy1, sx0:sx1] * a

    def __draw_floating_island(self, isl: dict[str, Any], alpha: float, hs: float):
        cx = isl['x']
        cy = isl['y']
        half_w = max(2.5, isl['w'] * 0.5)
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return

        if isl['baked_hs'] != hs:
            self.__bake_island_sprite(isl, hs)

        cx_i = int(round(cx))
        cy_i = int(round(cy))
        self.__blit_sprite(isl['sprite'], cx_i, cy_i, alpha)

        # Animated 4-blade spinning wooden sails on windmill islands!
        if isl['kind'] == 'windmill':
            hub_x = float(cx_i + isl['wm_wx_off'])
            hub_y = float(cy_i - isl['wm_th'] + 0.6)
            sail_r = 2.8 if self.__w >= 48 else 1.6
            ang0 = self.__time * 2.4 + isl['phase']
            sr, sg, sb = _COL_WINDMILL_SAIL
            sa_w = alpha * 0.94
            cos = math.cos
            sin = math.sin
            ca0 = cos(ang0)
            sa0 = sin(ang0)
            # 4 orthogonal blades: (ca0, sa0), (-sa0, ca0), (-ca0, -sa0), (sa0, -ca0)
            for ca, sa in ((ca0, sa0), (-sa0, ca0), (-ca0, -sa0), (sa0, -ca0)):
                rx_b = ca * sail_r
                ry_b = sa * sail_r
                self.__blend_subpixel(hub_x + rx_b * 0.45, hub_y + ry_b * 0.45, sr, sg, sb, sa_w)
                self.__blend_subpixel(hub_x + rx_b * 0.85, hub_y + ry_b * 0.85, sr, sg, sb, sa_w)
                self.__blend_subpixel(hub_x + rx_b, hub_y + ry_b, sr, sg, sb, sa_w)
            hr, hg, hb = _COL_WINDMILL_HUB
            self.__blend_px(int(round(hub_x)), int(round(hub_y)), hr, hg, hb, alpha)

        # Sparkling waterfall tumbling off the island's cliff edge into the void!
        if isl['has_waterfall']:
            wf_x = cx - half_w * 0.56
            wf_len = 8 if self.__h >= 24 else 4
            inv_wf = 1.0 / float(wf_len + 1.5)
            t9 = self.__time * 9.0 + isl['phase']
            sin = math.sin
            for wy in range(1, wf_len + 1):
                shimmer = 0.60 + 0.40 * sin(t9 - wy * 1.4)
                fade = (1.0 - wy * inv_wf) * shimmer * alpha
                self.__add_subpixel(wf_x, cy + wy, 158.0 * fade, 232.0 * fade, 255.0 * fade)
                if wy == wf_len:
                    f6 = fade * 0.6
                    self.__add_subpixel(wf_x - 0.6, cy + wy + 0.4, 190.0 * f6, 238.0 * f6, 255.0 * f6)

    def __draw_sky_birds(self, alpha: float):
        now = self.__time
        r0, g0, b0 = _COL_BIRD_HI
        r1, g1, b1 = _COL_BIRD_SHD
        a0 = alpha * 0.96
        a1 = alpha * 0.90
        a2 = alpha * 0.85
        sin = math.sin
        for b in self.__birds:
            bx, by = b['x'], b['y']
            wing_dy = -0.75 if sin(now * b['speed'] + b['phase']) > 0.05 else 0.55
            self.__blend_subpixel(bx, by, r0, g0, b0, a0)
            self.__blend_subpixel(bx - 1.0, by + wing_dy, r0, g0, b0, a1)
            self.__blend_subpixel(bx + 1.0, by + wing_dy, r1, g1, b1, a2)

    def __draw_canyon_arch(self, ar: dict[str, Any], alpha: float, hs: float):
        """Sculpt flat-topped Monument-Valley floating sandstone arches & spires."""
        cx = ar['x']
        half_w = max(3.0, ar['w'] * 0.5)
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return
        if ar['baked_hs'] != hs:
            self.__bake_canyon_arch(ar, hs)
        self.__blit_sprite(ar['sprite'], int(round(cx)), int(round(ar['y'])), alpha)

    def __draw_storm_fortress(self, ft: dict[str, Any], alpha: float, hs: float):
        cx = ft['x']
        half_w = max(3.5, ft['w'] * 0.5)
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return

        if ft['baked_hs'] != hs:
            self.__bake_storm_fortress(ft, hs)

        cx_i = int(round(cx))
        cy_i = int(round(ft['y']))
        flash = self.__lightning_alpha

        if flash <= 0.01:
            self.__blit_sprite(ft['sprite'], cx_i, cy_i, alpha)
        else:
            tr_rgb, tr_a, tr_inv_a, _, ox0, oy0 = ft['sprite']
            fl32 = np.float32(flash)
            lit_rgb = tr_rgb + ft['flash_delta'] * fl32
            if flash > 0.22:
                lit_rgb[ft['rim_mask']] = ft['hull_rim_base'] + ft['hull_rim_fl'] * fl32
            lit_premul = lit_rgb * tr_a
            self.__blit_sprite((lit_rgb, tr_a, tr_inv_a, lit_premul, ox0, oy0), cx_i, cy_i, alpha)

        # Blazing warm amber beacon windows cutting sharply through the storm!
        br, bg, bb = _COL_BEACON
        t68 = self.__time * 6.8 + ft['phase']
        sin = math.sin
        w, h = self.__w, self.__h
        for tx_off, wy_off, rel_x, has_lower in ft['beacons']:
            tx_c = cx_i + tx_off
            if tx_c < 0 or tx_c >= w:
                continue
            flick = 0.85 + 0.15 * sin(t68 + rel_x * 5.0)
            wy = cy_i + wy_off
            if 0 <= wy < h:
                self.__blend_px(tx_c, wy, br * flick, bg * flick, bb * flick, alpha)
                af = alpha * flick
                self.__add_subpixel(float(tx_c), float(wy), 145.0 * af, 82.0 * af, 16.0 * af)
            if has_lower and 0 <= cy_i - 2 < h:
                f92 = 0.92 * flick
                self.__blend_px(tx_c, cy_i - 2, br * f92, bg * f92, bb * f92, alpha)

    def __draw_sky_whale(self, wh: dict[str, Any], alpha: float, hs: float):
        """Sculpt a graceful bioluminescent humpback celestial sky-whale."""
        cx = wh['x']
        cy = wh['y']
        length = max(5.5, wh['len'])
        if cx + length * 0.7 < -2 or cx - length * 0.7 > self.__w + 2:
            return

        hs_w = hs + wh['hue_off']
        if wh['baked_hs'] != hs_w:
            self.__bake_whale_frames(wh, hs_w)

        now = self.__time
        t24 = now * 2.4
        ph = wh['phase']
        theta = (t24 + ph) % _TWO_PI
        k = int(theta * _WHALE_PHASE_SCALE + 0.5)
        if k >= _WHALE_N_FRAMES:
            k = 0
        tr_T, tr_E, tr_1mT, ox0, oy0 = wh['frames'][k]

        cx_i = int(round(cx))
        cy_i = int(round(cy))
        sh, sw = tr_T.shape[0], tr_T.shape[1]
        x_left = cx_i + ox0
        y_top = cy_i + oy0
        w, h = self.__w, self.__h

        x0 = 0 if x_left < 0 else x_left
        y0 = 0 if y_top < 0 else y_top
        x1 = x_left + sw
        if x1 > w:
            x1 = w
        y1 = y_top + sh
        if y1 > h:
            y1 = h
        if x0 < x1 and y0 < y1:
            dst = self.__canvas[y0:y1, x0:x1]
            full = (x0 == x_left) and (x1 == x_left + sw) and (y0 == y_top) and (y1 == y_top + sh)
            if alpha >= 0.999:
                if full:
                    dst *= tr_T
                    dst += tr_E
                else:
                    sx0 = x0 - x_left
                    sy0 = y0 - y_top
                    sx1 = sx0 + (x1 - x0)
                    sy1 = sy0 + (y1 - y0)
                    dst *= tr_T[sy0:sy1, sx0:sx1]
                    dst += tr_E[sy0:sy1, sx0:sx1]
            else:
                a32 = np.float32(alpha)
                if full:
                    dst *= (_F32_ONE - tr_1mT * a32)
                    dst += tr_E * a32
                else:
                    sx0 = x0 - x_left
                    sy0 = y0 - y_top
                    sx1 = sx0 + (x1 - x0)
                    sy1 = sy0 + (y1 - y0)
                    dst *= (_F32_ONE - tr_1mT[sy0:sy1, sx0:sx1] * a32)
                    dst += tr_E[sy0:sy1, sx0:sx1] * a32

        # Live twinkling bioluminescent runes along the whale's flank!
        gc_r, gc_g, gc_b = wh['glow_cyan']
        t42 = now * 4.2
        rune_scale = 0.58 * alpha
        sin = math.sin
        add_sp = self.__add_subpixel
        wf_lim = float(w) + 2.0
        for px_off, swim_amp, swim_ph, arch, rune_ph in wh['rune_steps']:
            px = cx + px_off
            if -2.0 <= px <= wf_lim:
                py_c = cy + sin(t24 + swim_ph) * swim_amp + arch
                sp = rune_scale * (0.65 + 0.35 * sin(t42 + rune_ph))
                add_sp(px, py_c + 0.1, gc_r * sp, gc_g * sp, gc_b * sp)

    def __draw_sister_ship(self, ss: dict[str, Any], alpha: float):
        cx = ss['x']
        if cx < -7 or cx > self.__w + 7:
            return
        cy = ss['y'] + math.sin(self.__time * 1.4 + ss['phase']) * 0.7 * self.__scale_y
        ix, iy = int(round(cx)), int(round(cy))
        kind = ss['kind']
        self.__blit_sprite(self.__sister_sprites[kind], ix, iy, alpha)
        if kind == 'blimp':
            self.__add_subpixel(float(ix), float(iy + 1), 110.0 * alpha, 72.0 * alpha, 22.0 * alpha)

    def __draw_pagoda_islet(self, pg: dict[str, Any], alpha: float, hs: float):
        cx = pg['x']
        half_w = max(3.0, pg['w'] * 0.5)
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return
        if pg['baked_hs'] != hs:
            self.__bake_pagoda_islet(pg, hs)
        ix, iy = int(round(cx)), int(round(pg['y']))
        self.__blit_sprite(pg['sprite'], ix, iy, alpha)
        if self.__h >= 24:
            self.__add_subpixel(float(ix), float(iy - 1), 125.0 * alpha, 74.0 * alpha, 20.0 * alpha)

    def __render_lantern_layer(self, foreground: bool, alpha: float, hs: float):
        now = self.__time
        t14 = now * 1.4
        t56 = now * 5.6
        layer_scale = alpha * (0.98 if foreground else 0.78)
        sin = math.sin
        floor = math.floor
        add_sp = self.__add_subpixel
        mv = self.__canvas_mv
        w = self.__w
        w2 = w - 2
        h2 = self.__h - 2
        stride = self.__stride
        lanterns = self.__lanterns_fg if foreground else self.__lanterns_bg

        for lan in lanterns:
            if lan[7] != hs:
                lan[8] = _shift_rgb_hue(lan[6], hs * 0.25)
                lan[7] = hs
            sp = lan[4]
            lx = lan[0] + sin(t14 + sp) * lan[5]
            ly = lan[1]
            a = layer_scale * (0.84 + 0.16 * sin(t56 + sp))
            r, g, b = lan[8]
            rc, gc, bc = r * a, g * a, b * a
            hr, hg, hb = rc * 0.28, gc * 0.22, bc * 0.12
            a65 = a * 0.65
            fr, fg, fb = 255.0 * a65, 232.0 * a65, 152.0 * a65

            x0 = int(lx) if lx >= 0.0 else floor(lx)
            y0 = int(ly) if ly >= 0.0 else floor(ly)
            if 1 <= x0 < w2 and 1 <= y0 < h2:
                # Combined exact bilinear splat for core (lx, ly) + 3 integer-offset halo lobes!
                fx = lx - x0
                fy = ly - y0
                ifx = 1.0 - fx
                ify = 1.0 - fy
                w00 = ifx * ify
                w01 = fx * ify
                w10 = ifx * fy
                w11 = fx * fy
                if w00 <= 0.01:
                    w00 = 0.0
                if w01 <= 0.01:
                    w01 = 0.0
                if w10 <= 0.01:
                    w10 = 0.0
                if w11 <= 0.01:
                    w11 = 0.0

                i00 = y0 * stride + x0 * 3
                # Row y0
                if w00 > 0.0:
                    im = i00 - 3
                    mv[im] += hr * w00
                    mv[im + 1] += hg * w00
                    mv[im + 2] += hb * w00
                mv[i00] += rc * w00 + hr * w01
                mv[i00 + 1] += gc * w00 + hg * w01
                mv[i00 + 2] += bc * w00 + hb * w01
                i01 = i00 + 3
                mv[i01] += rc * w01 + hr * w00
                mv[i01 + 1] += gc * w01 + hg * w00
                mv[i01 + 2] += bc * w01 + hb * w00
                if w01 > 0.0:
                    ip = i00 + 6
                    mv[ip] += hr * w01
                    mv[ip + 1] += hg * w01
                    mv[ip + 2] += hb * w01
                # Row y0 + 1
                i10 = i00 + stride
                if w10 > 0.0:
                    im = i10 - 3
                    mv[im] += hr * w10
                    mv[im + 1] += hg * w10
                    mv[im + 2] += hb * w10
                mv[i10] += rc * w10 + hr * (w11 + w00)
                mv[i10 + 1] += gc * w10 + hg * (w11 + w00)
                mv[i10 + 2] += bc * w10 + hb * (w11 + w00)
                i11 = i10 + 3
                mv[i11] += rc * w11 + hr * (w10 + w01)
                mv[i11 + 1] += gc * w11 + hg * (w10 + w01)
                mv[i11 + 2] += bc * w11 + hb * (w10 + w01)
                if w11 > 0.0:
                    ip = i10 + 6
                    mv[ip] += hr * w11
                    mv[ip + 1] += hg * w11
                    mv[ip + 2] += hb * w11
                # Row y0 + 2
                i20 = i10 + stride
                if w10 > 0.0:
                    mv[i20] += hr * w10
                    mv[i20 + 1] += hg * w10
                    mv[i20 + 2] += hb * w10
                if w11 > 0.0:
                    i21 = i20 + 3
                    mv[i21] += hr * w11
                    mv[i21 + 1] += hg * w11
                    mv[i21 + 2] += hb * w11

                # Warm flame top at (lx, ly - 0.55) sharing x0, fx, ifx!
                ly2 = ly - 0.55
                y02 = int(ly2)
                fy2 = ly2 - y02
                ify2 = 1.0 - fy2
                j00 = y02 * stride + x0 * 3
                wt = ifx * ify2
                if wt > 0.01:
                    mv[j00] += fr * wt
                    mv[j00 + 1] += fg * wt
                    mv[j00 + 2] += fb * wt
                wt = fx * ify2
                if wt > 0.01:
                    j01 = j00 + 3
                    mv[j01] += fr * wt
                    mv[j01 + 1] += fg * wt
                    mv[j01 + 2] += fb * wt
                j10 = j00 + stride
                wt = ifx * fy2
                if wt > 0.01:
                    mv[j10] += fr * wt
                    mv[j10 + 1] += fg * wt
                    mv[j10 + 2] += fb * wt
                wt = fx * fy2
                if wt > 0.01:
                    j11 = j10 + 3
                    mv[j11] += fr * wt
                    mv[j11 + 1] += fg * wt
                    mv[j11 + 2] += fb * wt
            else:
                add_sp(lx, ly, rc, gc, bc)
                add_sp(lx, ly - 0.55, fr, fg, fb)
                add_sp(lx - 1.0, ly, hr, hg, hb)
                add_sp(lx + 1.0, ly, hr, hg, hb)
                add_sp(lx, ly + 1.0, hr, hg, hb)

    def __draw_glacial_iceberg(self, ib: dict[str, Any], alpha: float, hs: float):
        """Sculpt sharp faceted crystalline floating glacial icebergs with sparkling peaks."""
        cx = ib['x']
        cy = ib['y']
        half_w = max(3.0, ib['w'] * 0.5)
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return
        if ib['baked_hs'] != hs:
            self.__bake_glacial_iceberg(ib, hs)
        self.__blit_sprite(ib['sprite'], int(round(cx)), int(round(cy)), alpha)

        # Twinkling ice-crystal sparkles on the tallest peak!
        ice_h = max(3.0, ib['h'])
        peak_x = cx + half_w * 0.08
        peak_y = cy - ice_h * 0.86
        s_val = math.sin(self.__time * 4.4 + float(ib['seed']) * 2.3)
        glint = 0.35 + 0.65 * (s_val * s_val if s_val > 0.0 else 0.0)
        g_a = alpha * glint
        w_v = 255.0 * g_a
        self.__add_subpixel(peak_x, peak_y, w_v, w_v, w_v)
        sr, sg, sb = 130.0 * g_a, 240.0 * g_a, w_v
        self.__add_subpixel(peak_x - 0.9, peak_y, sr, sg, sb)
        self.__add_subpixel(peak_x + 0.9, peak_y, sr, sg, sb)

    # ------------------------------------------------------------------
    # HERO STEAMPUNK AIRSHIP + SEARCHLIGHT CONE + CURLING STEAM TRAIL
    # ------------------------------------------------------------------

    def __render_airship_and_trail(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        w, h = self.__w, self.__h
        now = self.__time
        if u <= 0.0:
            t0, t1, t2 = ra['ship_tint_t']
            st_r, st_g, st_b = ra['steam_col_t']
            search_a = ra['searchlight']
        else:
            inv_u = 1.0 - u
            ta0, ta1, ta2 = ra['ship_tint_t']
            tb0, tb1, tb2 = rb['ship_tint_t']
            t0 = ta0 * inv_u + tb0 * u
            t1 = ta1 * inv_u + tb1 * u
            t2 = ta2 * inv_u + tb2 * u
            sa0, sa1, sa2 = ra['steam_col_t']
            sb0, sb1, sb2 = rb['steam_col_t']
            st_r = sa0 * inv_u + sb0 * u
            st_g = sa1 * inv_u + sb1 * u
            st_b = sa2 * inv_u + sb2 * u
            search_a = ra['searchlight'] * inv_u + rb['searchlight'] * u

        if self.__lightning_alpha > 0.05:
            fl = self.__lightning_alpha * 0.32
            t0 = min(1.35, t0 + fl)
            t1 = min(1.35, t1 + fl)
            t2 = min(1.35, t2 + fl)

        sx = int(round(self.__ship_x))
        sy = int(round(self.__ship_y))

        # 1. Curling sunlit/moonlit steam puffs trailing gracefully from the brass chimney
        blend_sp = self.__blend_subpixel
        sin = math.sin
        half_pi = math.pi * 0.5
        wide = w >= 48
        st_r96, st_g96, st_b96 = st_r * 0.96, st_g * 0.96, st_b * 0.96
        st_r80, st_g80, st_b80 = st_r * 0.80, st_g * 0.80, st_b * 0.80
        mv = self.__canvas_mv
        w1, h1 = self.__w1, self.__h1
        stride = self.__stride
        for pf in self.__steam_puffs:
            life_frac = pf[4] / pf[5]
            ramp = life_frac * 4.0
            fade = (1.0 if ramp >= 1.0 else sin(ramp * half_pi)) * ((1.0 - life_frac) ** 1.15)
            a = fade * 0.88
            if a > 0.02:
                px_p = pf[0]
                py_p = pf[1]
                if 0.0 <= px_p < w1 and 0.0 <= py_p < h1:
                    x0 = int(px_p)
                    y0 = int(py_p)
                    fx = px_p - x0
                    fy = py_p - y0
                    ifx = 1.0 - fx
                    ify = 1.0 - fy
                    i00 = y0 * stride + x0 * 3
                    w_a = ifx * ify * a
                    if w_a > 0.01:
                        inv = 1.0 - w_a
                        mv[i00] = mv[i00] * inv + st_r * w_a
                        mv[i00 + 1] = mv[i00 + 1] * inv + st_g * w_a
                        mv[i00 + 2] = mv[i00 + 2] * inv + st_b * w_a
                    w_a = fx * ify * a
                    if w_a > 0.01:
                        i01 = i00 + 3
                        inv = 1.0 - w_a
                        mv[i01] = mv[i01] * inv + st_r * w_a
                        mv[i01 + 1] = mv[i01 + 1] * inv + st_g * w_a
                        mv[i01 + 2] = mv[i01 + 2] * inv + st_b * w_a
                    i10 = i00 + stride
                    w_a = ifx * fy * a
                    if w_a > 0.01:
                        inv = 1.0 - w_a
                        mv[i10] = mv[i10] * inv + st_r * w_a
                        mv[i10 + 1] = mv[i10 + 1] * inv + st_g * w_a
                        mv[i10 + 2] = mv[i10 + 2] * inv + st_b * w_a
                    w_a = fx * fy * a
                    if w_a > 0.01:
                        i11 = i10 + 3
                        inv = 1.0 - w_a
                        mv[i11] = mv[i11] * inv + st_r * w_a
                        mv[i11 + 1] = mv[i11 + 1] * inv + st_g * w_a
                        mv[i11 + 2] = mv[i11 + 2] * inv + st_b * w_a
                else:
                    blend_sp(px_p, py_p, st_r, st_g, st_b, a)
                if pf[6] > 0.68 and wide:
                    blend_sp(px_p - 0.6, py_p - 0.5, st_r96, st_g96, st_b96, a * 0.65)
                    blend_sp(px_p + 0.45, py_p + 0.35, st_r80, st_g80, st_b80, a * 0.45)

        # 2. Precomputed Volumetric Golden Forward Searchlight Cone in dark sky-realms!
        if search_a > 0.04:
            if search_a != self.__sl_cache_a:
                np.multiply(self.__searchlight_rgb, np.float32(search_a), out=self.__sl_scaled)
                self.__sl_cache_a = search_a
            nose_x = sx + (5 if wide else 3)
            nose_y = sy + 1
            sl_rgb = self.__sl_scaled
            sh_s, sw_s = sl_rgb.shape[0], sl_rgb.shape[1]
            y_top = nose_y + self.__searchlight_oy0
            x0 = 0 if nose_x < 0 else nose_x
            y0 = 0 if y_top < 0 else y_top
            x1 = nose_x + sw_s
            if x1 > w:
                x1 = w
            y1 = y_top + sh_s
            if y1 > h:
                y1 = h
            if x0 < x1 and y0 < y1:
                sx0 = x0 - nose_x
                sy0 = y0 - y_top
                self.__canvas[y0:y1, x0:x1] += sl_rgb[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]

        # 3. Crisp Pixel-Art Airship Silhouette (64x32 full detail vs 32x16 miniature)
        if wide and h >= 24:
            self.__draw_airship_hero(sx, sy, (t0, t1, t2), search_a, now)
        else:
            self.__draw_airship_mini(sx, sy, (t0, t1, t2), now)

    def __draw_airship_hero(
        self,
        sx: int,
        sy: int,
        tint_key: tuple[float, float, float],
        search_a: float,
        now: float,
    ):
        if self.__hero_tint_key != tint_key:
            t0, t1, t2 = tint_key
            tint_arr = np.array([t0, t1, t2], dtype=np.float32)
            tinted = np.clip(_HERO_BASE_RGB * tint_arr, _F32_ZERO, _F32_255)
            combined = np.where(_HERO_TINTED_MASK, tinted, _HERO_UNTINTED_RGB)
            np.multiply(combined, _HERO_ALPHA, out=self.__hero_premul)
            env_hi = (min(255.0, 255.0 * t0), min(255.0, 246.0 * t1), min(255.0, 222.0 * t2))
            crimson = (min(255.0, 204.0 * t0), min(255.0, 44.0 * t1), min(255.0, 48.0 * t2))
            crimson_hi = (
                min(255.0, crimson[0] * 1.18),
                min(255.0, crimson[1] * 1.18),
                min(255.0, crimson[2] * 1.18),
            )
            brass = (min(255.0, 236.0 * t0), min(255.0, 184.0 * t1), min(255.0, 74.0 * t2))
            brass_dk = (min(255.0, 150.0 * t0), min(255.0, 106.0 * t1), min(255.0, 44.0 * t2))
            self.__hero_dyn_cols = (env_hi, crimson, crimson_hi, brass, brass_dk)
            self.__hero_tint_key = tint_key

        # Blit entire 11x7 static hull, belt, ribs, chimney, rigging, gondola & bow lantern in 2 C ops!
        w, h = self.__w, self.__h
        x_left = sx - 5
        y_top = sy - 4
        if x_left >= 0 and x_left + 11 <= w and y_top >= 0 and y_top + 7 <= h:
            dst = self.__canvas[y_top : y_top + 7, x_left : x_left + 11]
            dst *= _HERO_INV_A
            dst += self.__hero_premul
        else:
            x0 = 0 if x_left < 0 else x_left
            y0 = 0 if y_top < 0 else y_top
            x1 = min(w, x_left + 11)
            y1 = min(h, y_top + 7)
            if x0 < x1 and y0 < y1:
                sx0 = x0 - x_left
                sy0 = y0 - y_top
                sx1 = sx0 + (x1 - x0)
                sy1 = sy0 + (y1 - y0)
                dst = self.__canvas[y0:y1, x0:x1]
                dst *= _HERO_INV_A[sy0:sy1, sx0:sx1]
                dst += self.__hero_premul[sy0:sy1, sx0:sx1]

        env_hi, crimson, crimson_hi, brass, brass_dk = self.__hero_dyn_cols

        # Pulsing golden cabin portholes (3 pixels)
        port_pulse = 0.92 + 0.08 * math.sin(now * 4.6)
        pr = 255.0 * port_pulse
        pg = 224.0 * port_pulse
        pb = 108.0 * port_pulse
        self.__set_px(sx - 2, sy + 1, pr, pg, pb)
        self.__set_px(sx, sy + 1, pr, pg, pb)
        self.__set_px(sx + 2, sy + 1, pr, pg, pb)

        # Fluttering crimson tail pennant (dx = -6, -7)
        now_95 = now * 9.5
        f1 = 0 if math.sin(now_95) >= 0.0 else -1
        f2 = 0 if math.sin(now_95 - 1.2) >= 0.0 else -1
        self.__set_px(sx - 6, sy - 3 + f1, crimson[0], crimson[1], crimson[2])
        self.__blend_px(sx - 7, sy - 3 + f2, crimson_hi[0], crimson_hi[1], crimson_hi[2], 0.90)

        # Warm porthole cabin glow halo in dark realms
        if search_a > 0.15:
            g = search_a * 0.30
            gr, gg, gb = 255.0 * g, 178.0 * g, 58.0 * g
            py_g = float(sy + 1.8)
            self.__add_subpixel(float(sx - 2), py_g, gr, gg, gb)
            self.__add_subpixel(float(sx), py_g, gr, gg, gb)
            self.__add_subpixel(float(sx + 2), py_g, gr, gg, gb)

        # Bow navigation lantern glow
        if search_a > 0.1:
            self.__add_subpixel(float(sx + 5), float(sy + 1), 145.0 * search_a, 114.0 * search_a, 46.0 * search_a)

        # Animated spinning brass propeller at stern (sx - 5, sy + 1)
        spin = int(self.__prop_phase) % 3
        self.__set_px(sx - 5, sy + 1, brass[0], brass[1], brass[2])
        if spin == 0:
            self.__blend_px(sx - 5, sy, env_hi[0], env_hi[1], env_hi[2], 0.92)
            self.__blend_px(sx - 5, sy + 2, brass[0], brass[1], brass[2], 0.88)
        elif spin == 1:
            self.__blend_px(sx - 5, sy, brass_dk[0], brass_dk[1], brass_dk[2], 0.55)
            self.__blend_px(sx - 5, sy + 2, brass_dk[0], brass_dk[1], brass_dk[2], 0.55)
            self.__blend_px(sx - 6, sy + 1, env_hi[0], env_hi[1], env_hi[2], 0.62)
        else:
            self.__blend_px(sx - 5, sy, brass[0], brass[1], brass[2], 0.82)
            self.__blend_px(sx - 5, sy + 2, env_hi[0], env_hi[1], env_hi[2], 0.86)

    def __draw_airship_mini(
        self,
        sx: int,
        sy: int,
        tint_key: tuple[float, float, float],
        now: float,
    ):
        """Crisp miniature ~7x5px airship variant for compact displays (e.g. 32x16)."""
        if self.__mini_tint_key != tint_key:
            t0, t1, t2 = tint_key
            tint_arr = np.array([t0, t1, t2], dtype=np.float32)
            tinted = np.clip(_MINI_BASE_RGB * tint_arr, _F32_ZERO, _F32_255)
            combined = np.where(_MINI_TINTED_MASK, tinted, _MINI_UNTINTED_RGB)
            np.multiply(combined, _MINI_ALPHA, out=self.__mini_premul)
            crimson = (min(255.0, 202.0 * t0), min(255.0, 46.0 * t1), min(255.0, 50.0 * t2))
            brass = (min(255.0, 232.0 * t0), min(255.0, 182.0 * t1), min(255.0, 74.0 * t2))
            self.__mini_dyn_cols = (crimson, brass)
            self.__mini_tint_key = tint_key

        w, h = self.__w, self.__h
        x_left = sx - 3
        y_top = sy - 2
        if x_left >= 0 and x_left + 7 <= w and y_top >= 0 and y_top + 4 <= h:
            dst = self.__canvas[y_top : y_top + 4, x_left : x_left + 7]
            dst *= _MINI_INV_A
            dst += self.__mini_premul
        else:
            x0 = 0 if x_left < 0 else x_left
            y0 = 0 if y_top < 0 else y_top
            x1 = min(w, x_left + 7)
            y1 = min(h, y_top + 4)
            if x0 < x1 and y0 < y1:
                sx0 = x0 - x_left
                sy0 = y0 - y_top
                sx1 = sx0 + (x1 - x0)
                sy1 = sy0 + (y1 - y0)
                dst = self.__canvas[y0:y1, x0:x1]
                dst *= _MINI_INV_A[sy0:sy1, sx0:sx1]
                dst += self.__mini_premul[sy0:sy1, sx0:sx1]

        crimson, brass = self.__mini_dyn_cols
        self.__set_px(sx - 4, sy - 1 - (1 if math.sin(now * 9.0) > 0.0 else 0), crimson[0], crimson[1], crimson[2])
        if int(self.__prop_phase) % 2 == 0:
            self.__set_px(sx - 3, sy + 1, brass[0], brass[1], brass[2])
        else:
            self.__blend_px(sx - 3, sy, brass[0], brass[1], brass[2], 0.75)
            self.__blend_px(sx - 3, sy + 2, brass[0], brass[1], brass[2], 0.75)

    def __render_particles(
        self,
        foreground: bool,
        storm_w: float,
        canyon_w: float,
        aur_w: float,
        whale_w: float,
    ):
        if storm_w <= 0.20 and aur_w <= 0.20 and canyon_w <= 0.20 and (foreground or whale_w <= 0.25):
            return

        particles = self.__particles_fg if foreground else self.__particles_bg
        add_sp = self.__add_subpixel
        mv = self.__canvas_mv
        w1, h1 = self.__w1, self.__h1
        stride = self.__stride

        if storm_w > 0.20:
            # Crisp diagonal driving silver rain streaks (3 segments share fy/ify!)
            a = storm_w * (0.72 if foreground else 0.44)
            r0, g0, b0 = 176.0 * a, 208.0 * a, 246.0 * a
            r1, g1, b1 = 128.0 * a, 162.0 * a, 208.0 * a
            r2, g2, b2 = 68.0 * a, 96.0 * a, 144.0 * a
            w3 = w1 - 2
            for p in particles:
                px = p[0]
                py = p[1]
                x0 = int(px)
                y0 = int(py)
                if 0 <= x0 < w3 and 2 <= y0 < h1:
                    fy = py - y0
                    ify = 1.0 - fy
                    # Segment 0: (px, py)
                    fx = px - x0
                    ifx = 1.0 - fx
                    row = y0 * stride
                    i00 = row + x0 * 3
                    wt = ifx * ify
                    if wt > 0.01:
                        mv[i00] += r0 * wt
                        mv[i00 + 1] += g0 * wt
                        mv[i00 + 2] += b0 * wt
                    wt = fx * ify
                    if wt > 0.01:
                        i01 = i00 + 3
                        mv[i01] += r0 * wt
                        mv[i01 + 1] += g0 * wt
                        mv[i01 + 2] += b0 * wt
                    i10 = i00 + stride
                    wt = ifx * fy
                    if wt > 0.01:
                        mv[i10] += r0 * wt
                        mv[i10 + 1] += g0 * wt
                        mv[i10 + 2] += b0 * wt
                    wt = fx * fy
                    if wt > 0.01:
                        i11 = i10 + 3
                        mv[i11] += r0 * wt
                        mv[i11 + 1] += g0 * wt
                        mv[i11 + 2] += b0 * wt
                    # Segment 1: (px + 0.7, py - 1.0)
                    px1 = px + 0.7
                    x1 = int(px1)
                    fx = px1 - x1
                    ifx = 1.0 - fx
                    row -= stride
                    i00 = row + x1 * 3
                    wt = ifx * ify
                    if wt > 0.01:
                        mv[i00] += r1 * wt
                        mv[i00 + 1] += g1 * wt
                        mv[i00 + 2] += b1 * wt
                    wt = fx * ify
                    if wt > 0.01:
                        i01 = i00 + 3
                        mv[i01] += r1 * wt
                        mv[i01 + 1] += g1 * wt
                        mv[i01 + 2] += b1 * wt
                    i10 = i00 + stride
                    wt = ifx * fy
                    if wt > 0.01:
                        mv[i10] += r1 * wt
                        mv[i10 + 1] += g1 * wt
                        mv[i10 + 2] += b1 * wt
                    wt = fx * fy
                    if wt > 0.01:
                        i11 = i10 + 3
                        mv[i11] += r1 * wt
                        mv[i11 + 1] += g1 * wt
                        mv[i11 + 2] += b1 * wt
                    # Segment 2: (px + 1.4, py - 2.0)
                    px2 = px + 1.4
                    x2 = int(px2)
                    fx = px2 - x2
                    ifx = 1.0 - fx
                    row -= stride
                    i00 = row + x2 * 3
                    wt = ifx * ify
                    if wt > 0.01:
                        mv[i00] += r2 * wt
                        mv[i00 + 1] += g2 * wt
                        mv[i00 + 2] += b2 * wt
                    wt = fx * ify
                    if wt > 0.01:
                        i01 = i00 + 3
                        mv[i01] += r2 * wt
                        mv[i01 + 1] += g2 * wt
                        mv[i01 + 2] += b2 * wt
                    i10 = i00 + stride
                    wt = ifx * fy
                    if wt > 0.01:
                        mv[i10] += r2 * wt
                        mv[i10 + 1] += g2 * wt
                        mv[i10 + 2] += b2 * wt
                    wt = fx * fy
                    if wt > 0.01:
                        i11 = i10 + 3
                        mv[i11] += r2 * wt
                        mv[i11 + 1] += g2 * wt
                        mv[i11 + 2] += b2 * wt
                else:
                    add_sp(px, py, r0, g0, b0)
                    add_sp(px + 0.7, py - 1.0, r1, g1, b1)
                    add_sp(px + 1.4, py - 2.0, r2, g2, b2)
        else:
            t38 = self.__time * 3.8
            sin = math.sin
            if aur_w > 0.20:
                base = aur_w * (0.80 if foreground else 0.48)
                cr, cg, cb = 226.0, 248.0, 255.0
                snow_mode = True
            elif canyon_w > 0.20:
                base = canyon_w * (0.74 if foreground else 0.46)
                cr, cg, cb = 255.0, 208.0, 110.0
                snow_mode = False
            else:
                base = whale_w * 0.42
                cr, cg, cb = 132.0, 238.0, 255.0
                snow_mode = False

            for p in particles:
                px = p[0]
                py = p[1]
                tw = 0.55 + 0.45 * sin(t38 + p[3])
                a = base * (0.72 + 0.28 * tw) if snow_mode else base * tw
                r, g, b = cr * a, cg * a, cb * a
                x0 = int(px)
                y0 = int(py)
                if 0 <= x0 < w1 and 0 <= y0 < h1:
                    fx = px - x0
                    fy = py - y0
                    ifx = 1.0 - fx
                    ify = 1.0 - fy
                    i00 = y0 * stride + x0 * 3
                    wt = ifx * ify
                    if wt > 0.01:
                        mv[i00] += r * wt
                        mv[i00 + 1] += g * wt
                        mv[i00 + 2] += b * wt
                    wt = fx * ify
                    if wt > 0.01:
                        i01 = i00 + 3
                        mv[i01] += r * wt
                        mv[i01 + 1] += g * wt
                        mv[i01 + 2] += b * wt
                    i10 = i00 + stride
                    wt = ifx * fy
                    if wt > 0.01:
                        mv[i10] += r * wt
                        mv[i10 + 1] += g * wt
                        mv[i10 + 2] += b * wt
                    wt = fx * fy
                    if wt > 0.01:
                        i11 = i10 + 3
                        mv[i11] += r * wt
                        mv[i11 + 1] += g * wt
                        mv[i11 + 2] += b * wt
                else:
                    add_sp(px, py, r, g, b)

    # ------------------------------------------------------------------
    # FAST FLAT-MEMORYVIEW PIXEL & SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

    def __set_px(self, x: int, y: int, r: float, g: float, b: float):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            idx = (y * self.__w + x) * 3
            mv = self.__canvas_mv
            mv[idx] = r
            mv[idx + 1] = g
            mv[idx + 2] = b

    def __blend_px(self, x: int, y: int, r: float, g: float, b: float, alpha: float):
        if alpha <= 0.01 or x < 0 or x >= self.__w or y < 0 or y >= self.__h:
            return
        idx = (y * self.__w + x) * 3
        mv = self.__canvas_mv
        if alpha >= 0.99:
            mv[idx] = r
            mv[idx + 1] = g
            mv[idx + 2] = b
            return
        inv = 1.0 - alpha
        mv[idx] = mv[idx] * inv + r * alpha
        mv[idx + 1] = mv[idx + 1] * inv + g * alpha
        mv[idx + 2] = mv[idx + 2] * inv + b * alpha

    def __blend_subpixel(self, x: float, y: float, r: float, g: float, b: float, alpha: float):
        if alpha <= 0.01:
            return
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        ifx = 1.0 - fx
        ify = 1.0 - fy
        w = self.__w
        mv = self.__canvas_mv

        if 0 <= x0 < self.__w1 and 0 <= y0 < self.__h1:
            i00 = (y0 * w + x0) * 3
            a = ifx * ify * alpha
            if a > 0.01:
                inv = 1.0 - a
                mv[i00] = mv[i00] * inv + r * a
                mv[i00 + 1] = mv[i00 + 1] * inv + g * a
                mv[i00 + 2] = mv[i00 + 2] * inv + b * a
            a = fx * ify * alpha
            if a > 0.01:
                i01 = i00 + 3
                inv = 1.0 - a
                mv[i01] = mv[i01] * inv + r * a
                mv[i01 + 1] = mv[i01 + 1] * inv + g * a
                mv[i01 + 2] = mv[i01 + 2] * inv + b * a
            i10 = i00 + self.__stride
            a = ifx * fy * alpha
            if a > 0.01:
                inv = 1.0 - a
                mv[i10] = mv[i10] * inv + r * a
                mv[i10 + 1] = mv[i10 + 1] * inv + g * a
                mv[i10 + 2] = mv[i10 + 2] * inv + b * a
            a = fx * fy * alpha
            if a > 0.01:
                i11 = i10 + 3
                inv = 1.0 - a
                mv[i11] = mv[i11] * inv + r * a
                mv[i11 + 1] = mv[i11 + 1] * inv + g * a
                mv[i11 + 2] = mv[i11 + 2] * inv + b * a
            return

        h = self.__h
        if 0 <= y0 < h:
            row = y0 * w
            if 0 <= x0 < w:
                a = ifx * ify * alpha
                if a > 0.01:
                    idx = (row + x0) * 3
                    inv = 1.0 - a
                    mv[idx] = mv[idx] * inv + r * a
                    mv[idx + 1] = mv[idx + 1] * inv + g * a
                    mv[idx + 2] = mv[idx + 2] * inv + b * a
            x1 = x0 + 1
            if 0 <= x1 < w:
                a = fx * ify * alpha
                if a > 0.01:
                    idx = (row + x1) * 3
                    inv = 1.0 - a
                    mv[idx] = mv[idx] * inv + r * a
                    mv[idx + 1] = mv[idx + 1] * inv + g * a
                    mv[idx + 2] = mv[idx + 2] * inv + b * a
        y1 = y0 + 1
        if 0 <= y1 < h:
            row = y1 * w
            if 0 <= x0 < w:
                a = ifx * fy * alpha
                if a > 0.01:
                    idx = (row + x0) * 3
                    inv = 1.0 - a
                    mv[idx] = mv[idx] * inv + r * a
                    mv[idx + 1] = mv[idx + 1] * inv + g * a
                    mv[idx + 2] = mv[idx + 2] * inv + b * a
            x1 = x0 + 1
            if 0 <= x1 < w:
                a = fx * fy * alpha
                if a > 0.01:
                    idx = (row + x1) * 3
                    inv = 1.0 - a
                    mv[idx] = mv[idx] * inv + r * a
                    mv[idx + 1] = mv[idx + 1] * inv + g * a
                    mv[idx + 2] = mv[idx + 2] * inv + b * a

    def __add_subpixel(self, x: float, y: float, r: float, g: float, b: float):
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        ifx = 1.0 - fx
        ify = 1.0 - fy
        w = self.__w
        mv = self.__canvas_mv

        if 0 <= x0 < self.__w1 and 0 <= y0 < self.__h1:
            i00 = (y0 * w + x0) * 3
            wt = ifx * ify
            if wt > 0.01:
                mv[i00] += r * wt
                mv[i00 + 1] += g * wt
                mv[i00 + 2] += b * wt
            wt = fx * ify
            if wt > 0.01:
                i01 = i00 + 3
                mv[i01] += r * wt
                mv[i01 + 1] += g * wt
                mv[i01 + 2] += b * wt
            i10 = i00 + self.__stride
            wt = ifx * fy
            if wt > 0.01:
                mv[i10] += r * wt
                mv[i10 + 1] += g * wt
                mv[i10 + 2] += b * wt
            wt = fx * fy
            if wt > 0.01:
                i11 = i10 + 3
                mv[i11] += r * wt
                mv[i11 + 1] += g * wt
                mv[i11 + 2] += b * wt
            return

        h = self.__h
        if 0 <= y0 < h:
            row = y0 * w
            if 0 <= x0 < w:
                wt = ifx * ify
                if wt > 0.01:
                    idx = (row + x0) * 3
                    mv[idx] += r * wt
                    mv[idx + 1] += g * wt
                    mv[idx + 2] += b * wt
            x1 = x0 + 1
            if 0 <= x1 < w:
                wt = fx * ify
                if wt > 0.01:
                    idx = (row + x1) * 3
                    mv[idx] += r * wt
                    mv[idx + 1] += g * wt
                    mv[idx + 2] += b * wt
        y1 = y0 + 1
        if 0 <= y1 < h:
            row = y1 * w
            if 0 <= x0 < w:
                wt = ifx * fy
                if wt > 0.01:
                    idx = (row + x0) * 3
                    mv[idx] += r * wt
                    mv[idx + 1] += g * wt
                    mv[idx + 2] += b * wt
            x1 = x0 + 1
            if 0 <= x1 < w:
                wt = fx * fy
                if wt > 0.01:
                    idx = (row + x1) * 3
                    mv[idx] += r * wt
                    mv[idx + 1] += g * wt
                    mv[idx + 2] += b * wt

    @classmethod
    def get_id(cls) -> str:
        return 'airship'

    @classmethod
    def get_name(cls) -> str:
        return 'Airship Odyssey'

    @classmethod
    def get_description(cls) -> str:
        return 'Steampunk airship sailing endless floating sky realms'
