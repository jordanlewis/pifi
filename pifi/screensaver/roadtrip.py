import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver

# ------------------------------------------------------------------
# MODULE-LEVEL FLOAT32 CONSTANTS & RGB TUPLES (ZERO HOT-LOOP ALLOCS)
# ------------------------------------------------------------------

_F0 = np.float32(0.0)
_F1 = np.float32(1.0)
_F255 = np.float32(255.0)
_INV_24BIT = np.float32(1.0 / float(0x1000000))
_TAU = 2.0 * math.pi

# NumPy float32 3-vectors for vectorized slice ops
_C_SEA_HOR_SUN = np.array((255.0, 212.0, 128.0), dtype=np.float32)
_C_SHOULDER_POST = np.array((95.0, 95.0, 110.0), dtype=np.float32)
_C_ROAD_EDGE_ADD = np.array((20.0, 22.0, 30.0), dtype=np.float32)
_C_ONCOMING_BEAM = np.array((210.0, 236.0, 255.0), dtype=np.float32)
_C_WARM_GOLD = np.array((255.0, 228.0, 156.0), dtype=np.float32)
_C_HERO_TAIL_GLOW = np.array((225.0 * 0.55, 18.0 * 0.55, 36.0 * 0.55), dtype=np.float32)
_C_SEA_TINT = np.array((0.78, 0.84, 1.08), dtype=np.float32)
_C_ONES3 = np.array((1.0, 1.0, 1.0), dtype=np.float32)
_C_SEA_SUN_REFL = np.array((255.0, 214.0, 124.0), dtype=np.float32)
_C_SALT_M1_REFL = np.array((224.0, 198.0, 255.0), dtype=np.float32)
_C_SALT_M2_REFL = np.array((255.0, 174.0, 128.0), dtype=np.float32)
_C_BRIDGE_DARK = np.array((16.0, 18.0, 30.0), dtype=np.float32)
_C_TAIL_REFL = np.array((245.0, 22.0, 42.0), dtype=np.float32)
_C_HEAD_REFL = np.array((255.0, 218.0, 138.0), dtype=np.float32)
_C_CHALET_LAMP = np.array((255.0, 194.0, 86.0), dtype=np.float32)
_C_TEL_POLE = np.array((34.0, 18.0, 22.0), dtype=np.float32)
_C_STREETLAMP_AMB = np.array((255.0, 186.0, 74.0), dtype=np.float32)
_C_STREETLAMP_POLE = np.array((38.0, 44.0, 62.0), dtype=np.float32)
_C_CITY_AMB = np.array((255.0, 198.0, 76.0), dtype=np.float32)
_C_RAIN_BASE = np.array((158.0, 202.0, 248.0), dtype=np.float32)
_C_RAIN_HL = np.array((95.0, 50.0, 6.0), dtype=np.float32)
_C_SNOW_BASE = np.array((224.0, 240.0, 255.0), dtype=np.float32)
_C_SNOW_HL = np.array((31.0, 12.0, -40.0), dtype=np.float32)

# Plain float 3-tuples for zero-copy memoryview / stamp builders
_T_WARM_HL = (255.0, 232.0, 168.0)
_T_WIRE = (28.0, 14.0, 24.0)
_T_CACTUS = (28.0, 16.0, 26.0)
_T_POLE = (34.0, 18.0, 26.0)
_T_DINER_POST = (32.0, 20.0, 34.0)
_T_DINER_BG = (22.0, 8.0, 30.0)
_T_DINER_ARROW = (255.0, 214.0, 74.0)
_T_DINER_BLDG = (24.0, 14.0, 28.0)
_T_DINER_WIN = (255.0, 206.0, 96.0)
_T_BARK_DARK = (28.0, 15.0, 16.0)
_T_BARK_DARK85 = (28.0 * 0.85, 15.0 * 0.85, 16.0 * 0.85)
_T_BARK_RIM_MIX = (56.0 * 0.62 + 28.0 * 0.38, 96.0 * 0.62 + 15.0 * 0.38, 112.0 * 0.62 + 16.0 * 0.38)
_T_CANOPY = (10.0, 30.0, 30.0)
_T_PINE_BUSH = (10.0, 26.0, 22.0)
_T_GANTRY_FRAME = (26.0, 30.0, 46.0)
_T_SNOW_PINE = (14.0, 54.0, 56.0)
_T_SNOW_PINE_DK = (8.0, 32.0, 40.0)
_T_SNOW_CAP = (162.0, 212.0, 242.0)
_T_SNOW_MIX = (162.0 * 0.78 + 14.0 * 0.22, 212.0 * 0.78 + 54.0 * 0.22, 242.0 * 0.78 + 56.0 * 0.22)
_T_PINE_TRUNK = (38.0, 24.0, 26.0)
_T_CHALET_POST = (44.0, 32.0, 36.0)
_T_BRIDGE_STEEL = (82.0, 84.0, 114.0)
_T_BRIDGE_CABLE = (82.0 * 0.85, 84.0 * 0.85, 114.0 * 0.85)
_T_SPORE_STEM = (42.0, 26.0, 74.0)
_T_FG_POST = (10.0, 8.0, 14.0)
_T_BIRD = (36.0, 32.0, 56.0)
_T_SAIL_HULL = (28.0, 26.0, 48.0)
_T_SAIL_SAIL = (255.0, 224.0, 186.0)
_T_LH_BODY = (34.0, 30.0, 56.0)
_T_CITY_ANTENNA = (28.0, 34.0, 56.0)
_T_ONCOMING_WIN = (150.0, 190.0, 225.0)
_T_TIRE = (8.0, 8.0, 12.0)
_T_HUB_SPIN = (182.0, 194.0, 214.0)
_T_HUB_STILL = (96.0, 108.0, 126.0)
_T_SHADOW = (4.0, 4.0, 8.0)
_T_SHADOW_SM = (6.0, 6.0, 10.0)
_T_SM_COUPE = (224.0, 44.0, 58.0)
_T_SM_VAN = (48.0, 186.0, 178.0)
_T_SM_CABIN = (255.0, 206.0, 106.0)
_T_SM_TAIL = (255.0, 26.0, 42.0)
_T_SM_HEAD = (255.0, 250.0, 220.0)
_T_SM_GLASS = (185.0, 228.0, 252.0)
_T_COUPE_P0_MAIN = (224.0, 36.0, 54.0)
_T_COUPE_P0_DARK = (132.0, 18.0, 36.0)
_T_COUPE_P0_HI = (255.0, 112.0, 118.0)
_T_COUPE_P0_HI92 = (255.0 * 0.92, 112.0 * 0.92, 118.0 * 0.92)
_T_COUPE_P1_MAIN = (194.0, 208.0, 228.0)
_T_COUPE_P1_DARK = (94.0, 106.0, 128.0)
_T_COUPE_P1_HI = (248.0, 252.0, 255.0)
_T_COUPE_P1_HI92 = (248.0 * 0.92, 252.0 * 0.92, 255.0 * 0.92)
_T_COUPE_WIN = (255.0, 198.0, 92.0)
_T_COUPE_WIN85 = (255.0 * 0.85, 198.0 * 0.85, 92.0 * 0.85)
_T_COUPE_DASH = (255.0, 224.0, 148.0)
_T_COUPE_GLASS = (168.0, 226.0, 255.0)
_T_COUPE_TAIL = (255.0, 22.0, 40.0)
_T_HEAD_LAMP = (255.0, 252.0, 226.0)
_T_VAN_P0_MAIN = (36.0, 178.0, 174.0)
_T_VAN_P0_DARK = (20.0, 112.0, 118.0)
_T_VAN_P0_BELT = (36.0 * 1.12, 178.0 * 1.12, 174.0 * 1.12)
_T_VAN_P1_MAIN = (224.0, 102.0, 52.0)
_T_VAN_P1_DARK = (144.0, 58.0, 32.0)
_T_VAN_P1_BELT = (224.0 * 1.12, 102.0 * 1.12, 52.0 * 1.12)
_T_VAN_WIN = (255.0, 202.0, 92.0)
_T_VAN_GLASS = (178.0, 232.0, 255.0)
_T_VAN_TAIL = (255.0, 24.0, 42.0)
_T_VAN_RACK = (148.0, 98.0, 62.0)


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
    """Rotate an RGB 0-255 color's hue smoothly for infinite procedural realms."""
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


def _hash_u(n: int) -> float:
    """Fast deterministic pseudo-random float in [0, 1) from integer index."""
    x = ((n * 1103515245 + 12345) ^ (n >> 3)) & 0x7FFFFFFF
    x = ((x * 2654435761) >> 8) & 0xFFFFFF
    return x / float(0x1000000)


def _hash_u_vec(n: np.ndarray) -> np.ndarray:
    """Vectorized exact equivalent of _hash_u for non-negative int64 arrays."""
    x = ((n * np.int64(1103515245) + np.int64(12345)) ^ (n >> np.int64(3))) & np.int64(0x7FFFFFFF)
    x = ((x * np.int64(2654435761)) >> np.int64(8)) & np.int64(0xFFFFFF)
    return x.astype(np.float32) * _INV_24BIT


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _lerp_t(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    inv = 1.0 - t
    return (a[0] * inv + b[0] * t, a[1] * inv + b[1] * t, a[2] * inv + b[2] * t)


def _scale_t(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _stamp_put(
    rgb: np.ndarray,
    inva: np.ndarray,
    px: int,
    py: int,
    col: tuple[float, float, float],
    alpha: float,
):
    """Compose one pixel onto a Porter-Duff (premultiplied rgb, inv_alpha) sprite stamp."""
    if alpha <= 0.01 or py < 0 or py >= rgb.shape[0] or px < 0 or px >= rgb.shape[1]:
        return
    if alpha >= 0.995:
        inva[py, px, 0] = _F0
        rgb[py, px, 0] = col[0]
        rgb[py, px, 1] = col[1]
        rgb[py, px, 2] = col[2]
    else:
        inv = 1.0 - alpha
        inva[py, px, 0] *= inv
        rgb[py, px, 0] = rgb[py, px, 0] * inv + col[0] * alpha
        rgb[py, px, 1] = rgb[py, px, 1] * inv + col[1] * alpha
        rgb[py, px, 2] = rgb[py, px, 2] * inv + col[2] * alpha


class RoadTrip(Screensaver):
    """
    Endless Road Trip — a side-on 64x32 widescreen pixel-art road movie.

    A retro pixel vehicle (OutRun-style sports coupe or vintage camper van)
    cruises endlessly left-to-right along a smooth dark asphalt highway with
    sweeping twin volumetric headlights, glowing ruby taillight, suspension
    bounce, exhaust wisps, and occasional oncoming cars while seamlessly
    stitched multi-layer parallax biomes roll past forever:

      0. Golden Desert & Route 66 (sunset mesas, saguaros, utility poles, neon diner/motel sign)
      1. Misty Coastal Redwoods (twilight moonbeams, towering trunks, valley mist, fireflies)
      2. Rain-Slicked Neon Overpass (cyberpunk skyline, overhead streetlamps, rain, wet reflections)
      3. Alpine Snow & Northern Lights (jagged peaks, emerald-violet aurora, snowy pines, snowflakes)
      4. Ocean Causeway at Dawn (rose-gold sunrise, shimmering sea water, sailboats, seabirds)
      5. Alien Bioluminescent Salt Flats (giant twin moons, crystal spires, glowing spores, mirror flats)
      6+. Infinite procedurally remixed & hue-mutated road realms (O(1) bounded memory)
    """

    _BASE_BIOMES: list[dict[str, Any]] = [
        {
            'kind': 'desert',
            'sky_top': (24.0, 14.0, 58.0),
            'sky_mid': (168.0, 48.0, 88.0),
            'sky_bot': (255.0, 146.0, 48.0),
            'far_col': (96.0, 34.0, 42.0),
            'far_rim': (204.0, 92.0, 56.0),
            'mid_col': (48.0, 18.0, 30.0),
            'shoulder_col': (72.0, 32.0, 26.0),
            'road_col': (18.0, 14.0, 20.0),
            'stripe_col': (255.0, 188.0, 62.0),
            'lower_col': (32.0, 14.0, 18.0),
            'reflect': 0.14,
            'water_mode': 0.0,
            'star_vis': 0.30,
            'headlight_power': 0.88,
            'accent_a': (48.0, 244.0, 232.0),
            'accent_b': (255.0, 64.0, 158.0),
            'weather': 'none',
        },
        {
            'kind': 'redwoods',
            'sky_top': (6.0, 10.0, 28.0),
            'sky_mid': (14.0, 30.0, 54.0),
            'sky_bot': (36.0, 74.0, 84.0),
            'far_col': (10.0, 26.0, 36.0),
            'far_rim': (32.0, 64.0, 74.0),
            'mid_col': (6.0, 18.0, 22.0),
            'shoulder_col': (14.0, 34.0, 24.0),
            'road_col': (12.0, 15.0, 19.0),
            'stripe_col': (236.0, 196.0, 92.0),
            'lower_col': (8.0, 18.0, 16.0),
            'reflect': 0.24,
            'water_mode': 0.0,
            'star_vis': 0.58,
            'headlight_power': 1.08,
            'accent_a': (195.0, 255.0, 92.0),
            'accent_b': (148.0, 212.0, 245.0),
            'weather': 'fireflies',
        },
        {
            'kind': 'neon_city',
            'sky_top': (4.0, 6.0, 18.0),
            'sky_mid': (18.0, 12.0, 44.0),
            'sky_bot': (58.0, 22.0, 76.0),
            'far_col': (12.0, 10.0, 28.0),
            'far_rim': (64.0, 32.0, 96.0),
            'mid_col': (8.0, 9.0, 20.0),
            'shoulder_col': (26.0, 28.0, 44.0),
            'road_col': (11.0, 13.0, 21.0),
            'stripe_col': (120.0, 232.0, 255.0),
            'lower_col': (9.0, 11.0, 22.0),
            'reflect': 0.88,
            'water_mode': 0.35,
            'star_vis': 0.14,
            'headlight_power': 1.05,
            'accent_a': (48.0, 236.0, 255.0),
            'accent_b': (255.0, 54.0, 174.0),
            'weather': 'rain',
        },
        {
            'kind': 'alpine',
            'sky_top': (3.0, 7.0, 22.0),
            'sky_mid': (8.0, 22.0, 50.0),
            'sky_bot': (18.0, 48.0, 74.0),
            'far_col': (14.0, 26.0, 52.0),
            'far_rim': (158.0, 206.0, 246.0),
            'mid_col': (8.0, 24.0, 38.0),
            'shoulder_col': (56.0, 86.0, 122.0),
            'road_col': (13.0, 17.0, 26.0),
            'stripe_col': (225.0, 236.0, 255.0),
            'lower_col': (12.0, 24.0, 46.0),
            'reflect': 0.56,
            'water_mode': 0.28,
            'star_vis': 1.00,
            'headlight_power': 0.96,
            'accent_a': (32.0, 255.0, 168.0),
            'accent_b': (194.0, 76.0, 255.0),
            'weather': 'snow',
        },
        {
            'kind': 'causeway',
            'sky_top': (20.0, 28.0, 78.0),
            'sky_mid': (162.0, 68.0, 122.0),
            'sky_bot': (242.0, 138.0, 92.0),
            'far_col': (22.0, 48.0, 90.0),
            'far_rim': (255.0, 194.0, 126.0),
            'mid_col': (20.0, 36.0, 66.0),
            'shoulder_col': (92.0, 90.0, 114.0),
            'road_col': (18.0, 20.0, 28.0),
            'stripe_col': (255.0, 238.0, 198.0),
            'lower_col': (14.0, 38.0, 76.0),
            'reflect': 0.94,
            'water_mode': 1.00,
            'star_vis': 0.14,
            'headlight_power': 0.54,
            'accent_a': (255.0, 206.0, 102.0),
            'accent_b': (255.0, 138.0, 156.0),
            'weather': 'birds',
        },
        {
            'kind': 'salt_flats',
            'sky_top': (12.0, 6.0, 38.0),
            'sky_mid': (56.0, 18.0, 98.0),
            'sky_bot': (22.0, 148.0, 164.0),
            'far_col': (32.0, 18.0, 64.0),
            'far_rim': (72.0, 232.0, 224.0),
            'mid_col': (22.0, 12.0, 50.0),
            'shoulder_col': (26.0, 106.0, 128.0),
            'road_col': (13.0, 12.0, 26.0),
            'stripe_col': (88.0, 252.0, 236.0),
            'lower_col': (12.0, 34.0, 64.0),
            'reflect': 0.96,
            'water_mode': 0.65,
            'star_vis': 0.88,
            'headlight_power': 0.86,
            'accent_a': (56.0, 255.0, 232.0),
            'accent_b': (236.0, 92.0, 255.0),
            'weather': 'spores',
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__w = self._width
        self.__h = self._height
        self.__dt = 0.033
        self.__time = 0.0
        self.__drive_speed = 1.0
        self.__biome_duration = 15.0
        self.__road_speed = 26.0
        self.__biome_dist = 390.0
        self.__world_dist = 0.0

        self.__sky_h = 23
        self.__shoulder_y = 23
        self.__road_top = 24
        self.__road_bot = 27
        self.__stripe_y = 25
        self.__lower_top = 28
        self.__lower_h = 4
        self.__small = False
        self.__needs_clear = True

        self.__vehicle_style = 'coupe'
        self.__vehicle_palette = 0
        self.__car_x = 16.0
        self.__car_bob = 0.0
        self.__wheel_phase = 0.0

        self.__col_f32 = np.zeros(1, dtype=np.float32)
        self.__col_p05 = np.zeros(1, dtype=np.float32)
        self.__col_f64 = np.zeros(1, dtype=np.float64)
        self.__sky_y_int = np.zeros((1, 1), dtype=np.int32)
        # Padded canvas: row h is an overflow sink for branchless vectorized splats!
        self.__canvas_pad = np.zeros((2, 1, 3), dtype=np.float32)
        self.__canvas = self.__canvas_pad[:1]
        self.__canvas_2d = self.__canvas_pad.reshape(-1, 3)
        self.__canvas_mv: Any = memoryview(self.__canvas.ravel())
        self.__row_stride = 3
        self.__dummy_idx = 1

        # Precomputed sky gradient & celestial tables
        self.__sky_w_top = np.zeros((1, 1), dtype=np.float32)
        self.__sky_w_mid = np.zeros((1, 1), dtype=np.float32)
        self.__sky_w_bot = np.zeros((1, 1), dtype=np.float32)
        self.__far_haze_1d = np.zeros((1, 1), dtype=np.float32)

        self.__des_halo_box: tuple[int, int, int, int] | None = None
        self.__des_halo_w = np.zeros((1, 1, 1), dtype=np.float32)
        self.__des_disk_box: tuple[int, int, int, int] | None = None
        self.__des_disk_a = np.zeros((1, 1, 1), dtype=np.float32)
        self.__des_disk_inva = np.zeros((1, 1, 1), dtype=np.float32)
        self.__des_vf = np.zeros((1, 1, 1), dtype=np.float32)
        self.__des_1m_vf = np.zeros((1, 1, 1), dtype=np.float32)

        self.__red_moon_box: tuple[int, int, int, int] | None = None
        self.__red_moon_w = np.zeros((1, 1, 1), dtype=np.float32)
        self.__rb_mat_y = np.zeros((1, 4), dtype=np.float32)
        self.__rb_x4 = np.zeros((4, 1), dtype=np.float32)
        self.__rb_buf = np.zeros((1, 1), dtype=np.float32)
        self.__rb_tmp = np.zeros((1, 1), dtype=np.float32)
        self.__rb_vert = np.zeros((1, 1), dtype=np.float32)
        self.__red_mist_y0 = 0
        self.__red_mist_y1 = 0
        self.__red_mist_v = np.zeros((1, 1), dtype=np.float32)

        self.__aur_h = 1
        self.__aur_nx = np.zeros(1, dtype=np.float32)
        self.__aur_sin_nx6 = np.zeros(1, dtype=np.float32)
        self.__aur_ny = np.zeros((1, 1), dtype=np.float32)
        self.__aur_vert = np.zeros((1, 1), dtype=np.float32)
        self.__aur_vmix = np.zeros((1, 1), dtype=np.float32)
        self.__aur_1m_vmix = np.zeros((1, 1), dtype=np.float32)
        self.__aur_b1 = np.zeros((1, 1), dtype=np.float32)
        self.__aur_b2 = np.zeros((1, 1), dtype=np.float32)

        self.__sea_cor_box: tuple[int, int, int, int] | None = None
        self.__sea_cor_w = np.zeros((1, 1, 1), dtype=np.float32)
        self.__sea_core_box: tuple[int, int, int, int] | None = None
        self.__sea_core_w = np.zeros((1, 1, 1), dtype=np.float32)
        self.__sea_core_inva = np.zeros((1, 1, 1), dtype=np.float32)
        self.__sea_cld_y0 = 0
        self.__sea_cld_y1 = 0
        self.__sea_cld_v = np.zeros((1, 1), dtype=np.float32)
        self.__sea_hor_row = 0
        self.__sea_hor_gl = np.zeros((1, 1), dtype=np.float32)
        self.__sea_hor_rows_23 = np.zeros((1, 1), dtype=np.float32)
        self.__causeway_far_y0 = 0

        self.__salt_bring_box: tuple[int, int, int, int] | None = None
        self.__salt_bring_w = np.zeros((1, 1, 1), dtype=np.float32)
        self.__salt_m1halo_box: tuple[int, int, int, int] | None = None
        self.__salt_m1halo_w = np.zeros((1, 1, 1), dtype=np.float32)
        self.__salt_d1_box: tuple[int, int, int, int] | None = None
        self.__salt_d1_a = np.zeros((1, 1, 1), dtype=np.float32)
        self.__salt_d1_inva = np.zeros((1, 1, 1), dtype=np.float32)
        self.__salt_d1_lit = np.zeros((1, 1, 1), dtype=np.float32)
        self.__salt_fring_box: tuple[int, int, int, int] | None = None
        self.__salt_fring_w = np.zeros((1, 1, 1), dtype=np.float32)
        self.__salt_d2_box: tuple[int, int, int, int] | None = None
        self.__salt_d2_a = np.zeros((1, 1, 1), dtype=np.float32)
        self.__salt_d2_inva = np.zeros((1, 1, 1), dtype=np.float32)
        self.__salt_d2_lit = np.zeros((1, 1, 1), dtype=np.float32)

        # Precomputed road, headlight, hero, streetlamp, and lower reflection tables
        self.__road_depth_mul = np.zeros((1, 1, 1), dtype=np.float32)
        self.__post_lut = np.zeros((1, 1, 1), dtype=np.float32)
        self.__dash_lut = np.zeros((1, 1, 1), dtype=np.float32)
        self.__post_lut_steps = 1
        self.__dash_lut_steps = 1
        self.__post_spacing = 8.0
        self.__dash_period = 10.0

        self.__hl_box: tuple[int, int, int, int] | None = None
        self.__hl_raw_lut = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self.__hl_lut = np.zeros(1, dtype=np.float32)
        self.__hl_b3 = np.zeros((1, 1, 1), dtype=np.float32)

        self.__hero_box = (0, 0, 0, 0)
        self.__hero_stamps: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] = (
            (np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1, 1), dtype=np.float32)),
            (np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1, 1), dtype=np.float32)),
        )
        self.__hero_tail_box: tuple[int, int, int, int] | None = None
        self.__hero_tail_stamp = np.zeros((1, 1, 3), dtype=np.float32)

        self.__sl_y0 = 0
        self.__sl_y1 = 0
        self.__sl_half_w = 8
        self.__sl_kernels = np.zeros((1, 1, 1, 1), dtype=np.float32)

        self.__lo_near_off = np.zeros((1, 1), dtype=np.intp)
        self.__lo_far_off = np.zeros((1, 1), dtype=np.intp)
        self.__lo_atten_086 = np.zeros((1, 1, 1), dtype=np.float32)
        self.__lo_atten_018 = np.zeros((1, 1, 1), dtype=np.float32)
        self.__lo_gfade_085 = np.zeros((1, 1, 1), dtype=np.float32)
        self.__lo_gfade_015 = np.zeros((1, 1, 1), dtype=np.float32)
        self.__lo_x034 = np.zeros((1, 1), dtype=np.float32)
        self.__lo_x028 = np.zeros((1, 1), dtype=np.float32)
        self.__lo_x042 = np.zeros((1, 1), dtype=np.float32)
        self.__lo_x065 = np.zeros((1, 1), dtype=np.float32)
        self.__lo_x055 = np.zeros((1, 1), dtype=np.float32)
        self.__lo_buf2d = np.zeros((1, 1), dtype=np.float32)
        self.__lo_b3a = np.zeros((1, 1, 3), dtype=np.float32)
        self.__lo_b3b = np.zeros((1, 1, 3), dtype=np.float32)
        self.__lo_b3c = np.zeros((1, 1, 3), dtype=np.float32)
        self.__lo_lum = np.zeros((1, 1, 1), dtype=np.float32)
        self.__lo_sea_sun_rgb = np.zeros((1, 1, 3), dtype=np.float32)
        self.__lo_salt_moons_rgb = np.zeros((1, 1, 3), dtype=np.float32)
        self.__lo_car_base = np.zeros((1, 1, 3), dtype=np.float32)
        self.__lo_car_refl = np.zeros((1, 1, 3), dtype=np.float32)

        self.__glow_cache: dict[tuple[float, float, float], tuple[np.ndarray, int, int, int, int]] = {}
        self.__slope_buf = np.zeros(1, dtype=np.float32)
        self.__far_cache_key: tuple[int, bytes] | None = None
        self.__far_cache_val: tuple[int, np.ndarray, np.ndarray] | None = None
        self.__neon_far_key: tuple[int, int] | None = None
        self.__neon_far_val: tuple[np.ndarray, bytes] | None = None
        self.__mid_cache_key: tuple[int, bytes] | None = None
        self.__mid_cache_val: tuple[int, np.ndarray] | None = None
        self.__city_col_cache: dict[tuple[int, int], tuple[bool, bool, tuple[tuple[int, float, int], ...], tuple[tuple[int, float, int], ...]]] = {}
        self.__city_frame_key: tuple[int, int, bytes] | None = None
        self.__city_frame_val: tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]], np.ndarray, np.ndarray, np.ndarray] | None = None
        self.__has_tel_poles = False
        self.__has_streetlamps = False
        self.__has_roof_lamps = False

        self.__biome_cache: dict[int, dict[str, Any]] = {}
        self.__epoch_orders: dict[int, list[int]] = {}
        self.__epoch_seeds: dict[int, int] = {}

        # Vectorized starfield & weather particle arrays
        self.__star_x = np.zeros(0, dtype=np.float32)
        self.__star_depth = np.zeros(0, dtype=np.float32)
        self.__star_rgb_base = np.zeros((0, 3), dtype=np.float32)
        self.__star_phase = np.zeros(0, dtype=np.float32)
        self.__star_speed = np.zeros(0, dtype=np.float32)
        self.__star_y0_off = np.zeros(0, dtype=np.intp)
        self.__star_y1_off = np.zeros(0, dtype=np.intp)
        self.__star_wy0 = np.zeros(0, dtype=np.float32)
        self.__star_wy1 = np.zeros(0, dtype=np.float32)
        self.__star_all_inbounds = True

        self.__part_x = np.zeros(0, dtype=np.float32)
        self.__part_y = np.zeros(0, dtype=np.float32)
        self.__part_spd = np.zeros(0, dtype=np.float32)
        self.__part_phase = np.zeros(0, dtype=np.float32)
        self.__part_is_a = np.zeros(0, dtype=bool)
        self.__rain_x2 = np.zeros(0, dtype=np.float32)
        self.__rain_y2 = np.zeros(0, dtype=np.float32)
        self.__rain_rgb2 = np.zeros((0, 3), dtype=np.float32)

        self.__props: list[dict[str, Any]] = []
        self.__next_prop_x = 0.0
        self.__next_pole_x = 0.0
        self.__next_lamp_x = 0.0
        self.__next_diner_biome = -1
        self.__fg_posts: list[float] = []
        self.__next_fg_x = 0.0

        self.__oncoming: dict[str, Any] | None = None
        self.__next_oncoming = 4.5
        self.__exhaust: list[list[float]] = []
        self.__exhaust_accum = 0.0

        self.__fireflies: list[list[float]] = []
        self.__birds: list[list[float]] = []

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__small = (w < 48) or (h < 24)

        tick_sleep = self.get_tick_sleep()
        if tick_sleep and tick_sleep > 0:
            self.__dt = float(tick_sleep)
        else:
            raw_ts = Config.get('screensavers.configs.road_trip.tick_sleep', 0.033)
            ts = 0.033 if raw_ts is None else float(raw_ts)
            self.__dt = ts if ts > 0 else 0.033

        raw_spd = Config.get('screensavers.configs.road_trip.drive_speed', 1.0)
        self.__drive_speed = max(0.2, 1.0 if raw_spd is None else float(raw_spd))

        raw_dur = Config.get('screensavers.configs.road_trip.biome_duration', 15.0)
        self.__biome_duration = max(4.0, 15.0 if raw_dur is None else float(raw_dur))

        self.__road_speed = 26.0 * self.__drive_speed * (w / 64.0)
        self.__biome_dist = max(40.0, self.__road_speed * self.__biome_duration)
        self.__time = 0.0
        self.__world_dist = 0.0

        if h == 32:
            self.__sky_h = 23
            self.__shoulder_y = 23
            self.__road_top = 24
            self.__stripe_y = 25
            self.__road_bot = 27
            self.__lower_top = 28
        elif h == 16:
            self.__sky_h = 10
            self.__shoulder_y = 10
            self.__road_top = 11
            self.__stripe_y = 12
            self.__road_bot = 13
            self.__lower_top = 14
        else:
            self.__sky_h = max(6, int(round(h * 0.71875)))
            self.__shoulder_y = min(h - 4, self.__sky_h)
            road_h = max(3, int(round(h * 0.125)))
            self.__road_top = min(h - 3, self.__shoulder_y + 1)
            self.__road_bot = min(h - 2, self.__road_top + road_h - 1)
            self.__stripe_y = self.__road_top + max(1, (self.__road_bot - self.__road_top) // 2)
            self.__lower_top = min(h - 1, self.__road_bot + 1)
        self.__lower_h = max(1, h - self.__lower_top)
        self.__needs_clear = (
            self.__shoulder_y > self.__sky_h
            or self.__road_top > self.__shoulder_y + 1
            or self.__lower_top > self.__road_bot + 1
            or self.__lower_top + self.__lower_h < h
        )

        # Vehicle selection (retro sports coupe or vintage camper van)
        self.__vehicle_style = 'coupe' if random.random() < 0.65 else 'van'
        self.__vehicle_palette = random.randint(0, 1)
        self.__car_x = float(int(round(w * 0.25)))
        self.__car_bob = 0.0
        self.__wheel_phase = 0.0

        # Precomputed float32 coordinate grids & padded zero-copy canvas
        self.__col_f32 = np.arange(w, dtype=np.float32)
        self.__col_p05 = (self.__col_f32 + np.float32(0.5)).astype(np.float32)
        self.__col_f64 = np.arange(w, dtype=np.float64)
        sky_h = self.__sky_h
        self.__sky_y_int = np.arange(sky_h, dtype=np.int32)[:, np.newaxis]
        self.__canvas_pad = np.zeros((h + 1, w, 3), dtype=np.float32)
        self.__canvas = self.__canvas_pad[:h]
        self.__canvas_2d = self.__canvas_pad.reshape(-1, 3)
        self.__canvas_mv = memoryview(self.__canvas.ravel())
        self.__row_stride = w * 3
        self.__dummy_idx = h * w
        self.__slope_buf = np.zeros(w, dtype=np.float32)
        self.__glow_cache = {}
        self.__far_cache_key = None
        self.__far_cache_val = None
        self.__neon_far_key = None
        self.__neon_far_val = None
        self.__mid_cache_key = None
        self.__mid_cache_val = None
        self.__city_col_cache = {}
        self.__city_frame_key = None
        self.__city_frame_val = None
        self.__has_tel_poles = False
        self.__has_streetlamps = False
        self.__has_roof_lamps = False

        self.__precompute_static_tables()
        self.__precompute_hero_stamps()

        self.__biome_cache = {}
        self.__epoch_orders = {}
        self.__epoch_seeds = {}

        # Persistent starfield (exact RNG order, stored as vectorized float32 arrays!)
        n_stars = max(12, int(w * sky_h / 52))
        st_x = np.empty(n_stars, dtype=np.float32)
        st_depth = np.empty(n_stars, dtype=np.float32)
        st_rgb_base = np.empty((n_stars, 3), dtype=np.float32)
        st_phase = np.empty(n_stars, dtype=np.float32)
        st_speed = np.empty(n_stars, dtype=np.float32)
        st_y0_off = np.empty(n_stars, dtype=np.intp)
        st_y1_off = np.empty(n_stars, dtype=np.intp)
        st_wy0 = np.empty(n_stars, dtype=np.float32)
        st_wy1 = np.empty(n_stars, dtype=np.float32)
        dummy = self.__dummy_idx
        all_in = True
        for i in range(n_stars):
            tint = random.choice([
                (235.0, 244.0, 255.0),
                (255.0, 240.0, 210.0),
                (195.0, 224.0, 255.0),
                (255.0, 206.0, 232.0),
            ])
            sx = random.uniform(0.0, float(w))
            sy = random.uniform(0.5, max(2.0, sky_h * 0.68))
            st_x[i] = sx
            st_depth[i] = random.uniform(0.02, 0.06)
            base_b = random.uniform(0.32, 0.92)
            st_rgb_base[i, 0] = tint[0] * base_b
            st_rgb_base[i, 1] = tint[1] * base_b
            st_rgb_base[i, 2] = tint[2] * base_b
            st_phase[i] = random.uniform(0.0, _TAU)
            st_speed[i] = random.uniform(1.4, 3.8)
            y0 = math.floor(sy)
            fy = sy - y0
            if 0 <= y0 < sky_h - 1:
                st_y0_off[i] = y0 * w
                st_y1_off[i] = (y0 + 1) * w
            else:
                all_in = False
                st_y0_off[i] = y0 * w if 0 <= y0 < sky_h else dummy
                st_y1_off[i] = (y0 + 1) * w if 0 <= y0 + 1 < sky_h else dummy
            st_wy0[i] = 1.0 - fy
            st_wy1[i] = fy
        self.__star_x = st_x
        self.__star_depth = st_depth
        self.__star_rgb_base = st_rgb_base
        self.__star_phase = st_phase
        self.__star_speed = st_speed
        self.__star_y0_off = st_y0_off
        self.__star_y1_off = st_y1_off
        self.__star_wy0 = st_wy0
        self.__star_wy1 = st_wy1
        self.__star_all_inbounds = all_in

        # Roadside props & foreground speed markers
        self.__props = []
        self.__next_prop_x = 0.0
        self.__next_pole_x = 6.0
        self.__next_lamp_x = 8.0
        self.__next_diner_biome = -1
        self.__fg_posts = []
        self.__next_fg_x = 10.0
        self.__populate_initial_props()

        # Traffic & exhaust
        self.__oncoming = None
        self.__next_oncoming = random.uniform(4.0, 7.5)
        self.__exhaust = []
        self.__exhaust_accum = 0.0

        # Weather particles (exact RNG order, stored as vectorized float32 arrays!)
        n_part = 36 if not self.__small else 14
        px = np.empty(n_part, dtype=np.float32)
        py = np.empty(n_part, dtype=np.float32)
        pspd = np.empty(n_part, dtype=np.float32)
        pph = np.empty(n_part, dtype=np.float32)
        pisa = np.empty(n_part, dtype=bool)
        for i in range(n_part):
            px[i] = random.uniform(0.0, float(w))
            py[i] = random.uniform(0.0, float(h))
            pspd[i] = random.uniform(0.75, 1.35)
            pph[i] = random.uniform(0.0, _TAU)
            pisa[i] = random.random() < 0.62
        self.__part_x = px
        self.__part_y = py
        self.__part_spd = pspd
        self.__part_phase = pph
        self.__part_is_a = pisa
        self.__rain_x2 = np.empty(n_part * 2, dtype=np.float32)
        self.__rain_y2 = np.empty(n_part * 2, dtype=np.float32)
        self.__rain_rgb2 = np.empty((n_part * 2, 3), dtype=np.float32)

        # Fireflies (redwoods & remixed biomes)
        self.__fireflies = []
        n_ff = 14 if not self.__small else 6
        for _ in range(n_ff):
            self.__fireflies.append([
                random.uniform(0.0, float(w)),
                random.uniform(float(max(4, sky_h - 10)), float(h - 1)),
                random.uniform(-4.5, -1.5),
                random.uniform(-1.0, 1.0),
                random.uniform(0.0, _TAU),
                random.uniform(2.2, 4.6),
            ])

        # Dawn seabirds (ocean causeway)
        self.__birds = []
        n_birds = 4 if not self.__small else 2
        for i in range(n_birds):
            self.__birds.append([
                random.uniform(float(w) * 0.25, float(w) * 0.92),
                random.uniform(2.0, max(3.0, sky_h * 0.45)),
                -random.uniform(3.2, 5.8) * (w / 64.0),
                i * 1.4 + random.uniform(0.0, 1.0),
            ])

    def __precompute_static_tables(self):
        """Precompute all geometry-invariant float32 lookup tables & tight celestial bboxes."""
        w = self.__w
        h = self.__h
        sky_h = self.__sky_h
        sy_2d, sx_2d = np.mgrid[0:sky_h, 0:w].astype(np.float64)
        sky_y_1d = np.arange(sky_h, dtype=np.float64)
        sky_t_1d = np.linspace(0.0, 1.0, sky_h, dtype=np.float64)

        # 1. Sky 3-stop gradient 1D weights & far-parallax haze LUT
        upper_m = sky_t_1d <= 0.52
        u_half = np.clip(sky_t_1d / 0.52, 0.0, 1.0)
        l_half = np.clip((sky_t_1d - 0.52) / 0.48, 0.0, 1.0)
        self.__sky_w_top = np.where(upper_m, 1.0 - u_half, 0.0).astype(np.float32)[:, np.newaxis]
        self.__sky_w_mid = np.where(upper_m, u_half, 1.0 - l_half).astype(np.float32)[:, np.newaxis]
        self.__sky_w_bot = np.where(upper_m, 0.0, l_half).astype(np.float32)[:, np.newaxis]
        self.__far_haze_1d = (
            np.clip(sky_y_1d / max(3.0, float(sky_h) * 0.45), 0.0, 1.0) * 0.28
        ).astype(np.float32)[:, np.newaxis]

        # 2. Desert OutRun striped setting sun (static geometry)
        sun_x = w * 0.72
        sun_y = sky_h * 0.63
        sun_r = max(2.8, min(w, sky_h) * 0.25)
        dx = sx_2d - sun_x
        dy = sy_2d - sun_y
        dist = np.sqrt(dx * dx + dy * dy)
        halo = np.exp(-(dist * dist) / max(12.0, (sun_r * 2.5) ** 2)) * 0.44
        hbox = _bbox_from_mask(halo > 0.0004)
        self.__des_halo_box = hbox
        if hbox is not None:
            y0, y1, x0, x1 = hbox
            self.__des_halo_w = halo[y0:y1, x0:x1, np.newaxis].astype(np.float32)

        disk = np.clip((sun_r + 0.45 - dist) / 0.85, 0.0, 1.0)
        dbox = _bbox_from_mask(disk > 0.001)
        self.__des_disk_box = dbox
        if dbox is not None:
            y0, y1, x0, x1 = dbox
            sy_sub = sy_2d[y0:y1, x0:x1]
            vf = np.clip((sy_sub - (sun_y - sun_r)) / max(1.0, 2.0 * sun_r), 0.0, 1.0)
            slit = np.where(
                vf > 0.52,
                np.where(((np.floor(sy_sub) % 2.0) < 0.5) | (vf < 0.58), 1.0, 0.16),
                1.0,
            )
            disk_a = (disk[y0:y1, x0:x1] * slit)[:, :, np.newaxis].astype(np.float32)
            self.__des_disk_a = disk_a
            self.__des_disk_inva = (_F1 - disk_a).astype(np.float32)
            self.__des_vf = vf[:, :, np.newaxis].astype(np.float32)
            self.__des_1m_vf = (1.0 - vf)[:, :, np.newaxis].astype(np.float32)

        # 3. Redwoods pale moon + matmul diagonal moonbeams + low forest mist
        mx = w * 0.68
        my = max(2.2, sky_h * 0.21)
        mr = max(1.4, min(w, sky_h) * 0.095)
        dx = sx_2d - mx
        dy = sy_2d - my
        dist = np.sqrt(dx * dx + dy * dy)
        m_w = np.exp(-(dist * dist) / max(10.0, (mr * 3.4) ** 2)) * 0.38 + np.clip((mr + 0.45 - dist) / 0.85, 0.0, 1.0) * 0.92
        mbox = _bbox_from_mask(m_w > 0.0004)
        self.__red_moon_box = mbox
        if mbox is not None:
            y0, y1, x0, x1 = mbox
            self.__red_moon_w = m_w[y0:y1, x0:x1, np.newaxis].astype(np.float32)

        by = sky_y_1d * 0.34
        self.__rb_mat_y = np.column_stack((
            np.cos(by) * 0.6,
            np.sin(by) * 0.6,
            np.cos(by * 1.9) * 0.4,
            np.sin(by * 1.9) * 0.4,
        )).astype(np.float32)
        self.__rb_x4 = np.empty((4, w), dtype=np.float32)
        self.__rb_buf = np.empty((sky_h, w), dtype=np.float32)
        self.__rb_tmp = np.empty((sky_h, w), dtype=np.float32)
        self.__rb_vert = (np.clip(1.0 - sky_t_1d * 0.45, 0.2, 1.0) * 0.22).astype(np.float32)[:, np.newaxis]

        mist_y = sky_y_1d / max(1.0, float(sky_h))
        mist_v = np.exp(-((mist_y - 0.84) / 0.16) ** 2) * 0.36
        m_rows = np.nonzero(mist_v > 0.0004)[0]
        if m_rows.size > 0:
            self.__red_mist_y0 = int(m_rows[0])
            self.__red_mist_y1 = int(m_rows[-1]) + 1
            self.__red_mist_v = mist_v[self.__red_mist_y0:self.__red_mist_y1, np.newaxis].astype(np.float32)
        else:
            self.__red_mist_y0 = 0
            self.__red_mist_y1 = 0

        # 4. Alpine aurora 1D x/y profiles + scratch buffers
        self.__aur_nx = (np.arange(w, dtype=np.float64) / max(1.0, float(w))).astype(np.float32)
        self.__aur_sin_nx6 = (np.sin(self.__aur_nx.astype(np.float64) * 6.0) * 1.6).astype(np.float32)
        ny_1d = sky_y_1d / max(1.0, float(sky_h))
        aur_rows = np.nonzero(ny_1d < 0.86)[0]
        aur_h = int(aur_rows[-1]) + 1 if aur_rows.size > 0 else sky_h
        self.__aur_h = aur_h
        self.__aur_ny = ny_1d[:aur_h, np.newaxis].astype(np.float32)
        self.__aur_vert = (np.clip((0.86 - ny_1d[:aur_h]) * 2.4, 0.0, 1.0) * 0.92).astype(np.float32)[:, np.newaxis]
        self.__aur_vmix = np.clip((0.46 - ny_1d[:aur_h]) * 2.1, 0.0, 1.0).astype(np.float32)[:, np.newaxis]
        self.__aur_1m_vmix = (_F1 - self.__aur_vmix).astype(np.float32)
        self.__aur_b1 = np.empty((aur_h, w), dtype=np.float32)
        self.__aur_b2 = np.empty((aur_h, w), dtype=np.float32)

        # 5. Ocean causeway rising dawn sun, clouds, and distant horizon sunpath
        csun_x = w * 0.74
        csun_y = sky_h * 0.72
        csun_r = max(2.2, min(w, sky_h) * 0.18)
        dx = sx_2d - csun_x
        dy = sy_2d - csun_y
        dist = np.sqrt(dx * dx + dy * dy)
        corona = np.exp(-(dist * dist) / max(16.0, (csun_r * 3.4) ** 2)) * 0.62
        cbox = _bbox_from_mask(corona > 0.0004)
        self.__sea_cor_box = cbox
        if cbox is not None:
            y0, y1, x0, x1 = cbox
            self.__sea_cor_w = corona[y0:y1, x0:x1, np.newaxis].astype(np.float32)
        core = np.clip((csun_r + 0.4 - dist) / 0.75, 0.0, 1.0)
        corebox = _bbox_from_mask(core > 0.001)
        self.__sea_core_box = corebox
        if corebox is not None:
            y0, y1, x0, x1 = corebox
            core_w = core[y0:y1, x0:x1, np.newaxis].astype(np.float32)
            self.__sea_core_w = core_w
            self.__sea_core_inva = (_F1 - core_w).astype(np.float32)

        cld_v = np.exp(-((ny_1d - 0.28) / 0.08) ** 2) * 0.44
        c_rows = np.nonzero(cld_v > 0.0004)[0]
        if c_rows.size > 0:
            self.__sea_cld_y0 = int(c_rows[0])
            self.__sea_cld_y1 = int(c_rows[-1]) + 1
            self.__sea_cld_v = cld_v[self.__sea_cld_y0:self.__sea_cld_y1, np.newaxis].astype(np.float32)
        else:
            self.__sea_cld_y0 = 0
            self.__sea_cld_y1 = 0

        hor_row = max(0, sky_h - (3 if not self.__small else 1))
        self.__sea_hor_row = hor_row
        hor_ys = np.arange(hor_row, sky_h, dtype=np.float64)
        depth_r = (hor_ys - hor_row) / max(1.0, float(sky_h - hor_row))
        sp = (2.4 + 3.6 * depth_r)[:, np.newaxis]
        self.__sea_hor_gl = (np.exp(-(((self.__col_f64[np.newaxis, :] - csun_x) / sp) ** 2)) * 0.82).astype(np.float32)
        self.__sea_hor_rows_23 = (hor_ys * 2.3)[:, np.newaxis].astype(np.float32)
        self.__causeway_far_y0 = max(2, min(sky_h, int(round(sky_h - max(1.0, sky_h * 0.13)))))

        # 6. Alien salt flats giant ringed moon + companion moon (100% static geometry)
        m1x = w * 0.72
        m1y = sky_h * 0.36
        m1r = max(2.2, min(w, sky_h) * 0.20)
        dx1 = sx_2d - m1x
        dy1 = sy_2d - m1y
        d1 = np.sqrt(dx1 * dx1 + dy1 * dy1)
        ang = -0.32
        ca, sa = math.cos(ang), math.sin(ang)
        rx = dx1 * ca + dy1 * sa
        ry = (-dx1 * sa + dy1 * ca) * 3.4
        rell = np.sqrt(rx * rx + ry * ry)
        ring = np.exp(-((rell - m1r * 1.72) / max(0.65, m1r * 0.22)) ** 2)

        back_ring = ring * (ry < 0.0) * (d1 > m1r * 0.90) * 0.72
        brbox = _bbox_from_mask(back_ring > 0.0004)
        self.__salt_bring_box = brbox
        if brbox is not None:
            y0, y1, x0, x1 = brbox
            self.__salt_bring_w = back_ring[y0:y1, x0:x1, np.newaxis].astype(np.float32)

        m1_halo = np.exp(-(d1 * d1) / max(12.0, (m1r * 2.2) ** 2)) * 0.32
        mhbox = _bbox_from_mask(m1_halo > 0.0004)
        self.__salt_m1halo_box = mhbox
        if mhbox is not None:
            y0, y1, x0, x1 = mhbox
            self.__salt_m1halo_w = m1_halo[y0:y1, x0:x1, np.newaxis].astype(np.float32)

        disk1 = np.clip((m1r + 0.45 - d1) / 0.85, 0.0, 1.0)
        d1box = _bbox_from_mask(disk1 > 0.001)
        self.__salt_d1_box = d1box
        if d1box is not None:
            y0, y1, x0, x1 = d1box
            dx1s = dx1[y0:y1, x0:x1]
            dy1s = dy1[y0:y1, x0:x1]
            lit1 = np.clip(0.45 - (dx1s / max(1.0, m1r)) * 0.45 - (dy1s / max(1.0, m1r)) * 0.35, 0.14, 1.0)
            craters = 0.88 + 0.12 * np.sin(dx1s * 1.3 + dy1s * 0.9)
            d1s = disk1[y0:y1, x0:x1]
            d1a = d1s[:, :, np.newaxis].astype(np.float32)
            self.__salt_d1_a = d1a
            self.__salt_d1_inva = (_F1 - d1a).astype(np.float32)
            self.__salt_d1_lit = (d1s * lit1 * craters)[:, :, np.newaxis].astype(np.float32)

        front_ring = ring * (ry >= -0.25) * 0.82
        frbox = _bbox_from_mask(front_ring > 0.0004)
        self.__salt_fring_box = frbox
        if frbox is not None:
            y0, y1, x0, x1 = frbox
            self.__salt_fring_w = front_ring[y0:y1, x0:x1, np.newaxis].astype(np.float32)

        m2x = w * 0.56
        m2y = sky_h * 0.25
        m2r = max(1.3, min(w, sky_h) * 0.095)
        dx2 = sx_2d - m2x
        dy2 = sy_2d - m2y
        d2 = np.sqrt(dx2 * dx2 + dy2 * dy2)
        disk2 = np.clip((m2r + 0.45 - d2) / 0.80, 0.0, 1.0)
        d2box = _bbox_from_mask(disk2 > 0.001)
        self.__salt_d2_box = d2box
        if d2box is not None:
            y0, y1, x0, x1 = d2box
            lit2 = np.clip(0.55 - (dx2[y0:y1, x0:x1] / max(1.0, m2r)) * 0.42, 0.22, 1.0)
            d2s = disk2[y0:y1, x0:x1]
            d2a = d2s[:, :, np.newaxis].astype(np.float32)
            self.__salt_d2_a = d2a
            self.__salt_d2_inva = (_F1 - d2a).astype(np.float32)
            self.__salt_d2_lit = (d2s * lit2)[:, :, np.newaxis].astype(np.float32)

        # 7. Road row shading factors + 1/32-px sub-pixel periodic LUTs for shoulder posts & center dashes!
        road_rows = np.arange(self.__road_top, self.__road_bot + 1, dtype=np.float32)
        road_span = max(1.0, float(self.__road_bot - self.__road_top))
        self.__road_depth_mul = (0.82 + 0.24 * ((road_rows - self.__road_top) / road_span))[:, np.newaxis, np.newaxis].astype(np.float32)

        post_spacing = 8.0 if not self.__small else 6.0
        self.__post_spacing = post_spacing
        p_steps = int(round(post_spacing * 32.0))
        self.__post_lut_steps = p_steps
        p_offs = np.arange(p_steps, dtype=np.float64)[:, np.newaxis] / 32.0
        p_phase = (self.__col_f64[np.newaxis, :] + p_offs) % post_spacing
        self.__post_lut = np.clip(1.0 - np.abs(p_phase - 1.0) * 1.15, 0.0, 1.0)[:, :, np.newaxis].astype(np.float32)

        dash_period = 10.0 if not self.__small else 6.0
        dash_len = 4.2 if not self.__small else 2.4
        self.__dash_period = dash_period
        d_steps = int(round(dash_period * 32.0))
        self.__dash_lut_steps = d_steps
        d_offs = np.arange(d_steps, dtype=np.float64)[:, np.newaxis] / 32.0
        d_phase = (self.__col_f64[np.newaxis, :] + d_offs) % dash_period
        lead = np.clip(d_phase / 0.85, 0.0, 1.0)
        trail = np.clip((dash_len - d_phase) / 0.85, 0.0, 1.0)
        self.__dash_lut = (np.clip(np.minimum(lead, trail), 0.0, 1.0) * 0.88)[:, :, np.newaxis].astype(np.float32)

        # 8. Hero headlight cone 17-step bob LUT + full-frame weather headlight spill LUT
        nose_x = self.__car_x + (10.3 if not self.__small else 6.2)
        cone_len = 29.0 if not self.__small else 14.5
        hx0 = max(0, int(math.floor(nose_x)))
        hx1 = min(w, int(math.ceil(nose_x + cone_len)))
        hy0 = max(0, self.__road_top - (3 if not self.__small else 2))
        hy1 = min(h, self.__road_bot + 1)
        if hx1 > hx0 and hy1 > hy0:
            self.__hl_box = (hx0, hx1, hy0, hy1)
            gy_sub, gx_sub = np.mgrid[hy0:hy1, hx0:hx1].astype(np.float64)
            dx_h = gx_sub - nose_x
            valid_h = dx_h >= -0.2
            dx_pos = np.maximum(0.0, dx_h)
            sp_up = 0.28 + dx_pos * 0.125
            sp_dn = 0.72 + dx_pos * 0.055
            sp_core = 0.48 + dx_pos * 0.048
            along = np.where(valid_h, np.clip(1.0 - dx_pos / cone_len, 0.0, 1.0), 0.0)
            on_road = (gy_sub >= self.__road_top).astype(np.float64)
            w_wedge = (along ** 1.45) * (0.14 + 0.22 * on_road)
            w_core = (along ** 1.65) * (0.28 + 0.34 * on_road)
            base_by = float(self.__road_bot - 0.85)
            bobs = np.linspace(-0.18, 0.18, 17, dtype=np.float64)
            hl_raw = np.empty((17, hy1 - hy0, hx1 - hx0, 1), dtype=np.float32)
            for bi, bo in enumerate(bobs):
                dy_c = (gy_sub - (base_by + bo)) - dx_pos * 0.012
                in_u = np.where(dy_c < 0.0, np.exp(-((dy_c / sp_up) ** 2) * 1.65), 1.0)
                in_d = np.where(dy_c > 0.0, np.exp(-((dy_c / sp_dn) ** 2) * 1.80), 1.0)
                core = np.exp(-((dy_c - 0.15) / sp_core) ** 2)
                hl_raw[bi, :, :, 0] = (w_wedge * in_u * in_d + w_core * core).astype(np.float32)
            self.__hl_raw_lut = hl_raw
            self.__hl_b3 = np.empty((hy1 - hy0, hx1 - hx0, 1), dtype=np.float32)
        else:
            self.__hl_box = None

        # Precompute 1D full-frame weather headlight spill LUT (unit power)
        gy_all, gx_all = np.mgrid[0:h, 0:w].astype(np.float64)
        w_nose = self.__car_x + (10.0 if not self.__small else 6.0)
        w_cone = 32.0 if not self.__small else 16.0
        wdx = (gx_all + 0.5) - w_nose
        wdy = (self.__road_bot - 1.2) - (gy_all + 0.5)
        wval = (wdx >= 0.0) & (wdx <= w_cone) & (wdy >= -2.0) & (wdy <= 2.2 + wdx * 0.28)
        wdx_c = np.clip(wdx, 0.0, w_cone)
        walong = (1.0 - wdx_c / w_cone) ** 1.35
        wvert = np.clip(1.0 - np.maximum(0.0, wdy) / (2.5 + wdx_c * 0.28), 0.0, 1.0)
        hl_lut = np.zeros(h * w + 1, dtype=np.float32)
        hl_lut[:h * w] = np.where(wval, walong * wvert * 0.95, 0.0).astype(np.float32).ravel()
        self.__hl_lut = hl_lut

        # 9. Streetlamp volumetric cone 16-phase sub-pixel kernel table (zero per-frame exp!)
        sl_ph = 12 if not self.__small else 6
        sl_ly = max(1, self.__shoulder_y - sl_ph)
        sl_y0 = max(0, sl_ly + 1)
        sl_y1 = min(h, self.__road_bot + 1)
        self.__sl_y0 = sl_y0
        self.__sl_y1 = sl_y1
        half_w = 8 if not self.__small else 4
        self.__sl_half_w = half_w
        if sl_y1 > sl_y0:
            cone_h = max(4, self.__road_bot - sl_ly + 1)
            sl_gy = np.arange(sl_y0, sl_y1, dtype=np.float64)
            sl_dy = np.maximum(0.5, sl_gy - float(sl_ly))
            sl_frac = sl_dy / float(cone_h)
            sl_sp = (0.8 + sl_frac * (5.2 if not self.__small else 2.6))[:, np.newaxis]
            sl_on_road = (sl_gy >= self.__road_top).astype(np.float64)
            sl_vterm = ((1.0 - sl_frac * 0.55) * 0.24 + sl_on_road * 0.34)[:, np.newaxis]
            kw = 2 * half_w + 2
            dxs_base = np.arange(-half_w, half_w + 2, dtype=np.float64)[np.newaxis, :]
            sl_ker = np.empty((16, sl_y1 - sl_y0, kw, 1), dtype=np.float32)
            for ki in range(16):
                dx_k = dxs_base - (ki / 16.0)
                sl_ker[ki, :, :, 0] = (np.exp(-((dx_k / sl_sp) ** 2) * 1.45) * sl_vterm).astype(np.float32)
            self.__sl_kernels = sl_ker

        # 10. Lower reflection strip static mappings, phase grids, & scratch buffers
        lower_h = self.__lower_h
        ys = np.arange(lower_h, dtype=np.float64)[:, np.newaxis]
        xs = self.__col_f64[np.newaxis, :]
        depth = ys / max(1.0, float(lower_h - 1))
        near_src_y = np.clip(self.__road_bot - np.arange(lower_h, dtype=np.intp), 0, self.__road_bot)[:, np.newaxis]
        far_rows = np.clip(
            np.round((sky_h - 2) - depth[:, 0] * max(2.0, sky_h * 0.62)).astype(np.intp),
            0,
            max(0, sky_h - 1),
        )[:, np.newaxis]
        self.__lo_near_off = near_src_y * w
        self.__lo_far_off = far_rows * w

        atten = (0.82 - 0.36 * depth)[:, :, np.newaxis]
        self.__lo_atten_086 = (atten * 0.86).astype(np.float32)
        self.__lo_atten_018 = (atten * 0.18).astype(np.float32)
        gfade = (1.0 - 0.26 * depth)[:, :, np.newaxis]
        self.__lo_gfade_085 = (gfade * 0.85).astype(np.float32)
        self.__lo_gfade_015 = (gfade * 0.15).astype(np.float32)

        self.__lo_x034 = (ys * 2.8 + xs * 0.34).astype(np.float32)
        self.__lo_x028 = (ys * 3.4 + xs * 0.28).astype(np.float32)
        self.__lo_x042 = (ys * 1.9 + xs * 0.42).astype(np.float32)
        self.__lo_x065 = (ys * 4.2 + xs * 0.65).astype(np.float32)
        self.__lo_x055 = (ys * 2.5 + xs * 0.55).astype(np.float32)
        self.__lo_buf2d = np.empty((lower_h, w), dtype=np.float32)
        self.__lo_b3a = np.empty((lower_h, w, 3), dtype=np.float32)
        self.__lo_b3b = np.empty((lower_h, w, 3), dtype=np.float32)
        self.__lo_b3c = np.empty((lower_h, w, 3), dtype=np.float32)
        self.__lo_lum = np.empty((lower_h, w, 1), dtype=np.float32)

        sun_spread = 2.4 + 4.8 * depth
        sea_sun_mask = np.exp(-(((xs - csun_x) / sun_spread) ** 2)) * 0.96
        self.__lo_sea_sun_rgb = (sea_sun_mask[:, :, np.newaxis] * _C_SEA_SUN_REFL).astype(np.float32)

        m1_mask = np.exp(-(((xs - m1x) / (4.2 + 1.8 * depth)) ** 2)) * 0.58
        m2_mask = np.exp(-(((xs - m2x) / (2.0 + 1.0 * depth)) ** 2)) * 0.48
        self.__lo_salt_moons_rgb = (
            m1_mask[:, :, np.newaxis] * _C_SALT_M1_REFL
            + m2_mask[:, :, np.newaxis] * _C_SALT_M2_REFL
        ).astype(np.float32)

        car_tail_x = self.__car_x
        car_head_x = self.__car_x + (11.5 if not self.__small else 6.5)
        depth_fade = 1.0 - 0.55 * depth
        tail_rgb = (np.exp(-(((xs - car_tail_x) / 2.6) ** 2)) * depth_fade)[:, :, np.newaxis] * _C_TAIL_REFL
        head_rgb = (np.exp(-(((xs - (car_head_x + 5.5)) / 7.5) ** 2)) * depth_fade)[:, :, np.newaxis] * _C_HEAD_REFL
        self.__lo_car_base = (tail_rgb * 0.34 + head_rgb * 0.08).astype(np.float32)
        self.__lo_car_refl = (tail_rgb * 0.44 + head_rgb * 0.22).astype(np.float32)

    def __precompute_hero_stamps(self):
        """Pre-bake static Porter-Duff sprite stamps + taillight bloom for the hero vehicle."""
        x0 = int(round(self.__car_x))
        wy = self.__road_bot
        w = self.__w
        h = self.__h

        if self.__small:
            bx0, bx1 = max(0, x0), min(w, x0 + 7)
            by0, by1 = max(0, wy - 2), min(h, wy + 1)
            self.__hero_box = (bx0, bx1, by0, by1)
            sh, sw = max(1, by1 - by0), max(1, bx1 - bx0)
            body = _T_SM_COUPE if self.__vehicle_style == 'coupe' else _T_SM_VAN
            stamps = []
            for spin in (False, True):
                rgb = np.zeros((sh, sw, 3), dtype=np.float32)
                inva = np.ones((sh, sw, 1), dtype=np.float32)
                hub_c = _T_HUB_SPIN if spin else _T_HUB_STILL
                hub_a = 0.45 if spin else 0.25
                for dx in range(1, 6):
                    _stamp_put(rgb, inva, x0 + dx - bx0, wy - by0, _T_SHADOW_SM, 0.85)
                for wx_off in (1, 5):
                    _stamp_put(rgb, inva, x0 + wx_off - bx0, wy - by0, _T_TIRE, 1.0)
                    _stamp_put(rgb, inva, x0 + wx_off - bx0, wy - by0, hub_c, hub_a)
                for dx in range(1, 6):
                    _stamp_put(rgb, inva, x0 + dx - bx0, wy - 1 - by0, body, 1.0)
                _stamp_put(rgb, inva, x0 - bx0, wy - 1 - by0, _T_SM_TAIL, 1.0)
                _stamp_put(rgb, inva, x0 + 6 - bx0, wy - 1 - by0, _T_SM_HEAD, 1.0)
                _stamp_put(rgb, inva, x0 + 3 - bx0, wy - 2 - by0, _T_SM_CABIN, 1.0)
                _stamp_put(rgb, inva, x0 + 4 - bx0, wy - 2 - by0, _T_SM_GLASS, 0.96)
                stamps.append((rgb, inva))
            self.__hero_stamps = (stamps[0], stamps[1])
            self.__hero_tail_box = None
            return

        if self.__vehicle_style == 'coupe':
            bx0, bx1 = max(0, x0), min(w, x0 + 11)
            by0, by1 = max(0, wy - 3), min(h, wy + 1)
            self.__hero_box = (bx0, bx1, by0, by1)
            sh, sw = max(1, by1 - by0), max(1, bx1 - bx0)
            if self.__vehicle_palette == 0:
                body_main, body_dark, body_hi, body_hi92 = _T_COUPE_P0_MAIN, _T_COUPE_P0_DARK, _T_COUPE_P0_HI, _T_COUPE_P0_HI92
            else:
                body_main, body_dark, body_hi, body_hi92 = _T_COUPE_P1_MAIN, _T_COUPE_P1_DARK, _T_COUPE_P1_HI, _T_COUPE_P1_HI92
            stamps = []
            for spin in (False, True):
                rgb = np.zeros((sh, sw, 3), dtype=np.float32)
                inva = np.ones((sh, sw, 1), dtype=np.float32)
                hub_c = _T_HUB_SPIN if spin else _T_HUB_STILL
                hub_a = 0.52 if spin else 0.24
                for dx in range(1, 10):
                    _stamp_put(rgb, inva, x0 + dx - bx0, wy - by0, _T_SHADOW, 0.90)
                for wx_off in (2, 8):
                    _stamp_put(rgb, inva, x0 + wx_off - bx0, wy - by0, _T_TIRE, 1.0)
                    _stamp_put(rgb, inva, x0 + wx_off - bx0, wy - by0, hub_c, hub_a)
                by = wy - 1 - by0
                _stamp_put(rgb, inva, x0 + 0 - bx0, by, _T_COUPE_TAIL, 1.0)
                _stamp_put(rgb, inva, x0 + 1 - bx0, by, body_dark, 1.0)
                _stamp_put(rgb, inva, x0 + 2 - bx0, by, _T_TIRE, 0.95)
                for dx in range(3, 7):
                    _stamp_put(rgb, inva, x0 + dx - bx0, by, body_main, 1.0)
                _stamp_put(rgb, inva, x0 + 7 - bx0, by, body_dark, 1.0)
                _stamp_put(rgb, inva, x0 + 8 - bx0, by, _T_TIRE, 0.95)
                _stamp_put(rgb, inva, x0 + 9 - bx0, by, body_main, 1.0)
                _stamp_put(rgb, inva, x0 + 10 - bx0, by, _T_HEAD_LAMP, 1.0)
                my = wy - 2 - by0
                _stamp_put(rgb, inva, x0 + 0 - bx0, my, body_hi, 0.98)
                _stamp_put(rgb, inva, x0 + 1 - bx0, my, body_dark, 0.98)
                _stamp_put(rgb, inva, x0 + 2 - bx0, my, body_main, 1.0)
                _stamp_put(rgb, inva, x0 + 3 - bx0, my, _T_COUPE_WIN, 1.0)
                _stamp_put(rgb, inva, x0 + 4 - bx0, my, _T_COUPE_WIN85, 1.0)
                _stamp_put(rgb, inva, x0 + 5 - bx0, my, _T_COUPE_DASH, 1.0)
                _stamp_put(rgb, inva, x0 + 6 - bx0, my, _T_COUPE_GLASS, 0.98)
                _stamp_put(rgb, inva, x0 + 8 - bx0, my, body_main, 1.0)
                _stamp_put(rgb, inva, x0 + 9 - bx0, my, body_hi92, 0.98)
                if wy - 3 >= 0:
                    ry = wy - 3 - by0
                    _stamp_put(rgb, inva, x0 + 2 - bx0, ry, body_dark, 0.90)
                    _stamp_put(rgb, inva, x0 + 3 - bx0, ry, body_main, 0.98)
                    _stamp_put(rgb, inva, x0 + 6 - bx0, ry, body_hi92, 0.96)
                stamps.append((rgb, inva))
            self.__hero_stamps = (stamps[0], stamps[1])
        else:
            bx0, bx1 = max(0, x0), min(w, x0 + 10)
            by0, by1 = max(0, wy - 5), min(h, wy + 1)
            self.__hero_box = (bx0, bx1, by0, by1)
            sh, sw = max(1, by1 - by0), max(1, bx1 - bx0)
            if self.__vehicle_palette == 0:
                lower_c, lower_dk, belt_c = _T_VAN_P0_MAIN, _T_VAN_P0_DARK, _T_VAN_P0_BELT
            else:
                lower_c, lower_dk, belt_c = _T_VAN_P1_MAIN, _T_VAN_P1_DARK, _T_VAN_P1_BELT
            stamps = []
            for spin in (False, True):
                rgb = np.zeros((sh, sw, 3), dtype=np.float32)
                inva = np.ones((sh, sw, 1), dtype=np.float32)
                hub_c = _T_HUB_SPIN if spin else _T_HUB_STILL
                hub_a = 0.52 if spin else 0.24
                for dx in range(1, 9):
                    _stamp_put(rgb, inva, x0 + dx - bx0, wy - by0, _T_SHADOW, 0.90)
                for wx_off in (2, 7):
                    _stamp_put(rgb, inva, x0 + wx_off - bx0, wy - by0, _T_TIRE, 1.0)
                    _stamp_put(rgb, inva, x0 + wx_off - bx0, wy - by0, hub_c, hub_a)
                by = wy - 1 - by0
                _stamp_put(rgb, inva, x0 + 0 - bx0, by, _T_VAN_TAIL, 1.0)
                _stamp_put(rgb, inva, x0 + 1 - bx0, by, lower_dk, 1.0)
                _stamp_put(rgb, inva, x0 + 2 - bx0, by, _T_TIRE, 1.0)
                for dx in range(3, 6):
                    _stamp_put(rgb, inva, x0 + dx - bx0, by, lower_c, 1.0)
                _stamp_put(rgb, inva, x0 + 6 - bx0, by, lower_dk, 1.0)
                _stamp_put(rgb, inva, x0 + 7 - bx0, by, _T_TIRE, 1.0)
                _stamp_put(rgb, inva, x0 + 8 - bx0, by, lower_c, 1.0)
                _stamp_put(rgb, inva, x0 + 9 - bx0, by, _T_HEAD_LAMP, 1.0)
                my = wy - 2 - by0
                _stamp_put(rgb, inva, x0 + 0 - bx0, my, lower_dk, 0.96)
                for dx in range(1, 8):
                    _stamp_put(rgb, inva, x0 + dx - bx0, my, belt_c, 1.0)
                uy = wy - 3 - by0
                for dx in (2, 4, 6):
                    _stamp_put(rgb, inva, x0 + dx - bx0, uy, _T_VAN_WIN, 1.0)
                _stamp_put(rgb, inva, x0 + 8 - bx0, uy, _T_VAN_GLASS, 0.98)
                if wy - 5 >= 0:
                    rky = wy - 5 - by0
                    for dx in (3, 4, 5):
                        _stamp_put(rgb, inva, x0 + dx - bx0, rky, _T_VAN_RACK, 0.90)
                stamps.append((rgb, inva))
            self.__hero_stamps = (stamps[0], stamps[1])

        cx = float(x0) - 0.6
        cy = float(wy - 1)
        radius = 2.8
        tx0 = max(0, math.floor(cx - radius))
        tx1 = min(w, math.ceil(cx + radius) + 1)
        ty0 = max(0, math.floor(cy - radius))
        ty1 = min(h, math.ceil(cy + radius) + 1)
        if tx1 > tx0 and ty1 > ty0:
            self.__hero_tail_box = (tx0, tx1, ty0, ty1)
            dxs = np.arange(tx0, tx1, dtype=np.float64) - cx
            dys = np.arange(ty0, ty1, dtype=np.float64) - cy
            inv_s2 = 1.0 / max(0.8, (radius * 0.55) ** 2)
            g = np.exp(-(dys * dys) * inv_s2)[:, np.newaxis] * np.exp(-(dxs * dxs) * inv_s2)[np.newaxis, :]
            self.__hero_tail_stamp = (g[:, :, np.newaxis] * _C_HERO_TAIL_GLOW).astype(np.float32)
        else:
            self.__hero_tail_box = None

    def __make_glow_stamp(self, radius: float, rgb: np.ndarray) -> tuple[np.ndarray, int, int, int, int]:
        kernel, kx0, kx1, ky0, ky1 = self.__get_glow_kernel(radius, 0.0, 0.0)
        return (kernel * rgb).astype(np.float32), kx0, kx1, ky0, ky1

    def __bake_prop_stamp(self, prop: dict[str, Any]):
        """Pre-bake Porter-Duff sprite stamps & glow stamps once at prop spawn time."""
        kind = prop['kind']
        small = self.__small
        ph = max(3, int(round(prop['height'])))

        if kind == 'cactus':
            ox = 2 if (not small and ph >= 5) else 0
            sw = 5 if (not small and ph >= 5) else 1
            rgb = np.zeros((ph, sw, 3), dtype=np.float32)
            inva = np.ones((ph, sw, 1), dtype=np.float32)
            for dy in range(ph):
                _stamp_put(rgb, inva, ox, ph - 1 - dy, _T_CACTUS, 0.94)
            if not small and ph >= 5:
                al = int(round(ph * prop['arm_l']))
                ar = int(round(ph * prop['arm_r']))
                for dx, dy in ((-1, al), (-2, al), (-2, al + 1), (-2, al + 2)):
                    _stamp_put(rgb, inva, ox + dx, ph - 1 - dy, _T_CACTUS, 0.92)
                for dx, dy in ((1, ar), (2, ar), (2, ar + 1)):
                    _stamp_put(rgb, inva, ox + dx, ph - 1 - dy, _T_CACTUS, 0.92)
            prop['stamp'] = (rgb, inva, -ox, -(ph - 1))

        elif kind == 'tel_pole':
            rgb = np.zeros((ph, 3, 3), dtype=np.float32)
            inva = np.ones((ph, 3, 1), dtype=np.float32)
            for dy in range(ph):
                _stamp_put(rgb, inva, 1, ph - 1 - dy, _T_POLE, 0.90)
            _stamp_put(rgb, inva, 0, 0, _T_POLE, 0.85)
            _stamp_put(rgb, inva, 2, 0, _T_POLE, 0.85)
            prop['stamp'] = (rgb, inva, -1, -(ph - 1))

        elif kind == 'redwood':
            trunk_w = 2 if not small else 1
            ox = 1
            sw = trunk_w + 2
            rgb = np.zeros((ph, sw, 3), dtype=np.float32)
            inva = np.ones((ph, sw, 1), dtype=np.float32)
            seed_off = int(prop['seed'] * 10)
            for dy in range(ph):
                sy = ph - 1 - dy
                _stamp_put(rgb, inva, ox, sy, _T_BARK_DARK, 0.96)
                if trunk_w >= 2:
                    _stamp_put(rgb, inva, ox + 1, sy, _T_BARK_RIM_MIX, 0.95)
                if not small and dy < 3:
                    _stamp_put(rgb, inva, ox - 1, sy, _T_BARK_DARK85, 0.85)
                if dy > ph - 7 and ((dy + seed_off) & 1) == 0:
                    _stamp_put(rgb, inva, ox - 1, sy, _T_CANOPY, 0.88)
                    _stamp_put(rgb, inva, ox + trunk_w, sy, _T_CANOPY, 0.88)
            prop['stamp'] = (rgb, inva, -ox, -(ph - 1))

        elif kind == 'pine_bush':
            max_hw = ph // 3
            sw = max_hw * 2 + 1
            rgb = np.zeros((ph, sw, 3), dtype=np.float32)
            inva = np.ones((ph, sw, 1), dtype=np.float32)
            for dy in range(ph):
                hw = (ph - dy) // 3
                sy = ph - 1 - dy
                for ox in range(-hw, hw + 1):
                    _stamp_put(rgb, inva, max_hw + ox, sy, _T_PINE_BUSH, 0.90)
            prop['stamp'] = (rgb, inva, -max_hw, -(ph - 1))

        elif kind == 'snow_pine':
            inv_ph = (3.0 if not small else 1.7) / float(max(2, ph))
            max_hw = max(0, int((ph - 1) * inv_ph))
            sw = max_hw * 2 + 1
            rgb = np.zeros((ph, sw, 3), dtype=np.float32)
            inva = np.ones((ph, sw, 1), dtype=np.float32)
            half_ph = ph // 2
            _stamp_put(rgb, inva, max_hw, ph - 1, _T_PINE_TRUNK, 0.95)
            for dy in range(1, ph):
                hw = int((ph - dy) * inv_ph)
                sy = ph - 1 - dy
                for ox in range(-hw, hw + 1):
                    if dy >= ph - 2:
                        bc = _T_SNOW_CAP
                    elif dy >= half_ph and ox == hw and (dy & 1) == 1:
                        bc = _T_SNOW_MIX
                    else:
                        bc = _T_SNOW_PINE if ox >= 0 else _T_SNOW_PINE_DK
                    _stamp_put(rgb, inva, max_hw + ox, sy, bc, 0.95)
            prop['stamp'] = (rgb, inva, -max_hw, -(ph - 1))

        elif kind == 'streetlamp':
            sw = 4 if not small else 3
            sh = ph + 1
            rgb = np.zeros((sh, sw, 3), dtype=np.float32)
            inva = np.ones((sh, sw, 1), dtype=np.float32)
            pole_c = prop['col_b_t']
            lamp_c = prop['col_a_t']
            for dy in range(ph):
                _stamp_put(rgb, inva, 0, ph - dy, pole_c, 0.92)
            _stamp_put(rgb, inva, 0, 0, pole_c, 0.92)
            _stamp_put(rgb, inva, 1, 0, pole_c, 0.92)
            _stamp_put(rgb, inva, 2, 0, lamp_c, 1.0)
            if not small:
                _stamp_put(rgb, inva, 3, 0, _scale_t(lamp_c, 0.9), 0.95)
            prop['stamp'] = (rgb, inva, 0, -ph)
            prop['glow_stamp'] = self.__make_glow_stamp(3.6 if not small else 2.2, prop['col_a'] * np.float32(0.42))

        elif kind == 'neon_gantry':
            sw = 8 if not small else 1
            ox = 2 if not small else 0
            sh = ph + 1
            rgb = np.zeros((sh, sw, 3), dtype=np.float32)
            inva = np.ones((sh, sw, 1), dtype=np.float32)
            for dy in range(ph):
                _stamp_put(rgb, inva, ox, ph - dy, _T_GANTRY_FRAME, 0.94)
            if not small:
                ca_t, cb_t = prop['col_a_t'], prop['col_b_t']
                for dx in range(-2, 6):
                    _stamp_put(rgb, inva, ox + dx, 0, _T_GANTRY_FRAME, 0.92)
                    _stamp_put(rgb, inva, ox + dx, 1, ca_t if (dx & 1) == 0 else cb_t, 0.95)
                prop['glow_stamp'] = self.__make_glow_stamp(4.2, prop['col_a'] * np.float32(0.28))
            prop['stamp'] = (rgb, inva, -ox, -ph)

        elif kind == 'bridge_lamp':
            # Separate tower+lamp stamp (before glow) and cable stamp (after glow) for exact match!
            sh = ph + 1
            rgb = np.zeros((sh, 1, 3), dtype=np.float32)
            inva = np.ones((sh, 1, 1), dtype=np.float32)
            for dy in range(ph):
                _stamp_put(rgb, inva, 0, ph - dy, _T_BRIDGE_STEEL, 0.85)
            _stamp_put(rgb, inva, 0, 0, prop['col_a_t'], 0.98)
            prop['stamp'] = (rgb, inva, 0, -ph)
            prop['glow_stamp'] = self.__make_glow_stamp(2.4, prop['col_a'] * np.float32(0.26))
            if not small:
                c_rgb = np.zeros((8, 13, 3), dtype=np.float32)
                c_inva = np.ones((8, 13, 1), dtype=np.float32)
                for step, dy_c in ((1, 0), (2, 1), (3, 2), (4, 3), (5, 5), (6, 7)):
                    _stamp_put(c_rgb, c_inva, 6 - step, dy_c, _T_BRIDGE_CABLE, 0.34)
                    _stamp_put(c_rgb, c_inva, 6 + step, dy_c, _T_BRIDGE_CABLE, 0.34)
                prop['cable_stamp'] = (c_rgb, c_inva, -6, -ph)

        elif kind == 'chalet_lamp':
            prop['glow_stamp'] = self.__make_glow_stamp(3.4, prop['col_a'] * np.float32(0.42))

        elif kind == 'crystal_spire':
            # Pre-bake pulse=1.0 spire stamp (rgb scales linearly by pulse!) + pulse=1.0 glow stamp
            sw = 3 if not small else 1
            ox = 1 if not small else 0
            rgb = np.zeros((ph, sw, 3), dtype=np.float32)
            inva = np.ones((ph, sw, 1), dtype=np.float32)
            c_a_t = prop['col_a_t']
            c_b_t = prop['col_b_t']
            inv_pm1 = 1.0 / max(1.0, float(ph - 1))
            for dy in range(ph):
                frac = dy * inv_pm1
                core_c = _lerp_t(c_b_t, c_a_t, frac)
                sy = ph - 1 - dy
                _stamp_put(rgb, inva, ox, sy, core_c, 0.95)
                if not small and frac < 0.65:
                    _stamp_put(rgb, inva, ox - 1, sy, _scale_t(core_c, 0.62), 0.82)
                    _stamp_put(rgb, inva, ox + 1, sy, _scale_t(core_c, 0.48), 0.72)
            prop['stamp'] = (rgb, inva, -ox, -(ph - 1))
            prop['glow_stamp'] = self.__make_glow_stamp(3.4, prop['col_a'] * np.float32(0.32))

        elif kind == 'spore_stalk':
            prop['glow_stamp'] = self.__make_glow_stamp(2.8, prop['col_a'] * np.float32(0.36))

        elif kind == 'diner_sign' and not small:
            ox = 3
            sw = 11
            sh = ph + 2
            rgb = np.zeros((sh, sw, 3), dtype=np.float32)
            inva = np.ones((sh, sw, 1), dtype=np.float32)
            base_row = sh - 1
            top_row = base_row - ph
            for dy in range(ph):
                _stamp_put(rgb, inva, ox, base_row - dy, _T_DINER_POST, 0.95)
            for bx in range(-3, 4):
                _stamp_put(rgb, inva, ox + bx, top_row, _T_DINER_BG, 0.94)
            for bx in range(-2, 3):
                _stamp_put(rgb, inva, ox + bx, top_row - 1, _T_DINER_BG, 0.94)
                _stamp_put(rgb, inva, ox + bx, top_row + 1, _T_DINER_BG, 0.94)
            for dx in range(2, 8):
                for dy in range(0, 4):
                    _stamp_put(rgb, inva, ox + dx, base_row - dy, _T_DINER_BLDG, 0.95)
            trim_c = _scale_t(prop['col_b_t'], 0.94)
            for dx in range(2, 8):
                _stamp_put(rgb, inva, ox + dx, base_row - 4, trim_c, 0.96)
            for dx in (3, 4, 6):
                _stamp_put(rgb, inva, ox + dx, base_row - 2, _T_DINER_WIN, 0.98)
            prop['stamp'] = (rgb, inva, -ox, -base_row)
            prop['glow_stamp'] = self.__make_glow_stamp(5.0, prop['col_b'] * np.float32(0.28))

    def __blit_stamp(
        self,
        stamp: tuple[np.ndarray, np.ndarray, int, int],
        anchor_x: int,
        anchor_y: int,
        max_y: int,
        rgb_scale: float = 1.0,
    ):
        """Composite a Porter-Duff float32 sprite stamp clipped strictly to [0:max_y, 0:w]."""
        rgb, inva, ox, oy = stamp
        ax0 = anchor_x + ox
        ay0 = anchor_y + oy
        ax1 = ax0 + rgb.shape[1]
        ay1 = ay0 + rgb.shape[0]
        w = self.__w
        if ax0 >= 0 and ax1 <= w and ay0 >= 0 and ay1 <= max_y:
            sl = self.__canvas[ay0:ay1, ax0:ax1]
            sl *= inva
            if rgb_scale == 1.0:
                sl += rgb
            else:
                sl += rgb * np.float32(rgb_scale)
            return
        x0 = 0 if ax0 < 0 else ax0
        x1 = w if ax1 > w else ax1
        y0 = 0 if ay0 < 0 else ay0
        y1 = max_y if ay1 > max_y else ay1
        if x1 <= x0 or y1 <= y0:
            return
        sy0 = y0 - ay0
        sy1 = y1 - ay0
        sx0 = x0 - ax0
        sx1 = x1 - ax0
        sl = self.__canvas[y0:y1, x0:x1]
        sl *= inva[sy0:sy1, sx0:sx1]
        if rgb_scale == 1.0:
            sl += rgb[sy0:sy1, sx0:sx1]
        else:
            sl += rgb[sy0:sy1, sx0:sx1] * np.float32(rgb_scale)

    def __blit_glow_stamp(
        self,
        glow: tuple[np.ndarray, int, int, int, int],
        cx_i: int,
        cy_i: int,
        max_y: int,
        scale: float = 1.0,
    ):
        """Additively blit a pre-baked (kh, kw, 3) float32 glow stamp clipped to [0:max_y, 0:w]."""
        g_rgb, kx0, kx1, ky0, ky1 = glow
        ax0 = cx_i + kx0
        ax1 = cx_i + kx1
        ay0 = cy_i + ky0
        ay1 = cy_i + ky1
        w = self.__w
        if ax0 >= 0 and ax1 <= w and ay0 >= 0 and ay1 <= max_y:
            if scale == 1.0:
                self.__canvas[ay0:ay1, ax0:ax1] += g_rgb
            else:
                self.__canvas[ay0:ay1, ax0:ax1] += g_rgb * np.float32(scale)
            return
        x0 = 0 if ax0 < 0 else ax0
        x1 = w if ax1 > w else ax1
        y0 = 0 if ay0 < 0 else ay0
        y1 = max_y if ay1 > max_y else ay1
        if x1 <= x0 or y1 <= y0:
            return
        if scale == 1.0:
            self.__canvas[y0:y1, x0:x1] += g_rgb[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0]
        else:
            self.__canvas[y0:y1, x0:x1] += g_rgb[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0] * np.float32(scale)

    # ------------------------------------------------------------------
    # INFINITE PROCEDURAL BIOME SYSTEM (O(1) BOUNDED CACHE)
    # ------------------------------------------------------------------

    def __get_biome(self, idx: int) -> dict[str, Any]:
        idx = max(0, idx)
        if idx in self.__biome_cache:
            return self.__biome_cache[idx]

        n_base = len(self._BASE_BIOMES)
        if idx < n_base:
            base = self._BASE_BIOMES[idx]
            hs = 0.0
            aa_t = base['accent_a']
            ab_t = base['accent_b']
            biome: dict[str, Any] = {
                'index': idx,
                'epoch': 0,
                'kind': base['kind'],
                'sky_top': np.array(base['sky_top'], dtype=np.float32),
                'sky_mid': np.array(base['sky_mid'], dtype=np.float32),
                'sky_bot': np.array(base['sky_bot'], dtype=np.float32),
                'far_col': np.array(base['far_col'], dtype=np.float32),
                'far_rim': np.array(base['far_rim'], dtype=np.float32),
                'mid_col': np.array(base['mid_col'], dtype=np.float32),
                'shoulder_col': np.array(base['shoulder_col'], dtype=np.float32),
                'road_col': np.array(base['road_col'], dtype=np.float32),
                'stripe_col': np.array(base['stripe_col'], dtype=np.float32),
                'lower_col': np.array(base['lower_col'], dtype=np.float32),
                'reflect': float(base['reflect']),
                'water_mode': float(base['water_mode']),
                'star_vis': float(base['star_vis']),
                'headlight_power': float(base['headlight_power']),
                'accent_a': np.array(aa_t, dtype=np.float32),
                'accent_b': np.array(ab_t, dtype=np.float32),
                'accent_a_t': aa_t,
                'accent_b_t': ab_t,
                'weather': str(base['weather']),
                'hue_shift': hs,
                'extra_aurora': 0.0,
            }
        else:
            epoch = idx // n_base
            pos = idx % n_base
            if epoch not in self.__epoch_orders:
                rng = random.Random(epoch * 9137 + 4219)
                order = list(range(n_base))
                rng.shuffle(order)
                prev_last = (
                    self.__epoch_orders[epoch - 1][-1]
                    if (epoch - 1) in self.__epoch_orders
                    else n_base - 1
                )
                if order[0] == prev_last:
                    order[0], order[1] = order[1], order[0]
                self.__epoch_orders[epoch] = order
                self.__epoch_seeds[epoch] = rng.randint(1, 100000)
                if len(self.__epoch_orders) > 8:
                    old_e = min(self.__epoch_orders.keys())
                    del self.__epoch_orders[old_e]
                    self.__epoch_seeds.pop(old_e, None)

            base_idx = self.__epoch_orders[epoch][pos]
            base = self._BASE_BIOMES[base_idx]
            rng = random.Random(self.__epoch_seeds[epoch] + pos * 577)

            hs = rng.uniform(0.08, 0.92)
            accent_shift = (hs + rng.uniform(0.18, 0.48)) % 1.0
            terrain_shift = (hs * 0.65) % 1.0

            weather = str(base['weather'])
            if rng.random() < 0.35:
                weather = rng.choice(['rain', 'snow', 'fireflies', 'spores', 'none'])
            extra_aurora = 0.72 if (base['kind'] != 'alpine' and rng.random() < 0.24) else 0.0
            reflect = float(base['reflect'])
            if weather == 'rain':
                reflect = max(reflect, 0.82)

            aa_t = _shift_rgb_hue(base['accent_a'], accent_shift)
            ab_t = _shift_rgb_hue(base['accent_b'], accent_shift)
            biome = {
                'index': idx,
                'epoch': epoch,
                'kind': base['kind'],
                'sky_top': np.array(_shift_rgb_hue(base['sky_top'], hs), dtype=np.float32),
                'sky_mid': np.array(_shift_rgb_hue(base['sky_mid'], hs), dtype=np.float32),
                'sky_bot': np.array(_shift_rgb_hue(base['sky_bot'], hs), dtype=np.float32),
                'far_col': np.array(_shift_rgb_hue(base['far_col'], terrain_shift), dtype=np.float32),
                'far_rim': np.array(_shift_rgb_hue(base['far_rim'], hs), dtype=np.float32),
                'mid_col': np.array(_shift_rgb_hue(base['mid_col'], terrain_shift), dtype=np.float32),
                'shoulder_col': np.array(_shift_rgb_hue(base['shoulder_col'], terrain_shift), dtype=np.float32),
                'road_col': np.array(_shift_rgb_hue(base['road_col'], terrain_shift, 0.85, 1.0), dtype=np.float32),
                'stripe_col': np.array(_shift_rgb_hue(base['stripe_col'], accent_shift, 0.9, 1.0), dtype=np.float32),
                'lower_col': np.array(_shift_rgb_hue(base['lower_col'], terrain_shift), dtype=np.float32),
                'reflect': reflect,
                'water_mode': float(base['water_mode']),
                'star_vis': max(float(base['star_vis']), 0.65 if extra_aurora > 0 else 0.0),
                'headlight_power': float(base['headlight_power']),
                'accent_a': np.array(aa_t, dtype=np.float32),
                'accent_b': np.array(ab_t, dtype=np.float32),
                'accent_a_t': aa_t,
                'accent_b_t': ab_t,
                'weather': weather,
                'hue_shift': hs,
                'extra_aurora': extra_aurora,
            }

        # Pre-bake biome-constant sky, road, far-haze LUT, city palette, lower strip, & celestials
        sky_1d = (
            self.__sky_w_top * biome['sky_top']
            + self.__sky_w_mid * biome['sky_mid']
            + self.__sky_w_bot * biome['sky_bot']
        )
        biome['sky_2d'] = np.broadcast_to(sky_1d[:, np.newaxis, :], (self.__sky_h, self.__w, 3)).copy()

        road_rows = biome['road_col'] * self.__road_depth_mul
        edge_c = biome['shoulder_col'] * np.float32(0.45) + _C_ROAD_EDGE_ADD
        road_rows[-1] = road_rows[-1] * np.float32(0.85) + edge_c * np.float32(0.15)
        biome['road_rows'] = road_rows
        stripe_row_idx = self.__stripe_y - self.__road_top
        biome['stripe_delta'] = (biome['stripe_col'] - road_rows[stripe_row_idx, 0, :]).astype(np.float32)
        biome['sh_post_rgb'] = (_C_SHOULDER_POST * np.float32(0.80 if biome['kind'] == 'causeway' else 0.25)).astype(np.float32)

        far_lut = biome['far_col'] + (biome['sky_bot'] - biome['far_col']) * self.__far_haze_1d
        far_lut_rim = far_lut.copy()
        far_lut_rim[0] = biome['far_col'] * np.float32(0.38) + biome['far_rim'] * np.float32(0.62)
        biome['far_lut'] = far_lut
        biome['far_lut_rim'] = far_lut_rim
        if biome['kind'] == 'causeway':
            y0_c = self.__causeway_far_y0
            dy_c = np.arange(self.__sky_h - y0_c, dtype=np.intp)
            biome['causeway_far_2d'] = np.broadcast_to(
                far_lut_rim[dy_c][:, np.newaxis, :], (self.__sky_h - y0_c, self.__w, 3)
            ).copy()

        biome['city_win_pal'] = np.stack((_C_CITY_AMB, biome['accent_a'], biome['accent_b']), axis=0)

        # Lower-strip pre-baked biome tables for unblended frames
        ref32 = np.float32(biome['reflect'])
        g_mul = biome['lower_col'] * np.float32(1.0 - biome['reflect'] * 0.72)
        biome['lo_g085'] = (self.__lo_gfade_085 * g_mul).astype(np.float32)
        biome['lo_g015'] = (self.__lo_gfade_015 * g_mul).astype(np.float32)
        sea_tint = _C_SEA_TINT if biome['kind'] == 'causeway' else _C_ONES3
        biome['lo_a086'] = (self.__lo_atten_086 * (sea_tint * ref32)).astype(np.float32)
        biome['lo_a018'] = (self.__lo_atten_018 * (sea_tint * ref32)).astype(np.float32)
        biome['lo_car'] = (self.__lo_car_base + self.__lo_car_refl * ref32).astype(np.float32)
        biome['lo_const'] = (biome['lo_g085'] + biome['lo_car']).astype(np.float32)
        biome['lo_salt_rgb'] = (self.__lo_salt_moons_rgb + biome['accent_a'] * np.float32(0.12)).astype(np.float32)
        # Pre-baked biome-specific clamped headlight cone stamps (zero per-frame clamp/mul when unblended!)
        if self.__hl_box is not None:
            p32 = np.float32(biome['headlight_power'])
            biome['hl_stamps'] = (np.minimum(self.__hl_raw_lut * p32, np.float32(0.85)) * _C_WARM_GOLD).astype(np.float32)
        else:
            biome['hl_stamps'] = None

        c_sun_halo = np.array(_shift_rgb_hue((255.0, 132.0, 56.0), hs), dtype=np.float32)
        c_sun_top = np.array(_shift_rgb_hue((255.0, 248.0, 134.0), hs), dtype=np.float32)
        c_sun_bot = np.array(_shift_rgb_hue((255.0, 58.0, 128.0), hs), dtype=np.float32)
        c_red_moon = np.array(_shift_rgb_hue((218.0, 238.0, 255.0), hs), dtype=np.float32)
        c_red_beam = np.array(_shift_rgb_hue((136.0, 206.0, 224.0), hs), dtype=np.float32)
        c_red_mist = np.array(_shift_rgb_hue((78.0, 148.0, 152.0), hs), dtype=np.float32)
        c_aur_em = np.array(_shift_rgb_hue((26.0, 255.0, 162.0), hs), dtype=np.float32)
        c_aur_vi = np.array(_shift_rgb_hue((198.0, 72.0, 255.0), hs), dtype=np.float32)
        c_sea_cor = np.array(_shift_rgb_hue((255.0, 186.0, 96.0), hs), dtype=np.float32)
        c_sea_sun = np.array(_shift_rgb_hue((255.0, 250.0, 206.0), hs), dtype=np.float32)
        c_sea_cloud = np.array(_shift_rgb_hue((255.0, 178.0, 148.0), hs), dtype=np.float32)
        c_salt_ring = np.array(_shift_rgb_hue((136.0, 248.0, 242.0), hs), dtype=np.float32)
        c_salt_m1_halo = np.array(_shift_rgb_hue((140.0, 232.0, 248.0), hs), dtype=np.float32)
        c_salt_m1 = np.array(_shift_rgb_hue((224.0, 206.0, 255.0), hs), dtype=np.float32)
        c_salt_m2 = np.array(_shift_rgb_hue((255.0, 174.0, 128.0), hs), dtype=np.float32)

        biome['c_red_beam'] = c_red_beam
        biome['c_red_mist'] = c_red_mist
        biome['c_sea_cloud'] = c_sea_cloud
        biome['aur_rgb_vert'] = (
            (self.__aur_1m_vmix * c_aur_em + self.__aur_vmix * c_aur_vi) * self.__aur_vert
        )[:, np.newaxis, :].astype(np.float32)

        biome['des_halo_rgb'] = (self.__des_halo_w * c_sun_halo).astype(np.float32)
        biome['des_sun_pre'] = ((self.__des_1m_vf * c_sun_top + self.__des_vf * c_sun_bot) * self.__des_disk_a).astype(np.float32)
        biome['red_moon_rgb'] = (self.__red_moon_w * c_red_moon).astype(np.float32)
        biome['sea_cor_rgb'] = (self.__sea_cor_w * c_sea_cor).astype(np.float32)
        biome['sea_core_pre'] = (self.__sea_core_w * c_sea_sun).astype(np.float32)
        biome['salt_bring_rgb'] = (self.__salt_bring_w * c_salt_ring).astype(np.float32)
        biome['salt_m1halo_rgb'] = (self.__salt_m1halo_w * c_salt_m1_halo).astype(np.float32)
        biome['salt_d1_pre'] = (self.__salt_d1_lit * c_salt_m1).astype(np.float32)
        biome['salt_fring_rgb'] = (self.__salt_fring_w * c_salt_ring).astype(np.float32)
        biome['salt_d2_pre'] = (self.__salt_d2_lit * c_salt_m2).astype(np.float32)
        biome['spore_rgb'] = None  # lazily initialized after particles exist

        # Pre-bake full unblended static sky + celestials AND padded star occlusion transmittance!
        sky_baked = biome['sky_2d'].copy()
        occl: np.ndarray | None = None
        kind_b = biome['kind']
        dummy_len = self.__dummy_idx + 1
        sky_cells = self.__sky_h * self.__w
        if kind_b == 'desert':
            if self.__des_halo_box is not None:
                y0, y1, x0, x1 = self.__des_halo_box
                sky_baked[y0:y1, x0:x1] += biome['des_halo_rgb']
            if self.__des_disk_box is not None:
                y0, y1, x0, x1 = self.__des_disk_box
                sky_baked[y0:y1, x0:x1] *= self.__des_disk_inva
                sky_baked[y0:y1, x0:x1] += biome['des_sun_pre']
                occl = np.ones(dummy_len, dtype=np.float32)
                occl[self.__dummy_idx] = _F0
                occl[:sky_cells].reshape(self.__sky_h, self.__w)[y0:y1, x0:x1] = self.__des_disk_inva[:, :, 0]
        elif kind_b == 'redwoods':
            if self.__red_moon_box is not None:
                y0, y1, x0, x1 = self.__red_moon_box
                sky_baked[y0:y1, x0:x1] += biome['red_moon_rgb']
        elif kind_b == 'causeway':
            if self.__sea_cor_box is not None:
                y0, y1, x0, x1 = self.__sea_cor_box
                sky_baked[y0:y1, x0:x1] += biome['sea_cor_rgb']
            if self.__sea_core_box is not None:
                y0, y1, x0, x1 = self.__sea_core_box
                sky_baked[y0:y1, x0:x1] *= self.__sea_core_inva
                sky_baked[y0:y1, x0:x1] += biome['sea_core_pre']
                occl = np.ones(dummy_len, dtype=np.float32)
                occl[self.__dummy_idx] = _F0
                occl[:sky_cells].reshape(self.__sky_h, self.__w)[y0:y1, x0:x1] = self.__sea_core_inva[:, :, 0]
        elif kind_b == 'salt_flats':
            occl = np.ones(dummy_len, dtype=np.float32)
            occl[self.__dummy_idx] = _F0
            occl_2d = occl[:sky_cells].reshape(self.__sky_h, self.__w)
            if self.__salt_bring_box is not None:
                y0, y1, x0, x1 = self.__salt_bring_box
                sky_baked[y0:y1, x0:x1] += biome['salt_bring_rgb']
            if self.__salt_m1halo_box is not None:
                y0, y1, x0, x1 = self.__salt_m1halo_box
                sky_baked[y0:y1, x0:x1] += biome['salt_m1halo_rgb']
            if self.__salt_d1_box is not None:
                y0, y1, x0, x1 = self.__salt_d1_box
                sky_baked[y0:y1, x0:x1] *= self.__salt_d1_inva
                sky_baked[y0:y1, x0:x1] += biome['salt_d1_pre']
                occl_2d[y0:y1, x0:x1] *= self.__salt_d1_inva[:, :, 0]
            if self.__salt_fring_box is not None:
                y0, y1, x0, x1 = self.__salt_fring_box
                sky_baked[y0:y1, x0:x1] += biome['salt_fring_rgb']
            if self.__salt_d2_box is not None:
                y0, y1, x0, x1 = self.__salt_d2_box
                sky_baked[y0:y1, x0:x1] *= self.__salt_d2_inva
                sky_baked[y0:y1, x0:x1] += biome['salt_d2_pre']
                occl_2d[y0:y1, x0:x1] *= self.__salt_d2_inva[:, :, 0]
        biome['sky_baked_2d'] = sky_baked
        biome['sky_occl_1d'] = occl

        self.__biome_cache[idx] = biome
        if len(self.__biome_cache) > 12:
            min_keep = max(0, idx - 4)
            for old_k in list(self.__biome_cache.keys()):
                if old_k < min_keep:
                    del self.__biome_cache[old_k]
        return biome

    def __biome_blend_at(self, dist: float) -> tuple[dict[str, Any], dict[str, Any], float]:
        if dist <= 0.0:
            b0 = self.__get_biome(0)
            return b0, b0, 0.0
        pos = dist / self.__biome_dist
        idx = int(math.floor(pos))
        frac = pos - idx
        blend = _smoothstep(0.76, 1.0, frac)
        return self.__get_biome(idx), self.__get_biome(idx + 1), blend

    def __biome_weight(self, kind: str, ba: dict[str, Any], bb: dict[str, Any], u: float) -> float:
        w = 0.0
        if ba['kind'] == kind:
            w += 1.0 - u
        if bb['kind'] == kind:
            w += u
        return w

    def __weather_weight(self, weather: str, ba: dict[str, Any], bb: dict[str, Any], u: float) -> float:
        w = 0.0
        if ba['weather'] == weather:
            w += 1.0 - u
        if bb['weather'] == weather:
            w += u
        return w

    # ------------------------------------------------------------------
    # ROADSIDE LANDMARKS & PROP SPAWNING
    # ------------------------------------------------------------------

    def __add_prop(self, prop: dict[str, Any]):
        self.__bake_prop_stamp(prop)
        kind = prop['kind']
        if kind == 'tel_pole':
            self.__has_tel_poles = True
        elif kind == 'streetlamp':
            self.__has_streetlamps = True
            self.__has_roof_lamps = True
        elif kind == 'bridge_lamp':
            self.__has_roof_lamps = True
        self.__props.append(prop)

    def __populate_initial_props(self):
        """Seed vivid roadside props right from tick 0 (including desert motel sign!)."""
        w = float(self.__w)
        scale = w / 64.0
        self.__next_prop_x = 4.0 * scale
        self.__next_pole_x = 8.0 * scale
        self.__next_lamp_x = 12.0 * scale
        self.__next_fg_x = 14.0 * scale
        diner_x = 76.0 * scale
        b0 = self.__get_biome(0)
        self.__add_prop({
            'x': diner_x,
            'kind': 'diner_sign',
            'height': 11.0 if not self.__small else 6.0,
            'seed': 0.42,
            'col_a': b0['accent_a'],
            'col_b': b0['accent_b'],
            'col_a_t': b0['accent_a_t'],
            'col_b_t': b0['accent_b_t'],
            'parallax': 0.72,
        })
        self.__next_diner_biome = 0
        self.__ensure_props()

    def __ensure_props(self):
        """Spawn roadside props ahead of right edge and prune props behind camera."""
        w = float(self.__w)
        scale = w / 64.0
        p_cam = self.__world_dist * 0.72
        spawn_horizon = p_cam + w + 26.0 * scale

        while self.__next_prop_x < spawn_horizon:
            px = self.__next_prop_x
            approx_world = px / 0.72
            ba, bb, u = self.__biome_blend_at(approx_world)
            dom = bb if u > 0.5 else ba
            kind = dom['kind']
            b_idx = dom['index']

            if kind == 'desert':
                pos_in_biome = (approx_world % self.__biome_dist) / self.__biome_dist
                if b_idx != self.__next_diner_biome and 0.25 < pos_in_biome < 0.78:
                    self.__next_diner_biome = b_idx
                    self.__add_prop({
                        'x': px,
                        'kind': 'diner_sign',
                        'height': 11.0 if not self.__small else 6.0,
                        'seed': random.random(),
                        'col_a': dom['accent_a'],
                        'col_b': dom['accent_b'],
                        'col_a_t': dom['accent_a_t'],
                        'col_b_t': dom['accent_b_t'],
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(18.0, 26.0) * scale
                else:
                    self.__add_prop({
                        'x': px,
                        'kind': 'cactus',
                        'height': random.uniform(4.5, 8.0) * (self.__h / 32.0),
                        'seed': random.random(),
                        'arm_l': random.uniform(0.35, 0.65),
                        'arm_r': random.uniform(0.45, 0.78),
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(10.0, 19.0) * scale

            elif kind == 'redwoods':
                is_giant = random.random() < 0.68
                self.__add_prop({
                    'x': px,
                    'kind': 'redwood' if is_giant else 'pine_bush',
                    'height': (
                        float(self.__sky_h) - random.uniform(0.0, 4.0)
                        if is_giant
                        else random.uniform(5.0, 8.5) * (self.__h / 32.0)
                    ),
                    'width': (2 if (not self.__small and random.random() < 0.55) else 1),
                    'seed': random.random(),
                    'parallax': 0.72,
                })
                self.__next_prop_x += random.uniform(9.5, 16.5) * scale

            elif kind == 'neon_city':
                if random.random() < 0.24:
                    self.__add_prop({
                        'x': px,
                        'kind': 'neon_gantry',
                        'height': 11.0 if not self.__small else 6.0,
                        'seed': random.random(),
                        'col_a': dom['accent_a'],
                        'col_b': dom['accent_b'],
                        'col_a_t': dom['accent_a_t'],
                        'col_b_t': dom['accent_b_t'],
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(22.0, 32.0) * scale
                else:
                    self.__next_prop_x += random.uniform(12.0, 20.0) * scale

            elif kind == 'alpine':
                if random.random() < 0.16:
                    self.__add_prop({
                        'x': px,
                        'kind': 'chalet_lamp',
                        'height': 6.0 if not self.__small else 4.0,
                        'seed': random.random(),
                        'col_a': _C_CHALET_LAMP,
                        'col_a_t': (255.0, 194.0, 86.0),
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(14.0, 20.0) * scale
                else:
                    self.__add_prop({
                        'x': px,
                        'kind': 'snow_pine',
                        'height': random.uniform(6.0, 11.5) * (self.__h / 32.0),
                        'seed': random.random(),
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(8.5, 15.0) * scale

            elif kind == 'causeway':
                self.__add_prop({
                    'x': px,
                    'kind': 'bridge_lamp',
                    'height': 8.5 if not self.__small else 5.0,
                    'seed': random.random(),
                    'col_a': dom['accent_a'],
                    'col_a_t': dom['accent_a_t'],
                    'parallax': 0.72,
                })
                self.__next_prop_x += 17.0 * scale

            else:  # salt_flats
                is_spire = random.random() < 0.58
                self.__add_prop({
                    'x': px,
                    'kind': 'crystal_spire' if is_spire else 'spore_stalk',
                    'height': random.uniform(5.0, 11.5) * (self.__h / 32.0),
                    'seed': random.random(),
                    'col_a': dom['accent_a'],
                    'col_b': dom['accent_b'],
                    'col_a_t': dom['accent_a_t'],
                    'col_b_t': dom['accent_b_t'],
                    'parallax': 0.72,
                })
                self.__next_prop_x += random.uniform(10.0, 17.0) * scale

        while self.__next_pole_x < spawn_horizon:
            px = self.__next_pole_x
            ba, bb, u = self.__biome_blend_at(px / 0.72)
            dom = bb if u > 0.5 else ba
            if dom['kind'] == 'desert':
                self.__add_prop({
                    'x': px,
                    'kind': 'tel_pole',
                    'height': 9.0 if not self.__small else 5.0,
                    'seed': 0.0,
                    'col_a': _C_TEL_POLE,
                    'parallax': 0.72,
                })
            self.__next_pole_x += 21.0 * scale

        while self.__next_lamp_x < spawn_horizon:
            px = self.__next_lamp_x
            ba, bb, u = self.__biome_blend_at(px / 0.72)
            dom = bb if u > 0.5 else ba
            if dom['kind'] == 'neon_city':
                use_cyan = (int(px / max(1.0, 19.0 * scale)) % 2) == 1
                lamp_col = dom['accent_a'] if use_cyan else _C_STREETLAMP_AMB
                lamp_col_t = dom['accent_a_t'] if use_cyan else (255.0, 186.0, 74.0)
                self.__add_prop({
                    'x': px,
                    'kind': 'streetlamp',
                    'height': 12.0 if not self.__small else 6.0,
                    'seed': 1.0 if use_cyan else 0.0,
                    'col_a': lamp_col,
                    'col_a_t': lamp_col_t,
                    'col_b': _C_STREETLAMP_POLE,
                    'col_b_t': (38.0, 44.0, 62.0),
                    'parallax': 0.72,
                })
            self.__next_lamp_x += 19.0 * scale

        fg_cam = self.__world_dist * 1.42
        while self.__next_fg_x < fg_cam + w + 24.0 * scale:
            self.__fg_posts.append(self.__next_fg_x)
            self.__next_fg_x += random.uniform(22.0, 36.0) * scale

        prune_x = p_cam - 28.0 * scale
        if self.__props and len(self.__props) > 4:
            old_n = len(self.__props)
            self.__props = [p for p in self.__props if p['x'] >= prune_x]
            if len(self.__props) != old_n:
                has_tp = False
                has_sl = False
                has_rl = False
                for p in self.__props:
                    k = p['kind']
                    if k == 'tel_pole':
                        has_tp = True
                    elif k == 'streetlamp':
                        has_sl = True
                        has_rl = True
                    elif k == 'bridge_lamp':
                        has_rl = True
                self.__has_tel_poles = has_tp
                self.__has_streetlamps = has_sl
                self.__has_roof_lamps = has_rl
        fg_prune = fg_cam - 12.0 * scale
        if self.__fg_posts and self.__fg_posts[0] < fg_prune:
            self.__fg_posts = [fx for fx in self.__fg_posts if fx >= fg_prune]

    # ------------------------------------------------------------------
    # MAIN SIMULATION & RENDER TICK
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        self.__world_dist += self.__road_speed * dt
        self.__wheel_phase += self.__road_speed * dt * 0.95
        self.__car_bob = (
            0.22 * math.sin(self.__time * 9.6)
            + 0.09 * math.sin(self.__time * 21.4 + 0.7)
        )

        self.__ensure_props()
        ba, bb, blend_u = self.__biome_blend_at(self.__world_dist)
        self.__update_traffic_and_particles(dt, ba, bb, blend_u)

        if self.__needs_clear:
            self.__canvas.fill(_F0)

        self.__render_sky_and_celestials(ba, bb, blend_u)
        self.__render_far_parallax(ba, bb, blend_u)
        self.__render_mid_parallax(ba, bb, blend_u)
        self.__render_roadside_props(ba, bb, blend_u)
        self.__render_road_surface(ba, bb, blend_u)
        self.__render_oncoming_car()
        self.__render_exhaust()
        self.__render_headlight_cone(ba, bb, blend_u)
        self.__render_hero_vehicle(ba, bb, blend_u)
        self.__render_streetlamp_beams()
        self.__render_lower_strip_and_reflections(ba, bb, blend_u)
        self.__render_weather_and_ambients(ba, bb, blend_u)

        # Canvas values are strictly >= 0.0 across all passes; clamp upper bound only
        np.minimum(self.__canvas, _F255, out=self.__canvas)
        frame = self.__canvas.astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_traffic_and_particles(
        self,
        dt: float,
        ba: dict[str, Any],
        bb: dict[str, Any],
        u: float,
    ):
        w = float(self.__w)
        h = float(self.__h)
        w32 = np.float32(w)
        h32 = np.float32(h)
        scale = w / 64.0
        road_speed = self.__road_speed
        ds = road_speed * dt
        now = self.__time
        sin = math.sin

        # Vectorized star drift (zero Python loop!)
        self.__star_x -= self.__star_depth * np.float32(ds)
        np.remainder(self.__star_x, w32, out=self.__star_x)

        # Occasional oncoming car in far lane (exact RNG order preserved)
        if self.__oncoming is not None:
            oc = self.__oncoming
            oc['x'] -= oc['speed'] * dt
            if oc['x'] < -14.0 * scale:
                self.__oncoming = None
                self.__next_oncoming = random.uniform(6.5, 12.5)
        else:
            self.__next_oncoming -= dt
            if self.__next_oncoming <= 0.0:
                speed = road_speed * random.uniform(1.85, 2.35)
                body_t = random.choice([
                    (44.0, 56.0, 82.0),
                    (68.0, 42.0, 52.0),
                    (42.0, 68.0, 68.0),
                    (58.0, 58.0, 70.0),
                ])
                self.__oncoming = {
                    'x': w + 8.0 * scale,
                    'speed': speed,
                    'body_col': body_t,
                    'body_hi': (body_t[0] * 1.15, body_t[1] * 1.15, body_t[2] * 1.15),
                }

        # Subtle exhaust puffs drifting behind tailpipe
        self.__exhaust_accum += dt * (4.2 * self.__drive_speed)
        if self.__exhaust_accum >= 1.0:
            self.__exhaust_accum = 0.0
            if len(self.__exhaust) < 8:
                self.__exhaust.append([
                    self.__car_x - 0.6,
                    float(self.__road_bot) - 0.6 + self.__car_bob * 0.4,
                    -road_speed * 0.42,
                    random.uniform(-1.3, -0.4),
                    0.0,
                    random.uniform(0.32, 0.56),
                ])
        if self.__exhaust:
            vx_decay = max(0.2, 1.0 - 1.8 * dt)
            alive_ex: list[list[float]] = []
            for puff in self.__exhaust:
                age = puff[4] + dt
                if age < puff[5]:
                    puff[4] = age
                    puff[0] += puff[2] * dt
                    puff[1] += puff[3] * dt
                    puff[2] *= vx_decay
                    alive_ex.append(puff)
            self.__exhaust = alive_ex

        # Vectorized weather particle advection (zero Python loop!)
        rain_w = self.__weather_weight('rain', ba, bb, u)
        snow_w = self.__weather_weight('snow', ba, bb, u)
        spore_w = self.__weather_weight('spores', ba, bb, u)
        px = self.__part_x
        py = self.__part_y
        spd = self.__part_spd
        if rain_w >= snow_w and rain_w >= spore_w and rain_w > 0.05:
            px -= spd * np.float32((18.0 + road_speed * 0.45) * dt)
            py += spd * np.float32(38.0 * dt)
        elif snow_w >= spore_w and snow_w > 0.05:
            px -= spd * np.float32((8.0 + road_speed * 0.28) * dt)
            py += (np.float32(7.5) + np.float32(2.5) * np.sin(self.__part_phase + np.float32((now * 2.2) % _TAU))) * (spd * np.float32(dt))
        else:
            px -= spd * np.float32((4.5 + road_speed * 0.16) * dt)
            py += (np.float32(-3.4) + np.float32(1.8) * np.sin(self.__part_phase + np.float32((now * 2.6) % _TAU))) * (spd * np.float32(dt))
        np.remainder(px, w32, out=px)
        np.remainder(py, h32, out=py)

        # Fireflies along redwood shoulder
        y_lo = float(max(4, self.__sky_h - 11))
        y_hi = float(h - 1)
        ff_drift = road_speed * 0.24
        t28 = now * 2.8
        for ff in self.__fireflies:
            ff[0] = (ff[0] + (ff[2] - ff_drift) * dt) % w
            ny = ff[1] + (ff[3] + sin(t28 + ff[4]) * 1.4) * dt
            if ny < y_lo:
                ny = y_lo
                ff[3] = abs(ff[3])
            elif ny > y_hi:
                ny = y_hi
                ff[3] = -abs(ff[3])
            ff[1] = ny

        # Dawn seabirds
        sky_h_bird = max(3.5, self.__sky_h * 0.46)
        dt78 = dt * 7.8
        for b in self.__birds:
            bx = b[0] + b[2] * dt
            b[3] += dt78
            if bx < -5.0:
                b[0] = w + random.uniform(2.0, 12.0)
                b[1] = random.uniform(2.0, sky_h_bird)
            else:
                b[0] = bx

    # ------------------------------------------------------------------
    # RENDER PASS 1: SKY, STARS, SUN, TWIN MOONS, AURORA & CLOUDS
    # ------------------------------------------------------------------

    def __render_sky_and_celestials(
        self,
        ba: dict[str, Any],
        bb: dict[str, Any],
        u: float,
    ):
        sky_h = self.__sky_h
        now = self.__time
        canvas = self.__canvas
        unblended = u <= 0.0001

        # 3-stop smooth sky gradient (+ baked static celestials when unblended!)
        if unblended:
            canvas[0:sky_h] = ba['sky_baked_2d']
            star_vis = ba['star_vis']
            occl: np.ndarray | None = ba['sky_occl_1d']
        else:
            u32 = np.float32(u)
            inv_u32 = np.float32(1.0 - u)
            top_c = ba['sky_top'] * inv_u32 + bb['sky_top'] * u32
            mid_c = ba['sky_mid'] * inv_u32 + bb['sky_mid'] * u32
            bot_c = ba['sky_bot'] * inv_u32 + bb['sky_bot'] * u32
            sky_col_1d = self.__sky_w_top * top_c + self.__sky_w_mid * mid_c + self.__sky_w_bot * bot_c
            canvas[0:sky_h] = sky_col_1d[:, np.newaxis, :]
            star_vis = ba['star_vis'] * (1.0 - u) + bb['star_vis'] * u
            occl = None

        # Vectorized twinkling starfield with branchless padded-row 2x2 bilinear splat!
        if star_vis > 0.04:
            sx = self.__star_x
            x0 = sx.astype(np.intp)
            fx = sx - x0
            wx0 = _F1 - fx
            b = (np.float32(0.56) + np.float32(0.44) * np.sin(self.__star_speed * np.float32(now) + self.__star_phase)) * np.float32(star_vis)
            srgb = self.__star_rgb_base * b[:, np.newaxis]
            c2d = self.__canvas_2d
            wm1 = self.__w - 1
            dummy = self.__dummy_idx
            wy0 = self.__star_wy0
            wy1 = self.__star_wy1
            in_x1 = x0 < wm1
            if self.__star_all_inbounds:
                i00 = self.__star_y0_off + x0
                i10 = np.where(in_x1, i00 + 1, dummy)
                i01 = self.__star_y1_off + x0
                i11 = np.where(in_x1, i01 + 1, dummy)
                if occl is None:
                    c2d[i00] += srgb * (wx0 * wy0)[:, np.newaxis]
                    c2d[i10] += srgb * (fx * wy0)[:, np.newaxis]
                    c2d[i01] += srgb * (wx0 * wy1)[:, np.newaxis]
                    c2d[i11] += srgb * (fx * wy1)[:, np.newaxis]
                else:
                    # Exact algebraic transmittance (1 - disk_a) via padded occl (zero extra where/min!)
                    c2d[i00] += srgb * (wx0 * wy0 * occl[i00])[:, np.newaxis]
                    c2d[i10] += srgb * (fx * wy0 * occl[i10])[:, np.newaxis]
                    c2d[i01] += srgb * (wx0 * wy1 * occl[i01])[:, np.newaxis]
                    c2d[i11] += srgb * (fx * wy1 * occl[i11])[:, np.newaxis]
            else:
                y0_off = self.__star_y0_off
                y1_off = self.__star_y1_off
                i00 = np.where(y0_off < dummy, y0_off + x0, dummy)
                i10 = np.where(in_x1 & (y0_off < dummy), i00 + 1, dummy)
                i01 = np.where(y1_off < dummy, y1_off + x0, dummy)
                i11 = np.where(in_x1 & (y1_off < dummy), i01 + 1, dummy)
                c2d[i00] += srgb * (wx0 * wy0)[:, np.newaxis]
                c2d[i10] += srgb * (fx * wy0)[:, np.newaxis]
                c2d[i01] += srgb * (wx0 * wy1)[:, np.newaxis]
                c2d[i11] += srgb * (fx * wy1)[:, np.newaxis]

        # 1. Golden Desert OutRun Striped Setting Sun (already baked into sky_baked_2d when unblended!)
        if not unblended:
            des_w = self.__biome_weight('desert', ba, bb, u)
            if des_w > 0.02:
                dom = bb if bb['kind'] == 'desert' else ba
                dw32 = np.float32(des_w)
                hbox = self.__des_halo_box
                if hbox is not None:
                    y0, y1, x0, x1 = hbox
                    canvas[y0:y1, x0:x1] += dom['des_halo_rgb'] * dw32
                dbox = self.__des_disk_box
                if dbox is not None:
                    y0, y1, x0, x1 = dbox
                    sl = canvas[y0:y1, x0:x1]
                    sl *= (_F1 - self.__des_disk_a * dw32)
                    sl += dom['des_sun_pre'] * dw32

        # 2. Coastal Redwoods Pale Moon (baked when unblended) + BLAS Matmul Diagonal Moonbeams
        red_w = (1.0 if ba['kind'] == 'redwoods' else 0.0) if unblended else self.__biome_weight('redwoods', ba, bb, u)
        if red_w > 0.02:
            dom = ba if unblended else (bb if bb['kind'] == 'redwoods' else ba)
            rw32 = np.float32(red_w)
            if not unblended:
                mbox = self.__red_moon_box
                if mbox is not None:
                    y0, y1, x0, x1 = mbox
                    canvas[y0:y1, x0:x1] += dom['red_moon_rgb'] * rw32

            beam_scroll = self.__world_dist * 0.09
            ph1 = np.float32((beam_scroll * 0.26) % _TAU)
            ph2 = np.float32((beam_scroll * 0.26 * 1.9 + 1.2) % _TAU)
            ax1 = self.__col_f32 * np.float32(0.26) + ph1
            ax2 = self.__col_f32 * np.float32(0.26 * 1.9) + ph2
            x4 = self.__rb_x4
            np.sin(ax1, out=x4[0])
            np.cos(ax1, out=x4[1])
            np.sin(ax2, out=x4[2])
            np.cos(ax2, out=x4[3])
            rb = self.__rb_buf
            np.matmul(self.__rb_mat_y, x4, out=rb)
            np.maximum(rb, _F0, out=rb)
            np.multiply(rb, rb, out=self.__rb_tmp)
            rb *= self.__rb_tmp
            rb *= self.__rb_vert
            canvas[0:sky_h] += rb[:, :, np.newaxis] * (dom['c_red_beam'] * rw32)

        # 3. Alpine Snow & Remixed Realms: Rippling Emerald & Violet Aurora Ribbons!
        if unblended:
            aur_w = 1.0 if ba['kind'] == 'alpine' else ba['extra_aurora']
        else:
            aur_w = (
                self.__biome_weight('alpine', ba, bb, u)
                + ba['extra_aurora'] * (1.0 - u)
                + bb['extra_aurora'] * u
            )
            if aur_w > 1.0:
                aur_w = 1.0
        if aur_w > 0.02:
            dom = ba if unblended else (bb if (bb['kind'] == 'alpine' or bb['extra_aurora'] > 0) else ba)
            aur_h = self.__aur_h
            nx = self.__aur_nx
            drift = self.__world_dist * 0.004
            p_c1 = np.float32((drift * 6.4 + now * 0.52) % _TAU)
            p_c2 = np.float32((drift * 1.3 * 9.2 - now * 0.40 + 1.7) % _TAU)
            p_r1 = np.float32((drift * 26.0 + now * 1.15) % _TAU)
            p_r2 = np.float32((drift * 34.0 - now * 1.35) % _TAU)

            c1 = np.float32(0.22) + np.float32(0.12) * np.sin(nx * np.float32(6.4) + p_c1)
            c2 = np.float32(0.38) + np.float32(0.11) * np.sin(nx * np.float32(9.2) + p_c2)
            rays1 = np.float32(0.35) + np.float32(0.65) * np.sin(nx * np.float32(26.0) + p_r1 + self.__aur_sin_nx6)
            np.maximum(rays1, _F0, out=rays1)
            rays2 = np.float32(0.32) + np.float32(0.68) * np.sin(nx * np.float32(34.0) + p_r2)
            np.maximum(rays2, _F0, out=rays2)
            rays2 *= np.float32(0.78)

            b1 = self.__aur_b1
            b2 = self.__aur_b2
            np.subtract(self.__aur_ny, c1, out=b1)
            b1 *= np.float32(1.0 / 0.16)
            b1 *= b1
            np.negative(b1, out=b1)
            np.exp(b1, out=b1)
            b1 *= rays1

            np.subtract(self.__aur_ny, c2, out=b2)
            b2 *= np.float32(1.0 / 0.14)
            b2 *= b2
            np.negative(b2, out=b2)
            np.exp(b2, out=b2)
            b2 *= rays2

            b1 += b2
            np.minimum(b1, np.float32(1.45), out=b1)
            if aur_w < 0.999:
                b1 *= np.float32(aur_w)
            canvas[0:aur_h] += dom['aur_rgb_vert'] * b1[:, :, np.newaxis]

        # 4. Ocean Causeway Rose-Gold Rising Dawn Sun (baked when unblended) + Pastel Dawn Clouds
        sea_w = (1.0 if ba['kind'] == 'causeway' else 0.0) if unblended else self.__biome_weight('causeway', ba, bb, u)
        if sea_w > 0.02:
            dom = ba if unblended else (bb if bb['kind'] == 'causeway' else ba)
            sw32 = np.float32(sea_w)
            if not unblended:
                cbox = self.__sea_cor_box
                if cbox is not None:
                    y0, y1, x0, x1 = cbox
                    canvas[y0:y1, x0:x1] += dom['sea_cor_rgb'] * sw32
                corebox = self.__sea_core_box
                if corebox is not None:
                    y0, y1, x0, x1 = corebox
                    sl = canvas[y0:y1, x0:x1]
                    sl *= (_F1 - self.__sea_core_w * sw32)
                    sl += dom['sea_core_pre'] * sw32

            if self.__sea_cld_y1 > self.__sea_cld_y0:
                c_scroll = self.__world_dist * 0.045
                pc1 = np.float32((c_scroll * 0.16) % _TAU)
                pc2 = np.float32((c_scroll * 0.16 * 2.3 + 0.8) % _TAU)
                wave = (
                    np.sin(self.__col_f32 * np.float32(0.16) + pc1) * np.float32(0.55)
                    + np.sin(self.__col_f32 * np.float32(0.16 * 2.3) + pc2) * np.float32(0.45)
                    - np.float32(0.15)
                )
                np.maximum(wave, _F0, out=wave)
                np.minimum(wave, _F1, out=wave)
                c_mask = self.__sea_cld_v * wave
                canvas[self.__sea_cld_y0:self.__sea_cld_y1] += c_mask[:, :, np.newaxis] * (dom['c_sea_cloud'] * sw32)

        # 5. Alien Salt Flats: Surreal Giant Twin Moons (baked when unblended!)
        if not unblended:
            salt_w = self.__biome_weight('salt_flats', ba, bb, u)
            if salt_w > 0.02:
                dom = bb if bb['kind'] == 'salt_flats' else ba
                stw32 = np.float32(salt_w)
                brbox = self.__salt_bring_box
                if brbox is not None:
                    y0, y1, x0, x1 = brbox
                    canvas[y0:y1, x0:x1] += dom['salt_bring_rgb'] * stw32
                mhbox = self.__salt_m1halo_box
                if mhbox is not None:
                    y0, y1, x0, x1 = mhbox
                    canvas[y0:y1, x0:x1] += dom['salt_m1halo_rgb'] * stw32
                d1box = self.__salt_d1_box
                if d1box is not None:
                    y0, y1, x0, x1 = d1box
                    sl = canvas[y0:y1, x0:x1]
                    sl *= (_F1 - self.__salt_d1_a * stw32)
                    sl += dom['salt_d1_pre'] * stw32
                frbox = self.__salt_fring_box
                if frbox is not None:
                    y0, y1, x0, x1 = frbox
                    canvas[y0:y1, x0:x1] += dom['salt_fring_rgb'] * stw32
                d2box = self.__salt_d2_box
                if d2box is not None:
                    y0, y1, x0, x1 = d2box
                    sl = canvas[y0:y1, x0:x1]
                    sl *= (_F1 - self.__salt_d2_a * stw32)
                    sl += dom['salt_d2_pre'] * stw32

    # ------------------------------------------------------------------
    # RENDER PASS 2: FAR PARALLAX (MESAS, PEAKS, CYBER SKYLINE, SEA)
    # ------------------------------------------------------------------

    def __far_height_for_kind(self, kind: str, scroll: float, sky_h: float) -> np.ndarray:
        """Pure float32 vectorized far-horizon silhouette height (phase-reduced for long uptime)."""
        sh32 = np.float32(sky_h)
        col = self.__col_f32
        if kind == 'desert':
            raw = (
                np.float32(0.28)
                + np.float32(0.16) * np.sin(col * np.float32(0.055) + np.float32((scroll * 0.055 + 0.4) % _TAU))
                + np.float32(0.12) * np.sin(col * np.float32(0.13) + np.float32((scroll * 0.13 + 1.9) % _TAU))
                + np.float32(0.05) * np.cos(col * np.float32(0.27) + np.float32((scroll * 0.27) % _TAU))
            )
            terraced = np.rint(raw * np.float32(6.5)) * np.float32(1.0 / 6.5)
            np.maximum(terraced, np.float32(0.08), out=terraced)
            np.minimum(terraced, np.float32(0.48), out=terraced)
            terraced *= sh32
            return terraced
        if kind == 'redwoods':
            raw = (
                np.float32(0.34)
                + np.float32(0.12) * np.sin(col * np.float32(0.075) + np.float32((scroll * 0.075) % _TAU))
                + np.float32(0.07) * np.cos(col * np.float32(0.19) + np.float32((scroll * 0.19 + 1.1) % _TAU))
            )
            np.maximum(raw, np.float32(0.14), out=raw)
            np.minimum(raw, np.float32(0.50), out=raw)
            raw *= sh32
            return raw
        if kind == 'neon_city':
            cell = np.floor((self.__col_f64 + scroll) * (1.0 / 4.5)).astype(np.int64)
            u_h = _hash_u_vec(cell + np.int64(101))
            return (np.float32(0.16) + np.float32(0.48) * (u_h ** np.float32(1.15))) * sh32
        if kind == 'alpine':
            p1 = np.abs(((col * np.float32(0.042) + np.float32((scroll * 0.042 + 0.3) % 2.0)) % np.float32(2.0)) - _F1)
            p2 = np.abs(((col * np.float32(0.078) + np.float32((scroll * 0.078 + 1.1) % 2.0)) % np.float32(2.0)) - _F1)
            raw = np.float32(0.74) - np.float32(0.40) * p1 - np.float32(0.18) * p2
            np.maximum(raw, np.float32(0.14), out=raw)
            np.minimum(raw, np.float32(0.64), out=raw)
            raw *= sh32
            return raw
        if kind == 'causeway':
            return np.full(col.shape, max(1.0, sky_h * 0.13), dtype=np.float32)
        p1 = np.abs(((col * np.float32(0.085) + np.float32((scroll * 0.085) % 2.0)) % np.float32(2.0)) - _F1)
        raw = (
            np.float32(0.08)
            + np.float32(0.22) * ((_F1 - p1) ** np.float32(2.2))
            + np.float32(0.06) * np.sin(col * np.float32(0.15) + np.float32((scroll * 0.15) % _TAU))
        )
        np.maximum(raw, np.float32(0.06), out=raw)
        np.minimum(raw, np.float32(0.36), out=raw)
        raw *= sh32
        return raw

    def __get_city_col(self, b_cell: int, local_x: int) -> tuple[bool, bool, tuple[tuple[int, float, int], ...], tuple[tuple[int, float, int], ...]]:
        """Cache static building rooftop/beacon/window layout per (b_cell, local_x)."""
        key = (b_cell, local_x)
        cached = self.__city_col_cache.get(key)
        if cached is not None:
            return cached
        has_rim = _hash_u(b_cell * 19 + 7) > 0.48
        has_beacon = (local_x == 2) and (_hash_u(b_cell * 31 + 3) > 0.62)
        even_w: list[tuple[int, float, int]] = []
        odd_w: list[tuple[int, float, int]] = []
        if local_x == 1 or local_x == 3:
            base_hash = b_cell * 97 + local_x * 7
            for wy in range(4, self.__sky_h - 1):
                hval = _hash_u(base_hash + wy * 13)
                if hval > 0.32:
                    cid = 2 if hval > 0.78 else (1 if hval > 0.54 else 0)
                    entry = (wy, hval * 20.0, cid)
                    if (wy & 1) == 0:
                        even_w.append(entry)
                    else:
                        odd_w.append(entry)
        val = (has_rim, has_beacon, tuple(even_w), tuple(odd_w))
        if len(self.__city_col_cache) > 512:
            self.__city_col_cache.clear()
        self.__city_col_cache[key] = val
        return val

    def __render_far_parallax(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        w = self.__w
        sky_h = self.__sky_h
        scroll = self.__world_dist * 0.085
        canvas = self.__canvas
        unblended = u <= 0.0001

        # Ultra-fast path for unblended causeway (constant horizon ocean strip!)
        if unblended and ba['kind'] == 'causeway':
            y0_c = self.__causeway_far_y0
            if y0_c < sky_h:
                canvas[y0_c:sky_h] = ba['causeway_far_2d']
            top_y = None
            top_bytes = b''
        else:
            # Fast exact step cache for unblended neon_city (heights change only at half-integers of scroll!)
            if unblended and ba['kind'] == 'neon_city':
                nk = (ba['index'], math.floor(scroll * 2.0))
                if nk == self.__neon_far_key and self.__neon_far_val is not None:
                    top_y, top_bytes = self.__neon_far_val
                else:
                    fh = self.__far_height_for_kind('neon_city', scroll, float(sky_h))
                    top_y = np.rint(np.float32(sky_h) - fh).astype(np.int32)
                    np.maximum(top_y, 2, out=top_y)
                    np.minimum(top_y, sky_h, out=top_y)
                    top_bytes = top_y.tobytes()
                    self.__neon_far_key = nk
                    self.__neon_far_val = (top_y, top_bytes)
            else:
                ha = self.__far_height_for_kind(ba['kind'], scroll, float(sky_h))
                if ba['kind'] == bb['kind'] or u <= 0.001:
                    fh = ha
                else:
                    hb = self.__far_height_for_kind(bb['kind'], scroll, float(sky_h))
                    fh = ha * np.float32(1.0 - u) + hb * np.float32(u)

                top_y = np.rint(np.float32(sky_h) - fh).astype(np.int32)
                np.maximum(top_y, 2, out=top_y)
                np.minimum(top_y, sky_h, out=top_y)
                top_bytes = top_y.tobytes()

            if unblended:
                ckey = (ba['index'], top_bytes)
                if ckey == self.__far_cache_key and self.__far_cache_val is not None:
                    y_min, mask3, fill_3d = self.__far_cache_val
                    if y_min < sky_h:
                        np.copyto(canvas[y_min:sky_h], fill_3d, where=mask3)
                else:
                    y_min = int(top_y.min())
                    if y_min < sky_h:
                        dy_int = self.__sky_y_int[y_min:sky_h] - top_y[np.newaxis, :]
                        mask3 = (dy_int >= 0)[:, :, np.newaxis]
                        dy_clamped = np.maximum(dy_int, 0)
                        if ba['kind'] == 'alpine':
                            fill_3d = ba['far_lut'][dy_clamped]
                            top_f = top_y.astype(np.float32)
                            peak_elev = (np.float32(sky_h * 0.64) - top_f) * np.float32(1.0 / max(2.0, sky_h * 0.30))
                            np.maximum(peak_elev, _F0, out=peak_elev)
                            np.minimum(peak_elev, _F1, out=peak_elev)
                            snow_scale = np.float32(1.4) + peak_elev * np.float32(2.6 if not self.__small else 1.4)
                            snow_depth = _F1 - dy_clamped.astype(np.float32) / snow_scale[np.newaxis, :]
                            np.maximum(snow_depth, _F0, out=snow_depth)
                            np.minimum(snow_depth, _F1, out=snow_depth)
                            slope = self.__slope_buf
                            if w >= 2:
                                slope[0] = top_f[1] - top_f[0]
                                slope[-1] = top_f[-1] - top_f[-2]
                                if w > 2:
                                    slope[1:-1] = (top_f[2:] - top_f[:-2]) * np.float32(0.5)
                            else:
                                slope[0] = _F0
                            lit_face = np.float32(0.68) - slope * np.float32(0.16)
                            np.maximum(lit_face, np.float32(0.32), out=lit_face)
                            np.minimum(lit_face, _F1, out=lit_face)
                            col_fac = (np.float32(0.28) + np.float32(0.62) * peak_elev) * lit_face
                            a3 = (snow_depth * col_fac[np.newaxis, :])[:, :, np.newaxis]
                            fill_3d *= (_F1 - a3)
                            fill_3d += ba['far_rim'] * a3
                        else:
                            fill_3d = ba['far_lut_rim'][dy_clamped]
                        np.copyto(canvas[y_min:sky_h], fill_3d, where=mask3)
                        self.__far_cache_key = ckey
                        self.__far_cache_val = (y_min, mask3, fill_3d)
                    else:
                        self.__far_cache_key = ckey
                        self.__far_cache_val = (sky_h, np.zeros((0, 0, 1), dtype=bool), np.zeros((0, 0, 3), dtype=np.float32))
            else:
                y_min = int(top_y.min())
                if y_min < sky_h:
                    u32 = np.float32(u)
                    inv_u32 = np.float32(1.0 - u)
                    far_col = ba['far_col'] * inv_u32 + bb['far_col'] * u32
                    far_rim = ba['far_rim'] * inv_u32 + bb['far_rim'] * u32
                    sky_bot = ba['sky_bot'] * inv_u32 + bb['sky_bot'] * u32

                    dy_int = self.__sky_y_int[y_min:sky_h] - top_y[np.newaxis, :]
                    mask3 = (dy_int >= 0)[:, :, np.newaxis]
                    dy_clamped = np.maximum(dy_int, 0)
                    far_lut = far_col + (sky_bot - far_col) * self.__far_haze_1d

                    alp_w = self.__biome_weight('alpine', ba, bb, u)
                    if alp_w > 0.05:
                        fill_3d = far_lut[dy_clamped]
                        top_f = top_y.astype(np.float32)
                        peak_elev = (np.float32(sky_h * 0.64) - top_f) * np.float32(1.0 / max(2.0, sky_h * 0.30))
                        np.maximum(peak_elev, _F0, out=peak_elev)
                        np.minimum(peak_elev, _F1, out=peak_elev)
                        snow_scale = np.float32(1.4) + peak_elev * np.float32(2.6 if not self.__small else 1.4)
                        snow_depth = _F1 - dy_clamped.astype(np.float32) / snow_scale[np.newaxis, :]
                        np.maximum(snow_depth, _F0, out=snow_depth)
                        np.minimum(snow_depth, _F1, out=snow_depth)
                        slope = self.__slope_buf
                        if w >= 2:
                            slope[0] = top_f[1] - top_f[0]
                            slope[-1] = top_f[-1] - top_f[-2]
                            if w > 2:
                                slope[1:-1] = (top_f[2:] - top_f[:-2]) * np.float32(0.5)
                        else:
                            slope[0] = _F0
                        lit_face = np.float32(0.68) - slope * np.float32(0.16)
                        np.maximum(lit_face, np.float32(0.32), out=lit_face)
                        np.minimum(lit_face, _F1, out=lit_face)
                        col_fac = (np.float32(0.28) + np.float32(0.62) * peak_elev) * lit_face * np.float32(alp_w)
                        a3 = (snow_depth * col_fac[np.newaxis, :])[:, :, np.newaxis]
                        fill_3d *= (_F1 - a3)
                        fill_3d += far_rim * a3
                    else:
                        far_lut[0] = far_col * np.float32(0.38) + far_rim * np.float32(0.62)
                        fill_3d = far_lut[dy_clamped]
                    np.copyto(canvas[y_min:sky_h], fill_3d, where=mask3)

        # Cyberpunk City Skyline: cached active windows + vectorized single-pass twinkling!
        city_w = self.__biome_weight('neon_city', ba, bb, u)
        if city_w > 0.05 and top_y is not None:
            dom = bb if bb['kind'] == 'neon_city' else ba
            half_step = math.floor(scroll * 2.0)
            fkey = (dom['index'], half_step, top_bytes)
            if fkey == self.__city_frame_key and self.__city_frame_val is not None:
                rim_idx, rim_rgb, beacons, win_idx, win_h20, win_rgb = self.__city_frame_val
            else:
                floor = math.floor
                get_col = self.__get_city_col
                top_list = top_y.tolist()
                rim_idx_l: list[int] = []
                rim_cid_l: list[int] = []
                beacons = []
                win_idx_l: list[int] = []
                win_h20_l: list[float] = []
                win_cid_l: list[int] = []
                stride = self.__row_stride
                for x in range(w):
                    ty = top_list[x]
                    if ty >= sky_h - 2:
                        continue
                    wxx = x + scroll
                    b_cell = floor(wxx * (1.0 / 4.5))
                    local_x = floor(wxx) % 5
                    has_rim, has_beacon, even_w, odd_w = get_col(b_cell, local_x)
                    if has_rim and ty >= 1:
                        rim_idx_l.append(ty * w + x)
                        rim_cid_l.append(1 if (b_cell & 1) == 0 else 2)
                    if has_beacon and ty >= 3:
                        beacons.append(((ty - 1) * stride + x * 3, (ty - 2) * stride + x * 3, b_cell))
                    if local_x == 1 or local_x == 3:
                        ty2 = ty + 2
                        wins = even_w if (ty2 & 1) == 0 else odd_w
                        for wy, h20, cid in wins:
                            if wy >= ty2:
                                win_idx_l.append(wy * w + x)
                                win_h20_l.append(h20)
                                win_cid_l.append(cid)
                pal = dom['city_win_pal']
                rim_idx = np.array(rim_idx_l, dtype=np.intp)
                rim_rgb = pal[np.array(rim_cid_l, dtype=np.intp)] if rim_cid_l else np.zeros((0, 3), dtype=np.float32)
                win_idx = np.array(win_idx_l, dtype=np.intp)
                win_h20 = np.array(win_h20_l, dtype=np.float32)
                win_rgb = pal[np.array(win_cid_l, dtype=np.intp)] if win_cid_l else np.zeros((0, 3), dtype=np.float32)
                self.__city_frame_key = fkey
                self.__city_frame_val = (rim_idx, rim_rgb, beacons, win_idx, win_h20, win_rgb)

            c2d = self.__canvas_2d
            rim_a32 = np.float32(0.88 * city_w)
            if rim_idx.size > 0:
                c2d[rim_idx] = c2d[rim_idx] * (_F1 - rim_a32) + rim_rgb * rim_a32
            if beacons:
                now34 = self.__time * 3.4
                sin = math.sin
                mv = self.__canvas_mv
                ar5, ag5, ab5 = _T_CITY_ANTENNA[0] * 0.5, _T_CITY_ANTENNA[1] * 0.5, _T_CITY_ANTENNA[2] * 0.5
                for idx1, idx2, b_cell in beacons:
                    sv = sin(now34 + b_cell)
                    blink = (0.35 + (0.65 * sv if sv > 0.0 else 0.0)) * city_w
                    mv[idx1] = mv[idx1] * 0.5 + ar5
                    mv[idx1 + 1] = mv[idx1 + 1] * 0.5 + ag5
                    mv[idx1 + 2] = mv[idx1 + 2] * 0.5 + ab5
                    mv[idx2] += 255.0 * blink
                    mv[idx2 + 1] += 38.0 * blink
                    mv[idx2 + 2] += 48.0 * blink
            if win_idx.size > 0:
                wa = ((np.float32(0.72) + np.float32(0.28) * np.sin(win_h20 + np.float32((self.__time * 2.1) % _TAU))) * rim_a32)[:, np.newaxis]
                c2d[win_idx] = c2d[win_idx] * (_F1 - wa) + win_rgb * wa

        # Distant Ocean Causeway Shimmering Horizon Sun-Path, Sailboat & Coastal Lighthouse!
        sea_w = self.__biome_weight('causeway', ba, bb, u)
        if sea_w > 0.08:
            dom = bb if bb['kind'] == 'causeway' else ba
            horizon_row = self.__sea_hor_row
            ph = np.float32((-self.__time * 4.2) % _TAU)
            rip = np.float32(0.55) + np.float32(0.45) * np.sin(
                self.__col_f32 * np.float32(0.75) + self.__sea_hor_rows_23 + ph
            )
            canvas[horizon_row:sky_h] += (self.__sea_hor_gl * rip)[:, :, np.newaxis] * (_C_SEA_HOR_SUN * np.float32(sea_w))

            boat_period = float(w) * 1.35
            boat_x = (w * 0.36 - self.__world_dist * 0.065) % boat_period - w * 0.15
            bx = int(round(boat_x))
            if 1 <= bx < w - 2 and horizon_row >= 4:
                self.__blend_hline(bx - 1, bx + 2, horizon_row, _T_SAIL_HULL, 0.92 * sea_w)
                self.__blend_px(bx, horizon_row - 1, _T_SAIL_SAIL, 0.94 * sea_w)
                self.__blend_px(bx + 1, horizon_row - 1, _T_SAIL_SAIL, 0.72 * sea_w)
                self.__blend_px(bx, horizon_row - 2, _T_SAIL_SAIL, 0.88 * sea_w)
                if not self.__small and horizon_row >= 5:
                    self.__blend_px(bx, horizon_row - 3, _T_SAIL_SAIL, 0.62 * sea_w)

            lh_x = int(round((w * 0.88 - self.__world_dist * 0.055) % (w * 1.6) - w * 0.2))
            if 1 <= lh_x < w - 1 and horizon_row >= 5:
                lh_h = 3 if not self.__small else 2
                self.__blend_vline(lh_x, horizon_row - lh_h + 1, horizon_row, _T_LH_BODY, 0.90 * sea_w)
                sv = math.sin(self.__time * 2.8)
                pulse = (sv * sv * sv) if sv > 0.0 else 0.0
                glow_y = horizon_row - lh_h
                if glow_y >= 0:
                    lr, lg, lb = dom['accent_a_t']
                    mul = (0.45 + 0.85 * pulse) * sea_w
                    self.__add_subpixel(float(lh_x), float(glow_y), lr * mul, lg * mul, lb * mul, sky_h)

    # ------------------------------------------------------------------
    # RENDER PASS 3: MID PARALLAX (RIDGES, REDWOOD CANOPY, CRYSTAL SPIRES)
    # ------------------------------------------------------------------

    def __mid_height_for_kind(self, kind: str, scroll: float, sky_h: float) -> np.ndarray:
        """Pure float32 vectorized mid-ground ridge height (phase-reduced for long uptime)."""
        sh32 = np.float32(sky_h)
        col = self.__col_f32
        if kind == 'desert':
            raw = (
                np.float32(0.14)
                + np.float32(0.07) * np.sin(col * np.float32(0.11) + np.float32((scroll * 0.11 + 2.0) % _TAU))
                + np.float32(0.04) * np.cos(col * np.float32(0.25) + np.float32((scroll * 0.25) % _TAU))
            )
            np.maximum(raw, np.float32(0.06), out=raw)
            np.minimum(raw, np.float32(0.26), out=raw)
            raw *= sh32
            return raw
        if kind == 'redwoods':
            p1 = _F1 - np.abs(((col * np.float32(0.26) + np.float32((scroll * 0.26) % 2.0)) % np.float32(2.0)) - _F1)
            p2 = _F1 - np.abs(((col * np.float32(0.43) + np.float32((scroll * 0.43 + 0.7) % 2.0)) % np.float32(2.0)) - _F1)
            raw = np.float32(0.18) + np.float32(0.24) * (p1 ** np.float32(1.35)) + np.float32(0.14) * (p2 ** np.float32(1.5))
            np.maximum(raw, np.float32(0.14), out=raw)
            np.minimum(raw, np.float32(0.54), out=raw)
            raw *= sh32
            return raw
        if kind == 'neon_city':
            cell = np.floor((self.__col_f64 + scroll) * (1.0 / 6.0)).astype(np.int64)
            return (np.float32(0.09) + np.float32(0.16) * _hash_u_vec(cell + np.int64(509))) * sh32
        if kind == 'alpine':
            teeth = np.abs(np.sin(col * np.float32(0.72) + np.float32((scroll * 0.72) % _TAU))) * np.float32(0.08)
            raw = np.float32(0.16) + np.float32(0.07) * np.sin(col * np.float32(0.10) + np.float32((scroll * 0.10 + 0.8) % _TAU)) + teeth
            np.maximum(raw, np.float32(0.08), out=raw)
            np.minimum(raw, np.float32(0.34), out=raw)
            raw *= sh32
            return raw
        if kind == 'causeway':
            return np.zeros(col.shape, dtype=np.float32)
        spire = np.sin(col * np.float32(0.28) + np.float32((scroll * 0.28) % _TAU)) * np.sin(
            col * np.float32(0.11) + np.float32((scroll * 0.11 + 0.5) % _TAU)
        )
        np.maximum(spire, _F0, out=spire)
        spire *= spire
        return (np.float32(0.06) + np.float32(0.24) * spire) * sh32

    def __render_mid_parallax(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        sky_h = self.__sky_h
        scroll = self.__world_dist * 0.24
        canvas = self.__canvas

        if not (u <= 0.001 and ba['kind'] == 'causeway'):
            ha = self.__mid_height_for_kind(ba['kind'], scroll, float(sky_h))
            if ba['kind'] == bb['kind'] or u <= 0.001:
                mh = ha
            else:
                hb = self.__mid_height_for_kind(bb['kind'], scroll, float(sky_h))
                mh = ha * np.float32(1.0 - u) + hb * np.float32(u)

            if float(mh.max()) > 0.35:
                top_y = np.rint(np.float32(sky_h) - mh).astype(np.int32)
                np.maximum(top_y, 2, out=top_y)
                np.minimum(top_y, sky_h, out=top_y)
                if u <= 0.0001:
                    mid_col = ba['mid_col']
                else:
                    mid_col = ba['mid_col'] * np.float32(1.0 - u) + bb['mid_col'] * np.float32(u)

                mkey = (ba['index'], top_y.tobytes())
                if mkey == self.__mid_cache_key and self.__mid_cache_val is not None:
                    y_min, mask3 = self.__mid_cache_val
                else:
                    y_min = int(top_y.min())
                    mask3 = (self.__sky_y_int[y_min:sky_h] >= top_y[np.newaxis, :])[:, :, np.newaxis] if y_min < sky_h else np.zeros((0, 0, 1), dtype=bool)
                    self.__mid_cache_key = mkey
                    self.__mid_cache_val = (y_min, mask3)
                if y_min < sky_h:
                    np.copyto(canvas[y_min:sky_h], mid_col, where=mask3)

                salt_w = self.__biome_weight('salt_flats', ba, bb, u)
                if salt_w > 0.05:
                    dom = bb if bb['kind'] == 'salt_flats' else ba
                    mul = (0.70 + 0.30 * math.sin(self.__time * 2.4)) * 0.72 * salt_w
                    gr, gg, gb = dom['accent_a_t']
                    gr *= mul
                    gg *= mul
                    gb *= mul
                    mv = self.__canvas_mv
                    stride = self.__row_stride
                    sky_m1 = sky_h - 1
                    for x, ty in enumerate(top_y.tolist()):
                        if ty < sky_m1:
                            i = ty * stride + x * 3
                            mv[i] += gr
                            mv[i + 1] += gg
                            mv[i + 2] += gb

        # Redwood low-lying drifting silver-teal forest mist!
        red_w = self.__biome_weight('redwoods', ba, bb, u)
        if red_w > 0.04 and self.__red_mist_y1 > self.__red_mist_y0:
            dom = bb if bb['kind'] == 'redwoods' else ba
            m_scroll = self.__world_dist * 0.16
            pm1 = np.float32((m_scroll * 0.18) % _TAU)
            pm2 = np.float32((m_scroll * 0.18 * 0.45) % _TAU)
            mx1 = self.__col_f32 * np.float32(0.18) + pm1
            mx2 = self.__col_f32 * np.float32(0.18 * 0.45) + pm2
            wave = np.float32(0.55) + np.float32(0.45) * np.sin(mx1 + np.sin(mx2) * np.float32(1.2))
            band = self.__red_mist_v * wave
            canvas[self.__red_mist_y0:self.__red_mist_y1] += band[:, :, np.newaxis] * (dom['c_red_mist'] * np.float32(red_w))

    # ------------------------------------------------------------------
    # RENDER PASS 4: ROADSIDE LANDMARKS (PRE-BAKED STAMPS + HEADLIGHT LIT)
    # ------------------------------------------------------------------

    def __headlight_illumination(self, sx: float, sy: float, power: float) -> float:
        """Warm headlight spill factor [0, 1] hitting roadside objects ahead of the car."""
        nose_x = self.__car_x + (10.0 if not self.__small else 6.0)
        dx = sx - nose_x
        cone_len = 32.0 if not self.__small else 16.0
        if dx < 0.0 or dx > cone_len:
            return 0.0
        dy = (self.__road_bot - 1.2) - sy
        if dy < -2.0 or dy > 2.2 + dx * 0.28:
            return 0.0
        along = (1.0 - dx / cone_len) ** 1.35
        vert = max(0.0, 1.0 - max(0.0, dy) / (2.5 + dx * 0.28))
        res = along * vert * power * 0.95
        return 1.0 if res > 1.0 else res

    def __render_roadside_props(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        w = self.__w
        sky_h = self.__sky_h
        base_y = self.__shoulder_y
        now = self.__time
        p_cam = self.__world_dist * 0.72
        hl_power = ba['headlight_power'] * (1.0 - u) + bb['headlight_power'] * u
        small = self.__small
        sin = math.sin
        pi = math.pi
        blend_px = self.__blend_px
        blend_vline = self.__blend_vline
        blend_hline = self.__blend_hline
        blit_stamp = self.__blit_stamp
        blit_glow = self.__blit_glow_stamp
        hl_fn = self.__headlight_illumination

        # Catenary telephone wires smoothly connecting visible adjacent desert poles
        if self.__has_tel_poles:
            poles_sx: list[tuple[float, float]] = []
            for prop in self.__props:
                if prop['kind'] == 'tel_pole':
                    sx = prop['x'] - p_cam
                    if -26.0 <= sx <= w + 26.0:
                        poles_sx.append((sx, base_y - prop['height'] + 1.0))
            if len(poles_sx) > 1:
                poles_sx.sort(key=lambda item: item[0])
                max_span = 30.0 * (w / 64.0)
                mv = self.__canvas_mv
                stride = self.__row_stride
                floor = math.floor
                wr, wg, wb = _T_WIRE
                for i in range(len(poles_sx) - 1):
                    x0, y0 = poles_sx[i]
                    x1, _y1 = poles_sx[i + 1]
                    span = x1 - x0
                    if 4.0 < span < max_span:
                        steps = max(4, int(span))
                        inv_steps = 1.0 / float(steps)
                        for s in range(1, steps):
                            f = s * inv_steps
                            wx = x0 + span * f
                            if 0.0 <= wx < w:
                                wy = y0 + 1.6 * sin(f * pi)
                                ix0 = int(wx)
                                iy0 = floor(wy)
                                fx = wx - ix0
                                fy = wy - iy0
                                wx0 = 1.0 - fx
                                wy0 = (1.0 - fy) * 0.48
                                wy1 = fy * 0.48
                                if 0 <= iy0 < sky_h:
                                    row = iy0 * stride
                                    a = wx0 * wy0
                                    if a > 0.01:
                                        inv = 1.0 - a
                                        j = row + ix0 * 3
                                        mv[j] = mv[j] * inv + wr * a
                                        mv[j + 1] = mv[j + 1] * inv + wg * a
                                        mv[j + 2] = mv[j + 2] * inv + wb * a
                                    if ix0 + 1 < w:
                                        a = fx * wy0
                                        if a > 0.01:
                                            inv = 1.0 - a
                                            j = row + ix0 * 3 + 3
                                            mv[j] = mv[j] * inv + wr * a
                                            mv[j + 1] = mv[j + 1] * inv + wg * a
                                            mv[j + 2] = mv[j + 2] * inv + wb * a
                                iy1 = iy0 + 1
                                if 0 <= iy1 < sky_h:
                                    row = iy1 * stride
                                    a = wx0 * wy1
                                    if a > 0.01:
                                        inv = 1.0 - a
                                        j = row + ix0 * 3
                                        mv[j] = mv[j] * inv + wr * a
                                        mv[j + 1] = mv[j + 1] * inv + wg * a
                                        mv[j + 2] = mv[j + 2] * inv + wb * a
                                    if ix0 + 1 < w:
                                        a = fx * wy1
                                        if a > 0.01:
                                            inv = 1.0 - a
                                            j = row + ix0 * 3 + 3
                                            mv[j] = mv[j] * inv + wr * a
                                            mv[j + 1] = mv[j + 1] * inv + wg * a
                                            mv[j + 2] = mv[j + 2] * inv + wb * a

        # Draw each roadside landmark
        base_y_m2 = float(base_y - 2)
        base_y_m1 = float(base_y - 1)
        for prop in self.__props:
            sx = prop['x'] - p_cam
            if sx < -12.0 or sx > w + 12.0:
                continue
            ix = int(round(sx))
            kind = prop['kind']
            ph = max(3, int(round(prop['height'])))

            if kind == 'cactus':
                hl = hl_fn(sx, base_y_m2, hl_power)
                if hl <= 0.0:
                    blit_stamp(prop['stamp'], ix, base_y, sky_h)
                else:
                    c_lit = _lerp_t(_T_CACTUS, _T_WARM_HL, hl * 0.55)
                    blend_vline(ix, max(0, base_y - min(ph - 1, 2)), min(sky_h - 1, base_y), c_lit, 0.94)
                    if ph > 3:
                        blend_vline(ix, max(0, base_y - ph + 1), min(sky_h - 1, base_y - 3), _T_CACTUS, 0.94)
                    if not small and ph >= 5:
                        al_y = base_y - int(round(ph * prop['arm_l']))
                        ar_y = base_y - int(round(ph * prop['arm_r']))
                        if 0 <= al_y < sky_h:
                            blend_px(ix - 1, al_y, _T_CACTUS, 0.92)
                            blend_px(ix - 2, al_y, _T_CACTUS, 0.92)
                        if 0 <= al_y - 1 < sky_h:
                            blend_px(ix - 2, al_y - 1, _T_CACTUS, 0.92)
                        if 0 <= al_y - 2 < sky_h:
                            blend_px(ix - 2, al_y - 2, _T_CACTUS, 0.92)
                        if 0 <= ar_y < sky_h:
                            blend_px(ix + 1, ar_y, _T_CACTUS, 0.92)
                            blend_px(ix + 2, ar_y, _T_CACTUS, 0.92)
                        if 0 <= ar_y - 1 < sky_h:
                            blend_px(ix + 2, ar_y - 1, _T_CACTUS, 0.92)

            elif kind == 'tel_pole':
                hl = hl_fn(sx, base_y_m2, hl_power)
                if hl <= 0.0:
                    blit_stamp(prop['stamp'], ix, base_y, sky_h)
                else:
                    lit_c = _lerp_t(_T_POLE, _T_WARM_HL, hl * 0.65)
                    blend_vline(ix, max(0, base_y - min(ph - 1, 2)), min(sky_h - 1, base_y), lit_c, 0.90)
                    if ph > 3:
                        blend_vline(ix, max(0, base_y - ph + 1), min(sky_h - 1, base_y - 3), _T_POLE, 0.90)
                    cross_y = base_y - ph + 1
                    if 0 <= cross_y < sky_h:
                        blend_px(ix - 1, cross_y, _T_POLE, 0.85)
                        blend_px(ix + 1, cross_y, _T_POLE, 0.85)

            elif kind == 'diner_sign':
                col_a_t = prop['col_a_t']
                col_b_t = prop['col_b_t']
                seed = prop['seed']
                flicker = 0.90 + 0.10 * sin(now * 19.0 + seed * 12.0)
                if sin(now * 7.3 + seed * 9.0) > 0.94:
                    flicker *= 0.45
                top_y = base_y - ph
                ca_f = _scale_t(col_a_t, flicker)
                cb_f = _scale_t(col_b_t, flicker)
                if not small:
                    blit_stamp(prop['stamp'], ix, base_y, sky_h)
                    if 0 <= top_y - 2 < sky_h:
                        blend_hline(ix - 2, ix + 3, top_y - 2, ca_f, 0.96)
                    if 0 <= top_y < sky_h:
                        blend_px(ix - 3, top_y, ca_f, 0.96)
                        blend_px(ix + 3, top_y, ca_f, 0.96)
                        blend_px(ix - 2, top_y, cb_f, 0.98)
                        blend_px(ix - 1, top_y, cb_f, 0.98)
                        blend_px(ix + 1, top_y, cb_f, 0.98)
                        blend_px(ix + 2, top_y, cb_f, 0.98)
                    if 0 <= top_y - 1 < sky_h:
                        ca_f85 = _scale_t(ca_f, 0.85)
                        blend_px(ix - 3, top_y - 1, ca_f85, 0.94)
                        blend_px(ix + 3, top_y - 1, ca_f85, 0.94)
                    arr_f = _scale_t(_T_DINER_ARROW, flicker)
                    if 0 <= top_y + 1 < sky_h:
                        blend_hline(ix - 1, ix + 2, top_y + 1, arr_f, 0.96)
                    if 0 <= top_y + 2 < sky_h:
                        blend_px(ix + 2, top_y + 2, arr_f, 0.96)
                    blit_glow(prop['glow_stamp'], ix, top_y, sky_h, flicker)
                else:
                    blend_vline(ix, max(0, base_y - ph + 1), min(sky_h - 1, base_y), _T_DINER_POST, 0.95)
                    if 0 <= top_y < sky_h:
                        blend_hline(ix - 1, ix + 2, top_y, ca_f, 0.96)
                    if 0 <= top_y + 1 < sky_h:
                        blend_px(ix, top_y + 1, cb_f, 0.96)

            elif kind == 'redwood':
                hl = hl_fn(sx, base_y_m2, hl_power)
                if hl <= 0.0:
                    blit_stamp(prop['stamp'], ix, base_y, sky_h)
                else:
                    trunk_w = 2 if not small else 1
                    seed_off = int(prop['seed'] * 10)
                    if trunk_w >= 2:
                        blend_vline(ix + 1, max(0, base_y - ph + 1), min(sky_h - 1, base_y), _T_BARK_RIM_MIX, 0.95)
                    lit_end = min(ph, 6)
                    for dy in range(lit_end):
                        py = base_y - dy
                        if 0 <= py < sky_h:
                            c_left = _lerp_t(_T_BARK_DARK, _T_WARM_HL, hl * (1.0 - dy / 6.0) * 0.72)
                            blend_px(ix, py, c_left, 0.96)
                            if not small and dy < 3:
                                blend_px(ix - 1, py, _scale_t(c_left, 0.85), 0.85)
                    if ph > lit_end:
                        blend_vline(ix, max(0, base_y - ph + 1), min(sky_h - 1, base_y - lit_end), _T_BARK_DARK, 0.96)
                    for dy in range(max(0, ph - 6), ph):
                        if ((dy + seed_off) & 1) == 0:
                            py = base_y - dy
                            if 0 <= py < sky_h:
                                blend_px(ix - 1, py, _T_CANOPY, 0.88)
                                blend_px(ix + trunk_w, py, _T_CANOPY, 0.88)

            elif kind == 'pine_bush':
                hl = hl_fn(sx, base_y_m1, hl_power)
                if hl <= 0.0:
                    blit_stamp(prop['stamp'], ix, base_y, sky_h)
                else:
                    lit_c = _lerp_t(_T_PINE_BUSH, _T_WARM_HL, hl * 0.62)
                    for dy in range(ph):
                        py = base_y - dy
                        if 0 <= py < sky_h:
                            hw = (ph - dy) // 3
                            if dy < 3:
                                blend_hline(ix - hw, ix + 1, py, lit_c, 0.90)
                                if hw > 0:
                                    blend_hline(ix + 1, ix + hw + 1, py, _T_PINE_BUSH, 0.90)
                            else:
                                blend_hline(ix - hw, ix + hw + 1, py, _T_PINE_BUSH, 0.90)

            elif kind == 'streetlamp':
                blit_stamp(prop['stamp'], ix, base_y, sky_h)
                top_y = base_y - ph
                if 0 <= top_y < sky_h:
                    blit_glow(prop['glow_stamp'], ix + 2, top_y, sky_h)

            elif kind == 'neon_gantry':
                blit_stamp(prop['stamp'], ix, base_y, sky_h)
                top_y = base_y - ph
                if not small and 0 <= top_y + 1 < sky_h:
                    blit_glow(prop['glow_stamp'], ix + 2, top_y + 1, sky_h)

            elif kind == 'snow_pine':
                hl = hl_fn(sx, base_y_m2, hl_power)
                if hl <= 0.05:
                    blit_stamp(prop['stamp'], ix, base_y, sky_h)
                else:
                    hl55 = hl * 0.55
                    inv_ph = (3.0 if not small else 1.7) / float(max(2, ph))
                    half_ph = ph // 2
                    if 0 <= base_y < sky_h:
                        blend_px(ix, base_y, _T_PINE_TRUNK, 0.95)
                    lit_dk = _lerp_t(_T_SNOW_PINE_DK, _T_WARM_HL, hl55)
                    lit_pn = _lerp_t(_T_SNOW_PINE, _T_WARM_HL, hl55)
                    for dy in range(1, ph):
                        py = base_y - dy
                        if py < 0 or py >= sky_h:
                            continue
                        hw = int((ph - dy) * inv_ph)
                        if dy >= ph - 2:
                            if dy <= 3:
                                blend_hline(ix - hw, ix + 1, py, _lerp_t(_T_SNOW_CAP, _T_WARM_HL, hl55), 0.95)
                                if hw > 0:
                                    blend_hline(ix + 1, ix + hw + 1, py, _T_SNOW_CAP, 0.95)
                            else:
                                blend_hline(ix - hw, ix + hw + 1, py, _T_SNOW_CAP, 0.95)
                        else:
                            if dy <= 3:
                                if hw > 0:
                                    blend_hline(ix - hw, ix, py, lit_dk, 0.95)
                                blend_px(ix, py, lit_pn, 0.95)
                            else:
                                if hw > 0:
                                    blend_hline(ix - hw, ix, py, _T_SNOW_PINE_DK, 0.95)
                                blend_px(ix, py, _T_SNOW_PINE, 0.95)
                            if hw > 0:
                                if dy >= half_ph and (dy & 1) == 1:
                                    if hw > 1:
                                        blend_hline(ix + 1, ix + hw, py, _T_SNOW_PINE, 0.95)
                                    blend_px(ix + hw, py, _T_SNOW_MIX, 0.95)
                                else:
                                    blend_hline(ix + 1, ix + hw + 1, py, _T_SNOW_PINE, 0.95)
                            elif dy >= half_ph and (dy & 1) == 1:
                                c_mix = _lerp_t(_T_SNOW_MIX, _T_WARM_HL, hl55) if dy <= 3 else _T_SNOW_MIX
                                blend_px(ix, py, c_mix, 0.95)

            elif kind == 'chalet_lamp':
                blend_vline(ix, max(0, base_y - ph + 1), min(sky_h - 1, base_y), _T_CHALET_POST, 0.95)
                ly = base_y - ph
                if 0 <= ly < sky_h:
                    blend_px(ix, ly, prop['col_a_t'], 1.0)
                    blit_glow(prop['glow_stamp'], ix, ly, sky_h)

            elif kind == 'bridge_lamp':
                blit_stamp(prop['stamp'], ix, base_y, sky_h)
                top_y = base_y - ph
                if 0 <= top_y < sky_h:
                    blit_glow(prop['glow_stamp'], ix, top_y, sky_h)
                if not small:
                    blit_stamp(prop['cable_stamp'], ix, base_y, sky_h)

            elif kind == 'crystal_spire':
                pulse = 0.72 + 0.28 * sin(now * 2.8 + prop['seed'] * 12.0)
                hl = hl_fn(sx, base_y_m2, hl_power)
                if hl <= 0.05:
                    blit_stamp(prop['stamp'], ix, base_y, sky_h, pulse)
                else:
                    c_a_t = _scale_t(prop['col_a_t'], pulse)
                    c_b_t = _scale_t(prop['col_b_t'], pulse)
                    hl4 = hl * 0.4
                    inv_pm1 = 1.0 / max(1.0, float(ph - 1))
                    for dy in range(ph):
                        py = base_y - dy
                        if py < 0 or py >= sky_h:
                            continue
                        frac = dy * inv_pm1
                        core_c = _lerp_t(c_b_t, c_a_t, frac)
                        if dy < 3:
                            core_c = _lerp_t(core_c, _T_WARM_HL, hl4)
                        blend_px(ix, py, core_c, 0.95)
                        if not small and frac < 0.65:
                            blend_px(ix - 1, py, _scale_t(core_c, 0.62), 0.82)
                            blend_px(ix + 1, py, _scale_t(core_c, 0.48), 0.72)
                if 0 <= base_y - ph + 1 < sky_h:
                    blit_glow(prop['glow_stamp'], ix, base_y - ph + 1, sky_h, pulse)

            elif kind == 'spore_stalk':
                pulse = 0.68 + 0.32 * sin(now * 3.6 + prop['seed'] * 10.0)
                cap_c = _scale_t(prop['col_a_t'], pulse)
                blend_vline(ix, max(0, base_y - ph + 1), min(sky_h - 1, base_y), _T_SPORE_STEM, 0.88)
                cy = base_y - ph
                if 0 <= cy < sky_h:
                    blend_px(ix, cy, cap_c, 0.98)
                    if not small:
                        cap85 = _scale_t(cap_c, 0.85)
                        blend_px(ix - 1, cy, cap85, 0.90)
                        blend_px(ix + 1, cy, cap85, 0.90)
                    blit_glow(prop['glow_stamp'], ix, cy, sky_h, pulse)

    # ------------------------------------------------------------------
    # RENDER PASS 5: SHOULDER, HIGHWAY ASPHALT & SUB-PIXEL CENTER DASHES
    # ------------------------------------------------------------------

    def __render_road_surface(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        shoulder_y = self.__shoulder_y
        road_top = self.__road_top
        road_bot = self.__road_bot
        stripe_y = self.__stripe_y
        canvas = self.__canvas
        unblended = u <= 0.0001

        if unblended:
            sh_col = ba['shoulder_col']
            sh_post = ba['sh_post_rgb']
            stripe_delta = ba['stripe_delta']
            canvas[road_top:road_bot + 1] = ba['road_rows']
        else:
            u32 = np.float32(u)
            inv_u32 = np.float32(1.0 - u)
            sh_col = ba['shoulder_col'] * inv_u32 + bb['shoulder_col'] * u32
            sh_post = _C_SHOULDER_POST * np.float32(0.25 + 0.55 * self.__biome_weight('causeway', ba, bb, u))
            stripe_delta = ba['stripe_delta'] * inv_u32 + bb['stripe_delta'] * u32
            canvas[road_top:road_bot + 1] = ba['road_rows'] * inv_u32 + bb['road_rows'] * u32

        # 1/32-px precomputed periodic LUTs for shoulder posts & smooth center highway dashes!
        p_idx = int(((self.__world_dist * 0.86) % self.__post_spacing) * 32.0 + 0.5) % self.__post_lut_steps
        canvas[shoulder_y] = sh_col
        canvas[shoulder_y] += self.__post_lut[p_idx] * sh_post

        d_idx = int((self.__world_dist % self.__dash_period) * 32.0 + 0.5) % self.__dash_lut_steps
        canvas[stripe_y] += self.__dash_lut[d_idx] * stripe_delta

    # ------------------------------------------------------------------
    # RENDER PASS 6: ONCOMING CAR (FAR LANE, BEHIND HERO CAR)
    # ------------------------------------------------------------------

    def __render_oncoming_car(self):
        oc = self.__oncoming
        if oc is None:
            return
        w = self.__w
        ox = oc['x']
        body_t = oc['body_col']
        body_hi_t = oc['body_hi']
        base_y = self.__road_top + (1 if not self.__small else 0)
        car_len = 6 if not self.__small else 4

        hl_x = ox - 0.5
        cone_len = 13.0 if not self.__small else 7.0
        x_start = max(0, int(math.floor(hl_x - cone_len)))
        x_end = min(w, int(math.ceil(hl_x + 1.0)))
        if x_end > x_start:
            dx = np.float32(hl_x) - self.__col_f32[x_start:x_end]
            valid = (dx >= _F0) & (dx <= np.float32(cone_len))
            frac = dx * np.float32(1.0 / cone_len)
            np.maximum(frac, _F0, out=frac)
            np.minimum(frac, _F1, out=frac)
            atten = np.where(valid, ((_F1 - frac) ** np.float32(1.65)) * np.float32(0.72), _F0)
            beam_slice = atten[:, np.newaxis] * _C_ONCOMING_BEAM
            canvas = self.__canvas
            ry0 = max(0, base_y - 1)
            ry1 = min(self.__road_bot + 1, base_y + 2)
            for ry in range(ry0, ry1):
                if ry == base_y:
                    canvas[ry, x_start:x_end] += beam_slice
                else:
                    canvas[ry, x_start:x_end] += beam_slice * np.float32(0.45)

        ix = int(round(ox))
        self.__blend_hline(ix, ix + car_len, base_y, body_t, 0.96)
        if base_y - 1 >= 0:
            self.__blend_px(ix + 1, base_y - 1, _T_ONCOMING_WIN, 0.92)
            if car_len > 3:
                self.__blend_hline(ix + 2, ix + car_len - 1, base_y - 1, body_hi_t, 0.92)

        h = self.__h
        by_f = float(base_y)
        self.__add_subpixel(ox - 0.1, by_f, 255.0, 252.0, 238.0, h)
        self.__add_subpixel(ox + float(car_len - 1), by_f, 255.0, 32.0, 46.0, h)
        self.__add_subpixel(ox + float(car_len), by_f, 110.0, 14.0, 22.0, h)

    # ------------------------------------------------------------------
    # RENDER PASS 7: EXHAUST, VOLUMETRIC HEADLIGHT CONE & HERO VEHICLE
    # ------------------------------------------------------------------

    def __render_exhaust(self):
        if not self.__exhaust:
            return
        h = self.__h
        add_sp = self.__add_subpixel
        for puff in self.__exhaust:
            u = puff[4] / puff[5]
            fade = (1.0 - u) * 0.36
            add_sp(
                puff[0],
                puff[1],
                (175.0 - 75.0 * u) * fade,
                (95.0 + 35.0 * u) * fade,
                (115.0 + 45.0 * u) * fade,
                h,
            )

    def __render_headlight_cone(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        """Sweeping sculpted volumetric twin headlight cone across the dark asphalt (17-step bob LUT!)."""
        box = self.__hl_box
        if box is None:
            return
        x0, x1, y0, y1 = box
        bob_off = self.__car_bob * 0.55
        b_idx = int((bob_off + 0.18) * (16.0 / 0.36) + 0.5)
        if b_idx < 0:
            b_idx = 0
        elif b_idx > 16:
            b_idx = 16
        if u <= 0.0001:
            self.__canvas[y0:y1, x0:x1] += ba['hl_stamps'][b_idx]
        else:
            power = np.float32(ba['headlight_power'] * (1.0 - u) + bb['headlight_power'] * u)
            b3 = self.__hl_b3
            np.multiply(self.__hl_raw_lut[b_idx], power, out=b3)
            np.minimum(b3, np.float32(0.85), out=b3)
            self.__canvas[y0:y1, x0:x1] += b3 * _C_WARM_GOLD

    def __streetlamp_roof_gleam(self) -> tuple[float, float, float]:
        """Compute overhead streetlamp color kissing the hero car's roof as it passes under."""
        if not self.__has_roof_lamps:
            return (0.0, 0.0, 0.0)
        p_cam = self.__world_dist * 0.72
        car_mid = self.__car_x + (5.0 if not self.__small else 3.0)
        gr = gg = gb = 0.0
        exp = math.exp
        inv_s2 = 1.0 / (4.2 * 4.2)
        for prop in self.__props:
            kind = prop['kind']
            if kind == 'streetlamp' or kind == 'bridge_lamp':
                lx = (prop['x'] - p_cam) + (2.0 if kind == 'streetlamp' else 0.0)
                dist = abs(lx - car_mid)
                if dist < 9.0:
                    wgt = exp(-(dist * dist) * inv_s2) * 0.55
                    cr, cg, cb = prop['col_a_t']
                    gr += cr * wgt
                    gg += cg * wgt
                    gb += cb * wgt
        return (gr, gg, gb)

    def __render_hero_vehicle(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        """Render iconic crisp pixel-art Retro Sports Coupe or Vintage Camper Van via pre-baked stamps."""
        x0 = int(round(self.__car_x))
        wy = self.__road_bot
        gr, gg, gb = self.__streetlamp_roof_gleam()
        susp_glow = 1.0 + 0.08 * math.sin(self.__time * 10.5)
        spin_idx = 1 if math.sin(self.__wheel_phase * 2.6) > 0.0 else 0

        bx0, bx1, by0, by1 = self.__hero_box
        s_rgb, s_inva = self.__hero_stamps[spin_idx]
        sl = self.__canvas[by0:by1, bx0:bx1]
        sl *= s_inva
        sl += s_rgb

        blend_px = self.__blend_px
        h = self.__h

        if self.__small:
            body = _T_SM_COUPE if self.__vehicle_style == 'coupe' else _T_SM_VAN
            s128 = 1.28 * susp_glow
            hi = (
                min(255.0, body[0] * s128 + gr * 0.6),
                min(255.0, body[1] * s128 + gg * 0.6),
                min(255.0, body[2] * s128 + gb * 0.6),
            )
            blend_px(x0 + 2, wy - 2, hi, 0.98)
            self.__add_subpixel(float(x0 - 1), float(wy - 1), 135.0, 14.0, 24.0, h)
            return

        by = wy - 1
        if self.__vehicle_style == 'coupe':
            body_hi = _T_COUPE_P0_HI if self.__vehicle_palette == 0 else _T_COUPE_P1_HI
            roof_c = (
                min(255.0, body_hi[0] * susp_glow + gr * 0.85),
                min(255.0, body_hi[1] * susp_glow + gg * 0.85),
                min(255.0, body_hi[2] * susp_glow + gb * 0.85),
            )
            s92 = 0.92 * susp_glow
            hood_c = (
                min(255.0, body_hi[0] * s92 + gr * 0.75),
                min(255.0, body_hi[1] * s92 + gg * 0.75),
                min(255.0, body_hi[2] * s92 + gb * 0.75),
            )
            blend_px(x0 + 7, wy - 2, hood_c, 1.0)
            ry = wy - 3
            if ry >= 0:
                blend_px(x0 + 4, ry, roof_c, 1.0)
                blend_px(x0 + 5, ry, roof_c, 1.0)
            tbox = self.__hero_tail_box
            if tbox is not None:
                tx0, tx1, ty0, ty1 = tbox
                self.__canvas[ty0:ty1, tx0:tx1] += self.__hero_tail_stamp
            self.__add_subpixel(float(x0 + 10.3), float(by), 255.0, 246.0, 200.0, h)
        else:
            cream_c = (
                min(255.0, 244.0 * susp_glow + gr * 0.75),
                min(255.0, 234.0 * susp_glow + gg * 0.75),
                min(255.0, 208.0 * susp_glow + gb * 0.75),
            )
            cream88 = _scale_t(cream_c, 0.88)
            my = wy - 2
            blend_px(x0 + 8, my, cream_c, 1.0)
            blend_px(x0 + 9, my, cream_c, 0.96)
            uy = wy - 3
            blend_px(x0 + 1, uy, cream_c, 0.98)
            blend_px(x0 + 3, uy, cream88, 0.98)
            blend_px(x0 + 5, uy, cream88, 0.98)
            blend_px(x0 + 7, uy, cream_c, 0.98)
            ry = wy - 4
            if ry >= 0:
                self.__blend_hline(x0 + 2, x0 + 8, ry, cream_c, 0.98)
            tbox = self.__hero_tail_box
            if tbox is not None:
                tx0, tx1, ty0, ty1 = tbox
                self.__canvas[ty0:ty1, tx0:tx1] += self.__hero_tail_stamp
            self.__add_subpixel(float(x0 + 9.3), float(by), 255.0, 246.0, 200.0, h)

    # ------------------------------------------------------------------
    # RENDER PASS 8: VOLUMETRIC OVERHEAD STREETLAMP LIGHT CONES
    # ------------------------------------------------------------------

    def __render_streetlamp_beams(self):
        if not self.__has_streetlamps:
            return
        w = self.__w
        p_cam = self.__world_dist * 0.72
        y0 = self.__sl_y0
        y1 = self.__sl_y1
        if y1 <= y0:
            return
        half_w = self.__sl_half_w
        x_off = 2.0 if not self.__small else 1.0
        kernels = self.__sl_kernels
        kw = kernels.shape[2]
        canvas = self.__canvas
        floor = math.floor

        for prop in self.__props:
            if prop['kind'] != 'streetlamp':
                continue
            sx = prop['x'] - p_cam + x_off
            if sx < -10.0 or sx > w + 10.0:
                continue
            sx_i = floor(sx)
            ki = int((sx - sx_i) * 16.0)
            if ki >= 16:
                ki = 15
            ax0 = sx_i - half_w
            ax1 = ax0 + kw
            x0 = 0 if ax0 < 0 else ax0
            x1 = w if ax1 > w else ax1
            if x1 <= x0:
                continue
            canvas[y0:y1, x0:x1] += kernels[ki, :, x0 - ax0:x1 - ax0] * prop['col_a']

    # ------------------------------------------------------------------
    # RENDER PASS 9: LOWER STRIP — WET ASPHALT, OCEAN SEA & SALT MIRROR!
    # ------------------------------------------------------------------

    def __render_lower_strip_and_reflections(
        self,
        ba: dict[str, Any],
        bb: dict[str, Any],
        u: float,
    ):
        w = self.__w
        lower_top = self.__lower_top
        lower_h = self.__lower_h
        now = self.__time
        world_dist = self.__world_dist
        canvas = self.__canvas
        canvas_2d = self.__canvas_2d
        col_f32 = self.__col_f32
        buf2d = self.__lo_buf2d
        unblended = u <= 0.0001

        reflect = ba['reflect'] if unblended else (ba['reflect'] * (1.0 - u) + bb['reflect'] * u)
        water_mode = ba['water_mode'] if unblended else (ba['water_mode'] * (1.0 - u) + bb['water_mode'] * u)
        sea_w = self.__biome_weight('causeway', ba, bb, u)
        salt_w = self.__biome_weight('salt_flats', ba, bb, u)
        city_w = self.__biome_weight('neon_city', ba, bb, u)

        # Horizontal ripple shimmer (round via +0.5 + in-place clamp before intp cast!)
        rip_amp = np.float32(0.45 + 1.15 * water_mode + 0.35 * city_w)
        np.add(self.__lo_x034, np.float32((world_dist * 0.45 * 0.34 - now * 4.4) % _TAU), out=buf2d)
        np.sin(buf2d, out=buf2d)
        buf2d *= rip_amp
        buf2d += self.__col_p05
        np.maximum(buf2d, _F0, out=buf2d)
        np.minimum(buf2d, np.float32(w - 1), out=buf2d)
        sample_x = buf2d.astype(np.intp)

        # Zero-alloc flat gathers directly into canvas lower strip (rows disjoint from source!)
        b3a = self.__lo_b3a
        b3b = canvas[lower_top:lower_top + lower_h]
        b3c = self.__lo_b3c
        np.take(canvas_2d, self.__lo_near_off + sample_x, axis=0, out=b3a)
        np.take(canvas_2d, self.__lo_far_off + sample_x, axis=0, out=b3b)

        # Extract bright emissive lights from road & sky in-place (fused w_em scale!)
        lum = self.__lo_lum
        w_em = 0.28 + 0.20 * city_w
        np.amax(b3a, axis=2, keepdims=True, out=lum)
        lum *= np.float32(w_em / 180.0)
        np.minimum(lum, np.float32(0.72 * w_em), out=lum)

        far_weight = min(0.88, max(0.0, 0.46 + 0.36 * water_mode + 0.36 * salt_w + 0.20 * city_w))
        b3b *= np.float32(far_weight * (0.72 + 0.24 * sea_w))
        np.multiply(b3a, np.float32((1.0 - far_weight * 0.68) * 0.68), out=b3c)
        b3b += b3c

        b3a -= np.float32(64.0)
        np.maximum(b3a, _F0, out=b3a)
        b3a *= lum
        b3b += b3a

        # Subtle wave crest modulation fused with depth attenuation & sea tint
        np.add(self.__lo_x028, np.float32((world_dist * 0.6 * 0.28 - now * 4.8) % _TAU), out=buf2d)
        np.sin(buf2d, out=buf2d)
        if unblended:
            np.multiply(ba['lo_a018'], buf2d[:, :, np.newaxis], out=b3a)
            b3a += ba['lo_a086']
            b3b *= b3a
        else:
            np.multiply(self.__lo_atten_018, buf2d[:, :, np.newaxis], out=b3a)
            b3a += self.__lo_atten_086
            if sea_w > 0.001:
                sea_tint = _C_SEA_TINT * np.float32(sea_w) + _C_ONES3 * np.float32(1.0 - sea_w)
                b3a *= sea_tint * np.float32(reflect)
            else:
                b3a *= np.float32(reflect)
            b3b *= b3a

        # Dry roadside ground base (when unblended & no bridge overlay, fuse lo_g085 + lo_car!)
        np.add(self.__lo_x042, np.float32((world_dist * 1.15 * 0.42) % _TAU), out=buf2d)
        np.sin(buf2d, out=buf2d)
        if unblended and sea_w <= 0.08:
            np.multiply(ba['lo_g015'], buf2d[:, :, np.newaxis], out=b3a)
            b3b += b3a
            b3b += ba['lo_const']
        elif unblended:
            np.multiply(ba['lo_g015'], buf2d[:, :, np.newaxis], out=b3a)
            b3b += b3a
            b3b += ba['lo_g085']
        else:
            lower_col = ba['lower_col'] * np.float32(1.0 - u) + bb['lower_col'] * np.float32(u)
            b3b += (self.__lo_gfade_085 + self.__lo_gfade_015 * buf2d[:, :, np.newaxis]) * (lower_col * np.float32(1.0 - reflect * 0.72))

        # Extra dazzling sunrise golden sun-path dancing across Ocean Causeway sea!
        if sea_w > 0.05:
            np.add(self.__lo_x065, np.float32((world_dist * 0.3 * 0.65 - now * 5.2) % _TAU), out=buf2d)
            np.sin(buf2d, out=buf2d)
            buf2d *= np.float32(0.6)
            buf2d += np.float32(0.45)
            np.maximum(buf2d, _F0, out=buf2d)
            np.minimum(buf2d, _F1, out=buf2d)
            buf2d **= np.float32(1.8)
            if sea_w < 0.999:
                buf2d *= np.float32(sea_w)
            b3b += self.__lo_sea_sun_rgb * buf2d[:, :, np.newaxis]

        # Extra glowing turquoise salt-flat crystalline shimmer + twin-moon mirror reflection!
        if salt_w > 0.05:
            dom = bb if bb['kind'] == 'salt_flats' else ba
            np.add(self.__lo_x055, np.float32((world_dist * 0.5 * 0.55 - now * 3.8) % _TAU), out=buf2d)
            np.sin(buf2d, out=buf2d)
            buf2d *= np.float32(0.32)
            buf2d += np.float32(0.68)
            if salt_w < 0.999:
                buf2d *= np.float32(salt_w)
            b3b += dom['lo_salt_rgb'] * buf2d[:, :, np.newaxis]

        # Causeway dark bridge underside & open piers right at row lower_top!
        if sea_w > 0.08:
            pier_per = 12.0 if not self.__small else 7.0
            pier_w = np.float32(2.2 if not self.__small else 1.4)
            pier_phase = (col_f32 + np.float32((world_dist * 0.95) % pier_per)) % np.float32(pier_per)
            deck_alpha = np.where(
                pier_phase < pier_w,
                np.float32(min(0.96, 0.97 * sea_w)),
                np.float32(min(0.96, 0.55 * sea_w)),
            )[:, np.newaxis]
            b3b[0] *= (_F1 - deck_alpha)
            b3b[0] += _C_BRIDGE_DARK * deck_alpha
            b3b += ba['lo_car'] if unblended else (self.__lo_car_base + self.__lo_car_refl * np.float32(reflect))
        elif not unblended:
            b3b += self.__lo_car_base
            b3b += self.__lo_car_refl * np.float32(reflect)

        # Ultra-fast foreground speed posts zipping past in dry biomes (desert / redwoods)!
        fg_vis = 1.0 - water_mode * 1.4 - city_w * 0.7 - salt_w * 0.9
        if fg_vis > 0.15:
            fg_cam = world_dist * 1.42
            alpha = 0.78 * fg_vis
            y_end = self.__h - 1
            blend_vline = self.__blend_vline
            for fx in self.__fg_posts:
                sx = fx - fg_cam
                if -2.0 <= sx <= w + 1.0:
                    blend_vline(int(round(sx)), lower_top, y_end, _T_FG_POST, alpha)

    # ------------------------------------------------------------------
    # RENDER PASS 10: WEATHER (VECTORIZED RAIN/SNOW/SPORES + FIREFLIES)
    # ------------------------------------------------------------------

    def __headlight_illumination_vec(self, px: np.ndarray, py: np.ndarray, power: float) -> np.ndarray:
        """O(1)-LUT vectorized warm headlight spill factor [0, 1] for in-bounds weather particles."""
        idx = py.astype(np.intp) * self.__w + px.astype(np.intp)
        hl = self.__hl_lut[idx] * np.float32(power)
        if power > 1.0:
            np.minimum(hl, _F1, out=hl)
        return hl

    def __splat_inbounds_vec(self, px: np.ndarray, py: np.ndarray, rgbs: np.ndarray):
        """Branchless vectorized 2x2 bilinear additive splat for coords in [0, w) x [0, h)."""
        w = self.__w
        wm1 = w - 1
        dummy = self.__dummy_idx
        c2d = self.__canvas_2d
        x0 = px.astype(np.intp)
        y0 = py.astype(np.intp)
        fx = px - x0
        fy = py - y0
        wx0 = _F1 - fx
        wy0 = _F1 - fy
        row0 = y0 * w
        i00 = row0 + x0
        in_x1 = x0 < wm1
        c2d[i00] += rgbs * (wx0 * wy0)[:, np.newaxis]
        c2d[np.where(in_x1, i00 + 1, dummy)] += rgbs * (fx * wy0)[:, np.newaxis]
        i01 = i00 + w  # y0 == h-1 safely lands in dummy row h!
        c2d[i01] += rgbs * (wx0 * fy)[:, np.newaxis]
        c2d[np.where(in_x1, i01 + 1, dummy)] += rgbs * (fx * fy)[:, np.newaxis]

    def __splat_general_vec(self, px: np.ndarray, py: np.ndarray, rgbs: np.ndarray):
        """Branchless vectorized 2x2 bilinear additive splat for arbitrary float coords."""
        w = self.__w
        h = self.__h
        wm1 = w - 1
        hm1 = h - 1
        dummy = self.__dummy_idx
        c2d = self.__canvas_2d
        x0 = np.floor(px).astype(np.intp)
        y0 = np.floor(py).astype(np.intp)
        fx = px - x0
        fy = py - y0
        wx0 = _F1 - fx
        wy0 = _F1 - fy
        vx0 = (x0 >= 0) & (x0 < w)
        vx1 = (x0 >= -1) & (x0 < wm1)
        vy0 = (y0 >= 0) & (y0 < h)
        vy1 = (y0 >= -1) & (y0 < hm1)
        r0 = y0 * w
        r1 = r0 + w
        c2d[np.where(vx0 & vy0, r0 + x0, dummy)] += rgbs * (wx0 * wy0)[:, np.newaxis]
        c2d[np.where(vx1 & vy0, r0 + x0 + 1, dummy)] += rgbs * (fx * wy0)[:, np.newaxis]
        c2d[np.where(vx0 & vy1, r1 + x0, dummy)] += rgbs * (wx0 * fy)[:, np.newaxis]
        c2d[np.where(vx1 & vy1, r1 + x0 + 1, dummy)] += rgbs * (fx * fy)[:, np.newaxis]

    def __render_weather_and_ambients(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        w = self.__w
        h = self.__h
        w_m1 = w - 1
        h_m1 = h - 1
        now = self.__time
        hl_power = ba['headlight_power'] * (1.0 - u) + bb['headlight_power'] * u
        px = self.__part_x
        py = self.__part_y

        # 1. Crisp Diagonal Silver-Blue Rain Streaks (vectorized head+tail 72-element splat!)
        rain_w = self.__weather_weight('rain', ba, bb, u)
        if rain_w > 0.04:
            hl = self.__headlight_illumination_vec(px, py, hl_power)
            bright = (np.float32(0.58) + np.float32(0.72) * hl) * np.float32(rain_w)
            rgbs = (_C_RAIN_BASE + hl[:, np.newaxis] * _C_RAIN_HL) * bright[:, np.newaxis]
            n = px.shape[0]
            x2 = self.__rain_x2
            y2 = self.__rain_y2
            r2 = self.__rain_rgb2
            x2[:n] = px
            x2[n:] = px + np.float32(0.85)
            y2[:n] = py
            y2[n:] = py - np.float32(1.35)
            r2[:n] = rgbs
            r2[n:] = rgbs * np.float32(0.56)
            self.__splat_general_vec(x2, y2, r2)

        # 2. Gentle Falling Snowflakes sparkling inside the car's headlights!
        snow_w = self.__weather_weight('snow', ba, bb, u)
        if snow_w > 0.04:
            hl = self.__headlight_illumination_vec(px, py, hl_power)
            tw = np.float32(0.74) + np.float32(0.26) * np.sin(self.__part_phase + np.float32((now * 5.2) % _TAU))
            bright = (np.float32(0.68) + np.float32(0.55) * hl) * tw * np.float32(snow_w)
            rgbs = (_C_SNOW_BASE + hl[:, np.newaxis] * _C_SNOW_HL) * bright[:, np.newaxis]
            self.__splat_inbounds_vec(px, py, rgbs)

        # 3. Drifting Bioluminescent Alien Spores
        spore_w = self.__weather_weight('spores', ba, bb, u)
        if spore_w > 0.04:
            dom = bb if bb['weather'] == 'spores' else ba
            base_rgbs = dom['spore_rgb']
            if base_rgbs is None:
                base_rgbs = np.where(self.__part_is_a[:, np.newaxis], dom['accent_a'], dom['accent_b']).astype(np.float32)
                dom['spore_rgb'] = base_rgbs
            sv = np.sin(self.__part_phase + np.float32((now * 3.4) % _TAU))
            np.maximum(sv, _F0, out=sv)
            b_mul = (np.float32(0.50) + np.float32(0.50) * (sv * np.sqrt(sv))) * np.float32(spore_w * 0.96)
            self.__splat_inbounds_vec(px, py, base_rgbs * b_mul[:, np.newaxis])

        # 4. Glowing Coastal Redwood Fireflies with soft luminous halos (inlined single-y mv splat!)
        ff_w = self.__weather_weight('fireflies', ba, bb, u)
        if ff_w > 0.04:
            sin = math.sin
            floor = math.floor
            mv = self.__canvas_mv
            stride = self.__row_stride
            for ff in self.__fireflies:
                sv = sin(now * ff[5] + ff[4])
                b_mul = (0.22 + 0.78 * (sv ** 1.8 if sv > 0.0 else 0.0)) * ff_w
                fx, fy = ff[0], ff[1]
                y0 = int(fy)
                fy_f = fy - y0
                wy0 = 1.0 - fy_f
                row0 = y0 * stride
                has_y1 = y0 < h_m1
                row1 = row0 + stride

                # Center bright core (fx in [0, w))
                cr, cg, cb = 212.0 * b_mul, 255.0 * b_mul, 78.0 * b_mul
                x0 = int(fx)
                fxf = fx - x0
                wx0 = 1.0 - fxf
                x3 = x0 * 3
                wt = wx0 * wy0
                if wt > 0.01:
                    i = row0 + x3
                    mv[i] += cr * wt
                    mv[i + 1] += cg * wt
                    mv[i + 2] += cb * wt
                if x0 < w_m1:
                    wt = fxf * wy0
                    if wt > 0.01:
                        i = row0 + x3 + 3
                        mv[i] += cr * wt
                        mv[i + 1] += cg * wt
                        mv[i + 2] += cb * wt
                if has_y1:
                    wt = wx0 * fy_f
                    if wt > 0.01:
                        i = row1 + x3
                        mv[i] += cr * wt
                        mv[i + 1] += cg * wt
                        mv[i + 2] += cb * wt
                    if x0 < w_m1:
                        wt = fxf * fy_f
                        if wt > 0.01:
                            i = row1 + x3 + 3
                            mv[i] += cr * wt
                            mv[i + 1] += cg * wt
                            mv[i + 2] += cb * wt

                # Left & right soft halo wings sharing the exact same y0/row0/row1/wy0/fy_f!
                hr, hg, hb = 68.0 * b_mul, 92.0 * b_mul, 24.0 * b_mul
                for hx in (fx + 0.8, fx - 0.8):
                    hx0 = floor(hx)
                    fxf = hx - hx0
                    wx0 = 1.0 - fxf
                    if 0 <= hx0 < w:
                        hx3 = hx0 * 3
                        wt = wx0 * wy0
                        if wt > 0.01:
                            i = row0 + hx3
                            mv[i] += hr * wt
                            mv[i + 1] += hg * wt
                            mv[i + 2] += hb * wt
                        if has_y1:
                            wt = wx0 * fy_f
                            if wt > 0.01:
                                i = row1 + hx3
                                mv[i] += hr * wt
                                mv[i + 1] += hg * wt
                                mv[i + 2] += hb * wt
                    hx1 = hx0 + 1
                    if 0 <= hx1 < w:
                        hx3 = hx1 * 3
                        wt = fxf * wy0
                        if wt > 0.01:
                            i = row0 + hx3
                            mv[i] += hr * wt
                            mv[i + 1] += hg * wt
                            mv[i + 2] += hb * wt
                        if has_y1:
                            wt = fxf * fy_f
                            if wt > 0.01:
                                i = row1 + hx3
                                mv[i] += hr * wt
                                mv[i + 1] += hg * wt
                                mv[i + 2] += hb * wt

        # 5. Flying Dawn Seabirds (Ocean Causeway)
        bird_w = self.__weather_weight('birds', ba, bb, u)
        if bird_w > 0.05:
            sky_h = self.__sky_h
            a1 = 0.88 * bird_w
            a2 = 0.82 * bird_w
            blend_px = self.__blend_px
            sin = math.sin
            for bd in self.__birds:
                bx = int(round(bd[0]))
                by = int(round(bd[1]))
                if 1 <= bx < w_m1 and 1 <= by < sky_h - 1:
                    flap = -1 if sin(bd[3]) > 0.0 else 0
                    blend_px(bx, by, _T_BIRD, a1)
                    blend_px(bx - 1, by + flap, _T_BIRD, a2)
                    blend_px(bx + 1, by + flap, _T_BIRD, a2)

    # ------------------------------------------------------------------
    # ZERO-COPY MEMORYVIEW COMPOSITING & CACHED GLOW HELPERS
    # ------------------------------------------------------------------

    def __blend_px(self, x: int, y: int, rgb: tuple[float, float, float], alpha: float):
        if alpha <= 0.01 or x < 0 or x >= self.__w or y < 0 or y >= self.__h:
            return
        mv = self.__canvas_mv
        idx = y * self.__row_stride + x * 3
        r, g, b = rgb
        if alpha >= 0.995:
            mv[idx] = r
            mv[idx + 1] = g
            mv[idx + 2] = b
        else:
            inv = 1.0 - alpha
            mv[idx] = mv[idx] * inv + r * alpha
            mv[idx + 1] = mv[idx + 1] * inv + g * alpha
            mv[idx + 2] = mv[idx + 2] * inv + b * alpha

    def __blend_vline(
        self,
        x: int,
        y0: int,
        y1_incl: int,
        rgb: tuple[float, float, float],
        alpha: float,
    ):
        if alpha <= 0.01 or x < 0 or x >= self.__w:
            return
        if y0 < 0:
            y0 = 0
        if y1_incl >= self.__h:
            y1_incl = self.__h - 1
        if y1_incl < y0:
            return
        mv = self.__canvas_mv
        stride = self.__row_stride
        idx = y0 * stride + x * 3
        end_idx = y1_incl * stride + x * 3
        r, g, b = rgb
        if alpha >= 0.995:
            while idx <= end_idx:
                mv[idx] = r
                mv[idx + 1] = g
                mv[idx + 2] = b
                idx += stride
        else:
            inv = 1.0 - alpha
            ra, ga, ba = r * alpha, g * alpha, b * alpha
            while idx <= end_idx:
                mv[idx] = mv[idx] * inv + ra
                mv[idx + 1] = mv[idx + 1] * inv + ga
                mv[idx + 2] = mv[idx + 2] * inv + ba
                idx += stride

    def __blend_hline(
        self,
        x0: int,
        x1_excl: int,
        y: int,
        rgb: tuple[float, float, float],
        alpha: float,
    ):
        if alpha <= 0.01 or y < 0 or y >= self.__h:
            return
        if x0 < 0:
            x0 = 0
        if x1_excl > self.__w:
            x1_excl = self.__w
        if x1_excl <= x0:
            return
        mv = self.__canvas_mv
        row = y * self.__row_stride
        idx = row + x0 * 3
        end_idx = row + x1_excl * 3
        r, g, b = rgb
        if alpha >= 0.995:
            while idx < end_idx:
                mv[idx] = r
                mv[idx + 1] = g
                mv[idx + 2] = b
                idx += 3
        else:
            inv = 1.0 - alpha
            ra, ga, ba = r * alpha, g * alpha, b * alpha
            while idx < end_idx:
                mv[idx] = mv[idx] * inv + ra
                mv[idx + 1] = mv[idx + 1] * inv + ga
                mv[idx + 2] = mv[idx + 2] * inv + ba
                idx += 3

    def __add_subpixel(
        self,
        x: float,
        y: float,
        r: float,
        g: float,
        b: float,
        max_y: int,
    ):
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        w = self.__w
        mv = self.__canvas_mv
        stride = self.__row_stride
        wy0 = 1.0 - fy
        wx0 = 1.0 - fx
        if 0 <= y0 < max_y:
            row = y0 * stride
            if 0 <= x0 < w:
                wt = wx0 * wy0
                if wt > 0.01:
                    idx = row + x0 * 3
                    mv[idx] += r * wt
                    mv[idx + 1] += g * wt
                    mv[idx + 2] += b * wt
            x1 = x0 + 1
            if 0 <= x1 < w:
                wt = fx * wy0
                if wt > 0.01:
                    idx = row + x1 * 3
                    mv[idx] += r * wt
                    mv[idx + 1] += g * wt
                    mv[idx + 2] += b * wt
        y1 = y0 + 1
        if 0 <= y1 < max_y:
            row = y1 * stride
            if 0 <= x0 < w:
                wt = wx0 * fy
                if wt > 0.01:
                    idx = row + x0 * 3
                    mv[idx] += r * wt
                    mv[idx + 1] += g * wt
                    mv[idx + 2] += b * wt
            x1 = x0 + 1
            if 0 <= x1 < w:
                wt = fx * fy
                if wt > 0.01:
                    idx = row + x1 * 3
                    mv[idx] += r * wt
                    mv[idx + 1] += g * wt
                    mv[idx + 2] += b * wt

    def __get_glow_kernel(
        self,
        radius: float,
        fx_q: float,
        fy_q: float,
    ) -> tuple[np.ndarray, int, int, int, int]:
        key = (radius, fx_q, fy_q)
        cached = self.__glow_cache.get(key)
        if cached is not None:
            return cached
        kx0 = math.floor(fx_q - radius)
        kx1 = math.ceil(fx_q + radius) + 1
        ky0 = math.floor(fy_q - radius)
        ky1 = math.ceil(fy_q + radius) + 1
        dxs = np.arange(kx0, kx1, dtype=np.float64) - fx_q
        dys = np.arange(ky0, ky1, dtype=np.float64) - fy_q
        inv_s2 = 1.0 / max(0.8, (radius * 0.55) ** 2)
        gx = np.exp(-(dxs * dxs) * inv_s2)
        gy = np.exp(-(dys * dys) * inv_s2)
        kernel = (gy[:, np.newaxis] * gx[np.newaxis, :])[:, :, np.newaxis].astype(np.float32)
        cached = (kernel, kx0, kx1, ky0, ky1)
        self.__glow_cache[key] = cached
        return cached

    @classmethod
    def get_id(cls) -> str:
        return 'road_trip'

    @classmethod
    def get_name(cls) -> str:
        return 'Endless Road Trip'

    @classmethod
    def get_description(cls) -> str:
        return 'Retro drive through endlessly changing landscapes'
