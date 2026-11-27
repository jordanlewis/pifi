import math
import random

import numpy as np

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver


# Material IDs ordered by simulation pass for fast range-checks:
# 0..1: skipped in main physics pass
# 2..13: bottom-to-top pass (solids, granular, liquids, flora)
# 14..17: top-to-bottom pass (buoyant gases & flames)
MAT_EMPTY = 0
MAT_STONE = 1
MAT_OBSIDIAN = 2
MAT_SOIL = 3
MAT_ASH = 4
MAT_SAND = 5
MAT_SNOW = 6
MAT_ICE = 7
MAT_CRYSTAL = 8
MAT_WATER = 9
MAT_LAVA = 10
MAT_SEED = 11
MAT_PLANT = 12
MAT_FLOWER = 13
MAT_STEAM = 14
MAT_CLOUD = 15
MAT_FIRE = 16
MAT_EMBER = 17
_NUM_MATERIALS = 18

# Water `life` bit flags:
# bits 0..1: flow direction (1 = left, 2 = right)
# bit 2 (4): falling / cascading waterfall foam
_WATER_DIR_MASK = 3
_WATER_FOAM_BIT = 4

# Sky palette keyframes across normalized cycle phase [0.0, 1.0):
# (phase, top_rgb, mid_rgb, horizon_rgb, star_vis, sun_vis, moon_vis)
# Horizon is mapped to ~76% screen height so dawn/sunset glow shines right behind cliffs!
_SKY_KEYFRAMES: tuple[
    tuple[float, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float, float, float],
    ...,
] = (
    (0.00, (12.0, 26.0, 76.0), (34.0, 68.0, 128.0), (192.0, 118.0, 82.0), 0.10, 0.85, 0.00),   # Golden Alpine Dawn
    (0.18, (12.0, 48.0, 134.0), (28.0, 96.0, 166.0), (96.0, 152.0, 178.0), 0.00, 1.00, 0.00),  # Crisp Sunlit Day
    (0.42, (24.0, 18.0, 72.0), (94.0, 36.0, 86.0), (206.0, 86.0, 48.0), 0.20, 0.65, 0.10),     # Dramatic Amber Sunset
    (0.62, (4.0, 8.0, 24.0), (10.0, 20.0, 48.0), (22.0, 40.0, 74.0), 1.00, 0.00, 1.00),        # Deep Starry Night
    (0.84, (10.0, 14.0, 48.0), (42.0, 30.0, 86.0), (138.0, 66.0, 86.0), 0.45, 0.15, 0.45),     # Rose Pre-Dawn
    (1.00, (12.0, 26.0, 76.0), (34.0, 68.0, 128.0), (192.0, 118.0, 82.0), 0.10, 0.85, 0.00),   # Wrap to Dawn
)

# Pre-converted float32 sky keyframe tuples (zero per-frame np.array allocations!)
_SKY_KF_P: tuple[float, ...] = tuple(kf[0] for kf in _SKY_KEYFRAMES)
_SKY_KF_TOP: tuple[np.ndarray, ...] = tuple(np.array(kf[1], dtype=np.float32) for kf in _SKY_KEYFRAMES)
_SKY_KF_MID: tuple[np.ndarray, ...] = tuple(np.array(kf[2], dtype=np.float32) for kf in _SKY_KEYFRAMES)
_SKY_KF_HOR: tuple[np.ndarray, ...] = tuple(np.array(kf[3], dtype=np.float32) for kf in _SKY_KEYFRAMES)
_SKY_KF_STAR: tuple[float, ...] = tuple(kf[4] for kf in _SKY_KEYFRAMES)
_SKY_KF_SUN: tuple[float, ...] = tuple(kf[5] for kf in _SKY_KEYFRAMES)
_SKY_KF_MOON: tuple[float, ...] = tuple(kf[6] for kf in _SKY_KEYFRAMES)

# Jewel blossom hues indexed by flower `life & 3`
_FLOWER_COLORS = np.array(
    [
        [255.0, 218.0, 52.0],   # Sunburst gold
        [255.0, 76.0, 108.0],   # Hibiscus coral-crimson
        [244.0, 104.0, 250.0],  # Vivid orchid magenta
        [255.0, 244.0, 208.0],  # Warm blossom cream
    ],
    dtype=np.float32,
)

# Preallocated constant float32 render color vectors (zero per-frame allocations!)
_STORM_TINT = np.array([16.0, 20.0, 36.0], dtype=np.float32)
_SUN_RGB = np.array([255.0, 224.0, 146.0], dtype=np.float32)
_MOON_RGB = np.array([222.0, 236.0, 255.0], dtype=np.float32)
_STONE_RIM_ADD = np.array([18.0, 20.0, 18.0], dtype=np.float32)
_STONE_WET_ADD = np.array([8.0, 26.0, 32.0], dtype=np.float32)
_SOIL_RIM_ADD = np.array([28.0, 68.0, 24.0], dtype=np.float32)
_OBS_VIOLET = np.array([204.0, 68.0, 255.0], dtype=np.float32)
_OBS_HOT_CORE = np.array([248.0, 174.0, 255.0], dtype=np.float32)
_OBS_RIM_ADD = np.array([26.0, 22.0, 44.0], dtype=np.float32)
_WATER_SURF_ADD = np.array([34.0, 58.0, 32.0], dtype=np.float32)
_FOAM_COL = np.array([224.0, 252.0, 255.0], dtype=np.float32)
_LAVA_CRUST = np.array([212.0, 40.0, 12.0], dtype=np.float32)
_LAVA_CORE = np.array([255.0, 220.0, 60.0], dtype=np.float32)
_LAVA_SURF_ADD = np.array([24.0, 30.0, 10.0], dtype=np.float32)
_PLANT_TIP_ADD = np.array([24.0, 36.0, 12.0], dtype=np.float32)
_PLANT_TRUNK_ADD = np.array([28.0, 16.0, 8.0], dtype=np.float32)
_CRYS_AMETHYST = np.array([224.0, 88.0, 255.0], dtype=np.float32)
_CRYS_GLINT = np.array([248.0, 254.0, 255.0], dtype=np.float32)
_FIRE_RED = np.array([218.0, 36.0, 10.0], dtype=np.float32)
_FIRE_ORG = np.array([255.0, 140.0, 22.0], dtype=np.float32)
_FIRE_HOT = np.array([255.0, 246.0, 160.0], dtype=np.float32)
_EMBER_BASE = np.array([255.0, 206.0, 74.0], dtype=np.float32)
_EMBER_ADD = np.array([40.0, 10.0, 0.0], dtype=np.float32)
_CLOUD_STORM_TINT = np.array([54.0, 64.0, 92.0], dtype=np.float32)

# Pre-scaled 1-pixel emissive glow colors (already multiplied by 0.44 spread factor!)
_GLOW_LAVA_44 = np.array([112.0, 42.0, 6.0], dtype=np.float32) * np.float32(0.44)
_GLOW_FIRE_44 = np.array([94.0, 40.0, 8.0], dtype=np.float32) * np.float32(0.44)
_GLOW_EMBER_44 = np.array([62.0, 30.0, 6.0], dtype=np.float32) * np.float32(0.44)
_GLOW_OBS_44 = np.array([64.0, 18.0, 88.0], dtype=np.float32) * np.float32(0.44)
_GLOW_CRYS_CY_44 = np.array([14.0, 52.0, 64.0], dtype=np.float32) * np.float32(0.44)
_GLOW_CRYS_AM_44 = np.array([56.0, 16.0, 68.0], dtype=np.float32) * np.float32(0.44)
_LIGHTNING_FLASH_RGB = np.array([0.78, 0.90, 1.15], dtype=np.float32)
_BOLT_CORE_RGB = np.array([242.0, 250.0, 255.0], dtype=np.float32)
_BOLT_HALO_RGB = np.array([72.0, 168.0, 255.0], dtype=np.float32)

# Fast 18-entry material boolean lookup tables for neighbor visibility checks
_IS_ABOVE_EMPTY_LUT = np.array(
    [m == MAT_EMPTY or m >= MAT_STEAM for m in range(_NUM_MATERIALS)],
    dtype=np.bool_,
)
_IS_ABOVE_OPEN_LUT = np.array(
    [m == MAT_EMPTY or m >= MAT_STEAM or m == MAT_WATER for m in range(_NUM_MATERIALS)],
    dtype=np.bool_,
)
# Stone surface shading state indexed by above_mat: 0=normal, 1=sunlit rim, 2=wet under water
_STONE_STATE_LUT = np.array(
    [1 if (m == MAT_EMPTY or m >= MAT_STEAM) else (2 if m == MAT_WATER else 0) for m in range(_NUM_MATERIALS)],
    dtype=np.intp,
)
# Materials simulated in the Pass-1 awake loop (EMPTY, STONE, OBSIDIAN, ICE, CRYSTAL, PLANT, and gases are handled in C or Pass 2!)
_WAKE_LUT = bytes(
    1 if m in (MAT_SOIL, MAT_ASH, MAT_SAND, MAT_SNOW, MAT_WATER, MAT_LAVA, MAT_SEED, MAT_FLOWER) else 0
    for m in range(_NUM_MATERIALS)
)

# Pre-scaled water colors (0.86 opacity baked in to save a full multiply per frame!)
_WATER_SURF_ADD_86 = _WATER_SURF_ADD * np.float32(0.86)
_FOAM_COL_86 = _FOAM_COL * np.float32(0.86)

# 256-entry life-indexed float32 lookup tables (eliminates per-frame astype/clip/where!)
_LIFE_F32 = np.arange(256, dtype=np.float32)
_STEAM_ALPHA_LUT = np.clip(_LIFE_F32 / np.float32(38.0), 0.18, 0.78)[:, np.newaxis].astype(np.float32)
_STEAM_INV_ALPHA_LUT = (np.float32(1.0) - _STEAM_ALPHA_LUT).astype(np.float32)
_CLOUD_ALPHA_LUT = np.clip(np.float32(0.58) + _LIFE_F32 / np.float32(240.0), 0.58, 0.88)[:, np.newaxis].astype(np.float32)
_CLOUD_INV_ALPHA_LUT = (np.float32(1.0) - _CLOUD_ALPHA_LUT).astype(np.float32)
_FT_LUT = np.clip(_LIFE_F32 / np.float32(26.0), 0.0, 1.0)[:, np.newaxis]
_FIRE_COLOR_LUT = np.where(
    _FT_LUT < np.float32(0.5),
    _FIRE_RED * (np.float32(1.0) - _FT_LUT * np.float32(2.0)) + _FIRE_ORG * (_FT_LUT * np.float32(2.0)),
    _FIRE_ORG * (np.float32(1.0) - (_FT_LUT - np.float32(0.5)) * np.float32(2.0)) + _FIRE_HOT * ((_FT_LUT - np.float32(0.5)) * np.float32(2.0)),
).astype(np.float32)
_ET_LUT = np.clip(_LIFE_F32 / np.float32(24.0), 0.25, 1.0)[:, np.newaxis]
_EMBER_COLOR_LUT = (_EMBER_BASE * _ET_LUT + _EMBER_ADD).astype(np.float32)
_OBS_HEAT_LUT = np.clip(_LIFE_F32 / np.float32(84.0), 0.0, 1.0)[:, np.newaxis].astype(np.float32)
_OBS_INV_HEAT_LUT = (np.float32(1.0) - _OBS_HEAT_LUT).astype(np.float32)
_OBS_GLOW_COL_LUT = (
    _OBS_VIOLET * (np.float32(1.0) - _OBS_HEAT_LUT * np.float32(0.45))
    + _OBS_HOT_CORE * (_OBS_HEAT_LUT * np.float32(0.45))
) * _OBS_HEAT_LUT
_OBS_GLOW44_LUT = (_GLOW_OBS_44 * _OBS_HEAT_LUT).astype(np.float32)


def _build_material_lut() -> np.ndarray:
    """Build (NUM_MATERIALS, 4, 3) float32 RGB base lookup table with per-grain micro-variation."""
    lut = np.zeros((_NUM_MATERIALS, 4, 3), dtype=np.float32)

    # STONE: cool granite / slate / warm mountain cliff tones
    lut[MAT_STONE] = [
        [72.0, 76.0, 90.0],
        [84.0, 86.0, 98.0],
        [62.0, 66.0, 80.0],
        [92.0, 90.0, 100.0],
    ]
    # OBSIDIAN: sleek dark volcanic indigo-glass (cooling glow added dynamically)
    lut[MAT_OBSIDIAN] = [
        [30.0, 22.0, 48.0],
        [40.0, 28.0, 62.0],
        [22.0, 18.0, 38.0],
        [48.0, 36.0, 72.0],
    ]
    # SOIL: rich dark loamy earth
    lut[MAT_SOIL] = [
        [94.0, 58.0, 32.0],
        [108.0, 68.0, 38.0],
        [78.0, 48.0, 26.0],
        [116.0, 74.0, 44.0],
    ]
    # ASH: warm charcoal-silver volcanic/wildfire ash
    lut[MAT_ASH] = [
        [124.0, 118.0, 126.0],
        [102.0, 98.0, 108.0],
        [138.0, 132.0, 138.0],
        [88.0, 86.0, 96.0],
    ]
    # SAND: warm golden / ochre / amber / sun-rose grains
    lut[MAT_SAND] = [
        [244.0, 196.0, 90.0],
        [230.0, 174.0, 74.0],
        [252.0, 214.0, 116.0],
        [222.0, 156.0, 82.0],
    ]
    # SNOW: crisp cool-white / pale frost-blue powder
    lut[MAT_SNOW] = [
        [238.0, 246.0, 255.0],
        [216.0, 234.0, 254.0],
        [250.0, 252.0, 255.0],
        [204.0, 226.0, 250.0],
    ]
    # ICE: luminous translucent glacier cyan-white
    lut[MAT_ICE] = [
        [130.0, 228.0, 255.0],
        [162.0, 240.0, 255.0],
        [104.0, 208.0, 246.0],
        [184.0, 246.0, 255.0],
    ]
    # CRYSTAL: electric cyan-aqua base (amethyst-magenta variants blended via `life`)
    lut[MAT_CRYSTAL] = [
        [62.0, 244.0, 255.0],
        [98.0, 252.0, 255.0],
        [40.0, 214.0, 246.0],
        [142.0, 255.0, 255.0],
    ]
    # WATER: vibrant azure / cerulean / aqua
    lut[MAT_WATER] = [
        [26.0, 148.0, 242.0],
        [36.0, 168.0, 250.0],
        [20.0, 132.0, 226.0],
        [44.0, 182.0, 254.0],
    ]
    # LAVA: incandescent molten magma (pulsing yellow-orange core + crimson crust)
    lut[MAT_LAVA] = [
        [255.0, 132.0, 18.0],
        [255.0, 178.0, 36.0],
        [236.0, 76.0, 14.0],
        [255.0, 206.0, 56.0],
    ]
    # SEED: bright golden-lime germinating pip
    lut[MAT_SEED] = [
        [188.0, 242.0, 74.0],
        [216.0, 246.0, 94.0],
        [164.0, 222.0, 64.0],
        [232.0, 238.0, 112.0],
    ]
    # PLANT: vibrant emerald / jade / forest leaf variations
    lut[MAT_PLANT] = [
        [36.0, 178.0, 66.0],
        [52.0, 204.0, 76.0],
        [26.0, 150.0, 56.0],
        [74.0, 218.0, 86.0],
    ]
    # FLOWER: overridden per-cell by _FLOWER_COLORS
    lut[MAT_FLOWER] = _FLOWER_COLORS
    # STEAM / CLOUD: base mist color (alpha-blended in renderer)
    lut[MAT_STEAM] = [
        [218.0, 230.0, 246.0],
        [232.0, 240.0, 250.0],
        [202.0, 216.0, 236.0],
        [242.0, 246.0, 254.0],
    ]
    lut[MAT_CLOUD] = [
        [228.0, 236.0, 248.0],
        [240.0, 244.0, 252.0],
        [208.0, 218.0, 236.0],
        [248.0, 250.0, 255.0],
    ]
    # FIRE / EMBER: dynamic temperature color applied in renderer
    lut[MAT_FIRE] = [
        [255.0, 168.0, 28.0],
        [255.0, 212.0, 54.0],
        [242.0, 96.0, 18.0],
        [255.0, 238.0, 112.0],
    ]
    lut[MAT_EMBER] = [
        [255.0, 212.0, 76.0],
        [255.0, 152.0, 36.0],
        [255.0, 236.0, 128.0],
        [255.0, 118.0, 24.0],
    ]
    return lut


_MATERIAL_LUT = _build_material_lut()
_LUT_STONE = _MATERIAL_LUT[MAT_STONE]
_LUT_OBSIDIAN = _MATERIAL_LUT[MAT_OBSIDIAN]
_LUT_SOIL = _MATERIAL_LUT[MAT_SOIL]
_LUT_ASH = _MATERIAL_LUT[MAT_ASH]
_LUT_SAND = _MATERIAL_LUT[MAT_SAND]
_LUT_SNOW = _MATERIAL_LUT[MAT_SNOW]
_LUT_ICE = _MATERIAL_LUT[MAT_ICE]
_LUT_CRYSTAL = _MATERIAL_LUT[MAT_CRYSTAL]
_LUT_WATER = _MATERIAL_LUT[MAT_WATER]
_LUT_WATER_86 = (_LUT_WATER * np.float32(0.86)).astype(np.float32)
_LUT_ICE_84 = (_LUT_ICE * np.float32(0.84)).astype(np.float32)
_LUT_SEED = _MATERIAL_LUT[MAT_SEED]
_LUT_PLANT = _MATERIAL_LUT[MAT_PLANT]
_LUT_STEAM = _MATERIAL_LUT[MAT_STEAM]
_LUT_STEAM_84 = (_LUT_STEAM * np.float32(0.84)).astype(np.float32)
_LUT_CLOUD = _MATERIAL_LUT[MAT_CLOUD]

# Precomputed 16-entry soil shading LUT indexed by (moist << 3) | (rim << 2) | var
_LUT_SOIL_SHADED = np.zeros((16, 3), dtype=np.float32)
for _m_bit in (0, 1):
    for _r_bit in (0, 1):
        _base = _LUT_SOIL * (np.float32(0.84) if _m_bit else np.float32(1.0))
        if _r_bit:
            _base = _base * np.float32(0.70) + _SOIL_RIM_ADD
        _s_off = (_m_bit << 3) | (_r_bit << 2)
        _LUT_SOIL_SHADED[_s_off : _s_off + 4] = _base

# Precomputed 12-entry plant shading LUT indexed by (state << 2) | var (0=normal, 1=tip, 2=trunk)
_LUT_PLANT_SHADED = np.zeros((12, 3), dtype=np.float32)
_LUT_PLANT_SHADED[0:4] = _LUT_PLANT
_LUT_PLANT_SHADED[4:8] = _LUT_PLANT + _PLANT_TIP_ADD
_LUT_PLANT_SHADED[8:12] = _LUT_PLANT * np.float32(0.68) + _PLANT_TRUNK_ADD


class SandWorld(Screensaver):
    """
    Sand World — a living 64x32 falling-sand cellular physics terrarium.

    Inspired by Noita and classic falling-sand worlds, every pixel is a physical
    material with per-grain color variation, authentic interactions, and luminous
    glow against an evolving dawn-to-starry-night sky:
    - Hydrologic cycle: alpine waterfalls -> shimmering terraced pools -> rising
      steam -> cohesive drifting clouds -> falling rain -> lush blooming plants & flowers
    - Sand cascades piling at realistic angles of repose & drifting underwater
    - Summer lightning strikes igniting dramatic canopy wildfires with glowing
      embers, quenched by storm rain into fertilizing ash and richer rebirth
    - Volcanic fissures pouring molten lava down basalt steps into the lake, boiling
      up billowing steam plumes and forging glowing violet-cooling obsidian terraces
    - Winter snowfall & delicate lake frost that gently thaws back into meltwater
    - Faceted glowing cyan & amethyst crystal spires sprouting along rock ledges
    - Periodic tectonic shifts reshaping the world into fresh terraced landscapes
    """

    _EPOCH_ORDER: tuple[str, ...] = (
        'bloom',
        'sandstorm',
        'wildfire',
        'volcano',
        'winter',
        'crystal',
    )

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__event_rate = 1.0
        self.__time = 0.0
        self.__tick_num = 0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__size = w * h

        cfg_tick_sleep = Config.get('screensavers.configs.sand_world.tick_sleep', 0.033)
        tick_sleep = self.get_tick_sleep()
        if tick_sleep and tick_sleep > 0:
            dt_val = float(tick_sleep)
        elif cfg_tick_sleep is not None and float(cfg_tick_sleep) > 0:
            dt_val = float(cfg_tick_sleep)
        else:
            dt_val = 0.033
        self.__dt = max(0.005, min(0.1, dt_val))

        raw_rate = Config.get('screensavers.configs.sand_world.event_rate', 1.0)
        self.__event_rate = max(0.1, float(raw_rate) if raw_rate is not None else 1.0)

        self.__time = 0.0
        self.__tick_num = 0
        self.__sky_cycle_duration = 104.0
        self.__sky_phase = 0.02  # Start in warm Golden Alpine Dawn -> bright Sunlit Day

        # Zero-copy bytearray cellular buffers + NumPy views for blazing-fast rendering
        self.__mat = bytearray(self.__size)
        self.__var = bytearray(self.__size)
        self.__life = bytearray(self.__size)
        self.__updated = bytearray(self.__size)
        self.__awake = bytearray(self.__size)
        self.__awake_row = bytearray(h)
        self.__zero_bytes = bytes(self.__size)
        self.__stamp = 1

        self.__mat_view = np.frombuffer(self.__mat, dtype=np.uint8).reshape((h, w))
        self.__var_view = np.frombuffer(self.__var, dtype=np.uint8).reshape((h, w))
        self.__life_view = np.frombuffer(self.__life, dtype=np.uint8).reshape((h, w))
        self.__mat_1d = self.__mat_view.ravel()
        self.__var_1d = self.__var_view.ravel()
        self.__life_1d = self.__life_view.ravel()

        # Fast vectorized RNG seeded from Python random for deterministic reproducibility
        self.__np_rng = np.random.default_rng(random.getrandbits(64))

        # Reusable float32 render & glow buffers (always mutated in-place!)
        self.__canvas = np.zeros((h, w, 3), dtype=np.float32)
        self.__canvas_1d = self.__canvas.reshape((self.__size, 3))
        self.__sky_cache = np.zeros((h, w, 3), dtype=np.float32)
        self.__sky_cache_dirty = True
        self.__cached_sky_phase = -1.0
        self.__cached_storm = -1.0
        self.__cached_hor_c = _SKY_KF_HOR[0]
        self.__cached_star_vis = 0.0
        self.__glow = np.zeros((h, w, 3), dtype=np.float32)
        self.__glow_1d = self.__glow.reshape((self.__size, 3))
        self.__sky_rows = np.zeros((h, 3), dtype=np.float32)
        self.__above_1d = np.zeros(self.__size, dtype=np.uint8)
        self.__below_1d = np.full(self.__size, MAT_STONE, dtype=np.uint8)

        # Map horizon gradient to ~76% of height so warm dawn/sunset glows cleanly behind cliffs!
        horizon_row = max(1.0, float(h - 1) * 0.76)
        self.__y_frac = np.clip(np.arange(h, dtype=np.float32) / horizon_row, 0.0, 1.0)
        self.__sky_mid_idx = int(np.searchsorted(self.__y_frac, 0.5))
        self.__sky_u_up = np.clip(self.__y_frac[: self.__sky_mid_idx] * 2.0, 0.0, 1.0)[:, np.newaxis].astype(np.float32)
        self.__sky_inv_up = (1.0 - self.__sky_u_up).astype(np.float32)
        self.__sky_u_lo = np.clip((self.__y_frac[self.__sky_mid_idx :] - 0.5) * 2.0, 0.0, 1.0)[:, np.newaxis].astype(np.float32)
        self.__sky_inv_lo = (1.0 - self.__sky_u_lo).astype(np.float32)

        self.__gx_1d = np.arange(w, dtype=np.float32)
        self.__gy_1d = np.arange(h, dtype=np.float32)
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.__col_x_1d = np.tile(np.arange(w, dtype=np.int32), h)

        # Precomputed celestial halo parameters
        self.__sun_r_halo = max(3.0, min(w, h) * 0.16)
        self.__sun_inv_r2 = np.float32(-1.0 / (self.__sun_r_halo * self.__sun_r_halo))
        self.__sun_core_r = np.float32(1.50 if h >= 24 else 1.12)
        self.__moon_r = max(2.2, min(w, h) * 0.11)
        self.__moon_inv_r2 = np.float32(-1.0 / (self.__moon_r * self.__moon_r * 2.4))

        # Precomputed per-pixel spatial phase fields (eliminates full-frame trig every tick!)
        self.__water_phase_1d = (self.__gx * 0.55 + self.__gy * 0.85).astype(np.float32).ravel()
        self.__foam_phase_1d = (self.__gy * 1.9 + self.__gx * 0.7).astype(np.float32).ravel()
        self.__lava_phase_1d = (self.__gx * 0.8 + self.__gy * 0.6).astype(np.float32).ravel()
        self.__crys_phase_1d = (self.__gx * 1.7 + self.__gy * 2.3).astype(np.float32).ravel()

        # Precomputed sedimentary stone strata shading (subtle tactile rock texture)
        strata = 0.90 + 0.14 * np.sin(self.__gy * 0.95 + np.sin(self.__gx * 0.22) * 1.1)
        self.__strata_1d = strata.astype(np.float32).reshape((self.__size, 1))

        # Cached static stone geometry for O(surface) stone rendering
        self.__stone_dirty = True
        self.__stone_idx = np.empty(0, dtype=np.intp)
        self.__stone_base_rgb = np.empty((0, 3), dtype=np.float32)
        self.__stone_surf_idx = np.empty(0, dtype=np.intp)
        self.__stone_surf_variants = np.empty((3, 0, 3), dtype=np.float32)
        self.__stone_surf_arange = np.empty(0, dtype=np.intp)

        # Carefully calibrated ecological capacity budgets (prevents basin flooding or mud!)
        self.__cloud_ceiling = max(2, min(5, int(round(h * 0.15))))
        self.__cloud_rows = min(h, self.__cloud_ceiling + 2)
        self.__cloud_slice_end = self.__cloud_rows * w
        self.__cloud_nb = np.zeros((self.__cloud_rows, w), dtype=np.bool_)
        self.__plant_y0 = self.__cloud_ceiling + 3
        self.__plant_can_up = np.zeros((max(1, h - self.__plant_y0), w), dtype=np.bool_)
        self.__lake_crest_y = max(4, int(round(h * 0.69)))  # ~y=22 on H=32 (keeps garden dry!)
        self.__target_water = max(26, int(round(self.__size * 0.068)))   # ~140 on 64x32
        self.__max_water = max(38, int(round(self.__size * 0.088)))      # ~180 on 64x32
        self.__max_clouds = max(12, int(round(self.__size * 0.032)))     # ~65 on 64x32
        self.__max_crystals = max(18, int(round(self.__size * 0.030)))   # ~60 on 64x32
        self.__max_sand = max(30, int(round(self.__size * 0.075)))       # ~154 on 64x32
        self.__max_snow = max(22, int(round(self.__size * 0.055)))       # ~112 on 64x32

        # Ambient background starfield (vectorized flat arrays, unique pixels)
        n_stars = max(10, int(w * h / 68))
        star_idxs: list[int] = []
        star_base_tints: list[tuple[float, float, float]] = []
        star_phases: list[float] = []
        star_spds: list[float] = []
        seen_stars: set[int] = set()
        max_sy = max(1, int(h * 0.66))
        for _ in range(n_stars):
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max_sy)
            s_flat = sy * w + sx
            if s_flat in seen_stars:
                continue
            seen_stars.add(s_flat)
            tint = random.choice([
                (230.0, 240.0, 255.0),
                (255.0, 242.0, 214.0),
                (192.0, 224.0, 255.0),
                (255.0, 218.0, 232.0),
            ])
            base_b = random.uniform(0.32, 0.88)
            star_idxs.append(s_flat)
            star_base_tints.append((tint[0] * base_b, tint[1] * base_b, tint[2] * base_b))
            star_phases.append(random.uniform(0.0, 2.0 * math.pi))
            star_spds.append(random.uniform(1.3, 3.2))
        self.__star_idx = np.array(star_idxs, dtype=np.intp)
        self.__star_base_tint = np.array(star_base_tints, dtype=np.float32)
        self.__star_phase = np.array(star_phases, dtype=np.float32)
        self.__star_spd = np.array(star_spds, dtype=np.float32)

        # Geological layout & Nature Director state
        self.__layout_index = 0
        self.__epoch_cursor = 0
        self.__epoch_queue: list[str] = list(self._EPOCH_ORDER)
        self.__epoch = 'bloom'
        self.__epoch_elapsed = 0.0
        self.__epoch_duration = 13.0 / self.__event_rate
        self.__world_age = 0.0
        self.__tectonic_period = 92.0
        self.__tectonic_timer = 0.0
        self.__tectonic_phase = 0  # 0=normal, 1=eroding out, 2=settling in

        # Dynamic feature coordinates populated by landscape builder
        self.__spring_sources: list[tuple[int, int]] = []
        self.__lava_vents: list[tuple[int, int]] = []
        self.__sand_nozzle_x = float(w) * 0.5
        self.__sand_nozzle_vx = 6.0 * (w / 64.0)

        # Storm / Lightning / Wildfire choreography state
        self.__storm_darkness = 0.0
        self.__lightning_alpha = 0.0
        self.__lightning_pts: list[tuple[int, int]] = []
        self.__lightning_strikes_left = 0
        self.__next_lightning_t = 0.0
        self.__wildfire_rain_started = False

        # Volcanic / Crystal choreography state
        self.__lava_budget = 0
        self.__crystal_phase = 0

        # Cached material counts updated once per tick (and kept live by __set_cell)
        self.__counts: list[int] = [0] * _NUM_MATERIALS
        self.__counts[MAT_EMPTY] = self.__size

        # Build the iconic initial landscape (Layout 0: Emerald Waterfall & Volcanic Cove)
        self.__build_landscape(0)
        for _ in range(18):
            self.__step_physics()

    # ------------------------------------------------------------------
    # SCULPTED PROCEDURAL LANDSCAPES (4 DISTINCT GEOLOGICAL BIOMES)
    # ------------------------------------------------------------------

    def __wake_cell(self, x: int, y: int):
        w = self.__w
        h = self.__h
        mat = self.__mat
        awake = self.__awake
        awake_row = self.__awake_row
        wake_lut = _WAKE_LUT
        y0 = y - 1 if y > 0 else 0
        y1 = y + 1 if y < h - 1 else h - 1
        x0 = x - 1 if x > 0 else 0
        x1 = x + 1 if x < w - 1 else w - 1
        for wy in range(y0, y1 + 1):
            wr = wy * w
            any_w = 0
            for wx in range(x0, x1 + 1):
                ni = wr + wx
                wk = wake_lut[mat[ni]]
                if wk:
                    awake[ni] = 1
                    any_w = 1
            if any_w:
                awake_row[wy] = 1

    def __set_cell(self, x: int, y: int, mat: int, life: int = 0, var: int | None = None):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            idx = y * self.__w + x
            old = self.__mat[idx]
            if old != mat:
                self.__counts[old] -= 1
                self.__counts[mat] += 1
                if old == MAT_STONE or mat == MAT_STONE:
                    self.__stone_dirty = True
            self.__mat[idx] = mat
            self.__life[idx] = life & 255
            self.__var[idx] = random.randint(0, 3) if var is None else (var & 3)
            self.__wake_cell(x, y)

    def __fill_column_stone(self, x: int, y_top: int, y_bot: int | None = None):
        h = self.__h
        end_y = h if y_bot is None else min(h, y_bot)
        start_y = max(0, y_top)
        for y in range(start_y, end_y):
            self.__set_cell(x, y, MAT_STONE)

    def __spawn_cloud_puff(self, cx: int, cy: int, span: int, moisture: int):
        """Place a cohesive sculpted pixel-art cloud puff (rounded dome + flat belly)."""
        w = self.__w
        mat = self.__mat
        half = max(1, span // 2)
        for dx in range(-half, half + 1):
            nx = (cx + dx) % w
            if 0 <= cy < self.__h and mat[cy * w + nx] == MAT_EMPTY:
                self.__set_cell(nx, cy, MAT_CLOUD, life=moisture)
            if cy > 0 and abs(dx) < half and mat[(cy - 1) * w + nx] == MAT_EMPTY:
                if abs(dx) <= max(0, half - 1):
                    self.__set_cell(nx, cy - 1, MAT_CLOUD, life=max(20, moisture - 10))

    def __seed_lush_flora(self, x_start: int, x_end: int, density: float = 0.60, tall_scale: float = 1.0):
        """Grow pre-sculpted organic pixel trees, vines, and jewel blossoms atop soil surfaces."""
        w, h = self.__w, self.__h
        mat = self.__mat
        x = max(1, x_start)
        last_x = min(w - 2, x_end)
        while x <= last_x:
            ground_y = -1
            for y in range(self.__cloud_ceiling + 2, h - 1):
                m = mat[y * w + x]
                if m in (MAT_SOIL, MAT_SAND, MAT_STONE):
                    ground_y = y
                    break
            if ground_y > self.__cloud_ceiling + 3 and mat[ground_y * w + x] == MAT_SOIL:
                if random.random() < density:
                    max_stem = max(2, int(round((h * 0.19 + random.uniform(0.0, h * 0.11)) * tall_scale)))
                    cx = x
                    cy = ground_y - 1
                    for step in range(max_stem):
                        if cy <= self.__cloud_ceiling + 1:
                            break
                        if mat[cy * w + cx] != MAT_EMPTY:
                            break
                        energy = max(1, (max_stem - step) * 2)
                        self.__set_cell(cx, cy, MAT_PLANT, life=energy)
                        if step >= 1:
                            for dx in (-1, 1):
                                nx = cx + dx
                                if 1 <= nx < w - 1 and mat[cy * w + nx] == MAT_EMPTY and random.random() < 0.56:
                                    self.__set_cell(nx, cy, MAT_PLANT, life=max(1, energy - 2))
                                    if step >= max_stem - 2 and random.random() < 0.48 and cy - 1 > self.__cloud_ceiling:
                                        if mat[(cy - 1) * w + nx] == MAT_EMPTY:
                                            self.__set_cell(nx, cy - 1, MAT_FLOWER, life=random.randint(0, 3))
                        if step >= 1 and random.random() < 0.35:
                            nx = cx + random.choice((-1, 1))
                            if 1 <= nx < w - 1 and mat[(cy - 1) * w + nx] == MAT_EMPTY:
                                cx = nx
                        cy -= 1
                    # Bright jewel blossom on crown (varied hues across adjacent trees)
                    if cy > self.__cloud_ceiling and mat[cy * w + cx] == MAT_EMPTY and random.random() < 0.85:
                        self.__set_cell(cx, cy, MAT_FLOWER, life=(cx + random.randint(0, 2)) & 3)
                    x += 2 if w >= 48 else 1
                    continue
            x += 1

    def __build_landscape(self, layout_idx: int):
        """Construct one of four handcrafted, scale-invariant geological terrarium layouts."""
        w, h = self.__w, self.__h
        self.__mat[:] = self.__zero_bytes
        self.__var[:] = self.__zero_bytes
        self.__life[:] = self.__zero_bytes
        self.__updated[:] = self.__zero_bytes
        self.__awake[:] = self.__zero_bytes
        self.__awake_row[:] = bytes(h)
        self.__counts = [0] * _NUM_MATERIALS
        self.__counts[MAT_EMPTY] = self.__size
        self.__stone_dirty = True

        self.__layout_index = layout_idx % 4
        self.__spring_sources = []
        self.__lava_vents = []
        self.__lightning_alpha = 0.0
        self.__lightning_pts = []
        self.__storm_darkness = 0.0

        sx = w / 64.0
        sy = h / 32.0

        def px(v: float) -> int:
            return max(0, min(w - 1, int(round(v * sx))))

        def py(v: float) -> int:
            return max(0, min(h - 1, int(round(v * sy))))

        layout = self.__layout_index

        if layout == 0:
            # --- LAYOUT 0: EMERALD WATERFALL & VOLCANIC COVE ---
            # Left (x=0..15): Lush elevated terraced forest meadow (stays HIGH & DRY!)
            # Left-mid (x=15..22): Alpine spring crag spilling a sparkling 11px waterfall!
            # Center (x=22..46): Wide crystal turquoise lake with warm golden sand shoal
            # Right (x=46..63): Stepped basalt volcanic cliff sloping DIRECTLY into the lake!
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                if nx < 0.23:
                    # Lush sunlit garden terrace rising gently toward left edge
                    t = nx / 0.23
                    soil_top = py(18.5 + t * 2.5 - 1.2 * math.sin(t * math.pi))
                    rock_top = min(h - 1, soil_top + max(2, int(round(2.8 * sy))))
                    self.__fill_column_stone(x, rock_top)
                    for y in range(soil_top, rock_top):
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                elif nx < 0.35:
                    # Sculpted alpine spring crag with small pool & waterfall lip at nx ~ 0.33
                    t = (nx - 0.23) / 0.12
                    if 0.22 <= t <= 0.72:
                        # Recessed alpine spring basin
                        top = py(14.0)
                    elif t < 0.22:
                        top = py(12.0)
                    elif t < 0.86:
                        # Waterfall spillway lip
                        top = py(13.0)
                    else:
                        top = py(16.0 + (t - 0.86) * 80.0)
                    self.__fill_column_stone(x, min(h - 1, top))
                elif nx < 0.72:
                    # Wide central turquoise lake basin
                    t = (nx - 0.35) / 0.37
                    bed = py(28.5 + 1.1 * math.sin(t * math.pi))
                    self.__fill_column_stone(x, min(h - 1, bed))
                else:
                    # Stepped volcanic basalt cliff rising cleanly out of the lake's eastern shore
                    t = (nx - 0.72) / 0.28
                    # Natural basalt steps so molten lava cascades visibly down ledges into the lake!
                    raw_y = 26.5 - 15.5 * (t ** 0.82)
                    stepped_y = round(raw_y / 2.2) * 2.2
                    self.__fill_column_stone(x, min(h - 1, py(stepped_y)))

            # Tiny rocky splash-ledge halfway down the waterfall for dynamic foaming bounce
            ledge_y = py(18.5)
            for x in range(px(23), px(25)):
                self.__set_cell(x, ledge_y, MAT_STONE)

            # Upper spring basin water + active sparkling waterfall + central turquoise lake
            for x in range(px(16), px(21)):
                for y in range(py(12), py(14)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=2)
            for y in range(py(13), py(24)):
                wf_x = px(22) + (1 if y >= ledge_y else 0)
                if 0 <= wf_x < w and self.__mat[y * w + wf_x] == MAT_EMPTY:
                    self.__set_cell(wf_x, y, MAT_WATER, life=2 | _WATER_FOAM_BIT)
            for x in range(px(22), px(47)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=random.choice((1, 2)))

            # Warm golden sand shoal & sunny cove beach along left-center lake bed
            for x in range(px(24), px(34)):
                sand_top = py(26.2 + abs(x - px(29)) * 0.28)
                for y in range(sand_top, py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)

            # Cozy secondary soil pocket on a low basalt ledge on right shore (ignites during volcano!)
            for x in range(px(45), px(50)):
                for y in range(py(21), py(26)):
                    if self.__mat[y * w + x] == MAT_STONE and y > 0 and self.__mat[(y - 1) * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        break

            # Lush branching emerald forest & jewel flowers on left terrace + right accent tree
            self.__seed_lush_flora(px(1), px(14), density=0.78, tall_scale=1.08)
            self.__seed_lush_flora(px(45), px(50), density=0.55, tall_scale=0.65)

            self.__spring_sources = [(px(18), py(11))]
            self.__lava_vents = [(px(58), py(11)), (px(55), py(13))]

        elif layout == 1:
            # --- LAYOUT 1: TWIN CANYON ARCH ---
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                if 0.22 <= nx <= 0.78:
                    bed = py(28.5 + 1.0 * math.sin((nx - 0.22) / 0.56 * math.pi))
                    self.__fill_column_stone(x, min(h - 1, bed))
                elif nx < 0.22:
                    cliff = py(11.0 + (nx / 0.22) ** 1.4 * 7.0)
                    self.__fill_column_stone(x, cliff)
                else:
                    cliff = py(11.0 + ((1.0 - nx) / 0.22) ** 1.4 * 7.0)
                    self.__fill_column_stone(x, cliff)

            arch_l, arch_r = px(15), px(49)
            for x in range(arch_l, arch_r + 1):
                t = (x - arch_l) / max(1.0, float(arch_r - arch_l))
                arch_top = py(18.0 - 2.6 * math.sin(t * math.pi))
                thickness = max(2, int(round((2.6 - 0.6 * math.sin(t * math.pi)) * sy)))
                for y in range(arch_top, min(h - 2, arch_top + thickness)):
                    self.__set_cell(x, y, MAT_STONE)
                if 0.18 <= t <= 0.82 and arch_top - 1 >= 0:
                    self.__set_cell(x, arch_top, MAT_SOIL, life=1)
                    if sy >= 0.8 and arch_top - 1 >= 0:
                        self.__set_cell(x, arch_top - 1, MAT_SOIL, life=1)

            for x in range(px(14), px(50)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=random.choice((1, 2)))

            for x in range(px(27), px(37)):
                for y in range(py(26), py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)

            self.__seed_lush_flora(px(20), px(44), density=0.68, tall_scale=0.95)
            self.__spring_sources = [(px(11), py(11)), (px(52), py(11))]
            self.__lava_vents = [(px(55), py(10)), (px(8), py(10))]

        elif layout == 2:
            # --- LAYOUT 2: VOLCANIC CALDERA ISLAND ---
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                dist_c = abs(nx - 0.5)
                if dist_c < 0.08:
                    top = py(16.0)
                elif dist_c < 0.24:
                    t = (dist_c - 0.08) / 0.16
                    top = py(13.0 + t * 14.5)
                elif dist_c < 0.44:
                    top = py(28.5)
                else:
                    t = (dist_c - 0.44) / 0.06
                    top = py(27.0 - t * 6.0)
                self.__fill_column_stone(x, min(h - 1, top))

            for x in range(px(20), px(27)):
                for y in range(py(18), py(26)):
                    if self.__mat[y * w + x] == MAT_STONE and y > 0 and self.__mat[(y - 1) * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        self.__set_cell(x, max(0, y - 1), MAT_SOIL, life=1)
                        break
            for x in range(px(37), px(44)):
                for y in range(py(18), py(26)):
                    if self.__mat[y * w + x] == MAT_STONE and y > 0 and self.__mat[(y - 1) * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        self.__set_cell(x, max(0, y - 1), MAT_SOIL, life=1)
                        break

            for x in range(px(3), px(20)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=2)
            for x in range(px(44), px(61)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)
            for x in range(px(28), px(36)):
                for y in range(py(13), py(16)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)

            for x in range(px(16), px(22)):
                for y in range(py(26), py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)
            for x in range(px(42), px(48)):
                for y in range(py(26), py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)

            self.__seed_lush_flora(px(19), px(27), density=0.72, tall_scale=0.95)
            self.__seed_lush_flora(px(37), px(45), density=0.72, tall_scale=0.95)
            self.__spring_sources = [(px(31), py(11))]
            self.__lava_vents = [(px(31), py(12)), (px(33), py(12))]

        else:
            # --- LAYOUT 3: TERRACED HANGING GARDENS ---
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                if nx > 0.76:
                    top = py(13.0 if nx < 0.90 else 9.5)
                elif nx > 0.45:
                    top = py(20.5 if nx < 0.64 else 18.5)
                elif nx > 0.14:
                    top = py(28.5)
                else:
                    t = (0.14 - nx) / 0.14
                    top = py(24.0 - t * 6.5)
                self.__fill_column_stone(x, min(h - 1, top))

            for x in range(px(1), px(10)):
                for y in range(py(16), py(24)):
                    if self.__mat[y * w + x] == MAT_STONE:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        if y > 0:
                            self.__set_cell(x, y - 1, MAT_SOIL, life=1)
                        break
            for x in range(px(38), px(48)):
                for y in range(py(17), py(21)):
                    if self.__mat[y * w + x] == MAT_STONE:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        if y > 0:
                            self.__set_cell(x, y - 1, MAT_SOIL, life=1)
                        break

            for x in range(px(49), px(58)):
                for y in range(py(10), py(13)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)
            for x in range(px(30), px(40)):
                for y in range(py(18), py(21)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)
            for x in range(px(10), px(30)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)

            for x in range(px(23), px(31)):
                for y in range(py(26), py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)

            self.__seed_lush_flora(px(1), px(10), density=0.72, tall_scale=0.90)
            self.__seed_lush_flora(px(38), px(48), density=0.68, tall_scale=0.85)
            self.__spring_sources = [(px(55), py(9))]
            self.__lava_vents = [(px(60), py(8)), (px(58), py(9))]

        # Sculpt 2-3 cohesive fluffy pixel clouds gliding across the upper sky
        num_puffs = 3 if w >= 48 else 2
        for i in range(num_puffs):
            cx = int(w * (0.16 + i * 0.34)) + random.randint(-2, 2)
            cy = max(1, min(self.__cloud_ceiling - 1, random.randint(1, max(2, self.__cloud_ceiling - 1))))
            span = random.randint(5, 8) if w >= 48 else random.randint(3, 4)
            self.__spawn_cloud_puff(cx, cy, span, moisture=random.randint(55, 85))

    # ------------------------------------------------------------------
    # NATURE DIRECTOR (SELF-SUSTAINING ELEMENTAL CHOREOGRAPHY)
    # ------------------------------------------------------------------

    def __pick_next_epoch(self):
        """Advance cleanly to the next elemental story; shuffle after the first complete tour."""
        self.__epoch_cursor += 1
        if self.__epoch_cursor >= len(self.__epoch_queue):
            next_cycle = list(self._EPOCH_ORDER)
            random.shuffle(next_cycle)
            if next_cycle[0] == self.__epoch:
                next_cycle.append(next_cycle.pop(0))
            self.__epoch_queue = next_cycle
            self.__epoch_cursor = 0

        self.__epoch = self.__epoch_queue[self.__epoch_cursor]
        self.__epoch_elapsed = 0.0
        self.__wildfire_rain_started = False

        durations = {
            'bloom': 13.0,
            'sandstorm': 12.0,
            'wildfire': 14.5,
            'volcano': 15.5,
            'winter': 13.5,
            'crystal': 14.5,
        }
        self.__epoch_duration = durations.get(self.__epoch, 14.0) / self.__event_rate

        w = self.__w
        if self.__epoch == 'sandstorm':
            self.__sand_nozzle_x = random.uniform(w * 0.30, w * 0.72)
            self.__sand_nozzle_vx = random.choice((-1.0, 1.0)) * random.uniform(5.0, 8.0) * (w / 64.0)
        elif self.__epoch == 'wildfire':
            self.__lightning_strikes_left = 3
            self.__next_lightning_t = 1.4 / self.__event_rate
            # Ensure abundant dry lush foliage ready to blaze dramatically!
            if self.__counts[MAT_PLANT] < max(18, self.__size // 50):
                self.__seed_lush_flora(1, w - 2, density=0.68, tall_scale=1.0)
        elif self.__epoch == 'volcano':
            # Sculptural lava eruption that cascades into the lake -> obsidian terraces + billowing steam!
            self.__lava_budget = max(26, int(round(self.__size * 0.036)))
        elif self.__epoch == 'crystal':
            self.__crystal_phase = random.randint(0, 1)

    def __trigger_lightning_strike(self):
        """Generate a jagged lightning bolt from storm clouds straight into a lush treetop."""
        w, h = self.__w, self.__h
        mat = self.__mat

        # Find prime target: topmost dry PLANT or FLOWER pixel
        targets: list[tuple[int, int]] = []
        for x in range(1, w - 1):
            for y in range(self.__cloud_ceiling + 1, h - 2):
                m = mat[y * w + x]
                if m == MAT_PLANT or m == MAT_FLOWER:
                    targets.append((x, y))
                    break
        if targets:
            tx, ty = random.choice(targets)
        else:
            tx = random.randint(max(2, w // 4), min(w - 3, (3 * w) // 4))
            ty = max(self.__cloud_ceiling + 2, int(h * 0.65))
            for y in range(self.__cloud_ceiling + 1, h - 2):
                if mat[y * w + tx] != MAT_EMPTY:
                    ty = y
                    break

        pts: list[tuple[int, int]] = []
        bx = max(1, min(w - 2, tx + random.randint(-4, 4)))
        for by in range(0, ty + 1):
            frac = by / max(1.0, float(ty))
            desired = int(round(bx * (1.0 - frac) + tx * frac))
            if by < ty - 1:
                desired += random.randint(-1, 1)
            desired = max(0, min(w - 1, desired))
            pts.append((desired, by))
            if by > 0 and abs(desired - pts[-2][0]) > 1:
                mid_x = (desired + pts[-2][0]) // 2
                pts.insert(-1, (mid_x, by))
        self.__lightning_pts = pts
        self.__lightning_alpha = 1.0

        # Ignite a vibrant crown fire + burst of rising golden embers!
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = tx + dx, ty + dy
                if 0 <= nx < w and 0 <= ny < h:
                    idx = ny * w + nx
                    m = mat[idx]
                    if m in (MAT_PLANT, MAT_FLOWER, MAT_SEED):
                        self.__set_cell(nx, ny, MAT_FIRE, life=random.randint(22, 34))
                    elif m == MAT_EMPTY and abs(dx) <= 1 and dy <= 0:
                        if random.random() < 0.65:
                            self.__set_cell(nx, ny, MAT_FIRE, life=random.randint(16, 26))
                        else:
                            self.__set_cell(nx, ny, MAT_EMBER, life=random.randint(20, 34))

    def __update_director(self):
        """Guide natural elemental stories so the world evolves continuously and never stagnates."""
        dt = self.__dt
        w, h = self.__w, self.__h
        mat = self.__mat
        tick = self.__tick_num

        # Smooth tectonic world transition (dissolve old -> reveal fresh geological biome)
        if self.__tectonic_phase > 0:
            self.__tectonic_timer += dt
            if self.__tectonic_phase == 1:
                erode_count = max(20, self.__size // 20)
                for _ in range(erode_count):
                    rx = random.randint(0, w - 1)
                    ry = random.randint(0, h - 1)
                    idx = ry * w + rx
                    m = mat[idx]
                    if m in (MAT_STONE, MAT_OBSIDIAN, MAT_SOIL, MAT_ICE, MAT_CRYSTAL):
                        if random.random() < 0.62:
                            self.__set_cell(rx, ry, MAT_SAND)
                        else:
                            self.__set_cell(rx, ry, MAT_EMPTY)
                    elif m in (MAT_PLANT, MAT_FLOWER, MAT_LAVA):
                        self.__set_cell(rx, ry, MAT_EMBER, life=random.randint(8, 16))
                base_row = (h - 1) * w
                for x in range(w):
                    m_base = mat[base_row + x]
                    if m_base != MAT_EMPTY:
                        self.__counts[m_base] -= 1
                        self.__counts[MAT_EMPTY] += 1
                        if m_base == MAT_STONE:
                            self.__stone_dirty = True
                        mat[base_row + x] = MAT_EMPTY
                if h >= 2:
                    self.__awake[(h - 2) * w : h * w] = b'\x01' * (2 * w)
                    self.__awake_row[h - 2] = 1
                self.__awake_row[h - 1] = 1
                if self.__tectonic_timer >= 1.35:
                    self.__build_landscape(self.__layout_index + 1)
                    for _ in range(16):
                        self.__step_physics()
                    self.__tectonic_phase = 2
                    self.__tectonic_timer = 0.0
            else:
                if self.__tectonic_timer >= 0.85:
                    self.__tectonic_phase = 0
                    self.__tectonic_timer = 0.0
                    self.__world_age = 0.0
                    self.__epoch = 'bloom'
                    self.__epoch_elapsed = 0.0
                    self.__epoch_duration = 13.0 / self.__event_rate
            return

        self.__world_age += dt * self.__event_rate
        self.__epoch_elapsed += dt

        if self.__lightning_alpha > 0.0:
            self.__lightning_alpha = max(0.0, self.__lightning_alpha - dt * 2.2)

        if self.__world_age >= self.__tectonic_period:
            self.__tectonic_phase = 1
            self.__tectonic_timer = 0.0
            return

        if self.__epoch_elapsed >= self.__epoch_duration:
            self.__pick_next_epoch()

        # --- ALWAYS-ON ALPINE SPRING WATERFALL FEED ---
        # Feeds a lively, continuous sparkling waterfall while evaporation keeps the lake steady!
        water_cnt = self.__counts[MAT_WATER]
        spring_interval = 1 if self.__epoch in ('bloom', 'volcano', 'crystal') else 2
        if water_cnt < self.__max_water + 12 and (tick % spring_interval == 0):
            for sx, sy in self.__spring_sources:
                for ox in (0, 1, -1):
                    nx = sx + ox
                    if 0 <= nx < w and mat[sy * w + nx] == MAT_EMPTY:
                        self.__set_cell(nx, sy, MAT_WATER, life=2 | _WATER_FOAM_BIT)
                        break

        ep = self.__epoch
        prog = self.__epoch_elapsed / max(0.1, self.__epoch_duration)

        target_storm = 0.56 if (ep == 'wildfire' and prog < 0.86) else (0.18 if ep == 'winter' else 0.0)
        self.__storm_darkness += (target_storm - self.__storm_darkness) * min(1.0, dt * 1.5)

        if ep == 'bloom':
            # Occasional fresh cohesive cloud puff + drifting seeds -> vibrant blooms
            if self.__counts[MAT_CLOUD] < self.__max_clouds and (tick % 45 == 0):
                cx = random.randint(4, max(4, w - 5))
                cy = random.randint(1, max(1, self.__cloud_ceiling - 1))
                self.__spawn_cloud_puff(cx, cy, random.randint(4, 7) if w >= 48 else 3, random.randint(55, 90))
            if self.__counts[MAT_SEED] < 5 and random.random() < 0.08:
                sx = random.randint(1, w - 2)
                if mat[sx] == MAT_EMPTY:
                    self.__set_cell(sx, 0, MAT_SEED, life=12)

        elif ep == 'sandstorm':
            # Sculptural golden sand streams cascading onto cliffs & slopes + sunlit rain!
            self.__sand_nozzle_x += self.__sand_nozzle_vx * dt
            if self.__sand_nozzle_x < w * 0.24:
                self.__sand_nozzle_x = w * 0.24
                self.__sand_nozzle_vx = abs(self.__sand_nozzle_vx)
            elif self.__sand_nozzle_x > w * 0.84:
                self.__sand_nozzle_x = w * 0.84
                self.__sand_nozzle_vx = -abs(self.__sand_nozzle_vx)

            if prog < 0.78 and self.__counts[MAT_SAND] < self.__max_sand:
                nx = int(round(self.__sand_nozzle_x))
                for dx in (0, 1):
                    px = nx + dx
                    if 0 <= px < w and mat[px] == MAT_EMPTY and random.random() < 0.55:
                        self.__set_cell(px, 0, MAT_SAND)
            # Accompanying rain shower from cohesive cloud bank
            if self.__counts[MAT_CLOUD] < self.__max_clouds and (tick % 32 == 0):
                cx = random.randint(4, max(4, w - 5))
                self.__spawn_cloud_puff(cx, max(1, self.__cloud_ceiling - 1), 6 if w >= 48 else 3, 95)
            if prog > 0.25 and water_cnt < self.__max_water and random.random() < 0.24:
                rx = random.randint(2, w - 3)
                ry = min(h - 2, self.__cloud_ceiling)
                if mat[ry * w + rx] == MAT_EMPTY:
                    self.__set_cell(rx, ry, MAT_WATER, life=random.choice((1, 2)) | _WATER_FOAM_BIT)

        elif ep == 'wildfire':
            # Gather dramatic storm cloud puffs -> strike dry treetops with lightning -> blazing wildfire -> rain!
            if self.__counts[MAT_CLOUD] < int(self.__max_clouds * 1.25) and (tick % 20 == 0):
                cx = random.randint(3, max(3, w - 4))
                self.__spawn_cloud_puff(cx, max(1, self.__cloud_ceiling - 1), 7 if w >= 48 else 3, 115)

            if self.__lightning_strikes_left > 0:
                self.__next_lightning_t -= dt
                if self.__next_lightning_t <= 0.0:
                    self.__trigger_lightning_strike()
                    self.__lightning_strikes_left -= 1
                    self.__next_lightning_t = random.uniform(2.2, 3.2) / self.__event_rate

            # Cleansing rainstorm sweeps in during final third to douse fire & spark lush ash rebirth
            if prog > 0.68:
                self.__wildfire_rain_started = True
                if water_cnt < self.__max_water:
                    drops = 2 if w >= 48 else 1
                    for _ in range(drops):
                        if random.random() < 0.50:
                            rx = random.randint(1, w - 2)
                            ry = min(h - 2, self.__cloud_ceiling)
                            if mat[ry * w + rx] == MAT_EMPTY:
                                self.__set_cell(rx, ry, MAT_WATER, life=random.choice((1, 2)) | _WATER_FOAM_BIT)
                if prog > 0.80 and random.random() < 0.16:
                    sx = random.randint(1, w - 2)
                    if mat[sx] == MAT_EMPTY:
                        self.__set_cell(sx, 0, MAT_SEED, life=14)

        elif ep == 'volcano':
            # Volcanic fissure erupts steady river of glowing molten lava down the basalt steps into the lake!
            if self.__lava_budget > 0 and prog < 0.72 and (tick % 2 == 0):
                vx, vy = self.__lava_vents[0] if (tick % 4 == 0 or len(self.__lava_vents) < 2) else self.__lava_vents[1]
                spawned = False
                for ox in (0, -1, 1, -2):
                    for oy in (0, -1, 1):
                        nx, ny = vx + ox, vy + oy
                        if 0 <= nx < w and 0 <= ny < h:
                            m = mat[ny * w + nx]
                            if m in (MAT_EMPTY, MAT_SNOW, MAT_ICE, MAT_PLANT, MAT_SAND):
                                self.__set_cell(nx, ny, MAT_LAVA, life=random.randint(175, 240))
                                self.__lava_budget -= 1
                                spawned = True
                                break
                    if spawned:
                        break
                if random.random() < 0.55 and vy > 1:
                    sx = max(0, min(w - 1, vx + random.randint(-1, 1)))
                    if mat[(vy - 1) * w + sx] == MAT_EMPTY:
                        self.__set_cell(sx, vy - 1, MAT_EMBER, life=random.randint(20, 34))

        elif ep == 'winter':
            # Gentle snowfall blanketing cliffs & trees + delicate frost on lake surface
            if prog < 0.72 and self.__counts[MAT_SNOW] < self.__max_snow:
                flakes = 2 if w >= 48 else 1
                for _ in range(flakes):
                    if random.random() < 0.48:
                        sx = random.randint(0, w - 1)
                        if mat[sx] == MAT_EMPTY:
                            self.__set_cell(sx, 0, MAT_SNOW, life=random.randint(40, 85))
            if self.__counts[MAT_CLOUD] < self.__max_clouds and (tick % 38 == 0):
                cx = random.randint(4, max(4, w - 5))
                self.__spawn_cloud_puff(cx, 1, 6 if w >= 48 else 3, 70)

        elif ep == 'crystal':
            # Sparkling cyan & amethyst crystal spires sprouting vigorously along cliffs & obsidian!
            if prog < 0.88 and self.__counts[MAT_CRYSTAL] < self.__max_crystals and (tick % 2 == 0):
                for _ in range(18):
                    rx = random.randint(1, w - 2)
                    ry = random.randint(self.__cloud_ceiling + 2, h - 2)
                    idx = ry * w + rx
                    m_cur = mat[idx]
                    below = mat[idx + w]
                    if m_cur in (MAT_EMPTY, MAT_SNOW) and below in (MAT_STONE, MAT_OBSIDIAN):
                        if mat[idx - 1] != MAT_CRYSTAL and mat[idx + 1] != MAT_CRYSTAL:
                            # Split cyan-aqua (0) on one half & amethyst-magenta (1) on the other for jewel contrast!
                            hue_bit = (self.__crystal_phase ^ (1 if rx < w // 2 else 0)) & 1
                            energy = random.randint(3, 6)
                            self.__set_cell(rx, ry, MAT_CRYSTAL, life=(energy << 1) | hue_bit)
                            break

    # ------------------------------------------------------------------
    # LEAN CELLULAR PHYSICS STEP (< 1.2 ms at 64x32!)
    # ------------------------------------------------------------------

    def __shift_clouds_cohesively(self, wind_dir: int):
        """Shift all MAT_CLOUD cells together by 1px horizontally so clouds stay fluffy & cohesive!"""
        w = self.__w
        mat = self.__mat
        var = self.__var
        life = self.__life
        mat_v = self.__mat_view
        max_y = min(self.__h - 1, self.__cloud_ceiling + 1)

        for y in range(max_y + 1):
            xs = (mat_v[y] == MAT_CLOUD).nonzero()[0]
            if not xs.size:
                continue
            row = y * w
            clouds_in_row: list[tuple[int, int, int]] = []
            for x in xs.tolist():
                idx = row + x
                clouds_in_row.append((x, var[idx], life[idx]))
                mat[idx] = MAT_EMPTY
            for x, v, lv in clouds_in_row:
                nx = (x + wind_dir) % w
                ni = row + nx
                if mat[ni] == MAT_EMPTY:
                    mat[ni] = MAT_CLOUD
                    var[ni] = v
                    life[ni] = lv
                else:
                    mat[row + x] = MAT_CLOUD
                    var[row + x] = v
                    life[row + x] = lv

    def __step_physics(self):
        w, h = self.__w, self.__h
        w_m1, h_m1 = w - 1, h - 1
        size = self.__size
        mat = self.__mat
        var = self.__var
        life = self.__life
        updated = self.__updated
        awake = self.__awake
        awake_row = self.__awake_row
        mat_v = self.__mat_view
        life_v = self.__life_view
        mat_1d = self.__mat_1d
        life_1d = self.__life_1d
        counts = self.__counts
        wake_lut = _WAKE_LUT

        stamp = (self.__stamp + 1) & 255
        if stamp == 0:
            updated[:] = self.__zero_bytes
            stamp = 1
        self.__stamp = stamp

        tick = self.__tick_num
        ep = self.__epoch
        is_winter = (ep == 'winter') and (self.__epoch_elapsed < self.__epoch_duration * 0.74)
        is_warm = ep in ('bloom', 'sandstorm', 'volcano', 'wildfire', 'crystal')
        water_cnt = counts[MAT_WATER]
        target_water = self.__target_water
        max_water = self.__max_water
        max_crystals = self.__max_crystals
        max_clouds_cap = int(self.__max_clouds * 1.25)
        max_snow = self.__max_snow
        water_over = water_cnt > target_water
        water_full = water_cnt > max_water
        sand_over = counts[MAT_SAND] > int(self.__max_sand * 0.85)
        cloud_ceil = self.__cloud_ceiling
        lake_crest_y = self.__lake_crest_y
        rnd = random.random
        np_rng = self.__np_rng

        def wake_src(ci: int, cy: int, cx: int) -> None:
            """Wake Pass-1 neighbors above & beside a newly vacated cell (never wakes EMPTY/STONE/PLANT/GAS!)."""
            if 0 < cx < w_m1 and cy > 0:
                u = ci - w
                m0 = wake_lut[mat[u - 1]]
                m1 = wake_lut[mat[u]]
                m2 = wake_lut[mat[u + 1]]
                if m0 | m1 | m2:
                    if m0:
                        awake[u - 1] = 1
                    if m1:
                        awake[u] = 1
                    if m2:
                        awake[u + 1] = 1
                    awake_row[cy - 1] = 1
                s0 = wake_lut[mat[ci - 1]]
                s2 = wake_lut[mat[ci + 1]]
                if s0 | s2:
                    if s0:
                        awake[ci - 1] = 1
                    if s2:
                        awake[ci + 1] = 1
                    awake_row[cy] = 1
            else:
                x0 = cx - 1 if cx > 0 else 0
                x1 = cx + 1 if cx < w_m1 else w_m1
                if cy > 0:
                    ur = (cy - 1) * w
                    any_u = 0
                    for wx in range(x0, x1 + 1):
                        ni = ur + wx
                        if wake_lut[mat[ni]]:
                            awake[ni] = 1
                            any_u = 1
                    if any_u:
                        awake_row[cy - 1] = 1
                cr = cy * w
                any_c = 0
                for wx in range(x0, x1 + 1):
                    ni = cr + wx
                    if ni != ci and wake_lut[mat[ni]]:
                        awake[ni] = 1
                        any_c = 1
                if any_c:
                    awake_row[cy] = 1

        def wake3(ci: int, cy: int, cx: int) -> None:
            """Wake all Pass-1 cells in a 3x3 neighborhood (filtered by _WAKE_LUT)."""
            if 0 < cx < w_m1 and 0 < cy < h_m1:
                u = ci - w
                m0 = wake_lut[mat[u - 1]]
                m1 = wake_lut[mat[u]]
                m2 = wake_lut[mat[u + 1]]
                if m0 | m1 | m2:
                    if m0:
                        awake[u - 1] = 1
                    if m1:
                        awake[u] = 1
                    if m2:
                        awake[u + 1] = 1
                    awake_row[cy - 1] = 1
                c0 = wake_lut[mat[ci - 1]]
                c1 = wake_lut[mat[ci]]
                c2 = wake_lut[mat[ci + 1]]
                if c0 | c1 | c2:
                    if c0:
                        awake[ci - 1] = 1
                    if c1:
                        awake[ci] = 1
                    if c2:
                        awake[ci + 1] = 1
                    awake_row[cy] = 1
                d = ci + w
                d0 = wake_lut[mat[d - 1]]
                d1 = wake_lut[mat[d]]
                d2 = wake_lut[mat[d + 1]]
                if d0 | d1 | d2:
                    if d0:
                        awake[d - 1] = 1
                    if d1:
                        awake[d] = 1
                    if d2:
                        awake[d + 1] = 1
                    awake_row[cy + 1] = 1
            else:
                y0 = cy - 1 if cy > 0 else 0
                y1 = cy + 1 if cy < h_m1 else h_m1
                x0 = cx - 1 if cx > 0 else 0
                x1 = cx + 1 if cx < w_m1 else w_m1
                for wy in range(y0, y1 + 1):
                    wr = wy * w
                    any_w = 0
                    for wx in range(x0, x1 + 1):
                        ni = wr + wx
                        if wake_lut[mat[ni]]:
                            awake[ni] = 1
                            any_w = 1
                    if any_w:
                        awake_row[wy] = 1

        def wake3_idx(ci: int) -> None:
            cy, cx = divmod(ci, w)
            wake3(ci, cy, cx)

        # Cohesive cloud breeze drift every 8 ticks (keeps clouds crisp & fluffy!)
        wind_dir = 1 if (math.sin(self.__time * 0.14) >= -0.25) else -1
        if (tick & 7) == 0 and counts[MAT_CLOUD] > 0:
            self.__shift_clouds_cohesively(wind_dir)

        has_lava = counts[MAT_LAVA] > 0
        has_fire = counts[MAT_FIRE] > 0
        has_heat = has_lava or has_fire or counts[MAT_EMBER] > 0
        has_active_gas = (counts[MAT_STEAM] + counts[MAT_FIRE] + counts[MAT_EMBER]) > 0
        plant_cap = size // 10

        # --- VECTORIZED C-SPEED BACKGROUND PHYSICS (static/slow-stochastic materials) ---

        # 1. OBSIDIAN: cool down radiant violet sheen
        if counts[MAT_OBSIDIAN]:
            obs_hot = (mat_1d == MAT_OBSIDIAN) & (life_1d > 0)
            if obs_hot.any():
                life_1d[obs_hot] -= 1

        # 2. SAND: subtle deep compaction so lake bed never fills solid
        if sand_over and ep != 'sandstorm' and counts[MAT_SAND] and h >= 5:
            y_b = h - 4
            b0 = y_b * w
            c_idx = ((mat_1d[b0:] == MAT_SAND) & (mat_1d[b0 - w : size - w] == MAT_SAND)).nonzero()[0]
            if c_idx.size:
                hits = c_idx[np_rng.random(c_idx.size, dtype=np.float32) < np.float32(0.008)]
                if hits.size:
                    for off in hits.tolist():
                        ci = b0 + off
                        mat[ci] = MAT_EMPTY
                        wake3_idx(ci)

        # 3. SOIL: spontaneous lush rebirth on moist surface soil with open sky above
        if not is_winter and counts[MAT_SOIL] and counts[MAT_PLANT] < (size // 14) and h > cloud_ceil + 3:
            y0 = cloud_ceil + 3
            s0 = y0 * w
            c_idx = (
                (mat_1d[s0:] == MAT_SOIL)
                & (life_1d[s0:] > 0)
                & (mat_1d[s0 - w : size - w] == MAT_EMPTY)
            ).nonzero()[0]
            if c_idx.size:
                hits = c_idx[np_rng.random(c_idx.size, dtype=np.float32) < np.float32(0.0022)]
                if hits.size:
                    for off in hits.tolist():
                        ni = s0 + off - w
                        mat[ni] = MAT_PLANT
                        var[ni] = int(rnd() * 4.0)
                        life[ni] = 8 + int(rnd() * 7.0)
                        updated[ni] = stamp

        # 4. ASH: spontaneous fertile rebirth into soil + lush sprout
        if not is_winter and counts[MAT_ASH] and h > cloud_ceil + 3:
            y0 = cloud_ceil + 3
            s0 = y0 * w
            c_idx = ((mat_1d[s0:] == MAT_ASH) & (mat_1d[s0 - w : size - w] == MAT_EMPTY)).nonzero()[0]
            if c_idx.size:
                hits = c_idx[np_rng.random(c_idx.size, dtype=np.float32) < np.float32(0.006)]
                if hits.size:
                    for off in hits.tolist():
                        ci = s0 + off
                        ni = ci - w
                        mat[ci] = MAT_SOIL
                        life[ci] = 1
                        mat[ni] = MAT_PLANT
                        var[ni] = int(rnd() * 4.0)
                        life[ni] = 10 + int(rnd() * 7.0)
                        updated[ni] = stamp
                        wake3_idx(ci)

        # 5. PLANT: organic branching vines/trees blooming with pixel flowers (zero Pass-1 awake plants!)
        if not is_winter and counts[MAT_PLANT] and counts[MAT_PLANT] < plant_cap and h > cloud_ceil + 3:
            y0 = self.__plant_y0
            ab_e = mat_v[y0 - 1 : h_m1] == MAT_EMPTY
            can_up = self.__plant_can_up
            np.copyto(can_up, ab_e)
            if w >= 2:
                can_up[:, 1:] |= ab_e[:, :-1]
                can_up[:, :-1] |= ab_e[:, 1:]
            p_off = ((mat_v[y0:] == MAT_PLANT) & (life_v[y0:] > 0) & can_up).ravel().nonzero()[0]
            if p_off.size:
                r_arr = np_rng.random(p_off.size, dtype=np.float32)
                hit_pos = (r_arr < np.float32(0.065)).nonzero()[0]
                if hit_pos.size:
                    base_off = y0 * w
                    for k in hit_pos.tolist():
                        ci = base_off + int(p_off[k])
                        if mat[ci] != MAT_PLANT or updated[ci] == stamp:
                            continue
                        lv = life[ci]
                        if lv <= 0:
                            continue
                        cy, cx = divmod(ci, w)
                        hydrated = (
                            mat[ci - w] == MAT_WATER
                            or (cx > 0 and mat[ci - 1] == MAT_WATER)
                            or (cx < w_m1 and mat[ci + 1] == MAT_WATER)
                        )
                        if not hydrated and float(r_arr[k]) >= 0.018:
                            continue
                        dx = 0 if rnd() < 0.58 else (-1 if rnd() < 0.5 else 1)
                        nx = cx + dx
                        ny = cy - 1
                        if 1 <= nx < w_m1 and ny > cloud_ceil + 1:
                            ni = ny * w + nx
                            if mat[ni] == MAT_EMPTY:
                                adj = (1 if mat[ni - 1] == MAT_PLANT else 0) + (1 if mat[ni + 1] == MAT_PLANT else 0)
                                if adj <= 1:
                                    if lv <= 2 or (lv <= 4 and rnd() < 0.38):
                                        mat[ni] = MAT_FLOWER
                                        var[ni] = int(rnd() * 4.0)
                                        life[ni] = int(rnd() * 4.0)
                                        life[ci] = 0
                                    else:
                                        mat[ni] = MAT_PLANT
                                        var[ni] = int(rnd() * 4.0)
                                        life[ni] = lv - 2
                                        if lv >= 5 and rnd() < 0.44:
                                            sx = cx + (-1 if dx >= 0 else 1)
                                            if 1 <= sx < w_m1 and mat[cy * w + sx] == MAT_EMPTY:
                                                mat[cy * w + sx] = MAT_PLANT
                                                var[cy * w + sx] = int(rnd() * 4.0)
                                                life[cy * w + sx] = max(1, lv - 4)
                                        life[ci] = 0
                                    updated[ni] = stamp

        # 6. SNOW: gentle post-winter thaw
        if not is_winter and counts[MAT_SNOW]:
            s_idx = (mat_1d == MAT_SNOW).nonzero()[0]
            if s_idx.size:
                thaw_p = np.float32(0.042 if is_warm else 0.015)
                hits = s_idx[np_rng.random(s_idx.size, dtype=np.float32) < thaw_p]
                if hits.size:
                    for ci in hits.tolist():
                        mat[ci] = MAT_WATER if (water_cnt < target_water and rnd() < 0.35) else MAT_EMPTY
                        life[ci] = 2
                        wake3_idx(ci)

        # 7. ICE: heat melting & post-winter thaw (100% handled here)
        if counts[MAT_ICE] and (not is_winter or has_lava or has_fire):
            i_idx = (mat_1d == MAT_ICE).nonzero()[0]
            if i_idx.size:
                if has_lava or has_fire:
                    for ci in i_idx.tolist():
                        cy, cx = divmod(ci, w)
                        if (
                            (cy > 0 and (mat[ci - w] == MAT_FIRE or mat[ci - w] == MAT_LAVA))
                            or (cy < h_m1 and (mat[ci + w] == MAT_FIRE or mat[ci + w] == MAT_LAVA))
                            or (cx > 0 and (mat[ci - 1] == MAT_FIRE or mat[ci - 1] == MAT_LAVA))
                            or (cx < w_m1 and (mat[ci + 1] == MAT_FIRE or mat[ci + 1] == MAT_LAVA))
                        ):
                            mat[ci] = MAT_WATER
                            life[ci] = 2 | _WATER_FOAM_BIT
                            wake3(ci, cy, cx)
                if not is_winter:
                    ice_thaw_p = np.float32(0.032 if is_warm else 0.012)
                    hits = i_idx[np_rng.random(i_idx.size, dtype=np.float32) < ice_thaw_p]
                    if hits.size:
                        for ci in hits.tolist():
                            if mat[ci] == MAT_ICE:
                                mat[ci] = MAT_WATER if water_cnt < max_water else MAT_EMPTY
                                life[ci] = 2
                                wake3_idx(ci)

        # 8. CRYSTAL: sparkling mineral spire growth & sandstorm/volcano erosion
        if counts[MAT_CRYSTAL]:
            if ep == 'crystal' and counts[MAT_CRYSTAL] < max_crystals and h > cloud_ceil + 3:
                y0 = cloud_ceil + 3
                s0 = y0 * w
                c_off = ((mat_1d[s0:] == MAT_CRYSTAL) & (life_1d[s0:] >= 4)).nonzero()[0]
                if c_off.size:
                    hits = c_off[np_rng.random(c_off.size, dtype=np.float32) < np.float32(0.065)]
                    if hits.size:
                        for off in hits.tolist():
                            ci = s0 + off
                            if mat[ci] != MAT_CRYSTAL:
                                continue
                            lv = life[ci]
                            energy = lv >> 1
                            if energy <= 1:
                                continue
                            hue_bit = lv & 1
                            cy, cx = divmod(ci, w)
                            dx = 0 if rnd() < 0.56 else (-1 if rnd() < 0.5 else 1)
                            nx = cx + dx
                            ny = cy - 1
                            if 1 <= nx < w_m1 and ny > cloud_ceil + 2:
                                ni = ny * w + nx
                                if mat[ni] == MAT_EMPTY or mat[ni] == MAT_SNOW:
                                    if mat[ni - 1] != MAT_CRYSTAL and mat[ni + 1] != MAT_CRYSTAL:
                                        mat[ni] = MAT_CRYSTAL
                                        var[ni] = int(rnd() * 4.0)
                                        life[ni] = ((energy - 1) << 1) | hue_bit
                                        life[ci] = (1 << 1) | hue_bit
                                        updated[ni] = stamp
            elif ep == 'sandstorm' or ep == 'volcano':
                c_idx = (mat_1d == MAT_CRYSTAL).nonzero()[0]
                if c_idx.size:
                    hits = c_idx[np_rng.random(c_idx.size, dtype=np.float32) < np.float32(0.004)]
                    if hits.size:
                        for ci in hits.tolist():
                            mat[ci] = MAT_EMPTY
                            wake3_idx(ci)

        # 9. WATER: winter surface frost, natural lake evaporation, & deep aquifer seepage
        if counts[MAT_WATER]:
            y_s = max(1, min(h_m1, lake_crest_y - 1))
            s0 = y_s * w
            s_off = ((mat_1d[s0:] == MAT_WATER) & (mat_1d[s0 - w : size - w] == MAT_EMPTY)).nonzero()[0]
            if s_off.size:
                s_abs = s_off + s0
                if is_winter:
                    frost_cand = s_abs[s_abs >= lake_crest_y * w]
                    if frost_cand.size:
                        f_hits = frost_cand[np_rng.random(frost_cand.size, dtype=np.float32) < np.float32(0.0052)]
                        if f_hits.size:
                            for ci in f_hits.tolist():
                                mat[ci] = MAT_ICE
                                var[ci] = int(rnd() * 4.0)
                                life[ci] = 90
                                wake3_idx(ci)
                if water_full:
                    e_hits = s_abs[np_rng.random(s_abs.size, dtype=np.float32) < np.float32(0.065)]
                    if e_hits.size:
                        for ci in e_hits.tolist():
                            if mat[ci] == MAT_WATER:
                                if rnd() < 0.30:
                                    mat[ci] = MAT_STEAM
                                    has_active_gas = True
                                else:
                                    mat[ci] = MAT_EMPTY
                                life[ci] = 28 + int(rnd() * 21.0)
                                wake3_idx(ci)
                else:
                    evap_p = (0.018 if water_over else 0.0018) * (0.25 if is_winter else 1.0)
                    e_hits = s_abs[np_rng.random(s_abs.size, dtype=np.float32) < np.float32(evap_p)]
                    if e_hits.size:
                        for ci in e_hits.tolist():
                            if mat[ci] == MAT_WATER:
                                mat[ci] = MAT_STEAM
                                var[ci] = int(rnd() * 4.0)
                                life[ci] = 34 + int(rnd() * 21.0)
                                has_active_gas = True
                                wake3_idx(ci)
            if water_full and h >= 5:
                b0 = (h - 4) * w
                d_off = ((mat_1d[b0:] == MAT_WATER) & (mat_1d[b0 - w : size - w] != MAT_EMPTY)).nonzero()[0]
                if d_off.size:
                    d_hits = d_off[np_rng.random(d_off.size, dtype=np.float32) < np.float32(0.028)]
                    if d_hits.size:
                        for off in d_hits.tolist():
                            ci = b0 + off
                            mat[ci] = MAT_EMPTY
                            wake3_idx(ci)

        # --- PASS 1: BOTTOM-TO-TOP ACTIVE CELLS (bytearray.find/rfind skips all sleeping & static cells!) ---
        find_awake = awake.find
        rfind_awake = awake.rfind

        for y in range(h_m1, -1, -1):
            if not awake_row[y]:
                continue
            awake_row[y] = 0
            row = y * w
            row_end = row + w
            ltr = ((y + tick) & 1) == 0
            idx = find_awake(1, row, row_end) if ltr else rfind_awake(1, row, row_end)

            while idx != -1:
                if updated[idx] == stamp:
                    # Just arrived here this tick: keep awake for next tick!
                    awake_row[y] = 1
                else:
                    awake[idx] = 0
                    m = mat[idx]
                    if wake_lut[m]:
                        x = idx - row

                        # --- WATER: shimmering cascading liquid ---
                        if m == MAT_WATER:
                            quenched = False
                            if has_lava or has_fire:
                                for ox, oy in ((0, 1), (-1, 0), (1, 0), (0, -1)):
                                    nx, ny = x + ox, y + oy
                                    if 0 <= nx < w and 0 <= ny < h:
                                        ni = ny * w + nx
                                        nm = mat[ni]
                                        if nm == MAT_LAVA:
                                            if rnd() < 0.62:
                                                mat[ni] = MAT_OBSIDIAN
                                                var[ni] = int(rnd() * 4.0)
                                                life[ni] = 72 + int(rnd() * 31.0)
                                            else:
                                                mat[ni] = MAT_STEAM
                                                life[ni] = 40 + int(rnd() * 25.0)
                                            mat[idx] = MAT_STEAM
                                            life[idx] = 42 + int(rnd() * 25.0)
                                            has_active_gas = True
                                            wake3(idx, y, x)
                                            wake3(ni, ny, nx)
                                            py = y - 1
                                            if py > 0:
                                                p_row = py * w
                                                for sx in (-1, 0, 1):
                                                    px = x + sx
                                                    if 0 <= px < w and mat[p_row + px] == MAT_EMPTY:
                                                        if sx == 0 or rnd() < 0.65:
                                                            mat[p_row + px] = MAT_EMBER if (sx == 0 and rnd() < 0.22) else MAT_STEAM
                                                            life[p_row + px] = 28 + int(rnd() * 27.0)
                                            quenched = True
                                            break
                                        if nm == MAT_FIRE:
                                            mat[ni] = MAT_STEAM
                                            life[ni] = 24 + int(rnd() * 19.0)
                                            has_active_gas = True
                                            wake3(ni, ny, nx)
                            if not quenched:
                                lv = life[idx]
                                cur_dir = -1 if (lv & _WATER_DIR_MASK) == 1 else 1

                                # Waterfall splash spray mist when foaming falling water lands on the lake
                                if (
                                    (lv & _WATER_FOAM_BIT) != 0
                                    and y >= lake_crest_y - 1
                                    and y < h_m1
                                    and mat[idx + w] == MAT_WATER
                                    and y > 1
                                    and mat[idx - w] == MAT_EMPTY
                                    and rnd() < 0.14
                                ):
                                    mat[idx - w] = MAT_STEAM
                                    var[idx - w] = int(rnd() * 4.0)
                                    life[idx - w] = 10 + int(rnd() * 9.0)
                                    has_active_gas = True

                                moved = False
                                if y < h_m1:
                                    below = idx + w
                                    bm = mat[below]
                                    if bm == MAT_EMPTY or bm == MAT_STEAM or bm == MAT_FIRE or bm == MAT_EMBER:
                                        if bm == MAT_FIRE:
                                            mat[idx] = MAT_STEAM
                                            life[idx] = 28
                                            has_active_gas = True
                                        else:
                                            mat[idx] = MAT_EMPTY
                                        mat[below] = MAT_WATER
                                        var[below] = var[idx]
                                        life[below] = (lv & _WATER_DIR_MASK) | _WATER_FOAM_BIT
                                        updated[below] = stamp
                                        awake[below] = 1
                                        awake_row[y + 1] = 1
                                        wake_src(idx, y, x)
                                        if x > 0 and mat[below - 1] == MAT_SOIL and life[below - 1] == 0:
                                            life[below - 1] = 1
                                        if x < w_m1 and mat[below + 1] == MAT_SOIL and life[below + 1] == 0:
                                            life[below + 1] = 1
                                        moved = True
                                    else:
                                        for dx in (cur_dir, -cur_dir):
                                            nx = x + dx
                                            if 0 <= nx < w:
                                                ni = below + dx
                                                nm = mat[ni]
                                                if nm == MAT_EMPTY or nm == MAT_STEAM:
                                                    mat[ni] = MAT_WATER
                                                    var[ni] = var[idx]
                                                    life[ni] = (1 if dx < 0 else 2) | _WATER_FOAM_BIT
                                                    mat[idx] = MAT_EMPTY
                                                    updated[ni] = stamp
                                                    awake[ni] = 1
                                                    awake_row[y + 1] = 1
                                                    wake_src(idx, y, x)
                                                    moved = True
                                                    break

                                if not moved:
                                    # Horizontal liquid dispersion (up to 3 cells so pools level cleanly!)
                                    for try_dir in (cur_dir, -cur_dir):
                                        best_nx = -1
                                        for step in (1, 2, 3):
                                            nx = x + try_dir * step
                                            if nx < 0 or nx >= w:
                                                break
                                            nm = mat[row + nx]
                                            if nm == MAT_EMPTY or nm == MAT_STEAM:
                                                best_nx = nx
                                                if y < h_m1 and mat[row + w + nx] == MAT_EMPTY:
                                                    break
                                            else:
                                                break
                                        if best_nx >= 0:
                                            ni = row + best_nx
                                            mat[ni] = MAT_WATER
                                            var[ni] = var[idx]
                                            life[ni] = 1 if try_dir < 0 else 2
                                            mat[idx] = MAT_EMPTY
                                            updated[ni] = stamp
                                            awake[ni] = 1
                                            awake_row[y] = 1
                                            wake_src(idx, y, x)
                                            if best_nx > 0 and mat[ni - 1] == MAT_SOIL and life[ni - 1] == 0:
                                                life[ni - 1] = 1
                                            if best_nx < w_m1 and mat[ni + 1] == MAT_SOIL and life[ni + 1] == 0:
                                                life[ni + 1] = 1
                                            moved = True
                                            break
                                    if not moved:
                                        life[idx] = lv & _WATER_DIR_MASK

                        # --- SAND: golden granular physics (45 deg dunes, sinks in water!) ---
                        elif m == MAT_SAND:
                            if y < h_m1:
                                below = idx + w
                                bm = mat[below]
                                if bm == MAT_EMPTY or bm >= 14:
                                    mat[below] = MAT_SAND
                                    var[below] = var[idx]
                                    life[below] = 0
                                    mat[idx] = MAT_EMPTY
                                    updated[below] = stamp
                                    awake[below] = 1
                                    awake_row[y + 1] = 1
                                    wake_src(idx, y, x)
                                elif bm == MAT_WATER:
                                    if rnd() < 0.72:
                                        mat[below] = MAT_SAND
                                        mat[idx] = MAT_WATER
                                        var[below], var[idx] = var[idx], var[below]
                                        life[below], life[idx] = 0, life[below]
                                        updated[below] = stamp
                                        updated[idx] = stamp
                                        wake3(idx, y, x)
                                        wake3(below, y + 1, x)
                                    else:
                                        awake[idx] = 1
                                        awake_row[y] = 1
                                else:
                                    d1 = -1 if ((x + y + tick) & 1) == 0 else 1
                                    stay_awake = False
                                    for dx in (d1, -d1):
                                        nx = x + dx
                                        if 0 <= nx < w:
                                            ni = below + dx
                                            nm = mat[ni]
                                            if nm == MAT_EMPTY or nm >= 14:
                                                mat[ni] = MAT_SAND
                                                var[ni] = var[idx]
                                                life[ni] = 0
                                                mat[idx] = MAT_EMPTY
                                                updated[ni] = stamp
                                                awake[ni] = 1
                                                awake_row[y + 1] = 1
                                                wake_src(idx, y, x)
                                                stay_awake = False
                                                break
                                            if nm == MAT_WATER:
                                                if rnd() < 0.45:
                                                    mat[ni] = MAT_SAND
                                                    mat[idx] = MAT_WATER
                                                    var[ni], var[idx] = var[idx], var[ni]
                                                    life[ni], life[idx] = 0, life[ni]
                                                    updated[ni] = stamp
                                                    updated[idx] = stamp
                                                    wake3(idx, y, x)
                                                    wake3(ni, y + 1, nx)
                                                    stay_awake = False
                                                    break
                                                stay_awake = True
                                    if stay_awake:
                                        awake[idx] = 1
                                        awake_row[y] = 1

                        # --- SOIL: cohesive fertile loam ---
                        elif m == MAT_SOIL:
                            if life[idx] == 0:
                                if (x > 0 and mat[idx - 1] == MAT_WATER) or (x < w_m1 and mat[idx + 1] == MAT_WATER):
                                    life[idx] = 1
                            if y < h_m1:
                                below = idx + w
                                bm = mat[below]
                                if bm == MAT_EMPTY or bm >= 14:
                                    mat[below] = MAT_SOIL
                                    var[below] = var[idx]
                                    life[below] = life[idx]
                                    mat[idx] = MAT_EMPTY
                                    updated[below] = stamp
                                    awake[below] = 1
                                    awake_row[y + 1] = 1
                                    wake_src(idx, y, x)
                                elif bm == MAT_WATER:
                                    if rnd() < 0.50:
                                        mat[below] = MAT_SOIL
                                        mat[idx] = MAT_WATER
                                        var[below], var[idx] = var[idx], var[below]
                                        life[below] = 1
                                        updated[below] = stamp
                                        updated[idx] = stamp
                                        wake3(idx, y, x)
                                        wake3(below, y + 1, x)
                                    else:
                                        awake[idx] = 1
                                        awake_row[y] = 1
                                else:
                                    d1 = -1 if ((x + tick) & 1) == 0 else 1
                                    nx1 = x + d1
                                    nx2 = x - d1
                                    if 0 <= nx1 < w and mat[below + d1] == MAT_EMPTY:
                                        if rnd() < 0.25:
                                            ni = below + d1
                                            mat[ni] = MAT_SOIL
                                            var[ni] = var[idx]
                                            life[ni] = life[idx]
                                            mat[idx] = MAT_EMPTY
                                            updated[ni] = stamp
                                            awake[ni] = 1
                                            awake_row[y + 1] = 1
                                            wake_src(idx, y, x)
                                        else:
                                            awake[idx] = 1
                                            awake_row[y] = 1
                                    elif 0 <= nx2 < w and mat[below - d1] == MAT_EMPTY:
                                        awake[idx] = 1
                                        awake_row[y] = 1

                        # --- FLOWER: stays nested on plant crown; drops gently if plant burns ---
                        elif m == MAT_FLOWER:
                            has_support = (
                                (y < h_m1 and (mat[idx + w] == MAT_PLANT or mat[idx + w] == MAT_SOIL or mat[idx + w] == MAT_STONE))
                                or (x > 0 and mat[idx - 1] == MAT_PLANT)
                                or (x < w_m1 and mat[idx + 1] == MAT_PLANT)
                            )
                            if not has_support:
                                if y < h_m1 and mat[idx + w] == MAT_EMPTY:
                                    mat[idx + w] = MAT_FLOWER
                                    life[idx + w] = life[idx]
                                    mat[idx] = MAT_EMPTY
                                    updated[idx + w] = stamp
                                    awake[idx + w] = 1
                                    awake_row[y + 1] = 1
                                    wake_src(idx, y, x)
                                elif rnd() < 0.15:
                                    mat[idx] = MAT_SEED
                                    life[idx] = 10
                                    awake[idx] = 1
                                    awake_row[y] = 1
                                else:
                                    awake[idx] = 1
                                    awake_row[y] = 1

                        # --- SNOW: gentle fluttering winter powder ---
                        elif m == MAT_SNOW:
                            melted = False
                            if has_heat:
                                if y > 0 and (mat[idx - w] == MAT_FIRE or mat[idx - w] == MAT_EMBER or mat[idx - w] == MAT_LAVA):
                                    melted = True
                                elif y < h_m1 and (mat[idx + w] == MAT_FIRE or mat[idx + w] == MAT_LAVA):
                                    melted = True
                                elif (x > 0 and (mat[idx - 1] == MAT_FIRE or mat[idx - 1] == MAT_LAVA)) or (
                                    x < w_m1 and (mat[idx + 1] == MAT_FIRE or mat[idx + 1] == MAT_LAVA)
                                ):
                                    melted = True
                            if melted:
                                if rnd() < 0.65:
                                    mat[idx] = MAT_STEAM
                                    life[idx] = 26
                                    has_active_gas = True
                                else:
                                    mat[idx] = MAT_WATER
                                    life[idx] = 2
                                wake3(idx, y, x)
                            elif y < h_m1:
                                below = idx + w
                                bm = mat[below]
                                if bm == MAT_EMPTY:
                                    if rnd() < 0.50:
                                        drift = 0
                                        if rnd() < 0.36:
                                            d = -1 if rnd() < 0.5 else 1
                                            if 0 <= x + d < w and mat[below + d] == MAT_EMPTY:
                                                drift = d
                                        ni = below + drift
                                        mat[ni] = MAT_SNOW
                                        var[ni] = var[idx]
                                        life[ni] = life[idx]
                                        mat[idx] = MAT_EMPTY
                                        updated[ni] = stamp
                                        awake[ni] = 1
                                        awake_row[y + 1] = 1
                                        wake_src(idx, y, x)
                                    else:
                                        awake[idx] = 1
                                        awake_row[y] = 1
                                elif bm == MAT_WATER:
                                    if is_winter and rnd() < 0.22:
                                        mat[idx] = MAT_ICE
                                        life[idx] = 90
                                    else:
                                        mat[idx] = MAT_EMPTY
                                    wake_src(idx, y, x)
                                elif bm == MAT_ICE and y > 1 and mat[idx - w] == MAT_SNOW:
                                    mat[idx] = MAT_EMPTY
                                    wake_src(idx, y, x)
                                else:
                                    d1 = -1 if ((x + tick) & 1) == 0 else 1
                                    nx1 = x + d1
                                    nx2 = x - d1
                                    can1 = 0 <= nx1 < w and mat[below + d1] == MAT_EMPTY
                                    can2 = 0 <= nx2 < w and mat[below - d1] == MAT_EMPTY
                                    if can1 or can2:
                                        if rnd() < 0.42:
                                            dx = d1 if can1 else -d1
                                            ni = below + dx
                                            mat[ni] = MAT_SNOW
                                            var[ni] = var[idx]
                                            life[ni] = life[idx]
                                            mat[idx] = MAT_EMPTY
                                            updated[ni] = stamp
                                            awake[ni] = 1
                                            awake_row[y + 1] = 1
                                            wake_src(idx, y, x)
                                        else:
                                            awake[idx] = 1
                                            awake_row[y] = 1

                        # --- LAVA: sluggish incandescent molten magma ---
                        elif m == MAT_LAVA:
                            quenched = False
                            for ox, oy in ((0, 1), (-1, 0), (1, 0), (0, -1)):
                                nx, ny = x + ox, y + oy
                                if 0 <= nx < w and 0 <= ny < h:
                                    ni = ny * w + nx
                                    nm = mat[ni]
                                    if nm == MAT_WATER:
                                        if rnd() < 0.62:
                                            mat[idx] = MAT_OBSIDIAN
                                            life[idx] = 74 + int(rnd() * 29.0)
                                        else:
                                            mat[idx] = MAT_STEAM
                                            life[idx] = 42 + int(rnd() * 25.0)
                                        mat[ni] = MAT_STEAM
                                        life[ni] = 42 + int(rnd() * 25.0)
                                        has_active_gas = True
                                        wake3(idx, y, x)
                                        wake3(ni, ny, nx)
                                        py = ny - 1
                                        if py > 0:
                                            p_row = py * w
                                            for sx in (-1, 0, 1):
                                                px = nx + sx
                                                if 0 <= px < w and mat[p_row + px] == MAT_EMPTY:
                                                    if sx == 0 or rnd() < 0.70:
                                                        mat[p_row + px] = MAT_STEAM
                                                        life[p_row + px] = 32 + int(rnd() * 25.0)
                                        quenched = True
                                        break
                                    if nm == MAT_PLANT or nm == MAT_FLOWER or nm == MAT_SEED:
                                        mat[ni] = MAT_FIRE
                                        life[ni] = 20 + int(rnd() * 11.0)
                                        has_active_gas = True
                                        wake3(ni, ny, nx)
                                    elif nm == MAT_SNOW or nm == MAT_ICE:
                                        mat[ni] = MAT_STEAM
                                        life[ni] = 28 + int(rnd() * 19.0)
                                        has_active_gas = True
                                        wake3(ni, ny, nx)
                                    elif nm == MAT_CRYSTAL:
                                        mat[ni] = MAT_OBSIDIAN
                                        life[ni] = 65
                                        wake3(ni, ny, nx)
                            if not quenched:
                                if y > 1 and mat[idx - w] == MAT_EMPTY:
                                    over_obs = y < h_m1 and mat[idx + w] == MAT_OBSIDIAN
                                    if over_obs and rnd() < 0.14:
                                        mat[idx - w] = MAT_STEAM
                                        var[idx - w] = int(rnd() * 4.0)
                                        life[idx - w] = 30 + int(rnd() * 23.0)
                                        has_active_gas = True
                                    elif rnd() < 0.055:
                                        mat[idx - w] = MAT_EMBER if rnd() < 0.55 else MAT_FIRE
                                        var[idx - w] = int(rnd() * 4.0)
                                        life[idx - w] = 14 + int(rnd() * 13.0)
                                        has_active_gas = True

                                lv = life[idx]
                                cool_step = 1 if (ep != 'volcano' or self.__lava_budget <= 0) else 0
                                if lv <= cool_step:
                                    if rnd() < 0.65:
                                        mat[idx] = MAT_OBSIDIAN
                                        life[idx] = 58 + int(rnd() * 29.0)
                                    else:
                                        mat[idx] = MAT_ASH
                                        life[idx] = 0
                                    wake3(idx, y, x)
                                else:
                                    if cool_step and (tick & 1) == 0:
                                        life[idx] = lv - 1

                                    moved = False
                                    if rnd() <= 0.58:
                                        if y < h_m1:
                                            below = idx + w
                                            bm = mat[below]
                                            if bm == MAT_EMPTY or bm >= 14:
                                                mat[below] = MAT_LAVA
                                                var[below] = var[idx]
                                                life[below] = life[idx]
                                                mat[idx] = MAT_EMPTY
                                                updated[below] = stamp
                                                wake3(idx, y, x)
                                                wake3(below, y + 1, x)
                                                moved = True
                                            else:
                                                d1 = -1 if ((x + tick) & 1) == 0 else 1
                                                for dx in (d1, -d1):
                                                    nx = x + dx
                                                    if 0 <= nx < w:
                                                        ni = below + dx
                                                        if mat[ni] == MAT_EMPTY or mat[ni] >= 14:
                                                            mat[ni] = MAT_LAVA
                                                            var[ni] = var[idx]
                                                            life[ni] = life[idx]
                                                            mat[idx] = MAT_EMPTY
                                                            updated[ni] = stamp
                                                            wake3(idx, y, x)
                                                            wake3(ni, y + 1, nx)
                                                            moved = True
                                                            break
                                        if not moved:
                                            d1 = -1 if ((x + y + tick) & 1) == 0 else 1
                                            for dx in (d1, -d1):
                                                best_nx = -1
                                                for step in (1, 2):
                                                    nx = x + dx * step
                                                    if 0 <= nx < w and mat[row + nx] == MAT_EMPTY:
                                                        best_nx = nx
                                                        if y < h_m1 and mat[row + w + nx] == MAT_EMPTY:
                                                            break
                                                    else:
                                                        break
                                                if best_nx >= 0:
                                                    ni = row + best_nx
                                                    mat[ni] = MAT_LAVA
                                                    var[ni] = var[idx]
                                                    life[ni] = life[idx]
                                                    mat[idx] = MAT_EMPTY
                                                    updated[ni] = stamp
                                                    wake3(idx, y, x)
                                                    wake3(ni, y, best_nx)
                                                    moved = True
                                                    break
                                    if not moved:
                                        awake[idx] = 1
                                        awake_row[y] = 1

                        # --- ASH: light drifting fertilizing powder ---
                        elif m == MAT_ASH:
                            if y < h_m1:
                                below = idx + w
                                bm = mat[below]
                                if bm == MAT_EMPTY:
                                    if rnd() < 0.72:
                                        drift = 0
                                        if rnd() < 0.28:
                                            d = -1 if rnd() < 0.5 else 1
                                            if 0 <= x + d < w and mat[below + d] == MAT_EMPTY:
                                                drift = d
                                        ni = below + drift
                                        mat[ni] = MAT_ASH
                                        var[ni] = var[idx]
                                        mat[idx] = MAT_EMPTY
                                        updated[ni] = stamp
                                        awake[ni] = 1
                                        awake_row[y + 1] = 1
                                        wake_src(idx, y, x)
                                    else:
                                        awake[idx] = 1
                                        awake_row[y] = 1
                                elif bm == MAT_WATER:
                                    mat[idx] = MAT_SOIL
                                    life[idx] = 1
                                    wake3(idx, y, x)
                                else:
                                    d1 = -1 if ((x + tick) & 1) == 0 else 1
                                    for dx in (d1, -d1):
                                        nx = x + dx
                                        if 0 <= nx < w and mat[below + dx] == MAT_EMPTY:
                                            ni = below + dx
                                            mat[ni] = MAT_ASH
                                            var[ni] = var[idx]
                                            mat[idx] = MAT_EMPTY
                                            updated[ni] = stamp
                                            awake[ni] = 1
                                            awake_row[y + 1] = 1
                                            wake_src(idx, y, x)
                                            break

                        # --- SEED: falls from sky and germinates on fertile soil/ash ---
                        elif m == MAT_SEED:
                            if y < h_m1:
                                below = idx + w
                                bm = mat[below]
                                if bm == MAT_EMPTY or bm == MAT_STEAM:
                                    mat[below] = MAT_SEED
                                    var[below] = var[idx]
                                    life[below] = life[idx]
                                    mat[idx] = MAT_EMPTY
                                    updated[below] = stamp
                                    awake[below] = 1
                                    awake_row[y + 1] = 1
                                    wake_src(idx, y, x)
                                elif bm == MAT_WATER:
                                    if rnd() < 0.65:
                                        mat[below] = MAT_SEED
                                        mat[idx] = MAT_WATER
                                        life[below], life[idx] = life[idx], life[below]
                                        updated[below] = stamp
                                        updated[idx] = stamp
                                        wake3(idx, y, x)
                                        wake3(below, y + 1, x)
                                    else:
                                        awake[idx] = 1
                                        awake_row[y] = 1
                                elif bm == MAT_SOIL or bm == MAT_ASH:
                                    mat[idx] = MAT_PLANT
                                    var[idx] = int(rnd() * 4.0)
                                    life[idx] = (10 + int(rnd() * 7.0)) if bm == MAT_ASH else (8 + int(rnd() * 6.0))
                                    if bm == MAT_ASH:
                                        mat[below] = MAT_SOIL
                                        life[below] = 1
                                    wake3(idx, y, x)
                                elif bm == MAT_SAND and rnd() < 0.22:
                                    mat[idx] = MAT_PLANT
                                    life[idx] = 5 + int(rnd() * 5.0)
                                    wake3(idx, y, x)
                                else:
                                    d1 = -1 if ((x + tick) & 1) == 0 else 1
                                    nx = x + d1
                                    if 0 <= nx < w and mat[below + d1] == MAT_EMPTY:
                                        ni = below + d1
                                        mat[ni] = MAT_SEED
                                        life[ni] = life[idx]
                                        mat[idx] = MAT_EMPTY
                                        updated[ni] = stamp
                                        awake[ni] = 1
                                        awake_row[y + 1] = 1
                                        wake_src(idx, y, x)
                                    elif rnd() < 0.03:
                                        mat[idx] = MAT_EMPTY
                                        wake_src(idx, y, x)
                                    else:
                                        awake[idx] = 1
                                        awake_row[y] = 1

                idx = find_awake(1, idx + 1, row_end) if ltr else rfind_awake(1, row, idx)

        # --- PASS 2A: ULTRA-FAST TOP-BAND VECTORIZED CLOUD PRECIPITATION, ORPHAN CULL & DECAY ---
        if counts[MAT_CLOUD]:
            c_rows = self.__cloud_rows
            m_top = mat_v[:c_rows]
            is_c = m_top == MAT_CLOUD
            if is_c.any():
                has_nb = self.__cloud_nb
                has_nb.fill(False)
                if w >= 2:
                    has_nb[:, 1:] |= is_c[:, :-1]
                    has_nb[:, :-1] |= is_c[:, 1:]
                if c_rows >= 2:
                    has_nb[1:, :] |= is_c[:-1, :]
                    has_nb[:-1, :] |= is_c[1:, :]
                orphans = (is_c & ~has_nb).ravel().nonzero()[0]
                if orphans.size:
                    cull = orphans[np_rng.random(orphans.size, dtype=np.float32) < np.float32(0.14)]
                    if cull.size:
                        for ci in cull.tolist():
                            mat[ci] = MAT_EMPTY

                rain_rows = min(c_rows, h - 2)
                if rain_rows > 0:
                    rain_p = 0.018 if (ep == 'wildfire' and self.__wildfire_rain_started) else (0.008 if ep == 'winter' else 0.0045)
                    r_cand = (
                        is_c[:rain_rows]
                        & (life_v[:rain_rows] > 28)
                        & (mat_v[1 : rain_rows + 1] == MAT_EMPTY)
                    ).ravel().nonzero()[0]
                    if r_cand.size:
                        r_hits = r_cand[np_rng.random(r_cand.size, dtype=np.float32) < np.float32(rain_p)]
                        if r_hits.size:
                            for ci in r_hits.tolist():
                                if mat[ci] != MAT_CLOUD:
                                    continue
                                lv = life[ci]
                                if ep == 'winter' and counts[MAT_SNOW] < max_snow:
                                    mat[ci + w] = MAT_SNOW
                                    life[ci + w] = 60
                                    life[ci] = max(1, lv - 16)
                                    wake3_idx(ci + w)
                                elif ep != 'winter' and water_cnt < max_water:
                                    mat[ci + w] = MAT_WATER
                                    var[ci + w] = int(rnd() * 4.0)
                                    life[ci + w] = (1 if rnd() < 0.5 else 2) | _WATER_FOAM_BIT
                                    life[ci] = max(1, lv - 22)
                                    updated[ci + w] = stamp
                                    wake3_idx(ci + w)

                c_all = is_c.ravel().nonzero()[0]
                d_hits = c_all[np_rng.random(c_all.size, dtype=np.float32) < np.float32(0.010)]
                if d_hits.size:
                    for ci in d_hits.tolist():
                        if mat[ci] == MAT_CLOUD:
                            lv = life[ci]
                            if lv <= 2:
                                mat[ci] = MAT_EMPTY
                            else:
                                life[ci] = lv - 1

        # --- PASS 2B: SPARSE TOP-TO-BOTTOM RISING GASES & FLAMES (STEAM, FIRE, EMBER ONLY) ---
        if has_active_gas:
            gas_idxs = ((mat_1d == MAT_STEAM) | (mat_1d >= MAT_FIRE)).nonzero()[0].tolist()
            for idx in gas_idxs:
                if updated[idx] == stamp:
                    continue
                m = mat[idx]
                y = idx // w
                x = idx - y * w

                # --- STEAM: buoyant rising mist that condenses onto clouds ---
                if m == MAT_STEAM:
                    lv = life[idx]
                    if lv <= 1:
                        mat[idx] = MAT_EMPTY
                        continue
                    life[idx] = lv - 1

                    if y <= cloud_ceil:
                        near_cloud = (
                            (x > 0 and mat[idx - 1] == MAT_CLOUD)
                            or (x < w_m1 and mat[idx + 1] == MAT_CLOUD)
                            or (y > 0 and mat[idx - w] == MAT_CLOUD)
                        )
                        if counts[MAT_CLOUD] < max_clouds_cap:
                            if (near_cloud and rnd() < 0.45) or (y <= 1 and rnd() < 0.08):
                                mat[idx] = MAT_CLOUD
                                var[idx] = int(rnd() * 4.0)
                                life[idx] = 55 + int(rnd() * 46.0)
                                continue
                        if y == 0 and rnd() < 0.35:
                            mat[idx] = MAT_EMPTY
                            continue

                    if y > 0:
                        above = idx - w
                        if mat[above] == MAT_EMPTY and rnd() < 0.72:
                            drift = 0
                            if rnd() < 0.34:
                                d = -1 if rnd() < 0.5 else 1
                                if 0 <= x + d < w and mat[above + d] == MAT_EMPTY:
                                    drift = d
                            ni = above + drift
                            mat[ni] = MAT_STEAM
                            var[ni] = var[idx]
                            life[ni] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[ni] = stamp
                            continue
                        d1 = -1 if ((x + tick) & 1) == 0 else 1
                        moved = False
                        for dx in (d1, -d1):
                            nx = x + dx
                            if 0 <= nx < w and mat[above + dx] == MAT_EMPTY:
                                ni = above + dx
                                mat[ni] = MAT_STEAM
                                var[ni] = var[idx]
                                life[ni] = life[idx]
                                mat[idx] = MAT_EMPTY
                                updated[ni] = stamp
                                moved = True
                                break
                        if not moved and rnd() < 0.35:
                            nx = x + d1
                            if 0 <= nx < w and mat[y * w + nx] == MAT_EMPTY:
                                ni = y * w + nx
                                mat[ni] = MAT_STEAM
                                var[ni] = var[idx]
                                life[ni] = life[idx]
                                mat[idx] = MAT_EMPTY
                                updated[ni] = stamp
                    continue

                # --- FIRE: rising flickering flame that sweeps dramatically across canopy ---
                if m == MAT_FIRE:
                    lv = life[idx]
                    if lv <= 1:
                        r_end = rnd()
                        if r_end < 0.24:
                            mat[idx] = MAT_ASH
                            var[idx] = int(rnd() * 4.0)
                            life[idx] = 0
                            wake3(idx, y, x)
                        elif r_end < 0.46:
                            mat[idx] = MAT_STEAM
                            var[idx] = int(rnd() * 4.0)
                            life[idx] = 14 + int(rnd() * 11.0)
                        else:
                            mat[idx] = MAT_EMPTY
                        continue

                    extinguished = False
                    near_fuel = False
                    for ox, oy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
                        nx, ny = x + ox, y + oy
                        if 0 <= nx < w and 0 <= ny < h:
                            ni = ny * w + nx
                            nm = mat[ni]
                            if nm == MAT_WATER or nm == MAT_SNOW:
                                mat[idx] = MAT_STEAM
                                life[idx] = 22 + int(rnd() * 17.0)
                                wake3(ni, ny, nx)
                                extinguished = True
                                break
                            if nm == MAT_PLANT or nm == MAT_FLOWER or nm == MAT_SEED:
                                near_fuel = True
                                if rnd() < 0.48:
                                    mat[ni] = MAT_FIRE
                                    var[ni] = int(rnd() * 4.0)
                                    life[ni] = 20 + int(rnd() * 13.0)
                                    updated[ni] = stamp
                                    wake3(ni, ny, nx)
                                    if ny > 1 and mat[ni - w] == MAT_EMPTY and rnd() < 0.42:
                                        mat[ni - w] = MAT_EMBER
                                        life[ni - w] = 20 + int(rnd() * 17.0)
                                        updated[ni - w] = stamp
                    if extinguished:
                        continue

                    decay = 1 if (near_fuel or rnd() < 0.65) else 2
                    life[idx] = max(1, lv - decay)

                    if y > 1 and mat[idx - w] == MAT_EMPTY and lv > 12 and rnd() < 0.16:
                        mat[idx - w] = MAT_EMBER
                        var[idx - w] = int(rnd() * 4.0)
                        life[idx - w] = 22 + int(rnd() * 17.0)
                        updated[idx - w] = stamp
                    elif y > 0 and rnd() < (0.42 if near_fuel else 0.72):
                        dx = 0 if rnd() < 0.55 else (-1 if rnd() < 0.5 else 1)
                        nx = x + dx
                        if 0 <= nx < w:
                            ni = (y - 1) * w + nx
                            if mat[ni] == MAT_EMPTY:
                                mat[ni] = MAT_FIRE
                                var[ni] = int(rnd() * 4.0)
                                life[ni] = life[idx]
                                mat[idx] = MAT_EMPTY
                                updated[ni] = stamp
                    continue

                # --- EMBER: bright glowing rising sparks ---
                if m == MAT_EMBER:
                    lv = life[idx]
                    if lv <= 1 or y == 0:
                        mat[idx] = MAT_EMPTY
                        continue
                    life[idx] = lv - 1
                    dx = wind_dir if rnd() < 0.45 else (-1 if rnd() < 0.5 else 1)
                    nx = x + (dx if rnd() < 0.65 else 0)
                    ny = y - (1 if rnd() < 0.72 else 0)
                    if 0 <= nx < w and 0 <= ny < h:
                        ni = ny * w + nx
                        nm = mat[ni]
                        if nm == MAT_EMPTY:
                            mat[ni] = MAT_EMBER
                            var[ni] = var[idx]
                            life[ni] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[ni] = stamp
                        elif (nm == MAT_PLANT or nm == MAT_FLOWER) and rnd() < 0.28:
                            mat[ni] = MAT_FIRE
                            life[ni] = 18 + int(rnd() * 11.0)
                            mat[idx] = MAT_EMPTY
                            wake3(ni, ny, nx)
                        elif nm == MAT_WATER:
                            mat[idx] = MAT_STEAM
                            life[idx] = 18

        self.__counts = np.bincount(mat_1d, minlength=_NUM_MATERIALS).tolist()

    # ------------------------------------------------------------------
    # ATMOSPHERIC & LUMINOUS VECTORIZED RENDERING
    # ------------------------------------------------------------------

    def __sample_sky(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        p = self.__sky_phase
        kf_p = _SKY_KF_P
        for i in range(len(kf_p) - 1):
            p0 = kf_p[i]
            p1 = kf_p[i + 1]
            if p0 <= p <= p1:
                u = (p - p0) / max(1e-6, p1 - p0)
                u = u * u * (3.0 - 2.0 * u)
                inv = 1.0 - u
                u32 = np.float32(u)
                inv32 = np.float32(inv)
                return (
                    _SKY_KF_TOP[i] * inv32 + _SKY_KF_TOP[i + 1] * u32,
                    _SKY_KF_MID[i] * inv32 + _SKY_KF_MID[i + 1] * u32,
                    _SKY_KF_HOR[i] * inv32 + _SKY_KF_HOR[i + 1] * u32,
                    _SKY_KF_STAR[i] * inv + _SKY_KF_STAR[i + 1] * u,
                    _SKY_KF_SUN[i] * inv + _SKY_KF_SUN[i + 1] * u,
                    _SKY_KF_MOON[i] * inv + _SKY_KF_MOON[i + 1] * u,
                )
        return (
            _SKY_KF_TOP[0],
            _SKY_KF_MID[0],
            _SKY_KF_HOR[0],
            _SKY_KF_STAR[0],
            _SKY_KF_SUN[0],
            _SKY_KF_MOON[0],
        )

    def __render_frame(self):
        w, h = self.__w, self.__h
        now = self.__time
        canvas = self.__canvas
        canvas_1d = self.__canvas_1d
        glow = self.__glow
        glow_1d = self.__glow_1d
        mat_1d = self.__mat_1d
        var_1d = self.__var_1d
        life_1d = self.__life_1d
        counts = self.__counts
        storm = self.__storm_darkness

        # 1. Cached atmospheric sky gradient + Sun/Moon backdrop (recomputed every ~4 ticks!)
        if (
            self.__sky_cache_dirty
            or abs(self.__sky_phase - self.__cached_sky_phase) >= 0.0012
            or abs(storm - self.__cached_storm) >= 0.004
        ):
            top_c, mid_c, hor_c, star_vis, sun_vis, moon_vis = self.__sample_sky()
            if storm > 0.01:
                s68 = np.float32(storm * 0.68)
                s62 = np.float32(storm * 0.62)
                s58 = np.float32(storm * 0.58)
                top_c = top_c * (np.float32(1.0) - s68) + _STORM_TINT * s68
                mid_c = mid_c * (np.float32(1.0) - s62) + _STORM_TINT * s62
                hor_c = hor_c * (np.float32(1.0) - s58) + _STORM_TINT * s58
                damp = max(0.0, 1.0 - storm * 1.4)
                star_vis *= damp
                sun_vis *= damp

            mid_idx = self.__sky_mid_idx
            sky_rows = self.__sky_rows
            sky_rows[:mid_idx] = self.__sky_inv_up * top_c + self.__sky_u_up * mid_c
            sky_rows[mid_idx:] = self.__sky_inv_lo * mid_c + self.__sky_u_lo * hor_c
            sky_cache = self.__sky_cache
            sky_cache[:] = sky_rows[:, np.newaxis, :]

            if sun_vis > 0.08:
                sun_arc = max(0.0, min(1.0, self.__sky_phase / 0.48))
                sx = w * (0.76 - sun_arc * 0.50)
                sy = h * (0.28 - 0.14 * math.sin(sun_arc * math.pi))
                r_box = self.__sun_r_halo * 2.0
                x0, x1 = max(0, int(sx - r_box)), min(w, int(sx + r_box) + 1)
                y0, y1 = max(0, int(sy - r_box)), min(h, int(sy + r_box) + 1)
                if x1 > x0 and y1 > y0:
                    dx = self.__gx_1d[x0:x1] - np.float32(sx)
                    dy = self.__gy_1d[y0:y1] - np.float32(sy)
                    d2 = (dy * dy)[:, np.newaxis] + (dx * dx)[np.newaxis, :]
                    halo = np.exp(d2 * self.__sun_inv_r2) * np.float32(0.45 * sun_vis)
                    core = ((self.__sun_core_r - np.sqrt(d2)) * np.float32(1.25)).clip(0.0, 1.0) * np.float32(0.85 * sun_vis)
                    sky_cache[y0:y1, x0:x1, :] += _SUN_RGB * (halo + core)[:, :, np.newaxis]

            if moon_vis > 0.08:
                moon_arc = max(0.0, min(1.0, (self.__sky_phase - 0.42) / 0.52))
                mx = w * (0.74 - moon_arc * 0.48)
                my = h * (0.26 - 0.13 * math.sin(moon_arc * math.pi))
                r_box = self.__moon_r * 2.5
                x0, x1 = max(0, int(mx - r_box)), min(w, int(mx + r_box) + 1)
                y0, y1 = max(0, int(my - r_box)), min(h, int(my + r_box) + 1)
                if x1 > x0 and y1 > y0:
                    dx = self.__gx_1d[x0:x1] - np.float32(mx)
                    dy = self.__gy_1d[y0:y1] - np.float32(my)
                    d2 = (dy * dy)[:, np.newaxis] + (dx * dx)[np.newaxis, :]
                    halo = np.exp(d2 * self.__moon_inv_r2) * np.float32(0.30 * moon_vis)
                    core = ((np.float32(1.55) - np.sqrt(d2)) * np.float32(1.0 / 0.85)).clip(0.0, 1.0) * np.float32(0.88 * moon_vis)
                    sky_cache[y0:y1, x0:x1, :] += _MOON_RGB * (halo + core)[:, :, np.newaxis]

            self.__cached_sky_phase = self.__sky_phase
            self.__cached_storm = storm
            self.__cached_hor_c = hor_c
            self.__cached_star_vis = star_vis
            self.__sky_cache_dirty = False

        np.copyto(canvas, self.__sky_cache)
        hor_c = self.__cached_hor_c
        star_vis = self.__cached_star_vis

        # Vectorized twinkling night stars on empty sky pixels
        if star_vis > 0.05 and self.__star_idx.size:
            empty_s = (mat_1d[self.__star_idx] == MAT_EMPTY).nonzero()[0]
            if empty_s.size:
                s_idx = self.__star_idx[empty_s]
                tw = (
                    (np.float32(0.52) + np.float32(0.48) * np.sin(self.__star_spd[empty_s] * np.float32(now) + self.__star_phase[empty_s]))
                    * np.float32(star_vis)
                )[:, np.newaxis]
                canvas_1d[s_idx] += self.__star_base_tint[empty_s] * tw

        # 2. Sparse Count-Gated Material Shading & Direct-to-Canvas Compositing
        above_1d = self.__above_1d
        below_1d = self.__below_1d
        above_1d[w:] = mat_1d[:-w]
        below_1d[:-w] = mat_1d[w:]

        if self.__stone_dirty:
            st_idx = (mat_1d == MAT_STONE).nonzero()[0]
            base_rgb = _LUT_STONE[var_1d[st_idx]] * self.__strata_1d[st_idx]
            surf_mask = above_1d[st_idx] != MAT_STONE
            surf_idx = st_idx[surf_mask]
            surf_base = base_rgb[surf_mask]
            variants = np.empty((3, surf_idx.size, 3), dtype=np.float32)
            variants[0] = surf_base
            variants[1] = surf_base * np.float32(1.24) + _STONE_RIM_ADD
            variants[2] = surf_base * np.float32(0.78) + _STONE_WET_ADD
            self.__stone_idx = st_idx
            self.__stone_base_rgb = base_rgb
            self.__stone_surf_idx = surf_idx
            self.__stone_surf_variants = variants
            self.__stone_surf_arange = np.arange(surf_idx.size, dtype=np.intp)
            self.__stone_dirty = False

        # STONE: single-copy strata base + branchless 3-state surface lookup!
        s_idx = self.__stone_idx
        if s_idx.size:
            canvas_1d[s_idx] = self.__stone_base_rgb
            surf_idx = self.__stone_surf_idx
            if surf_idx.size:
                canvas_1d[surf_idx] = self.__stone_surf_variants[
                    _STONE_STATE_LUT[above_1d[surf_idx]], self.__stone_surf_arange
                ]

        # Simple opaque grain materials (direct LUT write, zero temp masks!)
        if counts[MAT_SAND]:
            idx = (mat_1d == MAT_SAND).nonzero()[0]
            canvas_1d[idx] = _LUT_SAND[var_1d[idx]]
        if counts[MAT_SNOW]:
            idx = (mat_1d == MAT_SNOW).nonzero()[0]
            canvas_1d[idx] = _LUT_SNOW[var_1d[idx]]
        if counts[MAT_ASH]:
            idx = (mat_1d == MAT_ASH).nonzero()[0]
            canvas_1d[idx] = _LUT_ASH[var_1d[idx]]
        if counts[MAT_SEED]:
            idx = (mat_1d == MAT_SEED).nonzero()[0]
            canvas_1d[idx] = _LUT_SEED[var_1d[idx]]

        # SOIL: single 16-entry LUT lookup for (moist, rim, var)!
        if counts[MAT_SOIL]:
            idx = (mat_1d == MAT_SOIL).nonzero()[0]
            soil_key = (
                ((life_1d[idx] > 0).astype(np.intp) << 3)
                | (_IS_ABOVE_EMPTY_LUT[above_1d[idx]].astype(np.intp) << 2)
                | var_1d[idx]
            )
            canvas_1d[idx] = _LUT_SOIL_SHADED[soil_key]

        # PLANT: single 12-entry LUT lookup for (normal/tip/trunk, var)!
        if counts[MAT_PLANT]:
            idx = (mat_1d == MAT_PLANT).nonzero()[0]
            ab = above_1d[idx]
            state = _IS_ABOVE_EMPTY_LUT[ab].astype(np.intp)
            trunk = (ab == MAT_PLANT) & (below_1d[idx] == MAT_PLANT)
            state[trunk] = 2
            canvas_1d[idx] = _LUT_PLANT_SHADED[(state << 2) | var_1d[idx]]

        # FLOWER: crisp jewel blossoms
        if counts[MAT_FLOWER]:
            idx = (mat_1d == MAT_FLOWER).nonzero()[0]
            canvas_1d[idx] = _FLOWER_COLORS[life_1d[idx] & 3]

        # Track whether any emissive pixels need the 1-pixel glow halo
        has_glow = False

        # OBSIDIAN: gleaming volcanic glass + LUT-indexed radiant cooling violet-magenta glow!
        if counts[MAT_OBSIDIAN]:
            idx = (mat_1d == MAT_OBSIDIAN).nonzero()[0]
            c = _LUT_OBSIDIAN[var_1d[idx]]
            lv = life_1d[idx]
            hot_pos = (lv > 0).nonzero()[0]
            if hot_pos.size:
                hlv = lv[hot_pos]
                c[hot_pos] = c[hot_pos] * _OBS_INV_HEAT_LUT[hlv] + _OBS_GLOW_COL_LUT[hlv]
                if not has_glow:
                    glow.fill(0.0)
                    has_glow = True
                glow_1d[idx[hot_pos]] = _OBS_GLOW44_LUT[hlv]
            rim_pos = (_IS_ABOVE_EMPTY_LUT[above_1d[idx]] & (lv == 0)).nonzero()[0]
            if rim_pos.size:
                c[rim_pos] += _OBS_RIM_ADD
            canvas_1d[idx] = c

        # CRYSTAL: cyan-aqua vs amethyst-magenta facets with animated diamond twinkle + glow!
        if counts[MAT_CRYSTAL]:
            idx = (mat_1d == MAT_CRYSTAL).nonzero()[0]
            c = _LUT_CRYSTAL[var_1d[idx]]
            is_am = (life_1d[idx] & 1) == 1
            am_pos = is_am.nonzero()[0]
            if am_pos.size:
                c[am_pos] = _CRYS_AMETHYST + (var_1d[idx[am_pos], np.newaxis].astype(np.float32) * np.float32(8.0))
            glint_pos = (np.sin(self.__crys_phase_1d[idx] + np.float32(now * 4.8)) > np.float32(0.78)).nonzero()[0]
            if glint_pos.size:
                c[glint_pos] = _CRYS_GLINT
            canvas_1d[idx] = c
            if not has_glow:
                glow.fill(0.0)
                has_glow = True
            if am_pos.size:
                glow_1d[idx[am_pos]] = _GLOW_CRYS_AM_44
            cy_pos = (~is_am).nonzero()[0]
            if cy_pos.size:
                glow_1d[idx[cy_pos]] = _GLOW_CRYS_CY_44

        # LAVA: incandescent pulsing molten core & deep crimson crust + warm glow!
        if counts[MAT_LAVA]:
            idx = (mat_1d == MAT_LAVA).nonzero()[0]
            p = self.__lava_phase_1d[idx] - np.float32(now * 4.2) + var_1d[idx].astype(np.float32) * np.float32(1.4)
            np.sin(p, out=p)
            p *= np.float32(0.5)
            p += np.float32(0.5)
            p3 = p[:, np.newaxis]
            c = _LAVA_CRUST * (np.float32(1.0) - p3) + _LAVA_CORE * p3
            surf_pos = _IS_ABOVE_OPEN_LUT[above_1d[idx]].nonzero()[0]
            if surf_pos.size:
                c[surf_pos] += _LAVA_SURF_ADD
            canvas_1d[idx] = c
            if not has_glow:
                glow.fill(0.0)
                has_glow = True
            glow_1d[idx] = _GLOW_LAVA_44

        # FIRE: 1-lookup temperature ramp + glow!
        if counts[MAT_FIRE]:
            idx = (mat_1d == MAT_FIRE).nonzero()[0]
            canvas_1d[idx] = _FIRE_COLOR_LUT[life_1d[idx]]
            if not has_glow:
                glow.fill(0.0)
                has_glow = True
            glow_1d[idx] = _GLOW_FIRE_44

        # EMBER: 1-lookup flickering hot gold sparks + glow!
        if counts[MAT_EMBER]:
            idx = (mat_1d == MAT_EMBER).nonzero()[0]
            canvas_1d[idx] = _EMBER_COLOR_LUT[life_1d[idx]]
            if not has_glow:
                glow.fill(0.0)
                has_glow = True
            glow_1d[idx] = _GLOW_EMBER_44

        # WATER: pre-scaled 0.86 opacity, in-place shimmer, sparkling white-cyan waterfall foam!
        if counts[MAT_WATER]:
            idx = (mat_1d == MAT_WATER).nonzero()[0]
            c = _LUT_WATER_86[var_1d[idx]]
            sh = self.__water_phase_1d[idx] + np.float32(now * 3.8)
            np.sin(sh, out=sh)
            sh *= np.float32(0.16)
            sh += np.float32(0.88)
            c *= sh[:, np.newaxis]
            surf_pos = _IS_ABOVE_EMPTY_LUT[above_1d[idx]].nonzero()[0]
            if surf_pos.size:
                c[surf_pos] += _WATER_SURF_ADD_86
            foam_pos = ((life_1d[idx] >= _WATER_FOAM_BIT) | (below_1d[idx] == MAT_EMPTY)).nonzero()[0]
            if foam_pos.size:
                fp = self.__foam_phase_1d[idx[foam_pos]] - np.float32(now * 11.0)
                np.sin(fp, out=fp)
                fp *= np.float32(0.32 * 0.76)
                fp += np.float32(0.68 * 0.76)
                f3 = fp[:, np.newaxis]
                c[foam_pos] = c[foam_pos] * (np.float32(1.0) - f3) + _FOAM_COL_86 * f3
            bg = canvas_1d[idx]
            bg *= np.float32(0.14)
            bg += c
            canvas_1d[idx] = bg

        # ICE: translucent frosted water (pre-scaled 0.84)
        if counts[MAT_ICE]:
            idx = (mat_1d == MAT_ICE).nonzero()[0]
            bg = canvas_1d[idx]
            bg *= np.float32(0.16)
            bg += _LUT_ICE_84[var_1d[idx]]
            canvas_1d[idx] = bg

        # STEAM: LUT alpha-blended silver-white mist tinted by horizon
        if counts[MAT_STEAM]:
            idx = (mat_1d == MAT_STEAM).nonzero()[0]
            lv = life_1d[idx]
            steam_col = _LUT_STEAM_84[var_1d[idx]] + hor_c * np.float32(0.16)
            canvas_1d[idx] = canvas_1d[idx] * _STEAM_INV_ALPHA_LUT[lv] + steam_col * _STEAM_ALPHA_LUT[lv]

        # CLOUD: top-band scan + LUT alpha-blending (sunlit tops, shaded rain-bellies!)
        if counts[MAT_CLOUD]:
            idx = (mat_1d[: self.__cloud_slice_end] == MAT_CLOUD).nonzero()[0]
            if idx.size:
                lv = life_1d[idx]
                cloud_col = _LUT_CLOUD[var_1d[idx]]
                belly_pos = (above_1d[idx] == MAT_CLOUD).nonzero()[0]
                if belly_pos.size:
                    cloud_col[belly_pos] *= np.float32(0.80)
                if storm > 0.05:
                    st54 = np.float32(storm * 0.54)
                    cloud_col *= np.float32(1.0) - st54
                    cloud_col += _CLOUD_STORM_TINT * st54
                cloud_col *= np.float32(0.80)
                cloud_col += hor_c * np.float32(0.20)
                canvas_1d[idx] = canvas_1d[idx] * _CLOUD_INV_ALPHA_LUT[lv] + cloud_col * _CLOUD_ALPHA_LUT[lv]

        # 3. Fast 1-Pixel Luminous Glow Halo around emissive materials (pre-scaled by 0.44!)
        if has_glow:
            canvas[1:, :, :] += glow[:-1, :, :]
            canvas[:-1, :, :] += glow[1:, :, :]
            canvas[:, 1:, :] += glow[:, :-1, :]
            canvas[:, :-1, :] += glow[:, 1:, :]

        # 4. Electric Lightning Bolt & Atmospheric Flash Overlay
        if self.__lightning_alpha > 0.02 and self.__lightning_pts:
            la = np.float32(self.__lightning_alpha)
            canvas += _LIGHTNING_FLASH_RGB * np.float32((self.__lightning_alpha ** 2.0) * 42.0)
            bolt_core = _BOLT_CORE_RGB * la
            bolt_halo = _BOLT_HALO_RGB * (la * np.float32(0.65))
            for bx, by in self.__lightning_pts:
                if 0 <= bx < w and 0 <= by < h:
                    canvas[by, bx] = np.maximum(canvas[by, bx], bolt_core)
                    if bx > 0:
                        canvas[by, bx - 1] += bolt_halo
                    if bx < w - 1:
                        canvas[by, bx + 1] += bolt_halo

        canvas.clip(0.0, 255.0, out=canvas)
        self._led_frame_player.play_frame(canvas.astype(np.uint8))

    # ------------------------------------------------------------------
    # MAIN TICK LOOP & METADATA
    # ------------------------------------------------------------------

    def _tick(self):
        self.__tick_num += 1
        self.__time += self.__dt
        self.__sky_phase = (self.__sky_phase + self.__dt / self.__sky_cycle_duration) % 1.0

        self.__update_director()
        self.__step_physics()
        self.__render_frame()

    @classmethod
    def get_id(cls) -> str:
        return 'sand_world'

    @classmethod
    def get_name(cls) -> str:
        return 'Sand World'

    @classmethod
    def get_description(cls) -> str:
        return 'Falling-sand pixel physics ecosystem'
