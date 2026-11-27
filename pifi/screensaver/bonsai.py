import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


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


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    u2 = u * u
    t2 = t * t
    x = u2 * u * p0[0] + 3.0 * u2 * t * p1[0] + 3.0 * u * t2 * p2[0] + t2 * t * p3[0]
    y = u2 * u * p0[1] + 3.0 * u2 * t * p1[1] + 3.0 * u * t2 * p2[1] + t2 * t * p3[1]
    return x, y


def _quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    x = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
    y = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
    return x, y


class Bonsai(Screensaver):
    """
    Living Bonsai — an endlessly generative pixel bonsai growing through all four seasons.

    Calibrated as a poetic widescreen miniature for 64x32 (and scaling cleanly to 32x16):
    - Handcrafted glazed ceramic bonsai pot (celadon, indigo, terracotta, slate, oxblood)
      resting on a minimalist dark wooden tokonoma stand or a mossy misty cliff ledge
    - Procedurally generated gnarled trunk, nebari root flare, recursive asymmetric boughs,
      and sculpted canopy cloud pads across five botanical species:
      Sakura Cherry, Japanese Maple, Gnarled Black Pine, Weeping Willow, and Moon-Blossom Wisteria
    - Continuous atmospheric sky with arcing sun/crescent moon, drifting clouds, distant
      mountain silhouettes, and twinkling night stars
    - Vivid four-season cycle:
      * Spring Bloom: pastel blossoms burst open & delicate petals drift and settle
      * Radiant Summer: layered emerald canopy, brief passing summer rain shower, and
        twilight dancing fireflies (plus glowing wisteria moon-blossoms)
      * Fiery Autumn: leaf-by-leaf transformation to scarlet, amber, and gold with gusts
        stripping swirling leaves that gather into tiny colorful drifts around the pot
      * Starry Winter: crisp moonlit bare silhouettes (or evergreen pine pads) collecting
        real white snow pixel-by-pixel on top of branches, pot rim, and ledge
      * Rebirth: winter thaw into rose-gold dawn mist, golden seed descent, and a brand-new
        procedural bonsai species sprouting from the mossy soil
    """

    # Ceramic pot glaze palettes: (name, dark, base, lit, specular, clay_foot)
    _POT_GLAZES: list[dict[str, Any]] = [
        {
            'name': 'celadon',
            'dark': (34.0, 62.0, 56.0),
            'base': (64.0, 118.0, 100.0),
            'lit': (112.0, 174.0, 148.0),
            'spec': (184.0, 232.0, 210.0),
            'foot': (92.0, 74.0, 60.0),
        },
        {
            'name': 'indigo',
            'dark': (24.0, 34.0, 74.0),
            'base': (44.0, 70.0, 136.0),
            'lit': (84.0, 122.0, 196.0),
            'spec': (158.0, 194.0, 246.0),
            'foot': (86.0, 70.0, 62.0),
        },
        {
            'name': 'terracotta',
            'dark': (82.0, 34.0, 22.0),
            'base': (148.0, 68.0, 42.0),
            'lit': (196.0, 102.0, 64.0),
            'spec': (236.0, 156.0, 112.0),
            'foot': (100.0, 48.0, 32.0),
        },
        {
            'name': 'slate',
            'dark': (34.0, 38.0, 48.0),
            'base': (68.0, 76.0, 90.0),
            'lit': (112.0, 124.0, 142.0),
            'spec': (174.0, 186.0, 206.0),
            'foot': (74.0, 66.0, 58.0),
        },
        {
            'name': 'oxblood',
            'dark': (64.0, 18.0, 30.0),
            'base': (122.0, 38.0, 54.0),
            'lit': (174.0, 68.0, 84.0),
            'spec': (228.0, 134.0, 146.0),
            'foot': (84.0, 62.0, 54.0),
        },
    ]

    # Botanical species definitions: bark, seasonal foliage palettes, growth traits, special fx
    _SPECIES: list[dict[str, Any]] = [
        {
            'id': 'sakura',
            'bark_dark': (44.0, 26.0, 26.0),
            'bark_mid': (88.0, 54.0, 48.0),
            'bark_light': (136.0, 88.0, 76.0),
            'spring_dark': (178.0, 68.0, 112.0),
            'spring_mid': (246.0, 152.0, 188.0),
            'spring_light': (255.0, 222.0, 236.0),
            'spring_accent': (255.0, 232.0, 148.0),
            'summer_dark': (20.0, 74.0, 38.0),
            'summer_mid': (56.0, 146.0, 66.0),
            'summer_light': (122.0, 206.0, 98.0),
            'autumn_pal': [
                (176.0, 36.0, 44.0),
                (232.0, 96.0, 38.0),
                (252.0, 182.0, 56.0),
            ],
            'petal_colors': [
                (255.0, 186.0, 214.0),
                (255.0, 224.0, 236.0),
                (242.0, 134.0, 174.0),
            ],
            'evergreen': False,
            'hanging': 'none',
            'pad_flatness': 0.56,
            'bark_roughness': 0.22,
        },
        {
            'id': 'maple',
            'bark_dark': (52.0, 46.0, 42.0),
            'bark_mid': (96.0, 84.0, 74.0),
            'bark_light': (146.0, 130.0, 114.0),
            'spring_dark': (146.0, 34.0, 38.0),
            'spring_mid': (224.0, 78.0, 64.0),
            'spring_light': (255.0, 156.0, 108.0),
            'spring_accent': (255.0, 204.0, 132.0),
            'summer_dark': (24.0, 70.0, 36.0),
            'summer_mid': (64.0, 144.0, 56.0),
            'summer_light': (144.0, 198.0, 78.0),
            'autumn_pal': [
                (198.0, 20.0, 24.0),
                (248.0, 66.0, 24.0),
                (255.0, 156.0, 30.0),
                (255.0, 218.0, 62.0),
            ],
            'petal_colors': [
                (252.0, 116.0, 88.0),
                (255.0, 168.0, 116.0),
                (224.0, 64.0, 64.0),
            ],
            'evergreen': False,
            'hanging': 'none',
            'pad_flatness': 0.44,
            'bark_roughness': 0.14,
        },
        {
            'id': 'pine',
            'bark_dark': (38.0, 30.0, 26.0),
            'bark_mid': (76.0, 60.0, 48.0),
            'bark_light': (122.0, 98.0, 78.0),
            'spring_dark': (16.0, 58.0, 40.0),
            'spring_mid': (42.0, 126.0, 68.0),
            'spring_light': (138.0, 214.0, 92.0),
            'spring_accent': (196.0, 242.0, 116.0),
            'summer_dark': (14.0, 50.0, 38.0),
            'summer_mid': (32.0, 108.0, 64.0),
            'summer_light': (82.0, 166.0, 88.0),
            'autumn_pal': [
                (22.0, 68.0, 44.0),
                (44.0, 112.0, 62.0),
                (166.0, 134.0, 52.0),
            ],
            'petal_colors': [
                (218.0, 232.0, 124.0),
                (166.0, 214.0, 104.0),
                (242.0, 212.0, 108.0),
            ],
            'evergreen': True,
            'hanging': 'cones',
            'pad_flatness': 0.40,
            'bark_roughness': 0.36,
        },
        {
            'id': 'willow',
            'bark_dark': (34.0, 26.0, 18.0),
            'bark_mid': (76.0, 60.0, 42.0),
            'bark_light': (124.0, 102.0, 72.0),
            'spring_dark': (34.0, 88.0, 34.0),
            'spring_mid': (106.0, 186.0, 68.0),
            'spring_light': (194.0, 244.0, 114.0),
            'spring_accent': (238.0, 252.0, 166.0),
            'summer_dark': (16.0, 72.0, 38.0),
            'summer_mid': (54.0, 154.0, 70.0),
            'summer_light': (138.0, 224.0, 104.0),
            'autumn_pal': [
                (184.0, 112.0, 20.0),
                (242.0, 184.0, 38.0),
                (255.0, 234.0, 102.0),
            ],
            'petal_colors': [
                (214.0, 244.0, 146.0),
                (246.0, 248.0, 194.0),
                (156.0, 222.0, 112.0),
            ],
            'evergreen': False,
            'hanging': 'willow',
            'pad_flatness': 0.50,
            'bark_roughness': 0.26,
        },
        {
            'id': 'wisteria',
            'bark_dark': (38.0, 26.0, 36.0),
            'bark_mid': (82.0, 62.0, 72.0),
            'bark_light': (132.0, 106.0, 116.0),
            'spring_dark': (92.0, 44.0, 156.0),
            'spring_mid': (172.0, 106.0, 244.0),
            'spring_light': (232.0, 196.0, 255.0),
            'spring_accent': (254.0, 238.0, 255.0),
            'summer_dark': (20.0, 68.0, 52.0),
            'summer_mid': (54.0, 142.0, 92.0),
            'summer_light': (122.0, 206.0, 138.0),
            'autumn_pal': [
                (182.0, 42.0, 76.0),
                (236.0, 116.0, 38.0),
                (255.0, 204.0, 74.0),
            ],
            'petal_colors': [
                (198.0, 142.0, 255.0),
                (236.0, 208.0, 255.0),
                (156.0, 96.0, 240.0),
            ],
            'evergreen': False,
            'hanging': 'wisteria',
            'pad_flatness': 0.48,
            'bark_roughness': 0.28,
        },
    ]

    # Sky keyframes across s_pos in [0.0, 4.0]:
    # Calibrated with rich ukiyo-e saturation so blossoms, leaves, sun, moon, fireflies
    # and white winter snow pop vividly on real 64x32 RGB LED matrices!
    # (s_pos, zenith_rgb, mid_rgb, horizon_rgb, star_vis, sun_vis, moon_vis, sun_tint)
    _SKY_KEYFRAMES: list[
        tuple[
            float,
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            float,
            float,
            float,
            tuple[float, float, float],
        ]
    ] = [
        # Spring Rose-Gold Dawn -> Hiroshige Prussian-Blue Morning -> Serene Spring Day
        (0.00, (18.0, 26.0, 68.0), (74.0, 46.0, 88.0), (192.0, 102.0, 98.0), 0.16, 0.85, 0.06, (255.0, 212.0, 162.0)),
        (0.28, (14.0, 42.0, 104.0), (42.0, 84.0, 138.0), (146.0, 126.0, 138.0), 0.00, 1.00, 0.00, (255.0, 236.0, 178.0)),
        (0.75, (12.0, 46.0, 116.0), (36.0, 90.0, 146.0), (104.0, 142.0, 162.0), 0.00, 1.00, 0.00, (255.0, 244.0, 192.0)),
        # Summer Deep Cerulean Afternoon -> Warm Golden Hour -> Velvet Indigo Twilight (Fireflies!)
        (1.18, (10.0, 42.0, 112.0), (28.0, 82.0, 142.0), (88.0, 132.0, 158.0), 0.00, 1.00, 0.00, (255.0, 246.0, 188.0)),
        (1.52, (16.0, 34.0, 86.0), (78.0, 56.0, 88.0), (208.0, 112.0, 56.0), 0.12, 0.92, 0.00, (255.0, 202.0, 108.0)),
        (1.78, (6.0, 12.0, 38.0), (24.0, 20.0, 58.0), (86.0, 40.0, 72.0), 0.80, 0.05, 0.84, (192.0, 212.0, 250.0)),
        (1.96, (9.0, 14.0, 42.0), (34.0, 26.0, 62.0), (114.0, 52.0, 64.0), 0.58, 0.18, 0.64, (220.0, 186.0, 168.0)),
        # Fiery Autumn Crisp Morning -> Golden Harvest -> Burnt Amber Sunset
        (2.14, (16.0, 36.0, 82.0), (62.0, 58.0, 92.0), (186.0, 118.0, 68.0), 0.00, 0.96, 0.00, (255.0, 218.0, 132.0)),
        (2.55, (18.0, 22.0, 58.0), (86.0, 38.0, 56.0), (204.0, 86.0, 38.0), 0.16, 0.92, 0.00, (255.0, 174.0, 82.0)),
        (2.88, (9.0, 11.0, 36.0), (42.0, 18.0, 48.0), (114.0, 42.0, 46.0), 0.66, 0.18, 0.58, (218.0, 152.0, 140.0)),
        # Starry Winter Deep Midnight Indigo -> Crisp Silver-Blue Moonlight -> Rose Pre-Dawn
        (3.12, (4.0, 9.0, 28.0), (12.0, 20.0, 50.0), (32.0, 44.0, 80.0), 0.98, 0.00, 1.00, (212.0, 230.0, 255.0)),
        (3.55, (3.0, 7.0, 22.0), (9.0, 17.0, 44.0), (26.0, 42.0, 74.0), 1.00, 0.00, 1.00, (220.0, 236.0, 255.0)),
        (3.86, (8.0, 13.0, 36.0), (24.0, 26.0, 62.0), (74.0, 56.0, 88.0), 0.72, 0.00, 0.78, (222.0, 216.0, 246.0)),
        (4.00, (18.0, 26.0, 68.0), (74.0, 46.0, 88.0), (192.0, 102.0, 98.0), 0.16, 0.85, 0.06, (255.0, 212.0, 162.0)),
    ]

    # Hoisted float32 color constants (zero per-frame np.array allocations!)
    _SUN_ADD_F32 = np.array([35.0, 30.0, 18.0], dtype=np.float32)
    _MOON_HALO_F32 = np.array([156.0, 188.0, 248.0], dtype=np.float32)
    _MOON_COL_F32 = np.array([252.0, 250.0, 236.0], dtype=np.float32)
    _MIST_REBIRTH_F32 = np.array([235.0, 174.0, 146.0], dtype=np.float32)
    _WILLOW_SPR_TOP_F32 = np.array([108.0, 184.0, 68.0], dtype=np.float32)
    _WILLOW_SPR_TIP_F32 = np.array([204.0, 244.0, 126.0], dtype=np.float32)
    _WILLOW_SUM_TOP_F32 = np.array([44.0, 134.0, 64.0], dtype=np.float32)
    _WILLOW_SUM_TIP_F32 = np.array([138.0, 224.0, 108.0], dtype=np.float32)
    _WILLOW_AUT_TOP_F32 = np.array([206.0, 146.0, 32.0], dtype=np.float32)
    _WILLOW_AUT_TIP_F32 = np.array([255.0, 226.0, 96.0], dtype=np.float32)
    _WIST_TOP_F32 = np.array([124.0, 62.0, 198.0], dtype=np.float32)
    _WIST_MID_F32 = np.array([186.0, 128.0, 252.0], dtype=np.float32)
    _WIST_TIP_F32 = np.array([242.0, 224.0, 255.0], dtype=np.float32)
    _SNOW_THICK_MOON_F32 = np.array([244.0, 249.0, 255.0], dtype=np.float32)
    _SNOW_THICK_DAY_F32 = np.array([250.0, 236.0, 238.0], dtype=np.float32)
    _BARK_NIGHT_DARK_F32 = np.array([8.0, 12.0, 26.0], dtype=np.float32)
    _BARK_MOON_RIM_F32 = np.array([78.0, 96.0, 134.0], dtype=np.float32)
    _PINE_NIGHT_F32 = np.array([12.0, 28.0, 42.0], dtype=np.float32)
    _DISSOLVE_GLOW_F32 = np.array([255.0, 214.0, 122.0], dtype=np.float32)
    _CONE_COL_F32 = np.array([218.0, 152.0, 56.0], dtype=np.float32)
    _POT_NIGHT_DARK_F32 = np.array([8.0, 14.0, 28.0], dtype=np.float32)
    _POT_NIGHT_BASE_F32 = np.array([12.0, 20.0, 38.0], dtype=np.float32)
    _ZEN_ROCK_F32 = np.array([112.0, 116.0, 124.0], dtype=np.float32)
    _GRAIN_TOP_W_F32 = np.array([0.85, 0.55, 0.35], dtype=np.float32)
    _GRAIN_FRONT_W_F32 = np.array([0.55, 0.35, 0.22], dtype=np.float32)
    _UNIT_LINSPACE: list[np.ndarray] = [
        np.linspace(0.0, 1.0, k, dtype=np.float32) if k > 1 else np.zeros(1, dtype=np.float32)
        for k in range(48)
    ]

    # Pre-converted float32 palettes for species & pot glazes (indexed identically to _SPECIES / _POT_GLAZES)
    _POT_GLAZES_F32: list[dict[str, np.ndarray]] = [
        {k: np.array(v, dtype=np.float32) for k, v in g.items() if k != 'name'}
        for g in _POT_GLAZES
    ]
    _SPECIES_F32: list[dict[str, np.ndarray]] = [
        {
            'bark_dark': np.array(s['bark_dark'], dtype=np.float32),
            'bark_mid': np.array(s['bark_mid'], dtype=np.float32),
            'bark_light': np.array(s['bark_light'], dtype=np.float32),
            'spring_dark': np.array(s['spring_dark'], dtype=np.float32),
            'spring_mid': np.array(s['spring_mid'], dtype=np.float32),
            'spring_light': np.array(s['spring_light'], dtype=np.float32),
            'spring_accent': np.array(s['spring_accent'], dtype=np.float32),
            'summer_dark': np.array(s['summer_dark'], dtype=np.float32),
            'summer_mid': np.array(s['summer_mid'], dtype=np.float32),
            'summer_light': np.array(s['summer_light'], dtype=np.float32),
            'autumn_pal': np.array(s['autumn_pal'], dtype=np.float32),
        }
        for s in _SPECIES
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0
        self.__season_duration = 15.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__hw = h * w
        self.__w3 = w * 3
        self.__sx = w / 64.0
        self.__sy = h / 32.0

        tick_sleep = self.get_tick_sleep()
        if tick_sleep and tick_sleep > 0:
            self.__dt = float(tick_sleep)
        else:
            cfg_ts = Config.get('screensavers.configs.bonsai.tick_sleep', 0.033)
            self.__dt = float(cfg_ts) if cfg_ts and float(cfg_ts) > 0 else 0.033

        cfg_sd = Config.get('screensavers.configs.bonsai.season_duration', 15.0)
        self.__season_duration = max(3.0, float(cfg_sd) if cfg_sd is not None else 15.0)
        self.__rebirth_duration = max(2.8, self.__season_duration * 0.36)

        self.__time = 0.0
        self.__tree_count = 0
        self.__species_bag: list[int] = []
        self.__last_species_idx = -1
        self.__last_glaze_idx = -1
        self.__last_sweep_dir = 0
        self.__last_stage = ''

        # Layout vertical anchors calibrated for crisp pixel art at 64x32 and 32x16
        self.__table_y = h - 5 if h >= 28 else (h - 3 if h >= 18 else h - 2)
        self.__horizon_y = self.__table_y
        hy = self.__horizon_y

        # Precompute float32 1D & 2D coordinate grids + sky gradient weight matrix
        self.__gx_1d = np.arange(w, dtype=np.float32)
        self.__gy_1d = np.arange(max(1, hy), dtype=np.float32)
        gy_2d, gx_2d = np.mgrid[0:h, 0:w]
        self.__gy = gy_2d.astype(np.float32)
        self.__gx = gx_2d.astype(np.float32)

        t_sky = np.linspace(0.0, 1.0, max(1, hy), dtype=np.float32)
        upper = np.clip(t_sky / np.float32(0.56), np.float32(0.0), np.float32(1.0))
        lower = np.clip((t_sky - np.float32(0.56)) / np.float32(0.44), np.float32(0.0), np.float32(1.0))
        is_up = t_sky <= np.float32(0.56)
        self.__sky_weights = np.zeros((max(1, hy), 3), dtype=np.float32)
        self.__sky_weights[:, 0] = np.where(is_up, np.float32(1.0) - upper, np.float32(0.0))
        self.__sky_weights[:, 1] = np.where(is_up, upper, np.float32(1.0) - lower)
        self.__sky_weights[:, 2] = np.where(is_up, np.float32(0.0), lower)
        self.__sky_3x3 = np.empty((3, 3), dtype=np.float32)

        # Reusable small float32 scratch vectors (avoiding per-frame np.array calls)
        self.__v3_a = np.empty(3, dtype=np.float32)
        self.__v3_b = np.empty(3, dtype=np.float32)
        self.__v3_c = np.empty(3, dtype=np.float32)
        self.__v3_d = np.empty(3, dtype=np.float32)
        self.__v3_e = np.empty(3, dtype=np.float32)
        self.__v3_horizon = np.empty(3, dtype=np.float32)
        self.__v3_sun = np.empty(3, dtype=np.float32)

        # Reusable scratch buffers for vectorized bilinear subpixel splatting
        self.__sp_idx = np.empty(0, dtype=np.intp)
        self.__sp_w = np.empty(0, dtype=np.float64)
        self.__sp_buf = np.empty(0, dtype=np.float64)
        self.__sp_gw = np.empty(0, dtype=np.float64)

        # Slow-drift render caches (invalidated on tree rebirth / mode / threshold drift)
        self.__sky_cache_key: tuple[str, float, float] | None = None
        self.__sky_cache_rows: np.ndarray | None = None
        self.__sky_cache_below: np.ndarray | None = None
        self.__sun_cache: tuple[float, float, int, int, int, int, np.ndarray, int, int, int, int, np.ndarray] | None = None
        self.__moon_cache: tuple[float, float, int, int, int, int, np.ndarray, int, int, int, int, np.ndarray] | None = None
        self.__mtn_cache_key: tuple[str, float] | None = None
        self.__mtn_cache_rgb: np.ndarray | None = None
        self.__toko_cache_key: tuple[str, float] | None = None
        self.__toko_cache_rows: np.ndarray | None = None
        self.__pot_cache_key: tuple[str, float, float] | None = None
        self.__pot_cache_all: np.ndarray | None = None
        self.__cliff_cache_key: tuple[str, float] | None = None
        self.__cliff_cache_all: np.ndarray | None = None
        self.__wood_cache_key: tuple[str, float, float] | None = None
        self.__wood_cache_rgb: np.ndarray | None = None

        # Build well-spaced twinkling starfield
        self.__stars: list[dict[str, Any]] = []
        self.__build_starfield()
        self.__shooting_star: dict[str, Any] | None = None
        self.__next_shooting_star = random.uniform(5.0, 12.0)

        # Drifting wispy clouds
        self.__clouds: list[dict[str, Any]] = []
        self.__build_clouds()

        # Reusable float32 canvas buffer (+ flat 2D view & zero-copy memoryview) & snow grid
        self.__canvas = np.zeros((h, w, 3), dtype=np.float32)
        self.__canvas_2d = self.__canvas.reshape(-1, 3)
        self.__canvas_mv: Any = memoryview(self.__canvas.ravel())
        self.__snow_grid = np.zeros((h, w), dtype=np.float32)
        self.__snow_grid_flat = self.__snow_grid.ravel()
        self.__has_snow = False

        # Dynamic particle pools
        self.__petals: list[dict[str, Any]] = []
        self.__settled_petals: list[dict[str, Any]] = []
        self.__raindrops: list[dict[str, float]] = []
        self.__rain_splashes: list[dict[str, float]] = []
        self.__fireflies: list[dict[str, Any]] = []
        self.__autumn_leaves: list[dict[str, Any]] = []
        self.__leaf_drifts: list[dict[str, Any]] = []
        self.__snowflakes: list[dict[str, float]] = []
        self.__rebirth_sparks: list[dict[str, Any]] = []
        self.__seed: dict[str, float] | None = None
        self.__seed_burst = 0.0

        # Seasonal weather / wind state
        self.__wind_gust = 0.0
        self.__wind_target = 0.0
        self.__wind_timer = 1.5
        self.__rain_intensity = 0.0

        # Tree lifecycle state:
        # 'season' -> s_pos runs [0.0, 4.0); 'rebirth' -> rebirth_t runs [0.0, rebirth_duration)
        self.__mode = 'season'
        self.__s_pos = 0.04  # Early spring so growth finishes right into lush Spring Bloom!
        self.__growth = 0.72
        self.__initial_grow_rate = 0.28 / 2.4  # Reaches 1.0 by ~2.4s (60 warm-up ticks = ~95% grown!)
        self.__rebirth_t = 0.0
        self.__rebirth_dissolve = 0.0
        self.__rebirth_mist = 0.0
        self.__rebirth_new_tree_ready = False

        # Generate the first procedural bonsai!
        self.__generate_new_bonsai(initial=True)

    # ------------------------------------------------------------------
    # STATIC BACKGROUND ASSETS (STARS, CLOUDS, MOUNTAINS)
    # ------------------------------------------------------------------

    def __build_starfield(self):
        w = self.__w
        sky_h = max(4, self.__horizon_y - 3)
        target = max(10, int(w * sky_h / 52))
        min_d2 = 9.0 if w >= 48 else 4.0
        attempts = 0
        while len(self.__stars) < target and attempts < target * 24:
            attempts += 1
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(1, int(sky_h * 0.74)))
            if any((sx - st['x']) ** 2 + (sy - st['y']) ** 2 < min_d2 for st in self.__stars):
                continue
            tint = random.choice([
                (232.0, 242.0, 255.0),
                (255.0, 244.0, 220.0),
                (194.0, 222.0, 255.0),
                (255.0, 226.0, 198.0),
            ])
            self.__stars.append({
                'x': sx,
                'y': sy,
                'color': tint,
                'base_b': random.uniform(0.30, 0.88),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.2, 3.2),
            })

        n_st = len(self.__stars)
        self.__star_flat = np.empty(n_st, dtype=np.intp)
        self.__star_speed = np.empty(n_st, dtype=np.float32)
        self.__star_phase = np.empty(n_st, dtype=np.float32)
        self.__star_base_rgb = np.empty((n_st, 3), dtype=np.float32)
        for i, st in enumerate(self.__stars):
            self.__star_flat[i] = st['y'] * w + st['x']
            self.__star_speed[i] = st['speed']
            self.__star_phase[i] = st['phase']
            bb = st['base_b']
            r, g, b = st['color']
            self.__star_base_rgb[i, 0] = r * bb
            self.__star_base_rgb[i, 1] = g * bb
            self.__star_base_rgb[i, 2] = b * bb

    def __build_clouds(self):
        w = self.__w
        hy = self.__horizon_y
        sky_h = max(4, hy)
        gy1 = self.__gy_1d
        n_clouds = 4 if w >= 48 else 2
        n_ph = 8
        for i in range(n_clouds):
            cx = (w / n_clouds) * i + random.uniform(0.0, w / n_clouds)
            cy = random.uniform(max(1.5, sky_h * 0.14), max(3.0, sky_h * 0.44))
            rx = random.uniform(5.2, 9.5) * self.__sx
            ry = random.uniform(1.1, 2.0) * self.__sy
            vx = random.uniform(0.45, 1.05) * self.__sx
            c_alpha = random.uniform(0.32, 0.56)

            # Pre-rasterize 8 sub-pixel horizontal phases (0.125 px precision, max err < 0.5/255!)
            rx_s = rx if rx > 1.0 else 1.0
            ry_s = ry if ry > 0.8 else 0.8
            y0 = max(0, int(math.floor(cy - 1.45 * ry_s)))
            y1 = min(hy, int(math.ceil(cy + 0.95 * ry_s)) + 1)
            dx_lo = int(math.floor(-1.45 * rx_s))
            dx_hi = int(math.ceil(1.70 * rx_s))
            sw = dx_hi - dx_lo + 1

            inv_a_phases: list[np.ndarray] = []
            ath_phases: list[np.ndarray] = []
            if y1 > y0 and sw > 0:
                dy = (gy1[y0:y1] - np.float32(cy)) * np.float32(1.0 / ry_s)
                dy_s = np.where(dy > np.float32(0.0), dy * np.float32(1.55), dy)
                ey1 = np.exp(dy_s * dy_s * np.float32(-1.35))[:, np.newaxis]
                ey2 = (np.exp((dy_s + np.float32(0.12)) ** 2 * np.float32(-1.8)) * np.float32(0.72))[:, np.newaxis]
                top_hi = np.clip(np.float32(0.82) - dy * np.float32(0.18), np.float32(0.58), np.float32(1.08))[:, np.newaxis]
                offsets = np.arange(dx_lo, dx_hi + 1, dtype=np.float32)
                inv_rx = np.float32(1.0 / rx_s)
                for p in range(n_ph):
                    dx = (offsets - np.float32(p / float(n_ph))) * inv_rx
                    p1 = ey1 * np.exp(dx * dx * np.float32(-1.35))[np.newaxis, :]
                    p2 = ey2 * np.exp((dx - np.float32(0.45)) ** 2 * np.float32(-1.6))[np.newaxis, :]
                    alpha = np.clip((p1 + p2 - np.float32(0.18)) * np.float32(c_alpha), np.float32(0.0), np.float32(0.62))
                    inv_a_phases.append((np.float32(1.0) - alpha)[:, :, np.newaxis].copy())
                    ath_phases.append((alpha * top_hi)[:, :, np.newaxis].copy())

            self.__clouds.append({
                'x': cx,
                'y': cy,
                'rx': rx,
                'ry': ry,
                'vx': vx,
                'alpha': c_alpha,
                'y0': y0,
                'y1': y1,
                'dx_lo': dx_lo,
                'sw': sw,
                'inv_a': inv_a_phases,
                'ath': ath_phases,
            })

    def __build_mountains(self, sweep_dir: int):
        """Build gentle two-layer distant mountain silhouettes balanced against the bonsai."""
        w = self.__w
        hy = self.__horizon_y
        far_mask = np.zeros((hy, w), dtype=bool)
        near_mask = np.zeros((hy, w), dtype=bool)

        # Place a serene iconic distant peak (Fuji-inspired gentle cone) on the open side
        fuji_nx = 0.74 if sweep_dir > 0 else 0.26
        ridge_nx = 0.22 if sweep_dir > 0 else 0.78
        p_off = random.uniform(0.0, 2.0 * math.pi)

        for x in range(w):
            nx = x / max(1.0, float(w - 1))
            # Far majestic silhouette
            fuji_d = abs(nx - fuji_nx) / 0.20
            fuji_cone = max(0.0, 1.0 - fuji_d * 0.88) ** 1.45 if fuji_d < 1.15 else 0.0
            # Subtle flat volcanic caldera summit
            fuji_cone = min(fuji_cone, 0.88) * 0.30
            side_peak = 0.18 * math.exp(-((nx - ridge_nx) / 0.22) ** 2)
            undul = 0.04 * math.sin(nx * 10.5 + p_off)
            far_elev = (0.10 + fuji_cone + side_peak + undul) * hy
            far_top = max(3, min(hy, int(round(hy - far_elev))))
            far_mask[far_top:hy, x] = True

            # Near rolling misty foothill
            near_elev = (
                0.08
                + 0.11 * math.exp(-((nx - (0.52 + sweep_dir * 0.14)) / 0.28) ** 2)
                + 0.06 * math.exp(-((nx - (0.16 if sweep_dir > 0 else 0.84)) / 0.18) ** 2)
                + 0.025 * math.cos(nx * 13.0 + p_off * 0.7)
            ) * hy
            near_top = max(far_top + 1, min(hy, int(round(hy - near_elev))))
            near_mask[near_top:hy, x] = True

        # Precompute combined disjoint flat pixel indices & per-row haze weights (near overwrites far)
        far_only = far_mask & (~near_mask)
        fy, fx = np.where(far_only)
        self.__far_mtn_flat = (fy * w + fx).astype(np.intp)
        self.__far_mtn_y = fy.astype(np.intp)

        ny, nx_i = np.where(near_mask)
        self.__near_mtn_flat = (ny * w + nx_i).astype(np.intp)
        self.__near_mtn_y = ny.astype(np.intp)

        self.__mtn_all_flat = np.concatenate((self.__far_mtn_flat, self.__near_mtn_flat))
        self.__mtn_n_far = len(self.__far_mtn_flat)

        haze_row = np.maximum(
            np.float32(0.0),
            (np.arange(hy, dtype=np.float32) - np.float32(hy - 6.0 * self.__sy)) / np.float32(max(1.0, 6.0 * self.__sy)),
        )
        self.__far_haze_row = (haze_row * np.float32(0.55))[:, np.newaxis]
        self.__far_inv_row = np.float32(1.0) - self.__far_haze_row
        self.__near_haze_row = (haze_row * np.float32(0.48))[:, np.newaxis]
        self.__near_inv_row = np.float32(1.0) - self.__near_haze_row

    # ------------------------------------------------------------------
    # PROCEDURAL BONSAI GENERATOR (POT, STAGE, GNARLED TREE, PADS)
    # ------------------------------------------------------------------

    def __pick_next_species(self) -> dict[str, Any]:
        if not self.__species_bag:
            indices = list(range(len(self._SPECIES)))
            random.shuffle(indices)
            if indices[0] == self.__last_species_idx and len(indices) > 1:
                indices[0], indices[-1] = indices[-1], indices[0]
            self.__species_bag = indices
        idx = self.__species_bag.pop(0)
        self.__last_species_idx = idx
        return self._SPECIES[idx]

    def __pick_next_glaze(self) -> dict[str, Any]:
        choices = [i for i in range(len(self._POT_GLAZES)) if i != self.__last_glaze_idx]
        idx = random.choice(choices)
        self.__last_glaze_idx = idx
        return self._POT_GLAZES[idx]

    def __generate_new_bonsai(self, initial: bool = False):
        w, h = self.__w, self.__h
        sx = self.__sx
        self.__tree_count += 1

        self.__species = self.__pick_next_species()
        self.__species_f32 = self._SPECIES_F32[self.__last_species_idx]
        self.__glaze = self.__pick_next_glaze()
        self.__glaze_f32 = self._POT_GLAZES_F32[self.__last_glaze_idx]

        # Alternate or randomize sweep direction so composition stays fresh
        if self.__last_sweep_dir == 0:
            sweep_dir = random.choice([-1, 1])
        else:
            sweep_dir = -self.__last_sweep_dir if random.random() < 0.75 else self.__last_sweep_dir
        self.__last_sweep_dir = sweep_dir

        # Stage style: minimalist wooden tokonoma stand (~62%) or misty mossy cliff (~38%)
        if initial:
            stage = 'tokonoma' if random.random() < 0.72 else 'cliff'
        else:
            if self.__last_stage == 'cliff':
                stage = 'tokonoma' if random.random() < 0.75 else 'cliff'
            else:
                stage = 'cliff' if random.random() < 0.48 else 'tokonoma'
        self.__stage = stage
        self.__last_stage = stage

        self.__build_mountains(sweep_dir)

        # Pot & stage geometry (rule of thirds off-center placement!)
        pot_cx = int(round(w * (0.31 if sweep_dir > 0 else 0.69)))
        self.__pot_cx = pot_cx
        self.__sweep_dir = sweep_dir

        table_y = self.__table_y
        if h >= 28:
            pot_h = 4       # body rows: table_y-4 .. table_y-1, feet at table_y
            pot_hw = random.choice([7, 8])
        elif h >= 18:
            pot_h = 3
            pot_hw = max(4, int(round(7 * sx)))
        else:
            pot_h = 2
            pot_hw = max(3, int(round(4.0)))
        self.__pot_h = pot_h
        self.__pot_hw = pot_hw
        self.__pot_rim_y = table_y - pot_h
        self.__soil_y = self.__pot_rim_y

        # Cliff geometry (if cliff stage): extends from pot's side across ~62% of screen
        cliff_edge_x = int(round(w * (0.62 if sweep_dir > 0 else 0.38)))
        self.__cliff_edge_x = cliff_edge_x
        self.__build_stage_and_pot_masks()

        # Generate gnarled trunk + recursive branches + foliage pads
        self.__build_procedural_tree()

        # Reset per-tree render caches cleanly
        self.__sun_cache = None
        self.__moon_cache = None
        self.__mtn_cache_key = None
        self.__toko_cache_key = None
        self.__cliff_cache_key = None
        self.__pot_cache_key = None
        self.__wood_cache_key = None

        # Reset surface accumulations & seasonal particles cleanly
        self.__snow_grid[:] = 0.0
        self.__has_snow = False
        self.__petals = []
        self.__settled_petals = []
        self.__autumn_leaves = []
        self.__leaf_drifts = []
        self.__snowflakes = []
        self.__raindrops = []
        self.__rain_splashes = []
        self.__build_fireflies()

        # Pre-seed a few graceful spring petals on the initial tree so warm-up looks alive immediately
        if initial:
            for _ in range(7 if w >= 48 else 3):
                self.__spawn_petal(pre_scatter=True)

        # Subtle woodgrain noise for tokonoma table (pre-multiplied by channel weights!)
        rng_g = random.Random(self.__tree_count * 919 + 17)
        wood_grain = np.array(
            [[rng_g.uniform(-7.0, 7.0) for _ in range(w)] for _ in range(max(1, h - table_y))],
            dtype=np.float32,
        )
        self.__wood_grain_top = wood_grain[0, :, np.newaxis] * self._GRAIN_TOP_W_F32
        self.__wood_grain_front = wood_grain[min(1, wood_grain.shape[0] - 1), :, np.newaxis] * self._GRAIN_FRONT_W_F32
        self.__pot_shadow_s0 = max(0, self.__pot_cx - self.__pot_hw)
        self.__pot_shadow_s1 = min(w, self.__pot_cx + self.__pot_hw + 1)
        self.__leg_l = max(2, int(round(w * 0.09)))
        self.__leg_r = min(w - 3, int(round(w * 0.91)))
        self.__leg_w = 2 if w >= 48 else 1

    def __build_stage_and_pot_masks(self):
        """Precompute pixel geometry for the stage (tokonoma or cliff), ceramic pot, moss, and resting surfaces."""
        w, h = self.__w, self.__h
        ty = self.__table_y
        pcx = self.__pot_cx
        ph = self.__pot_h
        phw = self.__pot_hw
        rim_y = self.__pot_rim_y

        # 1. Stage top surface height per column x (None-equivalent = h+2 if open cliff abyss)
        self.__stage_top_y = np.full(w, h + 4, dtype=np.int32)
        self.__cliff_mask = np.zeros((h, w), dtype=bool)
        self.__cliff_moss_mask = np.zeros((h, w), dtype=bool)
        self.__cliff_strata = np.zeros((h, w), dtype=np.float32)

        if self.__stage == 'tokonoma':
            self.__stage_top_y[:] = ty
        else:
            # Craggy mossy cliff jutting from the pot's side
            edge_x = self.__cliff_edge_x
            rng = random.Random(self.__tree_count * 419 + 7)
            for x in range(w):
                if self.__sweep_dir > 0:
                    dist_from_edge = edge_x - x
                else:
                    dist_from_edge = x - edge_x
                if dist_from_edge < -3:
                    continue
                if dist_from_edge >= 3:
                    top_y = ty
                elif dist_from_edge >= 0:
                    # Slight natural shoulder rounding at cliff edge
                    top_y = min(h - 1, ty + (1 if dist_from_edge == 0 else 0))
                else:
                    # Steep rocky face plunging into mist
                    top_y = min(h, ty + 1 + (-dist_from_edge) * 2)
                if top_y < h:
                    self.__stage_top_y[x] = top_y
                    for y in range(top_y, h):
                        # Slight undercut overhang near cliff lip
                        if dist_from_edge < 2 and y > ty + 1 and (dist_from_edge + (y - ty) * 0.45) < 0.0:
                            continue
                        self.__cliff_mask[y, x] = True
                        self.__cliff_strata[y, x] = rng.uniform(0.0, 1.0)
                    # Velvety moss capping cliff rock (outside pot footprint)
                    if abs(x - pcx) > phw - 1 and dist_from_edge >= 0:
                        self.__cliff_moss_mask[top_y, x] = True
                        if top_y + 1 < h and rng.random() < 0.45:
                            self.__cliff_moss_mask[top_y + 1, x] = True

            # Precompute cliff mist phase grids and flat rock/moss raster arrays
            cy0 = max(0, ty - 2)
            self.__cliff_y0 = cy0
            gx_b = self.__gx[cy0:h, :]
            gy_b = self.__gy[cy0:h, :]
            self.__cliff_p1 = (gx_b * np.float32(0.16) + gy_b * np.float32(0.55)).astype(np.float32)
            self.__cliff_p2 = (gx_b * np.float32(0.27) - gy_b * np.float32(0.35)).astype(np.float32)
            depth_b = np.clip((gy_b - np.float32(ty - 2)) / np.float32(max(1.0, float(h - ty + 2))), np.float32(0.0), np.float32(1.0))
            self.__cliff_mist_base_a = (np.float32(0.36) + np.float32(0.48) * depth_b).astype(np.float32)

            rock_only = self.__cliff_mask & (~self.__cliff_moss_mask)
            ry_c, rx_c = np.where(rock_only)
            self.__cliff_rock_flat = (ry_c * w + rx_c).astype(np.intp)
            self.__cliff_rock_strata = self.__cliff_strata[rock_only][:, np.newaxis].astype(np.float32)
            self.__cliff_rock_inv = np.float32(1.0) - self.__cliff_rock_strata

            my_c, mx_c = np.where(self.__cliff_moss_mask)
            self.__cliff_moss_flat = (my_c * w + mx_c).astype(np.intp)
            self.__cliff_moss_scale = (np.float32(0.72) + np.float32(0.38) * self.__cliff_strata[self.__cliff_moss_mask])[:, np.newaxis].astype(np.float32)
            self.__cliff_all_flat = np.concatenate((self.__cliff_rock_flat, self.__cliff_moss_flat))
            self.__cliff_n_rock = len(self.__cliff_rock_flat)

        # 2. Handcrafted ceramic bonsai pot pixels: (x, y, role, u)
        self.__pot_pixels: list[tuple[int, int, str, float]] = []
        self.__pot_mask = np.zeros((h, w), dtype=bool)
        self.__pot_top_y = np.full(w, h + 4, dtype=np.int32)

        body_flat_l: list[int] = []
        body_u_l: list[float] = []
        body_spec_l: list[float] = []
        body_scale_l: list[float] = []
        body_amb_l: list[float] = []
        foot_flat_l: list[int] = []

        for row_i in range(ph):
            y = rim_y + row_i
            if y < 0 or y >= h:
                continue
            if row_i == 0:
                hw = phw
                role = 'rim'
                sp_m, r_sc, a_sc = 0.72, 1.14, 0.55
            elif row_i == 1 and ph >= 4:
                hw = max(2, phw - 1)
                role = 'under_rim'
                sp_m, r_sc, a_sc = 0.52, 0.62, 0.0
            elif row_i == ph - 1:
                hw = max(2, phw - (2 if ph >= 4 else 1))
                role = 'belly'
                sp_m, r_sc, a_sc = 0.52, 1.0, 0.35
            else:
                hw = max(2, phw - 1)
                role = 'belly'
                sp_m, r_sc, a_sc = 0.52, 1.0, 0.35

            for x in range(max(0, pcx - hw), min(w, pcx + hw + 1)):
                u = (x - pcx) / max(1.0, float(hw))  # -1..+1 across pot face
                self.__pot_pixels.append((x, y, role, u))
                self.__pot_mask[y, x] = True
                if y < self.__pot_top_y[x]:
                    self.__pot_top_y[x] = y
                body_flat_l.append(y * w + x)
                body_u_l.append(u)
                body_spec_l.append(sp_m)
                body_scale_l.append(r_sc)
                body_amb_l.append(a_sc)

        # Ceramic pot feet resting on table_y
        if 0 <= ty < h:
            foot_off = max(2, phw - 3)
            foot_w = 2 if phw >= 6 else 1
            for side in (-1, 1):
                fx0 = pcx + side * foot_off - (1 if side > 0 and foot_w == 2 else 0)
                for dx in range(foot_w):
                    fx = fx0 + dx
                    if 0 <= fx < w:
                        self.__pot_pixels.append((fx, ty, 'foot', side * 0.6))
                        self.__pot_mask[ty, fx] = True
                        foot_flat_l.append(ty * w + fx)

        self.__pot_body_flat = np.array(body_flat_l, dtype=np.intp)
        pot_u = np.array(body_u_l, dtype=np.float32)
        self.__pot_u = pot_u
        self.__pot_u2_base = (np.float32(0.54) - (pot_u * pot_u) * np.float32(0.32)).astype(np.float32)
        self.__pot_spec_mult = np.array(body_spec_l, dtype=np.float32)
        self.__pot_role_scale = np.array(body_scale_l, dtype=np.float32)[:, np.newaxis]
        self.__pot_amb_scale = np.array(body_amb_l, dtype=np.float32)[:, np.newaxis]
        self.__pot_foot_flat = np.array(foot_flat_l, dtype=np.intp)

        # Lush domed moss mound & tiny suiseki viewing stone crowning the pot rim
        moss_hw = max(2, phw - 2)
        self.__moss_pixels: list[tuple[int, int, float, float]] = []
        moss_flat_l: list[int] = []
        moss_scale_l: list[float] = []
        rng_m = random.Random(self.__tree_count * 733 + 11)
        for x in range(max(0, pcx - moss_hw), min(w, pcx + moss_hw + 1)):
            frac = abs(x - pcx) / max(1.0, float(moss_hw))
            dome_h = 1 if (frac < 0.72 and h >= 24) else 0
            for dy in range(dome_h + 1):
                my = rim_y - dy
                if 0 <= my < h:
                    # Slight crown shading
                    shade = (1.0 - frac * 0.45) * (1.0 if dy == dome_h else 0.55)
                    jit = rng_m.uniform(-0.12, 0.12)
                    self.__moss_pixels.append((x, my, shade, jit))
                    moss_flat_l.append(my * w + x)
                    moss_scale_l.append(max(0.35, min(1.22, 0.55 + shade * 0.55 + jit)))
                    if my < self.__pot_top_y[x]:
                        self.__pot_top_y[x] = my

        self.__moss_flat = np.array(moss_flat_l, dtype=np.intp)
        self.__moss_scale = np.array(moss_scale_l, dtype=np.float32)[:, np.newaxis]

        # Tiny zen viewing rock nestled on the open side of the moss
        rock_x = pcx + self.__sweep_dir * max(2, moss_hw - 2)
        rock_y = max(0, rim_y - 1)
        self.__zen_rock: list[tuple[int, int, float]] = []
        rock_flat_l: list[int] = []
        rock_sh_l: list[float] = []
        if 1 <= rock_x < w - 1 and h >= 24:
            self.__zen_rock.append((rock_x, rock_y, 1.0))
            rock_flat_l.append(rock_y * w + rock_x)
            rock_sh_l.append(1.0)
            if 0 <= rock_x + self.__sweep_dir < w:
                self.__zen_rock.append((rock_x + self.__sweep_dir, rock_y, 0.65))
                rock_flat_l.append(rock_y * w + rock_x + self.__sweep_dir)
                rock_sh_l.append(0.65)
        self.__rock_flat = np.array(rock_flat_l, dtype=np.intp)
        if rock_sh_l:
            self.__rock_base_rgb = np.array(rock_sh_l, dtype=np.float32)[:, np.newaxis] * self._ZEN_ROCK_F32
        else:
            self.__rock_base_rgb = np.empty((0, 3), dtype=np.float32)

        # Plain Python int lists for ultra-fast particle collision lookups
        self.__stage_top_y_list = [int(self.__stage_top_y[x]) for x in range(w)]
        self.__surf_top_y_list = [min(int(self.__pot_top_y[x]), self.__stage_top_y_list[x]) for x in range(w)]

        # Combined pot+moss+rock flat index array (order: moss -> rock -> body -> foot, preserving exact overwrites)
        self.__pot_all_flat = np.concatenate((self.__moss_flat, self.__rock_flat, self.__pot_body_flat, self.__pot_foot_flat))
        self.__pot_off_rock = len(self.__moss_flat)
        self.__pot_off_body = self.__pot_off_rock + len(self.__rock_flat)
        self.__pot_off_foot = self.__pot_off_body + len(self.__pot_body_flat)

    def __build_procedural_tree(self):
        """Generate a unique gnarled bonsai skeleton + sculpted cloud foliage pads."""
        w, h = self.__w, self.__h
        sx, sy = self.__sx, self.__sy
        sd = self.__sweep_dir
        pcx = self.__pot_cx
        soil_y = float(self.__soil_y)
        sp = self.__species

        # Root base anchored slightly off pot center for authentic bonsai tension
        root_x = float(pcx) - sd * random.uniform(0.4, 1.8) * sx
        root_y = soil_y - (0.6 if h >= 24 else 0.1)

        # Pick bonsai artistic style
        if sp['id'] == 'pine':
            style = random.choice(['fukinagashi', 'shakan', 'moyogi'])
        elif sp['id'] == 'willow':
            style = random.choice(['moyogi', 'shakan'])
        else:
            style = random.choice(['moyogi', 'shakan', 'fukinagashi', 'semi_cascade'])

        # Trunk vertical reach (leaves generous sky above & clean margin on sides)
        apex_y = max(3.5 * sy, h * random.uniform(0.17, 0.25))
        trunk_h = max(5.0, root_y - apex_y)

        # Control points for gnarled S-curved trunk
        if style == 'moyogi':
            # Classic dramatic S-curve: bends back first, then arches proudly in sweep_dir
            p0 = (root_x, root_y)
            p1 = (root_x - sd * random.uniform(4.0, 7.5) * sx, root_y - trunk_h * random.uniform(0.28, 0.38))
            p2 = (root_x + sd * random.uniform(7.5, 13.0) * sx, root_y - trunk_h * random.uniform(0.62, 0.76))
            p3 = (root_x + sd * random.uniform(5.0, 10.0) * sx, apex_y)
        elif style == 'shakan':
            # Graceful wind-slanted trunk sweeping across the frame
            p0 = (root_x, root_y)
            p1 = (root_x + sd * random.uniform(2.0, 5.5) * sx, root_y - trunk_h * 0.34)
            p2 = (root_x + sd * random.uniform(9.5, 15.0) * sx, root_y - trunk_h * 0.68)
            p3 = (root_x + sd * random.uniform(11.0, 17.0) * sx, apex_y + 1.0 * sy)
        elif style == 'fukinagashi':
            # Bold ancient windswept arch
            p0 = (root_x, root_y)
            p1 = (root_x - sd * random.uniform(2.0, 4.5) * sx, root_y - trunk_h * 0.42)
            p2 = (root_x + sd * random.uniform(10.0, 16.5) * sx, root_y - trunk_h * 0.85)
            p3 = (root_x + sd * random.uniform(14.5, 20.5) * sx, apex_y + 1.8 * sy)
        else:
            # Semi-cascade: dramatic lower arch with graceful ascending crown
            p0 = (root_x, root_y)
            p1 = (root_x + sd * random.uniform(3.5, 7.0) * sx, root_y - trunk_h * 0.36)
            p2 = (root_x - sd * random.uniform(1.5, 4.5) * sx, root_y - trunk_h * 0.72)
            p3 = (root_x + sd * random.uniform(6.0, 11.5) * sx, apex_y + 0.6 * sy)

        # Clamp all trunk control points safely inside frame
        def _clamp_pt(pt: tuple[float, float], min_y: float = 3.0) -> tuple[float, float]:
            return (
                max(3.5 * sx, min(w - 1.0 - 3.5 * sx, pt[0])),
                max(min_y * sy, min(soil_y, pt[1])),
            )

        p1 = _clamp_pt(p1, 4.0)
        p2 = _clamp_pt(p2, 3.5)
        p3 = _clamp_pt(p3, 3.5)

        gnarl_phase = random.uniform(0.0, 2.0 * math.pi)
        gnarl_amp = random.uniform(0.6, 1.35) * sx

        def _trunk_pt(t: float) -> tuple[float, float]:
            bx, by = _cubic_bezier(p0, p1, p2, p3, t)
            # Subtle organic gnarl knots along mid-trunk (zero at root & apex)
            env = math.sin(t * math.pi)
            bx += math.sin(t * 9.5 + gnarl_phase) * gnarl_amp * env
            return bx, by

        # Rasterize branches into a pixel dictionary keyed by (ix, iy) keeping finest/earliest wood pixel
        # Value: [grow_t, shade_norm, is_core, thickness_rank]
        wood_map: dict[tuple[int, int], tuple[float, float, float]] = {}

        def _stamp_wood_segment(
            pts: list[tuple[float, float]],
            r_start: float,
            r_end: float,
            g_start: float,
            g_end: float,
        ):
            n = len(pts)
            if n < 2:
                return
            for i in range(n - 1):
                x0, y0 = pts[i]
                x1, y1 = pts[i + 1]
                seg_len = math.hypot(x1 - x0, y1 - y0)
                steps = max(1, int(math.ceil(seg_len * 2.5)))
                for s in range(steps + 1):
                    frac_seg = s / float(steps)
                    u = (i + frac_seg) / float(n - 1)
                    px = x0 + (x1 - x0) * frac_seg
                    py = y0 + (y1 - y0) * frac_seg
                    rad = r_start + (r_end - r_start) * u
                    gt = g_start + (g_end - g_start) * u

                    # Tangent normal for 3D cylindrical bark shading
                    tx = x1 - x0
                    ty = y1 - y0
                    tlen = max(1e-4, math.hypot(tx, ty))
                    nx = -ty / tlen
                    ny = tx / tlen

                    if rad <= 0.62:
                        ix = int(round(px))
                        iy = int(round(py))
                        if 0 <= ix < w and 0 <= iy < h:
                            # Crisp 1px twig
                            shade = 0.52 + 0.16 * max(-1.0, min(1.0, -ny))
                            key = (ix, iy)
                            prev = wood_map.get(key)
                            if prev is None or gt < prev[0]:
                                wood_map[key] = (gt, shade, rad)
                    else:
                        ir = int(math.ceil(rad + 0.4))
                        cx_i = int(round(px))
                        cy_i = int(round(py))
                        for oy in range(-ir, ir + 1):
                            iy = cy_i + oy
                            if iy < 0 or iy >= h:
                                continue
                            for ox in range(-ir, ir + 1):
                                ix = cx_i + ox
                                if ix < 0 or ix >= w:
                                    continue
                                dx = ix - px
                                dy = iy - py
                                d = math.hypot(dx, dy)
                                if d <= rad + 0.18:
                                    # Outer bark edge grows slightly after the core (natural thickening!)
                                    radial_delay = (d / max(0.5, rad)) * 0.12
                                    pix_gt = min(0.99, gt + radial_delay)
                                    # Cylindrical bark lighting: brighter on upper-left / sun-facing rim
                                    dot = (dx * (-0.55) + dy * (-0.75)) / max(0.6, rad)
                                    side_dot = (dx * nx + dy * ny) / max(0.6, rad)
                                    shade = max(0.05, min(1.0, 0.50 + dot * 0.38 + side_dot * 0.12))
                                    key = (ix, iy)
                                    prev = wood_map.get(key)
                                    if prev is None or pix_gt < prev[0] - 0.02 or (abs(pix_gt - prev[0]) <= 0.02 and rad > prev[2]):
                                        wood_map[key] = (pix_gt, shade, rad)

        # 1. Sample & stamp main trunk
        trunk_samples = [_trunk_pt(i / 28.0) for i in range(29)]
        r_base = max(0.85, 1.85 * min(sx, sy))
        r_apex = max(0.42, 0.52 * min(sx, sy))
        _stamp_wood_segment(trunk_samples, r_base, r_apex, 0.0, 0.48)

        # 2. Flared nebari surface roots gripping the mossy soil mound!
        for r_side in (-1.0, 1.0):
            root_len = random.uniform(2.2, 3.6) * sx
            r_pts = [
                (root_x, root_y - 0.8 * sy),
                (root_x + r_side * root_len * 0.55, root_y - 0.1 * sy),
                (root_x + r_side * root_len, root_y + 0.55 * sy),
            ]
            _stamp_wood_segment(r_pts, max(0.65, 1.05 * min(sx, sy)), 0.42, 0.02, 0.16)

        # 3. Primary boughs & recursive twigs + foliage cloud pad anchors!
        # Each pad anchor: dict with (cx, cy, rx, ry, grow_t, pad_idx, is_crown)
        pad_anchors: list[dict[str, Any]] = []

        # Define artistic primary bough blueprints with crisp vertical negative space (ma):
        # (attach_t, dir_sign, reach_x_range, rise_y_range, droop_mid, pad_rx_scale, is_hero)
        if style == 'semi_cascade':
            bough_specs = [
                (0.28, +sd, (19.0, 25.0), (-2.6, +0.4), +2.2, 1.10, True),   # Sweeping low semi-cascade hero limb
                (0.45, -sd, (8.5, 13.0), (+1.0, +3.4), -0.4, 0.88, False),   # Counter-balance bough
                (0.65, +sd, (13.0, 18.0), (+2.2, +4.4), -0.5, 0.94, False),  # Upper sweeping bough (clean sky gap!)
                (0.78, -sd, (6.5, 10.2), (+1.8, +3.8), -0.4, 0.78, False),   # High counter twig
            ]
        elif style == 'fukinagashi':
            bough_specs = [
                (0.30, +sd, (18.5, 24.5), (-0.8, +1.6), +1.0, 1.06, True),   # Low wind-driven hero bough
                (0.54, +sd, (13.5, 18.5), (+2.0, +4.4), -0.3, 0.92, False),  # Mid wind-swept tier
                (0.48, -sd, (6.5, 10.5), (+1.2, +3.4), -0.4, 0.80, False),   # Stabilizing back bough
                (0.76, +sd, (10.0, 14.5), (+2.0, +4.2), -0.3, 0.86, False),  # Upper wind-swept tier
            ]
        else:
            bough_specs = [
                (0.30, +sd, (17.5, 23.5), (-0.6, +1.8), +1.2, 1.08, True),   # Low horizontal sweeping hero bough
                (0.46, -sd, (9.0, 13.5), (+1.2, +3.8), +0.4, 0.90, False),   # Counter-balance bough
                (0.66, +sd, (13.0, 18.5), (+2.2, +4.6), +0.2, 0.94, False),  # Upper sweeping bough (distinct tier!)
                (0.78, -sd, (6.5, 10.4), (+1.6, +3.8), -0.2, 0.78, False),   # High counter-bough
            ]

        def _grow_branch_recursive(
            start: tuple[float, float],
            end: tuple[float, float],
            mid_bend_y: float,
            r0: float,
            r1: float,
            g0: float,
            g1: float,
            depth: int,
            dir_sign: int,
            pad_scale: float,
        ):
            # Clamp target gracefully within viewport
            margin_x = 4.2 * sx
            margin_top = 3.2 * sy
            max_y = soil_y - 2.6 * sy
            ex = max(margin_x, min(w - 1.0 - margin_x, end[0]))
            ey = max(margin_top, min(max_y, end[1]))
            mid_x = (start[0] + ex) * 0.5 + dir_sign * random.uniform(-1.0, 1.5) * sx
            mid_y = max(margin_top, min(max_y, (start[1] + ey) * 0.5 + mid_bend_y))

            pts = [_quad_bezier(start, (mid_x, mid_y), (ex, ey), k / 12.0) for k in range(13)]
            _stamp_wood_segment(pts, r0, r1, g0, g1)

            if depth == 1:
                # Fork 2 secondary sub-twigs from mid & outer section of this primary bough!
                sub_specs = [
                    (0.56, random.uniform(-0.15, 0.35), random.uniform(-3.0, -1.6) * sy, 0.65),
                    (0.82, random.uniform(0.25, 0.65), random.uniform(-2.6, -1.0) * sy, 0.58),
                ]
                for frac_u, ext_x_frac, dy_lift, ps in sub_specs:
                    sp0 = _quad_bezier(start, (mid_x, mid_y), (ex, ey), frac_u)
                    span_x = (ex - start[0]) * ext_x_frac + dir_sign * random.uniform(2.0, 4.2) * sx
                    sp1 = (sp0[0] + span_x, sp0[1] + dy_lift)
                    _grow_branch_recursive(
                        sp0, sp1,
                        random.uniform(-0.8, 0.6) * sy,
                        max(0.45, r0 * 0.62), 0.38,
                        g0 + (g1 - g0) * frac_u,
                        min(0.95, g1 + 0.14),
                        depth=2,
                        dir_sign=dir_sign,
                        pad_scale=pad_scale * ps,
                    )

                # Primary outer cloud pad anchored cleanly over the bough tip!
                pad_anchors.append({
                    'cx': ex,
                    'cy': ey - random.uniform(0.8, 1.5) * sy,
                    'rx': random.uniform(4.8, 6.4) * pad_scale * sx,
                    'ry': random.uniform(2.4, 3.2) * pad_scale * sp['pad_flatness'] * 2.0 * sy,
                    'grow_t': min(0.96, g1 + 0.04),
                    'is_crown': False,
                })
            elif depth == 2:
                # Small companion foliage tuft & optional fine tertiary twig
                if random.random() < 0.72:
                    t_end = (
                        ex + dir_sign * random.uniform(1.6, 3.2) * sx,
                        ey - random.uniform(0.8, 2.0) * sy,
                    )
                    _grow_branch_recursive(
                        (ex, ey), t_end, -0.3 * sy,
                        0.42, 0.32, g1, min(0.98, g1 + 0.08),
                        depth=3, dir_sign=dir_sign, pad_scale=pad_scale * 0.72,
                    )
                pad_anchors.append({
                    'cx': ex,
                    'cy': ey - random.uniform(0.5, 1.1) * sy,
                    'rx': random.uniform(3.4, 4.8) * pad_scale * sx,
                    'ry': random.uniform(1.8, 2.5) * pad_scale * sp['pad_flatness'] * 2.0 * sy,
                    'grow_t': min(0.97, g1 + 0.04),
                    'is_crown': False,
                })

        for attach_t, d_sign, reach_rng, rise_rng, droop, p_scale, is_hero in bough_specs:
            t_act = max(0.24, min(0.92, attach_t + random.uniform(-0.04, 0.04)))
            bx, by = _trunk_pt(t_act)
            reach = random.uniform(reach_rng[0], reach_rng[1]) * sx
            rise = random.uniform(rise_rng[0], rise_rng[1]) * sy
            end_pt = (bx + d_sign * reach, by - rise)
            r_bough = max(0.52, (1.05 if is_hero else 0.78) * min(sx, sy))
            g0 = t_act * 0.48
            g1 = min(0.82, g0 + (0.34 if is_hero else 0.28))
            _grow_branch_recursive(
                (bx, by), end_pt, droop * sy,
                r_bough, 0.45, g0, g1,
                depth=1, dir_sign=d_sign, pad_scale=p_scale,
            )

        # 4. Apical crown twigs & sculpted crown cloud pad!
        crown_x, crown_y = _trunk_pt(1.0)
        for c_dir in (-1, 1):
            c_end = (
                crown_x + c_dir * random.uniform(3.6, 6.2) * sx,
                crown_y - random.uniform(0.8, 2.2) * sy,
            )
            _grow_branch_recursive(
                (crown_x, crown_y), c_end, -0.5 * sy,
                max(0.45, 0.62 * min(sx, sy)), 0.36,
                0.46, 0.78, depth=2, dir_sign=c_dir, pad_scale=0.82,
            )
        pad_anchors.append({
            'cx': crown_x + sd * random.uniform(0.5, 2.5) * sx,
            'cy': crown_y - random.uniform(1.0, 1.8) * sy,
            'rx': random.uniform(5.2, 6.8) * sx,
            'ry': random.uniform(2.4, 3.2) * sp['pad_flatness'] * 2.0 * sy,
            'grow_t': 0.80,
            'is_crown': True,
        })

        # Store finalized wood pixels as compact parallel float32 numpy arrays for ultra-fast rendering!
        rng_bark = random.Random(self.__tree_count * 1237 + 5)
        n_wood = len(wood_map)
        self.__wood_x = np.empty(n_wood, dtype=np.int32)
        self.__wood_y = np.empty(n_wood, dtype=np.int32)
        self.__wood_grow = np.empty(n_wood, dtype=np.float32)
        self.__wood_shade = np.empty(n_wood, dtype=np.float32)
        self.__wood_tex = np.empty(n_wood, dtype=np.float32)
        self.__wood_mask = np.zeros((h, w), dtype=bool)

        for i, ((ix, iy), (gt, shade, _rad)) in enumerate(wood_map.items()):
            self.__wood_x[i] = ix
            self.__wood_y[i] = iy
            self.__wood_grow[i] = gt
            self.__wood_shade[i] = shade
            self.__wood_tex[i] = rng_bark.uniform(-sp['bark_roughness'], sp['bark_roughness'])
            self.__wood_mask[iy, ix] = True

        self.__wood_flat = (self.__wood_y.astype(np.intp) * w + self.__wood_x.astype(np.intp))
        self.__wood_base_sh = (self.__wood_shade + self.__wood_tex).astype(np.float32)

        # 5. Populate sculpted bonsai foliage cloud pads as dense organic pixel clusters!
        # Use a pixel map so overlapping sub-pads merge seamlessly while preserving crisp 3D pad shading!
        leaf_map: dict[tuple[int, int], tuple[float, float, float, float, float, int, float]] = {}
        # Value: (grow_t, shade_h, bloom_t, autumn_t, drop_t, pal_idx, val_jitter)
        n_aut_pal = len(sp['autumn_pal'])
        rng_l = random.Random(self.__tree_count * 5003 + 29)

        self.__pad_centers: list[tuple[float, float, float, float]] = []
        for p_idx, pad in enumerate(pad_anchors):
            cx = max(2.5, min(w - 3.5, pad['cx']))
            cy = max(2.0, min(soil_y - 3.0, pad['cy']))
            rx = max(1.8, pad['rx'])
            ry = max(1.2, pad['ry'])
            p_gt = pad['grow_t']
            self.__pad_centers.append((cx, cy, rx, ry))

            # Per-pad phase for organic scalloped edge ripples
            sc_p1 = rng_l.uniform(0.0, 2.0 * math.pi)
            sc_p2 = rng_l.uniform(0.0, 2.0 * math.pi)
            # Stagger autumn transition slightly per pad so colors sweep organically across the tree!
            pad_aut_bias = (cx / max(1.0, float(w))) * 0.22 + (1.0 - cy / max(1.0, float(h))) * 0.16

            ix0 = max(1, int(math.floor(cx - rx - 1.0)))
            ix1 = min(w - 2, int(math.ceil(cx + rx + 1.0)))
            iy0 = max(1, int(math.floor(cy - ry - 1.0)))
            iy1 = min(int(soil_y) - 2, int(math.ceil(cy + ry * 0.72)))

            for iy in range(iy0, iy1 + 1):
                for ix in range(ix0, ix1 + 1):
                    dx = (ix - cx) / rx
                    # Bonsai cloud pads are flatter on the underside, plump & domed on top!
                    dy_raw = (iy - cy) / ry
                    dy = dy_raw * (1.42 if dy_raw > 0.0 else 1.0)
                    dist = math.hypot(dx, dy)
                    ang = math.atan2(dy, dx)
                    scallop = 1.0 + 0.14 * math.sin(ang * 3.0 + sc_p1) + 0.09 * math.cos(ang * 5.0 + sc_p2)
                    if dist > scallop:
                        continue
                    # Airy lacy pixel holes on extreme fringe (never a hard geometric ellipse!)
                    if dist > scallop * 0.86 and rng_l.random() < 0.28:
                        continue

                    # 3D volumetric pad shading: 0.0 deep shaded underside -> 1.0 sunlit crown rim
                    shade_h = max(0.0, min(1.0, 0.56 - dy_raw * 0.44 - dx * 0.14 * sd + rng_l.uniform(-0.08, 0.08)))
                    # Leaves emerge slightly after their branch tip finishes growing
                    leaf_gt = min(0.995, p_gt + dist * 0.06 + rng_l.uniform(0.0, 0.035))
                    bloom_t = max(0.0, min(1.0, (1.0 - shade_h) * 0.42 + rng_l.uniform(0.0, 0.58)))
                    aut_t = max(0.02, min(0.96, pad_aut_bias + (1.0 - shade_h) * 0.22 + rng_l.uniform(0.0, 0.46)))
                    drop_t = max(0.05, min(0.98, 0.12 + pad_aut_bias * 0.65 + rng_l.uniform(0.0, 0.72)))
                    pal_idx = (p_idx + rng_l.randint(0, n_aut_pal - 1)) % n_aut_pal
                    vj = rng_l.uniform(-0.10, 0.10)

                    key = (ix, iy)
                    prev = leaf_map.get(key)
                    if prev is None or shade_h > prev[1]:
                        leaf_map[key] = (leaf_gt, shade_h, bloom_t, aut_t, drop_t, pal_idx, vj)

        # Ensure gnarled trunk interior peeks cleanly through lower undersides where appropriate
        n_leaves = len(leaf_map)
        self.__n_leaves = n_leaves
        self.__leaf_x = np.empty(n_leaves, dtype=np.int32)
        self.__leaf_y = np.empty(n_leaves, dtype=np.int32)
        self.__leaf_grow = np.empty(n_leaves, dtype=np.float32)
        self.__leaf_shade = np.empty(n_leaves, dtype=np.float32)
        self.__leaf_bloom = np.empty(n_leaves, dtype=np.float32)
        self.__leaf_autumn = np.empty(n_leaves, dtype=np.float32)
        self.__leaf_drop = np.empty(n_leaves, dtype=np.float32)
        self.__leaf_pal = np.empty(n_leaves, dtype=np.int32)
        self.__leaf_jitter = np.empty(n_leaves, dtype=np.float32)
        self.__leaf_is_accent = np.zeros(n_leaves, dtype=bool)
        self.__leaf_dropped = np.zeros(n_leaves, dtype=bool)
        self.__leaf_sway_phase = np.empty(n_leaves, dtype=np.float32)
        self.__leaf_mask = np.zeros((h, w), dtype=bool)

        for i, ((ix, iy), (gt, sh, bt, at, dt_val, pidx, vj)) in enumerate(leaf_map.items()):
            self.__leaf_x[i] = ix
            self.__leaf_y[i] = iy
            self.__leaf_grow[i] = gt
            self.__leaf_shade[i] = sh
            self.__leaf_bloom[i] = bt
            self.__leaf_autumn[i] = at
            self.__leaf_drop[i] = dt_val
            self.__leaf_pal[i] = pidx
            self.__leaf_jitter[i] = vj
            self.__leaf_is_accent[i] = (sh > 0.72 and rng_l.random() < 0.16)
            self.__leaf_sway_phase[i] = ix * 0.24 + iy * 0.17 + rng_l.uniform(0.0, 1.5)
            self.__leaf_mask[iy, ix] = True

        # Precompute exact Spring & Summer volumetric leaf RGBs, autumn shaded RGBs, and flat indices!
        self.__leaf_flat = (self.__leaf_y.astype(np.intp) * w + self.__leaf_x.astype(np.intp))
        lsh_all = np.clip(self.__leaf_shade + self.__leaf_jitter, np.float32(0.0), np.float32(1.0))
        t_lo_all = (np.minimum(lsh_all, np.float32(0.52)) * np.float32(1.0 / 0.52))[:, np.newaxis]
        t_hi_all = (np.maximum(lsh_all - np.float32(0.52), np.float32(0.0)) * np.float32(1.0 / 0.48))[:, np.newaxis]
        sp_f = self.__species_f32
        self.__leaf_spring_rgb = (
            sp_f['spring_dark']
            + (sp_f['spring_mid'] - sp_f['spring_dark']) * t_lo_all
            + (sp_f['spring_light'] - sp_f['spring_mid']) * t_hi_all
        ).astype(np.float32)
        self.__leaf_summer_rgb = (
            sp_f['summer_dark']
            + (sp_f['summer_mid'] - sp_f['summer_dark']) * t_lo_all
            + (sp_f['summer_light'] - sp_f['summer_mid']) * t_hi_all
        ).astype(np.float32)
        self.__leaf_lsh_006 = (lsh_all * np.float32(0.06))[:, np.newaxis]
        self.__leaf_aut_off = (self.__leaf_autumn * np.float32(0.72)).astype(np.float32)
        aut_pal_f32 = sp_f['autumn_pal']
        self.__leaf_aut_cols = np.clip(
            aut_pal_f32[self.__leaf_pal % len(aut_pal_f32)] * (np.float32(0.48) + np.float32(0.66) * lsh_all)[:, np.newaxis],
            np.float32(0.0),
            np.float32(255.0),
        ).astype(np.float32)
        self.__leaf_accent_idx = np.flatnonzero(self.__leaf_is_accent)
        self.__n_dropped = 0
        self.__active_leaf_dirty = False
        self.__act_leaf_flat = self.__leaf_flat
        self.__act_leaf_spring = self.__leaf_spring_rgb
        self.__act_leaf_summer = self.__leaf_summer_rgb
        self.__act_leaf_sway = self.__leaf_sway_phase
        self.__act_leaf_lsh_006 = self.__leaf_lsh_006
        self.__act_leaf_aut_off = self.__leaf_aut_off
        self.__act_leaf_aut_cols = self.__leaf_aut_cols

        # 6. Special hanging elements (Weeping Willow fronds, Wisteria racemes, Black Pine cones!)
        self.__hanging_fronds: list[dict[str, Any]] = []
        self.__pine_cones: list[dict[str, Any]] = []

        if sp['hanging'] == 'willow':
            # Graceful weeping curtain tendrils hanging from beneath every canopy pad!
            used_x: set[int] = set()
            for cx, cy, rx, ry in self.__pad_centers:
                count = max(2, int(round(rx * 0.85)))
                for k in range(count):
                    fx = cx - rx * 0.75 + (1.5 * rx * k / max(1, count - 1)) + rng_l.uniform(-0.4, 0.4)
                    if int(round(fx)) in used_x:
                        fx += 1.0
                    used_x.add(int(round(fx)))
                    if fx < 2.0 or fx > w - 3.0:
                        continue
                    max_drop = max(2.0, (soil_y - 2.0) - (cy + ry * 0.35))
                    length = min(max_drop, rng_l.uniform(4.0, 8.2) * sy)
                    if length >= 2.2:
                        self.__hanging_fronds.append({
                            'x': fx,
                            'y': cy + ry * 0.28,
                            'len': length,
                            'phase': fx * 0.22 + rng_l.uniform(0.0, 1.2),
                            'autumn_t': rng_l.uniform(0.15, 0.72),
                            'drop_t': rng_l.uniform(0.45, 0.94),
                            'grow_t': rng_l.uniform(0.84, 0.96),
                        })
        elif sp['hanging'] == 'wisteria':
            # Cascading lavender-violet flower racemes draping gracefully below canopy pads!
            used_x_w: set[int] = set()
            for cx, cy, rx, ry in self.__pad_centers:
                count = max(2, int(round(rx * 0.65)))
                for k in range(count):
                    fx = cx - rx * 0.72 + (1.44 * rx * k / max(1, count - 1)) + rng_l.uniform(-0.3, 0.3)
                    ix_k = int(round(fx))
                    if ix_k in used_x_w or abs(fx - root_x) < 1.5:
                        continue
                    used_x_w.add(ix_k)
                    if fx < 2.0 or fx > w - 3.0:
                        continue
                    max_drop = max(2.0, (soil_y - 2.5) - (cy + ry * 0.25))
                    length = min(max_drop, rng_l.uniform(3.2, 6.2) * sy)
                    if length >= 2.0:
                        self.__hanging_fronds.append({
                            'x': fx,
                            'y': cy + ry * 0.20,
                            'len': length,
                            'phase': fx * 0.28 + rng_l.uniform(0.0, 1.5),
                            'autumn_t': rng_l.uniform(0.12, 0.60),
                            'drop_t': rng_l.uniform(0.28, 0.80),
                            'grow_t': rng_l.uniform(0.84, 0.96),
                        })
        elif sp['hanging'] == 'cones':
            # Tiny golden pinecones nestled under the pine needle pads
            for cx, cy, rx, ry in self.__pad_centers:
                for _ in range(2 if w >= 48 else 1):
                    px = int(round(cx + rng_l.uniform(-rx * 0.55, rx * 0.55)))
                    py = int(round(cy + ry * 0.42 + rng_l.uniform(0.0, 0.7)))
                    if 1 <= px < w - 1 and 2 <= py < int(soil_y) - 1:
                        self.__pine_cones.append({
                            'x': px,
                            'y': py,
                            'grow_t': rng_l.uniform(0.88, 0.97),
                        })

        # Pack hanging fronds & pine cones into compact float32 SoA arrays for vectorized rendering!
        n_fr = len(self.__hanging_fronds)
        self.__n_fronds = n_fr
        self.__fr_x = np.array([fr['x'] for fr in self.__hanging_fronds], dtype=np.float32)
        self.__fr_y = np.array([fr['y'] for fr in self.__hanging_fronds], dtype=np.float32)
        self.__fr_len = np.array([fr['len'] for fr in self.__hanging_fronds], dtype=np.float32)
        self.__fr_phase = np.array([fr['phase'] for fr in self.__hanging_fronds], dtype=np.float32)
        self.__fr_aut = np.array([fr['autumn_t'] for fr in self.__hanging_fronds], dtype=np.float32)
        self.__fr_drop = np.array([fr['drop_t'] for fr in self.__hanging_fronds], dtype=np.float32)
        self.__fr_grow = np.array([fr['grow_t'] for fr in self.__hanging_fronds], dtype=np.float32)
        if sp['hanging'] == 'willow':
            g_full = np.clip((np.float32(1.0) - self.__fr_grow + np.float32(0.08)) * np.float32(6.0), np.float32(0.25), np.float32(1.0))
        else:
            g_full = np.minimum(np.float32(1.0), (np.float32(1.0) - self.__fr_grow + np.float32(0.08)) * np.float32(6.0))
        self.__fr_len_full = (self.__fr_len * g_full).astype(np.float32)
        self.__fr_full_steps = np.maximum(2, np.rint(self.__fr_len_full * np.float32(1.4 if sp['hanging'] == 'willow' else 1.35)).astype(np.int32))
        self.__fr_cache_is_full = False
        self.__fr_s_fy_full = np.empty(0, dtype=np.float32)
        self.__fr_cache_steps: np.ndarray | None = None
        self.__fr_s_fidx = np.empty(0, dtype=np.intp)
        self.__fr_s_u = np.empty(0, dtype=np.float32)
        self.__fr_s_1mu = np.empty(0, dtype=np.float32)
        self.__fr_s_u2_sx = np.empty(0, dtype=np.float32)
        self.__fr_s_bx = np.empty(0, dtype=np.float32)
        self.__fr_s_by = np.empty(0, dtype=np.float32)
        self.__fr_s_ph_u = np.empty(0, dtype=np.float32)
        self.__fr_s_alpha = np.empty(0, dtype=np.float32)
        self.__fr_s_base_col = np.empty((0, 3), dtype=np.float32)
        self.__fr_s_glow_u = np.empty(0, dtype=np.float32)

        self.__cone_flat = np.array([cn['y'] * w + cn['x'] for cn in self.__pine_cones], dtype=np.intp)
        self.__cone_grow = np.array([cn['grow_t'] for cn in self.__pine_cones], dtype=np.float32)

        # 7. Precompute winter snow-catching surface pixels (bare branches, pine pads, pot rim, stage!)
        self.__build_snow_surface_map()

    def __build_snow_surface_map(self):
        """Identify every pixel directly atop a branch, pine pad, pot rim, or stage where snow settles."""
        w, h = self.__w, self.__h
        solid = np.zeros((h, w), dtype=bool)
        # Bare gnarled branches always catch snow
        solid |= self.__wood_mask
        # Evergreen pine keeps its dense needle pads, so snow pillows form right atop them!
        if self.__species['evergreen']:
            solid |= self.__leaf_mask
        # Ceramic pot & mossy soil
        solid |= self.__pot_mask
        for mx, my, _, _ in self.__moss_pixels:
            solid[my, mx] = True
        # Stage top surface (wooden tokonoma table or mossy cliff)
        for x in range(w):
            sy_top = self.__stage_top_y_list[x]
            if 0 <= sy_top < h:
                solid[sy_top:, x] = True

        # A pixel (x, y) is a snow resting pixel if it is air (not solid) AND directly above solid!
        snow_surface = np.zeros((h, w), dtype=bool)
        snow_surface[:-1, :] = (~solid[:-1, :]) & solid[1:, :]
        # Keep top border pixel clear so frame edge looks neat
        snow_surface[0, :] = False
        self.__snow_surface_mask = snow_surface
        # Precomputed coordinate lists of snow-catching cells for fast ambient snow settling
        ys, xs = np.where(snow_surface)
        self.__snow_cells_y = ys
        self.__snow_cells_x = xs
        self.__snow_cells_y_list = ys.tolist()
        self.__snow_cells_x_list = xs.tolist()
        # Distinguish branch/canopy snow vs ground/table snow so branch caps stay crisp and luminous
        self.__snow_is_tree = np.zeros((h, w), dtype=bool)
        tree_solid = self.__wood_mask | (self.__leaf_mask if self.__species['evergreen'] else np.zeros((h, w), dtype=bool))
        self.__snow_is_tree[:-1, :] = (~solid[:-1, :]) & tree_solid[1:, :]

    def __build_fireflies(self):
        w = self.__w
        n_ff = 9 if w >= 48 else 4
        self.__fireflies = []
        for i in range(n_ff):
            if i < n_ff // 2 and self.__pad_centers:
                # Canopy dancers weaving around boughs
                cx, cy, rx, ry = random.choice(self.__pad_centers)
                ax, ay = cx, cy + ry * 0.8
            else:
                # Open-air twilight dancers hovering gracefully over the pot, moss & dark valley!
                ax = float(self.__pot_cx) + self.__sweep_dir * random.uniform(4.0, 24.0) * self.__sx
                ax = max(3.0, min(w - 4.0, ax))
                ay = float(self.__table_y) - random.uniform(3.0, 9.5) * self.__sy
                rx, ry = 5.0 * self.__sx, 2.5 * self.__sy
            self.__fireflies.append({
                'x': max(2.0, min(w - 3.0, ax + random.uniform(-rx, rx))),
                'y': max(3.0, min(self.__table_y - 1.5, ay + random.uniform(-ry, ry))),
                'vx': random.uniform(-2.2, 2.2),
                'vy': random.uniform(-1.2, 1.2),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(2.2, 3.8),
                'anchor_x': ax,
                'anchor_y': ay,
            })

    # ------------------------------------------------------------------
    # SIMULATION TICK
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        # Advance seasonal clock or rebirth sequence
        if self.__mode == 'season':
            if self.__growth < 1.0:
                self.__growth = min(1.0, self.__growth + self.__initial_grow_rate * dt)
            self.__s_pos += dt / self.__season_duration
            if self.__s_pos >= 4.0:
                self.__s_pos = 4.0
                self.__mode = 'rebirth'
                self.__rebirth_t = 0.0
                self.__rebirth_dissolve = 0.0
                self.__rebirth_new_tree_ready = False
                self.__seed = None
                self.__seed_burst = 0.0
                self.__spawn_rebirth_sparks()
        else:
            self.__update_rebirth(dt)

        s_pos = self.__s_pos % 4.0 if self.__mode == 'season' else 0.0
        zenith, mid, horizon, star_vis, sun_vis, moon_vis, sun_tint = self.__sample_sky(s_pos)

        # Populate reusable float32 vectors for horizon & sun_tint once per frame
        vh = self.__v3_horizon
        vh[0], vh[1], vh[2] = horizon[0], horizon[1], horizon[2]
        vs = self.__v3_sun
        vs[0], vs[1], vs[2] = sun_tint[0], sun_tint[1], sun_tint[2]

        # Update dynamic wind, seasonal weather, and particle systems
        self.__update_wind_and_weather(dt, s_pos)
        self.__update_clouds_and_shooting_star(dt, star_vis)
        self.__update_seasonal_particles(dt, s_pos)

        # --- RENDER PIPELINE (all mutations write in-place into self.__canvas!) ---
        self.__render_sky(zenith, mid, horizon, s_pos)
        self.__render_stars_and_shooting_star(star_vis)
        cel_x, _ = self.__render_sun_and_moon(s_pos, sun_vis, moon_vis, sun_tint)
        self.__render_clouds(horizon, sun_tint, sun_vis, moon_vis)
        self.__render_mountains(horizon, zenith, s_pos)
        self.__render_stage(horizon, sun_tint, s_pos)

        # Render bonsai tree (trunk, canopy, hanging tendrils, pinecones) & pot
        light_dir_x = max(-1.0, min(1.0, (cel_x - self.__pot_cx) / max(12.0, self.__w * 0.45)))
        self.__render_pot_and_moss(horizon, sun_tint, light_dir_x, s_pos)
        self.__render_bonsai_tree(s_pos, light_dir_x)

        # Render snow accumulation, settled petals & autumn leaf drifts
        self.__render_settled_ground_overlays(s_pos)
        self.__render_snow_accumulation(horizon, moon_vis)

        # Render active foreground particles (rain, petals, autumn leaves, snow, fireflies, rebirth)
        self.__render_particles(s_pos)

        # Soft rose-gold dawn mist veil smoothing the rebirth transition between pots/stages
        if self.__rebirth_mist > 0.01:
            a = np.float32(self.__rebirth_mist * 0.58)
            self.__canvas *= (np.float32(1.0) - a)
            self.__canvas += self._MIST_REBIRTH_F32 * a

        np.minimum(self.__canvas, np.float32(255.0), out=self.__canvas)
        frame = self.__canvas.astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_rebirth(self, dt: float):
        """Poetic thaw -> dissolution into rose-gold motes -> falling golden seed -> fresh sprout!"""
        self.__rebirth_t += dt
        frac = self.__rebirth_t / self.__rebirth_duration

        # Soft dawn-mist swell peaking right as the ceramic pot & stage transform at frac=0.34
        if 0.22 <= frac <= 0.46:
            self.__rebirth_mist = math.sin(((frac - 0.22) / 0.24) * math.pi)
        else:
            self.__rebirth_mist = 0.0

        # Phase 1 (0.00..0.34): Winter snow thaws & old bare tree dissolves into rising golden sparks
        if frac < 0.34:
            u = frac / 0.34
            self.__rebirth_dissolve = u
            if self.__has_snow:
                self.__snow_grid *= np.float32(max(0.0, 1.0 - dt * 2.8))
                if float(self.__snow_grid.max()) <= 0.03:
                    self.__snow_grid[:] = 0.0
                    self.__has_snow = False
            self.__leaf_drifts = [d for d in self.__leaf_drifts if random.random() > dt * 2.0]
        # Phase 2 (0.34..0.56): Luminous golden seed drifts down from the rose-gold dawn into the moss!
        elif frac < 0.56:
            self.__rebirth_dissolve = 1.0
            if self.__has_snow:
                self.__snow_grid[:] = 0.0
                self.__has_snow = False
            u = (frac - 0.34) / 0.22
            if self.__seed is None:
                # Generate the new bonsai right as the seed descends so the pot is ready!
                if not self.__rebirth_new_tree_ready:
                    self.__generate_new_bonsai(initial=False)
                    self.__rebirth_new_tree_ready = True
                    self.__growth = 0.0
                self.__seed = {
                    'start_x': float(self.__pot_cx) - self.__sweep_dir * 4.0 * self.__sx,
                    'start_y': 2.0,
                    'x': float(self.__pot_cx),
                    'y': 2.0,
                    'target_x': float(self.__pot_cx) - self.__sweep_dir * 0.8 * self.__sx,
                    'target_y': float(self.__soil_y) - 0.5,
                }
            sd_d = self.__seed
            eased = u * u * (3.0 - 2.0 * u)
            sd_d['x'] = sd_d['start_x'] + (sd_d['target_x'] - sd_d['start_x']) * eased + math.sin(u * math.pi * 2.0) * 1.4 * self.__sx * (1.0 - u)
            sd_d['y'] = sd_d['start_y'] + (sd_d['target_y'] - sd_d['start_y']) * eased
        # Phase 3 (0.56..1.00): Seed burst -> vibrant procedural bonsai sprouts & branches rapidly!
        else:
            if not self.__rebirth_new_tree_ready:
                self.__generate_new_bonsai(initial=False)
                self.__rebirth_new_tree_ready = True
                self.__growth = 0.0
            if self.__seed is not None:
                self.__seed = None
                self.__seed_burst = 1.0
            u = (frac - 0.56) / 0.44
            self.__rebirth_dissolve = 0.0
            self.__growth = min(0.84, _smoothstep(0.0, 1.0, u) * 0.84)

        self.__seed_burst = max(0.0, self.__seed_burst - dt * 1.8)

        # Update rising rebirth sparks
        alive_sparks: list[dict[str, Any]] = []
        for sp in self.__rebirth_sparks:
            sp['age'] += dt
            if sp['age'] < sp['life']:
                sp['x'] += (sp['vx'] + math.sin(self.__time * 3.0 + sp['phase']) * 1.2) * dt
                sp['y'] += sp['vy'] * dt
                alive_sparks.append(sp)
        self.__rebirth_sparks = alive_sparks

        if frac >= 1.0:
            self.__mode = 'season'
            self.__s_pos = 0.02
            self.__rebirth_dissolve = 0.0
            self.__rebirth_mist = 0.0
            self.__initial_grow_rate = 0.16 / 1.8  # Finish final 16% unfurling into lush Spring Bloom!

    def __spawn_rebirth_sparks(self):
        n_wood = len(self.__wood_x)
        if n_wood == 0:
            return
        step = max(1, n_wood // (28 if self.__w >= 48 else 14))
        for i in range(0, n_wood, step):
            self.__rebirth_sparks.append({
                'x': float(self.__wood_x[i]),
                'y': float(self.__wood_y[i]),
                'vx': random.uniform(-1.5, 1.5),
                'vy': random.uniform(-5.5, -2.5) * self.__sy,
                'age': 0.0,
                'life': random.uniform(1.1, 2.1),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'col': random.choice([
                    (255.0, 218.0, 134.0),
                    (255.0, 178.0, 152.0),
                    (255.0, 242.0, 198.0),
                ]),
            })

    def __sample_sky(self, s_pos: float):
        kfs = self._SKY_KEYFRAMES
        for i in range(len(kfs) - 1):
            p0, z0, m0, h0, st0, su0, mo0, t0 = kfs[i]
            p1, z1, m1, h1, st1, su1, mo1, t1 = kfs[i + 1]
            if p0 <= s_pos <= p1:
                u = (s_pos - p0) / max(1e-6, p1 - p0)
                u = u * u * (3.0 - 2.0 * u)
                return (
                    _lerp_rgb(z0, z1, u),
                    _lerp_rgb(m0, m1, u),
                    _lerp_rgb(h0, h1, u),
                    st0 + (st1 - st0) * u,
                    su0 + (su1 - su0) * u,
                    mo0 + (mo1 - mo0) * u,
                    _lerp_rgb(t0, t1, u),
                )
        _, z, m, h, st, su, mo, t = kfs[0]
        return z, m, h, st, su, mo, t

    def __update_wind_and_weather(self, dt: float, s_pos: float):
        # Periodic gusts (strongest in Autumn to strip fiery leaves, gentle in Spring/Winter)
        self.__wind_timer -= dt
        if self.__wind_timer <= 0.0:
            if 2.25 <= s_pos <= 2.98 and self.__mode == 'season':
                self.__wind_target = random.uniform(0.85, 1.85) * self.__sweep_dir
                self.__wind_timer = random.uniform(1.6, 3.2)
            elif 0.15 <= s_pos <= 0.95:
                self.__wind_target = random.uniform(0.35, 0.90) * self.__sweep_dir
                self.__wind_timer = random.uniform(2.2, 4.2)
            else:
                self.__wind_target = random.uniform(0.15, 0.50) * self.__sweep_dir
                self.__wind_timer = random.uniform(2.5, 5.0)
        self.__wind_gust += (self.__wind_target - self.__wind_gust) * min(1.0, dt * 1.4)

        # Brief refreshing summer passing rain shower around s_pos in [1.22, 1.45]
        if self.__mode == 'season' and 1.22 <= s_pos <= 1.45:
            rain_env = math.sin(((s_pos - 1.22) / 0.23) * math.pi)
            target_rain = max(0.0, min(1.0, rain_env * 1.25))
        else:
            target_rain = 0.0
        self.__rain_intensity += (target_rain - self.__rain_intensity) * min(1.0, dt * 2.8)
        if self.__rain_intensity < 0.01 and target_rain == 0.0:
            self.__rain_intensity = 0.0

    def __update_clouds_and_shooting_star(self, dt: float, star_vis: float):
        w = self.__w
        for cl in self.__clouds:
            cl['x'] += (cl['vx'] + self.__wind_gust * 0.35) * dt
            if cl['x'] > w + cl['rx'] + 4.0:
                cl['x'] = -cl['rx'] - 3.0
            elif cl['x'] < -cl['rx'] - 4.0:
                cl['x'] = w + cl['rx'] + 3.0

        if self.__shooting_star is not None:
            ss = self.__shooting_star
            ss['age'] += dt
            ss['x'] += ss['vx'] * dt
            ss['y'] += ss['vy'] * dt
            if ss['age'] >= ss['life']:
                self.__shooting_star = None
                self.__next_shooting_star = random.uniform(7.0, 15.0)
        elif star_vis > 0.65 and self.__rain_intensity < 0.1:
            self.__next_shooting_star -= dt
            if self.__next_shooting_star <= 0.0:
                d = random.choice([-1.0, 1.0])
                self.__shooting_star = {
                    'x': random.uniform(w * 0.16, w * 0.84),
                    'y': random.uniform(1.0, max(2.5, self.__horizon_y * 0.32)),
                    'vx': d * random.uniform(22.0, 34.0) * self.__sx,
                    'vy': random.uniform(6.0, 11.0) * self.__sy,
                    'age': 0.0,
                    'life': random.uniform(0.38, 0.65),
                }

    def __spawn_petal(self, pre_scatter: bool = False):
        if not self.__pad_centers:
            return
        cx, cy, rx, ry = random.choice(self.__pad_centers)
        col = random.choice(self.__species['petal_colors'])
        if pre_scatter:
            px = random.uniform(2.0, self.__w - 3.0)
            py = random.uniform(max(2.0, cy - 1.0), float(self.__table_y - 1.0))
        else:
            px = cx + random.uniform(-rx * 0.8, rx * 0.8)
            py = cy + random.uniform(-ry * 0.5, ry * 0.5)
        self.__petals.append({
            'x': px,
            'y': py,
            'vx': self.__sweep_dir * random.uniform(2.6, 5.2) * self.__sx,
            'vy': random.uniform(2.2, 4.0) * self.__sy,
            'phase': random.uniform(0.0, 2.0 * math.pi),
            'col': col,
            'alpha': random.uniform(0.78, 1.0),
        })

    def __update_seasonal_particles(self, dt: float, s_pos: float):
        w, h = self.__w, self.__h
        in_season = (self.__mode == 'season')
        surf_top_y = self.__surf_top_y_list
        stage_top_y = self.__stage_top_y_list
        now = self.__time
        wind_g = self.__wind_gust

        # 1. SPRING DRIFTING PETALS (s_pos in [0.0, 1.05])
        if in_season and s_pos < 1.05 and self.__growth > 0.72:
            petal_rate = math.sin(min(1.0, s_pos / 1.05) * math.pi)
            max_petals = int((18 if w >= 48 else 8) * (0.50 + 0.50 * petal_rate))
            if len(self.__petals) < max_petals and random.random() < dt * 10.5 * (0.45 + 0.55 * petal_rate):
                self.__spawn_petal()

        if self.__petals:
            alive_petals: list[dict[str, Any]] = []
            max_settled = 24 if w >= 48 else 10
            t_p1 = now * 3.4
            t_p2 = now * 2.6
            wg_28 = wind_g * 2.8
            for p in self.__petals:
                ph = p['phase']
                p['x'] += (p['vx'] + wg_28 + math.sin(t_p1 + ph) * 1.8) * dt
                p['y'] += (p['vy'] + math.cos(t_p2 + ph) * 0.7) * dt
                ix = int(round(p['x']))
                iy = int(round(p['y']))
                landed = False
                if 0 <= ix < w:
                    sy_v = surf_top_y[ix]
                    if iy >= sy_v - 1 and sy_v < h:
                        landed = True
                        if len(self.__settled_petals) < max_settled:
                            self.__settled_petals.append({
                                'x': ix,
                                'y': max(0, sy_v - 1),
                                'col': p['col'],
                                'age': 0.0,
                                'life': random.uniform(4.5, 8.5),
                            })
                if not landed and -3.0 <= p['x'] <= w + 3.0 and p['y'] < h + 1.0:
                    alive_petals.append(p)
            self.__petals = alive_petals

        # Age settled spring petals gently
        if self.__settled_petals:
            alive_settled: list[dict[str, Any]] = []
            for sp in self.__settled_petals:
                sp['age'] += dt
                if sp['age'] < sp['life']:
                    alive_settled.append(sp)
            self.__settled_petals = alive_settled

        # 2. SUMMER RAIN SHOWER & SPLASHES
        if self.__rain_intensity > 0.04:
            target_drops = int((22 if w >= 48 else 10) * self.__rain_intensity)
            while len(self.__raindrops) < target_drops:
                self.__raindrops.append({
                    'x': random.uniform(-4.0, w + 6.0),
                    'y': random.uniform(-4.0, float(self.__table_y)),
                    'speed': random.uniform(26.0, 38.0) * self.__sy,
                    'alpha': random.uniform(0.38, 0.78),
                })
        if self.__raindrops:
            alive_drops: list[dict[str, float]] = []
            for dr in self.__raindrops:
                spd = dr['speed']
                dr['x'] -= spd * 0.22 * dt
                dr['y'] += spd * dt
                ix = int(round(dr['x']))
                sy_v = surf_top_y[ix] if 0 <= ix < w else self.__table_y
                if dr['y'] >= sy_v:
                    if 0 <= ix < w and sy_v < h and len(self.__rain_splashes) < 10 and random.random() < 0.35:
                        self.__rain_splashes.append({
                            'x': float(ix),
                            'y': float(max(0, sy_v - 1)),
                            'age': 0.0,
                            'life': random.uniform(0.16, 0.30),
                        })
                    if self.__rain_intensity > 0.05:
                        dr['x'] = random.uniform(0.0, w + 8.0)
                        dr['y'] = random.uniform(-5.0, -0.5)
                        alive_drops.append(dr)
                else:
                    alive_drops.append(dr)
            self.__raindrops = alive_drops

        if self.__rain_splashes:
            alive_spl: list[dict[str, float]] = []
            for sp in self.__rain_splashes:
                sp['age'] += dt
                if sp['age'] < sp['life']:
                    alive_spl.append(sp)
            self.__rain_splashes = alive_spl

        # 3. SUMMER TWILIGHT FIREFLIES (active s_pos in [1.52, 2.08])
        if in_season and 1.48 <= s_pos <= 2.12:
            damp = 1.0 - 0.85 * dt
            sy_off = 2.0 * self.__sy
            max_y = self.__table_y - 1.2
            max_x = w - 2.5
            for ff in self.__fireflies:
                ax_pull = (ff['anchor_x'] - ff['x']) * 0.18
                ay_pull = (ff['anchor_y'] + sy_off - ff['y']) * 0.22
                ff['vx'] = (ff['vx'] + (ax_pull + random.uniform(-2.6, 2.6)) * dt) * damp
                ff['vy'] = (ff['vy'] + (ay_pull + random.uniform(-1.8, 1.8)) * dt) * damp
                nx = ff['x'] + ff['vx'] * dt
                ny = ff['y'] + ff['vy'] * dt
                ff['x'] = 1.5 if nx < 1.5 else (max_x if nx > max_x else nx)
                ff['y'] = 2.5 if ny < 2.5 else (max_y if ny > max_y else ny)

        # 4. FIERY AUTUMN LEAF SHEDDING & DRIFTS (s_pos in [2.25, 2.98])
        if in_season and 2.25 <= s_pos <= 2.98 and not self.__species['evergreen']:
            shed_prog = _smoothstep(2.26, 2.95, s_pos)
            # Detach leaves whose drop threshold is crossed!
            newly_shed = (~self.__leaf_dropped) & (self.__leaf_drop <= shed_prog)
            if np.any(newly_shed):
                idxs = np.flatnonzero(newly_shed)
                self.__leaf_dropped[idxs] = True
                self.__n_dropped += len(idxs)
                self.__active_leaf_dirty = True
                aut_pal = self.__species['autumn_pal']
                n_ap = len(aut_pal)
                max_fall = 22 if w >= 48 else 10
                for idx in idxs:
                    if len(self.__autumn_leaves) < max_fall and random.random() < 0.55:
                        col = aut_pal[int(self.__leaf_pal[idx]) % n_ap]
                        self.__autumn_leaves.append({
                            'x': float(self.__leaf_x[idx]),
                            'y': float(self.__leaf_y[idx]),
                            'vx': self.__sweep_dir * random.uniform(3.2, 6.8) * self.__sx,
                            'vy': random.uniform(2.5, 4.8) * self.__sy,
                            'phase': random.uniform(0.0, 2.0 * math.pi),
                            'col': col,
                        })
        elif in_season and 2.30 <= s_pos <= 2.92 and self.__species['evergreen']:
            # Even evergreen Black Pine sheds a few golden-amber needles in autumn breezes!
            if len(self.__autumn_leaves) < (6 if w >= 48 else 3) and random.random() < dt * 2.5 and self.__pad_centers:
                cx, cy, rx, ry = random.choice(self.__pad_centers)
                self.__autumn_leaves.append({
                    'x': cx + random.uniform(-rx * 0.7, rx * 0.7),
                    'y': cy + random.uniform(-ry * 0.3, ry * 0.5),
                    'vx': self.__sweep_dir * random.uniform(3.0, 5.5) * self.__sx,
                    'vy': random.uniform(2.8, 4.6) * self.__sy,
                    'phase': random.uniform(0.0, 2.0 * math.pi),
                    'col': (188.0, 148.0, 54.0),
                })

        if self.__autumn_leaves:
            alive_aut: list[dict[str, Any]] = []
            max_drifts = 36 if w >= 48 else 14
            t_a1 = now * 4.2
            t_a2 = now * 3.2
            wg_38 = wind_g * 3.8
            for lf in self.__autumn_leaves:
                ph = lf['phase']
                lf['x'] += (lf['vx'] + wg_38 + math.sin(t_a1 + ph) * 2.4) * dt
                lf['y'] += (lf['vy'] + math.cos(t_a2 + ph) * 0.9) * dt
                ix = int(round(lf['x']))
                iy = int(round(lf['y']))
                landed = False
                if 0 <= ix < w:
                    sy_v = surf_top_y[ix]
                    if iy >= sy_v - 1 and sy_v < h:
                        landed = True
                        drift_y = max(0, sy_v - 1)
                        if any(d['x'] == ix and d['y'] == drift_y for d in self.__leaf_drifts) and drift_y > 1:
                            if random.random() < 0.45:
                                drift_y -= 1
                        if len(self.__leaf_drifts) < max_drifts:
                            self.__leaf_drifts.append({
                                'x': ix,
                                'y': drift_y,
                                'col': lf['col'],
                                'alpha': 1.0,
                            })
                if not landed and -4.0 <= lf['x'] <= w + 4.0 and lf['y'] < h + 1.0:
                    alive_aut.append(lf)
            self.__autumn_leaves = alive_aut

        # 5. STARRY WINTER SNOWFALL & REAL PIXEL-BY-PIXEL ACCUMULATION (s_pos in [3.0, 4.0))
        if in_season and s_pos >= 2.98:
            snow_env = _smoothstep(2.98, 3.14, s_pos) * (1.0 - _smoothstep(3.86, 3.99, s_pos))
            target_flakes = int((24 if w >= 48 else 11) * snow_env)
            while len(self.__snowflakes) < target_flakes:
                self.__snowflakes.append({
                    'x': random.uniform(-2.0, float(w + 2)),
                    'y': random.uniform(-3.0, float(self.__table_y) * 0.4 if len(self.__snowflakes) < 6 else -0.5),
                    'vx': self.__sweep_dir * random.uniform(0.4, 1.8) * self.__sx,
                    'vy': random.uniform(3.2, 5.8) * self.__sy,
                    'phase': random.uniform(0.0, 2.0 * math.pi),
                    'bright': random.uniform(0.75, 1.0),
                })

            # Gentle ambient snow accumulation on exposed surface pixels while snowing
            n_cells = len(self.__snow_cells_x_list)
            if snow_env > 0.25 and n_cells > 0:
                deposits = max(1, int(round(n_cells * dt * 0.22 * snow_env)))
                scx = self.__snow_cells_x_list
                scy = self.__snow_cells_y_list
                s_grid = self.__snow_grid
                s_tree = self.__snow_is_tree
                tc_off = self.__tree_count * 1.7
                pcx = self.__pot_cx
                phw5 = self.__pot_hw + 5
                for _ in range(deposits):
                    ci = random.randrange(n_cells)
                    cx_i = scx[ci]
                    cy_i = scy[ci]
                    if s_tree[cy_i, cx_i]:
                        s_grid[cy_i, cx_i] = min(1.0, float(s_grid[cy_i, cx_i]) + random.uniform(0.28, 0.48))
                        self.__has_snow = True
                    else:
                        drift_mod = 0.55 + 0.45 * math.sin(cx_i * 0.24 + tc_off)
                        if abs(cx_i - pcx) <= phw5:
                            drift_mod = max(drift_mod, 0.88)
                        if random.random() < drift_mod:
                            nv = min(0.95, float(s_grid[cy_i, cx_i]) + random.uniform(0.20, 0.36))
                            s_grid[cy_i, cx_i] = nv
                            self.__has_snow = True
                            if nv > 0.78 and drift_mod > 0.82 and cy_i > 1 and random.random() < 0.16:
                                s_grid[cy_i - 1, cx_i] = min(0.75, float(s_grid[cy_i - 1, cx_i]) + 0.25)

            # Gently bury autumn leaf drifts beneath winter frost
            if self.__leaf_drifts:
                decay = dt * 0.16 * snow_env
                alive_drifts: list[dict[str, Any]] = []
                for d in self.__leaf_drifts:
                    na = max(0.0, d['alpha'] - decay)
                    d['alpha'] = na
                    if na > 0.04:
                        alive_drifts.append(d)
                self.__leaf_drifts = alive_drifts
        elif in_season and s_pos < 0.20 and self.__has_snow:
            self.__snow_grid *= np.float32(max(0.0, 1.0 - dt * 2.5))
            if float(self.__snow_grid.max()) <= 0.03:
                self.__snow_grid[:] = 0.0
                self.__has_snow = False

        if self.__snowflakes:
            alive_snow: list[dict[str, float]] = []
            t_s = now * 2.2
            s_surf = self.__snow_surface_mask
            s_grid = self.__snow_grid
            s_tree = self.__snow_is_tree
            for fl in self.__snowflakes:
                fl['x'] += (fl['vx'] + math.sin(t_s + fl['phase']) * 1.1) * dt
                fl['y'] += fl['vy'] * dt
                ix = int(round(fl['x']))
                iy = int(round(fl['y']))
                settled = False
                if 0 <= ix < w and 0 <= iy < h:
                    if s_surf[iy, ix]:
                        nv = min(1.0, float(s_grid[iy, ix]) + 0.48)
                        s_grid[iy, ix] = nv
                        self.__has_snow = True
                        if nv >= 0.95 and not s_tree[iy, ix] and iy > 1 and random.random() < 0.28:
                            s_grid[iy - 1, ix] = min(0.85, float(s_grid[iy - 1, ix]) + 0.35)
                        settled = True
                    elif iy >= stage_top_y[ix]:
                        settled = True
                if not settled and -3.0 <= fl['x'] <= w + 3.0 and fl['y'] < h + 1.0:
                    alive_snow.append(fl)
            self.__snowflakes = alive_snow

    # ------------------------------------------------------------------
    # RENDER PASSES (ALL WRITE IN-PLACE INTO self.__canvas!)
    # ------------------------------------------------------------------

    def __render_sky(
        self,
        zenith: tuple[float, float, float],
        mid: tuple[float, float, float],
        horizon: tuple[float, float, float],
        s_pos: float,
    ):
        hy = self.__horizon_y
        ri = self.__rain_intensity
        ck = self.__sky_cache_key
        if (
            ck is None
            or ck[0] != self.__mode
            or abs(s_pos - ck[1]) > 0.003
            or abs(ri - ck[2]) > 0.004
            or self.__sky_cache_rows is None
            or self.__sky_cache_below is None
        ):
            rain_dim = 1.0 - ri * 0.28
            ra = ri * 0.35
            m3 = self.__sky_3x3
            m3[0, 0] = zenith[0] * rain_dim + 10.0 * ra
            m3[0, 1] = zenith[1] * rain_dim + 16.0 * ra
            m3[0, 2] = zenith[2] * rain_dim + 28.0 * ra
            m3[1, 0] = mid[0] * rain_dim + 22.0 * ra
            m3[1, 1] = mid[1] * rain_dim + 32.0 * ra
            m3[1, 2] = mid[2] * rain_dim + 48.0 * ra
            hc0 = horizon[0] * rain_dim + 34.0 * ra
            hc1 = horizon[1] * rain_dim + 46.0 * ra
            hc2 = horizon[2] * rain_dim + 62.0 * ra
            m3[2, 0] = hc0
            m3[2, 1] = hc1
            m3[2, 2] = hc2
            self.__sky_cache_rows = (self.__sky_weights @ m3)[:, np.newaxis, :].copy() if hy > 0 else np.empty((0, 1, 3), dtype=np.float32)
            self.__sky_cache_below = np.array([hc0 * 0.42, hc1 * 0.42, hc2 * 0.42], dtype=np.float32)
            self.__sky_cache_key = (self.__mode, s_pos, ri)

        if hy > 0:
            self.__canvas[:hy] = self.__sky_cache_rows
        if hy < self.__h:
            self.__canvas[hy:] = self.__sky_cache_below

    def __render_stars_and_shooting_star(self, star_vis: float):
        eff = star_vis * (1.0 - self.__rain_intensity * 0.85)
        if eff <= 0.03:
            return
        if len(self.__star_flat) > 0:
            tw = np.float32(0.58) + np.float32(0.42) * np.sin(np.float32(self.__time) * self.__star_speed + self.__star_phase)
            self.__canvas_2d[self.__star_flat] += self.__star_base_rgb * (tw * np.float32(eff))[:, np.newaxis]

        if self.__shooting_star is not None:
            ss = self.__shooting_star
            fade = math.sin((ss['age'] / ss['life']) * math.pi) * eff
            spd = math.hypot(ss['vx'], ss['vy'])
            if spd > 0.1 and fade > 0.02:
                ux, uy = ss['vx'] / spd, ss['vy'] / spd
                sx_len = ux * 5.2 * self.__sx
                sy_len = uy * 5.2 * self.__sy
                ssx, ssy = ss['x'], ss['y']
                for s in range(7):
                    f = s / 6.0
                    b = ((1.0 - f) ** 1.6) * fade
                    self.__add_subpixel(ssx - sx_len * f, ssy - sy_len * f, 242.0 * b, 248.0 * b, 255.0 * b)

    def __render_sun_and_moon(
        self,
        s_pos: float,
        sun_vis: float,
        moon_vis: float,
        sun_tint: tuple[float, float, float],
    ) -> tuple[float, float]:
        """Render arcing Sun (day) and glowing Crescent Moon (twilight/winter night)."""
        w, hy = self.__w, self.__horizon_y
        gx1 = self.__gx_1d
        gy1 = self.__gy_1d
        cel_x = w * (0.76 if self.__sweep_dir > 0 else 0.24)
        cel_y = hy * 0.26

        # Sun arcs cleanly across the sky through Spring, Summer day, and Autumn
        if sun_vis > 0.04 and hy > 0:
            arc_u = (s_pos / 3.0) % 1.0
            if self.__sweep_dir > 0:
                sx_pos = w * (0.86 - 0.68 * arc_u)
            else:
                sx_pos = w * (0.14 + 0.68 * arc_u)
            arch_h = math.sin(arc_u * math.pi)
            sy_pos = max(2.2, hy * (0.50 - 0.34 * arch_h))
            cel_x, cel_y = sx_pos, sy_pos

            vis = sun_vis * (1.0 - self.__rain_intensity * 0.72)
            sc = self.__sun_cache
            if sc is None or abs(sx_pos - sc[0]) > 0.06 or abs(sy_pos - sc[1]) > 0.06:
                sr = max(1.3, min(w, self.__h) * 0.072)
                denom = max(16.0, (sr * 4.4) ** 2)
                r_h = math.ceil(math.sqrt(denom * 6.5))
                hx0 = max(0, int(math.floor(sx_pos - r_h)))
                hx1 = min(w, int(math.ceil(sx_pos + r_h)) + 1)
                hy0 = max(0, int(math.floor(sy_pos - r_h)))
                hy1 = min(hy, int(math.ceil(sy_pos + r_h)) + 1)
                if hx1 > hx0 and hy1 > hy0:
                    inv_d = np.float32(-1.0 / denom)
                    dx_h = gx1[hx0:hx1] - np.float32(sx_pos)
                    dy_h = gy1[hy0:hy1] - np.float32(sy_pos)
                    halo_b = (np.exp(dy_h * dy_h * inv_d)[:, np.newaxis] * np.exp(dx_h * dx_h * inv_d)[np.newaxis, :])[:, :, np.newaxis]
                else:
                    halo_b = np.empty((0, 0, 1), dtype=np.float32)

                r_c = sr + 0.55
                cx0 = max(0, int(math.floor(sx_pos - r_c)))
                cx1 = min(w, int(math.ceil(sx_pos + r_c)) + 1)
                cy0 = max(0, int(math.floor(sy_pos - r_c)))
                cy1 = min(hy, int(math.ceil(sy_pos + r_c)) + 1)
                if cx1 > cx0 and cy1 > cy0:
                    dx_c = gx1[cx0:cx1] - np.float32(sx_pos)
                    dy_c = gy1[cy0:cy1] - np.float32(sy_pos)
                    dist = np.sqrt(dx_c[np.newaxis, :] * dx_c[np.newaxis, :] + dy_c[:, np.newaxis] * dy_c[:, np.newaxis])
                    core_b = np.clip((np.float32(r_c) - dist) * np.float32(1.0 / 0.95), np.float32(0.0), np.float32(1.0))[:, :, np.newaxis]
                else:
                    core_b = np.empty((0, 0, 1), dtype=np.float32)

                sc = (sx_pos, sy_pos, hx0, hx1, hy0, hy1, halo_b, cx0, cx1, cy0, cy1, core_b)
                self.__sun_cache = sc

            _, _, hx0, hx1, hy0, hy1, halo_b, cx0, cx1, cy0, cy1, core_b = sc
            if hx1 > hx0 and hy1 > hy0:
                vb = self.__v3_b
                hs = 0.42 * vis
                vb[0], vb[1], vb[2] = sun_tint[0] * hs, sun_tint[1] * hs, sun_tint[2] * hs
                self.__canvas[hy0:hy1, hx0:hx1] += halo_b * vb
            if cx1 > cx0 and cy1 > cy0:
                va = self.__v3_a
                va[0] = min(255.0, sun_tint[0] * 1.12 + 35.0)
                va[1] = min(255.0, sun_tint[1] * 1.12 + 30.0)
                va[2] = min(255.0, sun_tint[2] * 1.12 + 18.0)
                a = core_b * np.float32(vis) if vis < 0.999 else core_b
                sl = self.__canvas[cy0:cy1, cx0:cx1]
                sl *= (np.float32(1.0) - a)
                sl += a * va

        # Glowing Crescent Moon during summer twilight & starry winter night!
        if moon_vis > 0.04 and hy > 0:
            if s_pos >= 2.8:
                m_u = max(0.0, min(1.0, (s_pos - 2.95) / 1.05))
            else:
                m_u = max(0.0, min(1.0, (s_pos - 1.60) / 0.45))
            if self.__sweep_dir > 0:
                mx_pos = w * (0.84 - 0.24 * m_u)
            else:
                mx_pos = w * (0.16 + 0.24 * m_u)
            my_pos = max(2.2, hy * (0.28 - 0.11 * math.sin(m_u * math.pi)))
            if moon_vis >= sun_vis:
                cel_x, cel_y = mx_pos, my_pos

            mc = self.__moon_cache
            if mc is None or abs(mx_pos - mc[0]) > 0.06 or abs(my_pos - mc[1]) > 0.06:
                mr = max(1.5, min(w, self.__h) * 0.082)
                denom = max(20.0, (mr * 4.6) ** 2)
                r_h = math.ceil(math.sqrt(denom * 6.5))
                hx0 = max(0, int(math.floor(mx_pos - r_h)))
                hx1 = min(w, int(math.ceil(mx_pos + r_h)) + 1)
                hy0 = max(0, int(math.floor(my_pos - r_h)))
                hy1 = min(hy, int(math.ceil(my_pos + r_h)) + 1)
                if hx1 > hx0 and hy1 > hy0:
                    inv_d = np.float32(-1.0 / denom)
                    dx_h = gx1[hx0:hx1] - np.float32(mx_pos)
                    dy_h = gy1[hy0:hy1] - np.float32(my_pos)
                    halo_b = (np.exp(dy_h * dy_h * inv_d)[:, np.newaxis] * np.exp(dx_h * dx_h * inv_d)[np.newaxis, :])[:, :, np.newaxis]
                else:
                    halo_b = np.empty((0, 0, 1), dtype=np.float32)

                r_c = mr + 0.48
                cx0 = max(0, int(math.floor(mx_pos - r_c)))
                cx1 = min(w, int(math.ceil(mx_pos + r_c)) + 1)
                cy0 = max(0, int(math.floor(my_pos - r_c)))
                cy1 = min(hy, int(math.ceil(my_pos + r_c)) + 1)
                if cx1 > cx0 and cy1 > cy0:
                    dx_c = (gx1[cx0:cx1] - np.float32(mx_pos))[np.newaxis, :]
                    dy_c = (gy1[cy0:cy1] - np.float32(my_pos))[:, np.newaxis]
                    dist = np.sqrt(dx_c * dx_c + dy_c * dy_c)
                    disk = np.clip((np.float32(r_c) - dist) * np.float32(1.0 / 0.80), np.float32(0.0), np.float32(1.0))
                    s_off = np.float32(mr * 0.65 * (1.0 if self.__sweep_dir > 0 else -1.0))
                    sdx = dx_c - s_off
                    sdy = dy_c + np.float32(mr * 0.16)
                    s_dist = np.sqrt(sdx * sdx + sdy * sdy)
                    cresc_b = (disk * np.clip((s_dist - np.float32(mr * 0.82)) * np.float32(1.0 / 0.65), np.float32(0.04), np.float32(1.0)))[:, :, np.newaxis]
                else:
                    cresc_b = np.empty((0, 0, 1), dtype=np.float32)

                mc = (mx_pos, my_pos, hx0, hx1, hy0, hy1, halo_b, cx0, cx1, cy0, cy1, cresc_b)
                self.__moon_cache = mc

            _, _, hx0, hx1, hy0, hy1, halo_b, cx0, cx1, cy0, cy1, cresc_b = mc
            if hx1 > hx0 and hy1 > hy0:
                vb = self.__v3_b
                ms = 0.40 * moon_vis
                vb[0], vb[1], vb[2] = 156.0 * ms, 188.0 * ms, 248.0 * ms
                self.__canvas[hy0:hy1, hx0:hx1] += halo_b * vb
            if cx1 > cx0 and cy1 > cy0:
                a = cresc_b * np.float32(moon_vis) if moon_vis < 0.999 else cresc_b
                sl = self.__canvas[cy0:cy1, cx0:cx1]
                sl *= (np.float32(1.0) - a)
                sl += a * self._MOON_COL_F32

        return cel_x, cel_y

    def __render_clouds(
        self,
        horizon: tuple[float, float, float],
        sun_tint: tuple[float, float, float],
        sun_vis: float,
        moon_vis: float,
    ):
        w, hy = self.__w, self.__horizon_y
        if hy <= 0:
            return

        # Cloud palette softly tinted by horizon & active light (pure scalar tuple math!)
        c0 = (horizon[0] * 0.85 + 32.0, horizon[1] * 0.85 + 32.0, horizon[2] * 0.85 + 32.0)
        c1 = (sun_tint[0] * 0.92 + 18.0, sun_tint[1] * 0.92 + 18.0, sun_tint[2] * 0.92 + 18.0)
        lc = _lerp_rgb(c0, c1, 0.55)
        if moon_vis > sun_vis:
            lc = _lerp_rgb(lc, (124.0, 148.0, 196.0), 0.55)
        if self.__rain_intensity > 0.05:
            lc = _lerp_rgb(lc, (76.0, 90.0, 112.0), self.__rain_intensity * 0.65)
        va = self.__v3_a
        va[0] = 0.0 if lc[0] < 0.0 else (248.0 if lc[0] > 248.0 else lc[0])
        va[1] = 0.0 if lc[1] < 0.0 else (248.0 if lc[1] > 248.0 else lc[1])
        va[2] = 0.0 if lc[2] < 0.0 else (248.0 if lc[2] > 248.0 else lc[2])

        canvas = self.__canvas
        for cl in self.__clouds:
            inv_a_list = cl['inv_a']
            if not inv_a_list:
                continue
            cx = cl['x']
            xi = math.floor(cx)
            ph = int((cx - xi) * 8.0 + 0.5)
            if ph >= 8:
                xi += 1
                ph = 0
            gx0 = xi + cl['dx_lo']
            gx1 = gx0 + cl['sw']
            x0 = 0 if gx0 < 0 else gx0
            x1 = w if gx1 > w else gx1
            if x1 <= x0:
                continue
            sx0 = x0 - gx0
            sx1 = sx0 + (x1 - x0)
            sl = canvas[cl['y0']:cl['y1'], x0:x1]
            sl *= inv_a_list[ph][:, sx0:sx1]
            sl += cl['ath'][ph][:, sx0:sx1] * va

    def __render_mountains(
        self,
        horizon: tuple[float, float, float],
        zenith: tuple[float, float, float],
        s_pos: float,
    ):
        if len(self.__mtn_all_flat) == 0:
            return
        ck = self.__mtn_cache_key
        if ck is None or ck[0] != self.__mode or abs(s_pos - ck[1]) > 0.004 or self.__mtn_cache_rgb is None:
            far_t = _lerp_rgb(
                (zenith[0] * 0.65 + 14.0, zenith[1] * 0.65 + 18.0, zenith[2] * 0.65 + 32.0),
                (horizon[0] * 0.52, horizon[1] * 0.52, horizon[2] * 0.52),
                0.42,
            )
            near_t = _lerp_rgb(
                (zenith[0] * 0.45 + 10.0, zenith[1] * 0.45 + 14.0, zenith[2] * 0.45 + 24.0),
                (horizon[0] * 0.34, horizon[1] * 0.34, horizon[2] * 0.34),
                0.28,
            )
            winter_w = _smoothstep(3.0, 3.28, s_pos) if self.__mode == 'season' else 0.0
            if winter_w > 0.05:
                far_t = _lerp_rgb(far_t, (52.0, 68.0, 108.0), winter_w * 0.45)

            vh = self.__v3_horizon
            m_rgb = self.__mtn_cache_rgb
            if m_rgb is None or len(m_rgb) != len(self.__mtn_all_flat):
                m_rgb = np.empty((len(self.__mtn_all_flat), 3), dtype=np.float32)
                self.__mtn_cache_rgb = m_rgb
            nf = self.__mtn_n_far
            if nf > 0:
                va = self.__v3_a
                va[0], va[1], va[2] = far_t[0], far_t[1], far_t[2]
                far_rows = va * self.__far_inv_row + vh * self.__far_haze_row
                m_rgb[:nf] = far_rows[self.__far_mtn_y]
            if nf < len(m_rgb):
                vb = self.__v3_b
                vb[0], vb[1], vb[2] = near_t[0], near_t[1], near_t[2]
                near_rows = vb * self.__near_inv_row + vh * self.__near_haze_row
                m_rgb[nf:] = near_rows[self.__near_mtn_y]
            self.__mtn_cache_key = (self.__mode, s_pos)

        self.__canvas_2d[self.__mtn_all_flat] = self.__mtn_cache_rgb

    def __render_stage(
        self,
        horizon: tuple[float, float, float],
        sun_tint: tuple[float, float, float],
        s_pos: float,
    ):
        """Render either the minimalist dark wooden tokonoma stand or the misty mossy cliff ledge."""
        h = self.__h
        ty = self.__table_y

        if self.__stage == 'tokonoma':
            if ty >= h:
                return
            ck = self.__toko_cache_key
            if ck is None or ck[0] != self.__mode or abs(s_pos - ck[1]) > 0.004 or self.__toko_cache_rows is None:
                rows = self.__toko_cache_rows
                if rows is None or rows.shape != (h - ty, self.__w, 3):
                    rows = np.empty((h - ty, self.__w, 3), dtype=np.float32)
                    self.__toko_cache_rows = rows
                amb0 = horizon[0] * 0.10 + sun_tint[0] * 0.09
                amb1 = horizon[1] * 0.10 + sun_tint[1] * 0.09
                amb2 = horizon[2] * 0.10 + sun_tint[2] * 0.09

                va = self.__v3_a
                va[0], va[1], va[2] = 76.0 + amb0, 44.0 + amb1, 26.0 + amb2
                np.add(self.__wood_grain_top, va, out=rows[0])
                np.clip(rows[0], 0.0, 255.0, out=rows[0])
                rows[0, self.__pot_shadow_s0:self.__pot_shadow_s1] *= np.float32(0.42)
                if ty + 1 < h:
                    vb = self.__v3_b
                    vb[0], vb[1], vb[2] = 46.0 + amb0 * 0.38, 26.0 + amb1 * 0.38, 16.0 + amb2 * 0.38
                    np.add(self.__wood_grain_front, vb, out=rows[1])
                    np.clip(rows[1], 0.0, 255.0, out=rows[1])
                if ty + 2 < h:
                    vc = self.__v3_c
                    vc[0], vc[1], vc[2] = 14.0 + horizon[0] * 0.04, 9.0 + horizon[1] * 0.04, 10.0 + horizon[2] * 0.04
                    rows[2] = vc
                if ty + 3 < h:
                    vd = self.__v3_d
                    vd[0], vd[1], vd[2] = 20.0 + horizon[0] * 0.05, 14.0 + horizon[1] * 0.05, 16.0 + horizon[2] * 0.05
                    rows[3:] = vd
                    ve = self.__v3_e
                    ve[0], ve[1], ve[2] = 38.0 + amb0 * 0.32, 21.0 + amb1 * 0.32, 13.0 + amb2 * 0.32
                    leg_l, leg_r, leg_w = self.__leg_l, self.__leg_r, self.__leg_w
                    rows[2:, leg_l:leg_l + leg_w] = ve
                    rows[2:, leg_r - leg_w + 1:leg_r + 1] = ve
                self.__toko_cache_key = (self.__mode, s_pos)

            self.__canvas[ty:] = self.__toko_cache_rows
        else:
            # Misty mossy mountain cliff ledge with swirling atmospheric valley mist!
            mb_t = _lerp_rgb(
                (horizon[0] * 0.62 + 18.0, horizon[1] * 0.62 + 24.0, horizon[2] * 0.62 + 38.0),
                (196.0, 212.0, 232.0),
                0.26,
            )
            va = self.__v3_a
            va[0], va[1], va[2] = mb_t[0], mb_t[1], mb_t[2]
            now = self.__time
            wave1 = np.float32(0.5) + np.float32(0.5) * np.sin(self.__cliff_p1 - np.float32(now * 0.55))
            wave2 = np.float32(0.5) + np.float32(0.5) * np.cos(self.__cliff_p2 + np.float32(now * 0.38))
            mist_a = np.minimum(np.float32(0.88), self.__cliff_mist_base_a * (np.float32(0.68) + np.float32(0.32) * wave1 * wave2))
            a = mist_a[:, :, np.newaxis]
            sl = self.__canvas[self.__cliff_y0:h]
            sl *= (np.float32(1.0) - a)
            sl += a * va

            if len(self.__cliff_all_flat) > 0:
                cck = self.__cliff_cache_key
                if cck is None or cck[0] != self.__mode or abs(s_pos - cck[1]) > 0.004 or self.__cliff_cache_all is None:
                    c_all = self.__cliff_cache_all
                    if c_all is None or len(c_all) != len(self.__cliff_all_flat):
                        c_all = np.empty((len(self.__cliff_all_flat), 3), dtype=np.float32)
                        self.__cliff_cache_all = c_all
                    nr = self.__cliff_n_rock
                    if nr > 0:
                        vb = self.__v3_b
                        vb[0], vb[1], vb[2] = 28.0 + horizon[0] * 0.08, 32.0 + horizon[1] * 0.08, 42.0 + horizon[2] * 0.08
                        vc = self.__v3_c
                        vc[0], vc[1], vc[2] = 62.0 + sun_tint[0] * 0.10, 68.0 + sun_tint[1] * 0.10, 82.0 + sun_tint[2] * 0.10
                        c_all[:nr] = vb * self.__cliff_rock_inv + vc * self.__cliff_rock_strata
                    if nr < len(c_all):
                        mc_t = self.__seasonal_moss_color(s_pos)
                        vd = self.__v3_d
                        vd[0], vd[1], vd[2] = mc_t[0], mc_t[1], mc_t[2]
                        mcols = vd * self.__cliff_moss_scale
                        np.minimum(mcols, np.float32(255.0), out=mcols)
                        c_all[nr:] = mcols
                    self.__cliff_cache_key = (self.__mode, s_pos)
                self.__canvas_2d[self.__cliff_all_flat] = self.__cliff_cache_all

    def __seasonal_moss_color(self, s_pos: float) -> tuple[float, float, float]:
        if self.__mode == 'rebirth':
            return (82.0, 134.0, 66.0)
        if s_pos < 1.0:
            return _lerp_rgb((66.0, 146.0, 62.0), (54.0, 138.0, 56.0), s_pos)
        if s_pos < 2.0:
            return _lerp_rgb((54.0, 138.0, 56.0), (68.0, 132.0, 52.0), s_pos - 1.0)
        if s_pos < 3.0:
            return _lerp_rgb((68.0, 132.0, 52.0), (96.0, 108.0, 46.0), s_pos - 2.0)
        return _lerp_rgb((72.0, 90.0, 68.0), (88.0, 118.0, 74.0), s_pos - 3.0)

    def __render_pot_and_moss(
        self,
        horizon: tuple[float, float, float],
        sun_tint: tuple[float, float, float],
        light_dir_x: float,
        s_pos: float,
    ):
        if len(self.__pot_all_flat) == 0:
            return
        ck = self.__pot_cache_key
        if (
            ck is None
            or ck[0] != self.__mode
            or abs(s_pos - ck[1]) > 0.004
            or abs(light_dir_x - ck[2]) > 0.012
            or self.__pot_cache_all is None
        ):
            gl_f = self.__glaze_f32
            dark = gl_f['dark']
            base = gl_f['base']
            lit = gl_f['lit']
            spec = gl_f['spec']
            foot = gl_f['foot']

            ab0 = horizon[0] * 0.09 + sun_tint[0] * 0.07
            ab1 = horizon[1] * 0.09 + sun_tint[1] * 0.07
            ab2 = horizon[2] * 0.09 + sun_tint[2] * 0.07
            amb = self.__v3_a
            amb[0], amb[1], amb[2] = ab0, ab1, ab2

            if self.__mode == 'season' and s_pos >= 2.95:
                night_cool = np.float32(_smoothstep(2.95, 3.20, s_pos) * (1.0 - _smoothstep(3.86, 4.0, s_pos)))
                dark = dark * (np.float32(1.0) - np.float32(0.25) * night_cool) + self._POT_NIGHT_DARK_F32 * night_cool
                base = base * (np.float32(1.0) - np.float32(0.20) * night_cool) + self._POT_NIGHT_BASE_F32 * night_cool

            p_all = self.__pot_cache_all
            n_all = len(self.__pot_all_flat)
            if p_all is None or len(p_all) != n_all:
                p_all = np.empty((n_all, 3), dtype=np.float32)
                self.__pot_cache_all = p_all

            o_r = self.__pot_off_rock
            o_b = self.__pot_off_body
            o_f = self.__pot_off_foot

            if o_r > 0:
                mc_t = self.__seasonal_moss_color(s_pos)
                vb = self.__v3_b
                vb[0], vb[1], vb[2] = mc_t[0], mc_t[1], mc_t[2]
                vc = self.__v3_c
                vc[0], vc[1], vc[2] = ab0 * 0.4, ab1 * 0.4, ab2 * 0.4
                mcols = vb * self.__moss_scale + vc
                np.minimum(mcols, np.float32(255.0), out=mcols)
                p_all[:o_r] = mcols

            if o_b > o_r:
                vc = self.__v3_c
                vc[0], vc[1], vc[2] = ab0 * 0.5, ab1 * 0.5, ab2 * 0.5
                rcols = self.__rock_base_rgb + vc
                np.minimum(rcols, np.float32(255.0), out=rcols)
                p_all[o_r:o_b] = rcols

            if o_f > o_b:
                spec_u = max(-0.62, min(0.62, light_dir_x * 0.48))
                curve_lit = np.clip(self.__pot_u2_base + self.__pot_u * np.float32(light_dir_x * 0.36), np.float32(0.0), np.float32(1.0))
                t_lo = (np.minimum(curve_lit, np.float32(0.45)) * np.float32(1.0 / 0.45))[:, np.newaxis]
                t_hi = (np.maximum(curve_lit - np.float32(0.45), np.float32(0.0)) * np.float32(1.0 / 0.55))[:, np.newaxis]
                cols = dark + (base - dark) * t_lo + (lit - base) * t_hi

                sp_w = np.maximum(np.float32(0.0), np.float32(1.0) - np.abs(self.__pot_u - np.float32(spec_u)) * np.float32(1.0 / 0.26))
                sp_a = (sp_w * sp_w * self.__pot_spec_mult)[:, np.newaxis]
                cols = cols * (np.float32(1.0) - sp_a) + spec * sp_a

                cols *= self.__pot_role_scale
                cols += amb * self.__pot_amb_scale
                np.minimum(cols, np.float32(255.0), out=cols)
                p_all[o_b:o_f] = cols

            if n_all > o_f:
                vd = self.__v3_d
                vd[0] = min(255.0, max(0.0, float(foot[0]) * 0.85 + ab0 * 0.25))
                vd[1] = min(255.0, max(0.0, float(foot[1]) * 0.85 + ab1 * 0.25))
                vd[2] = min(255.0, max(0.0, float(foot[2]) * 0.85 + ab2 * 0.25))
                p_all[o_f:] = vd

            self.__pot_cache_key = (self.__mode, s_pos, light_dir_x)

        self.__canvas_2d[self.__pot_all_flat] = self.__pot_cache_all

    def __render_bonsai_tree(self, s_pos: float, light_dir_x: float):
        """Render gnarled trunk, sculpted seasonal canopy pads, hanging fronds, and pinecones."""
        if self.__mode == 'rebirth' and self.__rebirth_dissolve >= 0.99:
            return

        sp = self.__species
        sp_f = self.__species_f32
        growth = self.__growth
        dissolve = self.__rebirth_dissolve
        tree_alpha = max(0.0, 1.0 - dissolve)

        # Night/winter atmospheric tint for bark & evergreen foliage
        night_w = 0.0
        if self.__mode == 'season':
            if 1.65 <= s_pos <= 2.05:
                night_w = math.sin(((s_pos - 1.65) / 0.40) * math.pi) * 0.55
            elif s_pos >= 2.95:
                night_w = _smoothstep(2.95, 3.22, s_pos) * (1.0 - _smoothstep(3.86, 4.0, s_pos)) * 0.65

        c2 = self.__canvas_2d
        vs = self.__v3_sun
        vh = self.__v3_horizon

        # 1. GNARLED BARK TRUNK & BRANCHES (Vectorized float32 with full-grown cache!)
        if len(self.__wood_flat) > 0:
            if growth >= 1.0 and dissolve <= 0.01:
                wck = self.__wood_cache_key
                if (
                    wck is None
                    or wck[0] != self.__mode
                    or abs(s_pos - wck[1]) > 0.004
                    or abs(light_dir_x - wck[2]) > 0.012
                    or self.__wood_cache_rgb is None
                ):
                    wsh = np.clip(self.__wood_base_sh + np.float32(light_dir_x * 0.08), np.float32(0.0), np.float32(1.0))
                    b_dark = sp_f['bark_dark']
                    b_mid = sp_f['bark_mid']
                    b_light = sp_f['bark_light']
                    if night_w > 0.02:
                        nw = np.float32(night_w)
                        b_dark = b_dark * (np.float32(1.0) - nw * np.float32(0.38)) + self._BARK_NIGHT_DARK_F32 * nw
                        b_light = b_light * (np.float32(1.0) - nw * np.float32(0.30)) + self._BARK_MOON_RIM_F32 * (nw * np.float32(0.52))
                    t_lo = (np.minimum(wsh, np.float32(0.52)) * np.float32(1.0 / 0.52))[:, np.newaxis]
                    t_hi = (np.maximum(wsh - np.float32(0.52), np.float32(0.0)) * np.float32(1.0 / 0.48))[:, np.newaxis]
                    cols = b_dark + (b_mid - b_dark) * t_lo + (b_light - b_mid) * t_hi
                    cols += vs * np.float32(0.06 * (1.0 - night_w))
                    np.minimum(cols, np.float32(255.0), out=cols)
                    self.__wood_cache_rgb = cols
                    self.__wood_cache_key = (self.__mode, s_pos, light_dir_x)
                c2[self.__wood_flat] = self.__wood_cache_rgb
            else:
                visible = self.__wood_grow <= np.float32(growth)
                if dissolve > 0.01:
                    visible = visible & (self.__wood_grow <= np.float32(1.0 - dissolve * 1.08))
                if np.any(visible):
                    w_flat = self.__wood_flat[visible]
                    wsh = np.clip(self.__wood_base_sh[visible] + np.float32(light_dir_x * 0.08), np.float32(0.0), np.float32(1.0))
                    b_dark = sp_f['bark_dark']
                    b_mid = sp_f['bark_mid']
                    b_light = sp_f['bark_light']
                    if night_w > 0.02:
                        nw = np.float32(night_w)
                        b_dark = b_dark * (np.float32(1.0) - nw * np.float32(0.38)) + self._BARK_NIGHT_DARK_F32 * nw
                        b_light = b_light * (np.float32(1.0) - nw * np.float32(0.30)) + self._BARK_MOON_RIM_F32 * (nw * np.float32(0.52))
                    t_lo = (np.minimum(wsh, np.float32(0.52)) * np.float32(1.0 / 0.52))[:, np.newaxis]
                    t_hi = (np.maximum(wsh - np.float32(0.52), np.float32(0.0)) * np.float32(1.0 / 0.48))[:, np.newaxis]
                    cols = b_dark + (b_mid - b_dark) * t_lo + (b_light - b_mid) * t_hi
                    cols += vs * np.float32(0.06 * (1.0 - night_w))
                    if dissolve > 0.02:
                        edge_dist = np.abs(self.__wood_grow[visible] - np.float32(1.0 - dissolve * 1.08))
                        glow = np.clip(np.float32(1.0) - edge_dist * np.float32(10.0), np.float32(0.0), np.float32(1.0))[:, np.newaxis]
                        cols = cols * (np.float32(1.0) - glow) + self._DISSOLVE_GLOW_F32 * glow
                    np.minimum(cols, np.float32(255.0), out=cols)
                    c2[w_flat] = cols

        # If in winter (deciduous species bare) or dissolving, skip deciduous foliage
        if dissolve > 0.01:
            return
        if self.__mode == 'season' and s_pos >= 2.98 and not sp['evergreen']:
            return

        # 2. SCULPTED FOLIAGE CLOUD PADS (Precomputed Spring/Summer RGBs + cached shedding subset!)
        if self.__n_leaves > 0:
            early_bloom = (self.__mode == 'season' and s_pos < 0.22)
            full_alive = (growth >= 1.0) and (self.__n_dropped == 0) and (not early_bloom)

            if full_alive:
                l_flat = self.__leaf_flat
                l_spr = self.__leaf_spring_rgb
                l_sum = self.__leaf_summer_rgb
                l_sway = self.__leaf_sway_phase
                l_lsh006 = self.__leaf_lsh_006
                l_aut_off = self.__leaf_aut_off
                l_aut_cols = self.__leaf_aut_cols
                acc_idx = self.__leaf_accent_idx
                acc_mask = None
            elif growth >= 1.0 and not early_bloom:
                if self.__active_leaf_dirty:
                    keep = ~self.__leaf_dropped
                    self.__act_leaf_flat = self.__leaf_flat[keep]
                    self.__act_leaf_spring = self.__leaf_spring_rgb[keep]
                    self.__act_leaf_summer = self.__leaf_summer_rgb[keep]
                    self.__act_leaf_sway = self.__leaf_sway_phase[keep]
                    self.__act_leaf_lsh_006 = self.__leaf_lsh_006[keep]
                    self.__act_leaf_aut_off = self.__leaf_aut_off[keep]
                    self.__act_leaf_aut_cols = self.__leaf_aut_cols[keep]
                    self.__active_leaf_dirty = False
                l_flat = self.__act_leaf_flat
                l_spr = self.__act_leaf_spring
                l_sum = self.__act_leaf_summer
                l_sway = self.__act_leaf_sway
                l_lsh006 = self.__act_leaf_lsh_006
                l_aut_off = self.__act_leaf_aut_off
                l_aut_cols = self.__act_leaf_aut_cols
                acc_idx = None
                acc_mask = None
            else:
                bloom_prog = _smoothstep(0.0, 0.24, s_pos) if self.__mode == 'season' else 0.15
                alive = (self.__leaf_grow <= np.float32(growth)) & (~self.__leaf_dropped)
                if early_bloom:
                    alive = alive & (self.__leaf_bloom <= np.float32(0.45 + 0.55 * bloom_prog))
                l_flat = self.__leaf_flat[alive]
                l_spr = self.__leaf_spring_rgb[alive]
                l_sum = self.__leaf_summer_rgb[alive]
                l_sway = self.__leaf_sway_phase[alive]
                l_lsh006 = self.__leaf_lsh_006[alive]
                l_aut_off = self.__leaf_aut_off[alive]
                l_aut_cols = self.__leaf_aut_cols[alive]
                acc_idx = None
                acc_mask = self.__leaf_is_accent[alive]

            if len(l_flat) > 0:
                sp_to_su = 0.0 if self.__mode == 'rebirth' else _smoothstep(0.76, 1.14, s_pos)
                if sp_to_su <= 0.0:
                    cols = l_spr.copy()
                elif sp_to_su >= 1.0:
                    cols = l_sum.copy()
                else:
                    s2s = np.float32(sp_to_su)
                    cols = l_spr * (np.float32(1.0) - s2s) + l_sum * s2s

                # Spring blossom stamen/petal accents on sunlit crown pixels!
                if sp_to_su < 0.85:
                    acc_a = np.float32((1.0 - sp_to_su) * (0.65 + 0.35 * math.sin(self.__time * 2.2)) * 0.72)
                    acc_col = sp_f['spring_accent'] * acc_a
                    inv_acc = np.float32(1.0) - acc_a
                    if acc_idx is not None:
                        if len(acc_idx) > 0:
                            cols[acc_idx] = cols[acc_idx] * inv_acc + acc_col
                    elif acc_mask is not None and np.any(acc_mask):
                        cols[acc_mask] = cols[acc_mask] * inv_acc + acc_col

                # Subtle living wind shimmer across sunlit leaf tops!
                sh_amp = np.float32(0.04 + 0.03 * abs(self.__wind_gust))
                shimmer = np.float32(1.0) + np.sin(np.float32(self.__time * 2.6) + l_sway) * sh_amp
                cols *= shimmer[:, np.newaxis]

                # Leaf-by-leaf Fiery Autumn transformation (s_pos in [1.96, 3.0))!
                if self.__mode == 'season' and s_pos >= 1.96:
                    aut_prog = _smoothstep(1.98, 2.60, s_pos)
                    if sp['evergreen']:
                        aut_env = aut_prog * (1.0 - _smoothstep(2.92, 3.15, s_pos)) * 0.42
                    else:
                        aut_env = 1.0
                    leaf_aut_w = np.clip((np.float32(aut_prog) - l_aut_off) * np.float32(1.0 / 0.28), np.float32(0.0), np.float32(1.0)) * np.float32(aut_env)
                    if float(leaf_aut_w.max()) > 0.01:
                        w_a = leaf_aut_w[:, np.newaxis]
                        cols *= (np.float32(1.0) - w_a)
                        cols += l_aut_cols * w_a

                # Summer rain / twilight / winter moonlight atmospheric color grading
                if self.__rain_intensity > 0.05:
                    cols *= np.float32(1.0 - self.__rain_intensity * 0.18)
                if night_w > 0.02:
                    nw = np.float32(night_w)
                    if sp['evergreen'] and s_pos >= 2.95:
                        cols *= (np.float32(1.0) - nw * np.float32(0.42))
                        cols += self._PINE_NIGHT_F32 * (nw * np.float32(0.48))
                    else:
                        cols *= (np.float32(1.0) - nw * np.float32(0.48))
                        cols += vh * (nw * np.float32(0.14))
                else:
                    cols += l_lsh006 * vs

                if tree_alpha < 0.9999:
                    cols *= np.float32(tree_alpha)
                np.minimum(cols, np.float32(255.0), out=cols)
                c2[l_flat] = cols

        # 3. HANGING SPECIES FEATURES (Weeping Willow curtains, Wisteria moon-blossom racemes, Pine cones!)
        hanging = sp['hanging']
        if hanging == 'willow':
            self.__render_willow_fronds(s_pos, night_w)
        elif hanging == 'wisteria':
            self.__render_wisteria_racemes(s_pos)
        elif hanging == 'cones' and self.__mode == 'season' and 0.95 <= s_pos <= 3.25 and len(self.__cone_flat) > 0:
            cone_vis = _smoothstep(0.95, 1.25, s_pos) * (1.0 - _smoothstep(2.95, 3.25, s_pos))
            if cone_vis > 0.05:
                c_flat = self.__cone_flat if growth >= 1.0 else self.__cone_flat[self.__cone_grow <= np.float32(growth)]
                if len(c_flat) > 0:
                    cv = np.float32(cone_vis)
                    c_col = self._CONE_COL_F32 * np.float32((1.0 - night_w * 0.35) * cone_vis)
                    c2[c_flat] = c2[c_flat] * (np.float32(1.0) - cv) + c_col

    def __rebuild_frond_sample_cache(self, steps: np.ndarray, is_wisteria: bool, is_full: bool = False):
        """Rebuild flattened per-sample arrays only when integer frond step counts change."""
        self.__fr_cache_steps = steps.copy()
        self.__fr_cache_is_full = is_full
        n_fr = len(steps)
        total = int(steps.sum())
        if total == 0:
            self.__fr_s_fidx = np.empty(0, dtype=np.intp)
            return

        fidx = np.empty(total, dtype=np.intp)
        u_arr = np.empty(total, dtype=np.float32)
        unit_lut = self._UNIT_LINSPACE
        pos = 0
        for i in range(n_fr):
            st = int(steps[i])
            if st <= 0:
                continue
            fidx[pos:pos + st] = i
            if st < len(unit_lut):
                u_arr[pos:pos + st] = unit_lut[st]
            else:
                u_arr[pos:pos + st] = np.linspace(0.0, 1.0, st, dtype=np.float32)
            pos += st

        self.__fr_s_fidx = fidx
        self.__fr_s_u = u_arr
        self.__fr_s_1mu = (np.float32(1.0) - u_arr).astype(np.float32)
        self.__fr_s_u2_sx = (u_arr * u_arr * np.float32(self.__sx)).astype(np.float32)
        self.__fr_s_bx = self.__fr_x[fidx]
        self.__fr_s_by = self.__fr_y[fidx]
        if is_full:
            self.__fr_s_fy_full = (self.__fr_s_by + u_arr * self.__fr_len_full[fidx]).astype(np.float32)

        if is_wisteria:
            self.__fr_s_ph_u = (self.__fr_phase[fidx] - u_arr * np.float32(1.4)).astype(np.float32)
            lo_t = np.minimum(u_arr * np.float32(1.6), np.float32(1.0))[:, np.newaxis]
            hi_t = np.clip((u_arr - np.float32(0.62)) * np.float32(1.0 / 0.38), np.float32(0.0), np.float32(1.0))[:, np.newaxis]
            c_lo = self._WIST_TOP_F32 * (np.float32(1.0) - lo_t) + self._WIST_MID_F32 * lo_t
            c_hi = self._WIST_MID_F32 * (np.float32(1.0) - hi_t) + self._WIST_TIP_F32 * hi_t
            self.__fr_s_base_col = np.where((u_arr < np.float32(0.62))[:, np.newaxis], c_lo, c_hi).astype(np.float32)
            self.__fr_s_glow_u = np.where(u_arr > np.float32(0.45), u_arr * np.float32(0.32), np.float32(0.0)).astype(np.float32)
        else:
            self.__fr_s_ph_u = (self.__fr_phase[fidx] - u_arr * np.float32(1.6)).astype(np.float32)
            self.__fr_s_alpha = (np.float32(0.90) - u_arr * np.float32(0.14)).astype(np.float32)

    def __render_willow_fronds(self, s_pos: float, night_w: float):
        """Graceful drooping chartreuse/emerald -> golden weeping willow curtains swaying in the breeze."""
        if self.__n_fronds == 0 or (self.__mode == 'season' and s_pos >= 2.96):
            return

        growth = self.__growth
        sp_to_su = 0.0 if self.__mode == 'rebirth' else _smoothstep(0.76, 1.15, s_pos)
        aut_prog = _smoothstep(2.00, 2.65, s_pos) if (self.__mode == 'season' and s_pos >= 2.00) else 0.0
        shed_prog = _smoothstep(2.35, 2.94, s_pos) if (self.__mode == 'season' and s_pos >= 2.35) else 0.0

        if growth >= 1.0 and shed_prog <= 0.0:
            if not self.__fr_cache_is_full:
                self.__rebuild_frond_sample_cache(self.__fr_full_steps, is_wisteria=False, is_full=True)
            if len(self.__fr_s_fidx) == 0:
                return
            fidx = self.__fr_s_fidx
            s_u = self.__fr_s_u
            fy = self.__fr_s_fy_full
        else:
            active = (self.__fr_grow <= np.float32(growth)) & (np.float32(shed_prog) <= self.__fr_drop)
            if not np.any(active):
                return
            if shed_prog > 0.0:
                rem_frac = np.float32(1.0) - np.maximum(
                    np.float32(0.0),
                    (np.float32(shed_prog) - self.__fr_drop * np.float32(0.65)) / np.maximum(np.float32(0.15), self.__fr_drop * np.float32(0.35)),
                ) * np.float32(0.55)
            else:
                rem_frac = np.float32(1.0)
            if growth >= 1.0:
                f_len = self.__fr_len_full * rem_frac
            else:
                g_sc = np.clip((np.float32(growth) - self.__fr_grow + np.float32(0.08)) * np.float32(6.0), np.float32(0.25), np.float32(1.0))
                f_len = self.__fr_len * g_sc * rem_frac
            steps = np.where(active, np.maximum(2, np.rint(f_len * np.float32(1.4)).astype(np.int32)), 0)
            if self.__fr_cache_steps is None or not np.array_equal(steps, self.__fr_cache_steps):
                self.__rebuild_frond_sample_cache(steps, is_wisteria=False, is_full=False)
            if len(self.__fr_s_fidx) == 0:
                return
            fidx = self.__fr_s_fidx
            s_u = self.__fr_s_u
            fy = self.__fr_s_by + s_u * f_len[fidx]

        fx = self.__fr_s_bx + (
            np.sin(np.float32(self.__time * 2.1) + self.__fr_s_ph_u) * np.float32(0.55) + np.float32(self.__wind_gust * 0.72)
        ) * self.__fr_s_u2_sx

        s2s = np.float32(sp_to_su)
        inv_s = np.float32(1.0) - s2s
        base_top = self._WILLOW_SPR_TOP_F32 * inv_s + self._WILLOW_SUM_TOP_F32 * s2s
        base_tip = self._WILLOW_SPR_TIP_F32 * inv_s + self._WILLOW_SUM_TIP_F32 * s2s

        if aut_prog > 0.01:
            fr_aut = np.clip((np.float32(aut_prog) - self.__fr_aut * np.float32(0.65)) * np.float32(1.0 / 0.35), np.float32(0.0), np.float32(1.0))[:, np.newaxis]
            inv_a = np.float32(1.0) - fr_aut
            fr_top = base_top * inv_a + self._WILLOW_AUT_TOP_F32 * fr_aut
            fr_tip = base_tip * inv_a + self._WILLOW_AUT_TIP_F32 * fr_aut
            cols = fr_top[fidx] * self.__fr_s_1mu[:, np.newaxis] + fr_tip[fidx] * s_u[:, np.newaxis]
        else:
            cols = base_top * self.__fr_s_1mu[:, np.newaxis] + base_tip * s_u[:, np.newaxis]

        if night_w > 0.02:
            cols *= np.float32(1.0 - night_w * 0.45)
        else:
            cols += (s_u * np.float32(0.05))[:, np.newaxis] * self.__v3_sun
        np.minimum(cols, np.float32(255.0), out=cols)

        y_lim = np.float32(self.__table_y - 0.8)
        s_alpha = self.__fr_s_alpha
        if float(fy.max()) >= float(y_lim):
            keep = fy < y_lim
            if not np.any(keep):
                return
            fx = fx[keep]
            fy = fy[keep]
            cols = cols[keep]
            s_alpha = s_alpha[keep]

        self.__splat_blend_batch(fx, fy, cols, s_alpha)

    def __render_wisteria_racemes(self, s_pos: float):
        """Cascading lavender-violet wisteria flower clusters that softly glow in summer twilight!"""
        if self.__n_fronds == 0 or (self.__mode == 'season' and s_pos >= 2.75):
            return

        if self.__mode == 'rebirth':
            raceme_vis = 0.55
            glow = 0.25
        elif s_pos < 1.0:
            raceme_vis = 0.45 + 0.55 * _smoothstep(0.0, 0.28, s_pos)
            glow = 0.18
        elif s_pos < 2.0:
            twilight = _smoothstep(1.52, 1.82, s_pos)
            raceme_vis = max(0.38, 0.88 - (s_pos - 1.0) * 0.52 + twilight * 0.48)
            glow = 0.12 + twilight * 0.88
        else:
            raceme_vis = max(0.0, 1.0 - _smoothstep(2.0, 2.68, s_pos))
            glow = 0.0

        if raceme_vis <= 0.04:
            return

        growth = self.__growth
        if growth >= 1.0 and raceme_vis >= 0.9999:
            if not self.__fr_cache_is_full:
                self.__rebuild_frond_sample_cache(self.__fr_full_steps, is_wisteria=True, is_full=True)
            if len(self.__fr_s_fidx) == 0:
                return
            fidx = self.__fr_s_fidx
            fy = self.__fr_s_fy_full
        else:
            if growth >= 1.0:
                f_len = self.__fr_len_full * np.float32(raceme_vis)
                steps = np.maximum(2, np.rint(f_len * np.float32(1.35)).astype(np.int32))
            else:
                active = self.__fr_grow <= np.float32(growth)
                if not np.any(active):
                    return
                g_sc = np.minimum(np.float32(1.0), (np.float32(growth) - self.__fr_grow + np.float32(0.08)) * np.float32(6.0))
                f_len = self.__fr_len * np.float32(raceme_vis) * g_sc
                steps = np.where(active, np.maximum(2, np.rint(f_len * np.float32(1.35)).astype(np.int32)), 0)

            if self.__fr_cache_steps is None or not np.array_equal(steps, self.__fr_cache_steps):
                self.__rebuild_frond_sample_cache(steps, is_wisteria=True, is_full=False)
            if len(self.__fr_s_fidx) == 0:
                return
            fidx = self.__fr_s_fidx
            fy = self.__fr_s_by + self.__fr_s_u * f_len[fidx]

        fx = self.__fr_s_bx + (
            np.sin(np.float32(self.__time * 1.9) + self.__fr_s_ph_u) * np.float32(0.42) + np.float32(self.__wind_gust * 0.55)
        ) * self.__fr_s_u2_sx

        pulse = np.float32(0.86) + np.float32(0.14) * np.sin(np.float32(self.__time * 2.4) + self.__fr_phase)
        cols = self.__fr_s_base_col * pulse[fidx, np.newaxis]
        glow_w = (self.__fr_s_glow_u * np.float32(glow)) if glow > 0.25 else None

        y_lim = np.float32(self.__table_y - 0.8)
        if float(fy.max()) >= float(y_lim):
            keep = fy < y_lim
            if not np.any(keep):
                return
            fx = fx[keep]
            fy = fy[keep]
            cols = cols[keep]
            if glow_w is not None:
                glow_w = glow_w[keep]

        alpha_vis = np.float32(0.92 * min(1.0, raceme_vis + 0.15))
        self.__splat_blend_batch(fx, fy, cols, alpha_vis, glow_w=glow_w)

    def __splat_blend_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        cols: np.ndarray,
        alphas: np.ndarray | np.float32,
        glow_w: np.ndarray | None = None,
    ):
        """Vectorized compact-band bilinear subpixel alpha-blending (+ optional twilight glow)."""
        n = len(xs)
        if n == 0:
            return
        w, h, hw = self.__w, self.__h, self.__hw

        x0 = np.floor(xs).astype(np.intp)
        y0 = np.floor(ys).astype(np.intp)
        fx = xs - x0
        fy = ys - y0
        fx1 = np.float32(1.0) - fx
        fy1 = np.float32(1.0) - fy

        rw00 = fx1 * fy1
        rw10 = fx * fy1
        rw01 = fx1 * fy
        rw11 = fx * fy

        n4 = 4 * n
        if len(self.__sp_idx) < n4:
            self.__sp_idx = np.empty(n4, dtype=np.intp)
            self.__sp_w = np.empty(n4, dtype=np.float64)
            self.__sp_buf = np.empty(n4, dtype=np.float64)
            self.__sp_gw = np.empty(n4, dtype=np.float64)
        idx = self.__sp_idx[:n4]
        w_arr = self.__sp_w[:n4]
        buf = self.__sp_buf[:n4]

        x_min = int(x0.min())
        x_max = int(x0.max())
        y_min = int(y0.min())
        y_max = int(y0.max())
        in_bounds = (x_min >= 0 and x_max < w - 1 and y_min >= 0 and y_max < h - 1)

        if in_bounds:
            off_row = y_min * w
            band_len = (y_max - y_min + 2) * w
            minlen = band_len
            base = (y0 - y_min) * w + x0
            idx[0:n] = base
            idx[n:2 * n] = base + 1
            idx[2 * n:3 * n] = base + w
            idx[3 * n:n4] = base + (w + 1)
            w_arr[0:n] = rw00 * alphas
            w_arr[n:2 * n] = rw10 * alphas
            w_arr[2 * n:3 * n] = rw01 * alphas
            w_arr[3 * n:n4] = rw11 * alphas
            oob00 = oob10 = oob01 = oob11 = None
        else:
            off_row = 0
            band_len = hw
            minlen = hw + 1
            x1 = x0 + 1
            y1 = y0 + 1
            vx0 = (x0 >= 0) & (x0 < w)
            vx1 = (x1 >= 0) & (x1 < w)
            vy0 = (y0 >= 0) & (y0 < h)
            vy1 = (y1 >= 0) & (y1 < h)
            oob00 = vx0 & vy0
            oob10 = vx1 & vy0
            oob01 = vx0 & vy1
            oob11 = vx1 & vy1
            idx[0:n] = np.where(oob00, y0 * w + x0, hw)
            idx[n:2 * n] = np.where(oob10, y0 * w + x1, hw)
            idx[2 * n:3 * n] = np.where(oob01, y1 * w + x0, hw)
            idx[3 * n:n4] = np.where(oob11, y1 * w + x1, hw)
            w_arr[0:n] = np.where(oob00, rw00 * alphas, 0.0)
            w_arr[n:2 * n] = np.where(oob10, rw10 * alphas, 0.0)
            w_arr[2 * n:3 * n] = np.where(oob01, rw01 * alphas, 0.0)
            w_arr[3 * n:n4] = np.where(oob11, rw11 * alphas, 0.0)

        # Match __blend_subpixel threshold (ignore weights <= 0.01) & compute exact combined opacity
        w_arr[w_arr <= 0.01] = 0.0
        acc_w = np.bincount(idx, weights=w_arr, minlength=minlen)[:band_len]
        nz = np.flatnonzero(acc_w)
        if len(nz) == 0:
            return

        np.minimum(w_arr, 0.99999, out=buf)
        np.negative(buf, out=buf)
        np.log1p(buf, out=buf)
        acc_lt = np.bincount(idx, weights=buf, minlength=minlen)[nz]
        a_tot = 1.0 - np.exp(acc_lt)
        inv_w = (a_tot / acc_w[nz]).astype(np.float32)
        inv_a = (1.0 - a_tot).astype(np.float32)
        nz_dst = nz + off_row if off_row else nz

        nz_g = None
        nz_g_dst = None
        gw_arr = None
        if glow_w is not None:
            gw_arr = self.__sp_gw[:n4]
            if in_bounds:
                gw_arr[0:n] = rw00 * glow_w
                gw_arr[n:2 * n] = rw10 * glow_w
                gw_arr[2 * n:3 * n] = rw01 * glow_w
                gw_arr[3 * n:n4] = rw11 * glow_w
            else:
                assert oob00 is not None and oob10 is not None and oob01 is not None and oob11 is not None
                gw_arr[0:n] = np.where(oob00, rw00 * glow_w, 0.0)
                gw_arr[n:2 * n] = np.where(oob10, rw10 * glow_w, 0.0)
                gw_arr[2 * n:3 * n] = np.where(oob01, rw01 * glow_w, 0.0)
                gw_arr[3 * n:n4] = np.where(oob11, rw11 * glow_w, 0.0)
            acc_g = np.bincount(idx, weights=gw_arr, minlength=minlen)[:band_len]
            nz_g = np.flatnonzero(acc_g > 0.0005)
            if len(nz_g) == 0:
                nz_g = None
            else:
                nz_g_dst = nz_g + off_row if off_row else nz_g

        c2 = self.__canvas_2d
        for ch in range(3):
            cc = cols[:, ch]
            buf[0:n] = cc
            buf[n:2 * n] = cc
            buf[2 * n:3 * n] = cc
            buf[3 * n:n4] = cc
            ch_val = np.bincount(idx, weights=buf * w_arr, minlength=minlen)[nz].astype(np.float32)
            c2[nz_dst, ch] = c2[nz_dst, ch] * inv_a + ch_val * inv_w
            if nz_g is not None and nz_g_dst is not None and gw_arr is not None:
                c2[nz_g_dst, ch] += np.bincount(idx, weights=buf * gw_arr, minlength=minlen)[nz_g].astype(np.float32)

    def __render_settled_ground_overlays(self, s_pos: float):
        mv = self.__canvas_mv
        w = self.__w
        # Settled spring petals resting delicately on moss & table
        for sp in self.__settled_petals:
            fade = 1.0 - _smoothstep(sp['life'] * 0.65, sp['life'], sp['age'])
            if fade > 0.02:
                r, g, b = sp['col']
                a = 0.86 * fade
                inv = 1.0 - a
                p = (sp['y'] * w + sp['x']) * 3
                mv[p] = mv[p] * inv + r * a
                mv[p + 1] = mv[p + 1] * inv + g * a
                mv[p + 2] = mv[p + 2] * inv + b * a

        # Accumulated fiery autumn leaf drifts around the bonsai pot!
        for d in self.__leaf_drifts:
            a = d['alpha'] * 0.92
            inv = 1.0 - a
            r, g, b = d['col']
            p = (d['y'] * w + d['x']) * 3
            mv[p] = mv[p] * inv + r * a
            mv[p + 1] = mv[p + 1] * inv + g * a
            mv[p + 2] = mv[p + 2] * inv + b * a

    def __render_snow_accumulation(self, horizon: tuple[float, float, float], moon_vis: float):
        """Render pixel-by-pixel accumulated winter snow on branches, pine pads, pot rim, and ledge!"""
        if not self.__has_snow:
            return
        idx = np.flatnonzero(self.__snow_grid_flat > np.float32(0.03))
        if len(idx) == 0:
            self.__has_snow = False
            return
        vals = self.__snow_grid_flat[idx][:, np.newaxis]
        va = self.__v3_a
        va[0] = 178.0 + horizon[0] * 0.12
        va[1] = 204.0 + horizon[1] * 0.12
        va[2] = 238.0 + horizon[2] * 0.12
        snow_thick = self._SNOW_THICK_MOON_F32 if moon_vis > 0.35 else self._SNOW_THICK_DAY_F32
        snow_col = va * (np.float32(1.0) - vals) + snow_thick * vals
        alpha = (vals * np.float32(1.15)).clip(0.0, 0.96)
        c2 = self.__canvas_2d
        c2[idx] = c2[idx] * (np.float32(1.0) - alpha) + snow_col * alpha

    def __render_particles(self, s_pos: float):
        add_sp = self.__add_subpixel
        blend_sp = self.__blend_subpixel

        # 1. Passing summer rain shower & splashes
        if self.__raindrops:
            ri = self.__rain_intensity if self.__rain_intensity > 0.35 else 0.35
            for dr in self.__raindrops:
                a = dr['alpha'] * ri * 1.25
                if a > 1.0:
                    a = 1.0
                dx, dy = dr['x'], dr['y']
                add_sp(dx, dy, 156.0 * a, 208.0 * a, 252.0 * a)
                add_sp(dx + 0.32, dy - 1.0, 118.0 * a, 168.0 * a, 224.0 * a)
                add_sp(dx + 0.64, dy - 2.0, 64.0 * a, 102.0 * a, 148.0 * a)
            for sp in self.__rain_splashes:
                f = 1.0 - sp['age'] / sp['life']
                add_sp(sp['x'], sp['y'], 195.0 * f, 232.0 * f, 255.0 * f)

        # 2. Spring drifting petals
        for p in self.__petals:
            r, g, b = p['col']
            blend_sp(p['x'], p['y'], r, g, b, p['alpha'])

        # 3. Autumn swirling leaves
        for lf in self.__autumn_leaves:
            r, g, b = lf['col']
            blend_sp(lf['x'], lf['y'], r, g, b, 0.95)

        # 4. Summer twilight pulsing fireflies!
        if self.__mode == 'season' and 1.50 <= s_pos <= 2.10:
            ff_env = _smoothstep(1.50, 1.72, s_pos) * (1.0 - _smoothstep(1.94, 2.10, s_pos))
            if ff_env > 0.03:
                now = self.__time
                for ff in self.__fireflies:
                    pulse = (0.5 + 0.5 * math.sin(now * ff['speed'] + ff['phase'])) ** 1.4
                    b = (0.26 + 0.74 * pulse) * ff_env
                    fx, fy = ff['x'], ff['y']
                    add_sp(fx, fy, 255.0 * b, 255.0 * b, 138.0 * b)
                    hr, hg, hb = 132.0 * b, 162.0 * b, 38.0 * b
                    add_sp(fx - 0.95, fy, hr, hg, hb)
                    add_sp(fx + 0.95, fy, hr, hg, hb)
                    add_sp(fx, fy - 0.95, hr, hg, hb)
                    add_sp(fx, fy + 0.95, hr, hg, hb)

        # 5. Winter falling snowflakes
        for fl in self.__snowflakes:
            b = fl['bright']
            blend_sp(fl['x'], fl['y'], 232.0 * b, 242.0 * b, 255.0 * b, 0.88)

        # 6. Rebirth spirit motes & descending golden seed!
        for sp in self.__rebirth_sparks:
            fade = math.sin((sp['age'] / sp['life']) * math.pi)
            if fade > 0.02:
                r, g, b = sp['col']
                add_sp(sp['x'], sp['y'], r * fade, g * fade, b * fade)

        if self.__seed is not None:
            sx_p, sy_p = self.__seed['x'], self.__seed['y']
            add_sp(sx_p, sy_p, 255.0, 248.0, 196.0)
            add_sp(sx_p - 1.0, sy_p, 168.0, 122.0, 42.0)
            add_sp(sx_p + 1.0, sy_p, 168.0, 122.0, 42.0)
            add_sp(sx_p, sy_p - 1.0, 168.0, 122.0, 42.0)
            add_sp(sx_p, sy_p + 1.0, 168.0, 122.0, 42.0)
            t9 = self.__time * 9.0
            for k in range(1, 5):
                tf = 1.0 - k * 0.22
                add_sp(sx_p + math.sin(t9 + k) * 0.45, sy_p - k * 1.35, 218.0 * tf, 168.0 * tf, 68.0 * tf)

        if self.__seed_burst > 0.02:
            bx = float(self.__pot_cx) - self.__sweep_dir * 0.8 * self.__sx
            by = float(self.__soil_y) - 0.8
            rad = (1.0 - self.__seed_burst) * 4.5 * self.__sx + 0.8
            b = self.__seed_burst
            br, bg, bb = 255.0 * b, 228.0 * b, 134.0 * b
            t2 = self.__time * 2.0
            for k in range(6):
                ang = k * (math.pi / 3.0) + t2
                add_sp(bx + math.cos(ang) * rad, by - abs(math.sin(ang)) * rad * 0.65, br, bg, bb)

    # ------------------------------------------------------------------
    # SUB-PIXEL COMPOSITING HELPERS (FLAT MEMORYVIEW — ZERO ALLOC!)
    # ------------------------------------------------------------------

    def __blend_subpixel(self, x: float, y: float, r: float, g: float, b: float, alpha: float):
        if alpha <= 0.01:
            return
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        fx1 = 1.0 - fx
        fy1 = 1.0 - fy
        w = self.__w
        h = self.__h
        mv = self.__canvas_mv

        if 0 <= y0 < h:
            row = y0 * w
            wy = fy1 * alpha
            if 0 <= x0 < w:
                a = fx1 * wy
                if a > 0.01:
                    inv = 1.0 - a
                    p = (row + x0) * 3
                    mv[p] = mv[p] * inv + r * a
                    mv[p + 1] = mv[p + 1] * inv + g * a
                    mv[p + 2] = mv[p + 2] * inv + b * a
            x1 = x0 + 1
            if 0 <= x1 < w:
                a = fx * wy
                if a > 0.01:
                    inv = 1.0 - a
                    p = (row + x1) * 3
                    mv[p] = mv[p] * inv + r * a
                    mv[p + 1] = mv[p + 1] * inv + g * a
                    mv[p + 2] = mv[p + 2] * inv + b * a

        y1 = y0 + 1
        if 0 <= y1 < h:
            row = y1 * w
            wy = fy * alpha
            if 0 <= x0 < w:
                a = fx1 * wy
                if a > 0.01:
                    inv = 1.0 - a
                    p = (row + x0) * 3
                    mv[p] = mv[p] * inv + r * a
                    mv[p + 1] = mv[p + 1] * inv + g * a
                    mv[p + 2] = mv[p + 2] * inv + b * a
            x1 = x0 + 1
            if 0 <= x1 < w:
                a = fx * wy
                if a > 0.01:
                    inv = 1.0 - a
                    p = (row + x1) * 3
                    mv[p] = mv[p] * inv + r * a
                    mv[p + 1] = mv[p + 1] * inv + g * a
                    mv[p + 2] = mv[p + 2] * inv + b * a

    def __add_subpixel(self, x: float, y: float, r: float, g: float, b: float):
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        fx1 = 1.0 - fx
        fy1 = 1.0 - fy
        w = self.__w
        h = self.__h
        mv = self.__canvas_mv

        if 0 <= y0 < h:
            row = y0 * w
            if 0 <= x0 < w:
                wv = fx1 * fy1
                if wv > 0.01:
                    p = (row + x0) * 3
                    mv[p] += r * wv
                    mv[p + 1] += g * wv
                    mv[p + 2] += b * wv
            x1 = x0 + 1
            if 0 <= x1 < w:
                wv = fx * fy1
                if wv > 0.01:
                    p = (row + x1) * 3
                    mv[p] += r * wv
                    mv[p + 1] += g * wv
                    mv[p + 2] += b * wv

        y1 = y0 + 1
        if 0 <= y1 < h:
            row = y1 * w
            if 0 <= x0 < w:
                wv = fx1 * fy
                if wv > 0.01:
                    p = (row + x0) * 3
                    mv[p] += r * wv
                    mv[p + 1] += g * wv
                    mv[p + 2] += b * wv
            x1 = x0 + 1
            if 0 <= x1 < w:
                wv = fx * fy
                if wv > 0.01:
                    p = (row + x1) * 3
                    mv[p] += r * wv
                    mv[p + 1] += g * wv
                    mv[p + 2] += b * wv

    @classmethod
    def get_id(cls) -> str:
        return 'bonsai'

    @classmethod
    def get_name(cls) -> str:
        return 'Living Bonsai'

    @classmethod
    def get_description(cls) -> str:
        return 'Generative pixel bonsai growing through all four seasons'
