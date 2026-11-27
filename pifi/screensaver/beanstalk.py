import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _shift_rgb_hue(rgb: tuple[float, float, float], hue_shift: float,
                   sat_scale: float = 1.0, val_scale: float = 1.0) -> tuple[float, float, float]:
    """Rotate an RGB 0-255 color's hue smoothly for endless procedural realm mutations."""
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


def _rgb32(rgb: tuple[float, float, float]) -> np.ndarray:
    return np.array(rgb, dtype=np.float32)


# Hoisted module-level float32 RGB constants (zero inner-loop allocations)
_FLASH_RGB = np.array([0.85, 0.92, 1.15], dtype=np.float32)
_LIMB_RGB = np.array([75.0, 175.0, 255.0], dtype=np.float32)
_MOON_RGB = np.array([240.0, 244.0, 255.0], dtype=np.float32)
_EMBER_RGB = np.array([255.0, 96.0, 28.0], dtype=np.float32)
_CASTLE_WIN_RGB = np.array([255.0, 224.0, 115.0], dtype=np.float32)
_CASTLE_WATER_RGB = np.array([150.0, 224.0, 255.0], dtype=np.float32)
_COMET_RGB = np.array([245.0, 250.0, 255.0], dtype=np.float32)
_CRYS_TIP_RGB = np.array([240.0, 250.0, 255.0], dtype=np.float32)
_JELLY_BELL_RGB = np.array([135.0, 248.0, 255.0], dtype=np.float32)
_JELLY_TENT_RGB = np.array([245.0, 118.0, 238.0], dtype=np.float32)
_SMOKE_RGB = np.array([220.0, 226.0, 238.0], dtype=np.float32)
_BUTTERFLY_BODY_RGB = np.array([255.0, 180.0, 45.0], dtype=np.float32)
_BUTTERFLY_WING_RGB = np.array([255.0 * 0.85, 130.0 * 0.85, 35.0 * 0.85], dtype=np.float32)
_LANTERN_TOP_RGB = np.array([255.0 * 0.55, 224.0 * 0.55, 145.0 * 0.55], dtype=np.float32)
_LANTERN_HALO_SCALE = np.array([0.26, 0.22, 0.14], dtype=np.float32)

_MOTE_RAIN_HEAD_RGB = np.array([160.0, 190.0, 230.0], dtype=np.float32)
_MOTE_RAIN_TAIL_RGB = np.array([92.0, 118.0, 160.0], dtype=np.float32)
_MOTE_EMBER_RGB = np.array([255.0, 158.0, 46.0], dtype=np.float32)
_MOTE_CRYS_RGB = np.array([108.0, 248.0, 244.0], dtype=np.float32)
_MOTE_SAKURA_RGB = np.array([255.0, 175.0, 210.0], dtype=np.float32)
_MOTE_MEADOW_RGB = np.array([255.0, 244.0, 158.0], dtype=np.float32)

_CLOUD_TOP_RGB = np.array([250.0, 244.0, 236.0], dtype=np.float32)
_CLOUD_BOT_RGB = np.array([154.0, 146.0, 180.0], dtype=np.float32)
_CLOUD_DIFF_RGB = (_CLOUD_TOP_RGB - _CLOUD_BOT_RGB).copy()
_STORM_TOP_BASE_RGB = np.array([64.0, 74.0, 102.0], dtype=np.float32)
_STORM_BOT_RGB = np.array([22.0, 28.0, 46.0], dtype=np.float32)

_HILL_RGB = np.array([34.0, 108.0, 56.0], dtype=np.float32)
_COT_WALL_RGB = np.array([156.0, 134.0, 108.0], dtype=np.float32)
_COT_WIN_RGB = np.array([255.0, 218.0, 112.0], dtype=np.float32)
_COT_ROOF1_RGB = np.array([164.0, 62.0, 54.0], dtype=np.float32)
_COT_ROOF2_RGB = np.array([148.0, 54.0, 48.0], dtype=np.float32)
_OAK_TRUNK_RGB = np.array([82.0, 52.0, 34.0], dtype=np.float32)
_OAK_DARK_RGB = np.array([26.0, 102.0, 42.0], dtype=np.float32)
_OAK_LIGHT_RGB = np.array([56.0, 152.0, 62.0], dtype=np.float32)
_GRASS_DEEP_RGB = np.array([42.0, 120.0, 44.0], dtype=np.float32)

_BUD_ADD_RGB = np.array([38.0, 42.0, 24.0], dtype=np.float32)
_TIP_GLOW_SCALE = np.array([0.40, 0.44, 0.36], dtype=np.float32)
_FLOWER_CENTER_RGB = np.array([255.0, 248.0, 198.0], dtype=np.float32)
_STAR_CORE_RGB = np.array([255.0, 252.0, 238.0], dtype=np.float32)

# Bloom style enum codes & bitmasks for zero-cost single-style dispatch
_STYLE_FLOWER = 0
_STYLE_POD = 1
_STYLE_LANTERN_POD = 2
_STYLE_STAR_CRYSTAL = 3
_STYLE_PRISMATIC = 4
_STYLE_SPARK_BLOOM = 5

_BIT_FLOWER = 1 << _STYLE_FLOWER
_BIT_POD = 1 << _STYLE_POD
_BIT_LANTERN_POD = 1 << _STYLE_LANTERN_POD
_BIT_STAR_CRYSTAL = 1 << _STYLE_STAR_CRYSTAL
_BIT_PRISMATIC = 1 << _STYLE_PRISMATIC
_BIT_SPARK_BLOOM = 1 << _STYLE_SPARK_BLOOM
_BITS_4PETAL = _BIT_FLOWER | _BIT_PRISMATIC | _BIT_SPARK_BLOOM

# Precomputed tendril step tables (11 steps, f = 1/11 .. 11/11)
_TENDRIL_F = (np.arange(1, 12, dtype=np.float32) / 11.0)[np.newaxis, :]
_TENDRIL_RAD_BASE = (1.65 * (1.0 - _TENDRIL_F * 0.48)).astype(np.float32)
_TENDRIL_ALPHA_11 = (0.74 * (1.0 - _TENDRIL_F[0] * 0.25)).astype(np.float32)
_TENDRIL_ALPHA_FLAT = np.tile(_TENDRIL_ALPHA_11, 32)

# Precomputed fiddlehead tip step table (7 steps, f = 0/6 .. 6/6)
_TIP_F = np.arange(7, dtype=np.float32) / 6.0
_TIP_ANG = _TIP_F * 3.8
_TIP_SIN_ANG = (np.sin(_TIP_ANG) * 1.25).astype(np.float32)
_TIP_Y_OFF = (-_TIP_F * 2.0 + (1.0 - np.cos(_TIP_ANG)) * 0.50).astype(np.float32)

# Precomputed blossom offset patterns
_PETAL_DX = np.array([-1.0, 1.0, 0.0, 0.0], dtype=np.float32)[np.newaxis, :]
_PETAL_DY = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)[np.newaxis, :]
_CROSS5_DX = np.array([0.0, -1.0, 1.0, 0.0, 0.0], dtype=np.float32)[np.newaxis, :]
_CROSS5_DY = np.array([0.0, 0.0, 0.0, 1.0, -1.0], dtype=np.float32)[np.newaxis, :]
_STAR5_DX = np.array([0.0, -1.0, 1.0, 0.0, 0.0], dtype=np.float32)[np.newaxis, :]
_STAR5_DY = np.array([0.0, 0.0, 0.0, -1.0, 1.0], dtype=np.float32)[np.newaxis, :]
_LANTERN_POD_SCALES = np.array([1.0, 0.34, 0.34, 0.34, 0.34], dtype=np.float32)[np.newaxis, :, np.newaxis]
_POD_SEG = np.array([0.0, 1.0, 2.0], dtype=np.float32)[np.newaxis, :]

# Precomputed comet trail table (9 steps, f = 0/8 .. 8/8)
_COMET_F = np.arange(9, dtype=np.float32) / 8.0
_COMET_DIST = (_COMET_F * 6.5).astype(np.float32)
_COMET_FALLOFF = ((1.0 - _COMET_F) ** 1.6).astype(np.float32)

# Precomputed jellyfish geometry
_JELLY_BELL_OX = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
_JELLY_BELL_DY = (-(1.0 - (_JELLY_BELL_OX / 2.0) ** 2) * 1.2).astype(np.float32)
_JELLY_TENT_TX = np.repeat(np.array([-1.0, 0.0, 1.0], dtype=np.float32), 4)
_JELLY_TENT_SEG = np.tile(np.arange(1, 5, dtype=np.float32), 3)
_JELLY_TENT_DY = (_JELLY_TENT_SEG * 0.85).astype(np.float32)
_JELLY_TENT_FADE = ((1.0 - _JELLY_TENT_SEG / 5.5) * 0.72).astype(np.float32)

# Precomputed lantern 5-point splat offsets
_LANTERN_OX = np.array([0.0, 0.0, -1.0, 1.0, 0.0], dtype=np.float32)[np.newaxis, :]
_LANTERN_OY = np.array([0.0, -0.6, 0.0, 0.0, 1.0], dtype=np.float32)[np.newaxis, :]

# Precomputed waterfall offsets (wy_off = 1..6)
_WF_WY = np.arange(1, 7, dtype=np.float32)
_WF_FADE = (1.0 - _WF_WY / 7.5).astype(np.float32)

_PI = math.pi
_PI_072 = math.pi * 0.72
_HALF_PI = math.pi * 0.5


class Beanstalk(Screensaver):
    """
    Beanstalk — an endless living plant climbing forever through changing realms.

    Camera rises continuously with a braided double-helix vine whose apical shoot
    sprouts unfurling curved leaves, spiral tendrils, and realm-adapted blossoms.
    The ascent journeys seamlessly from sunlit garden soil through forest canopy,
    cloud kingdom, electric thunderhead, aurora stratosphere, ringed-planet space,
    cosmic nebula, floating lantern sky, crystal grotto, and volcanic ember sky —
    then bursts through rugged floating sky-islands into procedurally mutated
    new worlds forever.
    """

    # Handcrafted base realm archetypes. After the first complete ascent through all 10,
    # new epochs procedurally remix realm order, palettes, celestial accents, and blooms.
    _BASE_REALMS: list[dict[str, Any]] = [
        {
            'kind': 'meadow',
            'sky_top': (22, 88, 174),
            'sky_bot': (138, 196, 212),
            'stem_dark': (18, 72, 28),
            'stem_light': (96, 206, 72),
            'leaf_dark': (20, 92, 34),
            'leaf_light': (116, 228, 84),
            'blooms': [(255, 214, 64), (255, 98, 88), (242, 148, 228)],
            'wind': 0.55,
            'star_vis': 0.0,
        },
        {
            'kind': 'canopy',
            'sky_top': (18, 76, 126),
            'sky_bot': (78, 150, 122),
            'stem_dark': (16, 66, 28),
            'stem_light': (88, 198, 74),
            'leaf_dark': (18, 88, 34),
            'leaf_light': (128, 226, 88),
            'blooms': [(255, 190, 62), (255, 118, 92), (255, 242, 142)],
            'wind': 0.70,
            'star_vis': 0.0,
        },
        {
            'kind': 'clouds',
            'sky_top': (24, 68, 156),
            'sky_bot': (200, 152, 142),
            'stem_dark': (22, 82, 52),
            'stem_light': (116, 218, 124),
            'leaf_dark': (28, 108, 68),
            'leaf_light': (148, 242, 154),
            'blooms': [(255, 248, 220), (255, 214, 108), (188, 234, 255)],
            'wind': 0.90,
            'star_vis': 0.05,
        },
        {
            'kind': 'storm',
            'sky_top': (11, 16, 36),
            'sky_bot': (34, 46, 74),
            'stem_dark': (16, 54, 62),
            'stem_light': (62, 168, 174),
            'leaf_dark': (18, 72, 82),
            'leaf_light': (80, 198, 210),
            'blooms': [(112, 240, 255), (180, 218, 255), (255, 228, 120)],
            'wind': 2.00,
            'star_vis': 0.0,
        },
        {
            'kind': 'aurora',
            'sky_top': (4, 8, 22),
            'sky_bot': (18, 38, 74),
            'stem_dark': (12, 58, 66),
            'stem_light': (64, 216, 176),
            'leaf_dark': (14, 84, 90),
            'leaf_light': (88, 240, 196),
            'blooms': [(110, 255, 196), (208, 118, 255), (255, 228, 132)],
            'wind': 0.65,
            'star_vis': 0.78,
        },
        {
            'kind': 'space',
            'sky_top': (2, 3, 10),
            'sky_bot': (7, 10, 26),
            'stem_dark': (44, 54, 96),
            'stem_light': (164, 194, 248),
            'leaf_dark': (54, 74, 134),
            'leaf_light': (186, 218, 255),
            'blooms': [(255, 226, 118), (155, 230, 255), (255, 186, 228)],
            'wind': 0.30,
            'star_vis': 1.0,
        },
        {
            'kind': 'nebula',
            'sky_top': (16, 6, 30),
            'sky_bot': (22, 14, 48),
            'stem_dark': (72, 32, 98),
            'stem_light': (198, 118, 250),
            'leaf_dark': (42, 76, 128),
            'leaf_light': (124, 236, 248),
            'blooms': [(255, 120, 220), (92, 250, 244), (255, 224, 106)],
            'wind': 0.42,
            'star_vis': 0.92,
        },
        {
            'kind': 'lanterns',
            'sky_top': (10, 12, 34),
            'sky_bot': (46, 24, 52),
            'stem_dark': (62, 34, 44),
            'stem_light': (156, 88, 108),
            'leaf_dark': (116, 48, 82),
            'leaf_light': (252, 162, 198),
            'blooms': [(255, 196, 222), (255, 186, 86), (255, 238, 244)],
            'wind': 0.55,
            'star_vis': 0.65,
        },
        {
            'kind': 'crystal',
            'sky_top': (8, 12, 32),
            'sky_bot': (18, 38, 66),
            'stem_dark': (32, 56, 98),
            'stem_light': (104, 232, 242),
            'leaf_dark': (68, 40, 126),
            'leaf_light': (180, 130, 255),
            'blooms': [(118, 254, 250), (220, 148, 255), (244, 250, 255)],
            'wind': 0.40,
            'star_vis': 0.35,
        },
        {
            'kind': 'ember',
            'sky_top': (22, 8, 18),
            'sky_bot': (92, 26, 18),
            'stem_dark': (58, 24, 20),
            'stem_light': (224, 98, 42),
            'leaf_dark': (94, 34, 18),
            'leaf_light': (252, 150, 58),
            'blooms': [(255, 230, 110), (255, 120, 54), (255, 186, 86)],
            'wind': 1.10,
            'star_vis': 0.25,
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 1.0 / 30.0
        self.__time = 0.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__w2 = w + 2
        self.__h2 = h + 2
        self.__w_lim = float(w) + 0.999
        self.__h_lim = float(h) + 0.999

        tick_sleep = self.get_tick_sleep()
        self.__dt = tick_sleep if tick_sleep and tick_sleep > 0 else (1.0 / 30.0)
        self.__time = 0.0

        speed_mult = max(
            0.25,
            float(Config.get('screensavers.configs.beanstalk.climb_speed', 1.0)),
        )
        realm_duration = max(
            5.0,
            float(Config.get('screensavers.configs.beanstalk.realm_duration', 15.0)),
        )

        # Climb speed in world-altitude pixels per second (scales proportionally with display height)
        self.__climb_speed = 3.8 * speed_mult * (h / 32.0)
        self.__realm_h = self.__climb_speed * realm_duration  # ~57 altitude units on H=32
        self.__inv_realm_h = 1.0 / self.__realm_h

        # Start just after sprouting out of the sunlit meadow soil so even after
        # a 60-tick live-transition warm-up the cottage, soil, and rising stalk are vivid!
        self.__cam_alt = -max(3.0, h * 0.16)   # Ground sits at alt=0 (~y=26 on H=32)
        self.__tip_alt = max(7.0, h * 0.34)    # Young stalk already emerging lushly from soil
        self.__tip_screen_frac = 0.67          # Growing tip rides around y ~ 10 on H=32

        # Organic sinuous trunk path parameters (randomized per run)
        self.__path_p1 = random.uniform(0.0, 2.0 * math.pi)
        self.__path_p2 = random.uniform(0.0, 2.0 * math.pi)
        self.__twist_phase = random.uniform(0.0, 2.0 * math.pi)

        # Precompute 1D and 2D float32 coordinate grids & static visual fields
        xs_1d = np.arange(w, dtype=np.float32)
        ys_1d = np.arange(h, dtype=np.float32)
        self.__xs_1d = xs_1d
        self.__ys_1d = ys_1d
        self.__ys_pad = np.arange(1, h + 1, dtype=np.intp) * self.__w2
        nx_1d = xs_1d / max(1.0, float(w))
        ny_1d = ys_1d / max(1.0, float(h))
        self.__ny_1d = ny_1d
        self.__ny_col = ny_1d[:, np.newaxis]

        self.__v_frac_col = (ys_1d / max(1.0, float(h - 1)))[:, np.newaxis]
        self.__row_alt_offs = np.arange(h - 1, -1, -1, dtype=np.float32)
        y_frac_1d = np.linspace(0.0, 1.0, h, dtype=np.float32)

        # Precompute nebula 1D x phases
        self.__neb_nx54 = (nx_1d * 5.4)[np.newaxis, :].copy()
        self.__neb_nx82 = (nx_1d * 8.2)[np.newaxis, :].copy()
        self.__neb_nx11 = (nx_1d * 11.0)[np.newaxis, :].copy()

        # Precompute sunbeams base & vertical fade
        self.__beam_base = (xs_1d[np.newaxis, :] * 0.18 + ys_1d[:, np.newaxis] * 0.28).astype(np.float32)
        self.__sun_vert = ((1.0 - y_frac_1d * 0.55) * 0.26)[:, np.newaxis].astype(np.float32)

        # Precompute static meadow sun halo inside its tight bounding box
        sun_x = w * 0.84
        sun_y = h * 0.18
        sd2_full = (xs_1d[np.newaxis, :] - sun_x) ** 2 + (ys_1d[:, np.newaxis] - sun_y) ** 2
        sun_mask_full = (
            np.exp(-sd2_full / max(18.0, (w * 0.12) ** 2)) * 0.42
            + np.minimum(1.0, np.maximum(0.0, (2.4 - np.sqrt(sd2_full)) / 1.1)) * 0.85
        ).astype(np.float32)
        sm_ys, sm_xs = np.nonzero(sun_mask_full > 1e-3)
        if sm_ys.size > 0:
            self.__sun_bb = (int(sm_ys.min()), int(sm_ys.max()) + 1, int(sm_xs.min()), int(sm_xs.max()) + 1)
            self.__sun_mask_bb = sun_mask_full[self.__sun_bb[0]:self.__sun_bb[1], self.__sun_bb[2]:self.__sun_bb[3], np.newaxis].copy()
        else:
            self.__sun_bb = (0, 0, 0, 0)
            self.__sun_mask_bb = np.empty((0, 0, 1), dtype=np.float32)

        # Precompute aurora 1D x phases, 1D y color mix, and static planetary limb slice
        self.__aur_nx58 = (nx_1d * 5.8).astype(np.float32)
        self.__aur_nx84 = (nx_1d * 8.4).astype(np.float32)
        self.__aur_nx28 = (nx_1d * 28.0).astype(np.float32)
        self.__aur_rays1_base = (nx_1d * 20.0 + np.sin(nx_1d * 5.0) * 1.8).astype(np.float32)
        self.__aur_mix = np.minimum(1.0, np.maximum(0.0, (0.68 - ny_1d) * 1.4))[:, np.newaxis].astype(np.float32)
        limb_y = h * 0.92 + ((nx_1d - 0.5) ** 2) * (h * 0.32)
        limb_full = (np.exp(-((ys_1d[:, np.newaxis] - limb_y[np.newaxis, :]) / 2.2) ** 2) * 0.55).astype(np.float32)
        limb_rows = (limb_full.max(axis=1) > 1e-3).nonzero()[0]
        if limb_rows.size > 0:
            self.__limb_y0 = int(limb_rows[0])
            self.__limb_rgb = (limb_full[self.__limb_y0:, :, np.newaxis] * _LIMB_RGB).copy()
        else:
            self.__limb_y0 = h
            self.__limb_rgb = np.empty((0, w, 3), dtype=np.float32)

        # Precompute static Cloud Kingdom rainbow arc active pixels
        rcx = w * 0.22
        rcy = h * 1.08
        rdist = np.sqrt((xs_1d[np.newaxis, :].astype(np.float64) - rcx) ** 2 + (ys_1d[:, np.newaxis].astype(np.float64) - rcy) ** 2)
        r_center = h * 0.86
        r_band = np.abs(rdist - r_center)
        rb_ys, rb_xs = np.nonzero(r_band < 3.5)
        self.__rb_flat_idx = ((rb_ys + 1) * self.__w2 + (rb_xs + 1)).astype(np.intp)
        if rb_ys.size > 0:
            rb_d = rdist[rb_ys, rb_xs]
            rb_b = r_band[rb_ys, rb_xs]
            rb_val = np.clip(1.0 - rb_b / 3.5, 0.0, 1.0) * 0.26
            rb_hue = np.clip((rb_d - (r_center - 3.2)) / 6.4, 0.0, 1.0) * 0.75
            rr, rg, rb_c = hsv_to_rgb(rb_hue, np.full_like(rb_hue, 0.72), rb_val)
            self.__rb_rgb = (np.stack((rr, rg, rb_c), axis=-1) * 255.0).astype(np.float32)
        else:
            self.__rb_rgb = np.empty((0, 3), dtype=np.float32)

        # Precompute static Ember Sky 1D profiles
        ember_y = ((y_frac_1d ** 2.2) * 0.50).astype(np.float32)
        ey_rows = (ember_y > 1e-3).nonzero()[0]
        self.__ember_y0 = int(ey_rows[0]) if ey_rows.size > 0 else h
        self.__ember_y = ember_y[self.__ember_y0:, np.newaxis].copy()
        self.__ember_x_phase = (xs_1d * 0.16).astype(np.float32)

        # Precompute static Crystal Grotto spire geometry (8 spires + 8 tips)
        crys_px_l: list[float] = []
        crys_dy_l: list[float] = []
        crys_gl_l: list[float] = []
        crys_sp_l: list[int] = []
        crys_side_l: list[int] = []
        tip_px_l: list[float] = []
        tip_dy_l: list[float] = []
        tip_sp_l: list[int] = []
        tip_phase_l: list[float] = []
        for s_idx, side_sign in enumerate((-1, 1)):
            base_x = 0.0 if side_sign < 0 else float(w - 1)
            for sp_i in range(4):
                tip_len = (7.5 + (sp_i % 3) * 3.2) * (w / 64.0)
                tilt = -0.34 if sp_i % 2 == 0 else -0.18
                for k in range(int(tip_len) + 1):
                    f = k / max(1.0, tip_len)
                    px = base_x - side_sign * k
                    half_h = max(0.5, (1.0 - f) * 2.8)
                    for oy in range(-int(half_h) - 1, int(half_h) + 2):
                        if abs(oy) <= half_h:
                            glint = (0.52 + 0.48 * (1.0 - abs(oy) / max(0.5, half_h))) * 0.68
                            crys_px_l.append(px)
                            crys_dy_l.append(oy + k * tilt)
                            crys_gl_l.append(glint)
                            crys_sp_l.append(sp_i)
                            crys_side_l.append(s_idx)
                tip_px_l.append(base_x - side_sign * tip_len)
                tip_dy_l.append(tip_len * tilt)
                tip_sp_l.append(sp_i)
                tip_phase_l.append(sp_i * 2.1 + side_sign)
        self.__crys_sp_base = (np.arange(4, dtype=np.float32) * 11.2)
        self.__crys_all_px = np.array(crys_px_l + tip_px_l, dtype=np.float32)
        self.__crys_dy = np.array(crys_dy_l, dtype=np.float32)
        self.__crys_gl = np.array(crys_gl_l, dtype=np.float32)
        self.__crys_sp = np.array(crys_sp_l, dtype=np.intp)
        self.__crys_is_right = np.array(crys_side_l, dtype=np.bool_)
        self.__crys_tip_dy = np.array(tip_dy_l, dtype=np.float32)
        self.__crys_tip_sp = np.array(tip_sp_l, dtype=np.intp)
        self.__crys_tip_phase = np.array(tip_phase_l, dtype=np.float32)
        n_crys_tot = self.__crys_all_px.size
        self.__crys_n_body = len(crys_px_l)
        self.__crys_y_buf = np.empty(n_crys_tot, dtype=np.float32)
        self.__crys_col_buf = np.empty((n_crys_tot, 3), dtype=np.float32)

        # Precompute static Meadow hill contour, grass top row, soil texture, and island crag
        nx_hill = xs_1d / max(1.0, float(w - 1))
        self.__hill_h = (3.0 + 2.5 * np.sin(nx_hill * (math.pi * 1.8) + 0.5)).astype(np.float32)
        tuft = (0.85 + 0.15 * np.sin(xs_1d * 1.4))[:, np.newaxis].astype(np.float32)
        self.__grass_top_row = (tuft * np.array([56.0, 166.0, 64.0], dtype=np.float32)).astype(np.float32)
        grain = (0.88 + 0.12 * np.sin(xs_1d[np.newaxis, :] * 2.3 + ys_1d[:, np.newaxis] * 3.1))[:, :, np.newaxis].astype(np.float32)
        self.__soil_grid = (grain * np.array([62.0, 40.0, 26.0], dtype=np.float32)).astype(np.float32)
        self.__island_crag = (1.0 + 0.32 * np.sin(xs_1d * 1.15) + 0.22 * np.cos(xs_1d * 2.3)).astype(np.float32)

        # Precompute 6 canopy bough 4-phase quarter-pixel vertical sprites (zero per-frame trig/pow!)
        ry_b = max(1.0, 3.4 * (h / 32.0))
        oy0_b = int(math.floor(-ry_b))
        oy1_b = int(math.ceil(ry_b + 1.0))
        oy_b_arr = np.arange(oy0_b, oy1_b + 1, dtype=np.float32)
        self.__bough_sprites: list[dict[str, Any]] = []
        w_scale = w / 64.0
        for b_i in range(6):
            bx = (w * 0.06) if (b_i & 1) == 0 else (w * 0.94)
            rx_b = max(1.0, (9.5 + (b_i % 3) * 2.5) * w_scale)
            x0 = max(0, int(math.floor(bx - rx_b)))
            x1 = min(w, int(math.ceil(bx + rx_b)) + 1)
            dx = (xs_1d[x0:x1] - bx) * (1.0 / rx_b)
            dx2 = (dx * dx)[np.newaxis, :]
            blobs: list[np.ndarray] = []
            lits: list[np.ndarray] = []
            for qy in range(4):
                dy = (oy_b_arr - qy * 0.25) * (1.0 / ry_b)
                d2 = (dy * dy)[:, np.newaxis] + dx2
                blobs.append((np.maximum(0.0, 1.0 - d2) ** 0.7)[:, :, np.newaxis].astype(np.float32))
                lits.append(np.minimum(1.0, np.maximum(0.0, 0.5 - dy * 0.5))[:, np.newaxis, np.newaxis].astype(np.float32))
            self.__bough_sprites.append({
                'x0': x0, 'x1': x1, 'oy0': oy0_b, 'sh': oy_b_arr.size,
                'blobs': blobs, 'lits': lits,
            })

        # Infinite procedural realm generator cache
        self.__realm_cache: dict[int, dict[str, Any]] = {}
        self.__epoch_orders: dict[int, list[int]] = {}
        self.__epoch_seeds: dict[int, int] = {}

        # Rolling list + synchronized Structure-of-Arrays of botanical nodes
        self.__nodes: list[dict[str, Any]] = []
        self.__next_node_alt = 1.8
        self.__next_node_side = random.choice([-1, 1])
        self.__style_bits = 0
        self.__na_alt = np.empty(0, dtype=np.float32)
        self.__na_cx = np.empty(0, dtype=np.float32)
        self.__na_side = np.empty(0, dtype=np.float32)
        self.__na_len = np.empty(0, dtype=np.float32)
        self.__na_lift = np.empty(0, dtype=np.float32)
        self.__na_droop = np.empty(0, dtype=np.float32)
        self.__na_sway_p = np.empty(0, dtype=np.float32)
        self.__na_has_ten = np.empty(0, dtype=np.bool_)
        self.__na_t_dir = np.empty(0, dtype=np.float32)
        self.__na_has_bl = np.empty(0, dtype=np.bool_)
        self.__na_b_style = np.empty(0, dtype=np.int32)
        self.__na_b_col = np.empty((0, 3), dtype=np.float32)
        self.__na_b_hue = np.empty(0, dtype=np.float32)
        self.__na_b_off = np.empty(0, dtype=np.float32)
        self.__na_b_sin_off = np.empty(0, dtype=np.float32)
        self.__na_b_off2 = np.empty(0, dtype=np.float32)

        # Ambient parallax stars (SoA float32 for vectorized update/render)
        num_stars = max(14, int(w * h / 46))
        star_x = np.empty(num_stars, dtype=np.float32)
        star_y = np.empty(num_stars, dtype=np.float32)
        star_depth = np.empty(num_stars, dtype=np.float32)
        star_col = np.empty((num_stars, 3), dtype=np.float32)
        star_base_b = np.empty(num_stars, dtype=np.float32)
        star_phase = np.empty(num_stars, dtype=np.float32)
        star_speed = np.empty(num_stars, dtype=np.float32)
        star_tints = [
            (235.0, 244.0, 255.0),
            (255.0, 242.0, 214.0),
            (190.0, 224.0, 255.0),
            (255.0, 210.0, 232.0),
        ]
        for i in range(num_stars):
            tint = random.choice(star_tints)
            star_x[i] = random.uniform(0.0, float(w))
            star_y[i] = random.uniform(0.0, float(h))
            star_depth[i] = random.uniform(0.12, 0.34)
            star_col[i] = tint
            star_base_b[i] = random.uniform(0.32, 0.90)
            star_phase[i] = random.uniform(0.0, 2.0 * math.pi)
            star_speed[i] = random.uniform(1.4, 3.6)
        self.__star_x = star_x
        self.__star_y = star_y
        self.__star_depth = star_depth
        self.__star_col = star_col
        self.__star_base_b = star_base_b
        self.__star_phase = star_phase
        self.__star_speed = star_speed

        # Persistent rolling pool of clouds with precomputed 4x4 quarter-pixel sprites!
        self.__clouds: list[dict[str, Any]] = []
        for _ in range(8 if w >= 48 else 5):
            cl_x = random.uniform(-10.0, float(w + 10))
            cl_y = random.uniform(0.0, float(h))
            cl_rx = random.uniform(5.2, 10.5) * (w / 64.0)
            cl_ry = random.uniform(1.8, 3.4) * (h / 32.0)
            cl_vx = random.uniform(0.8, 2.2) * random.choice([-1.0, 1.0])
            cl_depth = random.uniform(0.32, 0.72)
            cl_fg = random.random() < 0.28

            rx_s = max(1.0, cl_rx)
            ry_s = max(1.0, cl_ry)
            ox0 = int(math.floor(-rx_s))
            ox1 = int(math.ceil(rx_s * 1.28 + 1.0))
            oy0 = int(math.floor(-ry_s * 1.11))
            oy1 = int(math.ceil(ry_s + 1.0))
            ox_arr = np.arange(ox0, ox1 + 1, dtype=np.float32)
            oy_arr = np.arange(oy0, oy1 + 1, dtype=np.float32)
            masks_4x4: list[list[np.ndarray]] = []
            shades_4: list[np.ndarray] = []
            norm_cols_4: list[np.ndarray] = []
            for qy in range(4):
                dy = (oy_arr - qy * 0.25) * (1.0 / ry_s)
                dy1_2 = (dy * dy)[:, np.newaxis]
                dy2 = (dy + 0.25) * (1.0 / 0.85)
                dy2_2 = (dy2 * dy2)[:, np.newaxis]
                shd = np.minimum(1.0, np.maximum(0.0, 0.55 - dy * 0.45))[:, np.newaxis, np.newaxis].astype(np.float32)
                shades_4.append(shd)
                norm_cols_4.append((_CLOUD_BOT_RGB + _CLOUD_DIFF_RGB * shd).astype(np.float32))
                row_m: list[np.ndarray] = []
                for qx in range(4):
                    dx = (ox_arr - qx * 0.25) * (1.0 / rx_s)
                    d1 = dy1_2 + (dx * dx)[np.newaxis, :]
                    dx2 = (dx - 0.55) * (1.0 / 0.72)
                    d2 = dy2_2 + (dx2 * dx2)[np.newaxis, :]
                    m = np.minimum(1.0, np.maximum(0.0, (1.0 - np.minimum(d1, d2)) * 1.4))[:, :, np.newaxis].astype(np.float32)
                    row_m.append(m)
                masks_4x4.append(row_m)

            self.__clouds.append({
                'x': cl_x, 'y': cl_y, 'rx': cl_rx, 'ry': cl_ry,
                'vx': cl_vx, 'depth': cl_depth, 'foreground': cl_fg,
                'ox0': ox0, 'oy0': oy0, 'sw': ox_arr.size, 'sh': oy_arr.size,
                'masks': masks_4x4, 'shades': shades_4, 'norm_cols': norm_cols_4,
            })

        n_lan = 14 if w >= 48 else 7
        lan_x = np.empty(n_lan, dtype=np.float32)
        lan_y = np.empty(n_lan, dtype=np.float32)
        lan_vy = np.empty(n_lan, dtype=np.float32)
        lan_sway_p = np.empty(n_lan, dtype=np.float32)
        lan_sway_a = np.empty(n_lan, dtype=np.float32)
        lan_depth = np.empty(n_lan, dtype=np.float32)
        lan_fg = np.empty(n_lan, dtype=np.bool_)
        lan_col = np.empty((n_lan, 3), dtype=np.float32)
        lan_cols = [
            (255.0, 178.0, 72.0),
            (255.0, 138.0, 78.0),
            (255.0, 206.0, 112.0),
        ]
        for i in range(n_lan):
            lan_x[i] = random.uniform(2.0, float(w - 2))
            lan_y[i] = random.uniform(0.0, float(h))
            lan_vy[i] = random.uniform(-2.2, -0.9)
            lan_sway_p[i] = random.uniform(0.0, 2.0 * math.pi)
            lan_sway_a[i] = random.uniform(0.8, 2.2)
            lan_depth[i] = random.uniform(0.28, 0.88)
            lan_fg[i] = random.random() < 0.25
            lan_col[i] = random.choice(lan_cols)
        self.__lan_x = lan_x
        self.__lan_y = lan_y
        self.__lan_vy = lan_vy
        self.__lan_sway_p = lan_sway_p
        self.__lan_sway_a = lan_sway_a
        self.__lan_depth = lan_depth
        self.__lan_bg_idx = (~lan_fg).nonzero()[0]
        self.__lan_fg_idx = lan_fg.nonzero()[0]
        self.__lan_col = lan_col

        n_motes = 20 if w >= 48 else 10
        mote_x = np.empty(n_motes, dtype=np.float32)
        mote_y = np.empty(n_motes, dtype=np.float32)
        mote_vx = np.empty(n_motes, dtype=np.float32)
        mote_vy = np.empty(n_motes, dtype=np.float32)
        mote_phase = np.empty(n_motes, dtype=np.float32)
        mote_speed = np.empty(n_motes, dtype=np.float32)
        mote_fg = np.empty(n_motes, dtype=np.bool_)
        for i in range(n_motes):
            mote_x[i] = random.uniform(0.0, float(w))
            mote_y[i] = random.uniform(0.0, float(h))
            mote_vx[i] = random.uniform(-2.5, 2.5)
            mote_vy[i] = random.uniform(-2.0, 1.5)
            mote_phase[i] = random.uniform(0.0, 2.0 * math.pi)
            mote_speed[i] = random.uniform(2.0, 4.5)
            mote_fg[i] = random.random() < 0.45
        self.__mote_x = mote_x
        self.__mote_y = mote_y
        self.__mote_vx = mote_vx
        self.__mote_vy = mote_vy
        self.__mote_phase = mote_phase
        self.__mote_speed = mote_speed
        self.__mote_climb_scale = np.where(mote_fg, 0.95, 0.45).astype(np.float32)
        self.__mote_bg_idx = (~mote_fg).nonzero()[0]
        self.__mote_fg_idx = mote_fg.nonzero()[0]

        # Meadow wildflowers along ground surface
        flower_xs: list[int] = []
        flower_cols: list[tuple[float, float, float]] = []
        flower_pal = [
            (255.0, 224.0, 72.0),
            (255.0, 118.0, 128.0),
            (245.0, 238.0, 255.0),
            (255.0, 168.0, 78.0),
        ]
        for fx in range(2, w - 2, max(4, w // 10)):
            if abs(fx - w * 0.5) < 4 or abs(fx - w * 0.22) < 5:
                continue
            flower_xs.append(fx)
            flower_cols.append(random.choice(flower_pal))
        self.__flower_xs = np.array(flower_xs, dtype=np.intp)
        self.__flower_cols = np.array(flower_cols, dtype=np.float32) if flower_cols else np.empty((0, 3), dtype=np.float32)

        # Storm lightning state (main bolt + secondary fork branch)
        self.__lightning_alpha = 0.0
        self.__lightning_pts: list[tuple[float, float]] = []
        self.__lightning_fork: list[tuple[float, float]] = []
        self.__lightning_xs = np.empty(0, dtype=np.float32)
        self.__lightning_ys = np.empty(0, dtype=np.float32)
        self.__lightning_cols = np.empty((0, 3), dtype=np.float32)
        self.__next_lightning = random.uniform(1.2, 3.0)

        # Shooting star / comet state
        self.__comet: dict[str, Any] | None = None
        self.__next_comet = random.uniform(2.5, 6.0)

        # Meadow fluttering butterfly
        self.__butterfly = {
            'x': w * 0.72,
            'alt': 5.5,
            'vx': -3.2,
            'phase': 0.0,
        }

        self.__ensure_nodes()

        # Padded interleaved float32 canvas (1-pixel border on all 4 edges eliminates per-corner bounds checks!)
        self.__canvas = np.zeros((self.__h2, self.__w2, 3), dtype=np.float32)
        self.__canvas_in = self.__canvas[1:-1, 1:-1]
        self.__canvas_flat = self.__canvas.reshape(-1, 3)

        # Per-row botanical color LUT populated once per frame inside __render_sky()
        self.__lut_sd = np.zeros((h, 3), dtype=np.float32)
        self.__lut_sl = np.zeros((h, 3), dtype=np.float32)
        self.__lut_ld = np.zeros((h, 3), dtype=np.float32)
        self.__lut_ll = np.zeros((h, 3), dtype=np.float32)
        self.__pal_buf = np.empty((6, 6, 3), dtype=np.float32)

        # Preallocated scratch buffers for fused 1-shot trunk, leaves, petals, and additive queue
        self.__corner_offs = np.array([[0], [1], [self.__w2], [self.__w2 + 1]], dtype=np.intp)
        self.__corner_offs_row = np.array([[0, 1, self.__w2, self.__w2 + 1]], dtype=np.intp)
        self.__pair_x_offs = np.array([0, 1], dtype=np.intp)[np.newaxis, np.newaxis, :]
        self.__pair_y_offs = np.array([0, self.__w2], dtype=np.intp)[np.newaxis, np.newaxis, :]
        self.__w4_f32 = np.empty(4096, dtype=np.float32)
        self.__w4_f64 = np.empty(4096, dtype=np.float64)

        self.__trunk_sx = np.empty((4, h), dtype=np.float32)
        self.__trunk_a = np.empty((4, h), dtype=np.float32)
        self.__trunk_col = np.empty((4, h, 3), dtype=np.float32)

        leaf_buf_n = max(128, w * 4)
        self.__leaf_ly = np.empty((3, leaf_buf_n), dtype=np.float32)
        self.__leaf_a = np.empty((3, leaf_buf_n), dtype=np.float32)
        self.__leaf_col = np.empty((3, leaf_buf_n, 3), dtype=np.float32)

        max_leaf_cols = int(math.ceil(7.6 * (w / 64.0))) + 3
        self.__leaf_col_offs = np.arange(max_leaf_cols, dtype=np.intp)[np.newaxis, :]

        # Deferred additive batch queue
        q_cap = max(512, n_crys_tot + num_stars + n_lan * 5 + n_motes * 2 + 64)
        self.__q_x = np.empty(q_cap, dtype=np.float32)
        self.__q_y = np.empty(q_cap, dtype=np.float32)
        self.__q_col = np.empty((q_cap, 3), dtype=np.float32)
        self.__q_n = 0
        self.__q_checked = True

        # Preallocated small scratch for petals/tip, smoke, butterfly, jellyfish, waterfall
        bl_cap = max(128, h * 4)
        self.__pet_x = np.empty(bl_cap, dtype=np.float32)
        self.__pet_y = np.empty(bl_cap, dtype=np.float32)
        self.__pet_col = np.empty((bl_cap, 3), dtype=np.float32)
        self.__pet_a = np.empty(bl_cap, dtype=np.float32)

        self.__sm_x = np.empty(3, dtype=np.float32)
        self.__sm_y = np.empty(3, dtype=np.float32)
        self.__sm_col = np.empty((3, 3), dtype=np.float32)
        self.__bf_x = np.empty(3, dtype=np.float32)
        self.__bf_y = np.empty(3, dtype=np.float32)
        self.__bf_col = np.empty((3, 3), dtype=np.float32)
        self.__j_x = np.empty(16, dtype=np.float32)
        self.__j_y = np.empty(16, dtype=np.float32)
        self.__j_col = np.empty((16, 3), dtype=np.float32)
        self.__wf_x = np.empty(6, dtype=np.float32)

    # ------------------------------------------------------------------
    # INFINITE PROCEDURAL REALM SYSTEM
    # ------------------------------------------------------------------

    def __get_realm(self, idx: int) -> dict[str, Any]:
        """Return the realm descriptor for integer realm index `idx` (0 .. infinity)."""
        idx = max(0, idx)
        cached = self.__realm_cache.get(idx)
        if cached is not None:
            return cached

        n_base = len(self._BASE_REALMS)
        if idx < n_base:
            base = self._BASE_REALMS[idx]
            realm = {
                'index': idx,
                'epoch': 0,
                'kind': base['kind'],
                'sky_top': _rgb32(base['sky_top']),
                'sky_bot': _rgb32(base['sky_bot']),
                'stem_dark': _rgb32(base['stem_dark']),
                'stem_light': _rgb32(base['stem_light']),
                'leaf_dark': _rgb32(base['leaf_dark']),
                'leaf_light': _rgb32(base['leaf_light']),
                'blooms': [_rgb32(c) for c in base['blooms']],
                'wind': float(base['wind']),
                'star_vis': float(base['star_vis']),
                'hue_shift': 0.0,
                'island_breakthrough': False,
                'planet_side': 1 if (idx % 2 == 0) else -1,
                'accent_hue': (idx * 0.17) % 1.0,
            }
        else:
            epoch = idx // n_base
            pos_in_epoch = idx % n_base
            if epoch not in self.__epoch_orders:
                rng = random.Random(epoch * 7919 + 1337)
                rest = list(range(1, n_base))
                rng.shuffle(rest)
                self.__epoch_orders[epoch] = [0] + rest
                self.__epoch_seeds[epoch] = rng.randint(1, 100000)

            base_idx = self.__epoch_orders[epoch][pos_in_epoch]
            base = self._BASE_REALMS[base_idx]
            rng = random.Random(self.__epoch_seeds[epoch] + pos_in_epoch * 313)

            hue_shift = rng.uniform(0.10, 0.90)
            foliage_shift = (hue_shift * 0.55 + rng.uniform(-0.12, 0.12)) % 1.0
            bloom_shift = (hue_shift + rng.uniform(0.15, 0.45)) % 1.0

            realm = {
                'index': idx,
                'epoch': epoch,
                'kind': base['kind'],
                'sky_top': _rgb32(_shift_rgb_hue(base['sky_top'], hue_shift)),
                'sky_bot': _rgb32(_shift_rgb_hue(base['sky_bot'], hue_shift)),
                'stem_dark': _rgb32(_shift_rgb_hue(base['stem_dark'], foliage_shift)),
                'stem_light': _rgb32(_shift_rgb_hue(base['stem_light'], foliage_shift)),
                'leaf_dark': _rgb32(_shift_rgb_hue(base['leaf_dark'], foliage_shift)),
                'leaf_light': _rgb32(_shift_rgb_hue(base['leaf_light'], foliage_shift)),
                'blooms': [
                    _rgb32(_shift_rgb_hue(c, bloom_shift))
                    for c in base['blooms']
                ],
                'wind': float(base['wind']) * rng.uniform(0.8, 1.25),
                'star_vis': float(base['star_vis']),
                'hue_shift': hue_shift,
                'island_breakthrough': (pos_in_epoch == 0),
                'planet_side': rng.choice([-1, 1]),
                'accent_hue': rng.random(),
            }

        # Precompute per-realm sky vertical gradient & zero-copy uniform botanical LUT views
        h = self.__h
        realm['sky_grad'] = (realm['sky_top'] + (realm['sky_bot'] - realm['sky_top']) * self.__v_frac_col)[:, np.newaxis, :].astype(np.float32)
        realm['lut_sd'] = np.broadcast_to(realm['stem_dark'], (h, 3))
        realm['lut_sl'] = np.broadcast_to(realm['stem_light'], (h, 3))
        realm['lut_ld'] = np.broadcast_to(realm['leaf_dark'], (h, 3))
        realm['lut_ll'] = np.broadcast_to(realm['leaf_light'], (h, 3))
        realm['pal'] = np.stack((
            realm['sky_top'], realm['sky_bot'],
            realm['stem_dark'], realm['stem_light'],
            realm['leaf_dark'], realm['leaf_light'],
        ), axis=0)

        # Precompute all hue-shifted realm accent colors ONCE per realm (zero per-frame allocations!)
        hs = realm['hue_shift']
        realm['neb_mat'] = np.stack((
            _rgb32(_shift_rgb_hue((195.0, 42.0, 175.0), hs)) * 0.68,
            _rgb32(_shift_rgb_hue((28.0, 178.0, 198.0), hs)) * 0.62,
            _rgb32(_shift_rgb_hue((235.0, 152.0, 52.0), hs)) * 0.72,
        ), axis=0)
        realm['ray_col'] = _rgb32(_shift_rgb_hue((255.0, 232.0, 152.0), hs * 0.6))
        realm['sun_col'] = _rgb32(_shift_rgb_hue((255.0, 236.0, 162.0), hs * 0.5))
        realm['aur_em'] = _rgb32(_shift_rgb_hue((34.0, 235.0, 162.0), hs))
        realm['aur_diff'] = _rgb32(_shift_rgb_hue((172.0, 74.0, 242.0), hs)) - realm['aur_em']
        realm['ring_col'] = _rgb32(_shift_rgb_hue((236.0, 210.0, 166.0), hs))
        realm['planet_base'] = _rgb32(_shift_rgb_hue((232.0, 152.0, 92.0), hs))
        realm['castle_rock'] = _rgb32(_shift_rgb_hue((88.0, 102.0, 128.0), hs))
        realm['castle_grass'] = _rgb32(_shift_rgb_hue((92.0, 186.0, 112.0), hs))
        realm['castle_tower'] = _rgb32(_shift_rgb_hue((238.0, 234.0, 245.0), hs))
        realm['castle_roof'] = _rgb32(_shift_rgb_hue((218.0, 96.0, 118.0), hs))
        realm['crys_aq'] = _rgb32(_shift_rgb_hue((62.0, 224.0, 238.0), hs))
        realm['crys_am'] = _rgb32(_shift_rgb_hue((162.0, 86.0, 242.0), hs))
        realm['fol_dark'] = _rgb32(_shift_rgb_hue((14.0, 66.0, 30.0), hs * 0.55))
        realm['fol_diff'] = _rgb32(_shift_rgb_hue((58.0, 158.0, 66.0), hs * 0.55)) - realm['fol_dark']
        realm['island_top'] = _rgb32(_shift_rgb_hue((62.0, 182.0, 76.0), hs * 0.55))
        realm['island_rock'] = _rgb32(_shift_rgb_hue((82.0, 58.0, 52.0), hs * 0.4))
        realm['island_root'] = _rgb32(_shift_rgb_hue((42.0, 126.0, 58.0), hs * 0.55))

        self.__realm_cache[idx] = realm
        if len(self.__realm_cache) > 16:
            min_keep = max(0, idx - 6)
            for old_k in list(self.__realm_cache.keys()):
                if old_k < min_keep:
                    del self.__realm_cache[old_k]
        return realm

    def __realm_blend_at(self, alt: float) -> tuple[dict[str, Any], dict[str, Any], float]:
        if alt <= 0.0:
            r0 = self.__get_realm(0)
            return r0, r0, 0.0
        pos = alt * self.__inv_realm_h
        idx = int(math.floor(pos))
        frac = pos - idx
        blend = _smoothstep(0.68, 1.0, frac)
        return self.__get_realm(idx), self.__get_realm(idx + 1), blend

    def __stem_center_x(self, alt: float) -> float:
        w = self.__w
        ground_env = _smoothstep(0.0, 14.0, max(0.0, alt))
        wave = (
            (w * 0.14) * math.sin(alt * 0.058 + self.__path_p1)
            + (w * 0.06) * math.sin(alt * 0.024 + self.__path_p2)
        )
        return w * 0.5 + wave * ground_env

    def __stem_center_x_vec(self, alts: np.ndarray) -> np.ndarray:
        w = self.__w
        t = np.minimum(1.0, np.maximum(0.0, alts * (1.0 / 14.0)))
        ground_env = t * t * (3.0 - 2.0 * t)
        wave = (
            (w * 0.14) * np.sin(alts * 0.058 + self.__path_p1)
            + (w * 0.06) * np.sin(alts * 0.024 + self.__path_p2)
        )
        return w * 0.5 + wave * ground_env

    # ------------------------------------------------------------------
    # SIMULATION TICK & NODE SYNC
    # ------------------------------------------------------------------

    def __sync_node_arrays(self):
        """Sync compact float32 Structure-of-Arrays for all active nodes (called only when nodes change!)."""
        nodes = self.__nodes
        n = len(nodes)
        alt = np.empty(n, dtype=np.float32)
        cx = np.empty(n, dtype=np.float32)
        side = np.empty(n, dtype=np.float32)
        llen = np.empty(n, dtype=np.float32)
        lift = np.empty(n, dtype=np.float32)
        droop = np.empty(n, dtype=np.float32)
        sway_p = np.empty(n, dtype=np.float32)
        has_ten = np.empty(n, dtype=np.bool_)
        t_dir = np.empty(n, dtype=np.float32)
        has_bl = np.empty(n, dtype=np.bool_)
        b_style = np.empty(n, dtype=np.int32)
        b_col = np.empty((n, 3), dtype=np.float32)
        b_hue = np.empty(n, dtype=np.float32)
        b_off = np.empty(n, dtype=np.float32)
        sbits = 0
        for i, nd in enumerate(nodes):
            alt[i] = nd['alt']
            cx[i] = nd['cx']
            side[i] = nd['side']
            llen[i] = nd['leaf_len']
            lift[i] = nd['leaf_lift']
            droop[i] = nd['droop']
            sway_p[i] = nd['sway_phase']
            has_ten[i] = nd['has_tendril']
            t_dir[i] = nd['tendril_dir']
            hb = nd['has_bloom']
            has_bl[i] = hb
            st = nd['bloom_style']
            b_style[i] = st
            if hb:
                sbits |= (1 << st)
            b_col[i] = nd['bloom_col']
            b_hue[i] = nd['bloom_hue']
            b_off[i] = nd['bloom_off']
        self.__style_bits = sbits
        self.__na_alt = alt
        self.__na_cx = cx
        self.__na_side = side
        self.__na_len = llen
        self.__na_lift = lift
        self.__na_droop = droop
        self.__na_sway_p = sway_p
        self.__na_has_ten = has_ten
        self.__na_t_dir = t_dir
        self.__na_has_bl = has_bl
        self.__na_b_style = b_style
        self.__na_b_col = b_col
        self.__na_b_hue = b_hue
        self.__na_b_off = b_off
        self.__na_b_sin_off = np.sin(b_off * _PI_072).astype(np.float32)
        self.__na_b_off2 = (b_off * b_off).astype(np.float32)

    def __ensure_nodes(self):
        changed = False
        step_base = 4.5 if self.__h >= 24 else 3.2
        while self.__next_node_alt <= self.__tip_alt + 2.0:
            changed = True
            alt = self.__next_node_alt
            side = self.__next_node_side
            self.__next_node_side = -side

            ra, rb, u = self.__realm_blend_at(alt)
            dominant = rb if u > 0.5 else ra
            bloom_col = random.choice(dominant['blooms']).copy()

            has_bloom = random.random() < 0.66
            has_tendril = (not has_bloom) or (random.random() < 0.45)
            bloom_style = _STYLE_FLOWER
            dk = dominant['kind']
            if dk == 'meadow' and random.random() < 0.30:
                bloom_style = _STYLE_POD
            elif dk in ('aurora', 'lanterns'):
                bloom_style = _STYLE_LANTERN_POD
            elif dk in ('space', 'crystal'):
                bloom_style = _STYLE_STAR_CRYSTAL
            elif dk == 'nebula':
                bloom_style = _STYLE_PRISMATIC
            elif dk == 'storm':
                bloom_style = _STYLE_SPARK_BLOOM

            self.__nodes.append({
                'alt': alt,
                'cx': self.__stem_center_x(alt),
                'side': side,
                'leaf_len': random.uniform(4.8, 7.6) * (self.__w / 64.0),
                'leaf_lift': random.uniform(0.7, 2.4) * (self.__h / 32.0),
                'droop': random.uniform(0.9, 1.9),
                'sway_phase': random.uniform(0.0, 2.0 * math.pi),
                'has_tendril': has_tendril,
                'tendril_dir': -side if random.random() < 0.55 else side,
                'has_bloom': has_bloom,
                'bloom_style': bloom_style,
                'bloom_col': bloom_col,
                'bloom_hue': random.random(),
                'bloom_off': random.uniform(0.55, 0.92),
            })
            self.__next_node_alt += step_base * random.uniform(0.82, 1.22)

        prune_alt = self.__cam_alt - 14.0
        if self.__nodes and self.__nodes[0]['alt'] < prune_alt:
            changed = True
            self.__nodes = [n for n in self.__nodes if n['alt'] >= prune_alt]

        if changed:
            self.__sync_node_arrays()

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        self.__tip_alt += self.__climb_speed * dt
        target_cam = self.__tip_alt - self.__h * self.__tip_screen_frac
        if target_cam > self.__cam_alt:
            self.__cam_alt += (target_cam - self.__cam_alt) * min(1.0, dt * 3.8)

        self.__ensure_nodes()

        cam_mid_alt = self.__cam_alt + self.__h * 0.52
        ra, rb, blend_u = self.__realm_blend_at(cam_mid_alt)
        wind = ra['wind'] * (1.0 - blend_u) + rb['wind'] * blend_u

        ka = ra['kind']
        kb = rb['kind']
        rw: dict[str, float] = {ka: 1.0} if ka == kb else {ka: 1.0 - blend_u, kb: blend_u}

        self.__update_ambients(dt, ra, rb, blend_u, wind, rw)

        # --- RENDER PIPELINE (sky overwrites entire inner float32 canvas & builds botanical LUT) ---
        self.__q_n = 0
        self.__q_checked = True
        self.__render_sky()
        self.__render_far_realms(ra, rb, blend_u, rw)
        self.__render_midground(ra, rb, rw)
        self.__render_beanstalk(wind)
        self.__render_foreground(rw)

        c_in = self.__canvas_in
        np.maximum(c_in, 0.0, out=c_in)
        np.minimum(c_in, 255.0, out=c_in)
        self._led_frame_player.play_frame(c_in.astype(np.uint8))

    def __rebuild_lightning_geometry(self):
        xs_l: list[float] = []
        ys_l: list[float] = []
        cols_l: list[tuple[float, float, float]] = []
        for bolt, scale_b in ((self.__lightning_pts, 1.0), (self.__lightning_fork, 0.65)):
            c_core = (225.0 * scale_b, 244.0 * scale_b, 255.0 * scale_b)
            c_glow = (65.0 * scale_b, 120.0 * scale_b, 190.0 * scale_b)
            for i in range(len(bolt) - 1):
                x0, y0 = bolt[i]
                x1, y1 = bolt[i + 1]
                steps = max(3, int(math.hypot(x1 - x0, y1 - y0) * 1.5))
                inv_s = 1.0 / float(steps)
                dx = x1 - x0
                dy = y1 - y0
                for s in range(steps + 1):
                    f = s * inv_s
                    lx = x0 + dx * f
                    ly = y0 + dy * f
                    xs_l.append(lx); ys_l.append(ly); cols_l.append(c_core)
                    xs_l.append(lx - 1.0); ys_l.append(ly); cols_l.append(c_glow)
                    xs_l.append(lx + 1.0); ys_l.append(ly); cols_l.append(c_glow)
        self.__lightning_xs = np.array(xs_l, dtype=np.float32)
        self.__lightning_ys = np.array(ys_l, dtype=np.float32)
        self.__lightning_cols = np.array(cols_l, dtype=np.float32) if cols_l else np.empty((0, 3), dtype=np.float32)

    def __update_ambients(self, dt: float, ra: dict[str, Any], rb: dict[str, Any],
                          u: float, wind: float, rw: dict[str, float]):
        w, h = self.__w, self.__h
        fw, fh = float(w), float(h)
        dy_climb = self.__climb_speed * dt

        self.__star_y = (self.__star_y + dy_climb * self.__star_depth) % fh

        for cl in self.__clouds:
            cl['x'] += (cl['vx'] + wind * 0.8) * dt
            cl['y'] += dy_climb * cl['depth']
            if cl['x'] > w + cl['rx'] + 4:
                cl['x'] = -cl['rx'] - 2
            elif cl['x'] < -cl['rx'] - 4:
                cl['x'] = w + cl['rx'] + 2
            if cl['y'] > h + cl['ry'] + 3:
                cl['y'] = -cl['ry'] - 2
                cl['x'] = random.uniform(-4.0, fw + 4.0)

        self.__lan_y += (self.__lan_vy + dy_climb * self.__lan_depth) * dt
        lan_y = self.__lan_y
        lan_x = self.__lan_x
        oob_lan = ((lan_y > h + 3) | (lan_y < -3)).nonzero()[0]
        for i in oob_lan:
            if lan_y[i] > h + 3:
                lan_y[i] = -2.0
                lan_x[i] = random.uniform(2.0, float(w - 2))
            elif lan_y[i] < -3:
                lan_y[i] = float(h + 2)
                lan_x[i] = random.uniform(2.0, float(w - 2))

        storm_w = rw.get('storm', 0.0)
        ember_w = rw.get('ember', 0.0)
        lan_w = rw.get('lanterns', 0.0)
        if storm_w > 0.35:
            self.__mote_x -= 12.0 * dt
            self.__mote_y += (28.0 + dy_climb) * dt
        elif ember_w > 0.35:
            self.__mote_x += (self.__mote_vx + np.sin(self.__time * 2.5 + self.__mote_phase) * 2.2) * dt
            self.__mote_y += (-8.5 + dy_climb * 0.5) * dt
        elif lan_w > 0.35:
            self.__mote_x += (-2.8 + np.sin(self.__time * 2.1 + self.__mote_phase) * 1.4) * dt
            self.__mote_y += (3.2 + dy_climb * 0.65) * dt
        else:
            self.__mote_x += (self.__mote_vx + wind * 0.6) * dt
            self.__mote_y += (self.__mote_vy + dy_climb * self.__mote_climb_scale) * dt
        self.__mote_x %= fw
        self.__mote_y %= fh

        # Storm lightning bolt with branching fork
        self.__lightning_alpha = max(0.0, self.__lightning_alpha - dt * 3.2)
        if storm_w > 0.25:
            self.__next_lightning -= dt
            if self.__next_lightning <= 0.0:
                self.__next_lightning = random.uniform(1.4, 3.6)
                self.__lightning_alpha = 1.0
                side = random.choice([-1, 1])
                bx = w * (0.17 if side < 0 else 0.83) + random.uniform(-4.0, 4.0)
                by = 0.0
                pts: list[tuple[float, float]] = [(bx, by)]
                while by < h * 0.85:
                    by += random.uniform(2.5, 4.6)
                    bx += random.uniform(-2.6, 2.6)
                    pts.append((bx, by))
                self.__lightning_pts = pts
                if len(pts) >= 4:
                    fx, fy = pts[len(pts) // 2]
                    f_dir = -side
                    fork: list[tuple[float, float]] = [(fx, fy)]
                    for _ in range(3):
                        fx += f_dir * random.uniform(1.8, 3.2)
                        fy += random.uniform(2.0, 3.5)
                        fork.append((fx, fy))
                    self.__lightning_fork = fork
                else:
                    self.__lightning_fork = []
                self.__rebuild_lightning_geometry()

        # Shooting star / comet in star-rich realms
        star_vis = ra['star_vis'] * (1.0 - u) + rb['star_vis'] * u
        if self.__comet is not None:
            cm = self.__comet
            cm['age'] += dt
            cm['x'] += cm['vx'] * dt
            cm['y'] += cm['vy'] * dt
            if cm['age'] >= cm['life']:
                self.__comet = None
                self.__next_comet = random.uniform(3.5, 7.5)
        elif star_vis > 0.55:
            self.__next_comet -= dt
            if self.__next_comet <= 0.0:
                d = random.choice([-1.0, 1.0])
                self.__comet = {
                    'x': random.uniform(w * 0.15, w * 0.85),
                    'y': random.uniform(1.0, h * 0.45),
                    'vx': d * random.uniform(18.0, 28.0),
                    'vy': random.uniform(5.0, 11.0),
                    'age': 0.0,
                    'life': random.uniform(0.55, 0.90),
                }

        bf = self.__butterfly
        bf['phase'] += dt * 11.0
        bf['x'] += bf['vx'] * dt
        bf['alt'] += math.sin(bf['phase'] * 0.4) * 1.4 * dt
        if bf['x'] < 4.0 or bf['x'] > w - 4.0:
            bf['vx'] = -bf['vx']

    # ------------------------------------------------------------------
    # DEFERRED ADDITIVE QUEUE HELPERS
    # ------------------------------------------------------------------

    def __queue_add(self, xs: np.ndarray, ys: np.ndarray, cols: np.ndarray, in_bounds: bool = False):
        n = xs.size
        if n == 0:
            return
        if not in_bounds:
            self.__q_checked = False
        q_n = self.__q_n
        end = q_n + n
        if end > self.__q_x.size:
            new_cap = end * 2
            nx = np.empty(new_cap, dtype=np.float32); nx[:q_n] = self.__q_x[:q_n]
            ny = np.empty(new_cap, dtype=np.float32); ny[:q_n] = self.__q_y[:q_n]
            nc = np.empty((new_cap, 3), dtype=np.float32); nc[:q_n] = self.__q_col[:q_n]
            self.__q_x = nx; self.__q_y = ny; self.__q_col = nc
        self.__q_x[q_n:end] = xs
        self.__q_y[q_n:end] = ys
        self.__q_col[q_n:end] = cols
        self.__q_n = end

    def __flush_add(self):
        n = self.__q_n
        if n > 0:
            checked = self.__q_checked
            self.__q_n = 0
            self.__q_checked = True
            self.__add_subpixels_vec(self.__q_x[:n], self.__q_y[:n], self.__q_col[:n], checked=checked)

    # ------------------------------------------------------------------
    # RENDER PASSES
    # ------------------------------------------------------------------

    def __render_sky(self):
        cam_alt = self.__cam_alt
        inv_rh = self.__inv_realm_h
        alt_bot = cam_alt
        alt_top = cam_alt + (self.__h - 1)
        idx_bot = 0 if alt_bot <= 0.0 else int(math.floor(alt_bot * inv_rh))
        idx_top = 0 if alt_top <= 0.0 else int(math.floor(alt_top * inv_rh))

        if idx_bot == idx_top:
            ra = self.__get_realm(idx_bot)
            # Fast path: entire screen strictly inside a single realm (no transition active!)
            if alt_top <= 0.0 or (alt_top * inv_rh - idx_bot) <= 0.68:
                self.__lut_sd = ra['lut_sd']
                self.__lut_sl = ra['lut_sl']
                self.__lut_ld = ra['lut_ld']
                self.__lut_ll = ra['lut_ll']
                if self.__lightning_alpha > 0.05:
                    flash = (self.__lightning_alpha ** 1.8) * 52.0
                    self.__canvas_in[:] = ra['sky_grad'] + _FLASH_RGB * flash
                else:
                    self.__canvas_in[:] = ra['sky_grad']
                return

            rb = self.__get_realm(idx_bot + 1)
            row_alts = cam_alt + self.__row_alt_offs
            pos = np.maximum(0.0, row_alts) * inv_rh
            frac = pos - idx_bot
            t = np.minimum(1.0, np.maximum(0.0, (frac - 0.68) * (1.0 / 0.32)))
            u = (t * t * (3.0 - 2.0 * t))[:, np.newaxis, np.newaxis]
            pa = ra['pal']
            pb = rb['pal']
            bl = pa[np.newaxis, :, :] + (pb - pa)[np.newaxis, :, :] * u
            sky = (bl[:, 0] + (bl[:, 1] - bl[:, 0]) * self.__v_frac_col)[:, np.newaxis, :]
            self.__lut_sd = bl[:, 2]
            self.__lut_sl = bl[:, 3]
            self.__lut_ld = bl[:, 4]
            self.__lut_ll = bl[:, 5]
        else:
            row_alts = cam_alt + self.__row_alt_offs
            n_r = idx_top - idx_bot + 2
            if n_r > self.__pal_buf.shape[0]:
                self.__pal_buf = np.empty((n_r + 2, 6, 3), dtype=np.float32)
            pbuf = self.__pal_buf
            for k in range(n_r):
                pbuf[k] = self.__get_realm(idx_bot + k)['pal']
            pos = np.maximum(0.0, row_alts) * inv_rh
            idx_f = np.floor(pos)
            frac = pos - idx_f
            t = np.minimum(1.0, np.maximum(0.0, (frac - 0.68) * (1.0 / 0.32)))
            u = (t * t * (3.0 - 2.0 * t))[:, np.newaxis, np.newaxis]
            loc = idx_f.astype(np.intp) - idx_bot
            p_a = pbuf[loc]
            # Single fused (h, 6, 3) blend computes sky_top, sky_bot, sd, sl, ld, ll at once!
            bl = p_a + (pbuf[loc + 1] - p_a) * u
            sky = (bl[:, 0] + (bl[:, 1] - bl[:, 0]) * self.__v_frac_col)[:, np.newaxis, :]
            self.__lut_sd = bl[:, 2]
            self.__lut_sl = bl[:, 3]
            self.__lut_ld = bl[:, 4]
            self.__lut_ll = bl[:, 5]

        if self.__lightning_alpha > 0.05:
            flash = (self.__lightning_alpha ** 1.8) * 52.0
            self.__canvas_in[:] = sky + _FLASH_RGB * flash
        else:
            self.__canvas_in[:] = sky

    def __render_far_realms(self, ra: dict[str, Any], rb: dict[str, Any], u: float, rw: dict[str, float]):
        w, h = self.__w, self.__h
        now = self.__time
        c_in = self.__canvas_in

        # 1. Cosmic Nebula swirling volumetric clouds (float32 + 1D ny + NEON-friendly sqrt!)
        neb_w = rw.get('nebula', 0.0)
        if neb_w > 0.02:
            dom = rb if rb['kind'] == 'nebula' else ra
            ny = self.__ny_1d - self.__cam_alt * 0.045
            ny_t1 = (ny * 3.8 + np.sin(ny * 4.5 - now * 0.25) * 1.3)[:, np.newaxis]
            f1 = np.sin(self.__neb_nx54 + ny_t1)
            f2 = np.cos(self.__neb_nx82 + (now * 0.20 - ny * 6.4)[:, np.newaxis])
            f3 = np.sin(self.__neb_nx11 + (ny * 11.0)[:, np.newaxis] + f1 * 1.6)
            c1 = np.maximum(0.0, (f1 * 0.55 + f2 * 0.45 + 0.15) * 0.85)
            c2 = np.maximum(0.0, (f3 * 0.6 - f1 * 0.4 + 0.10) * 0.85)
            cloud1 = c1 * np.sqrt(c1)
            s2 = np.sqrt(c2)
            cloud2 = c2 * s2 * np.sqrt(s2)

            mat = dom['neb_mat'] * neb_w
            c_in += cloud1[:, :, np.newaxis] * mat[0] + cloud2[:, :, np.newaxis] * mat[1] + (cloud1 * cloud2)[:, :, np.newaxis] * mat[2]

        # 2. Starfield & shooting comets (queued into deferred additive batch!)
        star_vis = ra['star_vis'] * (1.0 - u) + rb['star_vis'] * u
        if star_vis > 0.03:
            tw = 0.58 + 0.42 * np.sin(now * self.__star_speed + self.__star_phase)
            s_cols = self.__star_col * (self.__star_base_b * tw * star_vis)[:, np.newaxis]
            self.__queue_add(self.__star_x, self.__star_y, s_cols, in_bounds=True)
            cm = self.__comet
            if cm is not None:
                fade = math.sin((cm['age'] / cm['life']) * _PI) * star_vis
                spd = math.hypot(cm['vx'], cm['vy'])
                if spd > 0.1 and fade > 0.02:
                    ux, uy = cm['vx'] / spd, cm['vy'] / spd
                    self.__queue_add(
                        cm['x'] - ux * _COMET_DIST,
                        cm['y'] - uy * _COMET_DIST,
                        (_COMET_FALLOFF * fade)[:, np.newaxis] * _COMET_RGB,
                    )

        # 3. Diagonal golden sunbeams & soft morning sun halo in Meadow & Forest Canopy
        meadow_w = rw.get('meadow', 0.0)
        sun_w = meadow_w * 0.75 + rw.get('canopy', 0.0)
        if sun_w > 0.02:
            dom = ra if ra['kind'] in ('meadow', 'canopy') else rb
            bc = self.__beam_base - now * 0.22
            raw = np.maximum(0.0, np.sin(bc) * 0.6 + np.sin(bc * 2.1 + 1.0) * 0.4)
            shafts = (raw * raw) * np.sqrt(raw) * self.__sun_vert
            c_in += shafts[:, :, np.newaxis] * (dom['ray_col'] * sun_w)

        if meadow_w > 0.05 and self.__sun_mask_bb.size > 0:
            dom = ra if ra['kind'] == 'meadow' else rb
            sy0, sy1, sx0, sx1 = self.__sun_bb
            c_in[sy0:sy1, sx0:sx1] += self.__sun_mask_bb * (dom['sun_col'] * meadow_w)

        # 4. Aurora Stratosphere: glowing planetary limb below + flowing northern lights (1D nx ops!)
        aur_w = rw.get('aurora', 0.0)
        if aur_w > 0.02:
            dom = rb if rb['kind'] == 'aurora' else ra
            c1 = 0.36 + 0.16 * np.sin(self.__aur_nx58 + now * 0.36)
            c2 = 0.56 + 0.14 * np.sin(self.__aur_nx84 + (1.5 - now * 0.28))
            rays1 = np.maximum(0.0, 0.45 + 0.55 * np.sin(self.__aur_rays1_base + now * 0.9))
            rays2 = np.maximum(0.0, 0.42 + 0.58 * np.sin(self.__aur_nx28 - now * 1.1))
            d1 = (self.__ny_col - c1[np.newaxis, :]) * (1.0 / 0.22)
            d2 = (self.__ny_col - c2[np.newaxis, :]) * (1.0 / 0.18)
            env = np.minimum(
                1.35,
                np.exp(-(d1 * d1)) * rays1[np.newaxis, :]
                + np.exp(-(d2 * d2)) * (rays2 * 0.68)[np.newaxis, :],
            ) * (aur_w * 0.68)
            au_col = (dom['aur_em'] + dom['aur_diff'] * self.__aur_mix)[:, np.newaxis, :]
            c_in += env[:, :, np.newaxis] * au_col

            if self.__limb_y0 < h:
                c_in[self.__limb_y0:] += self.__limb_rgb * aur_w

        # 5. Outer Space: dramatic banded Ringed Gas Giant + crescent moon (bounding-box sliced!)
        space_w = rw.get('space', 0.0)
        if space_w > 0.02:
            self.__flush_add()
            dom = rb if rb['kind'] == 'space' else ra
            realm_start_alt = dom['index'] * self.__realm_h
            rel_progress = (self.__cam_alt + h * 0.5 - realm_start_alt) * self.__inv_realm_h
            p_side = dom['planet_side']
            px = w * (0.80 if p_side > 0 else 0.20)
            py = h * (0.24 + (rel_progress - 0.15) * 0.72)
            pr = max(2.8, min(w, h) * 0.165)
            ring_sigma = max(0.8, pr * 0.28)
            max_r = pr * 1.72 + 3.8 * ring_sigma
            pad_x = max(pr + 1.0, max_r * 1.08)
            pad_y = max(pr + 1.0, max_r * 0.68)
            x0 = max(0, int(math.floor(px - pad_x)))
            x1 = min(w, int(math.ceil(px + pad_x)) + 1)
            y0 = max(0, int(math.floor(py - pad_y)))
            y1 = min(h, int(math.ceil(py + pad_y)) + 1)
            if x0 < x1 and y0 < y1:
                dx = self.__xs_1d[x0:x1][np.newaxis, :] - px
                dy = self.__ys_1d[y0:y1][:, np.newaxis] - py
                dist = np.sqrt(dx * dx + dy * dy)

                ang = 0.34 * p_side
                ca = math.cos(ang)
                sa = math.sin(ang)
                rx = dx * ca + dy * sa
                ry = (-dx * sa + dy * ca) * 3.1
                r_ell = np.sqrt(rx * rx + ry * ry)
                in_ring = np.exp(-((r_ell - pr * 1.72) * (1.0 / ring_sigma)) ** 2)
                ring_col = dom['ring_col']
                sub = c_in[y0:y1, x0:x1]

                back_ring = in_ring * (ry < 0.0) * (dist > pr * 0.92)
                sub += back_ring[:, :, np.newaxis] * (ring_col * (space_w * 0.85))

                in_disk = np.minimum(1.0, np.maximum(0.0, (pr + 0.55) - dist)) * space_w
                if float(in_disk.max()) > 0.01:
                    inv_pr = 1.0 / max(1.0, pr)
                    lit = np.minimum(1.0, np.maximum(0.08, 0.34 - dx * (inv_pr * 0.48) - dy * (inv_pr * 0.42)))
                    bands = 0.82 + 0.18 * np.sin(dy * 1.4 + dx * 0.28)
                    p_rgb = (lit * bands)[:, :, np.newaxis] * dom['planet_base']
                    sub += (p_rgb - sub) * in_disk[:, :, np.newaxis]

                front_ring = in_ring * (ry >= -0.3)
                sub += front_ring[:, :, np.newaxis] * (ring_col * (space_w * 0.92))

            mx = w * (0.16 if p_side > 0 else 0.84)
            my = h * (0.72 - (rel_progress - 0.15) * 0.45)
            mr = max(1.5, min(w, h) * 0.075)
            mpad = mr + 1.0
            mx0 = max(0, int(math.floor(mx - mpad)))
            mx1 = min(w, int(math.ceil(mx + mpad)) + 1)
            my0 = max(0, int(math.floor(my - mpad)))
            my1 = min(h, int(math.ceil(my + mpad)) + 1)
            if mx0 < mx1 and my0 < my1:
                mdx = self.__xs_1d[mx0:mx1][np.newaxis, :] - mx
                mdy = self.__ys_1d[my0:my1][:, np.newaxis] - my
                mdist = np.sqrt(mdx * mdx + mdy * mdy)
                mdisk = np.minimum(1.0, np.maximum(0.0, (mr + 0.5) - mdist))
                sdist = np.sqrt((mdx - mr * 0.65) ** 2 + (mdy + mr * 0.1) ** 2)
                cres = mdisk * np.minimum(1.0, np.maximum(0.08, (sdist - mr * 0.82) * (1.0 / 0.75)))
                c_in[my0:my1, mx0:mx1] += cres[:, :, np.newaxis] * (_MOON_RGB * space_w)

        # 6. Cloud Kingdom: faint precomputed rainbow arc + floating sky-island castle with waterfall!
        cloud_w = rw.get('clouds', 0.0)
        if cloud_w > 0.04:
            self.__flush_add()
            dom = rb if rb['kind'] == 'clouds' else ra
            if self.__rb_flat_idx.size > 0:
                self.__canvas_flat[self.__rb_flat_idx] += self.__rb_rgb * cloud_w

            realm_start_alt = dom['index'] * self.__realm_h
            rel_p = (self.__cam_alt + h * 0.5 - realm_start_alt) * self.__inv_realm_h
            ix = w * (0.80 if dom['planet_side'] > 0 else 0.20)
            iy = h * (0.28 + (rel_p - 0.25) * 0.82)
            self.__draw_floating_castle(ix, iy, cloud_w, dom)

        # 7. Storm Realm: crisp jagged branching lightning bolts!
        if self.__lightning_alpha > 0.08 and self.__lightning_xs.size > 0:
            self.__queue_add(self.__lightning_xs, self.__lightning_ys, self.__lightning_cols * self.__lightning_alpha)

        # 8. Crystal Grotto: faceted glowing crystal clusters jutting diagonally from canyon walls!
        crys_w = rw.get('crystal', 0.0)
        if crys_w > 0.02:
            dom = rb if rb['kind'] == 'crystal' else ra
            spire_ys = ((self.__crys_sp_base + self.__cam_alt * 0.45) % (h + 10.0)) - 5.0
            nb = self.__crys_n_body
            y_buf = self.__crys_y_buf
            col_buf = self.__crys_col_buf

            y_buf[:nb] = spire_ys[self.__crys_sp] + self.__crys_dy
            gl_w = (self.__crys_gl * crys_w)[:, np.newaxis]
            col_buf[:nb] = np.where(self.__crys_is_right[:, np.newaxis], dom['crys_aq'], dom['crys_am']) * gl_w

            y_buf[nb:] = spire_ys[self.__crys_tip_sp] + self.__crys_tip_dy
            sparkle = ((0.55 + 0.45 * np.sin(now * 3.8 + self.__crys_tip_phase)) * crys_w)[:, np.newaxis]
            col_buf[nb:] = sparkle * _CRYS_TIP_RGB
            self.__queue_add(self.__crys_all_px, y_buf, col_buf)

        # 9. Ember Sky: glowing molten horizon glow (1D x sin + bottom rows slice!)
        emb_w = rw.get('ember', 0.0)
        if emb_w > 0.02 and self.__ember_y0 < h:
            wave_x = 0.72 + 0.28 * np.sin(self.__ember_x_phase + now * 1.8)
            glow = self.__ember_y * wave_x[np.newaxis, :]
            c_in[self.__ember_y0:] += glow[:, :, np.newaxis] * (_EMBER_RGB * emb_w)

        # 10. Nebula Celestial Jellyfish gliding lazily across the void!
        if neb_w > 0.15 and w >= 40:
            jx = (w * 0.18 + now * 1.4) % float(w + 12) - 6.0
            jy = h * 0.36 + math.sin(now * 1.3) * 3.0
            pulse = 0.72 + 0.28 * math.sin(now * 3.2)
            j_a = neb_w * 0.80 * pulse

            wiggle = np.sin(now * 4.5 + _JELLY_TENT_SEG * 0.9 + _JELLY_TENT_TX) * 0.6
            jx_all = self.__j_x
            jy_all = self.__j_y
            jc_all = self.__j_col
            jx_all[:4] = jx + _JELLY_BELL_OX
            jy_all[:4] = jy + _JELLY_BELL_DY
            jc_all[:4] = _JELLY_BELL_RGB * j_a
            jx_all[4:] = jx + _JELLY_TENT_TX + wiggle
            jy_all[4:] = jy + _JELLY_TENT_DY
            jc_all[4:] = (_JELLY_TENT_FADE * j_a)[:, np.newaxis] * _JELLY_TENT_RGB
            self.__queue_add(jx_all, jy_all, jc_all)

        # Flush before opaque/alpha midground elements only when any such element is active!
        if (
            self.__q_n > 0
            and (
                (h - 1) + self.__cam_alt < h + 6
                or ra['island_breakthrough'] or rb['island_breakthrough']
                or rw.get('canopy', 0.0) > 0.03
                or (rw.get('clouds', 0.0) + rw.get('storm', 0.0) + meadow_w * 0.22) > 0.03
            )
        ):
            self.__flush_add()

    def __draw_floating_castle(self, cx: float, cy: float, alpha: float, dom: dict[str, Any]):
        w, h = self.__w, self.__h
        if cy < -8 or cy > h + 8:
            return
        scale = 1.0 if w >= 48 else 0.65
        rock = dom['castle_rock'] * (alpha * 0.85)
        grass = dom['castle_grass'] * (alpha * 0.85)
        tower = dom['castle_tower'] * (alpha * 0.9)
        roof = dom['castle_roof'] * (alpha * 0.9)
        c_in = self.__canvas_in

        inv_85 = 1.0 - alpha * 0.85
        for oy in range(0, 3):
            py = int(round(cy + oy))
            if py < 0 or py >= h:
                continue
            half_w = int(round((4.0 - oy * 1.3) * scale))
            x0 = max(0, int(round(cx - half_w)))
            x1 = min(w, int(round(cx + half_w)) + 1)
            if x0 < x1:
                c_in[py, x0:x1] = c_in[py, x0:x1] * inv_85 + (grass if oy == 0 else rock)

        inv_90 = 1.0 - alpha * 0.9
        for tx_off, th in ((-2, 3), (0, 4), (2, 2)):
            px = int(round(cx + tx_off * scale))
            if px < 0 or px >= w:
                continue
            for ty in range(1, th + 1):
                py = int(round(cy - ty))
                if 0 <= py < h:
                    c_in[py, px] = c_in[py, px] * inv_90 + (roof if ty == th else tower)

        wx, wy = int(round(cx)), int(round(cy - 2))
        if 0 <= wx < w and 0 <= wy < h:
            c_in[wy, wx] = _CASTLE_WIN_RGB * alpha

        self.__wf_x[:] = cx - 2.6 * scale
        sh = 0.55 + 0.45 * np.sin(self.__time * 7.0 - _WF_WY * 1.4)
        fade = (_WF_FADE * sh * alpha)[:, np.newaxis]
        self.__queue_add(self.__wf_x, cy + _WF_WY, fade * _CASTLE_WATER_RGB)

    def __render_midground(self, ra: dict[str, Any], rb: dict[str, Any], rw: dict[str, float]):
        w, h = self.__w, self.__h
        now = self.__time
        c_in = self.__canvas_in

        # 1. Ground Meadow, Cozy Cottage, Wildflowers & Rich Soil Cross-Section (around alt = 0)
        ground_screen_y = (h - 1) - (0.0 - self.__cam_alt)
        if ground_screen_y < h + 6:
            gy_i = int(round(ground_screen_y))

            hy1 = min(h, max(0, gy_i))
            if hy1 > 0:
                hy0_arr = np.maximum(0, np.rint(ground_screen_y - self.__hill_h).astype(np.intp))
                hy_min = int(hy0_arr.min())
                if hy_min < hy1:
                    hill_mask = self.__ys_1d[hy_min:hy1, np.newaxis] >= hy0_arr[np.newaxis, :]
                    c_in[hy_min:hy1][hill_mask] = _HILL_RGB

            cot_x = max(3, int(round(w * 0.17)))
            cot_y = gy_i
            if -6 < cot_y < h + 5:
                cw = 5 if w >= 48 else 3
                wx0, wx1 = max(0, cot_x), min(w, cot_x + cw)
                wy0, wy1 = max(0, cot_y - 3), min(h, cot_y)
                if wx0 < wx1 and wy0 < wy1:
                    c_in[wy0:wy1, wx0:wx1] = _COT_WALL_RGB
                win_x, win_y = cot_x + cw // 2, cot_y - 2
                if 0 <= win_x < w and 0 <= win_y < h:
                    c_in[win_y, win_x] = _COT_WIN_RGB
                ry1 = cot_y - 4
                if 0 <= ry1 < h:
                    rx0, rx1 = max(0, cot_x - 1), min(w, cot_x + cw + 1)
                    if rx0 < rx1:
                        c_in[ry1, rx0:rx1] = _COT_ROOF1_RGB
                ry2 = cot_y - 5
                if 0 <= ry2 < h:
                    rx0, rx1 = max(0, cot_x + 1), min(w, cot_x + cw - 1)
                    if rx0 < rx1:
                        c_in[ry2, rx0:rx1] = _COT_ROOF2_RGB
                sm_x = self.__sm_x
                sm_y = self.__sm_y
                sm_col = self.__sm_col
                for p_i in range(3):
                    age = (now * 0.7 + p_i * 0.33) % 1.0
                    sm_x[p_i] = cot_x + cw - 1 + age * 2.5 + math.sin(now * 2.0 + p_i) * 0.5
                    sm_y[p_i] = cot_y - 5.5 - age * 5.0
                    sm_col[p_i] = _SMOKE_RGB * ((1.0 - age) * 0.48)
                self.__queue_add(sm_x, sm_y, sm_col)

            if w >= 48:
                tx = int(round(w * 0.80))
                if 0 <= tx < w:
                    ty0, ty1 = max(0, gy_i - 2), min(h, gy_i)
                    if ty0 < ty1:
                        c_in[ty0:ty1, tx] = _OAK_TRUNK_RGB
                for oy in range(-4, -1):
                    py = gy_i + oy
                    if py < 0 or py >= h:
                        continue
                    if oy == -4:
                        ox0, ox1 = max(0, tx - 1), min(w, tx + 2)
                        c_in[py, ox0:ox1] = _OAK_LIGHT_RGB
                    else:
                        span = 1 if oy == -2 else 2
                        ox0, ox1 = max(0, tx - span), min(w, tx + span + 1)
                        c_in[py, ox0:ox1] = _OAK_DARK_RGB

            if 0 <= gy_i < h:
                c_in[gy_i] = self.__grass_top_row
            if 0 <= gy_i + 1 < h:
                c_in[gy_i + 1] = _GRASS_DEEP_RGB
            soil_y0 = max(0, gy_i + 2)
            if soil_y0 < h:
                c_in[soil_y0:h] = self.__soil_grid[soil_y0:h]

            if 0 <= gy_i - 1 < h and self.__flower_xs.size > 0:
                c_in[gy_i - 1, self.__flower_xs] = self.__flower_cols

        # 2. Rugged Floating Sky-Island Breakthrough Crust at the start of every new procedural epoch!
        seen_island = False
        for r_check in (ra, rb):
            if r_check['island_breakthrough'] and not seen_island:
                seen_island = True
                island_alt = r_check['index'] * self.__realm_h + 2.0
                iy = (h - 1) - (island_alt - self.__cam_alt)
                if -7.0 <= iy <= h + 7.0:
                    top_col = r_check['island_top']
                    rock_col = r_check['island_rock']
                    root_col = r_check['island_root']
                    cx_island = self.__stem_center_x(island_alt)
                    half_span = max(1.0, w * 0.34)
                    ix0 = max(0, int(math.floor(cx_island - half_span)))
                    ix1 = min(w, int(math.ceil(cx_island + half_span)) + 1)
                    if ix0 < ix1:
                        xs_slice = self.__xs_1d[ix0:ix1]
                        dx = np.abs(xs_slice - cx_island) * (1.0 / half_span)
                        in_span = dx < 1.0
                        if in_span.any():
                            cos_v = np.maximum(0.0, np.cos(np.minimum(dx, 1.0) * _HALF_PI))
                            thick = np.where(
                                in_span,
                                np.maximum(1.0, 5.2 * (cos_v ** 1.3) * self.__island_crag[ix0:ix1]),
                                -1.0,
                            )
                            max_oy = int(thick.max())
                            for oy in range(max_oy + 1):
                                py = int(round(iy + oy))
                                if 0 <= py < h:
                                    mask = thick >= oy
                                    if oy == 0:
                                        c_in[py, ix0:ix1][mask] = top_col
                                    else:
                                        c_in[py, ix0:ix1][mask] = rock_col * max(0.35, 1.0 - oy * 0.14)
                            first_x = ((ix0 + 4) // 5) * 5
                            for x in range(first_x, ix1, 5):
                                idx_x = x - ix0
                                if dx[idx_x] < 0.78:
                                    t_val = float(thick[idx_x])
                                    vine_len = 2 + (x % 3)
                                    for vy in range(1, vine_len + 1):
                                        py = int(round(iy + t_val + vy))
                                        if 0 <= py < h:
                                            c_in[py, x] = root_col * (1.0 - vy * 0.2)

        # 3. Canopy framing leafy tree boughs (precomputed 4-phase quarter-pixel sprites!)
        can_w = rw.get('canopy', 0.0)
        if can_w > 0.03:
            dom = rb if rb['kind'] == 'canopy' else ra
            fol_dark = dom['fol_dark']
            fol_diff = dom['fol_diff']
            scroll = self.__cam_alt * 0.65
            can_scale = can_w * 0.88
            h_wrap = h + 12.0
            for b_i, bs in enumerate(self.__bough_sprites):
                by = ((b_i * 7.2 + scroll) % h_wrap) - 6.0
                by_q = int(round(by * 4.0))
                iy = by_q >> 2
                qy = by_q & 3
                gy0 = iy + bs['oy0']
                y0 = 0 if gy0 < 0 else gy0
                y1 = gy0 + bs['sh']
                if y1 > h:
                    y1 = h
                if y0 >= y1:
                    continue
                sy0 = y0 - gy0
                sy1 = y1 - gy0
                sub = c_in[y0:y1, bs['x0']:bs['x1']]
                col = fol_dark + fol_diff * bs['lits'][qy][sy0:sy1]
                sub += (col - sub) * (bs['blobs'][qy][sy0:sy1] * can_scale)

        # 4. Background & Midground Drifting Clouds (precomputed 4x4 quarter-pixel sprites!)
        cloud_w = rw.get('clouds', 0.0)
        storm_w = rw.get('storm', 0.0)
        total_cw = min(1.0, cloud_w + storm_w + rw.get('meadow', 0.0) * 0.22)
        if total_cw > 0.03:
            self.__render_cloud_layer(foreground=False, cloud_w=cloud_w, storm_w=storm_w, alpha_scale=total_cw)

        # 5 & 6. Queue background lanterns & motes, then flush ALL pre-beanstalk additives in 1 batch!
        self.__queue_lanterns_and_motes(foreground=False, rw=rw)
        self.__flush_add()

    def __render_cloud_layer(self, foreground: bool, cloud_w: float, storm_w: float, alpha_scale: float):
        w, h = self.__w, self.__h
        is_storm = storm_w > cloud_w
        if is_storm:
            c_bot = _STORM_BOT_RGB
            c_diff = (_STORM_TOP_BASE_RGB + self.__lightning_alpha * 88.0) - c_bot
        else:
            c_bot = _CLOUD_BOT_RGB
            c_diff = _CLOUD_DIFF_RGB

        a_mult = alpha_scale * (0.44 if foreground else 0.76)
        c_in = self.__canvas_in

        for cl in self.__clouds:
            if cl['foreground'] != foreground:
                continue
            cx_q = int(round(cl['x'] * 4.0))
            ix = cx_q >> 2
            gx0 = ix + cl['ox0']
            x0 = 0 if gx0 < 0 else gx0
            x1 = gx0 + cl['sw']
            if x1 > w:
                x1 = w
            if x0 >= x1:
                continue

            cy_q = int(round(cl['y'] * 4.0))
            iy = cy_q >> 2
            gy0 = iy + cl['oy0']
            y0 = 0 if gy0 < 0 else gy0
            y1 = gy0 + cl['sh']
            if y1 > h:
                y1 = h
            if y0 >= y1:
                continue

            qx = cx_q & 3
            qy = cy_q & 3
            sx0 = x0 - gx0; sx1 = x1 - gx0
            sy0 = y0 - gy0; sy1 = y1 - gy0
            m = cl['masks'][qy][qx][sy0:sy1, sx0:sx1]
            col = (c_bot + c_diff * cl['shades'][qy][sy0:sy1]) if is_storm else cl['norm_cols'][qy][sy0:sy1]
            sub = c_in[y0:y1, x0:x1]
            sub += (col - sub) * (m * a_mult)

    def __queue_lanterns_and_motes(self, foreground: bool, rw: dict[str, float]):
        now = self.__time
        lan_w = rw.get('lanterns', 0.0)
        lan_thresh = 0.04 if foreground else 0.02
        l_idx = self.__lan_fg_idx if foreground else self.__lan_bg_idx
        if lan_w > lan_thresh and l_idx.size > 0:
            sway_p = self.__lan_sway_p[l_idx]
            lx = self.__lan_x[l_idx] + np.sin(now * 1.3 + sway_p) * self.__lan_sway_a[l_idx]
            ly = self.__lan_y[l_idx]
            flicker = 0.86 + 0.14 * np.sin(now * 5.2 + sway_p)
            a = (lan_w * flicker * (0.95 if foreground else 0.78))[:, np.newaxis]
            l_base = self.__lan_col[l_idx] * a
            nl = l_idx.size
            l_cols = np.empty((nl, 5, 3), dtype=np.float32)
            l_cols[:, 0] = l_base
            l_cols[:, 1] = a * _LANTERN_TOP_RGB
            halo = l_base * _LANTERN_HALO_SCALE
            l_cols[:, 2] = halo
            l_cols[:, 3] = halo
            l_cols[:, 4] = halo
            self.__queue_add(
                (lx[:, np.newaxis] + _LANTERN_OX).ravel(),
                (ly[:, np.newaxis] + _LANTERN_OY).ravel(),
                l_cols.reshape(-1, 3),
            )

        m_idx = self.__mote_fg_idx if foreground else self.__mote_bg_idx
        if m_idx.size == 0:
            return
        storm_w = rw.get('storm', 0.0)
        if storm_w > 0.35:
            mx = self.__mote_x[m_idx]
            my = self.__mote_y[m_idx]
            a = storm_w * 0.58
            nm = m_idx.size
            s_xs = np.empty(nm * 2, dtype=np.float32)
            s_ys = np.empty(nm * 2, dtype=np.float32)
            s_cols = np.empty((nm * 2, 3), dtype=np.float32)
            s_xs[:nm] = mx; s_xs[nm:] = mx + 0.45
            s_ys[:nm] = my; s_ys[nm:] = my - 1.1
            s_cols[:nm] = _MOTE_RAIN_HEAD_RGB * a
            s_cols[nm:] = _MOTE_RAIN_TAIL_RGB * a
            self.__queue_add(s_xs, s_ys, s_cols)
            return

        ember_w = rw.get('ember', 0.0)
        crys_w = rw.get('crystal', 0.0)
        meadow_w = rw.get('meadow', 0.0) + rw.get('canopy', 0.0)
        if ember_w > 0.35:
            pulse = 0.55 + 0.45 * np.sin(now * self.__mote_speed[m_idx] + self.__mote_phase[m_idx])
            self.__queue_add(self.__mote_x[m_idx], self.__mote_y[m_idx], (pulse * (ember_w * 0.94))[:, np.newaxis] * _MOTE_EMBER_RGB, in_bounds=True)
        elif crys_w > 0.35:
            pulse = 0.55 + 0.45 * np.sin(now * self.__mote_speed[m_idx] + self.__mote_phase[m_idx])
            self.__queue_add(self.__mote_x[m_idx], self.__mote_y[m_idx], (pulse * (crys_w * 0.82))[:, np.newaxis] * _MOTE_CRYS_RGB, in_bounds=True)
        elif lan_w > 0.35:
            pulse = 0.55 + 0.45 * np.sin(now * self.__mote_speed[m_idx] + self.__mote_phase[m_idx])
            self.__queue_add(self.__mote_x[m_idx], self.__mote_y[m_idx], ((0.55 + 0.35 * pulse) * (lan_w * 0.72))[:, np.newaxis] * _MOTE_SAKURA_RGB, in_bounds=True)
        elif meadow_w > 0.30:
            pulse = 0.55 + 0.45 * np.sin(now * self.__mote_speed[m_idx] + self.__mote_phase[m_idx])
            self.__queue_add(self.__mote_x[m_idx], self.__mote_y[m_idx], (pulse * (meadow_w * 0.58))[:, np.newaxis] * _MOTE_MEADOW_RGB, in_bounds=True)

    # ------------------------------------------------------------------
    # LIVING BOTANICAL RENDERER (FUSED 1-SHOT TRUNK, LEAVES, BLOSSOMS!)
    # ------------------------------------------------------------------

    def __render_beanstalk(self, wind: float):
        w, h = self.__w, self.__h
        w2 = self.__w2
        now = self.__time
        cam_alt = self.__cam_alt
        tip_alt = self.__tip_alt
        w_scale = w / 64.0
        lut_sd = self.__lut_sd
        lut_sl = self.__lut_sl
        lut_ld = self.__lut_ld
        lut_ll = self.__lut_ll
        h_m1 = h - 1
        c_flat = self.__canvas_flat

        leaf_sway_freq = 1.6 + wind * 1.1
        leaf_sway_amp = 0.28 + wind * 0.45

        # Vectorized visibility filter over ALL active nodes (ZERO Python node loop!)
        na_alt = self.__na_alt
        has_vis = False
        vis_idx = np.empty(0, dtype=np.intp)
        v_age = np.empty(0, dtype=np.float32)
        v_sy = np.empty(0, dtype=np.float32)
        v_cx = np.empty(0, dtype=np.float32)
        v_side = np.empty(0, dtype=np.float32)
        v_sway_p = np.empty(0, dtype=np.float32)
        v_row = np.empty(0, dtype=np.intp)

        if na_alt.size > 0:
            age_all = tip_alt - na_alt
            sy_all = h_m1 - (na_alt - cam_alt)
            vis_idx = ((age_all > 0.3) & (sy_all >= -9.0) & (sy_all <= h + 9.0)).nonzero()[0]
            if vis_idx.size > 0:
                has_vis = True
                v_age = age_all[vis_idx]
                v_sy = sy_all[vis_idx]
                v_cx = self.__na_cx[vis_idx]
                v_side = self.__na_side[vis_idx]
                v_sway_p = self.__na_sway_p[vis_idx]
                v_row = np.minimum(h_m1, np.maximum(0, np.rint(v_sy).astype(np.intp)))

                # 1. Spiral curling tendrils behind the trunk (zero np.tile!)
                ti = (self.__na_has_ten[vis_idx] & (v_age >= 2.0) & (v_sy >= -8.0) & (v_sy <= h + 8.0)).nonzero()[0]
                if ti.size > 0:
                    t_orig = vis_idx[ti]
                    kt = ti.size
                    tt = np.minimum(1.0, (v_age[ti] - 2.0) * (1.0 / 7.0))
                    tgrow = tt * tt * (3.0 - 2.0 * tt)
                    td = self.__na_t_dir[t_orig][:, np.newaxis]
                    tsway = (np.sin(now * (1.8 + wind * 0.9) + v_sway_p[ti]) * (0.35 + wind * 0.35))[:, np.newaxis]
                    ang = (tgrow * 4.4)[:, np.newaxis] * _TENDRIL_F
                    rad = _TENDRIL_RAD_BASE * w_scale
                    tx = v_cx[ti, np.newaxis] + td * (1.2 + _TENDRIL_F * (3.1 * w_scale)) + np.cos(ang) * rad * td
                    ty = (v_sy[ti, np.newaxis] - 0.6) + _TENDRIL_F * 1.4 + np.sin(ang) * rad + tsway * _TENDRIL_F
                    t_rows = v_row[ti]
                    t_c1 = lut_sd[t_rows] * 0.32 + lut_sl[t_rows] * 0.68
                    tcols = np.empty((kt, 11, 3), dtype=np.float32)
                    tcols[:] = t_c1[:, np.newaxis, :]
                    n_t = kt * 11
                    talphas = _TENDRIL_ALPHA_FLAT[:n_t] if n_t <= _TENDRIL_ALPHA_FLAT.size else np.tile(_TENDRIL_ALPHA_11, kt)
                    self.__blend_subpixels_layer(tx.ravel(), ty.ravel(), tcols.reshape(-1, 3), talphas)

                # 2. Unfurling lush curved leaves (FUSED (3, N, 2) 1-shot vertical blend — ZERO bincount!)
                tg = np.minimum(1.0, (v_age - 0.3) * (1.0 / 7.2))
                grow = tg * tg * (3.0 - 2.0 * tg)
                llen = self.__na_len[vis_idx] * grow
                xa = v_cx + v_side * 0.85
                xb = v_cx + v_side * (0.85 + llen)
                x_start = np.floor(np.minimum(xa, xb) - 0.45).astype(np.intp)
                px_2d = x_start[:, np.newaxis] + self.__leaf_col_offs
                dist_2d = v_side[:, np.newaxis] * (px_2d.astype(np.float32) - v_cx[:, np.newaxis]) - 0.85
                hcov_2d = np.minimum(
                    np.minimum(1.0, np.maximum(0.0, dist_2d + 0.75)),
                    np.minimum(1.0, np.maximum(0.0, llen[:, np.newaxis] + 0.75 - dist_2d)),
                )
                r_idx, c_idx = ((px_2d >= 0) & (px_2d < w) & (hcov_2d > 0.0) & (llen[:, np.newaxis] >= 0.05)).nonzero()
                n_lc = r_idx.size
                if n_lc > 0:
                    if n_lc > self.__leaf_ly.shape[1]:
                        new_ln = n_lc * 2
                        self.__leaf_ly = np.empty((3, new_ln), dtype=np.float32)
                        self.__leaf_a = np.empty((3, new_ln), dtype=np.float32)
                        self.__leaf_col = np.empty((3, new_ln, 3), dtype=np.float32)

                    px_pad = px_2d[r_idx, c_idx] + 1
                    dist_v = dist_2d[r_idx, c_idx]
                    hcov_v = hcov_2d[r_idx, c_idx]
                    f_v = np.minimum(1.0, np.maximum(0.0, dist_v / llen[r_idx]))
                    v_lift = self.__na_lift[vis_idx] * grow
                    v_droop = self.__na_droop[vis_idx] * grow
                    v_sway = np.sin(now * leaf_sway_freq + v_sway_p) * leaf_sway_amp * grow
                    ly_v = v_sy[r_idx] - v_lift[r_idx] * np.sin(f_v * _PI_072) + v_droop[r_idx] * (f_v * f_v) + v_sway[r_idx] * f_v

                    rows_v = v_row[r_idx]
                    ld_v = lut_ld[rows_v]
                    ll_v = lut_ll[rows_v]

                    w_env = (np.maximum(0.0, np.sin(f_v * _PI)) ** 0.70) * (1.12 - 0.25 * f_v)
                    off_v = 0.85 * w_env
                    al_e = np.where((grow[r_idx] > 0.32) & (w_env > 0.32), 0.90 * np.minimum(1.0, w_env) * hcov_v, 0.0).astype(np.float32)

                    # Fused (3, n_lc) coordinate & alpha calculation for mid, lit, dark at once!
                    ly3 = self.__leaf_ly[:, :n_lc]
                    a3 = self.__leaf_a[:, :n_lc]
                    col3 = self.__leaf_col[:, :n_lc]
                    ly3[0] = ly_v
                    ly3[1] = ly_v - off_v
                    ly3[2] = ly_v + off_v
                    a3[0] = hcov_v * 0.96
                    a3[1] = al_e
                    a3[2] = al_e
                    col3[0] = ld_v * 0.35 + ll_v * 0.65
                    col3[1] = ll_v * (0.86 + 0.14 * (1.0 - f_v))[:, np.newaxis]
                    col3[2] = ld_v * 0.85

                    yp3 = ly3 + 1.0
                    in_y = (yp3 >= 0.0) & (yp3 < self.__h_lim)
                    yi_f = np.floor(np.where(in_y, yp3, 0.0))
                    fy3 = yp3 - yi_f
                    a3_v = np.where(in_y, a3, 0.0)
                    u0 = (1.0 - fy3) * a3_v
                    u1 = fy3 * a3_v
                    a01 = np.empty((3, n_lc, 2, 1), dtype=np.float32)
                    a01[:, :, 0, 0] = u0 * (1.80 - 0.82 * u0)
                    a01[:, :, 1, 0] = u1 * (1.80 - 0.82 * u1)
                    # Out-of-bounds y maps to invisible left padding column 0 (idx 0 & w2) with alpha=0!
                    base3 = np.where(in_y, yi_f.astype(np.intp) * w2 + px_pad[np.newaxis, :], 0)
                    idx01 = base3[:, :, np.newaxis] + self.__pair_y_offs

                    for k in range(3):
                        ik = idx01[k]
                        cur = c_flat[ik]
                        c_flat[ik] = cur + (col3[k, :, np.newaxis, :] - cur) * a01[k]

        # 3. Braided Double-Helix Vine Trunk (FUSED (4, M, 2) 1-shot horizontal blend — ZERO bincount!)
        pet_x = self.__pet_x
        pet_y = self.__pet_y
        pet_col = self.__pet_col
        pet_a = self.__pet_a
        pet_n = 0

        y0 = max(0, int(math.ceil(h_m1 - (tip_alt + 0.35 - cam_alt))))
        y1 = min(h, int(math.floor(h_m1 + cam_alt + 0.35)) + 1)
        m_rows = y1 - y0
        if m_rows > 0:
            alts = cam_alt + self.__row_alt_offs[y0:y1]
            row_base = self.__ys_pad[y0:y1]
            sd = lut_sd[y0:y1]
            sl = lut_sl[y0:y1]
            s_diff = sl - sd

            cov = np.minimum(1.0, np.maximum(0.0, np.minimum(tip_alt + 0.35 - alts, alts + 0.35)))
            cx = self.__stem_center_x_vec(alts)
            dist_from_tip = np.maximum(0.0, tip_alt - alts)
            tt = np.minimum(1.0, dist_from_tip * (1.0 / 5.5))
            taper = tt * tt * (3.0 - 2.0 * tt)
            tip_sway_amp = math.sin(now * (2.2 + wind) + 0.6) * (0.45 + wind * 0.35)
            cx = cx + (1.0 - taper) * tip_sway_amp

            base_twist_r = 1.12 if w >= 48 else 0.65
            phase = alts * 0.36 + self.__twist_phase
            tw_r = base_twist_r * (0.35 + 0.65 * taper)
            dx_strand = np.sin(phase) * tw_r
            z_order = np.cos(phase)
            sign = np.where(z_order >= 0.0, 1.0, -1.0).astype(np.float32)
            z_front = np.abs(z_order)
            sx_front = cx + sign * dx_strand
            sx_back = cx - sign * dx_strand
            a_strand = 0.97 * cov

            n_lay = 4 if w >= 48 else 3
            tsx = self.__trunk_sx[:n_lay, :m_rows]
            ta = self.__trunk_a[:n_lay, :m_rows]
            tcol = self.__trunk_col[:n_lay, :m_rows]

            tsx[0] = cx; tsx[1] = sx_back; tsx[2] = sx_front
            ta[0] = 0.82 * (0.45 + 0.55 * taper) * cov
            ta[1] = a_strand
            ta[2] = a_strand
            tcol[0] = sd * 0.42
            tcol[1] = sd + s_diff * (0.52 - 0.48 * z_front)[:, np.newaxis]
            tcol[2] = sd + s_diff * (0.52 + 0.48 * z_front)[:, np.newaxis]
            if n_lay == 4:
                tsx[3] = sx_front - 0.35
                ta[3] = np.where(z_front > 0.22, 0.46 * z_front * cov, 0.0).astype(np.float32)
                tcol[3] = np.minimum(255.0, sl * 1.24 + 20.0)

            xp = tsx + 1.0
            xi_f = np.floor(xp)
            fx = xp - xi_f
            xi = xi_f.astype(np.intp)
            if w < 14:
                in_x = (xi >= 0) & (xi <= w)
                xi = np.where(in_x, xi, 0)
                ta = np.where(in_x, ta, 0.0)
            u0 = (1.0 - fx) * ta
            u1 = fx * ta
            a01 = np.empty((n_lay, m_rows, 2, 1), dtype=np.float32)
            a01[:, :, 0, 0] = u0 * (1.80 - 0.82 * u0)
            a01[:, :, 1, 0] = u1 * (1.80 - 0.82 * u1)
            idx01 = (row_base[np.newaxis, :] + xi)[:, :, np.newaxis] + self.__pair_x_offs

            for k in range(n_lay):
                ik = idx01[k]
                cur = c_flat[ik]
                c_flat[ik] = cur + (tcol[k, :, np.newaxis, :] - cur) * a01[k]

            # Luminous curling fiddlehead growing tip
            tip_sy = h_m1 - (tip_alt - cam_alt)
            if -3.0 <= tip_sy <= h + 2.0:
                tip_cx = self.__stem_center_x(tip_alt) + tip_sway_amp
                tri = int(round(tip_sy))
                tri = 0 if tri < 0 else (h_m1 if tri > h_m1 else tri)
                bud_col = np.minimum(255.0, lut_ll[tri] * 1.24 + _BUD_ADD_RGB)
                curl_dir = 1.0 if math.sin(tip_alt * 0.36 + self.__twist_phase) >= 0.0 else -1.0
                pet_x[:7] = tip_cx + curl_dir * _TIP_SIN_ANG
                pet_y[:7] = tip_sy + _TIP_Y_OFF
                pet_col[:7] = bud_col
                pet_a[:7] = 0.96
                pet_n = 7
                q_n = self.__q_n
                self.__q_x[q_n] = tip_cx
                self.__q_y[q_n] = tip_sy - 0.9
                self.__q_col[q_n] = lut_sl[tri] * _TIP_GLOW_SCALE
                self.__q_n = q_n + 1
                self.__q_checked = False

        # 4. Vectorized Blooming Realm-Adapted Flowers, Pods, Lantern-Fruits & Star Blossoms!
        cen_x: np.ndarray | None = None
        cen_y: np.ndarray | None = None
        cen_a: np.ndarray | None = None
        sbits = self.__style_bits
        if has_vis and sbits:
            bi = (self.__na_has_bl[vis_idx] & (v_age >= 3.2) & (v_sy >= -7.0) & (v_sy <= h + 7.0)).nonzero()[0]
            if bi.size > 0:
                b_orig = vis_idx[bi]
                tb = np.minimum(1.0, (v_age[bi] - 3.2) * (1.0 / 6.3))
                bloom = tb * tb * (3.0 - 2.0 * tb)
                b_sway_p = v_sway_p[bi]
                b_sway = np.sin(now * leaf_sway_freq + b_sway_p) * leaf_sway_amp
                b_off = self.__na_b_off[b_orig]
                bx = v_cx[bi] + v_side[bi] * (0.9 + self.__na_len[b_orig] * b_off * 0.82)
                by = v_sy[bi] - self.__na_lift[b_orig] * self.__na_b_sin_off[b_orig] + self.__na_droop[b_orig] * self.__na_b_off2[b_orig] + b_sway * b_off - 0.7
                b_cols = self.__na_b_col[b_orig]
                pet_cap = pet_x.size
                single_style = (sbits & (sbits - 1)) == 0

                if single_style:
                    # Fast path (~80% of all frames!): every blooming node shares 1 style — zero style masks!
                    if sbits == _BIT_FLOWER:
                        nfl = bi.size
                        if pet_n + nfl * 4 <= pet_cap:
                            pr_col = (0.92 * bloom)[:, np.newaxis]
                            end = pet_n + nfl * 4
                            pet_x[pet_n:end] = (bx[:, np.newaxis] + _PETAL_DX * pr_col).ravel()
                            pet_y[pet_n:end] = (by[:, np.newaxis] + _PETAL_DY * pr_col).ravel()
                            pet_col[pet_n:end].reshape(nfl, 4, 3)[:] = b_cols[:, np.newaxis, :]
                            pet_a[pet_n:end].reshape(nfl, 4)[:] = (bloom * 0.90)[:, np.newaxis]
                            pet_n = end
                        cen_x, cen_y, cen_a = bx, by, bloom * 0.96
                    elif sbits == _BIT_LANTERN_POD:
                        ly = by + 1.4 * bloom
                        bp = bloom * (0.82 + 0.18 * np.sin(now * 3.8 + b_sway_p))
                        cols5 = (b_cols * bp[:, np.newaxis])[:, np.newaxis, :] * _LANTERN_POD_SCALES
                        self.__queue_add((bx[:, np.newaxis] + _CROSS5_DX).ravel(), (ly[:, np.newaxis] + _CROSS5_DY).ravel(), cols5.reshape(-1, 3))
                    elif sbits == _BIT_STAR_CRYSTAL:
                        bt = bloom * (0.78 + 0.22 * np.sin(now * 5.0 + b_sway_p))
                        arm = (1.05 * bloom)[:, np.newaxis]
                        ns = bi.size
                        cols5 = np.empty((ns, 5, 3), dtype=np.float32)
                        cols5[:, 0] = bt[:, np.newaxis] * _STAR_CORE_RGB
                        cols5[:, 1:] = (b_cols * (bt * 0.72)[:, np.newaxis])[:, np.newaxis, :]
                        self.__queue_add((bx[:, np.newaxis] + _STAR5_DX * arm).ravel(), (by[:, np.newaxis] + _STAR5_DY * arm).ravel(), cols5.reshape(-1, 3))
                    elif sbits == _BIT_SPARK_BLOOM:
                        nfl = bi.size
                        sv = np.maximum(0.0, np.sin(now * 14.0 + b_sway_p))
                        f_cols = b_cols * np.minimum(1.15, 0.82 + 0.35 * (sv * sv * sv))[:, np.newaxis]
                        if pet_n + nfl * 4 <= pet_cap:
                            pr_col = (0.92 * bloom)[:, np.newaxis]
                            end = pet_n + nfl * 4
                            pet_x[pet_n:end] = (bx[:, np.newaxis] + _PETAL_DX * pr_col).ravel()
                            pet_y[pet_n:end] = (by[:, np.newaxis] + _PETAL_DY * pr_col).ravel()
                            pet_col[pet_n:end].reshape(nfl, 4, 3)[:] = f_cols[:, np.newaxis, :]
                            pet_a[pet_n:end].reshape(nfl, 4)[:] = (bloom * 0.90)[:, np.newaxis]
                            pet_n = end
                        cen_x, cen_y, cen_a = bx, by, bloom * 0.96
                    elif sbits == _BIT_PRISMATIC:
                        nfl = bi.size
                        f_cols = np.empty((nfl, 3), dtype=np.float32)
                        hues = self.__na_b_hue[b_orig]
                        for k_i in range(nfl):
                            r_p, g_p, b_p = hsv_to_rgb((float(hues[k_i]) + now * 0.14) % 1.0, 0.78, 1.0)
                            f_cols[k_i, 0] = r_p * 255.0; f_cols[k_i, 1] = g_p * 255.0; f_cols[k_i, 2] = b_p * 255.0
                        if pet_n + nfl * 4 <= pet_cap:
                            pr_col = (0.92 * bloom)[:, np.newaxis]
                            end = pet_n + nfl * 4
                            pet_x[pet_n:end] = (bx[:, np.newaxis] + _PETAL_DX * pr_col).ravel()
                            pet_y[pet_n:end] = (by[:, np.newaxis] + _PETAL_DY * pr_col).ravel()
                            pet_col[pet_n:end].reshape(nfl, 4, 3)[:] = f_cols[:, np.newaxis, :]
                            pet_a[pet_n:end].reshape(nfl, 4)[:] = (bloom * 0.90)[:, np.newaxis]
                            pet_n = end
                        cen_x, cen_y, cen_a = bx, by, bloom * 0.96
                    else:  # _BIT_POD
                        npod = bi.size
                        if pet_n + npod * 3 <= pet_cap:
                            p_rows = v_row[bi]
                            p_ld = lut_ld[p_rows]; p_ll = lut_ll[p_rows]
                            end = pet_n + npod * 3
                            pet_x[pet_n:end] = (bx[:, np.newaxis] + (v_side[bi] * 0.25)[:, np.newaxis] * _POD_SEG).ravel()
                            pet_y[pet_n:end] = ((by + 1.0)[:, np.newaxis] + (0.85 * bloom)[:, np.newaxis] * _POD_SEG).ravel()
                            c3 = pet_col[pet_n:end].reshape(npod, 3, 3)
                            c3[:, 0] = p_ld; c3[:, 1] = p_ll; c3[:, 2] = p_ld
                            pet_a[pet_n:end].reshape(npod, 3)[:] = (bloom * 0.95)[:, np.newaxis]
                            pet_n = end
                else:
                    b_styles = self.__na_b_style[b_orig]
                    if sbits & _BIT_LANTERN_POD:
                        idx_s = (b_styles == _STYLE_LANTERN_POD).nonzero()[0]
                        if idx_s.size > 0:
                            bl = bloom[idx_s]
                            ly = by[idx_s] + 1.4 * bl
                            bp = bl * (0.82 + 0.18 * np.sin(now * 3.8 + b_sway_p[idx_s]))
                            cols5 = (b_cols[idx_s] * bp[:, np.newaxis])[:, np.newaxis, :] * _LANTERN_POD_SCALES
                            self.__queue_add((bx[idx_s, np.newaxis] + _CROSS5_DX).ravel(), (ly[:, np.newaxis] + _CROSS5_DY).ravel(), cols5.reshape(-1, 3))

                    if sbits & _BIT_STAR_CRYSTAL:
                        idx_s = (b_styles == _STYLE_STAR_CRYSTAL).nonzero()[0]
                        if idx_s.size > 0:
                            bl = bloom[idx_s]
                            bt = bl * (0.78 + 0.22 * np.sin(now * 5.0 + b_sway_p[idx_s]))
                            arm = (1.05 * bl)[:, np.newaxis]
                            ns = idx_s.size
                            cols5 = np.empty((ns, 5, 3), dtype=np.float32)
                            cols5[:, 0] = bt[:, np.newaxis] * _STAR_CORE_RGB
                            cols5[:, 1:] = (b_cols[idx_s] * (bt * 0.72)[:, np.newaxis])[:, np.newaxis, :]
                            self.__queue_add((bx[idx_s, np.newaxis] + _STAR5_DX * arm).ravel(), (by[idx_s, np.newaxis] + _STAR5_DY * arm).ravel(), cols5.reshape(-1, 3))

                    if sbits & _BIT_POD:
                        idx_s = (b_styles == _STYLE_POD).nonzero()[0]
                        npod = idx_s.size
                        if npod > 0 and pet_n + npod * 3 <= pet_cap:
                            bl = bloom[idx_s]
                            p_rows = v_row[bi[idx_s]]
                            p_ld = lut_ld[p_rows]; p_ll = lut_ll[p_rows]
                            end = pet_n + npod * 3
                            pet_x[pet_n:end] = (bx[idx_s, np.newaxis] + (v_side[bi[idx_s]] * 0.25)[:, np.newaxis] * _POD_SEG).ravel()
                            pet_y[pet_n:end] = ((by[idx_s] + 1.0)[:, np.newaxis] + (0.85 * bl)[:, np.newaxis] * _POD_SEG).ravel()
                            c3 = pet_col[pet_n:end].reshape(npod, 3, 3)
                            c3[:, 0] = p_ld; c3[:, 1] = p_ll; c3[:, 2] = p_ld
                            pet_a[pet_n:end].reshape(npod, 3)[:] = (bl * 0.95)[:, np.newaxis]
                            pet_n = end

                    if sbits & _BITS_4PETAL:
                        idx_s = ((b_styles == _STYLE_FLOWER) | (b_styles == _STYLE_PRISMATIC) | (b_styles == _STYLE_SPARK_BLOOM)).nonzero()[0]
                        nfl = idx_s.size
                        if nfl > 0:
                            bl = bloom[idx_s]
                            f_cols = b_cols[idx_s].copy()
                            f_st = b_styles[idx_s]
                            if sbits & _BIT_PRISMATIC:
                                for k_i in (f_st == _STYLE_PRISMATIC).nonzero()[0]:
                                    hue = (float(self.__na_b_hue[b_orig[idx_s[k_i]]]) + now * 0.14) % 1.0
                                    r_p, g_p, b_p = hsv_to_rgb(hue, 0.78, 1.0)
                                    f_cols[k_i, 0] = r_p * 255.0; f_cols[k_i, 1] = g_p * 255.0; f_cols[k_i, 2] = b_p * 255.0
                            if sbits & _BIT_SPARK_BLOOM:
                                sp_i = (f_st == _STYLE_SPARK_BLOOM).nonzero()[0]
                                if sp_i.size > 0:
                                    sv = np.maximum(0.0, np.sin(now * 14.0 + b_sway_p[idx_s[sp_i]]))
                                    f_cols[sp_i] *= np.minimum(1.15, 0.82 + 0.35 * (sv * sv * sv))[:, np.newaxis]
                            if pet_n + nfl * 4 <= pet_cap:
                                pr_col = (0.92 * bl)[:, np.newaxis]
                                end = pet_n + nfl * 4
                                pet_x[pet_n:end] = (bx[idx_s, np.newaxis] + _PETAL_DX * pr_col).ravel()
                                pet_y[pet_n:end] = (by[idx_s, np.newaxis] + _PETAL_DY * pr_col).ravel()
                                pet_col[pet_n:end].reshape(nfl, 4, 3)[:] = f_cols[:, np.newaxis, :]
                                pet_a[pet_n:end].reshape(nfl, 4)[:] = (bl * 0.90)[:, np.newaxis]
                                pet_n = end
                            cen_x = bx[idx_s]; cen_y = by[idx_s]; cen_a = bl * 0.96

        # Flush Fiddlehead Tip + Blossom Petals/Pods in ONE call!
        if pet_n > 0:
            self.__blend_subpixels_layer(pet_x[:pet_n], pet_y[:pet_n], pet_col[:pet_n], pet_a[:pet_n])

        # Flush Flower Centers in ONE (nc, 4) 1-shot float32 gather/blend/scatter (ZERO bincount!)
        if cen_x is not None:
            assert cen_y is not None and cen_a is not None
            xp = cen_x + 1.0
            yp = cen_y + 1.0
            ca = cen_a
            in_b = (xp >= 0.0) & (xp < self.__w_lim) & (yp >= 0.0) & (yp < self.__h_lim)
            if not in_b.all():
                xp = xp[in_b]; yp = yp[in_b]; ca = ca[in_b]
            nc = xp.size
            if nc > 0:
                xi_f = np.floor(xp); yi_f = np.floor(yp)
                fx = xp - xi_f; fy = yp - yi_f
                ifx = (1.0 - fx) * ca; fxa = fx * ca; ify = 1.0 - fy
                idx4 = (yi_f.astype(np.intp) * w2 + xi_f.astype(np.intp))[:, np.newaxis] + self.__corner_offs_row
                w4_c = np.empty((nc, 4, 1), dtype=np.float32)
                w4_c[:, 0, 0] = ifx * ify
                w4_c[:, 1, 0] = fxa * ify
                w4_c[:, 2, 0] = ifx * fy
                w4_c[:, 3, 0] = fxa * fy
                cur = c_flat[idx4]
                c_flat[idx4] = cur + (_FLOWER_CENTER_RGB - cur) * w4_c

    def __render_foreground(self, rw: dict[str, float]):
        meadow_w = rw.get('meadow', 0.0)
        if meadow_w > 0.10:
            bf = self.__butterfly
            by = (self.__h - 1) - (bf['alt'] - self.__cam_alt)
            if -2.0 <= by <= self.__h + 2.0:
                flap = abs(math.sin(bf['phase']))
                bx = bf['x']
                wy = by - 0.5 - flap * 0.8
                bf_x = self.__bf_x; bf_y = self.__bf_y; bf_col = self.__bf_col
                bf_x[0] = bx; bf_x[1] = bx - 0.8; bf_x[2] = bx + 0.8
                bf_y[0] = by; bf_y[1] = wy; bf_y[2] = wy
                bf_col[0] = _BUTTERFLY_BODY_RGB * meadow_w
                wcol = _BUTTERFLY_WING_RGB * meadow_w
                bf_col[1] = wcol; bf_col[2] = wcol
                self.__queue_add(bf_x, bf_y, bf_col)

        cloud_w = rw.get('clouds', 0.0)
        storm_w = rw.get('storm', 0.0)
        fg_cw = min(1.0, cloud_w + storm_w)
        if fg_cw > 0.04:
            self.__flush_add()
            self.__render_cloud_layer(foreground=True, cloud_w=cloud_w, storm_w=storm_w, alpha_scale=fg_cw)

        self.__queue_lanterns_and_motes(foreground=True, rw=rw)
        self.__flush_add()

    # ------------------------------------------------------------------
    # VECTORIZED SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

    def __blend_subpixels_layer(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        cols: np.ndarray,
        alphas: np.ndarray | float,
    ):
        """Vectorized bilinear alpha-blend of an overlapping layer via optical-depth bincount."""
        xp = xs + 1.0
        yp = ys + 1.0
        in_b = (xp >= 0.0) & (xp < self.__w_lim) & (yp >= 0.0) & (yp < self.__h_lim)
        if not in_b.all():
            xp = xp[in_b]
            if xp.size == 0:
                return
            yp = yp[in_b]
            cols = cols[in_b]
            if isinstance(alphas, np.ndarray):
                alphas = alphas[in_b]

        n = xp.size
        xi_f = np.floor(xp)
        yi_f = np.floor(yp)
        fx = xp - xi_f
        fy = yp - yi_f
        ifx = (1.0 - fx) * alphas
        fxa = fx * alphas
        ify = 1.0 - fy

        fidx = (yi_f.astype(np.intp) * self.__w2 + xi_f.astype(np.intp) + self.__corner_offs).ravel()

        n4 = n * 4
        if n4 > self.__w4_f64.size:
            self.__w4_f64 = np.empty(n4 * 2, dtype=np.float64)
        w4 = self.__w4_f64[:n4].reshape(4, n)
        np.multiply(ifx, ify, out=w4[0])
        np.multiply(fxa, ify, out=w4[1])
        np.multiply(ifx, fy, out=w4[2])
        np.multiply(fxa, fy, out=w4[3])
        np.minimum(w4, 0.9999, out=w4)
        np.negative(w4, out=w4)
        np.log1p(w4, out=w4)

        nk_sum = np.bincount(fidx, weights=w4.ravel())
        act = nk_sum.nonzero()[0]
        if act.size == 0:
            return
        nks = nk_sum[act]
        tr = np.exp(nks).astype(np.float32)
        s = ((1.0 - tr) / nks).astype(np.float32)

        rgb = np.empty((act.size, 3), dtype=np.float32)
        rgb[:, 0] = np.bincount(fidx, weights=(w4 * cols[:, 0]).ravel())[act]
        rgb[:, 1] = np.bincount(fidx, weights=(w4 * cols[:, 1]).ravel())[act]
        rgb[:, 2] = np.bincount(fidx, weights=(w4 * cols[:, 2]).ravel())[act]
        cf = self.__canvas_flat
        cf[act] = cf[act] * tr[:, np.newaxis] + rgb * s[:, np.newaxis]

    def __add_subpixels_vec(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        cols: np.ndarray,
        checked: bool = False,
    ):
        """Vectorized float32 bilinear additive splat onto the padded interleaved canvas."""
        xp = xs + 1.0
        yp = ys + 1.0
        if not checked:
            in_b = (xp >= 0.0) & (xp < self.__w_lim) & (yp >= 0.0) & (yp < self.__h_lim)
            if not in_b.all():
                xp = xp[in_b]
                if xp.size == 0:
                    return
                yp = yp[in_b]
                cols = cols[in_b]

        n = xp.size
        xi_f = np.floor(xp)
        yi_f = np.floor(yp)
        fx = xp - xi_f
        fy = yp - yi_f
        ifx = 1.0 - fx
        ify = 1.0 - fy

        fidx = (yi_f.astype(np.intp) * self.__w2 + xi_f.astype(np.intp) + self.__corner_offs).ravel()

        n4 = n * 4
        if n <= 120:
            if n4 > self.__w4_f32.size:
                self.__w4_f32 = np.empty(n4 * 2, dtype=np.float32)
            w4 = self.__w4_f32[:n4].reshape(4, n)
            np.multiply(ifx, ify, out=w4[0])
            np.multiply(fx, ify, out=w4[1])
            np.multiply(ifx, fy, out=w4[2])
            np.multiply(fx, fy, out=w4[3])
            np.add.at(self.__canvas_flat, fidx, (w4[:, :, np.newaxis] * cols[np.newaxis, :, :]).reshape(-1, 3))
        else:
            if n4 > self.__w4_f64.size:
                self.__w4_f64 = np.empty(n4 * 2, dtype=np.float64)
            w4 = self.__w4_f64[:n4].reshape(4, n)
            np.multiply(ifx, ify, out=w4[0])
            np.multiply(fx, ify, out=w4[1])
            np.multiply(ifx, fy, out=w4[2])
            np.multiply(fx, fy, out=w4[3])
            r_add = np.bincount(fidx, weights=(w4 * cols[:, 0]).ravel())
            m = r_add.shape[0]
            cf = self.__canvas_flat[:m]
            cf[:, 0] += r_add
            cf[:, 1] += np.bincount(fidx, weights=(w4 * cols[:, 1]).ravel())
            cf[:, 2] += np.bincount(fidx, weights=(w4 * cols[:, 2]).ravel())

    @classmethod
    def get_id(cls) -> str:
        return 'beanstalk'

    @classmethod
    def get_name(cls) -> str:
        return 'Beanstalk'

    @classmethod
    def get_description(cls) -> str:
        return 'Endless beanstalk growing through changing worlds'
