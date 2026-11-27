from bisect import bisect_left
import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver


# Module-level float32 scalar & RGB constants (zero per-tick allocations and
# guaranteed float32 math on both NumPy 1.x and NumPy 2.x).
_F32_ZERO = np.float32(0.0)
_F32_ONE = np.float32(1.0)
_F32_255 = np.float32(255.0)
_F32_05 = np.float32(0.5)
_F32_020 = np.float32(0.20)
_F32_024 = np.float32(0.24)
_F32_028 = np.float32(0.28)
_F32_042 = np.float32(0.42)
_F32_052 = np.float32(0.52)
_F32_076 = np.float32(0.76)
_F32_078 = np.float32(0.78)
_F32_080 = np.float32(0.80)
_F32_088 = np.float32(0.88)
_F32_135 = np.float32(1.35)
_F32_21 = np.float32(2.1)
# Factored emissive mask constants: (2.82/255)*max - (0.72/255)*min - 0.882
# With (2.82/255) folded into self.__w_em_mat, mask = clip(max - (0.72/2.82)*min - bias, 0, 255/2.82)
_F32_EM_MIN_RATIO = np.float32(0.72 / 2.82)
_F32_EM_BIAS = np.float32(0.882 * 255.0 / 2.82)
_F32_EM_MAX_CAP = np.float32(255.0 / 2.82)

_LIT_MUL = np.array([1.18, 1.16, 1.15], dtype=np.float32)
_LIT_ADD = np.array([5.0, 5.0, 6.0], dtype=np.float32)
_SHD_MUL = np.array([0.74, 0.76, 0.82], dtype=np.float32)

_NEON_SKY_CYAN = np.array([10.0, 46.0, 74.0], dtype=np.float32)
_NEON_SKY_MAG = np.array([60.0, 12.0, 56.0], dtype=np.float32)
_NEON_SKY_DIFF = (_NEON_SKY_CYAN - _NEON_SKY_MAG).astype(np.float32)
_NEON_SKY_MID = (_NEON_SKY_MAG + _F32_05 * _NEON_SKY_DIFF).astype(np.float32)

_MIST_ADD = np.array([104.0, 146.0, 134.0], dtype=np.float32)

_FLOWER_EVEN = np.array([248.0, 214.0, 88.0], dtype=np.float32)
_FLOWER_ODD = np.array([196.0, 132.0, 152.0], dtype=np.float32)

# Flat 12-float window palettes for zero-ufunc Python memoryview fill
_WIN_WARM_T = (
    255.0, 214.0, 108.0,
    255.0, 238.0, 168.0,
    255.0, 184.0, 82.0,
    242.0, 224.0, 178.0,
)
_WIN_CDIFF_T = (
    0.0, -2.0, -12.0,
    -163.0, 0.0, 87.0,
    0.0, -52.0, 130.0,
    -6.0, 22.0, 77.0,
)

# Constant firefly RGB unit vectors (hsv_to_rgb is strictly linear in value v)
_FF_A_R, _FF_A_G, _FF_A_B = (c * 255.0 for c in hsv_to_rgb(0.17, 0.72, 1.0))
_FF_B_R, _FF_B_G, _FF_B_B = (c * 255.0 for c in hsv_to_rgb(0.42, 0.72, 1.0))


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if x >= edge1:
        return 1.0
    if x <= edge0:
        return 0.0
    t = (x - edge0) / (edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


def _lerp_rgb(
    c0: tuple[float, float, float],
    c1: tuple[float, float, float],
    u: float,
) -> tuple[float, float, float]:
    inv = 1.0 - u
    return (
        c0[0] * inv + c1[0] * u,
        c0[1] * inv + c1[1] * u,
        c0[2] * inv + c1[2] * u,
    )


class TinyCity(Screensaver):
    """
    Tiny Metropolis — a miniature 64x32 living pixel city that grows from a quiet
    riverside meadow into a blazing neon metropolis, blossoms into an overgrown
    solarpunk utopia, and gracefully returns to nature before a brand-new
    civilization dawns.

    Six continuous architectural epochs:
      0. Riverside Village (Morning): green hills, cottages with chimney smoke,
         wooden dock, and the first construction crane rising.
      1. Town & Brick Rowhouses (Afternoon -> Golden Dusk): brick townhouses,
         civic clocktower, active tower cranes with cyan-white welding sparks,
         and glowing waterfront streetlamps.
      2. Art Deco Boom (Twilight): stepped limestone skyscrapers rising floor-by-
         floor with twinkling offices, red aircraft beacons, and an elevated
         sky-viaduct monorail.
      3. Neon Metropolis (Midnight): towering cyber megastructures, animated
         glowing neon billboards, flying traffic lanes, street headlights, and
         celebratory fireworks mirroring vividly in the harbor.
      4. Solarpunk Sky-Spires (Dawn -> Morning): warm sandstone-and-glass spires
         linked by glowing sky-bridges, emerald rooftop gardens & hanging vines,
         solar-gold spire rings, drifting airship-blimp, and flocks of birds.
      5. Nature Reclaims (Twilight -> Mist): vines and glowing blossoms drape
         weathered towers under twilight skies, soft forest mist rises from the
         river as ruins recede into emerald hills, and a brand-new procedurally
         generated city begins at dawn.
    """

    # Sky keyframes across era_pos in [0.0, 6.0]:
    # (era_pos, zenith_rgb, mid_rgb, horizon_rgb, star_vis, sun_vis, moon_vis, night_lit)
    _SKY_KEYFRAMES: list[
        tuple[
            float,
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            float,
            float,
            float,
            float,
        ]
    ] = [
        # 0.00: Fresh Dawn over Meadow
        (0.00, (32, 70, 148), (118, 126, 176), (244, 168, 114), 0.12, 0.74, 0.00, 0.26),
        # 0.45: Crisp Morning Village
        (0.45, (28, 104, 202), (76, 160, 230), (170, 220, 238), 0.00, 1.00, 0.00, 0.14),
        # 0.95: Warm Late Morning / First Crane
        (0.95, (30, 98, 194), (92, 158, 222), (206, 212, 202), 0.00, 0.94, 0.00, 0.22),
        # 1.45: Warm Golden Afternoon Town
        (1.45, (34, 74, 156), (144, 118, 146), (246, 162, 88), 0.06, 0.84, 0.00, 0.56),
        # 1.92: Fiery Coral-Magenta Sunset Dusk
        (1.92, (20, 24, 78), (114, 46, 102), (244, 96, 62), 0.38, 0.28, 0.28, 0.88),
        # 2.48: Velvet Indigo Art Deco Twilight
        (2.48, (8, 12, 40), (26, 28, 72), (104, 48, 98), 0.84, 0.00, 0.88, 0.98),
        # 3.05: Electric Midnight Metropolis Start
        (3.05, (3, 5, 18), (9, 13, 36), (26, 18, 56), 1.00, 0.00, 1.00, 1.00),
        # 3.78: Deep Neon Midnight Peak
        (3.78, (2, 4, 16), (8, 12, 34), (22, 16, 52), 1.00, 0.00, 0.96, 1.00),
        # 4.22: Rose-Gold Solarpunk Dawn
        (4.22, (22, 42, 112), (124, 88, 136), (248, 158, 102), 0.22, 0.68, 0.18, 0.44),
        # 4.78: Radiant Solarpunk Morning
        (4.78, (22, 106, 184), (66, 174, 202), (194, 232, 190), 0.00, 0.98, 0.00, 0.12),
        # 5.38: Poetic Overgrown Twilight
        (5.38, (16, 26, 68), (58, 52, 94), (178, 118, 108), 0.44, 0.14, 0.52, 0.56),
        # 5.80: Silvery-Mint Misty Pre-Dawn
        (5.80, (22, 50, 96), (76, 116, 142), (178, 202, 180), 0.18, 0.46, 0.12, 0.14),
        # 6.00: Seamless Wrap to Dawn over Meadow
        (6.00, (32, 70, 148), (118, 126, 176), (244, 168, 114), 0.12, 0.74, 0.00, 0.26),
    ]

    # Precomputed float sky palette segments (flat 9-tuples for zero-ufunc memoryview fill):
    # (p0, p1, inv_dp, pal0_9, dpal_9, h0, dh, s0, ds, sn0, dsn, mn0, dmn, nl0, dnl)
    _SKY_SEGMENTS = [
        (
            p0,
            p1,
            1.0 / max(1e-6, p1 - p0),
            (
                float(z0[0]), float(z0[1]), float(z0[2]),
                float(m0[0]), float(m0[1]), float(m0[2]),
                float(h0[0]), float(h0[1]), float(h0[2]),
            ),
            (
                float(z1[0] - z0[0]), float(z1[1] - z0[1]), float(z1[2] - z0[2]),
                float(m1[0] - m0[0]), float(m1[1] - m0[1]), float(m1[2] - m0[2]),
                float(h1[0] - h0[0]), float(h1[1] - h0[1]), float(h1[2] - h0[2]),
            ),
            (float(h0[0]), float(h0[1]), float(h0[2])),
            (float(h1[0] - h0[0]), float(h1[1] - h0[1]), float(h1[2] - h0[2])),
            s0,
            s1 - s0,
            sn0,
            sn1 - sn0,
            mn0,
            mn1 - mn0,
            nl0,
            nl1 - nl0,
        )
        for (p0, z0, m0, h0, s0, sn0, mn0, nl0), (p1, z1, m1, h1, s1, sn1, mn1, nl1) in zip(
            _SKY_KEYFRAMES[:-1], _SKY_KEYFRAMES[1:]
        )
    ]

    # Guaranteed iconic high-saturation cyberpunk neon signage palettes
    _NEON_PALETTES: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((0.0, 248.0, 255.0), (165.0, 255.0, 255.0)),     # Electric Cyan
        ((255.0, 32.0, 186.0), (255.0, 164.0, 232.0)),    # Hot Magenta
        ((255.0, 196.0, 22.0), (255.0, 244.0, 152.0)),    # Cyber Amber-Gold
        ((38.0, 255.0, 162.0), (182.0, 255.0, 224.0)),    # Acid Mint
        ((255.0, 68.0, 92.0), (255.0, 182.0, 168.0)),     # Neon Coral
        ((158.0, 88.0, 255.0), (222.0, 188.0, 255.0)),    # Ultraviolet
    ]

    _FIREWORK_PALETTES: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((150.0, 255.0, 255.0), (24.0, 176.0, 255.0)),    # Electric Cyan
        ((255.0, 154.0, 230.0), (255.0, 34.0, 168.0)),    # Neon Sakura Magenta
        ((255.0, 242.0, 134.0), (255.0, 136.0, 28.0)),    # Imperial Gold
        ((156.0, 255.0, 192.0), (38.0, 230.0, 140.0)),    # Solarpunk Mint
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0
        self.__era_duration = 18.0
        self.__cycle_time = 0.0
        self.__civilization_idx = 0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__w3 = w * 3
        self.__small = (w < 48) or (h < 24)

        configured_sleep = Config.get('screensavers.configs.tiny_city.tick_sleep', 0.033)
        if configured_sleep is None:
            configured_sleep = 0.033
        tick_sleep = self.get_tick_sleep()
        self.__dt = float(tick_sleep) if tick_sleep and tick_sleep > 0 else float(configured_sleep)

        era_dur = Config.get('screensavers.configs.tiny_city.era_duration', 18.0)
        if era_dur is None:
            era_dur = 18.0
        self.__era_duration = max(4.0, float(era_dur))

        self.__time = 0.0
        self.__civilization_idx = 0

        # Warm-up hook: start in late Epoch 0 (0.78) so cottages, wooden dock,
        # curling smoke, first active welding crane, and rising brick building
        # are already alive right after a 60-tick live-transition warm-up!
        self.__cycle_time = 0.78 * self.__era_duration

        # Spatial layout calibrated for razor-sharp 64x32 and clean 32x16 scaling
        self.__water_h = max(3, int(round(h * 0.1875)))          # 6 rows (y=26..31) on 64x32
        self.__ground_y = h - self.__water_h                     # 26 on 64x32
        self.__promenade_y = self.__ground_y - 1                 # 25 on 64x32
        self.__viaduct_y = max(4, self.__ground_y - max(3, int(round(h * 0.21875))))  # 19 on 64x32

        sky_h = self.__ground_y
        water_h = self.__water_h
        sky_n = sky_h * w

        # Reusable float32 canvas buffer + contiguous views & zero-copy memoryview
        self.__canvas = np.zeros((h, w, 3), dtype=np.float32)
        self.__canvas_flat = self.__canvas.reshape(h * w, 3)
        self.__canvas_1d = self.__canvas.ravel()
        self.__canvas_mv: Any = memoryview(self.__canvas_1d)
        self.__sky_view = self.__canvas[:sky_h]
        self.__sky_flat = self.__sky_view.reshape(sky_n, 3)
        self.__water_view = self.__canvas[sky_h:]
        self.__water_flat = self.__water_view.reshape(water_h * w, 3)

        # Precompute float32 1D coordinate axes & static sky tables
        self.__sky_x_1d = np.arange(w, dtype=np.float32)
        self.__sky_y_1d = np.arange(sky_h, dtype=np.float32)
        sky_t = np.linspace(0.0, 1.0, sky_h, dtype=np.float32)

        # Static (sky_h, 3) sky gradient weight matrix -> 1 tiny matmul per tick!
        grad_w = np.zeros((sky_h, 3), dtype=np.float32)
        for y in range(sky_h):
            tv = float(sky_t[y])
            if tv < 0.5:
                u = min(1.0, max(0.0, tv * 2.0))
                grad_w[y, 0] = 1.0 - u
                grad_w[y, 1] = u
            else:
                u = min(1.0, max(0.0, (tv - 0.5) * 2.0))
                grad_w[y, 1] = 1.0 - u
                grad_w[y, 2] = u
        self.__sky_grad_w = grad_w
        self.__sky_pal = np.empty((3, 3), dtype=np.float32)
        self.__sky_pal_mv: Any = memoryview(self.__sky_pal.ravel())
        self.__sky_grad_col = np.empty((sky_h, 1, 3), dtype=np.float32)
        self.__sky_grad_2d = self.__sky_grad_col[:, 0, :]

        # Precomputed Neon urban skyglow tables -> 2 tiny SGEMMs + 1 add!
        glow_band = (np.clip((sky_t - np.float32(0.35)) / np.float32(0.65), _F32_ZERO, _F32_ONE) ** np.float32(1.65)) * np.float32(0.62)
        glow_nz = np.nonzero(glow_band > 0.0)[0]
        self.__neon_y0 = int(glow_nz[0]) if len(glow_nz) else sky_h
        self.__neon_y_band = np.ascontiguousarray(glow_band[self.__neon_y0 :, np.newaxis])
        neon_sin_x = (np.float32(0.5) * np.sin(self.__sky_x_1d * np.float32(0.11)))[:, np.newaxis]
        neon_cos_x = (np.float32(0.5) * np.cos(self.__sky_x_1d * np.float32(0.11)))[:, np.newaxis]
        self.__neon_row_mat = np.vstack([
            (neon_sin_x * _NEON_SKY_DIFF).ravel(),
            (neon_cos_x * _NEON_SKY_DIFF).ravel(),
            np.broadcast_to(_NEON_SKY_MID, (w, 3)).ravel(),
        ]).astype(np.float32)
        self.__neon_c3 = np.empty(3, dtype=np.float32)
        self.__neon_row_1d = np.empty((1, w * 3), dtype=np.float32)
        self.__neon_out = np.empty((sky_h - self.__neon_y0, w, 3), dtype=np.float32)
        self.__neon_out_2d = self.__neon_out.reshape(sky_h - self.__neon_y0, w * 3)

        # Precomputed Solarpunk diagonal sunbeam basis matrix (3, sky_n)
        # Fold y_weight^(1/3) directly into the basis matrix so max(0, s)^3 includes y-weighting!
        sky_y_2d = self.__sky_y_1d[:, np.newaxis]
        sky_x_2d = self.__sky_x_1d[np.newaxis, :]
        beam_p = sky_x_2d * np.float32(0.16) + sky_y_2d * np.float32(0.26)
        solar_y_cbrt = (((_F32_ONE - sky_t * np.float32(0.45)) * _F32_020) ** np.float32(1.0 / 3.0))[:, np.newaxis]
        self.__solar_ray_mat = np.vstack([
            (np.float32(0.65) * np.sin(beam_p) * solar_y_cbrt).ravel(),
            (np.float32(-0.65) * np.cos(beam_p) * solar_y_cbrt).ravel(),
            np.broadcast_to(np.float32(0.35) * solar_y_cbrt, (sky_h, w)).ravel(),
        ]).astype(np.float32)
        self.__solar_ray_c3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # Precomputed Reclaim Mist basis matrix (cropped to active lower band!)
        low_band = (np.clip((sky_t - np.float32(0.42)) / np.float32(0.58), _F32_ZERO, _F32_ONE) ** np.float32(1.45)) * np.float32(0.64)
        mist_nz = np.nonzero(low_band > 0.0)[0]
        self.__mist_y0 = int(mist_nz[0]) if len(mist_nz) else sky_h
        mist_h = sky_h - self.__mist_y0
        mist_p = sky_x_2d * np.float32(0.22) + self.__sky_y_1d[self.__mist_y0 :, np.newaxis] * np.float32(0.35)
        mist_w = low_band[self.__mist_y0 :, np.newaxis]
        self.__mist_mat = np.vstack([
            (np.float32(0.35) * np.sin(mist_p) * mist_w).ravel(),
            (np.float32(-0.35) * np.cos(mist_p) * mist_w).ravel(),
            np.broadcast_to(np.float32(0.65) * mist_w, (mist_h, w)).ravel(),
        ]).astype(np.float32)
        self.__mist_c3 = np.empty(3, dtype=np.float32)
        self.__mist_alpha = np.empty((mist_h, w), dtype=np.float32)
        self.__mist_alpha_1d = self.__mist_alpha.ravel()
        self.__mist_alpha_col = self.__mist_alpha.reshape(mist_h * w, 1)
        self.__mist_a3 = self.__mist_alpha[:, :, np.newaxis]
        self.__mist_keep = np.empty((mist_h, w, 1), dtype=np.float32)
        self.__mist_col_2d = np.empty((1, 3), dtype=np.float32)
        self.__mist_tmp = np.empty((mist_h, w, 3), dtype=np.float32)
        self.__mist_tmp_flat = self.__mist_tmp.reshape(mist_h * w, 3)

        # Reusable sky scratch buffers (float32, zero per-tick allocations)
        self.__buf_sky_1 = np.empty((sky_h, w), dtype=np.float32)
        self.__buf_sky_1_1d = self.__buf_sky_1.ravel()
        self.__buf_sky_1_col = self.__buf_sky_1.reshape(sky_n, 1)
        self.__buf_sky_2 = np.empty((sky_h, w), dtype=np.float32)
        self.__buf_sky_rgb = np.empty((sky_h, w, 3), dtype=np.float32)
        self.__buf_sky_rgb_1d = self.__buf_sky_rgb.ravel()
        self.__buf_sky_rgb_flat = self.__buf_sky_rgb.reshape(sky_n, 3)
        self.__buf_sky_rgb_2d = self.__buf_sky_rgb.reshape(sky_h, w * 3)
        self.__solar_ray_col_2d = np.empty((1, 3), dtype=np.float32)
        self.__w_cel_col_2d = np.empty((1, 3), dtype=np.float32)

        # Precomputed 32-phase 1D separable Gaussian halo LUTs (zero expf/sub/mul per tick!)
        self.__halo_col = np.empty(3, dtype=np.float32)
        self.__halo_row_rgb = np.empty((w, 3), dtype=np.float32)
        self.__halo_row_1d = self.__halo_row_rgb.reshape(1, w * 3)
        fw_r2 = max(18.0, (w * 0.14) ** 2)
        sun_r2 = max(14.0, (w * 0.11) ** 2)
        moon_r2 = max(12.0, (w * 0.09) ** 2)
        self.__fw_halo_lut = self.__make_halo_lut(fw_r2)
        self.__sun_r = max(1.3, min(w, h) * 0.062)
        self.__sun_halo_lut = self.__make_halo_lut(sun_r2)
        self.__moon_r = max(1.2, min(w, h) * 0.058)
        self.__moon_halo_lut = self.__make_halo_lut(moon_r2)

        # Reusable small RGB & window scratch arrays (zero per-tick allocations)
        self.__tmp_rgb_a = np.empty(3, dtype=np.float32)
        self.__tmp_rgb_b = np.empty(3, dtype=np.float32)
        self.__tmp_rgb_c = np.empty(3, dtype=np.float32)
        self.__win_pal_arr = np.empty((4, 3), dtype=np.float32)
        self.__win_pal_mv: Any = memoryview(self.__win_pal_arr.ravel())
        self.__win_c2 = np.empty(2, dtype=np.float32)
        self.__win_c22 = np.empty((2, 2), dtype=np.float32)
        self.__win_ps_buf_full = np.empty((2, sky_n), dtype=np.float32)
        self.__win_col_buf = np.empty((sky_n, 3), dtype=np.float32)
        self.__bg_win_b_buf = np.empty(sky_n, dtype=np.float32)
        self.__bldg_gather_buf = np.empty((sky_n, 3), dtype=np.float32)
        self.__flower_even_xs = np.array([x for x in range(w) if (x * 7) % 11 == 0 and (x & 1) == 0], dtype=np.intp)
        self.__flower_odd_xs = np.array([x for x in range(w) if (x * 7) % 11 == 0 and (x & 1) == 1], dtype=np.intp)

        # Precompute static water reflection projection matrices, wave bases & scratch buffers
        self.__build_water_tables(w, sky_h, water_h)

        self.__celestial_x = w * 0.5

        # Persistent starfield & drifting clouds (plus batched cloud buffers!)
        self.__init_sky_elements()

        # Generate initial civilization layout + pre-generate next hill ridge for seamless loop
        self.__hill_profile = self.__make_hill_profile(random.Random(random.randint(1, 10**6)))
        self.__next_hill_profile = self.__make_hill_profile(random.Random(random.randint(1, 10**6)))
        self.__build_civilization(seed=random.randint(1, 10**6), use_existing_hills=True)

        # Dynamic particle & vehicle pools (compact flat lists for zero dict-lookup overhead)
        self.__smoke_puffs: list[list[float]] = []
        self.__weld_sparks: list[list[Any]] = []
        self.__fw_rockets: list[dict[str, Any]] = []
        self.__fw_sparks: list[list[float]] = []
        self.__fw_flash = 0.0
        self.__fw_flash_pos = (w * 0.5, sky_h * 0.22)
        self.__fw_flash_col = np.array([255.0, 220.0, 130.0], dtype=np.float32)
        self.__fw_schedule_idx = 0

        self.__init_vehicles_and_wildlife()

    def __build_water_tables(self, w: int, sky_h: int, water_h: int):
        """Precompute static water reflection projection matrices, wave bases, and scratch buffers."""
        wn = water_h * w
        self.__wn = wn
        wy = np.arange(water_h, dtype=np.float32)[:, np.newaxis]
        wx = np.arange(w, dtype=np.float32)[np.newaxis, :]
        depth = wy / np.float32(max(1.0, float(water_h - 1)))
        depth_1d = depth[:, 0].astype(np.float64)

        # Vertical mirror mapping (near shoreline + high skyline for neon & fireworks)
        vert_scale = max(1.5, (sky_h * 0.58) / max(1.0, float(water_h)))
        src_y = np.clip((sky_h - 0.65) - (wy[:, 0].astype(np.float64) + 0.45) * vert_scale, 0.0, float(sky_h - 1))
        m_near = np.zeros((water_h, sky_h), dtype=np.float64)
        for r in range(water_h):
            y0 = int(math.floor(src_y[r]))
            y1 = min(sky_h - 1, y0 + 1)
            fy = src_y[r] - y0
            m_near[r, y0] += 1.0 - fy
            m_near[r, y1] += fy

        hi_scale = max(2.2, (sky_h * 0.94) / max(1.0, float(water_h)))
        src_y_hi = np.clip((sky_h - 1.0) - (wy[:, 0].astype(np.float64) + 0.5) * hi_scale, 0.0, float(sky_h - 1))
        m_hi = np.zeros((water_h, sky_h), dtype=np.float64)
        for r in range(water_h):
            y0 = int(math.floor(src_y_hi[r]))
            y1 = min(sky_h - 1, y0 + 1)
            fy = src_y_hi[r] - y0
            m_hi[r, y0] += 1.0 - fy
            m_hi[r, y1] += fy

        # Fold depth_atten (0.76 - 0.26 * depth) into static sky vertical projection matrix (cropped!)
        depth_atten = (0.76 - 0.26 * depth_1d)[:, np.newaxis]
        w_sky_full = (depth_atten * m_near).astype(np.float32)
        sky_active = np.nonzero(np.any(w_sky_full != 0.0, axis=0))[0]
        self.__w_sky_r0 = int(sky_active[0]) if len(sky_active) else 0
        self.__w_sky_r1 = int(sky_active[-1]) + 1 if len(sky_active) else sky_h
        self.__w_sky_mat = np.ascontiguousarray(w_sky_full[:, self.__w_sky_r0 : self.__w_sky_r1])
        self.__w_sky_src_2d = self.__sky_view[self.__w_sky_r0 : self.__w_sky_r1].reshape(
            self.__w_sky_r1 - self.__w_sky_r0, w * 3
        )

        # Fuse edge-pad + 5-tap vertical smear + (0.80 * near + 0.62 * hi) + (0.86 - 0.24 * depth)
        # into ONE single static (water_h, em_active_rows) float32 projection matrix!
        m_pad = np.zeros((sky_h + 4, sky_h), dtype=np.float64)
        m_pad[0, 0] = 1.0
        m_pad[1, 0] = 1.0
        for r in range(sky_h):
            m_pad[r + 2, r] = 1.0
        m_pad[sky_h + 2, sky_h - 1] = 1.0
        m_pad[sky_h + 3, sky_h - 1] = 1.0

        m_smear = np.zeros((sky_h, sky_h + 4), dtype=np.float64)
        taps = (0.14, 0.22, 0.28, 0.22, 0.14)
        for r in range(sky_h):
            for k, wt in enumerate(taps):
                m_smear[r, r + k] = wt

        em_depth_atten = (0.86 - 0.24 * depth_1d)[:, np.newaxis] * (2.82 / 255.0)
        w_em_full = (em_depth_atten * ((0.80 * m_near + 0.62 * m_hi) @ (m_smear @ m_pad))).astype(np.float32)
        em_active = np.nonzero(np.any(w_em_full != 0.0, axis=0))[0]
        self.__w_em_r0 = int(em_active[0]) if len(em_active) else 0
        self.__w_em_r1 = int(em_active[-1]) + 1 if len(em_active) else sky_h
        em_h = self.__w_em_r1 - self.__w_em_r0
        self.__w_em_mat = np.ascontiguousarray(w_em_full[:, self.__w_em_r0 : self.__w_em_r1])
        self.__w_em_sky_src = self.__sky_view[self.__w_em_r0 : self.__w_em_r1]
        self.__w_em_r = self.__w_em_sky_src[:, :, 0]
        self.__w_em_g = self.__w_em_sky_src[:, :, 1]
        self.__w_em_b = self.__w_em_sky_src[:, :, 2]

        # Fused static wave basis matrix: ONE (6, 2*wn) SGEMM computes BOTH src_x and crest_arg!
        ripple_amp = (np.float32(0.28) + np.float32(1.25) * (depth ** np.float32(1.1))).astype(np.float32)
        pa = wy * np.float32(2.2) + wx * np.float32(0.21)
        pb = wy * np.float32(4.1) - wx * np.float32(0.33)
        wb_s = np.sin(pb).astype(np.float32)
        wb_c = np.cos(pb).astype(np.float32)
        wb_amp = (ripple_amp * np.float32(0.36)).astype(np.float32)
        wx_full = np.broadcast_to(wx, (water_h, w))
        crest_phase = (wy * np.float32(3.3) + wx * np.float32(0.24)).astype(np.float32)
        zeros_wn = np.zeros(wn, dtype=np.float32)
        ones_wn = np.ones(wn, dtype=np.float32)

        self.__w_wave_mat = np.vstack([
            np.concatenate([(ripple_amp * np.float32(0.64) * np.sin(pa)).ravel(), zeros_wn]),
            np.concatenate([(ripple_amp * np.float32(-0.64) * np.cos(pa)).ravel(), zeros_wn]),
            np.concatenate([(wb_s * wb_amp).ravel(), (wb_s * np.float32(1.1)).ravel()]),
            np.concatenate([(wb_c * wb_amp).ravel(), (wb_c * np.float32(1.1)).ravel()]),
            np.concatenate([wx_full.ravel(), crest_phase.ravel()]),
            np.concatenate([zeros_wn, ones_wn]),
        ]).astype(np.float32)

        # Fold cel_depth^(1/2.1) directly into glint basis matrix -> eliminates per-tick depth multiply!
        cel_d_pow = ((np.float32(0.46) - np.float32(0.14) * depth) ** np.float32(1.0 / 2.1)).astype(np.float32)
        pg = wy * np.float32(3.8) + wx * np.float32(0.42)
        self.__w_glint_mat = np.vstack([
            (np.float32(0.65) * np.sin(pg) * cel_d_pow).ravel(),
            (np.float32(-0.65) * np.cos(pg) * cel_d_pow).ravel(),
            np.broadcast_to(np.float32(0.35) * cel_d_pow, (water_h, w)).ravel(),
        ]).astype(np.float32)

        self.__w_c6 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        self.__w_c3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        spread = (np.float32(1.6) + np.float32(3.0) * depth).astype(np.float32)
        self.__w_inv_spread2 = (np.float32(-1.0) / (spread * spread)).astype(np.float32)

        shore_p = wx[0] * np.float32(0.75)
        self.__w_shore_mat = np.vstack([
            np.float32(0.09) * np.sin(shore_p),
            np.float32(0.09) * np.cos(shore_p),
            np.full(w, 0.12, dtype=np.float32),
        ]).astype(np.float32)
        self.__w_shore_c3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self.__w_shore_glint = np.empty((w, 1), dtype=np.float32)
        self.__w_shore_col = np.empty((1, 3), dtype=np.float32)
        self.__w_shore_tmp = np.empty((w, 3), dtype=np.float32)

        # Clamping src_x to (w - 1.0001) guarantees x0 <= w - 2 so x1 = x0 + 1 never overflows!
        self.__w_max_x = np.float32(w - 1.0001) if w >= 2 else _F32_ZERO
        self.__w_x1_step = 1 if w >= 2 else 0
        row_off = (np.arange(water_h, dtype=np.intp) * w)[:, np.newaxis]
        self.__w_row_offsets_2 = np.stack([row_off, row_off + wn], axis=0)

        # Preallocated contiguous water scratch buffers (zero per-tick allocations)
        self.__w_wave_out = np.empty((2, water_h, w), dtype=np.float32)
        self.__w_wave_out_1d = self.__w_wave_out.ravel()
        self.__w_src_x = self.__w_wave_out[0]
        self.__w_crest = self.__w_wave_out[1]
        self.__w_crest_col = self.__w_crest.reshape(wn, 1)
        self.__w_mod_both = np.empty((2, water_h, w, 1), dtype=np.float32)
        self.__w_mod = self.__w_mod_both[0, :, :, 0]
        self.__w_mod_em = self.__w_mod_both[1, :, :, 0]
        self.__w_mod_flat = self.__w_mod.reshape(wn, 1)
        self.__w_glint = np.empty((water_h, w), dtype=np.float32)
        self.__w_glint_1d = self.__w_glint.ravel()
        self.__w_fx = np.empty((water_h, w), dtype=np.float32)
        self.__w_fx_4d = self.__w_fx.reshape(1, water_h, w, 1)
        self.__w_x0_tmp = np.empty((water_h, w), dtype=np.intp)
        self.__w_idx0_both = np.empty((2, water_h, w), dtype=np.intp)
        self.__w_idx1_both = np.empty((2, water_h, w), dtype=np.intp)
        self.__w_idx0_both_flat = self.__w_idx0_both.ravel()
        self.__w_idx1_both_flat = self.__w_idx1_both.ravel()
        self.__w_cel_dx2 = np.empty(w, dtype=np.float32)
        self.__w_cel_dx2_2d = self.__w_cel_dx2[np.newaxis, :]

        self.__w_em_max = np.empty((em_h, w), dtype=np.float32)
        self.__w_em_max_3d = self.__w_em_max[:, :, np.newaxis]
        self.__w_em_min = np.empty((em_h, w), dtype=np.float32)
        self.__w_emissive_sky = np.empty((em_h, w, 3), dtype=np.float32)
        self.__w_emissive_sky_2d = self.__w_emissive_sky.reshape(em_h, w * 3)

        # Stack sky & emissive vertical projections into ONE contiguous (2*water_h, w, 3) buffer
        # so horizontal bilinear interpolation is just 2 take()s + 3 ufuncs!
        self.__w_both_v = np.empty((2 * water_h, w, 3), dtype=np.float32)
        self.__w_both_v_flat = self.__w_both_v.reshape(2 * wn, 3)
        self.__w_sky_v = self.__w_both_v[:water_h]
        self.__w_sky_v_2d = self.__w_sky_v.reshape(water_h, w * 3)
        self.__w_em_v = self.__w_both_v[water_h:]
        self.__w_em_v_2d = self.__w_em_v.reshape(water_h, w * 3)

        self.__w_r_both = np.empty((2, water_h, w, 3), dtype=np.float32)
        self.__w_r_both_flat = self.__w_r_both.reshape(2 * wn, 3)
        self.__w_r_sky = self.__w_r_both[0]
        self.__w_r_em = self.__w_r_both[1]

        self.__w_tmp_both = np.empty((2, water_h, w, 3), dtype=np.float32)
        self.__w_tmp_both_flat = self.__w_tmp_both.reshape(2 * wn, 3)
        self.__w_tmp_rgb = self.__w_tmp_both[0]
        self.__w_tmp_rgb_flat = self.__w_tmp_rgb.reshape(wn, 3)

        self.__w_tint = np.empty(3, dtype=np.float32)
        self.__w_deep_24_2d = np.empty((1, 3), dtype=np.float32)
        self.__w_deep_76 = np.empty(3, dtype=np.float32)

    def __init_sky_elements(self):
        w = self.__w
        sky_h = self.__ground_y

        # Well-spaced stars across upper 58% of sky (flat tuples for fast memoryview loop)
        stars_raw: list[tuple[int, int]] = []
        self.__stars: list[tuple[int, float, float, float, float, float]] = []
        target_stars = max(10, int(w * sky_h / 56))
        min_d2 = 6.25 if w >= 48 else 3.0
        attempts = 0
        while len(stars_raw) < target_stars and attempts < target_stars * 20:
            attempts += 1
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(1, int(sky_h * 0.58)))
            if any((sx - ox) ** 2 + (sy - oy) ** 2 < min_d2 for ox, oy in stars_raw):
                continue
            tint = random.choice([
                (232, 242, 255),
                (255, 244, 218),
                (192, 222, 255),
                (255, 218, 232),
            ])
            base_b = random.uniform(0.32, 0.84)
            phase = random.uniform(0.0, 2.0 * math.pi)
            speed = random.uniform(1.4, 3.4)
            stars_raw.append((sx, sy))
            self.__stars.append((
                (sy * w + sx) * 3,
                tint[0] * base_b,
                tint[1] * base_b,
                tint[2] * base_b,
                phase,
                speed,
            ))

        # Soft drifting layered clouds (32-phase pre-rasterized float32 stamps -> ZERO powf per tick!)
        self.__clouds: list[list[float]] = []
        num_clouds = 5 if w >= 48 else 3
        y0_all = sky_h
        y1_all = 0
        cl_bounds: list[tuple[int, int, int]] = []
        for i in range(num_clouds):
            cx = (i + random.uniform(0.1, 0.8)) * (w / float(num_clouds))
            cy = random.uniform(1.6, max(2.8, sky_h * 0.30))
            rx = random.uniform(4.0, 7.2) * (w / 64.0)
            ry = random.uniform(1.1, 1.9) * (self.__h / 32.0)
            vx = random.uniform(0.65, 1.45) * (w / 64.0)
            y0 = max(0, int(math.floor(cy - ry)))
            y1 = min(sky_h, int(math.ceil(cy + ry)) + 1)
            rw = int(math.ceil(2.0 * rx)) + 2
            if y0 < y0_all:
                y0_all = y0
            if y1 > y1_all:
                y1_all = y1
            cl_bounds.append((y0, y1, rw))
            self.__clouds.append([cx, cy, rx, ry, vx])

        self.__cl_y0 = y0_all
        self.__cl_y1 = y1_all
        cl_h = max(0, y1_all - y0_all)
        self.__cl_h = cl_h
        if cl_h > 0:
            cl_meta: list[tuple[int, int, int, float, tuple[np.ndarray, ...]]] = []
            for cl, (y0, y1, rw) in zip(self.__clouds, cl_bounds):
                rh = y1 - y0
                if rh <= 0:
                    continue
                inv_ry = np.float32(1.0 / max(1.0, cl[3]))
                inv_rx = np.float32(1.0 / max(1.0, cl[2]))
                ys = self.__sky_y_1d[y0:y1]
                rem_y = (_F32_ONE - ((ys - np.float32(cl[1])) * inv_ry) ** 2)[:, np.newaxis]
                ox = np.arange(rw, dtype=np.float32)[np.newaxis, :]
                stamps: list[np.ndarray] = []
                for p in range(32):
                    cx_loc = np.float32(cl[2] + p / 32.0)
                    dx = (ox - cx_loc) * inv_rx
                    st = np.maximum(_F32_ZERO, rem_y - dx * dx) ** _F32_135
                    stamps.append(np.ascontiguousarray(st, dtype=np.float32))
                cl_meta.append((y0 - y0_all, y1 - y0_all, rw, cl[2], tuple(stamps)))
            self.__cl_meta = tuple(cl_meta)
            self.__cl_keep = np.empty((cl_h, w), dtype=np.float32)
            self.__cl_keep_3d = self.__cl_keep[:, :, np.newaxis]
            self.__cl_keep_col = self.__cl_keep.reshape(cl_h * w, 1)
            self.__cl_col_2d = np.empty((1, 3), dtype=np.float32)
            self.__cl_tmp_rgb = np.empty((cl_h, w, 3), dtype=np.float32)
            self.__cl_tmp_rgb_flat = self.__cl_tmp_rgb.reshape(cl_h * w, 3)

    def __init_vehicles_and_wildlife(self):
        w = self.__w
        h = self.__h
        sky_h = self.__ground_y

        # Elevated monorail train (runs briskly across Epochs 2, 3, and 4)
        self.__monorail: dict[str, Any] = {
            'x': -14.0,
            'dir': 1,
            'speed': 13.0 * (w / 64.0),
            'length': 14 if w >= 48 else 8,
            'cooldown': 0.25,
            'active': False,
        }

        # Waterfront street cars: [x, dir, speed]
        self.__street_cars: list[list[float]] = []
        num_cars = 6 if w >= 48 else 3
        for i in range(num_cars):
            d = 1.0 if i % 2 == 0 else -1.0
            self.__street_cars.append([
                random.uniform(0.0, float(w)),
                d,
                random.uniform(6.5, 11.5) * (w / 64.0),
            ])

        # Flying sky-traffic lanes for Epoch 3: [x, y, dir, speed, r, g, b, bob_phase]
        self.__flyers: list[list[float]] = []
        num_flyers = 7 if w >= 48 else 3
        for i in range(num_flyers):
            d = 1.0 if i % 2 == 0 else -1.0
            lane_y = random.uniform(max(3.5, sky_h * 0.24), max(5.0, self.__viaduct_y - 2.5))
            col = random.choice([
                (0.0, 248.0, 255.0),
                (255.0, 56.0, 188.0),
                (255.0, 214.0, 74.0),
                (82.0, 255.0, 178.0),
            ])
            self.__flyers.append([
                random.uniform(0.0, float(w)),
                lane_y,
                d,
                random.uniform(11.5, 18.5) * (w / 64.0),
                col[0],
                col[1],
                col[2],
                random.uniform(0.0, 2.0 * math.pi),
            ])

        # Drifting white birds: [x, y, vx, phase, amp]
        self.__birds: list[list[float]] = []
        num_birds = 5 if w >= 48 else 3
        for _ in range(num_birds):
            self.__birds.append([
                random.uniform(0.0, float(w)),
                random.uniform(1.5, max(3.0, sky_h * 0.36)),
                random.uniform(3.4, 5.6) * (w / 64.0),
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(0.5, 1.2),
            ])

        # Graceful solarpunk airship-blimp (Epoch 4)
        self.__blimp: dict[str, float] = {
            'x': w * 0.16,
            'y': max(2.2, sky_h * 0.15),
            'vx': 2.4 * (w / 64.0),
            'phase': random.uniform(0.0, 2.0 * math.pi),
        }

        # Bioluminescent fireflies / spores: [x, y, vx, vy, phase, speed]
        self.__fireflies: list[list[float]] = []
        num_ff = 10 if w >= 48 else 5
        for _ in range(num_ff):
            self.__fireflies.append([
                random.uniform(1.0, float(w - 2)),
                random.uniform(max(4.0, sky_h * 0.38), float(h - 2)),
                random.uniform(-1.6, 1.6),
                random.uniform(-0.8, 0.8),
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(2.0, 4.2),
            ])

    def __make_hill_profile(self, rng: random.Random) -> np.ndarray:
        w = self.__w
        h_scale = self.__h / 32.0
        p1 = rng.uniform(0.0, 2.0 * math.pi)
        p2 = rng.uniform(0.0, 2.0 * math.pi)
        peak_l = rng.uniform(0.14, 0.28)
        peak_r = rng.uniform(0.72, 0.88)
        hills = np.zeros(w, dtype=np.float32)
        for x in range(w):
            nx = x / max(1.0, float(w - 1))
            elev = (
                1.8
                + 2.8 * math.exp(-((nx - peak_l) / 0.20) ** 2)
                + 3.2 * math.exp(-((nx - peak_r) / 0.22) ** 2)
                + 0.85 * math.sin(nx * 6.5 + p1)
                + 0.40 * math.sin(nx * 13.0 + p2)
            ) * h_scale
            hills[x] = _clamp(elev, 1.0, max(2.0, self.__ground_y * 0.32))
        return hills

    def __rebuild_hill_indices(self):
        """Precompute flat pixel indices for the static hill ridge (used 96%+ of each cycle)."""
        w = self.__w
        ground_y = self.__ground_y
        crest_idx: list[int] = []
        body_idx: list[int] = []
        for x in range(w):
            top_y = max(2, ground_y - int(round(float(self.__hill_profile[x]))))
            if top_y < ground_y:
                crest_idx.append(top_y * w + x)
                for y in range(top_y + 1, ground_y):
                    body_idx.append(y * w + x)
        self.__hill_crest_idx = np.array(crest_idx, dtype=np.intp)
        self.__hill_body_idx = np.array(body_idx, dtype=np.intp)

    def __build_civilization(self, seed: int, use_existing_hills: bool = False):
        """Procedurally lay out a sculpted skyline with dramatic height rhythm, plazas, cranes, neon & bridges."""
        rng = random.Random(seed)
        w = self.__w
        ground_y = self.__ground_y
        prom_y = self.__promenade_y
        small = self.__small

        if not use_existing_hills:
            self.__hill_profile = self.__next_hill_profile.copy()
            self.__next_hill_profile = self.__make_hill_profile(random.Random(seed + 7919))
        self.__rebuild_hill_indices()

        self.__civ_neon_shift = rng.randrange(len(self._NEON_PALETTES))
        # Rich celebratory firework salvos across Epoch 3 (including a burst visible near 3.28-3.34 and 3.56-3.64!)
        self.__fw_schedule = [3.16, 3.26, 3.44, 3.55, 3.72]
        self.__fw_schedule_idx = 0

        # 1. Partition x = 2..w-3 into sculptural foreground lots with breathing gaps & waterfront plaza
        lots: list[dict[str, Any]] = []
        x = 2 if not small else 1
        max_x = w - (2 if not small else 1)

        dock_zone_x = int(round(w * rng.uniform(0.16, 0.32))) if rng.random() < 0.5 else int(round(w * rng.uniform(0.64, 0.80)))
        self.__dock_x = _clamp(float(dock_zone_x), 4.0, float(w - 6))
        self.__dock_w = 5 if not small else 3

        # Sculpted Manhattan / Neo-Tokyo twin-cluster skyline envelope:
        # Dramatic peak cluster + secondary peak + low harborfront edges & sky breathing room!
        peak_a = rng.uniform(0.28, 0.42)
        peak_b = rng.uniform(0.60, 0.74)

        lot_slot = 0
        while x < max_x - 2:
            if not small:
                lw = rng.choices([3, 4, 5, 6], weights=[0.24, 0.40, 0.24, 0.12], k=1)[0]
            else:
                lw = rng.choices([3, 4], weights=[0.65, 0.35], k=1)[0]
            if x + lw > max_x:
                lw = max_x - x
            if lw < 2:
                break

            cx_norm = (x + lw * 0.5) / float(w)
            # Strong height variation so hero spires tower dramatically above mid-rises & low flanks!
            cluster_a = math.exp(-((cx_norm - peak_a) / 0.14) ** 2)
            cluster_b = 0.86 * math.exp(-((cx_norm - peak_b) / 0.15) ** 2)
            env = 0.16 + 0.84 * max(cluster_a, cluster_b)
            # Alternating rhythm bonus so neighboring buildings always step cleanly in height
            rhythm = 1.12 if (lot_slot % 2 == 0) else 0.78
            env = _clamp(env * rhythm * rng.uniform(0.90, 1.08), 0.18, 1.0)

            max_avail_h = max(6.0, float(ground_y - 5))  # leaves 4-5px open sky above tallest roof for spires/fireworks!
            town_h = max(3, int(round(max_avail_h * (0.16 + 0.26 * env))))
            deco_h = max(town_h + 2, int(round(max_avail_h * (0.26 + 0.52 * env))))
            metro_h = max(deco_h + 1, int(round(max_avail_h * (0.30 + 0.68 * env))))
            metro_h = min(int(ground_y - 5), metro_h)
            deco_h = min(metro_h, deco_h)

            brick_col = rng.choice([
                (178.0, 82.0, 62.0),   # Terracotta brick
                (156.0, 72.0, 64.0),   # Deep red brick
                (188.0, 128.0, 82.0),  # Warm ochre sandstone
                (164.0, 112.0, 84.0),  # Brownstone
                (148.0, 98.0, 74.0),   # Umber rowhouse
            ])
            deco_col = rng.choice([
                (170.0, 150.0, 116.0),  # Limestone champagne
                (132.0, 142.0, 160.0),  # Art Deco slate
                (182.0, 146.0, 102.0),  # Golden sandstone
                (116.0, 130.0, 150.0),  # Steel granite
            ])
            metro_col = rng.choice([
                (18.0, 24.0, 44.0),     # Deep cobalt glass
                (22.0, 20.0, 44.0),     # Cyber indigo steel
                (16.0, 28.0, 46.0),     # Midnight teal steel
                (26.0, 22.0, 42.0),     # Shadow plum steel
            ])
            # Rich sunlit sandstone, warm ivory-gold, and seafoam glass for Solarpunk (never washed-out white!)
            solar_col = rng.choice([
                (188.0, 174.0, 138.0),  # Sunlit golden limestone
                (138.0, 176.0, 168.0),  # Seafoam botanical glass
                (198.0, 168.0, 126.0),  # Warm solarpunk sandstone
                (146.0, 172.0, 186.0),  # Sky-tinted eco glass
            ])

            roof_style = rng.choice([
                'stepped_deco',
                'stepped_deco',
                'slanted_cyber',
                'twin_spire',
                'dome_crown',
                'flat_helipad',
            ])
            if lw < 4 and roof_style == 'twin_spire':
                roof_style = 'stepped_deco'

            # Preserve exact RNG draw order for windows, then pack even/odd parity slices for cached vectorized rendering!
            win_phases_raw = [[rng.uniform(0.0, 2.0 * math.pi) for _ in range(lw)] for _ in range(ground_y)]
            win_thresh_raw = [[rng.random() for _ in range(lw)] for _ in range(ground_y)]
            win_tints_raw = [[rng.randrange(4) for _ in range(lw)] for _ in range(ground_y)]

            if lw == 2:
                win_cols: tuple[int, ...] = (0, 1)
            elif lw == 3:
                win_cols = (1,)
            else:
                win_cols = tuple(range(1, lw, 2))

            win_by_parity: list[tuple[list[int], list[int], list[float], list[float], list[float], list[int]]] = [
                ([], [], [], [], [], []),
                ([], [], [], [], [], []),
            ]
            for wy in range(0, prom_y - 1):
                bucket = win_by_parity[wy & 1]
                for ci in win_cols:
                    ph = win_phases_raw[wy][ci]
                    bucket[0].append(wy)
                    bucket[1].append(wy * w + x + ci)
                    bucket[2].append(win_thresh_raw[wy][ci])
                    bucket[3].append(math.sin(ph))
                    bucket[4].append(math.cos(ph))
                    bucket[5].append(win_tints_raw[wy][ci])
            win_parity_np = (
                (
                    win_by_parity[0][0],
                    np.array(win_by_parity[0][1], dtype=np.intp),
                    np.array(win_by_parity[0][2], dtype=np.float32),
                    np.array([win_by_parity[0][3], win_by_parity[0][4]], dtype=np.float32),
                    np.array(win_by_parity[0][5], dtype=np.intp),
                ),
                (
                    win_by_parity[1][0],
                    np.array(win_by_parity[1][1], dtype=np.intp),
                    np.array(win_by_parity[1][2], dtype=np.float32),
                    np.array([win_by_parity[1][3], win_by_parity[1][4]], dtype=np.float32),
                    np.array(win_by_parity[1][5], dtype=np.intp),
                ),
            )

            rect_px = (np.arange(prom_y, dtype=np.intp)[:, np.newaxis] * w + np.arange(x, x + lw, dtype=np.intp)[np.newaxis, :])
            rect_slot = np.empty((0, 0), dtype=np.intp)

            vine_len = [rng.uniform(0.24, 0.78) for _ in range(lw)]
            blossom_col = rng.choice([
                (255.0, 126.0, 196.0),  # Sakura pink
                (255.0, 224.0, 74.0),   # Sunburst gold
                (96.0, 255.0, 202.0),   # Bioluminescent mint
                (255.0, 168.0, 108.0),  # Apricot blossom
            ])

            lots.append({
                'x0': x,
                'w': lw,
                'env': env,
                'town_h': town_h,
                'deco_h': deco_h,
                'metro_h': metro_h,
                'brick_col': brick_col,
                'deco_col': deco_col,
                'metro_col': metro_col,
                'solar_col': solar_col,
                'roof_style': roof_style,
                'has_gable': (lw >= 3 and rng.random() < 0.45),
                'has_spire': (env > 0.56 and rng.random() < 0.78),
                'spire_h': rng.randint(2, 4) if not small else rng.randint(1, 2),
                'beacon_phase': rng.uniform(0.0, 2.0 * math.pi),
                'beacon_col': (255.0, 36.0, 44.0) if rng.random() < 0.70 else (48.0, 244.0, 255.0),
                'is_clocktower': False,
                'has_cottage': False,
                'cottage_start': 0.0,
                'cottage_roof': rng.choice([
                    (196.0, 72.0, 54.0),
                    (174.0, 96.0, 56.0),
                    (86.0, 118.0, 156.0),
                ]),
                'chimney_side': rng.choice([0, 1]),
                'town_start': rng.uniform(1.00, 1.48),
                'deco_start': rng.uniform(1.92, 2.48),
                'metro_start': rng.uniform(2.86, 3.30),
                'reclaim_start': rng.uniform(5.28, 5.56),
                'win_parity': win_parity_np,
                'rect_px': rect_px,
                'rect_slot': rect_slot,
                'neon': None,
                'vine_len': vine_len,
                'blossom_col': blossom_col,
                'solar_ring': (env > 0.62 and not small),
                'smoke_timer': rng.uniform(0.08, 0.50),
                'cur_h': 0.0,
            })

            # Deliberate 1–3px sky-channels & waterfront plazas so towers, sky-bridges,
            # and the elevated monorail breathe clearly!
            if not small:
                if lot_slot in (2, 6):
                    gap = rng.choice([2, 3])
                else:
                    gap = rng.choices([1, 2], weights=[0.74, 0.26], k=1)[0]
            else:
                gap = 1
            x += lw + gap
            lot_slot += 1

        # Designate 1 iconic hero Clocktower / Steeple (tallest town landmark in Epochs 1..2!)
        if lots:
            mid_candidates = [
                i for i, lt in enumerate(lots)
                if lt['w'] >= 3 and 0.24 * w <= lt['x0'] <= 0.72 * w
            ]
            ct_idx = rng.choice(mid_candidates) if mid_candidates else len(lots) // 2
            lots[ct_idx]['is_clocktower'] = True
            lots[ct_idx]['town_h'] = min(ground_y - 6, max(lots[ct_idx]['town_h'] + (4 if not small else 2), 9 if not small else 6))
            lots[ct_idx]['town_start'] = 1.04

            # Designate 1 early_build lot for the Warm-Up Hook (era_pos 0.78..0.95)
            early_candidates = [
                i for i, lt in enumerate(lots)
                if i != ct_idx and 0.26 * w <= lt['x0'] <= 0.72 * w
            ]
            early_idx = rng.choice(early_candidates) if early_candidates else 0
            lots[early_idx]['town_start'] = 0.54
            lots[early_idx]['town_h'] = max(lots[early_idx]['town_h'], 7 if not small else 4)

            # Ensure top 2 hero towers are dramatically tall & spire-crowned!
            hero_sorted = sorted(range(len(lots)), key=lambda i: lots[i]['env'], reverse=True)
            for rank, h_idx in enumerate(hero_sorted[:2]):
                target_mh = int(ground_y - (5 if rank == 0 else 7)) if not small else int(ground_y - 4)
                lots[h_idx]['metro_h'] = max(lots[h_idx]['metro_h'], target_mh)
                lots[h_idx]['deco_h'] = max(lots[h_idx]['deco_h'], target_mh - (2 if not small else 1))
                lots[h_idx]['has_spire'] = True
                lots[h_idx]['spire_h'] = (4 if rank == 0 else 3) if not small else 2
                lots[h_idx]['solar_ring'] = not small

            # Designate 3 well-spaced cottages for Epoch 0
            cottage_indices: list[int] = []
            cottage_order = [i for i in range(len(lots)) if i != early_idx]
            rng.shuffle(cottage_order)
            target_cottages = 3 if not small else 2
            for idx in cottage_order:
                cx = lots[idx]['x0'] + lots[idx]['w'] * 0.5
                if any(abs(cx - (lots[ci]['x0'] + lots[ci]['w'] * 0.5)) < (10 if not small else 6)
                       for ci in cottage_indices):
                    continue
                cottage_indices.append(idx)
                lots[idx]['has_cottage'] = True
                lots[idx]['cottage_start'] = 0.04 + 0.14 * (len(cottage_indices) - 1)
                if len(cottage_indices) >= target_cottages:
                    break

            # Designate 4-5 vivid Neon Billboards on well-spaced foreground towers (guaranteed cyan, magenta, amber, mint!)
            neon_candidates = sorted(
                range(len(lots)),
                key=lambda i: lots[i]['metro_h'] + (1.4 if lots[i]['w'] >= 4 else 0.0),
                reverse=True,
            )
            neon_chosen: list[int] = []
            max_neons = 5 if not small else 3
            for idx in neon_candidates:
                lt = lots[idx]
                if lt['metro_h'] < (8 if not small else 5):
                    continue
                cx = lt['x0'] + lt['w'] * 0.5
                if any(abs(cx - (lots[ni]['x0'] + lots[ni]['w'] * 0.5)) < (8 if not small else 5)
                       for ni in neon_chosen):
                    continue
                # Cycle through Cyan, Magenta, Amber, Mint first so every Neon Metropolis pops!
                pal = self._NEON_PALETTES[len(neon_chosen) % len(self._NEON_PALETTES)]
                if lt['w'] >= 5:
                    sw = rng.choice([3, 4])
                    sh = rng.choice([2, 3])
                    mode = rng.choice(['marquee', 'bars', 'pulse'])
                elif lt['w'] == 4:
                    sw = 3
                    sh = rng.choice([2, 3])
                    mode = rng.choice(['marquee', 'pulse', 'bars'])
                else:
                    sw = 2
                    sh = 3 if not small else 2
                    mode = 'vertical'

                sign_y_off = rng.randint(2, max(2, min(4, lt['metro_h'] - sh - 2)))
                lt['neon'] = {
                    'sw': min(sw, lt['w']),
                    'sh': sh,
                    'x_off': max(0, (lt['w'] - min(sw, lt['w'])) // 2),
                    'y_off': sign_y_off,
                    'col_a': pal[0],
                    'col_b': pal[1],
                    'mode': mode,
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'speed': rng.uniform(3.2, 5.6),
                }
                neon_chosen.append(idx)
                if len(neon_chosen) >= max_neons:
                    break

            # Dynamic construction cranes smoothly tied to hero building windows
            self.__cranes: list[dict[str, Any]] = []
            # Crane 0: Warm-up hook active crane on early_idx (0.52..1.48)
            self.__cranes.append({
                'lot_idx': early_idx,
                'start_era': 0.52,
                'end_era': 1.48,
                'jib_dir': 1 if lots[early_idx]['x0'] < w * 0.55 else -1,
                'jib_len': 6 if not small else 4,
                'mast_extra': 5 if not small else 3,
                'phase': rng.uniform(0.0, 2.0 * math.pi),
                'weld_timer': 0.04,
            })

            # Crane 1: Town expansion crane (1.05..1.98)
            c1_cands = [i for i in range(len(lots)) if i != early_idx and i != ct_idx]
            if c1_cands:
                c1_idx = rng.choice(c1_cands)
                self.__cranes.append({
                    'lot_idx': c1_idx,
                    'start_era': 1.05,
                    'end_era': 1.98,
                    'jib_dir': -1 if lots[c1_idx]['x0'] > w * 0.45 else 1,
                    'jib_len': 6 if not small else 4,
                    'mast_extra': 5 if not small else 3,
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'weld_timer': 0.14,
                })

            # Cranes 2 & 3: Art Deco skyscraper boom cranes (1.92..3.08)
            if len(hero_sorted) >= 2:
                for k, (s_era, e_era) in enumerate(((1.92, 2.86), (2.22, 3.08))):
                    t_idx = hero_sorted[k]
                    self.__cranes.append({
                        'lot_idx': t_idx,
                        'start_era': s_era,
                        'end_era': e_era,
                        'jib_dir': 1 if (k == 0 and lots[t_idx]['x0'] < w * 0.62) else -1,
                        'jib_len': 7 if not small else 4,
                        'mast_extra': 5 if not small else 3,
                        'phase': rng.uniform(0.0, 2.0 * math.pi),
                        'weld_timer': 0.12,
                    })

            # Graceful Solarpunk Sky-Bridges spanning across open gaps between neighboring towers!
            self.__sky_bridges: list[dict[str, Any]] = []
            for i in range(len(lots) - 1):
                la = lots[i]
                lb = lots[i + 1]
                shared_h = min(la['metro_h'], lb['metro_h'])
                gap_w = lb['x0'] - (la['x0'] + la['w'])
                if shared_h >= (8 if not small else 5) and (gap_w >= 2 or rng.random() < 0.65):
                    bridge_h = int(round(shared_h * rng.uniform(0.58, 0.78)))
                    bridge_y = self.__promenade_y - bridge_h
                    if abs(bridge_y - self.__viaduct_y) <= 2:
                        bridge_y = max(5, self.__viaduct_y - 4)
                    self.__sky_bridges.append({
                        'x0': la['x0'] + la['w'] - 1,
                        'x1': lb['x0'],
                        'y': bridge_y,
                        'delay': rng.uniform(4.02, 4.30),
                        'phase': rng.uniform(0.0, 2.0 * math.pi),
                    })
            if not small and len(self.__sky_bridges) < 3 and len(lots) >= 4:
                for i in range(1, min(len(lots) - 1, 5)):
                    la = lots[i]
                    lb = lots[i + 1]
                    by = max(6, min(self.__viaduct_y - 4, self.__promenade_y - min(la['metro_h'], lb['metro_h']) + 2))
                    self.__sky_bridges.append({
                        'x0': la['x0'] + la['w'] - 1,
                        'x1': lb['x0'],
                        'y': by,
                        'delay': 4.06 + 0.08 * i,
                        'phase': rng.uniform(0.0, 2.0 * math.pi),
                    })

        self.__lots = lots
        n_lots = len(lots)
        # Contiguous palette layout: [0..n_lots)=lit, [n_lots..2*n_lots)=mid, [2*n_lots..3*n_lots)=shd, [-1]=ct
        for lot_idx, lt in enumerate(lots):
            lw = lt['w']
            rs = np.full((prom_y, lw), n_lots + lot_idx, dtype=np.intp)
            rs[:, 0] = lot_idx
            if lw >= 3:
                rs[:, lw - 1] = 2 * n_lots + lot_idx
            lt['rect_slot'] = rs

        if n_lots:
            lot_brick = np.array([lt['brick_col'] for lt in lots], dtype=np.float32)
            lot_brick_n = np.empty((n_lots, 3), dtype=np.float32)
            lot_brick_n[:, 0] = lot_brick[:, 0] * np.float32(0.24)
            lot_brick_n[:, 1] = lot_brick[:, 1] * np.float32(0.23)
            lot_brick_n[:, 2] = lot_brick[:, 2] * np.float32(0.32) + np.float32(12.0)
            lot_deco = np.array([lt['deco_col'] for lt in lots], dtype=np.float32)
            lot_metro = np.array([lt['metro_col'] for lt in lots], dtype=np.float32)
            lot_solar = np.array([lt['solar_col'] for lt in lots], dtype=np.float32)
            self.__lot_mat = np.vstack([
                lot_brick.ravel(),
                lot_brick_n.ravel(),
                lot_deco.ravel(),
                lot_metro.ravel(),
                lot_solar.ravel(),
            ]).astype(np.float32)
        else:
            self.__lot_mat = np.zeros((5, 0), dtype=np.float32)
        self.__lot_c5 = np.empty(5, dtype=np.float32)
        self.__bldg_pal = np.empty((n_lots * 3 + 1, 3), dtype=np.float32)
        self.__bldg_lit = self.__bldg_pal[0:n_lots]
        self.__bldg_mid = self.__bldg_pal[n_lots : 2 * n_lots]
        self.__bldg_mid_1d = self.__bldg_mid.ravel()
        self.__bldg_shd = self.__bldg_pal[2 * n_lots : 3 * n_lots]
        self.__bldg_c_const = np.empty(3, dtype=np.float32)
        self.__bldg_cache_key: Any = None
        self.__bldg_cache_data: Any = None

        # Precompute civilization-wide static 2D vine/moss/canopy tables (ZERO rebuilds as ruins shrink!)
        max_vh = max(1, prom_y - 3)
        col_lot_l: list[int] = []
        col_x_l: list[int] = []
        col_vl_lo_l: list[float] = []
        col_vl_hi_l: list[float] = []
        col_can92_l: list[bool] = []
        col_ci_l: list[int] = []
        col_x0_l: list[int] = []
        blossom_cols: list[tuple[int, int, int, int, float, float, float]] = []
        for lot_idx, lt in enumerate(lots):
            x0 = lt['x0']
            lw = lt['w']
            mid_ci = lw // 2
            x0_even = (x0 & 1) == 0
            vl = lt['vine_len']
            bc_r, bc_g, bc_b = lt['blossom_col']
            for ci in range(lw):
                vx = x0 + ci
                is_mid = (lw >= 4) and (ci == mid_ci) and x0_even
                col_lot_l.append(lot_idx)
                col_x_l.append(vx)
                col_ci_l.append(ci)
                col_x0_l.append(x0)
                col_vl_lo_l.append(0.0 if is_mid else vl[ci])
                col_vl_hi_l.append((vl[ci] * 0.42) if is_mid else vl[ci])
                col_can92_l.append((lw >= 4) and (ci == 0 or ci == lw - 1) and ((ci & 1) == 1))
                blossom_cols.append((lot_idx, vx, ci, x0, bc_r, bc_g, bc_b))
        n_cols = len(col_lot_l)
        self.__civ_n_cols = n_cols
        self.__civ_col_lot = np.array(col_lot_l, dtype=np.intp)
        self.__civ_col_x_1d = np.array(col_x_l, dtype=np.intp)
        self.__civ_col_x_2d = self.__civ_col_x_1d[np.newaxis, :]
        self.__civ_col_vl_lo = np.array(col_vl_lo_l, dtype=np.float32)
        self.__civ_col_vl_hi = np.array(col_vl_hi_l, dtype=np.float32)
        self.__civ_col_can92 = np.array(col_can92_l, dtype=bool)
        self.__civ_blossom_cols = tuple(blossom_cols)
        self.__civ_v_dy = np.arange(max_vh, dtype=np.int32)[:, np.newaxis]
        self.__civ_v_dy_w = (np.arange(max_vh, dtype=np.intp) * w)[:, np.newaxis]
        col_ci_arr = np.array(col_ci_l, dtype=np.int32)[np.newaxis, :]
        col_x0_arr = np.array(col_x0_l, dtype=np.int32)[np.newaxis, :]
        self.__civ_v_parity = (((self.__civ_v_dy + col_ci_arr) & 1) == 0)
        self.__civ_v_not_parity = ~self.__civ_v_parity
        self.__civ_m_px = ((prom_y - 1 - self.__civ_v_dy.astype(np.intp)) * w + self.__civ_col_x_2d)
        self.__civ_m_valid_base = (((self.__civ_v_dy + col_ci_arr + col_x0_arr) & 1) == 0)
        self.__lot_avail_h = np.empty(n_lots, dtype=np.int32)
        self.__lot_top_y = np.empty(n_lots, dtype=np.intp)
        self.__civ_tmp_f = np.empty(n_cols, dtype=np.float32)
        self.__civ_max_lens = np.empty(n_cols, dtype=np.int32)
        self.__civ_moss_hs = np.empty(n_cols, dtype=np.int32)
        self.__vine_ty_key: Any = None
        self.__vine_ty_cache: Any = None
        self.__vine_ml_key: Any = None
        self.__vine_ml_cache: Any = None
        self.__vine_moss_key: Any = None
        self.__vine_moss_cache: Any = None
        self.__lot_h_params = tuple(
            (
                lt,
                lt['town_start'],
                lt['town_start'] + 0.42,
                lt['town_h'],
                lt['deco_start'],
                lt['deco_start'] + 0.48,
                lt['deco_h'] - lt['town_h'],
                lt['metro_start'],
                lt['metro_start'] + 0.42,
                lt['metro_h'] - lt['deco_h'],
                lt['reclaim_start'],
                lt['reclaim_start'] + 0.36,
            )
            for lt in lots
        )

        # 2. Background silhouette skyline towers (lower than hero peaks so sky breathes cleanly!)
        self.__bg_towers: list[dict[str, Any]] = []
        self.__bg_cache_key: Any = None
        self.__bg_cache_data: Any = None
        num_bg = 7 if not small else 4
        for i in range(num_bg):
            bx = int(round((i + rng.uniform(0.15, 0.75)) * (w / float(num_bg))))
            bw = rng.randint(3, 5) if not small else rng.randint(2, 3)
            bx = max(1, min(w - bw - 1, bx))
            cx_n = (bx + bw * 0.5) / float(w)
            b_env = 0.25 + 0.52 * math.exp(-((cx_n - 0.50) / 0.30) ** 2)
            bh = min(ground_y - 8, max(5, int(round((ground_y - 6) * b_env * rng.uniform(0.76, 1.02)))))
            start_era = rng.uniform(1.70, 2.35)
            reclaim_start = rng.uniform(5.12, 5.42)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            bx1 = min(w, bx + bw)
            # Precompute active static windows for even and odd wy parities (zero per-tick trig!)
            wins_even: list[tuple[int, int, float, float, float, float, float]] = []
            wins_odd: list[tuple[int, int, float, float, float, float, float]] = []
            for wy in range(2, ground_y - 1):
                target_list = wins_even if (wy & 1) == 0 else wins_odd
                for wx in range(bx, bx1, 2):
                    hval = math.sin(wx * 12.7 + wy * 31.1 + phase)
                    if hval > 0.22:
                        if hval > 0.54:
                            wr, wg, wb = 132.0, 112.0, 74.0
                        else:
                            wr, wg, wb = 68.0, 112.0, 142.0
                        target_list.append((
                            wy,
                            wy * w + wx,
                            wr,
                            wg,
                            wb,
                            math.sin(wx + wy),
                            math.cos(wx + wy),
                        ))
            self.__bg_towers.append({
                'x0': bx,
                'x1': bx1,
                'w': bw,
                'max_h': bh,
                'start_era': start_era,
                'reclaim_start': reclaim_start,
                'phase': phase,
                'wins_0': tuple(wins_even),
                'wins_1': tuple(wins_odd),
            })

        # 3. Waterfront streetlamps along promenade (y = ground_y - 2)
        self.__lamps: list[int] = []
        lamp_step = 7 if not small else 6
        for lx in range(3, w - 2, lamp_step):
            self.__lamps.append(lx)

        # 4. Solarpunk wind-turbines atop outer lower spires (clean silhouette against blue sky!)
        self.__turbines: list[dict[str, Any]] = []
        if lots:
            t_cands = [0, len(lots) - 1]
            for ti in t_cands:
                lt = lots[ti]
                self.__turbines.append({
                    'lot_idx': ti,
                    'x': lt['x0'] + lt['w'] * 0.5,
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'speed': rng.uniform(2.8, 4.0),
                })

    # ------------------------------------------------------------------
    # MAIN TICK & SIMULATION UPDATES
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        self.__cycle_time += dt

        cycle_total = 6.0 * self.__era_duration
        if self.__cycle_time >= cycle_total:
            self.__cycle_time -= cycle_total
            self.__civilization_idx += 1
            self.__build_civilization(seed=random.randint(1, 10**6), use_existing_hills=False)

        era_pos = self.__cycle_time / self.__era_duration

        # Cache per-lot continuous height once per tick for cranes, foreground, and turbines
        for lt, ts, ts1, th, ds, ds1, dh, ms, ms1, mh, rs, rs1 in self.__lot_h_params:
            if era_pos <= ts:
                bh = 0.0
            else:
                bh = th if era_pos >= ts1 else th * _smoothstep(ts, ts1, era_pos)
                if era_pos > ds:
                    bh += dh if era_pos >= ds1 else dh * _smoothstep(ds, ds1, era_pos)
                if era_pos > ms:
                    bh += mh if era_pos >= ms1 else mh * _smoothstep(ms, ms1, era_pos)
                if era_pos > rs:
                    bh *= (0.0 if era_pos >= rs1 else (1.0 - _smoothstep(rs, rs1, era_pos)))
            lt['cur_h'] = bh

        sky_pal, horiz_rgb, star_vis, sun_vis, moon_vis, night_lit = self.__sample_sky(era_pos)

        self.__update_particles_and_traffic(dt, era_pos)

        # --- RENDER PASS 1: ABOVE-WATER WORLD (y = 0 .. ground_y - 1) ---
        # (__render_sky_and_celestials overwrites the entire sky_view, and
        #  __render_water_reflection overwrites the entire water_view.)
        self.__render_sky_and_celestials(era_pos, sky_pal, star_vis, sun_vis, moon_vis)
        self.__render_clouds(era_pos, horiz_rgb, sun_vis)
        self.__render_fireworks()
        self.__render_birds_and_blimp(era_pos)
        self.__render_hills(era_pos, horiz_rgb, night_lit)
        self.__render_bg_skyline(era_pos, horiz_rgb, night_lit)
        self.__render_foreground_city(era_pos, night_lit)
        self.__render_sky_bridges_and_turbines(era_pos)
        # Render elevated sky-viaduct & monorail cleanly along the waterfront skyway!
        self.__render_viaduct_and_monorail(era_pos, night_lit)
        self.__render_cranes_and_sparks(era_pos)
        self.__render_smoke()
        self.__render_promenade_and_street(era_pos, night_lit)
        self.__render_flyers(era_pos)
        self.__render_reclaim_mist(era_pos, sky_pal[2])

        # --- RENDER PASS 2: REAL-TIME RIPPLED HARBOR REFLECTION (y = ground_y .. h - 1) ---
        self.__render_water_reflection(horiz_rgb, sun_vis, moon_vis, night_lit)

        # --- RENDER PASS 3: FOREGROUND DOCK PILINGS & FIREFLIES ---
        self.__render_dock_foreground(era_pos)
        self.__render_fireflies(era_pos)

        np.minimum(self.__canvas, _F32_255, out=self.__canvas)
        self._led_frame_player.play_frame(self.__canvas.astype(np.uint8))

    def __sample_sky(self, era_pos: float):
        p = _clamp(era_pos, 0.0, 6.0)
        pmv = self.__sky_pal_mv
        for p0, p1, inv_dp, pal0, dpal, h0, dh, s0, ds, sn0, dsn, mn0, dmn, nl0, dnl in self._SKY_SEGMENTS:
            if p0 <= p <= p1:
                u = (p - p0) * inv_dp
                u = u * u * (3.0 - 2.0 * u)
                pmv[0] = pal0[0] + dpal[0] * u
                pmv[1] = pal0[1] + dpal[1] * u
                pmv[2] = pal0[2] + dpal[2] * u
                pmv[3] = pal0[3] + dpal[3] * u
                pmv[4] = pal0[4] + dpal[4] * u
                pmv[5] = pal0[5] + dpal[5] * u
                hr = h0[0] + dh[0] * u
                hg = h0[1] + dh[1] * u
                hb = h0[2] + dh[2] * u
                pmv[6] = hr
                pmv[7] = hg
                pmv[8] = hb
                return self.__sky_pal, (hr, hg, hb), s0 + ds * u, sn0 + dsn * u, mn0 + dmn * u, nl0 + dnl * u
        seg = self._SKY_SEGMENTS[0]
        pal0 = seg[3]
        for k in range(9):
            pmv[k] = pal0[k]
        return self.__sky_pal, seg[5], seg[7], seg[9], seg[11], seg[13]

    def __update_particles_and_traffic(self, dt: float, era_pos: float):
        w = self.__w
        h = self.__h
        ground_y = self.__ground_y
        now = self.__time

        # 1. Clouds drift lazily across the sky: [x, y, rx, ry, vx]
        for cl in self.__clouds:
            cx = cl[0] + cl[4] * dt
            rx = cl[2]
            if cx > w + rx + 3.0:
                cx = -rx - 2.0
            cl[0] = cx

        # 2. Cottage chimney smoke puffs (Epoch 0 & early Epoch 1): [x, y, vx, vy, age, life, inv_life]
        if era_pos < 1.25:
            smoke_y = float(self.__promenade_y - (3.2 if h >= 24 else 2.2))
            for lt in self.__lots:
                if not lt['has_cottage']:
                    continue
                cot_vis = _smoothstep(lt['cottage_start'], lt['cottage_start'] + 0.14, era_pos)
                town_rep = _smoothstep(lt['town_start'], lt['town_start'] + 0.16, era_pos)
                if cot_vis > 0.65 and town_rep < 0.45:
                    lt['smoke_timer'] -= dt
                    if lt['smoke_timer'] <= 0.0:
                        lt['smoke_timer'] = random.uniform(0.36, 0.68)
                        cx = lt['x0'] + (lt['w'] - 1 if lt['chimney_side'] else 0) + 0.3
                        vx = random.uniform(0.7, 1.5)
                        vy = random.uniform(-2.2, -1.4)
                        life = random.uniform(1.6, 2.6)
                        self.__smoke_puffs.append([float(cx), smoke_y, vx, vy, 0.0, life, 1.0 / life])

        if self.__smoke_puffs:
            alive_smoke: list[list[float]] = []
            t22 = now * 2.2
            sin = math.sin
            for sf in self.__smoke_puffs:
                age = sf[4] + dt
                if age < sf[5]:
                    sf[4] = age
                    sf[0] += (sf[2] + 0.45 * sin(t22 + age * 3.0)) * dt
                    sf[1] += sf[3] * dt
                    alive_smoke.append(sf)
            self.__smoke_puffs = alive_smoke

        # 3. Welding sparks from active tower cranes: [x, y, vx, vy, age, life, inv_life, is_core]
        for cr in self.__cranes:
            if cr['start_era'] + 0.05 <= era_pos <= cr['end_era'] - 0.05:
                cr['weld_timer'] -= dt
                if cr['weld_timer'] <= 0.0:
                    cr['weld_timer'] = random.uniform(0.14, 0.30)
                    lt = self.__lots[cr['lot_idx']]
                    bh = lt['cur_h']
                    top_y = float(self.__promenade_y) - (bh if bh > 1.0 else 1.0)
                    wx = lt['x0'] + random.uniform(0.3, max(0.6, lt['w'] - 0.3))
                    clife = random.uniform(0.14, 0.24)
                    self.__weld_sparks.append([wx, top_y, 0.0, 0.0, 0.0, clife, 1.0 / clife, True])
                    n_sp = 5 if w >= 48 else 2
                    for _ in range(n_sp):
                        ang = random.uniform(-math.pi * 0.92, -math.pi * 0.08)
                        spd = random.uniform(3.4, 7.8)
                        slife = random.uniform(0.26, 0.48)
                        self.__weld_sparks.append([
                            wx, top_y, math.cos(ang) * spd, math.sin(ang) * spd, 0.0, slife, 1.0 / slife, False
                        ])

        if self.__weld_sparks:
            alive_weld: list[list[Any]] = []
            grav_dt = 16.0 * dt
            for sp in self.__weld_sparks:
                age = sp[4] + dt
                if age < sp[5]:
                    sp[4] = age
                    if not sp[7]:
                        sp[0] += sp[2] * dt
                        sp[1] += sp[3] * dt
                        sp[3] += grav_dt
                    alive_weld.append(sp)
            self.__weld_sparks = alive_weld

        # 4. Elevated monorail movement (active from Epoch 2.28 through Epoch 4)
        mono = self.__monorail
        viaduct_ready = _smoothstep(2.12, 2.34, era_pos) * (1.0 - _smoothstep(5.05, 5.25, era_pos))
        if viaduct_ready > 0.72:
            if not mono['active']:
                mono['cooldown'] -= dt
                if mono['cooldown'] <= 0.0:
                    mono['active'] = True
                    mono['dir'] = -mono['dir']
                    mono['x'] = -2.0 if mono['dir'] > 0 else float(w + 2)
                    base_spd = 15.8 if (2.95 <= era_pos <= 4.05) else 11.8
                    mono['speed'] = base_spd * (w / 64.0)
            else:
                mono['x'] += mono['dir'] * mono['speed'] * dt
                tail_x = mono['x'] - mono['dir'] * mono['length']
                if (mono['dir'] > 0 and tail_x > w + 4) or (mono['dir'] < 0 and tail_x < -4):
                    mono['active'] = False
                    mono['cooldown'] = random.uniform(0.85, 1.75)
        elif mono['active']:
            mono['x'] += mono['dir'] * mono['speed'] * dt
            tail_x = mono['x'] - mono['dir'] * mono['length']
            if (mono['dir'] > 0 and tail_x > w + 4) or (mono['dir'] < 0 and tail_x < -4):
                mono['active'] = False

        # 5. Street traffic & Neon flying traffic
        wf = float(w)
        for car in self.__street_cars:
            car[0] = (car[0] + car[1] * car[2] * dt) % wf

        for fl in self.__flyers:
            fl[0] = (fl[0] + fl[2] * fl[3] * dt) % wf

        # 6. Birds & Solarpunk airship-blimp
        w8 = float(w + 8)
        dt75 = dt * 7.5
        for bd in self.__birds:
            bd[0] = (bd[0] + bd[2] * dt) % w8
            bd[3] += dt75

        blimp = self.__blimp
        bx = blimp['x'] + blimp['vx'] * dt
        if bx > w + 10.0:
            bx = -10.0
        blimp['x'] = bx
        blimp['phase'] += dt * 1.4

        # 7. Celebratory Fireworks in Epoch 3 (Neon Metropolis)
        if self.__fw_flash > 0.0:
            self.__fw_flash = max(0.0, self.__fw_flash - dt * 2.4)
        if self.__fw_schedule_idx < len(self.__fw_schedule):
            if era_pos >= self.__fw_schedule[self.__fw_schedule_idx]:
                self.__launch_firework(self.__fw_schedule_idx)
                self.__fw_schedule_idx += 1

        if self.__fw_rockets:
            alive_rockets: list[dict[str, Any]] = []
            rk_g = 10.0 * dt
            for rk in self.__fw_rockets:
                rk['age'] += dt
                rk['prev_x'] = rk['x']
                rk['prev_y'] = rk['y']
                rk['x'] += rk['vx'] * dt
                rk['y'] += rk['vy'] * dt
                rk['vy'] += rk_g
                if rk['y'] <= rk['apex_y'] or rk['vy'] >= -1.0:
                    self.__burst_firework(rk)
                else:
                    alive_rockets.append(rk)
            self.__fw_rockets = alive_rockets

        if self.__fw_sparks:
            alive_fw: list[list[float]] = []
            drag_x = 1.0 - 1.35 * dt
            drag_y = 1.0 - 1.30 * dt
            grav_fw = 4.2 * dt
            for sp in self.__fw_sparks:
                age = sp[6] + dt
                if age < sp[7]:
                    sp[6] = age
                    x = sp[0]
                    y = sp[1]
                    sp[2] = x
                    sp[3] = y
                    vx = sp[4]
                    vy = sp[5]
                    sp[0] = x + vx * dt
                    sp[1] = y + vy * dt
                    sp[4] = vx * drag_x
                    sp[5] = vy * drag_y + grav_fw
                    alive_fw.append(sp)
            self.__fw_sparks = alive_fw

        # 8. Fireflies / floating botanical spores: [x, y, vx, vy, phase, speed]
        ff_min_y = ground_y * 0.36
        ff_max_x = float(w - 2)
        ff_max_y = float(h - 2)
        t14 = now * 1.4
        t19 = now * 1.9
        sin = math.sin
        cos = math.cos
        for ff in self.__fireflies:
            ph = ff[4]
            fx = ff[0] + (ff[2] + 0.8 * sin(t14 + ph)) * dt
            fy = ff[1] + (ff[3] + 0.5 * cos(t19 + ph)) * dt
            if fx < 1.0 or fx > ff_max_x:
                ff[2] = -ff[2]
                fx = 1.0 if fx < 1.0 else ff_max_x
            if fy < ff_min_y or fy > ff_max_y:
                ff[3] = -ff[3]
                fy = ff_min_y if fy < ff_min_y else ff_max_y
            ff[0] = fx
            ff[1] = fy

    def __launch_firework(self, idx: int):
        w = self.__w
        sky_h = self.__ground_y
        # Alternate bursts over left, center, and right open sky pockets above the skyline!
        zones = (0.20, 0.78, 0.48, 0.26, 0.72)
        zx = zones[idx % len(zones)]
        launch_x = _clamp(w * zx + random.uniform(-3.0, 3.0), w * 0.14, w * 0.86)
        apex_x = _clamp(launch_x + random.uniform(-3.5, 3.5), w * 0.14, w * 0.86)
        apex_y = random.uniform(max(2.0, sky_h * 0.12), max(3.5, sky_h * 0.25))
        flight_t = random.uniform(0.45, 0.62)
        start_y = float(sky_h - 4)
        vy = (apex_y - start_y - 0.5 * 10.0 * flight_t * flight_t) / flight_t
        vx = (apex_x - launch_x) / flight_t
        pal = self._FIREWORK_PALETTES[idx % len(self._FIREWORK_PALETTES)]
        self.__fw_rockets.append({
            'x': launch_x,
            'y': start_y,
            'prev_x': launch_x,
            'prev_y': start_y,
            'vx': vx,
            'vy': vy,
            'apex_y': apex_y,
            'age': 0.0,
            'palette': pal,
        })

    def __burst_firework(self, rocket: dict[str, Any]):
        cx, cy = rocket['x'], rocket['y']
        core_col, tail_col = rocket['palette']
        cr, cg, cb = core_col
        tr, tg, tb = tail_col
        self.__fw_flash = 1.0
        self.__fw_flash_pos = (cx, cy)
        self.__fw_flash_col[0] = cr
        self.__fw_flash_col[1] = cg
        self.__fw_flash_col[2] = cb

        count = 24 if self.__w >= 48 else 12
        max_spd = max(7.5, min(self.__w, self.__h) * 0.44)
        for i in range(count):
            ang = (2.0 * math.pi * i) / count + random.uniform(-0.10, 0.10)
            ring = 1.0 if (i % 2 == 0) else 0.54
            spd = max_spd * ring * random.uniform(0.86, 1.12)
            life = random.uniform(1.15, 1.65)
            # [x, y, prev_x, prev_y, vx, vy, age, life, inv_life, cr, cg, cb, tr, tg, tb]
            self.__fw_sparks.append([
                cx, cy, cx, cy,
                math.cos(ang) * spd, math.sin(ang) * spd * 0.85,
                0.0, life, 1.0 / life,
                cr, cg, cb, tr, tg, tb,
            ])

    # ------------------------------------------------------------------
    # RENDER PASSES (ABOVE WATER)
    # ------------------------------------------------------------------

    @staticmethod
    def __make_halo_lut(r2: float) -> tuple[np.ndarray, int]:
        """Precompute a 32-phase 1D Gaussian lookup table for zero-exp separable halos."""
        inv_r2 = np.float32(-1.0 / r2)
        lut_r = int(math.ceil(math.sqrt(r2 * 6.5))) + 1
        offs = np.arange(-lut_r, lut_r + 1, dtype=np.float32)
        lut = np.empty((32, 2 * lut_r + 1, 1), dtype=np.float32)
        for p in range(32):
            dd = offs - np.float32(p / 32.0)
            lut[p, :, 0] = np.exp(dd * dd * inv_r2)
        return lut, lut_r

    def __add_separable_halo(
        self,
        cx: float,
        cy: float,
        halo_lut: tuple[np.ndarray, int],
        cr: float,
        cg: float,
        cb: float,
    ):
        """Add an exact radial Gaussian halo within tight bounding box via 32-phase 1D LUT + outer product."""
        lut_col, lut_r = halo_lut
        w = self.__w
        sky_h = self.__ground_y
        ix = math.floor(cx)
        px = int((cx - ix) * 32.0 + 0.5)
        if px == 32:
            ix += 1
            px = 0
        iy = math.floor(cy)
        py = int((cy - iy) * 32.0 + 0.5)
        if py == 32:
            iy += 1
            py = 0

        x_base = ix - lut_r
        y_base = iy - lut_r
        x0 = 0 if x_base < 0 else x_base
        x1 = w if ix + lut_r + 1 > w else ix + lut_r + 1
        y0 = 0 if y_base < 0 else y_base
        y1 = sky_h if iy + lut_r + 1 > sky_h else iy + lut_r + 1
        if x0 >= x1 or y0 >= y1:
            return

        bw = x1 - x0
        bh = y1 - y0
        lx0 = x0 - x_base
        ly0 = y0 - y_base
        hcol = self.__halo_col
        hcol[0] = cr
        hcol[1] = cg
        hcol[2] = cb
        row_rgb = self.__halo_row_rgb[:bw]
        np.multiply(lut_col[px, lx0 : lx0 + bw], hcol, out=row_rgb)
        if x0 == 0 and x1 == w and y0 == 0 and y1 == sky_h:
            np.matmul(lut_col[py, ly0 : ly0 + bh], self.__halo_row_1d, out=self.__buf_sky_rgb_2d)
            self.__sky_view += self.__buf_sky_rgb
        else:
            n3 = bh * bw * 3
            out_2d = self.__buf_sky_rgb_1d[:n3].reshape(bh, bw * 3)
            np.matmul(lut_col[py, ly0 : ly0 + bh], row_rgb.reshape(1, bw * 3), out=out_2d)
            self.__sky_view[y0:y1, x0:x1] += out_2d.reshape(bh, bw, 3)

    def __render_sky_and_celestials(
        self,
        era_pos: float,
        sky_pal: np.ndarray,
        star_vis: float,
        sun_vis: float,
        moon_vis: float,
    ):
        sky_h = self.__ground_y
        w = self.__w
        w3 = self.__w3
        now = self.__time
        sky_view = self.__sky_view

        # 1. Smooth 3-stop vertical sky gradient via 1 tiny SGEMM
        np.matmul(self.__sky_grad_w, sky_pal, out=self.__sky_grad_2d)
        sky_view[:] = self.__sky_grad_col

        # 2. Subtle neon urban skyglow rising behind the metropolis in Epoch 3 (2 tiny SGEMMs!)
        neon_glow = _smoothstep(2.65, 3.25, era_pos) * (1.0 - _smoothstep(3.85, 4.25, era_pos))
        if neon_glow > 0.01 and self.__neon_y0 < sky_h:
            t35 = now * 0.35
            c3 = self.__neon_c3
            c3[0] = math.cos(t35) * neon_glow
            c3[1] = math.sin(t35) * neon_glow
            c3[2] = neon_glow
            np.matmul(c3, self.__neon_row_mat, out=self.__neon_row_1d[0])
            np.matmul(self.__neon_y_band, self.__neon_row_1d, out=self.__neon_out_2d)
            sky_view[self.__neon_y0 :] += self.__neon_out

        # 3. Warm diagonal sunbeams during radiant Solarpunk morning (Epoch 4)
        solar_rays = _smoothstep(4.25, 4.65, era_pos) * (1.0 - _smoothstep(4.92, 5.20, era_pos))
        if solar_rays > 0.02:
            c3 = self.__solar_ray_c3
            c3[0] = math.cos(now * 0.25)
            c3[1] = math.sin(now * 0.25)
            buf = self.__buf_sky_1
            np.matmul(c3, self.__solar_ray_mat, out=self.__buf_sky_1_1d)
            np.maximum(buf, _F32_ZERO, out=buf)
            np.multiply(buf, buf, out=self.__buf_sky_2)
            buf *= self.__buf_sky_2
            sr_col = self.__solar_ray_col_2d
            sr_col[0, 0] = 255.0 * solar_rays
            sr_col[0, 1] = 232.0 * solar_rays
            sr_col[0, 2] = 154.0 * solar_rays
            np.matmul(self.__buf_sky_1_col, sr_col, out=self.__buf_sky_rgb_flat)
            self.__sky_flat += self.__buf_sky_rgb_flat

        # 4. Firework sky bloom illumination (tight separable Gaussian LUT)
        if self.__fw_flash > 0.02:
            fx, fy = self.__fw_flash_pos
            fsc = (self.__fw_flash ** 1.5) * 0.48
            fc = self.__fw_flash_col
            self.__add_separable_halo(
                fx, fy, self.__fw_halo_lut, float(fc[0]) * fsc, float(fc[1]) * fsc, float(fc[2]) * fsc
            )

        # 5. Twinkling stars (direct memoryview write)
        if star_vis > 0.04:
            mv = self.__canvas_mv
            sin = math.sin
            for idx1d, r0, g0, b0, phase, speed in self.__stars:
                b = (0.58 + 0.42 * sin(now * speed + phase)) * star_vis
                mv[idx1d] += r0 * b
                mv[idx1d + 1] += g0 * b
                mv[idx1d + 2] += b0 * b

        # 6. Glowing Sun (separable halo LUT + tight bounding-box disk)
        if sun_vis > 0.03:
            if era_pos < 2.2:
                arc = _clamp(era_pos / 2.0, 0.0, 1.0)
                sun_x = w * (0.14 + 0.72 * arc)
                sun_y = max(2.2, sky_h * (0.46 - 0.30 * math.sin(arc * math.pi)))
            else:
                arc = _clamp((era_pos - 4.0) / 1.4, 0.0, 1.0)
                sun_x = w * (0.14 + 0.68 * arc)
                sun_y = max(2.2, sky_h * (0.40 - 0.24 * math.sin(arc * math.pi * 0.85)))
            self.__celestial_x = sun_x

            s_sc = sun_vis * 0.46
            self.__add_separable_halo(
                sun_x, sun_y, self.__sun_halo_lut, 255.0 * s_sc, 214.0 * s_sc, 128.0 * s_sc
            )

            bound = self.__sun_r + 0.65
            y0 = max(0, int(math.floor(sun_y - bound)))
            y1 = min(sky_h, int(math.ceil(sun_y + bound)) + 1)
            x0 = max(0, int(math.floor(sun_x - bound)))
            x1 = min(w, int(math.ceil(sun_x + bound)) + 1)
            if y0 < y1 and x0 < x1:
                mv = self.__canvas_mv
                inv_09 = 1.0 / 0.9
                b2 = bound * bound
                sqrt = math.sqrt
                for y in range(y0, y1):
                    dy = y - sun_y
                    dy2 = dy * dy
                    i = y * w3 + x0 * 3
                    for x in range(x0, x1):
                        dx = x - sun_x
                        d2 = dx * dx + dy2
                        if d2 < b2:
                            t = (bound - sqrt(d2)) * inv_09
                            a = (1.0 if t > 1.0 else t) * sun_vis
                            inv = 1.0 - a
                            mv[i] = mv[i] * inv + 255.0 * a
                            mv[i + 1] = mv[i + 1] * inv + 248.0 * a
                            mv[i + 2] = mv[i + 2] * inv + 212.0 * a
                        i += 3

        # 7. Luminous Crescent Moon (separable halo LUT + tight bounding-box crescent)
        if moon_vis > 0.03:
            if era_pos < 4.5:
                m_arc = _clamp((era_pos - 2.0) / 2.2, 0.0, 1.0)
                moon_x = w * (0.82 - 0.58 * m_arc)
                moon_y = max(2.2, sky_h * (0.26 - 0.11 * math.sin(m_arc * math.pi)))
            else:
                moon_x = w * 0.82
                moon_y = max(2.2, sky_h * 0.20)
            self.__celestial_x = moon_x

            m_sc = moon_vis * 0.24
            self.__add_separable_halo(
                moon_x, moon_y, self.__moon_halo_lut, 175.0 * m_sc, 200.0 * m_sc, 245.0 * m_sc
            )

            mr = self.__moon_r
            bound = mr + 0.55
            y0 = max(0, int(math.floor(moon_y - bound)))
            y1 = min(sky_h, int(math.ceil(moon_y + bound)) + 1)
            x0 = max(0, int(math.floor(moon_x - bound)))
            x1 = min(w, int(math.ceil(moon_x + bound)) + 1)
            if y0 < y1 and x0 < x1:
                mv = self.__canvas_mv
                inv_085 = 1.0 / 0.85
                inv_070 = 1.0 / 0.70
                cut_ox = mr * 0.55
                cut_oy = mr * 0.12
                cut_r = mr * 0.78
                b2 = bound * bound
                sqrt = math.sqrt
                for y in range(y0, y1):
                    dy = y - moon_y
                    dy2 = dy * dy
                    cdy = dy + cut_oy
                    cdy2 = cdy * cdy
                    i = y * w3 + x0 * 3
                    for x in range(x0, x1):
                        dx = x - moon_x
                        d2 = dx * dx + dy2
                        if d2 < b2:
                            t = (bound - sqrt(d2)) * inv_085
                            disk = 1.0 if t > 1.0 else t
                            cdx = dx - cut_ox
                            ct = (sqrt(cdx * cdx + cdy2) - cut_r) * inv_070
                            if ct < 0.06:
                                ct = 0.06
                            elif ct > 1.0:
                                ct = 1.0
                            a = disk * ct * moon_vis
                            inv = 1.0 - a
                            mv[i] = mv[i] * inv + 242.0 * a
                            mv[i + 1] = mv[i + 1] * inv + 246.0 * a
                            mv[i + 2] = mv[i + 2] * inv + 255.0 * a
                        i += 3

    def __render_clouds(self, era_pos: float, horiz_rgb: tuple[float, float, float], sun_vis: float):
        """Render all drifting clouds from 32-phase pre-rasterized float32 stamps (ZERO powf per tick!)."""
        if self.__cl_h <= 0:
            return
        w = self.__w
        cloud_alpha = 0.18 + 0.34 * sun_vis + 0.14 * _smoothstep(5.2, 5.9, era_pos)
        c_scale = 0.35 + 0.65 * sun_vis
        col_2d = self.__cl_col_2d
        col_2d[0, 0] = horiz_rgb[0] * 0.55 + 112.0 * c_scale
        col_2d[0, 1] = horiz_rgb[1] * 0.55 + 118.0 * c_scale
        col_2d[0, 2] = horiz_rgb[2] * 0.55 + 128.0 * c_scale

        floor = math.floor
        boxes: list[tuple[int, int, int, int, np.ndarray]] = []
        overlap = False
        for cl, (ly0, ly1, rw, rx, stamps) in zip(self.__clouds, self.__cl_meta):
            fx0 = cl[0] - rx
            x0 = floor(fx0)
            ph = int((fx0 - x0) * 32.0 + 0.5)
            if ph == 32:
                x0 += 1
                ph = 0
            x1 = x0 + rw
            sx0 = 0 if x0 < 0 else x0
            sx1 = w if x1 > w else x1
            if sx0 < sx1:
                st = stamps[ph] if (x0 >= 0 and x1 <= w) else stamps[ph][:, sx0 - x0 : sx1 - x0]
                if not overlap:
                    for oy0, oy1, ox0, ox1, _ in boxes:
                        if sx0 < ox1 and ox0 < sx1 and ly0 < oy1 and oy0 < ly1:
                            overlap = True
                            break
                boxes.append((ly0, ly1, sx0, sx1, st))

        if not boxes:
            return
        acc = self.__cl_keep
        dst = self.__sky_view[self.__cl_y0 : self.__cl_y1]
        if not overlap:
            acc.fill(_F32_ZERO)
            for ly0, ly1, sx0, sx1, st in boxes:
                acc[ly0:ly1, sx0:sx1] = st
            acc *= cloud_alpha
            np.matmul(self.__cl_keep_col, col_2d, out=self.__cl_tmp_rgb_flat)
            np.subtract(_F32_ONE, acc, out=acc)
            dst *= self.__cl_keep_3d
            dst += self.__cl_tmp_rgb
        else:
            acc.fill(_F32_ONE)
            for ly0, ly1, sx0, sx1, st in boxes:
                acc[ly0:ly1, sx0:sx1] *= (_F32_ONE - cloud_alpha * st)
            dst *= self.__cl_keep_3d
            np.subtract(_F32_ONE, acc, out=acc)
            np.matmul(self.__cl_keep_col, col_2d, out=self.__cl_tmp_rgb_flat)
            dst += self.__cl_tmp_rgb

    def __render_fireworks(self):
        sky_h = self.__ground_y
        if self.__fw_rockets:
            for rk in self.__fw_rockets:
                self.__add_subpixel(rk['x'], rk['y'], 255.0, 246.0, 205.0, sky_h)
                mx = 0.5 * (rk['x'] + rk['prev_x'])
                my = 0.5 * (rk['y'] + rk['prev_y'])
                self.__add_subpixel(mx, my, 255.0, 174.0, 72.0, sky_h)

        if self.__fw_sparks:
            t28 = self.__time * 28.0
            sin = math.sin
            floor = math.floor
            w = self.__w
            w3 = self.__w3
            mv = self.__canvas_mv
            for x, y, px0, py0, vx, _, age, _, inv_life, cr, cg, cb, tr, tg, tb in self.__fw_sparks:
                u = age * inv_life
                fade = (1.0 - u) ** 1.15 if u < 1.0 else 0.0
                twinkle = 0.80 + 0.20 * sin(t28 + vx * 2.0)
                mu = u * 1.25
                if mu > 1.0:
                    mu = 1.0
                inv_mu = 1.0 - mu
                r = cr * inv_mu + tr * mu
                g = cg * inv_mu + tg * mu
                bl = cb * inv_mu + tb * mu
                b = fade * twinkle * 1.18
                # Head point
                x0 = floor(x)
                y0 = floor(y)
                fx = x - x0
                fy = y - y0
                omfx = 1.0 - fx
                omfy = 1.0 - fy
                rr, gg, bb = r * b, g * b, bl * b
                if 0 <= y0 < sky_h:
                    row0 = y0 * w3
                    if 0 <= x0 < w:
                        wt = omfx * omfy
                        if wt > 0.01:
                            i0 = row0 + x0 * 3
                            mv[i0] += rr * wt
                            mv[i0 + 1] += gg * wt
                            mv[i0 + 2] += bb * wt
                    x1 = x0 + 1
                    if 0 <= x1 < w:
                        wt = fx * omfy
                        if wt > 0.01:
                            i1 = row0 + x1 * 3
                            mv[i1] += rr * wt
                            mv[i1 + 1] += gg * wt
                            mv[i1 + 2] += bb * wt
                if fy > 0.01:
                    y1 = y0 + 1
                    if 0 <= y1 < sky_h:
                        row1 = y1 * w3
                        if 0 <= x0 < w:
                            wt = omfx * fy
                            if wt > 0.01:
                                i0 = row1 + x0 * 3
                                mv[i0] += rr * wt
                                mv[i0 + 1] += gg * wt
                                mv[i0 + 2] += bb * wt
                        x1 = x0 + 1
                        if 0 <= x1 < w:
                            wt = fx * fy
                            if wt > 0.01:
                                i1 = row1 + x1 * 3
                                mv[i1] += rr * wt
                                mv[i1 + 1] += gg * wt
                                mv[i1 + 2] += bb * wt
                # Tail point (0.52 * head color)
                x0 = floor(px0)
                y0 = floor(py0)
                fx = px0 - x0
                fy = py0 - y0
                omfx = 1.0 - fx
                omfy = 1.0 - fy
                rr *= 0.52
                gg *= 0.52
                bb *= 0.52
                if 0 <= y0 < sky_h:
                    row0 = y0 * w3
                    if 0 <= x0 < w:
                        wt = omfx * omfy
                        if wt > 0.01:
                            i0 = row0 + x0 * 3
                            mv[i0] += rr * wt
                            mv[i0 + 1] += gg * wt
                            mv[i0 + 2] += bb * wt
                    x1 = x0 + 1
                    if 0 <= x1 < w:
                        wt = fx * omfy
                        if wt > 0.01:
                            i1 = row0 + x1 * 3
                            mv[i1] += rr * wt
                            mv[i1 + 1] += gg * wt
                            mv[i1 + 2] += bb * wt
                if fy > 0.01:
                    y1 = y0 + 1
                    if 0 <= y1 < sky_h:
                        row1 = y1 * w3
                        if 0 <= x0 < w:
                            wt = omfx * fy
                            if wt > 0.01:
                                i0 = row1 + x0 * 3
                                mv[i0] += rr * wt
                                mv[i0 + 1] += gg * wt
                                mv[i0 + 2] += bb * wt
                        x1 = x0 + 1
                        if 0 <= x1 < w:
                            wt = fx * fy
                            if wt > 0.01:
                                i1 = row1 + x1 * 3
                                mv[i1] += rr * wt
                                mv[i1 + 1] += gg * wt
                                mv[i1 + 2] += bb * wt

    def __render_birds_and_blimp(self, era_pos: float):
        sky_h = self.__ground_y
        w = self.__w
        w3 = self.__w3
        mv = self.__canvas_mv
        bird_vis = (
            (1.0 - _smoothstep(1.05, 1.45, era_pos))
            + _smoothstep(4.20, 4.50, era_pos) * (1.0 - _smoothstep(5.32, 5.62, era_pos))
        )
        if bird_vis > 1.0:
            bird_vis = 1.0
        if bird_vis > 0.05:
            solar_w = _smoothstep(3.8, 4.4, era_pos)
            inv_s = 1.0 - solar_w
            br = 36.0 * inv_s + 252.0 * solar_w
            bg = 52.0 * inv_s + 254.0 * solar_w
            bb = 74.0 * inv_s + 255.0 * solar_w
            a_body = 0.88 * bird_vis
            inv_b = 1.0 - a_body
            br_b, bg_b, bb_b = br * a_body, bg * a_body, bb * a_body
            a_wing = 0.58 * bird_vis
            inv_w = 1.0 - a_wing
            br_w, bg_w, bb_w = br * a_wing, bg * a_wing, bb * a_wing
            big = w >= 48
            sin = math.sin
            for b_x, b_y, _, ph, amp in self.__birds:
                bx = b_x - 4.0
                by = b_y + sin(ph * 0.35) * amp
                ix, iy = int(round(bx)), int(round(by))
                if 0 <= ix < w and 0 <= iy < sky_h:
                    i = iy * w3 + ix * 3
                    mv[i] = mv[i] * inv_b + br_b
                    mv[i + 1] = mv[i + 1] * inv_b + bg_b
                    mv[i + 2] = mv[i + 2] * inv_b + bb_b
                if big:
                    wy = iy - 1 if sin(ph) > 0.0 else iy
                    if 0 <= wy < sky_h:
                        ro = wy * w3
                        if 0 <= ix - 1 < w:
                            i = ro + (ix - 1) * 3
                            mv[i] = mv[i] * inv_w + br_w
                            mv[i + 1] = mv[i + 1] * inv_w + bg_w
                            mv[i + 2] = mv[i + 2] * inv_w + bb_w
                        if 0 <= ix + 1 < w:
                            i = ro + (ix + 1) * 3
                            mv[i] = mv[i] * inv_w + br_w
                            mv[i + 1] = mv[i + 1] * inv_w + bg_w
                            mv[i + 2] = mv[i + 2] * inv_w + bb_w

        # Graceful Solarpunk Airship-Blimp gliding across upper sky in Epoch 4
        blimp_vis = _smoothstep(4.12, 4.42, era_pos) * (1.0 - _smoothstep(4.92, 5.20, era_pos))
        if blimp_vis > 0.04 and w >= 48:
            bx = int(round(self.__blimp['x']))
            by = int(round(self.__blimp['y'] + 0.55 * math.sin(self.__blimp['phase'])))
            a94 = 0.94 * blimp_vis
            a84 = 0.84 * blimp_vis
            for ox in (-2, -1, 0, 1, 2):
                px = bx + ox
                if 0 <= px < w:
                    if 0 <= by < sky_h:
                        if ox >= 0:
                            self.__blend_px(px, by, 252.0, 246.0, 224.0, a94)
                        else:
                            self.__blend_px(px, by, 212.0, 188.0, 134.0, a94)
                    if -1 <= ox <= 1 and 0 <= by - 1 < sky_h:
                        self.__blend_px(px, by - 1, 252.0, 246.0, 224.0, a84)
            if 0 <= bx - 3 < w and 0 <= by < sky_h:
                self.__blend_px(bx - 3, by, 255.0, 206.0, 68.0, 0.88 * blimp_vis)
            if 0 <= bx < w and 0 <= by + 1 < sky_h:
                self.__blend_px(bx, by + 1, 108.0, 86.0, 62.0, 0.82 * blimp_vis)

    def __render_hills(self, era_pos: float, horiz_rgb: tuple[float, float, float], night_lit: float):
        """Rolling emerald riverside hills that morph smoothly into the next civilization near 6.0."""
        inv_n = 1.0 - night_lit
        crest_arr = self.__tmp_rgb_a
        lo_arr = self.__tmp_rgb_b
        crest_arr[0] = (66.0 * inv_n + 14.0 * night_lit) * 0.78 + horiz_rgb[0] * 0.22
        crest_arr[1] = (158.0 * inv_n + 28.0 * night_lit) * 0.78 + horiz_rgb[1] * 0.22
        crest_arr[2] = (74.0 * inv_n + 40.0 * night_lit) * 0.78 + horiz_rgb[2] * 0.22
        lo_arr[0] = 36.0 * inv_n + 9.0 * night_lit
        lo_arr[1] = 108.0 * inv_n + 18.0 * night_lit
        lo_arr[2] = 56.0 * inv_n + 30.0 * night_lit

        if era_pos <= 5.78:
            cflat = self.__canvas_flat
            cflat[self.__hill_body_idx] = lo_arr
            cflat[self.__hill_crest_idx] = crest_arr
            return

        morph = _smoothstep(5.78, 6.00, era_pos)
        hills = self.__hill_profile * np.float32(1.0 - morph) + self.__next_hill_profile * np.float32(morph)
        ground_y = self.__ground_y
        canvas = self.__canvas
        for x in range(self.__w):
            top_y = max(2, ground_y - int(round(float(hills[x]))))
            if top_y < ground_y:
                canvas[top_y, x] = crest_arr
                if top_y + 1 < ground_y:
                    canvas[top_y + 1 : ground_y, x] = lo_arr

    def __render_bg_skyline(self, era_pos: float, horiz_rgb: tuple[float, float, float], night_lit: float):
        """Midground silhouette towers behind foreground gaps (cached body + vectorized SGEMM windows)."""
        if era_pos < 1.70 or era_pos > 5.88:
            return

        ground_y = self.__ground_y
        w = self.__w
        y0s: list[int] = []
        any_bg = False
        for bt in self.__bg_towers:
            se = bt['start_era']
            re = bt['reclaim_start']
            grow = _smoothstep(se, se + 0.55, era_pos)
            rec = _smoothstep(re, re + 0.34, era_pos)
            bh = int(round(bt['max_h'] * grow * (1.0 - rec)))
            if bh <= 1:
                y0s.append(-1)
            else:
                y0 = ground_y - bh
                y0s.append(2 if y0 < 2 else y0)
                any_bg = True

        if not any_bg:
            return

        y0_key = tuple(y0s)
        if y0_key != self.__bg_cache_key:
            bg_px_set: list[int] = []
            win_map: dict[int, tuple[float, float, float, float, float]] = {}
            for bt, y0 in zip(self.__bg_towers, y0s):
                if y0 < 0:
                    continue
                bx0, bx1 = bt['x0'], bt['x1']
                for py in range(y0, ground_y):
                    ro = py * w
                    for px in range(bx0, bx1):
                        p = ro + px
                        bg_px_set.append(p)
                        win_map.pop(p, None)
                wy_min = y0 + 1
                wins = bt['wins_0'] if (wy_min & 1) == 0 else bt['wins_1']
                for wy, p, wr, wg, wb, sw, cw in wins:
                    if wy >= wy_min:
                        win_map[p] = (wr, wg, wb, sw, cw)
            bg_px_arr = np.array(bg_px_set, dtype=np.intp)
            if win_map:
                w_px = np.array(list(win_map.keys()), dtype=np.intp)
                vals = list(win_map.values())
                w_rgb = np.array([(v[0], v[1], v[2]) for v in vals], dtype=np.float32)
                w_sc = np.array([[v[3] for v in vals], [v[4] for v in vals]], dtype=np.float32)
            else:
                w_px = np.empty(0, dtype=np.intp)
                w_rgb = np.empty((0, 3), dtype=np.float32)
                w_sc = np.empty((2, 0), dtype=np.float32)
            self.__bg_cache_key = y0_key
            self.__bg_cache_data = (bg_px_arr, w_px, w_rgb, w_sc)

        bg_px_arr, w_px, w_rgb, w_sc = self.__bg_cache_data

        solar_w = _smoothstep(4.00, 4.55, era_pos)
        reclaim_w = _smoothstep(5.00, 5.55, era_pos)
        inv_s = 1.0 - solar_w
        inv_n = 1.0 - night_lit
        br = ((82.0 * inv_s + 118.0 * solar_w) * inv_n + 13.0 * night_lit) * 0.76 + horiz_rgb[0] * 0.24
        bg = ((98.0 * inv_s + 152.0 * solar_w) * inv_n + 17.0 * night_lit) * 0.76 + horiz_rgb[1] * 0.24
        bb = ((126.0 * inv_s + 156.0 * solar_w) * inv_n + 34.0 * night_lit) * 0.76 + horiz_rgb[2] * 0.24
        if reclaim_w > 0.05:
            rw = 0.55 * reclaim_w
            inv_rw = 1.0 - rw
            mf = 1.0 - 0.35 * night_lit
            br = br * inv_rw + 26.0 * mf * rw
            bg = bg * inv_rw + 58.0 * mf * rw
            bb = bb * inv_rw + 48.0 * mf * rw

        body_arr = self.__tmp_rgb_a
        body_arr[0] = br
        body_arr[1] = bg
        body_arr[2] = bb
        cflat = self.__canvas_flat
        cflat[bg_px_arr] = body_arr

        win_vis = night_lit * (1.0 - reclaim_w * 0.90)
        nw = len(w_px)
        if win_vis > 0.28 and nw:
            now14 = self.__time * 1.4
            win_scale = 0.44 * win_vis
            c2 = self.__win_c2
            c2[0] = win_scale * 0.28 * math.cos(now14)
            c2[1] = win_scale * 0.28 * math.sin(now14)
            b_buf = self.__bg_win_b_buf[:nw]
            np.matmul(c2, w_sc, out=b_buf)
            b_buf += win_scale * 0.72
            col = self.__win_col_buf[:nw]
            np.subtract(w_rgb, body_arr, out=col)
            col *= b_buf[:, np.newaxis]
            col += body_arr
            cflat[w_px] = col

    def __render_viaduct_and_monorail(self, era_pos: float, night_lit: float):
        """Foreground elevated sky-viaduct and sleek illuminated monorail gliding cleanly across the city!"""
        build_u = _smoothstep(2.00, 2.34, era_pos)
        reclaim_fade = 1.0 - _smoothstep(5.36, 5.70, era_pos)
        if build_u <= 0.01 or reclaim_fade <= 0.01:
            return

        w = self.__w
        vy = self.__viaduct_y
        prom_y = self.__promenade_y
        span_end = int(round(w * build_u))
        if span_end <= 0:
            return

        solar_w = _smoothstep(4.05, 4.55, era_pos)
        reclaim_w = _smoothstep(5.00, 5.55, era_pos)
        neon_u = _smoothstep(2.90, 3.30, era_pos) * (1.0 - _smoothstep(3.95, 4.25, era_pos))

        deck_day = _lerp_rgb((116.0, 118.0, 132.0), (196.0, 194.0, 168.0), solar_w)
        dr, dg, db = _lerp_rgb(deck_day, (38.0, 44.0, 68.0), night_lit)
        pr, pg, pb = dr * 0.65, dg * 0.65, db * 0.65
        if reclaim_w > 0.05:
            rw = 0.55 * reclaim_w
            inv_rw = 1.0 - rw
            vf = 1.0 - 0.40 * night_lit
            dr = dr * inv_rw + 42.0 * vf * rw
            dg = dg * inv_rw + 118.0 * vf * rw
            db = db * inv_rw + 62.0 * vf * rw

        canvas = self.__canvas

        # Slender structural piers supporting the elevated skyway (single strided slice op!)
        pier_step = 11 if w >= 48 else 8
        if span_end > 5 and vy + 1 < prom_y:
            pa = min(1.0, 0.62 * reclaim_fade)
            p_arr = self.__tmp_rgb_a
            p_arr[0] = pr * pa
            p_arr[1] = pg * pa
            p_arr[2] = pb * pa
            piers = canvas[vy + 1 : prom_y, 5:span_end:pier_step]
            piers *= np.float32(1.0 - pa)
            piers += p_arr

        # Crisp elevated guideway beam + subtle neon cyan/gold rail lights (vectorized row ops!)
        da = min(1.0, 0.88 * reclaim_fade)
        d_arr = self.__tmp_rgb_a
        d_arr[0] = dr * da
        d_arr[1] = dg * da
        d_arr[2] = db * da
        deck_row = canvas[vy, :span_end]
        deck_row *= np.float32(1.0 - da)
        deck_row += d_arr

        if neon_u > 0.08:
            deck_row[0::4, 1] += np.float32(82.0 * neon_u)
            deck_row[0::4, 2] += np.float32(110.0 * neon_u)
        elif solar_w > 0.25 and reclaim_w < 0.4 and span_end > 2:
            # Tiny emerald planter accents along the solarpunk skyway
            pl_a = min(1.0, 0.65 * solar_w * (1.0 - reclaim_w))
            pl_arr = self.__tmp_rgb_b
            pl_arr[0] = 56.0 * pl_a
            pl_arr[1] = 198.0 * pl_a
            pl_arr[2] = 92.0 * pl_a
            planters = deck_row[2::4]
            planters *= np.float32(1.0 - pl_a)
            planters += pl_arr

        # Bright cyan welding spark at leading edge while viaduct extends across skyline
        if 0.04 < build_u < 0.98 and 0 <= span_end < w:
            pulse = 0.65 + 0.35 * math.sin(self.__time * 24.0)
            i = (vy * w + span_end) * 3
            mv = self.__canvas_mv
            mv[i] += 210.0 * pulse
            mv[i + 1] += 248.0 * pulse
            mv[i + 2] += 255.0 * pulse

        # Sleek illuminated elevated Monorail Train (y = vy - 1)
        mono = self.__monorail
        if mono['active'] and vy - 1 >= 0:
            head_x = mono['x']
            d = mono['dir']
            length = mono['length']
            train_y = vy - 1

            is_solar = _smoothstep(4.05, 4.45, era_pos)

            # Soft headlight beam + sleek monorail cars share one exact fractional x offset (w0, w1)!
            hl_r, hl_g, hl_b = _lerp_rgb((255.0, 224.0, 142.0), (105.0, 248.0, 255.0), neon_u)
            hl_base = 0.48 + 0.42 * night_lit
            hx0 = math.floor(head_x)
            w1 = head_x - hx0
            w0 = 1.0 - w1
            do_w0 = w0 > 0.01
            do_w1 = w1 > 0.01
            mv = self.__canvas_mv
            w3 = self.__w3
            row_tr = train_y * w3
            row_vy = vy * w3
            for s in range(1, 5):
                atten = (1.0 - s * 0.2) * hl_base
                rx0 = hx0 + d * s
                ar, ag, ab = hl_r * atten, hl_g * atten, hl_b * atten
                if do_w0 and 0 <= rx0 < w:
                    i0 = row_tr + rx0 * 3
                    mv[i0] += ar * w0
                    mv[i0 + 1] += ag * w0
                    mv[i0 + 2] += ab * w0
                rx1 = rx0 + 1
                if do_w1 and 0 <= rx1 < w:
                    i1 = row_tr + rx1 * 3
                    mv[i1] += ar * w1
                    mv[i1 + 1] += ag * w1
                    mv[i1 + 2] += ab * w1

            hull_r, hull_g, hull_b = _lerp_rgb((58.0, 68.0, 92.0), (236.0, 228.0, 194.0), is_solar)
            wb_r, wb_g, wb_b = _lerp_rgb((255.0, 218.0, 108.0), (54.0, 248.0, 255.0), neon_u)
            wb_r, wb_g, wb_b = _lerp_rgb((wb_r, wb_g, wb_b), (255.0, 226.0, 96.0), is_solar)
            wb30_r, wb30_g, wb30_b = wb_r * 0.30, wb_g * 0.30, wb_b * 0.30

            last_i = length - 1
            for i in range(length):
                rx0 = hx0 - d * i
                rx1 = rx0 + 1
                if i == 0:
                    cr, cg, cb = 255.0, 254.0, 236.0
                    bounce = 0
                elif i == last_i:
                    cr, cg, cb = 255.0, 42.0, 58.0
                    bounce = 0
                elif (i & 3) == 3:
                    cr, cg, cb = 18.0, 22.0, 36.0
                    bounce = 2
                elif (i & 1) == 1:
                    cr, cg, cb = wb_r, wb_g, wb_b
                    bounce = 1
                else:
                    cr, cg, cb = hull_r, hull_g, hull_b
                    bounce = 0
                if do_w0 and 0 <= rx0 < w:
                    i0 = row_tr + rx0 * 3
                    mv[i0] = mv[i0] * w1 + cr * w0
                    mv[i0 + 1] = mv[i0 + 1] * w1 + cg * w0
                    mv[i0 + 2] = mv[i0 + 2] * w1 + cb * w0
                    if bounce:
                        j0 = row_vy + rx0 * 3
                        if bounce == 1:
                            mv[j0] += wb30_r * w0
                            mv[j0 + 1] += wb30_g * w0
                            mv[j0 + 2] += wb30_b * w0
                        else:
                            mv[j0] += 5.4 * w0
                            mv[j0 + 1] += 6.6 * w0
                            mv[j0 + 2] += 10.8 * w0
                if do_w1 and 0 <= rx1 < w:
                    i1 = row_tr + rx1 * 3
                    mv[i1] = mv[i1] * w0 + cr * w1
                    mv[i1 + 1] = mv[i1 + 1] * w0 + cg * w1
                    mv[i1 + 2] = mv[i1 + 2] * w0 + cb * w1
                    if bounce:
                        j1 = row_vy + rx1 * 3
                        if bounce == 1:
                            mv[j1] += wb30_r * w1
                            mv[j1 + 1] += wb30_g * w1
                            mv[j1 + 2] += wb30_b * w1
                        else:
                            mv[j1] += 5.4 * w1
                            mv[j1 + 1] += 6.6 * w1
                            mv[j1 + 2] += 10.8 * w1

    def __rebuild_bldg_cache(
        self,
        bhs: list[int],
        ct_era: bool,
        deco_setback: bool,
        town_gable_era: bool,
        notch_active: bool,
    ):
        """Fast slice-concat cache for ALL building bodies, crowns, trims & windows (no per-pixel loops!)."""
        w = self.__w
        prom_y = self.__promenade_y
        min_setback_h = 7 if not self.__small else 5
        n_lots = len(self.__lots)
        ct_slot = n_lots * 3

        px_chunks: list[np.ndarray] = []
        slot_chunks: list[np.ndarray] = []
        crown_px: list[int] = []
        crown_slot: list[int] = []
        trim_chunks: list[np.ndarray] = []
        w_px_chunks: list[np.ndarray] = []
        w_th_chunks: list[np.ndarray] = []
        w_sc_chunks: list[np.ndarray] = []
        w_ti_chunks: list[np.ndarray] = []
        active_lots: list[tuple[dict[str, Any], int, int, bool]] = []

        for lot_idx, (lt, bh) in enumerate(zip(self.__lots, bhs)):
            if bh <= 0:
                continue
            x0 = lt['x0']
            lw = lt['w']
            x1 = x0 + lw
            top_y = prom_y - bh
            if top_y < 3:
                top_y = 3

            lit_s = lot_idx
            mid_s = n_lots + lot_idx
            shd_s = 2 * n_lots + lot_idx

            roof_style = lt['roof_style']
            is_ct = lt['is_clocktower'] and ct_era
            setback_active = deco_setback and (bh >= min_setback_h)
            town_gable = (not is_ct) and town_gable_era and lt['has_gable'] and (bh >= 4)

            if is_ct:
                crown_rows = 3
            elif town_gable:
                crown_rows = 1
            elif setback_active:
                if roof_style == 'dome_crown':
                    crown_rows = 1
                elif roof_style == 'flat_helipad':
                    crown_rows = 1 if notch_active else 0
                else:
                    crown_rows = 2
            else:
                crown_rows = 1 if notch_active else 0

            crown_end = top_y + crown_rows
            if crown_end > prom_y:
                crown_end = prom_y

            # 0..3 crown rows (setbacks, gables, clocktower steeple, notches)
            for y in range(top_y, crown_end):
                row_from_top = y - top_y
                lx0 = x0
                lx1 = x1
                if is_ct:
                    if row_from_top <= 1 and lw >= 3:
                        lx0 = x0 + lw // 2
                        lx1 = lx0 + 1
                    elif row_from_top == 2 and lw >= 4:
                        lx0 = x0 + 1
                        lx1 = x1 - 1
                elif town_gable and row_from_top == 0 and lw >= 3:
                    lx0 = x0 + 1
                    lx1 = x1 - 1
                elif setback_active:
                    if roof_style == 'stepped_deco':
                        if (row_from_top == 0 and lw >= 4) or (row_from_top == 1 and lw >= 5):
                            lx0 = x0 + 1
                            lx1 = x1 - 1
                    elif roof_style == 'slanted_cyber':
                        if (row_from_top == 0 and lw >= 3) or (row_from_top == 1 and lw >= 5):
                            lx0 = x0 + 1
                    elif roof_style == 'twin_spire':
                        if row_from_top <= 1 and lw >= 4:
                            row_px = y * w
                            crown_px.append(row_px + x0)
                            crown_slot.append(lit_s)
                            crown_px.append(row_px + x1 - 1)
                            crown_slot.append(shd_s)
                            continue
                    elif roof_style == 'dome_crown':
                        if row_from_top == 0 and lw >= 3:
                            lx0 = x0 + 1
                            lx1 = x1 - 1

                if notch_active and row_from_top == 0 and (lx1 - lx0 >= 3):
                    if (x0 & 1) == 0:
                        lx0 += 1
                    else:
                        lx1 -= 1

                span_w = lx1 - lx0
                if span_w <= 0:
                    continue

                row_px = y * w
                if is_ct and row_from_top <= 1:
                    for px in range(lx0, lx1):
                        crown_px.append(row_px + px)
                        crown_slot.append(ct_slot)
                else:
                    crown_px.append(row_px + lx0)
                    crown_slot.append(lit_s)
                    if span_w >= 2:
                        mid_end = lx1 - 1 if span_w >= 3 else lx1
                        for px in range(lx0 + 1, mid_end):
                            crown_px.append(row_px + px)
                            crown_slot.append(mid_s)
                        if span_w >= 3:
                            crown_px.append(row_px + lx1 - 1)
                            crown_slot.append(shd_s)

            # Uniform body rows via ZERO-LOOP precomputed NumPy slice!
            if crown_end < prom_y:
                px_chunks.append(lt['rect_px'][crown_end:prom_y].ravel())
                slot_chunks.append(lt['rect_slot'][crown_end:prom_y].ravel())

            # Parapet trim slice
            if bh >= 5 and top_y + 1 < prom_y:
                trim_chunks.append(lt['rect_px'][top_y + 1])

            # Window slices via O(log N) bisect_left!
            if bh >= 3:
                ws_y = top_y + (3 if is_ct else (2 if setback_active else 1))
                wys, pxs, ths, scs, tis = lt['win_parity'][ws_y & 1]
                j0 = bisect_left(wys, ws_y)
                if j0 < len(wys):
                    w_px_chunks.append(pxs[j0:])
                    w_th_chunks.append(ths[j0:])
                    w_sc_chunks.append(scs[:, j0:])
                    w_ti_chunks.append(tis[j0:])

            active_lots.append((lt, top_y, bh, is_ct))

        if crown_px:
            px_chunks.append(np.array(crown_px, dtype=np.intp))
            slot_chunks.append(np.array(crown_slot, dtype=np.intp))

        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=np.float32)
        bldg_px_arr = np.concatenate(px_chunks) if px_chunks else empty_i
        bldg_slot_arr = np.concatenate(slot_chunks) if slot_chunks else empty_i
        trim_px_arr = np.concatenate(trim_chunks) if trim_chunks else empty_i
        if w_px_chunks:
            win_px_arr = np.concatenate(w_px_chunks)
            win_th_arr = np.concatenate(w_th_chunks)
            win_sc_mat = np.concatenate(w_sc_chunks, axis=1)
            win_ti_arr = np.concatenate(w_ti_chunks)
            n_w = len(win_px_arr)
            win_ps_buf = self.__win_ps_buf_full[:, :n_w]
            win_pulse_buf = win_ps_buf[0]
            win_shim_buf = win_ps_buf[1]
        else:
            win_px_arr = empty_i
            win_th_arr = empty_f
            win_sc_mat = np.empty((2, 0), dtype=np.float32)
            win_ti_arr = empty_i
            win_ps_buf = self.__win_ps_buf_full[:, :0]
            win_pulse_buf = empty_f
            win_shim_buf = empty_f

        return (
            tuple(active_lots),
            bldg_px_arr,
            bldg_slot_arr,
            trim_px_arr,
            win_px_arr,
            win_th_arr,
            win_sc_mat,
            win_ti_arr,
            win_ps_buf,
            win_pulse_buf,
            win_shim_buf,
        )

    def __render_foreground_city(self, era_pos: float, night_lit: float):
        """Render Epoch 0 cottages and Epochs 1..5 evolving skyscrapers, windows, neon, gardens & vines."""
        prom_y = self.__promenade_y
        w = self.__w
        w3 = self.__w3
        small = self.__small
        now = self.__time
        cflat = self.__canvas_flat
        mv = self.__canvas_mv

        deco_blend = _smoothstep(1.92, 2.55, era_pos)
        metro_blend = _smoothstep(2.90, 3.45, era_pos)
        solar_blend = _smoothstep(4.02, 4.62, era_pos)
        vine_grow = _smoothstep(4.22, 4.82, era_pos)
        reclaim_w = _smoothstep(5.00, 5.55, era_pos)

        # Epoch 0 cottages & discrete building heights for unified geometry cache key
        check_cottages = era_pos < 1.35
        bhs: list[int] = []
        any_bldg = False
        for lt in self.__lots:
            bh_f = lt['cur_h']
            if check_cottages and lt['has_cottage']:
                cs = lt['cottage_start']
                cot_u = _smoothstep(cs, cs + 0.16, era_pos)
                if cot_u > 0.05 and bh_f < 1.8:
                    self.__render_cottage(lt, cot_u, night_lit)
                    bhs.append(0)
                    continue
            bh = int(round(bh_f))
            if bh > 0:
                any_bldg = True
                bhs.append(bh)
            else:
                bhs.append(0)

        if not any_bldg:
            return

        bh_tuple = tuple(bhs)
        ct_era = era_pos < 2.65
        deco_setback = deco_blend > 0.20
        town_gable_era = deco_blend < 0.45
        notch_active = reclaim_w > 0.35
        bldg_key = (bh_tuple, ct_era, deco_setback, town_gable_era, notch_active)
        if bldg_key != self.__bldg_cache_key:
            self.__bldg_cache_key = bldg_key
            self.__bldg_cache_data = self.__rebuild_bldg_cache(
                bhs, ct_era, deco_setback, town_gable_era, notch_active
            )

        (
            active_lots,
            bldg_px,
            bldg_slot,
            trim_px,
            win_px,
            win_th,
            win_sc_mat,
            win_ti,
            win_ps_buf,
            win_pulse_buf,
            win_shim_buf,
        ) = self.__bldg_cache_data

        # PHASE 1: Single SGEMM Facade Palette (zero-copy into contiguous bldg_pal!) + ONE-LINE City Blit
        night_mix = _clamp(deco_blend * 0.55 + metro_blend * 0.45, 0.0, 1.0)
        solar_night_u = solar_blend * 0.65
        has_reclaim = reclaim_w > 0.02
        reclaim_blend = reclaim_w * 0.80 if has_reclaim else 0.0
        scale = 1.0 - reclaim_blend
        wd = (1.0 - night_lit) * scale
        wn = night_lit * scale

        om_s = 1.0 - solar_blend
        om_m = 1.0 - metro_blend
        om_sn = 1.0 - solar_night_u
        c5 = self.__lot_c5
        c5[0] = wd * om_s * om_m * (1.0 - deco_blend)
        c5[1] = wn * om_sn * (1.0 - night_mix)
        c5[2] = wd * om_s * om_m * deco_blend
        c5[3] = wn * om_sn * night_mix
        c5[4] = wd * solar_blend

        k_mconst = om_s * metro_blend
        c_const = self.__bldg_c_const
        c_r = wd * k_mconst * 46.0 + wn * solar_night_u * 68.0
        c_g = wd * k_mconst * 60.0 + wn * solar_night_u * 86.0
        c_b = wd * k_mconst * 94.0 + wn * solar_night_u * 84.0
        if has_reclaim:
            rr, rg, rb = _lerp_rgb((84.0, 92.0, 88.0), (28.0, 36.0, 48.0), night_lit)
            c_r += reclaim_blend * rr
            c_g += reclaim_blend * rg
            c_b += reclaim_blend * rb
        c_const[0] = c_r
        c_const[1] = c_g
        c_const[2] = c_b

        mid = self.__bldg_mid
        np.matmul(c5, self.__lot_mat, out=self.__bldg_mid_1d)
        mid += c_const
        lit = self.__bldg_lit
        np.multiply(mid, _LIT_MUL, out=lit)
        lit += _LIT_ADD
        np.minimum(lit, _F32_255, out=lit)
        np.multiply(mid, _SHD_MUL, out=self.__bldg_shd)

        ct_c = self.__bldg_pal[-1]
        ct_c[0] = 66.0 * (1.0 - night_lit) + 26.0 * night_lit
        ct_c[1] = 142.0 * (1.0 - night_lit) + 56.0 * night_lit
        ct_c[2] = 134.0 * (1.0 - night_lit) + 64.0 * night_lit

        gbuf_full = self.__bldg_gather_buf
        gbuf = gbuf_full[: len(bldg_px)]
        self.__bldg_pal.take(bldg_slot, axis=0, out=gbuf)
        cflat[bldg_px] = gbuf

        # Glowing warm/gold parapet trim across ALL buildings (zero-alloc take blend!)
        trim_a = max(deco_blend * (1.0 - metro_blend * 0.5), solar_blend) * (1.0 - reclaim_w)
        n_trim = len(trim_px)
        if n_trim and (deco_blend > 0.25 or solar_blend > 0.25) and trim_a > 0.15:
            tr_r, tr_g, tr_b = _lerp_rgb((222.0, 186.0, 106.0), (255.0, 218.0, 96.0), solar_blend)
            ta = 0.36 * trim_a
            t_arr = self.__tmp_rgb_a
            t_arr[0], t_arr[1], t_arr[2] = tr_r * ta, tr_g * ta, tr_b * ta
            g = gbuf_full[:n_trim]
            cflat.take(trim_px, axis=0, out=g)
            g *= 1.0 - ta
            g += t_arr
            cflat[trim_px] = g

        # Active rising steel-girder scaffold top row & clocktower golden clockface
        if era_pos < 3.6:
            girder_col = (218.0, 148.0, 52.0) if night_lit < 0.6 else (158.0, 122.0, 68.0)
            gr, gg, gb = girder_col[0] * 0.85, girder_col[1] * 0.85, girder_col[2] * 0.85
            for lt, top_y, bh, is_ct in active_lots:
                if top_y >= 1:
                    ts = lt['town_start']
                    ds = lt['deco_start']
                    ms = lt['metro_start']
                    if (ts <= era_pos <= ts + 0.40) or (ds <= era_pos <= ds + 0.46) or (ms <= era_pos <= ms + 0.40):
                        x0 = lt['x0']
                        row_off = top_y * w3
                        step_i = 3 if top_y == prom_y - 1 else 6
                        i = row_off + x0 * 3
                        end_i = row_off + (x0 + lt['w']) * 3
                        while i < end_i:
                            mv[i] = mv[i] * 0.15 + gr
                            mv[i + 1] = mv[i + 1] * 0.15 + gg
                            mv[i + 2] = mv[i + 2] * 0.15 + gb
                            i += step_i
                if is_ct and bh >= 5:
                    cy = top_y + 3
                    if 0 <= cy < prom_y:
                        cx = lt['x0'] + lt['w'] // 2
                        glow = 0.88 + 0.12 * math.sin(now * 2.5)
                        i = cy * w3 + cx * 3
                        mv[i] = 255.0 * glow
                        mv[i + 1] = 232.0 * glow
                        mv[i + 2] = 112.0 * glow

        # PHASE 2: ALL Building Windows in ONE Fused (2, 2) @ (2, M) SGEMM + Zero-Alloc Take Blend!
        win_activity = _clamp(0.24 + 0.78 * night_lit, 0.0, 1.0) * (1.0 - reclaim_w * 0.94)
        show_lit_win = win_activity > 0.14
        show_teal_win = solar_blend > 0.28 and reclaim_w < 0.55
        n_win = len(win_px)
        if n_win and (show_lit_win or show_teal_win):
            if show_lit_win:
                occ = 0.36 + 0.34 * _smoothstep(1.1, 3.2, era_pos) * (1.0 - reclaim_w)
                if solar_blend > 0.2:
                    occ *= (1.0 - 0.55 * solar_blend)
                c22 = self.__win_c22
                c22[0, 0] = 0.16 * math.cos(now * 0.28)
                c22[0, 1] = 0.16 * math.sin(now * 0.28)
                c22[1, 0] = 0.12 * math.cos(now * 2.1)
                c22[1, 1] = 0.12 * math.sin(now * 2.1)
                np.matmul(c22, win_sc_mat, out=win_ps_buf)
                win_pulse_buf += win_th

                lit_m = win_pulse_buf < occ
                lit_idx = win_px[lit_m]
                n_lit = len(lit_idx)
                if n_lit:
                    cyber_u = metro_blend * (1.0 - solar_blend)
                    wmv = self.__win_pal_mv
                    if solar_blend > 0.25:
                        inv_sb = 1.0 - solar_blend
                        sr = 255.0 * solar_blend
                        sg = 232.0 * solar_blend
                        sb_c = 148.0 * solar_blend
                        for k in range(0, 12, 3):
                            wmv[k] = (_WIN_WARM_T[k] + _WIN_CDIFF_T[k] * cyber_u) * inv_sb + sr
                            wmv[k + 1] = (_WIN_WARM_T[k + 1] + _WIN_CDIFF_T[k + 1] * cyber_u) * inv_sb + sg
                            wmv[k + 2] = (_WIN_WARM_T[k + 2] + _WIN_CDIFF_T[k + 2] * cyber_u) * inv_sb + sb_c
                    else:
                        for k in range(12):
                            wmv[k] = _WIN_WARM_T[k] + _WIN_CDIFF_T[k] * cyber_u
                    win_shim_buf += _F32_088
                    win_shim_buf *= win_activity
                    np.minimum(win_shim_buf, _F32_ONE, out=win_shim_buf)
                    dst = gbuf_full[:n_lit]
                    col = self.__win_col_buf[:n_lit]
                    cflat.take(lit_idx, axis=0, out=dst)
                    self.__win_pal_arr.take(win_ti[lit_m], axis=0, out=col)
                    col -= dst
                    col *= win_shim_buf[lit_m, np.newaxis]
                    dst += col
                    cflat[lit_idx] = dst
                if show_teal_win:
                    off_idx = win_px[~lit_m]
                    n_off = len(off_idx)
                    if n_off:
                        ta = 0.72 * solar_blend * (1.0 - reclaim_w)
                        t_arr = self.__tmp_rgb_a
                        t_arr[0], t_arr[1], t_arr[2] = 36.0 * ta, 96.0 * ta, 118.0 * ta
                        g = gbuf_full[:n_off]
                        cflat.take(off_idx, axis=0, out=g)
                        g *= 1.0 - ta
                        g += t_arr
                        cflat[off_idx] = g
            elif show_teal_win:
                ta = 0.72 * solar_blend * (1.0 - reclaim_w)
                t_arr = self.__tmp_rgb_a
                t_arr[0], t_arr[1], t_arr[2] = 36.0 * ta, 96.0 * ta, 118.0 * ta
                g = gbuf_full[:n_win]
                cflat.take(win_px, axis=0, out=g)
                g *= 1.0 - ta
                g += t_arr
                cflat[win_px] = g

        # PHASE 3: Spires, Blinking Aircraft Beacons, Solar Rings & Animated Neon Billboards
        min_spire_h = 8 if not small else 5
        spire_scale = _smoothstep(2.10, 2.75, era_pos) * (1.0 - _smoothstep(5.15, 5.48, era_pos))
        sp_r, sp_g, sp_b = _lerp_rgb((118.0, 130.0, 152.0), (255.0, 214.0, 88.0), solar_blend)
        sp_r9, sp_g9, sp_b9 = sp_r * 0.90, sp_g * 0.90, sp_b * 0.90
        beacon_era = _smoothstep(2.15, 2.55, era_pos) * (1.0 - _smoothstep(4.05, 4.45, era_pos))
        neon_vis = _smoothstep(2.94, 3.26, era_pos) * (1.0 - _smoothstep(3.96, 4.26, era_pos))
        ring_vis = solar_blend * (1.0 - reclaim_w * 1.45)
        do_spires = deco_blend > 0.25 and spire_scale > 0.0
        do_neon = neon_vis > 0.04
        do_rings = solar_blend > 0.15 and reclaim_w < 0.65 and ring_vis > 0.05

        if do_spires or do_neon:
            for lt, top_y, bh, _ in active_lots:
                if do_spires and lt['has_spire'] and bh >= min_spire_h:
                    sp_h = int(round(lt['spire_h'] * spire_scale))
                    if sp_h > 0:
                        sx = lt['x0'] + lt['w'] // 2
                        tip_y = top_y - sp_h
                        if tip_y < 0:
                            tip_y = 0
                        i = tip_y * w3 + sx * 3
                        for _ in range(tip_y, top_y):
                            mv[i] = mv[i] * 0.10 + sp_r9
                            mv[i + 1] = mv[i + 1] * 0.10 + sp_g9
                            mv[i + 2] = mv[i + 2] * 0.10 + sp_b9
                            i += w3

                        if beacon_era > 0.05:
                            bs = math.sin(now * 3.1 + lt['beacon_phase'])
                            if bs > 0.0:
                                blink = bs ** 2.6
                                if blink > 0.05:
                                    bc = lt['beacon_col']
                                    b = blink * beacon_era
                                    ti = tip_y * w3 + sx * 3
                                    v0 = mv[ti] + bc[0] * b
                                    v1 = mv[ti + 1] + bc[1] * b
                                    v2 = mv[ti + 2] + bc[2] * b
                                    mv[ti] = 255.0 if v0 > 255.0 else v0
                                    mv[ti + 1] = 255.0 if v1 > 255.0 else v1
                                    mv[ti + 2] = 255.0 if v2 > 255.0 else v2

                        if do_rings and lt['solar_ring']:
                            ring_y = top_y - (sp_h // 2 if sp_h >= 2 else 1)
                            if ring_y < 1:
                                ring_y = 1
                            rpulse = 0.80 + 0.20 * math.sin(now * 2.8 + lt['beacon_phase'])
                            gr, gg, gb = 255.0 * rpulse, 216.0 * rpulse, 62.0 * rpulse
                            self.__blend_px(sx, ring_y, gr, gg, gb, 0.98 * ring_vis)
                            if sx - 1 >= 0:
                                self.__blend_px(sx - 1, ring_y, gr, gg, gb, 0.78 * ring_vis)
                            if sx + 1 < w:
                                self.__blend_px(sx + 1, ring_y, gr, gg, gb, 0.78 * ring_vis)

                if do_neon and lt['neon'] is not None and bh >= 6:
                    self.__render_neon_billboard(lt, top_y, prom_y, neon_vis)

        # PHASE 4: Solarpunk Rooftop Gardens, Hanging Vines, Blossoms & Moss (Cached Static 2D Grid!)
        if vine_grow > 0.04 and self.__civ_n_cols > 0:
            self.__render_all_gardens_and_vines(bhs, bh_tuple, prom_y, vine_grow, reclaim_w, night_lit)

    def __render_all_gardens_and_vines(
        self,
        bhs: list[int],
        bh_tuple: tuple[int, ...],
        prom_y: int,
        vine_grow: float,
        reclaim_w: float,
        night_lit: float,
    ):
        """Render ALL rooftop gardens, hanging vines, blossoms & moss via cached static 2D masks!"""
        w = self.__w
        cflat = self.__canvas_flat
        gbuf_full = self.__bldg_gather_buf

        if bh_tuple != self.__vine_ty_key:
            lot_ah = self.__lot_avail_h
            lot_ty = self.__lot_top_y
            any_v = False
            for i, bh in enumerate(bhs):
                if bh >= 2:
                    ty = prom_y - bh
                    if ty < 3:
                        ty = 3
                    lot_ah[i] = prom_y - ty
                    lot_ty[i] = ty
                    any_v = True
                else:
                    lot_ah[i] = 0
                    lot_ty[i] = prom_y
            if not any_v:
                self.__vine_ty_key = bh_tuple
                self.__vine_ty_cache = None
                return
            col_lot = self.__civ_col_lot
            col_ah = lot_ah[col_lot]
            col_ah_f = col_ah.astype(np.float32)
            col_ty = lot_ty[col_lot]
            col_x_1d = self.__civ_col_x_1d
            active_c = col_ah >= 2
            can92_m = active_c & self.__civ_col_can92
            can_oth_m = active_c & (~self.__civ_col_can92)
            can_92_i = (col_ty[can92_m] * w + col_x_1d[can92_m]) if np.any(can92_m) else np.empty(0, dtype=np.intp)
            if np.any(can_oth_m):
                ty_o = col_ty[can_oth_m]
                x_o = col_x_1d[can_oth_m]
                can_90_i = np.maximum(0, ty_o - 1) * w + x_o
                can_84_i = ty_o * w + x_o
            else:
                can_90_i = can_84_i = np.empty(0, dtype=np.intp)
            v_px = (col_ty[np.newaxis, :] * w + self.__civ_v_dy_w) + self.__civ_col_x_2d
            self.__vine_ty_key = bh_tuple
            self.__vine_ty_cache = (col_ah_f, lot_ty.tolist(), can_92_i, can_90_i, can_84_i, v_px)

        if self.__vine_ty_cache is None:
            return

        col_ah_f, ty_list, can_92_i, can_90_i, can_84_i, v_px = self.__vine_ty_cache

        eh_r, eh_g, eh_b = _lerp_rgb((58.0, 214.0, 92.0), (24.0, 128.0, 68.0), night_lit * 0.55)
        el_r, el_g, el_b = _lerp_rgb((28.0, 146.0, 66.0), (14.0, 82.0, 48.0), night_lit * 0.55)
        col_a = self.__tmp_rgb_a

        # 1. Lush emerald rooftop garden canopy (zero-alloc take blend)
        n92 = len(can_92_i)
        if n92:
            a = 0.92 * vine_grow
            col_a[0], col_a[1], col_a[2] = eh_r * a, eh_g * a, eh_b * a
            g = gbuf_full[:n92]
            cflat.take(can_92_i, axis=0, out=g)
            g *= 1.0 - a
            g += col_a
            cflat[can_92_i] = g
        n90 = len(can_90_i)
        if n90:
            a90 = 0.90 * vine_grow
            col_a[0], col_a[1], col_a[2] = eh_r * a90, eh_g * a90, eh_b * a90
            g = gbuf_full[:n90]
            cflat.take(can_90_i, axis=0, out=g)
            g *= 1.0 - a90
            g += col_a
            cflat[can_90_i] = g
            a84 = 0.84 * vine_grow
            col_a[0], col_a[1], col_a[2] = el_r * a84, el_g * a84, el_b * a84
            cflat.take(can_84_i, axis=0, out=g)
            g *= 1.0 - a84
            g += col_a
            cflat[can_84_i] = g

        # 2. Asymmetric cascading hanging vines (cached index arrays whenever discrete max_lens unchanged!)
        vine_reach = 0.36 * vine_grow + 0.46 * reclaim_w
        col_vl = self.__civ_col_vl_lo if reclaim_w < 0.45 else self.__civ_col_vl_hi
        tmp_f = self.__civ_tmp_f
        max_lens = self.__civ_max_lens
        np.multiply(col_ah_f, col_vl, out=tmp_f)
        tmp_f *= vine_reach
        np.rint(tmp_f, out=tmp_f)
        np.copyto(max_lens, tmp_f, casting='unsafe')

        ml_key = (bh_tuple, max_lens.tobytes())
        if ml_key != self.__vine_ml_key:
            max_ml = int(max_lens.max())
            if max_ml > 0:
                v_dy = self.__civ_v_dy[:max_ml]
                v_px_s = v_px[:max_ml]
                vhi_i = v_px_s[(v_dy < max_lens[np.newaxis, :]) & self.__civ_v_parity[:max_ml]]
                if max_ml > 1:
                    vlo_i = v_px_s[(v_dy < (max_lens[np.newaxis, :] - 1)) & self.__civ_v_not_parity[:max_ml]]
                else:
                    vlo_i = np.empty(0, dtype=np.intp)
                w3 = self.__w3
                b_even: list[tuple[int, float, float, float, float]] = []
                b_odd: list[tuple[int, float, float, float, float, int, float]] = []
                if max_ml >= 2:
                    for ml, (l_idx, vx, ci, x0, br, bg, bb) in zip(max_lens.tolist(), self.__civ_blossom_cols):
                        if ml < 2:
                            continue
                        top_y = ty_list[l_idx]
                        b_y = top_y + 1 + ((ci * 3 + x0) % (ml - 1))
                        if b_y >= prom_y:
                            b_y = prom_y - 1
                        bi = b_y * w3 + vx * 3
                        ph1 = vx * 1.7 + b_y
                        if (ci & 1) == 0:
                            b_even.append((bi, ph1, br, bg, bb))
                        else:
                            if ml >= 5:
                                b_y2 = top_y + ml - 2
                                if b_y2 >= prom_y:
                                    b_y2 = prom_y - 1
                                bi2 = b_y2 * w3 + vx * 3
                                ph2 = vx * 2.3 + b_y2
                            else:
                                bi2 = -1
                                ph2 = 0.0
                            b_odd.append((bi, ph1, br, bg, bb, bi2, ph2))
                self.__vine_ml_cache = (max_ml, vhi_i, vlo_i, tuple(b_even), tuple(b_odd))
            else:
                self.__vine_ml_cache = (0, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), (), ())
            self.__vine_ml_key = ml_key

        max_ml, vhi_i, vlo_i, b_even, b_odd = self.__vine_ml_cache
        if max_ml > 0:
            va = _clamp(0.76 * vine_grow + 0.18 * reclaim_w, 0.0, 0.94)
            inv_va = 1.0 - va
            nhi = len(vhi_i)
            if nhi:
                col_a[0], col_a[1], col_a[2] = eh_r * va, eh_g * va, eh_b * va
                g = gbuf_full[:nhi]
                cflat.take(vhi_i, axis=0, out=g)
                g *= inv_va
                g += col_a
                cflat[vhi_i] = g
            nlo = len(vlo_i)
            if nlo:
                col_a[0], col_a[1], col_a[2] = el_r * va, el_g * va, el_b * va
                g = gbuf_full[:nlo]
                cflat.take(vlo_i, axis=0, out=g)
                g *= inv_va
                g += col_a
                cflat[vlo_i] = g

        # 3. Sparkling pink, gold & mint blossoms across active vine columns (pre-filtered!)
        if max_ml >= 2 and (reclaim_w > 0.06 or vine_grow > 0.65):
            b_rec_a = 1.0 if 1.15 * reclaim_w > 1.0 else 1.15 * reclaim_w
            b_vg_a = 0.35 * vine_grow
            ba_even = b_vg_a if b_vg_a > b_rec_a else b_rec_a
            ba_odd = b_rec_a
            mv = self.__canvas_mv
            sin = math.sin
            now = self.__time
            t26 = now * 2.6
            if ba_even > 0.12 and b_even:
                inv_even = 1.0 - ba_even
                for bi, ph1, br, bg, bb in b_even:
                    pba = (0.82 + 0.18 * sin(t26 + ph1)) * ba_even
                    mv[bi] = mv[bi] * inv_even + br * pba
                    mv[bi + 1] = mv[bi + 1] * inv_even + bg * pba
                    mv[bi + 2] = mv[bi + 2] * inv_even + bb * pba
            if ba_odd > 0.12 and b_odd:
                inv_odd = 1.0 - ba_odd
                do_b2 = reclaim_w > 0.25
                ba2 = ba_odd * 0.92
                if ba2 > 1.0:
                    ba2 = 1.0
                inv_ba2 = 1.0 - ba2
                t31 = now * 3.1
                for bi, ph1, br, bg, bb, bi2, ph2 in b_odd:
                    pba = (0.82 + 0.18 * sin(t26 + ph1)) * ba_odd
                    mv[bi] = mv[bi] * inv_odd + br * pba
                    mv[bi + 1] = mv[bi + 1] * inv_odd + bg * pba
                    mv[bi + 2] = mv[bi + 2] * inv_odd + bb * pba
                    if do_b2 and bi2 >= 0:
                        pba2 = (0.80 + 0.20 * sin(t31 + ph2)) * ba2
                        mv[bi2] = mv[bi2] * inv_ba2 + br * pba2
                        mv[bi2 + 1] = mv[bi2 + 1] * inv_ba2 + bg * pba2
                        mv[bi2 + 2] = mv[bi2 + 2] * inv_ba2 + bb * pba2

        # 4. Upward creeping riverside moss on lower ruin walls in Epoch 5 (cached!)
        if reclaim_w > 0.10:
            moss_hs = self.__civ_moss_hs
            np.multiply(col_ah_f, reclaim_w * 0.42, out=tmp_f)
            np.rint(tmp_f, out=tmp_f)
            np.copyto(moss_hs, tmp_f, casting='unsafe')
            moss_key = (bh_tuple, moss_hs.tobytes())
            if moss_key != self.__vine_moss_key:
                max_mh = int(moss_hs.max())
                if max_mh > 0:
                    moss_i = self.__civ_m_px[:max_mh][
                        self.__civ_m_valid_base[:max_mh] & (self.__civ_v_dy[:max_mh] < moss_hs[np.newaxis, :])
                    ]
                else:
                    moss_i = np.empty(0, dtype=np.intp)
                self.__vine_moss_key = moss_key
                self.__vine_moss_cache = moss_i
            moss_i = self.__vine_moss_cache
            nm = len(moss_i)
            if nm:
                ma = 0.76 * reclaim_w
                if ma > 1.0:
                    ma = 1.0
                col_a[0], col_a[1], col_a[2] = el_r * ma, el_g * ma, el_b * ma
                g = gbuf_full[:nm]
                cflat.take(moss_i, axis=0, out=g)
                g *= 1.0 - ma
                g += col_a
                cflat[moss_i] = g

    def __render_cottage(self, lt: dict[str, Any], cot_u: float, night_lit: float):
        """Render a cozy riverside pixel cottage with pitched roof & warm glowing window."""
        x0 = lt['x0']
        lw = lt['w']
        w = self.__w
        w3 = self.__w3
        ground_y = self.__ground_y
        prom_y = self.__promenade_y
        mv = self.__canvas_mv
        cw = min(lw, 4 if w >= 48 else 3)
        cx0 = x0 + (lw - cw) // 2
        ch = 2 if self.__h >= 24 else 1

        wr, wg, wb = _lerp_rgb((232.0, 216.0, 184.0), (112.0, 98.0, 88.0), night_lit * 0.7)
        rr, rg, rb = _lerp_rgb(lt['cottage_roof'], (96.0, 42.0, 44.0), night_lit * 0.6)

        a = 1.0 if cot_u > 1.0 else cot_u
        inv_a = 1.0 - a
        wra, wga, wba = wr * a, wg * a, wb * a
        rra, rga, rba = rr * a, rg * a, rb * a
        lo_x = 0 if cx0 < 0 else cx0
        hi_x = w if cx0 + cw > w else cx0 + cw

        for wy in range(prom_y - ch, prom_y):
            if 0 <= wy < ground_y:
                i = wy * w3 + lo_x * 3
                end_i = wy * w3 + hi_x * 3
                while i < end_i:
                    mv[i] = mv[i] * inv_a + wra
                    mv[i + 1] = mv[i + 1] * inv_a + wga
                    mv[i + 2] = mv[i + 2] * inv_a + wba
                    i += 3

        roof_y = prom_y - ch - 1
        if 0 <= roof_y < ground_y:
            i = roof_y * w3 + lo_x * 3
            end_i = roof_y * w3 + hi_x * 3
            while i < end_i:
                mv[i] = mv[i] * inv_a + rra
                mv[i + 1] = mv[i + 1] * inv_a + rga
                mv[i + 2] = mv[i + 2] * inv_a + rba
                i += 3
            if cw >= 3 and roof_y - 1 >= 0:
                rx0 = 0 if cx0 + 1 < 0 else cx0 + 1
                rx1 = w if cx0 + cw - 1 > w else cx0 + cw - 1
                i = (roof_y - 1) * w3 + rx0 * 3
                end_i = (roof_y - 1) * w3 + rx1 * 3
                while i < end_i:
                    mv[i] = mv[i] * inv_a + rra
                    mv[i + 1] = mv[i + 1] * inv_a + rga
                    mv[i + 2] = mv[i + 2] * inv_a + rba
                    i += 3

        win_y = prom_y - 1
        win_x = cx0 + cw // 2
        flicker = 0.88 + 0.12 * math.sin(self.__time * 4.2 + x0)
        if 0 <= win_y < ground_y:
            if 0 <= win_x < w:
                fa = flicker * a
                i = win_y * w3 + win_x * 3
                mv[i] = mv[i] * inv_a + 255.0 * fa
                mv[i + 1] = mv[i + 1] * inv_a + 204.0 * fa
                mv[i + 2] = mv[i + 2] * inv_a + 84.0 * fa
            if cw >= 4 and win_x - 1 >= cx0 and 0 <= win_x - 1 < w:
                a2 = cot_u * 0.85
                if a2 > 1.0:
                    a2 = 1.0
                inv_a2 = 1.0 - a2
                fa2 = flicker * a2
                i = win_y * w3 + (win_x - 1) * 3
                mv[i] = mv[i] * inv_a2 + 255.0 * fa2
                mv[i + 1] = mv[i + 1] * inv_a2 + 178.0 * fa2
                mv[i + 2] = mv[i + 2] * inv_a2 + 68.0 * fa2

    def __render_neon_billboard(self, lt: dict[str, Any], top_y: int, prom_y: int, neon_vis: float):
        """Render animated cyberpunk glowing neon signage with vivid colored facade glow."""
        nb = lt['neon']
        now = self.__time
        w = self.__w
        w3 = self.__w3
        mv = self.__canvas_mv

        sx0 = lt['x0'] + nb['x_off']
        sy0 = min(prom_y - nb['sh'] - 1, top_y + nb['y_off'])
        if sy0 < top_y:
            sy0 = top_y
        sw = nb['sw']
        sh = nb['sh']
        sx1 = sx0 + sw
        sy1 = sy0 + sh
        ca_r, ca_g, ca_b = nb['col_a']
        cb_r, cb_g, cb_b = nb['col_b']
        mode = nb['mode']
        t_anim = now * nb['speed'] + nb['phase']

        flick = 0.93 + 0.07 * math.sin(now * 19.0 + nb['phase'])
        if math.sin(now * 5.7 + nb['phase'] * 3.0) > 0.965:
            flick *= 0.65

        # Electric colored light-bleed onto surrounding dark tower facade (direct memoryview!)
        halo_a = 0.28 * neon_vis * flick
        hr, hg, hb = ca_r * halo_a, ca_g * halo_a, ca_b * halo_a
        hy0 = 0 if sy0 - 1 < 0 else sy0 - 1
        hy1 = prom_y if sy1 + 1 > prom_y else sy1 + 1
        hx0 = 0 if sx0 - 1 < 0 else sx0 - 1
        hx1 = w if sx1 + 1 > w else sx1 + 1
        for hy in range(hy0, hy1):
            row_off = hy * w3
            if sy0 <= hy < sy1:
                if hx0 < sx0:
                    i = row_off + hx0 * 3
                    mv[i] += hr
                    mv[i + 1] += hg
                    mv[i + 2] += hb
                if sx1 < hx1:
                    i = row_off + sx1 * 3
                    mv[i] += hr
                    mv[i + 1] += hg
                    mv[i + 2] += hb
            else:
                i = row_off + hx0 * 3
                end_i = row_off + hx1 * 3
                while i < end_i:
                    mv[i] += hr
                    mv[i + 1] += hg
                    mv[i + 2] += hb
                    i += 3

        step = math.floor(t_anim)
        nv = 1.0 if neon_vis > 1.0 else neon_vis
        inv_nv = 1.0 - nv
        fa = flick * nv
        da = 0.24 * nv
        ca_fa_r, ca_fa_g, ca_fa_b = ca_r * fa, ca_g * fa, ca_b * fa
        cb_fa_r, cb_fa_g, cb_fa_b = cb_r * fa, cb_g * fa, cb_b * fa
        dim_r, dim_g, dim_b = ca_r * da, ca_g * da, ca_b * da

        ry0 = 0 if sy0 >= 0 else -sy0
        ry1 = sh if sy1 <= prom_y else prom_y - sy0
        rx0 = 0 if sx0 >= 0 else -sx0
        rx1 = sw if sx1 <= w else w - sx0
        if ry0 >= ry1 or rx0 >= rx1:
            return

        if mode == 'marquee':
            for ry in range(ry0, ry1):
                base = (sy0 + ry) * w3 + sx0 * 3
                ry2_step = ry * 2 + step
                for rx in range(rx0, rx1):
                    i = base + rx * 3
                    if (rx + ry2_step) % 3 != 0:
                        if (rx + step) % 3 == 0:
                            mv[i] = mv[i] * inv_nv + cb_fa_r
                            mv[i + 1] = mv[i + 1] * inv_nv + cb_fa_g
                            mv[i + 2] = mv[i + 2] * inv_nv + cb_fa_b
                        else:
                            mv[i] = mv[i] * inv_nv + ca_fa_r
                            mv[i + 1] = mv[i + 1] * inv_nv + ca_fa_g
                            mv[i + 2] = mv[i + 2] * inv_nv + ca_fa_b
                    else:
                        mv[i] = mv[i] * inv_nv + dim_r
                        mv[i + 1] = mv[i + 1] * inv_nv + dim_g
                        mv[i + 2] = mv[i + 2] * inv_nv + dim_b
        elif mode == 'bars':
            for ry in range(ry0, ry1):
                base = (sy0 + ry) * w3 + sx0 * 3
                if ry == 0:
                    for rx in range(rx0, rx1):
                        i = base + rx * 3
                        if ((step + rx) & 1) == 0:
                            mv[i] = mv[i] * inv_nv + cb_fa_r
                            mv[i + 1] = mv[i + 1] * inv_nv + cb_fa_g
                            mv[i + 2] = mv[i + 2] * inv_nv + cb_fa_b
                        else:
                            mv[i] = mv[i] * inv_nv + ca_fa_r
                            mv[i + 1] = mv[i + 1] * inv_nv + ca_fa_g
                            mv[i + 2] = mv[i + 2] * inv_nv + ca_fa_b
                else:
                    i = base + rx0 * 3
                    end_i = base + rx1 * 3
                    while i < end_i:
                        mv[i] = mv[i] * inv_nv + ca_fa_r
                        mv[i + 1] = mv[i + 1] * inv_nv + ca_fa_g
                        mv[i + 2] = mv[i + 2] * inv_nv + ca_fa_b
                        i += 3
        elif mode == 'vertical':
            for ry in range(ry0, ry1):
                rem = (ry - step) % 3
                if rem == 1:
                    rr_v, rg_v, rb_v = cb_fa_r, cb_fa_g, cb_fa_b
                elif rem != 0:
                    rr_v, rg_v, rb_v = ca_fa_r, ca_fa_g, ca_fa_b
                else:
                    rr_v, rg_v, rb_v = dim_r, dim_g, dim_b
                base = (sy0 + ry) * w3
                i = base + (sx0 + rx0) * 3
                end_i = base + (sx0 + rx1) * 3
                while i < end_i:
                    mv[i] = mv[i] * inv_nv + rr_v
                    mv[i + 1] = mv[i + 1] * inv_nv + rg_v
                    mv[i + 2] = mv[i + 2] * inv_nv + rb_v
                    i += 3
        else:
            pulse_f = (0.66 + 0.34 * math.sin(t_anim * 0.9)) * fa
            cp_r, cp_g, cp_b = ca_r * pulse_f, ca_g * pulse_f, ca_b * pulse_f
            has_core_row = sh >= 3
            for ry in range(ry0, ry1):
                base = (sy0 + ry) * w3 + sx0 * 3
                if has_core_row and ry == 1:
                    for rx in range(rx0, rx1):
                        i = base + rx * 3
                        if 0 < rx < sw - 1:
                            mv[i] = mv[i] * inv_nv + cb_fa_r
                            mv[i + 1] = mv[i + 1] * inv_nv + cb_fa_g
                            mv[i + 2] = mv[i + 2] * inv_nv + cb_fa_b
                        else:
                            mv[i] = mv[i] * inv_nv + cp_r
                            mv[i + 1] = mv[i + 1] * inv_nv + cp_g
                            mv[i + 2] = mv[i + 2] * inv_nv + cp_b
                else:
                    i = base + rx0 * 3
                    end_i = base + rx1 * 3
                    while i < end_i:
                        mv[i] = mv[i] * inv_nv + cp_r
                        mv[i + 1] = mv[i + 1] * inv_nv + cp_g
                        mv[i + 2] = mv[i + 2] * inv_nv + cp_b
                        i += 3

    def __render_sky_bridges_and_turbines(self, era_pos: float):
        """Render graceful glowing Solarpunk sky-bridges & rotating spire wind-turbines."""
        solar_in = _smoothstep(4.02, 4.45, era_pos)
        reclaim_fade = 1.0 - _smoothstep(5.32, 5.66, era_pos)
        if solar_in * reclaim_fade <= 0.03:
            return

        reclaim_w = _smoothstep(5.00, 5.55, era_pos)
        ground_y = self.__ground_y
        w = self.__w
        w3 = self.__w3
        mv = self.__canvas_mv
        now = self.__time
        rec72 = reclaim_w * 0.72
        inv_r72 = 1.0 - rec72

        # 1. Glowing arched sky-bridges spanning cleanly across open sky between spires!
        for br in self.__sky_bridges:
            dl = br['delay']
            bu = _smoothstep(dl, dl + 0.22, era_pos) * reclaim_fade
            if bu <= 0.03:
                continue
            x0, x1, by = br['x0'], br['x1'], br['y']
            if by < 3 or by >= ground_y - 2:
                continue
            span = x1 - x0 if x1 > x0 else 1
            shimmer = 0.86 + 0.14 * math.sin(now * 2.4 + br['phase'])
            a_br = 0.96 * bu
            inv_br = 1.0 - a_br
            br_r = (255.0 * shimmer * inv_r72 + 56.0 * rec72) * a_br
            br_g = (224.0 * shimmer * inv_r72 + 178.0 * rec72) * a_br
            br_b = (112.0 * shimmer * inv_r72 + 92.0 * rec72) * a_br
            a_vn = 0.78 * bu
            inv_vn = 1.0 - a_vn
            vn_r, vn_g, vn_b = 48.0 * a_vn, 206.0 * a_vn, 92.0 * a_vn
            inv_span = 1.0 / float(span)
            lo_x = 0 if x0 < 0 else x0
            hi_x = w - 1 if x1 >= w else x1
            for bx in range(lo_x, hi_x + 1):
                frac = (bx - x0) * inv_span
                arch = -1 if (span >= 3 and 0.22 <= frac <= 0.78) else 0
                py = by + arch
                if py < 1:
                    py = 1
                i = py * w3 + bx * 3
                mv[i] = mv[i] * inv_br + br_r
                mv[i + 1] = mv[i + 1] * inv_br + br_g
                mv[i + 2] = mv[i + 2] * inv_br + br_b
                if py + 1 < ground_y and (bx & 1) == 0:
                    j = i + w3
                    mv[j] = mv[j] * inv_vn + vn_r
                    mv[j + 1] = mv[j + 1] * inv_vn + vn_g
                    mv[j + 2] = mv[j + 2] * inv_vn + vn_b

        # 2. Rotating mini wind-turbines perched atop outer lower spires
        turb_vis = _smoothstep(4.20, 4.55, era_pos) * (1.0 - _smoothstep(5.05, 5.38, era_pos))
        if turb_vis > 0.05 and w >= 48:
            tr, tg, tb_c = 238.0 * turb_vis, 248.0 * turb_vis, 246.0 * turb_vis
            two_pi_3 = 2.0 * math.pi / 3.0
            add_sp = self.__add_subpixel
            for tb in self.__turbines:
                bh = self.__lots[tb['lot_idx']]['cur_h']
                if bh < 3:
                    continue
                cx = tb['x']
                cy = float(self.__promenade_y) - bh - 2.6
                if cy < 1.5:
                    continue
                icx = int(round(cx))
                self.__blend_px(icx, int(round(cy + 1.0)), 214.0, 226.0, 222.0, 0.82 * turb_vis)
                self.__blend_px(icx, int(round(cy)), 255.0, 246.0, 210.0, 0.95 * turb_vis)
                ang0 = now * tb['speed'] + tb['phase']
                for b_idx in range(3):
                    a = ang0 + b_idx * two_pi_3
                    add_sp(cx + math.cos(a) * 1.55, cy + math.sin(a) * 1.55, tr, tg, tb_c, ground_y)

    def __render_cranes_and_sparks(self, era_pos: float):
        """Render animated yellow lattice tower cranes + bright cyan-white welding sparks!"""
        ground_y = self.__ground_y
        prom_y = self.__promenade_y
        w = self.__w
        w3 = self.__w3
        mv = self.__canvas_mv
        now = self.__time

        for cr in self.__cranes:
            se = cr['start_era']
            ee = cr['end_era']
            if era_pos < se or era_pos > ee:
                continue
            fade = _smoothstep(se, se + 0.08, era_pos) * (1.0 - _smoothstep(ee - 0.10, ee, era_pos))
            if fade <= 0.02:
                continue

            lt = self.__lots[cr['lot_idx']]
            bh = lt['cur_h']
            base_y = max(3, int(round(prom_y - bh)))
            mast_h = max(2, int(round(cr['mast_extra'] * fade)))
            top_y = max(1, base_y - mast_h)
            mx = lt['x0'] + (1 if lt['w'] >= 3 else 0)

            inv_f = 1.0 - fade
            yh_r, yh_g, yh_b = 255.0 * fade, 206.0 * fade, 44.0 * fade
            yl_r, yl_g, yl_b = 168.0 * fade, 122.0 * fade, 26.0 * fade

            y_end = prom_y if base_y + 1 > prom_y else base_y + 1
            if 0 <= mx < w:
                i = top_y * w3 + mx * 3
                even = True
                for _ in range(top_y, y_end):
                    if even:
                        mv[i] = mv[i] * inv_f + yh_r
                        mv[i + 1] = mv[i + 1] * inv_f + yh_g
                        mv[i + 2] = mv[i + 2] * inv_f + yh_b
                    else:
                        mv[i] = mv[i] * inv_f + yl_r
                        mv[i + 1] = mv[i + 1] * inv_f + yl_g
                        mv[i + 2] = mv[i + 2] * inv_f + yl_b
                    even = not even
                    i += w3

            swing = 0.55 + 0.45 * math.sin(now * 0.65 + cr['phase'])
            j_len = max(2, int(round(cr['jib_len'] * swing)))
            d = cr['jib_dir']
            top_off = top_y * w3
            cw_r, cw_g, cw_b = 124.0 * fade, 128.0 * fade, 138.0 * fade
            for step in range(-2, j_len + 1):
                jx = mx + d * step
                if 0 <= jx < w:
                    i = top_off + jx * 3
                    if step == -2:
                        mv[i] = mv[i] * inv_f + cw_r
                        mv[i + 1] = mv[i + 1] * inv_f + cw_g
                        mv[i + 2] = mv[i + 2] * inv_f + cw_b
                    elif step >= 0 and (step & 1) == 0:
                        mv[i] = mv[i] * inv_f + yh_r
                        mv[i + 1] = mv[i + 1] * inv_f + yh_g
                        mv[i + 2] = mv[i + 2] * inv_f + yh_b
                    else:
                        mv[i] = mv[i] * inv_f + yl_r
                        mv[i + 1] = mv[i + 1] * inv_f + yl_g
                        mv[i + 2] = mv[i + 2] * inv_f + yl_b

            trolley_frac = 0.35 + 0.52 * (0.5 + 0.5 * math.sin(now * 1.15 + cr['phase'] * 1.7))
            tx = mx + d * max(1, int(round(j_len * trolley_frac)))
            cable_len = 1 + int(round((mast_h - 1) * (0.35 + 0.45 * (0.5 + 0.5 * math.cos(now * 1.4 + cr['phase'])))))
            if 0 <= tx < w:
                c_end = base_y if top_y + 1 + cable_len > base_y else top_y + 1 + cable_len
                cfade = 0.72 * fade
                inv_c = 1.0 - cfade
                cr_c, cg_c, cb_c = 186.0 * cfade, 196.0 * cfade, 212.0 * cfade
                i = (top_y + 1) * w3 + tx * 3
                for _ in range(top_y + 1, c_end):
                    mv[i] = mv[i] * inv_c + cr_c
                    mv[i + 1] = mv[i + 1] * inv_c + cg_c
                    mv[i + 2] = mv[i + 2] * inv_c + cb_c
                    i += w3
                hook_y = base_y - 1 if top_y + cable_len > base_y - 1 else top_y + cable_len
                if 0 <= hook_y < ground_y:
                    hf = 0.92 * fade
                    inv_h = 1.0 - hf
                    hi = hook_y * w3 + tx * 3
                    mv[hi] = mv[hi] * inv_h + 238.0 * hf
                    mv[hi + 1] = mv[hi + 1] * inv_h + 154.0 * hf
                    mv[hi + 2] = mv[hi + 2] * inv_h + 62.0 * hf

            if top_y - 1 >= 0 and 0 <= mx < w:
                b_pulse = (0.55 + 0.45 * math.sin(now * 5.2 + cr['phase'])) * fade
                bi = (top_y - 1) * w3 + mx * 3
                mv[bi] = mv[bi] * inv_f + 255.0 * b_pulse
                mv[bi + 1] = mv[bi + 1] * inv_f + 138.0 * b_pulse
                mv[bi + 2] = mv[bi + 2] * inv_f + 34.0 * b_pulse

        # Vivid cyan-white welding arc flashes & falling orange-white sparks!
        if self.__weld_sparks:
            add_sp = self.__add_subpixel
            floor = math.floor
            for sx, sy, _, _, age, _, inv_life, is_core in self.__weld_sparks:
                u = age * inv_life
                inten = 1.0 - u if u < 1.0 else 0.0
                if is_core:
                    # Core flash + 3-neighbor halo share one sub-pixel grid (4x fewer floor/weight ops!)
                    cr_w, cg_w, cb_w = 250.0 * inten, 255.0 * inten, 255.0 * inten
                    hr, hg, hb = 76.0 * inten, 210.0 * inten, 255.0 * inten
                    lx0 = floor(sx)
                    ly0 = floor(sy)
                    fx = sx - lx0
                    fy = sy - ly0
                    omfx = 1.0 - fx
                    omfy = 1.0 - fy
                    w00 = omfx * omfy
                    w10 = fx * omfy
                    w01 = omfx * fy
                    w11 = fx * fy
                    if w00 <= 0.01:
                        w00 = 0.0
                    if w10 <= 0.01:
                        w10 = 0.0
                    if w01 <= 0.01:
                        w01 = 0.0
                    if w11 <= 0.01:
                        w11 = 0.0
                    # Row ly0 - 1 (from (sx, sy - 1))
                    py = ly0 - 1
                    if 0 <= py < ground_y:
                        ro = py * w3
                        if w00 and 0 <= lx0 < w:
                            i0 = ro + lx0 * 3
                            mv[i0] += hr * w00
                            mv[i0 + 1] += hg * w00
                            mv[i0 + 2] += hb * w00
                        if w10 and 0 <= lx0 + 1 < w:
                            i0 = ro + (lx0 + 1) * 3
                            mv[i0] += hr * w10
                            mv[i0 + 1] += hg * w10
                            mv[i0 + 2] += hb * w10
                    # Row ly0
                    if 0 <= ly0 < ground_y:
                        ro = ly0 * w3
                        if w00 and 0 <= lx0 - 1 < w:
                            i0 = ro + (lx0 - 1) * 3
                            mv[i0] += hr * w00
                            mv[i0 + 1] += hg * w00
                            mv[i0 + 2] += hb * w00
                        if 0 <= lx0 < w:
                            hw = w10 + w01
                            i0 = ro + lx0 * 3
                            mv[i0] += cr_w * w00 + hr * hw
                            mv[i0 + 1] += cg_w * w00 + hg * hw
                            mv[i0 + 2] += cb_w * w00 + hb * hw
                        if 0 <= lx0 + 1 < w:
                            hw = w00 + w11
                            i0 = ro + (lx0 + 1) * 3
                            mv[i0] += cr_w * w10 + hr * hw
                            mv[i0 + 1] += cg_w * w10 + hg * hw
                            mv[i0 + 2] += cb_w * w10 + hb * hw
                        if w10 and 0 <= lx0 + 2 < w:
                            i0 = ro + (lx0 + 2) * 3
                            mv[i0] += hr * w10
                            mv[i0 + 1] += hg * w10
                            mv[i0 + 2] += hb * w10
                    # Row ly0 + 1
                    py = ly0 + 1
                    if 0 <= py < ground_y and (w01 or w11):
                        ro = py * w3
                        if w01 and 0 <= lx0 - 1 < w:
                            i0 = ro + (lx0 - 1) * 3
                            mv[i0] += hr * w01
                            mv[i0 + 1] += hg * w01
                            mv[i0 + 2] += hb * w01
                        if 0 <= lx0 < w:
                            i0 = ro + lx0 * 3
                            mv[i0] += cr_w * w01 + hr * w11
                            mv[i0 + 1] += cg_w * w01 + hg * w11
                            mv[i0 + 2] += cb_w * w01 + hb * w11
                        if 0 <= lx0 + 1 < w:
                            i0 = ro + (lx0 + 1) * 3
                            mv[i0] += cr_w * w11 + hr * w01
                            mv[i0 + 1] += cg_w * w11 + hg * w01
                            mv[i0 + 2] += cb_w * w11 + hb * w01
                        if w11 and 0 <= lx0 + 2 < w:
                            i0 = ro + (lx0 + 2) * 3
                            mv[i0] += hr * w11
                            mv[i0 + 1] += hg * w11
                            mv[i0 + 2] += hb * w11
                else:
                    mu = u * 1.4
                    if mu > 1.0:
                        mu = 1.0
                    inv_mu = 1.0 - mu
                    r = (220.0 * inv_mu + 255.0 * mu) * inten
                    g = (252.0 * inv_mu + 150.0 * mu) * inten
                    b = (255.0 * inv_mu + 40.0 * mu) * inten
                    add_sp(sx, sy, r, g, b, ground_y)

    def __render_smoke(self):
        if not self.__smoke_puffs:
            return
        ground_y = self.__ground_y
        pi = math.pi
        sin = math.sin
        add_sp = self.__add_subpixel
        for sx, sy, _, _, age, _, inv_life in self.__smoke_puffs:
            alpha = sin(age * inv_life * pi) * 0.46
            add_sp(sx, sy, 218.0 * alpha, 224.0 * alpha, 232.0 * alpha, ground_y)

    def __render_promenade_and_street(self, era_pos: float, night_lit: float):
        """Waterfront riverbank -> stone promenade with glowing streetlamps & cruising headlights!"""
        prom_y = self.__promenade_y

        urban_u = _smoothstep(0.85, 1.45, era_pos) * (1.0 - _smoothstep(5.15, 5.72, era_pos))
        solar_u = _smoothstep(4.08, 4.65, era_pos) * (1.0 - _smoothstep(5.15, 5.60, era_pos))

        grass_col = _lerp_rgb((62.0, 162.0, 68.0), (18.0, 42.0, 34.0), night_lit)
        stone_col = _lerp_rgb((118.0, 118.0, 128.0), (30.0, 34.0, 52.0), night_lit)
        qr, qg, qb = _lerp_rgb(grass_col, stone_col, urban_u)
        if solar_u > 0.05:
            qr, qg, qb = _lerp_rgb((qr, qg, qb), (148.0, 182.0, 134.0), solar_u * 0.65)

        q_even = self.__tmp_rgb_a
        q_even[0] = qr * 0.84
        q_even[1] = qg * 0.84
        q_even[2] = qb * 0.84
        q_odd = self.__tmp_rgb_b
        q_odd[0] = qr
        q_odd[1] = qg
        q_odd[2] = qb

        prom_row = self.__canvas[prom_y]
        prom_row[0::2] = q_even
        prom_row[1::2] = q_odd

        if urban_u < 0.4:
            if len(self.__flower_even_xs):
                prom_row[self.__flower_even_xs] = _FLOWER_EVEN
            if len(self.__flower_odd_xs):
                prom_row[self.__flower_odd_xs] = _FLOWER_ODD

        if solar_u > 0.25:
            pr, pg, pb = _lerp_rgb((qr, qg, qb), (44.0, 194.0, 86.0), solar_u)
            pl = self.__tmp_rgb_c
            pl[0] = pr
            pl[1] = pg
            pl[2] = pb
            prom_row[1::4] = pl

        # Glowing waterfront streetlamps (Epoch 1..4) — shimmer vividly into the harbor!
        lamp_vis = (
            _smoothstep(1.18, 1.62, era_pos)
            * (1.0 - _smoothstep(4.95, 5.38, era_pos))
            * (0.35 + 0.65 * night_lit + 0.35 * solar_u)
        )
        if lamp_vis > 1.0:
            lamp_vis = 1.0
        if lamp_vis > 0.05 and prom_y - 1 >= 0:
            neon_u = _smoothstep(2.95, 3.40, era_pos) * (1.0 - _smoothstep(3.95, 4.30, era_pos))
            use_neon = neon_u > 0.25
            nr, ng, nb = _lerp_rgb((255.0, 206.0, 96.0), (48.0, 246.0, 255.0), neon_u) if use_neon else (255.0, 210.0, 98.0)
            mv = self.__canvas_mv
            w3 = self.__w3
            top_off = (prom_y - 1) * w3
            bot_off = prom_y * w3
            t35 = self.__time * 3.5
            sin = math.sin
            for idx, lx in enumerate(self.__lamps):
                b = lamp_vis * (0.92 + 0.08 * sin(t35 + idx * 1.9))
                if use_neon and (idx & 1) == 1:
                    lr, lg, lb = nr * b, ng * b, nb * b
                else:
                    lr, lg, lb = 255.0 * b, 210.0 * b, 98.0 * b
                i0 = top_off + lx * 3
                mv[i0] += lr
                mv[i0 + 1] += lg
                mv[i0 + 2] += lb
                i1 = bot_off + lx * 3
                mv[i1] += lr * 0.45
                mv[i1 + 1] += lg * 0.45
                mv[i1 + 2] += lb * 0.45

        # Cruising street traffic headlights & crimson taillights along avenue (Epochs 2 & 3)
        traffic_vis = _smoothstep(2.15, 2.65, era_pos) * (1.0 - _smoothstep(4.05, 4.45, era_pos))
        if traffic_vis > 0.05:
            hr0, hg0, hb0 = 255.0 * traffic_vis, 242.0 * traffic_vis, 198.0 * traffic_vis
            hr1, hg1, hb1 = 140.0 * traffic_vis, 96.0 * traffic_vis, 48.0 * traffic_vis
            tr0, tg0, tb0 = 255.0 * traffic_vis, 40.0 * traffic_vis, 54.0 * traffic_vis
            tr1, tg1, tb1 = 125.0 * traffic_vis, 18.0 * traffic_vis, 28.0 * traffic_vis
            w = self.__w
            mv = self.__canvas_mv
            row_off = prom_y * self.__w3
            floor = math.floor
            for cx, cdir, _ in self.__street_cars:
                x0 = floor(cx)
                fx = cx - x0
                omfx = 1.0 - fx
                do0 = omfx > 0.01
                do1 = fx > 0.01
                if cdir > 0.0:
                    if do0 and 0 <= x0 - 1 < w:
                        i = row_off + (x0 - 1) * 3
                        mv[i] += hr1 * omfx
                        mv[i + 1] += hg1 * omfx
                        mv[i + 2] += hb1 * omfx
                    if 0 <= x0 < w:
                        i = row_off + x0 * 3
                        if do0:
                            mv[i] += hr0 * omfx
                            mv[i + 1] += hg0 * omfx
                            mv[i + 2] += hb0 * omfx
                        if do1:
                            mv[i] += hr1 * fx
                            mv[i + 1] += hg1 * fx
                            mv[i + 2] += hb1 * fx
                    if do1 and 0 <= x0 + 1 < w:
                        i = row_off + (x0 + 1) * 3
                        mv[i] += hr0 * fx
                        mv[i + 1] += hg0 * fx
                        mv[i + 2] += hb0 * fx
                else:
                    if do0 and 0 <= x0 < w:
                        i = row_off + x0 * 3
                        mv[i] += tr0 * omfx
                        mv[i + 1] += tg0 * omfx
                        mv[i + 2] += tb0 * omfx
                    if 0 <= x0 + 1 < w:
                        i = row_off + (x0 + 1) * 3
                        if do1:
                            mv[i] += tr0 * fx
                            mv[i + 1] += tg0 * fx
                            mv[i + 2] += tb0 * fx
                        if do0:
                            mv[i] += tr1 * omfx
                            mv[i + 1] += tg1 * omfx
                            mv[i + 2] += tb1 * omfx
                    if do1 and 0 <= x0 + 2 < w:
                        i = row_off + (x0 + 2) * 3
                        mv[i] += tr1 * fx
                        mv[i + 1] += tg1 * fx
                        mv[i + 2] += tb1 * fx

    def __render_flyers(self, era_pos: float):
        """Tiny glowing flying cyber-traffic weaving across sky lanes in Epoch 3."""
        fly_vis = _smoothstep(2.98, 3.35, era_pos) * (1.0 - _smoothstep(3.96, 4.28, era_pos))
        if fly_vis <= 0.03:
            return
        ground_y = self.__ground_y
        w = self.__w
        w3 = self.__w3
        mv = self.__canvas_mv
        t25 = self.__time * 2.5
        sin = math.sin
        floor = math.floor
        hr, hg, hb = 255.0 * fly_vis, 250.0 * fly_vis, 245.0 * fly_vis
        f80 = 0.80 * fly_vis
        f36 = 0.36 * fly_vis
        # All 3 trail points of each flyer share the exact same fy!
        for fx0, fy_base, d, _, cr, cg, cb, bob_phase in self.__flyers:
            fy = fy_base + 0.35 * sin(t25 + bob_phase)
            y0 = floor(fy)
            ffy = fy - y0
            omfy = 1.0 - ffy
            y0_ok = 0 <= y0 < ground_y
            y1_ok = ffy > 0.01 and 0 <= y0 + 1 < ground_y
            if not (y0_ok or y1_ok):
                continue
            row0 = y0 * w3
            row1 = (y0 + 1) * w3
            for px, r, g, b in (
                (fx0, hr, hg, hb),
                (fx0 - d * 1.1, cr * f80, cg * f80, cb * f80),
                (fx0 - d * 2.2, cr * f36, cg * f36, cb * f36),
            ):
                x0 = floor(px)
                ffx = px - x0
                omfx = 1.0 - ffx
                x1 = x0 + 1
                if y0_ok:
                    if 0 <= x0 < w:
                        wt = omfx * omfy
                        if wt > 0.01:
                            i0 = row0 + x0 * 3
                            mv[i0] += r * wt
                            mv[i0 + 1] += g * wt
                            mv[i0 + 2] += b * wt
                    if 0 <= x1 < w:
                        wt = ffx * omfy
                        if wt > 0.01:
                            i1 = row0 + x1 * 3
                            mv[i1] += r * wt
                            mv[i1 + 1] += g * wt
                            mv[i1 + 2] += b * wt
                if y1_ok:
                    if 0 <= x0 < w:
                        wt = omfx * ffy
                        if wt > 0.01:
                            i0 = row1 + x0 * 3
                            mv[i0] += r * wt
                            mv[i0 + 1] += g * wt
                            mv[i0 + 2] += b * wt
                    if 0 <= x1 < w:
                        wt = ffx * ffy
                        if wt > 0.01:
                            i1 = row1 + x1 * 3
                            mv[i1] += r * wt
                            mv[i1 + 1] += g * wt
                            mv[i1 + 2] += b * wt

    def __render_reclaim_mist(self, era_pos: float, horizon: np.ndarray):
        """Poetic silvery-emerald forest mist rising gently off the river in late Epoch 5."""
        mist_vis = _smoothstep(5.36, 5.76, era_pos) * (1.0 - _smoothstep(5.90, 6.00, era_pos))
        if mist_vis <= 0.02 or self.__mist_y0 >= self.__ground_y:
            return
        mt = self.__time * 0.85
        c3 = self.__mist_c3
        c3[0] = math.cos(mt) * mist_vis
        c3[1] = math.sin(mt) * mist_vis
        c3[2] = mist_vis
        np.matmul(c3, self.__mist_mat, out=self.__mist_alpha_1d)

        mist_col = self.__mist_col_2d
        np.multiply(horizon, _F32_052, out=mist_col[0])
        mist_col[0] += _MIST_ADD

        np.subtract(_F32_ONE, self.__mist_a3, out=self.__mist_keep)
        dst = self.__sky_view[self.__mist_y0 :]
        dst *= self.__mist_keep
        np.matmul(self.__mist_alpha_col, mist_col, out=self.__mist_tmp_flat)
        dst += self.__mist_tmp

    # ------------------------------------------------------------------
    # RENDER PASS 2: REAL-TIME RIPPLED HARBOR / RIVER REFLECTION
    # ------------------------------------------------------------------

    def __render_water_reflection(
        self,
        horiz_rgb: tuple[float, float, float],
        sun_vis: float,
        moon_vis: float,
        night_lit: float,
    ):
        """Real-time rippled river mirroring the skyline, neon signs, welding sparks, monorail & fireworks!"""
        now = self.__time
        water = self.__water_view
        water_flat = self.__water_flat

        # 1. Both wave fields (src_x & crest_arg) in ONE fused (6, 2*wn) SGEMM (zero 2D trig!)
        cb = math.cos(now * 3.8)
        sb = math.sin(now * 3.8)
        c6 = self.__w_c6
        c6[0] = math.cos(now * 2.9)
        c6[1] = math.sin(now * 2.9)
        c6[2] = cb
        c6[3] = sb
        c6[5] = -now * 3.5
        np.matmul(c6, self.__w_wave_mat, out=self.__w_wave_out_1d)
        src_x = self.__w_src_x
        crest = self.__w_crest
        np.maximum(src_x, _F32_ZERO, out=src_x)
        np.minimum(src_x, self.__w_max_x, out=src_x)

        # Horizontal integer indices + fractional weight (clamped max_x guarantees x1 = x0 + 1 <= w - 1!)
        x0 = self.__w_x0_tmp
        np.copyto(x0, src_x, casting='unsafe')
        np.subtract(src_x, x0, out=self.__w_fx)
        np.add(x0, self.__w_row_offsets_2, out=self.__w_idx0_both)
        np.add(self.__w_idx0_both, self.__w_x1_step, out=self.__w_idx1_both)

        # 2. Cropped static vertical projections of sky & fused (near + hi + 5-tap smear) emissive pass
        np.matmul(self.__w_sky_mat, self.__w_sky_src_2d, out=self.__w_sky_v_2d)
        wtint = self.__w_tint
        wtint[0] = 0.60 - 0.16 * night_lit
        wtint[1] = 0.78 - 0.22 * night_lit
        wtint[2] = 0.94 - 0.16 * night_lit
        self.__w_sky_v *= wtint

        # Exact division-free emissive highlight mask on cropped active sky rows:
        # (M - 0.42)*2.1 + sat*M*0.72 = (max - (0.72/2.82)*min - 79.7553) * (2.82/255)
        em_max = self.__w_em_max
        em_min = self.__w_em_min
        r_ch = self.__w_em_r
        g_ch = self.__w_em_g
        b_ch = self.__w_em_b
        np.maximum(r_ch, g_ch, out=em_max)
        np.maximum(em_max, b_ch, out=em_max)
        np.minimum(r_ch, g_ch, out=em_min)
        np.minimum(em_min, b_ch, out=em_min)
        em_min *= _F32_EM_MIN_RATIO
        em_max -= em_min
        em_max -= _F32_EM_BIAS
        np.maximum(em_max, _F32_ZERO, out=em_max)
        np.minimum(em_max, _F32_EM_MAX_CAP, out=em_max)
        np.multiply(self.__w_em_sky_src, self.__w_em_max_3d, out=self.__w_emissive_sky)
        np.matmul(self.__w_em_mat, self.__w_emissive_sky_2d, out=self.__w_em_v_2d)

        # 3. Single fused horizontal bilinear gather for BOTH sky & emissive (2 take()s + 3 ufuncs!)
        self.__w_both_v_flat.take(self.__w_idx0_both_flat, axis=0, out=self.__w_r_both_flat)
        self.__w_both_v_flat.take(self.__w_idx1_both_flat, axis=0, out=self.__w_tmp_both_flat)
        self.__w_tmp_both -= self.__w_r_both
        self.__w_tmp_both *= self.__w_fx_4d
        self.__w_r_both += self.__w_tmp_both

        # 4. Crest modulation, emissive glint boost & deep-harbor floor (fused multiply into water_view!)
        np.sin(crest, out=crest)
        crest *= _F32_05
        crest += _F32_05

        mod = self.__w_mod
        mod_em = self.__w_mod_em
        np.multiply(crest, _F32_028, out=mod)
        mod += _F32_078

        em_boost = 0.78 + 0.30 * night_lit
        np.power(crest, _F32_135, out=mod_em)
        mod_em *= 0.80 * em_boost
        mod_em += 0.42 * em_boost

        self.__w_r_both *= self.__w_mod_both
        np.add(self.__w_r_sky, self.__w_r_em, out=water)

        hr, hg, hb = horiz_rgb
        dr = hr * 0.08 + 4.0
        dg = hg * 0.08 + 12.0
        db = hb * 0.08 + 26.0
        deep_24 = self.__w_deep_24_2d
        deep_24[0, 0] = dr * 0.24
        deep_24[0, 1] = dg * 0.24
        deep_24[0, 2] = db * 0.24
        deep_76 = self.__w_deep_76
        deep_76[0] = dr * 0.76
        deep_76[1] = dg * 0.76
        deep_76[2] = db * 0.76
        tmp_f = self.__w_tmp_rgb_flat
        np.matmul(self.__w_crest_col, deep_24, out=tmp_f)
        tmp_f += deep_76
        np.maximum(water, self.__w_tmp_rgb, out=water)

        # 5. Shimmering sun/moon specular column on the water (cel_depth folded into glint_mat!)
        cel_vis = max(sun_vis * 0.62, moon_vis * 0.82)
        if cel_vis > 0.08:
            c3 = self.__w_c3
            c3[0] = math.cos(now * 4.0)
            c3[1] = math.sin(now * 4.0)
            gw = self.__w_glint
            np.matmul(c3, self.__w_glint_mat, out=self.__w_glint_1d)
            np.maximum(gw, _F32_ZERO, out=gw)
            np.power(gw, _F32_21, out=gw)

            dx2 = self.__w_cel_dx2
            np.subtract(self.__sky_x_1d, self.__celestial_x, out=dx2)
            dx2 *= dx2
            np.multiply(self.__w_inv_spread2, self.__w_cel_dx2_2d, out=mod)
            np.exp(mod, out=mod)
            mod *= gw

            cel_col = self.__w_cel_col_2d
            if sun_vis >= moon_vis:
                cel_col[0, 0] = 255.0 * cel_vis
                cel_col[0, 1] = 224.0 * cel_vis
                cel_col[0, 2] = 152.0 * cel_vis
            else:
                cel_col[0, 0] = 208.0 * cel_vis
                cel_col[0, 1] = 224.0 * cel_vis
                cel_col[0, 2] = 248.0 * cel_vis
            np.matmul(self.__w_mod_flat, cel_col, out=tmp_f)
            water_flat += tmp_f

        # 6. Crisp shoreline water-edge seam separating promenade from liquid reflection
        sc = self.__w_shore_c3
        sc[0] = math.cos(now * 2.4)
        sc[1] = math.sin(now * 2.4)
        np.matmul(sc, self.__w_shore_mat, out=self.__w_shore_glint[:, 0])
        shore_col = self.__w_shore_col
        shore_col[0, 0] = hr * 0.20 + 26.0
        shore_col[0, 1] = hg * 0.20 + 44.0
        shore_col[0, 2] = hb * 0.20 + 68.0
        water[0] *= _F32_076
        np.matmul(self.__w_shore_glint, shore_col, out=self.__w_shore_tmp)
        water[0] += self.__w_shore_tmp

    # ------------------------------------------------------------------
    # RENDER PASS 3: FOREGROUND WOODEN DOCK & FIREFLIES
    # ------------------------------------------------------------------

    def __render_dock_foreground(self, era_pos: float):
        """Charming wooden village dock & pilings jutting onto the water's edge in Epoch 0 & late 5."""
        dock_vis = (
            (1.0 - _smoothstep(1.05, 1.38, era_pos))
            + _smoothstep(5.58, 5.88, era_pos)
        )
        if dock_vis > 1.0:
            dock_vis = 1.0
        if dock_vis <= 0.05:
            return

        w = self.__w
        h = self.__h
        dx0 = int(round(self.__dock_x))
        dw = self.__dock_w
        water_top = self.__ground_y
        a_plank = 0.92 * dock_vis
        a_pile = 0.85 * dock_vis

        for ox in range(dw):
            px = dx0 + ox
            if 0 <= px < w:
                if water_top < h:
                    self.__blend_px(px, water_top, 138.0, 92.0, 54.0, a_plank)
                if (ox == 0 or ox == dw - 1) and water_top + 1 < h:
                    self.__blend_px(px, water_top + 1, 84.0, 54.0, 32.0, a_pile)

        post_x = dx0 + dw - 1
        if 0 <= post_x < w and water_top - 1 >= 0:
            glow = 0.85 + 0.15 * math.sin(self.__time * 4.5)
            self.__blend_px(post_x, water_top - 1, 255.0 * glow, 206.0 * glow, 92.0 * glow, a_plank)

    def __render_fireflies(self, era_pos: float):
        """Soft golden/mint fireflies & glowing forest spores in Village Dawn and Nature Reclaims."""
        ff_vis = (
            (1.0 - _smoothstep(0.45, 0.85, era_pos)) * 0.55
            + _smoothstep(5.05, 5.45, era_pos) * (1.0 - _smoothstep(5.88, 6.00, era_pos))
        )
        if ff_vis > 1.0:
            ff_vis = 1.0
        if ff_vis <= 0.04:
            return
        now = self.__time
        h = self.__h
        v_scale = ff_vis * 0.94
        sin = math.sin
        add_sp = self.__add_subpixel
        for idx, (fx, fy, _, _, ph, spd) in enumerate(self.__fireflies):
            s = sin(now * spd + ph)
            if s <= 0.0:
                continue
            pulse = s ** 2.2
            if pulse < 0.05:
                continue
            v = pulse * v_scale
            if (idx & 1) == 0:
                add_sp(fx, fy, _FF_A_R * v, _FF_A_G * v, _FF_A_B * v, h)
            else:
                add_sp(fx, fy, _FF_B_R * v, _FF_B_G * v, _FF_B_B * v, h)

    # ------------------------------------------------------------------
    # PIXEL & SUB-PIXEL COMPOSITING HELPERS (ZERO-COPY MEMORYVIEW)
    # ------------------------------------------------------------------

    def __blend_px(self, x: int, y: int, r: float, g: float, b: float, alpha: float):
        if x < 0 or x >= self.__w or y < 0 or y >= self.__h or alpha <= 0.0:
            return
        a = 1.0 if alpha > 1.0 else alpha
        inv = 1.0 - a
        mv = self.__canvas_mv
        i = y * self.__w3 + x * 3
        mv[i] = mv[i] * inv + r * a
        mv[i + 1] = mv[i + 1] * inv + g * a
        mv[i + 2] = mv[i + 2] * inv + b * a

    def __blit_subpixel_x(self, x: float, y: int, r: float, g: float, b: float):
        if y < 0 or y >= self.__ground_y:
            return
        x0 = math.floor(x)
        w1 = x - x0
        w0 = 1.0 - w1
        w = self.__w
        mv = self.__canvas_mv
        row_off = y * self.__w3
        if 0 <= x0 < w and w0 > 0.01:
            i0 = row_off + x0 * 3
            mv[i0] = mv[i0] * w1 + r * w0
            mv[i0 + 1] = mv[i0 + 1] * w1 + g * w0
            mv[i0 + 2] = mv[i0 + 2] * w1 + b * w0
        x1 = x0 + 1
        if 0 <= x1 < w and w1 > 0.01:
            i1 = row_off + x1 * 3
            mv[i1] = mv[i1] * w0 + r * w1
            mv[i1 + 1] = mv[i1 + 1] * w0 + g * w1
            mv[i1 + 2] = mv[i1 + 2] * w0 + b * w1

    def __add_subpixel_row(self, x: float, y: int, r: float, g: float, b: float):
        """Fast 1D horizontal-only sub-pixel additive blend for integer rows."""
        x0 = math.floor(x)
        fx = x - x0
        omfx = 1.0 - fx
        w = self.__w
        mv = self.__canvas_mv
        row_off = y * self.__w3
        if 0 <= x0 < w and omfx > 0.01:
            i0 = row_off + x0 * 3
            mv[i0] += r * omfx
            mv[i0 + 1] += g * omfx
            mv[i0 + 2] += b * omfx
        x1 = x0 + 1
        if 0 <= x1 < w and fx > 0.01:
            i1 = row_off + x1 * 3
            mv[i1] += r * fx
            mv[i1 + 1] += g * fx
            mv[i1 + 2] += b * fx

    def __add_subpixel(self, x: float, y: float, r: float, g: float, b: float, max_y: int):
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        omfx = 1.0 - fx
        omfy = 1.0 - fy
        w = self.__w
        w3 = self.__w3
        mv = self.__canvas_mv

        if 0 <= y0 < max_y:
            row0 = y0 * w3
            if 0 <= x0 < w:
                wt = omfx * omfy
                if wt > 0.01:
                    i0 = row0 + x0 * 3
                    mv[i0] += r * wt
                    mv[i0 + 1] += g * wt
                    mv[i0 + 2] += b * wt
            x1 = x0 + 1
            if 0 <= x1 < w:
                wt = fx * omfy
                if wt > 0.01:
                    i1 = row0 + x1 * 3
                    mv[i1] += r * wt
                    mv[i1 + 1] += g * wt
                    mv[i1 + 2] += b * wt

        if fy > 0.01:
            y1 = y0 + 1
            if 0 <= y1 < max_y:
                row1 = y1 * w3
                if 0 <= x0 < w:
                    wt = omfx * fy
                    if wt > 0.01:
                        i0 = row1 + x0 * 3
                        mv[i0] += r * wt
                        mv[i0 + 1] += g * wt
                        mv[i0 + 2] += b * wt
                x1 = x0 + 1
                if 0 <= x1 < w:
                    wt = fx * fy
                    if wt > 0.01:
                        i1 = row1 + x1 * 3
                        mv[i1] += r * wt
                        mv[i1 + 1] += g * wt
                        mv[i1 + 2] += b * wt

    # ------------------------------------------------------------------
    # SCREENSAVER METADATA
    # ------------------------------------------------------------------

    @classmethod
    def get_id(cls) -> str:
        return 'tiny_city'

    @classmethod
    def get_name(cls) -> str:
        return 'Tiny Metropolis'

    @classmethod
    def get_description(cls) -> str:
        return 'Pixel city growing from village to neon skyline and back'
