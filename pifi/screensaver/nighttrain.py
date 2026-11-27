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
_F32_02 = np.float32(0.2)
_F32_0125 = np.float32(0.125)
_F32_048 = np.float32(0.48)
_F32_M052 = np.float32(-0.52)
_F32_0756 = np.float32(0.756)
_F32_05 = np.float32(0.5)
_F32_024 = np.float32(0.24)
_F32_082 = np.float32(0.82)
_F32_135 = np.float32(1.35)
_F32_072 = np.float32(0.72)
_F32_042 = np.float32(0.42)
_F32_025 = np.float32(0.25)
_F32_075 = np.float32(0.75)
_F32_22 = np.float32(2.2)
_F32_084 = np.float32(0.84)
_F32_022 = np.float32(0.22)
_F32_008 = np.float32(0.08)

_AURORA_EMERALD = np.array([32.0, 225.0, 158.0], dtype=np.float32)
_AURORA_VIOLET = np.array([150.0, 68.0, 232.0], dtype=np.float32)

_MOON_HALO_COL_2D = np.array([[145.0, 170.0, 225.0]], dtype=np.float32)
_MOON_BASE_COL = np.array([252.0, 245.0, 218.0], dtype=np.float32)

_CLOUD_BASE_ADD = np.array([24.0, 32.0, 54.0], dtype=np.float32)
_CLOUD_LUNAR_COL = np.array([150.0, 168.0, 210.0], dtype=np.float32)

_BEAM_COL_2D = np.array([[255.0, 236.0, 158.0]], dtype=np.float32)

_MTN_DARK_ADD = np.array([10.0, 15.0, 30.0], dtype=np.float32)
_SEA_MIST_ADD = np.array([14.0, 26.0, 44.0], dtype=np.float32)
_ISLET_ADD = np.array([8.0, 10.0, 20.0], dtype=np.float32)

_VIADUCT_BASE_ADD = np.array([9.0, 12.0, 21.0], dtype=np.float32)
_VIADUCT_HI_ADD = np.array([24.0, 30.0, 46.0], dtype=np.float32)

_SIGNAL_POLE_COL = np.array([14.0, 16.0, 24.0], dtype=np.float32)
_SIGNAL_GREEN = (58.0, 248.0, 132.0)
_SIGNAL_RED = (255.0, 46.0, 52.0)
_SIGNAL_AMBER = (245.0, 175.0, 55.0)

_STEAM_WARM_COL = np.array([250.0, 165.0, 82.0], dtype=np.float32)
_STEAM_COOL_ADD = np.array([150.0, 170.0, 208.0], dtype=np.float32)

_HL_STEAM_COL = np.array([255.0, 234.0, 168.0], dtype=np.float32) * np.float32(0.62)
_HL_ELEC_COL = np.array([220.0, 242.0, 255.0], dtype=np.float32) * np.float32(0.62)
_BOUNCE_STEAM_COL = np.array([92.0, 54.0, 18.0], dtype=np.float32)
_BOUNCE_ELEC_COL = np.array([62.0, 74.0, 92.0], dtype=np.float32)

_HULL_SPILL_ADD = np.array([10.0, 12.0, 20.0], dtype=np.float32)

_CLIFF_ADD = np.array([10.0, 13.0, 22.0], dtype=np.float32)
_PORTAL_ADD = np.array([28.0, 34.0, 50.0], dtype=np.float32)
_TUNNEL_COL = np.array([3.0, 4.0, 8.0], dtype=np.float32)
_CLIFF_RIM_ADD = np.array([22.0, 28.0, 44.0], dtype=np.float32)
_LH_STRIPE_ADD = np.array([82.0, 32.0, 34.0], dtype=np.float32)
_LH_BODY_ADD = np.array([98.0, 102.0, 114.0], dtype=np.float32)
_LH_CAP_COL = np.array([48.0, 28.0, 34.0], dtype=np.float32)

# Pre-scaled luma weights for emissive threshold: (luma - 0.36) * 2.1
_LUMA_EMISSIVE_W = np.array(
    [0.30 * 2.1 / 255.0, 0.59 * 2.1 / 255.0, 0.11 * 2.1 / 255.0],
    dtype=np.float32,
)
_SEA_TINT = np.array([0.66, 0.78, 0.96], dtype=np.float32)
_DEEP_AMBIENT_ADD = np.array([4.0, 10.0, 22.0], dtype=np.float32)
_MOONPATH_COL_2D = np.array([[215.0, 218.0, 232.0]], dtype=np.float32)
_SHORE_ADD = np.array([24.0, 36.0, 56.0], dtype=np.float32)

# Constant firefly hue/saturation (hsv_to_rgb is strictly linear in value v)
_FF_UNIT_R, _FF_UNIT_G, _FF_UNIT_B = hsv_to_rgb(0.18, 0.72, 1.0)
_FF_RGB_R = _FF_UNIT_R * 255.0
_FF_RGB_G = _FF_UNIT_G * 255.0
_FF_RGB_B = _FF_UNIT_B * 255.0


class NightTrain(Screensaver):
    """
    Night Train — a glowing train gliding across a moonlit sea viaduct.

    Designed as a widescreen miniature cinema piece (especially at 64x32):
    - Continuous dusk -> velvet twilight -> starry midnight -> aurora -> rose dawn sky cycle
    - Glowing moon (variable phase with subtle surface detail), atmospheric halo & moonpath
    - Drifting translucent clouds lit by horizon glow, moonlight, and firework bursts
    - Layered misty coastal mountains, a tiny shrine islet, and a terraced cliff village
    - Coastal lighthouse with a 3D-projected rotating volumetric searchlight beam
    - Stone-arch sea viaduct with arched cliff tunnel portal, dynamic per-car bounce light,
      and a tunnel railway signal that flips green for approaching trains and red behind them
    - Sub-pixel smooth trains (steam express with curling plume, midnight electric sleeper
      with cyan pantograph sparks, and solitary coastal railcar) with volumetric headlights
    - Real-time perspective-rippled water reflection with vertical specular light columns
      mirroring train windows, village cottages, lighthouse beam, aurora, and coastal fireworks
    - Drifting foreground lantern boat, fireflies, shooting stars, and passing rain showers
    """

    # Sky color keyframes across normalized cycle phase [0.0, 1.0):
    # (phase, zenith_rgb, mid_rgb, horizon_rgb, star_vis, moon_vis, aurora_vis)
    _SKY_KEYFRAMES = [
        (0.00, (12, 18, 52), (58, 30, 70), (205, 90, 54), 0.35, 0.58, 0.00),  # Golden Dusk
        (0.16, (6, 11, 36), (22, 27, 64), (104, 52, 92), 0.78, 0.88, 0.00),   # Velvet Twilight
        (0.36, (3, 6, 18), (9, 17, 40), (26, 48, 76), 1.00, 1.00, 0.00),      # Deep Midnight
        (0.56, (3, 7, 17), (8, 20, 38), (22, 48, 70), 1.00, 0.94, 1.00),      # Aurora Watch
        (0.76, (11, 15, 42), (40, 28, 66), (138, 68, 82), 0.55, 0.72, 0.06),  # Pre-Dawn
        (0.88, (20, 26, 62), (86, 48, 84), (226, 128, 74), 0.18, 0.42, 0.00), # Rose Dawn
        (1.00, (12, 18, 52), (58, 30, 70), (205, 90, 54), 0.35, 0.58, 0.00),  # Wrap to Dusk
    ]

    # Precomputed float32 sky palette segments:
    # (p0, p1, inv_dp, pal0 (3x3), dpal (3x3), s0, ds, mn0, dmn, a0, da)
    _SKY_SEGMENTS = [
        (
            p0,
            p1,
            1.0 / max(1e-6, p1 - p0),
            np.array([z0, m0, h0], dtype=np.float32),
            np.array([z1, m1, h1], dtype=np.float32) - np.array([z0, m0, h0], dtype=np.float32),
            s0,
            s1 - s0,
            mn0,
            mn1 - mn0,
            a0,
            a1 - a0,
        )
        for (p0, z0, m0, h0, s0, mn0, a0), (p1, z1, m1, h1, s1, mn1, a1) in zip(
            _SKY_KEYFRAMES[:-1], _SKY_KEYFRAMES[1:]
        )
    ]

    _FIREWORK_PALETTES = [
        ((255.0, 232.0, 140.0), (255.0, 138.0, 45.0)),   # Chrysanthemum gold
        ((255.0, 175.0, 205.0), (235.0, 78.0, 132.0)),   # Sakura rose-gold
        ((165.0, 248.0, 255.0), (68.0, 165.0, 255.0)),   # Ice cyan-azure
        ((185.0, 255.0, 185.0), (72.0, 215.0, 135.0)),   # Seafoam emerald
        ((255.0, 240.0, 205.0), (255.0, 176.0, 85.0)),   # Willow silver-amber
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 1.0 / 30.0
        self.__time = 0.0
        self.__cycle_phase = 0.14
        self.__cycle_duration = 150.0
        self.__show_fireworks = True
        self.__show_weather = True
        self.__train_frequency = 1.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__small = (w < 48) or (h < 24)

        tick_sleep = self.get_tick_sleep()
        self.__dt = tick_sleep if tick_sleep and tick_sleep > 0 else (1.0 / 30.0)
        self.__time = 0.0

        self.__cycle_duration = float(
            Config.get('screensavers.configs.night_train.cycle_duration', 150.0)
        )
        self.__show_fireworks = bool(
            Config.get('screensavers.configs.night_train.show_fireworks', True)
        )
        self.__show_weather = bool(
            Config.get('screensavers.configs.night_train.show_weather', True)
        )
        self.__train_frequency = max(
            0.2,
            float(Config.get('screensavers.configs.night_train.train_frequency', 1.0)),
        )

        # Start in dramatic late-dusk / velvet twilight so colors glow immediately
        # and evolve into starry midnight, aurora, and dawn across a 2-minute run.
        if self.__cycle_duration > 0:
            self.__cycle_phase = random.uniform(0.08, 0.24)
        else:
            self.__cycle_phase = 0.36  # Locked at deep starry midnight

        # Core spatial layout (calibrated for razor-sharp pixel art at 64x32,
        # scaling cleanly for arbitrary display sizes such as 32x16 or 128x64).
        self.__horizon_y = max(4, min(h - 3, int(round(h * 0.65625))))  # 21 on H=32
        self.__water_h = h - self.__horizon_y                           # 11 on H=32
        arch_h = max(2, int(round(h * 0.15625)))                        # 5 on H=32
        self.__deck_y = max(3, self.__horizon_y - arch_h)               # 16 on H=32
        self.__tunnel_x = max(8, min(w - 5, int(round(w * 0.78125))))   # 50 on W=64
        self.__arch_span = max(4, int(round(w / 8.0)))                  # 8 on W=64
        self.__pier_w = 2 if w >= 48 else 1

        sky_h = self.__horizon_y
        water_h = self.__water_h
        sky_n = sky_h * w

        # Reusable float32 canvas buffer + contiguous 2D/1D views
        self.__canvas = np.zeros((h, w, 3), dtype=np.float32)
        self.__canvas_flat = self.__canvas.reshape(h * w, 3)
        self.__canvas_1d = self.__canvas.ravel()
        self.__sky_view = self.__canvas[:sky_h]
        self.__sky_flat = self.__sky_view.reshape(sky_n, 3)
        self.__water_view = self.__canvas[sky_h:]
        self.__water_flat = self.__water_view.reshape(water_h * w, 3)

        # Precompute float32 coordinate axes
        self.__sky_x_1d = np.arange(w, dtype=np.float32)
        self.__sky_y_1d = np.arange(sky_h, dtype=np.float32)
        sky_y_2d = self.__sky_y_1d[:, np.newaxis]
        sky_x_2d = self.__sky_x_1d[np.newaxis, :]

        # Static (sky_h, 3) sky gradient weight matrix -> 1 tiny matmul per tick!
        sky_t = np.linspace(0.0, 1.0, sky_h, dtype=np.float32)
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
        self.__sky_grad_col = np.empty((sky_h, 1, 3), dtype=np.float32)
        self.__sky_grad_2d = self.__sky_grad_col[:, 0, :]

        # Precomputed aurora tables (1D along x and 1D along y)
        au_h = max(3, int(sky_h * 0.68))
        self.__au_h = au_h
        au_nx = self.__sky_x_1d / np.float32(max(1.0, float(w)))
        au_ny = np.arange(au_h, dtype=np.float32) / np.float32(max(1.0, float(au_h)))
        self.__au_ny = au_ny[:, np.newaxis]
        self.__au_nx52 = (au_nx * np.float32(5.2)).astype(np.float32)
        self.__au_nx78_14 = (au_nx * np.float32(7.8) + np.float32(1.4)).astype(np.float32)
        self.__au_r1_base = (au_nx * np.float32(19.0) + np.sin(au_nx * np.float32(5.0)) * np.float32(2.0)).astype(np.float32)
        self.__au_r2_base = (au_nx * np.float32(27.0) + np.float32(0.8)).astype(np.float32)
        self.__au_horiz_env = (np.float32(0.55) + np.float32(0.45) * np.sin(au_nx * np.float32(math.pi))).astype(np.float32)
        au_blend = np.clip((np.float32(0.72) - au_ny) * np.float32(1.35), _F32_ZERO, _F32_ONE)[:, np.newaxis]
        self.__au_col = (_AURORA_EMERALD * (_F32_ONE - au_blend) + _AURORA_VIOLET * au_blend)[:, np.newaxis, :].astype(np.float32)

        # Precomputed cloud static basis matrix (5, sky_n):
        # [0.55*sin(p1), -0.55*cos(p1), 0.45*sin(p2), -0.45*cos(p2), -0.14] * (0.62 * band)
        # Single (5,) @ (5, sky_n) matmul computes the entire wisp*0.62*band field in <1 us!
        cl_ny = self.__sky_y_1d / np.float32(max(1.0, float(sky_h)))
        cloud_band_s = (
            np.exp(-((cl_ny - np.float32(0.42)) / np.float32(0.23)) ** 2) * np.float32(0.62)
        ).astype(np.float32)[:, np.newaxis]
        cl_p1 = sky_x_2d * np.float32(0.14) + np.sin(sky_y_2d * np.float32(0.55)) * np.float32(0.9)
        cl_p2 = sky_x_2d * np.float32(0.29) + sky_y_2d * np.float32(0.85)
        self.__cl_mat = np.vstack([
            (np.float32(0.55) * np.sin(cl_p1) * cloud_band_s).ravel(),
            (np.float32(-0.55) * np.cos(cl_p1) * cloud_band_s).ravel(),
            (np.float32(0.45) * np.sin(cl_p2) * cloud_band_s).ravel(),
            (np.float32(-0.45) * np.cos(cl_p2) * cloud_band_s).ravel(),
            (np.broadcast_to(np.float32(-0.14) * cloud_band_s, (sky_h, w))).ravel(),
        ]).astype(np.float32)
        self.__cl_coef = np.empty(5, dtype=np.float32)
        self.__cl_w = np.empty((3, sky_n), dtype=np.float32)
        self.__cl_w1_2d = self.__cl_w[1].reshape(sky_h, w)
        self.__cl_w2_2d = self.__cl_w[2].reshape(sky_h, w)
        self.__cl_cols = np.empty((3, 3), dtype=np.float32)
        self.__cl_cols[1] = _CLOUD_LUNAR_COL
        self.__cl_inv_moon_r2 = np.float32(-1.0 / max(18.0, (w * 0.16) ** 2))
        self.__cl_inv_fw_r2 = np.float32(-1.0 / max(36.0, (w * 0.24) ** 2))

        # Reusable sky scratch buffers (float32)
        self.__buf_sky_1 = np.empty((sky_h, w), dtype=np.float32)
        self.__buf_sky_1_flat = self.__buf_sky_1.reshape(sky_n, 1)
        self.__buf_sky_2 = np.empty((sky_h, w), dtype=np.float32)
        self.__buf_sky_rgb = np.empty((sky_h, w, 3), dtype=np.float32)
        self.__buf_sky_rgb_flat = self.__buf_sky_rgb.reshape(sky_n, 3)

        # Build precomputed static scene geometry (mountains, headland, islet,
        # viaduct arches, tunnel portal, lighthouse tower, village windows)
        self.__build_terrain_and_structures()

        # Precompute fused 2-beam lighthouse coordinate matrix & scratch buffers
        lh_dx_flat = np.tile(self.__sky_x_1d - np.float32(self.__lh_x), sky_h)
        lh_dy_flat = np.repeat(self.__sky_y_1d - np.float32(self.__lh_lantern_y), w)
        self.__lh_coords = np.vstack([lh_dx_flat, lh_dy_flat]).astype(np.float32)
        self.__lh_rot4 = np.empty((4, 2), dtype=np.float32)
        self.__lh_ap4 = np.empty((4, sky_n), dtype=np.float32)
        self.__lh_pos_a = np.empty((2, sky_n), dtype=np.float32)
        self.__lh_cone = np.empty((2, sky_n), dtype=np.float32)
        self.__lh_inv_len = np.empty((2, 1), dtype=np.float32)
        self.__lh_scales = np.empty((1, 2), dtype=np.float32)
        self.__lh_alpha1 = np.empty((1, sky_n), dtype=np.float32)

        # Precompute water reflection static matrices, wave phase tables & scratch buffers
        self.__build_water_tables(w, sky_h, water_h)

        # Preallocated batched steam-puff scratch arrays (grown dynamically if > 32 puffs)
        self.__puff_cap = 32
        self.__puff_x = np.empty(32, dtype=np.float32)
        self.__puff_y = np.empty(32, dtype=np.float32)
        self.__puff_invd = np.empty(32, dtype=np.float32)
        self.__puff_fade = np.empty(32, dtype=np.float32)
        self.__puff_warm = np.empty(32, dtype=np.float32)

        # Moon properties (randomized subtle phase & position per run)
        self.__moon_base_x = w * random.uniform(0.20, 0.33)
        self.__moon_base_y = max(2.2, sky_h * random.uniform(0.18, 0.27))
        self.__moon_radius = max(1.3, min(w, h) * 0.068)  # ~2.18px on 64x32
        self.__moon_crescent = random.choice([0.0, 0.42, -0.42])
        self.__moon_halo_r = max(3.5, self.__moon_radius * 3.9)
        self.__moon_inv_hr2 = np.float32(-1.0 / (self.__moon_halo_r * self.__moon_halo_r))
        self.__moon_disk_bound = self.__moon_radius + 0.56
        self.__moon_dx = np.empty(w, dtype=np.float32)
        self.__moon_dy = np.empty(sky_h, dtype=np.float32)
        self.__moon_dx2 = np.empty(w, dtype=np.float32)
        self.__moon_dy2 = np.empty(sky_h, dtype=np.float32)

        # Lighthouse rotation state
        self.__lh_phase = random.uniform(0.0, 2.0 * math.pi)
        self.__lh_speed = (2.0 * math.pi) / 11.0

        # Well-spaced Poisson-like starfield (prevents distracting clumps)
        stars_list: list[tuple[int, int, tuple[int, int, int], float, float, float]] = []
        target_stars = max(8, int(w * sky_h / 54))
        min_star_dist_sq = 9.0 if w >= 48 else 4.0
        attempts = 0
        while len(stars_list) < target_stars and attempts < target_stars * 20:
            attempts += 1
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(1, int(sky_h * 0.62)))
            # Keep stars clear of the lighthouse tower & immediate moon area
            if abs(sx - self.__lh_x) <= 2 and sy >= self.__lh_top_y - 2:
                continue
            if (sx - self.__moon_base_x) ** 2 + (sy - self.__moon_base_y) ** 2 < (self.__moon_radius + 2.5) ** 2:
                continue
            if any((sx - st[0]) ** 2 + (sy - st[1]) ** 2 < min_star_dist_sq for st in stars_list):
                continue
            tint = random.choice([
                (230, 240, 255),  # Cool blue-white
                (255, 244, 220),  # Warm cream
                (198, 220, 255),  # Pale sapphire
                (255, 224, 188),  # Soft gold
            ])
            stars_list.append((
                sx,
                sy,
                tint,
                random.uniform(0.24, 0.72),
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(1.1, 3.0),
            ))

        self.__star_idx = np.array([st[1] * w + st[0] for st in stars_list], dtype=np.intp)
        self.__star_base_col = np.array(
            [[st[2][0] * st[3], st[2][1] * st[3], st[2][2] * st[3]] for st in stars_list],
            dtype=np.float32,
        )
        self.__star_phase = np.array([st[4] for st in stars_list], dtype=np.float32)
        self.__star_speed = np.array([st[5] for st in stars_list], dtype=np.float32)

        # Shooting star state
        self.__shooting_star: dict[str, Any] | None = None
        self.__next_shooting_star = random.uniform(5.0, 12.0)

        # Train state: spawn first Express Train just off the left edge so after
        # ~60 warm-up ticks (~2s) it is gliding dramatically onto the viaduct!
        self.__train: dict[str, Any] | None = None
        self.__train_cooldown = 0.0
        self.__last_train_dir = -1
        self.__signal_state = 'green'  # 'green', 'red', 'amber'
        self.__signal_timer = 0.0
        self.__spawn_train(initial=True)

        # Steam puffs & electric sparks
        self.__steam_puffs: list[dict[str, Any]] = []
        self.__pantograph_sparks: list[dict[str, Any]] = []

        # Lantern boat state
        self.__boat: dict[str, Any] | None = None
        self.__next_boat = random.uniform(7.0, 15.0)

        # Fireworks state
        self.__fw_rockets: list[dict[str, Any]] = []
        self.__fw_sparks: list[dict[str, Any]] = []
        self.__fw_flash = 0.0
        self.__fw_flash_pos = (w * 0.5, sky_h * 0.3)
        self.__fw_flash_color = np.array([255.0, 220.0, 130.0], dtype=np.float32)
        self.__fw_salvo_remaining = 0
        self.__next_firework = random.uniform(16.0, 26.0)

        # Fireflies
        self.__fireflies: list[dict[str, Any]] = []
        num_ff = 4 if w >= 48 else 2
        for _ in range(num_ff):
            self.__fireflies.append({
                'x': random.uniform(1.0, w * 0.45),
                'y': random.uniform(self.__deck_y - 1.0, h - 2.0),
                'vx': random.uniform(-1.2, 1.2),
                'vy': random.uniform(-0.5, 0.5),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.6, 2.8),
            })

        # Passing rain shower state
        self.__rain_intensity = 0.0
        self.__rain_target = 0.0
        self.__rain_timer = random.uniform(42.0, 70.0)
        self.__raindrops: list[dict[str, float]] = []
        self.__splashes: list[dict[str, float]] = []

    def __build_water_tables(self, w: int, sky_h: int, water_h: int):
        """Precompute static water reflection projection matrices, wave bases, and scratch buffers."""
        wn = water_h * w
        wy = np.arange(water_h, dtype=np.float32)[:, np.newaxis]
        wx = np.arange(w, dtype=np.float32)[np.newaxis, :]
        depth = wy / np.float32(max(1.0, float(water_h - 1)))

        src_y = np.clip(
            np.float32(sky_h - 0.5) - (wy[:, 0] + np.float32(0.5)) * np.float32(1.32),
            _F32_ZERO,
            np.float32(sky_h - 1),
        )
        y0 = np.floor(src_y).astype(np.intp)
        y1 = np.minimum(sky_h - 1, y0 + 1)
        fy = (src_y - y0).astype(np.float32)

        # Static vertical bilinear projection matrix (water_h, sky_h)
        m_lerp = np.zeros((water_h, sky_h), dtype=np.float64)
        for r in range(water_h):
            m_lerp[r, int(y0[r])] += float(1.0 - fy[r])
            m_lerp[r, int(y1[r])] += float(fy[r])

        # Fold depth_atten into sky vertical projection matrix (cropped to active sky rows!)
        depth_atten = (0.78 - 0.30 * depth[:, 0].astype(np.float64))[:, np.newaxis]
        w_sky_full = (depth_atten * m_lerp).astype(np.float32)
        sky_active_rows = np.nonzero(np.any(w_sky_full != 0.0, axis=0))[0]
        self.__w_sky_r0 = int(sky_active_rows[0]) if len(sky_active_rows) else 0
        self.__w_sky_r1 = int(sky_active_rows[-1]) + 1 if len(sky_active_rows) else sky_h
        self.__w_sky_mat = np.ascontiguousarray(w_sky_full[:, self.__w_sky_r0 : self.__w_sky_r1])
        self.__w_sky_src_2d = self.__sky_view[self.__w_sky_r0 : self.__w_sky_r1].reshape(
            self.__w_sky_r1 - self.__w_sky_r0, w * 3
        )

        # Fuse edge-pad + 5-tap vertical smear + vertical lerp + emissive depth_atten
        # into a single static (water_h, active_sky_rows) float32 projection matrix!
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

        em_atten = (0.78 - 0.26 * depth[:, 0].astype(np.float64))[:, np.newaxis]
        w_em_full = (em_atten * (m_lerp @ m_smear @ m_pad)).astype(np.float32)
        em_active_rows = np.nonzero(np.any(w_em_full != 0.0, axis=0))[0]
        self.__w_em_r0 = int(em_active_rows[0]) if len(em_active_rows) else 0
        self.__w_em_r1 = int(em_active_rows[-1]) + 1 if len(em_active_rows) else sky_h
        em_h = self.__w_em_r1 - self.__w_em_r0
        self.__w_emissive_mat = np.ascontiguousarray(w_em_full[:, self.__w_em_r0 : self.__w_em_r1])
        self.__w_em_sky_src = self.__sky_view[self.__w_em_r0 : self.__w_em_r1]

        # Static wave basis matrices: 1 tiny matmul each computes src_x, crest_arg, and glint_raw!
        ripple_amp = (np.float32(0.26) + np.float32(1.32) * (depth ** np.float32(1.15))).astype(np.float32)
        pa = wy * np.float32(2.1) + wx * np.float32(0.17)
        pb = wy * np.float32(3.9) - wx * np.float32(0.29)
        wb_s = np.sin(pb).astype(np.float32)
        wb_c = np.cos(pb).astype(np.float32)
        wb_amp = (ripple_amp * np.float32(0.36)).astype(np.float32)
        wx_full = np.broadcast_to(wx, (water_h, w))

        self.__w_srcx_mat = np.vstack([
            (ripple_amp * np.float32(0.64) * np.sin(pa)).ravel(),
            (ripple_amp * np.float32(-0.64) * np.cos(pa)).ravel(),
            (wb_s * wb_amp).ravel(),
            (wb_c * wb_amp).ravel(),
            wx_full.ravel(),
        ]).astype(np.float32)

        crest_phase = (wy * np.float32(3.1) + wx * np.float32(0.22)).astype(np.float32)
        ones_w = np.ones(wn, dtype=np.float32)
        self.__w_crest_mat = np.vstack([
            (wb_s * np.float32(1.1)).ravel(),
            (wb_c * np.float32(1.1)).ravel(),
            crest_phase.ravel(),
            ones_w,
        ]).astype(np.float32)

        pg = wy * np.float32(3.6) + wx * np.float32(0.45)
        self.__w_glint_mat = np.vstack([
            (np.float32(0.65) * np.sin(pg)).ravel(),
            (np.float32(-0.65) * np.cos(pg)).ravel(),
            np.full(wn, 0.35, dtype=np.float32),
        ]).astype(np.float32)

        self.__w_c5 = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.__w_c4 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        self.__w_c3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        spread = (np.float32(1.5) + np.float32(3.2) * depth).astype(np.float32)
        self.__w_inv_spread2 = (np.float32(-1.0) / (spread * spread)).astype(np.float32)
        self.__w_moon_depth = (np.float32(0.62) - np.float32(0.18) * depth).astype(np.float32)

        shore_p = wx[0] * np.float32(0.7)
        self.__w_shore_mat = np.vstack([
            (np.float32(0.08) * np.sin(shore_p)),
            (np.float32(0.08) * np.cos(shore_p)),
            np.full(w, 0.10, dtype=np.float32),
        ]).astype(np.float32)
        self.__w_shore_c3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self.__w_shore_glint = np.empty((w, 1), dtype=np.float32)
        self.__w_shore_col = np.empty((1, 3), dtype=np.float32)
        self.__w_shore_tmp = np.empty((w, 3), dtype=np.float32)

        self.__w_max_x = np.float32(w - 1)
        self.__w_row_offsets = (np.arange(water_h, dtype=np.intp) * w)[:, np.newaxis]

        # Preallocated contiguous water scratch buffers (zero per-tick allocations)
        self.__w_src_x = np.empty((water_h, w), dtype=np.float32)
        self.__w_src_x_1d = self.__w_src_x.ravel()
        self.__w_crest = np.empty((water_h, w), dtype=np.float32)
        self.__w_crest_1d = self.__w_crest.ravel()
        self.__w_mod = np.empty((water_h, w), dtype=np.float32)
        self.__w_mod_flat = self.__w_mod.reshape(wn, 1)
        self.__w_glint = np.empty((water_h, w), dtype=np.float32)
        self.__w_glint_1d = self.__w_glint.ravel()
        self.__w_fx = np.empty((water_h, w), dtype=np.float32)
        self.__w_fx_flat = self.__w_fx.reshape(wn, 1)
        self.__w_idx0 = np.empty((water_h, w), dtype=np.intp)
        self.__w_idx1 = np.empty((water_h, w), dtype=np.intp)

        self.__w_luma = np.empty((em_h, w), dtype=np.float32)
        self.__w_emissive_sky = np.empty((em_h, w, 3), dtype=np.float32)
        self.__w_emissive_sky_2d = self.__w_emissive_sky.reshape(em_h, w * 3)

        self.__w_sky_v = np.empty((water_h, w, 3), dtype=np.float32)
        self.__w_sky_v_2d = self.__w_sky_v.reshape(water_h, w * 3)
        self.__w_sky_v_flat = self.__w_sky_v.reshape(wn, 3)

        self.__w_emissive_v = np.empty((water_h, w, 3), dtype=np.float32)
        self.__w_emissive_v_2d = self.__w_emissive_v.reshape(water_h, w * 3)
        self.__w_emissive_v_flat = self.__w_emissive_v.reshape(wn, 3)

        self.__w_r_sky = np.empty((water_h, w, 3), dtype=np.float32)
        self.__w_r_sky_flat = self.__w_r_sky.reshape(wn, 3)
        self.__w_r_em = np.empty((water_h, w, 3), dtype=np.float32)
        self.__w_r_em_flat = self.__w_r_em.reshape(wn, 3)

        self.__w_tmp_rgb = np.empty((water_h, w, 3), dtype=np.float32)
        self.__w_tmp_rgb_flat = self.__w_tmp_rgb.reshape(wn, 3)
        self.__w_deep_col_2d = np.empty((1, 3), dtype=np.float32)

    def __build_terrain_and_structures(self):
        """Precompute fused flat-index pixel tables for mountains, islet, viaduct, headland, lighthouse."""
        w, h = self._width, self._height
        sky_h = self.__horizon_y
        deck_y = self.__deck_y
        tunnel_x = self.__tunnel_x

        # 1. Far misty mountain ridge (x = 0..w-1) with aerial-perspective haze factor
        far_mtn_mask = np.zeros((sky_h, w), dtype=bool)
        far_mtn_haze = np.zeros((sky_h, w), dtype=np.float32)
        for x in range(w):
            nx = x / max(1.0, float(w - 1))
            ridge = (
                0.73
                - 0.14 * math.exp(-((nx - 0.24) / 0.14) ** 2)
                - 0.11 * math.exp(-((nx - 0.44) / 0.12) ** 2)
                - 0.07 * math.exp(-((nx - 0.06) / 0.10) ** 2)
                - 0.035 * math.sin(nx * 14.0 + 0.6)
            )
            top_y = max(3, min(sky_h, int(round(ridge * sky_h))))
            far_mtn_mask[top_y:sky_h, x] = True
            for y in range(top_y, sky_h):
                far_mtn_haze[y, x] = max(0.0, (y - deck_y + 2.0) / max(1.0, float(sky_h - deck_y + 2.0)))

        # 2. Small distant pine/shrine islet on the far left (peeks beneath first arch)
        islet_mask = np.zeros((sky_h, w), dtype=bool)
        islet_cx = max(2, int(round(w * 0.095)))  # ~6 on W=64
        islet_rx = max(2.0, w * 0.06)             # ~3.8 on W=64
        islet_h = max(1.5, sky_h * 0.13)          # ~2.7 on H=32
        for x in range(w):
            dx = (x - islet_cx) / islet_rx
            if abs(dx) < 1.0:
                elev = islet_h * math.cos(dx * math.pi * 0.5)
                top_y = max(deck_y + 1, int(round(sky_h - elev)))
                islet_mask[top_y:sky_h, x] = True
        slx = min(w - 1, islet_cx)
        sly = max(0, min(sky_h - 1, sky_h - max(2, int(round(islet_h)))))

        # 3. Rocky coastal headland on the right (x >= tunnel_x - 2)
        headland_mask = np.zeros((sky_h, w), dtype=bool)
        headland_top = np.full(w, sky_h, dtype=np.int32)
        cliff_start = max(2, tunnel_x - 2)
        cliff_crown_y = max(4, deck_y - max(2, int(round(h * 0.10))))  # ~13 on H=32
        for x in range(cliff_start, w):
            t = (x - cliff_start) / max(1.0, float(w - 1 - cliff_start))
            if t < 0.34:
                u = t / 0.34
                s = u * u * (3.0 - 2.0 * u)
                top_y = int(round(sky_h - s * (sky_h - cliff_crown_y)))
            else:
                prom = -1.2 * math.exp(-((t - 0.68) / 0.24) ** 2)
                top_y = int(round(cliff_crown_y + 0.6 + prom))
            top_y = max(3, min(sky_h - 1, top_y))
            headland_top[x] = top_y
            headland_mask[top_y:sky_h, x] = True

        # Sculpted arched tunnel mouth & stone portal surround at viaduct track height
        tunnel_mask = np.zeros((sky_h, w), dtype=bool)
        tunnel_portal_mask = np.zeros((sky_h, w), dtype=bool)
        t_h = 3 if h >= 24 else 2
        t_top = max(0, deck_y - t_h)
        for tx in range(max(0, tunnel_x), min(w, tunnel_x + 2)):
            for ty in range(t_top, min(sky_h, deck_y)):
                if h >= 24 and tx == tunnel_x + 1 and ty == t_top:
                    tunnel_portal_mask[ty, tx] = True
                else:
                    tunnel_mask[ty, tx] = True
        if t_top - 1 >= 0:
            for tx in range(max(0, tunnel_x), min(w, tunnel_x + 2)):
                tunnel_portal_mask[t_top - 1, tx] = True
        if tunnel_x + 2 < w:
            for ty in range(t_top, min(sky_h, deck_y)):
                tunnel_portal_mask[ty, tunnel_x + 2] = True

        # 4. Lighthouse perched on the headland summit
        self.__lh_x = min(w - 3, max(tunnel_x + 3, int(round(w * 0.906))))  # 58 on W=64
        lh_base_y = int(headland_top[self.__lh_x])
        lh_height = max(3, int(round(h * 0.19)))  # 6px tall on H=32
        self.__lh_base_y = lh_base_y
        self.__lh_top_y = max(1, lh_base_y - lh_height)
        self.__lh_lantern_y = min(lh_base_y - 1, self.__lh_top_y + 1)

        lh_pixels: list[tuple[int, int, bool]] = []
        tower_span = max(1, lh_base_y - self.__lh_lantern_y)
        for ty in range(self.__lh_lantern_y + 1, lh_base_y + 1):
            frac = (ty - self.__lh_lantern_y) / float(tower_span)
            is_stripe = ((ty - self.__lh_lantern_y) % 2) == 1
            lh_pixels.append((self.__lh_x, ty, is_stripe))
            if w >= 48 and frac > 0.35 and self.__lh_x + 1 < w:
                lh_pixels.append((self.__lh_x + 1, ty, is_stripe))
            if w >= 48 and frac > 0.78 and self.__lh_x - 1 >= 0:
                lh_pixels.append((self.__lh_x - 1, ty, is_stripe))

        # Fuse headland + tunnel portal + tunnel mouth + cliff rim + lighthouse tower + cap
        # into ONE flat-indexed linear-in-horizon_col table: rgb = base + hscale * horizon_col
        hl_active = np.zeros((sky_h, w), dtype=bool)
        hl_hscale = np.zeros((sky_h, w), dtype=np.float32)
        hl_base = np.zeros((sky_h, w, 3), dtype=np.float32)

        hl_active[headland_mask] = True
        hl_hscale[headland_mask] = np.float32(0.09)
        hl_base[headland_mask] = _CLIFF_ADD

        hl_active[tunnel_portal_mask] = True
        hl_hscale[tunnel_portal_mask] = np.float32(0.17)
        hl_base[tunnel_portal_mask] = _PORTAL_ADD

        hl_active[tunnel_mask] = True
        hl_hscale[tunnel_mask] = _F32_ZERO
        hl_base[tunnel_mask] = _TUNNEL_COL

        for x in range(max(0, tunnel_x - 2), w):
            ty = int(headland_top[x])
            if 0 <= ty < sky_h:
                hl_active[ty, x] = True
                hl_hscale[ty, x] = np.float32(0.18)
                hl_base[ty, x] = _CLIFF_RIM_ADD

        for tx, ty, is_stripe in lh_pixels:
            if 0 <= tx < w and 0 <= ty < sky_h:
                mult = np.float32(1.15) if tx <= self.__lh_x else _F32_ONE
                hl_active[ty, tx] = True
                if is_stripe:
                    hl_hscale[ty, tx] = np.float32(0.22) * mult
                    hl_base[ty, tx] = _LH_STRIPE_ADD * mult
                else:
                    hl_hscale[ty, tx] = np.float32(0.28) * mult
                    hl_base[ty, tx] = _LH_BODY_ADD * mult

        if 0 <= self.__lh_top_y < sky_h:
            hl_active[self.__lh_top_y, self.__lh_x] = True
            hl_hscale[self.__lh_top_y, self.__lh_x] = _F32_ZERO
            hl_base[self.__lh_top_y, self.__lh_x] = _LH_CAP_COL

        hl_ys, hl_xs = np.nonzero(hl_active)
        self.__hl_static_idx = (hl_ys * w + hl_xs).astype(np.intp)
        self.__hl_static_hscale = hl_hscale[hl_ys, hl_xs][:, np.newaxis]
        self.__hl_static_base = hl_base[hl_ys, hl_xs]

        self.__lh_glint_1d_idx = tuple(
            ((self.__lh_lantern_y + oy) * w + (self.__lh_x + ox)) * 3
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if 0 <= self.__lh_x + ox < w and 0 <= self.__lh_lantern_y + oy < sky_h
        )
        self.__lh_lantern_1d = (self.__lh_lantern_y * w + self.__lh_x) * 3 if 0 <= self.__lh_lantern_y < sky_h else -1

        # 5. Curated terraced coastal village cottage windows on the headland slope
        self.__village_windows: list[dict[str, Any]] = []
        v_candidates: list[tuple[int, int]] = []
        for vx in range(min(w - 1, tunnel_x + 3), w - 1):
            top_y = int(headland_top[vx])
            for vy in range(top_y + 2, sky_h - 1):
                if not tunnel_mask[vy, vx]:
                    v_candidates.append((vx, vy))
        random.shuffle(v_candidates)
        max_windows = 6 if w >= 48 else 3
        chosen: list[tuple[int, int]] = []
        for vx, vy in v_candidates:
            if any(abs(vx - cx) <= 1 and abs(vy - cy) <= 1 for cx, cy in chosen):
                continue
            chosen.append((vx, vy))
            hue_color = random.choice([
                (255.0, 190.0, 88.0),   # Cozy sodium amber
                (255.0, 218.0, 134.0),  # Warm incandescent
                (255.0, 162.0, 74.0),   # Hearth orange
                (242.0, 224.0, 182.0),  # Pale warm window
            ])
            self.__village_windows.append({
                'idx1d': (vy * w + vx) * 3,
                'left1d': (vy * w + (vx - 1)) * 3 if (vx - 1 >= 0 and not tunnel_mask[vy, vx - 1]) else -1,
                'r': hue_color[0],
                'g': hue_color[1],
                'b': hue_color[2],
                'base_b': random.uniform(0.72, 1.0),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'sleep_start': random.uniform(0.42, 0.64),
                'sleep_end': random.uniform(0.70, 0.86),
                'always_on': random.random() < 0.55,
            })
            if len(self.__village_windows) >= max_windows:
                break

        # 6. Stone-arch sea viaduct spanning x = 0 .. tunnel_x
        viaduct_mask = np.zeros((sky_h, w), dtype=bool)
        viaduct_shade = np.zeros((sky_h, w), dtype=np.float32)
        viaduct_lamps: list[int] = []

        span = self.__arch_span
        pier_w = self.__pier_w
        viaduct_end = min(w, tunnel_x + 1)
        self.__viaduct_end = viaduct_end

        if 0 <= deck_y < sky_h:
            viaduct_mask[deck_y, 0:viaduct_end] = True
            viaduct_shade[deck_y, 0:viaduct_end] = _F32_ONE

        for x in range(viaduct_end):
            pos = x % span
            is_pier = pos < pier_w
            is_spandrel = (pos == pier_w) or (pos == span - 1)
            for y in range(deck_y + 1, sky_h):
                if is_pier:
                    viaduct_mask[y, x] = True
                    viaduct_shade[y, x] = np.float32(0.88) if pos == 0 else np.float32(0.52)
                elif is_spandrel and y == deck_y + 1:
                    viaduct_mask[y, x] = True
                    viaduct_shade[y, x] = np.float32(0.65)

        # Fuse far mountains + islet + viaduct stone into ONE flat-indexed linear-in-horizon_col table!
        # Viaduct overwrites mountains/islet wherever they overlap, matching the original paint order.
        bg_active = np.zeros((sky_h, w), dtype=bool)
        bg_hscale = np.zeros((sky_h, w), dtype=np.float32)
        bg_base = np.zeros((sky_h, w, 3), dtype=np.float32)

        hw = far_mtn_haze * np.float32(0.72)
        bg_active[far_mtn_mask] = True
        bg_hscale[far_mtn_mask] = np.float32(0.22) + hw[far_mtn_mask] * np.float32(0.40)
        bg_base[far_mtn_mask] = (
            _MTN_DARK_ADD + hw[far_mtn_mask, np.newaxis] * (_SEA_MIST_ADD - _MTN_DARK_ADD)
        )

        bg_active[islet_mask] = True
        bg_hscale[islet_mask] = np.float32(0.12)
        bg_base[islet_mask] = _ISLET_ADD

        sw = viaduct_shade * np.float32(0.52)
        bg_active[viaduct_mask] = True
        bg_hscale[viaduct_mask] = np.float32(0.08) + sw[viaduct_mask] * np.float32(0.08)
        bg_base[viaduct_mask] = (
            _VIADUCT_BASE_ADD + sw[viaduct_mask, np.newaxis] * (_VIADUCT_HI_ADD - _VIADUCT_BASE_ADD)
        )

        bg_ys, bg_xs = np.nonzero(bg_active)
        self.__bg_static_idx = (bg_ys * w + bg_xs).astype(np.intp)
        self.__bg_static_hscale = bg_hscale[bg_ys, bg_xs][:, np.newaxis]
        self.__bg_static_base = bg_base[bg_ys, bg_xs]

        # Shrine lantern & halo (exclude any pixel occluded by viaduct stone)
        self.__shrine_1d = -1 if viaduct_mask[sly, slx] else (sly * w + slx) * 3
        self.__shrine_nbr_1d = tuple(
            ((sly + oy) * w + (slx + ox)) * 3
            for ox, oy in ((-1, 0), (1, 0), (0, -1))
            if 0 <= slx + ox < w and 0 <= sly + oy < sky_h and not viaduct_mask[sly + oy, slx + ox]
        )

        # Precompute dynamic bounce light mask * vertical falloff for rows deck_y .. deck_y+2
        arch_y0 = deck_y
        arch_y1 = min(sky_h, deck_y + 3)
        self.__arch_y0 = arch_y0
        self.__arch_y1 = arch_y1
        falloff_y = np.array(
            [1.0 - (ay - arch_y0) * 0.36 for ay in range(arch_y0, arch_y1)],
            dtype=np.float32,
        )[:, np.newaxis]
        self.__viaduct_bounce_w = (
            viaduct_mask[arch_y0:arch_y1, :viaduct_end].astype(np.float32) * falloff_y
        )
        self.__bounce_x_buf = np.zeros(viaduct_end, dtype=np.float32)

        lamp_step = span * 2
        for lx in range(span, viaduct_end - 2, lamp_step):
            viaduct_lamps.append(lx)

        lamp_y = deck_y - 1
        self.__lamp_specs: list[tuple[int, float, tuple[tuple[int, float], ...]]] = []
        if 0 <= lamp_y < sky_h:
            for i, lx in enumerate(viaduct_lamps):
                nbrs = tuple(
                    (((lamp_y + oy) * w + (lx + ox)) * 3, wgt)
                    for ox, oy, wgt in ((-1, 0, 0.20), (1, 0, 0.20), (0, 1, 0.28), (0, -1, 0.16))
                    if 0 <= lx + ox < w and 0 <= lamp_y + oy < sky_h
                )
                self.__lamp_specs.append(((lamp_y * w + lx) * 3, i * 1.7, nbrs))

        # Railway signal lamp right beside the cliff tunnel portal
        sx = max(0, tunnel_x - 1)
        sy = max(1, deck_y - (3 if h >= 24 else 2))
        self.__signal_x = sx
        self.__signal_y = sy
        self.__sig_1d = (sy * w + sx) * 3 if (0 <= sx < w and 0 <= sy < sky_h) else -1
        self.__sig_nbr_1d = tuple(
            ((sy + oy) * w + (sx + ox)) * 3
            for ox, oy in ((-1, 0), (0, -1), (0, 1))
            if 0 <= sx + ox < w and 0 <= sy + oy < sky_h
        )

    def __spawn_train(self, initial: bool = False):
        """Create a new train consist (steam express, midnight electric, or local railcar)."""
        w = self.__w
        small = self.__small

        if initial:
            direction = 1
            kind = 'steam'
        else:
            direction = -self.__last_train_dir if random.random() < 0.78 else self.__last_train_dir
            kind = random.choices(
                ['steam', 'electric', 'railcar'],
                weights=[0.52, 0.30, 0.18],
                k=1,
            )[0]
        self.__last_train_dir = direction

        car_len = 7 if not small else 5
        gap = 1
        loco_len = 8 if not small else 5

        cars: list[dict[str, Any]] = []
        if kind == 'steam':
            num_cars = 4 if not small else 3
            speed = random.uniform(7.2, 9.2) * (w / 64.0)
            for i in range(num_cars):
                is_dining = (i == 1)
                win_count = 3 if not small else 2
                win_states = []
                for _ in range(win_count):
                    if is_dining:
                        win_states.append((random.uniform(0.94, 1.0), (255, 222, 134)))
                    else:
                        lit = random.random() > 0.14
                        if lit:
                            col = random.choice([
                                (255, 200, 94),
                                (255, 216, 120),
                                (255, 184, 80),
                            ])
                            win_states.append((random.uniform(0.78, 1.0), col))
                        else:
                            win_states.append((0.16, (90, 105, 130)))
                cars.append({
                    'length': car_len,
                    'windows': win_states,
                    'flicker_phase': random.uniform(0.0, 2.0 * math.pi),
                })
        elif kind == 'electric':
            num_cars = 4 if not small else 3
            loco_len = car_len
            speed = random.uniform(9.5, 12.2) * (w / 64.0)
            for _ in range(num_cars):
                win_count = 3 if not small else 2
                win_states = []
                for _ in range(win_count):
                    col = random.choice([
                        (248, 234, 180),
                        (208, 240, 255),
                        (255, 224, 155),
                    ])
                    win_states.append((random.uniform(0.82, 1.0), col))
                cars.append({
                    'length': car_len,
                    'windows': win_states,
                    'flicker_phase': random.uniform(0.0, 2.0 * math.pi),
                })
        else:
            loco_len = 0
            car_len = 11 if not small else 7
            speed = random.uniform(5.8, 7.4) * (w / 64.0)
            win_count = 4 if not small else 3
            win_states = [
                (random.uniform(0.86, 1.0), (255, 208, 104))
                for _ in range(win_count)
            ]
            cars.append({
                'length': car_len,
                'windows': win_states,
                'flicker_phase': random.uniform(0.0, 2.0 * math.pi),
            })

        total_len = (
            loco_len
            + (gap if loco_len > 0 and cars else 0)
            + sum(c['length'] for c in cars)
            + gap * max(0, len(cars) - 1)
        )

        if initial:
            head_x = -2.0
        elif direction == 1:
            head_x = -12.0
        else:
            head_x = float(self.__tunnel_x) + 10.0

        # Prebuild the train's float32 sprite strip (oriented left-to-right in screen X)
        deck_y = self.__deck_y
        roof_y = deck_y - (3 if not small else 2)
        win_y = deck_y - (2 if not small else 1)
        hull_y = deck_y - 1

        if not small:
            y_top = max(0, roof_y - 1)
            n_rows = deck_y - y_top
        else:
            y_top = max(0, roof_y)
            n_rows = deck_y - y_top

        strip_rgb = np.zeros((n_rows, total_len, 3), dtype=np.float32)
        strip_alpha = np.zeros((n_rows, total_len), dtype=np.float32)

        def col_j(k: int) -> int:
            return (total_len - 1 - k) if direction == 1 else k

        def set_cell(y: int, j: int, rgb: tuple[float, float, float], alpha: float) -> None:
            ry = y - y_top
            if 0 <= ry < n_rows:
                strip_rgb[ry, j, 0] = rgb[0]
                strip_rgb[ry, j, 1] = rgb[1]
                strip_rgb[ry, j, 2] = rgb[2]
                strip_alpha[ry, j] = alpha

        firebox_j = -1
        win_js: list[int] = []
        win_base_rgb: list[tuple[float, float, float]] = []
        win_phases: list[float] = []
        hull_win_js: list[int] = []
        hull_win_idx: list[int] = []
        hull_win_base: list[tuple[float, float, float]] = []

        # Precompute car relative offsets for fast bounce light
        car_rel_offsets: list[tuple[int, int]] = []
        cur_off = loco_len + (gap if loco_len > 0 else 0)
        for car in cars:
            car_rel_offsets.append((cur_off, cur_off + car['length'] - 1))
            cur_off += car['length'] + gap

        cursor = 0
        if loco_len > 0:
            if kind == 'steam':
                for i in range(loco_len):
                    j = col_j(i)
                    if not small and i == 1 and roof_y - 1 >= 0:
                        set_cell(roof_y - 1, j, (26.0, 30.0, 44.0), 1.0)
                    if i >= loco_len - 3:
                        if not small and roof_y - 1 >= 0:
                            set_cell(roof_y - 1, j, (32.0, 38.0, 54.0), 1.0)
                        set_cell(roof_y, j, (18.0, 21.0, 32.0), 1.0)
                    else:
                        set_cell(roof_y, j, (26.0, 31.0, 46.0), 0.92)

                    if not small:
                        if i == 0:
                            set_cell(win_y, j, (255.0, 248.0, 215.0), 1.0)
                        elif i == loco_len - 2:
                            firebox_j = j
                            set_cell(win_y, j, (255.0, 142.0, 44.0), 1.0)
                        else:
                            set_cell(win_y, j, (16.0, 19.0, 29.0), 1.0)
                        set_cell(hull_y, j, (11.0, 13.0, 22.0), 1.0)
            else:
                for i in range(loco_len):
                    j = col_j(i)
                    if i > 0:
                        set_cell(roof_y, j, (36.0, 44.0, 62.0), 1.0)
                    if not small:
                        if i == 0:
                            set_cell(win_y, j, (242.0, 250.0, 255.0), 1.0)
                        elif i == 1:
                            set_cell(win_y, j, (185.0, 234.0, 255.0), 1.0)
                        elif i % 2 == 1 and i < loco_len - 1:
                            set_cell(win_y, j, (248.0, 228.0, 168.0), 1.0)
                        else:
                            set_cell(win_y, j, (20.0, 25.0, 38.0), 1.0)
                        set_cell(hull_y, j, (14.0, 17.0, 28.0), 1.0)
            cursor += loco_len + gap

        tail_k = -1
        for c_idx, car in enumerate(cars):
            clen = car['length']
            wins = car['windows']
            is_last_car = (c_idx == len(cars) - 1)
            for i in range(clen):
                k = cursor + i
                j = col_j(k)
                if not small:
                    roof_alpha = 0.72 if (i == 0 or i == clen - 1) else 1.0
                    set_cell(roof_y, j, (28.0, 34.0, 50.0), roof_alpha)

                is_railcar_head = (kind == 'railcar' and i == 0)
                is_tail_lamp = is_last_car and (i == clen - 1)
                if is_railcar_head:
                    set_cell(win_y, j, (255.0, 245.0, 200.0), 1.0)
                elif is_tail_lamp:
                    tail_k = k
                    set_cell(win_y, j, (255.0, 44.0, 48.0), 1.0)
                elif i % 2 == 1 and (i // 2) < len(wins):
                    bright, rgb = wins[i // 2]
                    base = (rgb[0] * bright, rgb[1] * bright, rgb[2] * bright)
                    w_idx = len(win_js)
                    win_js.append(j)
                    win_base_rgb.append(base)
                    win_phases.append(car['flicker_phase'] + i)
                    set_cell(win_y, j, base, 1.0)
                    if not small and bright > 0.4:
                        hull_win_js.append(j)
                        hull_win_idx.append(w_idx)
                        hull_win_base.append((
                            base[0] * 0.28,
                            base[1] * 0.22,
                            base[2] * 0.14,
                        ))
                        set_cell(hull_y, j, (12.0, 15.0, 24.0), 1.0)
                        continue
                else:
                    set_cell(win_y, j, (15.0, 18.0, 29.0), 1.0)

                if not small:
                    set_cell(hull_y, j, (12.0, 15.0, 24.0), 1.0)
            cursor += clen + gap

        self.__train = {
            'kind': kind,
            'dir': direction,
            'head_x': head_x,
            'speed': speed,
            'loco_len': loco_len,
            'gap': gap,
            'cars': cars,
            'total_len': total_len,
            'steam_accum': 0.0,
            'spark_cooldown': random.uniform(0.7, 1.8),
            'y_top': y_top,
            'win_row': win_y - y_top,
            'hull_row': hull_y - y_top,
            'win_y': win_y,
            'strip_rgb': strip_rgb,
            'strip_alpha_3d': strip_alpha[:, :, np.newaxis],
            'firebox_j': firebox_j,
            'tail_k': tail_k,
            'car_rel_offsets': car_rel_offsets,
            'win_js': np.array(win_js, dtype=np.intp),
            'win_base_rgb': np.array(win_base_rgb, dtype=np.float32) if win_base_rgb else np.empty((0, 3), dtype=np.float32),
            'win_phases': np.array(win_phases, dtype=np.float32),
            'hull_win_js': np.array(hull_win_js, dtype=np.intp),
            'hull_win_idx': np.array(hull_win_idx, dtype=np.intp),
            'hull_win_base': np.array(hull_win_base, dtype=np.float32) if hull_win_base else np.empty((0, 3), dtype=np.float32),
        }
        self.__signal_state = 'green'

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        if self.__cycle_duration > 0:
            self.__cycle_phase = (self.__cycle_phase + dt / self.__cycle_duration) % 1.0

        self.__lh_phase = (self.__lh_phase + self.__lh_speed * dt) % (2.0 * math.pi)

        horizon, star_vis, moon_vis, aurora_vis = self.__sample_sky_state()

        self.__update_weather(dt)
        self.__update_shooting_star(dt, star_vis)
        self.__update_train(dt)
        self.__update_steam_and_sparks(dt)
        self.__update_fireworks(dt, star_vis)
        self.__update_boat(dt)
        self.__update_fireflies(dt)

        # --- RENDER PASS 1: ABOVE-WATER WORLD (y = 0 .. horizon_y - 1) ---
        # Sky gradient overwrites canvas[:sky_h]; water reflection overwrites canvas[sky_h:].
        self.__render_sky_and_aurora(aurora_vis)
        self.__render_stars_and_shooting_star(star_vis)
        self.__render_moon(moon_vis)
        self.__render_clouds(horizon, moon_vis)
        self.__render_lighthouse_beam(star_vis)
        self.__render_fireworks()
        self.__render_terrain_viaduct_and_signal(horizon, star_vis)
        self.__render_train_and_steam(horizon)
        self.__render_headland_village_and_lighthouse(horizon, star_vis)

        # --- RENDER PASS 2: REAL-TIME RIPPLED WATER REFLECTION (y = horizon_y .. h - 1) ---
        self.__render_water_reflection(horizon, moon_vis)

        # --- RENDER PASS 3: FOREGROUND OVERLAYS (boat, rain, splashes, fireflies) ---
        self.__render_boat()
        self.__render_rain_and_splashes()
        self.__render_fireflies(star_vis)

        canvas = self.__canvas
        np.minimum(canvas, _F32_255, out=canvas)
        frame = canvas.astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __sample_sky_state(self):
        p = self.__cycle_phase
        pal = self.__sky_pal
        for p0, p1, inv_dp, pal0, dpal, s0, ds, mn0, dmn, a0, da in self._SKY_SEGMENTS:
            if p0 <= p <= p1:
                u = (p - p0) * inv_dp
                u = u * u * (3.0 - 2.0 * u)
                np.multiply(dpal, u, out=pal)
                pal += pal0
                return pal[2], s0 + ds * u, mn0 + dmn * u, a0 + da * u
        seg = self._SKY_SEGMENTS[0]
        pal[:] = seg[3]
        return pal[2], seg[5], seg[7], seg[9]

    def __update_weather(self, dt: float):
        if not self.__show_weather:
            self.__rain_intensity = 0.0
            return

        self.__rain_timer -= dt
        if self.__rain_timer <= 0.0:
            if self.__rain_target > 0.0:
                self.__rain_target = 0.0
                self.__rain_timer = random.uniform(45.0, 85.0)
            else:
                if not self.__fw_rockets and not self.__fw_sparks and random.random() < 0.55:
                    self.__rain_target = random.uniform(0.45, 0.85)
                    self.__rain_timer = random.uniform(14.0, 22.0)
                else:
                    self.__rain_timer = random.uniform(20.0, 35.0)

        self.__rain_intensity += (self.__rain_target - self.__rain_intensity) * min(1.0, dt * 0.45)
        if self.__rain_intensity < 0.01 and self.__rain_target == 0.0:
            self.__rain_intensity = 0.0

        if self.__rain_intensity > 0.03:
            target_drops = int(self.__w * 0.38 * self.__rain_intensity)
            while len(self.__raindrops) < target_drops:
                self.__raindrops.append({
                    'x': random.uniform(-4.0, self.__w + 4.0),
                    'y': random.uniform(-4.0, float(self.__h)),
                    'speed': random.uniform(26.0, 38.0),
                    'alpha': random.uniform(0.35, 0.75),
                })

        if self.__raindrops:
            new_drops: list[dict[str, float]] = []
            h_lim = self.__h + 2
            horizon_y = self.__horizon_y
            rain_int = self.__rain_intensity
            splash_prob = 0.055 * rain_int
            for drop in self.__raindrops:
                spd = drop['speed']
                drop['x'] -= spd * 0.24 * dt
                drop['y'] += spd * dt
                if drop['y'] < h_lim:
                    if (
                        drop['y'] >= horizon_y
                        and random.random() < splash_prob
                        and len(self.__splashes) < 12
                    ):
                        self.__splashes.append({
                            'x': drop['x'],
                            'y': random.uniform(float(horizon_y + 1), float(self.__h - 1)),
                            'age': 0.0,
                            'max_age': random.uniform(0.35, 0.65),
                        })
                    new_drops.append(drop)
                elif rain_int > 0.03:
                    drop['x'] = random.uniform(0.0, self.__w + 8.0)
                    drop['y'] = random.uniform(-6.0, -1.0)
                    new_drops.append(drop)
            self.__raindrops = new_drops

        if self.__splashes:
            alive_splashes: list[dict[str, float]] = []
            for sp in self.__splashes:
                sp['age'] += dt
                if sp['age'] < sp['max_age']:
                    alive_splashes.append(sp)
            self.__splashes = alive_splashes

    def __update_shooting_star(self, dt: float, star_vis: float):
        if self.__shooting_star is not None:
            ss = self.__shooting_star
            ss['age'] += dt
            ss['x'] += ss['vx'] * dt
            ss['y'] += ss['vy'] * dt
            if ss['age'] >= ss['life']:
                self.__shooting_star = None
                self.__next_shooting_star = random.uniform(9.0, 19.0)
        else:
            self.__next_shooting_star -= dt
            if self.__next_shooting_star <= 0.0:
                if star_vis > 0.45 and self.__rain_intensity < 0.2:
                    direction = random.choice([-1.0, 1.0])
                    start_x = random.uniform(self.__w * 0.15, self.__w * 0.78)
                    start_y = random.uniform(0.5, max(2.0, self.__horizon_y * 0.28))
                    self.__shooting_star = {
                        'x': start_x,
                        'y': start_y,
                        'vx': direction * random.uniform(22.0, 34.0),
                        'vy': random.uniform(7.0, 13.0),
                        'age': 0.0,
                        'life': random.uniform(0.45, 0.75),
                    }
                else:
                    self.__next_shooting_star = 4.0

    def __update_train(self, dt: float):
        if self.__signal_timer > 0.0:
            self.__signal_timer -= dt
            if self.__signal_timer <= 0.0 and self.__train is None:
                self.__signal_state = 'amber'

        if self.__train is None:
            self.__train_cooldown -= dt
            if self.__train_cooldown <= 0.0:
                self.__spawn_train(initial=False)
            elif self.__train_cooldown < 1.8:
                self.__signal_state = 'green'
            return

        tr = self.__train
        tr['head_x'] += tr['dir'] * tr['speed'] * dt

        if tr['kind'] == 'steam':
            stack_x = tr['head_x'] - tr['dir'] * 1.4
            visible_on_bridge = -2.0 <= stack_x <= self.__tunnel_x + 0.5
            tr['steam_accum'] += dt * tr['speed'] * 1.1
            if visible_on_bridge and tr['steam_accum'] >= 1.0:
                tr['steam_accum'] = 0.0
                self.__steam_puffs.append({
                    'x': stack_x,
                    'y': float(self.__deck_y - 4.2),
                    'vx': -tr['dir'] * random.uniform(1.6, 2.8) - 0.5,
                    'vy': random.uniform(-2.7, -1.7),
                    'age': 0.0,
                    'life': random.uniform(1.5, 2.5),
                    'radius': random.uniform(0.85, 1.25),
                })
        elif tr['kind'] == 'electric':
            tr['spark_cooldown'] -= dt
            if tr['spark_cooldown'] <= 0.0:
                tr['spark_cooldown'] = random.uniform(1.1, 2.8)
                offset = random.uniform(4.0, max(5.0, tr['total_len'] - 4.0))
                sx = tr['head_x'] - tr['dir'] * offset
                if 1.0 <= sx <= self.__tunnel_x - 1.0:
                    self.__pantograph_sparks.append({
                        'x': sx,
                        'y': float(self.__deck_y - 3.3),
                        'age': 0.0,
                        'life': random.uniform(0.12, 0.22),
                    })

        tail_x = tr['head_x'] - tr['dir'] * tr['total_len']
        if tr['dir'] == 1:
            if tr['head_x'] >= self.__tunnel_x - 1.0:
                self.__signal_state = 'red'
                self.__signal_timer = 4.5
            if tail_x > self.__tunnel_x + 8.0:
                self.__train = None
                self.__train_cooldown = random.uniform(5.5, 10.5) / self.__train_frequency
        else:
            if tail_x < self.__tunnel_x - 1.0 and self.__signal_state == 'green':
                self.__signal_state = 'red'
                self.__signal_timer = 4.5
            if tail_x < -10.0:
                self.__train = None
                self.__train_cooldown = random.uniform(5.5, 10.5) / self.__train_frequency

    def __update_steam_and_sparks(self, dt: float):
        if self.__steam_puffs:
            damp_x = 1.0 - 0.65 * dt
            damp_y = 1.0 - 0.55 * dt
            dr = 0.85 * dt
            alive_puffs: list[dict[str, Any]] = []
            for puff in self.__steam_puffs:
                puff['age'] += dt
                if puff['age'] < puff['life']:
                    puff['x'] += puff['vx'] * dt
                    puff['y'] += puff['vy'] * dt
                    puff['vx'] *= damp_x
                    puff['vy'] *= damp_y
                    puff['radius'] += dr
                    alive_puffs.append(puff)
            self.__steam_puffs = alive_puffs

        if self.__pantograph_sparks:
            alive_sparks: list[dict[str, Any]] = []
            for sp in self.__pantograph_sparks:
                sp['age'] += dt
                if sp['age'] < sp['life']:
                    alive_sparks.append(sp)
            self.__pantograph_sparks = alive_sparks

    def __update_fireworks(self, dt: float, star_vis: float):
        if self.__fw_flash > 0.0:
            self.__fw_flash = max(0.0, self.__fw_flash - dt * 2.8)

        if self.__show_fireworks:
            self.__next_firework -= dt
            if self.__next_firework <= 0.0:
                if star_vis > 0.42 and self.__rain_intensity < 0.15:
                    if self.__fw_salvo_remaining <= 0:
                        self.__fw_salvo_remaining = random.randint(2, 3)
                    self.__launch_firework()
                    self.__fw_salvo_remaining -= 1
                    if self.__fw_salvo_remaining > 0:
                        self.__next_firework = random.uniform(1.2, 2.3)
                    else:
                        self.__next_firework = random.uniform(26.0, 42.0)
                else:
                    self.__next_firework = 5.0

        if self.__fw_rockets:
            alive_rockets: list[dict[str, Any]] = []
            for r in self.__fw_rockets:
                r['age'] += dt
                r['prev_x'] = r['x']
                r['prev_y'] = r['y']
                r['x'] += r['vx'] * dt
                r['y'] += r['vy'] * dt
                r['vy'] += 9.5 * dt
                if r['y'] <= r['apex_y'] or r['vy'] >= -1.0:
                    self.__burst_firework(r)
                else:
                    alive_rockets.append(r)
            self.__fw_rockets = alive_rockets

        if self.__fw_sparks:
            damp_x = 1.0 - 1.35 * dt
            damp_y = 1.0 - 1.30 * dt
            grav = 4.4 * dt
            alive_sparks: list[dict[str, Any]] = []
            for sp in self.__fw_sparks:
                sp['age'] += dt
                if sp['age'] < sp['life']:
                    sp['prev_x'] = sp['x']
                    sp['prev_y'] = sp['y']
                    sp['x'] += sp['vx'] * dt
                    sp['y'] += sp['vy'] * dt
                    sp['vx'] *= damp_x
                    sp['vy'] = sp['vy'] * damp_y + grav
                    alive_sparks.append(sp)
            self.__fw_sparks = alive_sparks

    def __launch_firework(self):
        launch_x = random.uniform(self.__w * 0.46, self.__w * 0.76)
        apex_x = random.uniform(self.__w * 0.36, self.__w * 0.72)
        apex_y = random.uniform(max(2.5, self.__horizon_y * 0.18), max(4.0, self.__horizon_y * 0.40))
        flight_t = random.uniform(0.75, 1.05)
        start_y = float(self.__horizon_y - 2)
        vy = (apex_y - start_y - 0.5 * 9.5 * flight_t * flight_t) / flight_t
        vx = (apex_x - launch_x) / flight_t
        pal = random.choice(self._FIREWORK_PALETTES)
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
        self.__fw_flash = 1.0
        self.__fw_flash_pos = (cx, cy)
        self.__fw_flash_color = np.array(core_col, dtype=np.float32)

        # Delicate hanabi spray with wide outer chrysanthemum ring + inner pistil ring
        count = 20 if self.__w >= 48 else 12
        max_spd = max(7.0, min(self.__w, self.__h) * 0.48)
        cr, cg, cb = core_col
        tr, tg, tb = tail_col
        dr, dg, db = tr - cr, tg - cg, tb - cb
        for i in range(count):
            angle = (2.0 * math.pi * i / count) + random.uniform(-0.12, 0.12)
            ring = 1.0 if i % 3 != 0 else 0.52
            spd = max_spd * ring * random.uniform(0.82, 1.12)
            self.__fw_sparks.append({
                'x': cx,
                'y': cy,
                'prev_x': cx,
                'prev_y': cy,
                'vx': math.cos(angle) * spd,
                'vy': math.sin(angle) * spd * 0.78,
                'age': 0.0,
                'life': random.uniform(1.15, 1.85),
                'cr': cr,
                'cg': cg,
                'cb': cb,
                'dr': dr,
                'dg': dg,
                'db': db,
                'twinkle': random.uniform(0.0, 2.0 * math.pi),
            })

    def __update_boat(self, dt: float):
        if self.__boat is not None:
            b = self.__boat
            b['x'] += b['dir'] * b['speed'] * dt
            if (b['dir'] == 1 and b['x'] > self.__w + 7.0) or (b['dir'] == -1 and b['x'] < -7.0):
                self.__boat = None
                self.__next_boat = random.uniform(18.0, 34.0)
        else:
            self.__next_boat -= dt
            if self.__next_boat <= 0.0:
                direction = random.choice([-1, 1])
                start_x = -6.0 if direction == 1 else float(self.__w + 6.0)
                base_y = self.__horizon_y + max(2.0, self.__water_h * random.uniform(0.38, 0.56))
                self.__boat = {
                    'x': start_x,
                    'y': min(float(self.__h - 3), base_y),
                    'dir': direction,
                    'speed': random.uniform(1.6, 2.4) * (self.__w / 64.0),
                    'bob_phase': random.uniform(0.0, 2.0 * math.pi),
                }

    def __update_fireflies(self, dt: float):
        max_x = self.__w * 0.52
        min_y = max(2.0, float(self.__deck_y - 2))
        max_y = float(self.__h - 1.5)
        for ff in self.__fireflies:
            vx = ff['vx'] + random.uniform(-2.2, 2.2) * dt
            vy = ff['vy'] + random.uniform(-1.4, 1.4) * dt
            if vx < -1.8:
                vx = -1.8
            elif vx > 1.8:
                vx = 1.8
            if vy < -0.9:
                vy = -0.9
            elif vy > 0.9:
                vy = 0.9
            x = ff['x'] + vx * dt
            y = ff['y'] + vy * dt
            if x < 0.5:
                x = 0.5
                vx = abs(vx)
            elif x > max_x:
                x = max_x
                vx = -abs(vx)
            if y < min_y:
                y = min_y
                vy = abs(vy)
            elif y > max_y:
                y = max_y
                vy = -abs(vy)
            ff['x'] = x
            ff['y'] = y
            ff['vx'] = vx
            ff['vy'] = vy

    # ------------------------------------------------------------------
    # RENDERING LAYERS
    # ------------------------------------------------------------------

    def __render_sky_and_aurora(self, aurora_vis: float):
        # Single (sky_h, 3) @ (3, 3) matmul builds the vertical sky gradient
        np.matmul(self.__sky_grad_w, self.__sky_pal, out=self.__sky_grad_2d)
        self.__sky_view[:] = self.__sky_grad_col

        # Flowing northern aurora curtains during Aurora Watch phase
        if aurora_vis > 0.02 and self.__rain_intensity < 0.65:
            au_h = self.__au_h
            now = self.__time
            # 1D wave profiles along x (length w instead of au_h * w)
            c1_y = 0.44 + 0.19 * np.sin(self.__au_nx52 + now * 0.28)
            c2_y = 0.28 + 0.15 * np.sin(self.__au_nx78_14 - now * 0.21)

            rays1 = 0.45 + 0.55 * np.sin(self.__au_r1_base + now * 0.65)
            np.maximum(rays1, _F32_ZERO, out=rays1)
            np.minimum(rays1, _F32_ONE, out=rays1)

            rays2 = 0.40 + 0.60 * np.sin(self.__au_r2_base - now * 0.82)
            np.maximum(rays2, _F32_ZERO, out=rays2)
            np.minimum(rays2, _F32_ONE, out=rays2)
            rays2 *= 0.65

            b1 = self.__buf_sky_1[:au_h]
            b2 = self.__buf_sky_2[:au_h]
            np.subtract(self.__au_ny, c1_y[np.newaxis, :], out=b1)
            b1 *= b1
            b1 *= (-1.0 / (0.30 * 0.30))
            np.exp(b1, out=b1)
            b1 *= rays1[np.newaxis, :]

            np.subtract(self.__au_ny, c2_y[np.newaxis, :], out=b2)
            b2 *= b2
            b2 *= (-1.0 / (0.24 * 0.24))
            np.exp(b2, out=b2)
            b2 *= rays2[np.newaxis, :]

            b1 += b2
            b1 *= self.__au_horiz_env[np.newaxis, :]
            np.minimum(b1, _F32_135, out=b1)
            rain_atten = max(0.0, 1.0 - self.__rain_intensity * 1.1)
            b1 *= (aurora_vis * rain_atten * 0.66)

            buf_rgb = self.__buf_sky_rgb[:au_h]
            np.multiply(self.__au_col, b1[:, :, np.newaxis], out=buf_rgb)
            self.__sky_view[:au_h] += buf_rgb

    def __render_stars_and_shooting_star(self, star_vis: float):
        effective_vis = star_vis * (1.0 - 0.78 * self.__rain_intensity)
        if effective_vis <= 0.03:
            return

        now = self.__time
        twinkle = (0.60 + 0.40 * np.sin(self.__star_speed * now + self.__star_phase)) * effective_vis
        self.__canvas_flat[self.__star_idx] += self.__star_base_col * twinkle[:, np.newaxis]

        if self.__shooting_star is not None:
            ss = self.__shooting_star
            frac = ss['age'] / ss['life']
            fade = math.sin(frac * math.pi) * effective_vis
            speed = math.hypot(ss['vx'], ss['vy'])
            if speed > 0.1 and fade > 0.02:
                ux = ss['vx'] / speed
                uy = ss['vy'] / speed
                tail_len = 6.0 if self.__w >= 48 else 3.2
                steps = 10
                inv_steps = 1.0 / float(steps - 1)
                sx0, sy0 = ss['x'], ss['y']
                sky_h = self.__horizon_y
                for s in range(steps):
                    u = s * inv_steps
                    px = sx0 - ux * u * tail_len
                    py = sy0 - uy * u * tail_len
                    b = ((1.0 - u) ** 1.55) * fade
                    self.__add_subpixel(px, py, (245.0 * b, 250.0 * b, 255.0 * b), max_y=sky_h)

    def __render_moon(self, moon_vis: float):
        phase_ang = self.__cycle_phase * 2.0 * math.pi
        mx = self.__moon_base_x + math.sin(phase_ang) * (self.__w * 0.05)
        my = self.__moon_base_y + math.cos(phase_ang) * 0.8

        # Compute 1D moon offsets & squared distances once (reused by clouds & moonpath!)
        dx1d = self.__moon_dx
        dy1d = self.__moon_dy
        dx2 = self.__moon_dx2
        dy2 = self.__moon_dy2
        np.subtract(self.__sky_x_1d, mx, out=dx1d)
        np.subtract(self.__sky_y_1d, my, out=dy1d)
        np.multiply(dx1d, dx1d, out=dx2)
        np.multiply(dy1d, dy1d, out=dy2)

        vis = moon_vis * (1.0 - 0.68 * self.__rain_intensity)
        if vis <= 0.02:
            return

        w = self.__w
        sky_h = self.__horizon_y

        # 1. Atmospheric halo: separable 1D Gaussian outer product -> contiguous matmul add
        gx = np.exp(dx2 * self.__moon_inv_hr2)
        gy = np.exp(dy2 * self.__moon_inv_hr2) * (0.28 * vis)
        np.multiply(gy[:, np.newaxis], gx[np.newaxis, :], out=self.__buf_sky_1)
        np.matmul(self.__buf_sky_1_flat, _MOON_HALO_COL_2D, out=self.__buf_sky_rgb_flat)
        self.__sky_flat += self.__buf_sky_rgb_flat

        # 2. Crisp moon disk + crescent/maria inside tight ~6x6 bounding box
        r = self.__moon_radius
        db = self.__moon_disk_bound
        dx0 = max(0, int(math.ceil(mx - db)))
        dx1 = min(w, int(math.floor(mx + db)) + 1)
        dy0 = max(0, int(math.ceil(my - db)))
        dy1 = min(sky_h, int(math.floor(my + db)) + 1)
        if dx0 < dx1 and dy0 < dy1:
            disk = (r + 0.55) - np.sqrt(dx2[np.newaxis, dx0:dx1] + dy2[dy0:dy1, np.newaxis])
            np.maximum(disk, _F32_ZERO, out=disk)
            np.minimum(disk, _F32_ONE, out=disk)

            dx = dx1d[dx0:dx1]
            dy = dy1d[dy0:dy1]
            if abs(self.__moon_crescent) > 0.05:
                sdx = dx - (self.__moon_crescent * r * 1.08)
                sdy = dy + (r * 0.14)
                sh_dist = np.sqrt((sdx * sdx)[np.newaxis, :] + (sdy * sdy)[:, np.newaxis])
                lit = (sh_dist - (r * 0.86)) * (1.0 / 0.82)
                np.maximum(lit, np.float32(0.12), out=lit)
                np.minimum(lit, _F32_ONE, out=lit)
                disk *= lit
            else:
                mare = 0.90 + 0.10 * (
                    np.sin(dx * 1.3 + 0.4)[np.newaxis, :] * np.cos(dy * 1.4 - 0.2)[:, np.newaxis]
                )
                disk *= mare

            alpha = disk[:, :, np.newaxis]
            patch = self.__sky_view[dy0:dy1, dx0:dx1]
            patch *= (1.0 - alpha * 0.88)
            patch += (_MOON_BASE_COL * vis) * alpha

    def __render_clouds(self, horizon_col: np.ndarray, moon_vis: float):
        now = self.__time
        rs = 0.44 + 0.55 * self.__rain_intensity

        # Single (5,) @ (5, sky_n) matmul computes (wisp - 0.14) * 0.62 * band * rain_scale!
        # Max possible value is 0.86 * 0.62 * 0.91 = 0.48 < 0.68, so only lower-clamp at 0 is needed.
        cl_c = self.__cl_coef
        cl_c[0] = math.cos(now * 0.24) * rs
        cl_c[1] = math.sin(now * 0.24) * rs
        cl_c[2] = math.cos(now * 0.42) * rs
        cl_c[3] = math.sin(now * 0.42) * rs
        cl_c[4] = rs

        cl_w = self.__cl_w
        a = cl_w[0]
        np.matmul(cl_c, self.__cl_mat, out=a)
        np.maximum(a, _F32_ZERO, out=a)

        # Attenuate sky behind translucent clouds
        b1_flat = self.__buf_sky_1_flat
        np.multiply(a, _F32_M052, out=b1_flat[:, 0])
        b1_flat += _F32_ONE
        self.__sky_flat *= b1_flat

        # Fuse base horizon light + lunar rim + optional firework flash into ONE (sky_n, k) @ (k, 3) GEMM!
        cl_cols = self.__cl_cols
        np.multiply(horizon_col, _F32_042, out=cl_cols[0])
        cl_cols[0] += _CLOUD_BASE_ADD
        n_terms = 1

        if moon_vis > 0.001:
            gx = np.exp(self.__moon_dx2 * self.__cl_inv_moon_r2)
            gy = np.exp(self.__moon_dy2 * self.__cl_inv_moon_r2) * (moon_vis * 0.52)
            np.multiply(gy[:, np.newaxis], gx[np.newaxis, :], out=self.__cl_w1_2d)
            cl_w[1] *= a
            n_terms = 2

        if self.__fw_flash > 0.02:
            fx, fy = self.__fw_flash_pos
            dx = self.__sky_x_1d - fx
            dy = self.__sky_y_1d - fy
            gx = np.exp((dx * dx) * self.__cl_inv_fw_r2)
            gy = np.exp((dy * dy) * self.__cl_inv_fw_r2) * (self.__fw_flash * 0.62)
            if n_terms == 2:
                np.multiply(gy[:, np.newaxis], gx[np.newaxis, :], out=self.__cl_w2_2d)
                cl_w[2] *= a
                cl_cols[2] = self.__fw_flash_color
                n_terms = 3
            else:
                np.multiply(gy[:, np.newaxis], gx[np.newaxis, :], out=self.__cl_w1_2d)
                cl_w[1] *= a
                cl_cols[1] = self.__fw_flash_color
                n_terms = 2

        np.matmul(cl_w[:n_terms].T, cl_cols[:n_terms], out=self.__buf_sky_rgb_flat)
        self.__sky_flat += self.__buf_sky_rgb_flat
        # Restore lunar color slot if overwritten when moon_vis <= 0.001 and fw_flash > 0.02
        if n_terms == 2 and moon_vis <= 0.001:
            cl_cols[1] = _CLOUD_LUNAR_COL

    def __render_lighthouse_beam(self, star_vis: float):
        """Render both opposing 3D-projected volumetric lighthouse beams in one batched pass."""
        phi = self.__lh_phase
        cos_p = math.cos(phi)
        abs_cos = abs(cos_p)
        if abs_cos < 0.08:
            return

        sin_p = math.sin(phi)
        w = self.__w
        night_boost = 0.46 + 0.54 * star_vis + 0.18 * self.__rain_intensity
        beam_len = max(12.0, w * 0.72 * abs_cos)
        inv_l = 1.0 / max(5.0, beam_len * 0.62)

        rot4 = self.__lh_rot4
        inv_len = self.__lh_inv_len
        scales = self.__lh_scales

        # Primary beam (sign = +1, strength = 1.0)
        tilt1 = 0.06 + 0.07 * sin_p
        inv_n1 = 1.0 / math.hypot(cos_p, tilt1)
        ux1 = cos_p * inv_n1
        uy1 = tilt1 * inv_n1
        rot4[0, 0] = ux1
        rot4[0, 1] = uy1
        rot4[2, 0] = -uy1
        rot4[2, 1] = ux1
        inv_len[0, 0] = inv_l
        scales[0, 0] = 0.48 * night_boost

        # Opposing rear beam (sign = -1, strength = 0.44)
        tilt2 = 0.06 - 0.07 * sin_p
        inv_n2 = 1.0 / math.hypot(-cos_p, tilt2)
        ux2 = -cos_p * inv_n2
        uy2 = tilt2 * inv_n2
        rot4[1, 0] = ux2
        rot4[1, 1] = uy2
        rot4[3, 0] = -uy2
        rot4[3, 1] = ux2
        inv_len[1, 0] = inv_l
        scales[0, 1] = (0.48 * 0.44) * night_boost

        # Compute along & perp for BOTH beams in a single (4, 2) @ (2, sky_n) SGEMM
        ap4 = self.__lh_ap4
        np.matmul(rot4, self.__lh_coords, out=ap4)
        along = ap4[:2]
        perp = ap4[2:]
        perp *= perp

        pos_a = self.__lh_pos_a
        cone = self.__lh_cone
        np.maximum(along, _F32_ZERO, out=pos_a)
        np.multiply(pos_a, _F32_0125, out=cone)
        cone += _F32_048
        cone *= cone
        perp /= cone
        pos_a *= inv_len
        perp += pos_a
        np.negative(perp, out=perp)
        np.exp(perp, out=perp)
        perp[along <= _F32_02] = _F32_ZERO

        alpha1 = self.__lh_alpha1
        np.matmul(scales, perp, out=alpha1)
        np.matmul(alpha1.T, _BEAM_COL_2D, out=self.__buf_sky_rgb_flat)
        self.__sky_flat += self.__buf_sky_rgb_flat

    def __render_fireworks(self):
        if not self.__fw_rockets and not self.__fw_sparks and self.__fw_flash <= 0.25:
            return
        sky_h = self.__horizon_y
        for r in self.__fw_rockets:
            self.__add_subpixel(r['x'], r['y'], (255.0, 228.0, 138.0), max_y=sky_h)
            mx = 0.5 * (r['x'] + r['prev_x'])
            my = 0.5 * (r['y'] + r['prev_y'])
            self.__add_subpixel(mx, my, (185.0, 118.0, 52.0), max_y=sky_h)

        now = self.__time
        for sp in self.__fw_sparks:
            u = sp['age'] / sp['life']
            fade = max(0.0, (1.0 - u) ** 1.25)
            glitter = 1.0 if u < 0.52 else (0.50 + 0.50 * math.sin(now * 26.0 + sp['twinkle']))
            scale = fade * glitter * 0.92
            hr = (sp['cr'] + sp['dr'] * u) * scale
            hg = (sp['cg'] + sp['dg'] * u) * scale
            hb = (sp['cb'] + sp['db'] * u) * scale
            self.__add_subpixel(sp['x'], sp['y'], (hr, hg, hb), max_y=sky_h)
            self.__add_subpixel(sp['prev_x'], sp['prev_y'], (hr * 0.42, hg * 0.42, hb * 0.42), max_y=sky_h)

        if self.__fw_flash > 0.25:
            fx, fy = self.__fw_flash_pos
            rad = 11.0
            x0 = max(0, int(math.floor(fx - rad)))
            x1 = min(self.__w, int(math.ceil(fx + rad)) + 1)
            y0 = max(0, int(math.floor(fy - rad)))
            y1 = min(sky_h, int(math.ceil(fy + rad)) + 1)
            if x0 < x1 and y0 < y1:
                dx = self.__sky_x_1d[x0:x1] - fx
                dy = self.__sky_y_1d[y0:y1] - fy
                gx = np.exp((dx * dx) * (-1.0 / 16.0))
                gy = np.exp((dy * dy) * (-1.0 / 16.0)) * ((self.__fw_flash - 0.25) * 0.40)
                bloom = gy[:, np.newaxis] * gx[np.newaxis, :]
                self.__sky_view[y0:y1, x0:x1] += bloom[:, :, np.newaxis] * self.__fw_flash_color

    def __render_terrain_viaduct_and_signal(self, horizon_col: np.ndarray, star_vis: float):
        # 1. Single flat-indexed pass for far mountains + sea mist + islet + stone viaduct
        c_flat = self.__canvas_flat
        c_flat[self.__bg_static_idx] = self.__bg_static_base + self.__bg_static_hscale * horizon_col

        # 2. Shrine islet warm lantern + 3-pixel halo
        c1d = self.__canvas_1d
        flicker = 0.84 + 0.16 * math.sin(self.__time * 4.3 + 1.1)
        lantern_glow = (0.65 + 0.35 * star_vis) * flicker
        s_idx = self.__shrine_1d
        if s_idx >= 0:
            c1d[s_idx] = 255.0 * lantern_glow
            c1d[s_idx + 1] = 148.0 * lantern_glow
            c1d[s_idx + 2] = 50.0 * lantern_glow
        hr = 52.0 * lantern_glow
        hg = 26.0 * lantern_glow
        hb = 8.0 * lantern_glow
        for ni in self.__shrine_nbr_1d:
            c1d[ni] += hr
            c1d[ni + 1] += hg
            c1d[ni + 2] += hb

        # 3. Warm sodium-amber bridge lamps nestled along the parapet (direct 1D scalar writes)
        t_lamp = self.__time * 2.1
        for l_idx, phase, nbrs in self.__lamp_specs:
            pulse = 0.88 + 0.12 * math.sin(t_lamp + phase)
            lr = 240.0 * pulse
            lg = 168.0 * pulse
            lb = 74.0 * pulse
            if lr > c1d[l_idx]:
                c1d[l_idx] = lr
            if lg > c1d[l_idx + 1]:
                c1d[l_idx + 1] = lg
            if lb > c1d[l_idx + 2]:
                c1d[l_idx + 2] = lb
            hr_l = 175.0 * pulse
            hg_l = 112.0 * pulse
            hb_l = 40.0 * pulse
            for ni, wgt in nbrs:
                c1d[ni] += hr_l * wgt
                c1d[ni + 1] += hg_l * wgt
                c1d[ni + 2] += hb_l * wgt

        # 4. Railway signal lamp right beside the cliff tunnel entrance
        sig_idx = self.__sig_1d
        if sig_idx >= 0:
            sy = self.__signal_y
            if sy + 1 < self.__deck_y:
                self.__canvas[sy + 1 : self.__deck_y, self.__signal_x] = _SIGNAL_POLE_COL
            if self.__signal_state == 'green':
                sr, sg, sb = _SIGNAL_GREEN
            elif self.__signal_state == 'red':
                sr, sg, sb = _SIGNAL_RED
            else:
                sr, sg, sb = _SIGNAL_AMBER
            c1d[sig_idx] = sr
            c1d[sig_idx + 1] = sg
            c1d[sig_idx + 2] = sb
            sr2, sg2, sb2 = sr * 0.20, sg * 0.20, sb * 0.20
            for ni in self.__sig_nbr_1d:
                c1d[ni] += sr2
                c1d[ni + 1] += sg2
                c1d[ni + 2] += sb2

    def __render_train_and_steam(self, horizon_col: np.ndarray):
        sky_h = self.__horizon_y
        deck_y = self.__deck_y
        w = self.__w
        tunnel_clip = float(self.__tunnel_x) + 0.4
        clip_end = min(w, int(math.floor(tunnel_clip)) + 1)
        canvas = self.__canvas

        # 1. Batched moonlit steam puffs: ONE (P, X) exp + ONE (P, Y) exp + ONE SGEMM!
        puffs = self.__steam_puffs
        if puffs:
            n_puffs = len(puffs)
            if n_puffs > self.__puff_cap:
                self.__puff_cap = n_puffs * 2
                self.__puff_x = np.empty(self.__puff_cap, dtype=np.float32)
                self.__puff_y = np.empty(self.__puff_cap, dtype=np.float32)
                self.__puff_invd = np.empty(self.__puff_cap, dtype=np.float32)
                self.__puff_fade = np.empty(self.__puff_cap, dtype=np.float32)
                self.__puff_warm = np.empty(self.__puff_cap, dtype=np.float32)

            p_x = self.__puff_x
            p_y = self.__puff_y
            p_invd = self.__puff_invd
            p_fade = self.__puff_fade
            p_warm = self.__puff_warm

            k = 0
            min_x = clip_end
            max_x = 0
            min_y = sky_h
            max_y = 0
            for puff in puffs:
                u = puff['age'] / puff['life']
                fade = math.sin(min(1.0, u * 4.5) * 1.5707963267948966) * ((1.0 - u) ** 1.35)
                if fade <= 0.002:
                    continue
                r = puff['radius']
                denom = r * r if r * r > 0.38 else 0.38
                rad = math.sqrt(denom) * 2.85
                px = puff['x']
                py = puff['y']
                x0 = int(math.floor(px - rad))
                x1 = int(math.ceil(px + rad)) + 1
                y0 = int(math.floor(py - rad))
                y1 = int(math.ceil(py + rad)) + 1
                if x1 <= 0 or x0 >= clip_end or y1 <= 0 or y0 >= sky_h:
                    continue
                if x0 < min_x:
                    min_x = x0
                if x1 > max_x:
                    max_x = x1
                if y0 < min_y:
                    min_y = y0
                if y1 > max_y:
                    max_y = y1
                p_x[k] = px
                p_y[k] = py
                p_invd[k] = -1.0 / denom
                p_fade[k] = fade * 0.56
                p_warm[k] = 1.0 - u * 3.0 if u < (1.0 / 3.0) else 0.0
                k += 1

            if k > 0:
                bx0 = 0 if min_x < 0 else min_x
                bx1 = clip_end if max_x > clip_end else max_x
                by0 = 0 if min_y < 0 else min_y
                by1 = sky_h if max_y > sky_h else max_y
                if bx0 < bx1 and by0 < by1:
                    invd = p_invd[:k, np.newaxis]
                    dx = self.__sky_x_1d[np.newaxis, bx0:bx1] - p_x[:k, np.newaxis]
                    dx *= dx
                    dx *= invd
                    np.exp(dx, out=dx)

                    dy = self.__sky_y_1d[np.newaxis, by0:by1] - p_y[:k, np.newaxis]
                    dy *= dy
                    dy *= invd
                    np.exp(dy, out=dy)
                    dy *= p_fade[:k, np.newaxis]

                    cool_col = horizon_col * 0.35 + _STEAM_COOL_ADD
                    cols = cool_col + p_warm[:k, np.newaxis] * (_STEAM_WARM_COL - cool_col)
                    pxc = (dx[:, :, np.newaxis] * cols[:, np.newaxis, :]).reshape(k, (bx1 - bx0) * 3)
                    canvas[by0:by1, bx0:bx1] += (dy.T @ pxc).reshape(by1 - by0, bx1 - bx0, 3)

        # 2. Active train consist
        tr = self.__train
        if tr is not None:
            direction = tr['dir']
            head_x = tr['head_x']
            small = self.__small
            now = self.__time

            # Volumetric golden headlight cone inside exact active bounding box
            hl_x = head_x
            hl_y = float(deck_y - (1.8 if not small else 1.2))
            beam_len = 16.0 if not small else 9.0
            if direction == 1:
                hx0 = max(0, int(math.floor(hl_x - 0.2)) + 1)
                hx1 = min(clip_end, int(math.ceil(hl_x + beam_len)))
            else:
                hx0 = max(0, int(math.floor(hl_x - beam_len)) + 1)
                hx1 = min(clip_end, int(math.ceil(hl_x + 0.2)))
            hy0 = max(0, int(math.floor(hl_y - (8.0 if not small else 5.5))))

            if hx0 < hx1 and hy0 < sky_h:
                along_1d = (self.__sky_x_1d[hx0:hx1] - hl_x) * direction
                pos_along = np.maximum(along_1d, _F32_ZERO)
                cone_w = 0.55 + pos_along * 0.145
                inv_cw2 = -1.0 / np.maximum(_F32_025, cone_w * cone_w)
                len_fade = np.exp(pos_along * (-1.0 / (beam_len * 0.48)))
                center_y = hl_y + pos_along * 0.03
                perp = self.__sky_y_1d[hy0:sky_h, np.newaxis] - center_y[np.newaxis, :]
                cone = np.exp((perp * perp) * inv_cw2[np.newaxis, :]) * len_fade[np.newaxis, :]
                hl_col = _HL_STEAM_COL if tr['kind'] != 'electric' else _HL_ELEC_COL
                canvas[hy0:sky_h, hx0:hx1] += cone[:, :, np.newaxis] * hl_col

            # Fast per-carriage warm bounce light illuminating the stone viaduct arches
            viaduct_end = self.__viaduct_end
            bounce_x = self.__bounce_x_buf
            b_min = viaduct_end
            b_max = 0
            x1d = self.__sky_x_1d
            for off_a, off_b in tr['car_rel_offsets']:
                if direction == 1:
                    x_hi = head_x - off_a
                    x_lo = head_x - off_b
                else:
                    x_lo = head_x + off_a
                    x_hi = head_x + off_b
                if x_hi < -1.0 or x_lo > tunnel_clip + 1.0:
                    continue
                ix0 = int(x_lo) - 1
                if ix0 < 0:
                    ix0 = 0
                ix1 = int(x_hi) + 2
                if ix1 > viaduct_end:
                    ix1 = viaduct_end
                if ix0 >= ix1:
                    continue
                if b_min == viaduct_end:
                    bounce_x[:] = _F32_ZERO
                if ix0 < b_min:
                    b_min = ix0
                if ix1 > b_max:
                    b_max = ix1
                ax = x1d[ix0:ix1]
                edge_d = np.minimum(ax - x_lo, x_hi - ax)
                env = (edge_d + 1.2) * (1.0 / 1.8)
                np.maximum(env, _F32_ZERO, out=env)
                np.minimum(env, _F32_ONE, out=env)
                bounce_x[ix0:ix1] += env

            if b_min < b_max:
                bounce_rgb = _BOUNCE_STEAM_COL if tr['kind'] != 'electric' else _BOUNCE_ELEC_COL
                bw = self.__viaduct_bounce_w[:, b_min:b_max] * bounce_x[np.newaxis, b_min:b_max]
                canvas[self.__arch_y0 : self.__arch_y1, b_min:b_max] += bw[:, :, np.newaxis] * bounce_rgb

            # Update dynamic train pixels (firebox flicker + car window shimmer)
            strip_rgb = tr['strip_rgb']
            strip_alpha_3d = tr['strip_alpha_3d']
            win_row = tr['win_row']
            hull_row = tr['hull_row']

            firebox_j = tr['firebox_j']
            if firebox_j >= 0:
                fb = 0.80 + 0.20 * math.sin(now * 9.5)
                strip_rgb[win_row, firebox_j, 0] = 255.0 * fb
                strip_rgb[win_row, firebox_j, 1] = 142.0 * fb
                strip_rgb[win_row, firebox_j, 2] = 44.0 * fb

            win_js = tr['win_js']
            if len(win_js):
                shimmer = (0.94 + 0.06 * np.sin(tr['win_phases'] + now * 3.1))[:, np.newaxis]
                strip_rgb[win_row, win_js] = tr['win_base_rgb'] * shimmer
                hull_win_js = tr['hull_win_js']
                if len(hull_win_js):
                    strip_rgb[hull_row, hull_win_js] = (
                        tr['hull_win_base'] * shimmer[tr['hull_win_idx']] + _HULL_SPILL_ADD
                    )

            # Vectorized sub-pixel horizontal blit of the entire train strip
            total_len = tr['total_len']
            x_left = (head_x - (total_len - 1)) if direction == 1 else head_x
            j_end = min(total_len, int(math.floor(tunnel_clip - x_left)) + 1)
            if j_end > 0:
                base_x = math.floor(x_left)
                frac = x_left - base_x
                w0_f = 1.0 - frac
                y_top = tr['y_top']

                j0_lo = max(0, -base_x)
                j0_hi = min(j_end, clip_end - base_x)
                j1_lo = max(0, -base_x - 1)
                j1_hi = min(j_end, clip_end - base_x - 1)

                passes = (
                    ((j0_lo, j0_hi, base_x, w0_f), (j1_lo, j1_hi, base_x + 1, frac))
                    if direction == 1
                    else ((j1_lo, j1_hi, base_x + 1, frac), (j0_lo, j0_hi, base_x, w0_f))
                )
                for j_lo, j_hi, x_off, fac in passes:
                    if j_lo < j_hi and fac > 0.0:
                        sx_lo = x_off + j_lo
                        sx_hi = x_off + j_hi
                        wgt = strip_alpha_3d[:, j_lo:j_hi] * fac
                        dst = canvas[y_top:deck_y, sx_lo:sx_hi]
                        dst *= (1.0 - wgt)
                        dst += strip_rgb[:, j_lo:j_hi] * wgt

                # Small-display (32x16) locomotive row where win_y == hull_y == deck_y - 1
                if small and tr['loco_len'] > 0:
                    loco_len = tr['loco_len']
                    win_y = tr['win_y']
                    if tr['kind'] == 'steam':
                        fb_s = 0.80 + 0.20 * math.sin(now * 9.5)
                        for i in range(loco_len):
                            wx = head_x - direction * i
                            if wx > tunnel_clip:
                                continue
                            if i == 0:
                                self.__blit_col_scalar(wx, win_y, 255.0, 248.0, 215.0, clip_end)
                            elif i == loco_len - 2:
                                self.__blit_col_scalar(wx, win_y, 255.0 * fb_s, 142.0 * fb_s, 44.0 * fb_s, clip_end)
                            else:
                                self.__blit_col_scalar(wx, win_y, 16.0, 19.0, 29.0, clip_end)
                            self.__blit_col_scalar(wx, win_y, 11.0, 13.0, 22.0, clip_end)
                    else:
                        for i in range(loco_len):
                            wx = head_x - direction * i
                            if wx > tunnel_clip:
                                continue
                            if i == 0:
                                self.__blit_col_scalar(wx, win_y, 242.0, 250.0, 255.0, clip_end)
                            elif i == 1:
                                self.__blit_col_scalar(wx, win_y, 185.0, 234.0, 255.0, clip_end)
                            elif i % 2 == 1 and i < loco_len - 1:
                                self.__blit_col_scalar(wx, win_y, 248.0, 228.0, 168.0, clip_end)
                            else:
                                self.__blit_col_scalar(wx, win_y, 20.0, 25.0, 38.0, clip_end)
                            self.__blit_col_scalar(wx, win_y, 14.0, 17.0, 28.0, clip_end)

            # Tail lamp additive red halo (integer row -> fast 1D horizontal sub-pixel add)
            tail_k = tr['tail_k']
            if tail_k >= 0:
                tail_wx = head_x - direction * tail_k
                if tail_wx <= tunnel_clip:
                    win_y = tr['win_y']
                    if 0 <= win_y < sky_h:
                        self.__add_subpixel_row(tail_wx, win_y, 95.0, 14.0, 16.0)

        # 3. Crisp cyan-white pantograph sparks (electric train)
        if self.__pantograph_sparks:
            for sp in self.__pantograph_sparks:
                u = sp['age'] / sp['life']
                intensity = max(0.0, 1.0 - u)
                sx_p, sy_p = sp['x'], sp['y']
                self.__add_subpixel(sx_p, sy_p, (225.0 * intensity, 248.0 * intensity, 255.0 * intensity), max_y=sky_h)
                hr, hg, hb = 78.0 * intensity, 140.0 * intensity, 195.0 * intensity
                self.__add_subpixel(sx_p - 1.0, sy_p, (hr, hg, hb), max_y=sky_h)
                self.__add_subpixel(sx_p + 1.0, sy_p, (hr, hg, hb), max_y=sky_h)
                self.__add_subpixel(sx_p, sy_p - 1.0, (hr, hg, hb), max_y=sky_h)

    def __render_headland_village_and_lighthouse(self, horizon_col: np.ndarray, star_vis: float):
        # 1. Single flat-indexed pass for headland, tunnel portal, tunnel mouth,
        # cliff rim, lighthouse tower, and lighthouse cap!
        self.__canvas_flat[self.__hl_static_idx] = (
            self.__hl_static_base + self.__hl_static_hscale * horizon_col
        )

        # 2. Terraced coastal village cottage windows (direct 1D writes)
        c1d = self.__canvas_1d
        p = self.__cycle_phase
        now = self.__time
        star_term = 0.55 + 0.45 * star_vis
        for vw in self.__village_windows:
            if not vw['always_on'] and (vw['sleep_start'] < p < vw['sleep_end']):
                continue
            vis = star_term * (0.86 + 0.14 * math.sin(now * 2.4 + vw['phase'])) * vw['base_b']
            r = vw['r'] * vis
            g = vw['g'] * vis
            b = vw['b'] * vis
            i0 = vw['idx1d']
            c1d[i0] = r
            c1d[i0 + 1] = g
            c1d[i0 + 2] = b
            il = vw['left1d']
            if il >= 0:
                c1d[il] += r * 0.14
                c1d[il + 1] += g * 0.14
                c1d[il + 2] += b * 0.14

        # 3. Rotating pulsing Fresnel lantern & glint
        facing = max(0.0, math.sin(self.__lh_phase))
        l_idx = self.__lh_lantern_1d
        if l_idx >= 0:
            flare = 0.60 + 0.40 * (facing ** 2.2)
            lf = min(1.0, flare * 1.15)
            c1d[l_idx] = 255.0 * lf
            c1d[l_idx + 1] = 246.0 * lf
            c1d[l_idx + 2] = 198.0 * lf
            if facing > 0.52:
                glint = (((facing - 0.52) / 0.48) ** 1.5) * 0.62
                gr, gg, gb = 255.0 * glint, 228.0 * glint, 145.0 * glint
                for gi in self.__lh_glint_1d_idx:
                    c1d[gi] += gr
                    c1d[gi + 1] += gg
                    c1d[gi + 2] += gb

    def __render_water_reflection(self, horizon_col: np.ndarray, moon_vis: float):
        """Real-time perspective-rippled water mirroring sky + vertical shimmering light columns."""
        w = self.__w
        now = self.__time
        water = self.__water_view
        water_flat = self.__water_flat

        # 1. Wave fields via 2 tiny SGEMMs (zero 2D trig for wave_a and wave_b!)
        cb = math.cos(now * 3.6)
        sb = math.sin(now * 3.6)
        c5 = self.__w_c5
        c5[0] = math.cos(now * 2.7)
        c5[1] = math.sin(now * 2.7)
        c5[2] = cb
        c5[3] = sb
        src_x = self.__w_src_x
        np.matmul(c5, self.__w_srcx_mat, out=self.__w_src_x_1d)
        np.maximum(src_x, _F32_ZERO, out=src_x)
        np.minimum(src_x, self.__w_max_x, out=src_x)

        c4 = self.__w_c4
        c4[0] = cb
        c4[1] = sb
        c4[3] = -now * 3.4
        crest = self.__w_crest
        np.matmul(c4, self.__w_crest_mat, out=self.__w_crest_1d)

        # Horizontal integer indices + fractional weight (src_x >= 0 so copyto->intp == floor)
        x0 = self.__w_idx0
        x1 = self.__w_idx1
        np.copyto(x0, src_x, casting='unsafe')
        np.add(x0, 1, out=x1)
        np.minimum(x1, w - 1, out=x1)
        np.subtract(src_x, x0, out=self.__w_fx)

        x0 += self.__w_row_offsets
        x1 += self.__w_row_offsets
        idx0_flat = x0.ravel()
        idx1_flat = x1.ravel()
        fx_flat = self.__w_fx_flat

        # 2. Cropped static vertical projections of sky & emissive smear via 2 tiny BLAS SGEMMs
        np.matmul(self.__w_sky_mat, self.__w_sky_src_2d, out=self.__w_sky_v_2d)
        self.__w_sky_v *= _SEA_TINT

        em_src = self.__w_em_sky_src
        luma = self.__w_luma
        np.matmul(em_src, _LUMA_EMISSIVE_W, out=luma)
        luma -= _F32_0756
        np.maximum(luma, _F32_ZERO, out=luma)
        np.minimum(luma, _F32_ONE, out=luma)
        np.multiply(em_src, luma[:, :, np.newaxis], out=self.__w_emissive_sky)
        np.matmul(self.__w_emissive_mat, self.__w_emissive_sky_2d, out=self.__w_emissive_v_2d)

        # 3. Contiguous 3-channel horizontal bilinear gathers (faster than strided 6ch)
        r_sky_f = self.__w_r_sky_flat
        r_em_f = self.__w_r_em_flat
        tmp_f = self.__w_tmp_rgb_flat

        self.__w_sky_v_flat.take(idx0_flat, axis=0, out=r_sky_f)
        self.__w_sky_v_flat.take(idx1_flat, axis=0, out=tmp_f)
        tmp_f -= r_sky_f
        tmp_f *= fx_flat
        r_sky_f += tmp_f

        self.__w_emissive_v_flat.take(idx0_flat, axis=0, out=r_em_f)
        self.__w_emissive_v_flat.take(idx1_flat, axis=0, out=tmp_f)
        tmp_f -= r_em_f
        tmp_f *= fx_flat
        r_em_f += tmp_f

        # 4. Crest modulation, specular ribbons & deep-sea ambient floor (directly into water_view!)
        np.sin(crest, out=crest)
        crest *= _F32_05
        crest += _F32_05

        mod = self.__w_mod
        np.multiply(crest, _F32_024, out=mod)
        mod += _F32_082
        np.multiply(self.__w_r_sky, mod[:, :, np.newaxis], out=water)

        np.power(crest, _F32_135, out=mod)
        mod *= _F32_072
        mod += _F32_042
        np.multiply(self.__w_r_em, mod[:, :, np.newaxis], out=self.__w_tmp_rgb)
        water += self.__w_tmp_rgb

        deep_col_2d = self.__w_deep_col_2d
        np.multiply(horizon_col, _F32_008, out=deep_col_2d[0])
        deep_col_2d[0] += _DEEP_AMBIENT_ADD
        np.multiply(crest, _F32_025, out=mod)
        mod += _F32_075
        np.matmul(self.__w_mod_flat, deep_col_2d, out=tmp_f)
        np.maximum(water, self.__w_tmp_rgb, out=water)

        # 5. Shimmering moonpath specular column (contiguous full-width + matmul, reusing moon_dx2!)
        eff_moon = moon_vis * (1.0 - 0.72 * self.__rain_intensity)
        if eff_moon > 0.05:
            c3 = self.__w_c3
            c3[0] = math.cos(now * 3.9)
            c3[1] = math.sin(now * 3.9)
            gw = self.__w_glint
            np.matmul(c3, self.__w_glint_mat, out=self.__w_glint_1d)
            np.maximum(gw, _F32_ZERO, out=gw)
            np.minimum(gw, _F32_ONE, out=gw)
            np.power(gw, _F32_22, out=gw)

            np.multiply(self.__w_inv_spread2, self.__moon_dx2[np.newaxis, :], out=mod)
            np.exp(mod, out=mod)
            mod *= gw
            mod *= self.__w_moon_depth
            mod *= eff_moon

            np.matmul(self.__w_mod_flat, _MOONPATH_COL_2D, out=tmp_f)
            water_flat += tmp_f

        # 6. Subtle shoreline seam at top water row (zero allocations)
        sc = self.__w_shore_c3
        sc[0] = math.cos(now * 2.2)
        sc[1] = math.sin(now * 2.2)
        np.matmul(sc, self.__w_shore_mat, out=self.__w_shore_glint[:, 0])
        shore_col = self.__w_shore_col
        np.multiply(horizon_col, _F32_022, out=shore_col[0])
        shore_col[0] += _SHORE_ADD
        water[0] *= _F32_084
        np.matmul(self.__w_shore_glint, shore_col, out=self.__w_shore_tmp)
        water[0] += self.__w_shore_tmp

    def __render_boat(self):
        b = self.__boat
        if b is None:
            return

        w, h = self.__w, self.__h
        c1d = self.__canvas_1d
        now = self.__time
        bx = b['x']
        by = b['y'] + 0.30 * math.sin(now * 2.4 + b['bob_phase'])
        d = b['dir']
        hull_y = int(round(by))

        # Subtle pale V-wake trailing behind the boat (all 4 points share wy_wake!)
        wy_wake = by + 0.35
        wy0 = math.floor(wy_wake)
        wfy = wy_wake - wy0
        womfy = 1.0 - wfy
        y0_ok = 0 <= wy0 < h
        y1_ok = wfy > 0.01 and 0 <= wy0 + 1 < h
        row0 = wy0 * w
        row1 = (wy0 + 1) * w
        for step in range(1, 5):
            wx = bx - d * (2.5 + step * 1.3)
            fade = (1.0 - step / 5.5) * 0.38
            r, g, bl = 82.0 * fade, 102.0 * fade, 134.0 * fade
            x0 = math.floor(wx)
            fx = wx - x0
            omfx = 1.0 - fx
            x1 = x0 + 1
            if y0_ok:
                if 0 <= x0 < w:
                    wt = omfx * womfy
                    if wt > 0.01:
                        i0 = (row0 + x0) * 3
                        c1d[i0] += r * wt
                        c1d[i0 + 1] += g * wt
                        c1d[i0 + 2] += bl * wt
                if 0 <= x1 < w:
                    wt = fx * womfy
                    if wt > 0.01:
                        i1 = (row0 + x1) * 3
                        c1d[i1] += r * wt
                        c1d[i1 + 1] += g * wt
                        c1d[i1 + 2] += bl * wt
            if y1_ok:
                if 0 <= x0 < w:
                    wt = omfx * wfy
                    if wt > 0.01:
                        i0 = (row1 + x0) * 3
                        c1d[i0] += r * wt
                        c1d[i0 + 1] += g * wt
                        c1d[i0 + 2] += bl * wt
                if 0 <= x1 < w:
                    wt = fx * wfy
                    if wt > 0.01:
                        i1 = (row1 + x1) * 3
                        c1d[i1] += r * wt
                        c1d[i1 + 1] += g * wt
                        c1d[i1 + 2] += bl * wt

        # Crisp dark boat hull silhouette + tiny hooded passenger/cabin
        if self.__horizon_y <= hull_y < h:
            hull_offsets = (-2, -1, 0, 1, 2) if w >= 48 else (-1, 0, 1)
            row_off = hull_y * w
            for ox in hull_offsets:
                px = int(round(bx + ox))
                if 0 <= px < w:
                    i0 = (row_off + px) * 3
                    c1d[i0] = 8.0
                    c1d[i0 + 1] = 10.0
                    c1d[i0 + 2] = 18.0

        cabin_x = int(round(bx - d * 0.6))
        if 0 <= cabin_x < w and self.__horizon_y <= hull_y - 1 < h:
            i0 = ((hull_y - 1) * w + cabin_x) * 3
            c1d[i0] = 14.0
            c1d[i0 + 1] = 16.0
            c1d[i0 + 2] = 28.0

        # Warm glowing orange-gold bow lantern + 3-neighbor halo sharing one sub-pixel grid
        lan_x = bx + d * (2.0 if w >= 48 else 1.2)
        lan_y = by - 0.9
        flicker = 0.88 + 0.12 * math.sin(now * 6.2 + b['bob_phase'])
        cr, cg, cb = 255.0 * flicker, 186.0 * flicker, 72.0 * flicker
        hr, hg, hb = 76.0 * flicker, 44.0 * flicker, 14.0 * flicker

        lx0 = math.floor(lan_x)
        ly0 = math.floor(lan_y)
        fx = lan_x - lx0
        fy = lan_y - ly0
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

        # Row ly0 - 1 (from halo at (lan_x, lan_y - 1))
        py = ly0 - 1
        if 0 <= py < h:
            ro = py * w
            if w00 and 0 <= lx0 < w:
                i0 = (ro + lx0) * 3
                c1d[i0] += hr * w00; c1d[i0 + 1] += hg * w00; c1d[i0 + 2] += hb * w00
            if w10 and 0 <= lx0 + 1 < w:
                i0 = (ro + lx0 + 1) * 3
                c1d[i0] += hr * w10; c1d[i0 + 1] += hg * w10; c1d[i0 + 2] += hb * w10

        # Row ly0
        if 0 <= ly0 < h:
            ro = ly0 * w
            if w00 and 0 <= lx0 - 1 < w:
                i0 = (ro + lx0 - 1) * 3
                c1d[i0] += hr * w00; c1d[i0 + 1] += hg * w00; c1d[i0 + 2] += hb * w00
            if 0 <= lx0 < w:
                hw = w10 + w01
                i0 = (ro + lx0) * 3
                c1d[i0] += cr * w00 + hr * hw
                c1d[i0 + 1] += cg * w00 + hg * hw
                c1d[i0 + 2] += cb * w00 + hb * hw
            if 0 <= lx0 + 1 < w:
                hw = w00 + w11
                i0 = (ro + lx0 + 1) * 3
                c1d[i0] += cr * w10 + hr * hw
                c1d[i0 + 1] += cg * w10 + hg * hw
                c1d[i0 + 2] += cb * w10 + hb * hw
            if w10 and 0 <= lx0 + 2 < w:
                i0 = (ro + lx0 + 2) * 3
                c1d[i0] += hr * w10; c1d[i0 + 1] += hg * w10; c1d[i0 + 2] += hb * w10

        # Row ly0 + 1
        py = ly0 + 1
        if 0 <= py < h and (w01 or w11):
            ro = py * w
            if w01 and 0 <= lx0 - 1 < w:
                i0 = (ro + lx0 - 1) * 3
                c1d[i0] += hr * w01; c1d[i0 + 1] += hg * w01; c1d[i0 + 2] += hb * w01
            if 0 <= lx0 < w:
                i0 = (ro + lx0) * 3
                c1d[i0] += cr * w01 + hr * w11
                c1d[i0 + 1] += cg * w01 + hg * w11
                c1d[i0 + 2] += cb * w01 + hb * w11
            if 0 <= lx0 + 1 < w:
                i0 = (ro + lx0 + 1) * 3
                c1d[i0] += cr * w11 + hr * w01
                c1d[i0 + 1] += cg * w11 + hg * w01
                c1d[i0 + 2] += cb * w11 + hb * w01
            if w11 and 0 <= lx0 + 2 < w:
                i0 = (ro + lx0 + 2) * 3
                c1d[i0] += hr * w11; c1d[i0 + 1] += hg * w11; c1d[i0 + 2] += hb * w11

        for r_row in range(1, 5):
            ry = hull_y + r_row
            if ry >= h:
                break
            rip = 0.72 * math.sin(now * 5.0 + r_row * 2.1)
            atten = (1.0 - r_row * 0.20) * (0.72 + 0.28 * math.sin(now * 6.5 + r_row * 1.7)) * flicker
            self.__add_subpixel_row(lan_x + rip, ry, 235.0 * atten, 138.0 * atten, 40.0 * atten)

    def __render_rain_and_splashes(self):
        if self.__rain_intensity <= 0.01 and not self.__splashes:
            return
        h = self.__h
        rain_scale = self.__rain_intensity * 0.65
        for drop in self.__raindrops:
            a = drop['alpha'] * rain_scale
            r, g, b = 135.0 * a, 165.0 * a, 205.0 * a
            dx, dy = drop['x'], drop['y']
            self.__add_subpixel(dx, dy, (r, g, b), max_y=h)
            self.__add_subpixel(dx + 0.3, dy - 1.0, (r * 0.5, g * 0.5, b * 0.5), max_y=h)

        for sp in self.__splashes:
            u = sp['age'] / sp['max_age']
            radius = 0.4 + u * 1.8
            fade = (1.0 - u) * 0.65
            col = (140.0 * fade, 175.0 * fade, 215.0 * fade)
            sx, sy = sp['x'], sp['y']
            self.__add_subpixel(sx - radius, sy, col, max_y=h)
            self.__add_subpixel(sx + radius, sy, col, max_y=h)

    def __render_fireflies(self, star_vis: float):
        vis = (0.35 + 0.65 * star_vis) * max(0.0, 1.0 - self.__rain_intensity * 1.4)
        if vis <= 0.05:
            return
        now = self.__time
        h = self.__h
        v_scale = vis * 0.85
        for ff in self.__fireflies:
            s = math.sin(now * ff['speed'] + ff['phase'])
            if s <= 0.0:
                continue
            pulse = s ** 2.4
            if pulse < 0.04:
                continue
            v = pulse * v_scale
            self.__add_subpixel(ff['x'], ff['y'], (_FF_RGB_R * v, _FF_RGB_G * v, _FF_RGB_B * v), max_y=h)

    # ------------------------------------------------------------------
    # SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

    def __blit_col_scalar(self, x: float, y: int, r: float, g: float, b: float, clip_end: int):
        """Fast allocation-free single-column sub-pixel alpha=1.0 blit (used for 32x16 loco)."""
        if y < 0 or y >= self.__horizon_y:
            return
        x0 = math.floor(x)
        w1 = x - x0
        w0 = 1.0 - w1
        c1d = self.__canvas_1d
        row_off = y * self.__w
        if 0 <= x0 < clip_end:
            i0 = (row_off + x0) * 3
            c1d[i0] = c1d[i0] * w1 + r * w0
            c1d[i0 + 1] = c1d[i0 + 1] * w1 + g * w0
            c1d[i0 + 2] = c1d[i0 + 2] * w1 + b * w0
        x1 = x0 + 1
        if 0 <= x1 < clip_end:
            i1 = (row_off + x1) * 3
            c1d[i1] = c1d[i1] * w0 + r * w1
            c1d[i1 + 1] = c1d[i1 + 1] * w0 + g * w1
            c1d[i1 + 2] = c1d[i1 + 2] * w0 + b * w1

    def __add_subpixel_row(self, x: float, y: int, r: float, g: float, b: float):
        """Fast 1D horizontal-only sub-pixel additive blend for integer rows."""
        x0 = math.floor(x)
        fx = x - x0
        omfx = 1.0 - fx
        w = self.__w
        c1d = self.__canvas_1d
        row_off = y * w
        if 0 <= x0 < w and omfx > 0.01:
            i0 = (row_off + x0) * 3
            c1d[i0] += r * omfx
            c1d[i0 + 1] += g * omfx
            c1d[i0 + 2] += b * omfx
        x1 = x0 + 1
        if 0 <= x1 < w and fx > 0.01:
            i1 = (row_off + x1) * 3
            c1d[i1] += r * fx
            c1d[i1 + 1] += g * fx
            c1d[i1 + 2] += b * fx

    def __add_subpixel(self, x: float, y: float, rgb: tuple[float, float, float], max_y: int):
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        omfx = 1.0 - fx
        omfy = 1.0 - fy
        r, g, b = rgb
        w = self.__w
        c1d = self.__canvas_1d

        if 0 <= y0 < max_y:
            row0 = y0 * w
            if 0 <= x0 < w:
                wt = omfx * omfy
                if wt > 0.01:
                    i0 = (row0 + x0) * 3
                    c1d[i0] += r * wt
                    c1d[i0 + 1] += g * wt
                    c1d[i0 + 2] += b * wt
            x1 = x0 + 1
            if 0 <= x1 < w:
                wt = fx * omfy
                if wt > 0.01:
                    i1 = (row0 + x1) * 3
                    c1d[i1] += r * wt
                    c1d[i1 + 1] += g * wt
                    c1d[i1 + 2] += b * wt

        if fy > 0.01:
            y1 = y0 + 1
            if 0 <= y1 < max_y:
                row1 = y1 * w
                if 0 <= x0 < w:
                    wt = omfx * fy
                    if wt > 0.01:
                        i0 = (row1 + x0) * 3
                        c1d[i0] += r * wt
                        c1d[i0 + 1] += g * wt
                        c1d[i0 + 2] += b * wt
                x1 = x0 + 1
                if 0 <= x1 < w:
                    wt = fx * fy
                    if wt > 0.01:
                        i1 = (row1 + x1) * 3
                        c1d[i1] += r * wt
                        c1d[i1 + 1] += g * wt
                        c1d[i1 + 2] += b * wt

    @classmethod
    def get_id(cls) -> str:
        return 'night_train'

    @classmethod
    def get_name(cls) -> str:
        return 'Night Train'

    @classmethod
    def get_description(cls) -> str:
        return 'Glowing train crossing a moonlit sea viaduct'
