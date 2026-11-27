import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver

_F32 = np.float32
_ZERO = _F32(0.0)
_ONE = _F32(1.0)
_C255 = _F32(255.0)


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


def _shifted_f32(
    rgb: tuple[float, float, float],
    hue_shift: float,
    sat_scale: float = 1.0,
    val_scale: float = 1.0,
) -> np.ndarray:
    return np.array(_shift_rgb_hue(rgb, hue_shift, sat_scale, val_scale), dtype=_F32)


class DeepDive(Screensaver):
    """
    Abyssal Dive — a bright-yellow retro pixel bathysphere descending endlessly
    through changing ocean depths.

    The camera descends continuously with an agile submersible whose sweeping
    twin searchlights actively illuminate dark canyon walls, sunken shipwrecks,
    lurking anglerfish, crystal caverns, and ancient Atlantean ruins. After the
    first complete descent through 7 handcrafted ocean realms, it plunges through
    a glowing abyssal rift into procedurally mutated ocean realms forever.
    """

    _BASE_REALMS: list[dict[str, Any]] = [
        {
            'kind': 'coral',
            'water_top': (16, 168, 206),
            'water_bot': (8, 84, 146),
            'wall_ambient': (26, 54, 78),
            'wall_albedo': (120, 142, 138),
            'darkness': 0.14,
            'wall_width': 0.15,
            'current': 0.75,
        },
        {
            'kind': 'kelp_wreck',
            'water_top': (6, 68, 82),
            'water_bot': (3, 30, 44),
            'wall_ambient': (10, 26, 30),
            'wall_albedo': (76, 108, 86),
            'darkness': 0.52,
            'wall_width': 0.13,
            'current': 0.90,
        },
        {
            'kind': 'twilight',
            'water_top': (6, 22, 62),
            'water_bot': (2, 7, 26),
            'wall_ambient': (5, 10, 24),
            'wall_albedo': (52, 74, 118),
            'darkness': 0.80,
            'wall_width': 0.11,
            'current': 0.50,
        },
        {
            'kind': 'jellyfish',
            'water_top': (2, 5, 18),
            'water_bot': (1, 2, 10),
            'wall_ambient': (3, 5, 14),
            'wall_albedo': (48, 62, 102),
            'darkness': 0.94,
            'wall_width': 0.09,
            'current': 0.35,
        },
        {
            'kind': 'trench',
            'water_top': (2, 2, 6),
            'water_bot': (10, 4, 5),
            'wall_ambient': (9, 7, 10),
            'wall_albedo': (118, 72, 54),
            'darkness': 0.98,
            'wall_width': 0.21,
            'current': 0.65,
        },
        {
            'kind': 'crystal',
            'water_top': (3, 14, 28),
            'water_bot': (10, 8, 34),
            'wall_ambient': (12, 18, 36),
            'wall_albedo': (94, 152, 198),
            'darkness': 0.86,
            'wall_width': 0.17,
            'current': 0.40,
        },
        {
            'kind': 'ruins',
            'water_top': (2, 11, 20),
            'water_bot': (2, 6, 16),
            'wall_ambient': (10, 16, 22),
            'wall_albedo': (138, 142, 128),
            'darkness': 0.90,
            'wall_width': 0.14,
            'current': 0.30,
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__hw = h * w
        self.__sx = w / 64.0
        self.__sy = h / 32.0

        tick_sleep = self.get_tick_sleep()
        self.__dt = tick_sleep if tick_sleep and tick_sleep > 0 else 0.033
        self.__time = 0.0

        raw_speed = Config.get('screensavers.configs.deep_dive.dive_speed', 1.0)
        speed_mult = max(0.25, float(1.0 if raw_speed is None else raw_speed))
        raw_dur = Config.get('screensavers.configs.deep_dive.zone_duration', 15.0)
        zone_duration = max(5.0, float(15.0 if raw_dur is None else raw_dur))

        # World depth units per second (scales proportionally with display height)
        self.__dive_speed = 3.8 * speed_mult * self.__sy
        self.__zone_h = self.__dive_speed * zone_duration
        self.__inv_zone_h = 1.0 / self.__zone_h
        self.__single_boundary_safe = (float(h - 1) * self.__inv_zone_h) < 0.72

        # Start just above the shimmering ocean surface so at t=0 the waves & sunlit
        # coral reef are immediately visible, and by tick 60 (~2s warm-up) the
        # bathysphere is diving through vivid sunlit coral shallows!
        self.__cam_depth = -4.0 * self.__sy

        # Bathysphere navigation parameters
        self.__sub_p1 = random.uniform(0.0, 2.0 * math.pi)
        self.__sub_p2 = random.uniform(0.0, 2.0 * math.pi)
        self.__sub_x = w * 0.5
        self.__sub_y = h * 0.34
        self.__sub_facing = 1
        self.__sub_beam_dir = 1.0  # smooth horizontal beam aim for seamless turns
        self.__prop_phase = 0.0
        self.__bubble_accum = 0.0

        # Precomputed float32 coordinate grids & reusable in-place buffers
        # __canvas_buf has +1 sentinel slot at index hw so OOB subpixel writes are branchless!
        self.__rows_f = np.arange(h, dtype=_F32)
        self.__cols_f = np.arange(w, dtype=_F32)
        self.__rows_i = np.arange(h, dtype=np.intp)
        self.__cols_i = np.arange(w, dtype=np.intp)
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(_F32)
        self.__y_frac_1d = np.linspace(0.0, 1.0, h, dtype=_F32)
        self.__y_frac = self.__y_frac_1d[:, np.newaxis]

        self.__canvas_buf = np.zeros((self.__hw + 1, 3), dtype=_F32)
        self.__canvas_flat = self.__canvas_buf[: self.__hw]
        self.__canvas = self.__canvas_flat.reshape(h, w, 3)
        self.__albedo = np.zeros((h, w, 3), dtype=_F32)
        self.__albedo_flat = self.__albedo.reshape(-1, 3)
        self.__solid_mask = np.zeros((h, w), dtype=_F32)
        self.__solid_flat = self.__solid_mask.reshape(-1)
        self.__beam_field = np.zeros((h, w), dtype=_F32)
        self.__beam_bbox: tuple[int, int, int, int] = (0, h, 0, w)
        self.__wall_left = np.zeros(h, dtype=_F32)
        self.__wall_right = np.full(h, float(w - 1), dtype=_F32)

        # Deferred pre-bathysphere additive subpixel batch lists (merged into 1 splat per tick!)
        self.__sp_xs: list[np.ndarray] = []
        self.__sp_ys: list[np.ndarray] = []
        self.__sp_rgbs: list[np.ndarray] = []
        self.__sp_exact = False

        # Reusable scratch buffers (zero per-frame large allocations)
        self.__tmp2d_a = np.empty((h, w), dtype=_F32)
        self.__tmp2d_b = np.empty((h, w), dtype=_F32)
        self.__tmp3d = np.empty((h, w, 3), dtype=_F32)
        self.__row_rgb = np.empty((h, 3), dtype=_F32)

        # Precomputed static water/caustic/wall/shimmer/searchlight lookup arrays
        sky_top = np.array([78.0, 186.0, 242.0], dtype=_F32)
        sky_hor = np.array([255.0, 224.0, 158.0], dtype=_F32)
        sky_f = np.minimum(_ONE, np.maximum(_ZERO, self.__rows_f / _F32(max(1.0, float(h) * 0.35))))[:, np.newaxis]
        self.__sky_rgb = (sky_top * (_ONE - sky_f) + sky_hor * sky_f).astype(_F32)
        self.__foam_rgb = np.array([185.0, 248.0, 255.0], dtype=_F32)

        ray_u = self.__gx * _F32(0.21) - self.__gy * _F32(0.14)
        self.__ray_u_165 = (ray_u * _F32(1.65)).astype(_F32)
        self.__ray_u_315 = (ray_u * _F32(3.15) + _F32(1.2)).astype(_F32)
        self.__vert_fade_1d = np.minimum(_ONE, np.maximum(_ZERO, _F32(1.15) - self.__y_frac_1d * _F32(0.92))).astype(_F32)
        self.__y_frac_pow25 = (self.__y_frac_1d ** _F32(2.5)).astype(_F32)
        self.__gx_014 = (self.__cols_f * _F32(0.14)).astype(_F32)
        self.__gx_032 = (self.__cols_f * _F32(0.32)).astype(_F32)
        self.__gx_046 = (self.__cols_f * _F32(0.46)).astype(_F32)
        inv_w = _F32(1.0 / max(1.0, float(w)))
        self.__nx_65 = (self.__cols_f * inv_w * _F32(6.5)).astype(_F32)
        self.__nx_45 = (self.__cols_f * inv_w * _F32(4.5)).astype(_F32)
        self.__cols_024 = (self.__cols_f * _F32(0.24)).astype(_F32)
        self.__cols_045 = (self.__cols_f * _F32(0.45)).astype(_F32)
        self.__cols_065 = (self.__cols_f * _F32(0.65)).astype(_F32)
        self.__rows_014 = (self.__rows_f * _F32(0.14)).astype(_F32)

        # Stacked 1-sin-7 canyon wall contour + strata wave matrix!
        half_pi = math.pi * 0.5
        self.__wall_k7 = np.array([0.14, 0.37, 0.71, 0.13, 0.33, 0.67, 0.18], dtype=_F32)[:, np.newaxis]
        self.__wall_p7 = np.array([0.4, 1.9, half_pi, 2.5, 0.7, 1.1 + half_pi, 0.0], dtype=_F32)[:, np.newaxis]
        sx_f = float(self.__sx)
        self.__wall_amp_lr = np.array([
            [2.6 * sx_f, 1.4 * sx_f, 0.7 * sx_f, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.6 * sx_f, 1.4 * sx_f, 0.7 * sx_f],
        ], dtype=_F32)
        min_center_gap = max(14.0, w * 0.44)
        self.__wall_left_cap = _F32(w * 0.5 - min_center_gap * 0.5)
        self.__wall_right_cap = _F32(w * 0.5 + min_center_gap * 0.5)

        # Stacked 2-beam searchlight constants + 2x3 scatter matmul matrix
        beam_range = max(14.0, w * 0.58)
        self.__beam_c0 = np.array([0.86, 0.80], dtype=_F32)[:, np.newaxis, np.newaxis]
        self.__beam_c1 = np.array([0.21, 0.19], dtype=_F32)[:, np.newaxis, np.newaxis]
        self.__beam_kk = np.array([-1.75, -1.85], dtype=_F32)[:, np.newaxis, np.newaxis]
        self.__beam_ir = np.array([-1.0 / beam_range, -1.0 / (beam_range * 0.86)], dtype=_F32)[:, np.newaxis, np.newaxis]
        self.__beam_lx = np.empty((2, 1), dtype=_F32)
        self.__beam_ly = np.empty((2, 1), dtype=_F32)
        self.__beam_bx = np.empty((2, 1), dtype=_F32)
        self.__beam_by = np.empty((2, 1), dtype=_F32)
        self.__beam_scatter_mat = np.array([
            [86.0, 210.0, 240.0],
            [252.0 - 86.0, 240.0 - 210.0, 178.0 - 240.0],
        ], dtype=_F32)

        # Constant RGB vectors (float32)
        self.__brass_alb = np.array([250.0, 206.0, 96.0], dtype=_F32)
        self.__porthole_amb = np.array([4.0, 10.0, 16.0], dtype=_F32)
        self.__sail_alb_base = np.array([148.0, 146.0, 126.0], dtype=_F32)
        self.__vent_chim_alb = np.array([144.0, 92.0, 60.0], dtype=_F32)
        self.__vent_smoke_alb = np.array([116.0, 96.0, 84.0], dtype=_F32)
        self.__vent_throat_side_mul = np.array([0.55, 0.40, 0.25], dtype=_F32)
        self.__angler_body_amb = np.array([8.0, 5.0, 10.0], dtype=_F32)
        self.__angler_teeth_alb = np.array([248.0, 242.0, 224.0], dtype=_F32)
        self.__rift_border_col = np.array([16.0, 12.0, 26.0], dtype=_F32)
        self.__rift_oy_4 = np.array([-2.0, -1.0, 1.0, 2.0], dtype=_F32)[:, np.newaxis]
        self.__mote_default_col = np.array([180.0, 200.0, 215.0], dtype=_F32)
        self.__mote_beam_col = np.array([245.0 * 0.65, 248.0 * 0.65, 220.0 * 0.65], dtype=_F32)
        self.__crys_tip_col = np.array([240.0, 252.0, 255.0], dtype=_F32)

        # Infinite procedural realm cache (strictly O(1) bounded)
        self.__realm_cache: dict[int, dict[str, Any]] = {}
        self.__epoch_orders: dict[int, list[int]] = {}
        self.__epoch_seeds: dict[int, int] = {}

        # Rolling bubble stream emitted by the bathysphere propeller
        self.__bubbles: list[dict[str, Any]] = []
        self.__max_bubbles = 18 if w >= 48 else 10

        # Ambient drifting marine snow / bioluminescent spores / sun-motes (SoA)
        n_motes = 24 if w >= 48 else 12
        self.__mote_x = np.empty(n_motes, dtype=_F32)
        self.__mote_y = np.empty(n_motes, dtype=_F32)
        self.__mote_vx = np.empty(n_motes, dtype=_F32)
        self.__mote_vy = np.empty(n_motes, dtype=_F32)
        self.__mote_depth_p = np.empty(n_motes, dtype=_F32)
        self.__mote_phase = np.empty(n_motes, dtype=_F32)
        self.__mote_speed = np.empty(n_motes, dtype=_F32)
        self.__mote_hue = np.empty(n_motes, dtype=_F32)
        for i in range(n_motes):
            self.__mote_x[i] = random.uniform(0.0, float(w))
            self.__mote_y[i] = random.uniform(0.0, float(h))
            self.__mote_vx[i] = random.uniform(-1.6, 1.6)
            self.__mote_vy[i] = random.uniform(-2.6, -0.5)
            self.__mote_depth_p[i] = random.uniform(0.35, 1.05)
            self.__mote_phase[i] = random.uniform(0.0, 2.0 * math.pi)
            self.__mote_speed[i] = random.uniform(1.8, 4.6)
            self.__mote_hue[i] = random.random()
            _ = random.random() < 0.45  # preserve exact RNG sequence
        self.__mote_hue_lt50 = self.__mote_hue < _F32(0.5)
        self.__mote_hue_lt55 = self.__mote_hue < _F32(0.55)

        # Schools of tropical fish & silver lanternfish (SoA)
        n_fish = 14 if w >= 48 else 6
        self.__n_fish = n_fish
        self.__tropical_palette: list[tuple[float, float, float]] = [
            (255.0, 224.0, 48.0),
            (255.0, 114.0, 58.0),
            (58.0, 226.0, 255.0),
            (255.0, 92.0, 168.0),
            (114.0, 255.0, 134.0),
        ]
        self.__fish_x = np.empty(n_fish, dtype=_F32)
        self.__fish_y = np.empty(n_fish, dtype=_F32)
        self.__fish_dir = np.empty(n_fish, dtype=_F32)
        self.__fish_spd = np.empty(n_fish, dtype=_F32)
        self.__fish_phase = np.empty(n_fish, dtype=_F32)
        self.__fish_col_idx = np.empty(n_fish, dtype=np.intp)
        self.__fish_big = np.empty(n_fish, dtype=np.bool_)
        for i in range(n_fish):
            school_id = i % 2
            school_dir = 1.0 if school_id == 0 else -1.0
            base_x = w * (0.24 if school_id == 0 else 0.76) + ((i // 2) * 3.8 - 10.0) * self.__sx
            base_y = h * (0.48 if school_id == 0 else 0.72) + (((i // 2) % 3) - 1) * (2.6 * self.__sy)
            self.__fish_x[i] = base_x % float(w)
            self.__fish_y[i] = max(h * 0.18, min(h * 0.90, base_y))
            self.__fish_dir[i] = school_dir
            self.__fish_spd[i] = (6.8 if school_id == 0 else 5.6) * self.__sx + random.uniform(-0.4, 0.4)
            self.__fish_phase[i] = i * 0.55 + random.uniform(-0.3, 0.3)
            self.__fish_col_idx[i] = i % len(self.__tropical_palette)
            self.__fish_big[i] = (i % 3 == 0) and (w >= 48)

        # Gliding manta ray (Twilight zone hero creature)
        self.__manta: dict[str, Any] = {
            'x': w * 0.36,
            'y': h * 0.68,
            'dir': 1.0,
            'spd': 4.8 * self.__sx,
            'phase': random.uniform(0.0, 2.0 * math.pi),
        }

        # Bioluminescent jellyfish pool (SoA arrays for zero per-frame list comprehensions!)
        self.__jelly_palettes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
            ((36.0, 246.0, 255.0), (110.0, 178.0, 255.0)),
            ((255.0, 58.0, 214.0), (192.0, 76.0, 255.0)),
            ((168.0, 84.0, 255.0), (64.0, 232.0, 255.0)),
            ((54.0, 255.0, 198.0), (38.0, 192.0, 255.0)),
            ((255.0, 108.0, 176.0), (255.0, 188.0, 86.0)),
        ]
        n_jellies = 8 if w >= 48 else 4
        self.__n_jellies = n_jellies
        self.__j_x = np.empty(n_jellies, dtype=_F32)
        self.__j_y = np.empty(n_jellies, dtype=_F32)
        self.__j_size = np.empty(n_jellies, dtype=np.int8)
        self.__j_pulse_p = np.empty(n_jellies, dtype=_F32)
        self.__j_pulse_spd = np.empty(n_jellies, dtype=_F32)
        self.__j_drift_p = np.empty(n_jellies, dtype=_F32)
        self.__j_up_spd = np.empty(n_jellies, dtype=_F32)
        self.__j_pal_idx = np.empty(n_jellies, dtype=np.intp)
        for i in range(n_jellies):
            self.__j_x[i] = (w * (0.14 + 0.72 * ((i + 0.5) / n_jellies))) + random.uniform(-2.5, 2.5)
            self.__j_y[i] = (h * ((i + 0.3) / n_jellies)) % float(h)
            self.__j_size[i] = 2 if (i < 4 and w >= 48) else 1
            self.__j_pulse_p[i] = i * 1.15
            self.__j_pulse_spd[i] = random.uniform(2.2, 3.0)
            self.__j_drift_p[i] = random.uniform(0.0, 2.0 * math.pi)
            self.__j_up_spd[i] = random.uniform(1.8, 3.2) * self.__sy
            self.__j_pal_idx[i] = i % len(self.__jelly_palettes)
        self.__j_idx_by_sz: dict[int, np.ndarray] = {
            2: np.flatnonzero(self.__j_size == 2),
            1: np.flatnonzero(self.__j_size == 1),
        }

        # Hadal trench anglerfish pool (SoA)
        n_anglers = 3 if w >= 48 else 2
        self.__n_anglers = n_anglers
        self.__ang_x = np.empty(n_anglers, dtype=_F32)
        self.__ang_y = np.empty(n_anglers, dtype=_F32)
        self.__ang_dir = np.empty(n_anglers, dtype=_F32)
        self.__ang_spd = np.empty(n_anglers, dtype=_F32)
        self.__ang_phase = np.empty(n_anglers, dtype=_F32)
        self.__ang_lure_idx = np.empty(n_anglers, dtype=np.intp)
        for i in range(n_anglers):
            side = -1.0 if (i % 2 == 0) else 1.0
            self.__ang_x[i] = w * (0.30 if side < 0 else 0.70)
            self.__ang_y[i] = h * (0.54 + 0.20 * (i % 2))
            self.__ang_dir[i] = -side
            self.__ang_spd[i] = random.uniform(1.6, 2.6) * self.__sx
            self.__ang_phase[i] = random.uniform(0.0, 2.0 * math.pi)
            self.__ang_lure_idx[i] = i % 2

        # Hydrothermal black-smoker vent smoke & glowing ember particles (fixed pool)
        n_vp = 28 if w >= 48 else 12
        self.__vp_side = np.empty(n_vp, dtype=np.int8)
        self.__vp_age = np.empty(n_vp, dtype=_F32)
        self.__vp_life = np.empty(n_vp, dtype=_F32)
        self.__vp_ember = np.empty(n_vp, dtype=np.bool_)
        self.__vp_seed = np.empty(n_vp, dtype=_F32)
        self.__vp_drift = np.empty(n_vp, dtype=_F32)
        for i in range(n_vp):
            self.__vp_side[i] = -1 if (i % 2 == 0) else 1
            self.__vp_age[i] = random.random()
            self.__vp_life[i] = random.uniform(1.1, 2.1)
            self.__vp_ember[i] = (i % 3 == 0)
            self.__vp_seed[i] = random.uniform(0.0, 10.0)
            self.__vp_drift[i] = random.uniform(-1.5, 1.5)
        self.__vp_smoke_l = np.flatnonzero((~self.__vp_ember) & (self.__vp_side == -1))
        self.__vp_smoke_r = np.flatnonzero((~self.__vp_ember) & (self.__vp_side == 1))
        self.__vp_ember_l = np.flatnonzero(self.__vp_ember & (self.__vp_side == -1))
        self.__vp_ember_r = np.flatnonzero(self.__vp_ember & (self.__vp_side == 1))

        # Subterranean crystal sea luminous sea-dragons / ribbon eels (SoA)
        n_eels = 2 if w >= 48 else 1
        self.__n_eels = n_eels
        self.__eel_x = np.array([w * (0.34 if i == 0 else 0.68) for i in range(n_eels)], dtype=_F32)
        self.__eel_y = np.array([h * (0.58 if i == 0 else 0.78) for i in range(n_eels)], dtype=_F32)
        self.__eel_dir = np.array([1.0 if i == 0 else -1.0 for i in range(n_eels)], dtype=_F32)
        self.__eel_spd = np.array([(5.2 if i == 0 else 4.2) * self.__sx for i in range(n_eels)], dtype=_F32)
        self.__eel_phase = np.array([i * 2.1 for i in range(n_eels)], dtype=_F32)
        self.__eel_col_idx = np.arange(n_eels, dtype=np.intp)

        self.__init_templates()

    def __init_templates(self):
        w, h = self.__w, self.__h
        sx, sy = self.__sx, self.__sy

        # 1. Kelp frond arrays split into non-overlapping FG and BG layers
        frond_xs = [0.08, 0.16, 0.23, 0.77, 0.84, 0.92] if w >= 48 else [0.11, 0.22, 0.78, 0.89]
        n_f = len(frond_xs)
        self.__kelp_base_x = np.array([w * xf for xf in frond_xs], dtype=_F32)[:, np.newaxis]
        is_bg = np.array([(fi % 2 == 1) for fi in range(n_f)], dtype=np.bool_)
        self.__kelp_par = np.where(is_bg, _F32(0.58), _F32(0.92))[:, np.newaxis]
        self.__kelp_fi_17 = (np.arange(n_f, dtype=_F32) * _F32(1.7))[:, np.newaxis]
        self.__kelp_fi_f = np.arange(n_f, dtype=_F32)[:, np.newaxis]
        self.__kelp_fi_i = np.arange(n_f, dtype=np.int32)[:, np.newaxis]
        self.__kelp_fg_idx = np.flatnonzero(~is_bg)
        self.__kelp_bg_idx = np.flatnonzero(is_bg)
        self.__kelp_fg_ys = np.broadcast_to(self.__rows_i[np.newaxis, :], (self.__kelp_fg_idx.size, h)).ravel().copy()
        self.__kelp_bg_ys = np.broadcast_to(self.__rows_i[np.newaxis, :], (self.__kelp_bg_idx.size, h)).ravel().copy()

        # 2. Coral cluster templates
        b_len = 3 if w >= 48 else 2
        self.__coral_stag: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.__coral_brain: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for side in (-1, 1):
            inward = 1.0 if side < 0 else -1.0
            dxs, dys, lits, alps = [], [], [], []
            for k in range(b_len + 1):
                dxs.append(inward * k)
                dys.append(-1 if k >= 2 else 0)
                lits.append(0.78 + 0.22 * (k / max(1, b_len)))
                alps.append(0.95)
                if k >= 1:
                    dxs.append(inward * k)
                    dys.append(1)
                    lits.append(0.72)
                    alps.append(0.88)
            dxs.append(inward * b_len)
            dys.append(-2 if b_len >= 3 else -1)
            lits.append(1.15)
            alps.append(0.95)
            self.__coral_stag[side] = (
                np.array(dxs, dtype=_F32),
                np.array(dys, dtype=np.intp),
                np.array(lits, dtype=_F32),
                np.array(alps, dtype=_F32),
            )

            dxs2, dys2, lits2, alps2 = [], [], [], []
            for ox in range(0, 3 if w >= 48 else 2):
                for oy in (-1, 0, 1):
                    if ox == 2 and abs(oy) == 1:
                        continue
                    dxs2.append(inward * ox)
                    dys2.append(oy)
                    lits2.append(1.08 if oy < 0 else (0.90 if oy == 0 else 0.68))
                    alps2.append(0.92)
            self.__coral_brain[side] = (
                np.array(dxs2, dtype=_F32),
                np.array(dys2, dtype=np.intp),
                np.array(lits2, dtype=_F32),
                np.array(alps2, dtype=_F32),
            )
        self.__seagrass_segs = np.arange(1, 5 if h >= 24 else 3, dtype=_F32)

        # 3. Crystal spire templates: precomputed fidx (with +3 for amethyst) & color index arrays
        self.__spire_templates: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = {}
        for side_idx, side in enumerate((-1, 1)):
            inward = 1.0 if side < 0 else -1.0
            for len_idx in range(3):
                c_len = (6.5 + len_idx * 2.2) * sx
                steps = max(3, int(round(c_len)))
                for c_idx in range(2):
                    tilt = -0.34 if c_idx == 0 else 0.26
                    dxs_s, dys_s, fidx_s = [], [], []
                    for k in range(steps + 1):
                        f = k / max(1.0, float(steps))
                        dx_k = inward * (k * c_len / max(1, steps))
                        dy_k = k * tilt
                        half_t = max(0.4, (1.0 - f) * (2.1 * sy))
                        lim = int(math.ceil(half_t))
                        for oy in range(-lim, lim + 1):
                            if abs(oy) <= half_t + 0.1:
                                dxs_s.append(dx_k)
                                dys_s.append(dy_k + oy)
                                fidx_s.append((0 if oy < 0 else (1 if oy == 0 else 2)) + (3 if c_idx == 1 else 0))
                    n_p = len(dxs_s)
                    self.__spire_templates[(side_idx, len_idx, c_idx)] = (
                        np.array(dxs_s, dtype=_F32),
                        np.array(dys_s, dtype=_F32),
                        np.array(fidx_s, dtype=np.intp),
                        np.full(n_p, c_idx, dtype=np.intp),
                        inward * c_len,
                        steps * tilt,
                    )

        # 4. Shipwreck hull templates
        half_len = int(round(11.0 * sx))
        hull_h = max(3, int(round(6.0 * sy)))
        self.__wreck_templates: dict[int, dict[str, Any]] = {}
        for side in (-1, 1):
            cx = w * (0.76 if side > 0 else 0.24)
            tilt = -0.22 * side
            pxs_w, dys_w, is_deck_w, is_seam_w, is_port_w, amb_sh_w = [], [], [], [], [], []
            port_dy = max(1, hull_h // 2 - 1)
            for dx in range(-half_len, half_len + 1):
                px = int(round(cx + dx))
                if px < 0 or px >= w:
                    continue
                fx = dx / max(1.0, float(half_len))
                bow_taper = 1.0 - max(0.0, (-side * fx)) ** 1.7
                keel_depth = max(1, int(round(hull_h * (0.45 + 0.55 * bow_taper))))
                deck_off = dx * tilt
                for dy in range(0, keel_depth + 1):
                    pxs_w.append(px)
                    dys_w.append(deck_off + dy)
                    is_deck_w.append(dy == 0)
                    is_seam_w.append((dy % 2) == 1)
                    is_port_w.append((dy == port_dy) and (abs(dx) in (2, 5, 8)))
                    amb_sh_w.append(0.85 + 0.15 * (1.0 - dy / max(1, keel_depth)))

            mast_x = cx - side * (2.5 * sx)
            mast_base_off = -side * (2.5 * sx) * tilt
            mast_h = int(round(10.0 * sy))
            m_arr = np.arange(1, mast_h + 1, dtype=_F32)
            mast_px = np.rint(mast_x + m_arr * _F32(-tilt * 0.65)).astype(np.intp)
            mast_dy = (mast_base_off - m_arr).astype(_F32)
            mast_ok = (mast_px >= 0) & (mast_px < w)

            yard_off = mast_base_off - mast_h * 0.68
            yard_cx = int(round(mast_x + mast_h * 0.68 * (-tilt * 0.65)))
            yard_half = max(2, int(round(4.5 * sx)))
            yard_ox = np.arange(-yard_half, yard_half + 1, dtype=np.intp)
            yard_px = yard_cx + yard_ox
            yard_px_ok = yard_px[(yard_px >= 0) & (yard_px < w)]

            shred_pxs, shred_oxs, shred_ys, shred_fracs = [], [], [], []
            for ox in range(-yard_half, yard_half + 1):
                if abs(ox) <= yard_half - 1 and (ox % 2 != 0 or abs(ox) <= 1):
                    shred_len = max(1, int(round((3.2 - abs(ox) * 0.45) * sy)))
                    for sy_off in range(1, shred_len + 1):
                        shred_pxs.append(yard_cx + ox)
                        shred_oxs.append(ox)
                        shred_ys.append(sy_off)
                        shred_fracs.append(sy_off / max(1, shred_len))

            self.__wreck_templates[side] = {
                'px': np.array(pxs_w, dtype=np.intp),
                'dy': np.array(dys_w, dtype=_F32),
                'is_deck': np.array(is_deck_w, dtype=np.bool_),
                'is_seam': np.array(is_seam_w, dtype=np.bool_),
                'is_port': np.array(is_port_w, dtype=np.bool_),
                'amb_sh': np.array(amb_sh_w, dtype=_F32),
                'mast_px': mast_px[mast_ok],
                'mast_dy': mast_dy[mast_ok],
                'yard_off': float(yard_off),
                'yard_px': yard_px_ok,
                'shred_base_x': np.array(shred_pxs, dtype=_F32),
                'shred_ox_09': np.array(shred_oxs, dtype=_F32) * _F32(0.9),
                'shred_dy': np.array(shred_ys, dtype=np.intp),
                'shred_frac': np.array(shred_fracs, dtype=_F32),
            }

        # 5. Hydrothermal vent chimney template
        chim_h = max(3, int(round(5.5 * sy)))
        c_ox, c_dy, c_col = [], [], []
        for dy in range(chim_h):
            half_w = 1 + (dy // 2)
            for ox in range(-half_w, half_w + 1):
                rim = 1.6 if abs(ox) == half_w else 1.0
                c_ox.append(ox)
                c_dy.append(dy)
                c_col.append((24.0 * rim, 16.0 * rim, 18.0 * rim))
        self.__chim_ox = np.array(c_ox, dtype=_F32)
        self.__chim_dy = np.array(c_dy, dtype=_F32)
        self.__chim_amb = np.array(c_col, dtype=_F32)

        # 6. Crystal arch static arrays
        half_span = max(1.0, w * 0.50)
        nx_a = (self.__cols_f - _F32(w * 0.5)) / _F32(half_span)
        arch_curve = (nx_a * nx_a) * _F32(7.2 * sy)
        self.__carch_top_off = (_F32(-3.0 * sy) + arch_curve * _F32(0.35)).astype(_F32)
        self.__carch_bot_off = (_F32(1.2 * sy) + arch_curve).astype(_F32)
        thick = np.maximum(_ZERO, (np.abs(nx_a) - _F32(0.16)) * _F32(6.2 * sy)) + _F32(1.6 * sy)
        thick = np.where(np.abs(nx_a) < _F32(0.18), thick * _F32(0.55), thick)
        self.__carch_bot_clamped_off = np.minimum(self.__carch_bot_off, self.__carch_top_off + thick).astype(_F32)
        self.__carch_is_aq = (self.__cols_i % 3) != 0

        st_x, st_k, st_aq, st_fade = [], [], [], []
        for x in range(0, w, 4):
            if abs(float(nx_a[x])) > 0.20:
                sp_len = 2 + (x % 3)
                is_aq = ((x // 4) % 2 == 0)
                for k in range(1, sp_len + 1):
                    st_x.append(x)
                    st_k.append(k)
                    st_aq.append(is_aq)
                    st_fade.append(1.0 - k * 0.15)
        self.__carch_st_x = np.array(st_x, dtype=np.intp)
        self.__carch_st_k = np.array(st_k, dtype=np.intp)
        self.__carch_st_aq = np.array(st_aq, dtype=np.bool_)
        self.__carch_st_fade = np.array(st_fade, dtype=_F32)[:, np.newaxis]

        # 7. Atlantean ruins archway & column specs
        ax0, ax1 = int(w * 0.14), int(w * 0.86)
        r_xs, r_voff, r_key = [], [], []
        m_xs, m_voff = [], []
        arch_thick = 2 if h >= 24 else 1
        self.__ruins_arch_thick = arch_thick
        for x in range(ax0, ax1):
            nx = (x - w * 0.5) / max(1.0, w * 0.36)
            if abs(nx) <= 1.0:
                voff = (nx * nx) * (6.5 * sy)
                r_xs.append(x)
                r_voff.append(voff)
                r_key.append(abs(x - w // 2) <= 1)
                if x % 5 == 0:
                    m_len = 2 + (x % 3)
                    for my in range(1, m_len + 1):
                        m_xs.append(x)
                        m_voff.append(voff + arch_thick + my - 1)
        self.__ruins_arch_x = np.array(r_xs, dtype=np.intp)
        self.__ruins_arch_voff = np.array(r_voff, dtype=_F32)
        self.__ruins_arch_key = np.array(r_key, dtype=np.bool_)
        self.__ruins_moss_x = np.array(m_xs, dtype=np.intp)
        self.__ruins_moss_voff = np.array(m_voff, dtype=_F32)

        self.__ruins_col_specs = (
            [(0.12, 0.0, 18.0), (0.22, 11.0, 15.0), (0.78, 5.0, 17.0), (0.88, 16.0, 19.0)]
            if w >= 48
            else [(0.15, 0.0, 11.0), (0.85, 6.0, 11.0)]
        )
        self.__ruins_col_hw = 2 if w >= 48 else 1
        self.__ruins_rune_xs = [int(round(w * xf)) for xf in ([0.12, 0.22, 0.78, 0.88] if w >= 48 else [0.15, 0.85])]

        # 8. Abyssal rift static arrays
        nx_r = (self.__cols_f - _F32(w * 0.5)) / _F32(max(1.0, w * 0.5))
        self.__rift_curve = ((nx_r * nx_r) * _F32(5.5 * sy)).astype(_F32)
        self.__rift_x_055 = (self.__cols_f * _F32(0.55)).astype(_F32)
        self.__rift_x_040 = (self.__cols_f * _F32(0.4)).astype(_F32)
        self.__rift_x_025 = (self.__cols_f * _F32(0.25)).astype(_F32)
        self.__rift_band_mask = np.abs(nx_r) > _F32(0.32)
        self.__rift_veil_mask = ~self.__rift_band_mask
        self.__rift_band_x = self.__cols_i[self.__rift_band_mask]
        self.__rift_band_x4 = np.broadcast_to(self.__rift_band_x[np.newaxis, :], (4, self.__rift_band_x.size)).ravel().copy()
        self.__rift_veil_x = self.__cols_f[self.__rift_veil_mask]

        # 9. Manta ray static arrays
        m_span = 7 if w >= 48 else 4
        self.__manta_span = m_span
        self.__manta_wx = np.arange(-m_span, m_span + 1, dtype=_F32)
        self.__manta_fw = np.abs(self.__manta_wx) / _F32(max(1.0, float(m_span)))
        self.__manta_fw2 = (self.__manta_fw * self.__manta_fw * _F32(2.8 * sy)).astype(_F32)
        self.__manta_ybase = (-((_ONE - self.__manta_fw) * _F32(0.7))).astype(_F32)
        m_thick = np.maximum(1, np.rint((_ONE - self.__manta_fw * _F32(0.72)) * _F32(3.2 * sy)).astype(np.intp))
        mw_idx, mw_ty, mw_top = [], [], []
        for i, th in enumerate(m_thick):
            th_i = int(th)
            t0 = (-th_i) // 2
            t1 = th_i // 2 + 1
            for ty in range(t0, t1):
                mw_idx.append(i)
                mw_ty.append(ty)
                mw_top.append(ty == t0)
        self.__manta_w_col = np.array(mw_idx, dtype=np.intp)
        self.__manta_w_ty = np.array(mw_ty, dtype=_F32)
        self.__manta_w_top = np.array(mw_top, dtype=np.bool_)
        self.__manta_tail_len = 7 if w >= 48 else 4
        self.__manta_tk = np.arange(1, self.__manta_tail_len + 1, dtype=_F32)
        self.__manta_tail_alpha = np.maximum(_F32(0.25), _F32(0.90) - self.__manta_tk * _F32(0.09)).astype(_F32)

        # 10. Anglerfish body templates
        bw = 3 if w >= 48 else 2
        bh = 2 if h >= 24 else 1
        self.__angler_bw = bw
        self.__angler_bh = bh
        self.__angler_masks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for d in (-1, 1):
            body_m = np.zeros((2 * bh + 1, 2 * bw + 1), dtype=np.bool_)
            tooth_m = np.zeros((2 * bh + 1, 2 * bw + 1), dtype=np.bool_)
            for oy in range(-bh, bh + 1):
                for ox in range(-bw, bw + 1):
                    if (ox * ox) / max(1.0, float(bw * bw)) + (oy * oy) / max(1.0, float((bh + 0.3) ** 2)) > 1.15:
                        continue
                    if ox == bw and oy == 0:
                        continue
                    gx_i = ox * d + bw
                    gy_i = oy + bh
                    body_m[gy_i, gx_i] = True
                    if ox >= bw - 1 and abs(oy) == 1:
                        tooth_m[gy_i, gx_i] = True
            self.__angler_masks[d] = (body_m, tooth_m)

        # 11. Jellyfish halo, dome & tentacle templates
        self.__jelly_tpl: dict[int, dict[str, Any]] = {}
        for sz in (1, 2):
            rad_x = 4 if sz == 2 else 2
            rad_y = 3 if sz == 2 else 2
            oy_g, ox_g = np.mgrid[-rad_y : rad_y + 1, -rad_x : rad_x + 1].astype(_F32)

            bx_lim = 2 if sz == 2 else 1
            by_lim = 2 if sz == 2 else 1
            dh, dw = by_lim + 1, 2 * bx_lim + 1
            d_mask = np.ones((dh, dw), dtype=np.bool_)
            d_mask[0, 0] = False
            d_mask[0, dw - 1] = False
            d_scale = np.full((dh, dw), 0.94, dtype=_F32)
            for ox in range(-bx_lim, bx_lim + 1):
                d_scale[by_lim, ox + bx_lim] = 1.05 if (ox % 2 == 0) else 0.78

            t_offsets = np.array((-1.6, -0.55, 0.55, 1.6) if sz == 2 else (-0.85, 0.0, 0.85), dtype=_F32)[:, np.newaxis]
            t_len = 7 if sz == 2 else 5
            t_segs = np.arange(1, t_len + 1, dtype=_F32)[np.newaxis, :]
            t_amp = (_F32(0.35) + t_segs * _F32(0.16)).astype(_F32)
            t_ti_ph = (np.arange(len(t_offsets), dtype=_F32)[:, np.newaxis] * _F32(1.15) - t_segs * _F32(0.78)).astype(_F32)
            t_dy = np.broadcast_to(t_segs * _F32(0.92), (len(t_offsets), t_len)).copy()
            t_fade = np.broadcast_to(((_ONE - t_segs / _F32(t_len + 2.4)) ** _F32(0.85)) * _F32(0.95), (len(t_offsets), t_len)).copy()

            self.__jelly_tpl[sz] = {
                'rad_x': rad_x,
                'rad_y': rad_y,
                'ox_sq': (ox_g * ox_g).astype(_F32),
                'oy_p06_sq': ((oy_g + _F32(0.6)) ** 2).astype(_F32),
                'bx_lim': bx_lim,
                'by_lim': by_lim,
                'd_mask': d_mask,
                'd_scale': d_scale,
                't_offsets': t_offsets,
                't_amp': t_amp,
                't_ti_ph': t_ti_ph,
                't_dy': t_dy,
                't_fade': t_fade,
            }

        # 12. Crystal sea-dragon / eel static arrays
        eel_segs = 13 if w >= 48 else 7
        self.__eel_s = np.arange(eel_segs, dtype=_F32)
        eel_f = self.__eel_s / _F32(max(1, eel_segs - 1))
        self.__eel_bright = (_ONE - eel_f * _F32(0.52)).astype(_F32)
        self.__eel_dorsal_idx = np.flatnonzero((np.arange(eel_segs) % 2 == 1) & (eel_f < _F32(0.82)))

        # 13. Hero Bathysphere prebuilt sprite templates
        c_top_hi = np.array((255.0, 238.0, 82.0), dtype=_F32)
        c_yellow = np.array((252.0, 206.0, 32.0), dtype=_F32)
        c_ochre = np.array((204.0, 134.0, 16.0), dtype=_F32)
        c_red = np.array((236.0, 44.0, 44.0), dtype=_F32)
        c_skid = np.array((42.0, 50.0, 64.0), dtype=_F32)
        c_glass_c = np.array((98.0, 248.0, 255.0), dtype=_F32)
        c_glass_w = np.array((255.0, 218.0, 108.0), dtype=_F32)
        c_lamp = np.array((255.0, 252.0, 218.0), dtype=_F32)
        c_prop_hi = np.array((214.0, 232.0, 245.0), dtype=_F32)
        c_prop_lo = np.array((118.0, 142.0, 162.0), dtype=_F32)
        c_shadow = np.array((4.0, 12.0, 22.0), dtype=_F32)

        self.__sub_c_strobe = np.array((255.0, 96.0, 62.0), dtype=_F32)
        self.__sub_c_prop_hi = c_prop_hi
        self.__sub_c_prop_lo = c_prop_lo
        self.__sub_shadow_add = (c_shadow * _F32(0.38)).astype(_F32)
        self.__sub_glow1 = np.array((145.0, 140.0, 95.0), dtype=_F32)
        self.__sub_glow2 = np.array((110.0, 115.0, 82.0), dtype=_F32)

        self.__sub_is_mini = (w < 48 or h < 24)
        if self.__sub_is_mini:
            mini_base = [
                (-1, -1, c_yellow), (0, -1, c_top_hi),
                (-1, 0, c_red), (0, 0, c_yellow), (1, 0, c_glass_c), (2, 0, c_lamp),
                (-1, 1, c_ochre), (0, 1, c_ochre), (1, 1, c_skid),
            ]
            self.__sub_tpl: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for d in (-1, 1):
                mask = np.zeros((3, 5), dtype=np.bool_)
                cols = np.zeros((3, 5, 3), dtype=_F32)
                for ox, oy, col in mini_base:
                    mask[oy + 1, ox * d + 2] = True
                    cols[oy + 1, ox * d + 2] = col
                self.__sub_tpl[d] = (mask, cols)
        else:
            hull_base = [
                (-1, -2, c_ochre), (0, -2, c_yellow), (1, -2, c_top_hi),
                (-2, -1, c_yellow), (-1, -1, c_top_hi), (0, -1, c_top_hi),
                (1, -1, c_yellow), (2, -1, c_yellow), (3, -1, c_ochre),
                (-3, 0, c_ochre), (-2, 0, c_red), (-1, 0, c_yellow),
                (0, 0, c_glass_c), (1, 0, c_glass_w), (2, 0, c_yellow),
                (3, 0, c_yellow), (4, 0, c_lamp),
                (-2, 1, c_ochre), (-1, 1, c_red), (0, 1, c_ochre),
                (1, 1, c_ochre), (2, 1, c_ochre), (3, 1, c_skid),
                (-1, 2, c_skid), (0, 2, c_skid), (1, 2, c_skid), (2, 2, c_skid),
            ]
            self.__sub_full_tpl: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for d in (-1, 1):
                sh_m = np.zeros((5, 9), dtype=np.bool_)
                sh_offs = []
                for oy in (-2, -1, 0, 1, 2):
                    for ox in (-3, -2, -1, 0, 1, 2, 3, 4):
                        if abs(oy) == 2 and (ox < -2 or ox > 2):
                            continue
                        sh_m[oy + 2, ox * d + 4] = True
                        sh_offs.append(oy * w + ox * d)
                h_m = np.zeros((5, 9), dtype=np.bool_)
                h_c = np.zeros((5, 9, 3), dtype=_F32)
                h_offs = []
                h_cols = []
                for ox, oy, col in hull_base:
                    h_m[oy + 2, ox * d + 4] = True
                    h_c[oy + 2, ox * d + 4] = col
                    h_offs.append(oy * w + ox * d)
                    h_cols.append(col)
                self.__sub_full_tpl[d] = (
                    sh_m,
                    h_m,
                    h_c,
                    np.array(sh_offs, dtype=np.intp),
                    np.array(h_offs, dtype=np.intp),
                    np.stack(h_cols),
                )

    # ------------------------------------------------------------------
    # INFINITE PROCEDURAL REALM SYSTEM (WITH PRECOMPUTED F32 PALETTES)
    # ------------------------------------------------------------------

    def __build_realm_palettes(self, realm: dict[str, Any]):
        """Precompute all hue-shifted float32 colors & flat column sprites once per realm."""
        hs = float(realm['hue_shift'])
        kind = realm['kind']

        realm['mote_jelly_a'] = _shifted_f32((62.0, 238.0, 255.0), hs)
        realm['mote_jelly_b'] = _shifted_f32((248.0, 96.0, 228.0), hs)
        realm['mote_crys_a'] = _shifted_f32((88.0, 252.0, 244.0), hs)
        realm['mote_crys_b'] = _shifted_f32((196.0, 128.0, 255.0), hs)
        realm['mote_ruins'] = _shifted_f32((255.0, 214.0, 96.0), hs * 0.5)
        realm['mote_twi'] = _shifted_f32((78.0, 224.0, 255.0), hs)
        realm['mote_shallow'] = _shifted_f32((220.0, 252.0, 212.0), hs * 0.5)

        if kind == 'coral':
            realm['caustic_col'] = _shifted_f32((135.0, 245.0, 232.0), hs * 0.75)
            realm['coral_palette'] = np.array([
                _shift_rgb_hue((255.0, 82.0, 118.0), hs),
                _shift_rgb_hue((255.0, 148.0, 44.0), hs),
                _shift_rgb_hue((255.0, 214.0, 56.0), hs),
                _shift_rgb_hue((198.0, 96.0, 250.0), hs),
                _shift_rgb_hue((52.0, 232.0, 142.0), hs),
            ], dtype=_F32)
            realm['seagrass_col'] = _shifted_f32((38.0, 206.0, 108.0), hs * 0.6)
            fish_pal = np.array(
                [_shift_rgb_hue(c, hs) for c in self.__tropical_palette], dtype=_F32
            )
            realm['fish_cols'] = fish_pal[self.__fish_col_idx]
            realm['fish_cols_hi'] = np.minimum(_C255, realm['fish_cols'] * _F32(1.15))
            realm['fish_cols_tail'] = realm['fish_cols'] * _F32(0.72)
            realm['fish_cols_big'] = np.minimum(_C255, realm['fish_cols'] * _F32(1.18))
        elif kind == 'kelp_wreck':
            realm['caustic_col'] = _shifted_f32((135.0, 245.0, 232.0), hs * 0.75)
            realm['kelp_dark'] = _shifted_f32((12.0, 62.0, 42.0), hs * 0.6)
            realm['kelp_lit'] = _shifted_f32((48.0, 152.0, 82.0), hs * 0.6)
            realm['kelp_alb'] = _shifted_f32((96.0, 198.0, 112.0), hs * 0.6)
            realm['wreck_hull_amb'] = _shifted_f32((14.0, 32.0, 44.0), hs * 0.5)
            realm['wreck_hull_rim'] = _shifted_f32((38.0, 74.0, 86.0), hs * 0.5)
            realm['wreck_wood_alb'] = _shifted_f32((182.0, 118.0, 66.0), hs * 0.4)
            realm['wreck_plank_dark'] = _shifted_f32((94.0, 56.0, 32.0), hs * 0.4)
            realm['wreck_sail_amb'] = _shifted_f32((24.0, 48.0, 60.0), hs * 0.5)
        elif kind == 'twilight':
            silv = _shifted_f32((138.0, 178.0, 224.0), hs * 0.5)
            realm['twi_silv_body'] = silv * _F32(0.65)
            realm['twi_silv_tail'] = silv * _F32(0.42)
            realm['twi_phot'] = _shifted_f32((95.0, 240.0, 255.0), hs)
            realm['manta_amb'] = _shifted_f32((18.0, 38.0, 82.0), hs * 0.5)
            realm['manta_rim'] = _shifted_f32((64.0, 128.0, 206.0), hs * 0.5)
            realm['manta_alb'] = _shifted_f32((154.0, 202.0, 244.0), hs * 0.5)
        elif kind == 'jellyfish':
            j_bells, j_tents, j_cores = [], [], []
            for b_c, t_c in self.__jelly_palettes:
                bc = _shifted_f32(b_c, hs)
                tc = _shifted_f32(t_c, hs)
                cc = np.minimum(_C255, bc * _F32(0.45) + _F32(152.0))
                j_bells.append(bc)
                j_tents.append(tc)
                j_cores.append(cc)
            realm['jelly_bells'] = np.stack(j_bells)
            realm['jelly_tents'] = np.stack(j_tents)
            realm['jelly_cores'] = np.stack(j_cores)
        elif kind == 'trench':
            realm['magma_glow_col'] = _shifted_f32((255.0, 82.0, 18.0), hs * 0.8)
            realm['fissure_red'] = _shifted_f32((225.0, 44.0, 12.0), hs * 0.7)
            realm['fissure_gold'] = _shifted_f32((255.0, 186.0, 42.0), hs * 0.7)
            realm['vent_throat_col'] = _shifted_f32((255.0, 142.0, 34.0), hs * 0.7)
            realm['vent_ember_col'] = _shifted_f32((255.0, 152.0, 36.0), hs * 0.7)
            realm['angler_body_alb'] = _shifted_f32((152.0, 52.0, 68.0), hs * 0.6)
            realm['angler_fin_alb'] = _shifted_f32((112.0, 38.0, 54.0), hs * 0.6)
            realm['angler_lures'] = np.stack((
                _shifted_f32((115.0, 248.0, 255.0), hs),
                _shifted_f32((255.0, 206.0, 96.0), hs),
            ))
        elif kind == 'crystal':
            realm['crys_shimmer_col'] = _shifted_f32((38.0, 145.0, 188.0), hs)
            c_aq = _shifted_f32((48.0, 238.0, 246.0), hs)
            c_am = _shifted_f32((186.0, 88.0, 252.0), hs)
            facets = np.array([1.18, 0.86, 0.56], dtype=_F32)[:, np.newaxis]
            realm['crys_facets_6'] = np.concatenate((
                np.minimum(_C255, c_aq[np.newaxis, :] * facets),
                np.minimum(_C255, c_am[np.newaxis, :] * facets),
            ))
            realm['crys_alb_2'] = np.stack((
                np.minimum(_C255, c_aq * _F32(1.25)),
                np.minimum(_C255, c_am * _F32(1.25)),
            ))
            ca_aq = _shifted_f32((58.0, 238.0, 248.0), hs)
            ca_am = _shifted_f32((178.0, 86.0, 255.0), hs)
            realm['carch_aq'] = ca_aq
            realm['carch_am'] = ca_am
            realm['carch_rock'] = _shifted_f32((20.0, 28.0, 52.0), hs)
            realm['carch_alb'] = (ca_aq * _F32(0.7) + ca_am * _F32(0.3)).astype(_F32)
            realm['eel_cols'] = np.stack((
                _shifted_f32((66.0, 252.0, 236.0), hs),
                _shifted_f32((216.0, 114.0, 255.0), hs),
            ))
        elif kind == 'ruins':
            col_amb = _shifted_f32((20.0, 34.0, 46.0), hs * 0.5)
            col_flute = _shifted_f32((9.0, 15.0, 22.0), hs * 0.5)
            marble_alb = _shifted_f32((176.0, 174.0, 154.0), hs * 0.35)
            flute_alb = _shifted_f32((64.0, 74.0, 82.0), hs * 0.35)
            moss_amb = _shifted_f32((16.0, 56.0, 48.0), hs * 0.5)
            moss_alb = _shifted_f32((72.0, 158.0, 112.0), hs * 0.5)
            realm['ruins_amb'] = col_amb
            realm['ruins_marble_alb'] = marble_alb
            realm['ruins_moss_amb'] = moss_amb
            realm['ruins_moss_alb'] = moss_alb
            realm['rune_gold'] = _shifted_f32((255.0, 206.0, 72.0), hs * 0.5)
            realm['rune_cyan'] = _shifted_f32((110.0, 242.0, 224.0), hs * 0.5)

            # Precompute flat pixel arrays per column spec -> ALL columns batched into ONE flat write!
            w = self.__w
            col_hw = self.__ruins_col_hw
            cap_hw = col_hw + 1
            col_flats: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for ci, (xf, phase_d, col_h_base) in enumerate(self.__ruins_col_specs):
                cx = int(round(w * xf))
                col_h = col_h_base * self.__sy
                ch_rows = int(round(col_h)) + 1
                rows_l, xs_l, amb_l, alb_l = [], [], [], []
                for r in range(ch_rows):
                    is_cap = (r <= 1)
                    is_base = ((ch_rows - 1 - r) <= 1)
                    hw = cap_hw if (is_cap or is_base) else col_hw
                    for ox in range(-hw, hw + 1):
                        px = cx + ox
                        if 0 <= px < w:
                            fluted = (not is_cap) and (not is_base) and (ox % 2 != 0)
                            c_a = col_flute if fluted else col_amb
                            c_l = flute_alb if fluted else marble_alb
                            if is_cap and r == 0 and ((px + ci) % 2 == 0):
                                c_a = moss_amb
                                c_l = moss_alb
                            rows_l.append(r)
                            xs_l.append(px)
                            amb_l.append(c_a)
                            alb_l.append(c_l)
                # Build row-start offsets so slicing vertical clip [r0:r1] is O(1)!
                r_arr = np.array(rows_l, dtype=np.intp)
                x_arr = np.array(xs_l, dtype=np.intp)
                amb_arr = np.stack(amb_l) if amb_l else np.empty((0, 3), dtype=_F32)
                alb_arr = np.stack(alb_l) if alb_l else np.empty((0, 3), dtype=_F32)
                row_ptr = np.searchsorted(r_arr, np.arange(ch_rows + 1))
                col_flats.append((
                    phase_d * self.__sy,
                    col_h,
                    r_arr * w + x_arr,  # relative flat offset from top_i * w!
                    row_ptr,
                    amb_arr,
                    (amb_arr * _F32(0.94)).astype(_F32),
                    alb_arr,
                ))
            realm['ruins_col_flats'] = col_flats

    def __get_realm(self, idx: int) -> dict[str, Any]:
        """Return realm descriptor for integer realm index `idx` (0 .. infinity)."""
        if idx < 0:
            idx = 0
        cached = self.__realm_cache.get(idx)
        if cached is not None:
            return cached

        n_base = len(self._BASE_REALMS)
        if idx < n_base:
            base = self._BASE_REALMS[idx]
            wt = np.array(base['water_top'], dtype=_F32)
            wb = np.array(base['water_bot'], dtype=_F32)
            realm: dict[str, Any] = {
                'index': idx,
                'epoch': 0,
                'kind': base['kind'],
                'water_top': wt,
                'water_bot': wb,
                'water_grad': (wt[np.newaxis, :] * (_ONE - self.__y_frac) + wb[np.newaxis, :] * self.__y_frac).astype(_F32),
                'wall_ambient': np.array(base['wall_ambient'], dtype=_F32),
                'wall_albedo': np.array(base['wall_albedo'], dtype=_F32),
                'darkness': float(base['darkness']),
                'wall_width': float(base['wall_width']),
                'current': float(base['current']),
                'hue_shift': 0.0,
                'rift_breakthrough': False,
                'feature_side': 1 if (idx % 2 == 1) else -1,
            }
        else:
            epoch = idx // n_base
            pos = idx % n_base
            if epoch not in self.__epoch_orders:
                rng = random.Random(epoch * 6151 + 4219)
                order = list(range(n_base))
                rng.shuffle(order)
                self.__epoch_orders[epoch] = order
                self.__epoch_seeds[epoch] = rng.randint(1, 100000)

            base_idx = self.__epoch_orders[epoch][pos]
            base = self._BASE_REALMS[base_idx]
            rng = random.Random(self.__epoch_seeds[epoch] + pos * 271)
            hue_shift = rng.uniform(0.12, 0.88)

            darkness = float(base['darkness'])
            if base['kind'] == 'coral':
                darkness = 0.42

            val_s = 0.88 if base['kind'] == 'coral' else 1.0
            wt = _shifted_f32(base['water_top'], hue_shift, val_scale=val_s)
            wb = _shifted_f32(base['water_bot'], hue_shift, val_scale=val_s)
            realm = {
                'index': idx,
                'epoch': epoch,
                'kind': base['kind'],
                'water_top': wt,
                'water_bot': wb,
                'water_grad': (wt[np.newaxis, :] * (_ONE - self.__y_frac) + wb[np.newaxis, :] * self.__y_frac).astype(_F32),
                'wall_ambient': _shifted_f32(base['wall_ambient'], hue_shift),
                'wall_albedo': _shifted_f32(base['wall_albedo'], hue_shift * 0.7),
                'darkness': darkness,
                'wall_width': float(base['wall_width']) * rng.uniform(0.88, 1.15),
                'current': float(base['current']) * rng.uniform(0.8, 1.25),
                'hue_shift': hue_shift,
                'rift_breakthrough': (pos == 0),
                'feature_side': rng.choice([-1, 1]),
            }

        self.__build_realm_palettes(realm)
        self.__realm_cache[idx] = realm
        if len(self.__realm_cache) > 12:
            min_keep = max(0, idx - 5)
            for old_k in list(self.__realm_cache.keys()):
                if old_k < min_keep:
                    del self.__realm_cache[old_k]
        return realm

    def __realm_blend_at(self, depth: float) -> tuple[dict[str, Any], dict[str, Any], float]:
        if depth <= 0.0:
            r0 = self.__get_realm(0)
            return r0, r0, 0.0
        pos = depth * self.__inv_zone_h
        idx = int(math.floor(pos))
        frac = pos - idx
        blend = _smoothstep(0.72, 1.0, frac)
        return self.__get_realm(idx), self.__get_realm(idx + 1), blend

    def __dominant_realm(
        self, kind: str, ra: dict[str, Any], rb: dict[str, Any]
    ) -> dict[str, Any]:
        if rb['kind'] == kind and ra['kind'] != kind:
            return rb
        return ra if ra['kind'] == kind else rb

    # ------------------------------------------------------------------
    # MAIN TICK & SIMULATION
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        self.__cam_depth += self.__dive_speed * dt

        mid_depth = self.__cam_depth + self.__h * 0.52
        ra, rb, blend_u = self.__realm_blend_at(mid_depth)
        if blend_u == 0.0:
            darkness = ra['darkness']
            current = ra['current']
            wall_w_frac = ra['wall_width']
        else:
            inv_u = 1.0 - blend_u
            darkness = ra['darkness'] * inv_u + rb['darkness'] * blend_u
            current = ra['current'] * inv_u + rb['current'] * blend_u
            wall_w_frac = ra['wall_width'] * inv_u + rb['wall_width'] * blend_u

        # Precompute active realm weights ONCE per tick (replaces ~30 calls to __realm_weight!)
        ka = ra['kind']
        kb = rb['kind']
        rw: dict[str, float] = {ka: 1.0 - blend_u}
        if blend_u > 0.0:
            rw[kb] = rw.get(kb, 0.0) + blend_u

        self.__update_bathysphere(dt, wall_w_frac)
        self.__update_entities(dt, rw, current)

        # Reset deferred albedo & subpixel accumulators
        self.__albedo.fill(0.0)
        self.__sp_xs.clear()
        self.__sp_ys.clear()
        self.__sp_rgbs.clear()
        self.__sp_exact = False

        # 1. Water backdrop gradient, surface waves & caustic shafts
        self.__render_water_and_caustics(ra, rb, rw)

        # 2. Compute twin volumetric searchlight beam field (needed for active lighting!)
        self.__compute_searchlight_field(darkness)

        # 3. Far & midground realm backdrops (walls, kelp, shipwreck, arches, ruins, vents, creatures)
        self.__render_canyon_walls(ra, rb, blend_u, rw, wall_w_frac)
        self.__render_realm_landmarks(ra, rb, rw)
        self.__render_creatures(ra, rb, rw)

        # 4. Apply active searchlight surface illumination & volumetric beam haze!
        self.__apply_searchlight(darkness)

        # 5. Self-luminous overlays (bioluminescent jellyfish, angler lures, runes, embers, crystals)
        self.__render_luminous_overlays(ra, rb, rw)

        # Flush ALL pre-bathysphere additive subpixels in ONE single vectorized splat!
        if self.__sp_xs:
            xs_all = self.__sp_xs[0] if len(self.__sp_xs) == 1 else np.concatenate(self.__sp_xs)
            ys_all = self.__sp_ys[0] if len(self.__sp_ys) == 1 else np.concatenate(self.__sp_ys)
            rgbs_all = self.__sp_rgbs[0] if len(self.__sp_rgbs) == 1 else np.concatenate(self.__sp_rgbs)
            self.__add_subpixels_batch(xs_all, ys_all, rgbs_all, exact_overlap=self.__sp_exact)

        # 6. Bathysphere bubble trail, hero submersible sprite, foreground plankton
        self.__render_bubbles()
        self.__render_bathysphere()
        self.__render_motes(ra, rb, blend_u, rw, darkness)

        np.maximum(self.__canvas, _ZERO, out=self.__canvas)
        np.minimum(self.__canvas, _C255, out=self.__canvas)
        frame = self.__canvas.astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_bathysphere(self, dt: float, wall_w_frac: float):
        w, h = self.__w, self.__h
        now = self.__time

        safe_amp = max(2.0, w * (0.21 - wall_w_frac * 0.42))
        prev_x = self.__sub_x
        target_x = (
            w * 0.5
            + safe_amp * math.sin(now * 0.42 + self.__sub_p1)
            + safe_amp * 0.28 * math.sin(now * 0.93 + self.__sub_p2)
        )
        margin = max(6.0, w * (wall_w_frac + 0.14))
        self.__sub_x = max(margin, min(float(w) - margin, target_x))
        self.__sub_y = h * 0.34 + math.sin(now * 1.45 + self.__sub_p2) * (1.45 * self.__sy)

        vx = (self.__sub_x - prev_x) / max(1e-4, dt)
        if vx > 0.45:
            self.__sub_facing = 1
        elif vx < -0.45:
            self.__sub_facing = -1

        target_dir = float(self.__sub_facing)
        self.__sub_beam_dir += (target_dir - self.__sub_beam_dir) * min(1.0, dt * 4.5)
        self.__prop_phase += dt * 16.0

        self.__bubble_accum += dt * 4.2
        while self.__bubble_accum >= 1.0:
            self.__bubble_accum -= 1.0
            tail_off = -4.4 * self.__sub_facing if w >= 48 else -2.3 * self.__sub_facing
            self.__bubbles.append({
                'x': self.__sub_x + tail_off + random.uniform(-0.5, 0.5),
                'y': self.__sub_y + random.uniform(-0.5, 0.5),
                'vy': random.uniform(5.6, 8.8) * self.__sy,
                'vx': -self.__sub_facing * random.uniform(1.2, 2.8) * self.__sx,
                'wobble_p': random.uniform(0.0, 2.0 * math.pi),
                'age': 0.0,
                'life': random.uniform(1.0, 1.8),
                'bright': random.uniform(0.55, 0.95),
            })
            if len(self.__bubbles) > self.__max_bubbles:
                self.__bubbles.pop(0)

        alive_bubbles: list[dict[str, Any]] = []
        up_base = self.__dive_speed * 0.65
        damp = max(0.0, 1.0 - dt * 1.8)
        now52 = now * 5.2
        for b in self.__bubbles:
            b['age'] += dt
            if b['age'] < b['life']:
                b['y'] -= (b['vy'] + up_base) * dt
                b['x'] += (b['vx'] + math.sin(now52 + b['wobble_p']) * 1.4) * dt
                b['vx'] *= damp
                if b['y'] >= -2.0:
                    alive_bubbles.append(b)
        self.__bubbles = alive_bubbles

    def __update_entities(
        self,
        dt: float,
        rw: dict[str, float],
        current: float,
    ):
        w, h = self.__w, self.__h
        now = self.__time
        dy_descend = self.__dive_speed * dt
        dt_f = _F32(dt)

        # Vectorized marine snow & bioluminescent motes update
        self.__mote_x += (self.__mote_vx + np.sin(_F32(now * 0.9) + self.__mote_phase) * _F32(current)) * dt_f
        self.__mote_x %= _F32(w)
        self.__mote_y += self.__mote_vy - _F32(dy_descend) * self.__mote_depth_p
        self.__mote_y %= _F32(h)

        # Fish schools (coral & twilight zones)
        coral_w = rw.get('coral', 0.0)
        twi_w = rw.get('twilight', 0.0)
        if coral_w + twi_w > 0.02:
            fx = self.__fish_x
            fy = self.__fish_y
            fx += self.__fish_dir * self.__fish_spd * dt_f
            fy += np.sin(_F32(now * 3.0) + self.__fish_phase) * _F32(1.4 * dt) - _F32(dy_descend * 0.22)
            dx_sub = fx - _F32(self.__sub_x)
            dy_sub = fy - _F32(self.__sub_y)
            near = (np.abs(dx_sub) < _F32(7.0 * self.__sx)) & (np.abs(dy_sub) < _F32(4.5 * self.__sy))
            if near.any():
                fy[near] += np.where(dy_sub[near] >= _ZERO, _F32(3.5 * dt), _F32(-3.5 * dt))

            oob = (fx > _F32(w + 4.0)) | (fx < _F32(-4.0)) | (fy < _F32(-2.0)) | (fy > _F32(h + 2.0))
            if oob.any():
                wf = float(w)
                hf = float(h)
                for i in np.flatnonzero(oob):
                    x_i = float(fx[i])
                    if x_i > wf + 4.0:
                        fx[i] = -3.0
                        fy[i] = random.uniform(hf * 0.20, hf * 0.92)
                    elif x_i < -4.0:
                        fx[i] = wf + 3.0
                        fy[i] = random.uniform(hf * 0.20, hf * 0.92)
                    y_i = float(fy[i])
                    if y_i < -2.0:
                        fy[i] = hf + 1.0
                    elif y_i > hf + 2.0:
                        fy[i] = 2.0

        # Manta ray gliding across Twilight Zone
        if twi_w > 0.02:
            mt = self.__manta
            mt['phase'] += dt * 3.4
            mt['x'] += mt['dir'] * mt['spd'] * dt
            mt['y'] = h * 0.68 + math.sin(now * 0.85) * (3.2 * self.__sy)
            if mt['x'] > w * 0.84:
                mt['dir'] = -1.0
            elif mt['x'] < w * 0.16:
                mt['dir'] = 1.0

        # Bioluminescent jellyfish pulsing upward (vectorized SoA update!)
        if rw.get('jellyfish', 0.0) > 0.02:
            pulse_v = np.sin(_F32(now) * self.__j_pulse_spd + self.__j_pulse_p)
            thrust = np.maximum(_ZERO, pulse_v)
            thrust *= thrust
            self.__j_y -= (self.__j_up_spd * (_F32(0.45) + _F32(1.15) * thrust) + _F32(dy_descend * 0.48)) * dt_f
            self.__j_x += np.sin(_F32(now * 0.85) + self.__j_drift_p) * _F32(1.4 * dt)
            np.maximum(self.__j_x, _F32(w * 0.12), out=self.__j_x)
            np.minimum(self.__j_x, _F32(w * 0.88), out=self.__j_x)
            wrapped = self.__j_y < _F32(-5.5)
            if wrapped.any():
                w14, w86 = w * 0.14, w * 0.86
                hf = float(h)
                for i in np.flatnonzero(wrapped):
                    self.__j_y[i] = hf + random.uniform(2.0, 5.0)
                    self.__j_x[i] = random.uniform(w14, w86)

        # Hadal trench anglerfish & hydrothermal vent plumes (SoA)
        if rw.get('trench', 0.0) > 0.02:
            self.__ang_phase += _F32(dt * 2.6)
            self.__ang_x += self.__ang_dir * self.__ang_spd * dt_f
            self.__ang_y += np.sin(self.__ang_phase * _F32(0.7)) * _F32(1.1 * dt)
            left_lim = _F32(w * 0.24)
            right_lim = _F32(w * 0.76)
            hit_l = self.__ang_x < left_lim
            if hit_l.any():
                self.__ang_x[hit_l] = left_lim
                self.__ang_dir[hit_l] = _ONE
            hit_r = self.__ang_x > right_lim
            if hit_r.any():
                self.__ang_x[hit_r] = right_lim
                self.__ang_dir[hit_r] = _F32(-1.0)
            np.maximum(self.__ang_y, _F32(h * 0.45), out=self.__ang_y)
            np.minimum(self.__ang_y, _F32(h * 0.86), out=self.__ang_y)

            self.__vp_age += dt_f / self.__vp_life
            expired = np.flatnonzero(self.__vp_age >= _ONE)
            for i in expired:
                self.__vp_age[i] -= _ONE
                self.__vp_life[i] = random.uniform(1.0, 2.0)
                self.__vp_drift[i] = random.uniform(-1.5, 1.5)

        # Crystal sea luminous sea-dragons / ribbon eels (SoA)
        if rw.get('crystal', 0.0) > 0.02:
            self.__eel_phase += _F32(dt * 5.0)
            self.__eel_x += self.__eel_dir * self.__eel_spd * dt_f
            w14, w86 = _F32(w * 0.14), _F32(w * 0.86)
            self.__eel_dir = np.where(self.__eel_x > w86, _F32(-1.0), np.where(self.__eel_x < w14, _ONE, self.__eel_dir))

    # ------------------------------------------------------------------
    # WATER GRADIENT, SURFACE WAVES & ANIMATED CAUSTICS
    # ------------------------------------------------------------------

    def __render_water_and_caustics(
        self, ra: dict[str, Any], rb: dict[str, Any], rw: dict[str, float]
    ):
        h = self.__h
        now = self.__time
        cam_d = self.__cam_depth
        zone_h = self.__zone_h
        inv_zh = self.__inv_zone_h

        # Fast 3-slice depth-interpolated ocean water backdrop (handles 100% of frames in ~7-10 us!)
        if cam_d >= 0.0 and self.__single_boundary_safe:
            pos0 = cam_d * inv_zh
            idx0 = int(math.floor(pos0))
            r_a = self.__get_realm(idx0)
            pos_end = (cam_d + h - 1) * inv_zh
            if pos_end - idx0 <= 0.72:
                self.__canvas[:] = r_a['water_grad'][:, np.newaxis, :]
            else:
                r_b = self.__get_realm(idx0 + 1)
                y_b0 = max(0, min(h, int(math.ceil((idx0 + 0.72) * zone_h - cam_d))))
                y_split = max(y_b0, min(h, int(math.ceil((idx0 + 1.0) * zone_h - cam_d))))
                row_rgb = self.__row_rgb
                if y_b0 > 0:
                    row_rgb[:y_b0] = r_a['water_grad'][:y_b0]
                if y_b0 < y_split:
                    t = ((self.__rows_f[y_b0:y_split] + _F32(cam_d)) * _F32(inv_zh) - _F32(idx0 + 0.72)) * _F32(1.0 / 0.28)
                    bl = (t * t * (_F32(3.0) - _F32(2.0) * t))[:, np.newaxis]
                    row_rgb[y_b0:y_split] = r_a['water_grad'][y_b0:y_split] * (_ONE - bl) + r_b['water_grad'][y_b0:y_split] * bl
                if y_split < h:
                    row_rgb[y_split:] = r_b['water_grad'][y_split:]
                self.__canvas[:] = row_rgb[:, np.newaxis, :]
        elif cam_d < 0.0 and (cam_d + h - 1) * inv_zh <= 0.72:
            r0 = self.__get_realm(0)
            self.__canvas[:] = r0['water_grad'][:, np.newaxis, :]
        else:
            row_rgb = self.__row_rgb
            for y in range(h):
                r_a, r_b, bl_f = self.__realm_blend_at(cam_d + y)
                row_rgb[y] = r_a['water_grad'][y] * _F32(1.0 - bl_f) + r_b['water_grad'][y] * _F32(bl_f)
            self.__canvas[:] = row_rgb[:, np.newaxis, :]

        # Sparkling ocean surface waves & golden sky when near depth = 0 (first descent!)
        if cam_d < 14.0 * self.__sy:
            surf_y = (
                _F32(-cam_d)
                + np.sin(self.__cols_024 + _F32(now * 2.8)) * _F32(0.85 * self.__sy)
                + np.cos(self.__cols_045 - _F32(now * 1.9)) * _F32(0.45 * self.__sy)
            )
            inv_crest = _F32(1.0 / max(0.7, 1.15 * self.__sy))
            y_lim = min(h, max(0, int(math.ceil(float(surf_y.max()) + 3.2 / float(inv_crest)))))
            if y_lim > 0:
                gy_sub = self.__gy[:y_lim]
                above = gy_sub < surf_y[np.newaxis, :]
                if above.any():
                    ay, ax = np.nonzero(above)
                    self.__canvas[ay, ax] = self.__sky_rgb[ay]

                crest_dist = gy_sub - surf_y[np.newaxis, :]
                crest = np.exp(-((crest_dist * inv_crest) ** 2))
                shimmer = (_F32(0.72) + _F32(0.28) * np.sin(self.__cols_065 + _F32(now * 4.2))) * _F32(0.78)
                crest *= shimmer[np.newaxis, :]
                self.__canvas[:y_lim] += crest[:, :, np.newaxis] * self.__foam_rgb

        # Animated diagonal caustic light shafts in Coral Shallows (and faint in Kelp)
        coral_w = rw.get('coral', 0.0)
        kelp_w = rw.get('kelp_wreck', 0.0)
        caustic_w = coral_w + kelp_w * 0.34
        if caustic_w > 0.02:
            dom = (
                self.__dominant_realm('coral', ra, rb)
                if coral_w >= kelp_w * 0.34
                else self.__dominant_realm('kelp_wreck', ra, rb)
            )
            gy_wave = np.sin(self.__rows_014 - _F32(now * 0.9)) * _F32(0.75)
            w1 = self.__tmp2d_a
            w2 = self.__tmp2d_b
            np.add(self.__ray_u_165, (gy_wave + _F32(now * 1.15))[:, np.newaxis], out=w1)
            np.sin(w1, out=w1)
            np.subtract(self.__ray_u_315, _F32(now * 1.45), out=w2)
            np.sin(w2, out=w2)
            w1 *= _F32(0.62)
            w2 *= _F32(0.38)
            w1 += w2
            np.maximum(w1, _ZERO, out=w1)
            # Fast smooth approximation of x**2.2 on [0, 1] (max diff < 0.011, avoids powf!)
            np.multiply(w1, _F32(0.23), out=w2)
            w2 += _F32(0.77)
            w1 *= w1
            w1 *= w2

            strength = 0.44 if coral_w > 0.2 else 0.28
            scale_y = self.__vert_fade_1d * _F32(caustic_w * strength)
            if cam_d < 10.0 * self.__sy:
                scale_y = scale_y * np.minimum(_ONE, np.maximum(_ZERO, (self.__rows_f + _F32(cam_d)) * _F32(0.5)))
            w1 *= scale_y[:, np.newaxis]
            np.multiply(w1[:, :, np.newaxis], dom['caustic_col'], out=self.__tmp3d)
            self.__canvas += self.__tmp3d

        # Faint volcanic molten underglow in Hadal Trench
        trench_w = rw.get('trench', 0.0)
        if trench_w > 0.02:
            dom = self.__dominant_realm('trench', ra, rb)
            gx_wave = (_F32(0.65) + _F32(0.35) * np.sin(self.__gx_014 + _F32(now * 1.7))) * _F32(trench_w * 0.24)
            glow_v = np.multiply(self.__y_frac_pow25[:, np.newaxis], gx_wave[np.newaxis, :], out=self.__tmp2d_a)
            np.multiply(glow_v[:, :, np.newaxis], dom['magma_glow_col'], out=self.__tmp3d)
            self.__canvas += self.__tmp3d

        # Subtle ethereal abyssal shimmer in Crystal Sea
        crys_w = rw.get('crystal', 0.0)
        if crys_w > 0.02:
            dom = self.__dominant_realm('crystal', ra, rb)
            ny = (self.__rows_f + _F32(cam_d * 0.25)) * _F32(1.0 / max(1.0, float(h)))
            a = self.__tmp2d_a
            b = self.__tmp2d_b
            np.add(self.__nx_65[np.newaxis, :], (ny * _F32(4.0) + _F32(now * 0.6))[:, np.newaxis], out=a)
            np.sin(a, out=a)
            np.subtract(self.__nx_45[np.newaxis, :], (ny * _F32(5.0) + _F32(now * 0.4))[:, np.newaxis], out=b)
            np.cos(b, out=b)
            a *= b
            np.maximum(a, _ZERO, out=a)
            a *= _F32(crys_w * 0.22)
            np.multiply(a[:, :, np.newaxis], dom['crys_shimmer_col'], out=self.__tmp3d)
            self.__canvas += self.__tmp3d

    # ------------------------------------------------------------------
    # VOLUMETRIC TWIN SEARCHLIGHT BEAM FIELD (2-BEAM STACKED + BBOX)
    # ------------------------------------------------------------------

    def __beam_cone_bbox(
        self, lx: float, ly: float, bx: float, by: float, c0: float, c1: float
    ) -> tuple[int, int, int, int]:
        """Exact conservative screen bbox covering where beam intensity > 0.001."""
        w, h = self.__w, self.__h
        ax_max = ((w - 1.0) - lx) * bx if bx > 0.0 else (-lx) * bx
        ay_max = ((h - 1.0) - ly) * by
        max_along = max(0.0, ax_max) + max(0.0, ay_max)
        k_pad = 2.05
        pad_x = k_pad * c0 * by
        pad_y = k_pad * c0 * abs(bx)
        sx_min = bx - k_pad * c1 * by
        sx_max = bx + k_pad * c1 * by
        sy_min = by - k_pad * c1 * abs(bx)
        sy_max = by + k_pad * c1 * abs(bx)
        x0 = max(0, int(math.floor(lx - pad_x + (max_along * sx_min if sx_min < 0.0 else 0.0))))
        x1 = min(w, int(math.ceil(lx + pad_x + (max_along * sx_max if sx_max > 0.0 else 0.0))) + 1)
        y0 = max(0, int(math.floor(ly - pad_y + (max_along * sy_min if sy_min < 0.0 else 0.0))))
        y1 = min(h, int(math.ceil(ly + pad_y + (max_along * sy_max if sy_max > 0.0 else 0.0))) + 1)
        return y0, y1, x0, x1

    def __compute_searchlight_field(self, darkness: float):
        w, h = self.__w, self.__h
        now = self.__time

        aim_x = self.__sub_beam_dir
        sweep_angle = 0.64 + 0.34 * math.sin(now * 0.82) + 0.10 * math.sin(now * 1.85)

        nose_dx = 3.9 * aim_x if w >= 48 else 2.0 * aim_x
        lx1 = self.__sub_x + nose_dx
        ly1 = self.__sub_y + 0.15
        lx2 = self.__sub_x + nose_dx * 0.65
        ly2 = self.__sub_y + (1.55 if h >= 24 else 0.85)

        ang1 = max(0.16, sweep_angle - 0.15)
        bx1 = aim_x * math.cos(ang1)
        by1 = math.sin(ang1)
        inv_l1 = 1.0 / max(1e-4, math.hypot(bx1, by1))
        bx1 *= inv_l1
        by1 *= inv_l1

        ang2 = min(1.42, sweep_angle + 0.28)
        bx2 = aim_x * math.cos(ang2)
        by2 = math.sin(ang2)
        inv_l2 = 1.0 / max(1e-4, math.hypot(bx2, by2))
        bx2 *= inv_l2
        by2 *= inv_l2

        y0a, y1a, x0a, x1a = self.__beam_cone_bbox(lx1, ly1, bx1, by1, 0.86, 0.21)
        y0b, y1b, x0b, x1b = self.__beam_cone_bbox(lx2, ly2, bx2, by2, 0.80, 0.19)
        y0 = y0a if y0a < y0b else y0b
        y1 = y1a if y1a > y1b else y1b
        x0 = x0a if x0a < x0b else x0b
        x1 = x1a if x1a > x1b else x1b

        self.__beam_field.fill(0.0)
        self.__beam_bbox = (y0, y1, x0, x1)
        if y0 >= y1 or x0 >= x1:
            return

        # Compute BOTH twin searchlight cones simultaneously in one (2, bh, bw) float32 pass!
        self.__beam_lx[0, 0] = lx1
        self.__beam_lx[1, 0] = lx2
        self.__beam_ly[0, 0] = ly1
        self.__beam_ly[1, 0] = ly2
        self.__beam_bx[0, 0] = bx1
        self.__beam_bx[1, 0] = bx2
        self.__beam_by[0, 0] = by1
        self.__beam_by[1, 0] = by2

        dx = self.__cols_f[np.newaxis, x0:x1] - self.__beam_lx
        dy = self.__rows_f[np.newaxis, y0:y1] - self.__beam_ly
        along = (dy * self.__beam_by)[:, :, np.newaxis] + (dx * self.__beam_bx)[:, np.newaxis, :]
        perp = (dy * self.__beam_bx)[:, :, np.newaxis] - (dx * self.__beam_by)[:, np.newaxis, :]
        apos = np.maximum(along, _ZERO)
        p = perp / (self.__beam_c0 + self.__beam_c1 * apos)
        b2 = np.exp(p * p * self.__beam_kk + apos * self.__beam_ir) * np.minimum(apos * _F32(0.95), _ONE)

        b_a = b2[0]
        b_b = b2[1] * _F32(0.84)
        vis_scale = _F32(0.24 + 0.76 * _smoothstep(0.15, 0.88, darkness))
        self.__beam_field[y0:y1, x0:x1] = np.minimum(b_a + b_b - b_a * b_b * _F32(0.28), _F32(1.12)) * vis_scale

    def __apply_searchlight(self, darkness: float):
        """Illuminate solid geometry via albedo buffer and add volumetric water scatter (bbox only!)."""
        y0, y1, x0, x1 = self.__beam_bbox
        if y0 >= y1 or x0 >= x1:
            return
        beam = self.__beam_field[y0:y1, x0:x1]
        lit = beam * _F32(0.52 + 0.76 * darkness)
        lit /= (_ONE + lit * _F32(0.38))
        scatter = beam * (_ONE - self.__solid_mask[y0:y1, x0:x1] * _F32(0.72)) * _F32(0.14 + 0.27 * darkness)
        warm = np.minimum(beam * _F32(1.05), _ONE)
        sw = np.stack((scatter, scatter * warm), axis=-1)
        self.__canvas[y0:y1, x0:x1] += self.__albedo[y0:y1, x0:x1] * lit[:, :, np.newaxis] + (sw @ self.__beam_scatter_mat)

    # ------------------------------------------------------------------
    # CANYON WALLS, CORAL REEFS, TRENCH MAGMA & CRYSTALS
    # ------------------------------------------------------------------

    def __render_canyon_walls(
        self, ra: dict[str, Any], rb: dict[str, Any], u: float, rw: dict[str, float], wall_w_frac: float
    ):
        w, h = self.__w, self.__h
        now = self.__time

        coral_w = rw.get('coral', 0.0)
        trench_w = rw.get('trench', 0.0)
        crys_w = rw.get('crystal', 0.0)

        # Compute left/right contours + strata phase in ONE 7-row np.sin call!
        base_w = _F32(max(2.2, w * wall_w_frac))
        world_d = self.__rows_f + _F32(self.__cam_depth)
        s7 = np.sin(self.__wall_k7 * world_d[np.newaxis, :] + self.__wall_p7)
        waves = self.__wall_amp_lr @ s7[:6]
        if trench_w > 0.0 or crys_w > 0.0:
            waves *= _F32(1.0 + trench_w * 0.65 + crys_w * 0.35)

        if self.__cam_depth < 7.0:
            surf_env = np.minimum(_ONE, np.maximum(_ZERO, (world_d - _F32(1.5)) * _F32(1.0 / 5.5)))
            left_edge = np.minimum((base_w + waves[0]) * surf_env, self.__wall_left_cap)
            right_edge = np.maximum(_F32(w - 1) - (base_w + waves[1]) * surf_env, self.__wall_right_cap)
        else:
            left_edge = np.minimum(base_w + waves[0], self.__wall_left_cap)
            right_edge = np.maximum(_F32(w - 1) - (base_w + waves[1]), self.__wall_right_cap)

        self.__wall_left[:] = left_edge
        self.__wall_right[:] = right_edge

        wdist = np.maximum(left_edge[:, np.newaxis] - self.__cols_f, self.__cols_f - right_edge[:, np.newaxis], out=self.__tmp2d_a)
        in_w = wdist >= _ZERO
        np.copyto(self.__solid_mask, in_w)
        idx = np.flatnonzero(in_w)

        if idx.size > 0:
            d_v = wdist.ravel()[idx]
            st = _F32(0.78) + _F32(0.22) * np.sin(
                np.add((world_d * _F32(0.55) + s7[6] * _F32(1.4))[:, np.newaxis], self.__gx_032, out=self.__tmp2d_b).ravel()[idx]
            )
            rim = np.exp(-((d_v * _F32(1.0 / 1.4)) ** 2))

            if u == 0.0:
                amb_col = ra['wall_ambient']
                alb_col = ra['wall_albedo']
            else:
                u_f = _F32(u)
                inv_u = _F32(1.0 - u)
                amb_col = ra['wall_ambient'] * inv_u + rb['wall_ambient'] * u_f
                alb_col = ra['wall_albedo'] * inv_u + rb['wall_albedo'] * u_f

            self.__canvas_flat[idx] = (st * (_F32(0.78) + _F32(0.45) * rim))[:, np.newaxis] * amb_col
            self.__albedo_flat[idx] = (st * (_F32(0.70) + _F32(0.65) * rim))[:, np.newaxis] * alb_col

            # Glowing molten-orange magma fissures carved deep inside Hadal Trench walls!
            if trench_w > 0.03:
                deep = d_v >= _F32(1.1)
                if deep.any():
                    idx_d = idx[deep]
                    wy_d = idx_d // w
                    wx_d = idx_d - wy_d * w
                    wd_d = world_d[wy_d]
                    sin_wd_19 = np.sin(world_d * _F32(0.19)) * _F32(1.8)
                    fwave = np.abs(np.sin(wd_d * _F32(0.34) + self.__gx_046[wx_d] + sin_wd_19[wy_d]))
                    fm = fwave < _F32(0.14)
                    if fm.any():
                        dom = self.__dominant_realm('trench', ra, rb)
                        idx_f = idx_d[fm]
                        pulse = (_F32(0.72) + _F32(0.28) * np.sin(_F32(now * 2.8) + wd_d[fm] * _F32(0.25))) * _F32(trench_w * 0.95)
                        core_hot = np.minimum(_ONE, np.maximum(_ZERO, _ONE - fwave[fm] * _F32(1.0 / 0.14)))[:, np.newaxis]
                        m_rgb = (dom['fissure_red'] * (_ONE - core_hot) + dom['fissure_gold'] * core_hot) * pulse[:, np.newaxis]
                        self.__canvas_flat[idx_f] = np.maximum(self.__canvas_flat[idx_f], m_rgb)

        # Branching colorful pixel corals & seagrass tufts on Coral Shallows shelves!
        if coral_w > 0.04:
            dom = self.__dominant_realm('coral', ra, rb)
            coral_pal = dom['coral_palette']
            g_col = dom['seagrass_col']
            step_d = 6.5 if h >= 24 else 4.5
            d_cur = max(4.0, math.floor((self.__cam_depth - 4.0) / step_d) * step_d)
            d_end = self.__cam_depth + h + 5.0

            c_px_l: list[np.ndarray] = []
            c_py_l: list[np.ndarray] = []
            c_rgb_l: list[np.ndarray] = []
            c_alp_l: list[np.ndarray] = []
            sg_x_l: list[np.ndarray] = []
            sg_y_l: list[np.ndarray] = []
            sg_rgb_l: list[np.ndarray] = []

            wl = self.__wall_left
            wr = self.__wall_right
            segs = self.__seagrass_segs
            segs_lit = (_F32(0.72) + _F32(0.08) * segs)[:, np.newaxis]
            cw_f = _F32(coral_w)

            while d_cur < d_end:
                sy = d_cur - self.__cam_depth
                iy = int(round(sy))
                if 0 <= iy < h:
                    ci = int(round(d_cur / step_d))
                    for side in (-1, 1):
                        if (ci + (0 if side < 0 else 1)) % 3 == 2:
                            continue
                        anchor_x = float(wl[iy] if side < 0 else wr[iy])
                        col = coral_pal[(ci * 3 + (1 if side > 0 else 0)) % 5]
                        style = (ci + (1 if side > 0 else 0)) % 3
                        if style == 0:
                            dxs, dys, lits, alps = self.__coral_stag[side]
                            c_px_l.append(np.rint(_F32(anchor_x) + dxs).astype(np.intp))
                            c_py_l.append(iy + dys)
                            c_rgb_l.append(np.minimum(_C255, col[np.newaxis, :] * lits[:, np.newaxis]))
                            c_alp_l.append(alps * cw_f)
                        elif style == 1:
                            dxs, dys, lits, alps = self.__coral_brain[side]
                            c_px_l.append(np.rint(_F32(anchor_x) + dxs).astype(np.intp))
                            c_py_l.append(iy + dys)
                            c_rgb_l.append(np.minimum(_C255, col[np.newaxis, :] * lits[:, np.newaxis]))
                            c_alp_l.append(alps * cw_f)
                        else:
                            inward = 1.0 if side < 0 else -1.0
                            sway = math.sin(now * 2.8 + d_cur * 0.6) * 0.85
                            sg_x_l.append(_F32(anchor_x) + _F32(inward) * (_F32(0.8) + segs * _F32(0.45)) + _F32(sway * 0.25) * segs)
                            sg_y_l.append(_F32(sy) - segs * _F32(0.85))
                            sg_rgb_l.append(g_col[np.newaxis, :] * segs_lit)
                d_cur += step_d

            if c_px_l:
                pxs = np.concatenate(c_px_l)
                pys = np.concatenate(c_py_l)
                rgbs = np.concatenate(c_rgb_l)
                alps = np.minimum(_ONE, np.concatenate(c_alp_l))
                ok = (pxs >= 0) & (pxs < w) & (pys >= 0) & (pys < h) & (alps > _F32(0.01))
                if ok.any():
                    idx_c = pys[ok] * w + pxs[ok]
                    a_ok = alps[ok][:, np.newaxis]
                    self.__canvas_flat[idx_c] = self.__canvas_flat[idx_c] * (_ONE - a_ok) + rgbs[ok] * a_ok

            if sg_x_l:
                self.__blend_subpixels_batch(
                    np.concatenate(sg_x_l),
                    np.concatenate(sg_y_l),
                    np.concatenate(sg_rgb_l),
                    _F32(coral_w * 0.88),
                )

        # Faceted Aqua & Amethyst Crystal Spires (ALL visible spires batched into ONE write!)
        if crys_w > 0.03:
            dom = self.__dominant_realm('crystal', ra, rb)
            facets_6 = dom['crys_facets_6'] * _F32(crys_w * 0.72)
            alb_2 = dom['crys_alb_2'] * _F32(crys_w)
            inv_ca = _F32(1.0 - crys_w * 0.72)
            sol_c = _F32(crys_w * 0.8)

            step_d = 9.0 if h >= 24 else 6.0
            d_cur = math.floor((self.__cam_depth - 6.0) / step_d) * step_d
            d_end = self.__cam_depth + h + 8.0
            wl = self.__wall_left
            wr = self.__wall_right
            tpls = self.__spire_templates

            sp_px_l: list[np.ndarray] = []
            sp_py_l: list[np.ndarray] = []
            sp_f_l: list[np.ndarray] = []
            sp_c_l: list[np.ndarray] = []
            tip_xs: list[float] = []
            tip_ys: list[float] = []
            tip_sc: list[float] = []

            while d_cur < d_end:
                sy = d_cur - self.__cam_depth
                ci = int(round(d_cur / step_d))
                iy = max(0, min(h - 1, int(round(sy))))
                len_idx = ci % 3
                sy_f = _F32(sy)
                for side_idx, side in enumerate((-1, 1)):
                    c_idx = 0 if ((ci + side_idx) % 2 == 0) else 1
                    base_x = (float(wl[iy]) - 1.5) if side < 0 else (float(wr[iy]) + 1.5)
                    dx_f, dy_f, f6_arr, c_arr, tip_dx, tip_dy = tpls[(side_idx, len_idx, c_idx)]
                    sp_px_l.append(_F32(base_x) + dx_f)
                    sp_py_l.append(sy_f + dy_f)
                    sp_f_l.append(f6_arr)
                    sp_c_l.append(c_arr)

                    tx = base_x + tip_dx
                    ty = sy + tip_dy
                    if -1.5 <= tx <= w + 0.5 and -1.5 <= ty <= h + 0.5:
                        tip_xs.append(tx)
                        tip_ys.append(ty)
                        tip_sc.append((0.58 + 0.42 * math.sin(now * 3.9 + ci * 1.9 + side)) * crys_w)
                d_cur += step_d

            if sp_px_l:
                px = np.rint(np.concatenate(sp_px_l)).astype(np.intp)
                py = np.rint(np.concatenate(sp_py_l)).astype(np.intp)
                f6 = np.concatenate(sp_f_l)
                c2 = np.concatenate(sp_c_l)
                ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
                if ok.any():
                    idx_s = py[ok] * w + px[ok]
                    self.__canvas_flat[idx_s] = self.__canvas_flat[idx_s] * inv_ca + facets_6[f6[ok]]
                    self.__albedo_flat[idx_s] = alb_2[c2[ok]]
                    self.__solid_flat[idx_s] = np.maximum(self.__solid_flat[idx_s], sol_c)

            if tip_xs:
                self.__sp_xs.append(np.array(tip_xs, dtype=_F32))
                self.__sp_ys.append(np.array(tip_ys, dtype=_F32))
                self.__sp_rgbs.append(np.array(tip_sc, dtype=_F32)[:, np.newaxis] * self.__crys_tip_col)

    # ------------------------------------------------------------------
    # REALM LANDMARKS (KELP, SHIPWRECK, ARCHWAYS, COLUMNS, VENTS, RIFTS)
    # ------------------------------------------------------------------

    def __render_realm_landmarks(
        self, ra: dict[str, Any], rb: dict[str, Any], rw: dict[str, float]
    ):
        h = self.__h

        kelp_w = rw.get('kelp_wreck', 0.0)
        if kelp_w > 0.02:
            dom = self.__dominant_realm('kelp_wreck', ra, rb)
            self.__render_kelp_forest(dom, kelp_w)
            wreck_sy = (dom['index'] * self.__zone_h + self.__zone_h * 0.48) - self.__cam_depth
            if -16.0 <= wreck_sy <= h + 14.0:
                self.__render_shipwreck(dom, wreck_sy, dom['feature_side'], kelp_w)

        trench_w = rw.get('trench', 0.0)
        if trench_w > 0.03:
            self.__render_hydrothermal_vents(self.__dominant_realm('trench', ra, rb), trench_w)

        crys_w = rw.get('crystal', 0.0)
        if crys_w > 0.03:
            dom = self.__dominant_realm('crystal', ra, rb)
            arch_sy = (dom['index'] * self.__zone_h + self.__zone_h * 0.14) - self.__cam_depth
            if -10.0 <= arch_sy <= h + 10.0:
                self.__render_crystal_arch(dom, arch_sy, crys_w)

        ruins_w = rw.get('ruins', 0.0)
        if ruins_w > 0.03:
            self.__render_atlantean_ruins(self.__dominant_realm('ruins', ra, rb), ruins_w)

        if ra['rift_breakthrough']:
            rift_sy = (ra['index'] * self.__zone_h + self.__zone_h * 0.12) - self.__cam_depth
            if -10.0 <= rift_sy <= h + 10.0:
                self.__render_abyssal_rift(rift_sy, ra['hue_shift'])
        if rb is not ra and rb['rift_breakthrough']:
            rift_sy = (rb['index'] * self.__zone_h + self.__zone_h * 0.12) - self.__cam_depth
            if -10.0 <= rift_sy <= h + 10.0:
                self.__render_abyssal_rift(rift_sy, rb['hue_shift'])

    def __render_kelp_forest(self, dom: dict[str, Any], alpha: float):
        w = self.__w
        now = self.__time
        k_dark = dom['kelp_dark']
        k_lit = dom['kelp_lit']
        k_alb = dom['kelp_alb']

        wd = self.__kelp_par * _F32(self.__cam_depth) + self.__rows_f[np.newaxis, :]
        sway = (
            np.sin(wd * _F32(0.22) - _F32(now * 1.85) + self.__kelp_fi_17) * _F32(1.8 * self.__sx)
            + np.cos(wd * _F32(0.09) + _F32(now * 0.9) + self.__kelp_fi_f) * _F32(0.9 * self.__sx)
        )
        sx_all = np.rint(self.__kelp_base_x + sway).astype(np.intp)
        blade_phase = np.floor(wd * _F32(0.55)).astype(np.int32)
        has_blade_all = (blade_phase & 1) == 0
        b_side_all = np.where((((blade_phase >> 1) + self.__kelp_fi_i) & 1) == 0, 1, -1)

        cflat = self.__canvas_flat
        aflat = self.__albedo_flat
        wide = (w >= 48)

        for f_idxs, ys_flat, l_mult, st_mult, lf_mult, do_outer in (
            (self.__kelp_bg_idx, self.__kelp_bg_ys, 0.62, 0.75, 0.68, False),
            (self.__kelp_fg_idx, self.__kelp_fg_ys, 0.94, 1.0, 1.0, wide),
        ):
            layer_a = alpha * l_mult
            if layer_a <= 0.01:
                continue
            sxs = sx_all[f_idxs].ravel()
            in_b = (sxs >= 0) & (sxs < w)
            if not in_b.any():
                continue

            idx_st = ys_flat[in_b] * w + sxs[in_b]
            a_st = _F32(min(1.0, layer_a))
            cflat[idx_st] = cflat[idx_st] * (_ONE - a_st) + (k_dark * _F32(st_mult) * a_st)
            aflat[idx_st] = np.maximum(aflat[idx_st], k_alb * _F32(layer_a * 0.75))

            hb = has_blade_all[f_idxs].ravel() & in_b
            if hb.any():
                bs = b_side_all[f_idxs].ravel()[hb]
                lx = sxs[hb] + bs
                ys_b = ys_flat[hb]
                ok_l = (lx >= 0) & (lx < w)
                if ok_l.any():
                    lx_v = lx[ok_l]
                    ys_lv = ys_b[ok_l]
                    idx_lf = ys_lv * w + lx_v
                    a_lf = _F32(min(1.0, layer_a * 0.9))
                    col_lf = k_lit * _F32(lf_mult)
                    cflat[idx_lf] = cflat[idx_lf] * (_ONE - a_lf) + (col_lf * a_lf)
                    aflat[idx_lf] = np.maximum(aflat[idx_lf], k_alb * _F32(layer_a))

                    if do_outer:
                        lx2 = lx_v + bs[ok_l]
                        ok_l2 = (lx2 >= 0) & (lx2 < w)
                        if ok_l2.any():
                            idx_l2 = ys_lv[ok_l2] * w + lx2[ok_l2]
                            a_l2 = _F32(min(1.0, layer_a * 0.65))
                            cflat[idx_l2] = cflat[idx_l2] * (_ONE - a_l2) + (col_lf * _F32(0.78) * a_l2)

    def __render_shipwreck(
        self, dom: dict[str, Any], center_sy: float, side: int, alpha: float
    ):
        """Draw a haunting canted wooden shipwreck hull + broken mast; details light up under searchlight!"""
        w, h = self.__w, self.__h
        tpl = self.__wreck_templates[side]
        hull_amb = dom['wreck_hull_amb']
        hull_rim = dom['wreck_hull_rim']
        wood_alb = dom['wreck_wood_alb']
        plank_dark = dom['wreck_plank_dark']
        sail_amb = dom['wreck_sail_amb']

        py_all = np.rint(_F32(center_sy) + tpl['dy']).astype(np.intp)
        ok = (py_all >= 0) & (py_all < h)
        if ok.any():
            px_v = tpl['px'][ok]
            py_v = py_all[ok]
            amb = hull_amb[np.newaxis, :] * tpl['amb_sh'][ok][:, np.newaxis]
            amb[tpl['is_deck'][ok]] = hull_rim
            is_port = tpl['is_port'][ok]
            amb[is_port] = self.__porthole_amb
            alb = np.where(tpl['is_seam'][ok][:, np.newaxis], plank_dark, wood_alb)
            alb[is_port] = self.__brass_alb

            a_h = _F32(min(1.0, alpha * 0.94))
            idx = py_v * w + px_v
            self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_h) + amb * a_h
            self.__albedo_flat[idx] = alb * _F32(alpha)
            self.__solid_flat[idx] = np.maximum(self.__solid_flat[idx], _F32(alpha))

        m_py = np.rint(_F32(center_sy) + tpl['mast_dy']).astype(np.intp)
        m_ok = (m_py >= 0) & (m_py < h)
        if m_ok.any():
            idx = m_py[m_ok] * w + tpl['mast_px'][m_ok]
            a_m = _F32(min(1.0, alpha * 0.92))
            self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_m) + (hull_rim * _F32(0.9) * a_m)
            self.__albedo_flat[idx] = wood_alb * _F32(0.9 * alpha)
            self.__solid_flat[idx] = np.maximum(self.__solid_flat[idx], _F32(alpha * 0.9))

        yard_y = int(round(center_sy + tpl['yard_off']))
        if 0 <= yard_y < h and tpl['yard_px'].size > 0:
            y_px = tpl['yard_px']
            a_y = _F32(min(1.0, alpha * 0.9))
            self.__canvas[yard_y, y_px] = self.__canvas[yard_y, y_px] * (_ONE - a_y) + (hull_rim * _F32(0.85) * a_y)
            self.__albedo[yard_y, y_px] = wood_alb * _F32(0.85 * alpha)

        if tpl['shred_dy'].size > 0:
            s_py = yard_y + tpl['shred_dy']
            flutter = np.sin(_F32(self.__time * 2.4) + tpl['shred_ox_09']) * _F32(0.7)
            s_px = np.rint(tpl['shred_base_x'] + flutter * tpl['shred_frac']).astype(np.intp)
            s_ok = (s_px >= 0) & (s_px < w) & (s_py >= 0) & (s_py < h)
            if s_ok.any():
                idx = s_py[s_ok] * w + s_px[s_ok]
                a_s = _F32(min(1.0, alpha * 0.72))
                self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_s) + (sail_amb * a_s)
                self.__albedo_flat[idx] = self.__sail_alb_base * _F32(alpha * 0.75)

    def __render_hydrothermal_vents(self, dom: dict[str, Any], alpha: float):
        """Black-smoker hydrothermal chimneys on trench ledges belching dark smoke plumes."""
        w, h = self.__w, self.__h
        now = self.__time
        step_d = 20.0 * self.__sy
        d_cur = math.floor((self.__cam_depth - 6.0) / step_d) * step_d
        d_end = self.__cam_depth + h + 8.0

        vent_mouths: list[tuple[float, float, int]] = []
        wl = self.__wall_left
        wr = self.__wall_right
        a_ch = _F32(min(1.0, alpha * 0.96))
        chim_amb_a = self.__chim_amb * a_ch
        chim_alb = self.__vent_chim_alb * _F32(alpha)
        alpha_f = _F32(alpha)
        throat_c = dom['vent_throat_col']
        side_mul = self.__vent_throat_side_mul

        ch_px_l: list[np.ndarray] = []
        ch_py_l: list[np.ndarray] = []
        ch_am_l: list[np.ndarray] = []
        thr_x: list[float] = []
        thr_y: list[float] = []
        thr_rgb: list[np.ndarray] = []

        while d_cur < d_end:
            sy = d_cur - self.__cam_depth
            vi = int(round(d_cur / step_d))
            side = -1 if (vi % 2 == 0) else 1
            iy = max(0, min(h - 1, int(round(sy))))
            wall_x = float(wl[iy] if side < 0 else wr[iy])
            inward = 1.0 if side < 0 else -1.0
            vx = wall_x + inward * (2.2 * self.__sx)
            vent_mouths.append((vx, sy, side))

            ch_px_l.append(_F32(vx) + self.__chim_ox)
            ch_py_l.append(_F32(sy) + self.__chim_dy)
            ch_am_l.append(chim_amb_a)

            glow_p = (0.78 + 0.22 * math.sin(now * 4.5 + vi * 2.3)) * alpha
            tc_g = throat_c * _F32(glow_p)
            tc_side = tc_g * side_mul
            thr_x.extend((vx, vx - 0.8, vx + 0.8))
            thr_y.extend((sy - 0.2, sy + 0.2, sy + 0.2))
            thr_rgb.extend((tc_g, tc_side, tc_side))
            d_cur += step_d

        if ch_px_l:
            px = np.rint(np.concatenate(ch_px_l)).astype(np.intp)
            py = np.rint(np.concatenate(ch_py_l)).astype(np.intp)
            am = np.concatenate(ch_am_l)
            ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if ok.any():
                idx = py[ok] * w + px[ok]
                self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_ch) + am[ok]
                self.__albedo_flat[idx] = chim_alb
                self.__solid_flat[idx] = np.maximum(self.__solid_flat[idx], alpha_f)

        if thr_x:
            self.__sp_xs.append(np.array(thr_x, dtype=_F32))
            self.__sp_ys.append(np.array(thr_y, dtype=_F32))
            self.__sp_rgbs.append(np.stack(thr_rgb))
            self.__sp_exact = True

        if vent_mouths:
            sm_ix_l: list[np.ndarray] = []
            sm_iy_l: list[np.ndarray] = []
            sm_ag_l: list[np.ndarray] = []
            rise_scale = _F32(14.5 * self.__sy)
            now22 = _F32(now * 2.2)
            for vx, vy, side in vent_mouths:
                idxs = self.__vp_smoke_l if side == -1 else self.__vp_smoke_r
                ages = self.__vp_age[idxs]
                seeds = self.__vp_seed[idxs]
                drifts = self.__vp_drift[idxs]
                sm_ix_l.append(_F32(vx) + np.sin(now22 + seeds + ages * _F32(4.2)) * (_F32(1.6) + ages * _F32(2.4)) + drifts * ages * _F32(1.4))
                sm_iy_l.append(_F32(vy - 0.8) - ages * rise_scale)
                sm_ag_l.append(ages)

            ix = np.rint(np.concatenate(sm_ix_l)).astype(np.intp)
            iy = np.rint(np.concatenate(sm_iy_l)).astype(np.intp)
            ag_all = np.concatenate(sm_ag_l)
            ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            if ok.any():
                ag = ag_all[ok]
                fade = (_ONE - ag) * np.sin(np.minimum(_ONE, ag * _F32(4.0)) * _F32(math.pi * 0.5)) * alpha_f
                a_sm = np.minimum(_ONE, fade * _F32(0.78))
                vis = a_sm > _F32(0.01)
                if vis.any():
                    ag_v = ag[vis]
                    heat = np.maximum(_ZERO, _ONE - ag_v * _F32(2.8))
                    idx = iy[ok][vis] * w + ix[ok][vis]
                    a_v = a_sm[vis][:, np.newaxis]
                    sm_col = np.empty((ag_v.size, 3), dtype=_F32)
                    sm_col[:, 0] = _F32(32.0) + _F32(95.0) * heat
                    sm_col[:, 1] = _F32(24.0) + _F32(38.0) * heat
                    sm_col[:, 2] = _F32(28.0) + _F32(8.0) * heat
                    self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_v) + sm_col * a_v
                    self.__albedo_flat[idx] = np.maximum(
                        self.__albedo_flat[idx],
                        self.__vent_smoke_alb[np.newaxis, :] * (fade[vis] * _F32(0.85))[:, np.newaxis],
                    )

    def __render_crystal_arch(self, dom: dict[str, Any], arch_sy: float, alpha: float):
        """Glowing mineral stalactite/crystal arch at the entrance of the Subterranean Crystal Sea."""
        w, h = self.__w, self.__h
        c_aq = dom['carch_aq']
        c_am = dom['carch_am']
        c_rock = dom['carch_rock']
        c_alb = dom['carch_alb'] * _F32(alpha)

        y0 = np.rint(_F32(arch_sy) + self.__carch_top_off).astype(np.intp)
        y1 = np.rint(_F32(arch_sy) + self.__carch_bot_clamped_off).astype(np.intp)
        ymin = max(0, int(y0.min()))
        ymax = min(h - 1, int(y1.max()))
        if ymin <= ymax:
            gy_sub = self.__rows_i[ymin : ymax + 1, np.newaxis]
            mask = (gy_sub >= y0[np.newaxis, :]) & (gy_sub <= y1[np.newaxis, :])
            wy, wx = np.nonzero(mask)
            if wy.size > 0:
                py = wy + ymin
                is_edge = (py == y0[wx]) | (py == y1[wx])
                edge_aq = self.__carch_is_aq[wx]
                col = np.empty((wy.size, 3), dtype=_F32)
                col[:] = c_rock
                col[is_edge & edge_aq] = c_aq
                col[is_edge & (~edge_aq)] = c_am
                a_arr = np.where(is_edge, _F32(min(1.0, alpha * 0.92)), _F32(min(1.0, alpha * 0.85)))
                idx = py * w + wx
                a_col = a_arr[:, np.newaxis]
                self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_col) + col * a_col
                self.__albedo_flat[idx] = c_alb
                self.__solid_flat[idx] = np.maximum(self.__solid_flat[idx], a_arr)

        if self.__carch_st_x.size > 0:
            st_x = self.__carch_st_x
            st_py = y1[st_x] + self.__carch_st_k
            ok = (st_py >= 0) & (st_py < h)
            if ok.any():
                idx = st_py[ok] * w + st_x[ok]
                st_col = np.where(self.__carch_st_aq[ok, np.newaxis], c_aq, c_am) * self.__carch_st_fade[ok]
                a_s = _F32(min(1.0, alpha * 0.9))
                self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_s) + st_col * a_s

    def __render_atlantean_ruins(self, dom: dict[str, Any], alpha: float):
        """Ancient fluted marble/obsidian columns, mossy archways, and carved obelisks."""
        w, h = self.__w, self.__h
        zone_start = dom['index'] * self.__zone_h
        col_amb = dom['ruins_amb']
        marble_alb = dom['ruins_marble_alb']
        moss_amb = dom['ruins_moss_amb']
        moss_alb = dom['ruins_moss_alb']
        alpha_f = _F32(alpha)

        # 1. Grand Mossy Stone Archways spanning the background at 26% and 70% of the zone
        arch_s0 = (zone_start + self.__zone_h * 0.26) - self.__cam_depth
        arch_s1 = (zone_start + self.__zone_h * 0.70) - self.__cam_depth
        if (-8.0 <= arch_s0 <= h + 10.0) or (-8.0 <= arch_s1 <= h + 10.0):
            a_arch = _F32(min(1.0, alpha * 0.88))
            inv_arch = _ONE - a_arch
            sol_arch = _F32(alpha * 0.85)
            a_moss = _F32(min(1.0, alpha * 0.78))
            inv_moss = _ONE - a_moss
            moss_amb_a = moss_amb * a_moss
            moss_alb_a = moss_alb * _F32(alpha * 0.8)
            arch_key = self.__ruins_arch_key[:, np.newaxis]
            arch_c_a = np.where(arch_key, col_amb * _F32(1.25), col_amb * _F32(0.95)) * a_arch
            arch_alb_a = np.where(arch_key, marble_alb * _F32(0.95), marble_alb * _F32(0.78)) * alpha_f

            for arch_sy in (arch_s0, arch_s1):
                if -8.0 <= arch_sy <= h + 10.0:
                    base_vy = _F32(arch_sy) + self.__ruins_arch_voff
                    for oy in range(self.__ruins_arch_thick):
                        py = np.rint(base_vy + _F32(oy)).astype(np.intp)
                        ok = (py >= 0) & (py < h)
                        if ok.any():
                            idx = py[ok] * w + self.__ruins_arch_x[ok]
                            self.__canvas_flat[idx] = self.__canvas_flat[idx] * inv_arch + arch_c_a[ok]
                            self.__albedo_flat[idx] = arch_alb_a[ok]
                            self.__solid_flat[idx] = np.maximum(self.__solid_flat[idx], sol_arch)

                    m_py = np.rint(_F32(arch_sy) + self.__ruins_moss_voff).astype(np.intp)
                    m_ok = (m_py >= 0) & (m_py < h)
                    if m_ok.any():
                        idx = m_py[m_ok] * w + self.__ruins_moss_x[m_ok]
                        self.__canvas_flat[idx] = self.__canvas_flat[idx] * inv_moss + moss_amb_a
                        self.__albedo_flat[idx] = moss_alb_a

        # 2. Monumental Fluted Classical Columns: ALL visible columns batched into ONE flat write!
        period = 28.0 * self.__sy
        full_a = (alpha >= 0.999)
        idx_l: list[np.ndarray] = []
        amb_l: list[np.ndarray] = []
        alb_l: list[np.ndarray] = []

        for phase_off, col_h, rel_offs, row_ptr, amb_arr, amb_94, alb_arr in dom['ruins_col_flats']:
            ch_rows = row_ptr.size - 1
            d_cur = math.floor((self.__cam_depth - col_h) / period) * period + phase_off
            d_end = self.__cam_depth + h + col_h
            use_amb = amb_94 if full_a else amb_arr
            while d_cur < d_end:
                top_sy = d_cur - self.__cam_depth
                if top_sy + col_h >= 0.0 and top_sy < h:
                    top_i = int(round(top_sy))
                    r0 = 0 if top_i >= 0 else -top_i
                    r1 = ch_rows if (top_i + ch_rows <= h) else (h - top_i)
                    if r0 < r1:
                        p0 = int(row_ptr[r0])
                        p1 = int(row_ptr[r1])
                        if p0 < p1:
                            idx_l.append(rel_offs[p0:p1] + top_i * w)
                            amb_l.append(use_amb[p0:p1])
                            alb_l.append(alb_arr[p0:p1])
                d_cur += period

        if idx_l:
            idx_all = idx_l[0] if len(idx_l) == 1 else np.concatenate(idx_l)
            amb_all = amb_l[0] if len(amb_l) == 1 else np.concatenate(amb_l)
            alb_all = alb_l[0] if len(alb_l) == 1 else np.concatenate(alb_l)
            if full_a:
                self.__canvas_flat[idx_all] = self.__canvas_flat[idx_all] * _F32(0.06) + amb_all
                self.__albedo_flat[idx_all] = alb_all
                self.__solid_flat[idx_all] = _ONE
            else:
                a_col = _F32(min(1.0, alpha * 0.94))
                self.__canvas_flat[idx_all] = self.__canvas_flat[idx_all] * (_ONE - a_col) + amb_all * a_col
                self.__albedo_flat[idx_all] = alb_all * alpha_f
                self.__solid_flat[idx_all] = np.maximum(self.__solid_flat[idx_all], alpha_f)

    def __render_abyssal_rift(self, rift_sy: float, hue_shift: float):
        """Glowing prismatic dimensional rift arch marking each new infinite procedural epoch."""
        w, h = self.__w, self.__h
        now = self.__time
        r1, g1, b1 = hsv_to_rgb((hue_shift + now * 0.12) % 1.0, 0.85, 1.0)
        r2, g2, b2 = hsv_to_rgb((hue_shift + 0.42 + now * 0.12) % 1.0, 0.85, 1.0)
        c1 = np.array([r1 * 255.0, g1 * 255.0, b1 * 255.0], dtype=_F32)
        c2 = np.array([r2 * 255.0, g2 * 255.0, b2 * 255.0], dtype=_F32)

        arch_y = _F32(rift_sy) + self.__rift_curve + np.sin(self.__rift_x_055 + _F32(now * 4.5)) * _F32(0.7)
        pulse = _F32(0.72) + _F32(0.28) * np.sin(_F32(now * 6.0) + self.__rift_x_040)
        s_mix = (_F32(0.5) + _F32(0.5) * np.sin(self.__rift_x_025 + _F32(now * 2.5)))[:, np.newaxis]
        col = c1 * s_mix + c2 * (_ONE - s_mix)

        bm = self.__rift_band_mask
        bx = self.__rift_band_x
        by_base = arch_y[bm]
        b_col = col[bm]
        b_col_p = b_col * (pulse[bm] * _F32(0.95))[:, np.newaxis]
        b_alb = b_col * _F32(0.85)
        border_a = self.__rift_border_col * _F32(0.85)

        py0 = np.rint(by_base).astype(np.intp)
        ok0 = (py0 >= 0) & (py0 < h)
        if ok0.any():
            idx0 = py0[ok0] * w + bx[ok0]
            self.__canvas_flat[idx0] = np.minimum(_C255, self.__canvas_flat[idx0] + b_col_p[ok0])

        py_b = np.rint(by_base[np.newaxis, :] + self.__rift_oy_4).astype(np.intp).ravel()
        ok_b = (py_b >= 0) & (py_b < h)
        if ok_b.any():
            idx_b = py_b[ok_b] * w + self.__rift_band_x4[ok_b]
            self.__canvas_flat[idx_b] = self.__canvas_flat[idx_b] * _F32(0.15) + border_a
            self.__albedo_flat[idx_b] = np.broadcast_to(b_alb[np.newaxis, :, :], (4, bx.size, 3)).reshape(-1, 3)[ok_b]

        vm = self.__rift_veil_mask
        if vm.any():
            self.__sp_xs.append(self.__rift_veil_x)
            self.__sp_ys.append(arch_y[vm])
            self.__sp_rgbs.append(col[vm] * (pulse[vm] * _F32(0.65))[:, np.newaxis])
            self.__sp_exact = True

    # ------------------------------------------------------------------
    # MARINE CREATURES (FISH, MANTA RAY, ANGLERFISH BODIES)
    # ------------------------------------------------------------------

    def __render_creatures(
        self, ra: dict[str, Any], rb: dict[str, Any], rw: dict[str, float]
    ):
        w, h = self.__w, self.__h
        now = self.__time

        # 1. Schools of Neon Tropical Fish (Coral Shallows) & Silver Lanternfish (Twilight)
        coral_w = rw.get('coral', 0.0)
        twi_w = rw.get('twilight', 0.0)
        if coral_w > 0.03:
            dom = self.__dominant_realm('coral', ra, rb)
            min_fy = _F32(max(1.5, -self.__cam_depth + 1.5))
            vis = self.__fish_y >= min_fy
            if vis.any():
                fx = self.__fish_x[vis]
                fy = self.__fish_y[vis]
                fd = self.__fish_dir[vis]
                wag = np.sin(_F32(now * 14.0) + self.__fish_phase[vis]) * _F32(0.45)
                # Body & tail are 1.0px apart (distinct x0 -> safe to batch together!)
                nv = fx.size
                as_bt = np.empty(2 * nv, dtype=_F32)
                as_bt[:nv] = _F32(coral_w * 0.96)
                as_bt[nv:] = _F32(coral_w * 0.88)
                self.__blend_subpixels_batch_varalpha(
                    np.concatenate((fx, fx - fd)),
                    np.concatenate((fy, fy + wag)),
                    np.concatenate((dom['fish_cols'][vis], dom['fish_cols_tail'][vis])),
                    as_bt,
                )
                # Highlight + big dorsal drawn cleanly over body (no same-pass collision with body!)
                big_vis = vis & self.__fish_big
                if big_vis.any():
                    nb = int(big_vis.sum())
                    as_hb = np.empty(nv + nb, dtype=_F32)
                    as_hb[:nv] = _F32(coral_w * 0.92)
                    as_hb[nv:] = _F32(coral_w * 0.82)
                    self.__blend_subpixels_batch_varalpha(
                        np.concatenate((fx + fd * _F32(0.9), self.__fish_x[big_vis])),
                        np.concatenate((fy, self.__fish_y[big_vis] - _F32(0.7))),
                        np.concatenate((dom['fish_cols_hi'][vis], dom['fish_cols_big'][big_vis])),
                        as_hb,
                    )
                else:
                    self.__blend_subpixels_batch(fx + fd * _F32(0.9), fy, dom['fish_cols_hi'][vis], _F32(coral_w * 0.92))

        if twi_w > 0.03:
            dom = self.__dominant_realm('twilight', ra, rb)
            fx = self.__fish_x
            fy = self.__fish_y
            fd = self.__fish_dir
            n_f = self.__n_fish
            cs_2 = np.empty((2 * n_f, 3), dtype=_F32)
            cs_2[:n_f] = dom['twi_silv_body']
            cs_2[n_f:] = dom['twi_silv_tail']
            as_2 = np.empty(2 * n_f, dtype=_F32)
            as_2[:n_f] = _F32(twi_w * 0.86)
            as_2[n_f:] = _F32(twi_w * 0.75)
            self.__blend_subpixels_batch_varalpha(
                np.concatenate((fx, fx - fd)),
                np.concatenate((fy, fy)),
                cs_2,
                as_2,
            )
            tw = (_F32(0.65) + _F32(0.35) * np.sin(_F32(now * 6.5) + self.__fish_phase)) * _F32(twi_w * 0.85)
            self.__sp_xs.append(fx + fd * _F32(0.5))
            self.__sp_ys.append(fy + _F32(0.3))
            self.__sp_rgbs.append(tw[:, np.newaxis] * dom['twi_phot'])

        # 2. Graceful Gliding Manta Ray Silhouette (Twilight Zone!)
        if twi_w > 0.04:
            dom = self.__dominant_realm('twilight', ra, rb)
            mt = self.__manta
            mx, my = float(mt['x']), float(mt['y'])
            d = float(mt['dir'])
            flap = math.sin(mt['phase'])
            m_amb = dom['manta_amb']
            m_rim = dom['manta_rim']
            m_alb = dom['manta_alb']

            wing_y = _F32(my) + _F32(flap) * self.__manta_fw2 + self.__manta_ybase
            wing_px = np.rint(_F32(mx) + self.__manta_wx * _F32(d)).astype(np.intp)
            w_col = self.__manta_w_col
            pxs = wing_px[w_col]
            pys = np.rint(wing_y[w_col] + self.__manta_w_ty).astype(np.intp)
            ok = (pxs >= 0) & (pxs < w) & (pys >= 0) & (pys < h)
            if ok.any():
                idx = pys[ok] * w + pxs[ok]
                is_top = self.__manta_w_top[ok][:, np.newaxis]
                a_m = _F32(min(1.0, twi_w * 0.96))
                c_m = np.where(is_top, m_rim, m_amb) * a_m
                alb_m = np.where(is_top, m_alb * _F32(0.78 * twi_w), m_alb * _F32(twi_w))
                self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_m) + c_m
                self.__albedo_flat[idx] = alb_m
                self.__solid_flat[idx] = np.maximum(self.__solid_flat[idx], _F32(twi_w * 0.92))

            nose_x = int(round(mx + d * (self.__manta_span * 0.35 + 1.5)))
            nose_y = int(round(my - 0.5))
            if 0 <= nose_x < w and 0 <= nose_y < h:
                a_n = _F32(min(1.0, twi_w * 0.85))
                self.__canvas[nose_y, nose_x] = self.__canvas[nose_y, nose_x] * (_ONE - a_n) + m_rim * a_n

            txs = np.rint(_F32(mx) - _F32(d) * (_F32(self.__manta_span * 0.45) + self.__manta_tk)).astype(np.intp)
            tys = np.rint(_F32(my + 0.4) + np.sin(_F32(mt['phase']) - self.__manta_tk * _F32(0.62)) * _F32(0.95)).astype(np.intp)
            t_ok = (txs >= 0) & (txs < w) & (tys >= 0) & (tys < h)
            if t_ok.any():
                idx = tys[t_ok] * w + txs[t_ok]
                a_t = np.minimum(_ONE, self.__manta_tail_alpha[t_ok] * _F32(twi_w))[:, np.newaxis]
                self.__canvas_flat[idx] = self.__canvas_flat[idx] * (_ONE - a_t) + (m_rim * _F32(0.68)) * a_t
                self.__albedo_flat[idx] = m_alb * _F32(0.68 * twi_w)

        # 3. Eerie Anglerfish Silhouettes in Hadal Trench
        trench_w = rw.get('trench', 0.0)
        if trench_w > 0.04:
            dom = self.__dominant_realm('trench', ra, rb)
            body_amb = self.__angler_body_amb
            body_alb = dom['angler_body_alb'] * _F32(trench_w)
            fin_alb = dom['angler_fin_alb'] * _F32(trench_w)
            teeth_alb = self.__angler_teeth_alb * _F32(trench_w)
            bw, bh = self.__angler_bw, self.__angler_bh
            gh, gw = 2 * bh + 1, 2 * bw + 1
            a_ang = _F32(min(1.0, trench_w * 0.92))
            inv_ang = _ONE - a_ang
            amb_a = body_amb * a_ang
            a_tail = _F32(min(1.0, trench_w * 0.85))
            inv_tail = _ONE - a_tail
            amb_tail = body_amb * a_tail
            tw_f = _F32(trench_w)

            for i in range(self.__n_anglers):
                ax = float(self.__ang_x[i])
                ay = float(self.__ang_y[i])
                d = 1 if self.__ang_dir[i] >= 0.0 else -1
                ix, iy = int(round(ax)), int(round(ay))
                body_m, tooth_m = self.__angler_masks[d]

                y_top, x_left = iy - bh, ix - bw
                cy0, cy1 = max(0, y_top), min(h, y_top + gh)
                cx0, cx1 = max(0, x_left), min(w, x_left + gw)
                if cy0 < cy1 and cx0 < cx1:
                    sy0, sy1 = cy0 - y_top, cy1 - y_top
                    sx0, sx1 = cx0 - x_left, cx1 - x_left
                    bm_s = body_m[sy0:sy1, sx0:sx1]
                    tm_s = tooth_m[sy0:sy1, sx0:sx1]
                    c_s = self.__canvas[cy0:cy1, cx0:cx1]
                    a_s = self.__albedo[cy0:cy1, cx0:cx1]
                    s_s = self.__solid_mask[cy0:cy1, cx0:cx1]
                    c_s[bm_s] = c_s[bm_s] * inv_ang + amb_a
                    a_s[bm_s] = body_alb
                    if tm_s.any():
                        a_s[tm_s] = teeth_alb
                    s_s[bm_s] = np.maximum(s_s[bm_s], tw_f)

                tail_x = int(round(ax - d * (bw + 1)))
                if 0 <= tail_x < w:
                    tail_wag = int(round(math.sin(float(self.__ang_phase[i]) * 2.5) * 0.7))
                    ty0 = max(0, int(round(ay - 1 + tail_wag)))
                    ty1 = min(h, int(round(ay + 1 + tail_wag)) + 1)
                    if ty0 < ty1:
                        self.__canvas[ty0:ty1, tail_x] = self.__canvas[ty0:ty1, tail_x] * inv_tail + amb_tail
                        self.__albedo[ty0:ty1, tail_x] = fin_alb

    # ------------------------------------------------------------------
    # SELF-LUMINOUS OVERLAYS (JELLYFISH, ANGLER LURES, EMBERS, EELS, RUNES)
    # ------------------------------------------------------------------

    def __render_luminous_overlays(
        self, ra: dict[str, Any], rb: dict[str, Any], rw: dict[str, float]
    ):
        w, h = self.__w, self.__h
        now = self.__time

        # 1. Pulsing Neon Translucent Bioluminescent Jellyfish (SoA batched per size group!)
        jelly_w = rw.get('jellyfish', 0.0)
        if jelly_w > 0.02:
            dom = self.__dominant_realm('jellyfish', ra, rb)
            j_bells = dom['jelly_bells']
            j_tents = dom['jelly_tents']
            j_cores = dom['jelly_cores']
            can = self.__canvas
            jw_f = _F32(jelly_w)

            for sz in (2, 1):
                g_idx = self.__j_idx_by_sz[sz]
                if g_idx.size == 0:
                    continue
                jys_g = self.__j_y[g_idx]
                vis_m = (jys_g >= _F32(-6.0)) & (jys_g <= _F32(h + 7.0))
                if not vis_m.any():
                    continue
                idx_v = g_idx[vis_m]
                nv = idx_v.size
                tpl = self.__jelly_tpl[sz]
                jxs = self.__j_x[idx_v]
                jys = jys_g[vis_m]
                p_phs = self.__j_pulse_p[idx_v]
                p_spds = self.__j_pulse_spd[idx_v]
                p_idxs = self.__j_pal_idx[idx_v]

                pulses = np.sin(_F32(now) * p_spds + p_phs)
                contracts = _F32(0.84) + _F32(0.22) * pulses
                brights = (_F32(0.86) + _F32(0.22) * np.maximum(_ZERO, pulses)) * jw_f
                bells = j_bells[p_idxs]
                tents = j_tents[p_idxs]
                cores = j_cores[p_idxs]

                bell_rx = _F32(2.6 if sz == 2 else 1.5) * contracts
                bell_ry = _F32(2.1 if sz == 2 else 1.3) / np.maximum(_F32(0.80), contracts)
                inv_rx2 = (_ONE / ((bell_rx + _F32(1.9)) ** 2))[:, np.newaxis, np.newaxis]
                inv_ry2 = (_ONE / ((bell_ry + _F32(1.6)) ** 2))[:, np.newaxis, np.newaxis]
                d2 = tpl['ox_sq'][np.newaxis, :, :] * inv_rx2 + tpl['oy_p06_sq'][np.newaxis, :, :] * inv_ry2
                u_h = np.maximum(_ZERO, _ONE - d2)
                auras = (u_h ** _F32(1.6)) * (brights * _F32(0.34))[:, np.newaxis, np.newaxis]
                halos = auras[:, :, :, np.newaxis] * bells[:, np.newaxis, np.newaxis, :]

                domes = np.minimum(_C255, bells[:, np.newaxis, np.newaxis, :] * tpl['d_scale'][np.newaxis, :, :, np.newaxis]) * brights[:, np.newaxis, np.newaxis, np.newaxis]
                by_lim = tpl['by_lim']
                bx_lim = tpl['bx_lim']
                domes[:, by_lim - 1, bx_lim, :] = cores * brights[:, np.newaxis]

                rad_x = tpl['rad_x']
                rad_y = tpl['rad_y']
                d_mask = tpl['d_mask']
                ixs = np.rint(jxs).astype(np.intp)
                iys = np.rint(jys).astype(np.intp)
                for k in range(nv):
                    ix, iy = int(ixs[k]), int(iys[k])
                    hy_top, hx_left = iy - rad_y, ix - rad_x
                    cy0, cy1 = max(0, hy_top), min(h, hy_top + 2 * rad_y + 1)
                    cx0, cx1 = max(0, hx_left), min(w, hx_left + 2 * rad_x + 1)
                    if cy0 < cy1 and cx0 < cx1:
                        can[cy0:cy1, cx0:cx1] += halos[k, cy0 - hy_top : cy1 - hy_top, cx0 - hx_left : cx1 - hx_left]

                    dy_top, dx_left = iy - by_lim, ix - bx_lim
                    cy0, cy1 = max(0, dy_top), min(h, dy_top + by_lim + 1)
                    cx0, cx1 = max(0, dx_left), min(w, dx_left + 2 * bx_lim + 1)
                    if cy0 < cy1 and cx0 < cx1:
                        sy0, sy1 = cy0 - dy_top, cy1 - dy_top
                        sx0, sx1 = cx0 - dx_left, cx1 - dx_left
                        dm = d_mask[sy0:sy1, sx0:sx1]
                        c_s = can[cy0:cy1, cx0:cx1]
                        c_s[dm] = np.minimum(_C255, c_s[dm] * _F32(0.35) + domes[k, sy0:sy1, sx0:sx1][dm])

                wig = np.sin((_F32(now * 4.6) + p_phs)[:, np.newaxis, np.newaxis] + tpl['t_ti_ph'][np.newaxis, :, :]) * tpl['t_amp'][np.newaxis, :, :]
                tx = jxs[:, np.newaxis, np.newaxis] + tpl['t_offsets'][np.newaxis, :, :] * contracts[:, np.newaxis, np.newaxis] + wig
                ty = jys[:, np.newaxis, np.newaxis] + tpl['t_dy'][np.newaxis, :, :]
                tf = (tpl['t_fade'][np.newaxis, :, :] * brights[:, np.newaxis, np.newaxis])[:, :, :, np.newaxis] * tents[:, np.newaxis, np.newaxis, :]
                self.__sp_xs.append(tx.ravel())
                self.__sp_ys.append(ty.ravel())
                self.__sp_rgbs.append(tf.reshape(-1, 3))
                self.__sp_exact = True

        # 2. Hadal Trench: Glowing Anglerfish Lures & Superheated Rising Vent Embers!
        trench_w = rw.get('trench', 0.0)
        if trench_w > 0.03:
            dom = self.__dominant_realm('trench', ra, rb)
            lures_pal = dom['angler_lures']
            tw_f = _F32(trench_w)

            # Vectorized angler lures (all anglers in 1 tiny array op!)
            ax = self.__ang_x
            ay = self.__ang_y
            ad = np.where(self.__ang_dir >= _ZERO, _ONE, _F32(-1.0))
            bob = np.sin(self.__ang_phase * _F32(2.2)) * _F32(0.65)
            lx = ax + ad * _F32(4.6 if w >= 48 else 2.8)
            ly = ay - _F32(1.8 if h >= 24 else 1.2) + bob
            sx_a = ax + ad * _F32(2.6 if w >= 48 else 1.6)
            sy_a = ay - _F32(2.3 if h >= 24 else 1.4) + bob * _F32(0.4)
            ex_a = ax + ad * _F32(1.2 if w >= 48 else 0.7)
            ey_a = ay - _F32(0.7 if h >= 24 else 0.4)

            lc = lures_pal[self.__ang_lure_idx]  # (n_ang, 3)
            pulse = ((_F32(0.74) + _F32(0.26) * np.sin(_F32(now * 5.2) + self.__ang_phase)) * tw_f)[:, np.newaxis]
            lc_core = np.minimum(_C255, lc + _F32(55.0)) * pulse
            lc_halo = lc * (_F32(0.34) * pulse)
            eye_col = np.broadcast_to(
                np.array([255.0 * 0.55 * trench_w, 90.0 * 0.55 * trench_w, 40.0 * 0.55 * trench_w], dtype=_F32),
                (self.__n_anglers, 3),
            )
            self.__sp_xs.append(np.concatenate((sx_a, lx, lx - _ONE, lx + _ONE, lx, lx, ex_a)))
            self.__sp_ys.append(np.concatenate((sy_a, ly, ly, ly, ly - _ONE, ly + _ONE, ey_a)))
            self.__sp_rgbs.append(np.concatenate((lc * (_F32(0.25) * pulse), lc_core, lc_halo, lc_halo, lc_halo, lc_halo, eye_col)))
            self.__sp_exact = True

            step_d = 20.0 * self.__sy
            d_cur = math.floor((self.__cam_depth - 6.0) / step_d) * step_d
            d_end = self.__cam_depth + h + 8.0
            e_col = dom['vent_ember_col']
            wl = self.__wall_left
            wr = self.__wall_right
            now38 = _F32(now * 3.8)
            now12 = _F32(now * 12.0)
            rise16 = _F32(16.0 * self.__sy)

            while d_cur < d_end:
                sy = d_cur - self.__cam_depth
                vi = int(round(d_cur / step_d))
                side = -1 if (vi % 2 == 0) else 1
                iy = max(0, min(h - 1, int(round(sy))))
                wall_x = float(wl[iy] if side < 0 else wr[iy])
                vx = wall_x + (2.2 if side < 0 else -2.2) * self.__sx
                eidxs = self.__vp_ember_l if side == -1 else self.__vp_ember_r
                ages = self.__vp_age[eidxs]
                py = _F32(sy - 0.5) - ages * rise16
                vis = (py >= _F32(-1.0)) & (py <= _F32(h + 1.0))
                if vis.any():
                    ag = ages[vis]
                    sd = self.__vp_seed[eidxs][vis]
                    px = _F32(vx) + np.sin(now38 + sd + ag * _F32(6.0)) * (_F32(1.2) + ag * _F32(1.8)) + self.__vp_drift[eidxs][vis] * ag
                    fl = (_ONE - ag) * (_F32(0.72) + _F32(0.28) * np.sin(now12 + sd)) * tw_f
                    self.__sp_xs.append(px)
                    self.__sp_ys.append(py[vis])
                    self.__sp_rgbs.append(fl[:, np.newaxis] * e_col)
                d_cur += step_d

        # 3. Subterranean Crystal Sea: Luminous Undulating Sea-Dragons / Ribbon Eels (SoA!)
        crys_w = rw.get('crystal', 0.0)
        if crys_w > 0.03:
            dom = self.__dominant_realm('crystal', ra, rb)
            cw_f = _F32(crys_w)
            s_arr = self.__eel_s
            br_arr = self.__eel_bright * cw_f
            d_idx = self.__eel_dorsal_idx
            amp_y = _F32(2.5 * self.__sy)
            head_white = np.array([255.0 * crys_w, 252.0 * crys_w, 255.0 * crys_w], dtype=_F32)

            eds = self.__eel_dir[:, np.newaxis]
            ecs = dom['eel_cols'][self.__eel_col_idx]
            ex = self.__eel_x[:, np.newaxis] - eds * (s_arr[np.newaxis, :] * _F32(1.08))
            ey = self.__eel_y[:, np.newaxis] + np.sin(self.__eel_phase[:, np.newaxis] - s_arr[np.newaxis, :] * _F32(0.62)) * amp_y

            hx = ex[:, 0]
            hy = ey[:, 0]
            hd = self.__eel_dir
            self.__sp_xs.append(np.concatenate((ex.ravel(), hx + hd * _F32(0.8), hx - hd * _F32(0.5), hx - hd * _F32(0.5), ex[:, d_idx].ravel())))
            self.__sp_ys.append(np.concatenate((ey.ravel(), hy, hy - _F32(1.1), hy + _F32(1.0), (ey[:, d_idx] - _F32(0.95)).ravel())))
            self.__sp_rgbs.append(np.concatenate((
                (br_arr[np.newaxis, :, np.newaxis] * ecs[:, np.newaxis, :]).reshape(-1, 3),
                np.broadcast_to(head_white, (self.__n_eels, 3)),
                ecs * _F32(0.92 * crys_w),
                ecs * _F32(0.65 * crys_w),
                ((br_arr[d_idx] * _F32(0.72))[np.newaxis, :, np.newaxis] * ecs[:, np.newaxis, :]).reshape(-1, 3),
            )))
            self.__sp_exact = True

        # 4. Sunken Atlantean Ruins: Softly Pulsing Golden Rune Glyphs & Arch Keystones!
        ruins_w = rw.get('ruins', 0.0)
        if ruins_w > 0.03:
            dom = self.__dominant_realm('ruins', ra, rb)
            rune_gold = dom['rune_gold']
            rune_cyan = dom['rune_cyan']
            can = self.__canvas

            zone_start = dom['index'] * self.__zone_h
            kx = w // 2
            for arch_frac in (0.26, 0.70):
                arch_sy = (zone_start + self.__zone_h * arch_frac) - self.__cam_depth
                if 0.0 <= arch_sy < float(h):
                    ky = int(round(arch_sy))
                    if 0 <= ky < h:
                        kp = _F32((0.62 + 0.38 * math.sin(now * 2.4 + arch_frac * 6.0)) * ruins_w)
                        gc = rune_gold * kp
                        can[ky, kx] += gc
                        if kx - 1 >= 0:
                            can[ky, kx - 1] += gc * _F32(0.55)
                        if kx + 1 < w:
                            can[ky, kx + 1] += gc * _F32(0.55)

            step_r = 8.0 * self.__sy
            d_cur = math.floor((self.__cam_depth - 4.0) / step_r) * step_r
            d_end = self.__cam_depth + h + 4.0
            rx_l: list[int] = []
            ry_l: list[int] = []
            rc_l: list[np.ndarray] = []
            while d_cur < d_end:
                sy = d_cur - self.__cam_depth
                if 0.0 <= sy < float(h):
                    ri = int(round(d_cur / step_r))
                    iy = int(round(sy))
                    if 0 <= iy < h:
                        for ci, ix in enumerate(self.__ruins_rune_xs):
                            if (ri + ci) % 2 != 0 or ix < 0 or ix >= w:
                                continue
                            pulse = _F32((0.48 + 0.52 * (0.5 + 0.5 * math.sin(now * 2.1 + ri * 1.4 + ci * 2.1))) * ruins_w)
                            rc = (rune_gold if ((ri + ci // 2) % 3 != 0) else rune_cyan) * pulse
                            rx_l.append(ix)
                            ry_l.append(iy)
                            rc_l.append(rc)
                d_cur += step_r

            if rx_l:
                rxs = np.array(rx_l, dtype=np.intp)
                rys = np.array(ry_l, dtype=np.intp)
                rcs = np.stack(rc_l)
                cflat = self.__canvas_flat
                cflat[rys * w + rxs] += rcs
                rcs65 = rcs * _F32(0.65)
                m_up = rys > 0
                if m_up.any():
                    cflat[(rys[m_up] - 1) * w + rxs[m_up]] += rcs65[m_up]
                m_dn = rys < h - 1
                if m_dn.any():
                    cflat[(rys[m_dn] + 1) * w + rxs[m_dn]] += rcs65[m_dn]
                if w >= 48:
                    rcs52 = rcs * _F32(0.52)
                    m_lt = rxs > 0
                    if m_lt.any():
                        cflat[rys[m_lt] * w + (rxs[m_lt] - 1)] += rcs52[m_lt]
                    m_rt = rxs < w - 1
                    if m_rt.any():
                        cflat[rys[m_rt] * w + (rxs[m_rt] + 1)] += rcs52[m_rt]

    # ------------------------------------------------------------------
    # HERO BATHYSPHERE, RISING BUBBLE STREAM & MARINE SNOW
    # ------------------------------------------------------------------

    def __render_bubbles(self):
        bubbles = self.__bubbles
        if not bubbles:
            return
        w, h = self.__w, self.__h
        can = self.__canvas
        half_pi = math.pi * 0.5
        for b in bubbles:
            ix = int(round(b['x']))
            iy = int(round(b['y']))
            if 0 <= ix < w and 0 <= iy < h:
                frac = b['age'] / b['life']
                fade = math.sin(min(1.0, frac * 5.0) * half_pi) * (1.0 - frac * 0.78) * b['bright']
                px = can[iy, ix]
                px[0] += 148.0 * fade
                px[1] += 218.0 * fade
                px[2] += 255.0 * fade

    def __render_bathysphere(self):
        """Render the iconic bright-yellow retro pixel bathysphere / submersible via prebuilt sprite."""
        w, h = self.__w, self.__h
        cx = int(round(self.__sub_x))
        cy = int(round(self.__sub_y))
        d = self.__sub_facing
        can = self.__canvas

        if self.__sub_is_mini:
            mask, cols = self.__sub_tpl[d]
            y_top, x_left = cy - 1, cx - 2
            cy0, cy1 = max(0, y_top), min(h, y_top + 3)
            cx0, cx1 = max(0, x_left), min(w, x_left + 5)
            if cy0 < cy1 and cx0 < cx1:
                sy0, sy1 = cy0 - y_top, cy1 - y_top
                sx0, sx1 = cx0 - x_left, cx1 - x_left
                m_s = mask[sy0:sy1, sx0:sx1]
                can[cy0:cy1, cx0:cx1][m_s] = cols[sy0:sy1, sx0:sx1][m_s]
            px_p = cx - 2 * d
            if 0 <= px_p < w and 0 <= cy < h:
                can[cy, px_p] = self.__sub_c_prop_hi if (int(self.__prop_phase) % 2 == 0) else self.__sub_c_prop_lo
            return

        sh_m, h_m, h_c, sh_offs, h_offs, h_cols = self.__sub_full_tpl[d]
        if 4 <= cx <= w - 5 and 2 <= cy <= h - 3:
            base = cy * w + cx
            cflat = self.__canvas_flat
            s_idx = base + sh_offs
            cflat[s_idx] = cflat[s_idx] * _F32(0.62) + self.__sub_shadow_add
            cflat[base + h_offs] = h_cols
        else:
            y_top, x_left = cy - 2, cx - 4
            cy0, cy1 = max(0, y_top), min(h, y_top + 5)
            cx0, cx1 = max(0, x_left), min(w, x_left + 9)
            if cy0 < cy1 and cx0 < cx1:
                sy0, sy1 = cy0 - y_top, cy1 - y_top
                sx0, sx1 = cx0 - x_left, cx1 - x_left
                c_sub = can[cy0:cy1, cx0:cx1]
                sh_s = sh_m[sy0:sy1, sx0:sx1]
                hm_s = h_m[sy0:sy1, sx0:sx1]
                c_sub[sh_s] = c_sub[sh_s] * _F32(0.62) + self.__sub_shadow_add
                c_sub[hm_s] = h_c[sy0:sy1, sx0:sx1][hm_s]

        if math.sin(self.__time * 4.5) > 0.45:
            sx_b, sy_b = cx + d, cy - 2
            if 0 <= sx_b < w and 0 <= sy_b < h:
                can[sy_b, sx_b] = self.__sub_c_strobe

        px_p = cx - 4 * d
        if 0 <= px_p < w:
            spin_frame = int(self.__prop_phase) % 3
            if spin_frame == 0:
                if 0 <= cy - 1 < h:
                    can[cy - 1, px_p] = self.__sub_c_prop_hi
                if 0 <= cy < h:
                    can[cy, px_p] = self.__sub_c_prop_lo
                if 0 <= cy + 1 < h:
                    can[cy + 1, px_p] = self.__sub_c_prop_hi
            elif spin_frame == 1:
                if 0 <= cy < h:
                    can[cy, px_p] = self.__sub_c_prop_hi
            else:
                if 0 <= cy - 1 < h:
                    can[cy - 1, px_p] = self.__sub_c_prop_lo
                if 0 <= cy < h:
                    can[cy, px_p] = self.__sub_c_prop_hi
                if 0 <= cy + 1 < h:
                    can[cy + 1, px_p] = self.__sub_c_prop_lo

        gx1, gy1 = cx + 5 * d, cy
        if 0 <= gx1 < w and 0 <= gy1 < h:
            can[gy1, gx1] += self.__sub_glow1
        gx2, gy2 = cx + 4 * d, cy + 1
        if 0 <= gx2 < w and 0 <= gy2 < h:
            can[gy2, gx2] += self.__sub_glow2

    def __render_motes(
        self, ra: dict[str, Any], rb: dict[str, Any], u: float, rw: dict[str, float], darkness: float
    ):
        """Branchless vectorized sentinel-slot mote splat (zero sub-array filtering!)."""
        w, h, hw = self.__w, self.__h, self.__hw
        mx = self.__mote_x
        my = self.__mote_y
        ix = np.minimum(mx.astype(np.intp), w - 1)
        iy = np.minimum(my.astype(np.intp), h - 1)
        idx0 = iy * w + ix

        vis = self.__solid_flat[idx0] <= _F32(0.5)
        if self.__cam_depth < 1.0:
            vis &= (my >= _F32(max(0.0, -self.__cam_depth + 1.0)))

        twinkle = _F32(0.45) + _F32(0.55) * np.sin(_F32(self.__time) * self.__mote_speed + self.__mote_phase)
        in_beam = self.__beam_field.ravel()[idx0]
        dom = rb if u > 0.5 else ra

        jelly_w = rw.get('jellyfish', 0.0)
        crys_w = rw.get('crystal', 0.0)
        ruins_w = rw.get('ruins', 0.0)
        twi_w = rw.get('twilight', 0.0)
        shallow_w = rw.get('coral', 0.0) + rw.get('kelp_wreck', 0.0)

        if jelly_w > 0.25:
            col = np.where(self.__mote_hue_lt50[:, np.newaxis], dom['mote_jelly_a'], dom['mote_jelly_b'])
            a = twinkle * _F32(jelly_w * 0.72)
        elif crys_w > 0.25:
            col = np.where(self.__mote_hue_lt55[:, np.newaxis], dom['mote_crys_a'], dom['mote_crys_b'])
            a = twinkle * _F32(crys_w * 0.68)
        elif ruins_w > 0.25:
            col = dom['mote_ruins'][np.newaxis, :]
            a = twinkle * _F32(ruins_w * 0.56)
        elif twi_w > 0.25:
            col = dom['mote_twi'][np.newaxis, :]
            a = twinkle * _F32(twi_w * 0.58)
        elif shallow_w > 0.25:
            col = dom['mote_shallow'][np.newaxis, :]
            a = twinkle * _F32(shallow_w * 0.44)
        else:
            col = self.__mote_default_col[np.newaxis, :]
            a = twinkle * _F32(0.14)

        beam_spark = in_beam * _F32(0.45 + 0.55 * darkness) * (_F32(0.65) + _F32(0.35) * twinkle)
        rgbs = col * a[:, np.newaxis] + beam_spark[:, np.newaxis] * self.__mote_beam_col
        # Zero out occluded / dim motes in place (avoids 8 boolean slice allocations!)
        keep = vis & ((rgbs[:, 0] + rgbs[:, 1] + rgbs[:, 2]) > _F32(4.0))
        rgbs *= keep[:, np.newaxis]

        fx = mx - ix
        fy = my - iy
        ixf = _ONE - fx
        iyf = _ONE - fy
        mx1 = ix < (w - 1)
        my1 = iy < (h - 1)
        buf = self.__canvas_buf
        buf[idx0] += rgbs * (ixf * iyf)[:, np.newaxis]
        buf[np.where(mx1, idx0 + 1, hw)] += rgbs * (fx * iyf)[:, np.newaxis]
        buf[np.where(my1, idx0 + w, hw)] += rgbs * (ixf * fy)[:, np.newaxis]
        buf[np.where(mx1 & my1, idx0 + (w + 1), hw)] += rgbs * (fx * fy)[:, np.newaxis]

    # ------------------------------------------------------------------
    # ULTRA-FAST SENTINEL-SLOT SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

    def __add_subpixels_batch(
        self, xs: np.ndarray, ys: np.ndarray, rgbs: np.ndarray, exact_overlap: bool = False
    ):
        """Branchless bilinear additive splat via sentinel slot (and C bincount on overlaps)."""
        if xs.size == 0:
            return
        w, h, hw = self.__w, self.__h, self.__hw
        x0 = np.floor(xs).astype(np.intp)
        y0 = np.floor(ys).astype(np.intp)
        fx = xs - x0
        fy = ys - y0
        ix = _ONE - fx
        iy = _ONE - fy
        x1 = x0 + 1
        y1 = y0 + 1
        y0w = y0 * w
        y1w = y1 * w
        mx0 = (x0 >= 0) & (x0 < w)
        mx1 = (x1 >= 0) & (x1 < w)
        my0 = (y0 >= 0) & (y0 < h)
        my1 = (y1 >= 0) & (y1 < h)

        i00 = np.where(my0 & mx0, y0w + x0, hw)
        i10 = np.where(my0 & mx1, y0w + x1, hw)
        i01 = np.where(my1 & mx0, y1w + x0, hw)
        i11 = np.where(my1 & mx1, y1w + x1, hw)

        if exact_overlap:
            idx4 = np.concatenate((i00, i10, i01, i11))
            w4 = np.concatenate((ix * iy, fx * iy, ix * fy, fx * fy))
            r0, g0, b0 = rgbs[:, 0], rgbs[:, 1], rgbs[:, 2]
            cflat = self.__canvas_flat
            cflat[:, 0] += np.bincount(idx4, weights=np.concatenate((r0, r0, r0, r0)) * w4, minlength=hw + 1)[:hw]
            cflat[:, 1] += np.bincount(idx4, weights=np.concatenate((g0, g0, g0, g0)) * w4, minlength=hw + 1)[:hw]
            cflat[:, 2] += np.bincount(idx4, weights=np.concatenate((b0, b0, b0, b0)) * w4, minlength=hw + 1)[:hw]
            return

        buf = self.__canvas_buf
        buf[i00] += rgbs * (ix * iy)[:, np.newaxis]
        buf[i10] += rgbs * (fx * iy)[:, np.newaxis]
        buf[i01] += rgbs * (ix * fy)[:, np.newaxis]
        buf[i11] += rgbs * (fx * fy)[:, np.newaxis]

    def __blend_subpixels_batch(
        self, xs: np.ndarray, ys: np.ndarray, rgbs: np.ndarray, alpha: np.float32
    ):
        """Branchless bilinear alpha-blend for N subpixel points with scalar alpha."""
        if xs.size == 0 or alpha <= _F32(0.01):
            return
        self.__blend_subpixels_batch_varalpha(xs, ys, rgbs, np.full(xs.size, alpha, dtype=_F32))

    def __blend_subpixels_batch_varalpha(
        self, xs: np.ndarray, ys: np.ndarray, rgbs: np.ndarray, alphas: np.ndarray
    ):
        """Branchless bilinear alpha-blend for N subpixel points via sentinel slot."""
        if xs.size == 0:
            return
        w, h, hw = self.__w, self.__h, self.__hw
        x0 = np.floor(xs).astype(np.intp)
        y0 = np.floor(ys).astype(np.intp)
        fx = xs - x0
        fy = ys - y0
        ix = _ONE - fx
        iy = _ONE - fy
        x1 = x0 + 1
        y1 = y0 + 1
        y0w = y0 * w
        y1w = y1 * w
        mx0 = (x0 >= 0) & (x0 < w)
        mx1 = (x1 >= 0) & (x1 < w)
        my0 = (y0 >= 0) & (y0 < h)
        my1 = (y1 >= 0) & (y1 < h)
        buf = self.__canvas_buf

        for idx_c, wt in (
            (np.where(my0 & mx0, y0w + x0, hw), ix * iy * alphas),
            (np.where(my0 & mx1, y0w + x1, hw), fx * iy * alphas),
            (np.where(my1 & mx0, y1w + x0, hw), ix * fy * alphas),
            (np.where(my1 & mx1, y1w + x1, hw), fx * fy * alphas),
        ):
            a = wt[:, np.newaxis]
            buf[idx_c] = buf[idx_c] * (_ONE - a) + rgbs * a

    @classmethod
    def get_id(cls) -> str:
        return 'deep_dive'

    @classmethod
    def get_name(cls) -> str:
        return 'Abyssal Dive'

    @classmethod
    def get_description(cls) -> str:
        return 'Bathysphere descending through changing ocean depths'
