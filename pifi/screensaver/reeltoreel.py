"""
Hi-Fi Reel to Reel Screensaver.

Vintage brushed-aluminum NAB reel-to-reel tape deck synced to Sonos playback
(via SoCo) with seamless standalone autonomous mode. Designed natively for
64x32 RGB LED panels and scales cleanly to smaller displays such as 32x16.
"""

import math
import threading
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver

try:
    import soco as _soco_module
except ImportError:
    _soco_module = None

# Module-level reference (allows graceful fallback when soco is absent and
# straightforward patching in unit tests).
soco: Any = _soco_module

_TWO_PI = 2.0 * math.pi
_TWO_PI_OVER_3 = _TWO_PI / 3.0
_PI_OVER_3 = math.pi / 3.0

# RGB color palette tuned for a dark-diffused walnut-framed RGB LED matrix.
_COL_CHASSIS = np.array([16.0, 18.0, 22.0], dtype=np.float32)
_COL_CHASSIS_LOWER = np.array([21.0, 24.0, 30.0], dtype=np.float32)
_COL_TRIM_HI = np.array([46.0, 50.0, 60.0], dtype=np.float32)
_COL_TRIM_LO = np.array([26.0, 29.0, 36.0], dtype=np.float32)
_COL_WELL = np.array([5.0, 6.0, 9.0], dtype=np.float32)
_COL_WELL_SHADOW = np.array([3.0, 4.0, 6.0], dtype=np.float32)
_COL_TAPE_RIBBON = np.array([122.0, 68.0, 34.0], dtype=np.float32)
_COL_TAPE_GLINT = np.array([235.0, 174.0, 102.0], dtype=np.float32)
_COL_VU_WELL = np.array([5.0, 6.0, 9.0], dtype=np.float32)
_COL_VU_UNLIT = np.array([13.0, 15.0, 20.0], dtype=np.float32)

_COL_VU_GREEN_LO = np.array([18.0, 200.0, 86.0], dtype=np.float32)
_COL_VU_GREEN_HI = np.array([54.0, 242.0, 118.0], dtype=np.float32)
_COL_VU_AMBER = np.array([252.0, 168.0, 28.0], dtype=np.float32)
_COL_VU_RED = np.array([255.0, 42.0, 36.0], dtype=np.float32)

_COL_JEWEL_PLAY = np.array([56.0, 255, 138.0], dtype=np.float32)
_COL_JEWEL_PAUSE = np.array([255.0, 168.0, 34.0], dtype=np.float32)
_COL_JEWEL_REWIND = np.array([255.0, 34.0, 46.0], dtype=np.float32)


class _ReelGeometry:
    """Precomputed bounding-box polar grids and static metallic shading for one reel."""

    def __init__(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_cut_out: float,
        r_cut_in: float,
        r_hub: float,
        r_tape_max: float,
        w_spoke: float,
        width: int,
        height: int,
        base_faceplate: NDArray[np.float32],
    ) -> None:
        self.cx = cx
        self.cy = cy
        self.r_outer = r_outer
        self.r_hub = r_hub
        self.r_tape_max = r_tape_max
        self.w_spoke = w_spoke

        pad = int(math.ceil(r_outer)) + 1
        self.x0 = max(0, int(math.floor(cx)) - pad)
        self.x1 = min(width, int(math.ceil(cx)) + pad + 1)
        self.y0 = max(0, int(math.floor(cy)) - pad)
        self.y1 = min(height, int(math.ceil(cy)) + pad + 1)

        ys, xs = np.mgrid[self.y0:self.y1, self.x0:self.x1].astype(np.float32)
        dx = xs - np.float32(cx)
        dy = ys - np.float32(cy)
        r = np.hypot(dx, dy).astype(np.float32)
        theta = np.arctan2(dy, dx).astype(np.float32)

        self.r: NDArray[np.float32] = r
        self.theta: NDArray[np.float32] = theta

        inv_r = np.where(r > 1e-4, 1.0 / np.maximum(r, np.float32(1e-4)), np.float32(0.0))
        nx = dx * inv_r
        ny = dy * inv_r

        # Upper-left key light for directional metallic shading.
        ndotl = (nx * np.float32(-0.68) + ny * np.float32(-0.73)).astype(np.float32)
        # Circular lathe-turned anisotropic brushed-aluminum sheen.
        aniso = np.cos(np.float32(2.0) * (theta + np.float32(0.75))).astype(np.float32)
        aniso_lobe = (aniso * aniso).astype(np.float32)

        # Brushed champagne-silver flange color.
        shade = np.clip(
            np.float32(0.56) + np.float32(0.28) * ndotl + np.float32(0.18) * aniso_lobe,
            np.float32(0.24),
            np.float32(1.12),
        )
        # Crisp metallic rim bevel near outer circumference and cutout rings.
        outer_rim_mask = np.clip(
            np.float32(1.0) - np.abs(r - np.float32(r_outer - 0.55)) * np.float32(1.4),
            np.float32(0.0),
            np.float32(1.0),
        )
        shade = shade + outer_rim_mask * (np.float32(0.18) * ndotl + np.float32(0.06))
        # Subtle concentric machining rings on the aluminum flange.
        grain = np.float32(1.0) + np.float32(0.04) * np.sin(r * np.float32(5.2))
        shade = np.clip(shade * grain, np.float32(0.22), np.float32(1.15))

        flange_rgb = np.empty((self.y1 - self.y0, self.x1 - self.x0, 3), dtype=np.float32)
        # Warm champagne highlights on lit upper-left, cool gunmetal steel in shadow.
        warm = np.clip(ndotl * np.float32(0.5) + np.float32(0.5), np.float32(0.0), np.float32(1.0))
        flange_rgb[..., 0] = np.clip(shade * (np.float32(182.0) + np.float32(34.0) * warm), 0.0, 248.0)
        flange_rgb[..., 1] = np.clip(shade * (np.float32(186.0) + np.float32(24.0) * warm), 0.0, 246.0)
        flange_rgb[..., 2] = np.clip(shade * (np.float32(198.0) - np.float32(6.0) * warm), 0.0, 246.0)
        self.flange_rgb: NDArray[np.float32] = flange_rgb

        # Rich oxide-brown magnetic tape pack with concentric wrap rings.
        tape_rings = np.float32(1.0) + np.float32(0.12) * np.sin(r * np.float32(4.4))
        tape_light = (np.float32(0.86) + np.float32(0.24) * ndotl) * tape_rings
        tape_rgb = np.empty_like(flange_rgb)
        tape_rgb[..., 0] = np.clip(np.float32(94.0) * tape_light, 28.0, 145.0)
        tape_rgb[..., 1] = np.clip(np.float32(52.0) * tape_light, 15.0, 86.0)
        tape_rgb[..., 2] = np.clip(np.float32(27.0) * tape_light, 8.0, 48.0)
        self.tape_rgb: NDArray[np.float32] = tape_rgb

        # Warm bronze rim highlight right at the outermost tape wrap.
        self.tape_rim_rgb: NDArray[np.float32] = np.clip(tape_rgb * np.float32(1.38), 0.0, 190.0)

        # Recessed well behind the cutouts (slightly shadowed by the flange).
        self.well_rgb: NDArray[np.float32] = (
            base_faceplate[self.y0:self.y1, self.x0:self.x1] * np.float32(0.65)
            + _COL_WELL_SHADOW * np.float32(0.35)
        ).astype(np.float32)

        # Warm brass/champagne NAB spindle lock cap + dark center pin.
        r_cap = max(1.1, r_hub * 0.80)
        r_pin = max(0.55, r_hub * 0.34)
        cap_shade = np.clip(
            np.float32(0.70) + np.float32(0.34) * ndotl + np.float32(0.12) * aniso_lobe,
            np.float32(0.32),
            np.float32(1.15),
        )
        hub_rgb = np.empty_like(flange_rgb)
        hub_rgb[..., 0] = np.clip(cap_shade * np.float32(218.0), 0.0, 252.0)
        hub_rgb[..., 1] = np.clip(cap_shade * np.float32(174.0), 0.0, 224.0)
        hub_rgb[..., 2] = np.clip(cap_shade * np.float32(96.0), 0.0, 148.0)

        pin_a = np.clip(np.float32(r_pin + 0.45) - r, np.float32(0.0), np.float32(1.0))
        pin_col = np.array([22.0, 25.0, 32.0], dtype=np.float32)
        hub_rgb = hub_rgb * (np.float32(1.0) - pin_a[..., None]) + pin_col * pin_a[..., None]

        # Subtle center specular glint on the spindle tip.
        tip_a = np.clip(np.float32(0.55) - np.hypot(dx + np.float32(0.25), dy + np.float32(0.25)), 0.0, 1.0)
        hub_rgb = np.clip(hub_rgb + tip_a[..., None] * np.float32(95.0), 0.0, 255.0)
        self.hub_rgb: NDArray[np.float32] = hub_rgb
        self.cap_alpha: NDArray[np.float32] = np.clip(
            np.float32(r_cap + 0.45) - r, np.float32(0.0), np.float32(1.0)
        ).astype(np.float32)

        # Static solid aluminum rings (outer rim + inner hub collar around brass cap).
        aa = np.float32(0.55)
        self.outer_alpha: NDArray[np.float32] = np.clip(
            (np.float32(r_outer) + aa - r) / (np.float32(2.0) * aa),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)

        rim_a = np.clip(
            (r - np.float32(r_cut_out) + aa) / (np.float32(2.0) * aa),
            np.float32(0.0),
            np.float32(1.0),
        )
        inner_a = np.clip(
            (np.float32(r_cut_in) + aa - r) / (np.float32(2.0) * aa),
            np.float32(0.0),
            np.float32(1.0),
        )
        self.static_metal_alpha: NDArray[np.float32] = np.maximum(rim_a, inner_a).astype(np.float32)

        # Subtle dark ring groove separating the brass cap from the aluminum hub.
        self.cap_groove: NDArray[np.float32] = np.clip(
            np.float32(1.0) - np.abs(r - np.float32(r_cap + 0.25)) * np.float32(1.7),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)

        # Preallocated per-reel working buffers to eliminate per-tick allocations.
        bh = self.y1 - self.y0
        bw = self.x1 - self.x0
        self.buf_rel: NDArray[np.float32] = np.empty((bh, bw), dtype=np.float32)
        self.buf_rgb: NDArray[np.float32] = np.empty((bh, bw, 3), dtype=np.float32)


class ReelToReel(Screensaver):
    """Vintage hi-fi reel-to-reel tape deck synced to Sonos playback."""

    def __init__(self, led_frame_player: Any = None) -> None:
        super().__init__(led_frame_player)

        self.__speaker_name: str | None = Config.get(
            'screensavers.configs.reel_to_reel.speaker_name', None
        )
        raw_interval = Config.get(
            'screensavers.configs.reel_to_reel.update_interval', 1.0
        )
        self.__update_interval: float = (
            max(0.2, float(raw_interval)) if raw_interval is not None else 1.0
        )
        raw_sonos_enabled = Config.get(
            'screensavers.configs.reel_to_reel.sonos_enabled', True
        )
        self.__sonos_enabled: bool = (
            bool(raw_sonos_enabled) if raw_sonos_enabled is not None else True
        )

        tick_sleep = self.get_tick_sleep()
        if tick_sleep and tick_sleep > 0:
            self.__dt: float = float(tick_sleep)
        else:
            cfg_ts = Config.get('screensavers.configs.reel_to_reel.tick_sleep', 0.033)
            self.__dt = (
                float(cfg_ts) if cfg_ts is not None and float(cfg_ts) > 0 else 0.033
            )

        # Rendering buffers & precomputed geometry (initialized in _setup).
        self.__frame: NDArray[np.uint8] = np.zeros(
            (self._height, self._width, 3), dtype=np.uint8
        )
        self.__work_f32: NDArray[np.float32] = np.zeros(
            (self._height, self._width, 3), dtype=np.float32
        )
        self.__base_faceplate: NDArray[np.float32] = np.zeros(
            (self._height, self._width, 3), dtype=np.float32
        )
        self.__left_reel: _ReelGeometry | None = None
        self.__right_reel: _ReelGeometry | None = None

        # Layout metrics (computed in _setup for current display size).
        self.__scale: float = 1.0
        self.__rx_l: float = 7.0
        self.__rx_r: float = 56.0
        self.__ry_roller: float = 21.0
        self.__r_roller: float = 1.2
        self.__y_tape: int = 23
        self.__vu_y0: int = 27
        self.__vu_y1: int = 29
        self.__vu_left_xs: list[int] = []
        self.__vu_right_xs: list[int] = []
        self.__vu_seg_w: int = 1
        self.__jewel_x0: int = 31
        self.__jewel_x1: int = 33
        self.__jewel_y0: int = 27
        self.__jewel_y1: int = 29

        # Tape & mechanical physics state.
        self.__sim_time: float = 0.0
        self.__tape_progress: float = 0.14
        self.__velocity: float = 1.0
        self.__angle_l: float = 0.35
        self.__angle_r: float = 1.15
        self.__tape_travel: float = 0.0
        self.__mode: str = 'play'  # 'play' | 'pause' | 'rewind'

        # Rewind animation state.
        self.__rewind_active: bool = False
        self.__rewind_elapsed: float = 0.0
        self.__rewind_duration: float = 2.5
        self.__rewind_start_p: float = 0.98
        self.__rewind_target_p: float = 0.04

        # Stereo VU meter ballistics.
        self.__vu_l: float = 0.0
        self.__vu_r: float = 0.0
        self.__peak_l: float = 0.0
        self.__peak_r: float = 0.0
        self.__peak_hold_l: float = 0.0
        self.__peak_hold_r: float = 0.0

        # Background Sonos polling thread & synchronized state.
        self.__stop_event: threading.Event = threading.Event()
        self.__state_lock: threading.Lock = threading.Lock()
        self.__poll_thread: threading.Thread | None = None

        self.__sonos_connected: bool = False
        self.__sonos_state: str = ''
        self.__sonos_position_s: float = 0.0
        self.__sonos_duration_s: float = 0.0
        self.__sonos_track_key: tuple[str, str] = ('', '')
        self.__sonos_poll_mono: float = 0.0

        self.__was_sonos_connected: bool = False
        self.__last_sonos_track_key: tuple[str, str] | None = None
        self.__last_sonos_pos_s: float | None = None

    @classmethod
    def get_id(cls) -> str:
        return 'reel_to_reel'

    @classmethod
    def get_name(cls) -> str:
        return 'Hi-Fi Reel to Reel'

    @classmethod
    def get_description(cls) -> str:
        return 'Vintage hi-fi reel-to-reel tape deck synced to Sonos playback.'

    def _setup(self) -> None:
        self.__frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        self.__work_f32 = np.zeros((self._height, self._width, 3), dtype=np.float32)

        self.__sim_time = 0.0
        self.__tape_progress = 0.14
        self.__velocity = 1.0
        self.__angle_l = 0.35
        self.__angle_r = 1.15
        self.__tape_travel = 0.0
        self.__mode = 'play'
        self.__rewind_active = False
        self.__rewind_elapsed = 0.0

        self.__vu_l = 0.0
        self.__vu_r = 0.0
        self.__peak_l = 0.0
        self.__peak_r = 0.0
        self.__peak_hold_l = 0.0
        self.__peak_hold_r = 0.0

        with self.__state_lock:
            self.__sonos_connected = False
            self.__sonos_state = ''
            self.__sonos_position_s = 0.0
            self.__sonos_duration_s = 0.0
            self.__sonos_track_key = ('', '')
            self.__sonos_poll_mono = 0.0
        self.__was_sonos_connected = False
        self.__last_sonos_track_key = None
        self.__last_sonos_pos_s = None

        self.__build_layout_and_faceplate()

        self.__stop_event = threading.Event()
        if self.__sonos_enabled:
            self.__poll_thread = threading.Thread(
                target=self.__sonos_worker,
                name='ReelToReel-Sonos',
                daemon=True,
            )
            self.__poll_thread.start()

    def _teardown(self) -> None:
        self.__stop_event.set()
        thread = self.__poll_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        self.__poll_thread = None

    # ------------------------------------------------------------------
    # Static layout & faceplate precomputation
    # ------------------------------------------------------------------

    def __build_layout_and_faceplate(self) -> None:
        w = self._width
        h = self._height
        sx = w / 64.0
        sy = h / 32.0
        s = min(sx, sy)
        self.__scale = s

        # Reel centers & radii (pixel-crafted for 64x32, smoothly scaled for 32x16+).
        if w == 64 and h == 32:
            cx_l, cx_r, cy = 17.0, 46.0, 11.0
            r_outer = 9.85
            r_cut_out = 8.40
            r_cut_in = 3.55
            r_hub = 3.10
            r_tape_max = 9.15
            w_spoke = 1.12
            self.__rx_l = 7.0
            self.__rx_r = 56.0
            self.__ry_roller = 21.0
            self.__r_roller = 1.25
            self.__y_tape = 23
            self.__vu_y0 = 27
            self.__vu_y1 = 29
            self.__vu_left_xs = list(range(4, 27, 2))   # 12 crisp 1px segments
            self.__vu_right_xs = list(range(37, 60, 2))  # 12 crisp 1px segments
            self.__vu_seg_w = 1
            self.__jewel_x0, self.__jewel_x1 = 31, 33
            self.__jewel_y0, self.__jewel_y1 = 27, 29
        else:
            cx_l = max(3.5, round(17.0 * sx * 2.0) / 2.0)
            cx_r = min(w - 4.5, w - 1.0 - cx_l)
            cy = max(3.5, round(11.0 * sy * 2.0) / 2.0)
            max_r_y = max(2.4, cy - 0.95)
            max_r_x = max(2.5, (cx_r - cx_l) * 0.42)
            r_outer = min(9.85 * s, max_r_y, max_r_x)
            r_cut_out = r_outer * 0.85
            r_cut_in = r_outer * 0.36
            r_hub = r_outer * 0.315
            r_tape_max = r_outer * 0.925
            w_spoke = max(0.58, 1.12 * s)
            self.__rx_l = max(2.0, round(7.0 * sx))
            self.__rx_r = min(float(w - 3), float(w - 1) - self.__rx_l)
            self.__y_tape = min(h - 4, max(int(math.ceil(cy + r_outer)) + 1, int(round(23.0 * sy))))
            self.__ry_roller = float(max(1, self.__y_tape - 1))
            self.__r_roller = max(0.85, 1.25 * s)

            # Bottom meter bay coordinates for smaller or larger panels.
            bay_top = min(h - 2, self.__y_tape + 2)
            bay_bot = min(h - 1, bay_top + max(1, int(round(2.0 * sy))))
            self.__vu_y0 = bay_top
            self.__vu_y1 = max(bay_top + 1, bay_bot)

            mid_l = max(1, (w // 2) - 1)
            mid_r = min(w - 1, mid_l + (2 if w >= 24 else 1))
            self.__jewel_x0 = mid_l
            self.__jewel_x1 = mid_r
            self.__jewel_y0 = self.__vu_y0
            self.__jewel_y1 = self.__vu_y1

            l_start = max(1, int(round(4.0 * sx)))
            l_end = max(l_start + 1, self.__jewel_x0 - max(2, int(round(3.0 * sx))))
            r_start = min(w - 2, self.__jewel_x1 + max(2, int(round(3.0 * sx))))
            r_end = min(w - 1, w - l_start)
            step = 2 if (l_end - l_start) >= 10 else 1
            self.__vu_left_xs = list(range(l_start, l_end, step))
            self.__vu_right_xs = list(range(r_start, r_end, step))
            self.__vu_seg_w = 1

        # Build the static anodized hi-fi faceplate.
        fp = np.empty((h, w, 3), dtype=np.float32)
        fp[:, :] = _COL_CHASSIS

        # Subtle horizontal brushed-aluminum micro-grain across the dark faceplate.
        row_grain = (
            np.sin(np.arange(h, dtype=np.float32) * np.float32(1.7)) * np.float32(1.4)
        )
        fp += row_grain[:, None, None]

        # Lower head-block & meter bay anodized silver-charcoal panel.
        split_y = max(1, min(h - 1, self.__y_tape - 1))
        fp[split_y:, :] = _COL_CHASSIS_LOWER + row_grain[split_y:, None, None]

        # Recessed deep-dark tape well behind the upper reels.
        well_x0 = max(1, int(round(4.0 * sx)))
        well_x1 = min(w - 1, w - well_x0)
        well_y0 = 1
        well_y1 = split_y
        if well_x1 > well_x0 and well_y1 > well_y0:
            fp[well_y0:well_y1, well_x0:well_x1] = _COL_WELL
            # Subtle inner shadow along upper & side walls of the recessed well.
            fp[well_y0, well_x0:well_x1] = _COL_WELL_SHADOW
            fp[well_y0:well_y1, well_x0] = _COL_WELL_SHADOW

        # Outer 1px machined metallic bezel trim.
        fp[0, :] = _COL_TRIM_HI
        fp[h - 1, :] = _COL_TRIM_LO
        fp[:, 0] = _COL_TRIM_HI * np.float32(0.82)
        fp[:, w - 1] = _COL_TRIM_LO
        # Subtle corner chamfer pixels.
        fp[0, 0] = _COL_CHASSIS
        fp[0, w - 1] = _COL_CHASSIS
        fp[h - 1, 0] = _COL_CHASSIS
        fp[h - 1, w - 1] = _COL_CHASSIS

        # Parting groove & metallic lip between upper reel deck and lower bay.
        if 1 < split_y < h - 1:
            fp[split_y - 1, well_x0:well_x1] = np.array([10.0, 12.0, 16.0], dtype=np.float32)
            fp[split_y, 1:w - 1] = np.array([34.0, 38.0, 46.0], dtype=np.float32)

        # Vintage miniature tape counter / badge recessed between the upper reels.
        if w >= 48 and h >= 24:
            bx0 = w // 2 - 3
            bx1 = w // 2 + 3
            by = max(2, int(round(3.0 * sy)))
            fp[by - 1:by + 2, bx0 - 1:bx1 + 1] = np.array([28.0, 31.0, 38.0], dtype=np.float32)
            fp[by, bx0:bx1] = np.array([8.0, 9.0, 12.0], dtype=np.float32)
            # Subtle warm cream counter markings.
            for cx_dot in range(bx0 + 1, bx1 - 1, 2):
                fp[by, cx_dot] = np.array([76.0, 70.0, 58.0], dtype=np.float32)

        # Four corner machined hex/slotted chassis screws.
        if w >= 48 and h >= 24:
            screw_hi = np.array([62.0, 66.0, 76.0], dtype=np.float32)
            screw_lo = np.array([10.0, 12.0, 16.0], dtype=np.float32)
            for sx_pos, sy_pos in (
                (2, 2),
                (w - 3, 2),
                (2, h - 3),
                (w - 3, h - 3),
            ):
                fp[sy_pos, sx_pos] = screw_hi
                if sy_pos + 1 < h - 1:
                    fp[sy_pos + 1, sx_pos] = screw_lo

        # Recessed black VU meter slots and dark jewel collar.
        bay_y0 = max(1, self.__vu_y0 - 1)
        bay_y1 = min(h - 1, self.__vu_y1 + 1)
        if self.__vu_left_xs:
            lx0 = max(1, self.__vu_left_xs[0] - 1)
            lx1 = min(w - 1, self.__vu_left_xs[-1] + self.__vu_seg_w + 1)
            fp[bay_y0:bay_y1, lx0:lx1] = _COL_VU_WELL
            if bay_y0 > 1:
                fp[bay_y0 - 1, lx0:lx1] = np.array([12.0, 14.0, 18.0], dtype=np.float32)
        if self.__vu_right_xs:
            rx0 = max(1, self.__vu_right_xs[0] - 1)
            rx1 = min(w - 1, self.__vu_right_xs[-1] + self.__vu_seg_w + 1)
            fp[bay_y0:bay_y1, rx0:rx1] = _COL_VU_WELL
            if bay_y0 > 1:
                fp[bay_y0 - 1, rx0:rx1] = np.array([12.0, 14.0, 18.0], dtype=np.float32)

        # Dark recessed bezel collar around the center jewel LED.
        jx0 = max(1, self.__jewel_x0 - 2)
        jx1 = min(w - 1, self.__jewel_x1 + 2)
        fp[bay_y0:bay_y1, jx0:jx1] = np.array([9.0, 10.0, 14.0], dtype=np.float32)
        # Subtle metallic ring accents flanking the jewel LED.
        if self.__jewel_x0 - 1 >= 1:
            fp[self.__vu_y0:self.__vu_y1, self.__jewel_x0 - 1] = np.array(
                [30.0, 33.0, 40.0], dtype=np.float32
            )
        if self.__jewel_x1 < w - 1:
            fp[self.__vu_y0:self.__vu_y1, self.__jewel_x1] = np.array(
                [30.0, 33.0, 40.0], dtype=np.float32
            )

        # Central shielded 3-head magnetic block base housing (behind tape line).
        self.__paint_head_block_housing(fp)

        self.__base_faceplate = np.clip(fp, 0.0, 255.0)

        # Precompute tight bounding-box polar grids for left and right NAB reels.
        self.__left_reel = _ReelGeometry(
            cx=cx_l,
            cy=cy,
            r_outer=r_outer,
            r_cut_out=r_cut_out,
            r_cut_in=r_cut_in,
            r_hub=r_hub,
            r_tape_max=r_tape_max,
            w_spoke=w_spoke,
            width=w,
            height=h,
            base_faceplate=self.__base_faceplate,
        )
        self.__right_reel = _ReelGeometry(
            cx=cx_r,
            cy=cy,
            r_outer=r_outer,
            r_cut_out=r_cut_out,
            r_cut_in=r_cut_in,
            r_hub=r_hub,
            r_tape_max=r_tape_max,
            w_spoke=w_spoke,
            width=w,
            height=h,
            base_faceplate=self.__base_faceplate,
        )

    def __paint_head_block_housing(self, fp: NDArray[np.float32]) -> None:
        """Paint the static brushed shielded head-block housing & tension arms."""
        w = self._width
        h = self._height
        yt = self.__y_tape

        if w == 64 and h == 32:
            # Central brushed-metal 3-head shield housing (x=25..38, y=20..24).
            fp[20, 26:38] = np.array([124.0, 132.0, 146.0], dtype=np.float32)
            fp[20, 25] = np.array([72.0, 78.0, 90.0], dtype=np.float32)
            fp[20, 38] = np.array([62.0, 68.0, 80.0], dtype=np.float32)
            fp[21, 25:39] = np.array([56.0, 62.0, 74.0], dtype=np.float32)
            fp[21, 25] = np.array([82.0, 88.0, 100.0], dtype=np.float32)
            fp[21, 38] = np.array([38.0, 42.0, 52.0], dtype=np.float32)
            # Dark tape-channel recess inside the head block.
            fp[22:24, 24:40] = np.array([12.0, 14.0, 18.0], dtype=np.float32)
            # Three polished mu-metal magnetic heads (Erase / Record / Play).
            head_face = np.array([148.0, 158.0, 174.0], dtype=np.float32)
            head_brass = np.array([186.0, 140.0, 68.0], dtype=np.float32)
            for hx in (26, 31, 36):
                fp[22, hx] = head_face
                fp[22, hx + 1] = head_brass
            # Lower head cradle bar under the tape.
            fp[24, 25:39] = np.array([36.0, 40.0, 48.0], dtype=np.float32)

            # Left tape guide post (x=18..19, y=22..24).
            fp[22, 18] = np.array([154.0, 162.0, 174.0], dtype=np.float32)
            fp[22, 19] = np.array([148.0, 118.0, 68.0], dtype=np.float32)
            fp[24, 18:20] = np.array([48.0, 52.0, 60.0], dtype=np.float32)

            # Right capstan & rubber pinch roller (x=43..45, y=21..24).
            fp[21, 44] = np.array([185.0, 194.0, 208.0], dtype=np.float32)  # steel capstan
            fp[22, 43:46] = np.array([44.0, 48.0, 56.0], dtype=np.float32)
            fp[22, 44] = np.array([156.0, 166.0, 182.0], dtype=np.float32)
            fp[24, 43:46] = np.array([34.0, 38.0, 46.0], dtype=np.float32)
            fp[24, 44] = np.array([104.0, 84.0, 48.0], dtype=np.float32)   # brass capstan bushing

            # Subtle tension-arm brackets linking the outer rollers to the chassis.
            fp[22, 4:7] = np.array([46.0, 50.0, 58.0], dtype=np.float32)
            fp[22, 57:60] = np.array([46.0, 50.0, 58.0], dtype=np.float32)
        else:
            # Clean scaled head block for 32x16 and other resolutions.
            hb_half = max(2, int(round(7.0 * (w / 64.0))))
            cx = w // 2
            hx0 = max(1, cx - hb_half)
            hx1 = min(w - 1, cx + hb_half)
            if yt - 2 >= 1:
                fp[yt - 2, hx0:hx1] = np.array([96.0, 104.0, 118.0], dtype=np.float32)
            if yt - 1 >= 1:
                fp[yt - 1, hx0:hx1] = np.array([40.0, 44.0, 54.0], dtype=np.float32)
                # 3 tiny head pips
                for off in (-hb_half + 1, 0, hb_half - 2):
                    px = cx + off
                    if hx0 <= px < hx1:
                        fp[yt - 1, px] = np.array([162.0, 152.0, 128.0], dtype=np.float32)
            if yt + 1 < h - 1:
                fp[yt + 1, hx0:hx1] = np.array([30.0, 34.0, 42.0], dtype=np.float32)

    # ------------------------------------------------------------------
    # Sonos background discovery & polling
    # ------------------------------------------------------------------

    def __sonos_worker(self) -> None:
        speaker: Any = None
        consecutive_errors = 0

        while not self.__stop_event.is_set():
            if speaker is None:
                speaker = self.__discover_speaker()
                if speaker is None:
                    with self.__state_lock:
                        self.__sonos_connected = False
                    retry_wait = min(15.0, max(5.0, self.__update_interval * 5.0))
                    self.__stop_event.wait(retry_wait)
                    continue
                consecutive_errors = 0

            if self.__stop_event.is_set():
                break

            try:
                transport = speaker.get_current_transport_info()
                track = speaker.get_current_track_info()

                state = str((transport or {}).get('current_transport_state', '') or '')
                title = str((track or {}).get('title', '') or '')
                uri = str((track or {}).get('uri', '') or '')
                pos_s = self.__parse_time(str((track or {}).get('position', '') or ''))
                dur_s = self.__parse_time(str((track or {}).get('duration', '') or ''))
                now_mono = time.monotonic()

                with self.__state_lock:
                    self.__sonos_connected = True
                    self.__sonos_state = state
                    self.__sonos_position_s = pos_s
                    self.__sonos_duration_s = dur_s
                    self.__sonos_track_key = (title, uri)
                    self.__sonos_poll_mono = now_mono

                consecutive_errors = 0
            except Exception as exc:
                consecutive_errors += 1
                self._logger.debug(f"Sonos poll error ({consecutive_errors}): {exc}")
                if consecutive_errors >= 3:
                    speaker = None
                    with self.__state_lock:
                        self.__sonos_connected = False

            self.__stop_event.wait(self.__update_interval)

    def __discover_speaker(self) -> Any:
        """Discover a Sonos speaker using SonosKaraoke priority order.

        Priority:
        1. Configured speaker_name (case-insensitive)
        2. Playing speaker with track info
        3. Coordinator speaker
        4. First discovered speaker
        """
        if soco is None:
            return None

        try:
            speakers = soco.discover(timeout=3)
        except Exception as exc:
            self._logger.debug(f"Sonos discovery failed: {exc}")
            return None

        if not speakers or self.__stop_event.is_set():
            return None

        speaker_list = sorted(
            list(speakers), key=lambda sp: str(getattr(sp, 'player_name', ''))
        )
        if not speaker_list:
            return None

        if self.__speaker_name:
            target = self.__speaker_name.lower()
            for sp in speaker_list:
                if str(getattr(sp, 'player_name', '')).lower() == target:
                    self._logger.info(
                        f"Connected to configured Sonos speaker: {sp.player_name}"
                    )
                    return sp
            self._logger.warning(f"Configured Sonos speaker '{self.__speaker_name}' not found")

        best_speaker: Any = None
        best_score = -1

        for sp in speaker_list:
            if self.__stop_event.is_set():
                return None
            try:
                transport = sp.get_current_transport_info() or {}
                state = str(transport.get('current_transport_state', '') or '')
                track = sp.get_current_track_info() or {}
                title = str(track.get('title', '') or '')
                position = str(track.get('position', '') or '')

                is_playing = state == 'PLAYING'
                has_track = bool(title.strip())
                is_coordinator = bool(getattr(sp, 'is_coordinator', False))
                valid_pos = bool(position and 'NOT_IMPLEMENTED' not in position)

                score = (
                    (8 if is_playing else 0)
                    + (4 if has_track else 0)
                    + (2 if is_coordinator else 0)
                    + (1 if valid_pos else 0)
                )
                if score > best_score:
                    best_score = score
                    best_speaker = sp
            except Exception as exc:
                self._logger.debug(
                    f"Skipping Sonos speaker {getattr(sp, 'player_name', '?')}: {exc}"
                )

        chosen = best_speaker if best_speaker is not None else speaker_list[0]
        self._logger.info(
            f"Connected to Sonos speaker: {getattr(chosen, 'player_name', 'unknown')}"
        )
        return chosen

    @staticmethod
    def __parse_time(time_str: str) -> float:
        """Parse Sonos HH:MM:SS or MM:SS timestamp into seconds."""
        if not time_str or 'NOT_IMPLEMENTED' in time_str:
            return 0.0
        try:
            parts = time_str.split(':')
            if len(parts) == 3:
                return float(int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]))
            if len(parts) == 2:
                return float(int(parts[0]) * 60 + int(parts[1]))
            return float(parts[0])
        except (ValueError, IndexError):
            return 0.0

    # ------------------------------------------------------------------
    # Simulation update & tick
    # ------------------------------------------------------------------

    def _tick(self) -> bool | None:
        dt = self.__dt
        self.__sim_time += dt

        self.__update_transport(dt)
        self.__update_vu_meters(dt)
        self.__render()

        self._led_frame_player.play_frame(self.__frame)
        return None

    def __update_transport(self, dt: float) -> None:
        with self.__state_lock:
            connected = self.__sonos_connected
            sonos_state = self.__sonos_state
            pos_s = self.__sonos_position_s
            dur_s = self.__sonos_duration_s
            track_key = self.__sonos_track_key
            poll_mono = self.__sonos_poll_mono

        if connected:
            is_playing = sonos_state == 'PLAYING'
            is_transitioning = sonos_state == 'TRANSITIONING'

            elapsed = max(0.0, time.monotonic() - poll_mono)
            interp_pos = pos_s + (elapsed if is_playing else 0.0)
            target_p: float | None = None
            if dur_s > 0.0:
                interp_pos = min(interp_pos, dur_s)
                target_p = max(0.0, min(1.0, interp_pos / dur_s))

            if self.__was_sonos_connected:
                track_changed = (
                    track_key != ('', '')
                    and self.__last_sonos_track_key is not None
                    and self.__last_sonos_track_key != ('', '')
                    and track_key != self.__last_sonos_track_key
                )
                jumped_back = (
                    self.__last_sonos_pos_s is not None
                    and (self.__last_sonos_pos_s - pos_s) > 15.0
                )
                if (track_changed or jumped_back) and not self.__rewind_active:
                    self.__start_rewind(
                        duration=1.5,
                        target_p=target_p if target_p is not None else 0.04,
                    )
            else:
                # First frame locking onto Sonos: jump cleanly to current track progress.
                if target_p is not None:
                    self.__tape_progress = target_p
                self.__rewind_active = False

            self.__was_sonos_connected = True
            self.__last_sonos_track_key = track_key
            self.__last_sonos_pos_s = pos_s

            if self.__rewind_active:
                if target_p is not None:
                    self.__rewind_target_p = target_p
                self.__step_rewind(dt, peak_speed=6.5)
            elif is_playing or is_transitioning:
                self.__mode = 'play'
                self.__velocity += (1.0 - self.__velocity) * min(1.0, dt * 4.5)
                if target_p is not None:
                    self.__tape_progress += (
                        (target_p - self.__tape_progress) * min(1.0, dt * 5.0)
                    )
                else:
                    # Radio / stream without track duration: loop tape gently while playing.
                    self.__tape_progress += max(0.0, self.__velocity) * (dt / 75.0)
                    if self.__tape_progress >= 0.98:
                        self.__start_rewind(duration=2.5, target_p=0.04)
            else:
                # PAUSED_PLAYBACK / STOPPED: smooth heavy-flywheel coast-to-stop.
                self.__mode = 'pause'
                self.__velocity *= math.exp(-dt * 4.2)
                if abs(self.__velocity) < 0.008:
                    self.__velocity = 0.0
        else:
            self.__was_sonos_connected = False
            self.__last_sonos_track_key = None
            self.__last_sonos_pos_s = None

            if self.__rewind_active:
                self.__step_rewind(dt, peak_speed=7.0)
            else:
                self.__mode = 'play'
                self.__velocity += (1.0 - self.__velocity) * min(1.0, dt * 4.5)
                self.__tape_progress += max(0.0, self.__velocity) * (dt / 75.0)
                if self.__tape_progress >= 0.98:
                    self.__start_rewind(duration=2.5, target_p=0.04)

        self.__tape_progress = max(0.0, min(1.0, self.__tape_progress))

        # Conservation of tape area -> exact pack radii and inverse-radius angular speed.
        r_l, r_r = self.__tape_radii()
        v_linear = self.__velocity * (16.0 * self.__scale)
        omega_l = v_linear / max(0.5, r_l)
        omega_r = v_linear / max(0.5, r_r)

        # Forward playback pulls tape downward off the left reel outer edge and
        # upward onto the right reel outer edge -> both reels turn CCW (decreasing
        # screen-space angle). Rewind reverses both to fast CW rotation.
        self.__angle_l = (self.__angle_l - omega_l * dt) % _TWO_PI
        self.__angle_r = (self.__angle_r - omega_r * dt) % _TWO_PI
        self.__tape_travel += v_linear * dt

    def __start_rewind(self, duration: float, target_p: float) -> None:
        self.__rewind_active = True
        self.__rewind_elapsed = 0.0
        self.__rewind_duration = max(0.2, duration)
        self.__rewind_start_p = self.__tape_progress
        self.__rewind_target_p = max(0.0, min(1.0, target_p))
        self.__mode = 'rewind'

    def __step_rewind(self, dt: float, peak_speed: float) -> None:
        self.__mode = 'rewind'
        self.__rewind_elapsed += dt
        u = min(1.0, self.__rewind_elapsed / self.__rewind_duration)
        ease = u * u * (3.0 - 2.0 * u)
        self.__tape_progress = (
            self.__rewind_start_p + (self.__rewind_target_p - self.__rewind_start_p) * ease
        )
        bell = math.sin(math.pi * u)
        target_vel = -peak_speed * (0.22 + 0.78 * bell)
        self.__velocity += (target_vel - self.__velocity) * min(1.0, dt * 10.0)

        if u >= 1.0:
            self.__rewind_active = False
            self.__tape_progress = self.__rewind_target_p

    def __tape_radii(self) -> tuple[float, float]:
        left = self.__left_reel
        if left is None:
            return (5.0, 5.0)
        rh2 = left.r_hub * left.r_hub
        span = left.r_tape_max * left.r_tape_max - rh2
        p = self.__tape_progress
        r_l = math.sqrt(rh2 + (1.0 - p) * span)
        r_r = math.sqrt(rh2 + p * span)
        return (r_l, r_r)

    def __update_vu_meters(self, dt: float) -> None:
        if self.__mode == 'play' and self.__velocity > 0.12:
            t = self.__sim_time
            drive = min(1.0, self.__velocity)

            # Organic multi-harmonic musical envelope: phrase swell + beat groove
            # + snare/hi-hat accents + slight L/R stereo independence.
            phrase = 0.68 + 0.34 * math.sin(t * 0.43 + 0.4) + 0.14 * math.sin(t * 0.19)
            beat_phase = (t * 1.92) % 1.0  # ~115 BPM
            kick = math.exp(-beat_phase * 7.2) * 0.44
            offbeat_phase = (t * 1.92 + 0.5) % 1.0
            snare = math.exp(-offbeat_phase * 9.5) * 0.30 * (
                0.55 + 0.45 * math.sin(t * 1.13)
            )

            mel_l = (
                0.24 * math.sin(t * 5.7 + 0.3)
                + 0.16 * math.sin(t * 9.3 + 1.1)
                + 0.12 * math.sin(t * 14.9 + 2.4)
            )
            mel_r = (
                0.24 * math.sin(t * 5.3 + 1.4)
                + 0.16 * math.sin(t * 10.1 + 0.2)
                + 0.12 * math.sin(t * 13.7 + 3.1)
            )

            # Occasional crisp transient hits reaching into amber/red peak zone.
            accent_l = max(0.0, math.sin(t * 3.17) * math.sin(t * 7.41)) * 0.38
            accent_r = max(0.0, math.sin(t * 2.89 + 0.7) * math.sin(t * 6.93)) * 0.38

            target_l = max(0.08, min(1.0, (0.33 + kick + snare + mel_l + accent_l) * phrase)) * drive
            target_r = max(0.08, min(1.0, (0.33 + kick * 0.94 + snare * 1.06 + mel_r + accent_r) * phrase)) * drive
        else:
            target_l = 0.0
            target_r = 0.0

        # Fast attack, smooth natural decay (instant relay mute during rewind).
        att = 1.0 - math.exp(-dt / 0.030)
        dec_tau = 0.045 if self.__mode == 'rewind' else 0.15
        dec = 1.0 - math.exp(-dt / dec_tau)

        self.__vu_l += (target_l - self.__vu_l) * (att if target_l > self.__vu_l else dec)
        self.__vu_r += (target_r - self.__vu_r) * (att if target_r > self.__vu_r else dec)
        if self.__vu_l < 0.005:
            self.__vu_l = 0.0
        if self.__vu_r < 0.005:
            self.__vu_r = 0.0

        # Peak-hold ballistics per channel (heads mute immediately on rewind).
        if self.__mode == 'rewind':
            self.__peak_hold_l = 0.0
            self.__peak_hold_r = 0.0
            self.__peak_l = max(self.__vu_l, self.__peak_l - dt * 4.5)
            self.__peak_r = max(self.__vu_r, self.__peak_r - dt * 4.5)
        else:
            if self.__vu_l >= self.__peak_l:
                self.__peak_l = self.__vu_l
                self.__peak_hold_l = 0.52
            else:
                if self.__peak_hold_l > 0.0:
                    self.__peak_hold_l -= dt
                else:
                    self.__peak_l = max(self.__vu_l, self.__peak_l - dt * 0.90)

            if self.__vu_r >= self.__peak_r:
                self.__peak_r = self.__vu_r
                self.__peak_hold_r = 0.52
            else:
                if self.__peak_hold_r > 0.0:
                    self.__peak_hold_r -= dt
                else:
                    self.__peak_r = max(self.__vu_r, self.__peak_r - dt * 0.90)

    # ------------------------------------------------------------------
    # Frame rendering
    # ------------------------------------------------------------------

    def __render(self) -> None:
        buf = self.__work_f32
        np.copyto(buf, self.__base_faceplate)

        left = self.__left_reel
        right = self.__right_reel
        if left is None or right is None:
            np.clip(buf, 0.0, 255.0, out=buf)
            np.copyto(self.__frame, buf.astype(np.uint8))
            return

        r_l, r_r = self.__tape_radii()

        # 1. Draw the angled magnetic tape ribbons BEFORE the reels so each ribbon
        #    exits cleanly from behind the front aluminum flange at the true tangent.
        self.__draw_angled_tape_ribbons(buf, left, right, r_l, r_r)

        # 2. Render both rotating brushed-aluminum NAB reels over their tight boxes.
        rewind_blur = max(0.0, min(0.72, (abs(self.__velocity) - 1.6) / 5.5))
        self.__render_reel(buf, left, self.__angle_l, r_l, rewind_blur)
        self.__render_reel(buf, right, self.__angle_r, r_r, rewind_blur)

        # 3. Draw horizontal tape run across the 3-head block, moving glint, and rollers.
        self.__draw_horizontal_tape_and_rollers(buf)

        # 4. Live miniature mechanical tape counter ticks (64x32+).
        if self._width >= 48 and self._height >= 24:
            self.__draw_tape_counter(buf)

        # 5. Draw dual stereo LED VU bars + peak-hold + glowing center jewel LED.
        self.__draw_vu_bar(buf, self.__vu_left_xs, self.__vu_l, self.__peak_l)
        self.__draw_vu_bar(buf, self.__vu_right_xs, self.__vu_r, self.__peak_r)
        self.__draw_status_jewel(buf)

        # Finalize uint8 output frame in place.
        np.clip(buf, 0.0, 255.0, out=buf)
        np.copyto(self.__frame, buf.astype(np.uint8))

    def __render_reel(
        self,
        buf: NDArray[np.float32],
        reel: _ReelGeometry,
        angle: float,
        r_tape: float,
        rewind_blur: float,
    ) -> None:
        # 3 rotating radial spokes separated by 120-degree NAB cutout windows.
        rel = reel.buf_rel
        np.subtract(reel.theta, np.float32(angle), out=rel)
        np.mod(rel, np.float32(_TWO_PI_OVER_3), out=rel)
        rel -= np.float32(_PI_OVER_3)

        d_perp = reel.r * np.abs(np.sin(rel))
        spoke_a = np.clip(
            np.float32(reel.w_spoke + 0.5) - d_perp, np.float32(0.0), np.float32(1.0)
        )

        # High-RPM motion blur softens spokes into a shimmering spun-metal disc.
        if rewind_blur > 0.0:
            blur_f = np.float32(rewind_blur)
            spoke_a = spoke_a * (np.float32(1.0) - blur_f) + np.float32(0.32) * blur_f

        metal_a = np.maximum(reel.static_metal_alpha, spoke_a)

        # Tape pack inside the cutouts: oxide brown up to r_tape, deep well outside.
        tape_a = np.clip(
            np.float32(r_tape + 0.45) - reel.r, np.float32(0.0), np.float32(1.0)
        )
        rim_band = np.clip(
            np.float32(1.0) - np.abs(reel.r - np.float32(r_tape - 0.15)) * np.float32(1.4),
            np.float32(0.0),
            np.float32(1.0),
        ) * tape_a

        # Compose interior (tape pack + outer wrap highlight over dark recessed well).
        out = reel.buf_rgb
        tape_col = reel.tape_rgb + rim_band[..., None] * (reel.tape_rim_rgb - reel.tape_rgb)
        np.subtract(tape_col, reel.well_rgb, out=out)
        out *= tape_a[..., None]
        out += reel.well_rgb

        # Layer brushed-aluminum front flange + spokes over the interior.
        out += metal_a[..., None] * (reel.flange_rgb - out)

        # Subtle dark recess ring around the brass NAB spindle lock cap.
        out *= (np.float32(1.0) - reel.cap_groove * np.float32(0.45))[..., None]

        # Layer central warm brass NAB spindle lock cap + dark center pin.
        out += reel.cap_alpha[..., None] * (reel.hub_rgb - out)

        # Subtle 3-notch rotating NAB spindle lock detail inside the brass cap.
        if reel.r_hub >= 2.4:
            notch_mask = (
                (reel.r >= np.float32(reel.r_hub * 0.40))
                & (reel.r <= np.float32(reel.r_hub * 0.72))
                & (d_perp < np.float32(0.45))
            )
            out[notch_mask] *= np.float32(0.68)

        # Composite the circular reel silhouette onto the frame buffer.
        dst = buf[reel.y0:reel.y1, reel.x0:reel.x1]
        oa = reel.outer_alpha[..., None]
        dst[:] = dst * (np.float32(1.0) - oa) + out * oa

    def __draw_angled_tape_ribbons(
        self,
        buf: NDArray[np.float32],
        left: _ReelGeometry,
        right: _ReelGeometry,
        r_l: float,
        r_r: float,
    ) -> None:
        # Left supply reel -> outer-left edge of left tension roller.
        l_target_x = self.__rx_l - self.__r_roller * 0.75
        l_target_y = self.__ry_roller + self.__r_roller * 0.35
        tx_l, ty_l = self.__circle_tangent_point(
            left.cx, left.cy, r_l, l_target_x, l_target_y, outer_side=1.0
        )
        self.__draw_aa_line(buf, tx_l, ty_l, l_target_x, l_target_y, _COL_TAPE_RIBBON)

        # Right tension roller outer-right edge -> right take-up reel.
        r_target_x = self.__rx_r + self.__r_roller * 0.75
        r_target_y = self.__ry_roller + self.__r_roller * 0.35
        tx_r, ty_r = self.__circle_tangent_point(
            right.cx, right.cy, r_r, r_target_x, r_target_y, outer_side=-1.0
        )
        self.__draw_aa_line(buf, r_target_x, r_target_y, tx_r, ty_r, _COL_TAPE_RIBBON)

    @staticmethod
    def __circle_tangent_point(
        cx: float,
        cy: float,
        radius: float,
        px: float,
        py: float,
        outer_side: float,
    ) -> tuple[float, float]:
        """Compute outer tangent point on circle (cx, cy, radius) from external point (px, py)."""
        dx = px - cx
        dy = py - cy
        dist = math.hypot(dx, dy)
        if dist <= radius + 0.05:
            return (cx, cy + radius)
        phi = math.atan2(dy, dx)
        alpha = math.acos(max(-1.0, min(1.0, radius / dist)))
        theta = phi + outer_side * alpha
        return (cx + radius * math.cos(theta), cy + radius * math.sin(theta))

    def __draw_aa_line(
        self,
        buf: NDArray[np.float32],
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: NDArray[np.float32],
    ) -> None:
        """Fast antialiased subpixel segment stroke for short tape spans."""
        w = self._width
        h = self._height
        dx = x1 - x0
        dy = y1 - y0
        steps = max(2, int(math.ceil(math.hypot(dx, dy) * 2.0)))
        inv_steps = 1.0 / steps

        # Deposit max coverage per pixel in a tiny dict to avoid double-darkening.
        cov: dict[tuple[int, int], float] = {}
        for i in range(steps + 1):
            t = i * inv_steps
            fx = x0 + dx * t
            fy = y0 + dy * t
            ix = int(math.floor(fx))
            iy = int(math.floor(fy))
            ux = fx - ix
            uy = fy - iy
            for ox, wx in ((0, 1.0 - ux), (1, ux)):
                px = ix + ox
                if px < 0 or px >= w:
                    continue
                for oy, wy in ((0, 1.0 - uy), (1, uy)):
                    py = iy + oy
                    if py < 0 or py >= h:
                        continue
                    a = wx * wy
                    if a > 0.04:
                        key = (py, px)
                        prev = cov.get(key, 0.0)
                        if a > prev:
                            cov[key] = a

        for (py, px), alpha in cov.items():
            a = min(1.0, alpha * 1.15)
            buf[py, px] = buf[py, px] * (1.0 - a) + color * a

    def __draw_horizontal_tape_and_rollers(self, buf: NDArray[np.float32]) -> None:
        w = self._width
        h = self._height
        yt = self.__y_tape
        x_start = max(1, int(round(self.__rx_l)))
        x_end = min(w - 2, int(round(self.__rx_r)))

        # Crisp continuous bronze-amber magnetic tape running horizontally across the head block.
        if 0 <= yt < h and x_end >= x_start:
            buf[yt, x_start:x_end + 1] = _COL_TAPE_RIBBON
            # Smooth outer wrap corners hugging the lower cheek of each tension roller.
            if yt - 1 >= 1:
                if x_start - 1 >= 1:
                    buf[yt - 1, x_start - 1] = (
                        buf[yt - 1, x_start - 1] * np.float32(0.35)
                        + _COL_TAPE_RIBBON * np.float32(0.65)
                    )
                if x_end + 1 < w - 1:
                    buf[yt - 1, x_end + 1] = (
                        buf[yt - 1, x_end + 1] * np.float32(0.35)
                        + _COL_TAPE_RIBBON * np.float32(0.65)
                    )

            # Subtle moving specular glint pixel traveling along the tape at true tape velocity!
            span = float(max(1, x_end - x_start))
            glint_x = x_start + (self.__tape_travel % span)
            gx0 = int(math.floor(glint_x))
            frac = glint_x - gx0
            glint_strength = 0.85 if abs(self.__velocity) > 0.05 else 0.35
            for px, weight in ((gx0, (1.0 - frac) * glint_strength), (gx0 + 1, frac * glint_strength)):
                if x_start <= px <= x_end:
                    buf[yt, px] = buf[yt, px] * (1.0 - weight) + _COL_TAPE_GLINT * weight

        # Left & right machined tension guide rollers.
        self.__draw_roller(buf, self.__rx_l, self.__ry_roller, self.__r_roller)
        self.__draw_roller(buf, self.__rx_r, self.__ry_roller, self.__r_roller)

        # Tiny specular contact highlight on the 3-head gaps where tape glides past.
        if w == 64 and h == 32:
            head_glint = 0.14 + (0.12 if self.__mode == 'play' else 0.0)
            for hx in (26, 31, 36):
                buf[22, hx] = np.minimum(255.0, buf[22, hx] * (1.0 + head_glint))

    def __draw_tape_counter(self, buf: NDArray[np.float32]) -> None:
        """Animate subtle 4-digit mechanical tape counter pips between the reels."""
        by = max(2, int(round(3.0 * (self._height / 32.0))))
        bx0 = self._width // 2 - 2
        count = int(self.__tape_progress * 999.0)
        digits = (
            (count // 100) % 10,
            (count // 10) % 10,
            count % 10,
            int(self.__tape_progress * 9999.0) % 10,
        )
        for i, d in enumerate(digits):
            px = bx0 + i
            if 1 <= px < self._width - 1:
                lum = 0.45 + 0.55 * ((d + 1) / 10.0)
                buf[by, px] = np.array(
                    [92.0 * lum, 82.0 * lum, 64.0 * lum], dtype=np.float32
                )

    def __draw_roller(
        self,
        buf: NDArray[np.float32],
        rx: float,
        ry: float,
        radius: float,
    ) -> None:
        w = self._width
        h = self._height
        ix0 = max(0, int(math.floor(rx - radius - 1.0)))
        ix1 = min(w - 1, int(math.ceil(rx + radius + 1.0)))
        iy0 = max(0, int(math.floor(ry - radius - 1.0)))
        iy1 = min(h - 1, int(math.ceil(ry + radius + 1.0)))

        for py in range(iy0, iy1 + 1):
            dy = py - ry
            for px in range(ix0, ix1 + 1):
                dx = px - rx
                dist = math.hypot(dx, dy)
                a = max(0.0, min(1.0, radius + 0.45 - dist))
                if a <= 0.0:
                    continue
                if dist < max(0.45, radius * 0.38):
                    # Dark steel center axle pin.
                    col = np.array([26.0, 30.0, 38.0], dtype=np.float32)
                else:
                    ndotl = (dx * -0.68 + dy * -0.73) / max(0.1, dist)
                    shade = 0.72 + 0.32 * ndotl
                    # Warm silver-brass machined tension roller.
                    col = np.array(
                        [
                            min(245.0, 196.0 * shade),
                            min(238.0, 180.0 * shade),
                            min(220.0, 146.0 * shade),
                        ],
                        dtype=np.float32,
                    )
                buf[py, px] = buf[py, px] * (1.0 - a) + col * a

    def __draw_vu_bar(
        self,
        buf: NDArray[np.float32],
        xs: list[int],
        level: float,
        peak: float,
    ) -> None:
        if not xs:
            return

        n = len(xs)
        y0 = self.__vu_y0
        y1 = self.__vu_y1
        h = self._height
        w = self._width

        lit_float = level * n
        peak_idx = int(math.floor(peak * n - 1e-4)) if peak > 0.04 else -1
        peak_idx = min(n - 1, peak_idx)

        for idx, px in enumerate(xs):
            frac = idx / max(1, n - 1)
            seg_col = self.__vu_segment_color(frac)

            if idx + 1 <= lit_float:
                intensity = 1.0
            elif idx < lit_float:
                intensity = max(0.18, lit_float - idx)
            else:
                intensity = 0.0

            is_peak = idx == peak_idx and peak_idx >= 0 and intensity < 0.85

            if intensity > 0.0:
                col_top = seg_col * intensity
                # Subtle vertical gradient on 2px+ tall LED bars for jewel-like depth.
                col_bot = seg_col * (intensity * 0.80)
                buf[y0, px:px + self.__vu_seg_w] = col_top
                if y1 > y0 + 1:
                    buf[y0 + 1:y1, px:px + self.__vu_seg_w] = col_bot

                # Subtle warm spill glow onto dark recessed bezel above & below.
                spill = seg_col * (0.16 * intensity)
                if y0 - 1 >= 1:
                    buf[y0 - 1, px:px + self.__vu_seg_w] += spill
                if y1 < h - 1:
                    buf[y1, px:px + self.__vu_seg_w] += spill * np.float32(1.15)
            elif is_peak:
                # Floating crisp peak-hold LED (bright core).
                peak_col = np.minimum(255.0, seg_col * np.float32(1.08) + np.float32(18.0))
                buf[y0:y1, px:px + self.__vu_seg_w] = peak_col
                spill = seg_col * np.float32(0.12)
                if y0 - 1 >= 1:
                    buf[y0 - 1, px:px + self.__vu_seg_w] += spill
                if y1 < h - 1:
                    buf[y1, px:px + self.__vu_seg_w] += spill
            else:
                # Subtle unlit recessed LED bar segment.
                buf[y0:y1, px:px + self.__vu_seg_w] = _COL_VU_UNLIT

        # Keep outer chassis edges clean.
        if w > 0:
            buf[0, 0] = _COL_CHASSIS

    @staticmethod
    def __vu_segment_color(frac: float) -> NDArray[np.float32]:
        """Emerald green -> warm amber -> ruby red VU color curve."""
        if frac < 0.62:
            u = np.float32(frac / 0.62)
            return (_COL_VU_GREEN_LO + (_COL_VU_GREEN_HI - _COL_VU_GREEN_LO) * u).astype(np.float32)
        if frac < 0.84:
            u = np.float32((frac - 0.62) / 0.22)
            return (_COL_VU_AMBER * (np.float32(0.95) + np.float32(0.05) * u)).astype(np.float32)
        return _COL_VU_RED

    def __draw_status_jewel(self, buf: NDArray[np.float32]) -> None:
        t = self.__sim_time
        if self.__mode == 'rewind':
            pulse = 0.52 + 0.48 * (0.5 + 0.5 * math.sin(t * 14.0))
            base_col = _COL_JEWEL_REWIND
            halo_gain = 0.44
        elif self.__mode == 'pause':
            pulse = 0.36 + 0.64 * (0.5 + 0.5 * math.sin(t * 2.1))
            base_col = _COL_JEWEL_PAUSE
            halo_gain = 0.36
        else:
            pulse = 0.90 + 0.10 * math.sin(t * 2.4)
            base_col = _COL_JEWEL_PLAY
            halo_gain = 0.34

        x0, x1 = self.__jewel_x0, self.__jewel_x1
        y0, y1 = self.__jewel_y0, self.__jewel_y1
        h = self._height
        w = self._width

        # Soft warm halo spill onto surrounding dark bezel ring.
        halo_r = 2 if w >= 48 else 1
        cx = 0.5 * (x0 + x1 - 1)
        cy = 0.5 * (y0 + y1 - 1)
        hy0 = max(1, y0 - halo_r)
        hy1 = min(h - 1, y1 + halo_r)
        hx0 = max(1, x0 - halo_r)
        hx1 = min(w - 1, x1 + halo_r)

        for py in range(hy0, hy1):
            for px in range(hx0, hx1):
                if x0 <= px < x1 and y0 <= py < y1:
                    continue
                d = math.hypot(px - cx, py - cy)
                falloff = max(0.0, 1.0 - d / (halo_r + 1.25))
                if falloff > 0.0:
                    buf[py, px] += base_col * np.float32(falloff * falloff * halo_gain * pulse)

        # Glowing jewel core with tiny brighter specular upper-left highlight.
        core_col = base_col * np.float32(pulse)
        buf[y0:y1, x0:x1] = core_col
        buf[y0, x0] = np.minimum(255.0, core_col + np.float32(42.0 * pulse))
