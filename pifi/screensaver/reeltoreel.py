"""
Hi-Fi Reel to Reel Screensaver.

Dieter Rams / Braun / Teenage Engineering minimalist reel-to-reel tape deck
synced to Sonos playback (via SoCo) with seamless standalone autonomous mode.
Pure glowing geometry on a deep matte-black ground, crafted natively for
64x32 RGB LED panels and scaled cleanly to smaller displays such as 32x16.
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

# Braun / Dieter Rams / Teenage Engineering minimalist color palette
# calibrated for a real walnut-framed RGB LED matrix (pure black ground).
_COL_FLANGE = np.array([220.0, 218.0, 212.0], dtype=np.float32)
_COL_SPOKE = np.array([212.0, 210.0, 204.0], dtype=np.float32)
_COL_HUB = np.array([220.0, 218.0, 212.0], dtype=np.float32)
_COL_GUIDE = np.array([220.0, 218.0, 212.0], dtype=np.float32)
_COL_HEAD = np.array([216.0, 214.0, 208.0], dtype=np.float32)

_COL_TAPE_PACK = np.array([142.0, 68.0, 26.0], dtype=np.float32)
_COL_TAPE_EDGE = np.array([204.0, 112.0, 46.0], dtype=np.float32)
_COL_TAPE_LINE = np.array([175.0, 92.0, 38.0], dtype=np.float32)
_COL_TAPE_GLINT = np.array([242.0, 186.0, 122.0], dtype=np.float32)

_COL_VU_BASE = np.array([22.0, 22.0, 24.0], dtype=np.float32)
_COL_VU_TICK = np.array([165.0, 162.0, 154.0], dtype=np.float32)
_COL_VU_PEAK = np.array([255.0, 88.0, 20.0], dtype=np.float32)

_COL_STATUS_PLAY = np.array([68.0, 212.0, 118.0], dtype=np.float32)
_COL_STATUS_PAUSE = np.array([255.0, 98.0, 24.0], dtype=np.float32)
_COL_STATUS_REWIND = np.array([255.0, 48.0, 28.0], dtype=np.float32)


class _ReelGeometry:
    """Precomputed bounding-box polar grids and crisp geometric masks for one reel."""

    def __init__(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_hub_ring: float,
        r_hub: float,
        r_tape_max: float,
        w_spoke: float,
        ring_half_w: float,
        ring_aa: float,
        width: int,
        height: int,
    ) -> None:
        self.cx = cx
        self.cy = cy
        self.r_outer = r_outer
        self.r_hub_ring = r_hub_ring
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

        # Razor-crisp ~1px uniform anti-aliased outer flange ring.
        self.outer_ring_a: NDArray[np.float32] = np.clip(
            (np.float32(ring_half_w + ring_aa) - np.abs(r - np.float32(r_outer)))
            / np.float32(ring_aa),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)

        # Razor-crisp ~1px center hub ring.
        self.hub_ring_a: NDArray[np.float32] = np.clip(
            (np.float32(ring_half_w + ring_aa) - np.abs(r - np.float32(r_hub_ring)))
            / np.float32(ring_aa),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)

        # Pure jet-black spindle hole interior mask (clears anything inside the hub ring).
        self.spindle_hole_a: NDArray[np.float32] = np.clip(
            (np.float32(r_hub_ring) - r) / np.float32(max(0.35, ring_aa)),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)

        # Annular clip mask keeping tape pack strictly outside the hub ring.
        self.tape_inner_a: NDArray[np.float32] = np.clip(
            (r - np.float32(r_hub_ring - 0.15)) / np.float32(max(0.45, ring_aa)),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)

        # Radial envelope clipping the 3 spokes cleanly between hub ring and outer flange.
        spoke_in = np.clip(
            (r - np.float32(r_hub_ring - 0.15)) / np.float32(0.45),
            np.float32(0.0),
            np.float32(1.0),
        )
        spoke_out = np.clip(
            (np.float32(r_outer + 0.15) - r) / np.float32(0.45),
            np.float32(0.0),
            np.float32(1.0),
        )
        self.spoke_radial_a: NDArray[np.float32] = (spoke_in * spoke_out).astype(np.float32)

        # Minimalist circular strobe ring radius for high-RPM fast rewind.
        r_strobe = 0.5 * (r_hub_ring + r_outer)
        self.strobe_ring_a: NDArray[np.float32] = np.clip(
            (np.float32(0.72) - np.abs(r - np.float32(r_strobe))) / np.float32(0.55),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)

        # Preallocated per-reel working buffers to eliminate per-tick heap allocations.
        bh = self.y1 - self.y0
        bw = self.x1 - self.x0
        self.buf_rel: NDArray[np.float32] = np.empty((bh, bw), dtype=np.float32)
        self.buf_trail: NDArray[np.float32] = np.empty((bh, bw), dtype=np.float32)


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
        self.__left_reel: _ReelGeometry | None = None
        self.__right_reel: _ReelGeometry | None = None

        # Layout metrics (computed in _setup for current display size).
        self.__scale: float = 1.0
        self.__guide_l: tuple[int, int] = (6, 24)
        self.__guide_r: tuple[int, int] = (57, 24)
        self.__wrap_l: tuple[float, float] = (5.5, 24.8)
        self.__wrap_r: tuple[float, float] = (57.5, 24.8)
        self.__y_tape: int = 25
        self.__head_y: int = 23
        self.__head_x0: int = 30
        self.__head_x1: int = 34
        self.__vu_y: int = 29
        self.__vu_left_xs: list[int] = []
        self.__vu_right_xs: list[int] = []
        self.__status_x0: int = 31
        self.__status_x1: int = 33
        self.__status_y: int = 29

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
        self.__volume_scale: float = 1.0
        self.__vu_sonos_synced: bool = False

        # Background Sonos polling thread & synchronized state.
        self.__stop_event: threading.Event = threading.Event()
        self.__state_lock: threading.Lock = threading.Lock()
        self.__poll_thread: threading.Thread | None = None

        self.__sonos_connected: bool = False
        self.__sonos_state: str = ''
        self.__sonos_position_s: float = 0.0
        self.__sonos_duration_s: float = 0.0
        self.__sonos_track_key: tuple[str, str] = ('', '')
        self.__sonos_volume: float = 0.7
        self.__sonos_muted: bool = False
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
        self.__volume_scale = 1.0
        self.__vu_sonos_synced = False

        with self.__state_lock:
            self.__sonos_connected = False
            self.__sonos_state = ''
            self.__sonos_position_s = 0.0
            self.__sonos_duration_s = 0.0
            self.__sonos_track_key = ('', '')
            self.__sonos_volume = 0.7
            self.__sonos_muted = False
            self.__sonos_poll_mono = 0.0
        self.__was_sonos_connected = False
        self.__last_sonos_track_key = None
        self.__last_sonos_pos_s = None

        self.__build_layout()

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
    # Minimalist geometric layout precomputation
    # ------------------------------------------------------------------

    def __build_layout(self) -> None:
        w = self._width
        h = self._height
        sx = w / 64.0
        sy = h / 32.0
        s = min(sx, sy)
        self.__scale = s

        if w == 64 and h == 32:
            # Swiss-grid pixel-exact Braun / TE geometry for 64x32.
            cx_l, cx_r, cy = 17.0, 46.0, 12.0
            r_outer = 9.95
            r_hub_ring = 2.35
            r_hub = 2.80
            r_tape_max = 8.75
            w_spoke = 0.40
            ring_half_w = 0.22
            ring_aa = 0.56

            self.__guide_l = (6, 24)
            self.__guide_r = (57, 24)
            self.__wrap_l = (6.0, 24.4)
            self.__wrap_r = (57.0, 24.4)
            self.__y_tape = 25
            self.__head_y = 23
            self.__head_x0 = 30
            self.__head_x1 = 34

            self.__vu_y = 29
            self.__status_x0 = 31
            self.__status_x1 = 33
            self.__status_y = 29
            # 11 crisp 1px ticks per side expanding symmetrically outward from center,
            # outer tips flush with guide pins at x=6 and x=57.
            self.__vu_left_xs = list(range(26, 5, -2))
            self.__vu_right_xs = list(range(37, 58, 2))
        elif w == 32 and h == 16:
            # Pixel-exact minimalist layout for 32x16 (3-4-5 Pythagorean outer circles).
            cx_l, cx_r, cy = 8.0, 23.0, 6.0
            r_outer = 4.95
            r_hub_ring = 1.25
            r_hub = 1.65
            r_tape_max = 4.15
            w_spoke = 0.26
            ring_half_w = 0.20
            ring_aa = 0.52

            self.__guide_l = (3, 12)
            self.__guide_r = (28, 12)
            self.__wrap_l = (3.0, 12.4)
            self.__wrap_r = (28.0, 12.4)
            self.__y_tape = 13
            self.__head_y = 11
            self.__head_x0 = 15
            self.__head_x1 = 17

            self.__vu_y = 15
            self.__status_x0 = 15
            self.__status_x1 = 17
            self.__status_y = 15
            # 5 crisp 1px ticks per side expanding symmetrically outward from center.
            self.__vu_left_xs = list(range(11, 2, -2))
            self.__vu_right_xs = list(range(20, 29, 2))
        else:
            cx_l = max(3.5, round(17.0 * sx))
            cx_r = min(w - 4.5, float(w - 1) - cx_l)
            cy = max(3.5, round(12.0 * sy))
            max_r_y = max(2.2, cy - 1.0)
            max_r_x = max(2.2, (cx_r - cx_l) * 0.40)
            r_outer = min(9.95 * s, max_r_y, max_r_x)
            r_hub_ring = max(1.15, r_outer * 0.24)
            r_hub = max(r_hub_ring + 0.35, r_outer * 0.28)
            r_tape_max = max(r_hub + 0.6, r_outer * 0.88)
            w_spoke = max(0.20, 0.40 * s)
            ring_half_w = max(0.18, 0.22 * min(1.2, s))
            ring_aa = 0.55

            gx_l = max(1, int(round(6.0 * sx)))
            gx_r = min(w - 2, w - 1 - gx_l)
            y_tape = min(h - 3, max(int(math.ceil(cy + r_outer)) + 1, int(round(25.0 * sy))))
            gy = max(1, y_tape - 1)
            self.__guide_l = (gx_l, gy)
            self.__guide_r = (gx_r, gy)
            self.__wrap_l = (float(gx_l), gy + 0.4)
            self.__wrap_r = (float(gx_r), gy + 0.4)
            self.__y_tape = y_tape

            head_w = max(2, int(round(4.0 * sx)))
            if head_w % 2 != w % 2 and head_w + 1 <= w:
                head_w += 1
            self.__head_x0 = max(1, (w - head_w) // 2)
            self.__head_x1 = min(w - 1, self.__head_x0 + head_w)
            self.__head_y = max(1, y_tape - 2)

            self.__vu_y = min(h - 1, max(y_tape + 2, int(round(29.0 * sy))))
            self.__status_y = self.__vu_y
            st_w = 2 if w >= 24 else 1
            self.__status_x0 = max(1, (w - st_w) // 2)
            self.__status_x1 = min(w - 1, self.__status_x0 + st_w)

            gap = max(2, int(round(4.0 * sx)))
            l_inner = max(gx_l, self.__status_x0 - gap - 1)
            r_inner = min(gx_r, self.__status_x1 + gap)
            step = 2 if (l_inner - gx_l) >= 6 else 1
            self.__vu_left_xs = list(range(l_inner, gx_l - 1, -step))
            self.__vu_right_xs = list(range(r_inner, gx_r + 1, step))

        self.__left_reel = _ReelGeometry(
            cx=cx_l,
            cy=cy,
            r_outer=r_outer,
            r_hub_ring=r_hub_ring,
            r_hub=r_hub,
            r_tape_max=r_tape_max,
            w_spoke=w_spoke,
            ring_half_w=ring_half_w,
            ring_aa=ring_aa,
            width=w,
            height=h,
        )
        self.__right_reel = _ReelGeometry(
            cx=cx_r,
            cy=cy,
            r_outer=r_outer,
            r_hub_ring=r_hub_ring,
            r_hub=r_hub,
            r_tape_max=r_tape_max,
            w_spoke=w_spoke,
            ring_half_w=ring_half_w,
            ring_aa=ring_aa,
            width=w,
            height=h,
        )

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
                        self.__sonos_volume = 0.7
                        self.__sonos_muted = False
                    retry_wait = min(15.0, max(5.0, self.__update_interval * 5.0))
                    self.__stop_event.wait(retry_wait)
                    continue
                consecutive_errors = 0

            if self.__stop_event.is_set():
                break

            try:
                self.__poll_sonos(speaker)
                consecutive_errors = 0
            except Exception as exc:
                consecutive_errors += 1
                self._logger.debug(f"Sonos poll error ({consecutive_errors}): {exc}")
                if consecutive_errors >= 3:
                    speaker = None
                    with self.__state_lock:
                        self.__sonos_connected = False
                        self.__sonos_volume = 0.7
                        self.__sonos_muted = False

            self.__stop_event.wait(self.__update_interval)

    def __poll_sonos(self, speaker: Any) -> None:
        """Poll transport, track, volume, and mute from a Sonos speaker."""
        transport = speaker.get_current_transport_info()
        track = speaker.get_current_track_info()

        state = str((transport or {}).get('current_transport_state', '') or '')
        title = str((track or {}).get('title', '') or '')
        uri = str((track or {}).get('uri', '') or '')
        pos_s = self.__parse_time(str((track or {}).get('position', '') or ''))
        dur_s = self.__parse_time(str((track or {}).get('duration', '') or ''))

        with self.__state_lock:
            volume = self.__sonos_volume
            muted = self.__sonos_muted

        try:
            raw_vol = speaker.volume
            if raw_vol is not None:
                volume = max(0, min(100, int(raw_vol))) / 100.0
        except Exception as exc:
            self._logger.debug(f"Sonos volume poll error: {exc}")

        try:
            raw_mute = speaker.mute
            if raw_mute is not None:
                muted = bool(raw_mute)
        except Exception as exc:
            self._logger.debug(f"Sonos mute poll error: {exc}")

        now_mono = time.monotonic()
        with self.__state_lock:
            self.__sonos_connected = True
            self.__sonos_state = state
            self.__sonos_position_s = pos_s
            self.__sonos_duration_s = dur_s
            self.__sonos_track_key = (title, uri)
            self.__sonos_volume = volume
            self.__sonos_muted = muted
            self.__sonos_poll_mono = now_mono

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
        with self.__state_lock:
            connected = self.__sonos_connected
            sonos_volume = self.__sonos_volume
            sonos_muted = self.__sonos_muted

        if connected:
            is_silenced = sonos_muted or sonos_volume <= 0.0
            if is_silenced:
                target_vol_scale = 0.0
            else:
                vol = max(0.0, min(1.0, sonos_volume))
                target_vol_scale = 0.15 + 0.85 * (vol ** 0.7)

            if not self.__vu_sonos_synced:
                self.__volume_scale = target_vol_scale
                self.__vu_sonos_synced = True
            else:
                vol_slew = 1.0 - math.exp(-dt / 0.14)
                self.__volume_scale += (target_vol_scale - self.__volume_scale) * vol_slew
                if target_vol_scale == 0.0 and self.__volume_scale < 0.002:
                    self.__volume_scale = 0.0
        else:
            self.__vu_sonos_synced = False
            is_silenced = False
            vol_slew = 1.0 - math.exp(-dt / 0.14)
            self.__volume_scale += (1.0 - self.__volume_scale) * vol_slew

        if self.__mode == 'play' and self.__velocity > 0.12 and not is_silenced:
            t = self.__sim_time
            drive = min(1.0, self.__velocity) * self.__volume_scale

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
    # Minimalist Braun / Teenage Engineering frame rendering
    # ------------------------------------------------------------------

    def __render(self) -> None:
        buf = self.__work_f32
        buf.fill(0.0)

        left = self.__left_reel
        right = self.__right_reel
        if left is None or right is None:
            np.copyto(self.__frame, buf.astype(np.uint8))
            return

        r_l, r_r = self.__tape_radii()

        # 1. Angled copper tape hairlines from true outer pack tangents to guide pins.
        #    Drawn before the reels so the tape runs transparently through the open
        #    cutouts while passing cleanly behind the rotating spokes and outer flange.
        self.__draw_angled_tape_lines(buf, left, right, r_l, r_r)

        # 2. Both stark geometric reels (copper pack + spokes + outer flange + hub).
        rewind_blur = max(0.0, min(1.0, (abs(self.__velocity) - 1.5) / 4.5))
        self.__render_reel(buf, left, self.__angle_l, r_l, rewind_blur)
        self.__render_reel(buf, right, self.__angle_r, r_r, rewind_blur)

        # 3. Bottom hairline tape run, moving glint pixel, 1px guide dots, & head dash.
        self.__draw_tape_path_and_head(buf)

        # 4. Minimalist monochrome stereo level ticks, orange peak pips, & status pip.
        self.__draw_vu_bar(buf, self.__vu_left_xs, self.__vu_l, self.__peak_l)
        self.__draw_vu_bar(buf, self.__vu_right_xs, self.__vu_r, self.__peak_r)
        self.__draw_status_indicator(buf)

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
        dst = buf[reel.y0:reel.y1, reel.x0:reel.x1]

        # 1. Dynamic flat matte warm copper-amber tape pack + crisp brighter outer edge.
        tape_presence = max(0.0, min(1.0, (r_tape - reel.r_hub) / 0.45))
        if tape_presence > 0.0:
            tape_outer = np.clip(
                (np.float32(r_tape + 0.45) - reel.r) / np.float32(0.75),
                np.float32(0.0),
                np.float32(1.0),
            )
            tape_a = tape_outer * reel.tape_inner_a * np.float32(tape_presence)

            # Crisp 1px brighter copper outer rim so exact pack radius reads clearly.
            edge_a = (
                np.clip(
                    (np.float32(0.75) - np.abs(reel.r - np.float32(r_tape - 0.15)))
                    / np.float32(0.60),
                    np.float32(0.0),
                    np.float32(1.0),
                )
                * tape_a
            )
            tape_col = _COL_TAPE_PACK + edge_a[..., None] * (_COL_TAPE_EDGE - _COL_TAPE_PACK)
            dst[:] = dst * (np.float32(1.0) - tape_a[..., None]) + tape_col * tape_a[..., None]

        # 2. Pure jet-black spindle hole interior (masks any tape inside hub ring).
        hole_inv = (np.float32(1.0) - reel.spindle_hole_a)[..., None]
        dst *= hole_inv

        # 3. 3 rotating geometric spokes (with clean circular strobe ring on fast rewind).
        rel = reel.buf_rel
        np.subtract(reel.theta, np.float32(angle), out=rel)
        np.mod(rel, np.float32(_TWO_PI_OVER_3), out=rel)
        rel -= np.float32(_PI_OVER_3)

        d_perp = reel.r * np.abs(np.sin(rel))
        spoke_a = (
            np.clip(
                (np.float32(reel.w_spoke + 0.52) - d_perp) / np.float32(0.62),
                np.float32(0.0),
                np.float32(1.0),
            )
            * reel.spoke_radial_a
        )

        if rewind_blur > 0.0:
            blur_f = np.float32(rewind_blur)
            # Clean minimalist circular optical strobe ring behind fast-spinning spokes
            # without muddying the matte copper tape pack underneath.
            trail = reel.buf_trail
            np.subtract(np.float32(angle + _PI_OVER_3), reel.theta, out=trail)
            np.mod(trail, np.float32(_TWO_PI_OVER_3), out=trail)

            arc_pulse = np.exp(trail * np.float32(-2.2))
            strobe_a = (
                reel.strobe_ring_a
                * blur_f
                * (np.float32(0.28) + np.float32(0.68) * arc_pulse)
            )
            spoke_a = np.clip(
                np.maximum(
                    spoke_a * (np.float32(1.0) - np.float32(0.58) * blur_f),
                    strobe_a,
                ),
                np.float32(0.0),
                np.float32(1.0),
            )

        dst[:] = dst * (np.float32(1.0) - spoke_a[..., None]) + _COL_SPOKE * spoke_a[..., None]

        # 4. Crisp 1px warm-white center hub ring & outer flange ring on top.
        hub_a = reel.hub_ring_a[..., None]
        dst[:] = dst * (np.float32(1.0) - hub_a) + _COL_HUB * hub_a

        flange_a = reel.outer_ring_a[..., None]
        dst[:] = dst * (np.float32(1.0) - flange_a) + _COL_FLANGE * flange_a

    def __draw_angled_tape_lines(
        self,
        buf: NDArray[np.float32],
        left: _ReelGeometry,
        right: _ReelGeometry,
        r_l: float,
        r_r: float,
    ) -> None:
        wlx, wly = self.__wrap_l
        tx_l, ty_l = self.__circle_tangent_point(
            left.cx, left.cy, r_l, wlx, wly, outer_side=1.0
        )
        self.__draw_crisp_segment(buf, tx_l, ty_l, wlx, wly, _COL_TAPE_LINE)

        wrx, wry = self.__wrap_r
        tx_r, ty_r = self.__circle_tangent_point(
            right.cx, right.cy, r_r, wrx, wry, outer_side=-1.0
        )
        self.__draw_crisp_segment(buf, wrx, wry, tx_r, ty_r, _COL_TAPE_LINE)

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

    def __draw_crisp_segment(
        self,
        buf: NDArray[np.float32],
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: NDArray[np.float32],
    ) -> None:
        """Draw a razor-sharp 1px antialiased line using exact point-to-segment distance."""
        w = self._width
        h = self._height
        ix0 = max(0, int(math.floor(min(x0, x1))) - 1)
        ix1 = min(w - 1, int(math.ceil(max(x0, x1))) + 1)
        iy0 = max(0, int(math.floor(min(y0, y1))) - 1)
        iy1 = min(h - 1, int(math.ceil(max(y0, y1))) + 1)

        dx = x1 - x0
        dy = y1 - y0
        len_sq = dx * dx + dy * dy
        if len_sq < 1e-6:
            return
        inv_len_sq = 1.0 / len_sq

        for py in range(iy0, iy1 + 1):
            ry = py - y0
            for px in range(ix0, ix1 + 1):
                rx = px - x0
                t = (rx * dx + ry * dy) * inv_len_sq
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dist = math.hypot(rx - t * dx, ry - t * dy)
                if dist < 0.85:
                    a = min(1.0, (0.85 - dist) / 0.62)
                    buf[py, px] = buf[py, px] * (1.0 - a) + color * a

    def __draw_tape_path_and_head(self, buf: NDArray[np.float32]) -> None:
        w = self._width
        h = self._height
        yt = self.__y_tape
        gx_l, gy_l = self.__guide_l
        gx_r, gy_r = self.__guide_r

        # Crisp 1px copper-amber horizontal tape hairline between the two guide pins.
        x_start = max(0, gx_l)
        x_end = min(w - 1, gx_r)
        if 0 <= yt < h and x_end >= x_start:
            buf[yt, x_start:x_end + 1] = _COL_TAPE_LINE

            # Subtle warm glint pixel traveling along the tape at true linear tape velocity.
            speed_ratio = min(1.0, abs(self.__velocity) / 0.35)
            if speed_ratio > 0.05 and x_end > x_start:
                span = float(x_end - x_start)
                glint_x = x_start + (self.__tape_travel % span)
                gx0 = int(math.floor(glint_x))
                frac = glint_x - gx0
                strength = 0.82 * speed_ratio
                for px, weight in (
                    (gx0, (1.0 - frac) * strength),
                    (gx0 + 1, frac * strength),
                ):
                    if x_start <= px <= x_end:
                        buf[yt, px] = (
                            buf[yt, px] * (1.0 - weight) + _COL_TAPE_GLINT * weight
                        )

        # Two crisp 1px warm-white guide dots at left & right roller positions.
        if 0 <= gy_l < h and 0 <= gx_l < w:
            buf[gy_l, gx_l] = _COL_GUIDE
        if 0 <= gy_r < h and 0 <= gx_r < w:
            buf[gy_r, gx_r] = _COL_GUIDE

        # Minimalist 4px horizontal off-white 1px head mark with 1px gap above the tape.
        if 0 <= self.__head_y < h and self.__head_x1 > self.__head_x0:
            buf[self.__head_y, self.__head_x0:self.__head_x1] = _COL_HEAD

    def __draw_vu_bar(
        self,
        buf: NDArray[np.float32],
        xs: list[int],
        level: float,
        peak: float,
    ) -> None:
        y = self.__vu_y
        if not xs or y < 0 or y >= self._height:
            return

        n = len(xs)
        lit_float = level * n
        peak_idx = int(math.floor(peak * n - 1e-4)) if peak > 0.05 else -1
        peak_idx = min(n - 1, peak_idx)

        for idx, px in enumerate(xs):
            if px < 0 or px >= self._width:
                continue

            if idx == peak_idx and peak_idx >= 0 and self.__mode != 'rewind':
                # Single iconic Teenage Engineering / Braun signal-orange peak-hold pip.
                buf[y, px] = _COL_VU_PEAK
            elif idx + 1 <= lit_float:
                buf[y, px] = _COL_VU_TICK
            elif idx < lit_float:
                frac = max(0.0, min(1.0, lit_float - idx))
                buf[y, px] = _COL_VU_BASE + (_COL_VU_TICK - _COL_VU_BASE) * np.float32(frac)
            else:
                # Subtle dim dotted baseline anchoring the bottom scale when quiet/paused.
                buf[y, px] = _COL_VU_BASE

    def __draw_status_indicator(self, buf: NDArray[np.float32]) -> None:
        y = self.__status_y
        if y < 0 or y >= self._height or self.__status_x1 <= self.__status_x0:
            return

        t = self.__sim_time
        if self.__mode == 'rewind':
            pulse = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(t * 14.0))
            col = _COL_STATUS_REWIND * np.float32(pulse)
        elif self.__mode == 'pause':
            pulse = 0.36 + 0.64 * (0.5 + 0.5 * math.sin(t * 2.1))
            col = _COL_STATUS_PAUSE * np.float32(pulse)
        else:
            pulse = 0.94 + 0.06 * math.sin(t * 2.2)
            col = _COL_STATUS_PLAY * np.float32(pulse)

        buf[y, self.__status_x0:self.__status_x1] = col
