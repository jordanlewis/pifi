"""
Seismograph Drum screensaver.

A tactile, rotating cylindrical chart-drum seismograph designed natively for
64x32 RGB LED matrices (and scaling cleanly down to 32x16), driven by live
USGS global earthquake GeoJSON feeds with realistic three-phase waveform
synthesis (P-wave onset, S-wave mainshock, and exponential coda tail).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import threading
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray
import requests

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver

_T = TypeVar('_T')

DEFAULT_FEED_URL = 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson'
DEFAULT_UPDATE_INTERVAL = 300.0
DEFAULT_THEME = 'amber_drum'
DEFAULT_SCROLL_SPEED = 1.0
DEFAULT_TICK_SLEEP = 0.033
BASE_SCROLL_COLS_PER_SEC = 7.5
FETCH_TIMEOUT_SEC = 6.0


@dataclass(frozen=True)
class SeismicEvent:
    """Normalized earthquake event parsed from USGS GeoJSON or synthesized."""

    event_id: str
    magnitude: float
    time_ms: int
    depth_km: float


@dataclass
class _ActiveQuake:
    """State for an earthquake waveform currently being etched onto the drum."""

    event: SeismicEvent
    start_time: float
    p_dur: float
    s_dur: float
    coda_dur: float
    peak_amp: float
    peak_energy: float
    f_p: float
    f_s: float
    f_c1: float
    f_c2: float
    f_c3: float
    ph1: float
    ph2: float
    ph3: float
    ph4: float
    ph5: float
    ph6: float
    ph7: float

    @property
    def total_dur(self) -> float:
        return self.p_dur + self.s_dur + self.coda_dur


@dataclass(frozen=True)
class _ThemeSpec:
    """Color palette specification for a drum theme."""

    # Cylindrical drum surface RGB (edge -> center -> upper sheen)
    drum_edge: tuple[float, float, float]
    drum_center: tuple[float, float, float]
    drum_sheen: tuple[float, float, float]
    # Vertical grid & horizontal baseline deltas (signed RGB)
    grid_delta: tuple[float, float, float]
    baseline_delta: tuple[float, float, float]
    subline_delta: tuple[float, float, float]
    # End-caps and knurled rollers
    roller_base: tuple[int, int, int]
    roller_mid: tuple[int, int, int]
    roller_hi: tuple[int, int, int]
    flange_left: tuple[float, float, float]
    flange_right: tuple[float, float, float]
    margin_channel: tuple[int, int, int]
    drum_rim: tuple[float, float, float]
    # Right-side mechanical chassis bay
    bay_bg: tuple[int, int, int]
    bay_post: tuple[int, int, int]
    bay_rail: tuple[int, int, int]
    # Fixed brass/copper pivot turret
    turret_outer: tuple[int, int, int]
    turret_hi: tuple[int, int, int]
    turret_axle: tuple[int, int, int]
    # Stylus arm gradient (pivot -> tip)
    arm_pivot_rgb: tuple[float, float, float]
    arm_tip_rgb: tuple[float, float, float]
    # Stylus nib colors (calm -> flared) and nib halo
    nib_calm: tuple[float, float, float]
    nib_hot: tuple[float, float, float]
    nib_halo: tuple[float, float, float]
    # Ghost trace colors (previous 1 and 2 drum revolutions) and alpha
    ghost_upper: tuple[float, float, float]
    ghost_lower: tuple[float, float, float]
    ghost_alpha_upper: float
    ghost_alpha_lower: float
    # Live trace energy ramp: calm -> moderate -> strong peak
    trace_calm: tuple[float, float, float]
    trace_mod: tuple[float, float, float]
    trace_peak: tuple[float, float, float]
    # Halo blending behavior
    halo_base_alpha: float
    halo_energy_boost: float
    bridge_alpha: float


_THEMES: dict[str, _ThemeSpec] = {
    'amber_drum': _ThemeSpec(
        drum_edge=(10.0, 6.0, 4.0),
        drum_center=(32.0, 21.0, 11.0),
        drum_sheen=(42.0, 28.0, 15.0),
        grid_delta=(20.0, 14.0, 7.0),
        baseline_delta=(19.0, 14.0, 7.0),
        subline_delta=(0.0, 0.0, 0.0),
        roller_base=(42, 29, 14),
        roller_mid=(84, 58, 27),
        roller_hi=(152, 108, 48),
        flange_left=(118.0, 84.0, 38.0),
        flange_right=(90.0, 62.0, 28.0),
        margin_channel=(22, 16, 10),
        drum_rim=(102.0, 72.0, 34.0),
        bay_bg=(9, 8, 9),
        bay_post=(28, 22, 16),
        bay_rail=(38, 30, 20),
        turret_outer=(148, 92, 40),
        turret_hi=(226, 174, 88),
        turret_axle=(255, 236, 188),
        arm_pivot_rgb=(214.0, 160.0, 76.0),
        arm_tip_rgb=(238.0, 212.0, 160.0),
        nib_calm=(255.0, 236.0, 178.0),
        nib_hot=(255.0, 255.0, 240.0),
        nib_halo=(255.0, 154.0, 54.0),
        ghost_upper=(112.0, 76.0, 38.0),
        ghost_lower=(86.0, 56.0, 28.0),
        ghost_alpha_upper=0.38,
        ghost_alpha_lower=0.28,
        trace_calm=(250.0, 212.0, 130.0),
        trace_mod=(255.0, 135.0, 42.0),
        trace_peak=(255.0, 52.0, 42.0),
        halo_base_alpha=0.14,
        halo_energy_boost=0.28,
        bridge_alpha=0.88,
    ),
    'paper_drum': _ThemeSpec(
        drum_edge=(84.0, 72.0, 54.0),
        drum_center=(174.0, 158.0, 128.0),
        drum_sheen=(190.0, 174.0, 144.0),
        grid_delta=(-28.0, -22.0, -20.0),
        baseline_delta=(-26.0, -30.0, -24.0),
        subline_delta=(0.0, 0.0, 0.0),
        roller_base=(68, 48, 24),
        roller_mid=(118, 86, 40),
        roller_hi=(184, 140, 68),
        flange_left=(146.0, 108.0, 50.0),
        flange_right=(116.0, 84.0, 38.0),
        margin_channel=(34, 24, 15),
        drum_rim=(122.0, 88.0, 42.0),
        bay_bg=(18, 14, 12),
        bay_post=(44, 34, 24),
        bay_rail=(56, 42, 26),
        turret_outer=(156, 100, 44),
        turret_hi=(232, 182, 96),
        turret_axle=(255, 242, 204),
        arm_pivot_rgb=(218.0, 168.0, 82.0),
        arm_tip_rgb=(172.0, 124.0, 60.0),
        nib_calm=(180.0, 32.0, 30.0),
        nib_hot=(248.0, 40.0, 40.0),
        nib_halo=(215.0, 72.0, 48.0),
        ghost_upper=(82.0, 74.0, 66.0),
        ghost_lower=(104.0, 94.0, 80.0),
        ghost_alpha_upper=0.40,
        ghost_alpha_lower=0.28,
        trace_calm=(30.0, 26.0, 36.0),
        trace_mod=(184.0, 46.0, 24.0),
        trace_peak=(226.0, 18.0, 26.0),
        halo_base_alpha=0.12,
        halo_energy_boost=0.20,
        bridge_alpha=0.86,
    ),
}

# Pip LUT: 0=empty, 1=gold (M2.5-3.9), 2=orange (M4.0-5.4), 3=crimson (M5.5+), 4=crimson core
_PIP_LUT: NDArray[np.uint8] = np.array(
    [
        [0, 0, 0],
        [248, 202, 64],
        [255, 132, 34],
        [245, 42, 42],
        [255, 118, 84],
    ],
    dtype=np.uint8,
)


def parse_usgs_geojson(payload: Any, max_events: int = 60) -> list[SeismicEvent]:
    """Parse a USGS GeoJSON FeatureCollection into a newest/largest interleaved queue.

    Extracts ``properties.mag`` (float), ``properties.time`` (ms epoch), and
    ``geometry.coordinates[2]`` (depth km), ignoring malformed or non-positive
    magnitude entries. Returns a deduplicated list interleaving the largest
    and most recent earthquakes for visual variety and immediacy.
    """
    if not isinstance(payload, dict):
        return []
    features = payload.get('features')
    if not isinstance(features, list):
        return []

    parsed: list[SeismicEvent] = []
    seen_raw: set[str] = set()
    for idx, feat in enumerate(features):
        if not isinstance(feat, dict):
            continue
        props = feat.get('properties')
        geom = feat.get('geometry')
        if not isinstance(props, dict):
            continue

        raw_mag = props.get('mag')
        if isinstance(raw_mag, bool) or not isinstance(raw_mag, (int, float)):
            continue
        mag = float(raw_mag)
        if not math.isfinite(mag) or mag <= 0.0:
            continue

        raw_time = props.get('time', 0)
        if isinstance(raw_time, bool) or not isinstance(raw_time, (int, float)):
            time_ms = 0
        else:
            time_ms = int(raw_time) if math.isfinite(float(raw_time)) else 0

        depth_km = 10.0
        if isinstance(geom, dict):
            coords = geom.get('coordinates')
            if isinstance(coords, (list, tuple)) and len(coords) >= 3:
                raw_depth = coords[2]
                if not isinstance(raw_depth, bool) and isinstance(raw_depth, (int, float)):
                    depth_val = float(raw_depth)
                    if math.isfinite(depth_val):
                        depth_km = max(0.0, depth_val)

        raw_id = feat.get('id')
        event_id = str(raw_id) if raw_id is not None and str(raw_id) else f'usgs-{time_ms}-{idx}'
        if event_id in seen_raw:
            continue
        seen_raw.add(event_id)

        parsed.append(
            SeismicEvent(
                event_id=event_id,
                magnitude=mag,
                time_ms=time_ms,
                depth_km=depth_km,
            )
        )

    if not parsed:
        return []

    by_mag = sorted(parsed, key=lambda ev: (ev.magnitude, ev.time_ms), reverse=True)
    by_time = sorted(parsed, key=lambda ev: (ev.time_ms, ev.magnitude), reverse=True)

    mixed: list[SeismicEvent] = []
    picked: set[str] = set()
    i_mag = 0
    i_time = 0
    limit = min(max_events, len(parsed))
    take_mag = True

    while len(mixed) < limit and (i_mag < len(by_mag) or i_time < len(by_time)):
        if take_mag:
            while i_mag < len(by_mag) and by_mag[i_mag].event_id in picked:
                i_mag += 1
            if i_mag < len(by_mag):
                ev = by_mag[i_mag]
                i_mag += 1
                picked.add(ev.event_id)
                mixed.append(ev)
        else:
            while i_time < len(by_time) and by_time[i_time].event_id in picked:
                i_time += 1
            if i_time < len(by_time):
                ev = by_time[i_time]
                i_time += 1
                picked.add(ev.event_id)
                mixed.append(ev)
        take_mag = not take_mag

    return mixed


class Seismograph(Screensaver):
    """Scrolling cylindrical drum seismograph driven by live USGS earthquake data."""

    def __init__(self, led_frame_player: Any = None) -> None:
        super().__init__(led_frame_player)

        self._live_data: bool = bool(self._get_cfg('live_data', True))
        self._feed_url: str = str(self._get_cfg('feed_url', DEFAULT_FEED_URL))
        raw_interval = float(self._get_cfg('update_interval', DEFAULT_UPDATE_INTERVAL))
        self._update_interval: float = max(15.0, raw_interval)
        theme_name = str(self._get_cfg('theme', DEFAULT_THEME))
        self._theme_name: str = theme_name if theme_name in _THEMES else DEFAULT_THEME
        self._theme: _ThemeSpec = _THEMES[self._theme_name]
        raw_speed = float(self._get_cfg('scroll_speed', DEFAULT_SCROLL_SPEED))
        self._scroll_speed: float = max(0.1, min(5.0, raw_speed))

        # Simulation timestep adapts to configured tick_sleep, falling back to ~30 FPS
        # when tick_sleep is 0 (such as in automated render tests).
        raw_sleep = float(self._tick_sleep) if self._tick_sleep else 0.0
        self._dt: float = max(0.01, min(0.1, raw_sleep)) if raw_sleep > 0.0 else DEFAULT_TICK_SLEEP

        # Display geometry (native 64x32, adapts cleanly to 32x16 and arbitrary sizes)
        w = int(self._width)
        h = int(self._height)
        self._cap_h: int = 2 if h >= 24 else 1
        self._drum_top: int = self._cap_h
        self._drum_bot: int = max(self._drum_top + 4, h - self._cap_h - 1)
        self._drum_h: int = self._drum_bot - self._drum_top + 1
        self._y_mid: float = float(self._drum_top + (self._drum_h - 1) // 2)
        self._max_amp: float = max(2.5, (self._drum_h - 1) * 0.5 - 2.0)
        self._amp_scale: float = self._max_amp / 11.5

        if w >= 48:
            self._x_tip: int = w - 12          # 52 on 64w
            self._drum_end: int = w - 9        # 55 on 64w (drum surface: 0..54, rim: 55)
            self._x_pivot: int = w - 3         # 61 on 64w
            self._grid_spacing: int = 8
        else:
            self._x_tip = max(8, w - 7)        # 25 on 32w
            self._drum_end = min(w - 4, self._x_tip + 2)  # 27 on 32w
            self._x_pivot = w - 2              # 30 on 32w
            self._grid_spacing = 6

        self._trace_len: int = self._x_tip + 1  # 53 on 64w, 26 on 32w
        self._ghost_len: int = self._drum_end   # 55 on 64w (wraps seamlessly to right drum rim!)
        self._ghost_offset: int = max(4, round(self._drum_h * 0.32))  # 9 on 64x32, 4 on 32x16
        self._ghost_scale: float = 0.34
        self._ghost_clamp: float = max(1.6, min(3.5, self._ghost_offset * 0.38))
        self._pip_y: int = h - 2 if self._cap_h >= 2 else h - 1
        self._small_display_halo_scale: float = 1.0 if h >= 24 else 0.70

        # Private RNG so global random state is untouched
        self._rng: random.Random = random.Random()
        self._synth_counter: int = 0

        # Background feed synchronization
        self._queue_lock: threading.Lock = threading.Lock()
        self._live_queue: deque[SeismicEvent] = deque()
        self._seen_feed_ids: set[str] = set()
        self._stop_event: threading.Event | None = None
        self._fetch_thread: threading.Thread | None = None

        # Preallocated rendering buffers (populated in _setup)
        self._backdrop: NDArray[np.float32] = np.zeros((h, w, 3), dtype=np.float32)
        self._work: NDArray[np.float32] = np.zeros((h, w, 3), dtype=np.float32)
        self._frame: NDArray[np.uint8] = np.zeros((h, w, 3), dtype=np.uint8)
        self._grid_col_rgb: NDArray[np.float32] = np.zeros((self._drum_h, 1, 3), dtype=np.float32)
        self._knurl_pattern: NDArray[np.float32] = np.zeros((4, 3), dtype=np.float32)
        self._knurl_row_buf: NDArray[np.float32] = np.zeros((self._drum_end, 3), dtype=np.float32)
        self._trace_lut: NDArray[np.float32] = np.zeros((256, 3), dtype=np.float32)
        self._y_drum_i: NDArray[np.int32] = np.arange(
            self._drum_top, self._drum_bot + 1, dtype=np.int32
        )[:, np.newaxis]
        self._y_drum_dist_norm: NDArray[np.float32] = (
            np.abs(self._y_drum_i.astype(np.float32) - np.float32(self._y_mid))
            / np.float32(max(1.0, self._max_amp))
        ).astype(np.float32)
        self._trace_x: NDArray[np.int32] = np.arange(self._trace_len, dtype=np.int32)

        # Precomputed stylus-arm bounding-box coordinate grids
        self._arm_x0: int = self._x_tip
        self._arm_x1: int = min(w - 1, self._x_pivot + 1)
        arm_xs = np.arange(self._arm_x0, self._arm_x1 + 1, dtype=np.float32)
        arm_ys = np.arange(self._drum_top, self._drum_bot + 1, dtype=np.float32)
        self._arm_xx: NDArray[np.float32] = np.broadcast_to(
            arm_xs[np.newaxis, :], (self._drum_h, arm_xs.size)
        )
        self._arm_yy: NDArray[np.float32] = np.broadcast_to(
            arm_ys[:, np.newaxis], (self._drum_h, arm_xs.size)
        )
        self._arm_on_drum_mask: NDArray[np.bool_] = self._arm_xx < float(self._drum_end)

        # Rolling trace, ghost (full drum width), energy, and margin-pip buffers
        self._trace_disp: NDArray[np.float32] = np.zeros(self._trace_len, dtype=np.float32)
        self._trace_env: NDArray[np.float32] = np.zeros(self._trace_len, dtype=np.float32)
        self._ghost_upper_disp: NDArray[np.float32] = np.zeros(self._ghost_len, dtype=np.float32)
        self._ghost_lower_disp: NDArray[np.float32] = np.zeros(self._ghost_len, dtype=np.float32)
        self._pip_buf: NDArray[np.int8] = np.zeros(self._trace_len, dtype=np.int8)
        self._pending_pip_codes: deque[int] = deque()

        # Simulation state
        self._sim_time: float = 0.0
        self._scroll_accum: float = 0.0
        self._scroll_cols: int = 0
        self._active_quake: _ActiveQuake | None = None
        self._next_event_time: float = 1.5
        self._micro_phase: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._micro_noise: float = 0.0
        self._pending_disp: float = 0.0
        self._pending_env: float = 0.0
        self._has_pending: bool = False
        self._tip_disp: float = 0.0
        self._tip_flare: float = 0.0

    @classmethod
    def get_id(cls) -> str:
        return 'seismograph'

    @classmethod
    def get_name(cls) -> str:
        return 'Seismograph Drum'

    @classmethod
    def get_description(cls) -> str:
        return 'Scrolling drum seismograph driven by live USGS global earthquake data.'

    @staticmethod
    def parse_usgs_geojson(payload: Any, max_events: int = 60) -> list[SeismicEvent]:
        """Parse USGS GeoJSON FeatureCollection into a sorted/interleaved event queue."""
        return parse_usgs_geojson(payload, max_events=max_events)

    @staticmethod
    def _get_cfg(key: str, default: _T) -> _T:
        val = Config.get(f'screensavers.configs.seismograph.{key}', default)
        return default if val is None else val

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _setup(self) -> None:
        self._build_luts_and_backdrop()

        self._sim_time = 0.0
        self._scroll_accum = 0.0
        self._scroll_cols = 0
        self._active_quake = None
        self._next_event_time = 1.5
        self._micro_phase = (
            self._rng.uniform(0.0, math.tau),
            self._rng.uniform(0.0, math.tau),
            self._rng.uniform(0.0, math.tau),
            self._rng.uniform(0.0, math.tau),
        )
        self._micro_noise = 0.0
        self._pending_disp = 0.0
        self._pending_env = 0.0
        self._has_pending = False
        self._tip_disp = 0.0
        self._tip_flare = 0.0
        self._pip_buf.fill(0)
        self._pending_pip_codes.clear()

        self._seed_initial_traces()

        if self._live_data:
            stop_event = threading.Event()
            self._stop_event = stop_event
            thread = threading.Thread(
                target=self._fetch_loop,
                args=(stop_event,),
                name='seismograph-usgs-fetch',
                daemon=True,
            )
            self._fetch_thread = thread
            thread.start()

    def _teardown(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
            self._stop_event = None
        self._fetch_thread = None

    def _tick(self) -> bool | None:
        self._advance_simulation(self._dt)
        self._render_frame()
        self._led_frame_player.play_frame(self._frame.copy())
        return True

    # ------------------------------------------------------------------
    # Public / Testable Event Helpers
    # ------------------------------------------------------------------

    def trigger_earthquake(
        self,
        magnitude: float,
        depth_km: float = 12.0,
        event_id: str = 'manual',
    ) -> None:
        """Start a specific earthquake waveform immediately at the current sim time."""
        ev = SeismicEvent(
            event_id=event_id,
            magnitude=float(magnitude),
            time_ms=0,
            depth_km=max(0.0, float(depth_km)),
        )
        self._begin_quake(ev)

    # ------------------------------------------------------------------
    # Background USGS Feed Fetcher
    # ------------------------------------------------------------------

    def _fetch_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            self._fetch_once(stop_event)
            if stop_event.wait(self._update_interval):
                break

    def _fetch_once(self, stop_event: threading.Event) -> None:
        try:
            response = requests.get(
                self._feed_url,
                timeout=FETCH_TIMEOUT_SEC,
                headers={'User-Agent': 'pifi-seismograph/1.0'},
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            self._logger.debug(f'USGS earthquake fetch failed (using synthetic fallback): {exc}')
            return

        if stop_event.is_set():
            return

        events = parse_usgs_geojson(payload)
        if not events:
            return

        with self._queue_lock:
            fresh = [ev for ev in events if ev.event_id not in self._seen_feed_ids]
            if fresh:
                for ev in fresh:
                    self._seen_feed_ids.add(ev.event_id)
                # Put newly discovered global events at the front while keeping variety
                existing = [ev for ev in self._live_queue if ev.event_id not in {f.event_id for f in fresh}]
                self._live_queue = deque((fresh + existing)[:80])
            elif not self._live_queue:
                self._live_queue = deque(events)
                self._seen_feed_ids.update(ev.event_id for ev in events)

        self._logger.info(f'Loaded {len(events)} USGS earthquake events')

    def _dequeue_next_event(self, first_event: bool = False) -> SeismicEvent:
        with self._queue_lock:
            if self._live_queue:
                ev = self._live_queue.popleft()
                # Rotate played live events to the back so real quakes keep replaying between refreshes
                self._live_queue.append(ev)
                return ev
        return self._synthesize_event(first_event=first_event)

    def _synthesize_event(self, first_event: bool = False) -> SeismicEvent:
        """Synthesize a realistic Gutenberg-Richter earthquake (M2.5 - M6.5)."""
        self._synth_counter += 1
        if first_event:
            # Ensure a crisp, clearly readable opening tremor ~1.5s after start
            mag = self._rng.uniform(4.2, 5.5)
        else:
            # Gutenberg-Richter exponential tail over [2.5, 6.5]
            mag = 2.5 + self._rng.expovariate(1.12)
            while mag > 6.5:
                mag = 2.5 + self._rng.expovariate(1.12)
        if self._rng.random() < 0.78:
            depth = self._rng.uniform(4.0, 38.0)
        else:
            depth = self._rng.uniform(50.0, 260.0)
        return SeismicEvent(
            event_id=f'synth-{self._synth_counter}',
            magnitude=round(mag, 1),
            time_ms=0,
            depth_km=round(depth, 1),
        )

    # ------------------------------------------------------------------
    # Waveform Synthesis & Simulation
    # ------------------------------------------------------------------

    def _seed_initial_traces(self) -> None:
        """Pre-populate live and ghost traces with calm ambient microseisms and faint past history."""
        step_dt = 1.0 / (BASE_SCROLL_COLS_PER_SEC * self._scroll_speed)
        for i in range(self._trace_len):
            t_back = -(self._trace_len - 1 - i) * step_dt
            self._trace_disp[i] = self._ambient_microseism(t_back)
            self._trace_env[i] = 0.0

        # Populate previous-rotation helicorder ghost lines across full drum width
        upper_peak_pos = int(self._ghost_len * 0.32)
        lower_peak_pos = int(self._ghost_len * 0.66)
        for i in range(self._ghost_len):
            t_u = -18.0 + i * step_dt
            t_l = -36.0 + i * step_dt
            base_u = self._ambient_microseism(t_u) * 1.4
            base_l = self._ambient_microseism(t_l) * 1.3

            # Faint past moderate tremor etched on upper revolution
            du = (i - upper_peak_pos) / max(3.0, self._ghost_len * 0.095)
            env_u = math.exp(-0.5 * du * du) if abs(du) < 3.0 else 0.0
            burst_u = env_u * 6.8 * self._amp_scale * math.sin(i * 1.15 + 0.6)

            # Fainter distant tremor etched on lower revolution
            dl = (i - lower_peak_pos) / max(3.0, self._ghost_len * 0.08)
            env_l = math.exp(-0.5 * dl * dl) if abs(dl) < 3.0 else 0.0
            burst_l = env_l * 5.4 * self._amp_scale * math.sin(i * 1.32 + 2.1)

            self._ghost_upper_disp[i] = base_u + burst_u
            self._ghost_lower_disp[i] = base_l + burst_l

        self._tip_disp = float(self._trace_disp[-1])

    def _magnitude_to_amp(self, magnitude: float) -> float:
        """Map earthquake magnitude smoothly to pixel excursion at 64x32 (scaled for display height).

        Anchor points at 64x32:
          M2.5 -> +-3.5 px
          M4.5 -> +-7.5 px
          M6.0+ -> +-11.5 px (nearly full drum)
        """
        if magnitude <= 2.5:
            amp64 = max(1.8, 3.5 - 1.2 * (2.5 - magnitude))
        elif magnitude <= 6.0:
            t = (magnitude - 2.5) / 3.5
            amp64 = 3.5 + 8.0 * (t ** 1.24)
        else:
            amp64 = min(12.2, 11.5 + 0.55 * (magnitude - 6.0))
        return min(self._max_amp, amp64 * self._amp_scale)

    def _begin_quake(self, event: SeismicEvent) -> None:
        mag = event.magnitude
        mag_norm = max(0.0, min(1.0, (mag - 2.5) / 3.5))
        depth_factor = min(1.0, event.depth_km / 180.0)

        p_dur = max(1.2, min(2.0, 1.22 + 0.42 * depth_factor + self._rng.uniform(0.0, 0.32)))
        s_dur = max(2.5, min(5.0, 2.55 + 2.15 * mag_norm + self._rng.uniform(-0.15, 0.30)))
        coda_dur = max(2.5, min(5.0, 2.55 + 2.20 * mag_norm + self._rng.uniform(-0.15, 0.30)))

        peak_amp = self._magnitude_to_amp(mag)
        peak_energy = max(0.24, min(1.0, 0.24 + 0.76 * (mag_norm ** 0.92)))

        # Deeper quakes tend to have slightly crisper body waves; larger quakes lower S-period.
        # Frequencies tuned to scroll rate (7.5 px/s) so every P-wave & S-wave cycle has crisp
        # column-to-column legibility without fusing into solid blocks.
        f_p = self._rng.uniform(1.95, 2.35) + 0.15 * depth_factor
        f_s = self._rng.uniform(1.22, 1.56) - 0.14 * mag_norm
        f_c1 = f_s * self._rng.uniform(1.08, 1.24)
        f_c2 = f_s * self._rng.uniform(1.52, 1.76)
        f_c3 = f_s * self._rng.uniform(0.64, 0.78)

        self._active_quake = _ActiveQuake(
            event=event,
            start_time=self._sim_time,
            p_dur=p_dur,
            s_dur=s_dur,
            coda_dur=coda_dur,
            peak_amp=peak_amp,
            peak_energy=peak_energy,
            f_p=f_p,
            f_s=f_s,
            f_c1=f_c1,
            f_c2=f_c2,
            f_c3=f_c3,
            ph1=self._rng.uniform(0.0, math.tau),
            ph2=self._rng.uniform(0.0, math.tau),
            ph3=self._rng.uniform(0.0, math.tau),
            ph4=self._rng.uniform(0.0, math.tau),
            ph5=self._rng.uniform(0.0, math.tau),
            ph6=self._rng.uniform(0.0, math.tau),
            ph7=self._rng.uniform(0.0, math.tau),
        )

        # Schedule next event ~8-16s out while preserving a calm breather after coda
        quake_end = self._sim_time + self._active_quake.total_dur
        cadence_target = self._sim_time + self._rng.uniform(9.5, 16.0)
        calm_target = quake_end + self._rng.uniform(3.2, 6.2)
        self._next_event_time = max(cadence_target, calm_target)

        # Stamp a crisp 1-3px magnitude pip on the scrolling bottom margin rail
        self._queue_margin_pip(mag)

    def _queue_margin_pip(self, magnitude: float) -> None:
        self._pending_pip_codes.clear()
        if magnitude >= 5.5:
            # 3px crimson marker with luminous core
            self._pending_pip_codes.extend((3, 4, 3))
        elif magnitude >= 4.0:
            # 2px bright orange marker
            self._pending_pip_codes.extend((2, 2))
        else:
            # 1px gold marker (M2.5 - M3.9)
            self._pending_pip_codes.append(1)

    def _ambient_microseism(self, t: float) -> float:
        p0, p1, p2, p3 = self._micro_phase
        swell = (
            0.34 * math.sin(math.tau * 0.27 * t + p0)
            + 0.24 * math.sin(math.tau * 0.49 * t + p1)
            + 0.16 * math.sin(math.tau * 1.18 * t + p2)
            + 0.09 * math.sin(math.tau * 2.41 * t + p3)
        )
        return (swell + self._micro_noise) * self._amp_scale

    def _evaluate_quake(self, q: _ActiveQuake, t: float) -> tuple[float, float]:
        elapsed = t - q.start_time
        if elapsed < 0.0 or elapsed >= q.total_dur:
            return 0.0, 0.0

        # Phase 1: P-wave onset (sharp, higher frequency, ~25% peak amplitude)
        if elapsed < q.p_dur:
            u = elapsed / q.p_dur
            attack = min(1.0, u / 0.10)
            body = 0.72 + 0.28 * math.sin(math.pi * u)
            env = 0.25 * attack * body
            wave = (
                0.62 * math.sin(math.tau * q.f_p * elapsed + q.ph1)
                + 0.38 * math.sin(math.tau * (q.f_p * 1.43) * elapsed + q.ph2)
            )
            return q.peak_amp * env * wave, q.peak_energy * min(1.0, env * 1.55)

        # Phase 2: S-wave mainshock (sweeping lower-frequency harmonic beating)
        s_elapsed = elapsed - q.p_dur
        if s_elapsed < q.s_dur:
            u = s_elapsed / q.s_dur
            s_attack = 1.0 - math.exp(-u * 12.0)
            s_shape = 0.44 + 0.56 * math.sin(math.pi * (u ** 0.70))
            s_env = s_attack * s_shape
            beat = 0.80 + 0.20 * math.cos(math.tau * 0.58 * s_elapsed + q.ph6)
            s_wave = (
                0.58 * math.sin(math.tau * q.f_s * s_elapsed + q.ph3)
                + 0.28 * math.sin(math.tau * (q.f_s * 1.47) * s_elapsed + q.ph4)
                + 0.14 * math.sin(math.tau * (q.f_s * 0.67) * s_elapsed + q.ph5)
            )

            # Brief P-wave residual blending seamlessly into S onset
            p_tail = 0.20 * math.exp(-s_elapsed * 7.5) * math.sin(
                math.tau * q.f_p * elapsed + q.ph1
            )
            # Soft-saturated crest boost so M5.8-6.0+ S-waves sweep dramatically across the drum
            raw_s = 1.22 * s_env * beat * s_wave + p_tail
            disp = q.peak_amp * math.tanh(raw_s * 1.08) / math.tanh(1.08)
            env_energy = q.peak_energy * min(1.0, 0.28 + 0.80 * s_env)
            return disp, env_energy

        # Phase 3: Coda tail (organic exponential decay settling back to microseisms)
        c_elapsed = s_elapsed - q.s_dur
        u = c_elapsed / q.coda_dur
        coda_env = 0.44 * math.exp(-3.3 * u) * (1.0 - u * u * u)
        t_cont = q.s_dur + c_elapsed
        c_wave = (
            0.50 * math.sin(math.tau * q.f_c1 * t_cont + q.ph3)
            + 0.32 * math.sin(math.tau * q.f_c2 * t_cont + q.ph4)
            + 0.18 * math.sin(math.tau * q.f_c3 * t_cont + q.ph7)
        )
        disp = q.peak_amp * coda_env * c_wave
        env_energy = q.peak_energy * min(1.0, coda_env * 1.65)
        return disp, env_energy

    def _advance_simulation(self, dt: float) -> None:
        self._sim_time += dt

        # Gentle AR(1) filtered microseism texture
        self._micro_noise = 0.72 * self._micro_noise + self._rng.uniform(-0.14, 0.14)

        # Trigger scheduled earthquake onset
        if self._active_quake is None and self._sim_time >= self._next_event_time:
            first_ev = self._synth_counter == 0 and self._sim_time < 3.0
            self._begin_quake(self._dequeue_next_event(first_event=first_ev))

        # Evaluate instantaneous stylus displacement
        ambient = self._ambient_microseism(self._sim_time)
        quake_disp = 0.0
        quake_env = 0.0
        if self._active_quake is not None:
            if self._sim_time - self._active_quake.start_time >= self._active_quake.total_dur:
                self._active_quake = None
            else:
                quake_disp, quake_env = self._evaluate_quake(self._active_quake, self._sim_time)

        disp = max(-self._max_amp, min(self._max_amp, ambient + quake_disp))
        self._tip_disp = disp

        # Smooth nib flare responds quickly to tremor energy & sudden deflections
        inst_energy = min(1.0, abs(disp) / max(1.0, self._max_amp))
        target_flare = min(1.0, 0.55 * quake_env + 0.55 * inst_energy)
        self._tip_flare = self._tip_flare * 0.65 + target_flare * 0.35

        # Peak-preserving sub-tick capture prevents fast S-wave spikes from aliasing between columns
        if not self._has_pending or abs(disp) >= abs(self._pending_disp):
            self._pending_disp = disp
            self._has_pending = True
        if quake_env > self._pending_env:
            self._pending_env = quake_env

        # Advance fractional scroll accumulator
        self._scroll_accum += dt * BASE_SCROLL_COLS_PER_SEC * self._scroll_speed
        while self._scroll_accum >= 1.0:
            self._scroll_accum -= 1.0
            self._shift_drum_column(self._pending_disp, self._pending_env)
            self._pending_disp = disp
            self._pending_env = quake_env
            self._has_pending = False

        # Live contact column tracks instantaneous stylus tip for smooth 30 FPS nib response
        self._trace_disp[-1] = self._tip_disp
        self._trace_env[-1] = max(quake_env, float(self._trace_env[-1]) * 0.85)

    def _shift_drum_column(self, new_disp: float, new_env: float) -> None:
        self._scroll_cols += 1

        # Helicorder continuity: samples scrolling off left edge reappear on previous-rotation ghost tracks
        leaving_live = float(self._trace_disp[0])
        leaving_upper = float(self._ghost_upper_disp[0])

        self._ghost_lower_disp[:-1] = self._ghost_lower_disp[1:]
        self._ghost_lower_disp[-1] = leaving_upper

        self._ghost_upper_disp[:-1] = self._ghost_upper_disp[1:]
        self._ghost_upper_disp[-1] = leaving_live

        self._trace_disp[:-1] = self._trace_disp[1:]
        self._trace_disp[-1] = new_disp

        self._trace_env[:-1] = self._trace_env[1:]
        self._trace_env[-1] = new_env

        self._pip_buf[:-1] = self._pip_buf[1:]
        if self._pending_pip_codes:
            self._pip_buf[-1] = self._pending_pip_codes.popleft()
        else:
            self._pip_buf[-1] = 0

    # ------------------------------------------------------------------
    # Precomputed Backdrop & LUTs
    # ------------------------------------------------------------------

    def _build_luts_and_backdrop(self) -> None:
        th = self._theme
        w = int(self._width)
        h = int(self._height)
        d_top = self._drum_top
        d_bot = self._drum_bot
        d_h = self._drum_h
        d_end = self._drum_end

        # 256-entry trace color ramp: calm ivory-amber -> tangerine-orange -> molten crimson
        t_lut = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        c0 = np.array(th.trace_calm, dtype=np.float32)
        c1 = np.array(th.trace_mod, dtype=np.float32)
        c2 = np.array(th.trace_peak, dtype=np.float32)
        pivot_e = 0.46
        for i in range(256):
            e = float(t_lut[i])
            if e <= pivot_e:
                a = e / pivot_e
                self._trace_lut[i] = c0 * (1.0 - a) + c1 * a
            else:
                a = (e - pivot_e) / (1.0 - pivot_e)
                self._trace_lut[i] = c1 * (1.0 - a) + c2 * a

        # Knurled roller 4px repeating pattern (bright machined ridge + bevel + groove)
        self._knurl_pattern[0] = th.roller_hi
        self._knurl_pattern[1] = th.roller_mid
        self._knurl_pattern[2] = th.roller_base
        self._knurl_pattern[3] = th.roller_base

        bg = np.zeros((h, w, 3), dtype=np.float32)

        # 1. Right-side mechanical chassis bay
        bg[:, d_end:] = th.bay_bg
        bg[:, w - 1] = th.bay_post
        # Top & bottom instrument chassis rails
        bg[:self._cap_h, d_end:] = th.bay_rail
        bg[h - self._cap_h:, d_end:] = th.bay_rail

        # 2. Cylindrical drum surface shading (y = d_top..d_bot, x = 0..d_end-1)
        ys = np.arange(d_top, d_bot + 1, dtype=np.float32)
        half_h = max(1.0, (d_h - 1) * 0.5)
        u = np.clip((ys - self._y_mid) / half_h, -1.0, 1.0)
        cyl = np.power(np.maximum(0.0, np.cos(u * (math.pi * 0.47))), 1.30)
        # Subtle overhead specular sheen slightly above the cylinder equator
        sheen = np.exp(-np.square((u + 0.24) / 0.30)) * 0.55

        edge_c = np.array(th.drum_edge, dtype=np.float32)
        ctr_c = np.array(th.drum_center, dtype=np.float32)
        shn_c = np.array(th.drum_sheen, dtype=np.float32)
        drum_col = (
            edge_c[np.newaxis, :] * (1.0 - cyl[:, np.newaxis])
            + ctr_c[np.newaxis, :] * cyl[:, np.newaxis]
            + (shn_c - ctr_c)[np.newaxis, :] * sheen[:, np.newaxis]
        )
        bg[d_top:d_bot + 1, :d_end] = drum_col[:, np.newaxis, :]

        # Subtle left/right cylinder edge vignette on the outermost drum column
        if d_end >= 4:
            bg[d_top:d_bot + 1, d_end - 1] *= 0.80
            bg[d_top:d_bot + 1, 0] *= 0.92

        # Vertical grid column colors modulated by cylindrical curve
        g_delta = np.array(th.grid_delta, dtype=np.float32)
        g_mod = (0.42 + 0.58 * cyl)[:, np.newaxis]
        self._grid_col_rgb = np.clip(
            drum_col + g_delta[np.newaxis, :] * g_mod, 0.0, 255.0
        ).astype(np.float32)[:, np.newaxis, :]

        # 3. Horizontal center baseline & subtle ghost-track graduations
        mid_row = int(round(self._y_mid))
        b_delta = np.array(th.baseline_delta, dtype=np.float32)
        s_delta = np.array(th.subline_delta, dtype=np.float32)
        bg[mid_row, :d_end] = np.clip(bg[mid_row, :d_end] + b_delta, 0.0, 255.0)
        for g_row in (mid_row - self._ghost_offset, mid_row + self._ghost_offset):
            if d_top <= g_row <= d_bot:
                bg[g_row, :d_end] = np.clip(bg[g_row, :d_end] + s_delta, 0.0, 255.0)

        # 4. Brushed-brass drum end-caps & curved right brass drum rim
        if self._cap_h >= 2:
            # Top flange at y=1 with subtle warm brushed sheen
            xs_flange = np.linspace(0.0, 1.0, d_end, dtype=np.float32)
            sheen_x = 0.5 + 0.5 * np.sin(xs_flange * math.pi)
            fl_l = np.array(th.flange_left, dtype=np.float32)
            fl_r = np.array(th.flange_right, dtype=np.float32)
            bg[1, :d_end] = fl_r[np.newaxis, :] + (fl_l - fl_r)[np.newaxis, :] * sheen_x[:, np.newaxis]
            # Bottom recessed margin channel at y=h-2 for glowing magnitude pips
            bg[h - 2, :d_end] = th.margin_channel
            if d_end >= 2:
                bg[h - 2, d_end - 1] = fl_r * 0.72

        # Curved 1px vertical brushed-brass drum end-ring at x=d_end
        if d_end < w:
            rim_c = np.array(th.drum_rim, dtype=np.float32)
            bg[d_top:d_bot + 1, d_end] = rim_c[np.newaxis, :] * (0.35 + 0.65 * cyl[:, np.newaxis])
            if self._cap_h >= 2:
                bg[1, d_end] = th.flange_left
                bg[h - 2, d_end] = th.flange_right

        # 5. Subtle mechanical damping coil/bracket ticks on right wall
        if w >= 48:
            for y_tick in (mid_row - 5, mid_row + 5):
                if d_top <= y_tick <= d_bot:
                    bg[y_tick, w - 2:w] = th.bay_rail

        self._backdrop = np.clip(bg, 0.0, 255.0)

    # ------------------------------------------------------------------
    # Vectorized Frame Rendering
    # ------------------------------------------------------------------

    def _render_frame(self) -> None:
        th = self._theme
        w = int(self._width)
        h = int(self._height)
        d_top = self._drum_top
        d_bot = self._drum_bot
        d_end = self._drum_end
        t_len = self._trace_len

        np.copyto(self._work, self._backdrop)

        # 1. Rotating knurled roller ticks on top (y=0) and bottom (y=h-1) end-caps
        knurl_phase = self._scroll_cols & 3
        k_idx = (np.arange(d_end, dtype=np.int32) + knurl_phase) & 3
        np.take(self._knurl_pattern, k_idx, axis=0, out=self._knurl_row_buf)
        self._work[0, :d_end] = self._knurl_row_buf
        if self._cap_h >= 2:
            self._work[h - 1, :d_end] = self._knurl_row_buf
        else:
            # On 32x16 single-pixel bottom rail, keep subtle knurl under margin pips
            self._work[h - 1, :d_end] = self._knurl_row_buf * 0.55

        # 2. Scrolling 1px vertical time-grid rules in exact lockstep with the trace
        first_gx = (self._grid_spacing - (self._scroll_cols % self._grid_spacing)) % self._grid_spacing
        grid_xs = np.arange(first_gx, d_end, self._grid_spacing, dtype=np.int32)
        if grid_xs.size:
            self._work[d_top:d_bot + 1, grid_xs] = self._grid_col_rgb

        full_drum_view = self._work[d_top:d_bot + 1, :d_end]
        drum_view = self._work[d_top:d_bot + 1, :t_len]

        # 3. Previous-rotation helicorder ghost traces spanning the full cylindrical drum width
        self._draw_ghost_trace(
            full_drum_view,
            self._ghost_lower_disp,
            self._y_mid + self._ghost_offset,
            th.ghost_lower,
            th.ghost_alpha_lower,
        )
        self._draw_ghost_trace(
            full_drum_view,
            self._ghost_upper_disp,
            self._y_mid - self._ghost_offset,
            th.ghost_upper,
            th.ghost_alpha_upper,
        )

        # 4. Crisp continuous live seismic trace + 1px warm phosphor / ink-bleed halo
        self._draw_live_trace(drum_view)

        # 5. Scrolling margin magnitude pips along bottom brass margin rail
        nz_pips = np.flatnonzero(self._pip_buf)
        if nz_pips.size:
            pip_colors = _PIP_LUT[self._pip_buf[nz_pips]].astype(np.float32)
            self._work[self._pip_y, nz_pips] = pip_colors
            # Subtle upward illumination onto bottom edge of drum
            glow_y = self._pip_y - 1
            if glow_y >= d_top:
                self._work[glow_y, nz_pips] = (
                    self._work[glow_y, nz_pips] * 0.74 + pip_colors * 0.26
                )

        # 6. Anti-aliased pivoting brass stylus arm, cast shadow, pivot turret & glowing nib
        self._draw_stylus_assembly(w)

        # Finalize uint8 RGB output buffer
        np.clip(self._work, 0.0, 255.0, out=self._work)
        np.copyto(self._frame, self._work, casting='unsafe')

    def _draw_ghost_trace(
        self,
        drum_view: NDArray[np.float32],
        disp_buf: NDArray[np.float32],
        center_y: float,
        color: tuple[float, float, float],
        alpha: float,
    ) -> None:
        g_disp = np.clip(disp_buf * self._ghost_scale, -self._ghost_clamp, self._ghost_clamp)
        y_abs = np.clip(center_y + g_disp, float(self._drum_top), float(self._drum_bot))
        yi = np.rint(y_abs).astype(np.int32)
        yp = np.empty_like(yi)
        yp[0] = yi[0]
        yp[1:] = yi[:-1]

        diff = yi - yp
        span_lo = np.where(diff > 1, yp + 1, yi)
        span_hi = np.where(diff < -1, yp - 1, yi)
        mask = (self._y_drum_i >= span_lo[np.newaxis, :]) & (
            self._y_drum_i <= span_hi[np.newaxis, :]
        )
        col_arr = np.array(color, dtype=np.float32)
        drum_view[mask] = drum_view[mask] * (1.0 - alpha) + col_arr * alpha

    def _draw_live_trace(self, drum_view: NDArray[np.float32]) -> None:
        th = self._theme
        y_abs = np.clip(
            self._y_mid + self._trace_disp,
            float(self._drum_top),
            float(self._drum_bot),
        )
        yi = np.rint(y_abs).astype(np.int32)
        frac = y_abs - yi.astype(np.float32)  # in [-0.5, 0.5]

        yp = np.empty_like(yi)
        yp[0] = yi[0]
        yp[1:] = yi[:-1]

        # Continuous vertical spans without thickening 1px diagonal steps
        diff = yi - yp
        span_lo = np.where(diff > 1, yp + 1, yi)
        span_hi = np.where(diff < -1, yp - 1, yi)

        span_mask = (self._y_drum_i >= span_lo[np.newaxis, :]) & (
            self._y_drum_i <= span_hi[np.newaxis, :]
        )
        halo_up_mask = self._y_drum_i == (span_lo[np.newaxis, :] - 1)
        halo_dn_mask = self._y_drum_i == (span_hi[np.newaxis, :] + 1)

        # Per-pixel thermal energy combines tremor envelope + vertical excursion
        env_row = self._trace_env[np.newaxis, :]
        pixel_energy = np.clip(
            0.44 * env_row + 0.68 * self._y_drum_dist_norm * (0.36 + 0.64 * env_row),
            0.0,
            1.0,
        )
        lut_idx = (pixel_energy * 255.0).astype(np.int32)
        trace_rgb = self._trace_lut[lut_idx]

        # 1px warm phosphor / ink-bleed halo above and below the trace with gentle subpixel lean
        h_scale = self._small_display_halo_scale
        base_h = (th.halo_base_alpha + th.halo_energy_boost * self._trace_env) * h_scale
        alpha_up = np.clip(base_h + np.maximum(0.0, -frac) * 0.22 * h_scale, 0.0, 0.58)
        alpha_dn = np.clip(base_h + np.maximum(0.0, frac) * 0.22 * h_scale, 0.0, 0.58)

        up_y, up_x = np.nonzero(halo_up_mask)
        if up_y.size:
            au = alpha_up[up_x, np.newaxis]
            drum_view[up_y, up_x] = drum_view[up_y, up_x] * (1.0 - au) + trace_rgb[up_y, up_x] * au

        dn_y, dn_x = np.nonzero(halo_dn_mask)
        if dn_y.size:
            ad = alpha_dn[dn_x, np.newaxis]
            drum_view[dn_y, dn_x] = drum_view[dn_y, dn_x] * (1.0 - ad) + trace_rgb[dn_y, dn_x] * ad

        # Draw connecting vertical bridge strokes slightly softer than exact sample crests
        bridge_a = th.bridge_alpha
        drum_view[span_mask] = (
            drum_view[span_mask] * (1.0 - bridge_a) + trace_rgb[span_mask] * bridge_a
        )
        # Exact sample crest pixels at full crisp intensity
        peak_rows = yi - self._drum_top
        drum_view[peak_rows, self._trace_x] = trace_rgb[peak_rows, self._trace_x]

    def _draw_stylus_assembly(self, width: int) -> None:
        th = self._theme
        d_top = self._drum_top
        d_bot = self._drum_bot
        x0 = self._arm_x0
        x1 = self._arm_x1
        x_piv = float(self._x_pivot)
        y_piv = self._y_mid
        x_tip = float(self._x_tip)
        y_tip = max(float(d_top), min(float(d_bot), self._y_mid + self._tip_disp))

        dx = x_tip - x_piv
        dy = y_tip - y_piv
        seg_len_sq = max(1e-5, dx * dx + dy * dy)

        # Cast shadow 1px below the brass arm where it hovers over the drum surface
        arm_view = self._work[d_top:d_bot + 1, x0:x1 + 1]
        t_sh = np.clip(
            ((self._arm_xx - x_piv) * dx + ((self._arm_yy - 1.0) - y_piv) * dy) / seg_len_sq,
            0.0,
            1.0,
        )
        dist_sh = np.hypot(self._arm_xx - (x_piv + t_sh * dx), (self._arm_yy - 1.0) - (y_piv + t_sh * dy))
        sh_alpha = np.clip(1.05 - dist_sh, 0.0, 1.0) * self._arm_on_drum_mask
        arm_view *= (1.0 - 0.38 * sh_alpha)[:, :, np.newaxis]

        # Anti-aliased metallic stylus arm from pivot turret (x_piv, y_mid) to tip (x_tip, y_tip)
        t_arm = np.clip(
            ((self._arm_xx - x_piv) * dx + (self._arm_yy - y_piv) * dy) / seg_len_sq,
            0.0,
            1.0,
        )
        cx = x_piv + t_arm * dx
        cy = y_piv + t_arm * dy
        dist = np.hypot(self._arm_xx - cx, self._arm_yy - cy)
        alpha = np.clip(1.02 - dist, 0.0, 1.0)

        p_col = np.array(th.arm_pivot_rgb, dtype=np.float32)
        t_col = np.array(th.arm_tip_rgb, dtype=np.float32)
        arm_rgb = (
            p_col[np.newaxis, np.newaxis, :] * (1.0 - t_arm[:, :, np.newaxis])
            + t_col[np.newaxis, np.newaxis, :] * t_arm[:, :, np.newaxis]
        )
        a3 = alpha[:, :, np.newaxis]
        arm_view[:] = arm_view * (1.0 - a3) + arm_rgb * a3

        # Fixed brass/copper pivot turret on the far right (drawn over arm root)
        px = self._x_pivot
        py = int(round(y_piv))
        if width >= 48:
            for ry in range(max(d_top, py - 1), min(d_bot, py + 1) + 1):
                for rx in range(max(0, px - 1), min(width - 1, px + 1) + 1):
                    self._work[ry, rx] = th.turret_outer
            if px + 2 < width:
                self._work[py, px + 2] = th.turret_outer
            if py - 1 >= d_top:
                self._work[py - 1, px] = th.turret_hi
            if px - 1 >= 0:
                self._work[py, px - 1] = th.turret_hi
            self._work[py, px] = th.turret_axle
        else:
            # Compact pivot turret for 32x16 displays
            for ry in range(max(d_top, py - 1), min(d_bot, py + 1) + 1):
                self._work[ry, px] = th.turret_outer
            if px + 1 < width:
                self._work[py, px + 1] = th.turret_outer
            self._work[py, px] = th.turret_axle

        # Glowing stylus nib at exact contact point (x_tip, y_tip)
        flare = self._tip_flare
        nib_rgb = (
            np.array(th.nib_calm, dtype=np.float32) * (1.0 - flare)
            + np.array(th.nib_hot, dtype=np.float32) * flare
        )
        nib_halo = np.array(th.nib_halo, dtype=np.float32)
        iy = int(round(y_tip))
        ix = self._x_tip

        # Subtle 4-neighbor nib contact glow scaling with tremor intensity
        glow_strength = 0.24 + 0.34 * flare
        for ny, nx in ((iy - 1, ix), (iy + 1, ix), (iy, ix - 1), (iy, ix + 1)):
            if d_top <= ny <= d_bot and 0 <= nx < width:
                self._work[ny, nx] = (
                    self._work[ny, nx] * (1.0 - glow_strength) + nib_halo * glow_strength
                )
        if d_top <= iy <= d_bot:
            self._work[iy, ix] = nib_rgb
