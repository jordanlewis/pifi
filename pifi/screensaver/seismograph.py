"""
Minimalist Museum Pendulum-Arm Seismograph screensaver.

A Dieter Rams / Braun-inspired glass-vitrine pendulum seismograph designed
natively for 64x32 RGB LED matrices (and scaling cleanly to 32x16), driven by
live USGS global earthquake GeoJSON feeds with realistic three-phase seismic
waveforms (P-wave onset, S-wave mainshock, exponential coda) feeding a real
2nd-order damped spring-mass mechanical stylus arm.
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
BASE_SCROLL_COLS_PER_SEC = 9.5
FETCH_TIMEOUT_SEC = 6.0

# 2nd-order damped spring-mass pendulum constants (underdamped mechanical stylus)
_PENDULUM_OMEGA_N = 28.0  # rad/s (~4.46 Hz natural frequency)
_PENDULUM_ZETA = 0.34     # underdamped ratio -> crisp P-wave overshoot & natural ring-down
_PENDULUM_SUBSTEPS = 6

# Representative global seismic zones for offline synthetic events: (place, mag_bias, deep_prob)
_SYNTH_ZONES: tuple[tuple[str, float, float], ...] = (
    ('42 km ESE of Kushiro, Japan', 0.45, 0.35),
    ('12 km W of Ridgecrest, CA', -0.25, 0.05),
    ('88 km S of Sand Point, Alaska', 0.35, 0.25),
    ('Offshore Bio-Bio, Chile', 0.55, 0.35),
    ('Kermadec Islands', 0.40, 0.45),
    ('South of Fiji Islands', 0.35, 0.65),
    ('95 km ENE of Neiafu, Tonga', 0.45, 0.55),
    ('120 km W of Tobelo, Indonesia', 0.40, 0.40),
    ('15 km S of Guanica, Puerto Rico', -0.20, 0.15),
    ('10 km SW of Volcano, Hawaii', -0.30, 0.10),
    ('45 km SSW of Oaxaca, Mexico', 0.25, 0.25),
    ('30 km S of Lima, Peru', 0.30, 0.35),
    ('50 km E of Hinatuan, Philippines', 0.35, 0.35),
    ('5 km N of Grindavik, Iceland', -0.20, 0.05),
    ('24 km E of Hualien, Taiwan', 0.30, 0.25),
    ('38 km NE of Rabaul, Papua New Guinea', 0.35, 0.35),
    ('64 km WSW of Port-Vila, Vanuatu', 0.30, 0.40),
)


@dataclass(frozen=True)
class SeismicEvent:
    """Normalized earthquake event parsed from USGS GeoJSON or synthesized."""

    event_id: str
    magnitude: float
    time_ms: int
    depth_km: float
    place: str = ''
    region: str = ''


@dataclass
class _ActiveQuake:
    """State for an earthquake waveform currently driving the pendulum arm."""

    event: SeismicEvent
    start_time: float
    p_dur: float
    s_dur: float
    coda_dur: float
    peak_amp: float
    peak_energy: float
    polarity: float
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
    """Minimalist Braun / archival color specification."""

    is_light: bool
    bg: tuple[float, float, float]
    axis_color: tuple[float, float, float]
    tick_color: tuple[float, float, float]
    trace_calm: tuple[float, float, float]
    trace_mod: tuple[float, float, float]
    trace_peak: tuple[float, float, float]
    arm_base: tuple[float, float, float]
    arm_tip: tuple[float, float, float]
    tail_base: tuple[float, float, float]
    tail_tip: tuple[float, float, float]
    pivot_ring: tuple[float, float, float]
    pivot_pin: tuple[float, float, float]
    nib_calm: tuple[float, float, float]
    nib_hot: tuple[float, float, float]
    nib_glow: tuple[float, float, float]


_OBSIDIAN_THEME = _ThemeSpec(
    is_light=False,
    bg=(0.0, 0.0, 0.0),
    axis_color=(13.0, 13.0, 15.0),
    tick_color=(22.0, 22.0, 26.0),
    trace_calm=(216.0, 208.0, 194.0),
    trace_mod=(255.0, 142.0, 36.0),
    trace_peak=(255.0, 52.0, 36.0),
    arm_base=(172.0, 178.0, 186.0),
    arm_tip=(222.0, 226.0, 232.0),
    tail_base=(150.0, 156.0, 164.0),
    tail_tip=(186.0, 191.0, 198.0),
    pivot_ring=(212.0, 215.0, 220.0),
    pivot_pin=(14.0, 14.0, 18.0),
    nib_calm=(255.0, 238.0, 182.0),
    nib_hot=(255.0, 186.0, 96.0),
    nib_glow=(255.0, 114.0, 32.0),
)

_PAPER_THEME = _ThemeSpec(
    is_light=True,
    bg=(226.0, 220.0, 206.0),
    axis_color=(208.0, 202.0, 188.0),
    tick_color=(178.0, 172.0, 158.0),
    trace_calm=(38.0, 38.0, 42.0),
    trace_mod=(208.0, 86.0, 20.0),
    trace_peak=(214.0, 34.0, 30.0),
    arm_base=(72.0, 71.0, 68.0),
    arm_tip=(34.0, 34.0, 36.0),
    tail_base=(96.0, 94.0, 90.0),
    tail_tip=(68.0, 66.0, 64.0),
    pivot_ring=(52.0, 51.0, 48.0),
    pivot_pin=(196.0, 190.0, 178.0),
    nib_calm=(206.0, 42.0, 32.0),
    nib_hot=(242.0, 74.0, 24.0),
    nib_glow=(218.0, 94.0, 52.0),
)

_THEMES: dict[str, _ThemeSpec] = {
    'amber_drum': _OBSIDIAN_THEME,
    'dark': _OBSIDIAN_THEME,
    'paper_drum': _PAPER_THEME,
}


def parse_usgs_geojson(payload: Any, max_events: int = 60) -> list[SeismicEvent]:
    """Parse a USGS GeoJSON FeatureCollection into a newest/largest interleaved queue.

    Extracts ``properties.mag`` (float), ``properties.time`` (ms epoch),
    ``properties.place`` (raw location), and ``geometry.coordinates[2]`` (depth km),
    ignoring malformed or non-positive magnitude entries. Returns a deduplicated list
    interleaving the largest and most recent earthquakes for dynamic variety.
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

        raw_place = props.get('place')
        place_str = raw_place.strip() if isinstance(raw_place, str) else ''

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
                place=place_str,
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
    """Minimalist museum pendulum-arm seismograph driven by live USGS earthquake data."""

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

        # Display geometry: native 64x32 (and clean proportional scaling for 32x16 / custom sizes)
        w = int(self._width)
        h = int(self._height)
        self._is_small: bool = w < 48 or h < 24

        # Vertical equilibrium axis centered cleanly in active rows 0..(h-2) above the bottom
        # time-tick row (y = h - 1), yielding exact integer row alignment at rest:
        #   64x32 -> y_mid = 15.0 (swing +-13.0px => y = 2..28, clean margins + y=31 ticks)
        #   32x16 -> y_mid =  7.0 (swing  +-6.0px => y = 1..13, clean margins + y=15 ticks)
        self._y_mid: float = float((h - 2) // 2)
        self._y_axis: int = int(self._y_mid)
        top_margin = 2.0 if h >= 24 else 1.0
        bot_margin = 3.0 if h >= 24 else 2.0  # clears bottom tick row y = h - 1
        self._max_amp: float = max(
            2.0,
            min(self._y_mid - top_margin, float(h - 1) - bot_margin - self._y_mid),
        )
        self._amp_scale: float = self._max_amp / 13.0

        # Mechanical pendulum-arm layout:
        #   64x32: x_nib = 43, x_pivot = 60.0 (17px sleek arm + 3.2px counterweight stub -> x=63)
        #   32x16: x_nib = 20, x_pivot = 28.0 ( 8px sleek arm + 2.6px counterweight stub -> x=31)
        if w == 64:
            self._x_nib: int = 43
            self._x_pivot: float = 60.0
            self._tail_len: float = 3.2
        elif w == 32:
            self._x_nib = 20
            self._x_pivot = 28.0
            self._tail_len = 2.6
        else:
            tail = max(1.8, min(4.2, w * 0.055))
            self._tail_len = tail
            self._x_pivot = float(max(6, min(w - 2, int(round(w - 1 - tail)))))
            arm_span = max(5, int(round(w * 0.265)))
            self._x_nib = max(4, int(round(self._x_pivot)) - arm_span)

        self._trace_len: int = self._x_nib + 1  # x = 0 .. x_nib inclusive
        self._tick_spacing: int = 16 if w >= 48 else 8
        self._fade_cols: int = 11 if w >= 48 else 6

        # Precomputed left-edge tail vignette (smoothly fades only leftmost ~10px on 64x32)
        fade = np.ones(self._trace_len, dtype=np.float32)
        n_fade = min(self._fade_cols, self._trace_len)
        if n_fade > 1:
            u = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
            # Smoothstep from whisper-dim (0.04) at x=0 to full 1.0 at x=n_fade-1
            fade[:n_fade] = np.float32(0.04) + np.float32(0.96) * (u * u * (np.float32(3.0) - np.float32(2.0) * u))
        self._fade_x: NDArray[np.float32] = fade

        # Preallocated rendering buffers & coordinate grids
        self._work: NDArray[np.float32] = np.zeros((h, w, 3), dtype=np.float32)
        self._frame: NDArray[np.uint8] = np.zeros((h, w, 3), dtype=np.uint8)
        self._trace_lut: NDArray[np.float32] = np.zeros((256, 3), dtype=np.float32)
        self._y_col: NDArray[np.int32] = np.arange(h, dtype=np.int32)[:, np.newaxis]

        # Arm sub-grid covers x = max(0, x_nib - 1) .. w - 1 for fast vectorized AA rendering
        self._arm_x0: int = max(0, self._x_nib - 1)
        arm_ys, arm_xs = np.mgrid[0:h, self._arm_x0:w].astype(np.float32)
        self._arm_rx: NDArray[np.float32] = (arm_xs - np.float32(self._x_pivot)).astype(np.float32)
        self._arm_ry: NDArray[np.float32] = (arm_ys - np.float32(self._y_mid)).astype(np.float32)
        self._arm_r_piv: NDArray[np.float32] = np.hypot(self._arm_rx, self._arm_ry).astype(np.float32)

        # Precompute static Braun circular pivot bearing masks on the arm sub-grid
        if not self._is_small:
            # Crisp 3x3 circular silver ring (r_ring=1.08) around a 1px dark center axle pin
            self._pivot_clear_a: NDArray[np.float32] = np.clip(
                (np.float32(1.18) - self._arm_r_piv) / np.float32(0.45),
                np.float32(0.0),
                np.float32(1.0),
            ).astype(np.float32)
            self._pivot_ring_a: NDArray[np.float32] = np.clip(
                (np.float32(0.52) - np.abs(self._arm_r_piv - np.float32(1.08))) / np.float32(0.38),
                np.float32(0.0),
                np.float32(1.0),
            ).astype(np.float32)
        else:
            # Compact jewel pivot at 32x16: crisp circular ring (r=0.96) + subtle dark pin
            self._pivot_clear_a = np.clip(
                (np.float32(1.05) - self._arm_r_piv) / np.float32(0.42),
                np.float32(0.0),
                np.float32(1.0),
            ).astype(np.float32)
            self._pivot_ring_a = np.clip(
                (np.float32(0.46) - np.abs(self._arm_r_piv - np.float32(0.96))) / np.float32(0.34),
                np.float32(0.0),
                np.float32(1.0),
            ).astype(np.float32)

        # Preallocated theme RGB vectors
        th = self._theme
        self._bg_rgb: NDArray[np.float32] = np.array(th.bg, dtype=np.float32)
        self._axis_rgb: NDArray[np.float32] = np.array(th.axis_color, dtype=np.float32)
        self._tick_rgb: NDArray[np.float32] = np.array(th.tick_color, dtype=np.float32)
        self._arm_base_rgb: NDArray[np.float32] = np.array(th.arm_base, dtype=np.float32)
        self._arm_tip_rgb: NDArray[np.float32] = np.array(th.arm_tip, dtype=np.float32)
        self._tail_base_rgb: NDArray[np.float32] = np.array(th.tail_base, dtype=np.float32)
        self._tail_tip_rgb: NDArray[np.float32] = np.array(th.tail_tip, dtype=np.float32)
        self._pivot_ring_rgb: NDArray[np.float32] = np.array(th.pivot_ring, dtype=np.float32)
        self._pivot_pin_rgb: NDArray[np.float32] = np.array(th.pivot_pin, dtype=np.float32)
        self._nib_calm_rgb: NDArray[np.float32] = np.array(th.nib_calm, dtype=np.float32)
        self._nib_hot_rgb: NDArray[np.float32] = np.array(th.nib_hot, dtype=np.float32)
        self._nib_glow_rgb: NDArray[np.float32] = np.array(th.nib_glow, dtype=np.float32)

        # Single continuous full-height trace history buffer (x = 0 .. x_nib)
        self._disp_buf: NDArray[np.float32] = np.zeros(self._trace_len, dtype=np.float32)
        self._env_buf: NDArray[np.float32] = np.zeros(self._trace_len, dtype=np.float32)

        # Private RNG so global random state is untouched
        self._rng: random.Random = random.Random()
        self._synth_counter: int = 0

        # Background USGS feed synchronization
        self._queue_lock: threading.Lock = threading.Lock()
        self._live_queue: deque[SeismicEvent] = deque()
        self._seen_feed_ids: set[str] = set()
        self._stop_event: threading.Event | None = None
        self._fetch_thread: threading.Thread | None = None

        # Simulation & 2nd-order pendulum physics state
        self._sim_time: float = 0.0
        self._scroll_accum: float = 0.0
        self._scroll_cols: int = 0
        self._active_quake: _ActiveQuake | None = None
        self._next_event_time: float = 2.0
        self._micro_phase: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._micro_noise: float = 0.0
        self._tip_disp: float = 0.0   # physical pendulum stylus displacement from y_mid (px)
        self._tip_vel: float = 0.0    # physical pendulum stylus vertical velocity (px/s)
        self._tip_heat: float = 0.0   # smoothed nib thermal glow [0, 1]
        self._pending_disp: float = 0.0
        self._pending_env: float = 0.0
        self._has_pending: bool = False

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
        self._build_trace_lut()

        self._sim_time = 0.0
        self._scroll_accum = 0.0
        self._scroll_cols = 0
        self._active_quake = None
        self._next_event_time = 2.0
        self._micro_phase = (
            self._rng.uniform(0.0, math.tau),
            self._rng.uniform(0.0, math.tau),
            self._rng.uniform(0.0, math.tau),
            self._rng.uniform(0.0, math.tau),
        )
        self._micro_noise = 0.0
        self._tip_disp = 0.0
        self._tip_vel = 0.0
        self._tip_heat = 0.0
        self._pending_disp = 0.0
        self._pending_env = 0.0
        self._has_pending = False

        self._seed_initial_trace()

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
        place: str = '',
        polarity: float | None = None,
    ) -> None:
        """Start a specific earthquake waveform immediately at the current sim time."""
        ev = SeismicEvent(
            event_id=event_id,
            magnitude=float(magnitude),
            time_ms=0,
            depth_km=max(0.0, float(depth_km)),
            place=place,
        )
        self._begin_quake(ev, polarity=polarity)

    # ------------------------------------------------------------------
    # Background USGS Feed Fetcher (Non-Blocking Daemon)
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
                headers={'User-Agent': 'pifi-seismograph/3.0'},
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
                fresh_ids = {f.event_id for f in fresh}
                existing = [ev for ev in self._live_queue if ev.event_id not in fresh_ids]
                self._live_queue = deque((fresh + existing)[:80])
            elif not self._live_queue:
                self._live_queue = deque(events)
                self._seen_feed_ids.update(ev.event_id for ev in events)

        self._logger.info(f'Loaded {len(events)} USGS earthquake events')

    def _dequeue_next_event(self, first_event: bool = False) -> SeismicEvent:
        with self._queue_lock:
            if self._live_queue:
                ev = self._live_queue.popleft()
                self._live_queue.append(ev)
                return ev
        return self._synthesize_event(first_event=first_event)

    def _synthesize_event(self, first_event: bool = False) -> SeismicEvent:
        """Synthesize lively, varied museum earthquakes (delicate M3.1 to dramatic M6.5)."""
        self._synth_counter += 1
        place, mag_bias, deep_prob = self._rng.choice(_SYNTH_ZONES)
        if first_event:
            mag = self._rng.uniform(4.8, 5.9)
        else:
            # Varied museum pacing: ~35% delicate M3.0-3.9, ~35% medium M4.0-5.2, ~30% big M5.3-6.5
            tier = self._rng.random()
            if tier < 0.35:
                mag = self._rng.uniform(3.0, 3.9)
            elif tier < 0.70:
                mag = self._rng.uniform(4.1, 5.2) + max(0.0, mag_bias * 0.25)
            else:
                mag = self._rng.uniform(5.4, 6.45) + max(0.0, mag_bias * 0.15)
            mag = max(2.6, min(6.6, mag))

        if self._rng.random() < deep_prob:
            depth = self._rng.uniform(45.0, 220.0)
        else:
            depth = self._rng.uniform(5.0, 35.0)

        return SeismicEvent(
            event_id=f'synth-{self._synth_counter}',
            magnitude=round(mag, 1),
            time_ms=0,
            depth_km=round(depth, 1),
            place=place,
        )

    # ------------------------------------------------------------------
    # Waveform Synthesis & 2nd-Order Damped Spring-Mass Pendulum Physics
    # ------------------------------------------------------------------

    def _seed_initial_trace(self) -> None:
        """Initialize the single trace buffer with serene ambient microseisms."""
        step_dt = 1.0 / (BASE_SCROLL_COLS_PER_SEC * self._scroll_speed)
        noise = 0.0
        for col in range(self._trace_len):
            t_back = -(self._trace_len - 1 - col) * step_dt
            noise = 0.72 * noise + self._rng.uniform(-0.10, 0.10)
            self._disp_buf[col] = self._ambient_microseism(t_back, noise_override=noise)
            self._env_buf[col] = 0.0
        self._tip_disp = float(self._disp_buf[-1])
        self._tip_vel = 0.0

    def _magnitude_to_amp(self, magnitude: float) -> float:
        """Map earthquake magnitude smoothly to full-height excursion (64x32 max = +-13px).

        Anchor points at 64x32:
          M2.6 -> +-2.6 px
          M3.2 -> +-4.0 px  (delicate tremor tickling the arm ~13 deg)
          M4.5 -> +-7.8 px  (medium tremor ~25 deg)
          M5.8 -> +-11.6 px (dramatic shock ~34 deg)
          M6.3+ -> +-13.0 px (monumental full-height whip ~37 deg, y=2..28)
        """
        if magnitude <= 2.6:
            amp64 = max(1.6, 2.6 - 0.8 * (2.6 - magnitude))
        elif magnitude <= 6.3:
            u = (magnitude - 2.6) / 3.7
            amp64 = 2.6 + 10.4 * (u ** 1.04)
        else:
            amp64 = 13.0
        return min(self._max_amp, amp64 * self._amp_scale)

    def _create_quake(
        self,
        event: SeismicEvent,
        start_time: float,
        polarity: float | None = None,
    ) -> _ActiveQuake:
        mag = event.magnitude
        mag_norm = max(0.0, min(1.0, (mag - 2.6) / 3.7))
        depth_factor = min(1.0, event.depth_km / 180.0)

        p_dur = max(0.85, min(1.45, 0.90 + 0.34 * depth_factor + self._rng.uniform(0.0, 0.20)))
        s_dur = max(1.9, min(3.6, 1.95 + 1.50 * mag_norm + self._rng.uniform(-0.12, 0.22)))
        coda_dur = max(1.8, min(3.4, 1.85 + 1.40 * mag_norm + self._rng.uniform(-0.12, 0.22)))

        peak_amp = self._magnitude_to_amp(mag)
        peak_energy = max(0.24, min(1.0, 0.24 + 0.76 * (mag_norm ** 0.88)))

        # Frequencies calibrated to 9.5 px/s scroll rate so S-waves carve dramatic,
        # sculptural full-height waves (~5.5-7 px/cycle) with crisp black separation.
        f_p = self._rng.uniform(2.40, 2.85) + 0.14 * depth_factor
        f_s = self._rng.uniform(1.38, 1.68) - 0.12 * mag_norm
        f_c1 = f_s * self._rng.uniform(1.12, 1.28)
        f_c2 = f_s * self._rng.uniform(1.52, 1.74)
        f_c3 = f_s * self._rng.uniform(0.72, 0.86)

        if polarity is None:
            pol = 1.0 if self._rng.random() < 0.5 else -1.0
        else:
            pol = 1.0 if polarity >= 0.0 else -1.0

        return _ActiveQuake(
            event=event,
            start_time=start_time,
            p_dur=p_dur,
            s_dur=s_dur,
            coda_dur=coda_dur,
            peak_amp=peak_amp,
            peak_energy=peak_energy,
            polarity=pol,
            f_p=f_p,
            f_s=f_s,
            f_c1=f_c1,
            f_c2=f_c2,
            f_c3=f_c3,
            ph1=0.0,  # causal onset from 0 so P-wave delivers a sharp physical snap!
            ph2=self._rng.uniform(0.0, math.tau),
            ph3=self._rng.uniform(0.0, math.tau),
            ph4=self._rng.uniform(0.0, math.tau),
            ph5=self._rng.uniform(0.0, math.tau),
            ph6=self._rng.uniform(0.0, math.tau),
            ph7=self._rng.uniform(0.0, math.tau),
        )

    def _begin_quake(self, event: SeismicEvent, polarity: float | None = None) -> None:
        quake = self._create_quake(event, self._sim_time, polarity=polarity)
        self._active_quake = quake

        # Lively museum cadence: a new tremor arrives every ~6-11 seconds while
        # guaranteeing a serene breathing pause after coda settles.
        quake_end = self._sim_time + quake.total_dur
        cadence_target = self._sim_time + self._rng.uniform(6.2, 10.8)
        calm_target = quake_end + self._rng.uniform(1.6, 3.2)
        self._next_event_time = max(cadence_target, calm_target)

    def _ambient_microseism(self, t: float, noise_override: float | None = None) -> float:
        p0, p1, p2, p3 = self._micro_phase
        swell = (
            0.28 * math.sin(math.tau * 0.31 * t + p0)
            + 0.24 * math.sin(math.tau * 0.71 * t + p1)
            + 0.19 * math.sin(math.tau * 1.43 * t + p2)
            + 0.14 * math.sin(math.tau * 2.57 * t + p3)
        )
        noise = self._micro_noise if noise_override is None else noise_override
        # Delicate organic ocean-surf microseisms: calm baseline with occasional 1px shiver
        return (swell + noise * 1.15) * min(1.0, max(0.55, self._amp_scale))

    def _evaluate_quake(self, q: _ActiveQuake, t: float) -> tuple[float, float]:
        elapsed = t - q.start_time
        if elapsed < 0.0 or elapsed >= q.total_dur:
            return 0.0, 0.0

        # Phase 1: P-wave onset — crisp initial snap + rapid higher-frequency tremor
        if elapsed < q.p_dur:
            u = elapsed / q.p_dur
            attack = 1.0 - math.exp(-elapsed / 0.045)
            body = 0.74 + 0.26 * math.sin(math.pi * u)
            env = 0.29 * attack * body
            wave = (
                0.70 * math.sin(math.tau * q.f_p * elapsed + q.ph1)
                + 0.30 * math.sin(math.tau * (q.f_p * 1.39) * elapsed + q.ph2)
            )
            # Crisp causal first-motion impulse right at onset so pendulum snaps with overshoot
            snap = 0.22 * math.exp(-elapsed / 0.085) * math.sin(math.tau * q.f_p * 0.9 * elapsed)
            disp = q.peak_amp * q.polarity * (env * wave + snap)
            return disp, q.peak_energy * min(1.0, (env + abs(snap) * 0.6) * 1.55)

        # Phase 2: S-wave mainshock — huge sweeping sculptural full-height excursions
        s_elapsed = elapsed - q.p_dur
        if s_elapsed < q.s_dur:
            u = s_elapsed / q.s_dur
            s_attack = 1.0 - math.exp(-u * 13.5)
            s_shape = 0.44 + 0.56 * math.sin(math.pi * (u ** 0.66))
            s_env = s_attack * s_shape
            beat = 0.78 + 0.22 * math.cos(math.tau * 0.68 * s_elapsed + q.ph6)
            s_wave = (
                0.66 * math.sin(math.tau * q.f_s * s_elapsed + q.ph3)
                + 0.22 * math.sin(math.tau * (q.f_s * 1.53) * s_elapsed + q.ph4)
                + 0.12 * math.sin(math.tau * (q.f_s * 0.69) * s_elapsed + q.ph5)
            )
            p_tail = 0.15 * math.exp(-s_elapsed * 7.5) * math.sin(
                math.tau * q.f_p * elapsed + q.ph1
            )
            raw_s = q.polarity * (1.22 * s_env * beat * s_wave + p_tail)
            # Smooth soft-knee saturation keeps sharp sculptural needle peaks without flat clipping
            bounded = math.tanh(raw_s * 1.05) / math.tanh(1.05)
            disp = q.peak_amp * bounded
            env_energy = q.peak_energy * min(1.0, 0.32 + 0.78 * s_env)
            return disp, env_energy

        # Phase 3: Coda tail — exponential decay settling organically back to equilibrium
        c_elapsed = s_elapsed - q.s_dur
        u = c_elapsed / q.coda_dur
        coda_env = 0.46 * math.exp(-3.0 * u) * (1.0 - u * u * u)
        t_cont = q.s_dur + c_elapsed
        c_wave = (
            0.52 * math.sin(math.tau * q.f_c1 * t_cont + q.ph3)
            + 0.30 * math.sin(math.tau * q.f_c2 * t_cont + q.ph4)
            + 0.18 * math.sin(math.tau * q.f_c3 * t_cont + q.ph7)
        )
        disp = q.peak_amp * q.polarity * coda_env * c_wave
        env_energy = q.peak_energy * min(1.0, coda_env * 1.65)
        return disp, env_energy

    def _advance_simulation(self, dt: float) -> None:
        t_start = self._sim_time
        self._sim_time += dt

        # Gentle AR(1) filtered microseism texture
        self._micro_noise = 0.72 * self._micro_noise + self._rng.uniform(-0.10, 0.10)

        # Trigger scheduled earthquake onset
        if self._active_quake is None and self._sim_time >= self._next_event_time:
            first_ev = self._synth_counter == 0 and self._sim_time < 4.0
            self._begin_quake(self._dequeue_next_event(first_event=first_ev))

        # Expire completed quake cleanly
        if self._active_quake is not None:
            if self._sim_time - self._active_quake.start_time >= self._active_quake.total_dur:
                self._active_quake = None

        # Integrate 2nd-order damped spring-mass pendulum with sub-stepping for
        # rock-solid stability, true P-wave overshoot, and natural inertia ring-down.
        sub_dt = dt / float(_PENDULUM_SUBSTEPS)
        omega_sq = _PENDULUM_OMEGA_N * _PENDULUM_OMEGA_N
        two_zeta_wn = 2.0 * _PENDULUM_ZETA * _PENDULUM_OMEGA_N
        limit = self._max_amp

        y_pos = self._tip_disp
        y_vel = self._tip_vel
        peak_sub_disp = y_pos
        peak_sub_env = 0.0
        quake = self._active_quake

        for sub in range(_PENDULUM_SUBSTEPS):
            t_sub = t_start + (sub + 1) * sub_dt
            ambient = self._ambient_microseism(t_sub)
            q_disp = 0.0
            q_env = 0.0
            if quake is not None:
                q_disp, q_env = self._evaluate_quake(quake, t_sub)
            y_target = max(-limit, min(limit, ambient + q_disp))

            # Symplectic Euler update of the damped harmonic oscillator
            acc = omega_sq * (y_target - y_pos) - two_zeta_wn * y_vel
            y_vel += acc * sub_dt
            y_pos += y_vel * sub_dt

            # Soft mechanical travel stops keep stylus tip cleanly inside display bounds
            if y_pos > limit:
                y_pos = limit
                if y_vel > 0.0:
                    y_vel *= -0.18
            elif y_pos < -limit:
                y_pos = -limit
                if y_vel < 0.0:
                    y_vel *= -0.18

            if abs(y_pos) >= abs(peak_sub_disp):
                peak_sub_disp = y_pos
            if q_env > peak_sub_env:
                peak_sub_env = q_env

        self._tip_disp = y_pos
        self._tip_vel = y_vel

        # Nib thermal heat reacts swiftly to stylus velocity & tremor energy
        vel_norm = min(1.0, abs(y_vel) / max(18.0, 52.0 * self._amp_scale))
        disp_norm = min(1.0, abs(y_pos) / max(1.0, limit))
        target_heat = min(1.0, 0.62 * vel_norm + 0.36 * peak_sub_env + 0.24 * disp_norm)
        # Fast warm-up, smooth cool-down
        blend = 0.45 if target_heat > self._tip_heat else 0.20
        self._tip_heat = self._tip_heat * (1.0 - blend) + target_heat * blend

        # Peak-preserving capture across sub-scroll frames so needle crests never alias
        if not self._has_pending or abs(peak_sub_disp) >= abs(self._pending_disp):
            self._pending_disp = peak_sub_disp
            self._has_pending = True
        if peak_sub_env > self._pending_env:
            self._pending_env = peak_sub_env

        # Advance paper conveyor scroll accumulator
        self._scroll_accum += dt * BASE_SCROLL_COLS_PER_SEC * self._scroll_speed
        while self._scroll_accum >= 1.0:
            self._scroll_accum -= 1.0
            self._shift_trace_column(self._pending_disp, self._pending_env)
            self._pending_disp = y_pos
            self._pending_env = peak_sub_env
            self._has_pending = False

        # Live contact column updates at full tick rate directly beneath the nib
        self._disp_buf[-1] = self._tip_disp
        self._env_buf[-1] = max(peak_sub_env, float(self._env_buf[-1]) * 0.84)

    def _shift_trace_column(self, new_disp: float, new_env: float) -> None:
        self._scroll_cols += 1
        self._disp_buf[:-1] = self._disp_buf[1:]
        self._disp_buf[-1] = new_disp
        self._env_buf[:-1] = self._env_buf[1:]
        self._env_buf[-1] = new_env

    # ------------------------------------------------------------------
    # LUT & Pure Minimalist Museum Rendering
    # ------------------------------------------------------------------

    def _build_trace_lut(self) -> None:
        """Build 256-entry Braun thermal ramp: warm bone-white -> signal amber -> vermilion."""
        th = self._theme
        c0 = np.array(th.trace_calm, dtype=np.float32)
        c1 = np.array(th.trace_mod, dtype=np.float32)
        c2 = np.array(th.trace_peak, dtype=np.float32)
        pivot = 0.46
        for i in range(256):
            e = i / 255.0
            if e <= pivot:
                a = e / pivot
                self._trace_lut[i] = c0 * (1.0 - a) + c1 * a
            else:
                a = (e - pivot) / (1.0 - pivot)
                self._trace_lut[i] = c1 * (1.0 - a) + c2 * a

    def _render_frame(self) -> None:
        h = int(self._height)

        # 1. Pure matte obsidian void (or flat minimal archival cream sheet)
        self._work[:] = self._bg_rgb

        # 2. Whisper-faint minimalist orientation cues: center equilibrium hairline & bottom ticks
        self._draw_orientation_cues(h)

        # 3. Single razor-sharp full-height continuous seismic trace (x = 0..x_nib)
        self._draw_trace(h)

        # 4. Sleek sub-pixel AA tapered pendulum stylus arm, counterweight stub, & circular pivot
        self._draw_stylus_arm()

        # 5. Glowing incandescent nib right at the stylus contact point (x_nib, y_tip)
        self._draw_nib(h)

        np.clip(self._work, 0.0, 255.0, out=self._work)
        np.copyto(self._frame, self._work, casting='unsafe')

    def _draw_orientation_cues(self, height: int) -> None:
        t_len = self._trace_len
        fade = self._fade_x[:, np.newaxis]

        # Ultra-dim 1px center equilibrium hairline across the trace zone
        if 0 <= self._y_axis < height:
            self._work[self._y_axis, :t_len] = (
                self._bg_rgb * (np.float32(1.0) - fade) + self._axis_rgb * fade
            )

        # Whisper-dim 1px scrolling time-tick pips along bottom row (y = h - 1)
        spacing = self._tick_spacing
        first_tx = (spacing - (self._scroll_cols % spacing)) % spacing
        tick_xs = np.arange(first_tx, t_len, spacing, dtype=np.int32)
        if tick_xs.size:
            t_fade = self._fade_x[tick_xs][:, np.newaxis]
            self._work[height - 1, tick_xs] = (
                self._bg_rgb * (np.float32(1.0) - t_fade) + self._tick_rgb * t_fade
            )

    def _draw_trace(self, height: int) -> None:
        t_len = self._trace_len
        y_abs = np.clip(self._y_mid + self._disp_buf, 0.0, float(height - 1))
        yi = np.rint(y_abs).astype(np.int32)

        yp = np.empty_like(yi)
        yp[0] = yi[0]
        yp[1:] = yi[:-1]

        # Continuous 1px vertical spans connect fast vertical whips with zero broken dots
        diff = yi - yp
        span_lo = np.where(diff > 1, yp + 1, yi)
        span_hi = np.where(diff < -1, yp - 1, yi)

        span_mask = (self._y_col >= span_lo[np.newaxis, :]) & (
            self._y_col <= span_hi[np.newaxis, :]
        )
        ys_idx, xs_idx = np.nonzero(span_mask)
        if not ys_idx.size:
            return

        env_p = self._env_buf[xs_idx]
        dist_norm = np.clip(
            np.abs(ys_idx.astype(np.float32) - np.float32(self._y_mid))
            / np.float32(max(1.0, self._max_amp)),
            np.float32(0.0),
            np.float32(1.0),
        )

        # Calm microseisms stay crisp bone-white; tremors warm through amber to vermilion peaks
        active_flag = (env_p > np.float32(0.035)).astype(np.float32)
        pixel_energy = np.clip(
            env_p * (np.float32(0.32) + np.float32(0.82) * dist_norm)
            + np.maximum(np.float32(0.0), dist_norm - np.float32(0.14))
            * np.float32(0.42)
            * active_flag,
            np.float32(0.0),
            np.float32(1.0),
        )
        lut_idx = (pixel_energy * np.float32(255.0)).astype(np.int32)
        rgb = self._trace_lut[lut_idx]

        # Slightly taper vertical bridge brightness vs sample crests for ink-pen crispness
        is_crest = ys_idx == yi[xs_idx]
        bridge_scale = np.where(is_crest, np.float32(1.0), np.float32(0.88)).astype(np.float32)
        alpha = self._fade_x[xs_idx] * bridge_scale

        # Subtle tight 1px phosphor afterglow ONLY on high-energy peaks (dark obsidian theme)
        # so calm lines stay razor-crisp 1px!
        if not self._theme.is_light:
            peak_mask = pixel_energy > np.float32(0.52)
            if np.any(peak_mask):
                py_pk = ys_idx[peak_mask]
                px_pk = xs_idx[peak_mask]
                e_pk = pixel_energy[peak_mask]
                rgb_pk = rgb[peak_mask]
                halo_str = (
                    (e_pk - np.float32(0.52))
                    / np.float32(0.48)
                    * np.float32(0.24)
                    * self._fade_x[px_pk]
                )[:, np.newaxis]
                halo_rgb = rgb_pk * halo_str
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny = py_pk + dy
                    nx = px_pk + dx
                    valid = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < t_len)
                    if np.any(valid):
                        vy = ny[valid]
                        vx = nx[valid]
                        self._work[vy, vx] = np.maximum(self._work[vy, vx], halo_rgb[valid])

        # Composite the razor-sharp 1px core trace cleanly on top
        a_col = alpha[:, np.newaxis]
        if self._theme.is_light:
            self._work[ys_idx, xs_idx] = (
                self._work[ys_idx, xs_idx] * (np.float32(1.0) - a_col) + rgb * a_col
            )
        else:
            core = self._bg_rgb * (np.float32(1.0) - a_col) + rgb * a_col
            self._work[ys_idx, xs_idx] = np.maximum(self._work[ys_idx, xs_idx], core)

    def _draw_stylus_arm(self) -> None:
        """Render the tapered geometric pendulum arm, counter-pivoting stub, and circular fulcrum."""
        dst = self._work[:, self._arm_x0:]
        rx = self._arm_rx
        ry = self._arm_ry

        # Segment vector from pivot fulcrum (x_pivot, y_mid) -> stylus nib (x_nib, y_mid + tip_disp)
        dx = float(self._x_nib) - self._x_pivot
        dy = self._tip_disp
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-4:
            return
        ux = np.float32(dx / seg_len)
        uy = np.float32(dy / seg_len)
        seg_len_f = np.float32(seg_len)

        # Signed projection along the arm axis (positive toward nib, negative into counterweight)
        proj = rx * ux + ry * uy

        # 1. Counterweight stub extending behind pivot along (-ux, -uy) in opposite vertical motion
        tail_len_f = np.float32(self._tail_len)
        p_tail = np.clip(proj, -tail_len_f, np.float32(0.0))
        d_tail = np.hypot(rx - p_tail * ux, ry - p_tail * uy)
        u_tail = (-p_tail) / tail_len_f
        # Sleek shaft with subtle machined balance-weight flare at the very end
        r_tail = (
            np.float32(0.32 if self._is_small else 0.36)
            + np.float32(0.16) * (u_tail * u_tail)
        )
        tail_a = np.power(
            np.clip(
                (r_tail + np.float32(0.46) - d_tail) / np.float32(0.62),
                np.float32(0.0),
                np.float32(1.0),
            ),
            np.float32(0.85),
        )
        tail_col = (
            self._tail_base_rgb * (np.float32(1.0) - u_tail[..., None])
            + self._tail_tip_rgb * u_tail[..., None]
        )
        ta = tail_a[..., None]
        dst[:] = dst * (np.float32(1.0) - ta) + tail_col * ta

        # 2. Long sleek tapered geometric stylus arm (pivot -> nib) with silky sub-pixel AA
        p_arm = np.clip(proj, np.float32(0.0), seg_len_f)
        d_arm = np.hypot(rx - p_arm * ux, ry - p_arm * uy)
        t_arm = p_arm / seg_len_f
        # Crisp 1px when horizontal (r + 0.44 < 1.0), perceptually smooth taper when angled
        r_pivot_end = np.float32(0.42 if self._is_small else 0.54)
        r_nib_end = np.float32(0.24 if self._is_small else 0.28)
        r_arm = r_pivot_end * (np.float32(1.0) - t_arm) + r_nib_end * t_arm
        arm_a = np.power(
            np.clip(
                (r_arm + np.float32(0.44) - d_arm) / np.float32(0.62),
                np.float32(0.0),
                np.float32(1.0),
            ),
            np.float32(0.85),
        )
        arm_col = (
            self._arm_base_rgb * (np.float32(1.0) - t_arm[..., None])
            + self._arm_tip_rgb * t_arm[..., None]
        )
        aa = arm_a[..., None]
        dst[:] = dst * (np.float32(1.0) - aa) + arm_col * aa

        # 3. Stark minimalist Braun circular pivot fulcrum with tiny dark center axle pin
        ca = self._pivot_clear_a[..., None]
        dst[:] = dst * (np.float32(1.0) - ca) + self._pivot_pin_rgb * ca

        ra = self._pivot_ring_a[..., None]
        dst[:] = dst * (np.float32(1.0) - ra) + self._pivot_ring_rgb * ra

    def _draw_nib(self, height: int) -> None:
        """Render the glowing incandescent contact nib at (x_nib, y_tip)."""
        ix = self._x_nib
        y_tip = max(0.0, min(float(height - 1), self._y_mid + self._tip_disp))
        iy = int(round(y_tip))
        heat = self._tip_heat

        nib_col = (
            self._nib_calm_rgb * np.float32(1.0 - heat)
            + self._nib_hot_rgb * np.float32(heat)
        )

        # Tight, warm contact glow around the active nib (dark obsidian theme)
        if not self._theme.is_light:
            glow_a = np.float32(0.16 + 0.30 * heat)
            # Subtle sub-pixel vertical split bias toward actual fractional y_tip
            frac = y_tip - float(iy)
            for dy, dx, weight in (
                (-1, 0, max(0.25, 0.55 - frac * 0.7)),
                (1, 0, max(0.25, 0.55 + frac * 0.7)),
                (0, -1, 0.45),
                (0, 1, 0.55),
            ):
                ny = iy + dy
                nx = ix + dx
                if 0 <= ny < height and 0 <= nx < int(self._width):
                    self._work[ny, nx] = np.maximum(
                        self._work[ny, nx],
                        self._nib_glow_rgb * (glow_a * np.float32(weight)),
                    )

        # Incandescent crisp contact point directly on top of the active column
        self._work[iy, ix] = nib_col
