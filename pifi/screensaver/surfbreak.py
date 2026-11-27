"""Minimalist bathymetric Rockaway Beach swell & tide instrument screensaver.

Driven live by NOAA NDBC Buoy 44065 (NY Harbor Entrance) and NOAA CO-OPS Tide
Station 8517137 (Beach Channel, Rockaway, NY), rendering stacked painter's-
algorithm occluded swell ridgelines beneath a 24-hour hydrographic tide curve
and periodic minimal buoy telemetry.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests
from numpy.typing import NDArray

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver
from pifi.screensaver.textutils import FONT_3X5

_F = np.float32
_TIDE_CURVE_SAMPLES = 64
_SYNODIC_MONTH_SECONDS = 29.53058867 * 86400.0
_NEW_MOON_EPOCH_UTC = 947182440.0  # 2000-01-06 18:14:00 UTC
_M_TO_FT = 3.28084
_MS_TO_KTS = 1.94384
_SEMIDIURNAL_HOURS = 12.4206

_NDBC_URL_TEMPLATE = "https://www.ndbc.noaa.gov/data/realtime2/{buoy_id}.txt"
_COOPS_URL_TEMPLATE = (
    "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
    + "?date=today&station={station_id}&product=predictions&datum=MLLW"
    + "&time_zone=lst_ldt&interval={interval}&units=english&format=json"
)

# Pure deep abyssal ink ground and architectural hydrographic instrument colors.
_GROUND_RGB: tuple[float, float, float] = (2.0, 4.0, 9.0)
_HAIRLINE_RGB: tuple[float, float, float] = (14.0, 22.0, 32.0)
_HAIRLINE_TICK_RGB: tuple[float, float, float] = (24.0, 38.0, 54.0)
_TIDE_PAST_RGB: tuple[float, float, float] = (34.0, 62.0, 82.0)
_TIDE_FUTURE_RGB: tuple[float, float, float] = (72.0, 138.0, 165.0)
_NOW_AMBER_RGB: tuple[float, float, float] = (255.0, 172.0, 48.0)

# Minimal telemetry readout colors (FONT_3X5).
_TEXT_HEIGHT_RGB: tuple[float, float, float] = (230.0, 232.0, 228.0)
_TEXT_HEIGHT_UNIT_RGB: tuple[float, float, float] = (188.0, 194.0, 194.0)
_TEXT_PERIOD_RGB: tuple[float, float, float] = (95.0, 205.0, 215.0)
_TEXT_PERIOD_UNIT_RGB: tuple[float, float, float] = (74.0, 168.0, 180.0)
_TEXT_TIDE_RGB: tuple[float, float, float] = (255.0, 172.0, 48.0)
_WIND_OFFSHORE_RGB: tuple[float, float, float] = (52.0, 220.0, 136.0)
_WIND_CROSS_RGB: tuple[float, float, float] = (245.0, 180.0, 56.0)
_WIND_ONSHORE_RGB: tuple[float, float, float] = (215.0, 76.0, 68.0)


@dataclass(frozen=True)
class BuoyData:
    """Latest meteorological and wave metrics parsed from a NOAA NDBC buoy."""

    wave_height_ft: float | None = None
    period_s: float | None = None
    wind_kts: float | None = None
    wind_dir_deg: float | None = None


@dataclass(frozen=True)
class TideData:
    """Normalized 24-hour tide curve (64 samples from 00:00 to 24:00 local time)."""

    curve: tuple[float, ...]
    is_live: bool = False


@dataclass(frozen=True)
class _Palette:
    """Restrained dark-ground bathymetric palette (RGB 0..255 float32)."""

    ridge_back: tuple[float, float, float]
    ridge_mid: tuple[float, float, float]
    ridge_front: tuple[float, float, float]
    ridge_shoulder: tuple[float, float, float]
    crest_foam: tuple[float, float, float]
    fill_back: tuple[float, float, float]
    fill_front: tuple[float, float, float]


_PALETTE_DAWN = _Palette(
    ridge_back=(36.0, 36.0, 82.0),
    ridge_mid=(66.0, 82.0, 118.0),
    ridge_front=(74.0, 146.0, 148.0),
    ridge_shoulder=(220.0, 140.0, 96.0),
    crest_foam=(255.0, 208.0, 138.0),
    fill_back=(8.0, 9.0, 22.0),
    fill_front=(18.0, 22.0, 32.0),
)

_PALETTE_DAY = _Palette(
    ridge_back=(22.0, 62.0, 86.0),
    ridge_mid=(34.0, 114.0, 134.0),
    ridge_front=(52.0, 168.0, 178.0),
    ridge_shoulder=(92.0, 204.0, 210.0),
    crest_foam=(225.0, 245.0, 248.0),
    fill_back=(6.0, 17.0, 27.0),
    fill_front=(13.0, 42.0, 54.0),
)

_PALETTE_SUNSET = _Palette(
    ridge_back=(42.0, 32.0, 86.0),
    ridge_mid=(72.0, 68.0, 114.0),
    ridge_front=(64.0, 134.0, 138.0),
    ridge_shoulder=(224.0, 128.0, 72.0),
    crest_foam=(255.0, 195.0, 115.0),
    fill_back=(9.0, 8.0, 24.0),
    fill_front=(24.0, 19.0, 32.0),
)

_PALETTE_NIGHT = _Palette(
    ridge_back=(18.0, 28.0, 62.0),
    ridge_mid=(38.0, 68.0, 112.0),
    ridge_front=(70.0, 120.0, 168.0),
    ridge_shoulder=(118.0, 160.0, 206.0),
    crest_foam=(195.0, 215.0, 235.0),
    fill_back=(5.0, 9.0, 21.0),
    fill_front=(12.0, 24.0, 44.0),
)


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_arr(
    edge0: float,
    edge1: float,
    x: NDArray[np.float32],
) -> NDArray[np.float32]:
    span = edge1 - edge0
    if abs(span) < 1e-6:
        return (x >= edge1).astype(_F)
    t = np.clip((x - edge0) / span, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(_F)


def _blend_rgb(
    c0: tuple[float, float, float],
    c1: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    inv = 1.0 - t
    return (
        c0[0] * inv + c1[0] * t,
        c0[1] * inv + c1[1] * t,
        c0[2] * inv + c1[2] * t,
    )


def _blend_palettes(
    weights: tuple[float, float, float, float],
) -> _Palette:
    """Blend Dawn, Day, Sunset, Night palettes by normalized weights."""
    w_dawn, w_day, w_sunset, w_night = weights
    pals = (_PALETTE_DAWN, _PALETTE_DAY, _PALETTE_SUNSET, _PALETTE_NIGHT)
    ws = (w_dawn, w_day, w_sunset, w_night)

    def mix(attr: str) -> tuple[float, float, float]:
        r = 0.0
        g = 0.0
        b = 0.0
        for pal, w in zip(pals, ws):
            if w > 0.0:
                c = getattr(pal, attr)
                r += c[0] * w
                g += c[1] * w
                b += c[2] * w
        return (r, g, b)

    return _Palette(
        ridge_back=mix("ridge_back"),
        ridge_mid=mix("ridge_mid"),
        ridge_front=mix("ridge_front"),
        ridge_shoulder=mix("ridge_shoulder"),
        crest_foam=mix("crest_foam"),
        fill_back=mix("fill_back"),
        fill_front=mix("fill_front"),
    )


def parse_ndbc_buoy_text(text: str, max_rows: int = 12) -> BuoyData:
    """Parse NOAA NDBC realtime2 standard meteorological text into BuoyData.

    Scans the header line (``#YY ... WVHT DPD ... WDIR WSPD ...``) and the first
    ``max_rows`` non-comment rows for the newest valid (non-``MM``) reading of
    each metric. Converts WVHT from meters to feet and WSPD from m/s to knots.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return BuoyData()

    header_tokens: list[str] | None = None
    data_start = 0
    for idx, line in enumerate(lines):
        if line.startswith("#"):
            tokens = line.lstrip("#").split()
            if "WVHT" in tokens or "WSPD" in tokens or "WDIR" in tokens or "DPD" in tokens:
                header_tokens = tokens
            data_start = idx + 1
        else:
            break

    if not header_tokens:
        return BuoyData()

    col_index = {name: i for i, name in enumerate(header_tokens)}
    idx_wvht = col_index.get("WVHT")
    idx_dpd = col_index.get("DPD")
    idx_wspd = col_index.get("WSPD")
    idx_wdir = col_index.get("WDIR")

    wave_height_ft: float | None = None
    period_s: float | None = None
    wind_kts: float | None = None
    wind_dir_deg: float | None = None

    def parse_float(parts: list[str], col: int | None) -> float | None:
        if col is None or col >= len(parts):
            return None
        raw = parts[col]
        if raw in ("MM", "999", "999.0", "99.0", "99.00", ""):
            return None
        try:
            val = float(raw)
        except ValueError:
            return None
        if not math.isfinite(val):
            return None
        return val

    scanned = 0
    for line in lines[data_start:]:
        if line.startswith("#"):
            continue
        if scanned >= max_rows:
            break
        scanned += 1
        parts = line.split()

        if wave_height_ft is None:
            wvht_m = parse_float(parts, idx_wvht)
            if wvht_m is not None and 0.0 <= wvht_m <= 25.0:
                wave_height_ft = _clamp(wvht_m * _M_TO_FT, 0.5, 20.0)

        if period_s is None:
            dpd = parse_float(parts, idx_dpd)
            if dpd is not None and 2.0 <= dpd <= 30.0:
                period_s = _clamp(dpd, 3.0, 22.0)

        if wind_kts is None:
            wspd_ms = parse_float(parts, idx_wspd)
            if wspd_ms is not None and 0.0 <= wspd_ms <= 60.0:
                wind_kts = _clamp(wspd_ms * _MS_TO_KTS, 0.0, 50.0)

        if wind_dir_deg is None:
            wdir = parse_float(parts, idx_wdir)
            if wdir is not None and 0.0 <= wdir <= 360.0:
                wind_dir_deg = wdir % 360.0

        if (
            wave_height_ft is not None
            and period_s is not None
            and wind_kts is not None
            and wind_dir_deg is not None
        ):
            break

    return BuoyData(
        wave_height_ft=wave_height_ft,
        period_s=period_s,
        wind_kts=wind_kts,
        wind_dir_deg=wind_dir_deg,
    )


def _parse_coops_time_hours(timestamp_str: str) -> float | None:
    """Extract hour-of-day float from CO-OPS ``YYYY-MM-DD HH:MM`` string."""
    parts = timestamp_str.strip().split()
    if len(parts) < 2:
        return None
    hm = parts[1].split(":")
    if len(hm) < 2:
        return None
    try:
        hour = int(hm[0])
        minute = int(hm[1])
    except ValueError:
        return None
    if not (0 <= hour <= 24 and 0 <= minute < 60):
        return None
    return hour + minute / 60.0


def parse_coops_hourly_json(payload: dict[str, Any]) -> list[tuple[float, float]] | None:
    """Parse NOAA CO-OPS hourly predictions JSON into sorted ``(hour, feet)`` pairs."""
    if "error" in payload:
        return None
    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or len(predictions) < 6:
        return None

    points: list[tuple[float, float]] = []
    for item in predictions:
        if not isinstance(item, dict):
            continue
        t_raw = item.get("t")
        v_raw = item.get("v")
        if not isinstance(t_raw, str) or v_raw is None:
            continue
        hour = _parse_coops_time_hours(t_raw)
        if hour is None:
            continue
        try:
            val = float(v_raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            points.append((hour, val))

    if len(points) < 6:
        return None
    points.sort(key=lambda pair: pair[0])
    return points


def parse_coops_hilo_json(payload: dict[str, Any]) -> list[tuple[float, float]] | None:
    """Parse NOAA CO-OPS ``interval=hilo`` predictions JSON into sorted extrema."""
    if "error" in payload:
        return None
    predictions = payload.get("predictions")
    if not isinstance(predictions, list) or len(predictions) < 2:
        return None

    points: list[tuple[float, float]] = []
    for item in predictions:
        if not isinstance(item, dict):
            continue
        t_raw = item.get("t")
        v_raw = item.get("v")
        if not isinstance(t_raw, str) or v_raw is None:
            continue
        hour = _parse_coops_time_hours(t_raw)
        if hour is None:
            continue
        try:
            val = float(v_raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            points.append((hour, val))

    if len(points) < 2:
        return None
    points.sort(key=lambda pair: pair[0])
    return points


def _normalize_curve(samples: list[float]) -> tuple[float, ...]:
    lo = min(samples)
    hi = max(samples)
    span = max(hi - lo, 0.25)
    return tuple(_clamp((v - lo) / span, 0.0, 1.0) for v in samples)


def build_tide_curve_from_hourly(
    points: list[tuple[float, float]],
    num_samples: int = _TIDE_CURVE_SAMPLES,
) -> tuple[float, ...]:
    """Interpolate hourly CO-OPS tide heights onto a normalized 24h curve."""
    pts = list(points)
    if pts[-1][0] < 23.95:
        target_prev = 24.0 - _SEMIDIURNAL_HOURS
        nearest_v = min(pts, key=lambda p: abs(p[0] - target_prev))[1]
        pts.append((24.0, nearest_v))
    if pts[0][0] > 0.05:
        target_next = _SEMIDIURNAL_HOURS
        nearest_v = min(pts, key=lambda p: abs(p[0] - target_next))[1]
        pts.insert(0, (0.0, nearest_v))

    hours = [p[0] for p in pts]
    vals = [p[1] for p in pts]

    samples: list[float] = []
    for i in range(num_samples):
        h = (i / max(1, num_samples - 1)) * 24.0
        idx = 0
        while idx + 1 < len(hours) and hours[idx + 1] < h:
            idx += 1
        if idx + 1 >= len(hours):
            samples.append(vals[-1])
        else:
            h0, h1 = hours[idx], hours[idx + 1]
            v0, v1 = vals[idx], vals[idx + 1]
            span = max(h1 - h0, 1e-6)
            u = _clamp((h - h0) / span, 0.0, 1.0)
            mu = 0.5 * (1.0 - math.cos(math.pi * u))
            samples.append(v0 * (1.0 - mu) + v1 * mu)

    return _normalize_curve(samples)


def build_tide_curve_from_hilo(
    extrema: list[tuple[float, float]],
    num_samples: int = _TIDE_CURVE_SAMPLES,
) -> tuple[float, ...]:
    """Cosine-interpolate CO-OPS high/low tide extrema across 24 hours."""
    pts = list(extrema)
    half_period = _SEMIDIURNAL_HOURS * 0.5

    if pts[0][0] > 0.0:
        prev_v = pts[1][1] if len(pts) > 1 else pts[0][1]
        prev_h = pts[0][0] - half_period
        pts.insert(0, (prev_h, prev_v))
    if pts[-1][0] < 24.0:
        next_v = pts[-2][1] if len(pts) > 1 else pts[-1][1]
        next_h = pts[-1][0] + half_period
        pts.append((next_h, next_v))

    samples: list[float] = []
    for i in range(num_samples):
        h = (i / max(1, num_samples - 1)) * 24.0
        idx = 0
        while idx + 1 < len(pts) and pts[idx + 1][0] < h:
            idx += 1
        if idx + 1 >= len(pts):
            samples.append(pts[-1][1])
        else:
            h0, v0 = pts[idx]
            h1, v1 = pts[idx + 1]
            span = max(h1 - h0, 1e-6)
            u = _clamp((h - h0) / span, 0.0, 1.0)
            val = 0.5 * (v0 + v1) + 0.5 * (v0 - v1) * math.cos(math.pi * u)
            samples.append(val)

    return _normalize_curve(samples)


def build_synthetic_tide_curve(
    day_of_year: int = 1,
    num_samples: int = _TIDE_CURVE_SAMPLES,
) -> tuple[float, ...]:
    """Generate a realistic Rockaway semidiurnal tide curve with slight diurnal inequality."""
    phase_shift_h = (day_of_year * 0.841) % _SEMIDIURNAL_HOURS
    samples: list[float] = []
    for i in range(num_samples):
        h = (i / max(1, num_samples - 1)) * 24.0
        m2 = math.cos(2.0 * math.pi * (h - phase_shift_h) / _SEMIDIURNAL_HOURS)
        k1 = 0.16 * math.cos(2.0 * math.pi * (h - phase_shift_h - 3.0) / 24.84)
        samples.append(m2 + k1)
    return _normalize_curve(samples)


def evaluate_tide_curve(
    curve: tuple[float, ...],
    local_hour: float,
) -> tuple[float, bool]:
    """Evaluate normalized tide level ``[0, 1]`` and rising flag at ``local_hour``."""
    n = len(curve)
    if n == 0:
        return 0.5, True
    # Preserve exact 24.0 endpoint without wrapping back to 0.0.
    h = 24.0 if abs(local_hour - 24.0) < 1e-6 else (local_hour % 24.0)

    def sample_at(hour_val: float) -> float:
        pos = _clamp(hour_val / 24.0, 0.0, 1.0) * (n - 1)
        i0 = int(pos)
        i1 = min(n - 1, i0 + 1)
        frac = pos - i0
        return curve[i0] * (1.0 - frac) + curve[i1] * frac

    level = sample_at(h)
    ahead = sample_at(min(24.0, h + 0.25))
    behind = sample_at(max(0.0, h - 0.25))
    return level, ahead >= behind


def compute_solar_elevation(
    dt_utc: datetime,
    lat_deg: float,
    lon_deg: float,
) -> tuple[float, bool]:
    """Compute approximate solar elevation in degrees and whether it is morning."""
    day_of_year = dt_utc.timetuple().tm_yday
    utc_hours = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
    gamma = (2.0 * math.pi / 365.0) * (day_of_year - 1.0 + (utc_hours - 12.0) / 24.0)
    eq_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )
    true_solar_min = (utc_hours * 60.0 + eq_time + 4.0 * lon_deg) % 1440.0
    hour_angle_deg = true_solar_min / 4.0 - 180.0
    hour_angle = math.radians(hour_angle_deg)
    lat_rad = math.radians(lat_deg)
    sin_elev = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(hour_angle)
    )
    elev_deg = math.degrees(math.asin(_clamp(sin_elev, -1.0, 1.0)))
    return elev_deg, hour_angle_deg < 0.0


def compute_moon_phase(dt_utc: datetime) -> float:
    """Return synodic lunar phase in ``[0, 1)`` (0=new, 0.25=1st qtr, 0.5=full)."""
    if dt_utc.tzinfo is None:
        ts = dt_utc.replace(tzinfo=timezone.utc).timestamp()
    else:
        ts = dt_utc.timestamp()
    return ((ts - _NEW_MOON_EPOCH_UTC) / _SYNODIC_MONTH_SECONDS) % 1.0


def _config_or(key: str, default: Any) -> Any:
    val = Config.get(key, default)
    return default if val is None else val


def _measure_glyph_advance(char: str) -> int:
    """Tight typographic advance width for FONT_3X5 glyphs."""
    if char == ".":
        return 2
    if char == " ":
        return 3
    return 4


class SurfBreak(Screensaver):
    """Minimalist bathymetric Rockaway Beach swell & tide instrument."""

    __TELEMETRY_PERIOD = 18.0
    __TELEMETRY_DURATION = 5.0
    __TELEMETRY_FADE = 0.85
    __SKY_CYCLE_PERIOD = 90.0

    def __init__(self, led_frame_player: Any = None) -> None:
        super().__init__(led_frame_player)

        self.__buoy_id: str = str(_config_or("screensavers.configs.surf_break.buoy_id", "44065"))
        self.__tide_station_id: str = str(
            _config_or("screensavers.configs.surf_break.tide_station_id", "8517137")
        )
        self.__latitude: float = float(_config_or("screensavers.configs.surf_break.latitude", 40.583))
        self.__longitude: float = float(
            _config_or("screensavers.configs.surf_break.longitude", -73.816)
        )
        self.__offshore_wind_deg: float = float(
            _config_or("screensavers.configs.surf_break.offshore_wind_deg", 340.0)
        )
        self.__live_data: bool = bool(_config_or("screensavers.configs.surf_break.live_data", True))
        self.__live_sky: bool = bool(_config_or("screensavers.configs.surf_break.live_sky", True))
        self.__update_interval: float = max(
            60.0,
            float(_config_or("screensavers.configs.surf_break.update_interval", 900)),
        )

        raw_dt = float(self._tick_sleep) if self._tick_sleep and self._tick_sleep > 0 else 0.033
        self.__dt: float = _clamp(raw_dt, 0.016, 0.08)

        # Preallocated buffers and coordinate grids.
        self.__frame: NDArray[np.uint8] = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        self.__buf: NDArray[np.float32] = np.zeros((self._height, self._width, 3), dtype=_F)
        self.__xs: NDArray[np.float32] = np.arange(self._width, dtype=_F)
        self.__x_idx: NDArray[np.int32] = np.arange(self._width, dtype=np.int32)
        self.__ys: NDArray[np.float32] = np.arange(self._height, dtype=_F)
        self.__yy: NDArray[np.float32] = self.__ys[:, None]
        self.__yy_int: NDArray[np.int32] = np.arange(self._height, dtype=np.int32)[:, None]
        self.__ground_arr: NDArray[np.float32] = np.asarray(_GROUND_RGB, dtype=_F)

        # Scale factors relative to native 64x32 canvas.
        self.__sx: float = self._width / 64.0
        self.__sy: float = self._height / 32.0

        # Bathymetric ridge stack geometry (7 ridges at 32h, 4 ridges at 16h).
        if self._height >= 28:
            self.__num_ridges: int = 7
        elif self._height >= 20:
            self.__num_ridges = 5
        else:
            self.__num_ridges = 4

        n_r = self.__num_ridges
        self.__u_depth: NDArray[np.float32] = np.linspace(0.0, 1.0, n_r, dtype=_F)
        # Perspective-foreshortened ridge spacing: tighter at horizon, bolder in foreground.
        persp_exp = 1.28 if self._height >= 24 else 1.18
        u_persp = np.power(self.__u_depth, persp_exp).astype(_F)
        if self._height >= 24:
            y_back = 13.2 * self.__sy
            y_front = 28.5 * self.__sy
            self.__ocean_top_bound: float = 10.0 * self.__sy
        else:
            y_back = 7.4
            y_front = float(self._height) - 1.4
            self.__ocean_top_bound = 5.6
        self.__ridge_base_y: NDArray[np.float32] = (y_back + (y_front - y_back) * u_persp).astype(_F)
        # Virtual distance from foreground (1.0 at horizon -> 0.0 at front).
        self.__z_depth: NDArray[np.float32] = np.power(1.0 - self.__u_depth, 0.85).astype(_F)
        # Deterministic per-ridge subtle phase offsets so cross-chop never locks artificially.
        self.__ridge_seeds: NDArray[np.float32] = (
            np.arange(n_r, dtype=_F) * np.float32(2.3999632)
        )

        # Background NOAA fetch state.
        self.__data_lock = threading.Lock()
        self.__stop_event = threading.Event()
        self.__fetch_thread: threading.Thread | None = None

        # Authentic Rockaway chest-high offshore groundswell defaults.
        today_doy = datetime.now().timetuple().tm_yday
        self.__target_wave_ft: float = 4.2
        self.__target_period_s: float = 11.0
        self.__target_wind_kts: float = 7.0
        self.__target_wind_dir: float = 335.0
        self.__tide_data: TideData = TideData(
            curve=build_synthetic_tide_curve(today_doy),
            is_live=False,
        )

        # Active smoothed ocean conditions.
        self.__wave_ft: float = self.__target_wave_ft
        self.__period_s: float = self.__target_period_s
        self.__wind_kts: float = self.__target_wind_kts
        self.__wind_dir: float = self.__target_wind_dir

        # Continuous phase accumulators (smoothly integrate variable wave speed!).
        self.__elapsed: float = 0.0
        self.__swell_phase: float = 1.4
        self.__chop_phase: float = 0.7

        # Optional deterministic overrides (used for verification / previews).
        self.__override_solar_elev: float | None = None
        self.__override_is_morning: bool | None = None
        self.__override_moon_phase: float | None = None
        self.__override_tide_norm: float | None = None
        self.__override_tide_rising: bool | None = None
        self.__override_local_hour: float | None = None
        self.__override_telemetry_alpha: float | None = None

    @classmethod
    def get_id(cls) -> str:
        return "surf_break"

    @classmethod
    def get_name(cls) -> str:
        return "Surf Break"

    @classmethod
    def get_description(cls) -> str:
        return "Live Rockaway Beach ocean swell, waves, and tide cycle from NOAA buoys."

    def set_scene_override(
        self,
        *,
        wave_height_ft: float | None = None,
        period_s: float | None = None,
        wind_kts: float | None = None,
        wind_dir_deg: float | None = None,
        tide_norm: float | None = None,
        tide_rising: bool | None = None,
        tide_curve: tuple[float, ...] | None = None,
        local_hour: float | None = None,
        solar_elevation_deg: float | None = None,
        is_morning: bool | None = None,
        moon_phase: float | None = None,
        tide_overlay_alpha: float | None = None,
        telemetry_alpha: float | None = None,
    ) -> None:
        """Override live sky/ocean parameters for deterministic previews or tests."""
        with self.__data_lock:
            if wave_height_ft is not None:
                self.__target_wave_ft = _clamp(wave_height_ft, 0.5, 20.0)
                self.__wave_ft = self.__target_wave_ft
            if period_s is not None:
                self.__target_period_s = _clamp(period_s, 3.0, 22.0)
                self.__period_s = self.__target_period_s
            if wind_kts is not None:
                self.__target_wind_kts = _clamp(wind_kts, 0.0, 50.0)
                self.__wind_kts = self.__target_wind_kts
            if wind_dir_deg is not None:
                self.__target_wind_dir = wind_dir_deg % 360.0
                self.__wind_dir = self.__target_wind_dir
            if tide_curve is not None:
                self.__tide_data = TideData(curve=tide_curve, is_live=False)

        if tide_norm is not None:
            self.__override_tide_norm = _clamp(tide_norm, 0.0, 1.0)
        if tide_rising is not None:
            self.__override_tide_rising = tide_rising
        if local_hour is not None:
            self.__override_local_hour = local_hour % 24.0
        if solar_elevation_deg is not None:
            self.__override_solar_elev = solar_elevation_deg
        if is_morning is not None:
            self.__override_is_morning = is_morning
        if moon_phase is not None:
            self.__override_moon_phase = moon_phase % 1.0
        if telemetry_alpha is not None:
            self.__override_telemetry_alpha = _clamp(telemetry_alpha, 0.0, 1.0)
        elif tide_overlay_alpha is not None:
            # Backward-compatible hook: tide_overlay_alpha=1 pins pure tide curve mode.
            self.__override_telemetry_alpha = _clamp(1.0 - tide_overlay_alpha, 0.0, 1.0)

    def _setup(self) -> None:
        self.__stop_event = threading.Event()
        self.__elapsed = 0.0
        self.__swell_phase = 1.4
        self.__chop_phase = 0.7

        if self.__live_data:
            self.__fetch_thread = threading.Thread(
                target=self.__fetch_loop,
                name="surf-break-noaa",
                daemon=True,
            )
            self.__fetch_thread.start()

    def _teardown(self) -> None:
        self.__stop_event.set()
        self.__fetch_thread = None

    def __fetch_loop(self) -> None:
        """Background daemon polling NOAA NDBC buoy and CO-OPS tides."""
        while not self.__stop_event.is_set():
            self.__fetch_buoy_once()
            if self.__stop_event.is_set():
                break
            self.__fetch_tide_once()
            if self.__stop_event.wait(self.__update_interval):
                break

    def __fetch_buoy_once(self) -> None:
        url = _NDBC_URL_TEMPLATE.format(buoy_id=self.__buoy_id)
        try:
            resp = requests.get(url, timeout=6)
            resp.raise_for_status()
            reading = parse_ndbc_buoy_text(resp.text)
            with self.__data_lock:
                if reading.wave_height_ft is not None:
                    self.__target_wave_ft = reading.wave_height_ft
                if reading.period_s is not None:
                    self.__target_period_s = reading.period_s
                if reading.wind_kts is not None:
                    self.__target_wind_kts = reading.wind_kts
                if reading.wind_dir_deg is not None:
                    self.__target_wind_dir = reading.wind_dir_deg
            self._logger.debug(
                f"NOAA buoy {self.__buoy_id}: {reading.wave_height_ft}ft @ "
                + f"{reading.period_s}s, wind {reading.wind_kts}kts @ {reading.wind_dir_deg}deg"
            )
        except Exception as exc:
            self._logger.warning(f"NOAA buoy fetch failed ({self.__buoy_id}): {exc}")

    def __fetch_tide_once(self) -> None:
        hourly_url = _COOPS_URL_TEMPLATE.format(
            station_id=self.__tide_station_id,
            interval="h",
        )
        try:
            resp = requests.get(hourly_url, timeout=6)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                hourly = parse_coops_hourly_json(payload)
                if hourly is not None:
                    curve = build_tide_curve_from_hourly(hourly)
                    with self.__data_lock:
                        self.__tide_data = TideData(curve=curve, is_live=True)
                    self._logger.debug(
                        f"NOAA CO-OPS hourly tides loaded ({self.__tide_station_id})"
                    )
                    return

            if self.__stop_event.is_set():
                return

            hilo_url = _COOPS_URL_TEMPLATE.format(
                station_id=self.__tide_station_id,
                interval="hilo",
            )
            resp_hilo = requests.get(hilo_url, timeout=6)
            resp_hilo.raise_for_status()
            payload_hilo = resp_hilo.json()
            if isinstance(payload_hilo, dict):
                extrema = parse_coops_hilo_json(payload_hilo)
                if extrema is not None:
                    curve = build_tide_curve_from_hilo(extrema)
                    with self.__data_lock:
                        self.__tide_data = TideData(curve=curve, is_live=True)
                    self._logger.debug(
                        f"NOAA CO-OPS hilo tides loaded ({self.__tide_station_id})"
                    )
        except Exception as exc:
            self._logger.warning(f"NOAA tide fetch failed ({self.__tide_station_id}): {exc}")

    def __wind_factors(self) -> tuple[float, float, str]:
        """Return ``(offshore_strength, onshore_strength, quality_tag)``."""
        diff = abs(((self.__wind_dir - self.__offshore_wind_deg + 180.0) % 360.0) - 180.0)
        wind_scale = _clamp(self.__wind_kts / 12.0, 0.22, 1.0)
        if self.__wind_kts <= 3.5:
            return 0.85, 0.0, "offshore"
        if diff <= 65.0:
            offshore = (1.0 - diff / 65.0) * wind_scale
            return offshore, 0.0, "offshore"
        if diff >= 115.0:
            onshore = ((diff - 115.0) / 65.0) * wind_scale
            return 0.0, onshore, "onshore"
        return 0.0, 0.30 * wind_scale, "cross"

    def __get_sky_and_tide_state(
        self,
    ) -> tuple[
        tuple[float, float, float, float],
        float,
        float,
        bool,
        tuple[float, ...],
        float,
    ]:
        """Compute current solar palette weights, moon phase, tide norm/rising, curve, hour."""
        now_local = datetime.now()
        local_hour = (
            self.__override_local_hour
            if self.__override_local_hour is not None
            else (now_local.hour + now_local.minute / 60.0 + now_local.second / 3600.0)
        )

        with self.__data_lock:
            tide_curve = self.__tide_data.curve

        tide_norm, tide_rising = evaluate_tide_curve(tide_curve, local_hour)
        if self.__override_tide_norm is not None:
            tide_norm = self.__override_tide_norm
        if self.__override_tide_rising is not None:
            tide_rising = self.__override_tide_rising

        now_utc = datetime.now(timezone.utc)
        moon_phase = (
            self.__override_moon_phase
            if self.__override_moon_phase is not None
            else compute_moon_phase(now_utc)
        )

        if self.__override_solar_elev is not None:
            elev_deg = self.__override_solar_elev
            is_morning = (
                self.__override_is_morning if self.__override_is_morning is not None else True
            )
        elif self.__live_sky:
            elev_deg, is_morning = compute_solar_elevation(
                now_utc, self.__latitude, self.__longitude
            )
        else:
            u = (self.__elapsed % self.__SKY_CYCLE_PERIOD) / self.__SKY_CYCLE_PERIOD
            elev_deg = 28.0 * math.sin(2.0 * math.pi * u)
            is_morning = u < 0.25 or u >= 0.75

        w_night = _smoothstep(1.5, -7.5, elev_deg)
        w_day = _smoothstep(5.0, 16.0, elev_deg)
        w_twilight = max(0.0, 1.0 - w_night - w_day)
        if is_morning:
            weights = (w_twilight, w_day, 0.0, w_night)
        else:
            weights = (0.0, w_day, w_twilight, w_night)

        return weights, moon_phase, tide_norm, tide_rising, tide_curve, local_hour

    def __telemetry_alpha(self) -> float:
        """Compute smooth crossfade alpha [0=tide curve, 1=minimal buoy readout]."""
        if self._width < 48:
            return 0.0
        if self.__override_telemetry_alpha is not None:
            return self.__override_telemetry_alpha
        phase = self.__elapsed % self.__TELEMETRY_PERIOD
        show_start = self.__TELEMETRY_PERIOD - self.__TELEMETRY_DURATION
        if phase < show_start:
            return 0.0
        local_t = phase - show_start
        fade = self.__TELEMETRY_FADE
        if local_t < fade:
            return _smoothstep(0.0, fade, local_t)
        if local_t > self.__TELEMETRY_DURATION - fade:
            return _smoothstep(
                self.__TELEMETRY_DURATION,
                self.__TELEMETRY_DURATION - fade,
                local_t,
            )
        return 1.0

    def _tick(self) -> None:
        dt = self.__dt
        self.__elapsed += dt

        with self.__data_lock:
            target_h = self.__target_wave_ft
            target_p = self.__target_period_s
            target_wk = self.__target_wind_kts
            target_wd = self.__target_wind_dir

        ease = min(1.0, dt * 0.65)
        self.__wave_ft += (target_h - self.__wave_ft) * ease
        self.__period_s += (target_p - self.__period_s) * ease
        self.__wind_kts += (target_wk - self.__wind_kts) * ease
        ang_delta = ((target_wd - self.__wind_dir + 180.0) % 360.0) - 180.0
        self.__wind_dir = (self.__wind_dir + ang_delta * ease) % 360.0

        # Long-period groundswell rolls slowly & deeply; short windswell churns faster.
        period_norm = _clamp((self.__period_s - 4.5) / 10.5, 0.0, 1.0)
        omega_swell = 2.65 - 1.45 * period_norm
        self.__swell_phase += omega_swell * dt
        self.__chop_phase += (4.2 + 2.4 * (1.0 - period_norm)) * dt

        weights, moon_phase, tide_norm, tide_rising, tide_curve, local_hour = (
            self.__get_sky_and_tide_state()
        )
        palette = _blend_palettes(weights)

        self.__render(
            palette=palette,
            weights=weights,
            moon_phase=moon_phase,
            tide_norm=tide_norm,
            tide_rising=tide_rising,
            tide_curve=tide_curve,
            local_hour=local_hour,
        )

    def __evaluate_swell_ridges(
        self,
        tide_norm: float,
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        """Compute vectorized 2D bathymetric swell ridge heights, normalized lift, and foam.

        Returns ``(ridge_y, lift_norm, foam_mask, chop_fleck)`` each of shape
        ``(num_ridges, width)``.
        """
        xs = self.__xs[None, :]  # (1, W)
        u_d = self.__u_depth[:, None]  # (R, 1)
        z_d = self.__z_depth[:, None]  # (R, 1)
        seeds = self.__ridge_seeds[:, None]  # (R, 1)

        period_norm = _clamp((self.__period_s - 4.5) / 10.5, 0.0, 1.0)
        offshore, onshore, _quality = self.__wind_factors()
        # Combined choppiness from short period + onshore wind.
        chop_factor = _clamp(0.55 * (1.0 - period_norm) + 0.72 * onshore, 0.0, 1.0)
        clean_factor = _clamp((1.0 - 0.72 * onshore) * (0.35 + 0.65 * period_norm), 0.0, 1.0)

        # Tide height subtly shifts the entire stacked bathymetric ocean vertically (~2.2px at 32h).
        tide_shift = np.float32((0.5 - tide_norm) * 2.2 * self.__sy)
        base_y = self.__ridge_base_y[:, None] + tide_shift

        # Swell height (WVHT, ft) smoothly scales ridge peak elevation from glassy ripples to overhead sets.
        h_norm = _clamp((self.__wave_ft - 0.8) / 7.2, 0.0, 1.25)
        front_amp = (1.15 + 4.45 * (h_norm**0.88)) * self.__sy
        depth_amp_scale = (0.34 + 0.66 * np.power(u_d, 1.15)).astype(_F)
        amp_r = (front_amp * depth_amp_scale).astype(_F)

        # Wavelength driven by dominant period (DPD) + perspective foreshortening with depth.
        lambda_front = (10.5 + 25.5 * period_norm) * max(0.35, self.__sx)
        persp_scale = (0.64 + 0.36 * u_d).astype(_F)
        kx = (2.0 * math.pi / (lambda_front * persp_scale)).astype(_F)
        # Coherent oblique Atlantic swell angle across ridges (rolling back -> front).
        kz = np.float32(5.2 + 3.6 * (1.0 - period_norm))

        t_sw = np.float32(self.__swell_phase)
        t_ch = np.float32(self.__chop_phase)

        # Primary rolling swell train with Stokes 2nd-order trochoidal crest sharpening.
        theta1 = kx * xs - kz * z_d + t_sw
        stokes_sharp = np.float32(0.24 + 0.14 * clean_factor)
        primary = np.sin(theta1) - stokes_sharp * np.cos(2.0 * theta1 - np.float32(0.28))

        # Organized 3-wave set grouping and calm lulls for clean groundswell.
        set_mod = np.float32(0.36 * period_norm * (1.0 - 0.45 * onshore))
        group_phase = (
            np.float32(0.29) * kx * xs
            - np.float32(0.46) * kz * z_d
            + np.float32(0.44) * t_sw
            + np.float32(0.85)
        )
        set_env = np.float32(1.0) + set_mod * np.sin(group_phase)

        # Secondary cross-swell (subtle organic modulation in groundswell; strong cross-chop in windswell).
        kx2 = kx * np.float32(1.42 + 0.58 * chop_factor)
        theta2 = -kx2 * xs - np.float32(1.35) * kz * z_d + np.float32(1.18) * t_sw + seeds * np.float32(0.55)
        sec_weight = np.float32(0.14 + 0.44 * chop_factor)
        secondary = np.sin(theta2) - np.float32(0.18) * np.cos(2.0 * theta2)

        # High-frequency capillary wind chop across ridges when wind blows onshore.
        inv_sx = np.float32(1.0 / max(0.35, self.__sx))
        cap_amp = np.float32((0.02 + 0.36 * onshore + 0.12 * (1.0 - period_norm)) * (0.55 + 0.45 * u_d))
        capillary = cap_amp * (
            np.float32(0.62) * np.sin(xs * (np.float32(1.35) * inv_sx) + t_ch + seeds * np.float32(1.7))
            + np.float32(0.38) * np.cos(xs * (np.float32(2.15) * inv_sx) - np.float32(0.85) * t_ch + seeds * np.float32(2.9))
        )

        # Combine into normalized dimensionless wave elevation (positive = crest rising upward).
        raw_wave = primary * set_env * np.float32(0.84) + secondary * sec_weight + capillary
        # Ocean swells peak higher above rest level than troughs dip below, preventing bottom clipping.
        shaped_wave = np.where(
            raw_wave < 0.0,
            raw_wave * np.float32(0.66),
            raw_wave * np.float32(1.04),
        ).astype(_F)
        lift_px = (shaped_wave * amp_r * np.float32(0.76)).astype(_F)
        ridge_y = np.clip(
            base_y - lift_px,
            np.float32(self.__ocean_top_bound),
            np.float32(self._height - 1.0),
        ).astype(_F)

        # Normalized crest prominence [0..1.5] and discrete local peak curvature for foam detection.
        lift_norm = np.clip((base_y - ridge_y) / np.maximum(np.float32(0.7), amp_r), -1.0, 1.8).astype(_F)
        padded = np.pad(lift_norm, ((0, 0), (1, 1)), mode="edge")
        curvature = (2.0 * lift_norm - padded[:, :-2] - padded[:, 2:]).astype(_F)

        # Steepest breaking peak foam highlights:
        # Clean offshore -> razor-tight crisp highlights strictly on steepest foreground/mid crests.
        height_gate = np.float32(_smoothstep(1.4, 3.8, self.__wave_ft))
        depth_gate = (0.14 + 0.86 * np.power(u_d, 1.25)).astype(_F)
        peak_elev = _smoothstep_arr(0.64 - 0.08 * clean_factor, 1.06, lift_norm)
        peak_sharp = _smoothstep_arr(0.015, 0.18 + 0.12 * chop_factor, curvature)
        offshore_boost = np.float32(0.90 + 0.22 * offshore)
        foam_clean = np.clip(
            peak_elev * (0.42 + 0.58 * peak_sharp) * height_gate * depth_gate * offshore_boost,
            0.0,
            1.0,
        ).astype(_F)

        # Scattered dim foam flecks across choppy onshore surface so glassy vs choppy is unmistakable.
        if onshore > 0.18 or period_norm < 0.28:
            fleck_strength = np.float32(_clamp(0.78 * onshore + 0.35 * max(0.0, 0.30 - period_norm), 0.0, 1.0))
            fleck_wave = (
                np.sin(xs * (np.float32(1.85) * inv_sx) + t_ch * np.float32(1.1) + seeds * np.float32(3.1))
                * np.cos(xs * (np.float32(0.95) * inv_sx) - t_ch * np.float32(0.75) + seeds * np.float32(1.9))
            )
            fleck_gate = _smoothstep_arr(0.32, 0.74, fleck_wave.astype(_F)) * _smoothstep_arr(0.22, 0.65, lift_norm)
            chop_fleck = (fleck_gate * fleck_strength * np.float32(0.42) * depth_gate).astype(_F)
        else:
            chop_fleck = np.zeros_like(foam_clean)

        return ridge_y, lift_norm, foam_clean, chop_fleck

    def __render(
        self,
        *,
        palette: _Palette,
        weights: tuple[float, float, float, float],
        moon_phase: float,
        tide_norm: float,
        tide_rising: bool,
        tide_curve: tuple[float, ...],
        local_hour: float,
    ) -> None:
        buf = self.__buf
        w = self._width

        # 1. Pure deep abyssal ink ground.
        buf[:, :, :] = self.__ground_arr

        # 2. Lower Ocean Field: Stacked Painter's-Algorithm Occluded Bathymetric Swell Ridges.
        self.__draw_bathymetric_ridges(palette, weights, moon_phase, tide_norm)

        # 3. Upper Instrument Band: 24-Hour Rockaway Tide Curve <-> Periodic Minimal Telemetry.
        t_alpha = self.__telemetry_alpha()
        curve_vis = _smoothstep(0.46, 0.0, t_alpha)
        text_vis = _smoothstep(0.54, 1.0, t_alpha)

        if curve_vis > 0.01:
            self.__draw_tide_band(
                tide_curve=tide_curve,
                local_hour=local_hour,
                tide_norm=tide_norm,
                alpha=curve_vis,
            )
        if text_vis > 0.01 and w >= 48:
            self.__draw_telemetry_band(
                tide_rising=tide_rising,
                alpha=text_vis,
            )

        np.clip(buf, 0.0, 255.0, out=buf)
        np.copyto(self.__frame, buf.astype(np.uint8))
        self._led_frame_player.play_frame(self.__frame)

    def __draw_bathymetric_ridges(
        self,
        palette: _Palette,
        weights: tuple[float, float, float, float],
        moon_phase: float,
        tide_norm: float,
    ) -> None:
        """Draw 6-7 (or 4 at 16h) back-to-front occluded swell ridges with 1px precision."""
        buf = self.__buf
        h = self._height
        w = self._width
        yy = self.__yy
        yy_int = self.__yy_int
        x_idx = self.__x_idx
        ground = self.__ground_arr

        w_dawn, _w_day, w_sunset, w_night = weights
        # Moon illumination gently modulates night crest silver intensity (kept always legible).
        moon_lit = 0.5 * (1.0 - math.cos(2.0 * math.pi * moon_phase))
        night_crest_boost = 1.0 - w_night * (0.14 * (1.0 - moon_lit))

        ridge_y, lift_norm, foam_clean, chop_fleck = self.__evaluate_swell_ridges(tide_norm)
        decay_rate = np.float32(0.58 / max(0.5, self.__sy))

        foam_rgb = np.asarray(palette.crest_foam, dtype=_F) * np.float32(night_crest_boost)
        shoulder_rgb = np.asarray(palette.ridge_shoulder, dtype=_F)
        # Sunset & dawn carry extra warm copper-amber shoulder reflection along rising wave walls.
        shoulder_gain = np.float32(0.42 + 0.44 * (w_sunset + 0.75 * w_dawn))

        for r in range(self.__num_ridges):
            u = float(self.__u_depth[r])
            if u <= 0.5:
                base_col_t = _blend_rgb(palette.ridge_back, palette.ridge_mid, u * 2.0)
            else:
                base_col_t = _blend_rgb(palette.ridge_mid, palette.ridge_front, (u - 0.5) * 2.0)
            base_col = np.asarray(base_col_t, dtype=_F)
            fill_top = np.asarray(_blend_rgb(palette.fill_back, palette.fill_front, u), dtype=_F)

            yf = ridge_y[r]
            yi = np.clip(np.rint(yf).astype(np.int32), 0, h - 1)

            # True painter's-algorithm dark occlusion fill beneath this ridgeline:
            # completely obscures every background ridge behind rising foreground swells.
            below = yy_int > yi[None, :]
            depth_px = np.clip(yy - yf[None, :], 0.0, 14.0)
            decay = np.exp(-depth_px * decay_rate).astype(_F)
            fill_grad = ground[None, None, :] + (fill_top - ground)[None, None, :] * decay[:, :, None]
            buf[:] = np.where(below[:, :, None], fill_grad, buf)

            # Per-column ridgeline color: depth-graduated base -> warm/luminous shoulder -> crisp foam peak.
            elev_r = lift_norm[r]
            shoulder_w = _smoothstep_arr(0.18, 0.92, elev_r) * np.float32(
                shoulder_gain * (0.28 + 0.72 * u)
            )
            line_col = (
                base_col[None, :] * (1.0 - shoulder_w[:, None])
                + shoulder_rgb[None, :] * shoulder_w[:, None]
            )

            # Combine crisp breaking peak foam + onshore choppy whitecap flecks.
            foam_w = np.clip(np.maximum(foam_clean[r], chop_fleck[r]), 0.0, 1.0)
            line_col = (
                line_col * (1.0 - foam_w[:, None])
                + foam_rgb[None, :] * foam_w[:, None]
            )

            # Crisp 1px unbroken vertical connectors on steep slopes (|Δy| > 1).
            diffs = np.abs(yi[1:] - yi[:-1])
            steep_cols = np.nonzero(diffs > 1)[0]
            if steep_cols.size > 0:
                for idx_raw in steep_cols:
                    xi = int(idx_raw) + 1
                    y_prev = int(yi[xi - 1])
                    y_curr = int(yi[xi])
                    step = 1 if y_curr > y_prev else -1
                    col_bridge = line_col[xi] * np.float32(0.70)
                    for yb in range(y_prev + step, y_curr, step):
                        if 0 <= yb < h:
                            buf[yb, xi, :] = col_bridge

            # Razor-sharp 1px ridgeline stroke.
            buf[yi, x_idx, :] = line_col

            # Subtle 1px windward crest catchlight immediately behind the very proudest breaking peak
            # on foreground ridges (offshore crispness without thickening the line elsewhere).
            if w >= 48 and r >= self.__num_ridges - 2:
                peak_xs = np.nonzero(foam_clean[r] > 0.82)[0]
                for px_raw in peak_xs:
                    px = int(px_raw)
                    py = int(yi[px]) + 1
                    if 0 <= py < h:
                        a_glint = float(foam_clean[r, px] - 0.82) * 1.4
                        a_glint = _clamp(a_glint, 0.0, 0.24)
                        buf[py, px, 0] += (foam_rgb[0] - buf[py, px, 0]) * a_glint
                        buf[py, px, 1] += (foam_rgb[1] - buf[py, px, 1]) * a_glint
                        buf[py, px, 2] += (foam_rgb[2] - buf[py, px, 2]) * a_glint

    def __blend_px(
        self,
        x_i: int,
        y_i: int,
        col: tuple[float, float, float],
        alpha: float,
    ) -> None:
        if 0 <= x_i < self._width and 0 <= y_i < self._height and alpha > 0.0:
            buf = self.__buf
            buf[y_i, x_i, 0] += (col[0] - buf[y_i, x_i, 0]) * alpha
            buf[y_i, x_i, 1] += (col[1] - buf[y_i, x_i, 1]) * alpha
            buf[y_i, x_i, 2] += (col[2] - buf[y_i, x_i, 2]) * alpha

    def __draw_tide_band(
        self,
        *,
        tide_curve: tuple[float, ...],
        local_hour: float,
        tide_norm: float,
        alpha: float,
    ) -> None:
        """Render razor-clean 1px 24-hour Rockaway tide curve with Braun amber NOW marker."""
        w = self._width
        h = self._height
        if w >= 48:
            x_left = max(1, round(2.0 * self.__sx))
            x_right = min(w - 2, round(61.0 * self.__sx))
            y_top = max(1, round(2.0 * self.__sy))
            y_bot = min(h - 1, max(y_top + 3, round(8.0 * self.__sy)))
        else:
            x_left = 1
            x_right = max(x_left + 4, w - 2)
            y_top = 1
            y_bot = min(h - 1, max(y_top + 2, 4))

        span_x = max(1, x_right - x_left)
        span_y = max(1, y_bot - y_top)
        y_mean = (y_top + y_bot) // 2

        # 1. Subtle 1px horizontal mean-tide reference hairline + gentle 6-hour tick pips.
        for xi in range(x_left, x_right + 1):
            self.__blend_px(xi, y_mean, _HAIRLINE_RGB, alpha)
        if w >= 48:
            for q in range(5):
                qx = x_left + round(span_x * (q / 4.0))
                self.__blend_px(qx, y_mean, _HAIRLINE_TICK_RGB, alpha)

        # 2. Continuous 1px 24-hour tide curve (past = dim slate-blue, upcoming = crisp cyan-silver).
        now_x = x_left + int(round((local_hour % 24.0) / 24.0 * span_x))
        now_y = max(y_top, min(y_bot, int(round(y_bot - tide_norm * span_y))))

        prev_y: int | None = None
        for xi in range(x_left, x_right + 1):
            frac = (xi - x_left) / float(span_x)
            level, _ = evaluate_tide_curve(tide_curve, frac * 24.0)
            yi = max(y_top, min(y_bot, int(round(y_bot - level * span_y))))
            col = _TIDE_PAST_RGB if xi < now_x else _TIDE_FUTURE_RGB
            if prev_y is not None and abs(yi - prev_y) > 1:
                step_dir = 1 if yi > prev_y else -1
                for fill_y in range(prev_y + step_dir, yi, step_dir):
                    self.__blend_px(xi, fill_y, col, alpha * 0.78)
            self.__blend_px(xi, yi, col, alpha)
            prev_y = yi

        # 3. Whisper-faint 1px vertical hairline drop beneath the NOW marker.
        if w >= 48 and now_y < y_bot:
            drop_span = max(1, y_bot - now_y)
            for dy_i, yi in enumerate(range(now_y + 1, y_bot + 1), start=1):
                fade_d = 1.0 - (dy_i - 1) / float(drop_span + 1)
                self.__blend_px(now_x, yi, _NOW_AMBER_RGB, alpha * 0.17 * fade_d)

        # 4. Luminous Braun amber-gold NOW dot pulsing gently right on the tide curve.
        pulse = 0.86 + 0.14 * math.sin(self.__elapsed * 3.8)
        if w >= 48:
            halo_a = alpha * 0.16 * pulse
            for hx, hy in (
                (now_x - 1, now_y),
                (now_x + 1, now_y),
                (now_x, now_y - 1),
                (now_x, now_y + 1),
            ):
                if y_top - 1 <= hy <= y_bot + 1:
                    self.__blend_px(hx, hy, _NOW_AMBER_RGB, halo_a)
        self.__blend_px(now_x, now_y, _NOW_AMBER_RGB, alpha * min(1.0, 0.98 * pulse))

    def __draw_glyph_alpha(
        self,
        char: str,
        x: int,
        y: int,
        col: tuple[float, float, float],
        alpha: float,
    ) -> int:
        """Render a single FONT_3X5 glyph with alpha blending; return horizontal advance."""
        if char == " ":
            return 3
        glyph_key = char if char in FONT_3X5 else char.upper()
        pattern = FONT_3X5.get(glyph_key)
        if pattern is None:
            return 4

        # Tight kerning for '.' so decimal numerals read crisply on 64px width.
        if char == ".":
            self.__blend_px(x, y + 4, col, alpha)
            return 2

        # Optically center tide chevrons within the 5px cap height.
        y_off = 1 if char == "^" else (-1 if char == "v" else 0)
        for dy, row in enumerate(pattern):
            for dx, pixel in enumerate(row):
                if pixel:
                    self.__blend_px(x + dx, y + dy + y_off, col, alpha)
        return 4

    def __draw_telemetry_band(
        self,
        *,
        tide_rising: bool,
        alpha: float,
    ) -> None:
        """Render ultra-minimal Rockaway buoy readout centered cleanly in the upper band."""
        h_val = f"{self.__wave_ft:.1f}"
        p_val = f"{int(round(self.__period_s))}"
        chev = "^" if tide_rising else "v"

        _offshore, _onshore, quality = self.__wind_factors()
        if quality == "offshore":
            dot_col = _WIND_OFFSHORE_RGB
        elif quality == "cross":
            dot_col = _WIND_CROSS_RGB
        else:
            dot_col = _WIND_ONSHORE_RGB

        segments: list[tuple[str, tuple[float, float, float]]] = [
            (h_val, _TEXT_HEIGHT_RGB),
            ("FT", _TEXT_HEIGHT_UNIT_RGB),
            (" ", _TEXT_HEIGHT_RGB),
            (p_val, _TEXT_PERIOD_RGB),
            ("S", _TEXT_PERIOD_UNIT_RGB),
            (" ", _TEXT_HEIGHT_RGB),
            (chev, _TEXT_TIDE_RGB),
        ]

        # Measure exact pixel width (text tokens + 3px gap + 2x2 wind quality dot).
        text_w = 0
        for seg_text, _col in segments:
            for ch in seg_text:
                text_w += _measure_glyph_advance(ch)
        text_w = max(0, text_w - 1)  # trim trailing 1px glyph gap
        dot_gap = 3
        dot_size = 2
        total_w = text_w + dot_gap + dot_size

        x_cursor = max(1, (self._width - total_w) // 2)
        y_top = max(1, round(2.0 * self.__sy))

        for seg_text, seg_col in segments:
            for ch in seg_text:
                x_cursor += self.__draw_glyph_alpha(ch, x_cursor, y_top, seg_col, alpha)

        # Crisp 2x2 wind quality jewel dot (emerald=offshore, amber=cross, muted red=onshore).
        dot_x = x_cursor - 1 + dot_gap
        dot_y = y_top + 1
        for dy in range(dot_size):
            for dx in range(dot_size):
                self.__blend_px(dot_x + dx, dot_y + dy, dot_col, alpha)
