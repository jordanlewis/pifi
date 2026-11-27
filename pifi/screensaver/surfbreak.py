"""Live Rockaway Beach ocean swell, breaking waves, and tide cycle screensaver."""

from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests
from numpy.typing import NDArray

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver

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
    """Crisp 4-6 color linocut coastal palette (RGB 0..255 float32)."""

    sky_top: tuple[float, float, float]
    sky_mid: tuple[float, float, float]
    sky_horizon: tuple[float, float, float]
    celestial: tuple[float, float, float]
    celestial_halo: tuple[float, float, float]
    cloud_top: tuple[float, float, float]
    cloud_bottom: tuple[float, float, float]
    ocean_far: tuple[float, float, float]
    ocean_mid: tuple[float, float, float]
    deep_trough: tuple[float, float, float]
    wave_body: tuple[float, float, float]
    wave_face: tuple[float, float, float]
    wave_crest_glow: tuple[float, float, float]
    foam_lip: tuple[float, float, float]
    foam_wash: tuple[float, float, float]
    sand_dry: tuple[float, float, float]
    sand_wet: tuple[float, float, float]
    jetty_dark: tuple[float, float, float]
    jetty_rim: tuple[float, float, float]
    glitter: tuple[float, float, float]
    board_color: tuple[float, float, float]
    wetsuit_color: tuple[float, float, float]
    tide_curve_color: tuple[float, float, float]


_PALETTE_DAWN = _Palette(
    sky_top=(18.0, 15.0, 48.0),
    sky_mid=(66.0, 34.0, 78.0),
    sky_horizon=(218.0, 112.0, 88.0),
    celestial=(255.0, 214.0, 138.0),
    celestial_halo=(238.0, 122.0, 86.0),
    cloud_top=(134.0, 78.0, 104.0),
    cloud_bottom=(214.0, 122.0, 94.0),
    ocean_far=(14.0, 24.0, 50.0),
    ocean_mid=(16.0, 38.0, 66.0),
    deep_trough=(10.0, 24.0, 48.0),
    wave_body=(22.0, 64.0, 88.0),
    wave_face=(38.0, 162.0, 144.0),
    wave_crest_glow=(136.0, 198.0, 166.0),
    foam_lip=(252.0, 240.0, 222.0),
    foam_wash=(182.0, 196.0, 200.0),
    sand_dry=(156.0, 110.0, 72.0),
    sand_wet=(96.0, 68.0, 54.0),
    jetty_dark=(24.0, 18.0, 24.0),
    jetty_rim=(126.0, 74.0, 64.0),
    glitter=(248.0, 172.0, 112.0),
    board_color=(248.0, 82.0, 48.0),
    wetsuit_color=(16.0, 18.0, 28.0),
    tide_curve_color=(216.0, 236.0, 228.0),
)

_PALETTE_DAY = _Palette(
    sky_top=(24.0, 54.0, 92.0),
    sky_mid=(48.0, 90.0, 128.0),
    sky_horizon=(132.0, 164.0, 174.0),
    celestial=(255.0, 238.0, 174.0),
    celestial_halo=(182.0, 198.0, 182.0),
    cloud_top=(190.0, 206.0, 212.0),
    cloud_bottom=(112.0, 140.0, 158.0),
    ocean_far=(14.0, 36.0, 68.0),
    ocean_mid=(18.0, 52.0, 84.0),
    deep_trough=(10.0, 30.0, 58.0),
    wave_body=(24.0, 78.0, 106.0),
    wave_face=(34.0, 168.0, 150.0),
    wave_crest_glow=(118.0, 214.0, 192.0),
    foam_lip=(250.0, 252.0, 246.0),
    foam_wash=(162.0, 208.0, 210.0),
    sand_dry=(192.0, 148.0, 86.0),
    sand_wet=(124.0, 92.0, 60.0),
    jetty_dark=(30.0, 24.0, 22.0),
    jetty_rim=(88.0, 72.0, 56.0),
    glitter=(234.0, 240.0, 220.0),
    board_color=(248.0, 74.0, 44.0),
    wetsuit_color=(16.0, 20.0, 30.0),
    tide_curve_color=(250.0, 242.0, 198.0),
)

_PALETTE_SUNSET = _Palette(
    sky_top=(18.0, 14.0, 46.0),
    sky_mid=(96.0, 28.0, 66.0),
    sky_horizon=(232.0, 94.0, 44.0),
    celestial=(255.0, 224.0, 118.0),
    celestial_halo=(248.0, 130.0, 46.0),
    cloud_top=(114.0, 44.0, 68.0),
    cloud_bottom=(238.0, 120.0, 54.0),
    ocean_far=(18.0, 16.0, 42.0),
    ocean_mid=(22.0, 34.0, 58.0),
    deep_trough=(10.0, 18.0, 40.0),
    wave_body=(26.0, 54.0, 74.0),
    wave_face=(46.0, 134.0, 116.0),
    wave_crest_glow=(188.0, 146.0, 82.0),
    foam_lip=(255.0, 230.0, 184.0),
    foam_wash=(204.0, 142.0, 102.0),
    sand_dry=(144.0, 88.0, 52.0),
    sand_wet=(88.0, 54.0, 42.0),
    jetty_dark=(18.0, 13.0, 22.0),
    jetty_rim=(176.0, 90.0, 48.0),
    glitter=(255.0, 194.0, 78.0),
    board_color=(254.0, 214.0, 64.0),
    wetsuit_color=(16.0, 14.0, 24.0),
    tide_curve_color=(248.0, 218.0, 154.0),
)

_PALETTE_NIGHT = _Palette(
    sky_top=(5.0, 8.0, 22.0),
    sky_mid=(10.0, 16.0, 38.0),
    sky_horizon=(24.0, 38.0, 66.0),
    celestial=(242.0, 248.0, 255.0),
    celestial_halo=(58.0, 82.0, 122.0),
    cloud_top=(20.0, 30.0, 52.0),
    cloud_bottom=(14.0, 22.0, 40.0),
    ocean_far=(7.0, 14.0, 32.0),
    ocean_mid=(10.0, 24.0, 46.0),
    deep_trough=(5.0, 12.0, 26.0),
    wave_body=(16.0, 44.0, 66.0),
    wave_face=(38.0, 126.0, 134.0),
    wave_crest_glow=(124.0, 188.0, 202.0),
    foam_lip=(232.0, 244.0, 255.0),
    foam_wash=(114.0, 152.0, 176.0),
    sand_dry=(68.0, 64.0, 74.0),
    sand_wet=(40.0, 42.0, 56.0),
    jetty_dark=(12.0, 14.0, 22.0),
    jetty_rim=(76.0, 94.0, 120.0),
    glitter=(212.0, 232.0, 252.0),
    board_color=(248.0, 94.0, 62.0),
    wetsuit_color=(12.0, 14.0, 24.0),
    tide_curve_color=(170.0, 232.0, 244.0),
)


@dataclass
class _Wave:
    """Single breaking wave marching from open Atlantic toward the Rockaway sandbar."""

    x: float
    amp_scale: float
    is_set_wave: bool
    curl: float = 0.0
    wash_triggered: bool = False
    phase_seed: float = 0.0


@dataclass
class _Spray:
    """1px wind-driven lip spray or surfboard tail spray droplet."""

    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float


@dataclass
class _Cloud:
    """Graphic flat-bottom coastal cloud."""

    x: float
    y: float
    width: float
    height: float
    speed: float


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
        sky_top=mix("sky_top"),
        sky_mid=mix("sky_mid"),
        sky_horizon=mix("sky_horizon"),
        celestial=mix("celestial"),
        celestial_halo=mix("celestial_halo"),
        cloud_top=mix("cloud_top"),
        cloud_bottom=mix("cloud_bottom"),
        ocean_far=mix("ocean_far"),
        ocean_mid=mix("ocean_mid"),
        deep_trough=mix("deep_trough"),
        wave_body=mix("wave_body"),
        wave_face=mix("wave_face"),
        wave_crest_glow=mix("wave_crest_glow"),
        foam_lip=mix("foam_lip"),
        foam_wash=mix("foam_wash"),
        sand_dry=mix("sand_dry"),
        sand_wet=mix("sand_wet"),
        jetty_dark=mix("jetty_dark"),
        jetty_rim=mix("jetty_rim"),
        glitter=mix("glitter"),
        board_color=mix("board_color"),
        wetsuit_color=mix("wetsuit_color"),
        tide_curve_color=mix("tide_curve_color"),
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


class SurfBreak(Screensaver):
    """Live Rockaway Beach ocean swell, breaking waves, and tide cycle."""

    __TIDE_OVERLAY_PERIOD = 28.0
    __TIDE_OVERLAY_DURATION = 5.5
    __TIDE_OVERLAY_FADE = 0.8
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
        self.__ys: NDArray[np.float32] = np.arange(self._height, dtype=_F)
        self.__yy: NDArray[np.float32] = self.__ys[:, None]

        # Scale factors relative to native 64x32 canvas.
        self.__sx: float = self._width / 64.0
        self.__sy: float = self._height / 32.0
        self.__y_horizon: int = max(4, min(self._height - 8, round(13.0 * self.__sy)))

        # Precompute normalized x grid for tide-responsive sloped Rockaway sandbar.
        # At low tide the warm ochre beach extends gently out to x ~ 21 (hitting bottom cleanly);
        # at high tide rising water narrows it smoothly back toward x ~ 6 with zero vertical cliff!
        self.__y_sand: NDArray[np.float32] = self.__compute_sand_profile(0.35)

        # Weathered Rockaway wooden jetty pilings: list of (x_int, y_top_float, width_px).
        self.__pilings: list[tuple[int, float, int]] = self.__build_jetty_geometry()
        self.__jetty_beam_y: int = round(14.5 * self.__sy)
        self.__jetty_beam_end_x: int = max(3, round(11.0 * self.__sx))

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

        # Simulation state.
        self.__rng = random.Random(44065)
        self.__elapsed: float = 0.0
        self.__wave_counter: int = 0
        self.__waves: list[_Wave] = []
        self.__spray: list[_Spray] = []
        self.__clouds: list[_Cloud] = []
        self.__stars: list[tuple[int, int, float, float, float]] = []

        # Swash / wet-sand state.
        self.__swash_x: float = 20.0 * self.__sx
        self.__swash_vel: float = 0.0
        self.__wet_sand_x: float = 18.0 * self.__sx
        self.__swash_foam: float = 0.55

        # Surfer state machine: 'waiting', 'paddling', 'riding', 'paddle_out'.
        self.__surfer_state: str = "waiting"
        self.__surfer_x: float = 46.0 * self.__sx
        self.__surfer_y: float = 22.0 * self.__sy
        self.__surfer_ride_wave: _Wave | None = None
        self.__surfer_ride_offset: float = 3.6 * self.__sx
        self.__surfer_cooldown: float = 0.0

        # Optional deterministic overrides (used for verification / previews).
        self.__override_solar_elev: float | None = None
        self.__override_is_morning: bool | None = None
        self.__override_moon_phase: float | None = None
        self.__override_tide_norm: float | None = None
        self.__override_tide_rising: bool | None = None
        self.__override_local_hour: float | None = None
        self.__override_tide_overlay_alpha: float | None = None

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

        self.__override_tide_norm = (
            _clamp(tide_norm, 0.0, 1.0) if tide_norm is not None else self.__override_tide_norm
        )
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
        self.__override_tide_overlay_alpha = tide_overlay_alpha

    def __build_jetty_geometry(self) -> list[tuple[int, float, int]]:
        """Build classic stepped Rockaway Beach timber jetty pilings on the left shore."""
        if self._width >= 48:
            spec = [
                (2, 11.4, 1),
                (5, 12.6, 1),
                (8, 14.0, 1),
                (11, 15.6, 1),
                (14, 17.5, 1),
            ]
        else:
            spec = [
                (1, 11.8, 1),
                (3, 13.5, 1),
                (5, 15.6, 1),
                (7, 17.5, 1),
            ]
        pilings: list[tuple[int, float, int]] = []
        for x_base, y_top_64, w_px in spec:
            x_pos = int(round(x_base * self.__sx)) if self._width >= 48 else x_base
            x_pos = max(0, min(self._width - 1, x_pos))
            pilings.append((x_pos, y_top_64 * self.__sy, w_px))
        return pilings

    def _setup(self) -> None:
        self.__stop_event = threading.Event()
        self.__elapsed = 0.0
        self.__wave_counter = 0
        self.__waves.clear()
        self.__spray.clear()

        # Seed stars in the upper sky (clean spacing).
        self.__stars = []
        star_positions_64 = [
            (6, 2), (14, 4), (21, 1), (28, 5), (34, 2),
            (40, 6), (52, 2), (58, 4), (61, 1), (11, 7),
        ]
        for sx64, sy64 in star_positions_64:
            sx = max(0, min(self._width - 1, round(sx64 * self.__sx)))
            sy = max(0, min(max(0, self.__y_horizon - 2), round(sy64 * self.__sy)))
            phase = self.__rng.uniform(0.0, 2.0 * math.pi)
            speed = self.__rng.uniform(1.1, 2.6)
            warmth = self.__rng.uniform(0.0, 1.0)
            self.__stars.append((sx, sy, phase, speed, warmth))

        # Two crisp flat-bottomed graphic coastal clouds.
        self.__clouds = [
            _Cloud(
                x=14.0 * self.__sx,
                y=3.0 * self.__sy,
                width=max(5.0, 11.0 * self.__sx),
                height=max(2.0, 3.0 * self.__sy),
                speed=0.55 * self.__sx,
            ),
            _Cloud(
                x=48.0 * self.__sx,
                y=5.0 * self.__sy,
                width=max(4.0, 9.0 * self.__sx),
                height=max(2.0, 2.5 * self.__sy),
                speed=0.38 * self.__sx,
            ),
        ]

        # Seed initial rolling wave train so frame 0 is immediately kinetic.
        spacing = self.__wave_spacing_px()
        x_pos = 27.0 * self.__sx
        idx = 0
        while x_pos < self._width + 10.0 * self.__sx:
            is_set = (idx % 3) == 0
            amp_scale = 1.14 if is_set else self.__rng.uniform(0.84, 1.02)
            wave = _Wave(
                x=x_pos,
                amp_scale=amp_scale,
                is_set_wave=is_set,
                curl=0.72 if x_pos < 36.0 * self.__sx else 0.0,
                phase_seed=self.__rng.uniform(0.0, 6.28),
            )
            self.__waves.append(wave)
            x_pos += spacing * self.__rng.uniform(0.90, 1.10)
            idx += 1

        self.__surfer_state = "waiting"
        self.__surfer_x = 46.0 * self.__sx
        self.__surfer_y = 21.0 * self.__sy
        self.__surfer_ride_wave = None
        self.__surfer_cooldown = 0.0
        self.__swash_x = 18.0 * self.__sx
        self.__wet_sand_x = 16.0 * self.__sx
        self.__swash_foam = 0.55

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

    def __wave_spacing_px(self) -> float:
        """Horizontal wavelength spacing in pixels driven by swell period."""
        # Long 13-16s groundswell -> spacious ~28px sets; short 5-6s windswell -> choppy ~10px.
        period_norm = _clamp((self.__period_s - 4.5) / 10.5, 0.0, 1.0)
        return (9.5 + 18.5 * period_norm) * self.__sx

    def __wave_speed_px(self) -> float:
        """Shoreward wave speed in pixels/sec (faster for longer period)."""
        period_norm = _clamp((self.__period_s - 4.5) / 10.5, 0.0, 1.0)
        return (7.6 + 5.8 * period_norm) * self.__sx

    def __wave_base_amp_px(self) -> float:
        """Wave crest amplitude in pixels driven by live wave height (ft)."""
        # 1.5ft -> ~2.0px knee-high; 4.2ft -> ~5.0px chest-high; 7.5ft+ -> ~7.8px overhead!
        h_norm = _clamp((self.__wave_ft - 1.0) / 7.0, 0.0, 1.15)
        return (2.0 + 5.6 * (h_norm ** 0.85)) * self.__sy

    def __wind_factors(self) -> tuple[float, float]:
        """Return ``(offshore_strength, onshore_strength)`` each in ``[0, 1]``."""
        diff = abs(((self.__wind_dir - self.__offshore_wind_deg + 180.0) % 360.0) - 180.0)
        wind_scale = _clamp(self.__wind_kts / 11.0, 0.25, 1.0)
        if diff < 70.0:
            offshore = (1.0 - diff / 70.0) * wind_scale
            return offshore, 0.0
        if diff > 110.0:
            onshore = ((diff - 110.0) / 70.0) * wind_scale
            return 0.0, onshore
        return 0.0, 0.25 * wind_scale

    def __get_sky_and_tide_state(
        self,
    ) -> tuple[
        tuple[float, float, float, float],
        float,
        float,
        float,
        bool,
        tuple[float, ...],
        float,
    ]:
        """Compute current sky weights, solar elev, moon phase, tide norm/rising, curve, hour."""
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

        return weights, elev_deg, moon_phase, tide_norm, tide_rising, tide_curve, local_hour

    def __tide_overlay_alpha(self) -> float:
        """Compute smooth fade alpha for the periodic 24h sky tide curve overlay."""
        if self.__override_tide_overlay_alpha is not None:
            return _clamp(self.__override_tide_overlay_alpha, 0.0, 1.0)
        phase = (self.__elapsed + 5.5) % self.__TIDE_OVERLAY_PERIOD
        show_start = self.__TIDE_OVERLAY_PERIOD - self.__TIDE_OVERLAY_DURATION
        if phase < show_start:
            return 0.0
        local_t = phase - show_start
        fade = self.__TIDE_OVERLAY_FADE
        if local_t < fade:
            return _smoothstep(0.0, fade, local_t)
        if local_t > self.__TIDE_OVERLAY_DURATION - fade:
            return _smoothstep(
                self.__TIDE_OVERLAY_DURATION,
                self.__TIDE_OVERLAY_DURATION - fade,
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

        ease = min(1.0, dt * 0.6)
        self.__wave_ft += (target_h - self.__wave_ft) * ease
        self.__period_s += (target_p - self.__period_s) * ease
        self.__wind_kts += (target_wk - self.__wind_kts) * ease
        ang_delta = ((target_wd - self.__wind_dir + 180.0) % 360.0) - 180.0
        self.__wind_dir = (self.__wind_dir + ang_delta * ease) % 360.0

        weights, elev_deg, moon_phase, tide_norm, tide_rising, tide_curve, local_hour = (
            self.__get_sky_and_tide_state()
        )
        palette = _blend_palettes(weights)

        self.__y_sand = self.__compute_sand_profile(tide_norm)
        self.__update_simulation(dt, tide_norm)
        self.__render(
            palette=palette,
            weights=weights,
            elev_deg=elev_deg,
            moon_phase=moon_phase,
            tide_norm=tide_norm,
            tide_rising=tide_rising,
            tide_curve=tide_curve,
            local_hour=local_hour,
        )

    def __shore_rest_water_y(self, tide_norm: float) -> float:
        """Baseline resting water level (y increases downward; high tide = smaller y)."""
        return (24.6 - 5.2 * tide_norm) * self.__sy

    def __break_zone_x(self, tide_norm: float) -> tuple[float, float]:
        """Return ``(x_shoal, x_break)`` shifting slightly shoreward at higher tide."""
        shift = 4.5 * tide_norm * self.__sx
        return 45.0 * self.__sx - shift, 28.0 * self.__sx - shift

    def __update_simulation(self, dt: float, tide_norm: float) -> None:
        # 1. Drift clouds gently across the sky.
        for cloud in self.__clouds:
            cloud.x += cloud.speed * dt
            if cloud.x - cloud.width > self._width + 4.0 * self.__sx:
                cloud.x = -cloud.width - 2.0 * self.__sx

        # 2. Spawn and advance wave trains.
        speed = self.__wave_speed_px()
        spacing = self.__wave_spacing_px()
        base_amp = self.__wave_base_amp_px()
        x_shoal, x_break = self.__break_zone_x(tide_norm)
        offshore, _onshore = self.__wind_factors()
        y_rest = self.__shore_rest_water_y(tide_norm)

        rightmost_x = max((w.x for w in self.__waves), default=0.0)
        spawn_x = self._width + 9.0 * self.__sx
        if rightmost_x < spawn_x - spacing * self.__rng.uniform(0.92, 1.08):
            self.__wave_counter += 1
            is_set = (self.__wave_counter % 3 == 0) if self.__period_s >= 8.0 else False
            amp_scale = (
                self.__rng.uniform(1.08, 1.22)
                if is_set
                else self.__rng.uniform(0.76, 1.02)
            )
            self.__waves.append(
                _Wave(
                    x=spawn_x,
                    amp_scale=amp_scale,
                    is_set_wave=is_set,
                    phase_seed=self.__rng.uniform(0.0, 6.28),
                )
            )

        alive_waves: list[_Wave] = []
        min_x = 6.0 * self.__sx - 4.0 * tide_norm * self.__sx
        for wave in self.__waves:
            shoal_factor = 0.78 if wave.x < x_break else 1.0
            wave.x -= speed * shoal_factor * dt

            # Broad, lively curling window so barrels peel smoothly across the shoaling zone.
            peak_x = x_break + 5.0 * self.__sx
            end_x = x_break - 9.0 * self.__sx
            if end_x <= wave.x <= x_shoal:
                if wave.x >= peak_x:
                    wave.curl = _smoothstep(x_shoal, peak_x, wave.x)
                else:
                    wave.curl = _smoothstep(end_x, peak_x, wave.x)
            else:
                wave.curl = 0.0

            if not wave.wash_triggered and wave.x < x_break - 3.0 * self.__sx:
                wave.wash_triggered = True
                surge_strength = (12.0 + 1.45 * self.__wave_ft * wave.amp_scale) * self.__sx
                self.__swash_vel = min(self.__swash_vel, -surge_strength)
                self.__swash_foam = min(1.0, self.__swash_foam + 0.68)

            # Emit crisp 1px offshore wind spray plumes feathering backward (rightward) off curling lip!
            if (
                wave.curl > 0.25
                and offshore > 0.14
                and len(self.__spray) < 32
                and self.__rng.random() < (0.58 + 0.42 * offshore) * wave.curl
            ):
                amp = base_amp * wave.amp_scale * (1.0 + 0.28 * wave.curl)
                lip_y = y_rest - amp
                if 2.0 <= wave.x < self._width - 2.0:
                    self.__spray.append(
                        _Spray(
                            x=wave.x + self.__rng.uniform(-0.4, 0.9) * self.__sx,
                            y=lip_y + self.__rng.uniform(-0.6, 0.2) * self.__sy,
                            vx=(6.5 + 10.5 * offshore + self.__rng.uniform(0.0, 3.5)) * self.__sx,
                            vy=-(2.4 + 3.2 * offshore + self.__rng.uniform(0.0, 1.5)) * self.__sy,
                            life=0.0,
                            max_life=self.__rng.uniform(0.40, 0.85),
                        )
                    )

            if wave.x > min_x:
                alive_waves.append(wave)
        self.__waves = alive_waves

        # 3. Update swash wash running up and draining back down the sloped sandbar.
        shoreline_x = self.__waterline_x(tide_norm)
        target_rest_swash = shoreline_x + 2.0 * self.__sx
        self.__swash_vel += 14.0 * self.__sx * dt
        self.__swash_x += self.__swash_vel * dt
        upper_limit = max(1.0 * self.__sx, shoreline_x - (7.5 + 0.7 * self.__wave_ft) * self.__sx)
        if self.__swash_x < upper_limit:
            self.__swash_x = upper_limit
            self.__swash_vel = max(0.0, self.__swash_vel * -0.15)
        if self.__swash_x > target_rest_swash:
            self.__swash_x = target_rest_swash
            self.__swash_vel = 0.0

        if self.__swash_x < self.__wet_sand_x:
            self.__wet_sand_x = self.__swash_x
        else:
            self.__wet_sand_x += (self.__swash_x - self.__wet_sand_x) * min(1.0, dt * 0.35)
        self.__swash_foam = max(0.20, self.__swash_foam - dt * 0.22)

        # 4. Update spray particles.
        alive_spray: list[_Spray] = []
        for sp in self.__spray:
            sp.life += dt
            if sp.life < sp.max_life:
                sp.x += sp.vx * dt
                sp.y += sp.vy * dt
                sp.vy += 5.4 * self.__sy * dt
                sp.vx *= max(0.0, 1.0 - 0.8 * dt)
                if 0.0 <= sp.x < self._width and 0.0 <= sp.y < self._height:
                    alive_spray.append(sp)
        self.__spray = alive_spray

        # 5. Update pixel surfer state machine.
        self.__update_surfer(dt, tide_norm, base_amp, x_break)

    def __compute_sand_profile(self, tide_norm: float) -> NDArray[np.float32]:
        """Compute smooth diagonal sandbar slope y_sand[x] for current tide level.

        Low tide exposes a wide gentle golden ochre beach (x = 0..21 at 64w).
        High tide floods most of the beach, narrowing the exposed wedge to x = 0..6
        while always sloping cleanly down to the bottom edge without a vertical cliff.
        """
        beach_width = max(3.5, (21.5 - 14.8 * tide_norm) * self.__sx)
        y_left = (19.0 + 3.4 * tide_norm) * self.__sy
        rise = float(self._height) + 0.5 * self.__sy - y_left
        u = np.clip(self.__xs / beach_width, 0.0, 2.0)
        return (y_left + rise * np.power(u, 1.12)).astype(_F)

    def __waterline_x(self, tide_norm: float) -> float:
        """Approximate x-coordinate where resting ocean surface meets the sandbar."""
        # Mid-slope shoreline x where swash laps up and down the sandbar.
        return max(2.0 * self.__sx, (16.5 - 11.5 * tide_norm) * self.__sx)

    def __update_surfer(
        self,
        dt: float,
        tide_norm: float,
        base_amp: float,
        x_break: float,
    ) -> None:
        lineup_x = (46.0 - 3.0 * tide_norm) * self.__sx
        self.__surfer_cooldown = max(0.0, self.__surfer_cooldown - dt)

        if self.__surfer_state == "waiting":
            target_x = lineup_x + 2.0 * self.__sx * math.sin(self.__elapsed * 0.35)
            self.__surfer_x += (target_x - self.__surfer_x) * min(1.0, dt * 1.4)

            if self.__surfer_cooldown <= 0.0:
                for wave in self.__waves:
                    dx = wave.x - self.__surfer_x
                    is_rideable = (wave.is_set_wave or wave.amp_scale >= 0.92) and (
                        base_amp * wave.amp_scale >= 2.2 * self.__sy
                    )
                    if is_rideable and 2.5 * self.__sx <= dx <= 11.5 * self.__sx:
                        self.__surfer_ride_wave = wave
                        self.__surfer_state = "paddling"
                        break

        elif self.__surfer_state == "paddling":
            wave = self.__surfer_ride_wave
            if wave is None or wave not in self.__waves or wave.x < x_break - 2.0 * self.__sx:
                self.__surfer_state = "paddle_out"
                self.__surfer_ride_wave = None
            else:
                self.__surfer_x -= 6.2 * self.__sx * dt
                if wave.x - self.__surfer_x <= 4.2 * self.__sx:
                    self.__surfer_state = "riding"
                    self.__surfer_ride_offset = 4.0 * self.__sx

        elif self.__surfer_state == "riding":
            wave = self.__surfer_ride_wave
            kickout_x = max(
                18.5 * self.__sx - 3.0 * tide_norm * self.__sx,
                x_break - 8.0 * self.__sx,
            )
            if wave is None or wave not in self.__waves or self.__surfer_x <= kickout_x:
                self.__surfer_state = "paddle_out"
                self.__surfer_ride_wave = None
                self.__surfer_cooldown = 2.2
            else:
                # Trim cleanly on the open emerald face ahead of the curling white lip!
                carve = 0.75 * self.__sx * math.sin(self.__elapsed * 3.6)
                target_x = wave.x - self.__surfer_ride_offset + carve
                self.__surfer_x += (target_x - self.__surfer_x) * min(1.0, dt * 10.0)
                if len(self.__spray) < 32 and self.__rng.random() < 0.35:
                    self.__spray.append(
                        _Spray(
                            x=self.__surfer_x + 1.5 * self.__sx,
                            y=self.__surfer_y,
                            vx=3.4 * self.__sx,
                            vy=-1.9 * self.__sy,
                            life=0.0,
                            max_life=0.28,
                        )
                    )

        else:  # paddle_out
            self.__surfer_x += 5.4 * self.__sx * dt
            if self.__surfer_x >= lineup_x - 1.0 * self.__sx:
                self.__surfer_state = "waiting"

    def __evaluate_wave_surface(
        self,
        tide_norm: float,
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        """Vectorized 1D evaluation of foreground ocean surface across all columns."""
        xs = self.__xs
        y_rest = self.__shore_rest_water_y(tide_norm)
        base_amp = self.__wave_base_amp_px()
        period_norm = _clamp((self.__period_s - 4.5) / 10.5, 0.0, 1.0)
        _offshore, onshore = self.__wind_factors()

        t = self.__elapsed
        # Choppy multi-frequency ripples when wind is onshore or short-period.
        y_disp = (
            0.32 * self.__sy * np.sin(xs * (0.20 / self.__sx) + t * 1.45)
            + (0.16 + 0.85 * onshore)
            * self.__sy
            * np.sin(xs * (0.85 / self.__sx) + t * 5.2)
            + (0.42 * onshore)
            * self.__sy
            * np.cos(xs * (1.35 / self.__sx) - t * 3.9)
        ).astype(_F)

        face_intensity = np.zeros(self._width, dtype=_F)
        barrel_intensity = np.zeros(self._width, dtype=_F)
        crest_glow = np.zeros(self._width, dtype=_F)

        x_shoal, x_break = self.__break_zone_x(tide_norm)

        for wave in self.__waves:
            dx = xs - wave.x
            shoal_boost = 1.0 + 0.30 * wave.curl
            decay = (
                _smoothstep(x_break - 12.0 * self.__sx, x_break - 2.0 * self.__sx, wave.x)
                if wave.x < x_break - 2.0 * self.__sx
                else 1.0
            )
            amp = base_amp * wave.amp_scale * shoal_boost * (0.35 + 0.65 * decay)

            w_front = (4.8 - 1.9 * wave.curl) * (0.76 + 0.34 * period_norm) * self.__sx
            w_back = (5.0 + 3.8 * period_norm) * self.__sx
            w_front = max(1.3, w_front)
            w_back = max(2.0, w_back)

            front_side = dx < 0.0
            norm_front = np.abs(dx) / w_front
            norm_back = dx / w_back

            profile = np.where(
                front_side,
                np.exp(-np.power(norm_front, 1.6)),
                np.exp(-norm_back * norm_back),
            ).astype(_F)

            trough_center = -w_front * 1.65
            trough_dip = (
                0.24
                * amp
                * (0.4 + 0.6 * wave.curl)
                * np.exp(-np.square((dx - trough_center) / max(1.5, 2.5 * self.__sx)))
            ).astype(_F)

            y_disp = y_disp - (amp * profile - trough_dip)

            # Broad, luminous emerald-teal backlit wave wall on shoaling/breaking front face!
            shoal_env = _smoothstep(x_shoal + 10.0 * self.__sx, x_break + 6.0 * self.__sx, wave.x)
            face_strength = float(
                shoal_env * decay * _clamp(amp / max(1.0, 2.8 * self.__sy), 0.45, 1.0)
            )
            if face_strength > 0.05:
                in_face = (dx <= 1.2 * self.__sx) & (dx >= -w_front * 1.65)
                local_face = np.where(
                    in_face,
                    face_strength * np.clip(profile * 1.45, 0.0, 1.0),
                    0.0,
                ).astype(_F)
                face_intensity = np.maximum(face_intensity, local_face)

                local_glow = np.where(
                    (dx <= 1.4 * self.__sx) & (dx >= -w_front * 0.95),
                    face_strength * np.power(np.clip(profile, 0.0, 1.0), 1.8),
                    0.0,
                ).astype(_F)
                crest_glow = np.maximum(crest_glow, local_glow)

            # Hollow dark barrel pocket tucked cleanly right beneath curling lip!
            if wave.curl > 0.30 and self.__period_s >= 8.2 and amp >= 3.0 * self.__sy:
                pocket = np.where(
                    (dx >= -2.8 * self.__sx) & (dx <= -0.3 * self.__sx),
                    wave.curl,
                    0.0,
                ).astype(_F)
                barrel_intensity = np.maximum(barrel_intensity, pocket)

        y_surf = np.clip(y_rest + y_disp, float(self.__y_horizon) + 0.4, float(self._height) - 1.5)
        return y_surf.astype(_F), face_intensity, barrel_intensity, crest_glow

    def __render(
        self,
        *,
        palette: _Palette,
        weights: tuple[float, float, float, float],
        elev_deg: float,
        moon_phase: float,
        tide_norm: float,
        tide_rising: bool,
        tide_curve: tuple[float, ...],
        local_hour: float,
    ) -> None:
        buf = self.__buf
        h = self._height
        w = self._width
        yh = self.__y_horizon
        w_dawn, w_day, w_sunset, w_night = weights
        overlay_alpha = self.__tide_overlay_alpha()

        # ------------------------------------------------------------------
        # 1. Graphic Banded Coastal Sky (y = 0 .. yh - 1)
        # ------------------------------------------------------------------
        sky_ys = self.__ys[:yh]
        u_sky = sky_ys / max(1.0, float(yh - 1))
        top_c = np.asarray(palette.sky_top, dtype=_F)
        mid_c = np.asarray(palette.sky_mid, dtype=_F)
        hor_c = np.asarray(palette.sky_horizon, dtype=_F)

        t_low = np.clip(u_sky / 0.58, 0.0, 1.0)[:, None]
        t_high = np.clip((u_sky - 0.52) / 0.48, 0.0, 1.0)[:, None]
        t_high = t_high * t_high * (3.0 - 2.0 * t_high)
        sky_rows = top_c * (1.0 - t_low) + mid_c * t_low
        sky_rows = sky_rows * (1.0 - t_high) + hor_c * t_high
        buf[:yh, :, :] = sky_rows[:, None, :]

        # Subtle stars at night/twilight.
        if w_night > 0.12:
            t_now = self.__elapsed
            star_dim = 1.0 - 0.35 * overlay_alpha
            for sx, sy, phase, speed, warmth in self.__stars:
                twinkle = 0.48 + 0.52 * math.sin(t_now * speed + phase)
                alpha = w_night * twinkle * 0.92 * star_dim
                star_col = (
                    (228.0, 224.0, 206.0) if warmth > 0.6 else (180.0, 208.0, 244.0)
                )
                buf[sy, sx, 0] += (star_col[0] - buf[sy, sx, 0]) * alpha
                buf[sy, sx, 1] += (star_col[1] - buf[sy, sx, 1]) * alpha
                buf[sy, sx, 2] += (star_col[2] - buf[sy, sx, 2]) * alpha

        # Celestial body over the open ocean right half so glitter reflects down the waves.
        cel_vis = 1.0 - 0.45 * overlay_alpha
        if w_night >= 0.55:
            cel_x = 46.0 * self.__sx
            cel_y = max(2.2, 4.2 * self.__sy)
            self.__draw_moon(cel_x, cel_y, moon_phase, w_night * cel_vis, palette)
            glitter_strength = 0.72 + 0.28 * math.sin(math.pi * moon_phase)
        else:
            elev_norm = _clamp((elev_deg + 2.0) / 34.0, 0.0, 1.0)
            cel_x = (47.0 - 10.0 * w_day - 4.0 * w_sunset) * self.__sx
            cel_y = (float(yh) - 1.8 * self.__sy) - elev_norm * (float(yh) - 5.2 * self.__sy)
            cel_y = _clamp(cel_y, 2.2, float(yh) - 1.3)
            self.__draw_sun(cel_x, cel_y, (1.0 - w_night) * cel_vis, palette)
            glitter_strength = 0.48 + 0.52 * (w_sunset + 0.80 * w_dawn)

        # Graphic flat-bottom coastal clouds.
        cloud_alpha = (
            _clamp(0.88 * w_day + 0.72 * w_dawn + 0.78 * w_sunset + 0.20 * w_night, 0.0, 0.9)
            * (1.0 - 0.5 * overlay_alpha)
        )
        if cloud_alpha > 0.05:
            self.__draw_clouds(palette, cloud_alpha)

        # ------------------------------------------------------------------
        # 2. Far Atlantic Ocean & Subtle Distant Rollers (y = yh .. h - 1)
        # ------------------------------------------------------------------
        ocean_ys = self.__ys[yh:]
        u_ocean = (ocean_ys - float(yh)) / max(1.0, float(h - 1 - yh))
        far_c = np.asarray(palette.ocean_far, dtype=_F)
        mid_c_oc = np.asarray(palette.ocean_mid, dtype=_F)
        body_c = np.asarray(palette.wave_body, dtype=_F)
        deep_c = np.asarray(palette.deep_trough, dtype=_F)

        far_rows = far_c * (1.0 - u_ocean[:, None] * 0.65) + mid_c_oc * (u_ocean[:, None] * 0.65)
        buf[yh:, :, :] = far_rows[:, None, :]

        # Clean, smooth mid-ground distant ocean swell band (no noisy dotted edge!).
        y_mid_base = float(yh) + (4.8 - 1.5 * tide_norm) * self.__sy
        mid_amp = min(1.8 * self.__sy, 0.30 * self.__wave_base_amp_px())
        mid_k = (0.22 if self.__period_s >= 9.0 else 0.44) / max(0.25, self.__sx)
        y_mid_wave = (
            y_mid_base
            - mid_amp * (0.5 + 0.5 * np.sin(self.__xs * mid_k + self.__elapsed * 1.7 + 1.2))
        ).astype(_F)
        mid_mask = self.__yy >= y_mid_wave[None, :]
        mid_mask[:yh, :] = False
        buf[mid_mask] = mid_c_oc

        # Occasional crisp wind-blown whitecap flecks on outer swell during onshore blowouts.
        _offshore, onshore = self.__wind_factors()
        if onshore > 0.38:
            lip = palette.foam_lip
            for k in range(3):
                wx = int((self._width - ((self.__elapsed * (6.0 + k * 1.7) + k * 21.0) % (self._width * 0.72))))
                if int(16.0 * self.__sx) <= wx < w - 1:
                    wy = max(yh, min(h - 1, int(round(float(y_mid_wave[wx])))))
                    buf[wy, wx, 0] += (lip[0] - buf[wy, wx, 0]) * (0.55 * onshore)
                    buf[wy, wx, 1] += (lip[1] - buf[wy, wx, 1]) * (0.55 * onshore)
                    buf[wy, wx, 2] += (lip[2] - buf[wy, wx, 2]) * (0.55 * onshore)

        # Shimmering sun/moon glitter column dancing on far & mid-ground Atlantic swells!
        self.__draw_glitter_path(cel_x, palette.glitter, glitter_strength, tide_norm)

        # ------------------------------------------------------------------
        # 3. Foreground Breaking Waves, Backlit Teal Faces & Curling Lips
        # ------------------------------------------------------------------
        y_surf, face_mask, barrel_mask, crest_glow = self.__evaluate_wave_surface(tide_norm)
        depth = self.__yy - y_surf[None, :]
        in_fg = depth >= 0.0

        # Bold graphic foreground wave body: distinct slate-teal crest -> deep Prussian trough.
        trough_blend = np.clip(depth / max(1.0, 4.8 * self.__sy), 0.0, 1.0)
        trough_blend = trough_blend * trough_blend * (3.0 - 2.0 * trough_blend)
        fg_r = body_c[0] * (1.0 - trough_blend) + deep_c[0] * trough_blend
        fg_g = body_c[1] * (1.0 - trough_blend) + deep_c[1] * trough_blend
        fg_b = body_c[2] * (1.0 - trough_blend) + deep_c[2] * trough_blend

        # Crisp 1px bright ocean crest rim so every rolling wave separates cleanly from far sea!
        rim_mask = (depth >= 0.0) & (depth < 1.05 * self.__sy)
        rim_col = _blend_rgb(palette.wave_body, palette.wave_face, 0.52)
        fg_r = np.where(rim_mask, rim_col[0], fg_r)
        fg_g = np.where(rim_mask, rim_col[1], fg_g)
        fg_b = np.where(rim_mask, rim_col[2], fg_b)

        # Bold translucent emerald-teal backlit wave wall!
        face_band = (
            face_mask[None, :]
            * np.clip(1.0 - np.abs(depth - 1.9 * self.__sy) / max(1.0, 3.6 * self.__sy), 0.0, 1.0)
        )
        wf = palette.wave_face
        fg_r = fg_r + (wf[0] - fg_r) * face_band
        fg_g = fg_g + (wf[1] - fg_g) * face_band
        fg_b = fg_b + (wf[2] - fg_b) * face_band

        # Thin backlit catchlight right along the top shoulder under the breaking lip.
        glow_band = crest_glow[None, :] * np.clip(1.0 - depth / max(0.8, 1.6 * self.__sy), 0.0, 1.0)
        cg = palette.wave_crest_glow
        fg_r = fg_r + (cg[0] - fg_r) * glow_band * 0.78
        fg_g = fg_g + (cg[1] - fg_g) * glow_band * 0.78
        fg_b = fg_b + (cg[2] - fg_b) * glow_band * 0.78

        # Hollow dark barrel cavity tucked directly beneath curling lip!
        cavity = (
            barrel_mask[None, :]
            * ((depth >= 1.0 * self.__sy) & (depth <= 3.0 * self.__sy)).astype(_F)
        )
        fg_r = fg_r + (deep_c[0] * 0.72 - fg_r) * cavity * 0.85
        fg_g = fg_g + (deep_c[1] * 0.82 - fg_g) * cavity * 0.85
        fg_b = fg_b + (deep_c[2] * 0.88 - fg_b) * cavity * 0.85

        buf[:, :, 0] = np.where(in_fg, fg_r, buf[:, :, 0])
        buf[:, :, 1] = np.where(in_fg, fg_g, buf[:, :, 1])
        buf[:, :, 2] = np.where(in_fg, fg_b, buf[:, :, 2])

        # Rich shimmering reflection path dancing down foreground dark wave troughs!
        self.__draw_foreground_glitter(cel_x, y_surf, palette.glitter, glitter_strength)

        # Crisp 1-2px cream-white curling wave lips & choppy whitecaps!
        self.__draw_breaking_lips(y_surf, palette)

        # ------------------------------------------------------------------
        # 4. Rockaway Sloped Sandbar, Wet-Sand Sheen & Whitewater Swash
        # ------------------------------------------------------------------
        self.__draw_sandbar_and_swash(y_surf, palette, tide_norm)

        # ------------------------------------------------------------------
        # 5. Weathered Rockaway Wooden Jetty / Groin Pilings
        # ------------------------------------------------------------------
        self.__draw_jetty(y_surf, palette, tide_norm)

        # ------------------------------------------------------------------
        # 6. Wind-Driven Offshore Lip Spray & Surfer Rail Spray
        # ------------------------------------------------------------------
        lip_c = palette.foam_lip
        for sp in self.__spray:
            ix = int(round(sp.x))
            iy = int(round(sp.y))
            if 0 <= ix < w and 0 <= iy < h:
                fade = 1.0 - (sp.life / sp.max_life)
                alpha = _clamp(fade * 0.98, 0.0, 1.0)
                buf[iy, ix, 0] += (lip_c[0] - buf[iy, ix, 0]) * alpha
                buf[iy, ix, 1] += (lip_c[1] - buf[iy, ix, 1]) * alpha
                buf[iy, ix, 2] += (lip_c[2] - buf[iy, ix, 2]) * alpha

        # ------------------------------------------------------------------
        # 7. Tiny 3-4px Pixel Surfer (Lineup / Riding / Paddling Out)
        # ------------------------------------------------------------------
        self.__draw_surfer(y_surf, palette)

        # ------------------------------------------------------------------
        # 8. Periodic Subtle 24-Hour Tide Curve Overlay in Upper Sky
        # ------------------------------------------------------------------
        if overlay_alpha > 0.01:
            self.__draw_tide_overlay(
                tide_curve=tide_curve,
                local_hour=local_hour,
                tide_norm=tide_norm,
                tide_rising=tide_rising,
                alpha=overlay_alpha,
                palette=palette,
            )

        np.clip(buf, 0.0, 255.0, out=buf)
        np.copyto(self.__frame, buf.astype(np.uint8))
        self._led_frame_player.play_frame(self.__frame)

    def __draw_sun(
        self,
        cx: float,
        cy: float,
        visibility: float,
        palette: _Palette,
    ) -> None:
        buf = self.__buf
        yh = self.__y_horizon
        radius = max(1.3, 2.35 * min(self.__sx, self.__sy))
        halo_r = radius * 2.35
        x0 = max(0, int(math.floor(cx - halo_r - 1)))
        x1 = min(self._width, int(math.ceil(cx + halo_r + 2)))
        y0 = max(0, int(math.floor(cy - halo_r - 1)))
        y1 = min(yh, int(math.ceil(cy + halo_r + 2)))
        if x0 >= x1 or y0 >= y1:
            return

        gx = self.__xs[x0:x1][None, :] - cx
        gy = self.__ys[y0:y1][:, None] - cy
        dist = np.sqrt(gx * gx + gy * gy)

        halo = np.clip(1.0 - (dist - radius * 0.7) / max(0.5, halo_r - radius * 0.7), 0.0, 1.0)
        halo = halo * halo * 0.55 * visibility
        hc = np.asarray(palette.celestial_halo, dtype=_F)
        patch = buf[y0:y1, x0:x1, :]
        patch += (hc[None, None, :] - patch) * halo[:, :, None]

        disc = np.clip((radius + 0.45 - dist) / 0.85, 0.0, 1.0) * visibility
        sc = np.asarray(palette.celestial, dtype=_F)
        patch += (sc[None, None, :] - patch) * disc[:, :, None]

    def __draw_moon(
        self,
        cx: float,
        cy: float,
        moon_phase: float,
        night_weight: float,
        palette: _Palette,
    ) -> None:
        """Render accurate illuminated lunar phase disc using 3D sphere shading."""
        buf = self.__buf
        yh = self.__y_horizon
        radius = max(1.5, 2.95 * min(self.__sx, self.__sy))
        halo_r = radius * 2.1
        x0 = max(0, int(math.floor(cx - halo_r - 1)))
        x1 = min(self._width, int(math.ceil(cx + halo_r + 2)))
        y0 = max(0, int(math.floor(cy - halo_r - 1)))
        y1 = min(yh, int(math.ceil(cy + halo_r + 2)))
        if x0 >= x1 or y0 >= y1:
            return

        gx = self.__xs[x0:x1][None, :] - cx
        gy = self.__ys[y0:y1][:, None] - cy
        dist = np.sqrt(gx * gx + gy * gy)

        lit_frac = 0.5 * (1.0 - math.cos(2.0 * math.pi * moon_phase))
        halo = np.clip(1.0 - dist / max(1.0, halo_r), 0.0, 1.0)
        halo = halo * halo * (0.12 + 0.26 * lit_frac) * night_weight
        hc = np.asarray(palette.celestial_halo, dtype=_F)
        patch = buf[y0:y1, x0:x1, :]
        patch += (hc[None, None, :] - patch) * halo[:, :, None]

        # Crisp analytical 3D terminator centered cleanly on ndotl = 0.
        nx = gx / radius
        ny = gy / radius
        r2 = nx * nx + ny * ny
        inside = r2 <= 1.04
        nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

        theta = 2.0 * math.pi * moon_phase
        sun_x = math.sin(theta)
        sun_z = -math.cos(theta)
        ndotl = nx * sun_x + nz * sun_z
        lit = np.clip((ndotl + 0.02) / 0.24, 0.0, 1.0)

        earthshine = np.asarray((18.0, 28.0, 50.0), dtype=_F)
        bright_moon = np.asarray(palette.celestial, dtype=_F)
        moon_rgb = (
            earthshine[None, None, :] * (1.0 - lit[:, :, None])
            + bright_moon[None, None, :] * lit[:, :, None]
        )

        edge_alpha = (
            np.clip((radius + 0.30 - dist) / 0.65, 0.0, 1.0)
            * inside.astype(_F)
            * night_weight
        )
        patch += (moon_rgb - patch) * edge_alpha[:, :, None]

    def __draw_clouds(self, palette: _Palette, alpha: float) -> None:
        buf = self.__buf
        yh = self.__y_horizon
        c_top = palette.cloud_top
        c_bot = palette.cloud_bottom

        for cloud in self.__clouds:
            x0 = max(0, int(math.floor(cloud.x)))
            x1 = min(self._width - 1, int(math.ceil(cloud.x + cloud.width)))
            y_base = int(round(cloud.y + cloud.height))
            if y_base >= yh - 1 or x0 > x1:
                continue

            for xi in range(x0, x1 + 1):
                u = (xi - cloud.x) / max(1.0, cloud.width)
                if u < 0.0 or u > 1.0:
                    continue
                dome = math.sin(math.pi * u)
                bump = 0.25 * math.sin(2.5 * math.pi * u + 0.4)
                col_h = max(0.0, cloud.height * _clamp(dome + bump, 0.0, 1.0))
                top_y = max(0, int(round(y_base - col_h)))
                for yi in range(top_y, y_base + 1):
                    if 0 <= yi < yh - 1:
                        col = c_bot if yi == y_base else c_top
                        buf[yi, xi, 0] += (col[0] - buf[yi, xi, 0]) * alpha
                        buf[yi, xi, 1] += (col[1] - buf[yi, xi, 1]) * alpha
                        buf[yi, xi, 2] += (col[2] - buf[yi, xi, 2]) * alpha

    def __draw_glitter_path(
        self,
        cel_x: float,
        glitter_rgb: tuple[float, float, float],
        strength: float,
        tide_norm: float,
    ) -> None:
        """Draw crisp shimmering sun/moon reflection column across far & mid ocean."""
        if strength <= 0.05:
            return
        buf = self.__buf
        yh = self.__y_horizon
        y_end = min(self._height, round(self.__shore_rest_water_y(tide_norm) + 1.0 * self.__sy))
        if y_end <= yh:
            return

        t = self.__elapsed
        ys = self.__ys[yh:y_end][:, None]
        xs = self.__xs[None, :]
        row_depth = ys - float(yh)
        half_w = (2.6 + 0.55 * row_depth) * self.__sx
        dx = np.abs(xs - cel_x)
        envelope = np.clip(1.0 - dx / np.maximum(1.2, half_w), 0.0, 1.0)

        # Horizontal sparkling glints strongest near the horizon reflection core.
        shimmer = (
            np.sin(xs * (0.48 / self.__sx) + t * 2.4 + row_depth * 2.3)
            * np.cos(row_depth * 1.55 - t * 2.0 + xs * (0.12 / self.__sx))
        )
        spark = np.where(shimmer > 0.14, (shimmer - 0.14) / 0.86, 0.0)
        horizon_boost = np.where(row_depth <= 1.5 * self.__sy, 1.15, 0.85)
        alpha = np.clip(envelope * spark * strength * horizon_boost * 0.92, 0.0, 0.95).astype(_F)

        gc = np.asarray(glitter_rgb, dtype=_F)
        patch = buf[yh:y_end, :, :]
        patch += (gc[None, None, :] - patch) * alpha[:, :, None]

    def __draw_foreground_glitter(
        self,
        cel_x: float,
        y_surf: NDArray[np.float32],
        glitter_rgb: tuple[float, float, float],
        strength: float,
    ) -> None:
        """Luminous dancing golden/silver reflection path across dark foreground troughs."""
        if strength <= 0.10:
            return
        buf = self.__buf
        h = self._height
        t = self.__elapsed
        gc = glitter_rgb

        half_span = 9.0 * self.__sx
        x0 = max(round(20.0 * self.__sx), int(round(cel_x - half_span)))
        x1 = min(self._width - 1, int(round(cel_x + half_span)))
        for xi in range(x0, x1 + 1):
            y_top = int(round(float(y_surf[xi]))) + 1
            env = 1.0 - abs(xi - cel_x) / max(1.0, half_span)
            if env <= 0.0:
                continue
            for yi in range(max(self.__y_horizon + 2, y_top), h):
                # Horizontal sparkle dashes along wave troughs.
                s = math.sin(xi * 0.52 + t * 2.8 + yi * 2.7) * math.cos(yi * 1.9 - t * 2.3)
                if s > 0.36:
                    a = min(0.88, ((s - 0.36) / 0.64) * env * strength * 0.92)
                    buf[yi, xi, 0] += (gc[0] - buf[yi, xi, 0]) * a
                    buf[yi, xi, 1] += (gc[1] - buf[yi, xi, 1]) * a
                    buf[yi, xi, 2] += (gc[2] - buf[yi, xi, 2]) * a

    def __draw_breaking_lips(
        self,
        y_surf: NDArray[np.float32],
        palette: _Palette,
    ) -> None:
        """Draw crisp 1-2px cream-white curling wave lips & choppy onshore whitecaps."""
        buf = self.__buf
        h = self._height
        w = self._width
        lip = palette.foam_lip
        wash = palette.foam_wash
        _offshore, onshore = self.__wind_factors()
        is_choppy = self.__period_s < 8.0 or onshore > 0.35

        def blend_px(x_i: int, y_i: int, col: tuple[float, float, float], a: float) -> None:
            if 0 <= x_i < w and 0 <= y_i < h:
                buf[y_i, x_i, 0] += (col[0] - buf[y_i, x_i, 0]) * a
                buf[y_i, x_i, 1] += (col[1] - buf[y_i, x_i, 1]) * a
                buf[y_i, x_i, 2] += (col[2] - buf[y_i, x_i, 2]) * a

        for wave in self.__waves:
            cx = int(round(wave.x))
            if cx < 1 or cx >= w:
                continue

            if wave.curl > 0.14:
                y_crest = float(y_surf[cx])
                pitch_px = max(1, int(round((1.6 + 2.4 * wave.curl) * self.__sx)))
                for step in range(0, pitch_px + 1):
                    u = step / max(1, pitch_px)
                    lx = cx - step
                    ly = int(
                        round(
                            y_crest
                            - 0.40 * self.__sy * math.sin(math.pi * u)
                            + (1.45 * self.__sy) * (u * u) * wave.curl
                        )
                    )
                    alpha = _clamp((0.72 + 0.28 * wave.curl) * (1.0 - 0.12 * u), 0.0, 1.0)
                    blend_px(lx, ly, lip, alpha)
                    if wave.curl > 0.40 and step in (0, 1, pitch_px):
                        blend_px(lx, ly + 1, lip if step == pitch_px else wash, 0.76 * wave.curl)

                trail_len = max(1, int(round((1.6 + 2.0 * wave.curl) * self.__sx)))
                for dx_i in range(1, trail_len + 1):
                    tx = cx + dx_i
                    if 0 <= tx < w:
                        ty = int(round(float(y_surf[tx])))
                        a = (1.0 - dx_i / (trail_len + 1.0)) * 0.78 * wave.curl
                        blend_px(tx, ty, wash, a)

                if wave.curl > 0.45:
                    foot_x = cx - pitch_px - 1
                    for fx_off in range(-1, 2):
                        fx = foot_x + fx_off
                        if 0 <= fx < w:
                            fy = int(round(float(y_surf[fx])))
                            blend_px(fx, fy, lip if fx_off == 0 else wash, 0.82 * wave.curl)
            elif is_choppy and wave.x < w - 2:
                # Choppy windswell shows crumbled bright whitecaps on outer waves.
                yc = int(round(float(y_surf[cx])))
                blend_px(cx, yc, lip, 0.85)
                blend_px(cx - 1, yc, lip, 0.70)
                if cx + 1 < w:
                    blend_px(cx + 1, int(round(float(y_surf[cx + 1]))), wash, 0.62)
                if cx - 2 >= 0:
                    blend_px(cx - 2, int(round(float(y_surf[cx - 2]))), wash, 0.48)

    def __draw_sandbar_and_swash(
        self,
        y_surf: NDArray[np.float32],
        palette: _Palette,
        tide_norm: float,
    ) -> None:
        """Render Rockaway warm ochre sandbar, wet-sand sheen, and surging foam wash."""
        buf = self.__buf
        h = self._height
        w = self._width
        y_sand = self.__y_sand

        sand_mask = self.__yy >= y_sand[None, :]
        dry_c = np.asarray(palette.sand_dry, dtype=_F)
        wet_c = np.asarray(palette.sand_wet, dtype=_F)
        is_wet = self.__xs >= (self.__wet_sand_x - 1.2 * self.__sx)
        grain = (
            ((self.__xs.astype(np.int32)[None, :] * 3 + self.__ys.astype(np.int32)[:, None] * 5) % 4)
            == 0
        ).astype(_F)

        sand_col = np.where(is_wet[None, :, None], wet_c[None, None, :], dry_c[None, None, :])
        sand_col = sand_col + grain[:, :, None] * np.where(is_wet[None, :, None], 5.0, 9.0)

        # Clean graphic diagonal sandbar wedge sloping seamlessly down to bottom edge!
        # (Swash foam & foreground waves overlap right along the sloped edge.)
        draw_sand = sand_mask & (self.__ys[:, None] <= float(h))

        buf[:, :, 0] = np.where(draw_sand, sand_col[:, :, 0], buf[:, :, 0])
        buf[:, :, 1] = np.where(draw_sand, sand_col[:, :, 1], buf[:, :, 1])
        buf[:, :, 2] = np.where(draw_sand, sand_col[:, :, 2], buf[:, :, 2])

        # Glistening wet-sand sky sheen right behind receding swash!
        sheen_c = _blend_rgb(palette.sand_wet, palette.sky_horizon, 0.40)
        x_wet_start = max(0, int(round(self.__wet_sand_x)))
        x_swash_lead = max(0, min(w - 1, int(round(self.__swash_x))))
        for xi in range(x_wet_start, min(w, x_swash_lead)):
            ys_i = int(round(float(y_sand[xi])))
            if 0 <= ys_i < h:
                buf[ys_i, xi, 0] = sheen_c[0]
                buf[ys_i, xi, 1] = sheen_c[1]
                buf[ys_i, xi, 2] = sheen_c[2]

        # Surging whitewater foam lace climbing up the sloped sandbar edge!
        shoreline_x = int(round(self.__waterline_x(tide_norm)))
        foam_end = min(
            w - 1,
            max(x_swash_lead + round(6.5 * self.__sx), shoreline_x + round(5.5 * self.__sx)),
        )
        lip = palette.foam_lip
        wash = palette.foam_wash
        for xi in range(x_swash_lead, foam_end + 1):
            ys_f = min(float(y_sand[xi]), float(y_surf[xi]))
            yi = int(round(ys_f))
            if 0 <= yi < h:
                is_lead = xi <= x_swash_lead + max(1, round(1.5 * self.__sx))
                if is_lead:
                    alpha = _clamp(0.72 + 0.28 * self.__swash_foam, 0.0, 0.98)
                    col = lip
                else:
                    lace = 0.5 + 0.5 * math.sin(xi * 1.15 - self.__elapsed * 2.8)
                    alpha = _clamp((0.35 + 0.45 * lace) * self.__swash_foam, 0.0, 0.86)
                    col = wash
                buf[yi, xi, 0] += (col[0] - buf[yi, xi, 0]) * alpha
                buf[yi, xi, 1] += (col[1] - buf[yi, xi, 1]) * alpha
                buf[yi, xi, 2] += (col[2] - buf[yi, xi, 2]) * alpha
                # Subtle 2nd foam-edge pixel along the sloped wet shoreline.
                if yi + 1 < h and float(y_sand[xi]) <= float(y_surf[xi]) + 1.5 * self.__sy:
                    buf[yi + 1, xi, 0] += (wash[0] - buf[yi + 1, xi, 0]) * (alpha * 0.45)
                    buf[yi + 1, xi, 1] += (wash[1] - buf[yi + 1, xi, 1]) * (alpha * 0.45)
                    buf[yi + 1, xi, 2] += (wash[2] - buf[yi + 1, xi, 2]) * (alpha * 0.45)

    def __draw_jetty(
        self,
        y_surf: NDArray[np.float32],
        palette: _Palette,
        tide_norm: float,
    ) -> None:
        """Render silhouetted weathered Rockaway Beach wooden jetty pilings."""
        buf = self.__buf
        h = self._height
        w = self._width
        dark = palette.jetty_dark
        rim = palette.jetty_rim
        lip = palette.foam_lip

        beam_y = self.__jetty_beam_y
        if 0 <= beam_y < h:
            for xi in range(0, min(w, self.__jetty_beam_end_x + 1)):
                if float(beam_y) < float(y_surf[xi]) + 0.2:
                    buf[beam_y, xi, 0] = dark[0]
                    buf[beam_y, xi, 1] = dark[1]
                    buf[beam_y, xi, 2] = dark[2]

        for px, y_top_f, p_width in self.__pilings:
            y_top = max(0, int(round(y_top_f)))
            water_y = float(y_surf[px])
            sand_y = float(self.__y_sand[px])
            in_water = water_y < sand_y + 0.3 * self.__sy
            y_bot = min(h - 1, int(round(water_y if in_water else sand_y + 0.8 * self.__sy)))

            if y_bot < y_top:
                sy_i = max(0, min(h - 1, int(round(water_y))))
                buf[sy_i, px, 0] += (lip[0] - buf[sy_i, px, 0]) * 0.70
                buf[sy_i, px, 1] += (lip[1] - buf[sy_i, px, 1]) * 0.70
                buf[sy_i, px, 2] += (lip[2] - buf[sy_i, px, 2]) * 0.70
                continue

            for yi in range(y_top, y_bot + 1):
                for dx in range(p_width):
                    xi = px + dx
                    if 0 <= xi < w:
                        col = rim if yi == y_top else dark
                        buf[yi, xi, 0] = col[0]
                        buf[yi, xi, 1] = col[1]
                        buf[yi, xi, 2] = col[2]

            if self._width >= 48 and px + 1 < w:
                for yi in range(y_top + 1, min(y_bot, y_top + 4)):
                    buf[yi, px + 1, 0] += (rim[0] - buf[yi, px + 1, 0]) * 0.42
                    buf[yi, px + 1, 1] += (rim[1] - buf[yi, px + 1, 1]) * 0.42
                    buf[yi, px + 1, 2] += (rim[2] - buf[yi, px + 1, 2]) * 0.42

            if in_water and 0 <= y_bot < h:
                splash = 0.58 + 0.34 * tide_norm + 0.08 * math.sin(self.__elapsed * 5.0 + px)
                buf[y_bot, px, 0] += (lip[0] - buf[y_bot, px, 0]) * min(0.95, splash)
                buf[y_bot, px, 1] += (lip[1] - buf[y_bot, px, 1]) * min(0.95, splash)
                buf[y_bot, px, 2] += (lip[2] - buf[y_bot, px, 2]) * min(0.95, splash)
                if px + 1 < w:
                    buf[y_bot, px + 1, 0] += (lip[0] - buf[y_bot, px + 1, 0]) * 0.48
                    buf[y_bot, px + 1, 1] += (lip[1] - buf[y_bot, px + 1, 1]) * 0.48
                    buf[y_bot, px + 1, 2] += (lip[2] - buf[y_bot, px + 1, 2]) * 0.48

    def __draw_surfer(
        self,
        y_surf: NDArray[np.float32],
        palette: _Palette,
    ) -> None:
        """Render tiny 3-4px pixel surfer bobbing in the lineup or riding a wave face."""
        buf = self.__buf
        h = self._height
        w = self._width
        sx = int(round(_clamp(self.__surfer_x, 2.0, float(w - 3))))
        surf_y_f = float(y_surf[sx])
        if self.__surfer_state == "riding":
            surf_y_f += 0.4 * self.__sy
        self.__surfer_y = surf_y_f
        sy = int(round(surf_y_f))

        board = palette.board_color
        suit = palette.wetsuit_color
        lip = palette.foam_lip

        def set_px(x_i: int, y_i: int, col: tuple[float, float, float]) -> None:
            if 0 <= x_i < w and 0 <= y_i < h:
                buf[y_i, x_i, 0] = col[0]
                buf[y_i, x_i, 1] = col[1]
                buf[y_i, x_i, 2] = col[2]

        if w < 48:
            set_px(sx - 1, sy, board)
            set_px(sx, sy, board)
            set_px(sx, sy - 1, suit)
            return

        if self.__surfer_state == "riding":
            set_px(sx - 1, sy + 1, board)
            set_px(sx, sy, board)
            set_px(sx + 1, sy, board)
            set_px(sx, sy - 1, suit)
            set_px(sx, sy - 2, suit)
            if sx + 2 < w and 0 <= sy < h:
                buf[sy, sx + 2, 0] += (lip[0] - buf[sy, sx + 2, 0]) * 0.82
                buf[sy, sx + 2, 1] += (lip[1] - buf[sy, sx + 2, 1]) * 0.82
                buf[sy, sx + 2, 2] += (lip[2] - buf[sy, sx + 2, 2]) * 0.82
        elif self.__surfer_state == "waiting":
            set_px(sx - 1, sy, board)
            set_px(sx, sy, board)
            set_px(sx + 1, sy, board)
            set_px(sx, sy - 1, suit)
            set_px(sx, sy - 2, suit)
        else:
            set_px(sx - 1, sy, board)
            set_px(sx, sy, board)
            set_px(sx + 1, sy, board)
            set_px(sx, sy - 1, suit)
            set_px(sx + (1 if self.__surfer_state == "paddling" else -1), sy - 1, suit)

    def __draw_tide_overlay(
        self,
        *,
        tide_curve: tuple[float, ...],
        local_hour: float,
        tide_norm: float,
        tide_rising: bool,
        alpha: float,
        palette: _Palette,
    ) -> None:
        """Draw subtle razor-sharp 1px 24h tide curve and pulsing 'now' dot in upper sky."""
        buf = self.__buf
        w = self._width
        h = self._height

        x_left = max(2, round(8.0 * self.__sx))
        x_right = min(w - 3, round(55.0 * self.__sx))
        y_top = max(1, round(2.0 * self.__sy))
        y_bot = min(self.__y_horizon - 2, max(y_top + 2, round(9.0 * self.__sy)))
        span_x = max(1, x_right - x_left)
        span_y = max(1, y_bot - y_top)

        curve_col = palette.tide_curve_color
        tick_col = _blend_rgb(curve_col, palette.sky_top, 0.35)
        now_col = (255.0, 198.0, 68.0)
        chev_col = (255.0, 238.0, 164.0)

        def blend_px(x_i: int, y_i: int, col: tuple[float, float, float], a: float) -> None:
            if 0 <= x_i < w and 0 <= y_i < h and a > 0.0:
                buf[y_i, x_i, 0] += (col[0] - buf[y_i, x_i, 0]) * a
                buf[y_i, x_i, 1] += (col[1] - buf[y_i, x_i, 1]) * a
                buf[y_i, x_i, 2] += (col[2] - buf[y_i, x_i, 2]) * a

        # Subtle high/low end ticks & 6-hour baseline dots.
        tick_a = alpha * 0.50
        for tx in (x_left - 1, x_right + 1):
            blend_px(tx, y_top, tick_col, tick_a)
            blend_px(tx, y_bot, tick_col, tick_a)
        if y_bot + 1 < self.__y_horizon:
            for q in range(5):
                qx = x_left + round(span_x * (q / 4.0))
                blend_px(qx, y_bot + 1, tick_col, alpha * 0.35)

        # Continuous 1px 24-hour tide curve (0.0 .. 24.0 inclusive, no wrap snap!).
        prev_y: int | None = None
        curve_a = alpha * 0.88
        for xi in range(x_left, x_right + 1):
            frac = (xi - x_left) / float(span_x)
            level, _ = evaluate_tide_curve(tide_curve, frac * 24.0)
            yi = int(round(y_bot - level * span_y))
            yi = max(y_top, min(y_bot, yi))
            if prev_y is not None and abs(yi - prev_y) > 1:
                step_dir = 1 if yi > prev_y else -1
                for fill_y in range(prev_y + step_dir, yi, step_dir):
                    blend_px(xi, fill_y, curve_col, curve_a * 0.72)
            blend_px(xi, yi, curve_col, curve_a)
            prev_y = yi

        # Bright pulsing warm-amber "now" dot.
        now_x = x_left + int(round((local_hour % 24.0) / 24.0 * span_x))
        now_y = max(y_top, min(y_bot, int(round(y_bot - tide_norm * span_y))))
        pulse = 0.80 + 0.20 * math.sin(self.__elapsed * 6.0)
        halo_a = alpha * 0.30 * pulse
        for hx, hy in (
            (now_x - 1, now_y),
            (now_x + 1, now_y),
            (now_x, now_y - 1),
            (now_x, now_y + 1),
        ):
            blend_px(hx, hy, now_col, halo_a)
        blend_px(now_x, now_y, now_col, alpha * min(1.0, 0.98 * pulse))

        # Crisp 2px rising/falling chevron offset cleanly above/below curve beside "now" dot.
        if self._width >= 48:
            chev_x = now_x + 3 if now_x + 4 <= x_right else now_x - 3
            chev_a = alpha * 0.98
            if tide_rising:
                peak_y = max(y_top, now_y - 2)
                blend_px(chev_x, peak_y, chev_col, chev_a)
                blend_px(chev_x - 1, peak_y + 1, chev_col, chev_a * 0.90)
                blend_px(chev_x + 1, peak_y + 1, chev_col, chev_a * 0.90)
            else:
                tip_y = min(y_bot, now_y + 2)
                blend_px(chev_x, tip_y, chev_col, chev_a)
                blend_px(chev_x - 1, tip_y - 1, chev_col, chev_a * 0.90)
                blend_px(chev_x + 1, tip_y - 1, chev_col, chev_a * 0.90)
