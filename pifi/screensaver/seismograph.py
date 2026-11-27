"""
Minimalist Multi-Trace Helicorder Seismograph screensaver.

A razor-sharp geophysical helicorder monitor designed natively for 64x32 RGB
LED matrices (and scaling cleanly down to 32x16), driven by live USGS global
earthquake GeoJSON feeds with realistic three-phase waveform synthesis
(P-wave onset, S-wave mainshock, and exponential coda tail) and clean
corner telemetry badges.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import re
import threading
from typing import Any, TypeVar
import unicodedata

import numpy as np
from numpy.typing import NDArray
import requests

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver
from pifi.screensaver.textutils import FONT_3X5

_T = TypeVar('_T')

DEFAULT_FEED_URL = 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson'
DEFAULT_UPDATE_INTERVAL = 300.0
DEFAULT_THEME = 'amber_drum'
DEFAULT_SCROLL_SPEED = 1.0
DEFAULT_TICK_SLEEP = 0.033
BASE_SCROLL_COLS_PER_SEC = 7.5
FETCH_TIMEOUT_SEC = 6.0

# Exact region/state/country suffix lookup -> ultra-short uppercase label (<= 5 chars)
_EXACT_REGION_MAP: dict[str, str] = {
    # US States & Territories (full names + 2-letter codes)
    'alabama': 'AL', 'al': 'AL',
    'alaska': 'AK', 'ak': 'AK',
    'arizona': 'AZ', 'az': 'AZ',
    'arkansas': 'AR', 'ar': 'AR',
    'california': 'CA', 'ca': 'CA',
    'colorado': 'CO', 'co': 'CO',
    'connecticut': 'CT', 'ct': 'CT',
    'delaware': 'DE', 'de': 'DE',
    'district of columbia': 'DC', 'dc': 'DC',
    'florida': 'FL', 'fl': 'FL',
    'georgia': 'GA', 'ga': 'GA',
    'hawaii': 'HI', 'hi': 'HI',
    'idaho': 'ID', 'id': 'ID',
    'illinois': 'IL', 'il': 'IL',
    'indiana': 'IN', 'in': 'IN',
    'iowa': 'IA', 'ia': 'IA',
    'kansas': 'KS', 'ks': 'KS',
    'kentucky': 'KY', 'ky': 'KY',
    'louisiana': 'LA', 'la': 'LA',
    'maine': 'ME', 'me': 'ME',
    'maryland': 'MD', 'md': 'MD',
    'massachusetts': 'MA', 'ma': 'MA',
    'michigan': 'MI', 'mi': 'MI',
    'minnesota': 'MN', 'mn': 'MN',
    'mississippi': 'MS', 'ms': 'MS',
    'missouri': 'MO', 'mo': 'MO',
    'montana': 'MT', 'mt': 'MT',
    'nebraska': 'NE', 'ne': 'NE',
    'nevada': 'NV', 'nv': 'NV',
    'new hampshire': 'NH', 'nh': 'NH',
    'new jersey': 'NJ', 'nj': 'NJ',
    'new mexico': 'NM', 'nm': 'NM',
    'new york': 'NY', 'ny': 'NY',
    'north carolina': 'NC', 'nc': 'NC',
    'north dakota': 'ND', 'nd': 'ND',
    'ohio': 'OH', 'oh': 'OH',
    'oklahoma': 'OK', 'ok': 'OK',
    'oregon': 'OR', 'or': 'OR',
    'pennsylvania': 'PA', 'pa': 'PA',
    'rhode island': 'RI', 'ri': 'RI',
    'south carolina': 'SC', 'sc': 'SC',
    'south dakota': 'SD', 'sd': 'SD',
    'tennessee': 'TN', 'tn': 'TN',
    'texas': 'TX', 'tx': 'TX',
    'utah': 'UT', 'ut': 'UT',
    'vermont': 'VT', 'vt': 'VT',
    'virginia': 'VA', 'va': 'VA',
    'washington': 'WA', 'wa': 'WA',
    'west virginia': 'WV', 'wv': 'WV',
    'wisconsin': 'WI', 'wi': 'WI',
    'wyoming': 'WY', 'wy': 'WY',
    'puerto rico': 'PR', 'pr': 'PR',
    'u.s. virgin islands': 'USVI', 'virgin islands': 'USVI', 'vi': 'USVI',
    'guam': 'GUAM', 'gu': 'GUAM',
    'northern mariana islands': 'NMI', 'mp': 'NMI',
    'american samoa': 'SAMOA', 'as': 'SAMOA',
    # Active global seismic countries & territories
    'japan': 'JAPAN',
    'chile': 'CHILE',
    'mexico': 'MEX', 'mx': 'MEX',
    'indonesia': 'IDN',
    'peru': 'PERU',
    'tonga': 'TONGA',
    'fiji': 'FIJI',
    'philippines': 'PH',
    'iceland': 'ISL',
    'new zealand': 'NZ', 'nz': 'NZ',
    'kermadec islands': 'NZ',
    'papua new guinea': 'PNG', 'png': 'PNG',
    'taiwan': 'TWN',
    'russia': 'RUS',
    'china': 'CHN',
    'turkey': 'TUR', 'turkiye': 'TUR',
    'greece': 'GRC',
    'italy': 'ITALY',
    'iran': 'IRAN',
    'india': 'INDIA',
    'nepal': 'NEPAL',
    'pakistan': 'PAK',
    'afghanistan': 'AFG',
    'tajikistan': 'TJK',
    'kyrgyzstan': 'KGZ',
    'kazakhstan': 'KAZ',
    'uzbekistan': 'UZB',
    'myanmar': 'MMR', 'burma': 'MMR',
    'solomon islands': 'SLB',
    'vanuatu': 'VUT',
    'samoa': 'SAMOA',
    'new caledonia': 'NCL',
    'australia': 'AUS',
    'canada': 'CAN',
    'colombia': 'COL',
    'ecuador': 'ECU',
    'argentina': 'ARG',
    'bolivia': 'BOL',
    'venezuela': 'VEN',
    'guatemala': 'GUA',
    'el salvador': 'SLV',
    'nicaragua': 'NIC',
    'costa rica': 'CR',
    'panama': 'PAN',
    'honduras': 'HND',
    'dominican republic': 'DR',
    'haiti': 'HAITI',
    'cuba': 'CUBA',
    'jamaica': 'JAM',
    'spain': 'SPAIN',
    'portugal': 'PRT',
    'morocco': 'MAR',
    'algeria': 'DZA',
    'south korea': 'KOR',
    'north korea': 'PRK',
    'timor leste': 'TLS', 'east timor': 'TLS',
    'ethiopia': 'ETH',
    'kenya': 'KEN',
    'tanzania': 'TZA',
    'south africa': 'ZAF',
    'romania': 'ROU',
    'croatia': 'HRV',
    'albania': 'ALB',
    'cyprus': 'CYP',
    'azores': 'AZOR',
}

# Ordered substring match rules (more specific geographic names first)
_KEYWORD_REGION_RULES: tuple[tuple[str, str], ...] = (
    ('baja california', 'MEX'),
    ('puerto rico', 'PR'),
    ('new zealand', 'NZ'),
    ('kermadec', 'NZ'),
    ('papua new guinea', 'PNG'),
    ('new britain', 'PNG'),
    ('new ireland', 'PNG'),
    ('bougainville', 'PNG'),
    ('dominican republic', 'DR'),
    ('el salvador', 'SLV'),
    ('costa rica', 'CR'),
    ('south sandwich', 'SATL'),
    ('new caledonia', 'NCL'),
    ('loyalty islands', 'NCL'),
    ('solomon islands', 'SLB'),
    ('mariana', 'GUAM'),
    ('aleutian', 'AK'),
    ('andreanof', 'AK'),
    ('fox islands', 'AK'),
    ('rat islands', 'AK'),
    ('kodiak', 'AK'),
    ('alaska', 'AK'),
    ('california', 'CA'),
    ('hawaii', 'HI'),
    ('honshu', 'JAPAN'),
    ('hokkaido', 'JAPAN'),
    ('kyushu', 'JAPAN'),
    ('shikoku', 'JAPAN'),
    ('ryukyu', 'JAPAN'),
    ('izu islands', 'JAPAN'),
    ('bonin islands', 'JAPAN'),
    ('volcano islands', 'JAPAN'),
    ('japan', 'JAPAN'),
    ('chile', 'CHILE'),
    ('fiji', 'FIJI'),
    ('tonga', 'TONGA'),
    ('samoa', 'SAMOA'),
    ('vanuatu', 'VUT'),
    ('mexico', 'MEX'),
    ('indonesia', 'IDN'),
    ('banda sea', 'IDN'),
    ('molucca', 'IDN'),
    ('halmahera', 'IDN'),
    ('sulawesi', 'IDN'),
    ('sumatra', 'IDN'),
    ('seram', 'IDN'),
    ('flores', 'IDN'),
    ('sumbawa', 'IDN'),
    ('java', 'IDN'),
    ('timor', 'IDN'),
    ('peru', 'PERU'),
    ('philippines', 'PH'),
    ('mindanao', 'PH'),
    ('luzon', 'PH'),
    ('iceland', 'ISL'),
    ('reykjanes', 'ISL'),
    ('taiwan', 'TWN'),
    ('kuril', 'RUS'),
    ('kamchatka', 'RUS'),
    ('sakhalin', 'RUS'),
    ('russia', 'RUS'),
    ('turkey', 'TUR'),
    ('turkiye', 'TUR'),
    ('greece', 'GRC'),
    ('crete', 'GRC'),
    ('dodecanese', 'GRC'),
    ('italy', 'ITALY'),
    ('sicily', 'ITALY'),
    ('iran', 'IRAN'),
    ('china', 'CHN'),
    ('xizang', 'CHN'),
    ('xinjiang', 'CHN'),
    ('sichuan', 'CHN'),
    ('yunnan', 'CHN'),
    ('afghanistan', 'AFG'),
    ('hindu kush', 'AFG'),
    ('pakistan', 'PAK'),
    ('india', 'INDIA'),
    ('andaman', 'INDIA'),
    ('nicobar', 'INDIA'),
    ('nepal', 'NEPAL'),
    ('myanmar', 'MMR'),
    ('ecuador', 'ECU'),
    ('galapagos', 'ECU'),
    ('colombia', 'COL'),
    ('argentina', 'ARG'),
    ('bolivia', 'BOL'),
    ('guatemala', 'GUA'),
    ('nicaragua', 'NIC'),
    ('panama', 'PAN'),
    ('honduras', 'HND'),
    ('venezuela', 'VEN'),
    ('haiti', 'HAITI'),
    ('cuba', 'CUBA'),
    ('jamaica', 'JAM'),
    ('canada', 'CAN'),
    ('macquarie', 'AUS'),
    ('australia', 'AUS'),
    ('scotia', 'SCOT'),
    ('mid-atlantic', 'ATL'),
    ('atlantic', 'ATL'),
    ('mid-indian', 'IND'),
    ('carlsberg', 'IND'),
    ('indian ridge', 'IND'),
    ('indian ocean', 'IND'),
    ('east pacific', 'PAC'),
    ('pacific-antarctic', 'PAC'),
    ('pacific', 'PAC'),
)

_NOISE_WORDS: frozenset[str] = frozenset({
    'region', 'offshore', 'near', 'the', 'coast', 'north', 'south', 'east', 'west',
    'central', 'northern', 'southern', 'eastern', 'western', 'islands', 'island',
    'sea', 'ridge', 'trench', 'rise', 'basin', 'of', 'km', 'and', 'area', 'border',
    'earthquake',
})

# Realistic global seismic zones for offline synthetic events: (place, region, mag_bias, deep_prob)
_SYNTH_ZONES: tuple[tuple[str, str, float, float], ...] = (
    ('42 km ESE of Kushiro, Japan', 'JAPAN', 0.35, 0.35),
    ('12 km W of Ridgecrest, CA', 'CA', -0.35, 0.05),
    ('88 km S of Sand Point, Alaska', 'AK', 0.20, 0.25),
    ('Offshore Bio-Bio, Chile', 'CHILE', 0.45, 0.35),
    ('Kermadec Islands', 'NZ', 0.30, 0.45),
    ('South of Fiji Islands', 'FIJI', 0.30, 0.65),
    ('95 km ENE of Neiafu, Tonga', 'TONGA', 0.35, 0.55),
    ('120 km W of Tobelo, Indonesia', 'IDN', 0.30, 0.40),
    ('15 km S of Guanica, Puerto Rico', 'PR', -0.25, 0.15),
    ('10 km SW of Volcano, Hawaii', 'HI', -0.35, 0.10),
    ('45 km SSW of Oaxaca, Mexico', 'MEX', 0.15, 0.25),
    ('30 km S of Lima, Peru', 'PERU', 0.20, 0.35),
    ('50 km E of Hinatuan, Philippines', 'PH', 0.25, 0.35),
    ('5 km N of Grindavik, Iceland', 'ISL', -0.25, 0.05),
    ('24 km E of Hualien, Taiwan', 'TWN', 0.20, 0.25),
    ('38 km NE of Rabaul, Papua New Guinea', 'PNG', 0.25, 0.35),
    ('64 km WSW of Port-Vila, Vanuatu', 'VUT', 0.20, 0.40),
    ('18 km NW of Tonopah, NV', 'NV', -0.35, 0.05),
)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(ch for ch in nfkd if unicodedata.category(ch) != 'Mn')


def extract_region_label(place: str | None) -> str:
    """Convert a USGS ``properties.place`` string to a compact uppercase label (<= 5 chars).

    Examples:
      - ``"42 km ESE of Kushiro, Japan"`` -> ``"JAPAN"``
      - ``"12 km W of Ridgecrest, CA"`` -> ``"CA"``
      - ``"88 km S of Sand Point, Alaska"`` -> ``"AK"``
      - ``"Offshore Bio-Bio, Chile"`` -> ``"CHILE"``
      - ``"Kermadec Islands"`` -> ``"NZ"``
      - ``"South of Fiji Islands"`` -> ``"FIJI"``
    """
    if not place:
        return ''

    cleaned = ' '.join(_strip_accents(place).strip().split())
    if not cleaned:
        return ''

    lower_full = cleaned.lower()

    # Check exact comma-delimited suffix first so "Ontario, CA" resolves to "CA", not Canada.
    suffix = ''
    if ',' in cleaned:
        suffix = cleaned.rsplit(',', 1)[1].strip()
        suffix_lower = suffix.lower()
        if suffix_lower in _EXACT_REGION_MAP:
            return _EXACT_REGION_MAP[suffix_lower]
        for keyword, label in _KEYWORD_REGION_RULES:
            if keyword in suffix_lower:
                return label

    # Check full string against exact map and ordered geographic keywords.
    if lower_full in _EXACT_REGION_MAP:
        return _EXACT_REGION_MAP[lower_full]
    for keyword, label in _KEYWORD_REGION_RULES:
        if keyword in lower_full:
            return label

    # Clean fallback: take trailing segment, drop noise words, emit <= 5 ASCII letters.
    tail = suffix if suffix else cleaned
    of_match = re.search(r'\bof\s+(.+)$', tail, flags=re.IGNORECASE)
    if of_match:
        tail = of_match.group(1)

    tokens = re.findall(r'[A-Za-z]+', tail)
    for tok in tokens:
        if tok.lower() not in _NOISE_WORDS:
            return tok.upper()[:5]
    if tokens:
        return tokens[0].upper()[:5]
    return ''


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
    """State for an earthquake waveform currently being traced."""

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
    """Minimalist color specification for the multi-trace helicorder."""

    is_light: bool
    bg: tuple[float, float, float]
    tick_color: tuple[float, float, float]
    trace_calm: tuple[float, float, float]
    trace_mod: tuple[float, float, float]
    trace_peak: tuple[float, float, float]
    cursor_calm: tuple[float, float, float]
    cursor_hot: tuple[float, float, float]
    cursor_glow: tuple[float, float, float]
    badge_label: tuple[float, float, float]
    badge_mag_low: tuple[float, float, float]
    badge_mag_mid: tuple[float, float, float]
    badge_mag_high: tuple[float, float, float]


_OBSIDIAN_THEME = _ThemeSpec(
    is_light=False,
    bg=(0.0, 0.0, 0.0),
    tick_color=(26.0, 26.0, 30.0),
    trace_calm=(195.0, 194.0, 188.0),
    trace_mod=(255.0, 148.0, 38.0),
    trace_peak=(255.0, 52.0, 38.0),
    cursor_calm=(255.0, 246.0, 212.0),
    cursor_hot=(255.0, 255.0, 245.0),
    cursor_glow=(255.0, 174.0, 68.0),
    badge_label=(215.0, 212.0, 205.0),
    badge_mag_low=(255.0, 168.0, 52.0),
    badge_mag_mid=(255.0, 134.0, 36.0),
    badge_mag_high=(255.0, 62.0, 44.0),
)

_PAPER_THEME = _ThemeSpec(
    is_light=True,
    bg=(224.0, 218.0, 202.0),
    tick_color=(178.0, 172.0, 158.0),
    trace_calm=(38.0, 38.0, 42.0),
    trace_mod=(206.0, 88.0, 22.0),
    trace_peak=(216.0, 32.0, 30.0),
    cursor_calm=(206.0, 42.0, 32.0),
    cursor_hot=(238.0, 28.0, 24.0),
    cursor_glow=(216.0, 96.0, 56.0),
    badge_label=(44.0, 42.0, 38.0),
    badge_mag_low=(184.0, 94.0, 18.0),
    badge_mag_mid=(204.0, 74.0, 18.0),
    badge_mag_high=(210.0, 28.0, 28.0),
)

_THEMES: dict[str, _ThemeSpec] = {
    'amber_drum': _OBSIDIAN_THEME,
    'dark': _OBSIDIAN_THEME,
    'paper_drum': _PAPER_THEME,
}


def parse_usgs_geojson(payload: Any, max_events: int = 60) -> list[SeismicEvent]:
    """Parse a USGS GeoJSON FeatureCollection into a newest/largest interleaved queue.

    Extracts ``properties.mag`` (float), ``properties.time`` (ms epoch),
    ``properties.place`` (raw location + short uppercase region label), and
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

        raw_place = props.get('place')
        place_str = raw_place.strip() if isinstance(raw_place, str) else ''
        region_str = extract_region_label(place_str)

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
                region=region_str,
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


def _measure_compact_text(text: str) -> int:
    """Measure pixel width of a string rendered with compact 3x5 glyph advances."""
    if not text:
        return 0
    width = 0
    for ch in text:
        if ch == '.':
            width += 2
        elif ch == ' ':
            width += 2
        elif ch.upper() in FONT_3X5:
            width += 4
    return max(0, width - 1)


def _smoothstep(u: float) -> float:
    u_clamped = max(0.0, min(1.0, u))
    return u_clamped * u_clamped * (3.0 - 2.0 * u_clamped)


class Seismograph(Screensaver):
    """Minimalist multi-trace helicorder seismograph driven by live USGS earthquake data."""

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

        # Display geometry: native 64x32 (4 parallel helicorder tracks) and 32x16 (2 tracks)
        w = int(self._width)
        h = int(self._height)
        self._trace_len: int = max(4, w - 1)  # 63 on 64w (x = 0..62), 31 on 32w (x = 0..30)
        self._x_head: int = self._trace_len - 1  # Live glowing write-head at x = 62 (or 30)
        self._tick_spacing: int = 16 if w >= 48 else 8

        if h >= 24:
            self._num_tracks: int = 4
            if h == 32:
                self._track_baselines: tuple[int, ...] = (7, 13, 19, 25)
            else:
                top_y = max(6, round(h * 0.21))
                bot_y = min(h - 6, round(h * 0.79))
                self._track_baselines = tuple(
                    int(round(v)) for v in np.linspace(top_y, bot_y, 4)
                )
            self._track_intensities: tuple[float, ...] = (0.24, 0.42, 0.65, 1.00)
            self._track_thermal_boost: tuple[float, ...] = (0.34, 0.24, 0.16, 0.0)
        elif h >= 12:
            self._num_tracks = 2
            if h == 16:
                self._track_baselines = (6, 12)
            else:
                top_y = max(5, round(h * 0.36))
                bot_y = min(h - 4, round(h * 0.74))
                self._track_baselines = (top_y, bot_y)
            self._track_intensities = (0.48, 1.00)
            self._track_thermal_boost = (0.22, 0.0)
        else:
            self._num_tracks = 1
            self._track_baselines = (h // 2,)
            self._track_intensities = (1.00,)
            self._track_thermal_boost = (0.0,)

        # Symmetric peak excursion headroom (6.0 px on 64x32 -> 13px peak-to-peak S-waves!)
        if len(self._track_baselines) >= 2:
            spacing = float(self._track_baselines[1] - self._track_baselines[0])
            bottom_room = float(h - 1 - self._track_baselines[-1])
            top_room = float(self._track_baselines[0])
            self._max_amp: float = max(2.0, min(spacing, bottom_room + 0.5, top_room))
        else:
            self._max_amp = max(1.5, float(h - 1) * 0.42)
        self._amp_scale: float = self._max_amp / 6.0

        # Telemetry badge sizing mode
        self._badge_full: bool = w >= 48 and h >= 24
        self._badge_compact: bool = (not self._badge_full) and w >= 24 and h >= 14

        # Private RNG so global random state is untouched
        self._rng: random.Random = random.Random()
        self._synth_counter: int = 0

        # Background feed synchronization
        self._queue_lock: threading.Lock = threading.Lock()
        self._live_queue: deque[SeismicEvent] = deque()
        self._seen_feed_ids: set[str] = set()
        self._stop_event: threading.Event | None = None
        self._fetch_thread: threading.Thread | None = None

        # Preallocated rendering buffers
        self._work: NDArray[np.float32] = np.zeros((h, w, 3), dtype=np.float32)
        self._frame: NDArray[np.uint8] = np.zeros((h, w, 3), dtype=np.uint8)
        self._trace_lut: NDArray[np.float32] = np.zeros((256, 3), dtype=np.float32)
        self._y_col: NDArray[np.int32] = np.arange(h, dtype=np.int32)[:, np.newaxis]

        # Unified continuous helicorder history buffer across all stacked tracks.
        # Slice k*trace_len .. (k+1)*trace_len corresponds to Track k (0=oldest top, -1=live bottom).
        # Shifting left by 1 feeds x=0 of Track k seamlessly into x=trace_len-1 of Track k-1!
        self._total_cols: int = self._num_tracks * self._trace_len
        self._disp_buf: NDArray[np.float32] = np.zeros(self._total_cols, dtype=np.float32)
        self._env_buf: NDArray[np.float32] = np.zeros(self._total_cols, dtype=np.float32)

        # Simulation state
        self._sim_time: float = 0.0
        self._scroll_accum: float = 0.0
        self._scroll_cols: int = 0
        self._active_quake: _ActiveQuake | None = None
        self._next_event_time: float = 1.6
        self._micro_phase: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._micro_noise: float = 0.0
        self._pending_disp: float = 0.0
        self._pending_env: float = 0.0
        self._has_pending: bool = False
        self._tip_disp: float = 0.0
        self._tip_flare: float = 0.0

        # Telemetry corner badge state
        self._badge_mag_str: str = ''
        self._badge_region: str = ''
        self._badge_mag: float = 0.0
        self._badge_start_time: float = -100.0
        self._badge_hold_dur: float = 5.2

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
        self._next_event_time = 1.6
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
        self._badge_mag_str = ''
        self._badge_region = ''
        self._badge_mag = 0.0
        self._badge_start_time = -100.0
        self._badge_hold_dur = 5.2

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
        place: str = '',
    ) -> None:
        """Start a specific earthquake waveform immediately at the current sim time."""
        ev = SeismicEvent(
            event_id=event_id,
            magnitude=float(magnitude),
            time_ms=0,
            depth_km=max(0.0, float(depth_km)),
            place=place,
            region=extract_region_label(place),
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
                headers={'User-Agent': 'pifi-seismograph/2.0'},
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
        """Synthesize a realistic Gutenberg-Richter earthquake (M2.5 - M6.4) with region."""
        self._synth_counter += 1
        place, region, mag_bias, deep_prob = self._rng.choice(_SYNTH_ZONES)
        if first_event:
            mag = self._rng.uniform(4.4, 5.7)
        else:
            mag = 2.5 + self._rng.expovariate(1.08) + max(0.0, mag_bias * 0.5)
            while mag > 6.4:
                mag = 2.5 + self._rng.expovariate(1.08)
        if self._rng.random() < deep_prob:
            depth = self._rng.uniform(45.0, 240.0)
        else:
            depth = self._rng.uniform(5.0, 35.0)
        return SeismicEvent(
            event_id=f'synth-{self._synth_counter}',
            magnitude=round(mag, 1),
            time_ms=0,
            depth_km=round(depth, 1),
            place=place,
            region=region,
        )

    # ------------------------------------------------------------------
    # Waveform Synthesis & Simulation
    # ------------------------------------------------------------------

    def _seed_initial_traces(self) -> None:
        """Pre-populate upper historical tracks with realistic recent seismic history."""
        step_dt = 1.0 / (BASE_SCROLL_COLS_PER_SEC * self._scroll_speed)
        total = self._total_cols
        t_len = self._trace_len

        # Start with organic ambient microseisms across the entire helicorder timeline.
        noise = 0.0
        for col in range(total):
            t_back = -(total - 1 - col) * step_dt
            noise = 0.72 * noise + self._rng.uniform(-0.12, 0.12)
            self._disp_buf[col] = self._ambient_microseism(t_back, noise_override=noise)
            self._env_buf[col] = 0.0

        # Seed staggered, varied three-phase past quakes on upper historical tracks so frame 0
        # reads as a serene, balanced observatory helicorder with clean negative space.
        hist_specs: list[tuple[int, float, float]]
        if self._num_tracks >= 4:
            # (start_col, min_mag, max_mag) staggered across Track 0, Track 1, and Track 2
            hist_specs = [
                (int(t_len * 0.44), 4.0, 4.7),
                (t_len + int(t_len * 0.08), 3.3, 4.0),
                (2 * t_len + int(t_len * 0.32), 4.8, 5.5),
            ]
        elif self._num_tracks == 2:
            hist_specs = [(int(t_len * 0.14), 4.2, 5.0)]
        else:
            hist_specs = []

        for start_col, min_mag, max_mag in hist_specs:
            # Prefer a real USGS event if already queued; otherwise synthesize one in range.
            ev: SeismicEvent | None = None
            with self._queue_lock:
                if self._live_queue:
                    ev = self._live_queue[0]
                    self._live_queue.rotate(-1)
            if ev is None:
                ev = self._synthesize_event(first_event=False)
                if ev.magnitude < min_mag or ev.magnitude > max_mag:
                    ev = SeismicEvent(
                        event_id=ev.event_id,
                        magnitude=round(self._rng.uniform(min_mag, max_mag), 1),
                        time_ms=ev.time_ms,
                        depth_km=ev.depth_km,
                        place=ev.place,
                        region=ev.region,
                    )

            t_start = -(total - 1 - start_col) * step_dt
            quake = self._create_quake(ev, t_start)
            dur_cols = int(math.ceil(quake.total_dur / step_dt)) + 1
            # Keep seeded history cleanly inside the upper historical bands (before live track)
            max_hist_col = (self._num_tracks - 1) * t_len
            end_col = min(max_hist_col, start_col + dur_cols)

            # Sample 4 sub-steps per column (matching live peak-preserving capture)
            for col in range(max(0, start_col), end_col):
                t_col = -(total - 1 - col) * step_dt
                best_d = 0.0
                best_e = 0.0
                for sub in range(4):
                    d_q, e_q = self._evaluate_quake(quake, t_col + sub * (step_dt * 0.25))
                    if abs(d_q) >= abs(best_d):
                        best_d = d_q
                    if e_q > best_e:
                        best_e = e_q
                combined = float(self._disp_buf[col]) + best_d
                self._disp_buf[col] = max(-self._max_amp, min(self._max_amp, combined))
                self._env_buf[col] = max(float(self._env_buf[col]), best_e)

        self._tip_disp = float(self._disp_buf[-1])

    def _magnitude_to_amp(self, magnitude: float) -> float:
        """Map earthquake magnitude smoothly to pixel excursion (scaled for display height).

        Anchor points at 64x32 (max_amp = 6.0 px -> 13px peak-to-peak):
          M2.5 -> +-1.9 px
          M3.4 -> +-2.8 px
          M4.5 -> +-4.0 px
          M5.8 -> +-5.6 px
          M6.2+ -> +-6.0 px
        """
        if magnitude <= 2.5:
            amp64 = max(1.2, 1.9 - 0.6 * (2.5 - magnitude))
        elif magnitude <= 6.2:
            t = (magnitude - 2.5) / 3.7
            amp64 = 1.9 + 4.1 * (t ** 1.08)
        else:
            amp64 = 6.0
        return min(self._max_amp, amp64 * self._amp_scale)

    def _create_quake(self, event: SeismicEvent, start_time: float) -> _ActiveQuake:
        mag = event.magnitude
        mag_norm = max(0.0, min(1.0, (mag - 2.5) / 3.7))
        depth_factor = min(1.0, event.depth_km / 180.0)

        p_dur = max(0.95, min(1.65, 1.00 + 0.38 * depth_factor + self._rng.uniform(0.0, 0.24)))
        s_dur = max(1.9, min(3.8, 1.95 + 1.65 * mag_norm + self._rng.uniform(-0.12, 0.22)))
        coda_dur = max(1.8, min(3.6, 1.85 + 1.55 * mag_norm + self._rng.uniform(-0.12, 0.22)))

        peak_amp = self._magnitude_to_amp(mag)
        peak_energy = max(0.28, min(1.0, 0.28 + 0.72 * (mag_norm ** 0.88)))

        # Frequencies tuned to 7.5 px/s scroll rate for razor-sharp 1px needle peaks (zero boxy U-loops)
        f_p = self._rng.uniform(2.45, 2.85) + 0.12 * depth_factor
        f_s = self._rng.uniform(1.82, 2.16) - 0.12 * mag_norm
        f_c1 = f_s * self._rng.uniform(1.06, 1.20)
        f_c2 = f_s * self._rng.uniform(1.42, 1.62)
        f_c3 = f_s * self._rng.uniform(0.68, 0.82)

        return _ActiveQuake(
            event=event,
            start_time=start_time,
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

    def _begin_quake(self, event: SeismicEvent) -> None:
        quake = self._create_quake(event, self._sim_time)
        self._active_quake = quake

        # Update corner telemetry badge
        region = event.region if event.region else extract_region_label(event.place)
        self._badge_mag = event.magnitude
        self._badge_mag_str = f'M{event.magnitude:.1f}'
        self._badge_region = region
        self._badge_start_time = self._sim_time
        self._badge_hold_dur = max(4.6, min(6.0, quake.p_dur + quake.s_dur + 0.65))

        # Schedule next event with a calm unobstructed breather after coda
        quake_end = self._sim_time + quake.total_dur
        cadence_target = self._sim_time + self._rng.uniform(9.5, 15.0)
        calm_target = quake_end + self._rng.uniform(3.2, 5.8)
        self._next_event_time = max(cadence_target, calm_target)

    def _ambient_microseism(self, t: float, noise_override: float | None = None) -> float:
        p0, p1, p2, p3 = self._micro_phase
        swell = (
            0.22 * math.sin(math.tau * 0.31 * t + p0)
            + 0.18 * math.sin(math.tau * 0.67 * t + p1)
            + 0.14 * math.sin(math.tau * 1.37 * t + p2)
            + 0.11 * math.sin(math.tau * 2.51 * t + p3)
        )
        noise = self._micro_noise if noise_override is None else noise_override
        return (swell + noise * 1.15) * min(1.0, self._amp_scale)

    def _evaluate_quake(self, q: _ActiveQuake, t: float) -> tuple[float, float]:
        elapsed = t - q.start_time
        if elapsed < 0.0 or elapsed >= q.total_dur:
            return 0.0, 0.0

        # Phase 1: P-wave onset (sharp, higher frequency, ~28% peak amplitude)
        if elapsed < q.p_dur:
            u = elapsed / q.p_dur
            attack = min(1.0, u / 0.10)
            body = 0.72 + 0.28 * math.sin(math.pi * u)
            env = 0.28 * attack * body
            wave = (
                0.64 * math.sin(math.tau * q.f_p * elapsed + q.ph1)
                + 0.36 * math.sin(math.tau * (q.f_p * 1.37) * elapsed + q.ph2)
            )
            return q.peak_amp * env * wave, q.peak_energy * min(1.0, env * 1.60)

        # Phase 2: S-wave mainshock (sharp spiky needle excursions without flat-top clipping)
        s_elapsed = elapsed - q.p_dur
        if s_elapsed < q.s_dur:
            u = s_elapsed / q.s_dur
            s_attack = 1.0 - math.exp(-u * 13.0)
            s_shape = 0.42 + 0.58 * math.sin(math.pi * (u ** 0.68))
            s_env = s_attack * s_shape
            beat = 0.76 + 0.24 * math.cos(math.tau * 0.74 * s_elapsed + q.ph6)
            s_wave = (
                0.62 * math.sin(math.tau * q.f_s * s_elapsed + q.ph3)
                + 0.24 * math.sin(math.tau * (q.f_s * 1.52) * s_elapsed + q.ph4)
                + 0.14 * math.sin(math.tau * (q.f_s * 0.71) * s_elapsed + q.ph5)
            )
            p_tail = 0.18 * math.exp(-s_elapsed * 8.0) * math.sin(
                math.tau * q.f_p * elapsed + q.ph1
            )
            raw_s = 1.18 * s_env * beat * s_wave + p_tail
            # Subtle peak shaping preserves crisp 1px needle tips while bounding excursion
            disp = q.peak_amp * max(-1.02, min(1.02, raw_s))
            env_energy = q.peak_energy * min(1.0, 0.30 + 0.80 * s_env)
            return disp, env_energy

        # Phase 3: Coda tail (exponential decay settling back to quiet microseisms)
        c_elapsed = s_elapsed - q.s_dur
        u = c_elapsed / q.coda_dur
        coda_env = 0.45 * math.exp(-3.2 * u) * (1.0 - u * u * u)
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
        self._micro_noise = 0.72 * self._micro_noise + self._rng.uniform(-0.12, 0.12)

        # Trigger scheduled earthquake onset
        if self._active_quake is None and self._sim_time >= self._next_event_time:
            first_ev = self._synth_counter <= self._num_tracks and self._sim_time < 3.5
            self._begin_quake(self._dequeue_next_event(first_event=first_ev))

        # Evaluate instantaneous write-head displacement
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

        # Smooth write-head flare responds rapidly to tremor energy
        inst_energy = min(1.0, abs(disp) / max(1.0, self._max_amp))
        target_flare = min(1.0, 0.58 * quake_env + 0.50 * inst_energy)
        self._tip_flare = self._tip_flare * 0.65 + target_flare * 0.35

        # Peak-preserving sub-tick capture prevents S-wave spikes from aliasing between columns
        if not self._has_pending or abs(disp) >= abs(self._pending_disp):
            self._pending_disp = disp
            self._has_pending = True
        if quake_env > self._pending_env:
            self._pending_env = quake_env

        # Advance fractional scroll accumulator
        self._scroll_accum += dt * BASE_SCROLL_COLS_PER_SEC * self._scroll_speed
        while self._scroll_accum >= 1.0:
            self._scroll_accum -= 1.0
            self._shift_helicorder_column(self._pending_disp, self._pending_env)
            self._pending_disp = disp
            self._pending_env = quake_env
            self._has_pending = False

        # Live write-head column updates at full tick rate for crisp 30 FPS responsiveness
        self._disp_buf[-1] = self._tip_disp
        self._env_buf[-1] = max(quake_env, float(self._env_buf[-1]) * 0.85)

    def _shift_helicorder_column(self, new_disp: float, new_env: float) -> None:
        self._scroll_cols += 1
        # Single unified shift guarantees exact continuous wrapping across all tracks:
        # Track 3 left edge -> Track 2 right edge -> Track 1 right edge -> Track 0 right edge.
        self._disp_buf[:-1] = self._disp_buf[1:]
        self._disp_buf[-1] = new_disp
        self._env_buf[:-1] = self._env_buf[1:]
        self._env_buf[-1] = new_env

    # ------------------------------------------------------------------
    # LUT & Rendering
    # ------------------------------------------------------------------

    def _build_trace_lut(self) -> None:
        """Build 256-entry thermal trace ramp: bone-white -> signal amber -> vermilion-crimson."""
        th = self._theme
        c0 = np.array(th.trace_calm, dtype=np.float32)
        c1 = np.array(th.trace_mod, dtype=np.float32)
        c2 = np.array(th.trace_peak, dtype=np.float32)
        pivot = 0.44
        for i in range(256):
            e = i / 255.0
            if e <= pivot:
                a = e / pivot
                self._trace_lut[i] = c0 * (1.0 - a) + c1 * a
            else:
                a = (e - pivot) / (1.0 - pivot)
                self._trace_lut[i] = c1 * (1.0 - a) + c2 * a

    def _badge_alpha(self) -> float:
        """Compute smooth fade-in / hold / fade-out alpha for the USGS telemetry badge."""
        if not self._badge_mag_str:
            return 0.0
        elapsed = self._sim_time - self._badge_start_time
        if elapsed < 0.0:
            return 0.0
        fade_in = 0.45
        hold = self._badge_hold_dur
        fade_out = 0.85
        if elapsed < fade_in:
            u = elapsed / fade_in
            return 1.0 - (1.0 - u) ** 3
        if elapsed < fade_in + hold:
            return 1.0
        out_elapsed = elapsed - (fade_in + hold)
        if out_elapsed < fade_out:
            return 1.0 - _smoothstep(out_elapsed / fade_out)
        return 0.0

    def _badge_mag_color(self, magnitude: float) -> tuple[float, float, float]:
        th = self._theme
        if magnitude <= 3.8:
            return th.badge_mag_low
        if magnitude >= 5.5:
            return th.badge_mag_high
        if magnitude <= 4.7:
            a = (magnitude - 3.8) / 0.9
            c0, c1 = th.badge_mag_low, th.badge_mag_mid
        else:
            a = (magnitude - 4.7) / 0.8
            c0, c1 = th.badge_mag_mid, th.badge_mag_high
        return (
            c0[0] + (c1[0] - c0[0]) * a,
            c0[1] + (c1[1] - c0[1]) * a,
            c0[2] + (c1[2] - c0[2]) * a,
        )

    def _render_frame(self) -> None:
        th = self._theme
        w = int(self._width)
        h = int(self._height)

        # 1. Pure clean obsidian-black (or flat archival ivory) field
        self._work[:] = th.bg

        # 2. Whisper-subtle 1px scrolling time ticks along the very bottom edge (y = h - 1)
        spacing = self._tick_spacing
        first_tx = (spacing - (self._scroll_cols % spacing)) % spacing
        tick_xs = np.arange(first_tx, self._trace_len, spacing, dtype=np.int32)
        if tick_xs.size:
            self._work[h - 1, tick_xs] = th.tick_color

        # 3. Stacked parallel helicorder tracks drawn oldest -> newest (Track 0 -> live bottom)
        bg_arr = np.array(th.bg, dtype=np.float32)
        t_len = self._trace_len
        for idx in range(self._num_tracks):
            start = idx * t_len
            end = start + t_len
            self._draw_track(
                disp_k=self._disp_buf[start:end],
                env_k=self._env_buf[start:end],
                baseline_y=self._track_baselines[idx],
                intensity=self._track_intensities[idx],
                thermal_boost=self._track_thermal_boost[idx],
                is_live=(idx == self._num_tracks - 1),
                bg_arr=bg_arr,
            )

        # 4. Crisp glowing write-head cursor pixel at the live right edge
        self._draw_write_head(w, h)

        # 5. Minimalist top-left USGS telemetry readout (smoothly fades in/out per event)
        badge_alpha = self._badge_alpha()
        if badge_alpha > 0.005 and (self._badge_full or self._badge_compact):
            self._draw_telemetry_badge(w, h, badge_alpha)

        # Finalize uint8 RGB output buffer
        np.clip(self._work, 0.0, 255.0, out=self._work)
        np.copyto(self._frame, self._work, casting='unsafe')

    def _draw_track(
        self,
        disp_k: NDArray[np.float32],
        env_k: NDArray[np.float32],
        baseline_y: int,
        intensity: float,
        thermal_boost: float,
        is_live: bool,
        bg_arr: NDArray[np.float32],
    ) -> None:
        h = int(self._height)
        y_abs = np.clip(float(baseline_y) + disp_k, 0.0, float(h - 1))
        yi = np.rint(y_abs).astype(np.int32)

        yp = np.empty_like(yi)
        yp[0] = yi[0]
        yp[1:] = yi[:-1]

        # Continuous 1px vertical spans: zero broken dots, zero double-thick diagonals
        diff = yi - yp
        span_lo = np.where(diff > 1, yp + 1, yi)
        span_hi = np.where(diff < -1, yp - 1, yi)

        span_mask = (self._y_col >= span_lo[np.newaxis, :]) & (
            self._y_col <= span_hi[np.newaxis, :]
        )
        ys_idx, xs_idx = np.nonzero(span_mask)
        if not ys_idx.size:
            return

        env_p = env_k[xs_idx]
        dist_norm = np.clip(
            np.abs(ys_idx.astype(np.float32) - np.float32(baseline_y))
            / np.float32(max(1.0, self._max_amp)),
            0.0,
            1.0,
        )

        # Calm columns remain crisp bone-white; active shakes warm through amber into vermilion peaks
        active_flag = (env_p > 0.04).astype(np.float32)
        pixel_energy = np.clip(
            env_p * (0.42 + 0.80 * dist_norm)
            + np.maximum(0.0, dist_norm - 0.18) * 0.34 * active_flag,
            0.0,
            1.0,
        )
        lut_idx = (pixel_energy * 255.0).astype(np.int32)
        rgb = self._trace_lut[lut_idx]

        # Keep vertical connecting bridge strokes subtly lighter than sample crests for crisp waveforms
        is_crest = ys_idx == yi[xs_idx]
        bridge_scale = np.where(is_crest, 1.0, 0.84 if is_live else 0.82).astype(np.float32)

        if is_live:
            eff_alpha = bridge_scale
        else:
            # Preserve thermal amber/vermilion visibility on archived major earthquakes
            eff_alpha = np.minimum(0.84, intensity * (1.0 + thermal_boost * pixel_energy)) * bridge_scale

        a_col = eff_alpha[:, np.newaxis]
        if self._theme.is_light:
            # On flat archival paper, blend dim historical tracks smoothly toward ivory paper
            self._work[ys_idx, xs_idx] = (
                self._work[ys_idx, xs_idx] * (1.0 - a_col) + rgb * a_col
            )
        elif is_live:
            self._work[ys_idx, xs_idx] = rgb * a_col
        else:
            # On obsidian black, let brighter thermal scars shine cleanly without darkening overlaps
            shaded = rgb * a_col + bg_arr * (1.0 - a_col)
            self._work[ys_idx, xs_idx] = np.maximum(self._work[ys_idx, xs_idx], shaded)

    def _draw_write_head(self, width: int, height: int) -> None:
        th = self._theme
        ix = self._x_head
        iy = max(0, min(height - 1, int(round(self._track_baselines[-1] + self._tip_disp))))
        flare = self._tip_flare

        head_rgb = np.array(
            (
                th.cursor_calm[0] + (th.cursor_hot[0] - th.cursor_calm[0]) * flare,
                th.cursor_calm[1] + (th.cursor_hot[1] - th.cursor_calm[1]) * flare,
                th.cursor_calm[2] + (th.cursor_hot[2] - th.cursor_calm[2]) * flare,
            ),
            dtype=np.float32,
        )

        # Ultra-tight micro-glow around the live cursor dot on obsidian dark displays
        if not th.is_light:
            glow_rgb = np.array(th.cursor_glow, dtype=np.float32)
            glow_a = 0.10 + 0.22 * flare
            for ny, nx in ((iy - 1, ix), (iy + 1, ix), (iy, ix + 1)):
                if 0 <= ny < height and 0 <= nx < width:
                    self._work[ny, nx] = np.maximum(self._work[ny, nx], glow_rgb * glow_a)

        self._work[iy, ix] = head_rgb

    def _draw_telemetry_badge(self, width: int, height: int, alpha: float) -> None:
        th = self._theme
        mag_str = self._badge_mag_str
        region = self._badge_region if self._badge_full else ''

        bx = 1
        by = 1 if self._badge_full else 0

        full_text = f'{mag_str} {region}' if region else mag_str
        text_w = _measure_compact_text(full_text)
        # Drop region if it would overflow the display width
        if region and bx + text_w >= width - 1:
            region = ''
            full_text = mag_str
            text_w = _measure_compact_text(full_text)

        if text_w <= 0 or bx + text_w > width:
            return

        # Clean 1px matte padding backdrop strictly behind the glyphs so labels stay crisp
        # even if Track 0 has an upward peak passing underneath.
        pad_x0 = max(0, bx - 1)
        pad_x1 = min(width, bx + text_w + 1)
        pad_y0 = max(0, by - 1)
        pad_y1 = min(height, by + 6)

        bg_col = np.array(th.bg, dtype=np.float32)
        self._work[pad_y0:pad_y1, pad_x0:pad_x1] = (
            self._work[pad_y0:pad_y1, pad_x0:pad_x1] * (1.0 - alpha) + bg_col * alpha
        )

        mag_col = np.array(self._badge_mag_color(self._badge_mag), dtype=np.float32)
        lbl_col = np.array(th.badge_label, dtype=np.float32)

        cursor = self._draw_compact_text(mag_str, bx, by, mag_col, alpha, width, height)
        if region:
            # 2px extra space after trailing 1px glyph gap = crisp 3px word gap
            self._draw_compact_text(region, cursor + 2, by, lbl_col, alpha, width, height)

    def _draw_compact_text(
        self,
        text: str,
        x: int,
        y: int,
        color: NDArray[np.float32],
        alpha: float,
        width: int,
        height: int,
    ) -> int:
        cursor = x
        inv_a = 1.0 - alpha
        for ch in text:
            if ch == '.':
                px, py = cursor, y + 4
                if 0 <= px < width and 0 <= py < height:
                    self._work[py, px] = self._work[py, px] * inv_a + color * alpha
                cursor += 2
                continue
            if ch == ' ':
                cursor += 2
                continue
            pattern = FONT_3X5.get(ch.upper())
            if pattern is None:
                continue
            for dy, row in enumerate(pattern):
                py = y + dy
                if py < 0 or py >= height:
                    continue
                for dx, px_on in enumerate(row):
                    if px_on:
                        px = cursor + dx
                        if 0 <= px < width:
                            self._work[py, px] = self._work[py, px] * inv_a + color * alpha
            cursor += 4
        return cursor
