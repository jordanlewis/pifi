"""
NYC Subway Live Map Screensaver (Massimo Vignelli / Control-Tower Edition).

A 64x32-native (scaling cleanly to 32x16) diagrammatic live NYC subway map
combining Massimo Vignelli's iconic 1972 / 2025 octilinear (0/45/90 deg) track
geometry and official MTA trunk colors with a dark-glass control-tower
interlocking board aesthetic. Anchored at Prospect Pl & Washington Ave in
Prospect Heights, Brooklyn, driven by real live MTA GTFS-Realtime feeds
(non-blocking background thread) with an immediate realistic synthetic
simulation fallback and cinematic parabolic zoom-out -> pan -> zoom-in camera.
"""

from __future__ import annotations

# Work around protobuf C extension compatibility issues with Python 3.12+.
# Must be set before google.transit / protobuf is imported anywhere.
import os

os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
import random
import threading
import time
from typing import Any

from google.transit import gtfs_realtime_pb2
import numpy as np
from numpy.typing import NDArray
import requests

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver
from pifi.screensaver.textutils import FONT_3X5

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
DEFAULT_LIVE_DATA = True
DEFAULT_UPDATE_INTERVAL = 20.0
DEFAULT_DWELL_DURATION = 12.0
DEFAULT_SHOW_LABELS = True
DEFAULT_HOME_ONLY = False
DEFAULT_TICK_SLEEP = 0.033

TRANSITION_DURATION = 2.5
ACQUIRE_DURATION = 2.2
OVERVIEW_DWELL_INITIAL = 3.0
OVERVIEW_HOLD_AFTER_PULLOUT = 1.4
OVERVIEW_PAN_MIN_SEC = 2.8
OVERVIEW_PAN_MAX_SEC = 6.2
OVERVIEW_ZOOM = 3.55
FETCH_TIMEOUT_SEC = 6.0
LIVE_DATA_STALE_SEC = 180.0
EVENT_SPOTLIGHT_COOLDOWN_SEC = 48.0
ARRIVAL_RIPPLE_DURATION = 1.6

# Home anchor: Prospect Pl & Washington Ave, Prospect Heights, Brooklyn
HOME_POS: tuple[float, float] = (147.0, 190.0)

# Public MTA GTFS-Realtime endpoints (no API key required).
# Note: nyct%2Fgtfs includes 1/2/3/4/5/6/7/GS (MTA retired the separate gtfs-7 endpoint).
MTA_FEED_URLS: tuple[str, ...] = (
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-ace',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-bdfm',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-g',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-jz',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-l',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-nqrw',
)

# ---------------------------------------------------------------------------
# Official MTA Vignelli color palette (lifted slightly for pure-black LED pop)
# ---------------------------------------------------------------------------
TRUNK_COLORS: dict[str, tuple[int, int, int]] = {
    'RED': (238, 53, 46),
    'GREEN': (0, 165, 68),
    'BLUE': (18, 118, 232),
    'ORANGE': (255, 108, 25),
    'YELLOW': (252, 204, 15),
    'LIME': (112, 202, 68),
    'SILVER': (184, 190, 198),
    'PURPLE': (192, 68, 196),
    'BROWN': (178, 118, 62),
    'SHUTTLE': (200, 205, 214),
}

ROUTE_TRUNK: dict[str, str] = {
    '1': 'RED', '2': 'RED', '3': 'RED',
    '4': 'GREEN', '5': 'GREEN', '6': 'GREEN',
    'A': 'BLUE', 'C': 'BLUE', 'E': 'BLUE',
    'B': 'ORANGE', 'D': 'ORANGE', 'F': 'ORANGE', 'M': 'ORANGE',
    'N': 'YELLOW', 'Q': 'YELLOW', 'R': 'YELLOW', 'W': 'YELLOW',
    'G': 'LIME',
    'L': 'SILVER',
    '7': 'PURPLE',
    'J': 'BROWN', 'Z': 'BROWN',
    'FS': 'SHUTTLE', 'GS': 'SHUTTLE',
}

ROUTE_COLORS: dict[str, tuple[int, int, int]] = {
    route: TRUNK_COLORS[trunk] for route, trunk in ROUTE_TRUNK.items()
}

# Painter priority for track lines (higher drawn on top)
TRUNK_PRIORITY: dict[str, int] = {
    'BROWN': 1,
    'ORANGE': 2,
    'YELLOW': 3,
    'BLUE': 4,
    'LIME': 5,
    'GREEN': 6,
    'RED': 7,
    'PURPLE': 8,
    'SILVER': 9,
    'SHUTTLE': 10,
}

# Ambient dark-glass Vignelli geography palette (visible on 7-bit LED & terminal)
WATER_COLOR = np.array([9.0, 26.0, 54.0], dtype=np.float32)
SHORE_COLOR = np.array([22.0, 56.0, 102.0], dtype=np.float32)
PARK_COLOR = np.array([8.0, 30.0, 16.0], dtype=np.float32)
PARK_EDGE_COLOR = np.array([16.0, 52.0, 28.0], dtype=np.float32)
BRIDGE_DECK_COLOR = np.array([50.0, 60.0, 76.0], dtype=np.float32)
BRIDGE_TOWER_COLOR = np.array([86.0, 98.0, 118.0], dtype=np.float32)

# Routes whose official MTA circular bullets use dark glyphs on bright fills
DARK_TEXT_ROUTES: frozenset[str] = frozenset({'N', 'Q', 'R', 'W', 'G'})

# Crisp 5x5 symmetric Vignelli directional arrow glyphs for 3P Follow-Cam bound-for headings
DIR_ARROW_GLYPHS: dict[str, list[list[int]]] = {
    '^': [
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 0, 1, 0, 1],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ],
    'v': [
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [1, 0, 1, 0, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
    ],
    '>': [
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0],
    ],
    '<': [
        [0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ],
}

# Authentic bound-for direction arrow + terminus for each route: (dir=-1, dir=+1)
ROUTE_HEADSIGNS: dict[str, tuple[str, str]] = {
    '1': ('^242 ST', 'vSO FERRY'),
    '2': ('^WAKEFIELD', 'vFLATBUSH'),
    '3': ('^148 ST', 'vNEW LOTS'),
    '4': ('^WOODLAWN', 'vUTICA AV'),
    '5': ('^DYRE AV', 'vFLATBUSH'),
    '6': ('^PELHAM BY', 'vBK BRIDGE'),
    'A': ('^207 ST', 'vLEFFERTS'),
    'C': ('^168 ST', 'vEUCLID AV'),
    'E': ('vWTC', '>JAMAICA'),
    'B': ('^145 ST', 'vBRIGHTON'),
    'D': ('^NORWOOD', 'vCONEY ISL'),
    'F': ('>JAMAICA', 'vCONEY ISL'),
    'M': ('^FORST HLS', '>MID VIL'),
    'N': ('^ASTORIA', 'vCONEY ISL'),
    'Q': ('^96 ST', 'vCONEY ISL'),
    'R': ('>FORST HLS', 'vBAY RIDGE'),
    'W': ('^ASTORIA', 'vWHITEHALL'),
    'G': ('^COURT SQ', 'vCHURCH AV'),
    'L': ('<8 AV', '>CANARSIE'),
    '7': ('<HUDSON YD', '>FLUSHING'),
    'J': ('vBROAD ST', '>JAMAICA'),
    'Z': ('vBROAD ST', '>JAMAICA'),
    'FS': ('^FRANKLIN', 'vPRSPCT PK'),
    'GS': ('<TIMES SQ', '>GRND CTRL'),
}

# Iconic NYC bridge spans across the East River (x0, y0, x1, y1) — strict octilinear!
# Drawn over water & beneath track lines so trains visibly cross bridges vs tunnels.
BRIDGE_SEGMENTS: tuple[tuple[float, float, float, float], ...] = (
    # Queensboro Bridge (flanking N/W crossing across East River & Roosevelt Island)
    (96.0, 84.0, 114.0, 84.0),
    (96.0, 88.0, 114.0, 88.0),
    # Williamsburg Bridge (flanking M / J / Z crossing from Delancey to Marcy)
    (96.0, 134.0, 115.0, 134.0),
    (96.0, 140.0, 115.0, 140.0),
    # Manhattan Bridge (45 deg diagonal flanking Orange B/D & Yellow N/Q spans)
    (97.0, 140.0, 114.0, 157.0),
    (95.0, 154.0, 112.0, 171.0),
    # Brooklyn Bridge (iconic neighbor just south of Manhattan Bridge)
    (94.0, 157.0, 108.0, 171.0),
)

# Subtle stone/steel bridge tower piers near shorelines (visible when zoomed in)
BRIDGE_TOWERS: tuple[tuple[float, float], ...] = (
    (98.0, 86.0), (112.0, 86.0),
    (98.0, 137.0), (113.0, 137.0),
    (98.0, 148.0), (112.0, 162.0),
    (97.0, 160.0), (106.0, 169.0),
)


# ---------------------------------------------------------------------------
# Octilinear NYC Vignelli Track Topology
# Every consecutive vertex pair is strictly 0 deg (dy=0), 90 deg (dx=0),
# or exact 45 deg (abs(dx) == abs(dy)).
# ---------------------------------------------------------------------------
# Each waypoint: (wx, wy, gtfs_parent_stop_id | None, is_express_stop)
Waypoint = tuple[int, int, str | None, bool]

_ROUTE_WAYPOINTS: dict[str, list[Waypoint]] = {
    '1': [
        (77, 18, '101', True),
        (77, 24, '104', False),
        (77, 28, '107', False),
        (77, 34, '110', False),
        (77, 38, '112', True),
        (77, 44, '113', False),
        (77, 48, '114', False),
        (77, 54, '115', False),
        (77, 58, '116', True),
        (77, 64, '118', False),
        (77, 70, '120', True),
        (77, 74, '121', False),
        (77, 78, '123', True),
        (77, 82, '124', False),
        (77, 86, '125', True),
        (77, 92, '126', False),
        (77, 98, '127', True),
        (77, 106, '128', True),
        (77, 110, '129', False),
        (77, 114, '130', False),
        (77, 120, '132', True),
        (77, 128, '133', False),
        (77, 134, '134', False),
        (77, 138, '135', False),
        (77, 144, '136', False),
        (77, 148, '137', True),
        (77, 154, '138', False),
        (77, 157, '139', False),
        (77, 160, '142', True),
    ],
    '2': [
        (87, 18, '201', True),
        (87, 26, '208', False),
        (87, 32, '213', True),
        (87, 38, '218', False),
        (87, 42, '222', True),
        (85, 44, '221', True),
        (85, 52, '224', False),
        (85, 58, '225', True),
        (85, 62, '227', False),
        (77, 70, '120', True),
        (77, 78, '123', True),
        (77, 98, '127', True),
        (77, 106, '128', True),
        (77, 120, '132', True),
        (77, 148, '137', True),
        (77, 151, '228', False),
        (77, 154, '229', True),
        (77, 158, '230', False),
        (97, 178, '231', False),
        (103, 184, '232', True),
        (111, 184, '233', False),
        (119, 184, '234', True),
        (129, 184, '235', True),   # Atlantic Ave - Barclays Center
        (135, 190, '236', False),  # Bergen St
        (141, 196, '237', False),  # Grand Army Plaza
        (143, 198, None, False),
        (148, 198, '238', False),  # Eastern Pkwy - Brooklyn Museum
        (155, 198, '239', True),   # Franklin Ave - Medgar Evers
        (161, 204, '241', False),  # President St
        (161, 208, '242', False),  # Sterling St
        (161, 212, '243', False),  # Winthrop St
        (161, 216, '244', True),   # Church Ave
        (161, 220, '245', False),  # Beverly Rd
        (161, 223, '246', False),  # Newkirk Ave
        (161, 228, '247', True),   # Flatbush Ave - Brooklyn College
    ],
    '3': [
        (85, 46, '301', True),
        (85, 49, '302', False),
        (85, 52, '224', False),
        (85, 58, '225', True),
        (85, 62, '227', False),
        (77, 70, '120', True),
        (77, 78, '123', True),
        (77, 98, '127', True),
        (77, 106, '128', True),
        (77, 120, '132', True),
        (77, 148, '137', True),
        (77, 151, '228', False),
        (77, 154, '229', True),
        (77, 158, '230', False),
        (97, 178, '231', False),
        (103, 184, '232', True),
        (111, 184, '233', False),
        (119, 184, '234', True),
        (129, 184, '235', True),   # Atlantic Ave - Barclays Center
        (135, 190, '236', False),  # Bergen St
        (141, 196, '237', False),  # Grand Army Plaza
        (143, 198, None, False),
        (148, 198, '238', False),  # Eastern Pkwy - Brooklyn Museum
        (155, 198, '239', True),   # Franklin Ave - Medgar Evers
        (165, 198, '248', False),  # Nostrand Ave
        (173, 198, '249', False),  # Kingston Ave
        (181, 198, '250', True),   # Crown Hts - Utica Ave
        (191, 198, '251', False),  # Sutter Ave - Rutland
        (195, 198, '252', False),  # Saratoga Ave
        (199, 198, '253', False),  # Rockaway Ave
        (203, 198, '254', False),  # Junius St
        (207, 198, '255', False),  # Pennsylvania Ave
        (211, 198, '256', False),  # Van Siclen Ave
        (215, 198, '257', True),   # New Lots Ave
    ],
    '4': [
        (91, 20, '401', True),
        (91, 30, '406', False),
        (91, 38, '409', False),
        (91, 46, '414', True),
        (91, 50, '415', True),
        (91, 54, '416', False),
        (91, 58, '621', True),
        (91, 74, '626', True),
        (91, 86, '629', True),
        (91, 98, '631', True),
        (91, 120, '635', True),
        (91, 148, '640', True),
        (91, 154, '418', True),
        (91, 158, '419', False),
        (91, 162, '420', True),
        (111, 182, '423', True),   # Borough Hall (Green)
        (119, 182, '234', True),   # Nevins St
        (131, 182, '235', True),   # Atlantic Ave - Barclays Center
        (145, 196, None, False),   # Parallel express past Bergen / GAP
        (148, 196, '238', False),  # Parallel express beside Eastern Pkwy
        (155, 196, '239', True),   # Franklin Ave - Medgar Evers
        (181, 196, '250', True),   # Crown Hts - Utica Ave
    ],
    '5': [
        (97, 20, '501', True),
        (97, 28, '503', False),
        (97, 36, '505', False),
        (91, 42, None, False),
        (91, 50, '415', True),
        (91, 58, '621', True),
        (91, 74, '626', True),
        (91, 86, '629', True),
        (91, 98, '631', True),
        (91, 120, '635', True),
        (91, 148, '640', True),
        (91, 154, '418', True),
        (91, 158, '419', False),
        (91, 162, '420', True),
        (111, 182, '423', True),
        (119, 182, '234', True),
        (131, 182, '235', True),   # Atlantic Ave - Barclays Center
        (145, 196, None, False),
        (155, 196, '239', True),   # Franklin Ave - Medgar Evers
        (163, 204, '241', False),
        (163, 208, '242', False),
        (163, 212, '243', False),
        (163, 216, '244', True),
        (163, 222, '246', False),
        (163, 228, '247', True),   # Flatbush Ave - Brooklyn College
    ],
    '6': [
        (105, 22, '601', True),
        (105, 30, '608', False),
        (105, 36, '613', False),
        (97, 44, '617', False),
        (91, 50, '619', False),
        (91, 58, '621', True),
        (91, 62, '622', False),
        (91, 66, '623', False),
        (91, 70, '625', False),
        (91, 74, '626', True),
        (91, 78, '627', False),
        (91, 82, '628', False),
        (91, 86, '629', True),
        (91, 92, '630', False),
        (91, 98, '631', True),
        (91, 105, '632', False),
        (91, 110, '633', False),
        (91, 115, '634', False),
        (91, 120, '635', True),
        (91, 125, '636', False),
        (91, 129, '637', False),
        (91, 134, '638', False),
        (91, 138, '639', True),
        (91, 148, '640', True),
    ],
    'A': [
        (73, 20, 'A02', True),
        (73, 30, 'A06', False),
        (73, 38, 'A09', True),
        (73, 48, 'A12', True),
        (73, 58, 'A15', True),
        (73, 86, 'A24', True),
        (73, 98, 'A27', True),
        (73, 106, 'A28', True),
        (73, 120, 'A31', True),
        (73, 128, 'A32', True),
        (73, 138, 'A34', True),
        (73, 148, 'A36', True),
        (73, 154, 'A38', True),
        (93, 154, None, False),
        (105, 166, 'A40', False),
        (113, 174, 'A41', True),
        (119, 180, 'A42', True),   # Hoyt-Schermerhorn
        (165, 180, 'A46', True),   # Nostrand Ave
        (181, 180, 'A48', True),   # Utica Ave
        (197, 180, 'A51', True),   # Broadway Jct
        (213, 180, 'A55', True),   # Euclid Ave
        (221, 180, 'A59', False),
        (225, 180, 'A61', True),   # Rockaway Blvd
        (233, 180, 'A63', False),
        (241, 180, 'A65', True),   # Ozone Park - Lefferts
    ],
    'C': [
        (73, 38, 'A09', True),
        (73, 43, 'A10', False),
        (73, 48, 'A12', True),
        (73, 53, 'A14', False),
        (73, 58, 'A15', True),
        (73, 62, 'A16', False),
        (73, 66, 'A17', False),
        (73, 70, 'A18', False),
        (73, 73, 'A19', False),
        (73, 76, 'A20', False),
        (73, 79, 'A21', False),
        (73, 82, 'A22', False),
        (73, 86, 'A24', True),
        (73, 92, 'A25', False),
        (73, 98, 'A27', True),
        (73, 106, 'A28', True),
        (73, 113, 'A30', False),
        (73, 120, 'A31', True),
        (73, 128, 'A32', True),
        (73, 134, 'A33', False),
        (73, 138, 'A34', True),
        (73, 148, 'A36', True),
        (73, 154, 'A38', True),
        (93, 154, None, False),
        (105, 166, 'A40', False),
        (113, 174, 'A41', True),
        (119, 180, 'A42', True),   # Hoyt-Schermerhorn
        (131, 180, 'A43', False),  # Lafayette Ave
        (141, 180, 'A44', False),  # Clinton-Washington Ave (C)
        (153, 180, 'A45', True),   # Franklin Ave (C / S)
        (165, 180, 'A46', True),   # Nostrand Ave
        (173, 180, 'A47', False),  # Kingston-Throop
        (181, 180, 'A48', True),   # Utica Ave
        (187, 180, 'A49', False),  # Ralph Ave
        (192, 180, 'A50', False),  # Rockaway Ave
        (197, 180, 'A51', True),   # Broadway Jct
        (202, 180, 'A52', False),
        (206, 180, 'A53', False),
        (210, 180, 'A54', False),
        (213, 180, 'A55', True),   # Euclid Ave
    ],
    'E': [
        (73, 154, 'E01', True),
        (73, 138, 'A34', True),
        (73, 134, 'A33', False),
        (73, 128, 'A32', True),
        (73, 120, 'A31', True),
        (73, 113, 'A30', False),
        (73, 106, 'A28', True),
        (73, 98, 'A27', True),
        (73, 92, 'A25', False),
        (85, 92, 'F12', False),
        (91, 92, 'F11', True),
        (126, 92, 'F09', True),    # Court Sq - 23 St
        (136, 92, 'G21', True),    # Queens Plaza
        (138, 94, None, False),
        (152, 94, 'G19', False),
        (178, 94, 'G14', True),    # Jackson Hts - Roosevelt Ave
        (202, 118, 'G08', True),   # Forest Hills - 71 Ave
        (214, 130, 'F06', True),   # Kew Gardens - Union Tpke
        (220, 136, 'F05', False),
        (228, 144, 'G06', True),   # Sutphin Blvd - Archer
        (236, 144, 'G05', True),   # Jamaica Center
    ],
    'B': [
        (73, 48, 'A12', True),
        (73, 53, 'A14', False),
        (73, 58, 'A15', True),
        (73, 66, 'A17', False),
        (73, 73, 'A19', False),
        (73, 79, 'A21', False),
        (73, 86, 'A24', True),
        (75, 88, None, False),
        (85, 88, 'D14', True),
        (85, 94, 'D15', True),
        (85, 98, 'D16', True),
        (85, 106, 'D17', True),
        (85, 128, 'D20', True),
        (85, 130, 'D21', True),
        (91, 136, 'D22', False),
        (117, 162, None, False),   # Manhattan Bridge (Orange)
        (117, 176, 'R30', True),   # DeKalb Ave
        (127, 186, 'D24', True),   # Atlantic Ave - Barclays Center
        (137, 196, 'D25', True),   # 7th Ave (B/Q)
        (149, 208, 'D26', True),   # Prospect Park (B/Q/S)
        (151, 210, None, False),
        (151, 218, 'D28', True),   # Church Ave
        (151, 224, 'D31', True),   # Newkirk Plaza
        (151, 232, 'D35', True),   # Kings Hwy
        (151, 240, 'D38', True),   # Sheepshead Bay
        (151, 246, 'D39', True),   # Brighton Beach
    ],
    'D': [
        (83, 20, 'D01', True),
        (83, 30, 'D06', False),
        (83, 38, 'D11', True),
        (73, 48, 'D13', True),
        (73, 58, 'A15', True),
        (73, 86, 'A24', True),
        (75, 88, None, False),
        (85, 88, 'D14', True),
        (85, 94, 'D15', True),
        (85, 98, 'D16', True),
        (85, 106, 'D17', True),
        (85, 128, 'D20', True),
        (85, 130, 'D21', True),
        (91, 136, 'D22', False),
        (117, 162, None, False),   # Manhattan Bridge (Orange)
        (117, 176, 'R30', True),   # DeKalb Ave
        (127, 186, 'R31', True),   # Atlantic Ave - Barclays Center
        (121, 192, None, False),
        (121, 220, 'R36', True),   # 36 St (4th Ave Express)
        (121, 224, 'B12', False),
        (131, 234, 'B16', False),
        (137, 240, 'B20', False),
        (143, 246, 'D43', True),   # Coney Island
    ],
    'F': [
        (240, 132, 'F01', True),
        (228, 132, 'F03', False),
        (212, 132, 'F06', True),   # Kew Gardens
        (200, 120, 'G08', True),   # Forest Hills
        (176, 96, 'G14', True),    # Jackson Hts
        (128, 96, None, False),
        (116, 84, 'B04', False),   # 21 St - Queensbridge
        (104, 84, 'B06', False),   # Roosevelt Island
        (89, 84, 'B08', True),     # Lex / 63 St
        (85, 88, 'B10', False),    # 57 St / 6 Ave
        (85, 94, 'D15', True),
        (85, 98, 'D16', True),
        (85, 106, 'D17', True),
        (85, 113, 'D18', False),
        (85, 120, 'D19', True),
        (85, 128, 'D20', True),
        (85, 130, 'D21', True),
        (89, 130, 'F14', False),
        (95, 136, 'F15', True),    # Delancey / Essex
        (95, 146, 'F16', False),   # East Broadway
        (109, 160, 'F18', False),  # York St
        (109, 174, 'A41', True),   # Jay St - MetroTech
        (109, 186, 'F20', False),  # Bergen St
        (109, 192, 'F21', False),  # Carroll St
        (109, 198, 'F22', False),  # Smith - 9 Sts
        (117, 206, 'F23', True),   # 4 Ave - 9 St
        (123, 212, 'F24', True),   # 7 Ave (Park Slope)
        (129, 218, 'F25', False),  # 15 St - Prospect Park
        (132, 221, 'F26', False),
        (135, 224, 'F27', True),   # Church Ave
        (135, 232, 'F32', False),
        (135, 238, 'F35', True),   # Kings Hwy
        (143, 246, 'D43', True),   # Coney Island
    ],
    'M': [
        (202, 118, 'G08', True),
        (190, 106, 'G11', False),
        (178, 94, 'G14', True),
        (164, 94, 'G16', False),
        (152, 94, 'G19', False),
        (138, 94, None, False),
        (136, 92, 'G21', True),
        (126, 92, 'F09', True),
        (91, 92, 'F11', True),
        (85, 92, 'F12', False),
        (85, 94, 'D15', True),
        (85, 98, 'D16', True),
        (85, 106, 'D17', True),
        (85, 113, 'D18', False),
        (85, 120, 'D19', True),
        (85, 128, 'D20', True),
        (85, 130, 'D21', True),
        (91, 136, 'M18', True),    # Essex St
        (122, 136, 'M16', True),   # Marcy Ave (Williamsburg Bridge)
        (132, 136, 'M13', False),
        (140, 136, 'M12', False),
        (148, 136, 'M11', True),   # Myrtle Ave
        (156, 144, 'M09', False),
        (164, 144, 'M08', True),   # Myrtle - Wyckoff
        (172, 144, 'M05', False),
        (180, 144, 'M04', False),
        (186, 144, 'M01', True),   # Middle Village
    ],
    'N': [
        (158, 62, 'R01', True),    # Astoria - Ditmars
        (152, 68, 'R03', False),
        (146, 74, 'R05', False),
        (140, 80, 'R06', False),
        (134, 86, 'R09', True),    # Queensboro Plaza
        (91, 86, 'R11', True),     # Lex / 59 St
        (86, 86, 'R13', False),
        (81, 86, 'R14', True),     # 57 St / 7 Ave
        (81, 98, 'R16', True),     # Times Sq - 42 St
        (81, 104, None, False),
        (83, 106, 'R17', True),    # 34 St - Herald Sq
        (83, 114, None, False),
        (89, 120, 'R20', True),    # 14 St - Union Sq
        (89, 126, None, False),
        (83, 132, None, False),
        (83, 140, 'R23', True),    # Canal St
        (115, 172, None, False),   # Manhattan Bridge (Yellow)
        (115, 178, 'R30', True),   # DeKalb Ave
        (125, 188, 'R31', True),   # Atlantic Ave - Barclays Center
        (119, 194, 'R32', False),
        (119, 220, 'R36', True),   # 36 St
        (119, 232, 'R41', True),   # 59 St
        (125, 238, 'N02', False),
        (133, 246, 'N06', False),
        (143, 246, 'D43', True),   # Coney Island
    ],
    'Q': [
        (95, 70, 'Q05', True),     # 96 St (2nd Ave)
        (95, 74, 'Q04', False),    # 86 St
        (95, 78, 'Q03', False),    # 72 St
        (91, 82, 'B08', True),     # Lex / 63 St
        (85, 82, None, False),
        (81, 86, 'R14', True),     # 57 St / 7 Ave
        (81, 98, 'R16', True),     # Times Sq - 42 St
        (81, 104, None, False),
        (83, 106, 'R17', True),    # 34 St - Herald Sq
        (83, 114, None, False),
        (89, 120, 'R20', True),    # 14 St - Union Sq
        (89, 126, None, False),
        (83, 132, None, False),
        (83, 140, 'Q01', True),    # Canal St
        (115, 172, None, False),   # Manhattan Bridge (Yellow)
        (115, 178, 'R30', True),   # DeKalb Ave
        (125, 188, 'D24', True),   # Atlantic Ave - Barclays Center
        (135, 198, 'D25', True),   # 7th Ave (B/Q)
        (147, 210, 'D26', True),   # Prospect Park (B/Q/S)
        (149, 212, None, False),
        (149, 215, 'D27', False),  # Parkside Ave
        (149, 218, 'D28', True),   # Church Ave
        (149, 221, 'D29', False),  # Beverley Rd
        (149, 224, 'D31', True),   # Newkirk Plaza
        (149, 228, 'D33', False),  # Ave J
        (149, 232, 'D35', True),   # Kings Hwy
        (149, 236, 'D37', False),  # Neck Rd
        (149, 240, 'D38', True),   # Sheepshead Bay
        (149, 246, 'D39', True),   # Brighton Beach
        (143, 246, 'D43', True),   # Coney Island
    ],
    'R': [
        (202, 118, 'G08', True),
        (190, 106, 'G11', False),
        (178, 94, 'G14', True),
        (164, 94, 'G16', False),
        (152, 94, 'G19', False),
        (138, 94, None, False),
        (136, 92, 'G21', True),
        (130, 86, None, False),
        (91, 86, 'R11', True),
        (86, 86, 'R13', False),
        (81, 86, 'R14', True),
        (81, 92, 'R15', False),
        (81, 98, 'R16', True),
        (81, 104, None, False),
        (83, 106, 'R17', True),
        (83, 110, 'R18', False),
        (83, 114, 'R19', False),
        (89, 120, 'R20', True),
        (89, 126, 'R21', False),
        (83, 132, 'R22', False),
        (83, 140, 'R23', True),
        (83, 148, 'R24', False),
        (83, 152, 'R25', False),
        (83, 156, 'R26', False),
        (83, 160, 'R27', True),    # Whitehall St
        (101, 178, 'R28', False),  # Court St (Montague Tunnel)
        (111, 178, 'R29', True),   # Jay St - MetroTech
        (115, 178, 'R30', True),   # DeKalb Ave
        (125, 188, 'R31', True),   # Atlantic Ave - Barclays Center
        (119, 194, 'R32', False),  # Union St
        (119, 202, 'R33', True),   # 9 St
        (119, 208, 'R34', False),  # Prospect Ave
        (119, 214, 'R35', False),  # 25 St
        (119, 220, 'R36', True),   # 36 St
        (119, 226, 'R39', False),
        (119, 232, 'R41', True),   # 59 St
        (119, 238, 'R43', False),
        (119, 246, 'R45', True),   # Bay Ridge - 95 St
    ],
    'W': [
        (158, 62, 'R01', True),
        (152, 68, 'R03', False),
        (146, 74, 'R05', False),
        (134, 86, 'R09', True),
        (91, 86, 'R11', True),
        (86, 86, 'R13', False),
        (81, 86, 'R14', True),
        (81, 92, 'R15', False),
        (81, 98, 'R16', True),
        (81, 104, None, False),
        (83, 106, 'R17', True),
        (83, 114, 'R19', False),
        (89, 120, 'R20', True),
        (89, 126, 'R21', False),
        (83, 132, 'R22', False),
        (83, 140, 'R23', True),
        (83, 148, 'R24', False),
        (83, 152, 'R25', False),
        (83, 160, 'R27', True),
    ],
    'G': [
        (126, 98, 'G22', True),    # Court Sq
        (126, 104, 'G24', False),
        (126, 112, 'G26', False),  # Greenpoint Ave
        (126, 116, 'G28', False),  # Nassau Ave
        (126, 120, 'G29', True),   # Metropolitan Ave (L)
        (126, 134, 'G30', False),  # Broadway
        (142, 150, 'G31', False),  # Flushing Ave
        (152, 160, 'G32', False),  # Myrtle - Willoughby
        (164, 172, None, False),
        (164, 176, 'G33', True),   # Bedford - Nostrand
        (153, 176, 'G34', False),  # Classon Ave
        (143, 176, 'G35', False),  # Clinton - Washington Ave (G)
        (131, 176, 'G36', False),  # Fulton St
        (119, 176, 'A42', True),   # Hoyt - Schermerhorn
        (111, 184, None, False),
        (111, 186, 'F20', False),  # Bergen St
        (111, 192, 'F21', False),  # Carroll St
        (111, 198, 'F22', False),  # Smith - 9 Sts
        (119, 206, 'F23', True),   # 4 Ave - 9 St
        (125, 212, 'F24', True),   # 7 Ave (Park Slope)
        (131, 218, 'F25', False),  # 15 St - Prospect Park
        (137, 224, 'F27', True),   # Church Ave
    ],
    'L': [
        (73, 120, 'L01', True),    # 8 Ave (14 St)
        (85, 120, 'L02', True),    # 6 Ave
        (91, 120, 'L03', True),    # 14 St - Union Sq
        (94, 120, 'L05', False),   # 3 Ave
        (96, 120, 'L06', False),   # 1 Ave
        (118, 120, 'L08', True),   # Bedford Ave
        (126, 120, 'L10', True),   # Lorimer St (G)
        (134, 120, 'L11', False),  # Graham Ave
        (140, 120, 'L12', False),  # Grand St
        (145, 125, 'L13', False),  # Montrose
        (150, 130, 'L14', False),  # Morgan Ave
        (156, 136, 'L15', False),  # Jefferson St
        (160, 140, 'L16', False),  # DeKalb Ave
        (164, 144, 'L17', True),   # Myrtle - Wyckoff
        (170, 150, 'L19', False),
        (176, 156, 'L20', False),
        (184, 164, 'L21', False),
        (197, 177, 'L22', True),   # Broadway Jct
        (197, 187, 'L24', False),
        (197, 197, 'L26', False),  # Livonia Ave
        (197, 207, 'L28', False),
        (197, 216, 'L29', True),   # Canarsie - Rockaway Pkwy
    ],
    '7': [
        (69, 98, '726', True),     # 34 St - Hudson Yards
        (77, 98, '725', True),     # Times Sq - 42 St
        (85, 98, '724', True),     # 5 Ave - Bryant Pk
        (91, 98, '723', True),     # Grand Central - 42 St
        (114, 98, '721', False),   # Vernon - Jackson
        (120, 98, '720', False),
        (126, 98, '719', True),    # Court Sq
        (134, 90, '718', True),    # Queensboro Plaza
        (144, 90, '716', False),
        (152, 90, '714', False),
        (168, 90, '712', True),    # 61 St - Woodside
        (178, 90, '710', True),    # 74 St - Broadway
        (186, 90, '708', False),
        (194, 90, '707', True),    # Junction Blvd
        (204, 90, '705', False),
        (212, 90, '702', True),    # Mets - Willets Point
        (224, 90, '701', True),    # Flushing - Main St
    ],
    'J': [
        (87, 160, 'M23', True),    # Broad St
        (87, 154, 'M22', True),    # Fulton St
        (87, 148, 'M21', True),    # Chambers St
        (87, 142, 'M20', False),   # Canal St
        (91, 138, 'M18', True),    # Delancey / Essex
        (122, 138, 'M16', True),   # Marcy Ave
        (130, 138, 'M14', False),
        (138, 138, 'M12', False),
        (148, 138, 'M11', True),   # Myrtle Ave
        (158, 148, 'J30', False),
        (168, 158, 'J29', False),
        (178, 168, 'J28', False),
        (188, 178, 'J27', True),   # Broadway Jct
        (197, 178, None, False),
        (205, 170, 'J21', False),
        (213, 162, 'J15', True),   # Woodhaven Blvd
        (221, 154, 'J12', False),
        (229, 146, 'G06', True),   # Sutphin Blvd - Archer
        (237, 146, 'G05', True),   # Jamaica Center
    ],
    'Z': [
        (87, 160, 'M23', True),
        (87, 154, 'M22', True),
        (87, 148, 'M21', True),
        (87, 142, 'M20', False),
        (91, 138, 'M18', True),
        (122, 138, 'M16', True),
        (148, 138, 'M11', True),
        (188, 178, 'J27', True),
        (197, 178, None, False),
        (213, 162, 'J15', True),
        (229, 146, 'G06', True),
        (237, 146, 'G05', True),
    ],
    'FS': [
        (153, 180, 'S01', True),   # Franklin Ave (C)
        (153, 188, 'S03', True),   # Park Pl (1 block from home!)
        (153, 197, 'S04', True),   # Botanic Garden (2/3/4/5)
        (153, 206, None, False),
        (151, 208, 'D26', True),   # Prospect Park (B/Q)
    ],
    'GS': [
        (77, 100, '902', True),    # Times Sq - 42 St
        (91, 100, '901', True),    # Grand Central - 42 St
    ],
}

# Major transfer / neighborhood station nodes (shown subtly when zoomed in)
MAJOR_STATIONS: tuple[tuple[float, float, str], ...] = (
    # Prospect Heights & Immediate Neighbors
    (129.0, 184.0, 'BARCLAYS'),
    (127.0, 186.0, 'BARCLAYS'),
    (125.0, 188.0, 'BARCLAYS'),
    (131.0, 182.0, 'BARCLAYS'),
    (135.0, 190.0, 'BERGEN'),
    (141.0, 196.0, 'GRAND ARMY'),
    (148.0, 198.0, 'EASTERN PKWY'),
    (155.0, 198.0, 'FRANKLIN 23'),
    (155.0, 196.0, 'FRANKLIN 45'),
    (153.0, 180.0, 'FRANKLIN C'),
    (153.0, 188.0, 'PARK PL'),
    (153.0, 197.0, 'BOTANIC'),
    (141.0, 180.0, 'CLINTON WASH C'),
    (143.0, 176.0, 'CLINTON WASH G'),
    (137.0, 196.0, '7 AVE B'),
    (135.0, 198.0, '7 AVE Q'),
    (149.0, 208.0, 'PROSPECT PK'),
    (147.0, 210.0, 'PROSPECT PK'),
    (119.0, 180.0, 'HOYT SCHERM'),
    (119.0, 176.0, 'HOYT SCHERM'),
    (117.0, 176.0, 'DEKALB'),
    (115.0, 178.0, 'DEKALB'),
    (113.0, 174.0, 'JAY ST'),
    (165.0, 180.0, 'NOSTRAND'),
    (181.0, 198.0, 'UTICA'),
    (123.0, 212.0, '7 AVE F'),
    # Manhattan & Queens Iconic Hubs
    (77.0, 98.0, 'TIMES SQ'),
    (81.0, 98.0, 'TIMES SQ'),
    (73.0, 98.0, 'PORT AUTH'),
    (85.0, 98.0, 'BRYANT PK'),
    (91.0, 98.0, 'GRAND CTRL'),
    (77.0, 106.0, 'PENN STA'),
    (85.0, 106.0, 'HERALD SQ'),
    (83.0, 106.0, 'HERALD SQ'),
    (73.0, 120.0, '14 ST 8 AVE'),
    (77.0, 120.0, '14 ST 7 AVE'),
    (85.0, 120.0, '14 ST 6 AVE'),
    (91.0, 120.0, 'UNION SQ'),
    (89.0, 120.0, 'UNION SQ'),
    (73.0, 128.0, 'W 4 ST'),
    (85.0, 128.0, 'W 4 ST'),
    (83.0, 140.0, 'CANAL ST'),
    (91.0, 138.0, 'DELANCEY'),
    (73.0, 154.0, 'FULTON'),
    (77.0, 154.0, 'FULTON'),
    (91.0, 154.0, 'FULTON'),
    (73.0, 86.0, 'COLUMBUS CIR'),
    (77.0, 86.0, 'COLUMBUS CIR'),
    (91.0, 86.0, 'LEX 59'),
    (118.0, 120.0, 'BEDFORD'),
    (126.0, 120.0, 'LORIMER / METRO'),
    (122.0, 138.0, 'MARCY'),
    (164.0, 144.0, 'MYRTLE WYCKOFF'),
    (197.0, 180.0, 'BWAY JCT'),
    (126.0, 98.0, 'COURT SQ'),
    (134.0, 90.0, 'QUEENSBORO'),
    (134.0, 86.0, 'QUEENSBORO'),
    (178.0, 94.0, 'JACKSON HTS'),
)

# Concise Vignelli-friendly station names for live arrival callouts (parent_stop_id -> label)
STOP_NAMES: dict[str, str] = {
    # Prospect Heights, Crown Heights & Downtown Brooklyn
    '235': 'BARCLAYS', 'D24': 'BARCLAYS', 'R31': 'BARCLAYS',
    '236': 'BERGEN', 'F20': 'BERGEN',
    '237': 'GRND ARMY',
    '238': 'E PKWY',
    '239': 'FRANKLIN', 'A45': 'FRANKLIN', 'S01': 'FRANKLIN',
    'S03': 'PARK PL',
    'S04': 'BOTANIC',
    'D25': '7 AV', 'F24': '7 AV',
    'D26': 'PRSPCT PK',
    'A44': 'CLINT WSH', 'G35': 'CLINT WSH',
    'A43': 'LAFAYETTE',
    'A42': 'HOYT SCH',
    'G36': 'FULTON', 'G34': 'CLASSON', 'G33': 'BED NOST',
    'R30': 'DEKALB',
    'A41': 'JAY ST', 'R29': 'JAY ST',
    '232': 'BORO HALL', '423': 'BORO HALL', 'R28': 'COURT ST',
    '234': 'NEVINS', '233': 'HOYT ST',
    '241': 'PRESIDENT', '242': 'STERLING', '244': 'CHURCH AV', '247': 'FLATBUSH',
    '248': 'NOSTRAND', 'A46': 'NOSTRAND',
    '249': 'KINGSTON', '250': 'UTICA AV', 'A48': 'UTICA AV', '257': 'NEW LOTS',
    'D28': 'CHURCH AV', 'D31': 'NEWKIRK', 'D35': 'KINGS HWY', 'D39': 'BRIGHTON', 'D43': 'CONEY ISL',
    'F21': 'CARROLL', 'F22': 'SMITH 9', 'F23': '4 AV 9 ST', 'F27': 'CHURCH AV',
    'R33': '9 ST', 'R36': '36 ST', 'R41': '59 ST', 'R45': 'BAY RIDGE',
    # Williamsburg, Bushwick & Queens
    'L08': 'BEDFORD', 'L10': 'LORIMER', 'G29': 'METRO AV', 'L11': 'GRAHAM',
    'L17': 'MYRTLE', 'M08': 'MYRTLE', 'L22': 'BWAY JCT', 'A51': 'BWAY JCT', 'J27': 'BWAY JCT',
    'M16': 'MARCY AV', 'M11': 'MYRTLE AV', 'G26': 'GREENPT',
    '719': 'COURT SQ', 'G22': 'COURT SQ', 'F09': 'COURT SQ',
    '718': 'QNSBORO', 'R09': 'QNSBORO', 'G21': 'QNS PLAZA',
    '712': 'WOODSIDE', '710': '74 ST', 'G14': 'JCKSN HTS', '707': 'JUNCTION',
    '702': 'WILLETS', '701': 'FLUSHING', 'G08': 'FORST HLS', 'F06': 'KEW GDNS',
    'G05': 'JAMAICA', 'R01': 'ASTORIA',
    # Manhattan, Harlem & The Bronx
    '127': 'TIMES SQ', 'R16': 'TIMES SQ', '725': 'TIMES SQ', '902': 'TIMES SQ', 'A27': '42 ST',
    '631': 'GRND CTRL', '723': 'GRND CTRL', '901': 'GRND CTRL',
    'D16': 'BRYANT PK', '724': 'BRYANT PK', '726': 'HUDSON YD',
    '128': 'PENN STA', 'A28': 'PENN STA', 'R17': 'HERALD SQ', 'D17': 'HERALD SQ',
    '635': 'UNION SQ', 'R20': 'UNION SQ', 'L03': 'UNION SQ',
    '132': '14 ST', 'A31': '14 ST', 'D19': '14 ST', 'L01': '14 ST 8', 'L06': '1 AV',
    'A32': 'W 4 ST', 'D20': 'W 4 ST', 'D21': 'BWAY LAF',
    'A34': 'CANAL ST', 'R23': 'CANAL ST', 'Q01': 'CANAL ST', 'M18': 'DELANCEY', 'F15': 'DELANCEY',
    '137': 'CHAMBERS', 'A36': 'CHAMBERS', 'M21': 'CHAMBERS', '640': 'BK BRIDGE',
    'A38': 'FULTON', '229': 'FULTON', '418': 'FULTON', 'M22': 'FULTON',
    'E01': 'WTC', '142': 'SO FERRY', '420': 'BOWL GRN', 'R27': 'WHITEHALL', 'M23': 'BROAD ST',
    'A24': '59 ST', '125': '59 ST', 'R14': '57 ST', 'R11': 'LEX 59', '629': '59 ST', 'B08': 'LEX 63',
    '123': '72 ST', 'Q03': '72 ST', '626': '86 ST', 'Q04': '86 ST', '120': '96 ST', 'Q05': '96 ST',
    '116': '116 ST', 'A15': '125 ST', '225': '125 ST', '621': '125 ST',
    'A12': '145 ST', 'D13': '145 ST', '301': '148 ST', 'A09': '168 ST', 'A06': '181 ST', 'A02': '207 ST',
    '112': '168 ST', '107': 'DYCKMAN', '104': '215 ST', '101': '242 ST',
    '415': '149 ST', '414': 'YANKEE ST', '409': 'BURNSIDE', '406': 'KINGSBDG', '401': 'WOODLAWN',
    '221': '149 ST', '222': '3 AV 149', '218': 'W FARMS', '213': 'PELHAM PK', '208': 'GUN HILL', '201': 'WAKEFIELD',
    '505': 'GUN HILL', '503': 'BAYCHSTR', '501': 'DYRE AV',
    '619': '3 AV 138', '617': 'HUNTS PT', '613': 'PARKCHSTR', '608': 'ZEREGA', '601': 'PELHAM BY',
    'D11': '161 ST', 'D06': 'FORDHAM', 'D01': 'NORWOOD',
    # Additional Outer Brooklyn & Queens stops
    'A55': 'EUCLID AV', 'A61': 'ROCKAWAY', 'A65': 'LEFFERTS',
    'L26': 'LIVONIA', 'L29': 'CANARSIE', 'M01': 'MID VIL', 'J15': 'WOODHAVEN',
    'D38': 'SHEEPSHD', 'F35': 'KINGS HWY', 'B06': 'ROOSVLT', 'B04': 'QNSBRDG',
}


@dataclass(frozen=True)
class TrackSegment:
    """Single octilinear track segment in world space."""

    x0: float
    y0: float
    x1: float
    y1: float
    color: tuple[int, int, int]
    priority: int
    trunk: str


@dataclass(frozen=True)
class RouteTrack:
    """Precomputed octilinear polyline and stop-distance lookup for a route."""

    route: str
    trunk: str
    color: tuple[int, int, int]
    points: NDArray[np.float32]        # (N, 2) world coordinates
    cum_dist: NDArray[np.float32]      # (N,) cumulative arc length
    total_len: float
    stop_dist: dict[str, float]        # parent_stop_id -> distance along polyline
    stop_list: tuple[tuple[float, str, bool], ...]  # (dist, stop_id, is_express)
    is_express_route: bool

    def sample(self, dist: float, direction: int = 1) -> tuple[float, float, float, float]:
        """Return (wx, wy, ux, uy) at arc-length ``dist`` along the polyline."""
        if self.total_len <= 0.0 or len(self.points) < 2:
            return float(self.points[0, 0]), float(self.points[0, 1]), 1.0, 0.0
        d = max(0.0, min(self.total_len, dist))
        idx = int(np.searchsorted(self.cum_dist, d, side='right')) - 1
        idx = max(0, min(len(self.points) - 2, idx))
        d0 = float(self.cum_dist[idx])
        d1 = float(self.cum_dist[idx + 1])
        span = max(1e-6, d1 - d0)
        frac = (d - d0) / span
        x0, y0 = float(self.points[idx, 0]), float(self.points[idx, 1])
        x1, y1 = float(self.points[idx + 1, 0]), float(self.points[idx + 1, 1])
        wx = x0 + (x1 - x0) * frac
        wy = y0 + (y1 - y0) * frac
        vx = x1 - x0
        vy = y1 - y0
        norm = math.hypot(vx, vy)
        if norm > 1e-6:
            ux = (vx / norm) * (1.0 if direction >= 0 else -1.0)
            uy = (vy / norm) * (1.0 if direction >= 0 else -1.0)
        else:
            ux, uy = 1.0, 0.0
        return wx, wy, ux, uy


@dataclass
class LiveTrainSample:
    """Snapshot of a single real train parsed from MTA GTFS-Realtime."""

    trip_id: str
    route: str
    dist: float
    speed: float       # world units / sec (signed along polyline)
    direction: int     # +1 or -1
    dwelling: bool
    stop_id: str
    next_stop_id: str = ''
    eta_sec: float = 999.0
    # Ordered upcoming timetable: (dist, stop_id, arr_ts, dep_ts)
    schedule: tuple[tuple[float, str, float, float], ...] = ()
    leading_synthetic: bool = False  # True when schedule[0] was back-extrapolated ahead of first mapped stop


@dataclass
class TrainState:
    """Animated train state (either synthetic or driven by live MTA feeds)."""

    train_id: str
    route: str
    dist: float
    target_dist: float
    speed: float          # signed world units / sec
    direction: int        # +1 or -1
    wx: float = 0.0
    wy: float = 0.0
    ux: float = 1.0
    uy: float = 0.0
    dwelling: bool = False
    dwell_remaining: float = 0.0
    next_stop_idx: int = 0
    current_stop_id: str = ''
    next_stop_id: str = ''
    eta_sec: float = 999.0
    overtake_flash: float = 0.0
    is_live: bool = False
    schedule: tuple[tuple[float, str, float, float], ...] = ()
    cur_speed: float = 0.0
    last_seen_ts: float = 0.0


@dataclass
class ArrivalRipple:
    """Subtle, one-shot expanding diamond shimmer when a spotlighted train arrives."""

    wx: float
    wy: float
    color: tuple[int, int, int]
    start_t: float


@dataclass(frozen=True)
class CameraVista:
    """Named camera destination in world space."""

    key: str
    label: str
    cx: float
    cy: float
    zoom: float           # world units / pixel at reference 64x32 display
    accent_route: str = ''
    target_train_id: str = ''
    target_stop_id: str = ''
    follow_train: bool = False


# Initial Wide NYC Overview framing & sole persistent landmark: HOME (Prospect Heights)
VISTA_OVERVIEW = CameraVista(
    key='nyc_overview',
    label='NYC LIVE',
    cx=132.0,
    cy=148.0,
    zoom=OVERVIEW_ZOOM,
)

# Home uses exact 1.00 world-unit/pixel scaling for pixel-perfect
# 1:1 Vignelli octilinear alignment on 64x32 displays.
VISTA_HOME = CameraVista(
    key='home',
    label='PROSPECT',
    cx=143.5,
    cy=190.5,
    zoom=1.00,
)


def _simplify_collinear_points(coords: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Collapse consecutive collinear octilinear points into clean long strokes."""
    if len(coords) <= 2:
        return coords
    out: list[tuple[int, int]] = [coords[0]]
    for pt in coords[1:]:
        if pt == out[-1]:
            continue
        if len(out) >= 2:
            ax, ay = out[-2]
            bx, by = out[-1]
            cx, cy = pt
            dx1, dy1 = bx - ax, by - ay
            dx2, dy2 = cx - bx, cy - by
            # Same unit direction (cross == 0 and dot > 0)
            if (dx1 * dy2 - dy1 * dx2) == 0 and (dx1 * dx2 + dy1 * dy2) > 0:
                out[-1] = pt
                continue
        out.append(pt)
    return out


def _build_network() -> tuple[dict[str, RouteTrack], tuple[TrackSegment, ...]]:
    """Build RouteTrack objects and simplified deduplicated octilinear TrackSegments."""
    express_routes = {'2', '3', '4', '5', 'A', 'B', 'D', 'E', 'N', 'Q', 'Z'}
    tracks: dict[str, RouteTrack] = {}
    seg_map: dict[tuple[str, int, int, int, int], TrackSegment] = {}

    for route, waypoints in _ROUTE_WAYPOINTS.items():
        trunk = ROUTE_TRUNK[route]
        color = ROUTE_COLORS[route]
        prio = TRUNK_PRIORITY[trunk]

        pts = np.array([[w[0], w[1]] for w in waypoints], dtype=np.float32)
        cum = np.zeros(len(waypoints), dtype=np.float32)
        stop_dist: dict[str, float] = {}
        stop_list: list[tuple[float, str, bool]] = []

        for i, (wx, wy, stop_id, is_exp) in enumerate(waypoints):
            if i > 0:
                px, py = waypoints[i - 1][0], waypoints[i - 1][1]
                dx = wx - px
                dy = wy - py
                if not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
                    raise ValueError(
                        f"Non-octilinear segment on route {route}: ({px},{py}) -> ({wx},{wy})"
                    )
                cum[i] = cum[i - 1] + math.hypot(dx, dy)
            if stop_id is not None:
                d_val = float(cum[i])
                stop_dist[stop_id] = d_val
                stop_list.append((d_val, stop_id, is_exp))

        # Collapse collinear stop stubs into clean continuous octilinear strokes
        simplified = _simplify_collinear_points([(w[0], w[1]) for w in waypoints])
        for i in range(1, len(simplified)):
            a = simplified[i - 1]
            b = simplified[i]
            if b < a:
                a, b = b, a
            key = (trunk, a[0], a[1], b[0], b[1])
            if key not in seg_map:
                seg_map[key] = TrackSegment(
                    x0=float(a[0]),
                    y0=float(a[1]),
                    x1=float(b[0]),
                    y1=float(b[1]),
                    color=color,
                    priority=prio,
                    trunk=trunk,
                )

        tracks[route] = RouteTrack(
            route=route,
            trunk=trunk,
            color=color,
            points=pts,
            cum_dist=cum,
            total_len=float(cum[-1]),
            stop_dist=stop_dist,
            stop_list=tuple(stop_list),
            is_express_route=route in express_routes,
        )

    # Sort segments by painter priority so higher-priority trunks draw cleanly on top
    segments = tuple(sorted(seg_map.values(), key=lambda s: s.priority))
    return tracks, segments


ROUTE_TRACKS, TRACK_SEGMENTS = _build_network()

# Precomputed vectorized segment endpoint arrays for fast viewport culling
_SEG_X0 = np.array([s.x0 for s in TRACK_SEGMENTS], dtype=np.float32)
_SEG_Y0 = np.array([s.y0 for s in TRACK_SEGMENTS], dtype=np.float32)
_SEG_X1 = np.array([s.x1 for s in TRACK_SEGMENTS], dtype=np.float32)
_SEG_Y1 = np.array([s.y1 for s in TRACK_SEGMENTS], dtype=np.float32)
_SEG_MIN_X = np.minimum(_SEG_X0, _SEG_X1)
_SEG_MAX_X = np.maximum(_SEG_X0, _SEG_X1)
_SEG_MIN_Y = np.minimum(_SEG_Y0, _SEG_Y1)
_SEG_MAX_Y = np.maximum(_SEG_Y0, _SEG_Y1)
_SEG_COLORS = np.array([s.color for s in TRACK_SEGMENTS], dtype=np.float32)

_STATION_X = np.array([s[0] for s in MAJOR_STATIONS], dtype=np.float32)
_STATION_Y = np.array([s[1] for s in MAJOR_STATIONS], dtype=np.float32)


# ---------------------------------------------------------------------------
# MTA GTFS-Realtime Normalization & Parsing
# ---------------------------------------------------------------------------
def normalize_route_id(raw_route: str, sample_stop_ids: list[str] | None = None) -> str | None:
    """Normalize MTA GTFS-RT route_id to a mapped ROUTE_TRACKS key."""
    r = raw_route.strip().upper()
    if not r:
        return None
    if r.endswith('X') and len(r) == 2 and r[0] in ROUTE_TRACKS:
        r = r[0]
    if r == 'S':
        if sample_stop_ids:
            first = sample_stop_ids[0]
            if first.startswith('S0') or first.startswith('D26'):
                return 'FS'
            if first.startswith('90'):
                return 'GS'
        return 'GS'
    if r == 'H':
        return 'A'
    if r in ROUTE_TRACKS:
        return r
    return None


def strip_stop_direction(stop_id: str) -> str:
    """Strip trailing N/S direction suffix from an MTA GTFS stop_id."""
    s = stop_id.strip().upper()
    if len(s) >= 2 and s[-1] in ('N', 'S'):
        return s[:-1]
    return s


def _eval_live_schedule(
    schedule: tuple[tuple[float, str, float, float], ...],
    now_ts: float,
    direction: int,
) -> tuple[float, float, bool, str, str, float]:
    """Evaluate a live GTFS-RT multi-stop schedule at wall-clock ``now_ts``.

    Uses a gentle station-approach ease curve (50% linear + 50% smoothstep) so
    trains smoothly decelerate into platforms, dwell organically, and smoothly
    accelerate out toward the next stop without jerky speed jumps.

    Returns ``(dist, speed, dwelling, cur_stop_id, next_stop_id, eta_sec)``.
    """
    if not schedule:
        return 0.0, 0.0, True, '', '', 999.0

    # Before first scheduled point
    d0, sid0, arr0, _dep0 = schedule[0]
    if now_ts < arr0:
        return d0, 0.0, True, sid0, sid0, max(0.0, arr0 - now_ts)

    for i, (di, sidi, arri, depi) in enumerate(schedule):
        if sidi and arri <= now_ts < depi:
            next_sid = schedule[i + 1][1] if (i + 1) < len(schedule) else sidi
            return di, 0.0, True, sidi, (sidi or next_sid), 0.0
        if (i + 1) < len(schedule):
            dj, sidj, arrj, _depj = schedule[i + 1]
            if depi <= now_ts <= arrj and arrj > depi:
                span = max(1.0, arrj - depi)
                u = max(0.0, min(1.0, (now_ts - depi) / span))
                if sidi:
                    # Station-to-station: gentle 50% linear + 50% smoothstep accel/decel
                    e = 0.50 * u + 0.50 * (u * u * (3.0 - 2.0 * u))
                    de_du = 0.50 + 3.0 * u * (1.0 - u)
                else:
                    # Synthetic mid-tunnel leading leg: steady cruise into upcoming stop
                    e = u
                    de_du = 1.0
                dist = di + (dj - di) * e
                speed = ((dj - di) / span) * de_du
                speed = max(-0.65, min(0.65, speed))
                return dist, speed, False, sidi, sidj, max(0.0, arrj - now_ts)

    # Past final scheduled stop — rest calmly at terminus
    dl, sidl, _arrl, _depl = schedule[-1]
    del direction
    return dl, 0.0, True, sidl, sidl, 0.0


def parse_gtfs_feed_message(
    feed: Any,
    now_ts: float,
) -> list[LiveTrainSample]:
    """Parse a gtfs_realtime_pb2.FeedMessage into schedule-backed LiveTrainSamples.

    Retains each train's full upcoming stop-time schedule so the renderer can
    continuously animate departures, cruises, and station dwells against real
    wall-clock time instead of freezing between 20-30s polls.
    """
    vehicles: dict[str, tuple[str, int, int]] = {}
    for entity in getattr(feed, 'entity', ()):
        if entity.HasField('vehicle'):
            veh = entity.vehicle
            trip_id = veh.trip.trip_id if veh.HasField('trip') else ''
            if trip_id:
                stop_id = strip_stop_direction(veh.stop_id) if veh.stop_id else ''
                status = int(veh.current_status)
                ts = int(veh.timestamp)
                vehicles[trip_id] = (stop_id, status, ts)

    samples: list[LiveTrainSample] = []
    seen_trips: set[str] = set()

    for entity in getattr(feed, 'entity', ()):
        if not entity.HasField('trip_update'):
            continue
        tu = entity.trip_update
        trip_id = tu.trip.trip_id if tu.HasField('trip') else ''
        raw_route = tu.trip.route_id if tu.HasField('trip') else ''
        if not trip_id or trip_id in seen_trips:
            continue

        raw_stops = [
            strip_stop_direction(stu.stop_id)
            for stu in tu.stop_time_update
            if stu.stop_id
        ]
        route = normalize_route_id(raw_route, raw_stops)
        if route is None:
            continue
        track = ROUTE_TRACKS[route]

        # Build ordered sequence of (dist, stop_id, arrival_ts, departure_ts)
        raw_mapped: list[tuple[float, str, float, float]] = []
        for stu in tu.stop_time_update:
            if not stu.stop_id:
                continue
            parent = strip_stop_direction(stu.stop_id)
            if parent not in track.stop_dist:
                continue
            arr = float(stu.arrival.time) if stu.HasField('arrival') and stu.arrival.time > 0 else 0.0
            dep = float(stu.departure.time) if stu.HasField('departure') and stu.departure.time > 0 else 0.0
            if arr <= 0.0 and dep <= 0.0:
                continue
            if arr <= 0.0:
                arr = dep
            if dep <= 0.0:
                dep = arr
            if dep < arr:
                dep = arr
            d_val = track.stop_dist[parent]
            # Keep timestamps monotonic and skip duplicate consecutive stops
            if raw_mapped:
                prev_d, prev_sid, _prev_arr, prev_dep = raw_mapped[-1]
                if parent == prev_sid or abs(d_val - prev_d) < 0.05:
                    continue
                if arr < prev_dep:
                    arr = prev_dep
                if dep < arr:
                    dep = arr
            raw_mapped.append((d_val, parent, arr, dep))

        if not raw_mapped:
            continue

        # Determine travel direction along the route polyline
        direction = 1
        if len(raw_mapped) >= 2:
            delta_d = raw_mapped[-1][0] - raw_mapped[0][0]
            if delta_d < -0.1:
                direction = -1
        elif tu.stop_time_update and tu.stop_time_update[0].stop_id.endswith('N'):
            direction = -1

        # MTA GTFS-RT usually publishes arrival == departure; synthesize a subtle
        # ~10s station dwell window around each stop so trains organically pause at
        # platforms and depart smoothly on schedule instead of freezing or teleporting.
        mapped: list[list[Any]] = []
        n_stops = len(raw_mapped)
        for i, (d_i, sid_i, arr_i, dep_i) in enumerate(raw_mapped):
            a_i = arr_i
            p_i = dep_i
            if (p_i - a_i) < 2.0:
                prev_t = raw_mapped[i - 1][3] if i > 0 else (a_i - 60.0)
                next_t = raw_mapped[i + 1][2] if (i + 1) < n_stops else (p_i + 60.0)
                pre_pad = min(4.0, max(0.0, (a_i - prev_t) * 0.12))
                post_pad = min(6.0, max(0.0, (next_t - p_i) * 0.14))
                a_i = a_i - pre_pad
                p_i = p_i + post_pad
            if mapped and a_i < mapped[-1][3] + 2.0:
                a_i = mapped[-1][3] + 2.0
                if p_i < a_i:
                    p_i = a_i
            mapped.append([d_i, sid_i, a_i, p_i])

        # Harmonize explicit vehicle STOPPED_AT status with the schedule (brief realistic
        # dwell rather than locking speed=0 for the entire poll interval!)
        veh_info = vehicles.get(trip_id)
        if veh_info is not None:
            v_stop, v_status, _v_ts = veh_info
            if v_status == 1 and v_stop in track.stop_dist:
                for i, entry in enumerate(mapped):
                    if entry[1] == v_stop:
                        # Only nudge dwell if vehicle stop matches current window
                        if entry[2] <= now_ts + 25.0 and now_ts <= entry[3] + 35.0:
                            entry[2] = min(entry[2], now_ts)
                            next_arr = mapped[i + 1][2] if (i + 1) < len(mapped) else (now_ts + 30.0)
                            # Depart smoothly after brief dwell, well before next stop arrival
                            max_dep = next_arr - max(8.0, (next_arr - now_ts) * 0.65)
                            entry[3] = max(entry[3], min(now_ts + 5.0, max(now_ts, max_dep)))
                        break

        # Skip trips completely in the past or too far in the future
        if mapped[-1][3] < now_ts - 20.0:
            continue
        first_arr = float(mapped[0][2])
        dt_ahead = first_arr - now_ts
        if dt_ahead > 180.0:
            continue

        # If the first mapped stop is still ahead of now_ts, prepend a smooth leading leg
        leading_synthetic = False
        if dt_ahead > 1.0:
            default_mag = 0.11 if track.is_express_route else 0.075
            est_spd = default_mag * direction
            if len(mapped) >= 2:
                span_t = float(mapped[1][2]) - float(mapped[0][3])
                if span_t >= 8.0:
                    seg_spd = (float(mapped[1][0]) - float(mapped[0][0])) / span_t
                    if abs(seg_spd) > 0.015:
                        est_spd = max(-0.35, min(0.35, seg_spd))
            est_dist = max(0.0, min(track.total_len, float(mapped[0][0]) - est_spd * dt_ahead))
            mapped.insert(0, [est_dist, '', now_ts, now_ts])
            leading_synthetic = True

        # Keep only the active leg + upcoming stops (~15 minutes ahead is plenty)
        sched_list: list[tuple[float, str, float, float]] = []
        for idx, entry in enumerate(mapped):
            # Drop stops far behind us except the immediately preceding stop needed for interpolation
            if idx + 1 < len(mapped) and float(mapped[idx + 1][2]) < now_ts - 5.0:
                continue
            sched_list.append((float(entry[0]), str(entry[1]), float(entry[2]), float(entry[3])))
            if len(sched_list) >= 12 and float(entry[2]) > now_ts + 600.0:
                break

        if not sched_list:
            continue

        schedule = tuple(sched_list)
        dist, speed, dwelling, cur_stop, next_stop, eta_sec = _eval_live_schedule(
            schedule, now_ts, direction
        )
        seen_trips.add(trip_id)
        samples.append(
            LiveTrainSample(
                trip_id=trip_id,
                route=route,
                dist=dist,
                speed=speed,
                direction=direction,
                dwelling=dwelling,
                stop_id=cur_stop,
                next_stop_id=next_stop,
                eta_sec=eta_sec,
                schedule=schedule,
                leading_synthetic=leading_synthetic,
            )
        )

    return samples


# ---------------------------------------------------------------------------
# Fast Vectorized Water & Park Context Mask
# ---------------------------------------------------------------------------
def _compute_context_masks(
    wx: NDArray[np.float32],
    wy: NDArray[np.float32],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return (water_mask, park_mask) shaping Manhattan, Brooklyn, Queens & Bronx."""
    # Hudson River (clean Vignelli river channel from Yonkers/Bronx past Manhattan to Battery)
    hudson = (wx >= 46.0) & (wx <= 67.5) & (wy >= 0.0) & (wy <= 165.0)

    # Upper New York Bay & NY Harbor (south of Manhattan Battery tip, west of Brooklyn)
    # Tapered Brooklyn waterfront curving cleanly from Red Hook past Bay Ridge
    bk_shore_x = np.where(
        wy <= 185.0,
        103.0,
        np.where(wy <= 215.0, 103.0 + 0.30 * (wy - 185.0), 112.0),
    )
    nj_bay_x = np.where(wy <= 195.0, 46.0 - 0.35 * (wy - 165.0), 35.5)
    upper_bay = (wy > 165.0) & (wy <= 275.0) & (wx >= nj_bay_x) & (wx <= bk_shore_x)

    # Rounded/chamfered Battery tip water wrap (southeast & southwest of tip at (80, 163))
    battery_sw = (wy >= 158.0) & (wy <= 168.0) & ((wx - wy) <= -86.0) & (wx >= 64.0)

    # East River main channel (between Manhattan x=96.5 and Queens/Brooklyn x=112.5)
    east_river_upper = (wx >= 96.5) & (wx <= 112.5) & (wy >= 50.0) & (wy <= 159.0)
    # Roosevelt Island sliver inside the East River (classic Vignelli detail!)
    roosevelt_isl = (wx >= 102.5) & (wx <= 105.5) & (wy >= 74.0) & (wy <= 91.0)

    # Upper East River / Long Island Sound channel separating The Bronx from Queens/Astoria!
    bronx_sound = (
        (wy >= 49.0)
        & (wy <= 60.0)
        & (wx >= 100.0)
        & (wx <= 260.0)
    )
    # Flushing Bay / Sound flare northeast of Astoria & Queens
    east_sound = (wy >= 0.0) & (wy <= 56.0) & (wx >= 122.0) & (wx <= 260.0)

    # East River bend around Lower Manhattan into Upper Bay (45 deg Vignelli channel)
    east_river_bend = (
        (wy >= 152.0)
        & (wy <= 178.0)
        & ((wx + wy) >= 253.0)
        & ((wx + wy) <= 273.0)
        & (wx >= 84.0)
        & (wx <= 113.0)
    )

    # Harlem River cleanly separating Upper Manhattan from The Bronx
    harlem_river = (
        ((wy >= 47.5) & (wy <= 51.5) & (wx >= 78.5) & (wx <= 102.0))
        | ((wy >= 24.0) & (wy <= 48.5) & (wx >= 76.5) & (wx <= 80.5))
        | ((wy >= 22.0) & (wy <= 26.0) & (wx >= 67.0) & (wx <= 80.5))
    )

    # Newtown Creek notch between LIC/Queens and Greenpoint/Brooklyn
    newtown_creek = (wy >= 102.0) & (wy <= 104.5) & (wx >= 111.5) & (wx <= 122.0)

    # Atlantic Ocean south of Coney Island / Brighton Beach
    atlantic = (wy >= 250.5) & (wx >= 100.0) & (wx <= 260.0)

    water = (
        (
            hudson
            | upper_bay
            | battery_sw
            | east_river_upper
            | bronx_sound
            | east_sound
            | east_river_bend
            | harlem_river
            | newtown_creek
            | atlantic
        )
        & (~roosevelt_isl)
    )

    # Central Park (classic Vignelli rectangle in mid-Manhattan)
    central_park = (wx >= 79.0) & (wx <= 89.0) & (wy >= 63.0) & (wy <= 85.0)
    # Prospect Park (iconic chamfered Vignelli polygon right SW of Prospect Heights!)
    prospect_park = (
        (wx >= 127.0)
        & (wx <= 146.5)
        & (wy >= 200.5)
        & (wy <= 216.5)
        & ((wx + wy) >= 332.0)
        & ((wx - wy) <= -54.0)
    )
    parks = (central_park | prospect_park) & (~water)
    return water, parks


# ---------------------------------------------------------------------------
# Screensaver Class
# ---------------------------------------------------------------------------
class SubwayMap(Screensaver):
    """Zoomable Vignelli-style live NYC subway map anchored in Prospect Heights."""

    def __init__(self, led_frame_player: Any = None):
        super().__init__(led_frame_player)

        sid = self.get_id()
        live_cfg = Config.get(f'screensavers.configs.{sid}.live_data', DEFAULT_LIVE_DATA)
        self._live_data: bool = bool(live_cfg) if live_cfg is not None else DEFAULT_LIVE_DATA

        upd_cfg = Config.get(f'screensavers.configs.{sid}.update_interval', DEFAULT_UPDATE_INTERVAL)
        self._update_interval: float = max(10.0, float(upd_cfg)) if upd_cfg is not None else DEFAULT_UPDATE_INTERVAL

        dwell_cfg = Config.get(f'screensavers.configs.{sid}.dwell_duration', DEFAULT_DWELL_DURATION)
        self._dwell_duration: float = max(4.0, float(dwell_cfg)) if dwell_cfg is not None else DEFAULT_DWELL_DURATION

        labels_cfg = Config.get(f'screensavers.configs.{sid}.show_labels', DEFAULT_SHOW_LABELS)
        self._show_labels: bool = bool(labels_cfg) if labels_cfg is not None else DEFAULT_SHOW_LABELS

        home_cfg = Config.get(f'screensavers.configs.{sid}.home_only', DEFAULT_HOME_ONLY)
        self._home_only: bool = bool(home_cfg) if home_cfg is not None else DEFAULT_HOME_ONLY

        # Reference 64x32 scale multiplier so 32x16 frames identical NYC geography
        self._zoom_scale: float = max(64.0 / max(1, self._width), 32.0 / max(1, self._height))

        # Deterministic PRNG seeded cleanly at setup
        self._rng = random.Random()

        # Simulation clock (advances deterministically by dt per tick)
        self._sim_time: float = 0.0
        self._dt: float = self._tick_sleep if self._tick_sleep > 0 else DEFAULT_TICK_SLEEP

        # Trains & calm spotlight events
        self._trains: list[TrainState] = []
        self._using_live: bool = False
        self._spotlighted_trains: dict[str, float] = {}  # train_id -> sim_time last spotlighted
        self._spotlighted_stops: dict[str, float] = {}   # stop_id -> sim_time last spotlighted
        self._arrival_ripples: list[ArrivalRipple] = []
        self._arrival_rippled_target: str = ''
        self._director_phase: int = 0  # rotates: 0=follow, 1=arrival
        self._follow_stop_label: str = ''
        self._follow_last_stop_id: str = ''
        self._follow_lock_t: float = 0.0
        self._tag_place_top: bool = False

        # Background MTA GTFS-RT fetcher state
        self._stop_event = threading.Event()
        self._fetch_thread: threading.Thread | None = None
        self._live_lock = threading.Lock()
        self._pending_live_samples: list[LiveTrainSample] | None = None
        self._pending_live_ts: float = 0.0
        self._last_live_apply_ts: float = 0.0
        self._feed_cache: dict[str, tuple[list[LiveTrainSample], float]] = {}

        # Camera director state:
        # 'overview' -> 'overview_pan' -> 'acquire' -> 'dive_in' -> 'closeup' -> 'pull_out'
        self._cam_mode: str = 'closeup' if self._home_only else 'overview'
        start_vista = VISTA_HOME if self._home_only else VISTA_OVERVIEW
        self._current_vista: CameraVista = start_vista
        self._pending_vista: CameraVista | None = None
        self._cam_x: float = start_vista.cx
        self._cam_y: float = start_vista.cy
        self._cam_zoom: float = start_vista.zoom
        self._in_transition: bool = False
        self._trans_start_t: float = 0.0
        self._trans_dur: float = TRANSITION_DURATION
        self._trans_from: tuple[float, float, float] = (start_vista.cx, start_vista.cy, start_vista.zoom)
        self._trans_to: CameraVista = start_vista
        self._mode_start_t: float = 0.0
        self._is_initial_overview: bool = True
        self._last_target_pos: tuple[float, float] = HOME_POS
        self._dives_since_home: int = 99  # First dive always goes HOME to Prospect Heights!
        self._label_start_t: float = 0.0

        # Cached static base map layer (water + parks + crisp Vignelli tracks + hubs)
        self._cached_map_key: tuple[int, int, int, int] | None = None
        self._cached_map: NDArray[np.float32] | None = None

        # Precomputed normalized screen coordinate arrays
        self._px_offset = (np.arange(self._width, dtype=np.float32) - (self._width * 0.5) + 0.5)
        self._py_offset = (np.arange(self._height, dtype=np.float32) - (self._height * 0.5) + 0.5)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _setup(self) -> None:
        self._rng = random.Random(int(time.time() * 1000) & 0xFFFFFFFF)
        self._sim_time = 0.0
        self._using_live = False
        self._feed_cache.clear()
        self._spotlighted_trains.clear()
        self._spotlighted_stops.clear()
        self._arrival_ripples.clear()
        self._arrival_rippled_target = ''
        self._director_phase = 0
        self._follow_stop_label = ''
        self._follow_last_stop_id = ''
        self._follow_lock_t = 0.0
        self._tag_place_top = False

        # Open with wide NYC establishing shot (unless home_only=True) -> first dive is Prospect Heights!
        start_vista = VISTA_HOME if self._home_only else VISTA_OVERVIEW
        self._cam_mode = 'closeup' if self._home_only else 'overview'
        self._current_vista = start_vista
        self._pending_vista = None
        self._cam_x = start_vista.cx
        self._cam_y = start_vista.cy
        self._cam_zoom = start_vista.zoom
        self._in_transition = False
        self._trans_dur = TRANSITION_DURATION
        self._mode_start_t = 0.0
        self._is_initial_overview = True
        self._last_target_pos = HOME_POS
        self._label_start_t = 0.0
        self._dives_since_home = 99  # First target acquired from overview is HOME (Prospect Heights)
        self._cached_map_key = None
        self._cached_map = None

        # Immediately populate authentic synthetic NYC subway traffic
        self._init_synthetic_trains()

        # Start non-blocking MTA GTFS-RT background poller if live_data enabled
        self._stop_event.clear()
        if self._live_data:
            self._fetch_thread = threading.Thread(
                target=self._live_fetch_loop,
                name='SubwayMapGTFS',
                daemon=True,
            )
            self._fetch_thread.start()

    def _teardown(self) -> None:
        self._stop_event.set()
        if self._fetch_thread is not None and self._fetch_thread.is_alive():
            self._fetch_thread.join(timeout=0.5)
        self._fetch_thread = None

    def _tick(self) -> None:
        self._sim_time += self._dt
        self._consume_live_snapshot()
        self._update_trains(self._dt)
        self._update_camera()
        frame = self._render_frame()
        self._led_frame_player.play_frame(frame)

    # ------------------------------------------------------------------
    # Background Live MTA GTFS-Realtime Poller
    # ------------------------------------------------------------------
    def _fetch_single_feed(self, url: str) -> list[LiveTrainSample] | None:
        if self._stop_event.is_set():
            return None
        try:
            resp = requests.get(
                url,
                timeout=FETCH_TIMEOUT_SEC,
                headers={'User-Agent': 'pifi-subway-map/1.0'},
            )
            if resp.status_code != 200 or not resp.content:
                return None
            # Guard against HTTP 200 XML/HTML error payloads (e.g. S3 NoSuchKey)
            ct = resp.headers.get('Content-Type', '').lower()
            if 'xml' in ct or 'html' in ct or resp.content[:1] == b'<':
                self._logger.debug(f"MTA feed returned non-protobuf payload ({url})")
                return None
            feed: Any = gtfs_realtime_pb2.FeedMessage()
            feed.ParseFromString(resp.content)
            return parse_gtfs_feed_message(feed, time.time())
        except Exception as exc:
            self._logger.debug(f"MTA feed fetch skipped ({url}): {exc}")
            return None

    def _live_fetch_loop(self) -> None:
        while not self._stop_event.is_set():
            samples = self._fetch_all_feeds()
            if samples and not self._stop_event.is_set():
                with self._live_lock:
                    self._pending_live_samples = samples
                    self._pending_live_ts = time.time()
            self._stop_event.wait(self._update_interval)

    def _fetch_all_feeds(self) -> list[LiveTrainSample]:
        """Fetch all official MTA GTFS-RT feeds in parallel with per-feed resilience."""
        now_ts = time.time()
        with ThreadPoolExecutor(max_workers=len(MTA_FEED_URLS)) as pool:
            futures = {pool.submit(self._fetch_single_feed, url): url for url in MTA_FEED_URLS}
            for fut in as_completed(futures):
                if self._stop_event.is_set():
                    return []
                url = futures[fut]
                result = fut.result()
                if result is not None:
                    self._feed_cache[url] = (result, time.time())

        # Combine fresh feeds + briefly cached feeds (if one feed had a transient hiccup)
        all_samples: list[LiveTrainSample] = []
        for url in MTA_FEED_URLS:
            cached = self._feed_cache.get(url)
            if cached is not None and (now_ts - cached[1]) <= LIVE_DATA_STALE_SEC:
                all_samples.extend(cached[0])
        return all_samples

    def _consume_live_snapshot(self) -> None:
        """Apply any freshly fetched live MTA train snapshot on the tick thread."""
        with self._live_lock:
            samples = self._pending_live_samples
            snap_ts = self._pending_live_ts
            self._pending_live_samples = None

        if samples is not None and len(samples) >= 8:
            self._apply_live_samples(samples, snap_ts)
            self._last_live_apply_ts = snap_ts
        elif self._using_live and self._last_live_apply_ts > 0.0:
            if (time.time() - self._last_live_apply_ts) > LIVE_DATA_STALE_SEC:
                # Live feeds became unreachable; seamlessly fall back to simulation
                self._using_live = False
                self._init_synthetic_trains()

    def _apply_live_samples(self, samples: list[LiveTrainSample], snap_ts: float) -> None:
        """Merge schedule-backed GTFS-RT samples smoothly without velocity spikes."""
        existing = {t.train_id: t for t in self._trains if t.is_live}
        merged: list[TrainState] = []
        seen_ids: set[str] = set()

        for s in samples:
            track = ROUTE_TRACKS.get(s.route)
            if track is None or s.trip_id in seen_ids:
                continue
            seen_ids.add(s.trip_id)
            prev = existing.get(s.trip_id)
            if prev is not None:
                # If the new schedule starts with a back-extrapolated synthetic anchor
                # ahead of the first mapped stop, anchor directly at prev.dist so the
                # poll boundary has ZERO position jump and only adjusts glide speed!
                new_sched = s.schedule
                if s.leading_synthetic and len(new_sched) >= 2:
                    next_d, _next_sid, next_arr, _next_dep = new_sched[1]
                    dt_to_next = next_arr - snap_ts
                    if dt_to_next > 3.0:
                        rem_along = (next_d - prev.dist) * s.direction
                        implied_spd = rem_along / dt_to_next
                        if 0.0 <= rem_along <= 24.0 and implied_spd <= 0.48:
                            new_sched = ((prev.dist, '', snap_ts, snap_ts),) + new_sched[1:]

                prev.schedule = new_sched
                prev.direction = s.direction
                prev.last_seen_ts = snap_ts
                merged.append(prev)
            else:
                # Evaluate at current wall-clock time so newly discovered trains start right on schedule
                now_ts = time.time()
                if s.schedule:
                    d0, spd0, dw0, cur_s, nxt_s, eta0 = _eval_live_schedule(
                        s.schedule, now_ts, s.direction
                    )
                else:
                    d0, spd0, dw0, cur_s, nxt_s, eta0 = (
                        s.dist, s.speed, s.dwelling, s.stop_id, s.next_stop_id, s.eta_sec
                    )
                wx, wy, ux, uy = track.sample(d0, s.direction)
                merged.append(
                    TrainState(
                        train_id=s.trip_id,
                        route=s.route,
                        dist=d0,
                        target_dist=d0,
                        speed=spd0,
                        direction=s.direction,
                        wx=wx,
                        wy=wy,
                        ux=ux,
                        uy=uy,
                        dwelling=dw0,
                        current_stop_id=cur_s,
                        next_stop_id=nxt_s,
                        eta_sec=eta0,
                        is_live=True,
                        schedule=s.schedule,
                        cur_speed=spd0,
                        last_seen_ts=snap_ts,
                    )
                )

        # Retain briefly missing trains for a short grace window so trips never flicker out
        for tid, prev in existing.items():
            if tid not in seen_ids and prev.schedule and (snap_ts - prev.last_seen_ts) < 30.0:
                merged.append(prev)

        if merged:
            self._trains = merged
            self._using_live = True

    # ------------------------------------------------------------------
    # Authentic Synthetic NYC Subway Simulation (Immediate / Offline)
    # ------------------------------------------------------------------
    def _init_synthetic_trains(self) -> None:
        """Spawn ~135 realistic trains across all NYC Vignelli lines."""
        # Train counts per route — rich lively density through Brooklyn & Manhattan
        counts: dict[str, int] = {
            '1': 7, '2': 10, '3': 8,
            '4': 9, '5': 7, '6': 8,
            'A': 8, 'C': 8, 'E': 7,
            'B': 7, 'D': 7, 'F': 9, 'M': 5,
            'N': 7, 'Q': 9, 'R': 8, 'W': 3,
            'G': 7, 'L': 8, '7': 8, 'J': 6, 'Z': 2,
            'FS': 2, 'GS': 2,
        }
        trains: list[TrainState] = []
        seq = 0
        for route, count in counts.items():
            track = ROUTE_TRACKS[route]
            base_speed = 4.2 if track.is_express_route else 2.85
            if route == 'FS':
                base_speed = 2.3
            elif route == 'GS':
                base_speed = 2.1

            for i in range(count):
                direction = 1 if (i % 2 == 0) else -1
                # Evenly space along polyline with slight jitter for organic headways
                frac = (i + 0.35 + self._rng.uniform(-0.22, 0.22)) / count
                frac = max(0.03, min(0.97, frac))
                dist = frac * track.total_len
                speed = base_speed * self._rng.uniform(0.92, 1.08) * direction
                wx, wy, ux, uy = track.sample(dist, direction)
                next_idx = self._find_next_stop_idx(track, dist, direction)
                trains.append(
                    TrainState(
                        train_id=f'sim_{route}_{seq}',
                        route=route,
                        dist=dist,
                        target_dist=dist,
                        speed=speed,
                        direction=direction,
                        wx=wx,
                        wy=wy,
                        ux=ux,
                        uy=uy,
                        next_stop_idx=next_idx,
                        is_live=False,
                    )
                )
                seq += 1

        self._trains = trains

    @staticmethod
    def _find_next_stop_idx(track: RouteTrack, dist: float, direction: int) -> int:
        stops = track.stop_list
        if not stops:
            return 0
        if direction > 0:
            for idx, (sd, _, _) in enumerate(stops):
                if sd > dist + 0.2:
                    return idx
            return len(stops) - 1
        for idx in range(len(stops) - 1, -1, -1):
            if stops[idx][0] < dist - 0.2:
                return idx
        return 0

    def _update_trains(self, dt: float) -> None:
        # Expire completed arrival ripples
        if self._arrival_ripples:
            self._arrival_ripples = [
                rp for rp in self._arrival_ripples
                if (self._sim_time - rp.start_t) < ARRIVAL_RIPPLE_DURATION
            ]
        if self._using_live:
            self._update_live_trains(dt)
        else:
            self._update_synthetic_trains(dt)

    def _emit_spotlight_ripple_if_matching(self, train: TrainState, stop_id: str) -> None:
        """Emit one gentle line-colored ripple when a spotlighted or followed train docks."""
        if self._in_transition:
            return
        vista = self._current_vista
        ripple_key = f'{vista.key}:{train.train_id}:{stop_id}'
        if self._arrival_rippled_target == ripple_key:
            return

        if vista.follow_train and vista.target_train_id == train.train_id:
            self._arrival_rippled_target = ripple_key
            self._arrival_ripples.append(
                ArrivalRipple(
                    wx=train.wx,
                    wy=train.wy,
                    color=ROUTE_COLORS[train.route],
                    start_t=self._sim_time,
                )
            )
            return

        if not vista.target_stop_id:
            return
        matches_train = vista.target_train_id == train.train_id
        matches_stop = stop_id == vista.target_stop_id
        if matches_stop and (matches_train or vista.accent_route == train.route):
            self._arrival_rippled_target = ripple_key
            self._arrival_ripples.append(
                ArrivalRipple(
                    wx=train.wx,
                    wy=train.wy,
                    color=ROUTE_COLORS[train.route],
                    start_t=self._sim_time,
                )
            )

    def _update_live_trains(self, dt: float) -> None:
        now_ts = time.time()
        for train in self._trains:
            track = ROUTE_TRACKS.get(train.route)
            if track is None:
                continue
            if train.overtake_flash > 0.0:
                train.overtake_flash = max(0.0, train.overtake_flash - dt * 1.45)

            was_dwelling = train.dwelling

            if train.schedule:
                sched_dist, sched_speed, sched_dwelling, cur_stop, next_stop, eta_sec = (
                    _eval_live_schedule(train.schedule, now_ts, train.direction)
                )
                train.target_dist = sched_dist
                train.current_stop_id = cur_stop
                train.next_stop_id = next_stop
                train.eta_sec = eta_sec
            else:
                if train.eta_sec > 0.0 and train.eta_sec < 900.0:
                    train.eta_sec = max(0.0, train.eta_sec - dt)
                train.target_dist = max(0.0, min(track.total_len, train.target_dist + train.speed * dt))
                sched_dist = train.target_dist
                sched_speed = train.speed
                sched_dwelling = train.dwelling

            err = sched_dist - train.dist
            along_err = err * train.direction

            if abs(err) > 28.0:
                # Major trip reset / loop turnaround — snap cleanly
                train.dist = sched_dist
                train.cur_speed = sched_speed
                train.speed = sched_speed
                train.dwelling = sched_dwelling
            else:
                # Smooth, strictly rate-limited phase convergence:
                # - Never rush at 20x speed when a GTFS update arrives
                # - Never moonwalk backward when MTA pushes an ETA later
                if sched_dwelling:
                    if abs(err) <= 0.35:
                        desired_speed = 0.0
                        train.dwelling = True
                    elif along_err > 0.35:
                        # Gently finish braking into the station
                        approach_spd = min(0.28, max(0.05, along_err * 0.16))
                        desired_speed = approach_spd * train.direction
                        train.dwelling = False
                    else:
                        # Slightly past stop — wait calmly rather than backing up
                        desired_speed = 0.0
                        train.dwelling = True
                else:
                    train.dwelling = False
                    base_mag = abs(sched_speed)
                    if along_err >= 0.0:
                        # Gentle catch-up boost capped near natural cruise speed
                        boost = min(along_err * 0.08, max(0.08, base_mag * 0.45), 0.25)
                        desired_mag = min(0.55, base_mag + boost)
                    else:
                        # Ahead of revised schedule — softly ease throttle until schedule catches up
                        brake = min(0.75, (-along_err) * 0.18)
                        desired_mag = base_mag * (1.0 - brake)
                    desired_speed = desired_mag * train.direction

                # C1 velocity low-pass filter guarantees smooth acceleration across every poll
                train.cur_speed += (desired_speed - train.cur_speed) * min(1.0, dt * 2.2)
                train.speed = train.cur_speed
                train.dist = max(0.0, min(track.total_len, train.dist + train.cur_speed * dt))
                if sched_dwelling and abs(sched_dist - train.dist) < 0.08 and abs(train.cur_speed) < 0.03:
                    train.dist = sched_dist
                    train.cur_speed = 0.0
                    train.speed = 0.0

            train.wx, train.wy, train.ux, train.uy = track.sample(train.dist, train.direction)

            # Emit spotlight ripple cleanly when a train arrives at a named stop
            if train.dwelling and not was_dwelling and train.current_stop_id:
                self._emit_spotlight_ripple_if_matching(train, train.current_stop_id)
            elif train.next_stop_id and train.next_stop_id in track.stop_dist:
                stop_d = track.stop_dist[train.next_stop_id]
                if abs(train.dist - stop_d) <= 0.85 or train.dwelling:
                    self._emit_spotlight_ripple_if_matching(train, train.next_stop_id)

    def _update_synthetic_trains(self, dt: float) -> None:
        # Group by (route, direction) to enforce smooth headway spacing
        by_lane: dict[tuple[str, int], list[TrainState]] = {}
        for train in self._trains:
            by_lane.setdefault((train.route, train.direction), []).append(train)

        for (_route, direction), lane_trains in by_lane.items():
            # Sort from leading-most to trailing-most along travel direction
            lane_trains.sort(key=lambda t: t.dist, reverse=(direction > 0))
            lead_dist: float | None = None

            for train in lane_trains:
                track = ROUTE_TRACKS[train.route]
                if train.overtake_flash > 0.0:
                    train.overtake_flash = max(0.0, train.overtake_flash - dt * 1.45)

                if train.dwelling:
                    train.dwell_remaining -= dt
                    train.eta_sec = 0.0
                    if train.dwell_remaining <= 0.0:
                        train.dwelling = False
                        train.next_stop_idx = self._find_next_stop_idx(track, train.dist, train.direction)
                    train.wx, train.wy, train.ux, train.uy = track.sample(train.dist, train.direction)
                    lead_dist = train.dist
                    continue

                # Smooth headway spacing behind a leading train on the same track
                eff_speed = train.speed
                if lead_dist is not None:
                    gap = (lead_dist - train.dist) * direction
                    if 0.0 < gap < 4.5:
                        eff_speed = 0.0
                    elif 4.5 <= gap < 10.5:
                        eff_speed *= (gap - 4.5) / 6.0

                new_dist = train.dist + eff_speed * dt

                # Check station stop dwell & update upcoming stop / ETA metadata
                if track.stop_list and 0 <= train.next_stop_idx < len(track.stop_list):
                    stop_d, sid, is_exp_stop = track.stop_list[train.next_stop_idx]
                    train.next_stop_id = sid
                    rem_d = abs(stop_d - new_dist)
                    train.eta_sec = rem_d / max(0.5, abs(eff_speed)) if abs(eff_speed) > 0.1 else 99.0
                    crossed = (
                        (direction > 0 and train.dist < stop_d <= new_dist)
                        or (direction < 0 and train.dist > stop_d >= new_dist)
                    )
                    if crossed:
                        should_stop = (not track.is_express_route) or is_exp_stop
                        # 2/3 stop locally on Eastern Pkwy (Bergen, GAP, Eastern Pkwy)
                        if train.route in ('2', '3') and stop_d > 145.0:
                            should_stop = True
                        if should_stop:
                            new_dist = stop_d
                            train.dwelling = True
                            train.current_stop_id = sid
                            train.eta_sec = 0.0
                            train.dwell_remaining = self._rng.uniform(1.1, 2.2)
                            train.dist = new_dist
                            train.wx, train.wy, train.ux, train.uy = track.sample(train.dist, train.direction)
                            self._emit_spotlight_ripple_if_matching(train, sid)
                            lead_dist = train.dist
                            continue
                        train.next_stop_idx = self._find_next_stop_idx(track, new_dist, direction)

                # Turn around cleanly at route terminals
                if new_dist >= track.total_len:
                    new_dist = track.total_len
                    train.direction = -1
                    train.speed = -abs(train.speed)
                    train.dwelling = True
                    train.dwell_remaining = self._rng.uniform(1.5, 2.8)
                    train.next_stop_idx = self._find_next_stop_idx(track, new_dist, -1)
                elif new_dist <= 0.0:
                    new_dist = 0.0
                    train.direction = 1
                    train.speed = abs(train.speed)
                    train.dwelling = True
                    train.dwell_remaining = self._rng.uniform(1.5, 2.8)
                    train.next_stop_idx = self._find_next_stop_idx(track, new_dist, 1)

                train.dist = new_dist
                train.wx, train.wy, train.ux, train.uy = track.sample(train.dist, train.direction)
                lead_dist = train.dist

    # ------------------------------------------------------------------
    # Cinematic Camera Director (Zoom-Out -> Pan -> Zoom-In + 3P Follow)
    # ------------------------------------------------------------------
    def _find_train(self, train_id: str) -> TrainState | None:
        if not train_id:
            return None
        for t in self._trains:
            if t.train_id == train_id:
                return t
        return None

    def _get_target_world_pos(self, vista: CameraVista) -> tuple[float, float]:
        """Return exact world (wx, wy) of a target (live train if follow, else vista anchor)."""
        if vista.key == 'home':
            return HOME_POS
        if vista.follow_train and vista.target_train_id:
            t = self._find_train(vista.target_train_id)
            if t is not None:
                return t.wx, t.wy
        return vista.cx, vista.cy

    @staticmethod
    def _compute_overview_anchor(wx: float, wy: float) -> tuple[float, float]:
        """Compute a scenic high-altitude overview center framing ``(wx, wy)`` cleanly.

        Keeps the target well inside the 64x32 overview viewport (which spans
        ~227x114 world units at OVERVIEW_ZOOM) while showing lush NYC coastlines
        across all boroughs — from The Bronx & Harlem down to Coney Island & Queens.
        """
        # Soft NYC framing box that reaches all the way to Bronx (y=66) & Coney Island (y=198)
        ov_x = max(112.0, min(176.0, wx))
        ov_y = max(66.0, min(198.0, wy))
        # Ensure target is never closer than ~25% from screen edges at OVERVIEW_ZOOM
        if wx - ov_x > 74.0:
            ov_x = wx - 74.0
        elif ov_x - wx > 74.0:
            ov_x = wx + 74.0
        if wy - ov_y > 32.0:
            ov_y = wy - 32.0
        elif ov_y - wy > 32.0:
            ov_y = wy + 32.0
        return ov_x, ov_y

    def _enter_acquire_mode(self, target: CameraVista) -> None:
        """Start target lock-on at current overview and pick a stable HUD corner."""
        self._cam_mode = 'acquire'
        self._mode_start_t = self._sim_time
        self._label_start_t = self._sim_time
        self._follow_lock_t = self._sim_time
        self._follow_stop_label = ''
        self._follow_last_stop_id = ''
        # Decide corner ONCE at acquire start so the label never jumps mid-dive!
        twx, twy = self._get_target_world_pos(target)
        eff_zoom = OVERVIEW_ZOOM * self._zoom_scale
        tsx, tsy = self._world_to_screen(twx, twy, self._cam_x, self._cam_y, eff_zoom)
        self._tag_place_top = bool(tsy >= (self._height - 11) and tsx <= 46)

    def _update_camera(self) -> None:
        if self._home_only:
            self._cam_mode = 'closeup'
            self._current_vista = VISTA_HOME
            self._pending_vista = None
            self._cam_x = VISTA_HOME.cx
            self._cam_y = VISTA_HOME.cy
            self._cam_zoom = VISTA_HOME.zoom
            self._in_transition = False
            return

        if self._cam_mode == 'overview':
            self._in_transition = False
            dwell = OVERVIEW_DWELL_INITIAL if self._is_initial_overview else OVERVIEW_HOLD_AFTER_PULLOUT
            if (self._sim_time - self._mode_start_t) >= dwell:
                self._is_initial_overview = False
                target = self._pick_next_target()
                self._pending_vista = target
                twx, twy = self._get_target_world_pos(target)
                pan_x, pan_y = self._compute_overview_anchor(twx, twy)
                pan_dist = math.hypot(pan_x - self._cam_x, pan_y - self._cam_y)
                if pan_dist < 14.0:
                    # Target is already cleanly framed in our current overview — lock straight on!
                    self._enter_acquire_mode(target)
                else:
                    # Slowly pan at high overview altitude until the next POI glides into view!
                    pan_dur = max(OVERVIEW_PAN_MIN_SEC, min(OVERVIEW_PAN_MAX_SEC, pan_dist / 14.0))
                    pan_vista = CameraVista(
                        key='overview_pan_goal',
                        label='',
                        cx=pan_x,
                        cy=pan_y,
                        zoom=OVERVIEW_ZOOM,
                    )
                    self._start_transition(pan_vista, 'overview_pan', pan_dur)

        elif self._cam_mode == 'overview_pan':
            self._in_transition = True
            elapsed = self._sim_time - self._trans_start_t
            u = min(1.0, max(0.0, elapsed / max(0.1, self._trans_dur)))
            # Gentle quintic smoothstep for slow aerial helicopter glide
            s = u * u * u * (u * (6.0 * u - 15.0) + 10.0)

            x0, y0, _z0 = self._trans_from
            x1, y1 = self._trans_to.cx, self._trans_to.cy
            # Keep pan target anchored on live moving train if we're heading to Follow-Cam
            if self._pending_vista is not None and self._pending_vista.follow_train:
                twx, twy = self._get_target_world_pos(self._pending_vista)
                x1, y1 = self._compute_overview_anchor(twx, twy)

            self._cam_x = x0 + (x1 - x0) * s
            self._cam_y = y0 + (y1 - y0) * s
            self._cam_zoom = OVERVIEW_ZOOM

            if u >= 1.0:
                self._cam_x = x1
                self._cam_y = y1
                self._cam_zoom = OVERVIEW_ZOOM
                self._in_transition = False
                if self._pending_vista is not None:
                    self._enter_acquire_mode(self._pending_vista)
                else:
                    self._cam_mode = 'overview'
                    self._mode_start_t = self._sim_time

        elif self._cam_mode == 'acquire':
            self._in_transition = False
            self._cam_zoom = OVERVIEW_ZOOM
            target = self._pending_vista
            if target is None:
                self._cam_mode = 'overview'
                self._mode_start_t = self._sim_time
                return
            if target.follow_train and target.target_train_id:
                followed = self._find_train(target.target_train_id)
                if followed is None:
                    # Train vanished before lock finished — pick fresh target
                    self._cam_mode = 'overview'
                    self._mode_start_t = self._sim_time
                    self._pending_vista = None
                    return
            if (self._sim_time - self._mode_start_t) >= ACQUIRE_DURATION:
                self._start_transition(target, 'dive_in', TRANSITION_DURATION)

        elif self._cam_mode in ('dive_in', 'pull_out'):
            self._in_transition = True
            elapsed = self._sim_time - self._trans_start_t
            u = min(1.0, max(0.0, elapsed / max(0.1, self._trans_dur)))
            s = u * u * u * (u * (6.0 * u - 15.0) + 10.0)

            x0, y0, z0 = self._trans_from
            x1, y1, z1 = self._trans_to.cx, self._trans_to.cy, self._trans_to.zoom
            if self._cam_mode == 'dive_in' and self._trans_to.follow_train and self._trans_to.target_train_id:
                followed = self._find_train(self._trans_to.target_train_id)
                if followed is not None:
                    x1 = followed.wx + followed.ux * 4.5
                    y1 = followed.wy + followed.uy * 2.5

            pan_s = s ** 0.85 if self._cam_mode == 'dive_in' else 1.0 - ((1.0 - s) ** 0.85)
            self._cam_x = x0 + (x1 - x0) * pan_s
            self._cam_y = y0 + (y1 - y0) * pan_s

            log_z0 = math.log(z0)
            log_z1 = math.log(z1)
            self._cam_zoom = math.exp(log_z0 + (log_z1 - log_z0) * s)

            if u >= 1.0:
                self._cam_x = x1
                self._cam_y = y1
                self._cam_zoom = z1
                self._current_vista = self._trans_to
                self._in_transition = False
                self._mode_start_t = self._sim_time
                self._arrival_rippled_target = ''

                if self._cam_mode == 'dive_in':
                    self._cam_mode = 'closeup'
                    self._pending_vista = None
                    # Keep _label_start_t & _follow_lock_t continuous from acquire -> dive_in -> closeup!
                    self._follow_last_stop_id = ''
                    self._follow_stop_label = ''
                    self._last_target_pos = (x1, y1)
                    if self._current_vista.follow_train:
                        followed = self._find_train(self._current_vista.target_train_id)
                        if followed is not None and followed.dwelling and followed.current_stop_id:
                            self._follow_last_stop_id = followed.current_stop_id
                    elif self._current_vista.target_stop_id:
                        for t in self._trains:
                            if t.train_id == self._current_vista.target_train_id and t.dwelling:
                                self._emit_spotlight_ripple_if_matching(t, self._current_vista.target_stop_id)
                                break
                else:
                    self._cam_mode = 'overview'
                    self._pending_vista = None
                    self._label_start_t = -99.0

        else:  # 'closeup'
            self._in_transition = False
            dwell_elapsed = self._sim_time - self._mode_start_t
            target_dwell = self._dwell_duration

            if self._current_vista.follow_train:
                target_dwell = max(self._dwell_duration, 13.5)
                followed = self._find_train(self._current_vista.target_train_id)
                if followed is None:
                    out_x, out_y = self._compute_overview_anchor(self._cam_x, self._cam_y)
                    self._start_transition(
                        CameraVista('overview', '', out_x, out_y, OVERVIEW_ZOOM),
                        'pull_out',
                        TRANSITION_DURATION,
                    )
                    return
                goal_x = followed.wx + followed.ux * 4.5
                goal_y = followed.wy + followed.uy * 2.5
                lerp = min(1.0, self._dt * 3.8)
                self._cam_x += (goal_x - self._cam_x) * lerp
                self._cam_y += (goal_y - self._cam_y) * lerp
                self._cam_zoom = self._current_vista.zoom
                self._last_target_pos = (followed.wx, followed.wy)

                # When the followed train actually reaches a new station, briefly show that stop name
                if followed.dwelling and followed.current_stop_id in STOP_NAMES:
                    if followed.current_stop_id != self._follow_last_stop_id:
                        self._follow_last_stop_id = followed.current_stop_id
                        self._follow_stop_label = STOP_NAMES[followed.current_stop_id]
                        self._label_start_t = self._sim_time
            elif self._current_vista.target_stop_id:
                target_dwell = min(self._dwell_duration, 9.5)

            if dwell_elapsed >= target_dwell:
                # Pull straight up into overview above wherever we currently are!
                out_x, out_y = self._compute_overview_anchor(self._cam_x, self._cam_y)
                self._start_transition(
                    CameraVista('overview', '', out_x, out_y, OVERVIEW_ZOOM),
                    'pull_out',
                    TRANSITION_DURATION,
                )

    def _start_transition(self, target: CameraVista, mode: str, duration: float) -> None:
        self._cam_mode = mode
        self._in_transition = True
        self._trans_start_t = self._sim_time
        self._trans_dur = duration
        self._trans_from = (self._cam_x, self._cam_y, self._cam_zoom)
        self._trans_to = target

    def _pick_follow_vista(self) -> CameraVista | None:
        """Randomly pick an actively moving train anywhere in NYC (Bronx to Coney Island!)."""
        candidates: list[tuple[float, TrainState]] = []
        lx, ly = self._last_target_pos
        for t in self._trains:
            if (self._sim_time - self._spotlighted_trains.get(t.train_id, -999.0)) < EVENT_SPOTLIGHT_COOLDOWN_SEC:
                continue
            if t.dwelling or abs(t.speed) < 0.025:
                continue
            track = ROUTE_TRACKS.get(t.route)
            if track is None:
                continue
            rem = (track.total_len - t.dist) if t.direction > 0 else t.dist
            if rem < 8.0:
                continue
            # Favor geographic exploration across all boroughs + actively cruising trains!
            dist_from_last = math.hypot(t.wx - lx, t.wy - ly)
            explore_weight = (1.0 + min(2.8, dist_from_last / 48.0)) * (1.0 + min(2.2, abs(t.speed) * 10.0))
            # Gentle boost for Bronx / Upper Manhattan / outer Queens / South BK so all of NYC shines!
            if t.wy < 75.0 or t.wy > 210.0 or t.wx > 180.0:
                explore_weight *= 1.45
            candidates.append((explore_weight, t))

        if not candidates:
            return None
        weights = [w for w, _ in candidates]
        chosen = self._rng.choices([t for _, t in candidates], weights=weights, k=1)[0]
        self._spotlighted_trains[chosen.train_id] = self._sim_time
        neg_head, pos_head = ROUTE_HEADSIGNS.get(chosen.route, ('^UPTOWN', 'vDOWNTOWN'))
        headsign = pos_head if chosen.direction >= 0 else neg_head
        return CameraVista(
            key=f'follow_{chosen.train_id}',
            label=headsign,
            cx=chosen.wx + chosen.ux * 4.5,
            cy=chosen.wy + chosen.uy * 2.5,
            zoom=1.00,
            accent_route=chosen.route,
            target_train_id=chosen.train_id,
            follow_train=True,
        )

    def _pick_arrival_vista(self) -> CameraVista | None:
        """Randomly pick an arriving train at any named NYC station across all boroughs."""
        candidates: list[tuple[float, TrainState, str, float, float]] = []
        lx, ly = self._last_target_pos
        for t in self._trains:
            if (self._sim_time - self._spotlighted_trains.get(t.train_id, -999.0)) < EVENT_SPOTLIGHT_COOLDOWN_SEC:
                continue
            sid = t.next_stop_id or t.current_stop_id
            if not sid or sid not in STOP_NAMES:
                continue
            if (self._sim_time - self._spotlighted_stops.get(sid, -999.0)) < EVENT_SPOTLIGHT_COOLDOWN_SEC:
                continue
            track = ROUTE_TRACKS.get(t.route)
            if track is None or sid not in track.stop_dist:
                continue
            if not (1.0 <= t.eta_sec <= 20.0):
                continue
            stop_d = track.stop_dist[sid]
            sx, sy, _, _ = track.sample(stop_d, t.direction)
            dist_from_last = math.hypot(sx - lx, sy - ly)
            # Timing fit (accounts for pan + acquire + dive) + strong geographic variety!
            timing_w = max(0.25, 1.8 - abs(t.eta_sec - 7.5) * 0.10)
            explore_w = 1.0 + min(2.8, dist_from_last / 48.0)
            if sy < 75.0 or sy > 210.0 or sx > 180.0:
                explore_w *= 1.45
            candidates.append((timing_w * explore_w, t, sid, sx, sy))

        if not candidates:
            return None
        weights = [item[0] for item in candidates]
        _, chosen, sid, sx, sy = self._rng.choices(candidates, weights=weights, k=1)[0]
        self._spotlighted_trains[chosen.train_id] = self._sim_time
        self._spotlighted_stops[sid] = self._sim_time
        stop_name = STOP_NAMES[sid]
        return CameraVista(
            key=f'arr_{chosen.train_id}_{sid}',
            label=stop_name,
            cx=round(sx) + 0.5,
            cy=round(sy) + 0.5,
            zoom=1.00,
            accent_route=chosen.route,
            target_train_id=chosen.train_id,
            target_stop_id=sid,
        )

    def _pick_next_target(self) -> CameraVista:
        # Only persistent landmark is HOME (Prospect Heights): first dive + every 4 dives!
        if self._dives_since_home >= 4:
            self._dives_since_home = 0
            return VISTA_HOME

        self._dives_since_home += 1

        # Alternate organically between randomized 3P Train Follow-Cam and Station Arrivals!
        prefer_follow = (self._director_phase % 2 == 0)
        self._director_phase += 1

        if prefer_follow:
            first = self._pick_follow_vista()
            if first is not None:
                return first
            second = self._pick_arrival_vista()
            if second is not None:
                return second
        else:
            first = self._pick_arrival_vista()
            if first is not None:
                return first
            second = self._pick_follow_vista()
            if second is not None:
                return second

        return VISTA_HOME

    def set_camera_for_preview(
        self,
        cx: float,
        cy: float,
        zoom: float,
        label: str = '',
        accent_route: str = '',
        follow_train: bool = False,
        target_train_id: str = '',
        in_transition: bool = False,
        acquire_vista: CameraVista | None = None,
    ) -> None:
        """Position camera deterministically (useful for testing/contact sheets)."""
        self._cam_x = cx
        self._cam_y = cy
        self._cam_zoom = zoom
        self._in_transition = in_transition
        if acquire_vista is not None:
            self._cam_mode = 'acquire'
            self._current_vista = VISTA_OVERVIEW
            self._pending_vista = acquire_vista
            self._mode_start_t = self._sim_time - 0.85
            self._label_start_t = self._sim_time - 0.85
            self._follow_lock_t = self._sim_time - 0.85
            self._follow_stop_label = ''
            twx, twy = self._get_target_world_pos(acquire_vista)
            tsx, tsy = self._world_to_screen(twx, twy, cx, cy, zoom * self._zoom_scale)
            self._tag_place_top = bool(tsy >= (self._height - 11) and tsx <= 46)
        else:
            preview_vista = CameraVista(
                key='preview',
                label=label,
                cx=cx,
                cy=cy,
                zoom=zoom,
                accent_route=accent_route,
                target_train_id=target_train_id,
                follow_train=follow_train,
            )
            self._cam_mode = 'dive_in' if in_transition else 'closeup'
            self._pending_vista = None
            self._current_vista = preview_vista
            self._trans_to = preview_vista
            self._mode_start_t = self._sim_time
            self._follow_lock_t = self._sim_time - 1.0
            self._follow_stop_label = ''
            self._label_start_t = self._sim_time - 0.8 if label else -99.0
            self._tag_place_top = False
        self._cached_map_key = None

    # ------------------------------------------------------------------
    # Rendering Pipeline (Vectorized Static Map Cache + Live Interlocking)
    # ------------------------------------------------------------------
    def _world_to_screen(
        self,
        wx: float,
        wy: float,
        cam_x: float,
        cam_y: float,
        eff_zoom: float,
    ) -> tuple[float, float]:
        sx = (wx - cam_x) / eff_zoom + (self._width * 0.5) - 0.5
        sy = (wy - cam_y) / eff_zoom + (self._height * 0.5) - 0.5
        return sx, sy

    def _render_static_map(self, cam_x: float, cam_y: float, eff_zoom: float) -> NDArray[np.float32]:
        """Render water, crisp 1px Vignelli coastlines, parks, bridges, tracks & hubs."""
        w, h = self._width, self._height
        moving_flag = 1 if self._in_transition else 0
        cache_key = (
            int(round(cam_x * 20.0)),
            int(round(cam_y * 20.0)),
            int(round(eff_zoom * 200.0)),
            moving_flag,
        )
        if self._cached_map is not None and self._cached_map_key == cache_key:
            return self._cached_map

        buf = np.zeros((h, w, 3), dtype=np.float32)

        # 1) Deep Prussian water + automatic 1px Vignelli coastline contours + parks
        gx = self._px_offset * eff_zoom + cam_x
        gy = self._py_offset * eff_zoom + cam_y
        wx_grid = np.broadcast_to(gx[None, :], (h, w))
        wy_grid = np.broadcast_to(gy[:, None], (h, w))
        water_mask, park_mask = _compute_context_masks(wx_grid, wy_grid)

        buf[water_mask] = WATER_COLOR

        # Morphological 4-neighbor shoreline edge on water pixels adjacent to land!
        if h >= 3 and w >= 3 and np.any(water_mask):
            interior = water_mask.copy()
            interior[1:, :] &= water_mask[:-1, :]
            interior[:-1, :] &= water_mask[1:, :]
            interior[:, 1:] &= water_mask[:, :-1]
            interior[:, :-1] &= water_mask[:, 1:]
            shore_mask = water_mask & (~interior)
            buf[shore_mask] = SHORE_COLOR

        if np.any(park_mask):
            buf[park_mask] = PARK_COLOR
            if h >= 3 and w >= 3:
                p_int = park_mask.copy()
                p_int[1:, :] &= park_mask[:-1, :]
                p_int[:-1, :] &= park_mask[1:, :]
                p_int[:, 1:] &= park_mask[:, :-1]
                p_int[:, :-1] &= park_mask[:, 1:]
                buf[park_mask & (~p_int)] = PARK_EDGE_COLOR

        inv_zoom = 1.0 / eff_zoom
        cx_shift = w * 0.5 - 0.5
        cy_shift = h * 0.5 - 0.5
        ref_zoom = self._cam_zoom
        use_aa = self._in_transition and ref_zoom < 3.0

        # 2) Subtle architectural East River bridge decks & piers (drawn over water, under tracks!)
        bridge_gain = 1.0 if ref_zoom <= 1.8 else 0.78
        bridge_col = BRIDGE_DECK_COLOR * bridge_gain
        for bx0, by0, bx1, by1 in BRIDGE_SEGMENTS:
            sx0 = (bx0 - cam_x) * inv_zoom + cx_shift
            sy0 = (by0 - cam_y) * inv_zoom + cy_shift
            sx1 = (bx1 - cam_x) * inv_zoom + cx_shift
            sy1 = (by1 - cam_y) * inv_zoom + cy_shift
            if max(sx0, sx1) < -2.0 or min(sx0, sx1) > w + 1.0 or max(sy0, sy1) < -2.0 or min(sy0, sy1) > h + 1.0:
                continue
            if use_aa:
                self._draw_segment_soft(buf, sx0, sy0, sx1, sy1, bridge_col)
            else:
                self._draw_segment_crisp(buf, sx0, sy0, sx1, sy1, bridge_col)

        if ref_zoom <= 2.2:
            for tx, ty in BRIDGE_TOWERS:
                px = int(round((tx - cam_x) * inv_zoom + cx_shift))
                py = int(round((ty - cam_y) * inv_zoom + cy_shift))
                if 0 <= px < w and 0 <= py < h:
                    buf[py, px] = np.maximum(buf[py, px], BRIDGE_TOWER_COLOR)

        # 3) Octilinear Vignelli track lines
        half_w = (w * 0.5 + 2.0) * eff_zoom
        half_h = (h * 0.5 + 2.0) * eff_zoom
        vx0 = cam_x - half_w
        vx1 = cam_x + half_w
        vy0 = cam_y - half_h
        vy1 = cam_y + half_h

        vis_mask = (
            (_SEG_MAX_X >= vx0)
            & (_SEG_MIN_X <= vx1)
            & (_SEG_MAX_Y >= vy0)
            & (_SEG_MIN_Y <= vy1)
        )
        vis_indices = np.flatnonzero(vis_mask)

        # Track brightness: gleaming smoked-glass ~38% zoomed in, ~26% wide overview
        if ref_zoom <= 1.2:
            track_gain = 0.38
        elif ref_zoom >= 4.0:
            track_gain = 0.26
        else:
            t_z = (ref_zoom - 1.2) / 2.8
            track_gain = 0.38 - 0.12 * t_z

        for idx in vis_indices:
            sx0 = (float(_SEG_X0[idx]) - cam_x) * inv_zoom + cx_shift
            sy0 = (float(_SEG_Y0[idx]) - cam_y) * inv_zoom + cy_shift
            sx1 = (float(_SEG_X1[idx]) - cam_x) * inv_zoom + cx_shift
            sy1 = (float(_SEG_Y1[idx]) - cam_y) * inv_zoom + cy_shift

            col = _SEG_COLORS[idx] * track_gain

            if use_aa:
                self._draw_segment_soft(buf, sx0, sy0, sx1, sy1, col)
            else:
                self._draw_segment_crisp(buf, sx0, sy0, sx1, sy1, col)

        # 4) Subtle refined station ticks when zoomed into neighborhoods / hubs
        if ref_zoom <= 1.65:
            st_x = (_STATION_X - cam_x) * inv_zoom + cx_shift
            st_y = (_STATION_Y - cam_y) * inv_zoom + cy_shift
            ix = np.rint(st_x).astype(np.int32)
            iy = np.rint(st_y).astype(np.int32)
            in_bounds = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            tick_col = np.array([102.0, 106.0, 114.0], dtype=np.float32)
            bx = ix[in_bounds]
            by = iy[in_bounds]
            buf[by, bx] = buf[by, bx] * 0.52 + tick_col * 0.58

        self._cached_map_key = cache_key
        self._cached_map = buf
        return buf

    def _draw_segment_crisp(
        self,
        buf: NDArray[np.float32],
        sx0: float,
        sy0: float,
        sx1: float,
        sy1: float,
        col: NDArray[np.float32],
    ) -> None:
        """Rasterize a razor-sharp 1px octilinear segment (zero stairstep)."""
        w, h = self._width, self._height
        dx = sx1 - sx0
        dy = sy1 - sy0
        adx = abs(dx)
        ady = abs(dy)

        if adx < 0.05 and ady < 0.05:
            ix = int(round(sx0))
            iy = int(round(sy0))
            if 0 <= ix < w and 0 <= iy < h:
                buf[iy, ix] = col
            return

        # Enforce exact 0 / 90 / 45 deg pixel stepping so Vignelli lines stay razor-sharp!
        if ady < 0.15:
            # Pure horizontal 0 deg
            iy = int(round(sy0))
            if 0 <= iy < h:
                x_lo = max(0, int(round(min(sx0, sx1))))
                x_hi = min(w - 1, int(round(max(sx0, sx1))))
                if x_lo <= x_hi:
                    buf[iy, x_lo : x_hi + 1] = col
            return

        if adx < 0.15:
            # Pure vertical 90 deg
            ix = int(round(sx0))
            if 0 <= ix < w:
                y_lo = max(0, int(round(min(sy0, sy1))))
                y_hi = min(h - 1, int(round(max(sy0, sy1))))
                if y_lo <= y_hi:
                    buf[y_lo : y_hi + 1, ix] = col
            return

        # Exact 45 deg diagonal: anchor start at rounded pixel and step 1:1!
        ix0 = int(round(sx0))
        iy0 = int(round(sy0))
        steps = int(round(0.5 * (adx + ady)))
        step_x = 1 if dx >= 0.0 else -1
        step_y = 1 if dy >= 0.0 else -1
        t = np.arange(steps + 1, dtype=np.int32)
        px = ix0 + t * step_x
        py = iy0 + t * step_y
        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        if np.any(valid):
            buf[py[valid], px[valid]] = col

    def _draw_segment_soft(
        self,
        buf: NDArray[np.float32],
        sx0: float,
        sy0: float,
        sx1: float,
        sy1: float,
        col: NDArray[np.float32],
    ) -> None:
        """Tight sub-pixel 2-tap rasterizer used only while camera glides smoothly."""
        w, h = self._width, self._height
        dx = sx1 - sx0
        dy = sy1 - sy0
        steps = max(1, int(math.ceil(max(abs(dx), abs(dy)))))
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
        xs = sx0 + dx * t
        ys = sy0 + dy * t

        if abs(dx) >= abs(dy):
            ix = np.rint(xs).astype(np.int32)
            fy = np.floor(ys).astype(np.int32)
            wy1 = ys - fy
            wy0 = 1.0 - wy1
            # Tight blend curve keeps parallel ribbons crisp even mid-flight
            wy0 = np.clip((wy0 - 0.24) / 0.76, 0.0, 1.0)
            wy1 = np.clip((wy1 - 0.24) / 0.76, 0.0, 1.0)
            for py, weight in ((fy, wy0), (fy + 1, wy1)):
                valid = (ix >= 0) & (ix < w) & (py >= 0) & (py < h) & (weight > 0.06)
                if np.any(valid):
                    vx = ix[valid]
                    vy = py[valid]
                    a = weight[valid, None]
                    buf[vy, vx] = buf[vy, vx] * (1.0 - a) + col * a
        else:
            iy = np.rint(ys).astype(np.int32)
            fx = np.floor(xs).astype(np.int32)
            wx1 = xs - fx
            wx0 = 1.0 - wx1
            wx0 = np.clip((wx0 - 0.24) / 0.76, 0.0, 1.0)
            wx1 = np.clip((wx1 - 0.24) / 0.76, 0.0, 1.0)
            for px, weight in ((fx, wx0), (fx + 1, wx1)):
                valid = (px >= 0) & (px < w) & (iy >= 0) & (iy < h) & (weight > 0.06)
                if np.any(valid):
                    vx = px[valid]
                    vy = iy[valid]
                    a = weight[valid, None]
                    buf[vy, vx] = buf[vy, vx] * (1.0 - a) + col * a

    def _render_frame(self) -> NDArray[np.uint8]:
        eff_zoom = self._cam_zoom * self._zoom_scale
        # During 1:1 Follow-Cam, snap camera to half-pixel grid so Vignelli tracks
        # stay 100% razor-sharp 1px with zero shimmer AND static map cache hits ~90%!
        if not self._in_transition and self._current_vista.follow_train and abs(self._cam_zoom - 1.0) < 0.05:
            render_cx = math.floor(self._cam_x) + 0.5
            render_cy = math.floor(self._cam_y) + 0.5
        else:
            render_cx = self._cam_x
            render_cy = self._cam_y

        base_map = self._render_static_map(render_cx, render_cy, eff_zoom)
        buf = base_map.copy()

        # Draw HOME beacon (Prospect Pl & Washington Ave)
        self._draw_home_beacon(buf, render_cx, render_cy, eff_zoom)

        # Draw live luminous train pulse packets + calm spotlight arrival ripples
        self._draw_trains(buf, render_cx, render_cy, eff_zoom)
        self._draw_arrival_ripples(buf, render_cx, render_cy, eff_zoom)

        # Draw target-lock acquisition reticle on wide overview right before diving in!
        if self._cam_mode in ('acquire', 'dive_in'):
            self._draw_target_reticle(buf, render_cx, render_cy, eff_zoom)

        # Vignelli circular MTA bullet + quiet station/headsign tag (continuous across dive_in!)
        if self._show_labels and self._width >= 48 and self._cam_mode in ('overview', 'acquire', 'dive_in', 'closeup'):
            self._draw_location_tag(buf)

        return np.clip(buf, 0.0, 255.0).astype(np.uint8)

    def _draw_home_beacon(
        self,
        buf: NDArray[np.float32],
        cam_x: float,
        cam_y: float,
        eff_zoom: float,
    ) -> None:
        """Render the quiet pulsing warm-ivory beacon at Prospect Pl & Washington Ave."""
        hx, hy = self._world_to_screen(HOME_POS[0], HOME_POS[1], cam_x, cam_y, eff_zoom)
        ix = int(round(hx))
        iy = int(round(hy))
        w, h = self._width, self._height
        if not (-2 <= ix < w + 2 and -2 <= iy < h + 2):
            return

        pulse = 0.5 + 0.5 * math.sin(self._sim_time * 2.2)
        ivory = np.array([255.0, 240.0, 204.0], dtype=np.float32)

        if self._cam_zoom <= 1.85:
            # Subtle 4-arm 1px crosshair breathing gently around center dot
            arm_alpha = 0.16 + 0.24 * pulse
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                px, py = ix + ox, iy + oy
                if 0 <= px < w and 0 <= py < h:
                    buf[py, px] = np.maximum(buf[py, px], ivory * arm_alpha)
            if 0 <= ix < w and 0 <= iy < h:
                buf[iy, ix] = ivory * (0.78 + 0.22 * pulse)
        else:
            # Wide overview: crisp single warm-ivory pinpoint in Brooklyn
            if 0 <= ix < w and 0 <= iy < h:
                buf[iy, ix] = ivory * (0.62 + 0.35 * pulse)

    def _draw_trains(
        self,
        buf: NDArray[np.float32],
        cam_x: float,
        cam_y: float,
        eff_zoom: float,
    ) -> None:
        """Render all visible trains as luminous directional pulse packets."""
        w, h = self._width, self._height
        ref_zoom = self._cam_zoom
        tight_view = ref_zoom <= 2.4
        inv_zoom = 1.0 / eff_zoom
        cx_shift = w * 0.5 - 0.5
        cy_shift = h * 0.5 - 0.5
        followed_id = self._current_vista.target_train_id if (self._current_vista.follow_train and not self._in_transition) else ''

        for train in self._trains:
            sx = (train.wx - cam_x) * inv_zoom + cx_shift
            sy = (train.wy - cam_y) * inv_zoom + cy_shift
            if sx < -3.0 or sx > w + 2.0 or sy < -3.0 or sy > h + 2.0:
                continue

            r, g, b = ROUTE_COLORS[train.route]
            body = np.array([float(r), float(g), float(b)], dtype=np.float32)
            is_followed = bool(followed_id and train.train_id == followed_id)
            base_white = 0.65 if is_followed else (0.42 if tight_view else 0.22)
            head = body * (1.0 - base_white) + 255.0 * base_white

            # Tail pixel(s) trailing along -u
            if tight_view and not train.dwelling:
                tx2 = int(round(sx - train.ux * 2.0))
                ty2 = int(round(sy - train.uy * 2.0))
                if 0 <= tx2 < w and 0 <= ty2 < h:
                    buf[ty2, tx2] = np.maximum(buf[ty2, tx2], body * (0.72 if is_followed else 0.52))

            tx1 = int(round(sx - train.ux * 1.05))
            ty1 = int(round(sy - train.uy * 1.05))
            if 0 <= tx1 < w and 0 <= ty1 < h:
                tail_gain = 0.62 if not tight_view else (0.78 if train.dwelling else 0.96)
                if tight_view:
                    buf[ty1, tx1] = np.maximum(buf[ty1, tx1], body * tail_gain)
                else:
                    buf[ty1, tx1] = buf[ty1, tx1] * 0.25 + body * tail_gain

            hx = int(round(sx))
            hy = int(round(sy))
            if 0 <= hx < w and 0 <= hy < h:
                if tight_view:
                    buf[hy, hx] = np.maximum(buf[hy, hx], head)
                else:
                    buf[hy, hx] = head

            # Whisper-subtle breathing glow beside the followed train so your eye stays locked on it
            if is_followed and tight_view:
                glow = 0.22 + 0.14 * math.sin(self._sim_time * 3.2)
                aura = (body * 0.55 + 255.0 * 0.45) * glow
                for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    px, py = hx + ox, hy + oy
                    if 0 <= px < w and 0 <= py < h:
                        buf[py, px] = np.maximum(buf[py, px], aura)

    def _draw_arrival_ripples(
        self,
        buf: NDArray[np.float32],
        cam_x: float,
        cam_y: float,
        eff_zoom: float,
    ) -> None:
        """Render delicate one-shot line-colored ripples on spotlighted station arrivals."""
        if not self._arrival_ripples or self._cam_zoom > 2.2:
            return
        w, h = self._width, self._height
        inv_zoom = 1.0 / eff_zoom
        cx_shift = w * 0.5 - 0.5
        cy_shift = h * 0.5 - 0.5

        for rp in self._arrival_ripples:
            age = self._sim_time - rp.start_t
            if age < 0.0 or age >= ARRIVAL_RIPPLE_DURATION:
                continue
            p = age / ARRIVAL_RIPPLE_DURATION
            rad = 1.0 + (1.0 - (1.0 - p) ** 2) * 2.6
            fade = ((1.0 - p) ** 1.4) * 0.72
            if fade <= 0.03:
                continue
            sx = (rp.wx - cam_x) * inv_zoom + cx_shift
            sy = (rp.wy - cam_y) * inv_zoom + cy_shift
            ix = int(round(sx))
            iy = int(round(sy))
            col = np.array(rp.color, dtype=np.float32) * 0.7 + 255.0 * 0.3
            r_int = int(math.ceil(rad)) + 1
            for dy in range(-r_int, r_int + 1):
                py = iy + dy
                if py < 0 or py >= h:
                    continue
                for dx in range(-r_int, r_int + 1):
                    px = ix + dx
                    if px < 0 or px >= w:
                        continue
                    d = abs(dx) + abs(dy)
                    diff = abs(d - rad)
                    if diff < 0.65:
                        weight = (1.0 - diff / 0.65) * fade
                        buf[py, px] = np.maximum(buf[py, px], col * weight)

    def _draw_target_reticle(
        self,
        buf: NDArray[np.float32],
        cam_x: float,
        cam_y: float,
        eff_zoom: float,
    ) -> None:
        """Draw a crisp contracting Vignelli target ring on wide overview before diving in."""
        target = self._pending_vista if self._cam_mode == 'acquire' else self._trans_to
        if target is None:
            return

        if self._cam_mode == 'acquire':
            age = self._sim_time - self._mode_start_t
            # Squeeze gently from radius 5.2 -> 2.1 over first 0.65s, then calm lock-on breath
            squeeze = min(1.0, max(0.0, age / 0.65))
            ease = 1.0 - (1.0 - squeeze) ** 3
            radius = 5.2 - 3.1 * ease
            pulse = 0.72 + 0.28 * math.sin(age * 7.5) if squeeze >= 1.0 else (0.35 + 0.65 * ease)
            alpha = pulse
        else:
            # Dissolve smoothly during first half of dive-in
            u = min(1.0, max(0.0, (self._sim_time - self._trans_start_t) / TRANSITION_DURATION))
            if u >= 0.45:
                return
            alpha = (1.0 - u / 0.45) * 0.85
            radius = 2.1 + u * 2.5

        if alpha <= 0.04:
            return

        twx, twy = self._get_target_world_pos(target)
        sx, sy = self._world_to_screen(twx, twy, cam_x, cam_y, eff_zoom)
        ix = int(round(sx))
        iy = int(round(sy))
        w, h = self._width, self._height

        if target.accent_route in ROUTE_COLORS:
            base = np.array(ROUTE_COLORS[target.accent_route], dtype=np.float32)
            col = base * 0.55 + 255.0 * 0.45
        else:
            col = np.array([255.0, 238.0, 198.0], dtype=np.float32)

        # Clean Euclidean ring (thin, crisp circular reticle — zero alarm clutter!)
        r_int = int(math.ceil(radius)) + 1
        for dy in range(-r_int, r_int + 1):
            py = iy + dy
            if py < 0 or py >= h:
                continue
            for dx in range(-r_int, r_int + 1):
                px = ix + dx
                if px < 0 or px >= w:
                    continue
                d = math.hypot(dx, dy)
                diff = abs(d - radius)
                if diff < 0.62:
                    weight = (1.0 - diff / 0.62) * alpha
                    buf[py, px] = np.maximum(buf[py, px], col * weight)

        # Subtle bright lock dot at center once contracted
        if self._cam_mode == 'acquire' and radius <= 2.4 and 0 <= ix < w and 0 <= iy < h:
            buf[iy, ix] = np.maximum(buf[iy, ix], col * min(1.0, alpha * 1.1))

    def _draw_mta_bullet(
        self,
        buf: NDArray[np.float32],
        route: str,
        x0: int,
        y0: int,
        alpha: float,
    ) -> None:
        """Draw a crisp 7x7 circular filled official MTA subway line bullet."""
        w, h = self._width, self._height
        if route not in ROUTE_COLORS or alpha <= 0.02:
            return
        fill_col = np.array(ROUTE_COLORS[route], dtype=np.float32)
        # Authentic MTA medium-slate fill for L / S bullets so white glyph pops crisply
        if route in ('L', 'FS', 'GS'):
            fill_col = np.array([112.0, 116.0, 124.0], dtype=np.float32)
        glyph_col = (
            np.array([10.0, 10.0, 12.0], dtype=np.float32)
            if route in DARK_TEXT_ROUTES
            else np.array([250.0, 250.0, 252.0], dtype=np.float32)
        )
        # 7x7 clipped-corner circle mask
        for dy in range(7):
            py = y0 + dy
            if py < 0 or py >= h:
                continue
            for dx in range(7):
                if (dx in (0, 6)) and (dy in (0, 6)):
                    continue
                px = x0 + dx
                if 0 <= px < w:
                    buf[py, px] = buf[py, px] * (1.0 - alpha) + fill_col * alpha

        glyph = 'S' if route in ('FS', 'GS') else route[0]
        if glyph.upper() == 'Q':
            # Distinct Q with lower-right tail so yellow (Q) bullet doesn't read like 0
            pattern: list[list[int]] | None = [
                [1, 1, 1],
                [1, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 0, 1],
            ]
        else:
            pattern = FONT_3X5.get(glyph.upper())
        if pattern is not None:
            for dy, row in enumerate(pattern):
                py = y0 + 1 + dy
                if py < 0 or py >= h:
                    continue
                for dx, bit in enumerate(row):
                    if bit:
                        px = x0 + 2 + dx
                        if 0 <= px < w:
                            buf[py, px] = buf[py, px] * (1.0 - alpha) + glyph_col * alpha

    def _draw_location_tag(self, buf: NDArray[np.float32]) -> None:
        """Draw circular MTA bullet + continuous label across acquire -> dive_in -> closeup."""
        w, h = self._width, self._height

        if self._cam_mode in ('acquire', 'dive_in'):
            # Stay seamlessly posted from target lock all the way through the telephoto dive-in!
            vista = self._pending_vista if self._cam_mode == 'acquire' else self._trans_to
            if vista is None:
                return
            has_bullet = bool(vista.accent_route and vista.accent_route in ROUTE_COLORS)
            age = self._sim_time - self._label_start_t
            fade = min(1.0, max(0.0, age / 0.35))
            bullet_alpha = fade if has_bullet else 0.0
            label = vista.label
            text_alpha = fade if label else 0.0
            place_top = self._tag_place_top
        elif self._cam_mode == 'overview':
            # Brief 'NYC LIVE' tag only on initial launch establishing shot
            vista = self._current_vista
            has_bullet = False
            label = vista.label
            age = self._sim_time - self._label_start_t
            if age < 0.0 or age > 3.0:
                return
            if age < 0.35:
                fade = age / 0.35
            elif age < 2.3:
                fade = 1.0
            else:
                fade = max(0.0, 1.0 - (age - 2.3) / 0.7)
            bullet_alpha = 0.0
            text_alpha = fade if label else 0.0
            place_top = False
        else:  # 'closeup'
            vista = self._current_vista
            has_bullet = bool(vista.accent_route and vista.accent_route in ROUTE_COLORS)
            place_top = self._tag_place_top

            if vista.follow_train:
                # In 3P Follow-Cam: keep the circular MTA bullet steadily visible!
                lock_age = self._sim_time - self._follow_lock_t
                bullet_alpha = min(1.0, max(0.0, lock_age / 0.40))
                # Show bound-for headsign continuously from acquire -> dive -> first ~2.8s of closeup,
                # or briefly show newly reached stop name when the train docks!
                if self._follow_stop_label:
                    label = self._follow_stop_label
                    label_age = self._sim_time - self._label_start_t
                    hold_end = 3.2
                else:
                    label = vista.label
                    label_age = self._sim_time - self._mode_start_t  # time since dive landed
                    hold_end = 2.8
                if label and 0.0 <= label_age <= (hold_end + 0.8):
                    if label_age < 0.30 and self._follow_stop_label:
                        text_alpha = label_age / 0.30
                    elif label_age < hold_end:
                        text_alpha = 1.0
                    else:
                        text_alpha = max(0.0, 1.0 - (label_age - hold_end) / 0.8)
                else:
                    text_alpha = 0.0
            else:
                # Station arrival or PROSPECT home: stay posted smoothly for ~2.8s after dive lands, then fade!
                label = vista.label
                land_age = self._sim_time - self._mode_start_t
                if land_age < 0.0 or land_age > 3.6:
                    return
                if land_age < 2.8:
                    fade = 1.0
                else:
                    fade = max(0.0, 1.0 - (land_age - 2.8) / 0.8)
                bullet_alpha = fade if has_bullet else 0.0
                text_alpha = fade if label else 0.0

        if bullet_alpha <= 0.02 and text_alpha <= 0.02:
            return

        # 1) Draw iconic 7x7 circular MTA bullet at bottom-left (or top-left if dodging)
        if has_bullet and bullet_alpha > 0.02:
            bx0 = 1
            by0 = 1 if place_top else (h - 8)
            if by0 >= 0:
                buf[max(0, by0 - 1) : min(h, by0 + 8), max(0, bx0 - 1) : min(w, bx0 + 8)] *= (
                    1.0 - 0.55 * bullet_alpha
                )
                self._draw_mta_bullet(buf, vista.accent_route, bx0, by0, bullet_alpha)

        # 2) Draw directional arrow (for Follow-Cam bound-for headsigns) + crisp label
        if not label or text_alpha <= 0.02:
            return

        x0 = 10 if has_bullet else 2
        y0 = 2 if place_top else (h - 7)
        if y0 < 1 or x0 >= w - 4:
            return

        # Preserve leading 5x5 directional arrow (including lowercase 'v'), uppercase all other letters
        chars = [ch if (idx == 0 and ch in DIR_ARROW_GLYPHS) else ch.upper() for idx, ch in enumerate(label)]
        has_leading_arrow = bool(chars and chars[0] in DIR_ARROW_GLYPHS)
        if has_leading_arrow:
            max_rest = max(0, (w - (x0 + 7)) // 4)
            chars = chars[: 1 + max_rest]
            while len(chars) > 1 and chars[-1] == ' ':
                chars.pop()
            text_w = 5 if len(chars) == 1 else (7 + (len(chars) - 1) * 4 - 1)
        else:
            max_chars = max(1, (w - x0 - 1) // 4)
            if len(chars) > max_chars:
                chars = chars[:max_chars]
                while chars and chars[-1] == ' ':
                    chars.pop()
            text_w = len(chars) * 4 - 1

        scrim_x0 = max(0, x0 - 1)
        scrim_y0 = max(0, y0 - 1)
        scrim_x1 = min(w, x0 + text_w + 1)
        scrim_y1 = min(h, y0 + 6)
        buf[scrim_y0:scrim_y1, scrim_x0:scrim_x1] *= (1.0 - 0.72 * text_alpha)

        text_col = np.array([172.0, 176.0, 186.0], dtype=np.float32)
        arrow_col = text_col
        if has_bullet and vista.accent_route in ROUTE_COLORS:
            ac = np.array(ROUTE_COLORS[vista.accent_route], dtype=np.float32)
            arrow_col = ac * 0.72 + 255.0 * 0.28

        cursor = x0
        for idx, ch in enumerate(chars):
            if idx == 0 and ch in DIR_ARROW_GLYPHS:
                pattern = DIR_ARROW_GLYPHS[ch]
                col = arrow_col
            else:
                pattern = FONT_3X5.get(ch)
                col = text_col
            if pattern is not None:
                for dy, row in enumerate(pattern):
                    py = y0 + dy
                    if py < 0 or py >= h:
                        continue
                    for dx, bit in enumerate(row):
                        if bit:
                            px = cursor + dx
                            if 0 <= px < w:
                                buf[py, px] = buf[py, px] * (1.0 - text_alpha) + col * text_alpha
            cursor += 7 if (idx == 0 and has_leading_arrow) else 4

    # ------------------------------------------------------------------
    # Screensaver Metadata
    # ------------------------------------------------------------------
    @classmethod
    def get_id(cls) -> str:
        return 'subway_map'

    @classmethod
    def get_name(cls) -> str:
        return 'NYC Subway Live Map'

    @classmethod
    def get_description(cls) -> str:
        return 'Zoomable Vignelli-style live NYC subway map anchored in Prospect Heights.'
