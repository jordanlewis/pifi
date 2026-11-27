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
DEFAULT_UPDATE_INTERVAL = 30.0
DEFAULT_DWELL_DURATION = 12.0
DEFAULT_SHOW_LABELS = True
DEFAULT_HOME_ONLY = False
DEFAULT_TICK_SLEEP = 0.033

TRANSITION_DURATION = 3.2
FETCH_TIMEOUT_SEC = 6.0
LIVE_DATA_STALE_SEC = 180.0
STALL_HOLD_SEC = 75.0
EVENT_SPOTLIGHT_COOLDOWN_SEC = 48.0

# Home anchor: Prospect Pl & Washington Ave, Prospect Heights, Brooklyn
HOME_POS: tuple[float, float] = (147.0, 190.0)

# Public MTA GTFS-Realtime endpoints (no API key required)
MTA_FEED_URLS: tuple[str, ...] = (
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-ace',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-bdfm',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-g',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-jz',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-l',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-nqrw',
    'https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-7',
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

# Express/local corridor pairs for live overtake detection: (express, local)
OVERTAKE_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ('4', '2'), ('4', '3'), ('5', '2'), ('5', '3'),
    ('4', '6'), ('5', '6'),
    ('2', '1'), ('3', '1'),
    ('A', 'C'), ('A', 'E'),
    ('B', 'Q'), ('D', 'R'), ('N', 'R'), ('Q', 'R'),
    ('D', 'N'),
})

# Ambient dark-glass context colors
WATER_COLOR = np.array([3.5, 8.5, 17.5], dtype=np.float32)
PARK_COLOR = np.array([4.0, 13.0, 7.5], dtype=np.float32)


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
    held_hint: bool
    stop_id: str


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
    stalled: bool = False
    stall_remaining: float = 0.0
    overtake_flash: float = 0.0
    last_moved_ts: float = 0.0
    last_moved_dist: float = 0.0
    is_live: bool = False


@dataclass(frozen=True)
class CameraVista:
    """Named camera destination in world space."""

    key: str
    label: str
    cx: float
    cy: float
    zoom: float           # world units / pixel at reference 64x32 display
    is_alert: bool = False
    alert_color: tuple[int, int, int] = (235, 165, 55)


# Curated NYC Vignelli vistas (always anchored on HOME Prospect Heights!)
# Home & Barclays use exact 1.00 world-unit/pixel scaling for pixel-perfect
# 1:1 Vignelli octilinear alignment on 64x32 displays.
VISTA_HOME = CameraVista(
    key='home',
    label='PROSPECT',
    cx=143.5,
    cy=190.5,
    zoom=1.00,
)

CURATED_VISTAS: tuple[CameraVista, ...] = (
    CameraVista('barclays', 'BARCLAYS', 120.5, 182.5, 1.00),
    CameraVista('lower_manh', 'BRIDGES', 100.0, 156.0, 1.50),
    CameraVista('times_sq', 'TIMES SQ', 92.0, 106.5, 1.42),
    CameraVista('14_st', '14 ST / L', 108.0, 122.0, 1.38),
    CameraVista('queensboro', 'QUEENS', 142.0, 96.0, 1.36),
    CameraVista('nyc_overview', 'NYC LIVE', 150.0, 146.0, 3.85),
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


def parse_gtfs_feed_message(
    feed: Any,
    now_ts: float,
) -> list[LiveTrainSample]:
    """Parse a gtfs_realtime_pb2.FeedMessage into LiveTrainSample records.

    Handles both ``trip_update`` stop-time schedules (interpolating smooth
    positions between consecutive mapped stops) and ``vehicle`` positions
    (detecting ``STOPPED_AT`` dwells and overdue/held trains).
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
        mapped: list[tuple[float, str, float, float]] = []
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
            mapped.append((track.stop_dist[parent], parent, arr, dep))

        if not mapped:
            continue

        # Determine travel direction along the route polyline
        direction = 1
        if len(mapped) >= 2:
            delta_d = mapped[-1][0] - mapped[0][0]
            if delta_d < -0.1:
                direction = -1
        elif tu.stop_time_update and tu.stop_time_update[0].stop_id.endswith('N'):
            direction = -1

        veh_info = vehicles.get(trip_id)
        placed: LiveTrainSample | None = None

        # 1) Check if vehicle report explicitly says STOPPED_AT a mapped stop
        if veh_info is not None:
            v_stop, v_status, v_ts = veh_info
            if v_status == 1 and v_stop in track.stop_dist:
                stop_d = track.stop_dist[v_stop]
                # Check if departure time at this stop is significantly overdue
                held_hint = False
                for _, sid, _a, dep_t in mapped:
                    if sid == v_stop and dep_t > 0.0 and (now_ts - dep_t) >= STALL_HOLD_SEC:
                        held_hint = True
                        break
                if not held_hint and v_ts > 0 and (now_ts - float(v_ts)) >= STALL_HOLD_SEC + 15.0:
                    held_hint = True
                placed = LiveTrainSample(
                    trip_id=trip_id,
                    route=route,
                    dist=stop_d,
                    speed=0.0,
                    direction=direction,
                    dwelling=True,
                    held_hint=held_hint,
                    stop_id=v_stop,
                )

        # 2) Interpolate between consecutive mapped stop_time_updates bracketing now_ts
        if placed is None:
            for i in range(len(mapped) - 1):
                d0, sid0, arr0, dep0 = mapped[i]
                d1, _sid1, arr1, _dep1 = mapped[i + 1]
                if arr0 <= now_ts <= dep0:
                    held_hint = (now_ts - arr0) >= STALL_HOLD_SEC
                    placed = LiveTrainSample(
                        trip_id=trip_id,
                        route=route,
                        dist=d0,
                        speed=0.0,
                        direction=direction,
                        dwelling=True,
                        held_hint=held_hint,
                        stop_id=sid0,
                    )
                    break
                if dep0 <= now_ts <= arr1 and arr1 > dep0:
                    span_t = max(1.0, arr1 - dep0)
                    frac = (now_ts - dep0) / span_t
                    dist = d0 + (d1 - d0) * frac
                    speed = (d1 - d0) / span_t
                    # Cap extreme teleport speeds from quirky GTFS timestamps
                    speed = max(-3.5, min(3.5, speed))
                    placed = LiveTrainSample(
                        trip_id=trip_id,
                        route=route,
                        dist=dist,
                        speed=speed,
                        direction=1 if d1 >= d0 else -1,
                        dwelling=False,
                        held_hint=False,
                        stop_id=sid0,
                    )
                    break

        # 3) If now_ts is just ahead of the first stop (train approaching within 110s)
        if placed is None:
            d0, sid0, arr0, dep0 = mapped[0]
            dt_ahead = arr0 - now_ts
            if -STALL_HOLD_SEC * 2.0 <= dt_ahead <= 110.0:
                if dt_ahead < -STALL_HOLD_SEC and len(mapped) >= 2:
                    # Past first stop's time and still hasn't cleared
                    placed = LiveTrainSample(
                        trip_id=trip_id,
                        route=route,
                        dist=d0,
                        speed=0.0,
                        direction=direction,
                        dwelling=True,
                        held_hint=True,
                        stop_id=sid0,
                    )
                else:
                    # Smoothly approach the first upcoming stop
                    avg_speed = 0.22 * direction
                    if len(mapped) >= 2 and mapped[1][2] > dep0:
                        est = (mapped[1][0] - d0) / max(10.0, mapped[1][2] - dep0)
                        avg_speed = max(-2.0, min(2.0, est))
                    est_dist = max(0.0, min(track.total_len, d0 - avg_speed * max(0.0, dt_ahead)))
                    placed = LiveTrainSample(
                        trip_id=trip_id,
                        route=route,
                        dist=est_dist,
                        speed=avg_speed,
                        direction=direction,
                        dwelling=(dt_ahead <= 4.0),
                        held_hint=False,
                        stop_id=sid0,
                    )

        if placed is not None:
            seen_trips.add(trip_id)
            samples.append(placed)

    return samples


# ---------------------------------------------------------------------------
# Fast Vectorized Water & Park Context Mask
# ---------------------------------------------------------------------------
def _compute_context_masks(
    wx: NDArray[np.float32],
    wy: NDArray[np.float32],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return (water_mask, park_mask) on the (H, W) world coordinate grid."""
    # Hudson River (west of Manhattan)
    hudson = (wx >= 42.0) & (wx <= 66.5) & (wy >= 10.0) & (wy <= 165.0)
    # Upper New York Bay (south of Manhattan tip, west of Brooklyn shoreline)
    upper_bay = (wy > 165.0) & (wy <= 256.0) & (wx >= 38.0) & (wx <= 104.0 - 0.12 * (wy - 165.0))
    # East River channel (Manhattan east edge x=97.5 -> Queens/Brooklyn west edge x=111.5)
    east_river_upper = (wx >= 97.5) & (wx <= 111.5) & (wy >= 52.0) & (wy <= 164.0)
    # East River bend around tip of Manhattan into Upper Bay (45 deg diagonal channel)
    east_river_bend = (
        (wy >= 156.0)
        & (wy <= 178.0)
        & ((wx + wy) >= 254.0)
        & ((wx + wy) <= 274.0)
        & (wx >= 84.0)
        & (wx <= 112.0)
    )
    # Thin Harlem River separating Upper Manhattan from Bronx
    harlem_river = (wy >= 49.0) & (wy <= 52.5) & (wx >= 79.0) & (wx <= 98.0)

    water = hudson | upper_bay | east_river_upper | east_river_bend | harlem_river

    # Central Park (classic Vignelli rectangle)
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

        # Trains & events
        self._trains: list[TrainState] = []
        self._using_live: bool = False
        self._last_overtake_check: float = 0.0
        self._prev_pair_along: dict[tuple[str, str], float] = {}
        self._recent_overtakes: list[tuple[float, float, float, str]] = []  # (sim_t, wx, wy, route)
        self._spotlighted_trains: dict[str, float] = {}  # train_id -> sim_time last spotlighted
        self._next_synthetic_stall: float = 16.0

        # Background MTA GTFS-RT fetcher state
        self._stop_event = threading.Event()
        self._fetch_thread: threading.Thread | None = None
        self._live_lock = threading.Lock()
        self._pending_live_samples: list[LiveTrainSample] | None = None
        self._pending_live_ts: float = 0.0
        self._last_live_apply_ts: float = 0.0

        # Camera director state
        self._current_vista: CameraVista = VISTA_HOME
        self._cam_x: float = VISTA_HOME.cx
        self._cam_y: float = VISTA_HOME.cy
        self._cam_zoom: float = VISTA_HOME.zoom
        self._in_transition: bool = False
        self._trans_start_t: float = 0.0
        self._trans_from: tuple[float, float, float] = (VISTA_HOME.cx, VISTA_HOME.cy, VISTA_HOME.zoom)
        self._trans_to: CameraVista = VISTA_HOME
        self._dwell_start_t: float = 0.0
        self._vista_cursor: int = 0
        self._hops_since_home: int = 0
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
        self._last_overtake_check = 0.0
        self._prev_pair_along.clear()
        self._recent_overtakes.clear()
        self._spotlighted_trains.clear()
        self._next_synthetic_stall = self._rng.uniform(14.0, 24.0)

        # Reset camera directly at HOME: Prospect Heights
        self._current_vista = VISTA_HOME
        self._cam_x = VISTA_HOME.cx
        self._cam_y = VISTA_HOME.cy
        self._cam_zoom = VISTA_HOME.zoom
        self._in_transition = False
        self._dwell_start_t = 0.0
        self._label_start_t = 0.0
        self._vista_cursor = 0
        self._hops_since_home = 0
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
        self._detect_overtakes()
        self._update_camera()
        frame = self._render_frame()
        self._led_frame_player.play_frame(frame)

    # ------------------------------------------------------------------
    # Background Live MTA GTFS-Realtime Poller
    # ------------------------------------------------------------------
    def _live_fetch_loop(self) -> None:
        session = requests.Session()
        session.headers.update({'User-Agent': 'pifi-subway-map/1.0'})
        try:
            while not self._stop_event.is_set():
                samples = self._fetch_all_feeds(session)
                if samples and not self._stop_event.is_set():
                    with self._live_lock:
                        self._pending_live_samples = samples
                        self._pending_live_ts = time.time()
                self._stop_event.wait(self._update_interval)
        finally:
            session.close()

    def _fetch_all_feeds(self, session: requests.Session) -> list[LiveTrainSample]:
        all_samples: list[LiveTrainSample] = []
        now_ts = time.time()
        for url in MTA_FEED_URLS:
            if self._stop_event.is_set():
                return []
            try:
                resp = session.get(url, timeout=FETCH_TIMEOUT_SEC)
                if resp.status_code != 200 or not resp.content:
                    continue
                feed: Any = gtfs_realtime_pb2.FeedMessage()
                feed.ParseFromString(resp.content)
                all_samples.extend(parse_gtfs_feed_message(feed, now_ts))
            except Exception as exc:
                self._logger.debug(f"MTA feed fetch skipped ({url}): {exc}")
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
        """Merge live GTFS-RT train samples smoothly into active TrainState list."""
        existing = {t.train_id: t for t in self._trains if t.is_live}
        merged: list[TrainState] = []

        for s in samples:
            track = ROUTE_TRACKS.get(s.route)
            if track is None:
                continue
            prev = existing.get(s.trip_id)
            if prev is not None:
                moved = abs(s.dist - prev.last_moved_dist)
                # Ignore terminal hold zones (within 3 world units of either end)
                near_terminal = s.dist <= 3.0 or s.dist >= (track.total_len - 3.0)
                if moved >= 0.55:
                    last_moved_ts = snap_ts
                    last_moved_dist = s.dist
                    stalled = s.held_hint and not near_terminal
                else:
                    last_moved_ts = prev.last_moved_ts
                    last_moved_dist = prev.last_moved_dist
                    stalled = (
                        (s.held_hint or (snap_ts - last_moved_ts) >= STALL_HOLD_SEC)
                        and not near_terminal
                    )
                prev.target_dist = s.dist
                prev.speed = 0.0 if stalled else s.speed
                prev.direction = s.direction
                prev.dwelling = s.dwelling
                prev.stalled = stalled
                prev.last_moved_ts = last_moved_ts
                prev.last_moved_dist = last_moved_dist
                merged.append(prev)
            else:
                wx, wy, ux, uy = track.sample(s.dist, s.direction)
                near_terminal = s.dist <= 3.0 or s.dist >= (track.total_len - 3.0)
                stalled = s.held_hint and not near_terminal
                merged.append(
                    TrainState(
                        train_id=s.trip_id,
                        route=s.route,
                        dist=s.dist,
                        target_dist=s.dist,
                        speed=0.0 if stalled else s.speed,
                        direction=s.direction,
                        wx=wx,
                        wy=wy,
                        ux=ux,
                        uy=uy,
                        dwelling=s.dwelling,
                        stalled=stalled,
                        last_moved_ts=snap_ts,
                        last_moved_dist=s.dist,
                        is_live=True,
                    )
                )

        if merged:
            self._trains = merged
            self._using_live = True
            self._prev_pair_along.clear()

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
        if self._using_live:
            self._update_live_trains(dt)
        else:
            self._update_synthetic_trains(dt)

    def _update_live_trains(self, dt: float) -> None:
        for train in self._trains:
            track = ROUTE_TRACKS.get(train.route)
            if track is None:
                continue
            if train.overtake_flash > 0.0:
                train.overtake_flash = max(0.0, train.overtake_flash - dt * 1.45)

            if not train.stalled:
                # Dead-reckon smoothly along track + softly converge toward latest GTFS snapshot
                train.target_dist = max(0.0, min(track.total_len, train.target_dist + train.speed * dt))
                err = train.target_dist - train.dist
                if abs(err) > 14.0:
                    train.dist = train.target_dist
                else:
                    train.dist += err * min(1.0, dt * 2.5)
                train.dist = max(0.0, min(track.total_len, train.dist))

            train.wx, train.wy, train.ux, train.uy = track.sample(train.dist, train.direction)

    def _update_synthetic_trains(self, dt: float) -> None:
        # Periodically trigger a realistic held/stalled signal incident on a key corridor
        has_stall = any(t.stalled for t in self._trains)
        if not has_stall and self._sim_time >= self._next_synthetic_stall:
            self._trigger_synthetic_stall()
            self._next_synthetic_stall = self._sim_time + self._rng.uniform(36.0, 56.0)

        # Group by (route, direction) to enforce realistic block signaling / queueing!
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

                if train.stalled:
                    train.stall_remaining -= dt
                    if train.stall_remaining <= 0.0:
                        train.stalled = False
                    train.wx, train.wy, train.ux, train.uy = track.sample(train.dist, train.direction)
                    lead_dist = train.dist
                    continue

                if train.dwelling:
                    train.dwell_remaining -= dt
                    if train.dwell_remaining <= 0.0:
                        train.dwelling = False
                        train.next_stop_idx = self._find_next_stop_idx(track, train.dist, train.direction)
                    train.wx, train.wy, train.ux, train.uy = track.sample(train.dist, train.direction)
                    lead_dist = train.dist
                    continue

                # Block-signal spacing behind a leading train on the same track
                eff_speed = train.speed
                if lead_dist is not None:
                    gap = (lead_dist - train.dist) * direction
                    if 0.0 < gap < 4.5:
                        eff_speed = 0.0
                    elif 4.5 <= gap < 10.5:
                        eff_speed *= (gap - 4.5) / 6.0

                new_dist = train.dist + eff_speed * dt

                # Check station stop dwell
                if track.stop_list and 0 <= train.next_stop_idx < len(track.stop_list):
                    stop_d, _sid, is_exp_stop = track.stop_list[train.next_stop_idx]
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
                            train.dwell_remaining = self._rng.uniform(0.9, 1.9)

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

    def _trigger_synthetic_stall(self) -> None:
        """Select a visible mid-corridor train for a realistic signal hold."""
        priority_routes = ('2', '3', '4', 'Q', 'B', 'C', 'G', 'L', 'A', 'N')
        candidates: list[TrainState] = []
        for t in self._trains:
            if t.route not in priority_routes:
                continue
            track = ROUTE_TRACKS[t.route]
            # Avoid outer terminals so queued trains visibly stack behind it
            if 18.0 < t.dist < (track.total_len - 18.0):
                # Prefer core Brooklyn/Manhattan zone
                if 70.0 <= t.wx <= 185.0 and 82.0 <= t.wy <= 212.0:
                    candidates.append(t)
        if not candidates:
            return
        # Strongly favor trains near Prospect Heights / Barclays / Midtown
        candidates.sort(
            key=lambda t: math.hypot(t.wx - HOME_POS[0], t.wy - HOME_POS[1]) + self._rng.uniform(0.0, 55.0)
        )
        chosen = candidates[0]
        chosen.stalled = True
        chosen.dwelling = False
        chosen.stall_remaining = self._rng.uniform(18.0, 25.0)

    # ------------------------------------------------------------------
    # Express Overtake Detection (Live + Synthetic)
    # ------------------------------------------------------------------
    def _detect_overtakes(self) -> None:
        if (self._sim_time - self._last_overtake_check) < 0.20:
            return
        self._last_overtake_check = self._sim_time

        # Prune stale overtake records (> 7s old)
        self._recent_overtakes = [
            ev for ev in self._recent_overtakes if (self._sim_time - ev[0]) <= 7.0
        ]

        # Separate express and local trains in core corridors
        exp_trains = [t for t in self._trains if t.route in ('4', '5', '2', '3', 'A', 'B', 'D', 'N', 'Q') and not t.stalled]
        loc_trains = [t for t in self._trains if t.route in ('1', '2', '3', '6', 'C', 'E', 'Q', 'R', 'N')]

        new_along: dict[tuple[str, str], float] = {}
        for exp in exp_trains:
            for loc in loc_trains:
                if (exp.route, loc.route) not in OVERTAKE_PAIRS:
                    continue
                dx = exp.wx - loc.wx
                dy = exp.wy - loc.wy
                if abs(dx) > 10.0 or abs(dy) > 10.0:
                    continue
                # Same heading check
                dot = exp.ux * loc.ux + exp.uy * loc.uy
                if dot < 0.55:
                    continue
                # Perpendicular separation check (parallel corridor)
                perp = abs(dx * (-exp.uy) + dy * exp.ux)
                if perp > 5.2:
                    continue
                along = dx * exp.ux + dy * exp.uy
                pair_key = (exp.train_id, loc.train_id)
                new_along[pair_key] = along
                prev = self._prev_pair_along.get(pair_key)
                if prev is not None and prev < 0.0 <= along:
                    exp.overtake_flash = 1.0
                    loc.overtake_flash = 0.85
                    self._recent_overtakes.append((self._sim_time, exp.wx, exp.wy, exp.route))

        self._prev_pair_along = new_along

    # ------------------------------------------------------------------
    # Cinematic Camera Director (Parabolic Zoom-Out -> Pan -> Zoom-In)
    # ------------------------------------------------------------------
    def _update_camera(self) -> None:
        if self._home_only:
            self._cam_x = VISTA_HOME.cx
            self._cam_y = VISTA_HOME.cy
            self._cam_zoom = VISTA_HOME.zoom
            self._in_transition = False
            return

        if self._in_transition:
            elapsed = self._sim_time - self._trans_start_t
            u = min(1.0, max(0.0, elapsed / TRANSITION_DURATION))
            # C2-continuous quintic smoothstep for fluid takeoff & landing
            s = u * u * u * (u * (6.0 * u - 15.0) + 10.0)

            x0, y0, z0 = self._trans_from
            x1, y1, z1 = self._trans_to.cx, self._trans_to.cy, self._trans_to.zoom

            self._cam_x = x0 + (x1 - x0) * s
            self._cam_y = y0 + (y1 - y0) * s

            # Parabolic zoom-out hump in log-zoom space proportional to pan distance
            dist = math.hypot(x1 - x0, y1 - y0)
            travel_zoom = max(z0, z1, min(4.85, max(z0, z1) + dist / 38.0))
            log_z0 = math.log(z0)
            log_z1 = math.log(z1)
            log_peak = math.log(travel_zoom)
            base_log_z = log_z0 + (log_z1 - log_z0) * s
            arc = math.sin(math.pi * u) ** 1.35
            extra_lift = max(0.0, log_peak - 0.5 * (log_z0 + log_z1))
            self._cam_zoom = math.exp(base_log_z + extra_lift * arc)

            if u >= 1.0:
                self._cam_x = x1
                self._cam_y = y1
                self._cam_zoom = z1
                self._current_vista = self._trans_to
                self._in_transition = False
                self._dwell_start_t = self._sim_time
                self._label_start_t = self._sim_time
        else:
            dwell_elapsed = self._sim_time - self._dwell_start_t
            target_dwell = self._dwell_duration
            if self._current_vista.is_alert:
                target_dwell = min(self._dwell_duration, 8.5)
            if dwell_elapsed >= target_dwell:
                next_vista = self._pick_next_vista()
                self._start_transition(next_vista)

    def _start_transition(self, target: CameraVista) -> None:
        self._in_transition = True
        self._trans_start_t = self._sim_time
        self._trans_from = (self._cam_x, self._cam_y, self._cam_zoom)
        self._trans_to = target

    def _pick_next_vista(self) -> CameraVista:
        # Return home to Prospect Heights every 3 vistas
        if self._current_vista.key != 'home' and self._hops_since_home >= 3:
            self._hops_since_home = 0
            return VISTA_HOME

        self._hops_since_home += 1

        # Priority 1: Live stalled / held train alert
        stalled_candidates = [
            t for t in self._trains
            if t.stalled
            and (self._sim_time - self._spotlighted_trains.get(t.train_id, -999.0)) > EVENT_SPOTLIGHT_COOLDOWN_SEC
        ]
        if stalled_candidates:
            # Prefer nearest stalled train to home
            stalled_candidates.sort(
                key=lambda t: math.hypot(t.wx - HOME_POS[0], t.wy - HOME_POS[1])
            )
            t = stalled_candidates[0]
            self._spotlighted_trains[t.train_id] = self._sim_time
            r_lbl = 'S' if t.route in ('FS', 'GS') else t.route
            return CameraVista(
                key=f'held_{t.train_id}',
                label=f'HELD {r_lbl}',
                cx=round(t.wx) + 0.5,
                cy=round(t.wy) + 0.5,
                zoom=1.00,
                is_alert=True,
                alert_color=(245, 160, 48),
            )

        # Priority 2: Recent express overtake
        if self._recent_overtakes:
            _t0, ox, oy, oroute = self._recent_overtakes[-1]
            self._recent_overtakes.clear()
            return CameraVista(
                key=f'exp_{oroute}',
                label=f'EXP {oroute}',
                cx=round(ox) + 0.5,
                cy=round(oy) + 0.5,
                zoom=1.00,
                is_alert=False,
            )

        # Priority 3: Iconic NYC Vignelli vistas in clean rotation
        vista = CURATED_VISTAS[self._vista_cursor % len(CURATED_VISTAS)]
        self._vista_cursor += 1
        return vista

    def set_camera_for_preview(
        self,
        cx: float,
        cy: float,
        zoom: float,
        label: str = '',
        is_alert: bool = False,
        in_transition: bool = False,
    ) -> None:
        """Position camera deterministically (useful for testing/contact sheets)."""
        self._cam_x = cx
        self._cam_y = cy
        self._cam_zoom = zoom
        self._in_transition = in_transition
        self._current_vista = CameraVista(
            key='preview',
            label=label,
            cx=cx,
            cy=cy,
            zoom=zoom,
            is_alert=is_alert,
        )
        self._dwell_start_t = self._sim_time
        self._label_start_t = self._sim_time - 0.8 if label else -99.0
        self._cached_map_key = None

    # ------------------------------------------------------------------
    # Rendering Pipeline (Vectorized Static Map Cache + Live Interlocking)
    # ------------------------------------------------------------------
    def _world_to_screen(self, wx: float, wy: float, eff_zoom: float) -> tuple[float, float]:
        sx = (wx - self._cam_x) / eff_zoom + (self._width * 0.5) - 0.5
        sy = (wy - self._cam_y) / eff_zoom + (self._height * 0.5) - 0.5
        return sx, sy

    def _render_static_map(self, eff_zoom: float) -> NDArray[np.float32]:
        """Render background water/parks, crisp Vignelli tracks, and hub ticks."""
        w, h = self._width, self._height
        # Quantized cache key prevents redundant redraws while dwelling (80% of frames!)
        moving_flag = 1 if self._in_transition else 0
        cache_key = (
            int(round(self._cam_x * 20.0)),
            int(round(self._cam_y * 20.0)),
            int(round(eff_zoom * 200.0)),
            moving_flag,
        )
        if self._cached_map is not None and self._cached_map_key == cache_key:
            return self._cached_map

        buf = np.zeros((h, w, 3), dtype=np.float32)

        # 1) Whisper-dark water channels & Central/Prospect Park polygons
        gx = self._px_offset * eff_zoom + self._cam_x
        gy = self._py_offset * eff_zoom + self._cam_y
        wx_grid = np.broadcast_to(gx[None, :], (h, w))
        wy_grid = np.broadcast_to(gy[:, None], (h, w))
        water_mask, park_mask = _compute_context_masks(wx_grid, wy_grid)
        buf[water_mask] = WATER_COLOR
        buf[park_mask] = PARK_COLOR

        # 2) Octilinear Vignelli track lines
        half_w = (w * 0.5 + 2.0) * eff_zoom
        half_h = (h * 0.5 + 2.0) * eff_zoom
        vx0 = self._cam_x - half_w
        vx1 = self._cam_x + half_w
        vy0 = self._cam_y - half_h
        vy1 = self._cam_y + half_h

        vis_mask = (
            (_SEG_MAX_X >= vx0)
            & (_SEG_MIN_X <= vx1)
            & (_SEG_MAX_Y >= vy0)
            & (_SEG_MIN_Y <= vy1)
        )
        vis_indices = np.flatnonzero(vis_mask)

        # Track brightness: gleaming smoked-glass ~36% zoomed in, ~24% wide overview
        ref_zoom = self._cam_zoom
        if ref_zoom <= 1.2:
            track_gain = 0.36
        elif ref_zoom >= 4.0:
            track_gain = 0.24
        else:
            t_z = (ref_zoom - 1.2) / 2.8
            track_gain = 0.36 - 0.12 * t_z

        inv_zoom = 1.0 / eff_zoom
        cx_shift = w * 0.5 - 0.5
        cy_shift = h * 0.5 - 0.5

        use_aa = self._in_transition and ref_zoom < 3.0

        for idx in vis_indices:
            sx0 = (float(_SEG_X0[idx]) - self._cam_x) * inv_zoom + cx_shift
            sy0 = (float(_SEG_Y0[idx]) - self._cam_y) * inv_zoom + cy_shift
            sx1 = (float(_SEG_X1[idx]) - self._cam_x) * inv_zoom + cx_shift
            sy1 = (float(_SEG_Y1[idx]) - self._cam_y) * inv_zoom + cy_shift

            col = _SEG_COLORS[idx] * track_gain

            if use_aa:
                self._draw_segment_soft(buf, sx0, sy0, sx1, sy1, col)
            else:
                self._draw_segment_crisp(buf, sx0, sy0, sx1, sy1, col)

        # 3) Subtle refined station ticks when zoomed into neighborhoods / hubs
        if ref_zoom <= 1.65:
            st_x = (_STATION_X - self._cam_x) * inv_zoom + cx_shift
            st_y = (_STATION_Y - self._cam_y) * inv_zoom + cy_shift
            ix = np.rint(st_x).astype(np.int32)
            iy = np.rint(st_y).astype(np.int32)
            in_bounds = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            tick_col = np.array([102.0, 106.0, 114.0], dtype=np.float32)
            # Blend subtle silver hub marker into the track pixel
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
        base_map = self._render_static_map(eff_zoom)
        buf = base_map.copy()

        # Draw HOME beacon (Prospect Pl & Washington Ave)
        self._draw_home_beacon(buf, eff_zoom)

        # Draw live luminous train pulse packets + overtake glints + stall rings
        self._draw_trains(buf, eff_zoom)

        # Optional quiet location tag (only on >= 48px wide displays, fades away cleanly)
        if self._show_labels and self._width >= 48 and not self._in_transition:
            self._draw_location_tag(buf)

        return np.clip(buf, 0.0, 255.0).astype(np.uint8)

    def _draw_home_beacon(self, buf: NDArray[np.float32], eff_zoom: float) -> None:
        """Render the quiet pulsing warm-ivory beacon at Prospect Pl & Washington Ave."""
        hx, hy = self._world_to_screen(HOME_POS[0], HOME_POS[1], eff_zoom)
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

    def _draw_trains(self, buf: NDArray[np.float32], eff_zoom: float) -> None:
        """Render all visible trains as luminous directional pulse packets."""
        w, h = self._width, self._height
        ref_zoom = self._cam_zoom
        tight_view = ref_zoom <= 2.4
        inv_zoom = 1.0 / eff_zoom
        cx_shift = w * 0.5 - 0.5
        cy_shift = h * 0.5 - 0.5
        stalled_trains: list[tuple[float, float, TrainState]] = []

        for train in self._trains:
            sx = (train.wx - self._cam_x) * inv_zoom + cx_shift
            sy = (train.wy - self._cam_y) * inv_zoom + cy_shift
            if sx < -3.0 or sx > w + 2.0 or sy < -3.0 or sy > h + 2.0:
                continue

            if train.stalled:
                stalled_trains.append((sx, sy, train))
                continue

            r, g, b = ROUTE_COLORS[train.route]
            body = np.array([float(r), float(g), float(b)], dtype=np.float32)
            # Leading head pixel: hot luminous white-tinted core when zoomed in,
            # richer saturated MTA color at wide overview to prevent pastel washout
            flash = train.overtake_flash
            base_white = 0.42 if tight_view else 0.22
            white_mix = min(0.92, base_white + 0.48 * flash)
            head = body * (1.0 - white_mix) + 255.0 * white_mix

            # Tail pixel(s) trailing along -u
            if tight_view and not train.dwelling:
                # Subtle 2px fading trail + bright body + hot head
                tx2 = int(round(sx - train.ux * 2.0))
                ty2 = int(round(sy - train.uy * 2.0))
                if 0 <= tx2 < w and 0 <= ty2 < h:
                    buf[ty2, tx2] = np.maximum(buf[ty2, tx2], body * 0.52)

            tx1 = int(round(sx - train.ux * 1.05))
            ty1 = int(round(sy - train.uy * 1.05))
            if 0 <= tx1 < w and 0 <= ty1 < h:
                tail_gain = 0.62 if not tight_view else (0.78 if train.dwelling else 0.96)
                if tight_view:
                    buf[ty1, tx1] = np.maximum(buf[ty1, tx1], body * tail_gain)
                else:
                    # Painter blend at wide overview prevents multi-trunk white clipping
                    buf[ty1, tx1] = buf[ty1, tx1] * 0.25 + body * tail_gain

            hx = int(round(sx))
            hy = int(round(sy))
            if 0 <= hx < w and 0 <= hy < h:
                if tight_view:
                    buf[hy, hx] = np.maximum(buf[hy, hx], head)
                else:
                    buf[hy, hx] = head

            # Crisp momentary specular glint on express overtake!
            if flash > 0.25 and tight_view:
                glint = np.array([255.0, 255.0, 255.0], dtype=np.float32) * (flash * 0.55)
                px = int(round(sx - train.uy))
                py = int(round(sy + train.ux))
                if 0 <= px < w and 0 <= py < h:
                    buf[py, px] = np.maximum(buf[py, px], glint)

        # Draw stalled / held trains LAST so interlocking hazard rings always pop!
        for sx, sy, train in stalled_trains:
            self._draw_stalled_train(buf, sx, sy, train, tight_view)

    def _draw_stalled_train(
        self,
        buf: NDArray[np.float32],
        sx: float,
        sy: float,
        train: TrainState,
        tight_view: bool,
    ) -> None:
        w, h = self._width, self._height
        ix = int(round(sx))
        iy = int(round(sy))

        phase = (self._sim_time * 1.25) % 1.0
        blink = 0.5 + 0.5 * math.sin(self._sim_time * 7.5)
        amber = np.array([255.0, 170.0, 20.0], dtype=np.float32)
        red = np.array([255.0, 32.0, 24.0], dtype=np.float32)
        white_hot = np.array([255.0, 238.0, 196.0], dtype=np.float32)
        line_col = np.array(ROUTE_COLORS[train.route], dtype=np.float32)

        if tight_view:
            # 1) Subtle 1px dark contrast moat around the held block so the ring pops cleanly
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                px, py = ix + ox, iy + oy
                if 0 <= px < w and 0 <= py < h:
                    buf[py, px] *= 0.35

            # 2) Crisp permanent inner interlocking amber/red diamond at Manhattan radius 2
            inner_gain = 0.62 + 0.38 * blink
            inner_col = (amber * 0.65 + red * 0.35) * inner_gain
            for dx, dy in (
                (-2, 0), (2, 0), (0, -2), (0, 2),
                (-1, -1), (1, -1), (-1, 1), (1, 1),
            ):
                px, py = ix + dx, iy + dy
                if 0 <= px < w and 0 <= py < h:
                    buf[py, px] = np.maximum(buf[py, px], inner_col)

            # 3) Expanding outer sonar pulse ring (radius 2.2 -> 4.6)
            radius = 2.2 + phase * 2.4
            ring_alpha = (1.0 - phase) * 0.92
            ring_col = amber * (1.0 - 0.6 * phase) + red * (0.6 * phase)
            r_int = int(math.ceil(radius)) + 1
            for dy in range(-r_int, r_int + 1):
                py = iy + dy
                if py < 0 or py >= h:
                    continue
                for dx in range(-r_int, r_int + 1):
                    px = ix + dx
                    if px < 0 or px >= w:
                        continue
                    dist = math.hypot(dx, dy)
                    if abs(dist - radius) <= 0.52:
                        weight = (1.0 - abs(dist - radius) / 0.52) * ring_alpha
                        buf[py, px] = np.maximum(buf[py, px], ring_col * weight)

            # 4) Blinking scarlet interlocking signal pip beside track
            sig_x = ix + int(round(-train.uy * 3.0))
            sig_y = iy + int(round(train.ux * 3.0))
            if 0 <= sig_x < w and 0 <= sig_y < h and blink > 0.30:
                buf[sig_y, sig_x] = red
        else:
            # Wide overview: unmistakable pulsing amber/red 4-neighbor beacon
            halo_col = (amber * 0.6 + red * 0.4) * (0.45 + 0.55 * blink)
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                px, py = ix + ox, iy + oy
                if 0 <= px < w and 0 <= py < h:
                    buf[py, px] = np.maximum(buf[py, px], halo_col)

        # 5) Stalled train core: blazing white-amber strobe over route body
        core = line_col * (0.35 + 0.35 * (1.0 - blink)) + white_hot * (0.35 + 0.45 * blink)
        if 0 <= ix < w and 0 <= iy < h:
            buf[iy, ix] = np.clip(core, 0.0, 255.0)
        bx = int(round(sx - train.ux))
        by = int(round(sy - train.uy))
        if 0 <= bx < w and 0 <= by < h:
            buf[by, bx] = np.clip(line_col * 0.85 + red * 0.35, 0.0, 255.0)

    def _draw_location_tag(self, buf: NDArray[np.float32]) -> None:
        """Quietly fade a minimal 3x5 location tag in bottom-left, then vanish."""
        label = self._current_vista.label
        if not label:
            return
        age = self._sim_time - self._label_start_t
        if age < 0.0 or age > 4.2:
            return

        # Smooth fade in (0.4s) -> hold (3.1s) -> fade out (0.7s)
        if age < 0.4:
            alpha = age / 0.4
        elif age < 3.5:
            alpha = 1.0
        else:
            alpha = max(0.0, 1.0 - (age - 3.5) / 0.7)

        if alpha <= 0.02:
            return

        w, h = self._width, self._height
        text_w = len(label) * 4 - 1
        x0 = 2
        y0 = h - 7
        if y0 < 1:
            return

        # Delicate dark glass scrim behind tag for crisp legibility without blocking map
        scrim_x0 = max(0, x0 - 1)
        scrim_y0 = max(0, y0 - 1)
        scrim_x1 = min(w, x0 + text_w + 1)
        scrim_y1 = min(h, y0 + 6)
        buf[scrim_y0:scrim_y1, scrim_x0:scrim_x1] *= (1.0 - 0.72 * alpha)

        if self._current_vista.is_alert:
            ar, ag, ab = self._current_vista.alert_color
            text_col = np.array([float(ar), float(ag), float(ab)], dtype=np.float32) * 0.90
        else:
            text_col = np.array([142.0, 146.0, 156.0], dtype=np.float32)

        cursor = x0
        for ch in label.upper():
            pattern = FONT_3X5.get(ch)
            if pattern is not None:
                for dy, row in enumerate(pattern):
                    py = y0 + dy
                    if py < 0 or py >= h:
                        continue
                    for dx, bit in enumerate(row):
                        if bit:
                            px = cursor + dx
                            if 0 <= px < w:
                                buf[py, px] = buf[py, px] * (1.0 - alpha) + text_col * alpha
            cursor += 4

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
