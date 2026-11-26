import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver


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
    """Rotate an RGB (0-255) color's hue smoothly for infinite procedural realms."""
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


class Airship(Screensaver):
    """
    Airship Odyssey — a steampunk pixel airship sailing endless floating sky realms.

    Designed as a widescreen 64x32 miniature sky-voyage (scaling cleanly to 32x16):
    - Dirigible-meets-galleon airship with brass-ribbed gas envelope, crimson belt,
      fluttering scarlet tail pennant, suspended mahogany gondola with 3 glowing
      golden cabin portholes, spinning brass propeller, forward navigation
      searchlight cone in dark skies, and curling sunlit/moonlit steam puffs.
    - Seamless crossfading panorama across 6 handcrafted sky-realms, then infinite
      procedurally remixed & harmonically palette-mutated sky worlds forever:
        0. Sunlit Cloud Archipelago (floating mossy islands, spinning windmills,
           cottages, waterfalls, gliding sky-birds)
        1. Crimson Canyon Spires (sunset coral/gold sky, red-rock mesas, floating
           sandstone arches with golden rim-lighting, drifting dust motes)
        2. Storm-Lit Sky Fortress (brooding tempest, diagonal silver rain, forked
           lightning rim-lighting floating citadel towers & amber beacon windows)
        3. Starlit Sky-Whale Sea (velvet starry night, crescent moon, majestic
           bioluminescent cyan/violet celestial sky-whales trailing star-motes)
        4. Floating Lantern Fleet (twilight plum sky, rising warm sky-lanterns,
           distant sister sky-ships & illuminated floating pagoda islets)
        5. Aurora Iceberg Skies (polar night with sweeping emerald & magenta
           aurora curtains, faceted floating glacial icebergs, drifting snow)
    """

    _BASE_REALMS: list[dict[str, Any]] = [
        {
            'kind': 'archipelago',
            'sky_top': (16.0, 88.0, 204.0),
            'sky_mid': (68.0, 158.0, 236.0),
            'sky_bot': (246.0, 212.0, 138.0),
            'cloud_top': (255.0, 250.0, 240.0),
            'cloud_bot': (122.0, 154.0, 206.0),
            'cloud_density': 0.92,
            'ship_tint': (1.02, 1.00, 0.96),
            'steam_col': (252.0, 250.0, 244.0),
            'daylight': 1.0,
            'star_vis': 0.0,
            'searchlight': 0.0,
        },
        {
            'kind': 'canyon',
            'sky_top': (46.0, 18.0, 72.0),
            'sky_mid': (194.0, 62.0, 52.0),
            'sky_bot': (255.0, 174.0, 62.0),
            'cloud_top': (134.0, 56.0, 84.0),
            'cloud_bot': (255.0, 162.0, 80.0),
            'cloud_density': 0.68,
            'ship_tint': (1.08, 0.86, 0.74),
            'steam_col': (255.0, 212.0, 172.0),
            'daylight': 0.62,
            'star_vis': 0.14,
            'searchlight': 0.24,
        },
        {
            'kind': 'storm',
            'sky_top': (8.0, 12.0, 28.0),
            'sky_mid': (20.0, 30.0, 54.0),
            'sky_bot': (14.0, 22.0, 44.0),
            'cloud_top': (44.0, 54.0, 82.0),
            'cloud_bot': (12.0, 16.0, 30.0),
            'cloud_density': 0.96,
            'ship_tint': (0.68, 0.76, 0.90),
            'steam_col': (158.0, 174.0, 204.0),
            'daylight': 0.12,
            'star_vis': 0.0,
            'searchlight': 1.0,
        },
        {
            'kind': 'whales',
            'sky_top': (4.0, 6.0, 22.0),
            'sky_mid': (10.0, 18.0, 48.0),
            'sky_bot': (22.0, 42.0, 82.0),
            'cloud_top': (102.0, 128.0, 174.0),
            'cloud_bot': (18.0, 28.0, 58.0),
            'cloud_density': 0.58,
            'ship_tint': (0.76, 0.86, 1.00),
            'steam_col': (180.0, 210.0, 244.0),
            'daylight': 0.14,
            'star_vis': 1.0,
            'searchlight': 0.88,
        },
        {
            'kind': 'lanterns',
            'sky_top': (14.0, 10.0, 38.0),
            'sky_mid': (48.0, 20.0, 66.0),
            'sky_bot': (112.0, 46.0, 72.0),
            'cloud_top': (92.0, 54.0, 96.0),
            'cloud_bot': (36.0, 20.0, 50.0),
            'cloud_density': 0.46,
            'ship_tint': (0.96, 0.80, 0.74),
            'steam_col': (232.0, 194.0, 176.0),
            'daylight': 0.22,
            'star_vis': 0.68,
            'searchlight': 0.64,
        },
        {
            'kind': 'aurora',
            'sky_top': (4.0, 10.0, 24.0),
            'sky_mid': (8.0, 28.0, 48.0),
            'sky_bot': (22.0, 66.0, 86.0),
            'cloud_top': (96.0, 168.0, 188.0),
            'cloud_bot': (16.0, 38.0, 60.0),
            'cloud_density': 0.40,
            'ship_tint': (0.78, 0.94, 0.98),
            'steam_col': (198.0, 236.0, 246.0),
            'daylight': 0.18,
            'star_vis': 0.85,
            'searchlight': 0.86,
        },
    ]

    # Curated tasteful atmospheric sky-harmonies for infinite procedural epochs
    # (prevents garish neon-green daytime skies while giving endless fantasy variety!)
    _PROCEDURAL_SKIES: list[dict[str, Any]] = [
        {   # Rose-Gold Alpine Dawn
            'sky_top': (38.0, 44.0, 118.0),
            'sky_mid': (148.0, 76.0, 128.0),
            'sky_bot': (255.0, 186.0, 124.0),
            'cloud_top': (255.0, 232.0, 224.0),
            'cloud_bot': (138.0, 94.0, 146.0),
            'accent_shift': 0.12,
        },
        {   # Turquoise Lagoon Highlands
            'sky_top': (12.0, 72.0, 138.0),
            'sky_mid': (36.0, 152.0, 178.0),
            'sky_bot': (228.0, 236.0, 182.0),
            'cloud_top': (252.0, 252.0, 242.0),
            'cloud_bot': (92.0, 148.0, 178.0),
            'accent_shift': 0.88,
        },
        {   # Amethyst Dreamscape
            'sky_top': (26.0, 14.0, 68.0),
            'sky_mid': (88.0, 36.0, 126.0),
            'sky_bot': (224.0, 122.0, 154.0),
            'cloud_top': (246.0, 206.0, 236.0),
            'cloud_bot': (98.0, 56.0, 128.0),
            'accent_shift': 0.74,
        },
        {   # Copper-Indigo Mirage
            'sky_top': (18.0, 26.0, 68.0),
            'sky_mid': (94.0, 58.0, 96.0),
            'sky_bot': (242.0, 146.0, 78.0),
            'cloud_top': (252.0, 204.0, 156.0),
            'cloud_bot': (76.0, 54.0, 94.0),
            'accent_shift': 0.08,
        },
        {   # Deep Sapphire-Jade Mystic Night
            'sky_top': (4.0, 14.0, 34.0),
            'sky_mid': (12.0, 44.0, 72.0),
            'sky_bot': (36.0, 102.0, 118.0),
            'cloud_top': (118.0, 186.0, 196.0),
            'cloud_bot': (20.0, 48.0, 74.0),
            'accent_shift': 0.36,
        },
        {   # Crimson-Violet Eclipse
            'sky_top': (24.0, 8.0, 36.0),
            'sky_mid': (92.0, 22.0, 58.0),
            'sky_bot': (206.0, 74.0, 68.0),
            'cloud_top': (218.0, 112.0, 116.0),
            'cloud_bot': (64.0, 22.0, 54.0),
            'accent_shift': 0.62,
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0
        self.__world_x = 0.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__scale_x = w / 64.0
        self.__scale_y = h / 32.0

        cfg_tick = Config.get('screensavers.configs.airship.tick_sleep', 0.033)
        tick_sleep = self.get_tick_sleep()
        if cfg_tick is not None and float(cfg_tick) > 0:
            self.__dt = float(cfg_tick)
        elif tick_sleep is not None and tick_sleep > 0:
            self.__dt = float(tick_sleep)
        else:
            self.__dt = 0.033

        cfg_speed = Config.get('screensavers.configs.airship.cruise_speed', 1.0)
        speed_mult = max(0.2, float(cfg_speed) if cfg_speed is not None else 1.0)
        cfg_dur = Config.get('screensavers.configs.airship.realm_duration', 15.0)
        realm_duration = max(4.0, float(cfg_dur) if cfg_dur is not None else 15.0)

        self.__time = 0.0
        self.__cruise_speed = 9.0 * speed_mult * self.__scale_x
        self.__realm_span = self.__cruise_speed * realm_duration
        self.__world_x = 0.0

        # Precomputed coordinate grids for fast vectorized passes
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.__y_frac = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, np.newaxis]

        # Infinite procedural realm cache (bounded O(1))
        self.__realm_cache: dict[int, dict[str, Any]] = {}
        self.__epoch_orders: dict[int, list[int]] = {}
        self.__epoch_seeds: dict[int, int] = {}

        # Hero airship motion state (anchored gracefully around x~18..21, y~13..16 on 64x32)
        self.__ship_base_x = w * 0.29
        self.__ship_base_y = h * 0.44
        self.__ship_x = self.__ship_base_x
        self.__ship_y = self.__ship_base_y
        self.__ship_vy = 0.0
        self.__prop_phase = 0.0
        self.__steam_timer = 0.0
        self.__steam_puffs: list[dict[str, float]] = []

        # Pre-seed curling steam puffs so frame 0..60 looks immediately alive in flight
        for i in range(6):
            age = i * 0.22
            self.__steam_puffs.append({
                'x': self.__ship_x - (3.0 + age * 8.2) * self.__scale_x,
                'y': self.__ship_y - (0.8 + age * 1.9) * self.__scale_y,
                'vx': -7.4 * self.__scale_x,
                'vy': -1.6 * self.__scale_y,
                'age': age,
                'life': 1.50,
                'r': 0.55 + age * 0.55,
            })

        # Multi-layer parallax clouds (far, midground behind landmarks, wispy foreground in front)
        self.__clouds: list[dict[str, Any]] = []
        n_far = 5 if w >= 48 else 3
        n_mid = 5 if w >= 48 else 3
        n_fg = 3 if w >= 48 else 2
        for i in range(n_far):
            self.__clouds.append({
                'layer': 0,
                'x': (i + random.uniform(0.0, 0.7)) * (w / float(n_far)),
                'y': random.uniform(h * 0.60, h * 0.90),
                'rx': random.uniform(7.0, 12.0) * self.__scale_x,
                'ry': random.uniform(2.0, 3.4) * self.__scale_y,
                'speed': random.uniform(0.24, 0.36),
                'puffs': random.choice([2, 3]),
            })
        for i in range(n_mid):
            self.__clouds.append({
                'layer': 1,
                'x': (i + random.uniform(0.0, 0.8)) * (w / float(n_mid)),
                'y': random.uniform(h * 0.14, h * 0.76),
                'rx': random.uniform(5.0, 9.2) * self.__scale_x,
                'ry': random.uniform(1.7, 2.8) * self.__scale_y,
                'speed': random.uniform(0.52, 0.72),
                'puffs': random.choice([2, 3]),
            })
        for i in range(n_fg):
            self.__clouds.append({
                'layer': 2,
                'x': (i + 0.5) * (w / float(n_fg)) + random.uniform(-4.0, 4.0),
                'y': random.uniform(h * 0.28, h * 0.88),
                'rx': random.uniform(5.8, 9.8) * self.__scale_x,
                'ry': random.uniform(1.4, 2.2) * self.__scale_y,
                'speed': random.uniform(1.25, 1.55),
                'puffs': 2,
            })

        # Well-spaced starfield
        self.__stars: list[dict[str, Any]] = []
        n_stars = max(18, int(w * h / 44))
        for _ in range(n_stars):
            tint = random.choice([
                (235.0, 244.0, 255.0),
                (255.0, 244.0, 212.0),
                (186.0, 224.0, 255.0),
                (255.0, 214.0, 236.0),
            ])
            self.__stars.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(0.5, h * 0.72),
                'depth': random.uniform(0.05, 0.14),
                'col': tint,
                'base_b': random.uniform(0.38, 0.94),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.4, 3.4),
            })

        # Realm 0: Floating mossy sky-islands (windmill, cottage, tower) + sky-birds
        self.__islands: list[dict[str, Any]] = [
            {
                'x': w * 0.84,
                'y': h * 0.62,
                'w': 13.0 * self.__scale_x,
                'h': 5.8 * self.__scale_y,
                'kind': 'windmill',
                'speed': 0.64,
                'has_waterfall': True,
                'phase': 0.4,
            },
            {
                'x': w * 0.36,
                'y': h * 0.78,
                'w': 11.0 * self.__scale_x,
                'h': 4.8 * self.__scale_y,
                'kind': 'cottage',
                'speed': 0.50,
                'has_waterfall': False,
                'phase': 2.1,
            },
            {
                'x': w * 1.24,
                'y': h * 0.52,
                'w': 10.5 * self.__scale_x,
                'h': 5.2 * self.__scale_y,
                'kind': 'tower',
                'speed': 0.44,
                'has_waterfall': True,
                'phase': 4.0,
            },
        ]
        self.__birds: list[dict[str, float]] = []
        for i in range(4 if w >= 48 else 2):
            self.__birds.append({
                'x': w * (0.68 + i * 0.055),
                'y': h * (0.14 + (i % 2) * 0.065 + i * 0.015),
                'vx': -random.uniform(2.8, 3.8) * self.__scale_x,
                'phase': i * 1.35,
                'speed': random.uniform(7.0, 9.2),
            })

        # Realm 1: Crimson canyon floating sandstone arches & spires
        self.__arches: list[dict[str, Any]] = [
            {
                'x': w * 0.78,
                'y': h * 0.66,
                'w': 16.0 * self.__scale_x,
                'h': 9.0 * self.__scale_y,
                'is_arch': True,
                'speed': 0.68,
                'phase': 0.5,
            },
            {
                'x': w * 0.26,
                'y': h * 0.72,
                'w': 8.5 * self.__scale_x,
                'h': 9.0 * self.__scale_y,
                'is_arch': False,
                'speed': 0.52,
                'phase': 2.3,
            },
            {
                'x': w * 1.26,
                'y': h * 0.60,
                'w': 14.5 * self.__scale_x,
                'h': 8.5 * self.__scale_y,
                'is_arch': True,
                'speed': 0.62,
                'phase': 4.1,
            },
        ]

        # Realm 2: Storm-lit floating fortress towers + lightning
        self.__fortresses: list[dict[str, Any]] = [
            {
                'x': w * 0.76,
                'y': h * 0.66,
                'w': 16.0 * self.__scale_x,
                'h': 10.5 * self.__scale_y,
                'style': 0,
                'speed': 0.56,
                'phase': 0.3,
            },
            {
                'x': w * 0.25,
                'y': h * 0.76,
                'w': 11.5 * self.__scale_x,
                'h': 8.5 * self.__scale_y,
                'style': 1,
                'speed': 0.42,
                'phase': 2.4,
            },
            {
                'x': w * 1.26,
                'y': h * 0.58,
                'w': 14.0 * self.__scale_x,
                'h': 9.5 * self.__scale_y,
                'style': 0,
                'speed': 0.50,
                'phase': 4.1,
            },
        ]
        self.__lightning_alpha = 0.0
        self.__lightning_pts: list[tuple[float, float]] = []
        self.__lightning_fork: list[tuple[float, float]] = []
        self.__next_lightning = 0.4

        # Realm 3: Bioluminescent celestial sky-whales in clean flight lanes (never crowding airship!)
        self.__whales: list[dict[str, Any]] = [
            {
                'x': w * 0.76,
                'y': h * 0.72,  # Hero giant celestial whale gliding serenely below the ship!
                'len': 17.5 * self.__scale_x,
                'h': 2.75 * self.__scale_y,
                'speed': -0.24,
                'phase': 0.3,
                'lane': 'low',
                'hue_off': 0.0,
            },
            {
                'x': w * 0.56,
                'y': h * 0.22,  # Graceful companion whale gliding high under the stars!
                'len': 10.5 * self.__scale_x,
                'h': 1.75 * self.__scale_y,
                'speed': -0.36,
                'phase': 2.7,
                'lane': 'high',
                'hue_off': 0.07,
            },
        ]
        self.__whale_motes: list[dict[str, float]] = []

        # Realm 4: Floating lantern fleet (pagoda islets, sister sky-ships & rising lanterns)
        self.__pagodas: list[dict[str, Any]] = [
            {'x': w * 0.80, 'y': h * 0.74, 'w': 11.0 * self.__scale_x, 'speed': 0.54, 'tiers': 2},
            {'x': w * 0.42, 'y': h * 0.82, 'w': 9.5 * self.__scale_x, 'speed': 0.44, 'tiers': 2},
            {'x': w * 1.18, 'y': h * 0.68, 'w': 10.0 * self.__scale_x, 'speed': 0.50, 'tiers': 2},
        ]
        self.__sister_ships: list[dict[str, Any]] = [
            {'x': w * 0.74, 'y': h * 0.25, 'speed': 0.24, 'kind': 'blimp', 'phase': 0.5},
            {'x': w * 0.46, 'y': h * 0.20, 'speed': 0.32, 'kind': 'junk', 'phase': 2.1},
            {'x': w * 0.96, 'y': h * 0.42, 'speed': 0.38, 'kind': 'junk', 'phase': 4.2},
            {'x': w * 0.14, 'y': h * 0.22, 'speed': 0.28, 'kind': 'blimp', 'phase': 1.3},
        ]
        self.__lanterns: list[dict[str, Any]] = []
        for _ in range(18 if w >= 48 else 9):
            self.__lanterns.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(0.0, float(h)),
                'vy': -random.uniform(1.2, 2.8) * self.__scale_y,
                'speed': random.uniform(0.32, 0.90),
                'sway_p': random.uniform(0.0, 2.0 * math.pi),
                'sway_a': random.uniform(0.5, 1.5) * self.__scale_x,
                'foreground': random.random() < 0.28,
                'col': random.choice([
                    (255.0, 176.0, 64.0),
                    (255.0, 132.0, 56.0),
                    (255.0, 208.0, 98.0),
                ]),
            })

        # Realm 5: Floating crystalline glacial icebergs
        self.__icebergs: list[dict[str, Any]] = [
            {
                'x': w * 0.76,
                'y': h * 0.68,
                'w': 15.0 * self.__scale_x,
                'h': 8.2 * self.__scale_y,
                'speed': 0.60,
                'seed': 1,
            },
            {
                'x': w * 0.26,
                'y': h * 0.78,
                'w': 11.0 * self.__scale_x,
                'h': 6.4 * self.__scale_y,
                'speed': 0.46,
                'seed': 2,
            },
            {
                'x': w * 1.24,
                'y': h * 0.60,
                'w': 13.0 * self.__scale_x,
                'h': 7.2 * self.__scale_y,
                'speed': 0.54,
                'seed': 3,
            },
        ]

        # Shared ambient weather/particle pool (dust motes, rain, snow, stardust)
        self.__particles: list[dict[str, Any]] = []
        for _ in range(28 if w >= 48 else 14):
            self.__particles.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(0.0, float(h)),
                'speed': random.uniform(0.65, 1.45),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'foreground': random.random() < 0.48,
            })

        # Reusable float canvas buffer (always updated in-place!)
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)

    # ------------------------------------------------------------------
    # INFINITE PROCEDURAL SKY-REALM SYSTEM
    # ------------------------------------------------------------------

    def __get_realm(self, idx: int) -> dict[str, Any]:
        idx = max(0, idx)
        if idx in self.__realm_cache:
            return self.__realm_cache[idx]

        n_base = len(self._BASE_REALMS)
        if idx < n_base:
            base = self._BASE_REALMS[idx]
            realm = {
                'index': idx,
                'epoch': 0,
                'kind': base['kind'],
                'sky_top': np.array(base['sky_top'], dtype=np.float64),
                'sky_mid': np.array(base['sky_mid'], dtype=np.float64),
                'sky_bot': np.array(base['sky_bot'], dtype=np.float64),
                'cloud_top': np.array(base['cloud_top'], dtype=np.float64),
                'cloud_bot': np.array(base['cloud_bot'], dtype=np.float64),
                'cloud_density': float(base['cloud_density']),
                'ship_tint': np.array(base['ship_tint'], dtype=np.float64),
                'steam_col': np.array(base['steam_col'], dtype=np.float64),
                'daylight': float(base['daylight']),
                'star_vis': float(base['star_vis']),
                'searchlight': float(base['searchlight']),
                'hue_shift': 0.0,
            }
        else:
            epoch = idx // n_base
            pos = idx % n_base
            if epoch not in self.__epoch_orders:
                rng = random.Random(epoch * 6151 + 4242)
                order = list(range(n_base))
                rng.shuffle(order)
                prev_last = (n_base - 1) if epoch == 1 else self.__epoch_orders[epoch - 1][-1]
                if order[0] == prev_last:
                    order[0], order[1] = order[1], order[0]
                self.__epoch_orders[epoch] = order
                self.__epoch_seeds[epoch] = rng.randint(1, 100000)

            base_idx = self.__epoch_orders[epoch][pos]
            base = self._BASE_REALMS[base_idx]
            rng = random.Random(self.__epoch_seeds[epoch] + pos * 277)

            # Pick a curated atmospheric sky harmony + gentle hue jitter so every
            # procedural sky looks like a deliberate fantasy painting (never garish neon!)
            sky_preset = self._PROCEDURAL_SKIES[(epoch * 3 + pos) % len(self._PROCEDURAL_SKIES)]
            jitter = rng.uniform(-0.045, 0.045)
            accent_shift = (sky_preset['accent_shift'] + jitter) % 1.0

            is_night_kind = base['kind'] in ('storm', 'whales', 'lanterns', 'aurora')
            val_scale = 0.58 if is_night_kind else 1.0

            sky_top = _shift_rgb_hue(sky_preset['sky_top'], jitter, 1.0, val_scale)
            sky_mid = _shift_rgb_hue(sky_preset['sky_mid'], jitter, 1.0, val_scale)
            sky_bot = _shift_rgb_hue(sky_preset['sky_bot'], jitter, 1.0, 0.72 if is_night_kind else 1.0)
            cloud_top = _shift_rgb_hue(sky_preset['cloud_top'], jitter, 0.95, 0.72 if is_night_kind else 1.0)
            cloud_bot = _shift_rgb_hue(sky_preset['cloud_bot'], jitter, 0.95, 0.65 if is_night_kind else 1.0)

            realm = {
                'index': idx,
                'epoch': epoch,
                'kind': base['kind'],
                'sky_top': np.array(sky_top, dtype=np.float64),
                'sky_mid': np.array(sky_mid, dtype=np.float64),
                'sky_bot': np.array(sky_bot, dtype=np.float64),
                'cloud_top': np.array(cloud_top, dtype=np.float64),
                'cloud_bot': np.array(cloud_bot, dtype=np.float64),
                'cloud_density': float(base['cloud_density']) * rng.uniform(0.85, 1.08),
                'ship_tint': np.array(base['ship_tint'], dtype=np.float64),
                'steam_col': np.array(cloud_top, dtype=np.float64),
                'daylight': float(base['daylight']),
                'star_vis': max(float(base['star_vis']), 0.35 if is_night_kind else 0.08),
                'searchlight': float(base['searchlight']),
                'hue_shift': accent_shift,
            }

        self.__realm_cache[idx] = realm
        # Bounded O(1) cache pruning
        if len(self.__realm_cache) > 12:
            min_keep = max(0, idx - 4)
            for k in list(self.__realm_cache.keys()):
                if k < min_keep:
                    del self.__realm_cache[k]
        if len(self.__epoch_orders) > 6:
            min_ep = max(0, (idx // n_base) - 2)
            for ep in list(self.__epoch_orders.keys()):
                if ep < min_ep:
                    del self.__epoch_orders[ep]
                    self.__epoch_seeds.pop(ep, None)
        return realm

    def __current_realm_blend(self) -> tuple[dict[str, Any], dict[str, Any], float]:
        pos = self.__world_x / self.__realm_span
        idx = int(math.floor(pos))
        frac = pos - idx
        blend = _smoothstep(0.74, 1.0, frac)
        return self.__get_realm(idx), self.__get_realm(idx + 1), blend

    def __realm_weight(self, kind: str, ra: dict[str, Any], rb: dict[str, Any], u: float) -> float:
        wt = 0.0
        if ra['kind'] == kind:
            wt += 1.0 - u
        if rb['kind'] == kind:
            wt += u
        return wt

    def __dominant_realm(self, kind: str, ra: dict[str, Any], rb: dict[str, Any]) -> dict[str, Any]:
        return rb if rb['kind'] == kind else ra

    # ------------------------------------------------------------------
    # SIMULATION TICK
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        dx_world = self.__cruise_speed * dt
        self.__world_x += dx_world

        ra, rb, u = self.__current_realm_blend()
        self.__update_simulation(dt, dx_world, ra, rb, u)

        # Render pipeline — every step mutates self.__canvas in-place!
        # Layer 0 & 1 clouds sit BEHIND landmarks so windmills, cottages, arches,
        # fortresses, whales, pagodas, and icebergs read razor-sharp; layer 2 clouds
        # sweep softly IN FRONT of the airship for true atmospheric parallax depth!
        self.__canvas[:] = 0.0
        self.__render_sky(ra, rb, u)
        self.__render_far_backdrop(ra, rb, u)
        self.__render_clouds(0, ra, rb, u)
        self.__render_clouds(1, ra, rb, u)
        self.__render_midground_realms(ra, rb, u)
        self.__render_particles(False, ra, rb, u)
        self.__render_airship_and_trail(ra, rb, u)
        self.__render_clouds(2, ra, rb, u)
        self.__render_foreground_details(ra, rb, u)
        self.__render_particles(True, ra, rb, u)

        frame = np.clip(self.__canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_simulation(
        self,
        dt: float,
        dx_world: float,
        ra: dict[str, Any],
        rb: dict[str, Any],
        u: float,
    ):
        w, h = self.__w, self.__h
        now = self.__time
        storm_w = self.__realm_weight('storm', ra, rb, u)
        arch_w = self.__realm_weight('archipelago', ra, rb, u)
        canyon_w = self.__realm_weight('canyon', ra, rb, u)
        whale_w = self.__realm_weight('whales', ra, rb, u)
        lan_w = self.__realm_weight('lanterns', ra, rb, u)
        aur_w = self.__realm_weight('aurora', ra, rb, u)

        # Organic bobbing airship flight on gentle updrafts (livelier in storms)
        turb = 1.0 + storm_w * 0.55
        prev_y = self.__ship_y
        self.__ship_x = self.__ship_base_x + math.sin(now * 0.44) * (2.2 * self.__scale_x)
        self.__ship_y = (
            self.__ship_base_y
            + math.sin(now * 1.18) * (1.45 * self.__scale_y * turb)
            + math.sin(now * 2.55 + 1.2) * (0.42 * self.__scale_y * turb)
        )
        self.__ship_vy = (self.__ship_y - prev_y) / max(1e-4, dt)
        self.__prop_phase += dt * (22.0 + storm_w * 8.0)

        # Curling steam puffs trailing gracefully upward & backward from brass chimney
        self.__steam_timer -= dt
        if self.__steam_timer <= 0.0:
            self.__steam_timer = 0.16 if storm_w < 0.4 else 0.12
            chimney_x = self.__ship_x - (3.0 if w >= 48 else 1.5)
            chimney_y = self.__ship_y - (0.6 if h >= 24 else 0.2)
            self.__steam_puffs.append({
                'x': chimney_x,
                'y': chimney_y,
                'vx': -(6.8 + random.uniform(0.0, 2.0) + storm_w * 3.5) * self.__scale_x,
                'vy': -(1.7 + random.uniform(0.0, 0.9)) * self.__scale_y + self.__ship_vy * 0.16,
                'age': 0.0,
                'life': random.uniform(1.20, 1.70),
                'r': 0.50,
            })
        next_puffs: list[dict[str, float]] = []
        for pf in self.__steam_puffs:
            pf['age'] += dt
            if pf['age'] < pf['life']:
                pf['x'] += pf['vx'] * dt
                pf['y'] += (pf['vy'] + math.sin(now * 3.6 + pf['age'] * 4.2) * 0.50 * self.__scale_y) * dt
                pf['vx'] *= max(0.85, 1.0 - dt * 0.35)
                pf['r'] = 0.50 + (pf['age'] / pf['life']) * (1.25 * self.__scale_y)
                next_puffs.append(pf)
        self.__steam_puffs = next_puffs[-14:]

        # Stars subtle parallax scroll
        for st in self.__stars:
            st['x'] = (st['x'] - dx_world * st['depth']) % float(w)

        # Multi-layer clouds
        wind_boost = 1.0 + storm_w * 0.55
        for cl in self.__clouds:
            cl['x'] -= dx_world * cl['speed'] * wind_boost
            margin = cl['rx'] * 1.9 + 3.0
            if cl['x'] < -margin:
                cl['x'] = w + margin + random.uniform(0.0, 8.0 * self.__scale_x)
                if cl['layer'] == 0:
                    cl['y'] = random.uniform(h * 0.60, h * 0.90)
                elif cl['layer'] == 1:
                    cl['y'] = random.uniform(h * 0.14, h * 0.78)
                else:
                    cl['y'] = random.uniform(h * 0.26, h * 0.88)

        # Realm 0: Floating mossy sky-islands & birds
        if arch_w > 0.01:
            for isl in self.__islands:
                isl['x'] -= dx_world * isl['speed']
                if isl['x'] < -isl['w'] - 4.0:
                    isl['x'] = w + isl['w'] + random.uniform(4.0, 16.0 * self.__scale_x)
                    isl['y'] = random.uniform(h * 0.46, h * 0.78)
                    isl['kind'] = random.choice(['windmill', 'cottage', 'tower'])
                    isl['has_waterfall'] = random.random() < 0.72
            for b in self.__birds:
                b['x'] += b['vx'] * dt
                b['y'] += math.sin(now * 2.2 + b['phase']) * 0.45 * self.__scale_y * dt
                if b['x'] < -4.0:
                    b['x'] = w + random.uniform(3.0, 14.0 * self.__scale_x)
                    b['y'] = random.uniform(h * 0.10, h * 0.30)

        # Realm 1: Canyon floating sandstone arches & spires
        if canyon_w > 0.01:
            for ar in self.__arches:
                ar['x'] -= dx_world * ar['speed']
                if ar['x'] < -ar['w'] - 4.0:
                    ar['x'] = w + ar['w'] + random.uniform(4.0, 14.0 * self.__scale_x)
                    ar['y'] = random.uniform(h * 0.56, h * 0.74)

        # Realm 2: Storm fortresses & branching lightning bolts
        self.__lightning_alpha = max(0.0, self.__lightning_alpha - dt * 3.4)
        if storm_w > 0.01:
            for ft in self.__fortresses:
                ft['x'] -= dx_world * ft['speed']
                if ft['x'] < -ft['w'] - 5.0:
                    ft['x'] = w + ft['w'] + random.uniform(4.0, 14.0 * self.__scale_x)
                    ft['y'] = random.uniform(h * 0.56, h * 0.74)
            if storm_w > 0.25:
                self.__next_lightning -= dt
                if self.__next_lightning <= 0.0:
                    self.__next_lightning = random.uniform(1.1, 2.8)
                    self.__lightning_alpha = 1.0
                    bx = random.uniform(w * 0.48, w * 0.92)
                    by = 0.0
                    pts: list[tuple[float, float]] = [(bx, by)]
                    while by < h * 0.84:
                        by += random.uniform(2.5, 4.5) * self.__scale_y
                        bx += random.uniform(-2.6, 2.6) * self.__scale_x
                        pts.append((bx, by))
                    self.__lightning_pts = pts
                    if len(pts) >= 4:
                        fx, fy = pts[len(pts) // 2]
                        fdir = -1.0 if fx > w * 0.65 else 1.0
                        fork: list[tuple[float, float]] = [(fx, fy)]
                        for _ in range(3):
                            fx += fdir * random.uniform(1.6, 3.2) * self.__scale_x
                            fy += random.uniform(2.0, 3.4) * self.__scale_y
                            fork.append((fx, fy))
                        self.__lightning_fork = fork
                    else:
                        self.__lightning_fork = []

        # Realm 3: Bioluminescent sky-whales & trailing star-motes
        if whale_w > 0.01:
            for wh in self.__whales:
                wh['x'] += dx_world * wh['speed']
                if wh['x'] < -wh['len'] * 0.9 - 3.0:
                    wh['x'] = w + wh['len'] * 0.75 + random.uniform(2.0, 8.0 * self.__scale_x)
                    if wh['lane'] == 'low':
                        wh['y'] = random.uniform(h * 0.68, h * 0.80)
                    else:
                        wh['y'] = random.uniform(h * 0.16, h * 0.27)
                if random.random() < dt * 9.0:
                    tail_x = wh['x'] - wh['len'] * 0.52
                    tail_y = wh['y'] + math.sin(now * 2.4 + wh['phase'] - 3.6) * (wh['h'] * 0.55)
                    self.__whale_motes.append({
                        'x': tail_x + random.uniform(-1.0, 1.5),
                        'y': tail_y + random.uniform(-1.2, 1.2),
                        'vx': -random.uniform(3.2, 5.8) * self.__scale_x,
                        'vy': random.uniform(-0.7, 0.7) * self.__scale_y,
                        'age': 0.0,
                        'life': random.uniform(1.1, 1.9),
                        'cyan': 1.0 if random.random() < 0.62 else 0.0,
                    })
        next_wm: list[dict[str, float]] = []
        for wm in self.__whale_motes:
            wm['age'] += dt
            if wm['age'] < wm['life']:
                wm['x'] += wm['vx'] * dt
                wm['y'] += wm['vy'] * dt
                next_wm.append(wm)
        self.__whale_motes = next_wm[-28:]

        # Realm 4: Floating pagodas, sister airships & rising sky-lanterns
        if lan_w > 0.01:
            for pg in self.__pagodas:
                pg['x'] -= dx_world * pg['speed']
                if pg['x'] < -pg['w'] - 4.0:
                    pg['x'] = w + pg['w'] + random.uniform(4.0, 12.0 * self.__scale_x)
                    pg['y'] = random.uniform(h * 0.68, h * 0.84)
            for ss in self.__sister_ships:
                ss['x'] -= dx_world * ss['speed']
                if ss['x'] < -10.0:
                    ss['x'] = w + random.uniform(4.0, 14.0 * self.__scale_x)
                    ss['y'] = random.uniform(h * 0.16, h * 0.44)
            for lan in self.__lanterns:
                lan['x'] -= dx_world * lan['speed'] * 0.52
                lan['y'] += lan['vy'] * dt
                if lan['y'] < -3.0:
                    lan['y'] = float(h + 2.0)
                    lan['x'] = random.uniform(0.0, float(w))
                if lan['x'] < -3.0:
                    lan['x'] = float(w + 2.0)

        # Realm 5: Floating glacial icebergs
        if aur_w > 0.01:
            for ib in self.__icebergs:
                ib['x'] -= dx_world * ib['speed']
                if ib['x'] < -ib['w'] - 4.0:
                    ib['x'] = w + ib['w'] + random.uniform(4.0, 14.0 * self.__scale_x)
                    ib['y'] = random.uniform(h * 0.58, h * 0.78)

        # Shared ambient weather & atmospheric particles
        for p in self.__particles:
            if storm_w > 0.30:
                p['x'] -= (24.0 * p['speed'] * self.__scale_x) * dt
                p['y'] += (34.0 * p['speed'] * self.__scale_y) * dt
            elif aur_w > 0.30:
                p['x'] -= (7.5 * p['speed'] * self.__scale_x) * dt
                p['y'] += (5.2 * p['speed'] * self.__scale_y) * dt
            elif canyon_w > 0.30:
                p['x'] -= (11.5 * p['speed'] * self.__scale_x) * dt
                p['y'] += math.sin(now * 2.2 + p['phase']) * 1.4 * self.__scale_y * dt
            else:
                p['x'] -= (8.0 * p['speed'] * self.__scale_x) * dt
                p['y'] += math.sin(now * 1.6 + p['phase']) * 0.8 * self.__scale_y * dt
            p['x'] %= float(w)
            p['y'] %= float(h)

    # ------------------------------------------------------------------
    # RENDER PASSES
    # ------------------------------------------------------------------

    def __render_sky(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        top = ra['sky_top'] * (1.0 - u) + rb['sky_top'] * u
        mid = ra['sky_mid'] * (1.0 - u) + rb['sky_mid'] * u
        bot = ra['sky_bot'] * (1.0 - u) + rb['sky_bot'] * u

        yf = self.__y_frac
        upper = np.clip(yf * 2.0, 0.0, 1.0)
        lower = np.clip((yf - 0.5) * 2.0, 0.0, 1.0)
        grad = np.where(
            yf < 0.5,
            top * (1.0 - upper) + mid * upper,
            mid * (1.0 - lower) + bot * lower,
        )
        self.__canvas[:] = grad[:, np.newaxis, :]

        # Storm lightning sky illumination flash
        if self.__lightning_alpha > 0.04:
            flash = (self.__lightning_alpha ** 1.8) * 52.0
            self.__canvas[:, :, 0] += flash * 0.72
            self.__canvas[:, :, 1] += flash * 0.88
            self.__canvas[:, :, 2] += flash * 1.24

    def __render_far_backdrop(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        w, h = self.__w, self.__h
        now = self.__time
        gx, gy = self.__gx, self.__gy

        # 1. Twinkling Starfield
        star_vis = ra['star_vis'] * (1.0 - u) + rb['star_vis'] * u
        if star_vis > 0.03:
            for st in self.__stars:
                tw = 0.55 + 0.45 * math.sin(now * st['speed'] + st['phase'])
                b = st['base_b'] * tw * star_vis
                c = st['col']
                self.__add_subpixel(st['x'], st['y'], (c[0] * b, c[1] * b, c[2] * b))

        # 2. Sunlit Archipelago: warm golden morning sun + soft sun-glow
        arch_w = self.__realm_weight('archipelago', ra, rb, u)
        if arch_w > 0.03:
            dom = self.__dominant_realm('archipelago', ra, rb)
            sx = w * 0.86
            sy = h * 0.17
            sd2 = (gx - sx) ** 2 + (gy - sy) ** 2
            halo = np.exp(-sd2 / max(18.0, (w * 0.14) ** 2)) * arch_w * 0.42
            core = np.clip((2.4 * self.__scale_y - np.sqrt(sd2)) / 1.1, 0.0, 1.0) * arch_w * 0.95
            sun_col = np.array(_shift_rgb_hue((255.0, 238.0, 168.0), dom['hue_shift'] * 0.25))
            self.__canvas += sun_col * (halo + core)[:, :, np.newaxis]

        # 3. Crimson Canyon: glowing sunset sun on horizon + scrolling distant red-rock mesa ridge
        canyon_w = self.__realm_weight('canyon', ra, rb, u)
        if canyon_w > 0.03:
            dom = self.__dominant_realm('canyon', ra, rb)
            hs = dom['hue_shift']
            sx = w * 0.72
            sy = h * 0.62
            sd2 = (gx - sx) ** 2 + (gy - sy) ** 2
            sun_r = max(2.2, 4.2 * self.__scale_y)
            halo = np.exp(-sd2 / max(28.0, (w * 0.18) ** 2)) * canyon_w * 0.48
            disk = np.clip((sun_r - np.sqrt(sd2)) / 1.1, 0.0, 1.0) * canyon_w * 0.88
            s_col = np.array(_shift_rgb_hue((255.0, 212.0, 108.0), hs * 0.4))
            self.__canvas += s_col * (halo + disk)[:, :, np.newaxis]

            mesa_dark = np.array(_shift_rgb_hue((92.0, 26.0, 40.0), hs * 0.6))
            mesa_rim = np.array(_shift_rgb_hue((248.0, 134.0, 62.0), hs * 0.5))
            scroll = self.__world_x * 0.28
            for x in range(w):
                wx = (x + scroll) / max(1.0, 10.0 * self.__scale_x)
                step_a = math.floor(wx * 0.7)
                plat_h = (
                    0.5 + 0.5 * math.sin(step_a * 2.7 + 0.4)
                ) * (0.45 + 0.55 * (math.sin(wx * 1.15) > -0.15))
                butte = max(0.0, math.sin(wx * 1.9 + 1.1)) ** 3
                elev = (2.6 + plat_h * 5.0 + butte * 3.6) * self.__scale_y
                top_y = max(int(h * 0.48), min(h - 1, int(round(h - elev))))
                if top_y < h:
                    a = canyon_w * 0.90
                    self.__canvas[top_y, x] = self.__canvas[top_y, x] * (1.0 - a) + mesa_rim * a
                    if top_y + 1 < h:
                        self.__canvas[top_y + 1 : h, x] = (
                            self.__canvas[top_y + 1 : h, x] * (1.0 - a) + mesa_dark * a
                        )

        # 4. Storm Realm: jagged forked lightning bolts behind the floating fortresses
        if self.__lightning_alpha > 0.06:
            la = self.__lightning_alpha
            for bolt, sc in ((self.__lightning_pts, 1.0), (self.__lightning_fork, 0.65)):
                for i in range(len(bolt) - 1):
                    x0, y0 = bolt[i]
                    x1, y1 = bolt[i + 1]
                    steps = max(3, int(math.hypot(x1 - x0, y1 - y0) * 1.4))
                    for s in range(steps + 1):
                        f = s / float(steps)
                        lx = x0 + (x1 - x0) * f
                        ly = y0 + (y1 - y0) * f
                        a = la * sc
                        self.__add_subpixel(lx, ly, (226.0 * a, 244.0 * a, 255.0 * a))
                        self.__add_subpixel(lx - 1.0, ly, (64.0 * a, 128.0 * a, 210.0 * a))
                        self.__add_subpixel(lx + 1.0, ly, (64.0 * a, 128.0 * a, 210.0 * a))

        # 5. Starlit Sky-Whale Sea: luminous glowing crescent moon
        whale_w = self.__realm_weight('whales', ra, rb, u)
        if whale_w > 0.03:
            dom = self.__dominant_realm('whales', ra, rb)
            mx = w * 0.85
            my = h * 0.20
            mr = max(1.8, 3.0 * self.__scale_y)
            mdx = gx - mx
            mdy = gy - my
            mdist = np.sqrt(mdx * mdx + mdy * mdy)
            halo = np.exp(-(mdist * mdist) / max(18.0, (mr * 3.4) ** 2)) * whale_w * 0.34
            m_disk = np.clip((mr + 0.45 - mdist) / 0.9, 0.0, 1.0)
            s_dist = np.sqrt((mdx + mr * 0.56) ** 2 + (mdy + mr * 0.14) ** 2)
            cres = m_disk * np.clip((s_dist - mr * 0.78) / 0.75, 0.0, 1.0) * whale_w
            m_col = np.array(_shift_rgb_hue((232.0, 244.0, 255.0), dom['hue_shift'] * 0.35))
            self.__canvas += m_col * (halo + cres * 0.96)[:, :, np.newaxis]

        # 6. Aurora Iceberg Skies: sweeping emerald & magenta northern lights curtains!
        aur_w = self.__realm_weight('aurora', ra, rb, u)
        if aur_w > 0.02:
            dom = self.__dominant_realm('aurora', ra, rb)
            hs = dom['hue_shift']
            nx = gx / max(1.0, float(w))
            ny = gy / max(1.0, float(h))
            scroll_a = self.__world_x * 0.012
            c1 = 0.28 + 0.15 * np.sin(nx * 5.6 + now * 0.42 + scroll_a)
            c2 = 0.46 + 0.13 * np.sin(nx * 8.2 - now * 0.34 + 1.4 + scroll_a * 0.8)
            rays1 = np.clip(
                0.42 + 0.58 * np.sin(nx * 22.0 + now * 1.15 + np.sin(nx * 5.0) * 1.6),
                0.0,
                1.0,
            )
            rays2 = np.clip(0.38 + 0.62 * np.sin(nx * 30.0 - now * 1.35 + 0.8), 0.0, 1.0)
            d1 = ny - c1
            d2 = ny - c2
            env1 = np.where(d1 < 0.0, np.exp(-(d1 / 0.26) ** 2), np.exp(-(d1 / 0.09) ** 2)) * rays1
            env2 = np.where(d2 < 0.0, np.exp(-(d2 / 0.20) ** 2), np.exp(-(d2 / 0.08) ** 2)) * rays2 * 0.72
            env = np.clip(env1 + env2, 0.0, 1.35)

            c_emerald = np.array(_shift_rgb_hue((36.0, 248.0, 174.0), hs))
            c_magenta = np.array(_shift_rgb_hue((224.0, 68.0, 238.0), hs))
            vert_mix = np.clip((0.52 - ny) * 1.75, 0.0, 1.0)[:, :, np.newaxis]
            au_col = c_emerald * (1.0 - vert_mix) + c_magenta * vert_mix
            self.__canvas += au_col * (env * aur_w * 0.78)[:, :, np.newaxis]

    def __render_clouds(self, layer: int, ra: dict[str, Any], rb: dict[str, Any], u: float):
        w, h = self.__w, self.__h
        density = ra['cloud_density'] * (1.0 - u) + rb['cloud_density'] * u
        if density <= 0.03:
            return
        c_top = ra['cloud_top'] * (1.0 - u) + rb['cloud_top'] * u
        c_bot = ra['cloud_bot'] * (1.0 - u) + rb['cloud_bot'] * u

        if self.__lightning_alpha > 0.05:
            flash = self.__lightning_alpha * 86.0
            c_top = np.minimum(255.0, c_top + np.array([flash * 0.78, flash * 0.92, flash * 1.2]))

        layer_alpha = (0.54 if layer == 0 else (0.78 if layer == 1 else 0.30)) * min(1.0, density)
        gx, gy = self.__gx, self.__gy

        for cl in self.__clouds:
            if cl['layer'] != layer:
                continue
            cx = cl['x']
            cy = cl['y']
            rx = max(1.2, cl['rx'])
            ry = max(0.9, cl['ry'])

            x0 = max(0, int(math.floor(cx - rx * 1.35)))
            x1 = min(w, int(math.ceil(cx + rx * 1.55)) + 1)
            y0 = max(0, int(math.floor(cy - ry * 1.35)))
            y1 = min(h, int(math.ceil(cy + ry * 1.15)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue

            sub_x = gx[y0:y1, x0:x1]
            sub_y = gy[y0:y1, x0:x1]
            dx = (sub_x - cx) / rx
            dy = (sub_y - cy) / ry

            d = dx * dx + dy * dy
            d2 = ((dx - 0.52) / 0.72) ** 2 + ((dy + 0.24) / 0.82) ** 2
            d = np.minimum(d, d2)
            if cl['puffs'] >= 3:
                d3 = ((dx + 0.52) / 0.68) ** 2 + ((dy + 0.16) / 0.78) ** 2
                d = np.minimum(d, d3)

            mask = np.clip((1.0 - d) * 1.45, 0.0, 1.0) * layer_alpha
            shade = np.clip(0.56 - dy * 0.48, 0.0, 1.0)[:, :, np.newaxis]
            col = c_bot * (1.0 - shade) + c_top * shade
            a = mask[:, :, np.newaxis]
            self.__canvas[y0:y1, x0:x1] = self.__canvas[y0:y1, x0:x1] * (1.0 - a) + col * a

    def __render_midground_realms(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        # Realm 0: Floating Mossy Sky-Islands + Gliding Sky-Birds
        arch_w = self.__realm_weight('archipelago', ra, rb, u)
        if arch_w > 0.03:
            dom = self.__dominant_realm('archipelago', ra, rb)
            hs = dom['hue_shift']
            for isl in self.__islands:
                self.__draw_floating_island(isl, arch_w, hs)
            self.__draw_sky_birds(arch_w)

        # Realm 1: Crimson Canyon Floating Sandstone Arches & Spires
        canyon_w = self.__realm_weight('canyon', ra, rb, u)
        if canyon_w > 0.03:
            dom = self.__dominant_realm('canyon', ra, rb)
            hs = dom['hue_shift']
            for ar in self.__arches:
                self.__draw_canyon_arch(ar, canyon_w, hs)

        # Realm 2: Storm-Lit Floating Fortress Towers
        storm_w = self.__realm_weight('storm', ra, rb, u)
        if storm_w > 0.03:
            dom = self.__dominant_realm('storm', ra, rb)
            hs = dom['hue_shift']
            for ft in self.__fortresses:
                self.__draw_storm_fortress(ft, storm_w, hs)

        # Realm 3: Bioluminescent Celestial Sky-Whales + Trailing Star-Motes
        whale_w = self.__realm_weight('whales', ra, rb, u)
        if whale_w > 0.03:
            dom = self.__dominant_realm('whales', ra, rb)
            hs = dom['hue_shift']
            for wh in self.__whales:
                self.__draw_sky_whale(wh, whale_w, hs)
            for wm in self.__whale_motes:
                fade = (1.0 - wm['age'] / wm['life']) * whale_w
                if wm['cyan'] > 0.5:
                    col = _shift_rgb_hue((112.0, 248.0, 255.0), hs)
                else:
                    col = _shift_rgb_hue((206.0, 134.0, 255.0), hs)
                self.__add_subpixel(wm['x'], wm['y'], (col[0] * fade, col[1] * fade, col[2] * fade))

        # Realm 4: Sister Airships/Sky-Junks, Floating Pagoda Islets & Midground Sky-Lanterns
        lan_w = self.__realm_weight('lanterns', ra, rb, u)
        if lan_w > 0.03:
            dom = self.__dominant_realm('lanterns', ra, rb)
            hs = dom['hue_shift']
            for ss in self.__sister_ships:
                self.__draw_sister_ship(ss, lan_w, hs)
            for pg in self.__pagodas:
                self.__draw_pagoda_islet(pg, lan_w, hs)
            self.__render_lantern_layer(False, lan_w, hs)

        # Realm 5: Floating Crystalline Glacial Icebergs
        aur_w = self.__realm_weight('aurora', ra, rb, u)
        if aur_w > 0.03:
            dom = self.__dominant_realm('aurora', ra, rb)
            hs = dom['hue_shift']
            for ib in self.__icebergs:
                self.__draw_glacial_iceberg(ib, aur_w, hs)

    # ------------------------------------------------------------------
    # REALM LANDMARK & CREATURE RENDERERS
    # ------------------------------------------------------------------

    def __draw_floating_island(self, isl: dict[str, Any], alpha: float, hs: float):
        cx = isl['x']
        cy = isl['y']
        half_w = max(2.5, isl['w'] * 0.5)
        rock_h = max(2.0, isl['h'])
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return

        grass_hi = np.array(_shift_rgb_hue((98.0, 214.0, 88.0), hs * 0.45))
        grass_dk = np.array(_shift_rgb_hue((42.0, 144.0, 62.0), hs * 0.45))
        rock_lit = np.array(_shift_rgb_hue((142.0, 114.0, 94.0), hs * 0.35))
        rock_dk = np.array(_shift_rgb_hue((78.0, 64.0, 72.0), hs * 0.35))
        vine_col = np.array(_shift_rgb_hue((58.0, 168.0, 76.0), hs * 0.45))

        ix0 = max(0, int(math.floor(cx - half_w)))
        ix1 = min(self.__w - 1, int(math.ceil(cx + half_w)))
        cy_i = int(round(cy))
        for px in range(ix0, ix1 + 1):
            dx = (px - cx) / half_w
            if abs(dx) > 1.0:
                continue
            crag = 0.85 + 0.25 * math.sin(px * 1.45 + isl['phase'])
            depth = max(1, int(round(rock_h * (math.cos(dx * math.pi * 0.5) ** 1.25) * crag)))
            for oy in range(depth + 1):
                py = cy_i + oy
                if 0 <= py < self.__h:
                    if oy == 0:
                        col = grass_hi if dx > -0.3 else grass_dk
                    elif oy == 1 and abs(dx) < 0.78:
                        col = grass_dk if (px % 2 == 0) else rock_lit
                    else:
                        lit = 0.72 if dx > 0.05 else 0.32
                        col = rock_dk * (1.0 - lit) + rock_lit * lit
                        col = col * max(0.55, 1.0 - oy * 0.08)
                    self.__blend_px(px, py, col, alpha * 0.98)

            if abs(dx) < 0.65 and (px + int(isl['phase'] * 3)) % 4 == 0:
                v_len = 2 if self.__h >= 24 else 1
                for vy in range(1, v_len + 1):
                    py = cy_i + depth + vy
                    if 0 <= py < self.__h:
                        self.__blend_px(px, py, vine_col, alpha * (0.76 - vy * 0.18))

        kind = isl['kind']
        if kind == 'windmill':
            wx = int(round(cx + 0.5))
            th = 4 if self.__h >= 24 else 2
            wall = np.array([232.0, 214.0, 186.0])
            roof = np.array(_shift_rgb_hue((206.0, 62.0, 56.0), hs * 0.4))
            for ty in range(1, th + 1):
                py = cy_i - ty
                if 0 <= py < self.__h:
                    self.__blend_px(wx, py, roof if ty == th else wall, alpha * 0.98)
                    if ty < th and self.__w >= 48:
                        self.__blend_px(wx - 1, py, wall * 0.78, alpha * 0.96)
            if th >= 3:
                self.__blend_px(wx, cy_i - 1, np.array([255.0, 212.0, 98.0]), alpha)
            # Animated 4-blade spinning wooden sails!
            hub_x = float(wx)
            hub_y = float(cy_i - th + 0.6)
            sail_r = 2.8 if self.__w >= 48 else 1.6
            ang0 = self.__time * 2.4 + isl['phase']
            sail_col = np.array([250.0, 232.0, 184.0])
            for b_i in range(4):
                ang = ang0 + b_i * (math.pi * 0.5)
                ca, sa = math.cos(ang), math.sin(ang)
                for step in (0.45, 0.85, 1.0):
                    sx = hub_x + ca * sail_r * step
                    sy = hub_y + sa * sail_r * step
                    self.__blend_subpixel(sx, sy, sail_col, alpha * 0.94)
            self.__blend_px(int(round(hub_x)), int(round(hub_y)), np.array([144.0, 76.0, 38.0]), alpha)

        elif kind == 'cottage':
            bx = int(round(cx - 2.0))
            cw = 4 if self.__w >= 48 else 2
            ch = 2 if self.__h >= 24 else 1
            wall = np.array([216.0, 188.0, 152.0])
            roof = np.array(_shift_rgb_hue((206.0, 66.0, 52.0), hs * 0.4))
            for dx in range(cw):
                for dy in range(1, ch + 1):
                    self.__blend_px(bx + dx, cy_i - dy, wall * (0.86 if dx == 0 else 1.0), alpha * 0.98)
            for dx in range(-1, cw + 1):
                self.__blend_px(bx + dx, cy_i - ch - 1, roof, alpha * 0.98)
            if cw >= 3:
                self.__blend_px(bx + 1, cy_i - 1, np.array([255.0, 218.0, 96.0]), alpha)
                tx = bx + cw + 1
                self.__blend_px(tx, cy_i - 1, np.array([86.0, 52.0, 30.0]), alpha)
                self.__blend_px(tx, cy_i - 2, grass_dk, alpha)
                self.__blend_px(tx, cy_i - 3, grass_hi, alpha)

        else:
            tx = int(round(cx))
            th = 4 if self.__h >= 24 else 2
            stone = np.array([204.0, 198.0, 212.0])
            cap = np.array(_shift_rgb_hue((64.0, 174.0, 156.0), hs * 0.45))
            for ty in range(1, th + 1):
                self.__blend_px(tx, cy_i - ty, cap if ty == th else stone, alpha * 0.98)
                if ty <= 2 and self.__w >= 48:
                    self.__blend_px(tx + 1, cy_i - ty, stone * 0.76, alpha * 0.95)
            self.__blend_px(tx, cy_i - 2, np.array([255.0, 222.0, 114.0]), alpha)

        # Sparkling waterfall tumbling off the island's cliff edge into the void!
        if isl['has_waterfall']:
            wf_x = cx - half_w * 0.56
            wf_len = 8 if self.__h >= 24 else 4
            for wy in range(1, wf_len + 1):
                shimmer = 0.60 + 0.40 * math.sin(self.__time * 9.0 - wy * 1.4 + isl['phase'])
                fade = (1.0 - wy / float(wf_len + 1.5)) * shimmer * alpha
                self.__add_subpixel(wf_x, cy + wy, (158.0 * fade, 232.0 * fade, 255.0 * fade))
                if wy == wf_len:
                    self.__add_subpixel(
                        wf_x - 0.6,
                        cy + wy + 0.4,
                        (190.0 * fade * 0.6, 238.0 * fade * 0.6, 255.0 * fade * 0.6),
                    )

    def __draw_sky_birds(self, alpha: float):
        now = self.__time
        col = np.array([255.0, 252.0, 246.0])
        shd = np.array([154.0, 178.0, 212.0])
        for b in self.__birds:
            flap = math.sin(now * b['speed'] + b['phase'])
            bx, by = b['x'], b['y']
            self.__blend_subpixel(bx, by, col, alpha * 0.96)
            wing_dy = -0.75 if flap > 0.05 else 0.55
            self.__blend_subpixel(bx - 1.0, by + wing_dy, col, alpha * 0.90)
            self.__blend_subpixel(bx + 1.0, by + wing_dy, shd, alpha * 0.85)

    def __draw_canyon_arch(self, ar: dict[str, Any], alpha: float, hs: float):
        """Sculpt flat-topped Monument-Valley floating sandstone arches & spires."""
        cx = ar['x']
        cy = ar['y']
        half_w = max(3.0, ar['w'] * 0.5)
        arch_h = max(3.5, ar['h'])
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return

        rock_dk = np.array(_shift_rgb_hue((96.0, 26.0, 38.0), hs * 0.5))
        rock_mid = np.array(_shift_rgb_hue((176.0, 58.0, 44.0), hs * 0.5))
        rim_gold = np.array(_shift_rgb_hue((255.0, 192.0, 86.0), hs * 0.35))

        ix0 = max(0, int(math.floor(cx - half_w)))
        ix1 = min(self.__w - 1, int(math.ceil(cx + half_w)))
        top_y = cy - arch_h * 0.45
        iy0 = max(0, int(math.floor(top_y - 1.0)))
        iy1 = min(self.__h - 1, int(math.ceil(cy + arch_h * 0.65)))

        is_arch = bool(ar['is_arch'])
        for px in range(ix0, ix1 + 1):
            dx = (px - cx) / half_w
            if abs(dx) > 1.0:
                continue
            if is_arch:
                # Flat-topped mesa bridge spanning two sturdy tapered floating rock pillars!
                local_top = top_y + (0.9 * (dx * dx) if abs(dx) > 0.62 else 0.0)
                # Craggy floating underside deeper beneath the two pillars (at |dx| ~ 0.65)
                pillar_weight = 0.45 + 0.65 * math.exp(-((abs(dx) - 0.62) / 0.34) ** 2)
                crag = 0.86 + 0.22 * math.sin(px * 1.5 + ar['phase'])
                local_bot = cy + arch_h * 0.54 * pillar_weight * math.cos(dx * math.pi * 0.46) * crag
            else:
                # Tall dramatic floating sandstone monolith spire with flat mesa crown
                spire_taper = max(0.0, 1.0 - abs(dx) * 1.15)
                local_top = top_y - arch_h * 0.22 * (1.0 if abs(dx) < 0.45 else max(0.0, 1.0 - (abs(dx) - 0.45) * 2.2))
                local_bot = cy + arch_h * 0.55 * (spire_taper ** 0.8) * (0.88 + 0.2 * math.sin(px * 1.9))

            for py in range(iy0, iy1 + 1):
                if py < local_top or py > local_bot:
                    continue
                if is_arch:
                    # Open semicircular sandstone arch portal carved cleanly underneath the bridge!
                    arch_open_top = top_y + max(1.8, arch_h * 0.26)
                    if abs(dx) < 0.42:
                        vault_y = arch_open_top + (dx / 0.42) ** 2 * (arch_h * 0.24)
                        if py >= vault_y:
                            continue
                is_top_rim = (py - local_top) < 1.1
                is_sun_rim = dx > 0.62 and py < cy + 1.5
                if is_top_rim or is_sun_rim:
                    col = rim_gold
                else:
                    strata = 0.78 + 0.22 * math.sin(py * 2.1)
                    lit = 0.68 if dx > -0.10 else 0.24
                    col = (rock_dk * (1.0 - lit) + rock_mid * lit) * strata
                self.__blend_px(px, py, col, alpha * 0.98)

    def __draw_storm_fortress(self, ft: dict[str, Any], alpha: float, hs: float):
        cx = ft['x']
        cy = ft['y']
        half_w = max(3.5, ft['w'] * 0.5)
        base_h = max(3.0, ft['h'] * 0.50)
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return

        # Keep fortress silhouette menacing & dark even during lightning, with subtle electric rim!
        flash = self.__lightning_alpha
        hull_dk = np.array(_shift_rgb_hue((16.0, 20.0, 34.0), hs * 0.5)) + np.array([8.0, 12.0, 20.0]) * flash
        hull_mid = np.array(_shift_rgb_hue((30.0, 38.0, 62.0), hs * 0.5)) + np.array([18.0, 26.0, 44.0]) * flash
        hull_rim = np.array(_shift_rgb_hue((56.0, 70.0, 104.0), hs * 0.5)) + np.array([48.0, 70.0, 108.0]) * flash
        beacon_col = np.array([255.0, 178.0, 46.0])

        ix0 = max(0, int(math.floor(cx - half_w)))
        ix1 = min(self.__w - 1, int(math.ceil(cx + half_w)))
        cy_i = int(round(cy))

        # Craggy dark-iron floating citadel hull with jagged underside spikes
        for px in range(ix0, ix1 + 1):
            dx = (px - cx) / half_w
            if abs(dx) > 1.0:
                continue
            crag = 0.85 + 0.30 * math.sin(px * 1.9 + ft['phase'])
            depth = max(1, int(round(base_h * (math.cos(dx * math.pi * 0.5) ** 1.1) * crag)))
            for oy in range(depth + 1):
                py = cy_i + oy
                if 0 <= py < self.__h:
                    if oy == 0:
                        col = hull_rim if (px % 2 == 0) else hull_mid
                    else:
                        col = hull_dk
                    self.__blend_px(px, py, col, alpha * 0.98)

        # Towering gothic keep & battlement turrets silhouetted against the tempest!
        towers = (
            [(-0.62, 4, 2), (0.0, 7, 3), (0.62, 4, 2)]
            if ft['style'] == 0
            else [(-0.44, 6, 3), (0.42, 4, 2)]
        )
        t_scale = 1.0 if self.__h >= 24 else 0.55
        for rel_x, th_base, tw_base in towers:
            tx_c = int(round(cx + rel_x * half_w))
            th = max(2, int(round(th_base * t_scale)))
            tw = max(1, int(round(tw_base * (1.0 if self.__w >= 48 else 0.6))))
            for ox in range(-tw // 2, (tw + 1) // 2):
                px = tx_c + ox
                if px < 0 or px >= self.__w:
                    continue
                for ty in range(1, th + 1):
                    py = cy_i - ty
                    if 0 <= py < self.__h:
                        # Crisp rim on spire top & storm-facing edge during lightning
                        is_rim = (ty == th) or (ox == (tw + 1) // 2 - 1 and flash > 0.22)
                        self.__blend_px(px, py, hull_rim if is_rim else hull_dk, alpha * 0.98)
            if th >= 4:
                self.__blend_px(tx_c, cy_i - th - 1, hull_rim, alpha * 0.95)
            # Blazing warm amber beacon windows cutting sharply through the storm!
            flick = 0.85 + 0.15 * math.sin(self.__time * 6.8 + ft['phase'] + rel_x * 5.0)
            wy = cy_i - max(1, th - 1)
            if 0 <= tx_c < self.__w and 0 <= wy < self.__h:
                self.__blend_px(tx_c, wy, beacon_col * flick, alpha)
                self.__add_subpixel(
                    float(tx_c),
                    float(wy),
                    (145.0 * alpha * flick, 82.0 * alpha * flick, 16.0 * alpha * flick),
                )
            if th >= 5 and 0 <= tx_c < self.__w and 0 <= cy_i - 2 < self.__h:
                self.__blend_px(tx_c, cy_i - 2, beacon_col * 0.92 * flick, alpha)

    def __draw_sky_whale(self, wh: dict[str, Any], alpha: float, hs: float):
        """Sculpt a graceful bioluminescent humpback celestial sky-whale."""
        cx = wh['x']
        cy = wh['y']
        length = max(5.5, wh['len'])
        max_r = max(1.1, wh['h'])
        if cx + length * 0.7 < -2 or cx - length * 0.7 > self.__w + 2:
            return

        now = self.__time
        ph = wh['phase']
        hs_w = hs + wh['hue_off']

        body_top = np.array(_shift_rgb_hue((44.0, 56.0, 152.0), hs_w))
        body_mid = np.array(_shift_rgb_hue((108.0, 74.0, 224.0), hs_w))
        glow_cyan = np.array(_shift_rgb_hue((74.0, 248.0, 255.0), hs_w))
        glow_violet = np.array(_shift_rgb_hue((222.0, 114.0, 255.0), hs_w))

        # Spine from rounded nose (s=0) to sweeping crescent tail fluke (s=1), facing right!
        n_steps = max(10, int(round(length * 1.5)))
        for i in range(n_steps + 1):
            s = i / float(n_steps)
            px = cx + (0.48 - s) * length
            if px < -2.0 or px > self.__w + 2.0:
                continue

            swim = math.sin(now * 2.4 + ph - s * 4.0) * (0.14 + 0.72 * s * s) * max_r
            arch = -0.28 * max_r * math.sin(s * math.pi)
            py_c = cy + swim + arch

            # Graceful humpback contour: smoothly rounded snout -> full torso -> slim tail stock -> flared fluke
            if s < 0.24:
                u_h = s / 0.24
                rad = max_r * (0.18 + 0.82 * math.sin(u_h * math.pi * 0.5))
            elif s < 0.80:
                u_b = (s - 0.24) / 0.56
                rad = max_r * (1.0 - 0.78 * (u_b ** 1.20))
            else:
                u_t = (s - 0.80) / 0.20
                rad = max_r * (0.22 + 0.88 * (u_t ** 0.85))

            pulse = 0.82 + 0.18 * math.sin(now * 3.0 + ph - s * 5.0)
            self.__add_subpixel(
                px,
                py_c,
                (glow_cyan[0] * 0.15 * alpha * pulse, glow_cyan[1] * 0.15 * alpha * pulse, glow_cyan[2] * 0.15 * alpha * pulse),
            )

            if s >= 0.82:
                # Connected crescent tail fluke curving smoothly out from the tail stem!
                u_f = (s - 0.82) / 0.18
                fluke_span = max_r * (0.25 + 1.05 * u_f)
                fluke_a = alpha * 0.94
                # Tail hub + upper & lower sweeping glowing fluke blades
                if u_f < 0.45:
                    self.__blend_subpixel(px, py_c, body_mid, fluke_a)
                self.__blend_subpixel(px, py_c - fluke_span * 0.82, glow_cyan, fluke_a)
                self.__blend_subpixel(px, py_c + fluke_span * 0.82, glow_violet, fluke_a)
            else:
                r_int = max(0, int(math.ceil(rad)))
                for oy in range(-r_int, r_int + 1):
                    if abs(oy) > rad + 0.20:
                        continue
                    v_norm = oy / max(0.6, rad)
                    if v_norm > 0.30:
                        col = glow_cyan * (0.80 + 0.20 * pulse)
                    elif v_norm < -0.22:
                        col = body_top
                    else:
                        col = body_mid
                    self.__blend_subpixel(px, py_c + oy, col, alpha * 0.96)

            # Tiny arched dorsal ridge bump around s ~ 0.58
            if 0.54 <= s <= 0.62 and max_r >= 1.8:
                self.__blend_subpixel(px, py_c - rad - 0.45, glow_violet, alpha * 0.85)

            # Luminous bioluminescent runes along the flank
            if 0.20 < s < 0.72 and i % 4 == 0:
                sp = 0.65 + 0.35 * math.sin(now * 4.2 + i * 1.1 + ph)
                self.__add_subpixel(
                    px,
                    py_c + 0.1,
                    (glow_cyan[0] * 0.58 * alpha * sp, glow_cyan[1] * 0.58 * alpha * sp, glow_cyan[2] * 0.58 * alpha * sp),
                )

        # Sweeping long translucent humpback pectoral fin!
        fin_x = cx + 0.12 * length
        fin_y = cy + max_r * 0.65 + math.sin(now * 2.4 + ph - 1.4) * 0.35
        fin_len = max(2.2, max_r * 1.55)
        for k in range(1, int(fin_len) + 2):
            f = k / (fin_len + 1.0)
            fx = fin_x - f * fin_len * 1.05
            fy = fin_y + f * fin_len * 0.55 + math.sin(now * 2.4 + ph - 2.2) * 0.35 * f
            self.__blend_subpixel(fx, fy, glow_cyan * (1.0 - f * 0.22), alpha * 0.86 * (1.0 - f * 0.18))

        # Bright luminous eye pixel set nicely behind the rounded brow
        eye_x = cx + 0.30 * length
        eye_y = cy - max_r * 0.08 + math.sin(now * 2.4 + ph - 0.6) * 0.20
        self.__blend_subpixel(eye_x, eye_y, np.array([248.0, 255.0, 255.0]), alpha)

    def __draw_sister_ship(self, ss: dict[str, Any], alpha: float, hs: float):
        cx = ss['x']
        cy = ss['y'] + math.sin(self.__time * 1.4 + ss['phase']) * 0.7 * self.__scale_y
        if cx < -7 or cx > self.__w + 7:
            return
        sil = np.array(_shift_rgb_hue((48.0, 26.0, 72.0), hs * 0.4))
        rim = np.array(_shift_rgb_hue((176.0, 94.0, 128.0), hs * 0.4))
        sail = np.array(_shift_rgb_hue((212.0, 134.0, 118.0), hs * 0.35))
        glow = np.array([255.0, 206.0, 92.0])
        ix, iy = int(round(cx)), int(round(cy))
        if ss['kind'] == 'blimp':
            # Iconic distant silhouette sister airship with warm dusk rim & glowing cabin!
            for ox in range(-3, 4):
                self.__blend_px(ix + ox, iy - 1, rim, alpha * 0.90)
                self.__blend_px(ix + ox, iy, sil, alpha * 0.94)
            for ox in (-2, -1, 0, 1, 2):
                self.__blend_px(ix + ox, iy + 2, sil, alpha * 0.94)
            self.__blend_px(ix - 1, iy + 1, glow, alpha)
            self.__blend_px(ix + 1, iy + 1, glow, alpha)
            self.__add_subpixel(float(ix), float(iy + 1), (110.0 * alpha, 72.0 * alpha, 22.0 * alpha))
        else:
            # Silhouetted curved-sail sky-junk with glowing bow & stern lanterns!
            for ox in range(-3, 4):
                self.__blend_px(ix + ox, iy + 1, sil, alpha * 0.96)
            for oy in (-2, -1, 0):
                self.__blend_px(ix - 1, iy + oy, rim, alpha * 0.90)
                self.__blend_px(ix, iy + oy, sail, alpha * 0.92)
                self.__blend_px(ix + 1, iy + oy, sil, alpha * 0.88)
            self.__blend_px(ix + 3, iy, glow, alpha)
            self.__blend_px(ix - 3, iy, glow * 0.85, alpha)

    def __draw_pagoda_islet(self, pg: dict[str, Any], alpha: float, hs: float):
        cx = pg['x']
        cy = pg['y']
        half_w = max(3.0, pg['w'] * 0.5)
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return
        rock = np.array(_shift_rgb_hue((52.0, 28.0, 62.0), hs * 0.4))
        rock_rim = np.array(_shift_rgb_hue((138.0, 64.0, 92.0), hs * 0.4))
        eave = np.array(_shift_rgb_hue((186.0, 64.0, 82.0), hs * 0.35))
        wall = np.array(_shift_rgb_hue((78.0, 38.0, 74.0), hs * 0.4))
        glow = np.array([255.0, 206.0, 88.0])

        ix, iy = int(round(cx)), int(round(cy))
        hw_i = int(round(half_w))
        for ox in range(-hw_i, hw_i + 1):
            d = max(1, int(round((1.0 - abs(ox) / max(1.0, half_w + 0.5)) * (3.6 * self.__scale_y))))
            for oy in range(d):
                self.__blend_px(ix + ox, iy + oy, rock_rim if oy == 0 else rock, alpha * 0.97)

        # Tiered curved pagoda with upturned eaves & warm glowing shrine windows!
        if self.__h >= 24:
            for ox in (-2, -1, 0, 1, 2):
                self.__blend_px(ix + ox, iy - 1, wall, alpha * 0.96)
            self.__blend_px(ix, iy - 1, glow, alpha)
            self.__add_subpixel(float(ix), float(iy - 1), (125.0 * alpha, 74.0 * alpha, 20.0 * alpha))
            for ox in (-3, -2, -1, 0, 1, 2, 3):
                ey = iy - 2 - (1 if abs(ox) == 3 else 0)
                self.__blend_px(ix + ox, ey, eave, alpha * 0.98)
            for ox in (-1, 0, 1):
                self.__blend_px(ix + ox, iy - 3, wall, alpha * 0.96)
            self.__blend_px(ix, iy - 3, glow * 0.95, alpha)
            for ox in (-2, -1, 0, 1, 2):
                ey = iy - 4 - (1 if abs(ox) == 2 else 0)
                self.__blend_px(ix + ox, ey, eave, alpha * 0.98)
            self.__blend_px(ix, iy - 5, glow * 0.9, alpha)
        else:
            for ox in (-1, 0, 1):
                self.__blend_px(ix + ox, iy - 1, wall, alpha * 0.96)
            self.__blend_px(ix, iy - 1, glow, alpha)
            for ox in (-2, -1, 0, 1, 2):
                self.__blend_px(ix + ox, iy - 2, eave, alpha * 0.98)

    def __render_lantern_layer(self, foreground: bool, alpha: float, hs: float):
        now = self.__time
        for lan in self.__lanterns:
            if lan['foreground'] != foreground:
                continue
            lx = lan['x'] + math.sin(now * 1.4 + lan['sway_p']) * lan['sway_a']
            ly = lan['y']
            flick = 0.84 + 0.16 * math.sin(now * 5.6 + lan['sway_p'])
            a = alpha * flick * (0.98 if foreground else 0.78)
            r, g, b = _shift_rgb_hue(lan['col'], hs * 0.25)
            self.__add_subpixel(lx, ly, (r * a, g * a, b * a))
            self.__add_subpixel(lx, ly - 0.55, (255.0 * a * 0.65, 232.0 * a * 0.65, 152.0 * a * 0.65))
            for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
                self.__add_subpixel(lx + ox, ly + oy, (r * a * 0.28, g * a * 0.22, b * a * 0.12))

    def __draw_glacial_iceberg(self, ib: dict[str, Any], alpha: float, hs: float):
        """Sculpt sharp faceted crystalline floating glacial icebergs with sparkling peaks."""
        cx = ib['x']
        cy = ib['y']
        half_w = max(3.0, ib['w'] * 0.5)
        ice_h = max(3.0, ib['h'])
        if cx + half_w < -3 or cx - half_w > self.__w + 3:
            return

        ice_white = np.array([238.0, 252.0, 255.0])
        ice_hi = np.array(_shift_rgb_hue((152.0, 238.0, 252.0), hs * 0.45))
        ice_mid = np.array(_shift_rgb_hue((58.0, 168.0, 204.0), hs * 0.55))
        ice_dk = np.array(_shift_rgb_hue((18.0, 64.0, 98.0), hs * 0.60))

        ix0 = max(0, int(math.floor(cx - half_w)))
        ix1 = min(self.__w - 1, int(math.ceil(cx + half_w)))
        cy_i = int(round(cy))
        seed = float(ib['seed'])

        # Sharp crystalline peaks (peak_rel_x, peak_height_frac, width_slope)
        peaks = [(-0.46, 0.62, 3.0), (0.08, 1.00, 2.3), (0.58, 0.54, 3.2)]
        for px in range(ix0, ix1 + 1):
            dx = (px - cx) / half_w
            if abs(dx) > 1.0:
                continue

            # Sharp faceted V-shaped glacial keel below
            keel = max(1, int(round(ice_h * 0.56 * ((1.0 - abs(dx)) ** 1.15) * (0.85 + 0.24 * math.sin(px * 2.1 + seed)))))
            for oy in range(keel + 1):
                py = cy_i + oy
                if 0 <= py < self.__h:
                    if oy == 0:
                        col = ice_hi if dx < 0.1 else ice_mid
                    else:
                        col = ice_mid if (dx < -0.05 and oy <= 2) else ice_dk
                    self.__blend_px(px, py, col, alpha * 0.96)

            # Distinct angular triangular crystal spires rising above!
            best_h = 0.0
            best_peak_dx = 0.0
            for p_x, p_h, p_slope in peaks:
                h_here = max(0.0, 1.0 - abs(dx - p_x) * p_slope) * p_h
                if h_here > best_h:
                    best_h = h_here
                    best_peak_dx = dx - p_x

            sh = int(round(best_h * ice_h * 0.84))
            for ty in range(1, sh + 1):
                py = cy_i - ty
                if 0 <= py < self.__h:
                    # Crisp light-vs-shadow crystal facet split right down each peak ridge!
                    if ty == sh:
                        col = ice_white
                    elif best_peak_dx <= 0.0:
                        col = ice_hi
                    else:
                        col = ice_mid
                    self.__blend_px(px, py, col, alpha * 0.98)

        # Twinkling ice-crystal sparkles on the tallest peak!
        peak_x = cx + half_w * 0.08
        peak_y = cy - ice_h * 0.86
        glint = 0.35 + 0.65 * (max(0.0, math.sin(self.__time * 4.4 + seed * 2.3)) ** 2)
        g_a = alpha * glint
        self.__add_subpixel(peak_x, peak_y, (255.0 * g_a, 255.0 * g_a, 255.0 * g_a))
        self.__add_subpixel(peak_x - 0.9, peak_y, (130.0 * g_a, 240.0 * g_a, 255.0 * g_a))
        self.__add_subpixel(peak_x + 0.9, peak_y, (130.0 * g_a, 240.0 * g_a, 255.0 * g_a))

    # ------------------------------------------------------------------
    # HERO STEAMPUNK AIRSHIP + SEARCHLIGHT CONE + CURLING STEAM TRAIL
    # ------------------------------------------------------------------

    def __render_airship_and_trail(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        w, h = self.__w, self.__h
        now = self.__time
        tint = ra['ship_tint'] * (1.0 - u) + rb['ship_tint'] * u
        steam_col = ra['steam_col'] * (1.0 - u) + rb['steam_col'] * u
        search_a = ra['searchlight'] * (1.0 - u) + rb['searchlight'] * u

        if self.__lightning_alpha > 0.05:
            tint = np.minimum(1.35, tint + self.__lightning_alpha * 0.32)

        sx = int(round(self.__ship_x))
        sy = int(round(self.__ship_y))

        # 1. Curling sunlit/moonlit steam puffs trailing gracefully from the brass chimney
        for pf in self.__steam_puffs:
            life_frac = pf['age'] / pf['life']
            fade = math.sin(min(1.0, life_frac * 4.0) * math.pi * 0.5) * ((1.0 - life_frac) ** 1.15)
            a = fade * 0.88
            if a > 0.02:
                self.__blend_subpixel(pf['x'], pf['y'], steam_col, a)
                if pf['r'] > 0.68 and w >= 48:
                    self.__blend_subpixel(pf['x'] - 0.6, pf['y'] - 0.5, steam_col * 0.96, a * 0.65)
                    self.__blend_subpixel(pf['x'] + 0.45, pf['y'] + 0.35, steam_col * 0.80, a * 0.45)

        # 2. Volumetric Golden Forward Searchlight Cone in dark sky-realms!
        if search_a > 0.04:
            nose_x = float(sx + (5 if w >= 48 else 3))
            nose_y = float(sy + 1)
            cone_len = 23.0 * self.__scale_x
            x0 = max(0, int(math.floor(nose_x)))
            x1 = min(w, int(math.ceil(nose_x + cone_len)) + 1)
            y0 = max(0, int(math.floor(nose_y - 7.0 * self.__scale_y)))
            y1 = min(h, int(math.ceil(nose_y + 8.0 * self.__scale_y)) + 1)
            if x0 < x1 and y0 < y1:
                dx = self.__gx[y0:y1, x0:x1] - nose_x
                dy = self.__gy[y0:y1, x0:x1] - nose_y - dx * 0.05
                dist_f = np.clip(dx / max(1.0, cone_len), 0.0, 1.0)
                half_spread = 0.72 + dx * 0.24
                in_cone = (dx >= 0.0) * np.exp(-((dy / np.maximum(0.55, half_spread)) ** 2) * 1.45)
                falloff = ((1.0 - dist_f) ** 1.45) * search_a * 0.54
                beam = in_cone * falloff
                self.__canvas[y0:y1, x0:x1, 0] += 255.0 * beam
                self.__canvas[y0:y1, x0:x1, 1] += 214.0 * beam
                self.__canvas[y0:y1, x0:x1, 2] += 108.0 * beam

        # 3. Crisp Pixel-Art Airship Silhouette (64x32 full detail vs 32x16 miniature)
        if w >= 48 and h >= 24:
            self.__draw_airship_hero(sx, sy, tint, search_a, now)
        else:
            self.__draw_airship_mini(sx, sy, tint, search_a, now)

    def __draw_airship_hero(self, sx: int, sy: int, tint: np.ndarray, search_a: float, now: float):
        env_hi = np.clip(np.array([255.0, 246.0, 222.0]) * tint, 0.0, 255.0)
        env_mid = np.clip(np.array([232.0, 212.0, 174.0]) * tint, 0.0, 255.0)
        env_rib = np.clip(np.array([186.0, 146.0, 86.0]) * tint, 0.0, 255.0)
        env_shd = np.clip(np.array([138.0, 110.0, 88.0]) * tint, 0.0, 255.0)
        crimson = np.clip(np.array([204.0, 44.0, 48.0]) * tint, 0.0, 255.0)
        crimson_dk = np.clip(np.array([134.0, 28.0, 38.0]) * tint, 0.0, 255.0)
        brass = np.clip(np.array([236.0, 184.0, 74.0]) * tint, 0.0, 255.0)
        brass_dk = np.clip(np.array([150.0, 106.0, 44.0]) * tint, 0.0, 255.0)
        wood_mid = np.clip(np.array([106.0, 56.0, 30.0]) * tint, 0.0, 255.0)
        wood_dk = np.clip(np.array([58.0, 30.0, 18.0]) * tint, 0.0, 255.0)
        rigging = np.clip(np.array([78.0, 58.0, 46.0]) * tint, 0.0, 255.0)

        port_pulse = 0.92 + 0.08 * math.sin(now * 4.6)
        porthole = np.array([255.0, 224.0, 108.0]) * port_pulse
        lantern = np.array([255.0, 246.0, 194.0])

        # --- Aerodynamic Dirigible Gas Envelope (11x4px: dx=-5..+5, dy=-4..-1) ---
        # Row dy = -4: Smooth sunlit ivory crown with aligned brass ribs at dx=-2, +1
        for dx in range(-3, 4):
            c = env_rib if dx in (-2, 1) else env_hi
            self.__set_px(sx + dx, sy - 4, c)

        # Row dy = -3: Upper hull curving smoothly to nose (+5) & compact crimson tailfin (-5)
        for dx in range(-5, 6):
            if dx == -5:
                c = crimson
            elif dx == 5:
                c = brass
            elif dx in (-2, 1):
                c = env_rib
            elif dx >= 2:
                c = env_hi
            else:
                c = env_mid
            self.__set_px(sx + dx, sy - 3, c)

        # Row dy = -2: Bold Crimson & Brass-Riveted Equatorial Belt + Brass Nosecone
        for dx in range(-5, 6):
            if dx == -5:
                c = crimson_dk
            elif dx == 5:
                c = brass
            elif dx in (-2, 1, 4):
                c = brass
            else:
                c = crimson
            self.__set_px(sx + dx, sy - 2, c)

        # Row dy = -1: Tapered shaded belly curving neatly inward
        for dx in range(-3, 4):
            c = env_rib if dx == 3 else env_shd
            self.__set_px(sx + dx, sy - 1, c)
        self.__set_px(sx - 4, sy - 1, crimson_dk)  # Compact lower tail stabilizer

        # --- Fluttering Crimson Tail Pennant trailing off the stern (dx=-6, -7) ---
        f1 = 0 if math.sin(now * 9.5) >= 0 else -1
        f2 = 0 if math.sin(now * 9.5 - 1.2) >= 0 else -1
        self.__set_px(sx - 6, sy - 3 + f1, crimson)
        self.__blend_px(sx - 7, sy - 3 + f2, np.minimum(255.0, crimson * 1.18), 0.90)

        # --- Rigging Cables & Tiny Brass Chimney Stack (dy = 0) ---
        self.__blend_px(sx - 2, sy, rigging, 0.88)
        self.__blend_px(sx + 2, sy, rigging, 0.88)
        self.__set_px(sx - 3, sy, brass_dk)

        # --- Suspended Wooden Galleon Gondola (dy = +1, +2) ---
        for dx in range(-4, 5):
            if dx in (-2, 0, 2):
                self.__set_px(sx + dx, sy + 1, porthole)
            elif dx == 4:
                self.__set_px(sx + dx, sy + 1, brass_dk)
            else:
                self.__set_px(sx + dx, sy + 1, wood_mid)

        for dx in range(-3, 4):
            self.__set_px(sx + dx, sy + 2, brass_dk if dx == 3 else wood_dk)

        # Warm porthole cabin glow halo in dark realms
        if search_a > 0.15:
            g = search_a * 0.30
            for dx in (-2, 0, 2):
                self.__add_subpixel(float(sx + dx), float(sy + 1.8), (255.0 * g, 178.0 * g, 58.0 * g))

        # --- Forward Navigation Searchlight Lantern at Bow (sx + 5, sy + 1) ---
        self.__set_px(sx + 5, sy + 1, lantern)
        if search_a > 0.1:
            self.__add_subpixel(float(sx + 5), float(sy + 1), (145.0 * search_a, 114.0 * search_a, 46.0 * search_a))

        # --- Animated Spinning Brass Propeller at Stern (sx - 5, sy + 1) ---
        spin = int(self.__prop_phase) % 3
        self.__set_px(sx - 5, sy + 1, brass)
        if spin == 0:
            self.__blend_px(sx - 5, sy, env_hi, 0.92)
            self.__blend_px(sx - 5, sy + 2, brass, 0.88)
        elif spin == 1:
            self.__blend_px(sx - 5, sy, brass_dk, 0.55)
            self.__blend_px(sx - 5, sy + 2, brass_dk, 0.55)
            self.__blend_px(sx - 6, sy + 1, env_hi, 0.62)
        else:
            self.__blend_px(sx - 5, sy, brass, 0.82)
            self.__blend_px(sx - 5, sy + 2, env_hi, 0.86)

    def __draw_airship_mini(self, sx: int, sy: int, tint: np.ndarray, search_a: float, now: float):
        """Crisp miniature ~7x5px airship variant for compact displays (e.g. 32x16)."""
        env_hi = np.clip(np.array([255.0, 244.0, 218.0]) * tint, 0.0, 255.0)
        crimson = np.clip(np.array([202.0, 46.0, 50.0]) * tint, 0.0, 255.0)
        brass = np.clip(np.array([232.0, 182.0, 74.0]) * tint, 0.0, 255.0)
        wood = np.clip(np.array([98.0, 52.0, 28.0]) * tint, 0.0, 255.0)
        porthole = np.array([255.0, 224.0, 108.0])

        for dx in range(-2, 3):
            self.__set_px(sx + dx, sy - 2, env_hi)
        for dx in range(-3, 4):
            self.__set_px(sx + dx, sy - 1, brass if dx == 3 else crimson)
        self.__set_px(sx - 4, sy - 1 - (1 if math.sin(now * 9.0) > 0 else 0), crimson)
        self.__blend_px(sx - 1, sy, wood, 0.8)
        self.__blend_px(sx + 1, sy, wood, 0.8)
        for dx in range(-2, 3):
            self.__set_px(sx + dx, sy + 1, porthole if dx in (-1, 1) else wood)
        self.__set_px(sx + 3, sy + 1, np.array([255.0, 245.0, 185.0]))
        if int(self.__prop_phase) % 2 == 0:
            self.__set_px(sx - 3, sy + 1, brass)
        else:
            self.__blend_px(sx - 3, sy, brass, 0.75)
            self.__blend_px(sx - 3, sy + 2, brass, 0.75)

    def __render_foreground_details(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        lan_w = self.__realm_weight('lanterns', ra, rb, u)
        if lan_w > 0.04:
            dom = self.__dominant_realm('lanterns', ra, rb)
            self.__render_lantern_layer(True, lan_w, dom['hue_shift'])

    def __render_particles(self, foreground: bool, ra: dict[str, Any], rb: dict[str, Any], u: float):
        storm_w = self.__realm_weight('storm', ra, rb, u)
        canyon_w = self.__realm_weight('canyon', ra, rb, u)
        aur_w = self.__realm_weight('aurora', ra, rb, u)
        whale_w = self.__realm_weight('whales', ra, rb, u)
        now = self.__time

        if max(storm_w, canyon_w, aur_w, whale_w) < 0.08:
            return

        for p in self.__particles:
            if p['foreground'] != foreground:
                continue
            px, py = p['x'], p['y']
            tw = 0.55 + 0.45 * math.sin(now * 3.8 + p['phase'])

            if storm_w > 0.20:
                # Crisp diagonal driving silver rain streaks
                a = storm_w * (0.72 if foreground else 0.44)
                self.__add_subpixel(px, py, (176.0 * a, 208.0 * a, 246.0 * a))
                self.__add_subpixel(px + 0.7, py - 1.0, (128.0 * a, 162.0 * a, 208.0 * a))
                self.__add_subpixel(px + 1.4, py - 2.0, (68.0 * a, 96.0 * a, 144.0 * a))
            elif aur_w > 0.20:
                a = aur_w * (0.80 if foreground else 0.48) * (0.72 + 0.28 * tw)
                self.__add_subpixel(px, py, (226.0 * a, 248.0 * a, 255.0 * a))
            elif canyon_w > 0.20:
                a = canyon_w * tw * (0.74 if foreground else 0.46)
                self.__add_subpixel(px, py, (255.0 * a, 208.0 * a, 110.0 * a))
            elif whale_w > 0.25 and not foreground:
                a = whale_w * tw * 0.42
                self.__add_subpixel(px, py, (132.0 * a, 238.0 * a, 255.0 * a))

    # ------------------------------------------------------------------
    # FAST PIXEL & SUB-PIXEL COMPOSITING HELPERS (IN-PLACE!)
    # ------------------------------------------------------------------

    def __set_px(self, x: int, y: int, rgb: np.ndarray):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            self.__canvas[y, x, 0] = float(rgb[0])
            self.__canvas[y, x, 1] = float(rgb[1])
            self.__canvas[y, x, 2] = float(rgb[2])

    def __blend_px(self, x: int, y: int, rgb: np.ndarray, alpha: float):
        if alpha <= 0.01 or x < 0 or x >= self.__w or y < 0 or y >= self.__h:
            return
        if alpha >= 0.99:
            self.__canvas[y, x, 0] = float(rgb[0])
            self.__canvas[y, x, 1] = float(rgb[1])
            self.__canvas[y, x, 2] = float(rgb[2])
            return
        inv = 1.0 - alpha
        self.__canvas[y, x, 0] = self.__canvas[y, x, 0] * inv + float(rgb[0]) * alpha
        self.__canvas[y, x, 1] = self.__canvas[y, x, 1] * inv + float(rgb[1]) * alpha
        self.__canvas[y, x, 2] = self.__canvas[y, x, 2] * inv + float(rgb[2]) * alpha

    def __blend_subpixel(self, x: float, y: float, rgb: np.ndarray, alpha: float):
        if alpha <= 0.01:
            return
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            py = y0 + dy
            if py < 0 or py >= self.__h:
                continue
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                px = x0 + dx
                if 0 <= px < self.__w:
                    a = wx * wy * alpha
                    if a > 0.01:
                        inv = 1.0 - a
                        self.__canvas[py, px, 0] = self.__canvas[py, px, 0] * inv + r * a
                        self.__canvas[py, px, 1] = self.__canvas[py, px, 1] * inv + g * a
                        self.__canvas[py, px, 2] = self.__canvas[py, px, 2] * inv + b * a

    def __add_subpixel(self, x: float, y: float, rgb: tuple[float, float, float]):
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        r, g, b = rgb
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            py = y0 + dy
            if py < 0 or py >= self.__h:
                continue
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                px = x0 + dx
                if 0 <= px < self.__w:
                    wt = wx * wy
                    if wt > 0.01:
                        self.__canvas[py, px, 0] += r * wt
                        self.__canvas[py, px, 1] += g * wt
                        self.__canvas[py, px, 2] += b * wt

    @classmethod
    def get_id(cls) -> str:
        return 'airship'

    @classmethod
    def get_name(cls) -> str:
        return 'Airship Odyssey'

    @classmethod
    def get_description(cls) -> str:
        return 'Steampunk airship sailing endless floating sky realms'
