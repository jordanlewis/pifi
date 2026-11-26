import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _lerp_rgb(
    c0: tuple[float, float, float] | np.ndarray,
    c1: tuple[float, float, float] | np.ndarray,
    t: float,
) -> np.ndarray:
    u = max(0.0, min(1.0, t))
    return np.array(c0, dtype=np.float64) * (1.0 - u) + np.array(c1, dtype=np.float64) * u


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    u2 = u * u
    t2 = t * t
    x = u2 * u * p0[0] + 3.0 * u2 * t * p1[0] + 3.0 * u * t2 * p2[0] + t2 * t * p3[0]
    y = u2 * u * p0[1] + 3.0 * u2 * t * p1[1] + 3.0 * u * t2 * p2[1] + t2 * t * p3[1]
    return x, y


def _quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    x = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
    y = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
    return x, y


class Bonsai(Screensaver):
    """
    Living Bonsai — an endlessly generative pixel bonsai growing through all four seasons.

    Calibrated as a poetic widescreen miniature for 64x32 (and scaling cleanly to 32x16):
    - Handcrafted glazed ceramic bonsai pot (celadon, indigo, terracotta, slate, oxblood)
      resting on a minimalist dark wooden tokonoma stand or a mossy misty cliff ledge
    - Procedurally generated gnarled trunk, nebari root flare, recursive asymmetric boughs,
      and sculpted canopy cloud pads across five botanical species:
      Sakura Cherry, Japanese Maple, Gnarled Black Pine, Weeping Willow, and Moon-Blossom Wisteria
    - Continuous atmospheric sky with arcing sun/crescent moon, drifting clouds, distant
      mountain silhouettes, and twinkling night stars
    - Vivid four-season cycle:
      * Spring Bloom: pastel blossoms burst open & delicate petals drift and settle
      * Radiant Summer: layered emerald canopy, brief passing summer rain shower, and
        twilight dancing fireflies (plus glowing wisteria moon-blossoms)
      * Fiery Autumn: leaf-by-leaf transformation to scarlet, amber, and gold with gusts
        stripping swirling leaves that gather into tiny colorful drifts around the pot
      * Starry Winter: crisp moonlit bare silhouettes (or evergreen pine pads) collecting
        real white snow pixel-by-pixel on top of branches, pot rim, and ledge
      * Rebirth: winter thaw into rose-gold dawn mist, golden seed descent, and a brand-new
        procedural bonsai species sprouting from the mossy soil
    """

    # Ceramic pot glaze palettes: (name, dark, base, lit, specular, clay_foot)
    _POT_GLAZES: list[dict[str, Any]] = [
        {
            'name': 'celadon',
            'dark': (34.0, 62.0, 56.0),
            'base': (64.0, 118.0, 100.0),
            'lit': (112.0, 174.0, 148.0),
            'spec': (184.0, 232.0, 210.0),
            'foot': (92.0, 74.0, 60.0),
        },
        {
            'name': 'indigo',
            'dark': (24.0, 34.0, 74.0),
            'base': (44.0, 70.0, 136.0),
            'lit': (84.0, 122.0, 196.0),
            'spec': (158.0, 194.0, 246.0),
            'foot': (86.0, 70.0, 62.0),
        },
        {
            'name': 'terracotta',
            'dark': (82.0, 34.0, 22.0),
            'base': (148.0, 68.0, 42.0),
            'lit': (196.0, 102.0, 64.0),
            'spec': (236.0, 156.0, 112.0),
            'foot': (100.0, 48.0, 32.0),
        },
        {
            'name': 'slate',
            'dark': (34.0, 38.0, 48.0),
            'base': (68.0, 76.0, 90.0),
            'lit': (112.0, 124.0, 142.0),
            'spec': (174.0, 186.0, 206.0),
            'foot': (74.0, 66.0, 58.0),
        },
        {
            'name': 'oxblood',
            'dark': (64.0, 18.0, 30.0),
            'base': (122.0, 38.0, 54.0),
            'lit': (174.0, 68.0, 84.0),
            'spec': (228.0, 134.0, 146.0),
            'foot': (84.0, 62.0, 54.0),
        },
    ]

    # Botanical species definitions: bark, seasonal foliage palettes, growth traits, special fx
    _SPECIES: list[dict[str, Any]] = [
        {
            'id': 'sakura',
            'bark_dark': (44.0, 26.0, 26.0),
            'bark_mid': (88.0, 54.0, 48.0),
            'bark_light': (136.0, 88.0, 76.0),
            'spring_dark': (178.0, 68.0, 112.0),
            'spring_mid': (246.0, 152.0, 188.0),
            'spring_light': (255.0, 222.0, 236.0),
            'spring_accent': (255.0, 232.0, 148.0),
            'summer_dark': (20.0, 74.0, 38.0),
            'summer_mid': (56.0, 146.0, 66.0),
            'summer_light': (122.0, 206.0, 98.0),
            'autumn_pal': [
                (176.0, 36.0, 44.0),
                (232.0, 96.0, 38.0),
                (252.0, 182.0, 56.0),
            ],
            'petal_colors': [
                (255.0, 186.0, 214.0),
                (255.0, 224.0, 236.0),
                (242.0, 134.0, 174.0),
            ],
            'evergreen': False,
            'hanging': 'none',
            'pad_flatness': 0.56,
            'bark_roughness': 0.22,
        },
        {
            'id': 'maple',
            'bark_dark': (52.0, 46.0, 42.0),
            'bark_mid': (96.0, 84.0, 74.0),
            'bark_light': (146.0, 130.0, 114.0),
            'spring_dark': (146.0, 34.0, 38.0),
            'spring_mid': (224.0, 78.0, 64.0),
            'spring_light': (255.0, 156.0, 108.0),
            'spring_accent': (255.0, 204.0, 132.0),
            'summer_dark': (24.0, 70.0, 36.0),
            'summer_mid': (64.0, 144.0, 56.0),
            'summer_light': (144.0, 198.0, 78.0),
            'autumn_pal': [
                (198.0, 20.0, 24.0),
                (248.0, 66.0, 24.0),
                (255.0, 156.0, 30.0),
                (255.0, 218.0, 62.0),
            ],
            'petal_colors': [
                (252.0, 116.0, 88.0),
                (255.0, 168.0, 116.0),
                (224.0, 64.0, 64.0),
            ],
            'evergreen': False,
            'hanging': 'none',
            'pad_flatness': 0.44,
            'bark_roughness': 0.14,
        },
        {
            'id': 'pine',
            'bark_dark': (38.0, 30.0, 26.0),
            'bark_mid': (76.0, 60.0, 48.0),
            'bark_light': (122.0, 98.0, 78.0),
            'spring_dark': (16.0, 58.0, 40.0),
            'spring_mid': (42.0, 126.0, 68.0),
            'spring_light': (138.0, 214.0, 92.0),
            'spring_accent': (196.0, 242.0, 116.0),
            'summer_dark': (14.0, 50.0, 38.0),
            'summer_mid': (32.0, 108.0, 64.0),
            'summer_light': (82.0, 166.0, 88.0),
            'autumn_pal': [
                (22.0, 68.0, 44.0),
                (44.0, 112.0, 62.0),
                (166.0, 134.0, 52.0),
            ],
            'petal_colors': [
                (218.0, 232.0, 124.0),
                (166.0, 214.0, 104.0),
                (242.0, 212.0, 108.0),
            ],
            'evergreen': True,
            'hanging': 'cones',
            'pad_flatness': 0.40,
            'bark_roughness': 0.36,
        },
        {
            'id': 'willow',
            'bark_dark': (34.0, 26.0, 18.0),
            'bark_mid': (76.0, 60.0, 42.0),
            'bark_light': (124.0, 102.0, 72.0),
            'spring_dark': (34.0, 88.0, 34.0),
            'spring_mid': (106.0, 186.0, 68.0),
            'spring_light': (194.0, 244.0, 114.0),
            'spring_accent': (238.0, 252.0, 166.0),
            'summer_dark': (16.0, 72.0, 38.0),
            'summer_mid': (54.0, 154.0, 70.0),
            'summer_light': (138.0, 224.0, 104.0),
            'autumn_pal': [
                (184.0, 112.0, 20.0),
                (242.0, 184.0, 38.0),
                (255.0, 234.0, 102.0),
            ],
            'petal_colors': [
                (214.0, 244.0, 146.0),
                (246.0, 248.0, 194.0),
                (156.0, 222.0, 112.0),
            ],
            'evergreen': False,
            'hanging': 'willow',
            'pad_flatness': 0.50,
            'bark_roughness': 0.26,
        },
        {
            'id': 'wisteria',
            'bark_dark': (38.0, 26.0, 36.0),
            'bark_mid': (82.0, 62.0, 72.0),
            'bark_light': (132.0, 106.0, 116.0),
            'spring_dark': (92.0, 44.0, 156.0),
            'spring_mid': (172.0, 106.0, 244.0),
            'spring_light': (232.0, 196.0, 255.0),
            'spring_accent': (254.0, 238.0, 255.0),
            'summer_dark': (20.0, 68.0, 52.0),
            'summer_mid': (54.0, 142.0, 92.0),
            'summer_light': (122.0, 206.0, 138.0),
            'autumn_pal': [
                (182.0, 42.0, 76.0),
                (236.0, 116.0, 38.0),
                (255.0, 204.0, 74.0),
            ],
            'petal_colors': [
                (198.0, 142.0, 255.0),
                (236.0, 208.0, 255.0),
                (156.0, 96.0, 240.0),
            ],
            'evergreen': False,
            'hanging': 'wisteria',
            'pad_flatness': 0.48,
            'bark_roughness': 0.28,
        },
    ]

    # Sky keyframes across s_pos in [0.0, 4.0]:
    # Calibrated with rich ukiyo-e saturation so blossoms, leaves, sun, moon, fireflies
    # and white winter snow pop vividly on real 64x32 RGB LED matrices!
    # (s_pos, zenith_rgb, mid_rgb, horizon_rgb, star_vis, sun_vis, moon_vis, sun_tint)
    _SKY_KEYFRAMES: list[
        tuple[
            float,
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            float,
            float,
            float,
            tuple[float, float, float],
        ]
    ] = [
        # Spring Rose-Gold Dawn -> Hiroshige Prussian-Blue Morning -> Serene Spring Day
        (0.00, (18.0, 26.0, 68.0), (74.0, 46.0, 88.0), (192.0, 102.0, 98.0), 0.16, 0.85, 0.06, (255.0, 212.0, 162.0)),
        (0.28, (14.0, 42.0, 104.0), (42.0, 84.0, 138.0), (146.0, 126.0, 138.0), 0.00, 1.00, 0.00, (255.0, 236.0, 178.0)),
        (0.75, (12.0, 46.0, 116.0), (36.0, 90.0, 146.0), (104.0, 142.0, 162.0), 0.00, 1.00, 0.00, (255.0, 244.0, 192.0)),
        # Summer Deep Cerulean Afternoon -> Warm Golden Hour -> Velvet Indigo Twilight (Fireflies!)
        (1.18, (10.0, 42.0, 112.0), (28.0, 82.0, 142.0), (88.0, 132.0, 158.0), 0.00, 1.00, 0.00, (255.0, 246.0, 188.0)),
        (1.52, (16.0, 34.0, 86.0), (78.0, 56.0, 88.0), (208.0, 112.0, 56.0), 0.12, 0.92, 0.00, (255.0, 202.0, 108.0)),
        (1.78, (6.0, 12.0, 38.0), (24.0, 20.0, 58.0), (86.0, 40.0, 72.0), 0.80, 0.05, 0.84, (192.0, 212.0, 250.0)),
        (1.96, (9.0, 14.0, 42.0), (34.0, 26.0, 62.0), (114.0, 52.0, 64.0), 0.58, 0.18, 0.64, (220.0, 186.0, 168.0)),
        # Fiery Autumn Crisp Morning -> Golden Harvest -> Burnt Amber Sunset
        (2.14, (16.0, 36.0, 82.0), (62.0, 58.0, 92.0), (186.0, 118.0, 68.0), 0.00, 0.96, 0.00, (255.0, 218.0, 132.0)),
        (2.55, (18.0, 22.0, 58.0), (86.0, 38.0, 56.0), (204.0, 86.0, 38.0), 0.16, 0.92, 0.00, (255.0, 174.0, 82.0)),
        (2.88, (9.0, 11.0, 36.0), (42.0, 18.0, 48.0), (114.0, 42.0, 46.0), 0.66, 0.18, 0.58, (218.0, 152.0, 140.0)),
        # Starry Winter Deep Midnight Indigo -> Crisp Silver-Blue Moonlight -> Rose Pre-Dawn
        (3.12, (4.0, 9.0, 28.0), (12.0, 20.0, 50.0), (32.0, 44.0, 80.0), 0.98, 0.00, 1.00, (212.0, 230.0, 255.0)),
        (3.55, (3.0, 7.0, 22.0), (9.0, 17.0, 44.0), (26.0, 42.0, 74.0), 1.00, 0.00, 1.00, (220.0, 236.0, 255.0)),
        (3.86, (8.0, 13.0, 36.0), (24.0, 26.0, 62.0), (74.0, 56.0, 88.0), 0.72, 0.00, 0.78, (222.0, 216.0, 246.0)),
        (4.00, (18.0, 26.0, 68.0), (74.0, 46.0, 88.0), (192.0, 102.0, 98.0), 0.16, 0.85, 0.06, (255.0, 212.0, 162.0)),
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0
        self.__season_duration = 15.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__sx = w / 64.0
        self.__sy = h / 32.0

        tick_sleep = self.get_tick_sleep()
        if tick_sleep and tick_sleep > 0:
            self.__dt = float(tick_sleep)
        else:
            cfg_ts = Config.get('screensavers.configs.bonsai.tick_sleep', 0.033)
            self.__dt = float(cfg_ts) if cfg_ts and float(cfg_ts) > 0 else 0.033

        cfg_sd = Config.get('screensavers.configs.bonsai.season_duration', 15.0)
        self.__season_duration = max(3.0, float(cfg_sd) if cfg_sd is not None else 15.0)
        self.__rebirth_duration = max(2.8, self.__season_duration * 0.36)

        self.__time = 0.0
        self.__tree_count = 0
        self.__species_bag: list[int] = []
        self.__last_species_idx = -1
        self.__last_glaze_idx = -1
        self.__last_sweep_dir = 0
        self.__last_stage = ''

        # Layout vertical anchors calibrated for crisp pixel art at 64x32 and 32x16
        self.__table_y = h - 5 if h >= 28 else (h - 3 if h >= 18 else h - 2)
        self.__horizon_y = self.__table_y

        # Precompute coordinate grids for fast vectorized sky/celestial/cloud/mountain passes
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.__y_frac = np.linspace(0.0, 1.0, max(1, self.__horizon_y), dtype=np.float64)[:, np.newaxis]

        # Build well-spaced twinkling starfield
        self.__stars: list[dict[str, Any]] = []
        self.__build_starfield()
        self.__shooting_star: dict[str, Any] | None = None
        self.__next_shooting_star = random.uniform(5.0, 12.0)

        # Drifting wispy clouds
        self.__clouds: list[dict[str, Any]] = []
        self.__build_clouds()

        # Reusable float canvas buffer & snow grid
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)
        self.__snow_grid = np.zeros((h, w), dtype=np.float64)

        # Dynamic particle pools
        self.__petals: list[dict[str, Any]] = []
        self.__settled_petals: list[dict[str, Any]] = []
        self.__raindrops: list[dict[str, float]] = []
        self.__rain_splashes: list[dict[str, float]] = []
        self.__fireflies: list[dict[str, Any]] = []
        self.__autumn_leaves: list[dict[str, Any]] = []
        self.__leaf_drifts: list[dict[str, Any]] = []
        self.__snowflakes: list[dict[str, float]] = []
        self.__rebirth_sparks: list[dict[str, Any]] = []
        self.__seed: dict[str, float] | None = None
        self.__seed_burst = 0.0

        # Seasonal weather / wind state
        self.__wind_gust = 0.0
        self.__wind_target = 0.0
        self.__wind_timer = 1.5
        self.__rain_intensity = 0.0

        # Tree lifecycle state:
        # 'season' -> s_pos runs [0.0, 4.0); 'rebirth' -> rebirth_t runs [0.0, rebirth_duration)
        self.__mode = 'season'
        self.__s_pos = 0.04  # Early spring so growth finishes right into lush Spring Bloom!
        self.__growth = 0.72
        self.__initial_grow_rate = 0.28 / 2.4  # Reaches 1.0 by ~2.4s (60 warm-up ticks = ~95% grown!)
        self.__rebirth_t = 0.0
        self.__rebirth_dissolve = 0.0
        self.__rebirth_mist = 0.0
        self.__rebirth_new_tree_ready = False

        # Generate the first procedural bonsai!
        self.__generate_new_bonsai(initial=True)

    # ------------------------------------------------------------------
    # STATIC BACKGROUND ASSETS (STARS, CLOUDS, MOUNTAINS)
    # ------------------------------------------------------------------

    def __build_starfield(self):
        w = self.__w
        sky_h = max(4, self.__horizon_y - 3)
        target = max(10, int(w * sky_h / 52))
        min_d2 = 9.0 if w >= 48 else 4.0
        attempts = 0
        while len(self.__stars) < target and attempts < target * 24:
            attempts += 1
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(1, int(sky_h * 0.74)))
            if any((sx - st['x']) ** 2 + (sy - st['y']) ** 2 < min_d2 for st in self.__stars):
                continue
            tint = random.choice([
                (232.0, 242.0, 255.0),
                (255.0, 244.0, 220.0),
                (194.0, 222.0, 255.0),
                (255.0, 226.0, 198.0),
            ])
            self.__stars.append({
                'x': sx,
                'y': sy,
                'color': tint,
                'base_b': random.uniform(0.30, 0.88),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.2, 3.2),
            })

    def __build_clouds(self):
        w = self.__w
        sky_h = max(4, self.__horizon_y)
        n_clouds = 4 if w >= 48 else 2
        for i in range(n_clouds):
            self.__clouds.append({
                'x': (w / n_clouds) * i + random.uniform(0.0, w / n_clouds),
                'y': random.uniform(max(1.5, sky_h * 0.14), max(3.0, sky_h * 0.44)),
                'rx': random.uniform(5.2, 9.5) * self.__sx,
                'ry': random.uniform(1.1, 2.0) * self.__sy,
                'vx': random.uniform(0.45, 1.05) * self.__sx,
                'alpha': random.uniform(0.32, 0.56),
            })

    def __build_mountains(self, sweep_dir: int):
        """Build gentle two-layer distant mountain silhouettes balanced against the bonsai."""
        w, h = self.__w, self.__h
        hy = self.__horizon_y
        self.__far_mtn_mask = np.zeros((h, w), dtype=bool)
        self.__near_mtn_mask = np.zeros((h, w), dtype=bool)
        self.__mtn_haze = np.zeros((h, w), dtype=np.float64)

        # Place a serene iconic distant peak (Fuji-inspired gentle cone) on the open side
        fuji_nx = 0.74 if sweep_dir > 0 else 0.26
        ridge_nx = 0.22 if sweep_dir > 0 else 0.78
        p_off = random.uniform(0.0, 2.0 * math.pi)

        for x in range(w):
            nx = x / max(1.0, float(w - 1))
            # Far majestic silhouette
            fuji_d = abs(nx - fuji_nx) / 0.20
            fuji_cone = max(0.0, 1.0 - fuji_d * 0.88) ** 1.45 if fuji_d < 1.15 else 0.0
            # Subtle flat volcanic caldera summit
            fuji_cone = min(fuji_cone, 0.88) * 0.30
            side_peak = 0.18 * math.exp(-((nx - ridge_nx) / 0.22) ** 2)
            undul = 0.04 * math.sin(nx * 10.5 + p_off)
            far_elev = (0.10 + fuji_cone + side_peak + undul) * hy
            far_top = max(3, min(hy, int(round(hy - far_elev))))
            self.__far_mtn_mask[far_top:hy, x] = True

            # Near rolling misty foothill
            near_elev = (
                0.08
                + 0.11 * math.exp(-((nx - (0.52 + sweep_dir * 0.14)) / 0.28) ** 2)
                + 0.06 * math.exp(-((nx - (0.16 if sweep_dir > 0 else 0.84)) / 0.18) ** 2)
                + 0.025 * math.cos(nx * 13.0 + p_off * 0.7)
            ) * hy
            near_top = max(far_top + 1, min(hy, int(round(hy - near_elev))))
            self.__near_mtn_mask[near_top:hy, x] = True

            for y in range(far_top, hy):
                self.__mtn_haze[y, x] = max(0.0, (y - (hy - 6.0 * self.__sy)) / max(1.0, 6.0 * self.__sy))

    # ------------------------------------------------------------------
    # PROCEDURAL BONSAI GENERATOR (POT, STAGE, GNARLED TREE, PADS)
    # ------------------------------------------------------------------

    def __pick_next_species(self) -> dict[str, Any]:
        if not self.__species_bag:
            indices = list(range(len(self._SPECIES)))
            random.shuffle(indices)
            if indices[0] == self.__last_species_idx and len(indices) > 1:
                indices[0], indices[-1] = indices[-1], indices[0]
            self.__species_bag = indices
        idx = self.__species_bag.pop(0)
        self.__last_species_idx = idx
        return self._SPECIES[idx]

    def __pick_next_glaze(self) -> dict[str, Any]:
        choices = [i for i in range(len(self._POT_GLAZES)) if i != self.__last_glaze_idx]
        idx = random.choice(choices)
        self.__last_glaze_idx = idx
        return self._POT_GLAZES[idx]

    def __generate_new_bonsai(self, initial: bool = False):
        w, h = self.__w, self.__h
        sx = self.__sx
        self.__tree_count += 1

        self.__species = self.__pick_next_species()
        self.__glaze = self.__pick_next_glaze()

        # Alternate or randomize sweep direction so composition stays fresh
        if self.__last_sweep_dir == 0:
            sweep_dir = random.choice([-1, 1])
        else:
            sweep_dir = -self.__last_sweep_dir if random.random() < 0.75 else self.__last_sweep_dir
        self.__last_sweep_dir = sweep_dir

        # Stage style: minimalist wooden tokonoma stand (~62%) or misty mossy cliff (~38%)
        if initial:
            stage = 'tokonoma' if random.random() < 0.72 else 'cliff'
        else:
            if self.__last_stage == 'cliff':
                stage = 'tokonoma' if random.random() < 0.75 else 'cliff'
            else:
                stage = 'cliff' if random.random() < 0.48 else 'tokonoma'
        self.__stage = stage
        self.__last_stage = stage

        self.__build_mountains(sweep_dir)

        # Pot & stage geometry (rule of thirds off-center placement!)
        pot_cx = int(round(w * (0.31 if sweep_dir > 0 else 0.69)))
        self.__pot_cx = pot_cx
        self.__sweep_dir = sweep_dir

        table_y = self.__table_y
        if h >= 28:
            pot_h = 4       # body rows: table_y-4 .. table_y-1, feet at table_y
            pot_hw = random.choice([7, 8])
        elif h >= 18:
            pot_h = 3
            pot_hw = max(4, int(round(7 * sx)))
        else:
            pot_h = 2
            pot_hw = max(3, int(round(4.0)))
        self.__pot_h = pot_h
        self.__pot_hw = pot_hw
        self.__pot_rim_y = table_y - pot_h
        self.__soil_y = self.__pot_rim_y

        # Cliff geometry (if cliff stage): extends from pot's side across ~62% of screen
        cliff_edge_x = int(round(w * (0.62 if sweep_dir > 0 else 0.38)))
        self.__cliff_edge_x = cliff_edge_x
        self.__build_stage_and_pot_masks()

        # Generate gnarled trunk + recursive branches + foliage pads
        self.__build_procedural_tree()

        # Reset surface accumulations & seasonal particles cleanly
        self.__snow_grid[:] = 0.0
        self.__petals = []
        self.__settled_petals = []
        self.__autumn_leaves = []
        self.__leaf_drifts = []
        self.__snowflakes = []
        self.__raindrops = []
        self.__rain_splashes = []
        self.__build_fireflies()

        # Pre-seed a few graceful spring petals on the initial tree so warm-up looks alive immediately
        if initial:
            for _ in range(7 if w >= 48 else 3):
                self.__spawn_petal(pre_scatter=True)

        # Subtle woodgrain noise for tokonoma table
        rng_g = random.Random(self.__tree_count * 919 + 17)
        self.__wood_grain = np.array(
            [[rng_g.uniform(-7.0, 7.0) for _ in range(w)] for _ in range(max(1, h - table_y))],
            dtype=np.float64,
        )

    def __build_stage_and_pot_masks(self):
        """Precompute pixel geometry for the stage (tokonoma or cliff), ceramic pot, moss, and resting surfaces."""
        w, h = self.__w, self.__h
        ty = self.__table_y
        pcx = self.__pot_cx
        ph = self.__pot_h
        phw = self.__pot_hw
        rim_y = self.__pot_rim_y

        # 1. Stage top surface height per column x (None-equivalent = h+2 if open cliff abyss)
        self.__stage_top_y = np.full(w, h + 4, dtype=np.int32)
        self.__cliff_mask = np.zeros((h, w), dtype=bool)
        self.__cliff_moss_mask = np.zeros((h, w), dtype=bool)
        self.__cliff_strata = np.zeros((h, w), dtype=np.float64)

        if self.__stage == 'tokonoma':
            self.__stage_top_y[:] = ty
        else:
            # Craggy mossy cliff jutting from the pot's side
            edge_x = self.__cliff_edge_x
            rng = random.Random(self.__tree_count * 419 + 7)
            for x in range(w):
                if self.__sweep_dir > 0:
                    dist_from_edge = edge_x - x
                else:
                    dist_from_edge = x - edge_x
                if dist_from_edge < -3:
                    continue
                if dist_from_edge >= 3:
                    top_y = ty
                elif dist_from_edge >= 0:
                    # Slight natural shoulder rounding at cliff edge
                    top_y = min(h - 1, ty + (1 if dist_from_edge == 0 else 0))
                else:
                    # Steep rocky face plunging into mist
                    top_y = min(h, ty + 1 + (-dist_from_edge) * 2)
                if top_y < h:
                    self.__stage_top_y[x] = top_y
                    for y in range(top_y, h):
                        # Slight undercut overhang near cliff lip
                        if dist_from_edge < 2 and y > ty + 1 and (dist_from_edge + (y - ty) * 0.45) < 0.0:
                            continue
                        self.__cliff_mask[y, x] = True
                        self.__cliff_strata[y, x] = rng.uniform(0.0, 1.0)
                    # Velvety moss capping cliff rock (outside pot footprint)
                    if abs(x - pcx) > phw - 1 and dist_from_edge >= 0:
                        self.__cliff_moss_mask[top_y, x] = True
                        if top_y + 1 < h and rng.random() < 0.45:
                            self.__cliff_moss_mask[top_y + 1, x] = True

        # 2. Handcrafted ceramic bonsai pot pixels: (x, y, role)
        # Roles: 'rim', 'under_rim', 'belly', 'foot', 'soil', 'moss', 'rock'
        self.__pot_pixels: list[tuple[int, int, str, float]] = []
        self.__pot_mask = np.zeros((h, w), dtype=bool)
        self.__pot_top_y = np.full(w, h + 4, dtype=np.int32)

        for row_i in range(ph):
            y = rim_y + row_i
            if y < 0 or y >= h:
                continue
            if row_i == 0:
                hw = phw
                role = 'rim'
            elif row_i == 1 and ph >= 4:
                hw = max(2, phw - 1)
                role = 'under_rim'
            elif row_i == ph - 1:
                hw = max(2, phw - (2 if ph >= 4 else 1))
                role = 'belly'
            else:
                hw = max(2, phw - 1)
                role = 'belly'

            for x in range(max(0, pcx - hw), min(w, pcx + hw + 1)):
                u = (x - pcx) / max(1.0, float(hw))  # -1..+1 across pot face
                self.__pot_pixels.append((x, y, role, u))
                self.__pot_mask[y, x] = True
                if y < self.__pot_top_y[x]:
                    self.__pot_top_y[x] = y

        # Ceramic pot feet resting on table_y
        if 0 <= ty < h:
            foot_off = max(2, phw - 3)
            foot_w = 2 if phw >= 6 else 1
            for side in (-1, 1):
                fx0 = pcx + side * foot_off - (1 if side > 0 and foot_w == 2 else 0)
                for dx in range(foot_w):
                    fx = fx0 + dx
                    if 0 <= fx < w:
                        self.__pot_pixels.append((fx, ty, 'foot', side * 0.6))
                        self.__pot_mask[ty, fx] = True

        # Lush domed moss mound & tiny suiseki viewing stone crowning the pot rim
        moss_hw = max(2, phw - 2)
        self.__moss_pixels: list[tuple[int, int, float, float]] = []
        rng_m = random.Random(self.__tree_count * 733 + 11)
        for x in range(max(0, pcx - moss_hw), min(w, pcx + moss_hw + 1)):
            frac = abs(x - pcx) / max(1.0, float(moss_hw))
            dome_h = 1 if (frac < 0.72 and h >= 24) else 0
            for dy in range(dome_h + 1):
                my = rim_y - dy
                if 0 <= my < h:
                    # Slight crown shading
                    shade = (1.0 - frac * 0.45) * (1.0 if dy == dome_h else 0.55)
                    self.__moss_pixels.append((x, my, shade, rng_m.uniform(-0.12, 0.12)))
                    if my < self.__pot_top_y[x]:
                        self.__pot_top_y[x] = my

        # Tiny zen viewing rock nestled on the open side of the moss
        rock_x = pcx + self.__sweep_dir * max(2, moss_hw - 2)
        rock_y = max(0, rim_y - 1)
        self.__zen_rock: list[tuple[int, int, float]] = []
        if 1 <= rock_x < w - 1 and h >= 24:
            self.__zen_rock.append((rock_x, rock_y, 1.0))
            if 0 <= rock_x + self.__sweep_dir < w:
                self.__zen_rock.append((rock_x + self.__sweep_dir, rock_y, 0.65))

    def __build_procedural_tree(self):
        """Generate a unique gnarled bonsai skeleton + sculpted cloud foliage pads."""
        w, h = self.__w, self.__h
        sx, sy = self.__sx, self.__sy
        sd = self.__sweep_dir
        pcx = self.__pot_cx
        soil_y = float(self.__soil_y)
        sp = self.__species

        # Root base anchored slightly off pot center for authentic bonsai tension
        root_x = float(pcx) - sd * random.uniform(0.4, 1.8) * sx
        root_y = soil_y - (0.6 if h >= 24 else 0.1)

        # Pick bonsai artistic style
        if sp['id'] == 'pine':
            style = random.choice(['fukinagashi', 'shakan', 'moyogi'])
        elif sp['id'] == 'willow':
            style = random.choice(['moyogi', 'shakan'])
        else:
            style = random.choice(['moyogi', 'shakan', 'fukinagashi', 'semi_cascade'])

        # Trunk vertical reach (leaves generous sky above & clean margin on sides)
        apex_y = max(3.5 * sy, h * random.uniform(0.17, 0.25))
        trunk_h = max(5.0, root_y - apex_y)

        # Control points for gnarled S-curved trunk
        if style == 'moyogi':
            # Classic dramatic S-curve: bends back first, then arches proudly in sweep_dir
            p0 = (root_x, root_y)
            p1 = (root_x - sd * random.uniform(4.0, 7.5) * sx, root_y - trunk_h * random.uniform(0.28, 0.38))
            p2 = (root_x + sd * random.uniform(7.5, 13.0) * sx, root_y - trunk_h * random.uniform(0.62, 0.76))
            p3 = (root_x + sd * random.uniform(5.0, 10.0) * sx, apex_y)
        elif style == 'shakan':
            # Graceful wind-slanted trunk sweeping across the frame
            p0 = (root_x, root_y)
            p1 = (root_x + sd * random.uniform(2.0, 5.5) * sx, root_y - trunk_h * 0.34)
            p2 = (root_x + sd * random.uniform(9.5, 15.0) * sx, root_y - trunk_h * 0.68)
            p3 = (root_x + sd * random.uniform(11.0, 17.0) * sx, apex_y + 1.0 * sy)
        elif style == 'fukinagashi':
            # Bold ancient windswept arch
            p0 = (root_x, root_y)
            p1 = (root_x - sd * random.uniform(2.0, 4.5) * sx, root_y - trunk_h * 0.42)
            p2 = (root_x + sd * random.uniform(10.0, 16.5) * sx, root_y - trunk_h * 0.85)
            p3 = (root_x + sd * random.uniform(14.5, 20.5) * sx, apex_y + 1.8 * sy)
        else:
            # Semi-cascade: dramatic lower arch with graceful ascending crown
            p0 = (root_x, root_y)
            p1 = (root_x + sd * random.uniform(3.5, 7.0) * sx, root_y - trunk_h * 0.36)
            p2 = (root_x - sd * random.uniform(1.5, 4.5) * sx, root_y - trunk_h * 0.72)
            p3 = (root_x + sd * random.uniform(6.0, 11.5) * sx, apex_y + 0.6 * sy)

        # Clamp all trunk control points safely inside frame
        def _clamp_pt(pt: tuple[float, float], min_y: float = 3.0) -> tuple[float, float]:
            return (
                max(3.5 * sx, min(w - 1.0 - 3.5 * sx, pt[0])),
                max(min_y * sy, min(soil_y, pt[1])),
            )

        p1 = _clamp_pt(p1, 4.0)
        p2 = _clamp_pt(p2, 3.5)
        p3 = _clamp_pt(p3, 3.5)

        gnarl_phase = random.uniform(0.0, 2.0 * math.pi)
        gnarl_amp = random.uniform(0.6, 1.35) * sx

        def _trunk_pt(t: float) -> tuple[float, float]:
            bx, by = _cubic_bezier(p0, p1, p2, p3, t)
            # Subtle organic gnarl knots along mid-trunk (zero at root & apex)
            env = math.sin(t * math.pi)
            bx += math.sin(t * 9.5 + gnarl_phase) * gnarl_amp * env
            return bx, by

        # Rasterize branches into a pixel dictionary keyed by (ix, iy) keeping finest/earliest wood pixel
        # Value: [grow_t, shade_norm, is_core, thickness_rank]
        wood_map: dict[tuple[int, int], tuple[float, float, float]] = {}

        def _stamp_wood_segment(
            pts: list[tuple[float, float]],
            r_start: float,
            r_end: float,
            g_start: float,
            g_end: float,
        ):
            n = len(pts)
            if n < 2:
                return
            for i in range(n - 1):
                x0, y0 = pts[i]
                x1, y1 = pts[i + 1]
                seg_len = math.hypot(x1 - x0, y1 - y0)
                steps = max(1, int(math.ceil(seg_len * 2.5)))
                for s in range(steps + 1):
                    frac_seg = s / float(steps)
                    u = (i + frac_seg) / float(n - 1)
                    px = x0 + (x1 - x0) * frac_seg
                    py = y0 + (y1 - y0) * frac_seg
                    rad = r_start + (r_end - r_start) * u
                    gt = g_start + (g_end - g_start) * u

                    # Tangent normal for 3D cylindrical bark shading
                    tx = x1 - x0
                    ty = y1 - y0
                    tlen = max(1e-4, math.hypot(tx, ty))
                    nx = -ty / tlen
                    ny = tx / tlen

                    if rad <= 0.62:
                        ix = int(round(px))
                        iy = int(round(py))
                        if 0 <= ix < w and 0 <= iy < h:
                            # Crisp 1px twig
                            shade = 0.52 + 0.16 * max(-1.0, min(1.0, -ny))
                            key = (ix, iy)
                            prev = wood_map.get(key)
                            if prev is None or gt < prev[0]:
                                wood_map[key] = (gt, shade, rad)
                    else:
                        ir = int(math.ceil(rad + 0.4))
                        cx_i = int(round(px))
                        cy_i = int(round(py))
                        for oy in range(-ir, ir + 1):
                            iy = cy_i + oy
                            if iy < 0 or iy >= h:
                                continue
                            for ox in range(-ir, ir + 1):
                                ix = cx_i + ox
                                if ix < 0 or ix >= w:
                                    continue
                                dx = ix - px
                                dy = iy - py
                                d = math.hypot(dx, dy)
                                if d <= rad + 0.18:
                                    # Outer bark edge grows slightly after the core (natural thickening!)
                                    radial_delay = (d / max(0.5, rad)) * 0.12
                                    pix_gt = min(0.99, gt + radial_delay)
                                    # Cylindrical bark lighting: brighter on upper-left / sun-facing rim
                                    dot = (dx * (-0.55) + dy * (-0.75)) / max(0.6, rad)
                                    side_dot = (dx * nx + dy * ny) / max(0.6, rad)
                                    shade = max(0.05, min(1.0, 0.50 + dot * 0.38 + side_dot * 0.12))
                                    key = (ix, iy)
                                    prev = wood_map.get(key)
                                    if prev is None or pix_gt < prev[0] - 0.02 or (abs(pix_gt - prev[0]) <= 0.02 and rad > prev[2]):
                                        wood_map[key] = (pix_gt, shade, rad)

        # 1. Sample & stamp main trunk
        trunk_samples = [_trunk_pt(i / 28.0) for i in range(29)]
        r_base = max(0.85, 1.85 * min(sx, sy))
        r_apex = max(0.42, 0.52 * min(sx, sy))
        _stamp_wood_segment(trunk_samples, r_base, r_apex, 0.0, 0.48)

        # 2. Flared nebari surface roots gripping the mossy soil mound!
        for r_side in (-1.0, 1.0):
            root_len = random.uniform(2.2, 3.6) * sx
            r_pts = [
                (root_x, root_y - 0.8 * sy),
                (root_x + r_side * root_len * 0.55, root_y - 0.1 * sy),
                (root_x + r_side * root_len, root_y + 0.55 * sy),
            ]
            _stamp_wood_segment(r_pts, max(0.65, 1.05 * min(sx, sy)), 0.42, 0.02, 0.16)

        # 3. Primary boughs & recursive twigs + foliage cloud pad anchors!
        # Each pad anchor: dict with (cx, cy, rx, ry, grow_t, pad_idx, is_crown)
        pad_anchors: list[dict[str, Any]] = []

        # Define artistic primary bough blueprints with crisp vertical negative space (ma):
        # (attach_t, dir_sign, reach_x_range, rise_y_range, droop_mid, pad_rx_scale, is_hero)
        if style == 'semi_cascade':
            bough_specs = [
                (0.28, +sd, (19.0, 25.0), (-2.6, +0.4), +2.2, 1.10, True),   # Sweeping low semi-cascade hero limb
                (0.45, -sd, (8.5, 13.0), (+1.0, +3.4), -0.4, 0.88, False),   # Counter-balance bough
                (0.65, +sd, (13.0, 18.0), (+2.2, +4.4), -0.5, 0.94, False),  # Upper sweeping bough (clean sky gap!)
                (0.78, -sd, (6.5, 10.2), (+1.8, +3.8), -0.4, 0.78, False),   # High counter twig
            ]
        elif style == 'fukinagashi':
            bough_specs = [
                (0.30, +sd, (18.5, 24.5), (-0.8, +1.6), +1.0, 1.06, True),   # Low wind-driven hero bough
                (0.54, +sd, (13.5, 18.5), (+2.0, +4.4), -0.3, 0.92, False),  # Mid wind-swept tier
                (0.48, -sd, (6.5, 10.5), (+1.2, +3.4), -0.4, 0.80, False),   # Stabilizing back bough
                (0.76, +sd, (10.0, 14.5), (+2.0, +4.2), -0.3, 0.86, False),  # Upper wind-swept tier
            ]
        else:
            bough_specs = [
                (0.30, +sd, (17.5, 23.5), (-0.6, +1.8), +1.2, 1.08, True),   # Low horizontal sweeping hero bough
                (0.46, -sd, (9.0, 13.5), (+1.2, +3.8), +0.4, 0.90, False),   # Counter-balance bough
                (0.66, +sd, (13.0, 18.5), (+2.2, +4.6), +0.2, 0.94, False),  # Upper sweeping bough (distinct tier!)
                (0.78, -sd, (6.5, 10.4), (+1.6, +3.8), -0.2, 0.78, False),   # High counter-bough
            ]

        def _grow_branch_recursive(
            start: tuple[float, float],
            end: tuple[float, float],
            mid_bend_y: float,
            r0: float,
            r1: float,
            g0: float,
            g1: float,
            depth: int,
            dir_sign: int,
            pad_scale: float,
        ):
            # Clamp target gracefully within viewport
            margin_x = 4.2 * sx
            margin_top = 3.2 * sy
            max_y = soil_y - 2.6 * sy
            ex = max(margin_x, min(w - 1.0 - margin_x, end[0]))
            ey = max(margin_top, min(max_y, end[1]))
            mid_x = (start[0] + ex) * 0.5 + dir_sign * random.uniform(-1.0, 1.5) * sx
            mid_y = max(margin_top, min(max_y, (start[1] + ey) * 0.5 + mid_bend_y))

            pts = [_quad_bezier(start, (mid_x, mid_y), (ex, ey), k / 12.0) for k in range(13)]
            _stamp_wood_segment(pts, r0, r1, g0, g1)

            if depth == 1:
                # Fork 2 secondary sub-twigs from mid & outer section of this primary bough!
                sub_specs = [
                    (0.56, random.uniform(-0.15, 0.35), random.uniform(-3.0, -1.6) * sy, 0.65),
                    (0.82, random.uniform(0.25, 0.65), random.uniform(-2.6, -1.0) * sy, 0.58),
                ]
                for frac_u, ext_x_frac, dy_lift, ps in sub_specs:
                    sp0 = _quad_bezier(start, (mid_x, mid_y), (ex, ey), frac_u)
                    span_x = (ex - start[0]) * ext_x_frac + dir_sign * random.uniform(2.0, 4.2) * sx
                    sp1 = (sp0[0] + span_x, sp0[1] + dy_lift)
                    _grow_branch_recursive(
                        sp0, sp1,
                        random.uniform(-0.8, 0.6) * sy,
                        max(0.45, r0 * 0.62), 0.38,
                        g0 + (g1 - g0) * frac_u,
                        min(0.95, g1 + 0.14),
                        depth=2,
                        dir_sign=dir_sign,
                        pad_scale=pad_scale * ps,
                    )

                # Primary outer cloud pad anchored cleanly over the bough tip!
                pad_anchors.append({
                    'cx': ex,
                    'cy': ey - random.uniform(0.8, 1.5) * sy,
                    'rx': random.uniform(4.8, 6.4) * pad_scale * sx,
                    'ry': random.uniform(2.4, 3.2) * pad_scale * sp['pad_flatness'] * 2.0 * sy,
                    'grow_t': min(0.96, g1 + 0.04),
                    'is_crown': False,
                })
            elif depth == 2:
                # Small companion foliage tuft & optional fine tertiary twig
                if random.random() < 0.72:
                    t_end = (
                        ex + dir_sign * random.uniform(1.6, 3.2) * sx,
                        ey - random.uniform(0.8, 2.0) * sy,
                    )
                    _grow_branch_recursive(
                        (ex, ey), t_end, -0.3 * sy,
                        0.42, 0.32, g1, min(0.98, g1 + 0.08),
                        depth=3, dir_sign=dir_sign, pad_scale=pad_scale * 0.72,
                    )
                pad_anchors.append({
                    'cx': ex,
                    'cy': ey - random.uniform(0.5, 1.1) * sy,
                    'rx': random.uniform(3.4, 4.8) * pad_scale * sx,
                    'ry': random.uniform(1.8, 2.5) * pad_scale * sp['pad_flatness'] * 2.0 * sy,
                    'grow_t': min(0.97, g1 + 0.04),
                    'is_crown': False,
                })

        for attach_t, d_sign, reach_rng, rise_rng, droop, p_scale, is_hero in bough_specs:
            t_act = max(0.24, min(0.92, attach_t + random.uniform(-0.04, 0.04)))
            bx, by = _trunk_pt(t_act)
            reach = random.uniform(reach_rng[0], reach_rng[1]) * sx
            rise = random.uniform(rise_rng[0], rise_rng[1]) * sy
            end_pt = (bx + d_sign * reach, by - rise)
            r_bough = max(0.52, (1.05 if is_hero else 0.78) * min(sx, sy))
            g0 = t_act * 0.48
            g1 = min(0.82, g0 + (0.34 if is_hero else 0.28))
            _grow_branch_recursive(
                (bx, by), end_pt, droop * sy,
                r_bough, 0.45, g0, g1,
                depth=1, dir_sign=d_sign, pad_scale=p_scale,
            )

        # 4. Apical crown twigs & sculpted crown cloud pad!
        crown_x, crown_y = _trunk_pt(1.0)
        for c_dir in (-1, 1):
            c_end = (
                crown_x + c_dir * random.uniform(3.6, 6.2) * sx,
                crown_y - random.uniform(0.8, 2.2) * sy,
            )
            _grow_branch_recursive(
                (crown_x, crown_y), c_end, -0.5 * sy,
                max(0.45, 0.62 * min(sx, sy)), 0.36,
                0.46, 0.78, depth=2, dir_sign=c_dir, pad_scale=0.82,
            )
        pad_anchors.append({
            'cx': crown_x + sd * random.uniform(0.5, 2.5) * sx,
            'cy': crown_y - random.uniform(1.0, 1.8) * sy,
            'rx': random.uniform(5.2, 6.8) * sx,
            'ry': random.uniform(2.4, 3.2) * sp['pad_flatness'] * 2.0 * sy,
            'grow_t': 0.80,
            'is_crown': True,
        })

        # Store finalized wood pixels as compact parallel numpy arrays for ultra-fast rendering!
        rng_bark = random.Random(self.__tree_count * 1237 + 5)
        n_wood = len(wood_map)
        self.__wood_x = np.empty(n_wood, dtype=np.int32)
        self.__wood_y = np.empty(n_wood, dtype=np.int32)
        self.__wood_grow = np.empty(n_wood, dtype=np.float64)
        self.__wood_shade = np.empty(n_wood, dtype=np.float64)
        self.__wood_tex = np.empty(n_wood, dtype=np.float64)
        self.__wood_mask = np.zeros((h, w), dtype=bool)

        for i, ((ix, iy), (gt, shade, _rad)) in enumerate(wood_map.items()):
            self.__wood_x[i] = ix
            self.__wood_y[i] = iy
            self.__wood_grow[i] = gt
            self.__wood_shade[i] = shade
            self.__wood_tex[i] = rng_bark.uniform(-sp['bark_roughness'], sp['bark_roughness'])
            self.__wood_mask[iy, ix] = True

        # 5. Populate sculpted bonsai foliage cloud pads as dense organic pixel clusters!
        # Use a pixel map so overlapping sub-pads merge seamlessly while preserving crisp 3D pad shading!
        leaf_map: dict[tuple[int, int], tuple[float, float, float, float, float, int, float]] = {}
        # Value: (grow_t, shade_h, bloom_t, autumn_t, drop_t, pal_idx, val_jitter)
        n_aut_pal = len(sp['autumn_pal'])
        rng_l = random.Random(self.__tree_count * 5003 + 29)

        self.__pad_centers: list[tuple[float, float, float, float]] = []
        for p_idx, pad in enumerate(pad_anchors):
            cx = max(2.5, min(w - 3.5, pad['cx']))
            cy = max(2.0, min(soil_y - 3.0, pad['cy']))
            rx = max(1.8, pad['rx'])
            ry = max(1.2, pad['ry'])
            p_gt = pad['grow_t']
            self.__pad_centers.append((cx, cy, rx, ry))

            # Per-pad phase for organic scalloped edge ripples
            sc_p1 = rng_l.uniform(0.0, 2.0 * math.pi)
            sc_p2 = rng_l.uniform(0.0, 2.0 * math.pi)
            # Stagger autumn transition slightly per pad so colors sweep organically across the tree!
            pad_aut_bias = (cx / max(1.0, float(w))) * 0.22 + (1.0 - cy / max(1.0, float(h))) * 0.16

            ix0 = max(1, int(math.floor(cx - rx - 1.0)))
            ix1 = min(w - 2, int(math.ceil(cx + rx + 1.0)))
            iy0 = max(1, int(math.floor(cy - ry - 1.0)))
            iy1 = min(int(soil_y) - 2, int(math.ceil(cy + ry * 0.72)))

            for iy in range(iy0, iy1 + 1):
                for ix in range(ix0, ix1 + 1):
                    dx = (ix - cx) / rx
                    # Bonsai cloud pads are flatter on the underside, plump & domed on top!
                    dy_raw = (iy - cy) / ry
                    dy = dy_raw * (1.42 if dy_raw > 0.0 else 1.0)
                    dist = math.hypot(dx, dy)
                    ang = math.atan2(dy, dx)
                    scallop = 1.0 + 0.14 * math.sin(ang * 3.0 + sc_p1) + 0.09 * math.cos(ang * 5.0 + sc_p2)
                    if dist > scallop:
                        continue
                    # Airy lacy pixel holes on extreme fringe (never a hard geometric ellipse!)
                    if dist > scallop * 0.86 and rng_l.random() < 0.28:
                        continue

                    # 3D volumetric pad shading: 0.0 deep shaded underside -> 1.0 sunlit crown rim
                    shade_h = max(0.0, min(1.0, 0.56 - dy_raw * 0.44 - dx * 0.14 * sd + rng_l.uniform(-0.08, 0.08)))
                    # Leaves emerge slightly after their branch tip finishes growing
                    leaf_gt = min(0.995, p_gt + dist * 0.06 + rng_l.uniform(0.0, 0.035))
                    bloom_t = max(0.0, min(1.0, (1.0 - shade_h) * 0.42 + rng_l.uniform(0.0, 0.58)))
                    aut_t = max(0.02, min(0.96, pad_aut_bias + (1.0 - shade_h) * 0.22 + rng_l.uniform(0.0, 0.46)))
                    drop_t = max(0.05, min(0.98, 0.12 + pad_aut_bias * 0.65 + rng_l.uniform(0.0, 0.72)))
                    pal_idx = (p_idx + rng_l.randint(0, n_aut_pal - 1)) % n_aut_pal
                    vj = rng_l.uniform(-0.10, 0.10)

                    key = (ix, iy)
                    prev = leaf_map.get(key)
                    if prev is None or shade_h > prev[1]:
                        leaf_map[key] = (leaf_gt, shade_h, bloom_t, aut_t, drop_t, pal_idx, vj)

        # Ensure gnarled trunk interior peeks cleanly through lower undersides where appropriate
        # (Keep bark visible on thick lower trunk pixels that lie near the underside of a pad!)
        n_leaves = len(leaf_map)
        self.__leaf_x = np.empty(n_leaves, dtype=np.int32)
        self.__leaf_y = np.empty(n_leaves, dtype=np.int32)
        self.__leaf_grow = np.empty(n_leaves, dtype=np.float64)
        self.__leaf_shade = np.empty(n_leaves, dtype=np.float64)
        self.__leaf_bloom = np.empty(n_leaves, dtype=np.float64)
        self.__leaf_autumn = np.empty(n_leaves, dtype=np.float64)
        self.__leaf_drop = np.empty(n_leaves, dtype=np.float64)
        self.__leaf_pal = np.empty(n_leaves, dtype=np.int32)
        self.__leaf_jitter = np.empty(n_leaves, dtype=np.float64)
        self.__leaf_is_accent = np.zeros(n_leaves, dtype=bool)
        self.__leaf_dropped = np.zeros(n_leaves, dtype=bool)
        self.__leaf_sway_phase = np.empty(n_leaves, dtype=np.float64)
        self.__leaf_mask = np.zeros((h, w), dtype=bool)

        for i, ((ix, iy), (gt, sh, bt, at, dt_val, pidx, vj)) in enumerate(leaf_map.items()):
            self.__leaf_x[i] = ix
            self.__leaf_y[i] = iy
            self.__leaf_grow[i] = gt
            self.__leaf_shade[i] = sh
            self.__leaf_bloom[i] = bt
            self.__leaf_autumn[i] = at
            self.__leaf_drop[i] = dt_val
            self.__leaf_pal[i] = pidx
            self.__leaf_jitter[i] = vj
            self.__leaf_is_accent[i] = (sh > 0.72 and rng_l.random() < 0.16)
            self.__leaf_sway_phase[i] = ix * 0.24 + iy * 0.17 + rng_l.uniform(0.0, 1.5)
            self.__leaf_mask[iy, ix] = True

        # 6. Special hanging elements (Weeping Willow fronds, Wisteria racemes, Black Pine cones!)
        self.__hanging_fronds: list[dict[str, Any]] = []
        self.__pine_cones: list[dict[str, Any]] = []

        if sp['hanging'] == 'willow':
            # Graceful weeping curtain tendrils hanging from beneath every canopy pad!
            used_x: set[int] = set()
            for cx, cy, rx, ry in self.__pad_centers:
                count = max(2, int(round(rx * 0.85)))
                for k in range(count):
                    fx = cx - rx * 0.75 + (1.5 * rx * k / max(1, count - 1)) + rng_l.uniform(-0.4, 0.4)
                    if int(round(fx)) in used_x:
                        fx += 1.0
                    used_x.add(int(round(fx)))
                    if fx < 2.0 or fx > w - 3.0:
                        continue
                    max_drop = max(2.0, (soil_y - 2.0) - (cy + ry * 0.35))
                    length = min(max_drop, rng_l.uniform(4.0, 8.2) * sy)
                    if length >= 2.2:
                        self.__hanging_fronds.append({
                            'x': fx,
                            'y': cy + ry * 0.28,
                            'len': length,
                            'phase': fx * 0.22 + rng_l.uniform(0.0, 1.2),
                            'autumn_t': rng_l.uniform(0.15, 0.72),
                            'drop_t': rng_l.uniform(0.45, 0.94),
                            'grow_t': rng_l.uniform(0.84, 0.96),
                        })
        elif sp['hanging'] == 'wisteria':
            # Cascading lavender-violet flower racemes draping gracefully below canopy pads!
            used_x_w: set[int] = set()
            for cx, cy, rx, ry in self.__pad_centers:
                count = max(2, int(round(rx * 0.65)))
                for k in range(count):
                    fx = cx - rx * 0.72 + (1.44 * rx * k / max(1, count - 1)) + rng_l.uniform(-0.3, 0.3)
                    ix_k = int(round(fx))
                    if ix_k in used_x_w or abs(fx - root_x) < 1.5:
                        continue
                    used_x_w.add(ix_k)
                    if fx < 2.0 or fx > w - 3.0:
                        continue
                    max_drop = max(2.0, (soil_y - 2.5) - (cy + ry * 0.25))
                    length = min(max_drop, rng_l.uniform(3.2, 6.2) * sy)
                    if length >= 2.0:
                        self.__hanging_fronds.append({
                            'x': fx,
                            'y': cy + ry * 0.20,
                            'len': length,
                            'phase': fx * 0.28 + rng_l.uniform(0.0, 1.5),
                            'autumn_t': rng_l.uniform(0.12, 0.60),
                            'drop_t': rng_l.uniform(0.28, 0.80),
                            'grow_t': rng_l.uniform(0.84, 0.96),
                        })
        elif sp['hanging'] == 'cones':
            # Tiny golden pinecones nestled under the pine needle pads
            for cx, cy, rx, ry in self.__pad_centers:
                for _ in range(2 if w >= 48 else 1):
                    px = int(round(cx + rng_l.uniform(-rx * 0.55, rx * 0.55)))
                    py = int(round(cy + ry * 0.42 + rng_l.uniform(0.0, 0.7)))
                    if 1 <= px < w - 1 and 2 <= py < int(soil_y) - 1:
                        self.__pine_cones.append({
                            'x': px,
                            'y': py,
                            'grow_t': rng_l.uniform(0.88, 0.97),
                        })

        # 7. Precompute winter snow-catching surface pixels (bare branches, pine pads, pot rim, stage!)
        self.__build_snow_surface_map()

    def __build_snow_surface_map(self):
        """Identify every pixel directly atop a branch, pine pad, pot rim, or stage where snow settles."""
        w, h = self.__w, self.__h
        solid = np.zeros((h, w), dtype=bool)
        # Bare gnarled branches always catch snow
        solid |= self.__wood_mask
        # Evergreen pine keeps its dense needle pads, so snow pillows form right atop them!
        if self.__species['evergreen']:
            solid |= self.__leaf_mask
        # Ceramic pot & mossy soil
        solid |= self.__pot_mask
        for mx, my, _, _ in self.__moss_pixels:
            solid[my, mx] = True
        # Stage top surface (wooden tokonoma table or mossy cliff)
        for x in range(w):
            sy_top = int(self.__stage_top_y[x])
            if 0 <= sy_top < h:
                solid[sy_top:, x] = True

        # A pixel (x, y) is a snow resting pixel if it is air (not solid) AND directly above solid!
        # Plus allow a thin cap on horizontal limb/ledge tops
        snow_surface = np.zeros((h, w), dtype=bool)
        snow_surface[:-1, :] = (~solid[:-1, :]) & solid[1:, :]
        # Keep top border pixel clear so frame edge looks neat
        snow_surface[0, :] = False
        self.__snow_surface_mask = snow_surface
        # Precomputed coordinate list of snow-catching cells for gentle ambient snow settling
        ys, xs = np.where(snow_surface)
        self.__snow_cells_y = ys
        self.__snow_cells_x = xs
        # Distinguish branch/canopy snow vs ground/table snow so branch caps stay crisp and luminous
        self.__snow_is_tree = np.zeros((h, w), dtype=bool)
        tree_solid = self.__wood_mask | (self.__leaf_mask if self.__species['evergreen'] else np.zeros((h, w), dtype=bool))
        self.__snow_is_tree[:-1, :] = (~solid[:-1, :]) & tree_solid[1:, :]

    def __build_fireflies(self):
        w = self.__w
        n_ff = 9 if w >= 48 else 4
        self.__fireflies = []
        for i in range(n_ff):
            if i < n_ff // 2 and self.__pad_centers:
                # Canopy dancers weaving around boughs
                cx, cy, rx, ry = random.choice(self.__pad_centers)
                ax, ay = cx, cy + ry * 0.8
            else:
                # Open-air twilight dancers hovering gracefully over the pot, moss & dark valley!
                ax = float(self.__pot_cx) + self.__sweep_dir * random.uniform(4.0, 24.0) * self.__sx
                ax = max(3.0, min(w - 4.0, ax))
                ay = float(self.__table_y) - random.uniform(3.0, 9.5) * self.__sy
                rx, ry = 5.0 * self.__sx, 2.5 * self.__sy
            self.__fireflies.append({
                'x': max(2.0, min(w - 3.0, ax + random.uniform(-rx, rx))),
                'y': max(3.0, min(self.__table_y - 1.5, ay + random.uniform(-ry, ry))),
                'vx': random.uniform(-2.2, 2.2),
                'vy': random.uniform(-1.2, 1.2),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(2.2, 3.8),
                'anchor_x': ax,
                'anchor_y': ay,
            })

    # ------------------------------------------------------------------
    # SIMULATION TICK
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        # Advance seasonal clock or rebirth sequence
        if self.__mode == 'season':
            if self.__growth < 1.0:
                self.__growth = min(1.0, self.__growth + self.__initial_grow_rate * dt)
            self.__s_pos += dt / self.__season_duration
            if self.__s_pos >= 4.0:
                self.__s_pos = 4.0
                self.__mode = 'rebirth'
                self.__rebirth_t = 0.0
                self.__rebirth_dissolve = 0.0
                self.__rebirth_new_tree_ready = False
                self.__seed = None
                self.__seed_burst = 0.0
                self.__spawn_rebirth_sparks()
        else:
            self.__update_rebirth(dt)

        s_pos = self.__s_pos % 4.0 if self.__mode == 'season' else 0.0
        zenith, mid, horizon, star_vis, sun_vis, moon_vis, sun_tint = self.__sample_sky(s_pos)

        # Update dynamic wind, seasonal weather, and particle systems
        self.__update_wind_and_weather(dt, s_pos)
        self.__update_clouds_and_shooting_star(dt, star_vis)
        self.__update_seasonal_particles(dt, s_pos)

        # --- RENDER PIPELINE (all mutations write in-place into self.__canvas!) ---
        self.__canvas[:] = 0.0

        self.__render_sky(zenith, mid, horizon)
        self.__render_stars_and_shooting_star(star_vis)
        cel_x, _ = self.__render_sun_and_moon(s_pos, sun_vis, moon_vis, sun_tint)
        self.__render_clouds(horizon, sun_tint, sun_vis, moon_vis)
        self.__render_mountains(horizon, zenith, s_pos)
        self.__render_stage(horizon, sun_tint, s_pos)

        # Render bonsai tree (trunk, canopy, hanging tendrils, pinecones) & pot
        light_dir_x = max(-1.0, min(1.0, (cel_x - self.__pot_cx) / max(12.0, self.__w * 0.45)))
        self.__render_pot_and_moss(horizon, sun_tint, light_dir_x, s_pos)
        self.__render_bonsai_tree(s_pos, sun_tint, horizon, light_dir_x)

        # Render snow accumulation, settled petals & autumn leaf drifts
        self.__render_settled_ground_overlays(s_pos)
        self.__render_snow_accumulation(horizon, moon_vis)

        # Render active foreground particles (rain, petals, autumn leaves, snow, fireflies, rebirth)
        self.__render_particles(s_pos)

        # Soft rose-gold dawn mist veil smoothing the rebirth transition between pots/stages
        if self.__rebirth_mist > 0.01:
            mist_rgb = np.array([235.0, 174.0, 146.0])
            a = self.__rebirth_mist * 0.58
            self.__canvas[:] = self.__canvas * (1.0 - a) + mist_rgb * a

        frame = np.clip(self.__canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_rebirth(self, dt: float):
        """Poetic thaw -> dissolution into rose-gold motes -> falling golden seed -> fresh sprout!"""
        self.__rebirth_t += dt
        frac = self.__rebirth_t / self.__rebirth_duration

        # Soft dawn-mist swell peaking right as the ceramic pot & stage transform at frac=0.34
        if 0.22 <= frac <= 0.46:
            self.__rebirth_mist = math.sin(((frac - 0.22) / 0.24) * math.pi)
        else:
            self.__rebirth_mist = 0.0

        # Phase 1 (0.00..0.34): Winter snow thaws & old bare tree dissolves into rising golden sparks
        if frac < 0.34:
            u = frac / 0.34
            self.__rebirth_dissolve = u
            self.__snow_grid *= max(0.0, 1.0 - dt * 2.8)
            self.__leaf_drifts = [d for d in self.__leaf_drifts if random.random() > dt * 2.0]
        # Phase 2 (0.34..0.56): Luminous golden seed drifts down from the rose-gold dawn into the moss!
        elif frac < 0.56:
            self.__rebirth_dissolve = 1.0
            self.__snow_grid[:] = 0.0
            u = (frac - 0.34) / 0.22
            if self.__seed is None:
                # Generate the new bonsai right as the seed descends so the pot is ready!
                if not self.__rebirth_new_tree_ready:
                    self.__generate_new_bonsai(initial=False)
                    self.__rebirth_new_tree_ready = True
                    self.__growth = 0.0
                self.__seed = {
                    'start_x': float(self.__pot_cx) - self.__sweep_dir * 4.0 * self.__sx,
                    'start_y': 2.0,
                    'x': float(self.__pot_cx),
                    'y': 2.0,
                    'target_x': float(self.__pot_cx) - self.__sweep_dir * 0.8 * self.__sx,
                    'target_y': float(self.__soil_y) - 0.5,
                }
            sd_d = self.__seed
            eased = u * u * (3.0 - 2.0 * u)
            sd_d['x'] = sd_d['start_x'] + (sd_d['target_x'] - sd_d['start_x']) * eased + math.sin(u * math.pi * 2.0) * 1.4 * self.__sx * (1.0 - u)
            sd_d['y'] = sd_d['start_y'] + (sd_d['target_y'] - sd_d['start_y']) * eased
        # Phase 3 (0.56..1.00): Seed burst -> vibrant procedural bonsai sprouts & branches rapidly!
        else:
            if not self.__rebirth_new_tree_ready:
                self.__generate_new_bonsai(initial=False)
                self.__rebirth_new_tree_ready = True
                self.__growth = 0.0
            if self.__seed is not None:
                self.__seed = None
                self.__seed_burst = 1.0
            u = (frac - 0.56) / 0.44
            self.__rebirth_dissolve = 0.0
            self.__growth = min(0.84, _smoothstep(0.0, 1.0, u) * 0.84)

        self.__seed_burst = max(0.0, self.__seed_burst - dt * 1.8)

        # Update rising rebirth sparks
        alive_sparks: list[dict[str, Any]] = []
        for sp in self.__rebirth_sparks:
            sp['age'] += dt
            if sp['age'] < sp['life']:
                sp['x'] += (sp['vx'] + math.sin(self.__time * 3.0 + sp['phase']) * 1.2) * dt
                sp['y'] += sp['vy'] * dt
                alive_sparks.append(sp)
        self.__rebirth_sparks = alive_sparks

        if frac >= 1.0:
            self.__mode = 'season'
            self.__s_pos = 0.02
            self.__rebirth_dissolve = 0.0
            self.__rebirth_mist = 0.0
            self.__initial_grow_rate = 0.16 / 1.8  # Finish final 16% unfurling into lush Spring Bloom!

    def __spawn_rebirth_sparks(self):
        n_wood = len(self.__wood_x)
        if n_wood == 0:
            return
        step = max(1, n_wood // (28 if self.__w >= 48 else 14))
        for i in range(0, n_wood, step):
            self.__rebirth_sparks.append({
                'x': float(self.__wood_x[i]),
                'y': float(self.__wood_y[i]),
                'vx': random.uniform(-1.5, 1.5),
                'vy': random.uniform(-5.5, -2.5) * self.__sy,
                'age': 0.0,
                'life': random.uniform(1.1, 2.1),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'col': random.choice([
                    (255.0, 218.0, 134.0),
                    (255.0, 178.0, 152.0),
                    (255.0, 242.0, 198.0),
                ]),
            })

    def __sample_sky(self, s_pos: float):
        kfs = self._SKY_KEYFRAMES
        for i in range(len(kfs) - 1):
            p0, z0, m0, h0, st0, su0, mo0, t0 = kfs[i]
            p1, z1, m1, h1, st1, su1, mo1, t1 = kfs[i + 1]
            if p0 <= s_pos <= p1:
                u = (s_pos - p0) / max(1e-6, p1 - p0)
                u = u * u * (3.0 - 2.0 * u)
                return (
                    _lerp_rgb(z0, z1, u),
                    _lerp_rgb(m0, m1, u),
                    _lerp_rgb(h0, h1, u),
                    st0 + (st1 - st0) * u,
                    su0 + (su1 - su0) * u,
                    mo0 + (mo1 - mo0) * u,
                    _lerp_rgb(t0, t1, u),
                )
        _, z, m, h, st, su, mo, t = kfs[0]
        return (
            np.array(z, dtype=np.float64),
            np.array(m, dtype=np.float64),
            np.array(h, dtype=np.float64),
            st, su, mo,
            np.array(t, dtype=np.float64),
        )

    def __update_wind_and_weather(self, dt: float, s_pos: float):
        # Periodic gusts (strongest in Autumn to strip fiery leaves, gentle in Spring/Winter)
        self.__wind_timer -= dt
        if self.__wind_timer <= 0.0:
            if 2.25 <= s_pos <= 2.98 and self.__mode == 'season':
                self.__wind_target = random.uniform(0.85, 1.85) * self.__sweep_dir
                self.__wind_timer = random.uniform(1.6, 3.2)
            elif 0.15 <= s_pos <= 0.95:
                self.__wind_target = random.uniform(0.35, 0.90) * self.__sweep_dir
                self.__wind_timer = random.uniform(2.2, 4.2)
            else:
                self.__wind_target = random.uniform(0.15, 0.50) * self.__sweep_dir
                self.__wind_timer = random.uniform(2.5, 5.0)
        self.__wind_gust += (self.__wind_target - self.__wind_gust) * min(1.0, dt * 1.4)

        # Brief refreshing summer passing rain shower around s_pos in [1.22, 1.45]
        if self.__mode == 'season' and 1.22 <= s_pos <= 1.45:
            rain_env = math.sin(((s_pos - 1.22) / 0.23) * math.pi)
            target_rain = max(0.0, min(1.0, rain_env * 1.25))
        else:
            target_rain = 0.0
        self.__rain_intensity += (target_rain - self.__rain_intensity) * min(1.0, dt * 2.8)
        if self.__rain_intensity < 0.01 and target_rain == 0.0:
            self.__rain_intensity = 0.0

    def __update_clouds_and_shooting_star(self, dt: float, star_vis: float):
        w = self.__w
        for cl in self.__clouds:
            cl['x'] += (cl['vx'] + self.__wind_gust * 0.35) * dt
            if cl['x'] > w + cl['rx'] + 4.0:
                cl['x'] = -cl['rx'] - 3.0
            elif cl['x'] < -cl['rx'] - 4.0:
                cl['x'] = w + cl['rx'] + 3.0

        if self.__shooting_star is not None:
            ss = self.__shooting_star
            ss['age'] += dt
            ss['x'] += ss['vx'] * dt
            ss['y'] += ss['vy'] * dt
            if ss['age'] >= ss['life']:
                self.__shooting_star = None
                self.__next_shooting_star = random.uniform(7.0, 15.0)
        elif star_vis > 0.65 and self.__rain_intensity < 0.1:
            self.__next_shooting_star -= dt
            if self.__next_shooting_star <= 0.0:
                d = random.choice([-1.0, 1.0])
                self.__shooting_star = {
                    'x': random.uniform(w * 0.16, w * 0.84),
                    'y': random.uniform(1.0, max(2.5, self.__horizon_y * 0.32)),
                    'vx': d * random.uniform(22.0, 34.0) * self.__sx,
                    'vy': random.uniform(6.0, 11.0) * self.__sy,
                    'age': 0.0,
                    'life': random.uniform(0.38, 0.65),
                }

    def __spawn_petal(self, pre_scatter: bool = False):
        if not self.__pad_centers:
            return
        cx, cy, rx, ry = random.choice(self.__pad_centers)
        col = random.choice(self.__species['petal_colors'])
        if pre_scatter:
            px = random.uniform(2.0, self.__w - 3.0)
            py = random.uniform(max(2.0, cy - 1.0), float(self.__table_y - 1.0))
        else:
            px = cx + random.uniform(-rx * 0.8, rx * 0.8)
            py = cy + random.uniform(-ry * 0.5, ry * 0.5)
        self.__petals.append({
            'x': px,
            'y': py,
            'vx': self.__sweep_dir * random.uniform(2.6, 5.2) * self.__sx,
            'vy': random.uniform(2.2, 4.0) * self.__sy,
            'phase': random.uniform(0.0, 2.0 * math.pi),
            'col': col,
            'alpha': random.uniform(0.78, 1.0),
        })

    def __update_seasonal_particles(self, dt: float, s_pos: float):
        w, h = self.__w, self.__h
        in_season = (self.__mode == 'season')

        # 1. SPRING DRIFTING PETALS (s_pos in [0.0, 1.05])
        if in_season and s_pos < 1.05 and self.__growth > 0.72:
            petal_rate = math.sin(min(1.0, s_pos / 1.05) * math.pi)
            max_petals = int((18 if w >= 48 else 8) * (0.50 + 0.50 * petal_rate))
            if len(self.__petals) < max_petals and random.random() < dt * 10.5 * (0.45 + 0.55 * petal_rate):
                self.__spawn_petal()

        alive_petals: list[dict[str, Any]] = []
        for p in self.__petals:
            p['x'] += (p['vx'] + self.__wind_gust * 2.8 + math.sin(self.__time * 3.4 + p['phase']) * 1.8) * dt
            p['y'] += (p['vy'] + math.cos(self.__time * 2.6 + p['phase']) * 0.7) * dt
            ix = int(round(p['x']))
            iy = int(round(p['y']))
            # Check landing on moss, pot rim, or table/cliff top!
            landed = False
            if 0 <= ix < w:
                surf_y = min(int(self.__pot_top_y[ix]), int(self.__stage_top_y[ix]))
                if iy >= surf_y - 1 and surf_y < h:
                    landed = True
                    if len(self.__settled_petals) < (24 if w >= 48 else 10):
                        self.__settled_petals.append({
                            'x': ix,
                            'y': max(0, surf_y - (1 if surf_y == int(self.__stage_top_y[ix]) else 1)),
                            'col': p['col'],
                            'age': 0.0,
                            'life': random.uniform(4.5, 8.5),
                        })
            if not landed and -3.0 <= p['x'] <= w + 3.0 and p['y'] < h + 1.0:
                alive_petals.append(p)
        self.__petals = alive_petals

        # Age settled spring petals gently
        alive_settled: list[dict[str, Any]] = []
        for sp in self.__settled_petals:
            sp['age'] += dt
            if sp['age'] < sp['life']:
                alive_settled.append(sp)
        self.__settled_petals = alive_settled

        # 2. SUMMER RAIN SHOWER & SPLASHES
        if self.__rain_intensity > 0.04:
            target_drops = int((22 if w >= 48 else 10) * self.__rain_intensity)
            while len(self.__raindrops) < target_drops:
                self.__raindrops.append({
                    'x': random.uniform(-4.0, w + 6.0),
                    'y': random.uniform(-4.0, float(self.__table_y)),
                    'speed': random.uniform(26.0, 38.0) * self.__sy,
                    'alpha': random.uniform(0.38, 0.78),
                })
        alive_drops: list[dict[str, float]] = []
        for dr in self.__raindrops:
            dr['x'] -= dr['speed'] * 0.22 * dt
            dr['y'] += dr['speed'] * dt
            ix = int(round(dr['x']))
            surf_y = self.__table_y
            if 0 <= ix < w:
                surf_y = min(int(self.__pot_top_y[ix]), int(self.__stage_top_y[ix]))
            if dr['y'] >= surf_y:
                if 0 <= ix < w and surf_y < h and len(self.__rain_splashes) < 10 and random.random() < 0.35:
                    self.__rain_splashes.append({
                        'x': float(ix),
                        'y': float(max(0, surf_y - 1)),
                        'age': 0.0,
                        'life': random.uniform(0.16, 0.30),
                    })
                if self.__rain_intensity > 0.05:
                    dr['x'] = random.uniform(0.0, w + 8.0)
                    dr['y'] = random.uniform(-5.0, -0.5)
                    alive_drops.append(dr)
            else:
                alive_drops.append(dr)
        self.__raindrops = alive_drops

        self.__rain_splashes = [
            sp for sp in self.__rain_splashes
            if (sp.__setitem__('age', sp['age'] + dt) or True) and sp['age'] < sp['life']
        ]

        # 3. SUMMER TWILIGHT FIREFLIES (active s_pos in [1.52, 2.08])
        if in_season and 1.48 <= s_pos <= 2.12:
            for ff in self.__fireflies:
                # Gentle harmonic pull back toward canopy anchor
                ax_pull = (ff['anchor_x'] - ff['x']) * 0.18
                ay_pull = (ff['anchor_y'] + 2.0 * self.__sy - ff['y']) * 0.22
                ff['vx'] = (ff['vx'] + (ax_pull + random.uniform(-2.6, 2.6)) * dt) * (1.0 - 0.85 * dt)
                ff['vy'] = (ff['vy'] + (ay_pull + random.uniform(-1.8, 1.8)) * dt) * (1.0 - 0.85 * dt)
                ff['x'] = max(1.5, min(w - 2.5, ff['x'] + ff['vx'] * dt))
                ff['y'] = max(2.5, min(self.__table_y - 1.2, ff['y'] + ff['vy'] * dt))

        # 4. FIERY AUTUMN LEAF SHEDDING & DRIFTS (s_pos in [2.25, 2.98])
        if in_season and 2.25 <= s_pos <= 2.98 and not self.__species['evergreen']:
            shed_prog = _smoothstep(2.26, 2.95, s_pos)
            # Detach leaves whose drop threshold is crossed!
            newly_shed = (~self.__leaf_dropped) & (self.__leaf_drop <= shed_prog)
            if np.any(newly_shed):
                idxs = np.where(newly_shed)[0]
                self.__leaf_dropped[idxs] = True
                aut_pal = self.__species['autumn_pal']
                # Spawn swirling falling pixel leaves (capped nicely so gusts look poetic, not chaotic)
                max_fall = 22 if w >= 48 else 10
                for idx in idxs:
                    if len(self.__autumn_leaves) < max_fall and random.random() < 0.55:
                        col = aut_pal[int(self.__leaf_pal[idx]) % len(aut_pal)]
                        self.__autumn_leaves.append({
                            'x': float(self.__leaf_x[idx]),
                            'y': float(self.__leaf_y[idx]),
                            'vx': self.__sweep_dir * random.uniform(3.2, 6.8) * self.__sx,
                            'vy': random.uniform(2.5, 4.8) * self.__sy,
                            'phase': random.uniform(0.0, 2.0 * math.pi),
                            'col': col,
                        })
        elif in_season and 2.30 <= s_pos <= 2.92 and self.__species['evergreen']:
            # Even evergreen Black Pine sheds a few golden-amber needles in autumn breezes!
            if len(self.__autumn_leaves) < (6 if w >= 48 else 3) and random.random() < dt * 2.5 and self.__pad_centers:
                cx, cy, rx, ry = random.choice(self.__pad_centers)
                self.__autumn_leaves.append({
                    'x': cx + random.uniform(-rx * 0.7, rx * 0.7),
                    'y': cy + random.uniform(-ry * 0.3, ry * 0.5),
                    'vx': self.__sweep_dir * random.uniform(3.0, 5.5) * self.__sx,
                    'vy': random.uniform(2.8, 4.6) * self.__sy,
                    'phase': random.uniform(0.0, 2.0 * math.pi),
                    'col': (188.0, 148.0, 54.0),
                })

        alive_aut: list[dict[str, Any]] = []
        for lf in self.__autumn_leaves:
            lf['x'] += (lf['vx'] + self.__wind_gust * 3.8 + math.sin(self.__time * 4.2 + lf['phase']) * 2.4) * dt
            lf['y'] += (lf['vy'] + math.cos(self.__time * 3.2 + lf['phase']) * 0.9) * dt
            ix = int(round(lf['x']))
            iy = int(round(lf['y']))
            landed = False
            if 0 <= ix < w:
                surf_y = min(int(self.__pot_top_y[ix]), int(self.__stage_top_y[ix]))
                if iy >= surf_y - 1 and surf_y < h:
                    landed = True
                    # Accumulate into colorful tiny autumn leaf drifts around the bonsai pot!
                    max_drifts = 36 if w >= 48 else 14
                    drift_y = max(0, surf_y - 1)
                    # Stack 1px higher if a leaf already sits at (ix, drift_y) on the table
                    if any(d['x'] == ix and d['y'] == drift_y for d in self.__leaf_drifts) and drift_y > 1:
                        if random.random() < 0.45:
                            drift_y -= 1
                    if len(self.__leaf_drifts) < max_drifts:
                        self.__leaf_drifts.append({
                            'x': ix,
                            'y': drift_y,
                            'col': lf['col'],
                            'alpha': 1.0,
                        })
            if not landed and -4.0 <= lf['x'] <= w + 4.0 and lf['y'] < h + 1.0:
                alive_aut.append(lf)
        self.__autumn_leaves = alive_aut

        # 5. STARRY WINTER SNOWFALL & REAL PIXEL-BY-PIXEL ACCUMULATION (s_pos in [3.0, 4.0))
        if in_season and s_pos >= 2.98:
            snow_env = _smoothstep(2.98, 3.14, s_pos) * (1.0 - _smoothstep(3.86, 3.99, s_pos))
            target_flakes = int((24 if w >= 48 else 11) * snow_env)
            while len(self.__snowflakes) < target_flakes:
                self.__snowflakes.append({
                    'x': random.uniform(-2.0, float(w + 2)),
                    'y': random.uniform(-3.0, float(self.__table_y) * 0.4 if len(self.__snowflakes) < 6 else -0.5),
                    'vx': self.__sweep_dir * random.uniform(0.4, 1.8) * self.__sx,
                    'vy': random.uniform(3.2, 5.8) * self.__sy,
                    'phase': random.uniform(0.0, 2.0 * math.pi),
                    'bright': random.uniform(0.75, 1.0),
                })

            # Gentle ambient snow accumulation on exposed surface pixels while snowing
            # Prioritizes gnarled branches & pine pads while forming organic drifts along table/pot!
            if snow_env > 0.25 and len(self.__snow_cells_x) > 0:
                n_cells = len(self.__snow_cells_x)
                deposits = max(1, int(round(n_cells * dt * 0.22 * snow_env)))
                for _ in range(deposits):
                    ci = random.randrange(n_cells)
                    cx_i = int(self.__snow_cells_x[ci])
                    cy_i = int(self.__snow_cells_y[ci])
                    if self.__snow_is_tree[cy_i, cx_i]:
                        self.__snow_grid[cy_i, cx_i] = min(1.0, self.__snow_grid[cy_i, cx_i] + random.uniform(0.28, 0.48))
                    else:
                        # Organic mounded snow drifts on table/cliff (denser near pot sides & smooth undulating wave)
                        drift_mod = 0.55 + 0.45 * math.sin(cx_i * 0.24 + self.__tree_count * 1.7)
                        if abs(cx_i - self.__pot_cx) <= self.__pot_hw + 5:
                            drift_mod = max(drift_mod, 0.88)
                        if random.random() < drift_mod:
                            self.__snow_grid[cy_i, cx_i] = min(0.95, self.__snow_grid[cy_i, cx_i] + random.uniform(0.20, 0.36))
                            if self.__snow_grid[cy_i, cx_i] > 0.78 and drift_mod > 0.82 and cy_i > 1 and random.random() < 0.16:
                                self.__snow_grid[cy_i - 1, cx_i] = min(0.75, self.__snow_grid[cy_i - 1, cx_i] + 0.25)

            # Gently bury autumn leaf drifts beneath winter frost
            for d in self.__leaf_drifts:
                d['alpha'] = max(0.0, d['alpha'] - dt * 0.16 * snow_env)
            self.__leaf_drifts = [d for d in self.__leaf_drifts if d['alpha'] > 0.04]
        elif in_season and s_pos < 0.20:
            self.__snow_grid *= max(0.0, 1.0 - dt * 2.5)

        alive_snow: list[dict[str, float]] = []
        for fl in self.__snowflakes:
            fl['x'] += (fl['vx'] + math.sin(self.__time * 2.2 + fl['phase']) * 1.1) * dt
            fl['y'] += fl['vy'] * dt
            ix = int(round(fl['x']))
            iy = int(round(fl['y']))
            settled = False
            if 0 <= ix < w and 0 <= iy < h:
                if self.__snow_surface_mask[iy, ix]:
                    # Real collision! Snowflake deposits directly onto the branch, pine pad, pot rim, or table!
                    self.__snow_grid[iy, ix] = min(1.0, self.__snow_grid[iy, ix] + 0.48)
                    # Build up 1px deeper snow pillow on table/pot rim if already saturated
                    if self.__snow_grid[iy, ix] >= 0.95 and not self.__snow_is_tree[iy, ix] and iy > 1 and random.random() < 0.28:
                        self.__snow_grid[iy - 1, ix] = min(0.85, self.__snow_grid[iy - 1, ix] + 0.35)
                    settled = True
                elif iy >= int(self.__stage_top_y[ix]):
                    settled = True
            if not settled and -3.0 <= fl['x'] <= w + 3.0 and fl['y'] < h + 1.0:
                alive_snow.append(fl)
        self.__snowflakes = alive_snow

    # ------------------------------------------------------------------
    # RENDER PASSES (ALL WRITE IN-PLACE INTO self.__canvas!)
    # ------------------------------------------------------------------

    def __render_sky(self, zenith: np.ndarray, mid: np.ndarray, horizon: np.ndarray):
        hy = self.__horizon_y
        # Slightly cool & dim sky during passing summer rain shower
        rain_dim = 1.0 - self.__rain_intensity * 0.28
        z_c = zenith * rain_dim + np.array([10.0, 16.0, 28.0]) * (self.__rain_intensity * 0.35)
        m_c = mid * rain_dim + np.array([22.0, 32.0, 48.0]) * (self.__rain_intensity * 0.35)
        h_c = horizon * rain_dim + np.array([34.0, 46.0, 62.0]) * (self.__rain_intensity * 0.35)

        t = self.__y_frac[:, 0]  # (hy,)
        upper = np.clip(t / 0.56, 0.0, 1.0)[:, np.newaxis]
        lower = np.clip((t - 0.56) / 0.44, 0.0, 1.0)[:, np.newaxis]
        sky_rows = np.where(
            (t <= 0.56)[:, np.newaxis],
            z_c * (1.0 - upper) + m_c * upper,
            m_c * (1.0 - lower) + h_c * lower,
        )
        self.__canvas[:hy, :, :] = sky_rows[:, np.newaxis, :]
        # Fill below-horizon rows with deep horizon tone (covered by tokonoma table or cliff mist)
        if hy < self.__h:
            self.__canvas[hy:, :, :] = h_c * 0.42

    def __render_stars_and_shooting_star(self, star_vis: float):
        eff = star_vis * (1.0 - self.__rain_intensity * 0.85)
        if eff <= 0.03:
            return
        now = self.__time
        for st in self.__stars:
            tw = 0.58 + 0.42 * math.sin(now * st['speed'] + st['phase'])
            b = st['base_b'] * tw * eff
            r, g, bl = st['color']
            self.__canvas[st['y'], st['x'], 0] += r * b
            self.__canvas[st['y'], st['x'], 1] += g * b
            self.__canvas[st['y'], st['x'], 2] += bl * b

        if self.__shooting_star is not None:
            ss = self.__shooting_star
            fade = math.sin((ss['age'] / ss['life']) * math.pi) * eff
            spd = math.hypot(ss['vx'], ss['vy'])
            if spd > 0.1 and fade > 0.02:
                ux, uy = ss['vx'] / spd, ss['vy'] / spd
                for s in range(7):
                    f = s / 6.0
                    b = ((1.0 - f) ** 1.6) * fade
                    self.__add_subpixel(
                        ss['x'] - ux * f * 5.2 * self.__sx,
                        ss['y'] - uy * f * 5.2 * self.__sy,
                        (242.0 * b, 248.0 * b, 255.0 * b),
                    )

    def __render_sun_and_moon(
        self, s_pos: float, sun_vis: float, moon_vis: float, sun_tint: np.ndarray
    ) -> tuple[float, float]:
        """Render arcing Sun (day) and glowing Crescent Moon (twilight/winter night)."""
        w, hy = self.__w, self.__horizon_y
        gx = self.__gx[:hy, :]
        gy = self.__gy[:hy, :]
        cel_x = w * (0.76 if self.__sweep_dir > 0 else 0.24)
        cel_y = hy * 0.26

        # Sun arcs cleanly across the sky through Spring, Summer day, and Autumn
        if sun_vis > 0.04:
            # Smooth seasonal solar arc positioned to shine beautifully in the open sky balance!
            arc_u = (s_pos / 3.0) % 1.0
            if self.__sweep_dir > 0:
                sx_pos = w * (0.86 - 0.68 * arc_u)
            else:
                sx_pos = w * (0.14 + 0.68 * arc_u)
            # Higher in summer, lower & warmer in spring dawn / autumn dusk
            arch_h = math.sin(arc_u * math.pi)
            sy_pos = max(2.2, hy * (0.50 - 0.34 * arch_h))
            cel_x, cel_y = sx_pos, sy_pos

            vis = sun_vis * (1.0 - self.__rain_intensity * 0.72)
            sr = max(1.3, min(w, self.__h) * 0.072)
            d2 = (gx - sx_pos) ** 2 + (gy - sy_pos) ** 2
            dist = np.sqrt(d2)

            halo = np.exp(-d2 / max(16.0, (sr * 4.4) ** 2)) * 0.42 * vis
            core = np.clip((sr + 0.55 - dist) / 0.95, 0.0, 1.0) * vis
            self.__canvas[:hy, :, :] += sun_tint * halo[:, :, np.newaxis]
            sun_core_col = np.minimum(255.0, sun_tint * 1.12 + np.array([35.0, 30.0, 18.0]))
            a = core[:, :, np.newaxis]
            self.__canvas[:hy, :, :] = self.__canvas[:hy, :, :] * (1.0 - a) + sun_core_col * a

        # Glowing Crescent Moon during summer twilight & starry winter night!
        if moon_vis > 0.04:
            if s_pos >= 2.8:
                m_u = max(0.0, min(1.0, (s_pos - 2.95) / 1.05))
            else:
                m_u = max(0.0, min(1.0, (s_pos - 1.60) / 0.45))
            if self.__sweep_dir > 0:
                mx_pos = w * (0.84 - 0.24 * m_u)
            else:
                mx_pos = w * (0.16 + 0.24 * m_u)
            my_pos = max(2.2, hy * (0.28 - 0.11 * math.sin(m_u * math.pi)))
            if moon_vis >= sun_vis:
                cel_x, cel_y = mx_pos, my_pos

            mr = max(1.5, min(w, self.__h) * 0.082)
            dx = gx - mx_pos
            dy = gy - my_pos
            d2 = dx * dx + dy * dy
            dist = np.sqrt(d2)

            # Soft silvery-blue moonlight halo
            halo = np.exp(-d2 / max(20.0, (mr * 4.6) ** 2)) * 0.40 * moon_vis
            self.__canvas[:hy, :, :] += np.array([156.0, 188.0, 248.0]) * halo[:, :, np.newaxis]

            # Crisp glowing crescent moon disk
            disk = np.clip((mr + 0.48 - dist) / 0.80, 0.0, 1.0)
            s_off = mr * 0.65 * (1.0 if self.__sweep_dir > 0 else -1.0)
            s_dist = np.sqrt((dx - s_off) ** 2 + (dy + mr * 0.16) ** 2)
            crescent = disk * np.clip((s_dist - mr * 0.82) / 0.65, 0.04, 1.0) * moon_vis
            moon_col = np.array([252.0, 250.0, 236.0])
            a = crescent[:, :, np.newaxis]
            self.__canvas[:hy, :, :] = self.__canvas[:hy, :, :] * (1.0 - a) + moon_col * a

        return cel_x, cel_y

    def __render_clouds(self, horizon: np.ndarray, sun_tint: np.ndarray, sun_vis: float, moon_vis: float):
        hy = self.__horizon_y
        gx = self.__gx[:hy, :]
        gy = self.__gy[:hy, :]

        # Cloud palette softly tinted by horizon & active light
        lit_col = _lerp_rgb(horizon * 0.85 + 32.0, sun_tint * 0.92 + 18.0, 0.55)
        if moon_vis > sun_vis:
            lit_col = _lerp_rgb(lit_col, (124.0, 148.0, 196.0), 0.55)
        if self.__rain_intensity > 0.05:
            lit_col = _lerp_rgb(lit_col, (76.0, 90.0, 112.0), self.__rain_intensity * 0.65)
        lit_col = np.clip(lit_col, 0.0, 248.0)

        for cl in self.__clouds:
            dx = (gx - cl['x']) / max(1.0, cl['rx'])
            dy = (gy - cl['y']) / max(0.8, cl['ry'])
            # Flat wispy cloud base, gently domed top
            dy_shaped = np.where(dy > 0.0, dy * 1.55, dy)
            puff = np.exp(-(dx * dx + dy_shaped * dy_shaped) * 1.35)
            puff2 = np.exp(-((dx - 0.45) ** 2 * 1.6 + (dy_shaped + 0.12) ** 2 * 1.8)) * 0.72
            alpha = np.clip((puff + puff2 - 0.18) * cl['alpha'], 0.0, 0.62)
            # Slightly brighter upper cloud edge
            top_hi = np.clip(0.82 - dy * 0.18, 0.58, 1.08)
            a = alpha[:, :, np.newaxis]
            self.__canvas[:hy, :, :] = (
                self.__canvas[:hy, :, :] * (1.0 - a)
                + (lit_col * top_hi[:, :, np.newaxis]) * a
            )

    def __render_mountains(self, horizon: np.ndarray, zenith: np.ndarray, s_pos: float):
        hy = self.__horizon_y
        # Atmospheric far mountain tint (soft silhouettes with misty valley haze)
        far_base = _lerp_rgb(zenith * 0.65 + np.array([14.0, 18.0, 32.0]), horizon * 0.52, 0.42)
        near_base = _lerp_rgb(zenith * 0.45 + np.array([10.0, 14.0, 24.0]), horizon * 0.34, 0.28)
        # Subtle wintry snow-dusted Fuji peak tint in winter!
        winter_w = _smoothstep(3.0, 3.28, s_pos) if self.__mode == 'season' else 0.0
        if winter_w > 0.05:
            far_base = _lerp_rgb(far_base, (52.0, 68.0, 108.0), winter_w * 0.45)

        fm = self.__far_mtn_mask[:hy, :]
        if np.any(fm):
            haze = self.__mtn_haze[:hy, :][fm][:, np.newaxis]
            col = far_base * (1.0 - haze * 0.55) + horizon * (haze * 0.55)
            self.__canvas[:hy, :, :][fm] = col

        nm = self.__near_mtn_mask[:hy, :]
        if np.any(nm):
            haze = self.__mtn_haze[:hy, :][nm][:, np.newaxis]
            col = near_base * (1.0 - haze * 0.48) + horizon * (haze * 0.48)
            self.__canvas[:hy, :, :][nm] = col

    def __render_stage(self, horizon: np.ndarray, sun_tint: np.ndarray, s_pos: float):
        """Render either the minimalist dark wooden tokonoma stand or the misty mossy cliff ledge."""
        w, h = self.__w, self.__h
        ty = self.__table_y

        if self.__stage == 'tokonoma':
            # Warm dark lacquered walnut/rosewood tokonoma stand with subtle polished reflection
            amb = horizon * 0.10 + sun_tint * 0.09
            top_wood = np.array([76.0, 44.0, 26.0]) + amb
            front_wood = np.array([46.0, 26.0, 16.0]) + amb * 0.38
            under_shadow = np.array([14.0, 9.0, 10.0]) + horizon * 0.04
            alcove_bg = np.array([20.0, 14.0, 16.0]) + horizon * 0.05
            leg_col = np.array([38.0, 21.0, 13.0]) + amb * 0.32

            if ty < h:
                # Row ty: lit wood ledge surface with subtle organic woodgrain
                grain = self.__wood_grain[0, :][:, np.newaxis]
                self.__canvas[ty, :, :] = np.clip(top_wood + grain * np.array([0.85, 0.55, 0.35]), 0.0, 255.0)
                # Soft contact shadow beneath ceramic pot
                s0 = max(0, self.__pot_cx - self.__pot_hw)
                s1 = min(w, self.__pot_cx + self.__pot_hw + 1)
                self.__canvas[ty, s0:s1, :] *= 0.42
            if ty + 1 < h:
                grain = self.__wood_grain[min(1, self.__wood_grain.shape[0] - 1), :][:, np.newaxis]
                self.__canvas[ty + 1, :, :] = np.clip(front_wood + grain * np.array([0.55, 0.35, 0.22]), 0.0, 255.0)
            if ty + 2 < h:
                self.__canvas[ty + 2, :, :] = under_shadow
            if ty + 3 < h:
                self.__canvas[ty + 3:, :, :] = alcove_bg
                # Sculpted tokonoma stand legs framing left & right
                leg_l = max(2, int(round(w * 0.09)))
                leg_r = min(w - 3, int(round(w * 0.91)))
                leg_w = 2 if w >= 48 else 1
                self.__canvas[ty + 2:, leg_l:leg_l + leg_w, :] = leg_col
                self.__canvas[ty + 2:, leg_r - leg_w + 1:leg_r + 1, :] = leg_col
        else:
            # Misty mossy mountain cliff ledge with swirling atmospheric valley mist!
            mist_base = _lerp_rgb(horizon * 0.62 + np.array([18.0, 24.0, 38.0]), (196.0, 212.0, 232.0), 0.26)
            gx_b = self.__gx[max(0, ty - 2):h, :]
            gy_b = self.__gy[max(0, ty - 2):h, :]
            wave1 = 0.5 + 0.5 * np.sin(gx_b * 0.16 - self.__time * 0.55 + gy_b * 0.55)
            wave2 = 0.5 + 0.5 * np.cos(gx_b * 0.27 + self.__time * 0.38 - gy_b * 0.35)
            depth_b = np.clip((gy_b - (ty - 2)) / max(1.0, float(h - ty + 2)), 0.0, 1.0)
            mist_a = np.clip((0.36 + 0.48 * depth_b) * (0.68 + 0.32 * wave1 * wave2), 0.0, 0.88)
            a = mist_a[:, :, np.newaxis]
            self.__canvas[max(0, ty - 2):h, :, :] = (
                self.__canvas[max(0, ty - 2):h, :, :] * (1.0 - a) + mist_base * a
            )

            # Stratified dark slate cliff rock
            rock_dark = np.array([28.0, 32.0, 42.0]) + horizon * 0.08
            rock_lit = np.array([62.0, 68.0, 82.0]) + sun_tint * 0.10
            cm = self.__cliff_mask
            if np.any(cm):
                st_v = self.__cliff_strata[cm][:, np.newaxis]
                self.__canvas[cm] = rock_dark * (1.0 - st_v) + rock_lit * st_v

            # Seasonal cliff moss cushions
            moss_col = self.__seasonal_moss_color(s_pos)
            mm = self.__cliff_moss_mask
            if np.any(mm):
                st_v = (0.72 + 0.38 * self.__cliff_strata[mm])[:, np.newaxis]
                self.__canvas[mm] = np.clip(moss_col * st_v, 0.0, 255.0)

    def __seasonal_moss_color(self, s_pos: float) -> np.ndarray:
        if self.__mode == 'rebirth':
            return np.array([82.0, 134.0, 66.0])
        if s_pos < 1.0:
            return _lerp_rgb((66.0, 146.0, 62.0), (54.0, 138.0, 56.0), s_pos)
        if s_pos < 2.0:
            return _lerp_rgb((54.0, 138.0, 56.0), (68.0, 132.0, 52.0), s_pos - 1.0)
        if s_pos < 3.0:
            return _lerp_rgb((68.0, 132.0, 52.0), (96.0, 108.0, 46.0), s_pos - 2.0)
        return _lerp_rgb((72.0, 90.0, 68.0), (88.0, 118.0, 74.0), s_pos - 3.0)

    def __render_pot_and_moss(
        self, horizon: np.ndarray, sun_tint: np.ndarray, light_dir_x: float, s_pos: float
    ):
        gl = self.__glaze
        dark = np.array(gl['dark'], dtype=np.float64)
        base = np.array(gl['base'], dtype=np.float64)
        lit = np.array(gl['lit'], dtype=np.float64)
        spec = np.array(gl['spec'], dtype=np.float64)
        foot = np.array(gl['foot'], dtype=np.float64)

        # Ambient season lighting gently shifts ceramic brightness (warm in sun, cool in moonlit winter)
        amb_boost = horizon * 0.09 + sun_tint * 0.07
        if self.__mode == 'season' and s_pos >= 2.95:
            night_cool = _smoothstep(2.95, 3.20, s_pos) * (1.0 - _smoothstep(3.86, 4.0, s_pos))
            dark = dark * (1.0 - 0.25 * night_cool) + np.array([8.0, 14.0, 28.0]) * night_cool
            base = base * (1.0 - 0.20 * night_cool) + np.array([12.0, 20.0, 38.0]) * night_cool

        # Specular highlight position shifts subtly across the curved ceramic glaze with light_dir_x
        spec_u = max(-0.62, min(0.62, light_dir_x * 0.48))

        # 1. Lush domed moss mound inside the rim
        moss_base = self.__seasonal_moss_color(s_pos)
        for mx, my, shade, jit in self.__moss_pixels:
            sc = max(0.35, min(1.22, 0.55 + shade * 0.55 + jit))
            self.__canvas[my, mx, :] = np.clip(moss_base * sc + amb_boost * 0.4, 0.0, 255.0)

        # Tiny zen suiseki stone on moss
        for rx, ry, r_sh in self.__zen_rock:
            rock_c = np.array([112.0, 116.0, 124.0]) * r_sh + amb_boost * 0.5
            self.__canvas[ry, rx, :] = np.clip(rock_c, 0.0, 255.0)

        # 2. Glazed ceramic bonsai pot body, lip, under-lip shadow, and unglazed clay feet!
        for px, py, role, u in self.__pot_pixels:
            if role == 'foot':
                col = foot * 0.85 + amb_boost * 0.25
            else:
                # Cylindrical glaze shading across u in [-1, 1]
                curve_lit = max(0.0, min(1.0, 0.54 + u * light_dir_x * 0.36 - (u * u) * 0.32))
                if curve_lit < 0.45:
                    col = _lerp_rgb(dark, base, curve_lit / 0.45)
                else:
                    col = _lerp_rgb(base, lit, (curve_lit - 0.45) / 0.55)

                # Glaze specular gleam
                sp_d = abs(u - spec_u)
                if sp_d < 0.26:
                    sp_w = (1.0 - sp_d / 0.26) ** 2
                    col = _lerp_rgb(col, spec, sp_w * (0.72 if role == 'rim' else 0.52))

                if role == 'rim':
                    col = col * 1.14 + amb_boost * 0.55
                elif role == 'under_rim':
                    # Crisp 1px shadow directly underneath overhanging flanged lip!
                    col = col * 0.62
                else:
                    col = col + amb_boost * 0.35

            self.__canvas[py, px, :] = np.clip(col, 0.0, 255.0)

    def __render_bonsai_tree(
        self, s_pos: float, sun_tint: np.ndarray, horizon: np.ndarray, light_dir_x: float
    ):
        """Render gnarled trunk, sculpted seasonal canopy pads, hanging fronds, and pinecones."""
        if self.__mode == 'rebirth' and self.__rebirth_dissolve >= 0.99:
            return

        sp = self.__species
        growth = self.__growth
        dissolve = self.__rebirth_dissolve
        tree_alpha = max(0.0, 1.0 - dissolve)

        # Night/winter atmospheric tint for bark & evergreen foliage
        night_w = 0.0
        if self.__mode == 'season':
            if 1.65 <= s_pos <= 2.05:
                night_w = math.sin(((s_pos - 1.65) / 0.40) * math.pi) * 0.55
            elif s_pos >= 2.95:
                night_w = _smoothstep(2.95, 3.22, s_pos) * (1.0 - _smoothstep(3.86, 4.0, s_pos)) * 0.65

        # 1. GNARLED BARK TRUNK & BRANCHES (Vectorized!)
        if len(self.__wood_x) > 0:
            visible = self.__wood_grow <= growth
            if dissolve > 0.01:
                # Dissolve gracefully from outer tips inward during rebirth thaw!
                visible = visible & (self.__wood_grow <= (1.0 - dissolve * 1.08))
            if np.any(visible):
                wx = self.__wood_x[visible]
                wy = self.__wood_y[visible]
                wsh = np.clip(self.__wood_shade[visible] + self.__wood_tex[visible] + light_dir_x * 0.08, 0.0, 1.0)

                b_dark = np.array(sp['bark_dark'], dtype=np.float64)
                b_mid = np.array(sp['bark_mid'], dtype=np.float64)
                b_light = np.array(sp['bark_light'], dtype=np.float64)

                if night_w > 0.02:
                    moon_rim = np.array([78.0, 96.0, 134.0])
                    b_dark = b_dark * (1.0 - night_w * 0.38) + np.array([8.0, 12.0, 26.0]) * night_w
                    b_light = b_light * (1.0 - night_w * 0.30) + moon_rim * (night_w * 0.52)

                lo = np.clip(wsh / 0.52, 0.0, 1.0)[:, np.newaxis]
                hi = np.clip((wsh - 0.52) / 0.48, 0.0, 1.0)[:, np.newaxis]
                cols = np.where(
                    (wsh <= 0.52)[:, np.newaxis],
                    b_dark * (1.0 - lo) + b_mid * lo,
                    b_mid * (1.0 - hi) + b_light * hi,
                )
                cols += sun_tint * (0.06 * (1.0 - night_w))

                # Subtle golden shimmer along dissolving edge during rebirth
                if dissolve > 0.02:
                    edge_dist = np.abs(self.__wood_grow[visible] - (1.0 - dissolve * 1.08))
                    glow = np.clip(1.0 - edge_dist / 0.10, 0.0, 1.0)[:, np.newaxis]
                    cols = cols * (1.0 - glow) + np.array([255.0, 214.0, 122.0]) * glow

                self.__canvas[wy, wx, :] = np.clip(cols, 0.0, 255.0)

        # If in winter (deciduous species bare) or dissolving, skip deciduous foliage
        if dissolve > 0.01:
            return
        if self.__mode == 'season' and s_pos >= 2.98 and not sp['evergreen']:
            return

        # 2. SCULPTED FOLIAGE CLOUD PADS (Vectorized 3D shading + leaf-by-leaf seasonal morph!)
        if len(self.__leaf_x) > 0:
            # During early spring / rebirth growth, leaves bloom progressively!
            bloom_prog = _smoothstep(0.0, 0.24, s_pos) if self.__mode == 'season' else 0.15
            alive = (self.__leaf_grow <= growth) & (~self.__leaf_dropped)
            if self.__mode == 'season' and s_pos < 0.22:
                alive = alive & (self.__leaf_bloom <= (0.45 + 0.55 * bloom_prog))
            if np.any(alive):
                lx = self.__leaf_x[alive]
                ly = self.__leaf_y[alive]
                lsh = np.clip(self.__leaf_shade[alive] + self.__leaf_jitter[alive], 0.0, 1.0)

                # Base Spring & Summer 3-stop volumetric pad colors
                sp_d = np.array(sp['spring_dark'], dtype=np.float64)
                sp_m = np.array(sp['spring_mid'], dtype=np.float64)
                sp_l = np.array(sp['spring_light'], dtype=np.float64)
                su_d = np.array(sp['summer_dark'], dtype=np.float64)
                su_m = np.array(sp['summer_mid'], dtype=np.float64)
                su_l = np.array(sp['summer_light'], dtype=np.float64)

                # Smooth Spring -> Summer blend across s_pos [0.76, 1.14]
                if self.__mode == 'rebirth':
                    sp_to_su = 0.0
                else:
                    sp_to_su = _smoothstep(0.76, 1.14, s_pos)

                c_d = sp_d * (1.0 - sp_to_su) + su_d * sp_to_su
                c_m = sp_m * (1.0 - sp_to_su) + su_m * sp_to_su
                c_l = sp_l * (1.0 - sp_to_su) + su_l * sp_to_su

                lo = np.clip(lsh / 0.52, 0.0, 1.0)[:, np.newaxis]
                hi = np.clip((lsh - 0.52) / 0.48, 0.0, 1.0)[:, np.newaxis]
                cols = np.where(
                    (lsh <= 0.52)[:, np.newaxis],
                    c_d * (1.0 - lo) + c_m * lo,
                    c_m * (1.0 - hi) + c_l * hi,
                )

                # Spring blossom stamen/petal accents on sunlit crown pixels!
                if sp_to_su < 0.85:
                    acc_mask = self.__leaf_is_accent[alive]
                    if np.any(acc_mask):
                        acc_col = np.array(sp['spring_accent'], dtype=np.float64)
                        acc_w = (1.0 - sp_to_su) * (0.65 + 0.35 * math.sin(self.__time * 2.2))
                        cols[acc_mask] = cols[acc_mask] * (1.0 - acc_w * 0.72) + acc_col * (acc_w * 0.72)

                # Subtle living wind shimmer across sunlit leaf tops!
                shimmer = np.sin(self.__time * 2.6 + self.__leaf_sway_phase[alive]) * (0.04 + 0.03 * abs(self.__wind_gust))
                cols *= (1.0 + shimmer)[:, np.newaxis]

                # Leaf-by-leaf Fiery Autumn transformation (s_pos in [1.96, 3.0))!
                if self.__mode == 'season' and s_pos >= 1.96:
                    aut_prog = _smoothstep(1.98, 2.60, s_pos)
                    if sp['evergreen']:
                        # Evergreen Black Pine shifts only lightly in autumn, staying rich pine green in winter!
                        aut_env = aut_prog * (1.0 - _smoothstep(2.92, 3.15, s_pos)) * 0.42
                    else:
                        aut_env = 1.0
                    # Each leaf transitions organically when aut_prog crosses its personal autumn_thresh
                    lat = self.__leaf_autumn[alive]
                    leaf_aut_w = np.clip((aut_prog - lat * 0.72) / 0.28, 0.0, 1.0) * aut_env
                    if np.any(leaf_aut_w > 0.01):
                        aut_pal_arr = np.array(sp['autumn_pal'], dtype=np.float64)
                        target_aut = aut_pal_arr[self.__leaf_pal[alive] % len(aut_pal_arr)]
                        # Preserve 3D volumetric pad shading (deep shadow underside -> radiant sunlit crown!)
                        shade_scale = (0.48 + 0.66 * lsh)[:, np.newaxis]
                        aut_cols = np.clip(target_aut * shade_scale, 0.0, 255.0)
                        w_a = leaf_aut_w[:, np.newaxis]
                        cols = cols * (1.0 - w_a) + aut_cols * w_a

                # Summer golden hour / rain / twilight / winter moonlight atmospheric color grading
                if self.__rain_intensity > 0.05:
                    # Wet rich deeper emerald during summer rain
                    cols *= (1.0 - self.__rain_intensity * 0.18)
                if night_w > 0.02:
                    if sp['evergreen'] and s_pos >= 2.95:
                        # Iconic dark winter pine emerald beneath crisp silver moonlight
                        cols = cols * (1.0 - night_w * 0.42) + np.array([12.0, 28.0, 42.0]) * (night_w * 0.48)
                    else:
                        cols = cols * (1.0 - night_w * 0.48) + horizon * (night_w * 0.14)
                else:
                    cols += sun_tint * (0.06 * lsh)[:, np.newaxis]

                self.__canvas[ly, lx, :] = np.clip(cols * tree_alpha, 0.0, 255.0)

        # 3. HANGING SPECIES FEATURES (Weeping Willow curtains, Wisteria moon-blossom racemes, Pine cones!)
        if sp['hanging'] == 'willow':
            self.__render_willow_fronds(s_pos, night_w, sun_tint)
        elif sp['hanging'] == 'wisteria':
            self.__render_wisteria_racemes(s_pos, night_w)
        elif sp['hanging'] == 'cones' and self.__mode == 'season' and 0.95 <= s_pos <= 3.25:
            cone_vis = _smoothstep(0.95, 1.25, s_pos) * (1.0 - _smoothstep(2.95, 3.25, s_pos))
            if cone_vis > 0.05:
                for cn in self.__pine_cones:
                    if growth >= cn['grow_t']:
                        c_col = np.array([218.0, 152.0, 56.0]) * (1.0 - night_w * 0.35)
                        self.__canvas[cn['y'], cn['x'], :] = (
                            self.__canvas[cn['y'], cn['x'], :] * (1.0 - cone_vis) + c_col * cone_vis
                        )

    def __render_willow_fronds(self, s_pos: float, night_w: float, sun_tint: np.ndarray):
        """Graceful drooping chartreuse/emerald -> golden weeping willow curtains swaying in the breeze."""
        if self.__mode == 'season' and s_pos >= 2.96:
            return
        sp_to_su = 0.0 if self.__mode == 'rebirth' else _smoothstep(0.76, 1.15, s_pos)
        aut_prog = _smoothstep(2.00, 2.65, s_pos) if (self.__mode == 'season' and s_pos >= 2.00) else 0.0
        shed_prog = _smoothstep(2.35, 2.94, s_pos) if (self.__mode == 'season' and s_pos >= 2.35) else 0.0

        spring_top = np.array([108.0, 184.0, 68.0])
        spring_tip = np.array([204.0, 244.0, 126.0])
        summer_top = np.array([44.0, 134.0, 64.0])
        summer_tip = np.array([138.0, 224.0, 108.0])
        aut_top = np.array([206.0, 146.0, 32.0])
        aut_tip = np.array([255.0, 226.0, 96.0])

        now = self.__time
        wind = self.__wind_gust
        for fr in self.__hanging_fronds:
            if self.__growth < fr['grow_t']:
                continue
            if shed_prog > fr['drop_t']:
                continue
            # Shorten gracefully as autumn sheds lower curtain tips
            rem_frac = 1.0 - max(0.0, (shed_prog - fr['drop_t'] * 0.65) / max(0.15, fr['drop_t'] * 0.35)) * 0.55
            f_len = fr['len'] * max(0.25, min(1.0, (self.__growth - fr['grow_t'] + 0.08) * 6.0)) * rem_frac
            steps = max(2, int(round(f_len * 1.4)))

            fr_aut = max(0.0, min(1.0, (aut_prog - fr['autumn_t'] * 0.65) / 0.35))
            c_top = _lerp_rgb(spring_top, summer_top, sp_to_su)
            c_tip = _lerp_rgb(spring_tip, summer_tip, sp_to_su)
            if fr_aut > 0.01:
                c_top = _lerp_rgb(c_top, aut_top, fr_aut)
                c_tip = _lerp_rgb(c_tip, aut_tip, fr_aut)

            for s in range(steps):
                u = s / float(max(1, steps - 1))
                # Fluid travelling wind-wave sway down each hanging frond!
                sway = (math.sin(now * 2.1 + fr['phase'] - u * 1.6) * 0.55 + wind * 0.72) * (u * u) * self.__sx
                fx = fr['x'] + sway
                fy = fr['y'] + u * f_len
                if fy >= self.__table_y - 0.8:
                    break
                col = c_top * (1.0 - u) + c_tip * u
                if night_w > 0.02:
                    col = col * (1.0 - night_w * 0.45)
                else:
                    col = col + sun_tint * (0.05 * u)
                self.__blend_subpixel(fx, fy, np.clip(col, 0.0, 255.0), 0.90 - u * 0.14)

    def __render_wisteria_racemes(self, s_pos: float, night_w: float):
        """Cascading lavender-violet wisteria flower clusters that softly glow in summer twilight!"""
        if self.__mode == 'season' and s_pos >= 2.75:
            return
        # Peak vibrant racemes in Spring, lingering moon-blossom glow in Summer twilight!
        if self.__mode == 'rebirth':
            raceme_vis = 0.55
            glow = 0.25
        elif s_pos < 1.0:
            raceme_vis = 0.45 + 0.55 * _smoothstep(0.0, 0.28, s_pos)
            glow = 0.18
        elif s_pos < 2.0:
            # Fade gently through hot midday, then softly re-illuminate during Summer Twilight!
            twilight = _smoothstep(1.52, 1.82, s_pos)
            raceme_vis = max(0.38, 0.88 - (s_pos - 1.0) * 0.52 + twilight * 0.48)
            glow = 0.12 + twilight * 0.88
        else:
            raceme_vis = max(0.0, 1.0 - _smoothstep(2.0, 2.68, s_pos))
            glow = 0.0

        if raceme_vis <= 0.04:
            return

        c_top = np.array([124.0, 62.0, 198.0])
        c_mid = np.array([186.0, 128.0, 252.0])
        c_tip = np.array([242.0, 224.0, 255.0])
        now = self.__time
        wind = self.__wind_gust

        for fr in self.__hanging_fronds:
            if self.__growth < fr['grow_t']:
                continue
            f_len = fr['len'] * raceme_vis * min(1.0, (self.__growth - fr['grow_t'] + 0.08) * 6.0)
            steps = max(2, int(round(f_len * 1.35)))
            pulse = 0.86 + 0.14 * math.sin(now * 2.4 + fr['phase'])
            for s in range(steps):
                u = s / float(max(1, steps - 1))
                sway = (math.sin(now * 1.9 + fr['phase'] - u * 1.4) * 0.42 + wind * 0.55) * (u * u) * self.__sx
                fx = fr['x'] + sway
                fy = fr['y'] + u * f_len
                if fy >= self.__table_y - 0.8:
                    break
                col = _lerp_rgb(c_top, c_mid, u * 1.6) if u < 0.62 else _lerp_rgb(c_mid, c_tip, (u - 0.62) / 0.38)
                self.__blend_subpixel(fx, fy, col * pulse, 0.92 * min(1.0, raceme_vis + 0.15))
                # Soft ethereal moon-blossom glow halo at twilight/night!
                if glow > 0.25 and u > 0.45:
                    g_amt = glow * pulse * 0.32 * u
                    self.__add_subpixel(fx, fy, (col[0] * g_amt, col[1] * g_amt, col[2] * g_amt))

    def __render_settled_ground_overlays(self, s_pos: float):
        # Settled spring petals resting delicately on moss & table
        for sp in self.__settled_petals:
            fade = 1.0 - _smoothstep(sp['life'] * 0.65, sp['life'], sp['age'])
            if fade > 0.02:
                r, g, b = sp['col']
                a = 0.86 * fade
                self.__canvas[sp['y'], sp['x'], 0] = self.__canvas[sp['y'], sp['x'], 0] * (1.0 - a) + r * a
                self.__canvas[sp['y'], sp['x'], 1] = self.__canvas[sp['y'], sp['x'], 1] * (1.0 - a) + g * a
                self.__canvas[sp['y'], sp['x'], 2] = self.__canvas[sp['y'], sp['x'], 2] * (1.0 - a) + b * a

        # Accumulated fiery autumn leaf drifts around the bonsai pot!
        for d in self.__leaf_drifts:
            a = d['alpha'] * 0.92
            r, g, b = d['col']
            self.__canvas[d['y'], d['x'], 0] = self.__canvas[d['y'], d['x'], 0] * (1.0 - a) + r * a
            self.__canvas[d['y'], d['x'], 1] = self.__canvas[d['y'], d['x'], 1] * (1.0 - a) + g * a
            self.__canvas[d['y'], d['x'], 2] = self.__canvas[d['y'], d['x'], 2] * (1.0 - a) + b * a

    def __render_snow_accumulation(self, horizon: np.ndarray, moon_vis: float):
        """Render pixel-by-pixel accumulated winter snow on branches, pine pads, pot rim, and ledge!"""
        sm = self.__snow_grid > 0.03
        if not np.any(sm):
            return
        vals = self.__snow_grid[sm][:, np.newaxis]
        # Crisp pure moonlit snow white with subtle ice-blue shadow when thin
        snow_thin = np.array([178.0, 204.0, 238.0]) + horizon * 0.12
        snow_thick = np.array([244.0, 249.0, 255.0]) if moon_vis > 0.35 else np.array([250.0, 236.0, 238.0])
        snow_col = snow_thin * (1.0 - vals) + snow_thick * vals
        alpha = np.clip(vals * 1.15, 0.0, 0.96)
        self.__canvas[sm] = self.__canvas[sm] * (1.0 - alpha) + snow_col * alpha

    def __render_particles(self, s_pos: float):
        # 1. Passing summer rain shower & splashes
        if self.__raindrops:
            for dr in self.__raindrops:
                a = min(1.0, dr['alpha'] * max(0.35, self.__rain_intensity) * 1.25)
                self.__add_subpixel(dr['x'], dr['y'], (156.0 * a, 208.0 * a, 252.0 * a))
                self.__add_subpixel(dr['x'] + 0.32, dr['y'] - 1.0, (118.0 * a, 168.0 * a, 224.0 * a))
                self.__add_subpixel(dr['x'] + 0.64, dr['y'] - 2.0, (64.0 * a, 102.0 * a, 148.0 * a))
            for sp in self.__rain_splashes:
                f = 1.0 - sp['age'] / sp['life']
                self.__add_subpixel(sp['x'], sp['y'], (195.0 * f, 232.0 * f, 255.0 * f))

        # 2. Spring drifting petals
        for p in self.__petals:
            r, g, b = p['col']
            self.__blend_subpixel(p['x'], p['y'], np.array([r, g, b]), p['alpha'])

        # 3. Autumn swirling leaves
        for lf in self.__autumn_leaves:
            r, g, b = lf['col']
            self.__blend_subpixel(lf['x'], lf['y'], np.array([r, g, b]), 0.95)

        # 4. Summer twilight pulsing fireflies!
        if self.__mode == 'season' and 1.50 <= s_pos <= 2.10:
            ff_env = _smoothstep(1.50, 1.72, s_pos) * (1.0 - _smoothstep(1.94, 2.10, s_pos))
            if ff_env > 0.03:
                now = self.__time
                for ff in self.__fireflies:
                    pulse = (0.5 + 0.5 * math.sin(now * ff['speed'] + ff['phase'])) ** 1.4
                    b = (0.26 + 0.74 * pulse) * ff_env
                    fx, fy = ff['x'], ff['y']
                    # Luminous warm chartreuse-gold firefly lantern + soft radial glow!
                    self.__add_subpixel(fx, fy, (255.0 * b, 255.0 * b, 138.0 * b))
                    for ox, oy in ((-0.95, 0.0), (0.95, 0.0), (0.0, -0.95), (0.0, 0.95)):
                        self.__add_subpixel(fx + ox, fy + oy, (132.0 * b, 162.0 * b, 38.0 * b))

        # 5. Winter falling snowflakes
        for fl in self.__snowflakes:
            b = fl['bright']
            self.__blend_subpixel(fl['x'], fl['y'], np.array([232.0 * b, 242.0 * b, 255.0 * b]), 0.88)

        # 6. Rebirth spirit motes & descending golden seed!
        for sp in self.__rebirth_sparks:
            fade = math.sin((sp['age'] / sp['life']) * math.pi)
            if fade > 0.02:
                r, g, b = sp['col']
                self.__add_subpixel(sp['x'], sp['y'], (r * fade, g * fade, b * fade))

        if self.__seed is not None:
            sx_p, sy_p = self.__seed['x'], self.__seed['y']
            # Glowing golden seed orb with warm aura & trailing stardust wake!
            self.__add_subpixel(sx_p, sy_p, (255.0, 248.0, 196.0))
            for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
                self.__add_subpixel(sx_p + ox, sy_p + oy, (168.0, 122.0, 42.0))
            for k in range(1, 5):
                tf = 1.0 - k * 0.22
                self.__add_subpixel(
                    sx_p + math.sin(self.__time * 9.0 + k) * 0.45,
                    sy_p - k * 1.35,
                    (218.0 * tf, 168.0 * tf, 68.0 * tf),
                )

        if self.__seed_burst > 0.02:
            bx = float(self.__pot_cx) - self.__sweep_dir * 0.8 * self.__sx
            by = float(self.__soil_y) - 0.8
            rad = (1.0 - self.__seed_burst) * 4.5 * self.__sx + 0.8
            b = self.__seed_burst
            for k in range(6):
                ang = k * math.pi / 3.0 + self.__time * 2.0
                self.__add_subpixel(
                    bx + math.cos(ang) * rad,
                    by - abs(math.sin(ang)) * rad * 0.65,
                    (255.0 * b, 228.0 * b, 134.0 * b),
                )

    # ------------------------------------------------------------------
    # SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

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
                    w_val = wx * wy
                    if w_val > 0.01:
                        self.__canvas[py, px, 0] += r * w_val
                        self.__canvas[py, px, 1] += g * w_val
                        self.__canvas[py, px, 2] += b * w_val

    @classmethod
    def get_id(cls) -> str:
        return 'bonsai'

    @classmethod
    def get_name(cls) -> str:
        return 'Living Bonsai'

    @classmethod
    def get_description(cls) -> str:
        return 'Generative pixel bonsai growing through all four seasons'
