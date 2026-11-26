import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _lerp_rgb(
    c0: tuple[float, float, float],
    c1: tuple[float, float, float],
    u: float,
) -> tuple[float, float, float]:
    inv = 1.0 - u
    return (
        c0[0] * inv + c1[0] * u,
        c0[1] * inv + c1[1] * u,
        c0[2] * inv + c1[2] * u,
    )


class TinyCity(Screensaver):
    """
    Tiny Metropolis — a miniature 64x32 living pixel city that grows from a quiet
    riverside meadow into a blazing neon metropolis, blossoms into an overgrown
    solarpunk utopia, and gracefully returns to nature before a brand-new
    civilization dawns.

    Six continuous architectural epochs:
      0. Riverside Village (Morning): green hills, cottages with chimney smoke,
         wooden dock, and the first construction crane rising.
      1. Town & Brick Rowhouses (Afternoon -> Golden Dusk): brick townhouses,
         civic clocktower, active tower cranes with cyan-white welding sparks,
         and glowing waterfront streetlamps.
      2. Art Deco Boom (Twilight): stepped limestone skyscrapers rising floor-by-
         floor with twinkling offices, red aircraft beacons, and an elevated
         sky-viaduct monorail.
      3. Neon Metropolis (Midnight): towering cyber megastructures, animated
         glowing neon billboards, flying traffic lanes, street headlights, and
         celebratory fireworks mirroring vividly in the harbor.
      4. Solarpunk Sky-Spires (Dawn -> Morning): warm sandstone-and-glass spires
         linked by glowing sky-bridges, emerald rooftop gardens & hanging vines,
         solar-gold spire rings, drifting airship-blimp, and flocks of birds.
      5. Nature Reclaims (Twilight -> Mist): vines and glowing blossoms drape
         weathered towers under twilight skies, soft forest mist rises from the
         river as ruins recede into emerald hills, and a brand-new procedurally
         generated city begins at dawn.
    """

    # Sky keyframes across era_pos in [0.0, 6.0]:
    # (era_pos, zenith_rgb, mid_rgb, horizon_rgb, star_vis, sun_vis, moon_vis, night_lit)
    _SKY_KEYFRAMES: list[
        tuple[
            float,
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            float,
            float,
            float,
            float,
        ]
    ] = [
        # 0.00: Fresh Dawn over Meadow
        (0.00, (32, 70, 148), (118, 126, 176), (244, 168, 114), 0.12, 0.74, 0.00, 0.26),
        # 0.45: Crisp Morning Village
        (0.45, (28, 104, 202), (76, 160, 230), (170, 220, 238), 0.00, 1.00, 0.00, 0.14),
        # 0.95: Warm Late Morning / First Crane
        (0.95, (30, 98, 194), (92, 158, 222), (206, 212, 202), 0.00, 0.94, 0.00, 0.22),
        # 1.45: Warm Golden Afternoon Town
        (1.45, (34, 74, 156), (144, 118, 146), (246, 162, 88), 0.06, 0.84, 0.00, 0.56),
        # 1.92: Fiery Coral-Magenta Sunset Dusk
        (1.92, (20, 24, 78), (114, 46, 102), (244, 96, 62), 0.38, 0.28, 0.28, 0.88),
        # 2.48: Velvet Indigo Art Deco Twilight
        (2.48, (8, 12, 40), (26, 28, 72), (104, 48, 98), 0.84, 0.00, 0.88, 0.98),
        # 3.05: Electric Midnight Metropolis Start
        (3.05, (3, 5, 18), (9, 13, 36), (26, 18, 56), 1.00, 0.00, 1.00, 1.00),
        # 3.78: Deep Neon Midnight Peak
        (3.78, (2, 4, 16), (8, 12, 34), (22, 16, 52), 1.00, 0.00, 0.96, 1.00),
        # 4.22: Rose-Gold Solarpunk Dawn
        (4.22, (22, 42, 112), (124, 88, 136), (248, 158, 102), 0.22, 0.68, 0.18, 0.44),
        # 4.78: Radiant Solarpunk Morning
        (4.78, (22, 106, 184), (66, 174, 202), (194, 232, 190), 0.00, 0.98, 0.00, 0.12),
        # 5.38: Poetic Overgrown Twilight
        (5.38, (16, 26, 68), (58, 52, 94), (178, 118, 108), 0.44, 0.14, 0.52, 0.56),
        # 5.80: Silvery-Mint Misty Pre-Dawn
        (5.80, (22, 50, 96), (76, 116, 142), (178, 202, 180), 0.18, 0.46, 0.12, 0.14),
        # 6.00: Seamless Wrap to Dawn over Meadow
        (6.00, (32, 70, 148), (118, 126, 176), (244, 168, 114), 0.12, 0.74, 0.00, 0.26),
    ]

    # Guaranteed iconic high-saturation cyberpunk neon signage palettes
    _NEON_PALETTES: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((0.0, 248.0, 255.0), (165.0, 255.0, 255.0)),     # Electric Cyan
        ((255.0, 32.0, 186.0), (255.0, 164.0, 232.0)),    # Hot Magenta
        ((255.0, 196.0, 22.0), (255.0, 244.0, 152.0)),    # Cyber Amber-Gold
        ((38.0, 255.0, 162.0), (182.0, 255.0, 224.0)),    # Acid Mint
        ((255.0, 68.0, 92.0), (255.0, 182.0, 168.0)),     # Neon Coral
        ((158.0, 88.0, 255.0), (222.0, 188.0, 255.0)),    # Ultraviolet
    ]

    _FIREWORK_PALETTES: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((150.0, 255.0, 255.0), (24.0, 176.0, 255.0)),    # Electric Cyan
        ((255.0, 154.0, 230.0), (255.0, 34.0, 168.0)),    # Neon Sakura Magenta
        ((255.0, 242.0, 134.0), (255.0, 136.0, 28.0)),    # Imperial Gold
        ((156.0, 255.0, 192.0), (38.0, 230.0, 140.0)),    # Solarpunk Mint
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0
        self.__era_duration = 18.0
        self.__cycle_time = 0.0
        self.__civilization_idx = 0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h

        configured_sleep = Config.get('screensavers.configs.tiny_city.tick_sleep', 0.033)
        if configured_sleep is None:
            configured_sleep = 0.033
        tick_sleep = self.get_tick_sleep()
        self.__dt = float(tick_sleep) if tick_sleep and tick_sleep > 0 else float(configured_sleep)

        era_dur = Config.get('screensavers.configs.tiny_city.era_duration', 18.0)
        if era_dur is None:
            era_dur = 18.0
        self.__era_duration = max(4.0, float(era_dur))

        self.__time = 0.0
        self.__civilization_idx = 0

        # Warm-up hook: start in late Epoch 0 (0.78) so cottages, wooden dock,
        # curling smoke, first active welding crane, and rising brick building
        # are already alive right after a 60-tick live-transition warm-up!
        self.__cycle_time = 0.78 * self.__era_duration

        # Spatial layout calibrated for razor-sharp 64x32 and clean 32x16 scaling
        self.__water_h = max(3, int(round(h * 0.1875)))          # 6 rows (y=26..31) on 64x32
        self.__ground_y = h - self.__water_h                     # 26 on 64x32
        self.__promenade_y = self.__ground_y - 1                 # 25 on 64x32
        self.__viaduct_y = max(4, self.__ground_y - max(3, int(round(h * 0.21875))))  # 19 on 64x32

        # Precompute vectorized coordinate grids
        sky_h = self.__ground_y
        self.__sky_y, self.__sky_x = np.mgrid[0:sky_h, 0:w].astype(np.float64)
        self.__sky_t = np.linspace(0.0, 1.0, sky_h, dtype=np.float64)[:, np.newaxis]

        self.__water_y_idx = np.arange(self.__water_h, dtype=np.float64)[:, np.newaxis]
        self.__water_x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]
        self.__water_depth = self.__water_y_idx / max(1.0, float(self.__water_h - 1))

        # Reusable float canvas buffer (always mutated in-place!)
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)
        self.__celestial_x = w * 0.5

        # Persistent starfield & drifting clouds
        self.__init_sky_elements()

        # Generate initial civilization layout + pre-generate next hill ridge for seamless loop
        self.__hill_profile = self.__make_hill_profile(random.Random(random.randint(1, 10**6)))
        self.__next_hill_profile = self.__make_hill_profile(random.Random(random.randint(1, 10**6)))
        self.__build_civilization(seed=random.randint(1, 10**6), use_existing_hills=True)

        # Dynamic particle & vehicle pools
        self.__smoke_puffs: list[dict[str, float]] = []
        self.__weld_sparks: list[dict[str, Any]] = []
        self.__fw_rockets: list[dict[str, Any]] = []
        self.__fw_sparks: list[dict[str, Any]] = []
        self.__fw_flash = 0.0
        self.__fw_flash_pos = (w * 0.5, sky_h * 0.22)
        self.__fw_flash_col = np.array([255.0, 220.0, 130.0])
        self.__fw_schedule_idx = 0

        self.__init_vehicles_and_wildlife()

    def __init_sky_elements(self):
        w = self.__w
        sky_h = self.__ground_y

        # Well-spaced stars across upper 58% of sky
        self.__stars: list[dict[str, Any]] = []
        target_stars = max(10, int(w * sky_h / 56))
        min_d2 = 6.25 if w >= 48 else 3.0
        attempts = 0
        while len(self.__stars) < target_stars and attempts < target_stars * 20:
            attempts += 1
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(1, int(sky_h * 0.58)))
            if any((sx - st['x']) ** 2 + (sy - st['y']) ** 2 < min_d2 for st in self.__stars):
                continue
            tint = random.choice([
                (232, 242, 255),
                (255, 244, 218),
                (192, 222, 255),
                (255, 218, 232),
            ])
            self.__stars.append({
                'x': sx,
                'y': sy,
                'col': tint,
                'base_b': random.uniform(0.32, 0.84),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.4, 3.4),
            })

        # Soft drifting layered clouds
        self.__clouds: list[dict[str, float]] = []
        num_clouds = 5 if w >= 48 else 3
        for i in range(num_clouds):
            self.__clouds.append({
                'x': (i + random.uniform(0.1, 0.8)) * (w / float(num_clouds)),
                'y': random.uniform(1.6, max(2.8, sky_h * 0.30)),
                'rx': random.uniform(4.0, 7.2) * (w / 64.0),
                'ry': random.uniform(1.1, 1.9) * (self.__h / 32.0),
                'vx': random.uniform(0.65, 1.45) * (w / 64.0),
            })

    def __init_vehicles_and_wildlife(self):
        w = self.__w
        h = self.__h
        sky_h = self.__ground_y

        # Elevated monorail train (runs briskly across Epochs 2, 3, and 4)
        self.__monorail: dict[str, Any] = {
            'x': -14.0,
            'dir': 1,
            'speed': 13.0 * (w / 64.0),
            'length': 14 if w >= 48 else 8,
            'cooldown': 0.25,
            'active': False,
        }

        # Waterfront street cars (headlights right, taillights left)
        self.__street_cars: list[dict[str, float]] = []
        num_cars = 6 if w >= 48 else 3
        for i in range(num_cars):
            d = 1.0 if i % 2 == 0 else -1.0
            self.__street_cars.append({
                'x': random.uniform(0.0, float(w)),
                'dir': d,
                'speed': random.uniform(6.5, 11.5) * (w / 64.0),
            })

        # Flying sky-traffic lanes for Epoch 3 (Neon Metropolis)
        self.__flyers: list[dict[str, Any]] = []
        num_flyers = 7 if w >= 48 else 3
        for i in range(num_flyers):
            d = 1.0 if i % 2 == 0 else -1.0
            lane_y = random.uniform(max(3.5, sky_h * 0.24), max(5.0, self.__viaduct_y - 2.5))
            col = random.choice([
                (0.0, 248.0, 255.0),
                (255.0, 56.0, 188.0),
                (255.0, 214.0, 74.0),
                (82.0, 255.0, 178.0),
            ])
            self.__flyers.append({
                'x': random.uniform(0.0, float(w)),
                'y': lane_y,
                'dir': d,
                'speed': random.uniform(11.5, 18.5) * (w / 64.0),
                'col': col,
                'bob_phase': random.uniform(0.0, 2.0 * math.pi),
            })

        # Drifting white birds (Epoch 0 & Epoch 4)
        self.__birds: list[dict[str, float]] = []
        num_birds = 5 if w >= 48 else 3
        for _ in range(num_birds):
            self.__birds.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(1.5, max(3.0, sky_h * 0.36)),
                'vx': random.uniform(3.4, 5.6) * (w / 64.0),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'amp': random.uniform(0.5, 1.2),
            })

        # Graceful solarpunk airship-blimp (Epoch 4)
        self.__blimp: dict[str, float] = {
            'x': w * 0.16,
            'y': max(2.2, sky_h * 0.15),
            'vx': 2.4 * (w / 64.0),
            'phase': random.uniform(0.0, 2.0 * math.pi),
        }

        # Bioluminescent fireflies / spores (Epoch 0 dawn & Epoch 5 reclaim)
        self.__fireflies: list[dict[str, float]] = []
        num_ff = 10 if w >= 48 else 5
        for _ in range(num_ff):
            self.__fireflies.append({
                'x': random.uniform(1.0, float(w - 2)),
                'y': random.uniform(max(4.0, sky_h * 0.38), float(h - 2)),
                'vx': random.uniform(-1.6, 1.6),
                'vy': random.uniform(-0.8, 0.8),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(2.0, 4.2),
            })

    def __make_hill_profile(self, rng: random.Random) -> np.ndarray:
        w = self.__w
        h_scale = self.__h / 32.0
        p1 = rng.uniform(0.0, 2.0 * math.pi)
        p2 = rng.uniform(0.0, 2.0 * math.pi)
        peak_l = rng.uniform(0.14, 0.28)
        peak_r = rng.uniform(0.72, 0.88)
        hills = np.zeros(w, dtype=np.float64)
        for x in range(w):
            nx = x / max(1.0, float(w - 1))
            elev = (
                1.8
                + 2.8 * math.exp(-((nx - peak_l) / 0.20) ** 2)
                + 3.2 * math.exp(-((nx - peak_r) / 0.22) ** 2)
                + 0.85 * math.sin(nx * 6.5 + p1)
                + 0.40 * math.sin(nx * 13.0 + p2)
            ) * h_scale
            hills[x] = _clamp(elev, 1.0, max(2.0, self.__ground_y * 0.32))
        return hills

    def __build_civilization(self, seed: int, use_existing_hills: bool = False):
        """Procedurally lay out a sculpted skyline with dramatic height rhythm, plazas, cranes, neon & bridges."""
        rng = random.Random(seed)
        w, h = self.__w, self.__h
        ground_y = self.__ground_y
        small = (w < 48) or (h < 24)

        if not use_existing_hills:
            self.__hill_profile = self.__next_hill_profile.copy()
            self.__next_hill_profile = self.__make_hill_profile(random.Random(seed + 7919))

        self.__civ_neon_shift = rng.randrange(len(self._NEON_PALETTES))
        # Rich celebratory firework salvos across Epoch 3 (including a burst visible near 3.28-3.34 and 3.56-3.64!)
        self.__fw_schedule = [3.16, 3.26, 3.44, 3.55, 3.72]
        self.__fw_schedule_idx = 0

        # 1. Partition x = 2..w-3 into sculptural foreground lots with breathing gaps & waterfront plaza
        lots: list[dict[str, Any]] = []
        x = 2 if not small else 1
        max_x = w - (2 if not small else 1)

        dock_zone_x = int(round(w * rng.uniform(0.16, 0.32))) if rng.random() < 0.5 else int(round(w * rng.uniform(0.64, 0.80)))
        self.__dock_x = _clamp(float(dock_zone_x), 4.0, float(w - 6))
        self.__dock_w = 5 if not small else 3

        # Sculpted Manhattan / Neo-Tokyo twin-cluster skyline envelope:
        # Dramatic peak cluster + secondary peak + low harborfront edges & sky breathing room!
        peak_a = rng.uniform(0.28, 0.42)
        peak_b = rng.uniform(0.60, 0.74)

        lot_slot = 0
        while x < max_x - 2:
            if not small:
                lw = rng.choices([3, 4, 5, 6], weights=[0.24, 0.40, 0.24, 0.12], k=1)[0]
            else:
                lw = rng.choices([3, 4], weights=[0.65, 0.35], k=1)[0]
            if x + lw > max_x:
                lw = max_x - x
            if lw < 2:
                break

            cx_norm = (x + lw * 0.5) / float(w)
            # Strong height variation so hero spires tower dramatically above mid-rises & low flanks!
            cluster_a = math.exp(-((cx_norm - peak_a) / 0.14) ** 2)
            cluster_b = 0.86 * math.exp(-((cx_norm - peak_b) / 0.15) ** 2)
            env = 0.16 + 0.84 * max(cluster_a, cluster_b)
            # Alternating rhythm bonus so neighboring buildings always step cleanly in height
            rhythm = 1.12 if (lot_slot % 2 == 0) else 0.78
            env = _clamp(env * rhythm * rng.uniform(0.90, 1.08), 0.18, 1.0)

            max_avail_h = max(6.0, float(ground_y - 5))  # leaves 4-5px open sky above tallest roof for spires/fireworks!
            town_h = max(3, int(round(max_avail_h * (0.16 + 0.26 * env))))
            deco_h = max(town_h + 2, int(round(max_avail_h * (0.26 + 0.52 * env))))
            metro_h = max(deco_h + 1, int(round(max_avail_h * (0.30 + 0.68 * env))))
            metro_h = min(int(ground_y - 5), metro_h)
            deco_h = min(metro_h, deco_h)

            brick_col = rng.choice([
                (178.0, 82.0, 62.0),   # Terracotta brick
                (156.0, 72.0, 64.0),   # Deep red brick
                (188.0, 128.0, 82.0),  # Warm ochre sandstone
                (164.0, 112.0, 84.0),  # Brownstone
                (148.0, 98.0, 74.0),   # Umber rowhouse
            ])
            deco_col = rng.choice([
                (170.0, 150.0, 116.0),  # Limestone champagne
                (132.0, 142.0, 160.0),  # Art Deco slate
                (182.0, 146.0, 102.0),  # Golden sandstone
                (116.0, 130.0, 150.0),  # Steel granite
            ])
            metro_col = rng.choice([
                (18.0, 24.0, 44.0),     # Deep cobalt glass
                (22.0, 20.0, 44.0),     # Cyber indigo steel
                (16.0, 28.0, 46.0),     # Midnight teal steel
                (26.0, 22.0, 42.0),     # Shadow plum steel
            ])
            # Rich sunlit sandstone, warm ivory-gold, and seafoam glass for Solarpunk (never washed-out white!)
            solar_col = rng.choice([
                (188.0, 174.0, 138.0),  # Sunlit golden limestone
                (138.0, 176.0, 168.0),  # Seafoam botanical glass
                (198.0, 168.0, 126.0),  # Warm solarpunk sandstone
                (146.0, 172.0, 186.0),  # Sky-tinted eco glass
            ])

            roof_style = rng.choice([
                'stepped_deco',
                'stepped_deco',
                'slanted_cyber',
                'twin_spire',
                'dome_crown',
                'flat_helipad',
            ])
            if lw < 4 and roof_style == 'twin_spire':
                roof_style = 'stepped_deco'

            win_phases = np.array(
                [[rng.uniform(0.0, 2.0 * math.pi) for _ in range(lw)] for _ in range(ground_y)],
                dtype=np.float64,
            )
            win_thresh = np.array(
                [[rng.random() for _ in range(lw)] for _ in range(ground_y)],
                dtype=np.float64,
            )
            win_tint_idx = np.array(
                [[rng.randrange(4) for _ in range(lw)] for _ in range(ground_y)],
                dtype=np.int32,
            )

            vine_len = [rng.uniform(0.24, 0.78) for _ in range(lw)]
            blossom_col = rng.choice([
                (255.0, 126.0, 196.0),  # Sakura pink
                (255.0, 224.0, 74.0),   # Sunburst gold
                (96.0, 255.0, 202.0),   # Bioluminescent mint
                (255.0, 168.0, 108.0),  # Apricot blossom
            ])

            lots.append({
                'x0': x,
                'w': lw,
                'env': env,
                'town_h': town_h,
                'deco_h': deco_h,
                'metro_h': metro_h,
                'brick_col': brick_col,
                'deco_col': deco_col,
                'metro_col': metro_col,
                'solar_col': solar_col,
                'roof_style': roof_style,
                'has_gable': (lw >= 3 and rng.random() < 0.45),
                'has_spire': (env > 0.56 and rng.random() < 0.78),
                'spire_h': rng.randint(2, 4) if not small else rng.randint(1, 2),
                'beacon_phase': rng.uniform(0.0, 2.0 * math.pi),
                'beacon_col': (255.0, 36.0, 44.0) if rng.random() < 0.70 else (48.0, 244.0, 255.0),
                'is_clocktower': False,
                'has_cottage': False,
                'cottage_start': 0.0,
                'cottage_roof': rng.choice([
                    (196.0, 72.0, 54.0),
                    (174.0, 96.0, 56.0),
                    (86.0, 118.0, 156.0),
                ]),
                'chimney_side': rng.choice([0, 1]),
                'town_start': rng.uniform(1.00, 1.48),
                'deco_start': rng.uniform(1.92, 2.48),
                'metro_start': rng.uniform(2.86, 3.30),
                'reclaim_start': rng.uniform(5.28, 5.56),
                'win_phases': win_phases,
                'win_thresh': win_thresh,
                'win_tint_idx': win_tint_idx,
                'neon': None,
                'vine_len': vine_len,
                'blossom_col': blossom_col,
                'solar_ring': (env > 0.62 and not small),
                'smoke_timer': rng.uniform(0.08, 0.50),
            })

            # Deliberate 1–3px sky-channels & waterfront plazas so towers, sky-bridges,
            # and the elevated monorail breathe clearly!
            if not small:
                if lot_slot in (2, 6):
                    gap = rng.choice([2, 3])
                else:
                    gap = rng.choices([1, 2], weights=[0.74, 0.26], k=1)[0]
            else:
                gap = 1
            x += lw + gap
            lot_slot += 1

        # Designate 1 iconic hero Clocktower / Steeple (tallest town landmark in Epochs 1..2!)
        if lots:
            mid_candidates = [
                i for i, lt in enumerate(lots)
                if lt['w'] >= 3 and 0.24 * w <= lt['x0'] <= 0.72 * w
            ]
            ct_idx = rng.choice(mid_candidates) if mid_candidates else len(lots) // 2
            lots[ct_idx]['is_clocktower'] = True
            lots[ct_idx]['town_h'] = min(ground_y - 6, max(lots[ct_idx]['town_h'] + (4 if not small else 2), 9 if not small else 6))
            lots[ct_idx]['town_start'] = 1.04

            # Designate 1 early_build lot for the Warm-Up Hook (era_pos 0.78..0.95)
            early_candidates = [
                i for i, lt in enumerate(lots)
                if i != ct_idx and 0.26 * w <= lt['x0'] <= 0.72 * w
            ]
            early_idx = rng.choice(early_candidates) if early_candidates else 0
            lots[early_idx]['town_start'] = 0.54
            lots[early_idx]['town_h'] = max(lots[early_idx]['town_h'], 7 if not small else 4)

            # Ensure top 2 hero towers are dramatically tall & spire-crowned!
            hero_sorted = sorted(range(len(lots)), key=lambda i: lots[i]['env'], reverse=True)
            for rank, h_idx in enumerate(hero_sorted[:2]):
                target_mh = int(ground_y - (5 if rank == 0 else 7)) if not small else int(ground_y - 4)
                lots[h_idx]['metro_h'] = max(lots[h_idx]['metro_h'], target_mh)
                lots[h_idx]['deco_h'] = max(lots[h_idx]['deco_h'], target_mh - (2 if not small else 1))
                lots[h_idx]['has_spire'] = True
                lots[h_idx]['spire_h'] = (4 if rank == 0 else 3) if not small else 2
                lots[h_idx]['solar_ring'] = not small

            # Designate 3 well-spaced cottages for Epoch 0
            cottage_indices: list[int] = []
            cottage_order = [i for i in range(len(lots)) if i != early_idx]
            rng.shuffle(cottage_order)
            target_cottages = 3 if not small else 2
            for idx in cottage_order:
                cx = lots[idx]['x0'] + lots[idx]['w'] * 0.5
                if any(abs(cx - (lots[ci]['x0'] + lots[ci]['w'] * 0.5)) < (10 if not small else 6)
                       for ci in cottage_indices):
                    continue
                cottage_indices.append(idx)
                lots[idx]['has_cottage'] = True
                lots[idx]['cottage_start'] = 0.04 + 0.14 * (len(cottage_indices) - 1)
                if len(cottage_indices) >= target_cottages:
                    break

            # Designate 4-5 vivid Neon Billboards on well-spaced foreground towers (guaranteed cyan, magenta, amber, mint!)
            neon_candidates = sorted(
                range(len(lots)),
                key=lambda i: lots[i]['metro_h'] + (1.4 if lots[i]['w'] >= 4 else 0.0),
                reverse=True,
            )
            neon_chosen: list[int] = []
            max_neons = 5 if not small else 3
            for idx in neon_candidates:
                lt = lots[idx]
                if lt['metro_h'] < (8 if not small else 5):
                    continue
                cx = lt['x0'] + lt['w'] * 0.5
                if any(abs(cx - (lots[ni]['x0'] + lots[ni]['w'] * 0.5)) < (8 if not small else 5)
                       for ni in neon_chosen):
                    continue
                # Cycle through Cyan, Magenta, Amber, Mint first so every Neon Metropolis pops!
                pal = self._NEON_PALETTES[len(neon_chosen) % len(self._NEON_PALETTES)]
                if lt['w'] >= 5:
                    sw = rng.choice([3, 4])
                    sh = rng.choice([2, 3])
                    mode = rng.choice(['marquee', 'bars', 'pulse'])
                elif lt['w'] == 4:
                    sw = 3
                    sh = rng.choice([2, 3])
                    mode = rng.choice(['marquee', 'pulse', 'bars'])
                else:
                    sw = 2
                    sh = 3 if not small else 2
                    mode = 'vertical'

                sign_y_off = rng.randint(2, max(2, min(4, lt['metro_h'] - sh - 2)))
                lt['neon'] = {
                    'sw': min(sw, lt['w']),
                    'sh': sh,
                    'x_off': max(0, (lt['w'] - min(sw, lt['w'])) // 2),
                    'y_off': sign_y_off,
                    'col_a': pal[0],
                    'col_b': pal[1],
                    'mode': mode,
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'speed': rng.uniform(3.2, 5.6),
                }
                neon_chosen.append(idx)
                if len(neon_chosen) >= max_neons:
                    break

            # Dynamic construction cranes smoothly tied to hero building windows
            self.__cranes: list[dict[str, Any]] = []
            # Crane 0: Warm-up hook active crane on early_idx (0.52..1.48)
            self.__cranes.append({
                'lot_idx': early_idx,
                'start_era': 0.52,
                'end_era': 1.48,
                'jib_dir': 1 if lots[early_idx]['x0'] < w * 0.55 else -1,
                'jib_len': 6 if not small else 4,
                'mast_extra': 5 if not small else 3,
                'phase': rng.uniform(0.0, 2.0 * math.pi),
                'weld_timer': 0.04,
            })

            # Crane 1: Town expansion crane (1.05..1.98)
            c1_cands = [i for i in range(len(lots)) if i != early_idx and i != ct_idx]
            if c1_cands:
                c1_idx = rng.choice(c1_cands)
                self.__cranes.append({
                    'lot_idx': c1_idx,
                    'start_era': 1.05,
                    'end_era': 1.98,
                    'jib_dir': -1 if lots[c1_idx]['x0'] > w * 0.45 else 1,
                    'jib_len': 6 if not small else 4,
                    'mast_extra': 5 if not small else 3,
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'weld_timer': 0.14,
                })

            # Cranes 2 & 3: Art Deco skyscraper boom cranes (1.92..3.08)
            if len(hero_sorted) >= 2:
                for k, (s_era, e_era) in enumerate(((1.92, 2.86), (2.22, 3.08))):
                    t_idx = hero_sorted[k]
                    self.__cranes.append({
                        'lot_idx': t_idx,
                        'start_era': s_era,
                        'end_era': e_era,
                        'jib_dir': 1 if (k == 0 and lots[t_idx]['x0'] < w * 0.62) else -1,
                        'jib_len': 7 if not small else 4,
                        'mast_extra': 5 if not small else 3,
                        'phase': rng.uniform(0.0, 2.0 * math.pi),
                        'weld_timer': 0.12,
                    })

            # Graceful Solarpunk Sky-Bridges spanning across open gaps between neighboring towers!
            self.__sky_bridges: list[dict[str, Any]] = []
            for i in range(len(lots) - 1):
                la = lots[i]
                lb = lots[i + 1]
                shared_h = min(la['metro_h'], lb['metro_h'])
                gap_w = lb['x0'] - (la['x0'] + la['w'])
                if shared_h >= (8 if not small else 5) and (gap_w >= 2 or rng.random() < 0.65):
                    bridge_h = int(round(shared_h * rng.uniform(0.58, 0.78)))
                    bridge_y = self.__promenade_y - bridge_h
                    if abs(bridge_y - self.__viaduct_y) <= 2:
                        bridge_y = max(5, self.__viaduct_y - 4)
                    self.__sky_bridges.append({
                        'x0': la['x0'] + la['w'] - 1,
                        'x1': lb['x0'],
                        'y': bridge_y,
                        'delay': rng.uniform(4.02, 4.30),
                        'phase': rng.uniform(0.0, 2.0 * math.pi),
                    })
            if not small and len(self.__sky_bridges) < 3 and len(lots) >= 4:
                for i in range(1, min(len(lots) - 1, 5)):
                    la = lots[i]
                    lb = lots[i + 1]
                    by = max(6, min(self.__viaduct_y - 4, self.__promenade_y - min(la['metro_h'], lb['metro_h']) + 2))
                    self.__sky_bridges.append({
                        'x0': la['x0'] + la['w'] - 1,
                        'x1': lb['x0'],
                        'y': by,
                        'delay': 4.06 + 0.08 * i,
                        'phase': rng.uniform(0.0, 2.0 * math.pi),
                    })

        self.__lots = lots

        # 2. Background silhouette skyline towers (lower than hero peaks so sky breathes cleanly!)
        self.__bg_towers: list[dict[str, Any]] = []
        num_bg = 7 if not small else 4
        for i in range(num_bg):
            bx = int(round((i + rng.uniform(0.15, 0.75)) * (w / float(num_bg))))
            bw = rng.randint(3, 5) if not small else rng.randint(2, 3)
            bx = max(1, min(w - bw - 1, bx))
            cx_n = (bx + bw * 0.5) / float(w)
            b_env = 0.25 + 0.52 * math.exp(-((cx_n - 0.50) / 0.30) ** 2)
            bh = min(ground_y - 8, max(5, int(round((ground_y - 6) * b_env * rng.uniform(0.76, 1.02)))))
            self.__bg_towers.append({
                'x0': bx,
                'w': bw,
                'max_h': bh,
                'start_era': rng.uniform(1.70, 2.35),
                'reclaim_start': rng.uniform(5.12, 5.42),
                'phase': rng.uniform(0.0, 2.0 * math.pi),
            })

        # 3. Waterfront streetlamps along promenade (y = ground_y - 2)
        self.__lamps: list[int] = []
        lamp_step = 7 if not small else 6
        for lx in range(3, w - 2, lamp_step):
            self.__lamps.append(lx)

        # 4. Solarpunk wind-turbines atop outer lower spires (clean silhouette against blue sky!)
        self.__turbines: list[dict[str, Any]] = []
        if lots:
            t_cands = [0, len(lots) - 1]
            for ti in t_cands:
                lt = lots[ti]
                self.__turbines.append({
                    'lot_idx': ti,
                    'x': lt['x0'] + lt['w'] * 0.5,
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'speed': rng.uniform(2.8, 4.0),
                })

    # ------------------------------------------------------------------
    # MAIN TICK & SIMULATION UPDATES
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        self.__cycle_time += dt

        cycle_total = 6.0 * self.__era_duration
        if self.__cycle_time >= cycle_total:
            self.__cycle_time -= cycle_total
            self.__civilization_idx += 1
            self.__build_civilization(seed=random.randint(1, 10**6), use_existing_hills=False)

        era_pos = self.__cycle_time / self.__era_duration

        zenith, mid, horizon, star_vis, sun_vis, moon_vis, night_lit = self.__sample_sky(era_pos)

        self.__update_particles_and_traffic(dt, era_pos)

        # --- RENDER PASS 1: ABOVE-WATER WORLD (y = 0 .. ground_y - 1) ---
        self.__canvas[:] = 0.0

        self.__render_sky_and_celestials(era_pos, zenith, mid, horizon, star_vis, sun_vis, moon_vis)
        self.__render_clouds(era_pos, horizon, sun_vis)
        self.__render_fireworks()
        self.__render_birds_and_blimp(era_pos)
        self.__render_hills(era_pos, horizon, night_lit)
        self.__render_bg_skyline(era_pos, horizon, night_lit)
        self.__render_foreground_city(era_pos, night_lit)
        self.__render_sky_bridges_and_turbines(era_pos)
        # Render elevated sky-viaduct & monorail cleanly along the waterfront skyway!
        self.__render_viaduct_and_monorail(era_pos, night_lit)
        self.__render_cranes_and_sparks(era_pos)
        self.__render_smoke()
        self.__render_promenade_and_street(era_pos, night_lit)
        self.__render_flyers(era_pos)
        self.__render_reclaim_mist(era_pos, horizon)

        # --- RENDER PASS 2: REAL-TIME RIPPLED HARBOR REFLECTION (y = ground_y .. h - 1) ---
        self.__render_water_reflection(horizon, sun_vis, moon_vis, night_lit)

        # --- RENDER PASS 3: FOREGROUND DOCK PILINGS & FIREFLIES ---
        self.__render_dock_foreground(era_pos)
        self.__render_fireflies(era_pos)

        frame = np.clip(self.__canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __sample_sky(self, era_pos: float):
        kfs = self._SKY_KEYFRAMES
        p = _clamp(era_pos, 0.0, 6.0)
        for i in range(len(kfs) - 1):
            p0, z0, m0, h0, s0, sn0, mn0, nl0 = kfs[i]
            p1, z1, m1, h1, s1, sn1, mn1, nl1 = kfs[i + 1]
            if p0 <= p <= p1:
                u = (p - p0) / max(1e-6, p1 - p0)
                u = u * u * (3.0 - 2.0 * u)
                zenith = np.array(_lerp_rgb(z0, z1, u), dtype=np.float64)
                mid = np.array(_lerp_rgb(m0, m1, u), dtype=np.float64)
                horizon = np.array(_lerp_rgb(h0, h1, u), dtype=np.float64)
                star_vis = s0 * (1.0 - u) + s1 * u
                sun_vis = sn0 * (1.0 - u) + sn1 * u
                moon_vis = mn0 * (1.0 - u) + mn1 * u
                night_lit = nl0 * (1.0 - u) + nl1 * u
                return zenith, mid, horizon, star_vis, sun_vis, moon_vis, night_lit
        _, z, m, h, s, sn, mn, nl = kfs[0]
        return (
            np.array(z, dtype=np.float64),
            np.array(m, dtype=np.float64),
            np.array(h, dtype=np.float64),
            s,
            sn,
            mn,
            nl,
        )

    def __lot_height(self, lt: dict[str, Any], era_pos: float) -> float:
        """Compute smooth continuous building height (pixels above promenade) for a lot."""
        h_town = lt['town_h'] * _smoothstep(lt['town_start'], lt['town_start'] + 0.42, era_pos)
        h_deco = (lt['deco_h'] - lt['town_h']) * _smoothstep(lt['deco_start'], lt['deco_start'] + 0.48, era_pos)
        h_metro = (lt['metro_h'] - lt['deco_h']) * _smoothstep(lt['metro_start'], lt['metro_start'] + 0.42, era_pos)
        base_h = h_town + h_deco + h_metro

        if era_pos > lt['reclaim_start']:
            rec = _smoothstep(lt['reclaim_start'], lt['reclaim_start'] + 0.36, era_pos)
            base_h *= (1.0 - rec)
        return base_h

    def __update_particles_and_traffic(self, dt: float, era_pos: float):
        w = self.__w
        h = self.__h
        ground_y = self.__ground_y

        # 1. Clouds drift lazily across the sky
        for cl in self.__clouds:
            cl['x'] += cl['vx'] * dt
            if cl['x'] > w + cl['rx'] + 3.0:
                cl['x'] = -cl['rx'] - 2.0

        # 2. Cottage chimney smoke puffs (Epoch 0 & early Epoch 1)
        if era_pos < 1.25:
            for lt in self.__lots:
                if not lt['has_cottage']:
                    continue
                cot_vis = _smoothstep(lt['cottage_start'], lt['cottage_start'] + 0.14, era_pos)
                town_rep = _smoothstep(lt['town_start'], lt['town_start'] + 0.16, era_pos)
                if cot_vis > 0.65 and town_rep < 0.45:
                    lt['smoke_timer'] -= dt
                    if lt['smoke_timer'] <= 0.0:
                        lt['smoke_timer'] = random.uniform(0.36, 0.68)
                        cx = lt['x0'] + (lt['w'] - 1 if lt['chimney_side'] else 0) + 0.3
                        self.__smoke_puffs.append({
                            'x': float(cx),
                            'y': float(self.__promenade_y - (3.2 if h >= 24 else 2.2)),
                            'vx': random.uniform(0.7, 1.5),
                            'vy': random.uniform(-2.2, -1.4),
                            'age': 0.0,
                            'life': random.uniform(1.6, 2.6),
                        })

        alive_smoke: list[dict[str, float]] = []
        for sf in self.__smoke_puffs:
            sf['age'] += dt
            if sf['age'] < sf['life']:
                sf['x'] += (sf['vx'] + 0.45 * math.sin(self.__time * 2.2 + sf['age'] * 3.0)) * dt
                sf['y'] += sf['vy'] * dt
                alive_smoke.append(sf)
        self.__smoke_puffs = alive_smoke

        # 3. Welding sparks from active tower cranes (frequent, bright cyan-white flashes!)
        for cr in self.__cranes:
            if cr['start_era'] + 0.05 <= era_pos <= cr['end_era'] - 0.05:
                cr['weld_timer'] -= dt
                if cr['weld_timer'] <= 0.0:
                    cr['weld_timer'] = random.uniform(0.14, 0.30)
                    lt = self.__lots[cr['lot_idx']]
                    bh = self.__lot_height(lt, era_pos)
                    top_y = float(self.__promenade_y) - max(1.0, bh)
                    wx = lt['x0'] + random.uniform(0.3, max(0.6, lt['w'] - 0.3))
                    self.__weld_sparks.append({
                        'x': wx,
                        'y': top_y,
                        'vx': 0.0,
                        'vy': 0.0,
                        'age': 0.0,
                        'life': random.uniform(0.14, 0.24),
                        'core': True,
                    })
                    n_sp = 5 if w >= 48 else 2
                    for _ in range(n_sp):
                        ang = random.uniform(-math.pi * 0.92, -math.pi * 0.08)
                        spd = random.uniform(3.4, 7.8)
                        self.__weld_sparks.append({
                            'x': wx,
                            'y': top_y,
                            'vx': math.cos(ang) * spd,
                            'vy': math.sin(ang) * spd,
                            'age': 0.0,
                            'life': random.uniform(0.26, 0.48),
                            'core': False,
                        })

        alive_weld: list[dict[str, Any]] = []
        for sp in self.__weld_sparks:
            sp['age'] += dt
            if sp['age'] < sp['life']:
                if not sp['core']:
                    sp['x'] += sp['vx'] * dt
                    sp['y'] += sp['vy'] * dt
                    sp['vy'] += 16.0 * dt
                alive_weld.append(sp)
        self.__weld_sparks = alive_weld

        # 4. Elevated monorail movement (active from Epoch 2.28 through Epoch 4)
        mono = self.__monorail
        viaduct_ready = _smoothstep(2.12, 2.34, era_pos) * (1.0 - _smoothstep(5.05, 5.25, era_pos))
        if viaduct_ready > 0.72:
            if not mono['active']:
                mono['cooldown'] -= dt
                if mono['cooldown'] <= 0.0:
                    mono['active'] = True
                    mono['dir'] = -mono['dir']
                    mono['x'] = -2.0 if mono['dir'] > 0 else float(w + 2)
                    base_spd = 15.8 if (2.95 <= era_pos <= 4.05) else 11.8
                    mono['speed'] = base_spd * (w / 64.0)
            else:
                mono['x'] += mono['dir'] * mono['speed'] * dt
                tail_x = mono['x'] - mono['dir'] * mono['length']
                if (mono['dir'] > 0 and tail_x > w + 4) or (mono['dir'] < 0 and tail_x < -4):
                    mono['active'] = False
                    mono['cooldown'] = random.uniform(0.85, 1.75)
        elif mono['active']:
            mono['x'] += mono['dir'] * mono['speed'] * dt
            tail_x = mono['x'] - mono['dir'] * mono['length']
            if (mono['dir'] > 0 and tail_x > w + 4) or (mono['dir'] < 0 and tail_x < -4):
                mono['active'] = False

        # 5. Street traffic & Neon flying traffic
        for car in self.__street_cars:
            car['x'] = (car['x'] + car['dir'] * car['speed'] * dt) % float(w)

        for fl in self.__flyers:
            fl['x'] = (fl['x'] + fl['dir'] * fl['speed'] * dt) % float(w)

        # 6. Birds & Solarpunk airship-blimp
        for bd in self.__birds:
            bd['x'] = (bd['x'] + bd['vx'] * dt) % float(w + 8)
            bd['phase'] += dt * 7.5

        self.__blimp['x'] += self.__blimp['vx'] * dt
        if self.__blimp['x'] > w + 10.0:
            self.__blimp['x'] = -10.0
        self.__blimp['phase'] += dt * 1.4

        # 7. Celebratory Fireworks in Epoch 3 (Neon Metropolis)
        self.__fw_flash = max(0.0, self.__fw_flash - dt * 2.4)
        if self.__fw_schedule_idx < len(self.__fw_schedule):
            if era_pos >= self.__fw_schedule[self.__fw_schedule_idx]:
                self.__launch_firework(self.__fw_schedule_idx)
                self.__fw_schedule_idx += 1

        alive_rockets: list[dict[str, Any]] = []
        for rk in self.__fw_rockets:
            rk['age'] += dt
            rk['prev_x'] = rk['x']
            rk['prev_y'] = rk['y']
            rk['x'] += rk['vx'] * dt
            rk['y'] += rk['vy'] * dt
            rk['vy'] += 10.0 * dt
            if rk['y'] <= rk['apex_y'] or rk['vy'] >= -1.0:
                self.__burst_firework(rk)
            else:
                alive_rockets.append(rk)
        self.__fw_rockets = alive_rockets

        alive_fw: list[dict[str, Any]] = []
        for sp in self.__fw_sparks:
            sp['age'] += dt
            if sp['age'] < sp['life']:
                sp['prev_x'] = sp['x']
                sp['prev_y'] = sp['y']
                sp['x'] += sp['vx'] * dt
                sp['y'] += sp['vy'] * dt
                sp['vx'] *= (1.0 - 1.35 * dt)
                sp['vy'] = sp['vy'] * (1.0 - 1.30 * dt) + 4.2 * dt
                alive_fw.append(sp)
        self.__fw_sparks = alive_fw

        # 8. Fireflies / floating botanical spores
        for ff in self.__fireflies:
            ff['x'] += (ff['vx'] + 0.8 * math.sin(self.__time * 1.4 + ff['phase'])) * dt
            ff['y'] += (ff['vy'] + 0.5 * math.cos(self.__time * 1.9 + ff['phase'])) * dt
            if ff['x'] < 1.0 or ff['x'] > w - 2.0:
                ff['vx'] = -ff['vx']
                ff['x'] = _clamp(ff['x'], 1.0, float(w - 2))
            if ff['y'] < ground_y * 0.36 or ff['y'] > h - 2.0:
                ff['vy'] = -ff['vy']
                ff['y'] = _clamp(ff['y'], ground_y * 0.36, float(h - 2))

    def __launch_firework(self, idx: int):
        w = self.__w
        sky_h = self.__ground_y
        # Alternate bursts over left, center, and right open sky pockets above the skyline!
        zones = (0.20, 0.78, 0.48, 0.26, 0.72)
        zx = zones[idx % len(zones)]
        launch_x = _clamp(w * zx + random.uniform(-3.0, 3.0), w * 0.14, w * 0.86)
        apex_x = _clamp(launch_x + random.uniform(-3.5, 3.5), w * 0.14, w * 0.86)
        apex_y = random.uniform(max(2.0, sky_h * 0.12), max(3.5, sky_h * 0.25))
        flight_t = random.uniform(0.45, 0.62)
        start_y = float(sky_h - 4)
        vy = (apex_y - start_y - 0.5 * 10.0 * flight_t * flight_t) / flight_t
        vx = (apex_x - launch_x) / flight_t
        pal = self._FIREWORK_PALETTES[idx % len(self._FIREWORK_PALETTES)]
        self.__fw_rockets.append({
            'x': launch_x,
            'y': start_y,
            'prev_x': launch_x,
            'prev_y': start_y,
            'vx': vx,
            'vy': vy,
            'apex_y': apex_y,
            'age': 0.0,
            'palette': pal,
        })

    def __burst_firework(self, rocket: dict[str, Any]):
        cx, cy = rocket['x'], rocket['y']
        core_col, tail_col = rocket['palette']
        self.__fw_flash = 1.0
        self.__fw_flash_pos = (cx, cy)
        self.__fw_flash_col = np.array(core_col, dtype=np.float64)

        count = 24 if self.__w >= 48 else 12
        max_spd = max(7.5, min(self.__w, self.__h) * 0.44)
        for i in range(count):
            ang = (2.0 * math.pi * i) / count + random.uniform(-0.10, 0.10)
            ring = 1.0 if (i % 2 == 0) else 0.54
            spd = max_spd * ring * random.uniform(0.86, 1.12)
            self.__fw_sparks.append({
                'x': cx,
                'y': cy,
                'prev_x': cx,
                'prev_y': cy,
                'vx': math.cos(ang) * spd,
                'vy': math.sin(ang) * spd * 0.85,
                'age': 0.0,
                'life': random.uniform(1.15, 1.65),
                'core_col': core_col,
                'tail_col': tail_col,
            })

    # ------------------------------------------------------------------
    # RENDER PASSES (ABOVE WATER)
    # ------------------------------------------------------------------

    def __render_sky_and_celestials(
        self,
        era_pos: float,
        zenith: np.ndarray,
        mid: np.ndarray,
        horizon: np.ndarray,
        star_vis: float,
        sun_vis: float,
        moon_vis: float,
    ):
        sky_h = self.__ground_y
        w = self.__w
        t = self.__sky_t
        upper = np.clip(t * 2.0, 0.0, 1.0)[:, :, np.newaxis]
        lower = np.clip((t - 0.5) * 2.0, 0.0, 1.0)[:, :, np.newaxis]

        sky = np.where(
            t[:, :, np.newaxis] < 0.5,
            zenith * (1.0 - upper) + mid * upper,
            mid * (1.0 - lower) + horizon * lower,
        )
        sky = np.broadcast_to(sky, (sky_h, w, 3)).copy()

        # Subtle neon urban skyglow rising behind the metropolis in Epoch 3
        neon_glow = _smoothstep(2.65, 3.25, era_pos) * (1.0 - _smoothstep(3.85, 4.25, era_pos))
        if neon_glow > 0.01:
            glow_band = np.clip((t - 0.35) / 0.65, 0.0, 1.0) ** 1.65
            wave_hue = 0.5 + 0.5 * np.sin(self.__sky_x * 0.11 + self.__time * 0.35)
            c_cyan = np.array([10.0, 46.0, 74.0])
            c_mag = np.array([60.0, 12.0, 56.0])
            urban_rgb = c_cyan * wave_hue[:, :, np.newaxis] + c_mag * (1.0 - wave_hue)[:, :, np.newaxis]
            sky = sky + urban_rgb * (glow_band * neon_glow * 0.62)[:, :, np.newaxis]

        # Warm diagonal sunbeams during radiant Solarpunk morning (Epoch 4)
        solar_rays = _smoothstep(4.25, 4.65, era_pos) * (1.0 - _smoothstep(4.92, 5.20, era_pos))
        if solar_rays > 0.02:
            beam_coord = self.__sky_x * 0.16 + self.__sky_y * 0.26 - self.__time * 0.25
            shafts = np.clip(np.sin(beam_coord) * 0.65 + 0.35, 0.0, 1.0) ** 3.0
            sky = sky + np.array([255.0, 232.0, 154.0]) * (shafts * (1.0 - t * 0.45) * solar_rays * 0.20)[:, :, np.newaxis]

        # Firework sky bloom illumination
        if self.__fw_flash > 0.02:
            fx, fy = self.__fw_flash_pos
            d2 = (self.__sky_x - fx) ** 2 + (self.__sky_y - fy) ** 2
            bloom = np.exp(-d2 / max(18.0, (w * 0.14) ** 2)) * (self.__fw_flash ** 1.5) * 0.48
            sky = sky + self.__fw_flash_col * bloom[:, :, np.newaxis]

        self.__canvas[:sky_h, :, :] = sky

        # Twinkling stars
        if star_vis > 0.04:
            now = self.__time
            for st in self.__stars:
                tw = 0.58 + 0.42 * math.sin(now * st['speed'] + st['phase'])
                b = st['base_b'] * tw * star_vis
                c = st['col']
                self.__canvas[st['y'], st['x'], 0] += c[0] * b
                self.__canvas[st['y'], st['x'], 1] += c[1] * b
                self.__canvas[st['y'], st['x'], 2] += c[2] * b

        # Glowing Sun (arches across morning/afternoon and solarpunk dawn)
        if sun_vis > 0.03:
            if era_pos < 2.2:
                arc = _clamp(era_pos / 2.0, 0.0, 1.0)
                sun_x = w * (0.14 + 0.72 * arc)
                sun_y = max(2.2, sky_h * (0.46 - 0.30 * math.sin(arc * math.pi)))
            else:
                arc = _clamp((era_pos - 4.0) / 1.4, 0.0, 1.0)
                sun_x = w * (0.14 + 0.68 * arc)
                sun_y = max(2.2, sky_h * (0.40 - 0.24 * math.sin(arc * math.pi * 0.85)))
            self.__celestial_x = sun_x
            d2 = (self.__sky_x - sun_x) ** 2 + (self.__sky_y - sun_y) ** 2
            dist = np.sqrt(d2)
            sun_r = max(1.3, min(w, self.__h) * 0.062)
            halo = np.exp(-d2 / max(14.0, (w * 0.11) ** 2)) * sun_vis * 0.46
            disk = np.clip((sun_r + 0.65 - dist) / 0.9, 0.0, 1.0) * sun_vis
            warm = np.array([255.0, 214.0, 128.0])
            core = np.array([255.0, 248.0, 212.0])
            self.__canvas[:sky_h, :, :] += warm * halo[:, :, np.newaxis]
            a = disk[:, :, np.newaxis]
            self.__canvas[:sky_h, :, :] = self.__canvas[:sky_h, :, :] * (1.0 - a) + core * a

        # Luminous Crescent Moon (twilight, neon midnight & poetic overgrown twilight)
        if moon_vis > 0.03:
            if era_pos < 4.5:
                m_arc = _clamp((era_pos - 2.0) / 2.2, 0.0, 1.0)
                moon_x = w * (0.82 - 0.58 * m_arc)
                moon_y = max(2.2, sky_h * (0.26 - 0.11 * math.sin(m_arc * math.pi)))
            else:
                moon_x = w * 0.82
                moon_y = max(2.2, sky_h * 0.20)
            self.__celestial_x = moon_x
            dx = self.__sky_x - moon_x
            dy = self.__sky_y - moon_y
            dist = np.sqrt(dx * dx + dy * dy)
            mr = max(1.2, min(w, self.__h) * 0.058)
            halo = np.exp(-(dx * dx + dy * dy) / max(12.0, (w * 0.09) ** 2)) * moon_vis * 0.24
            self.__canvas[:sky_h, :, :] += np.array([175.0, 200.0, 245.0]) * halo[:, :, np.newaxis]
            disk = np.clip((mr + 0.55 - dist) / 0.85, 0.0, 1.0)
            cut = np.sqrt((dx - mr * 0.55) ** 2 + (dy + mr * 0.12) ** 2)
            cres = disk * np.clip((cut - mr * 0.78) / 0.70, 0.06, 1.0) * moon_vis
            a = cres[:, :, np.newaxis]
            self.__canvas[:sky_h, :, :] = (
                self.__canvas[:sky_h, :, :] * (1.0 - a)
                + np.array([242.0, 246.0, 255.0]) * a
            )

    def __render_clouds(self, era_pos: float, horizon: np.ndarray, sun_vis: float):
        sky_h = self.__ground_y
        cloud_alpha = 0.18 + 0.34 * sun_vis + 0.14 * _smoothstep(5.2, 5.9, era_pos)
        cloud_col = horizon * 0.55 + np.array([112.0, 118.0, 128.0]) * (0.35 + 0.65 * sun_vis)
        for cl in self.__clouds:
            dx = (self.__sky_x - cl['x']) / max(1.0, cl['rx'])
            dy = (self.__sky_y - cl['y']) / max(1.0, cl['ry'])
            blob = np.clip(1.0 - (dx * dx + dy * dy), 0.0, 1.0) ** 1.35
            a = (blob * cloud_alpha)[:, :, np.newaxis]
            self.__canvas[:sky_h, :, :] = self.__canvas[:sky_h, :, :] * (1.0 - a) + cloud_col * a

    def __render_fireworks(self):
        sky_h = self.__ground_y
        for rk in self.__fw_rockets:
            self.__add_subpixel(rk['x'], rk['y'], (255.0, 246.0, 205.0), sky_h)
            mx = 0.5 * (rk['x'] + rk['prev_x'])
            my = 0.5 * (rk['y'] + rk['prev_y'])
            self.__add_subpixel(mx, my, (255.0, 174.0, 72.0), sky_h)

        for sp in self.__fw_sparks:
            u = sp['age'] / sp['life']
            fade = max(0.0, (1.0 - u) ** 1.15)
            twinkle = 0.80 + 0.20 * math.sin(self.__time * 28.0 + sp['vx'] * 2.0)
            col = _lerp_rgb(sp['core_col'], sp['tail_col'], min(1.0, u * 1.25))
            b = fade * twinkle * 1.18
            self.__add_subpixel(sp['x'], sp['y'], (col[0] * b, col[1] * b, col[2] * b), sky_h)
            tb = b * 0.52
            self.__add_subpixel(sp['prev_x'], sp['prev_y'], (col[0] * tb, col[1] * tb, col[2] * tb), sky_h)

    def __render_birds_and_blimp(self, era_pos: float):
        sky_h = self.__ground_y
        bird_vis = (
            (1.0 - _smoothstep(1.05, 1.45, era_pos))
            + _smoothstep(4.20, 4.50, era_pos) * (1.0 - _smoothstep(5.32, 5.62, era_pos))
        )
        bird_vis = _clamp(bird_vis, 0.0, 1.0)
        if bird_vis > 0.05:
            solar_w = _smoothstep(3.8, 4.4, era_pos)
            b_col = _lerp_rgb((36.0, 52.0, 74.0), (252.0, 254.0, 255.0), solar_w)
            for bd in self.__birds:
                bx = bd['x'] - 4.0
                by = bd['y'] + math.sin(bd['phase'] * 0.35) * bd['amp']
                wing_up = math.sin(bd['phase']) > 0.0
                ix, iy = int(round(bx)), int(round(by))
                if 0 <= ix < self.__w and 0 <= iy < sky_h:
                    self.__blend_px(ix, iy, b_col, 0.88 * bird_vis)
                wy = iy - 1 if wing_up else iy
                if self.__w >= 48:
                    for ox in (-1, 1):
                        if 0 <= ix + ox < self.__w and 0 <= wy < sky_h:
                            self.__blend_px(ix + ox, wy, b_col, 0.58 * bird_vis)

        # Graceful Solarpunk Airship-Blimp gliding across upper sky in Epoch 4
        blimp_vis = _smoothstep(4.12, 4.42, era_pos) * (1.0 - _smoothstep(4.92, 5.20, era_pos))
        if blimp_vis > 0.04 and self.__w >= 48:
            bx = int(round(self.__blimp['x']))
            by = int(round(self.__blimp['y'] + 0.55 * math.sin(self.__blimp['phase'])))
            hull_hi = (252.0, 246.0, 224.0)
            hull_lo = (212.0, 188.0, 134.0)
            gold_fin = (255.0, 206.0, 68.0)
            for ox in (-2, -1, 0, 1, 2):
                px = bx + ox
                if 0 <= px < self.__w and 0 <= by < sky_h:
                    col = hull_hi if ox >= 0 else hull_lo
                    self.__blend_px(px, by, col, 0.94 * blimp_vis)
                if abs(ox) <= 1 and 0 <= px < self.__w and 0 <= by - 1 < sky_h:
                    self.__blend_px(px, by - 1, hull_hi, 0.84 * blimp_vis)
            if 0 <= bx - 3 < self.__w and 0 <= by < sky_h:
                self.__blend_px(bx - 3, by, gold_fin, 0.88 * blimp_vis)
            if 0 <= bx < self.__w and 0 <= by + 1 < sky_h:
                self.__blend_px(bx, by + 1, (108.0, 86.0, 62.0), 0.82 * blimp_vis)

    def __render_hills(self, era_pos: float, horizon: np.ndarray, night_lit: float):
        """Rolling emerald riverside hills that morph smoothly into the next civilization near 6.0."""
        w = self.__w
        ground_y = self.__ground_y

        morph = _smoothstep(5.78, 6.00, era_pos)
        hills = self.__hill_profile * (1.0 - morph) + self.__next_hill_profile * morph

        day_hi = (66.0, 158.0, 74.0)
        day_lo = (36.0, 108.0, 56.0)
        night_hi = (14.0, 28.0, 40.0)
        night_lo = (9.0, 18.0, 30.0)

        hi_col = np.array(_lerp_rgb(day_hi, night_hi, night_lit), dtype=np.float64)
        lo_col = np.array(_lerp_rgb(day_lo, night_lo, night_lit), dtype=np.float64)
        crest_col = hi_col * 0.78 + horizon * 0.22

        for x in range(w):
            top_y = max(2, ground_y - int(round(hills[x])))
            if top_y < ground_y:
                self.__canvas[top_y, x] = crest_col
                if top_y + 1 < ground_y:
                    self.__canvas[top_y + 1:ground_y, x] = lo_col

    def __render_bg_skyline(self, era_pos: float, horizon: np.ndarray, night_lit: float):
        """Midground silhouette towers behind foreground gaps for rich metropolitan depth."""
        if era_pos < 1.70 or era_pos > 5.88:
            return

        ground_y = self.__ground_y
        solar_w = _smoothstep(4.00, 4.55, era_pos)
        reclaim_w = _smoothstep(5.00, 5.55, era_pos)

        base_day = _lerp_rgb((82.0, 98.0, 126.0), (118.0, 152.0, 156.0), solar_w)
        base_night = (13.0, 17.0, 34.0)
        body_col = np.array(_lerp_rgb(base_day, base_night, night_lit), dtype=np.float64)
        body_col = body_col * 0.76 + horizon * 0.24
        if reclaim_w > 0.05:
            moss_bg = np.array([26.0, 58.0, 48.0]) * (1.0 - 0.35 * night_lit)
            body_col = body_col * (1.0 - 0.55 * reclaim_w) + moss_bg * (0.55 * reclaim_w)

        now = self.__time
        win_vis = night_lit * (1.0 - reclaim_w * 0.90)
        for bt in self.__bg_towers:
            grow = _smoothstep(bt['start_era'], bt['start_era'] + 0.55, era_pos)
            rec = _smoothstep(bt['reclaim_start'], bt['reclaim_start'] + 0.34, era_pos)
            bh = int(round(bt['max_h'] * grow * (1.0 - rec)))
            if bh <= 1:
                continue
            x0 = bt['x0']
            x1 = min(self.__w, x0 + bt['w'])
            y0 = max(2, ground_y - bh)
            self.__canvas[y0:ground_y, x0:x1] = body_col

            if win_vis > 0.28:
                for wy in range(y0 + 1, ground_y - 1, 2):
                    for wx in range(x0, x1, 2):
                        hval = math.sin(wx * 12.7 + wy * 31.1 + bt['phase'])
                        if hval > 0.22:
                            tw = 0.72 + 0.28 * math.sin(now * 1.4 + wx + wy)
                            wcol = (132.0, 112.0, 74.0) if hval > 0.54 else (68.0, 112.0, 142.0)
                            b = 0.44 * win_vis * tw
                            self.__canvas[wy, wx] = self.__canvas[wy, wx] * (1.0 - b) + np.array(wcol) * b

    def __render_viaduct_and_monorail(self, era_pos: float, night_lit: float):
        """Foreground elevated sky-viaduct and sleek illuminated monorail gliding cleanly across the city!"""
        build_u = _smoothstep(2.00, 2.34, era_pos)
        reclaim_fade = 1.0 - _smoothstep(5.36, 5.70, era_pos)
        if build_u <= 0.01 or reclaim_fade <= 0.01:
            return

        w = self.__w
        vy = self.__viaduct_y
        ground_y = self.__ground_y
        span_end = int(round(w * build_u))

        solar_w = _smoothstep(4.05, 4.55, era_pos)
        reclaim_w = _smoothstep(5.00, 5.55, era_pos)
        neon_u = _smoothstep(2.90, 3.30, era_pos) * (1.0 - _smoothstep(3.95, 4.25, era_pos))

        deck_day = _lerp_rgb((116.0, 118.0, 132.0), (196.0, 194.0, 168.0), solar_w)
        deck_night = (38.0, 44.0, 68.0)
        deck_col = np.array(_lerp_rgb(deck_day, deck_night, night_lit), dtype=np.float64)
        pier_col = deck_col * 0.65
        if reclaim_w > 0.05:
            vine_tint = np.array([42.0, 118.0, 62.0]) * (1.0 - 0.40 * night_lit)
            deck_col = deck_col * (1.0 - 0.55 * reclaim_w) + vine_tint * (0.55 * reclaim_w)

        # Slender structural piers supporting the elevated skyway
        pier_step = 11 if w >= 48 else 8
        for px in range(5, span_end, pier_step):
            for py in range(vy + 1, self.__promenade_y):
                self.__blend_px(px, py, (pier_col[0], pier_col[1], pier_col[2]), 0.62 * reclaim_fade)

        # Crisp elevated guideway beam + subtle neon cyan/gold rail lights
        for x in range(span_end):
            self.__blend_px(x, vy, (deck_col[0], deck_col[1], deck_col[2]), 0.88 * reclaim_fade)
            if neon_u > 0.08 and (x % 4 == 0):
                self.__add_subpixel(float(x), float(vy), (0.0, 82.0 * neon_u, 110.0 * neon_u), ground_y)
            elif solar_w > 0.25 and reclaim_w < 0.4 and (x % 4 == 2):
                # Tiny emerald planter accents along the solarpunk skyway
                self.__blend_px(x, vy, (56.0, 198.0, 92.0), 0.65 * solar_w * (1.0 - reclaim_w))

        # Bright cyan welding spark at leading edge while viaduct extends across skyline
        if 0.04 < build_u < 0.98 and 0 <= span_end < w:
            pulse = 0.65 + 0.35 * math.sin(self.__time * 24.0)
            self.__add_subpixel(float(span_end), float(vy), (210.0 * pulse, 248.0 * pulse, 255.0 * pulse), ground_y)

        # Sleek illuminated elevated Monorail Train (y = vy - 1)
        mono = self.__monorail
        if mono['active'] and vy - 1 >= 0:
            head_x = mono['x']
            d = mono['dir']
            length = mono['length']
            train_y = vy - 1

            is_solar = _smoothstep(4.05, 4.45, era_pos)

            # Soft headlight beam sweeping ahead of the train
            hl_col = _lerp_rgb((255.0, 224.0, 142.0), (105.0, 248.0, 255.0), neon_u)
            for s in range(1, 5):
                hx = head_x + d * s
                atten = (1.0 - s / 5.0) * (0.48 + 0.42 * night_lit)
                self.__add_subpixel(hx, float(train_y), (hl_col[0] * atten, hl_col[1] * atten, hl_col[2] * atten), ground_y)

            hull_col = _lerp_rgb((58.0, 68.0, 92.0), (236.0, 228.0, 194.0), is_solar)
            win_base = _lerp_rgb((255.0, 218.0, 108.0), (54.0, 248.0, 255.0), neon_u)
            win_base = _lerp_rgb(win_base, (255.0, 226.0, 96.0), is_solar)

            for i in range(length):
                px = head_x - d * i
                if i == 0:
                    col = (255.0, 254.0, 236.0)
                elif i == length - 1:
                    col = (255.0, 42.0, 58.0)
                elif i % 4 == 3:
                    col = (18.0, 22.0, 36.0)
                elif i % 2 == 1:
                    col = win_base
                else:
                    col = hull_col
                self.__blit_subpixel_x(px, train_y, col, 1.0)
                # Warm/cyan bounce light directly onto guideway beneath lit passenger windows
                if i % 2 == 1 and i < length - 1:
                    self.__add_subpixel(px, float(vy), (col[0] * 0.30, col[1] * 0.30, col[2] * 0.30), ground_y)

    def __render_foreground_city(self, era_pos: float, night_lit: float):
        """Render Epoch 0 cottages and Epochs 1..5 evolving skyscrapers, windows, neon, gardens & vines."""
        prom_y = self.__promenade_y
        small = (self.__w < 48) or (self.__h < 24)
        now = self.__time

        deco_blend = _smoothstep(1.92, 2.55, era_pos)
        metro_blend = _smoothstep(2.90, 3.45, era_pos)
        solar_blend = _smoothstep(4.02, 4.62, era_pos)
        vine_grow = _smoothstep(4.22, 4.82, era_pos)
        reclaim_w = _smoothstep(5.00, 5.55, era_pos)

        win_pal_warm = (
            (255.0, 214.0, 108.0),
            (255.0, 238.0, 168.0),
            (255.0, 184.0, 82.0),
            (242.0, 224.0, 178.0),
        )
        win_pal_cyber = (
            (255.0, 212.0, 96.0),
            (92.0, 238.0, 255.0),
            (255.0, 132.0, 212.0),
            (236.0, 246.0, 255.0),
        )

        for lt in self.__lots:
            x0 = lt['x0']
            lw = lt['w']
            bh_f = self.__lot_height(lt, era_pos)

            # 1. Epoch 0 Riverside Cottages
            if lt['has_cottage'] and era_pos < 1.35:
                cot_u = _smoothstep(lt['cottage_start'], lt['cottage_start'] + 0.16, era_pos)
                if cot_u > 0.05 and bh_f < 1.8:
                    self.__render_cottage(lt, cot_u, night_lit)
                    continue

            bh = int(round(bh_f))
            if bh <= 0:
                continue

            top_y = max(3, prom_y - bh)

            # Architectural material palette evolving smoothly across all 6 epochs
            c_day = _lerp_rgb(lt['brick_col'], lt['deco_col'], deco_blend)
            c_day = _lerp_rgb(c_day, (46.0, 60.0, 94.0), metro_blend)
            c_day = _lerp_rgb(c_day, lt['solar_col'], solar_blend)

            c_night = _lerp_rgb(
                (lt['brick_col'][0] * 0.24, lt['brick_col'][1] * 0.23, lt['brick_col'][2] * 0.32 + 12.0),
                lt['metro_col'],
                _clamp(deco_blend * 0.55 + metro_blend * 0.45, 0.0, 1.0),
            )
            c_night = _lerp_rgb(c_night, (68.0, 86.0, 84.0), solar_blend * 0.65)
            facade = _lerp_rgb(c_day, c_night, night_lit)

            if reclaim_w > 0.02:
                # Weathered twilight stone ruins so emerald vines & glowing blossoms pop dramatically!
                ruin_col = _lerp_rgb((84.0, 92.0, 88.0), (28.0, 36.0, 48.0), night_lit)
                facade = _lerp_rgb(facade, ruin_col, reclaim_w * 0.80)

            lit_col = np.array([
                min(255.0, facade[0] * 1.18 + 5.0),
                min(255.0, facade[1] * 1.16 + 5.0),
                min(255.0, facade[2] * 1.15 + 6.0),
            ])
            mid_col = np.array(facade, dtype=np.float64)
            shd_col = np.array([facade[0] * 0.74, facade[1] * 0.76, facade[2] * 0.82])

            # 2. Architectural Silhouette, Gabled Town Roofs, Clocktower Steeple & Deco Setbacks
            roof_style = lt['roof_style']
            is_ct = lt['is_clocktower'] and era_pos < 2.65
            setback_active = (deco_blend > 0.20) and (bh >= (7 if not small else 5))
            town_gable = (not is_ct) and (deco_blend < 0.45) and lt['has_gable'] and (bh >= 4)

            for y in range(top_y, prom_y):
                row_from_top = y - top_y
                lx0 = x0
                lx1 = x0 + lw

                if is_ct:
                    if row_from_top == 0 and lw >= 3:
                        lx0 = x0 + lw // 2
                        lx1 = lx0 + 1
                    elif row_from_top == 1 and lw >= 3:
                        lx0 = x0 + lw // 2
                        lx1 = lx0 + 1
                    elif row_from_top == 2 and lw >= 4:
                        lx0 = x0 + 1
                        lx1 = x0 + lw - 1
                elif town_gable and row_from_top == 0 and lw >= 3:
                    lx0 = x0 + 1
                    lx1 = x0 + lw - 1
                elif setback_active:
                    if roof_style == 'stepped_deco':
                        if row_from_top == 0 and lw >= 4:
                            lx0 = x0 + 1
                            lx1 = x0 + lw - 1
                        elif row_from_top == 1 and lw >= 5:
                            lx0 = x0 + 1
                            lx1 = x0 + lw - 1
                    elif roof_style == 'slanted_cyber':
                        if row_from_top == 0 and lw >= 3:
                            lx0 = x0 + 1
                        elif row_from_top == 1 and lw >= 5:
                            lx0 = x0 + 1
                    elif roof_style == 'twin_spire':
                        if row_from_top <= 1 and lw >= 4:
                            self.__canvas[y, x0] = lit_col
                            self.__canvas[y, x0 + lw - 1] = shd_col
                            continue
                    elif roof_style == 'dome_crown':
                        if row_from_top == 0 and lw >= 3:
                            lx0 = x0 + 1
                            lx1 = x0 + lw - 1

                # Poetic weathered notch on crumbling roof corners in late Epoch 5!
                if reclaim_w > 0.35 and row_from_top == 0 and (lx1 - lx0 >= 3):
                    if (x0 % 2 == 0):
                        lx0 += 1
                    else:
                        lx1 -= 1

                if lx1 <= lx0:
                    continue

                if is_ct and row_from_top <= 1:
                    # Patina copper-teal clocktower steeple spire!
                    spire_c = _lerp_rgb((66.0, 142.0, 134.0), (26.0, 56.0, 64.0), night_lit)
                    self.__canvas[y, lx0:lx1] = np.array(spire_c, dtype=np.float64)
                else:
                    self.__canvas[y, lx0:lx1] = mid_col
                    self.__canvas[y, lx0] = lit_col
                    if lx1 - lx0 >= 3:
                        self.__canvas[y, lx1 - 1] = shd_col

            # Glowing warm/gold parapet trim (Art Deco & Solarpunk crown accent)
            if bh >= 5 and (deco_blend > 0.25 or solar_blend > 0.25):
                trim_a = max(deco_blend * (1.0 - metro_blend * 0.5), solar_blend) * (1.0 - reclaim_w)
                if trim_a > 0.15 and top_y + 1 < prom_y:
                    trim_col = _lerp_rgb((222.0, 186.0, 106.0), (255.0, 218.0, 96.0), solar_blend)
                    for tx in range(x0, x0 + lw):
                        self.__blend_px(tx, top_y + 1, trim_col, 0.36 * trim_a)

            # Active construction steel-girder scaffold top row while rising
            is_rising = (
                (lt['town_start'] <= era_pos <= lt['town_start'] + 0.40)
                or (lt['deco_start'] <= era_pos <= lt['deco_start'] + 0.46)
                or (lt['metro_start'] <= era_pos <= lt['metro_start'] + 0.40)
            )
            if is_rising and era_pos < 3.6 and top_y >= 1:
                girder_col = (218.0, 148.0, 52.0) if night_lit < 0.6 else (158.0, 122.0, 68.0)
                for gx in range(x0, x0 + lw):
                    if (gx - x0) % 2 == 0 or top_y == prom_y - 1:
                        self.__blend_px(gx, top_y, girder_col, 0.85)

            # 3. Iconic Clocktower Glowing Golden Clockface (Epochs 1..2)
            if is_ct and bh >= 5:
                cy = top_y + 3
                cx = x0 + lw // 2
                if 0 <= cy < prom_y:
                    glow = 0.88 + 0.12 * math.sin(now * 2.5)
                    self.__canvas[cy, cx] = np.array([255.0 * glow, 232.0 * glow, 112.0 * glow])

            # 4. Crisp Twinkling Window Grid (plus rich dark teal glass windows in Solarpunk!)
            win_activity = _clamp(0.24 + 0.78 * night_lit, 0.0, 1.0) * (1.0 - reclaim_w * 0.94)
            if bh >= 3:
                w_start_y = top_y + (3 if is_ct else (2 if setback_active else 1))
                win_phases = lt['win_phases']
                win_thresh = lt['win_thresh']
                win_tints = lt['win_tint_idx']
                occ = 0.36 + 0.34 * _smoothstep(1.1, 3.2, era_pos) * (1.0 - reclaim_w)
                if solar_blend > 0.2:
                    occ *= (1.0 - 0.55 * solar_blend)

                for wy in range(w_start_y, prom_y - 1, 2):
                    for col_i in range(lw):
                        if lw >= 4 and (col_i == 0 or col_i == lw - 1) and (col_i % 2 == 0):
                            continue
                        if lw >= 3 and (col_i % 2 == 0) and lw != 3:
                            continue
                        if lw == 3 and col_i != 1:
                            continue
                        wx = x0 + col_i
                        pulse_on = win_thresh[wy, col_i] + 0.16 * math.sin(now * 0.28 + win_phases[wy, col_i])
                        if win_activity > 0.14 and pulse_on < occ:
                            t_idx = int(win_tints[wy, col_i])
                            wcol = _lerp_rgb(win_pal_warm[t_idx], win_pal_cyber[t_idx], metro_blend * (1.0 - solar_blend))
                            if solar_blend > 0.25:
                                wcol = _lerp_rgb(wcol, (255.0, 232.0, 148.0), solar_blend)
                            shimmer = 0.88 + 0.12 * math.sin(now * 2.1 + win_phases[wy, col_i])
                            self.__blend_px(wx, wy, wcol, win_activity * shimmer)
                        elif solar_blend > 0.28 and reclaim_w < 0.55:
                            # Crisp dark architectural teal-glass panes in Solarpunk for high LED readability!
                            self.__blend_px(wx, wy, (36.0, 96.0, 118.0), 0.72 * solar_blend * (1.0 - reclaim_w))

            # 5. Tall Spire Needle, Blinking Aircraft Beacon & Solarpunk Solar-Gold Halo Ring
            if lt['has_spire'] and bh >= (8 if not small else 5) and deco_blend > 0.25:
                sx = x0 + lw // 2
                sp_h = int(round(lt['spire_h'] * _smoothstep(2.10, 2.75, era_pos) * (1.0 - _smoothstep(5.15, 5.48, era_pos))))
                if sp_h > 0:
                    sp_col = _lerp_rgb((118.0, 130.0, 152.0), (255.0, 214.0, 88.0), solar_blend)
                    for sy in range(max(0, top_y - sp_h), top_y):
                        self.__blend_px(sx, sy, sp_col, 0.90)
                    tip_y = max(0, top_y - sp_h)

                    # Blinking red/cyan rooftop aircraft beacon (Epochs 2 & 3)
                    beacon_era = _smoothstep(2.15, 2.55, era_pos) * (1.0 - _smoothstep(4.05, 4.45, era_pos))
                    if beacon_era > 0.05:
                        blink = max(0.0, math.sin(now * 3.1 + lt['beacon_phase'])) ** 2.6
                        if blink > 0.05:
                            bc = lt['beacon_col']
                            b = blink * beacon_era
                            self.__canvas[tip_y, sx] = np.array([
                                min(255.0, self.__canvas[tip_y, sx, 0] + bc[0] * b),
                                min(255.0, self.__canvas[tip_y, sx, 1] + bc[1] * b),
                                min(255.0, self.__canvas[tip_y, sx, 2] + bc[2] * b),
                            ])

                    # Warm Glowing Solar-Gold Spire Ring (Epoch 4 Solarpunk!)
                    if lt['solar_ring'] and solar_blend > 0.15 and reclaim_w < 0.65:
                        ring_vis = solar_blend * (1.0 - reclaim_w * 1.45)
                        ring_y = max(1, top_y - max(1, sp_h // 2))
                        if ring_vis > 0.05:
                            rpulse = 0.80 + 0.20 * math.sin(now * 2.8 + lt['beacon_phase'])
                            gcol = (255.0 * rpulse, 216.0 * rpulse, 62.0 * rpulse)
                            for ox in (-1, 0, 1):
                                rx = sx + ox
                                if 0 <= rx < self.__w:
                                    self.__blend_px(rx, ring_y, gcol, (0.98 if ox == 0 else 0.78) * ring_vis)

            # 6. Animated Glowing Pixel Neon Billboards (Epoch 3 Neon Metropolis!)
            neon_vis = _smoothstep(2.94, 3.26, era_pos) * (1.0 - _smoothstep(3.96, 4.26, era_pos))
            if lt['neon'] is not None and neon_vis > 0.04 and bh >= 6:
                self.__render_neon_billboard(lt, top_y, prom_y, neon_vis)

            # 7. Solarpunk Rooftop Gardens, Cascading Hanging Vines & Epoch 5 Overgrown Blossoms!
            if vine_grow > 0.04 and bh >= 2:
                self.__render_gardens_and_vines(lt, top_y, prom_y, vine_grow, reclaim_w, night_lit)

    def __render_cottage(self, lt: dict[str, Any], cot_u: float, night_lit: float):
        """Render a cozy riverside pixel cottage with pitched roof & warm glowing window."""
        x0 = lt['x0']
        lw = lt['w']
        prom_y = self.__promenade_y
        cw = min(lw, 4 if self.__w >= 48 else 3)
        cx0 = x0 + (lw - cw) // 2
        ch = 2 if self.__h >= 24 else 1

        wall_col = _lerp_rgb((232.0, 216.0, 184.0), (112.0, 98.0, 88.0), night_lit * 0.7)
        roof_col = _lerp_rgb(lt['cottage_roof'], (96.0, 42.0, 44.0), night_lit * 0.6)

        for wy in range(prom_y - ch, prom_y):
            for wx in range(cx0, cx0 + cw):
                if 0 <= wy < self.__ground_y:
                    self.__blend_px(wx, wy, wall_col, cot_u)

        roof_y = prom_y - ch - 1
        if 0 <= roof_y < self.__ground_y:
            for wx in range(cx0, cx0 + cw):
                self.__blend_px(wx, roof_y, roof_col, cot_u)
            if cw >= 3 and roof_y - 1 >= 0:
                for wx in range(cx0 + 1, cx0 + cw - 1):
                    self.__blend_px(wx, roof_y - 1, roof_col, cot_u)

        win_y = prom_y - 1
        win_x = cx0 + cw // 2
        flicker = 0.88 + 0.12 * math.sin(self.__time * 4.2 + x0)
        win_col = (255.0 * flicker, 204.0 * flicker, 84.0 * flicker)
        if 0 <= win_y < self.__ground_y:
            self.__blend_px(win_x, win_y, win_col, cot_u)
            if cw >= 4 and win_x - 1 >= cx0:
                self.__blend_px(win_x - 1, win_y, (255.0 * flicker, 178.0 * flicker, 68.0 * flicker), cot_u * 0.85)

    def __render_neon_billboard(self, lt: dict[str, Any], top_y: int, prom_y: int, neon_vis: float):
        """Render animated cyberpunk glowing neon signage with vivid colored facade glow."""
        nb = lt['neon']
        now = self.__time
        sx0 = lt['x0'] + nb['x_off']
        sy0 = min(prom_y - nb['sh'] - 1, top_y + nb['y_off'])
        if sy0 < top_y:
            sy0 = top_y
        sw = nb['sw']
        sh = nb['sh']
        col_a = nb['col_a']
        col_b = nb['col_b']
        mode = nb['mode']
        t_anim = now * nb['speed'] + nb['phase']

        flick = 0.93 + 0.07 * math.sin(now * 19.0 + nb['phase'])
        if math.sin(now * 5.7 + nb['phase'] * 3.0) > 0.965:
            flick *= 0.65

        # Electric colored light-bleed onto surrounding dark tower facade
        halo_a = 0.28 * neon_vis * flick
        for hy in range(max(0, sy0 - 1), min(prom_y, sy0 + sh + 1)):
            for hx in range(max(0, sx0 - 1), min(self.__w, sx0 + sw + 1)):
                if sx0 <= hx < sx0 + sw and sy0 <= hy < sy0 + sh:
                    continue
                self.__canvas[hy, hx, 0] += col_a[0] * halo_a
                self.__canvas[hy, hx, 1] += col_a[1] * halo_a
                self.__canvas[hy, hx, 2] += col_a[2] * halo_a

        step = int(math.floor(t_anim))
        for ry in range(sh):
            py = sy0 + ry
            if py < 0 or py >= prom_y:
                continue
            for rx in range(sw):
                px = sx0 + rx
                if px < 0 or px >= self.__w:
                    continue
                if mode == 'marquee':
                    lit = ((rx + step + ry * 2) % 3) != 0
                    col = col_b if ((rx + step) % 3 == 0) else col_a
                elif mode == 'bars':
                    bar_hi = (step + rx) % 2 == 0
                    lit = True
                    col = col_b if (ry == 0 and bar_hi) else col_a
                elif mode == 'vertical':
                    lit = ((ry - step) % 3) != 0
                    col = col_b if ((ry - step) % 3 == 1) else col_a
                else:
                    pulse = 0.66 + 0.34 * math.sin(t_anim * 0.9)
                    lit = True
                    is_inner = (0 < rx < sw - 1) and (sh >= 3 and ry == 1)
                    col = col_b if is_inner else (col_a[0] * pulse, col_a[1] * pulse, col_a[2] * pulse)

                if lit:
                    self.__blend_px(px, py, (col[0] * flick, col[1] * flick, col[2] * flick), neon_vis)
                else:
                    self.__blend_px(px, py, (col_a[0] * 0.24, col_a[1] * 0.24, col_a[2] * 0.24), neon_vis)

    def __render_gardens_and_vines(
        self,
        lt: dict[str, Any],
        top_y: int,
        prom_y: int,
        vine_grow: float,
        reclaim_w: float,
        night_lit: float,
    ):
        """Render Solarpunk rooftop gardens, asymmetric hanging vines, and poetic Epoch 5 blossoms."""
        x0 = lt['x0']
        lw = lt['w']
        bh = prom_y - top_y
        em_hi = _lerp_rgb((58.0, 214.0, 92.0), (24.0, 128.0, 68.0), night_lit * 0.55)
        em_lo = _lerp_rgb((28.0, 146.0, 66.0), (14.0, 82.0, 48.0), night_lit * 0.55)

        # 1. Lush emerald rooftop garden canopy
        canopy_y = max(0, top_y - 1)
        for rx in range(x0, x0 + lw):
            if lw >= 4 and (rx == x0 or rx == x0 + lw - 1) and ((rx + x0) % 2 == 1):
                self.__blend_px(rx, top_y, em_hi, 0.92 * vine_grow)
            else:
                self.__blend_px(rx, canopy_y, em_hi, 0.90 * vine_grow)
                self.__blend_px(rx, top_y, em_lo, 0.84 * vine_grow)

        # 2. Asymmetric cascading hanging vines (leaving weathered stone readable behind them!)
        vine_reach = 0.36 * vine_grow + 0.46 * reclaim_w
        for ci in range(lw):
            vx = x0 + ci
            # Skip one interior column on wide towers so stone masonry stays poetically readable!
            if lw >= 4 and ci == (lw // 2) and (x0 % 2 == 0):
                if reclaim_w < 0.45:
                    continue
                col_scale = 0.42
            else:
                col_scale = 1.0

            max_len = int(round(bh * lt['vine_len'][ci] * vine_reach * col_scale))
            if max_len <= 0:
                continue
            for dy in range(max_len):
                vy = top_y + dy
                if vy >= prom_y:
                    break
                # Organic woven vine breaks near the trailing tip
                if dy == max_len - 1 and (ci + dy) % 2 == 1:
                    continue
                vcol = em_hi if ((dy + ci) % 2 == 0) else em_lo
                alpha = _clamp(0.76 * vine_grow + 0.18 * reclaim_w, 0.0, 0.94)
                self.__blend_px(vx, vy, vcol, alpha)

            # Luminous pink, gold & mint blossoms sparkling across the overgrown vines!
            if (reclaim_w > 0.06 or vine_grow > 0.65) and max_len >= 2:
                blossom_a = max(0.35 * vine_grow * (1.0 if ci % 2 == 0 else 0.0), min(1.0, 1.15 * reclaim_w))
                if blossom_a > 0.12:
                    bc = lt['blossom_col']
                    b_y = min(prom_y - 1, top_y + 1 + ((ci * 3 + x0) % max(1, max_len - 1)))
                    pulse = 0.82 + 0.18 * math.sin(self.__time * 2.6 + vx * 1.7 + b_y)
                    self.__blend_px(vx, b_y, (bc[0] * pulse, bc[1] * pulse, bc[2] * pulse), blossom_a)
                    # Second lower blossom on tall overgrown vines in Epoch 5
                    if reclaim_w > 0.25 and max_len >= 5 and (ci % 2 == 1):
                        b_y2 = min(prom_y - 1, top_y + max_len - 2)
                        pulse2 = 0.80 + 0.20 * math.sin(self.__time * 3.1 + vx * 2.3 + b_y2)
                        self.__blend_px(vx, b_y2, (bc[0] * pulse2, bc[1] * pulse2, bc[2] * pulse2), blossom_a * 0.92)

        # 3. Upward creeping riverside moss on lower ruin walls in Epoch 5
        if reclaim_w > 0.10:
            moss_h = int(round(bh * reclaim_w * 0.42))
            for dy in range(moss_h):
                vy = prom_y - 1 - dy
                if vy < top_y:
                    break
                for ci in range(lw):
                    if ((ci + dy + x0) % 2 == 0):
                        self.__blend_px(x0 + ci, vy, em_lo, 0.76 * reclaim_w)

    def __render_sky_bridges_and_turbines(self, era_pos: float):
        """Render graceful glowing Solarpunk sky-bridges & rotating spire wind-turbines."""
        solar_in = _smoothstep(4.02, 4.45, era_pos)
        reclaim_fade = 1.0 - _smoothstep(5.32, 5.66, era_pos)
        vis = solar_in * reclaim_fade
        if vis <= 0.03:
            return

        reclaim_w = _smoothstep(5.00, 5.55, era_pos)
        ground_y = self.__ground_y
        now = self.__time

        # 1. Glowing arched sky-bridges spanning cleanly across open sky between spires!
        for br in self.__sky_bridges:
            bu = _smoothstep(br['delay'], br['delay'] + 0.22, era_pos) * reclaim_fade
            if bu <= 0.03:
                continue
            x0, x1, by = br['x0'], br['x1'], br['y']
            if by < 3 or by >= ground_y - 2:
                continue
            span = max(1, x1 - x0)
            shimmer = 0.86 + 0.14 * math.sin(now * 2.4 + br['phase'])
            bridge_col = _lerp_rgb(
                (255.0 * shimmer, 224.0 * shimmer, 112.0 * shimmer),
                (56.0, 178.0, 92.0),
                reclaim_w * 0.72,
            )
            for bx in range(x0, x1 + 1):
                if 0 <= bx < self.__w:
                    frac = (bx - x0) / float(span)
                    arch = -1 if (span >= 3 and 0.22 <= frac <= 0.78) else 0
                    py = max(1, by + arch)
                    self.__blend_px(bx, py, bridge_col, 0.96 * bu)
                    # Hanging emerald botanical vine draping gently beneath the arched bridge
                    if py + 1 < ground_y and (bx % 2 == 0):
                        self.__blend_px(bx, py + 1, (48.0, 206.0, 92.0), 0.78 * bu)

        # 2. Rotating mini wind-turbines perched atop outer lower spires
        turb_vis = _smoothstep(4.20, 4.55, era_pos) * (1.0 - _smoothstep(5.05, 5.38, era_pos))
        if turb_vis > 0.05 and self.__w >= 48:
            for tb in self.__turbines:
                lt = self.__lots[tb['lot_idx']]
                bh = self.__lot_height(lt, era_pos)
                if bh < 3:
                    continue
                cx = tb['x']
                cy = float(self.__promenade_y) - bh - 2.6
                if cy < 1.5:
                    continue
                self.__blend_px(int(round(cx)), int(round(cy + 1.0)), (214.0, 226.0, 222.0), 0.82 * turb_vis)
                self.__blend_px(int(round(cx)), int(round(cy)), (255.0, 246.0, 210.0), 0.95 * turb_vis)
                ang0 = now * tb['speed'] + tb['phase']
                for b_idx in range(3):
                    a = ang0 + b_idx * (2.0 * math.pi / 3.0)
                    bx = cx + math.cos(a) * 1.55
                    by = cy + math.sin(a) * 1.55
                    self.__add_subpixel(bx, by, (238.0 * turb_vis, 248.0 * turb_vis, 246.0 * turb_vis), ground_y)

    def __render_cranes_and_sparks(self, era_pos: float):
        """Render animated yellow lattice tower cranes + bright cyan-white welding sparks!"""
        ground_y = self.__ground_y
        prom_y = self.__promenade_y
        now = self.__time

        for cr in self.__cranes:
            if era_pos < cr['start_era'] or era_pos > cr['end_era']:
                continue
            fade = (
                _smoothstep(cr['start_era'], cr['start_era'] + 0.08, era_pos)
                * (1.0 - _smoothstep(cr['end_era'] - 0.10, cr['end_era'], era_pos))
            )
            if fade <= 0.02:
                continue

            lt = self.__lots[cr['lot_idx']]
            bh = self.__lot_height(lt, era_pos)
            base_y = max(3, int(round(prom_y - bh)))
            mast_h = max(2, int(round(cr['mast_extra'] * fade)))
            top_y = max(1, base_y - mast_h)
            mx = lt['x0'] + (1 if lt['w'] >= 3 else 0)

            y_hi = (255.0, 206.0, 44.0)
            y_lo = (168.0, 122.0, 26.0)
            for y in range(top_y, min(prom_y, base_y + 1)):
                col = y_hi if ((y - top_y) % 2 == 0) else y_lo
                self.__blend_px(mx, y, col, fade)

            swing = 0.55 + 0.45 * math.sin(now * 0.65 + cr['phase'])
            j_len = max(2, int(round(cr['jib_len'] * swing)))
            d = cr['jib_dir']

            for step in range(-2, j_len + 1):
                jx = mx + d * step
                if 0 <= jx < self.__w:
                    col = y_hi if (step >= 0 and step % 2 == 0) else y_lo
                    if step == -2:
                        col = (124.0, 128.0, 138.0)
                    self.__blend_px(jx, top_y, col, fade)

            trolley_frac = 0.35 + 0.52 * (0.5 + 0.5 * math.sin(now * 1.15 + cr['phase'] * 1.7))
            tx = mx + d * max(1, int(round(j_len * trolley_frac)))
            cable_len = 1 + int(round((mast_h - 1) * (0.35 + 0.45 * (0.5 + 0.5 * math.cos(now * 1.4 + cr['phase'])))))
            if 0 <= tx < self.__w:
                for cy in range(top_y + 1, min(base_y, top_y + 1 + cable_len)):
                    self.__blend_px(tx, cy, (186.0, 196.0, 212.0), 0.72 * fade)
                hook_y = min(base_y - 1, top_y + cable_len)
                if 0 <= hook_y < ground_y:
                    self.__blend_px(tx, hook_y, (238.0, 154.0, 62.0), 0.92 * fade)

            if top_y - 1 >= 0:
                b_pulse = 0.55 + 0.45 * math.sin(now * 5.2 + cr['phase'])
                self.__blend_px(mx, top_y - 1, (255.0 * b_pulse, 138.0 * b_pulse, 34.0 * b_pulse), fade)

        # Vivid cyan-white welding arc flashes & falling orange-white sparks!
        for sp in self.__weld_sparks:
            u = sp['age'] / sp['life']
            inten = max(0.0, 1.0 - u)
            if sp['core']:
                self.__add_subpixel(sp['x'], sp['y'], (250.0 * inten, 255.0 * inten, 255.0 * inten), ground_y)
                for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0)):
                    self.__add_subpixel(
                        sp['x'] + ox,
                        sp['y'] + oy,
                        (76.0 * inten, 210.0 * inten, 255.0 * inten),
                        ground_y,
                    )
            else:
                col = _lerp_rgb((220.0, 252.0, 255.0), (255.0, 150.0, 40.0), min(1.0, u * 1.4))
                self.__add_subpixel(sp['x'], sp['y'], (col[0] * inten, col[1] * inten, col[2] * inten), ground_y)

    def __render_smoke(self):
        ground_y = self.__ground_y
        for sf in self.__smoke_puffs:
            u = sf['age'] / sf['life']
            alpha = math.sin(u * math.pi) * 0.46
            self.__add_subpixel(sf['x'], sf['y'], (218.0 * alpha, 224.0 * alpha, 232.0 * alpha), ground_y)

    def __render_promenade_and_street(self, era_pos: float, night_lit: float):
        """Waterfront riverbank -> stone promenade with glowing streetlamps & cruising headlights!"""
        w = self.__w
        prom_y = self.__promenade_y
        ground_y = self.__ground_y

        urban_u = _smoothstep(0.85, 1.45, era_pos) * (1.0 - _smoothstep(5.15, 5.72, era_pos))
        solar_u = _smoothstep(4.08, 4.65, era_pos) * (1.0 - _smoothstep(5.15, 5.60, era_pos))

        grass_col = _lerp_rgb((62.0, 162.0, 68.0), (18.0, 42.0, 34.0), night_lit)
        stone_col = _lerp_rgb((118.0, 118.0, 128.0), (30.0, 34.0, 52.0), night_lit)
        quay_col = _lerp_rgb(grass_col, stone_col, urban_u)
        if solar_u > 0.05:
            quay_col = _lerp_rgb(quay_col, (148.0, 182.0, 134.0), solar_u * 0.65)

        for x in range(w):
            if solar_u > 0.25 and (x % 4 == 1):
                c = _lerp_rgb(quay_col, (44.0, 194.0, 86.0), solar_u)
            elif urban_u < 0.4 and ((x * 7) % 11 == 0):
                c = _lerp_rgb((248.0, 214.0, 88.0), (196.0, 132.0, 152.0), (x % 2) * 1.0)
            else:
                shade = 0.92 + 0.08 * ((x % 2) * 2 - 1)
                c = (quay_col[0] * shade, quay_col[1] * shade, quay_col[2] * shade)
            self.__canvas[prom_y, x] = np.array(c, dtype=np.float64)

        # Glowing waterfront streetlamps (Epoch 1..4) — shimmer vividly into the harbor!
        lamp_vis = (
            _smoothstep(1.18, 1.62, era_pos)
            * (1.0 - _smoothstep(4.95, 5.38, era_pos))
            * (0.35 + 0.65 * night_lit + 0.35 * solar_u)
        )
        lamp_vis = _clamp(lamp_vis, 0.0, 1.0)
        if lamp_vis > 0.05 and prom_y - 1 >= 0:
            neon_u = _smoothstep(2.95, 3.40, era_pos) * (1.0 - _smoothstep(3.95, 4.30, era_pos))
            for idx, lx in enumerate(self.__lamps):
                flick = 0.92 + 0.08 * math.sin(self.__time * 3.5 + idx * 1.9)
                if neon_u > 0.25 and idx % 2 == 1:
                    lcol = _lerp_rgb((255.0, 206.0, 96.0), (48.0, 246.0, 255.0), neon_u)
                else:
                    lcol = (255.0, 210.0, 98.0)
                b = lamp_vis * flick
                self.__add_subpixel(float(lx), float(prom_y - 1), (lcol[0] * b, lcol[1] * b, lcol[2] * b), ground_y)
                self.__add_subpixel(float(lx), float(prom_y), (lcol[0] * b * 0.45, lcol[1] * b * 0.45, lcol[2] * b * 0.45), ground_y)

        # Cruising street traffic headlights & crimson taillights along avenue (Epochs 2 & 3)
        traffic_vis = _smoothstep(2.15, 2.65, era_pos) * (1.0 - _smoothstep(4.05, 4.45, era_pos))
        if traffic_vis > 0.05:
            for car in self.__street_cars:
                cx = car['x']
                if car['dir'] > 0:
                    self.__add_subpixel(cx, float(prom_y), (255.0 * traffic_vis, 242.0 * traffic_vis, 198.0 * traffic_vis), ground_y)
                    self.__add_subpixel(cx - 1.0, float(prom_y), (140.0 * traffic_vis, 96.0 * traffic_vis, 48.0 * traffic_vis), ground_y)
                else:
                    self.__add_subpixel(cx, float(prom_y), (255.0 * traffic_vis, 40.0 * traffic_vis, 54.0 * traffic_vis), ground_y)
                    self.__add_subpixel(cx + 1.0, float(prom_y), (125.0 * traffic_vis, 18.0 * traffic_vis, 28.0 * traffic_vis), ground_y)

    def __render_flyers(self, era_pos: float):
        """Tiny glowing flying cyber-traffic weaving across sky lanes in Epoch 3."""
        fly_vis = _smoothstep(2.98, 3.35, era_pos) * (1.0 - _smoothstep(3.96, 4.28, era_pos))
        if fly_vis <= 0.03:
            return
        ground_y = self.__ground_y
        now = self.__time
        for fl in self.__flyers:
            fx = fl['x']
            fy = fl['y'] + 0.35 * math.sin(now * 2.5 + fl['bob_phase'])
            d = fl['dir']
            c = fl['col']
            self.__add_subpixel(fx, fy, (255.0 * fly_vis, 250.0 * fly_vis, 245.0 * fly_vis), ground_y)
            self.__add_subpixel(fx - d * 1.1, fy, (c[0] * 0.80 * fly_vis, c[1] * 0.80 * fly_vis, c[2] * 0.80 * fly_vis), ground_y)
            self.__add_subpixel(fx - d * 2.2, fy, (c[0] * 0.36 * fly_vis, c[1] * 0.36 * fly_vis, c[2] * 0.36 * fly_vis), ground_y)

    def __render_reclaim_mist(self, era_pos: float, horizon: np.ndarray):
        """Poetic silvery-emerald forest mist rising gently off the river in late Epoch 5."""
        mist_vis = _smoothstep(5.36, 5.76, era_pos) * (1.0 - _smoothstep(5.90, 6.00, era_pos))
        if mist_vis <= 0.02:
            return
        sky_h = self.__ground_y
        now = self.__time
        y_frac = self.__sky_t
        low_band = np.clip((y_frac - 0.42) / 0.58, 0.0, 1.0) ** 1.45
        wisp = 0.65 + 0.35 * np.sin(self.__sky_x * 0.22 - now * 0.85 + self.__sky_y * 0.35)
        alpha = (low_band * wisp * mist_vis * 0.64)[:, :, np.newaxis]
        mist_col = horizon * 0.52 + np.array([104.0, 146.0, 134.0])
        self.__canvas[:sky_h, :, :] = self.__canvas[:sky_h, :, :] * (1.0 - alpha) + mist_col * alpha

    # ------------------------------------------------------------------
    # RENDER PASS 2: REAL-TIME RIPPLED HARBOR / RIVER REFLECTION
    # ------------------------------------------------------------------

    def __render_water_reflection(
        self,
        horizon: np.ndarray,
        sun_vis: float,
        moon_vis: float,
        night_lit: float,
    ):
        """Real-time rippled river mirroring the skyline, neon signs, welding sparks, monorail & fireworks!"""
        sky_h = self.__ground_y
        w = self.__w
        water_h = self.__water_h
        now = self.__time

        depth = self.__water_depth
        wy = self.__water_y_idx
        wx = self.__water_x_idx

        wave_a = np.sin(wy * 2.2 - now * 2.9 + wx * 0.21)
        wave_b = np.sin(wy * 4.1 + now * 3.8 - wx * 0.33)
        ripple_amp = 0.28 + 1.25 * (depth ** 1.1)
        ripple_dx = ripple_amp * (0.64 * wave_a + 0.36 * wave_b)
        src_x = np.clip(wx + ripple_dx, 0.0, float(w - 1))

        # Mirror skyline above shoreline
        vert_scale = max(1.5, (sky_h * 0.58) / max(1.0, float(water_h)))
        src_y = np.clip((sky_h - 0.65) - (wy + 0.45) * vert_scale, 0.0, float(sky_h - 1))

        sky_buf = self.__canvas[:sky_h, :, :]
        reflected = self.__sample_bilinear(sky_buf, src_x, src_y)

        # Emissive highlight shimmer pass across full skyline (windows, lamps, neon, monorail, fireworks)
        sky_max = np.max(sky_buf, axis=2) / 255.0
        sky_min = np.min(sky_buf, axis=2) / 255.0
        sat = np.where(sky_max > 0.05, (sky_max - sky_min) / np.maximum(sky_max, 1e-4), 0.0)
        emissive_mask = np.clip((sky_max - 0.42) * 2.1 + sat * sky_max * 0.72, 0.0, 1.0)
        emissive_sky = sky_buf * emissive_mask[:, :, np.newaxis]

        pad = np.pad(emissive_sky, ((2, 2), (0, 0), (0, 0)), mode='edge')
        smeared = (
            0.14 * pad[0:sky_h]
            + 0.22 * pad[1:sky_h + 1]
            + 0.28 * pad[2:sky_h + 2]
            + 0.22 * pad[3:sky_h + 3]
            + 0.14 * pad[4:sky_h + 4]
        )
        emissive_near = self.__sample_bilinear(smeared, src_x, src_y)

        # Secondary high-skyline emissive sample so upper neon signs & fireworks reflect vividly!
        hi_scale = max(2.2, (sky_h * 0.94) / max(1.0, float(water_h)))
        src_y_hi = np.clip((sky_h - 1.0) - (wy + 0.5) * hi_scale, 0.0, float(sky_h - 1))
        emissive_hi = self.__sample_bilinear(smeared, src_x, src_y_hi)

        # Deeper mirror-like harbor tint at night so neon/amber glints sparkle brilliantly!
        day_tint = np.array([0.60, 0.78, 0.94])
        night_tint = np.array([0.44, 0.56, 0.78])
        water_tint = day_tint * (1.0 - night_lit) + night_tint * night_lit
        depth_atten = (0.76 - 0.26 * depth)[:, :, np.newaxis]
        crest = 0.5 + 0.5 * np.sin(wy * 3.3 - now * 3.5 + wx * 0.24 + wave_b * 1.1)

        water = reflected * water_tint * depth_atten * (0.78 + 0.28 * crest[:, :, np.newaxis])
        glint = (0.42 + 0.80 * (crest ** 1.35))[:, :, np.newaxis]
        em_boost = 0.78 + 0.30 * night_lit
        water += (emissive_near * 0.80 + emissive_hi * 0.62) * em_boost * (0.86 - 0.24 * depth)[:, :, np.newaxis] * glint

        deep_floor = (horizon * 0.08 + np.array([4.0, 12.0, 26.0])) * (0.76 + 0.24 * crest[:, :, np.newaxis])
        water = np.maximum(water, deep_floor)

        # Shimmering sun/moon specular column on the water
        cel_vis = max(sun_vis * 0.62, moon_vis * 0.82)
        if cel_vis > 0.08:
            cel_x = self.__celestial_x
            spread = 1.6 + 3.0 * depth
            col_mask = np.exp(-((wx - cel_x) / spread) ** 2)
            spec = np.clip(np.sin(wy * 3.8 - now * 4.0 + wx * 0.42) * 0.65 + 0.35, 0.0, 1.0) ** 2.1
            cel_rgb = np.array([255.0, 224.0, 152.0]) if sun_vis >= moon_vis else np.array([208.0, 224.0, 248.0])
            water += cel_rgb * (col_mask * spec * cel_vis * (0.46 - 0.14 * depth))[:, :, np.newaxis]

        # Crisp shoreline water-edge seam separating promenade from liquid reflection
        shore_glint = 0.12 + 0.09 * np.sin(wx[0] * 0.75 + now * 2.4)
        water[0, :, :] = (
            water[0, :, :] * 0.76
            + (horizon * 0.20 + np.array([26.0, 44.0, 68.0])) * shore_glint[:, np.newaxis]
        )

        self.__canvas[sky_h:sky_h + water_h, :, :] = water

    def __sample_bilinear(self, buf: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
        sh, sw, _ = buf.shape
        y0 = np.floor(src_y).astype(np.int32)
        y1 = np.minimum(sh - 1, y0 + 1)
        fy = (src_y - y0)[:, :, np.newaxis]

        x0 = np.floor(src_x).astype(np.int32)
        x1 = np.minimum(sw - 1, x0 + 1)
        fx = (src_x - x0)[:, :, np.newaxis]

        c00 = buf[y0, x0]
        c01 = buf[y0, x1]
        c10 = buf[y1, x0]
        c11 = buf[y1, x1]
        return (
            (c00 * (1.0 - fx) + c01 * fx) * (1.0 - fy)
            + (c10 * (1.0 - fx) + c11 * fx) * fy
        )

    # ------------------------------------------------------------------
    # RENDER PASS 3: FOREGROUND WOODEN DOCK & FIREFLIES
    # ------------------------------------------------------------------

    def __render_dock_foreground(self, era_pos: float):
        """Charming wooden village dock & pilings jutting onto the water's edge in Epoch 0 & late 5."""
        dock_vis = (
            (1.0 - _smoothstep(1.05, 1.38, era_pos))
            + _smoothstep(5.58, 5.88, era_pos)
        )
        dock_vis = _clamp(dock_vis, 0.0, 1.0)
        if dock_vis <= 0.05:
            return

        dx0 = int(round(self.__dock_x))
        dw = self.__dock_w
        water_top = self.__ground_y
        plank_col = (138.0, 92.0, 54.0)
        piling_col = (84.0, 54.0, 32.0)

        for ox in range(dw):
            px = dx0 + ox
            if 0 <= px < self.__w:
                if water_top < self.__h:
                    self.__blend_px(px, water_top, plank_col, 0.92 * dock_vis)
                if (ox == 0 or ox == dw - 1) and water_top + 1 < self.__h:
                    self.__blend_px(px, water_top + 1, piling_col, 0.85 * dock_vis)

        post_x = dx0 + dw - 1
        if 0 <= post_x < self.__w and water_top - 1 >= 0:
            glow = 0.85 + 0.15 * math.sin(self.__time * 4.5)
            self.__blend_px(post_x, water_top - 1, (255.0 * glow, 206.0 * glow, 92.0 * glow), 0.92 * dock_vis)

    def __render_fireflies(self, era_pos: float):
        """Soft golden/mint fireflies & glowing forest spores in Village Dawn and Nature Reclaims."""
        ff_vis = (
            (1.0 - _smoothstep(0.45, 0.85, era_pos)) * 0.55
            + _smoothstep(5.05, 5.45, era_pos) * (1.0 - _smoothstep(5.88, 6.00, era_pos))
        )
        ff_vis = _clamp(ff_vis, 0.0, 1.0)
        if ff_vis <= 0.04:
            return
        now = self.__time
        for idx, ff in enumerate(self.__fireflies):
            pulse = max(0.0, math.sin(now * ff['speed'] + ff['phase'])) ** 2.2
            if pulse < 0.05:
                continue
            hue = 0.17 if (idx % 2 == 0) else 0.42
            r, g, b = hsv_to_rgb(hue, 0.72, pulse * ff_vis * 0.94)
            self.__add_subpixel(ff['x'], ff['y'], (r * 255.0, g * 255.0, b * 255.0), self.__h)

    # ------------------------------------------------------------------
    # PIXEL & SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

    def __blend_px(self, x: int, y: int, rgb: tuple[float, float, float], alpha: float):
        if x < 0 or x >= self.__w or y < 0 or y >= self.__h or alpha <= 0.0:
            return
        a = min(1.0, alpha)
        inv = 1.0 - a
        self.__canvas[y, x, 0] = self.__canvas[y, x, 0] * inv + rgb[0] * a
        self.__canvas[y, x, 1] = self.__canvas[y, x, 1] * inv + rgb[1] * a
        self.__canvas[y, x, 2] = self.__canvas[y, x, 2] * inv + rgb[2] * a

    def __blit_subpixel_x(self, x: float, y: int, rgb: tuple[float, float, float], alpha: float):
        if y < 0 or y >= self.__ground_y:
            return
        x0 = math.floor(x)
        frac = x - x0
        w0 = (1.0 - frac) * alpha
        w1 = frac * alpha
        if 0 <= x0 < self.__w and w0 > 0.01:
            self.__blend_px(x0, y, rgb, w0)
        x1 = x0 + 1
        if 0 <= x1 < self.__w and w1 > 0.01:
            self.__blend_px(x1, y, rgb, w1)

    def __add_subpixel(self, x: float, y: float, rgb: tuple[float, float, float], max_y: int):
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        r, g, b = rgb
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            py = y0 + dy
            if py < 0 or py >= max_y:
                continue
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                px = x0 + dx
                if 0 <= px < self.__w:
                    w = wx * wy
                    if w > 0.01:
                        self.__canvas[py, px, 0] += r * w
                        self.__canvas[py, px, 1] += g * w
                        self.__canvas[py, px, 2] += b * w

    # ------------------------------------------------------------------
    # SCREENSAVER METADATA
    # ------------------------------------------------------------------

    @classmethod
    def get_id(cls) -> str:
        return 'tiny_city'

    @classmethod
    def get_name(cls) -> str:
        return 'Tiny Metropolis'

    @classmethod
    def get_description(cls) -> str:
        return 'Pixel city growing from village to neon skyline and back'
