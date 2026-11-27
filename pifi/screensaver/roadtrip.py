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
    """Rotate an RGB 0-255 color's hue smoothly for infinite procedural realms."""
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


def _hash_u(n: int) -> float:
    """Fast deterministic pseudo-random float in [0, 1) from integer index."""
    x = ((n * 1103515245 + 12345) ^ (n >> 3)) & 0x7FFFFFFF
    x = ((x * 2654435761) >> 8) & 0xFFFFFF
    return x / float(0x1000000)


class RoadTrip(Screensaver):
    """
    Endless Road Trip — a side-on 64x32 widescreen pixel-art road movie.

    A retro pixel vehicle (OutRun-style sports coupe or vintage camper van)
    cruises endlessly left-to-right along a smooth dark asphalt highway with
    sweeping twin volumetric headlights, glowing ruby taillight, suspension
    bounce, exhaust wisps, and occasional oncoming cars while seamlessly
    stitched multi-layer parallax biomes roll past forever:

      0. Golden Desert & Route 66 (sunset mesas, saguaros, utility poles, neon diner/motel sign)
      1. Misty Coastal Redwoods (twilight moonbeams, towering trunks, valley mist, fireflies)
      2. Rain-Slicked Neon Overpass (cyberpunk skyline, overhead streetlamps, rain, wet reflections)
      3. Alpine Snow & Northern Lights (jagged peaks, emerald-violet aurora, snowy pines, snowflakes)
      4. Ocean Causeway at Dawn (rose-gold sunrise, shimmering sea water, sailboats, seabirds)
      5. Alien Bioluminescent Salt Flats (giant twin moons, crystal spires, glowing spores, mirror flats)
      6+. Infinite procedurally remixed & hue-mutated road realms (O(1) bounded memory)
    """

    _BASE_BIOMES: list[dict[str, Any]] = [
        {
            'kind': 'desert',
            'sky_top': (24.0, 14.0, 58.0),
            'sky_mid': (168.0, 48.0, 88.0),
            'sky_bot': (255.0, 146.0, 48.0),
            'far_col': (96.0, 34.0, 42.0),
            'far_rim': (204.0, 92.0, 56.0),
            'mid_col': (48.0, 18.0, 30.0),
            'shoulder_col': (72.0, 32.0, 26.0),
            'road_col': (18.0, 14.0, 20.0),
            'stripe_col': (255.0, 188.0, 62.0),
            'lower_col': (32.0, 14.0, 18.0),
            'reflect': 0.14,
            'water_mode': 0.0,
            'star_vis': 0.30,
            'headlight_power': 0.88,
            'accent_a': (48.0, 244.0, 232.0),
            'accent_b': (255.0, 64.0, 158.0),
            'weather': 'none',
        },
        {
            'kind': 'redwoods',
            'sky_top': (6.0, 10.0, 28.0),
            'sky_mid': (14.0, 30.0, 54.0),
            'sky_bot': (36.0, 74.0, 84.0),
            'far_col': (10.0, 26.0, 36.0),
            'far_rim': (32.0, 64.0, 74.0),
            'mid_col': (6.0, 18.0, 22.0),
            'shoulder_col': (14.0, 34.0, 24.0),
            'road_col': (12.0, 15.0, 19.0),
            'stripe_col': (236.0, 196.0, 92.0),
            'lower_col': (8.0, 18.0, 16.0),
            'reflect': 0.24,
            'water_mode': 0.0,
            'star_vis': 0.58,
            'headlight_power': 1.08,
            'accent_a': (195.0, 255.0, 92.0),
            'accent_b': (148.0, 212.0, 245.0),
            'weather': 'fireflies',
        },
        {
            'kind': 'neon_city',
            'sky_top': (4.0, 6.0, 18.0),
            'sky_mid': (18.0, 12.0, 44.0),
            'sky_bot': (58.0, 22.0, 76.0),
            'far_col': (12.0, 10.0, 28.0),
            'far_rim': (64.0, 32.0, 96.0),
            'mid_col': (8.0, 9.0, 20.0),
            'shoulder_col': (26.0, 28.0, 44.0),
            'road_col': (11.0, 13.0, 21.0),
            'stripe_col': (120.0, 232.0, 255.0),
            'lower_col': (9.0, 11.0, 22.0),
            'reflect': 0.88,
            'water_mode': 0.35,
            'star_vis': 0.14,
            'headlight_power': 1.05,
            'accent_a': (48.0, 236.0, 255.0),
            'accent_b': (255.0, 54.0, 174.0),
            'weather': 'rain',
        },
        {
            'kind': 'alpine',
            'sky_top': (3.0, 7.0, 22.0),
            'sky_mid': (8.0, 22.0, 50.0),
            'sky_bot': (18.0, 48.0, 74.0),
            'far_col': (14.0, 26.0, 52.0),
            'far_rim': (158.0, 206.0, 246.0),
            'mid_col': (8.0, 24.0, 38.0),
            'shoulder_col': (56.0, 86.0, 122.0),
            'road_col': (13.0, 17.0, 26.0),
            'stripe_col': (225.0, 236.0, 255.0),
            'lower_col': (12.0, 24.0, 46.0),
            'reflect': 0.56,
            'water_mode': 0.28,
            'star_vis': 1.00,
            'headlight_power': 0.96,
            'accent_a': (32.0, 255.0, 168.0),
            'accent_b': (194.0, 76.0, 255.0),
            'weather': 'snow',
        },
        {
            'kind': 'causeway',
            'sky_top': (20.0, 28.0, 78.0),
            'sky_mid': (162.0, 68.0, 122.0),
            'sky_bot': (242.0, 138.0, 92.0),
            'far_col': (22.0, 48.0, 90.0),
            'far_rim': (255.0, 194.0, 126.0),
            'mid_col': (20.0, 36.0, 66.0),
            'shoulder_col': (92.0, 90.0, 114.0),
            'road_col': (18.0, 20.0, 28.0),
            'stripe_col': (255.0, 238.0, 198.0),
            'lower_col': (14.0, 38.0, 76.0),
            'reflect': 0.94,
            'water_mode': 1.00,
            'star_vis': 0.14,
            'headlight_power': 0.54,
            'accent_a': (255.0, 206.0, 102.0),
            'accent_b': (255.0, 138.0, 156.0),
            'weather': 'birds',
        },
        {
            'kind': 'salt_flats',
            'sky_top': (12.0, 6.0, 38.0),
            'sky_mid': (56.0, 18.0, 98.0),
            'sky_bot': (22.0, 148.0, 164.0),
            'far_col': (32.0, 18.0, 64.0),
            'far_rim': (72.0, 232.0, 224.0),
            'mid_col': (22.0, 12.0, 50.0),
            'shoulder_col': (26.0, 106.0, 128.0),
            'road_col': (13.0, 12.0, 26.0),
            'stripe_col': (88.0, 252.0, 236.0),
            'lower_col': (12.0, 34.0, 64.0),
            'reflect': 0.96,
            'water_mode': 0.65,
            'star_vis': 0.88,
            'headlight_power': 0.86,
            'accent_a': (56.0, 255.0, 232.0),
            'accent_b': (236.0, 92.0, 255.0),
            'weather': 'spores',
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__w = self._width
        self.__h = self._height
        self.__dt = 0.033
        self.__time = 0.0
        self.__drive_speed = 1.0
        self.__biome_duration = 15.0
        self.__road_speed = 26.0
        self.__biome_dist = 390.0
        self.__world_dist = 0.0

        self.__sky_h = 23
        self.__shoulder_y = 23
        self.__road_top = 24
        self.__road_bot = 27
        self.__stripe_y = 25
        self.__lower_top = 28
        self.__lower_h = 4
        self.__small = False

        self.__vehicle_style = 'coupe'
        self.__vehicle_palette = 0
        self.__car_x = 16.0
        self.__car_bob = 0.0
        self.__wheel_phase = 0.0

        self.__gx = np.zeros((1, 1), dtype=np.float64)
        self.__gy = np.zeros((1, 1), dtype=np.float64)
        self.__sky_x = np.zeros((1, 1), dtype=np.float64)
        self.__sky_y = np.zeros((1, 1), dtype=np.float64)
        self.__sky_t = np.zeros((1, 1), dtype=np.float64)
        self.__col_idx = np.zeros(1, dtype=np.float64)
        self.__canvas = np.zeros((1, 1, 3), dtype=np.float64)

        self.__biome_cache: dict[int, dict[str, Any]] = {}
        self.__epoch_orders: dict[int, list[int]] = {}
        self.__epoch_seeds: dict[int, int] = {}

        self.__stars: list[dict[str, Any]] = []
        self.__props: list[dict[str, Any]] = []
        self.__next_prop_x = 0.0
        self.__next_pole_x = 0.0
        self.__next_lamp_x = 0.0
        self.__next_diner_biome = -1
        self.__fg_posts: list[float] = []
        self.__next_fg_x = 0.0

        self.__oncoming: dict[str, Any] | None = None
        self.__next_oncoming = 4.5
        self.__exhaust: list[dict[str, float]] = []
        self.__exhaust_accum = 0.0

        self.__particles: list[dict[str, float]] = []
        self.__fireflies: list[dict[str, float]] = []
        self.__birds: list[dict[str, float]] = []

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__small = (w < 48) or (h < 24)

        tick_sleep = self.get_tick_sleep()
        if tick_sleep and tick_sleep > 0:
            self.__dt = float(tick_sleep)
        else:
            raw_ts = Config.get('screensavers.configs.road_trip.tick_sleep', 0.033)
            ts = 0.033 if raw_ts is None else float(raw_ts)
            self.__dt = ts if ts > 0 else 0.033

        raw_spd = Config.get('screensavers.configs.road_trip.drive_speed', 1.0)
        self.__drive_speed = max(0.2, 1.0 if raw_spd is None else float(raw_spd))

        raw_dur = Config.get('screensavers.configs.road_trip.biome_duration', 15.0)
        self.__biome_duration = max(4.0, 15.0 if raw_dur is None else float(raw_dur))

        # Road scroll speed in foreground road pixels per second
        self.__road_speed = 26.0 * self.__drive_speed * (w / 64.0)
        self.__biome_dist = max(40.0, self.__road_speed * self.__biome_duration)
        self.__time = 0.0
        self.__world_dist = 0.0

        # Vertical layout calibrated for razor-sharp 64x32 and clean 32x16
        if h == 32:
            self.__sky_h = 23
            self.__shoulder_y = 23
            self.__road_top = 24
            self.__stripe_y = 25
            self.__road_bot = 27
            self.__lower_top = 28
        elif h == 16:
            self.__sky_h = 10
            self.__shoulder_y = 10
            self.__road_top = 11
            self.__stripe_y = 12
            self.__road_bot = 13
            self.__lower_top = 14
        else:
            self.__sky_h = max(6, int(round(h * 0.71875)))
            self.__shoulder_y = min(h - 4, self.__sky_h)
            road_h = max(3, int(round(h * 0.125)))
            self.__road_top = min(h - 3, self.__shoulder_y + 1)
            self.__road_bot = min(h - 2, self.__road_top + road_h - 1)
            self.__stripe_y = self.__road_top + max(1, (self.__road_bot - self.__road_top) // 2)
            self.__lower_top = min(h - 1, self.__road_bot + 1)
        self.__lower_h = max(1, h - self.__lower_top)

        # Vehicle selection (retro sports coupe or vintage camper van)
        self.__vehicle_style = 'coupe' if random.random() < 0.65 else 'van'
        self.__vehicle_palette = random.randint(0, 1)
        self.__car_x = float(int(round(w * 0.25)))  # x=16 on W=64, x=8 on W=32
        self.__car_bob = 0.0
        self.__wheel_phase = 0.0

        # Precomputed coordinate grids
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.__sky_y, self.__sky_x = np.mgrid[0:self.__sky_h, 0:w].astype(np.float64)
        self.__sky_t = np.linspace(0.0, 1.0, self.__sky_h, dtype=np.float64)[:, np.newaxis]
        self.__col_idx = np.arange(w, dtype=np.float64)
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)

        # Biome caches
        self.__biome_cache = {}
        self.__epoch_orders = {}
        self.__epoch_seeds = {}

        # Persistent starfield
        self.__stars = []
        n_stars = max(12, int(w * self.__sky_h / 52))
        for _ in range(n_stars):
            tint = random.choice([
                (235.0, 244.0, 255.0),
                (255.0, 240.0, 210.0),
                (195.0, 224.0, 255.0),
                (255.0, 206.0, 232.0),
            ])
            self.__stars.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(0.5, max(2.0, self.__sky_h * 0.68)),
                'depth': random.uniform(0.02, 0.06),
                'col': tint,
                'base_b': random.uniform(0.32, 0.92),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.4, 3.8),
            })

        # Roadside props & foreground speed markers
        self.__props = []
        self.__next_prop_x = 0.0
        self.__next_pole_x = 6.0
        self.__next_lamp_x = 8.0
        self.__next_diner_biome = -1
        self.__fg_posts = []
        self.__next_fg_x = 10.0
        self.__populate_initial_props()

        # Traffic & exhaust
        self.__oncoming = None
        self.__next_oncoming = random.uniform(4.0, 7.5)
        self.__exhaust = []
        self.__exhaust_accum = 0.0

        # Weather particles (rain / snow / spores)
        self.__particles = []
        n_part = 36 if not self.__small else 14
        for _ in range(n_part):
            self.__particles.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(0.0, float(h)),
                'speed': random.uniform(0.75, 1.35),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'kind': random.random(),
            })

        # Fireflies (redwoods & remixed biomes)
        self.__fireflies = []
        n_ff = 14 if not self.__small else 6
        for _ in range(n_ff):
            self.__fireflies.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(float(max(4, self.__sky_h - 10)), float(h - 1)),
                'vx': random.uniform(-4.5, -1.5),
                'vy': random.uniform(-1.0, 1.0),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(2.2, 4.6),
            })

        # Dawn seabirds (ocean causeway)
        self.__birds = []
        n_birds = 4 if not self.__small else 2
        for i in range(n_birds):
            self.__birds.append({
                'x': random.uniform(float(w) * 0.25, float(w) * 0.92),
                'y': random.uniform(2.0, max(3.0, self.__sky_h * 0.45)),
                'vx': -random.uniform(3.2, 5.8) * (w / 64.0),
                'phase': i * 1.4 + random.uniform(0.0, 1.0),
            })

    # ------------------------------------------------------------------
    # INFINITE PROCEDURAL BIOME SYSTEM (O(1) BOUNDED CACHE)
    # ------------------------------------------------------------------

    def __get_biome(self, idx: int) -> dict[str, Any]:
        idx = max(0, idx)
        if idx in self.__biome_cache:
            return self.__biome_cache[idx]

        n_base = len(self._BASE_BIOMES)
        if idx < n_base:
            base = self._BASE_BIOMES[idx]
            biome: dict[str, Any] = {
                'index': idx,
                'epoch': 0,
                'kind': base['kind'],
                'sky_top': np.array(base['sky_top'], dtype=np.float64),
                'sky_mid': np.array(base['sky_mid'], dtype=np.float64),
                'sky_bot': np.array(base['sky_bot'], dtype=np.float64),
                'far_col': np.array(base['far_col'], dtype=np.float64),
                'far_rim': np.array(base['far_rim'], dtype=np.float64),
                'mid_col': np.array(base['mid_col'], dtype=np.float64),
                'shoulder_col': np.array(base['shoulder_col'], dtype=np.float64),
                'road_col': np.array(base['road_col'], dtype=np.float64),
                'stripe_col': np.array(base['stripe_col'], dtype=np.float64),
                'lower_col': np.array(base['lower_col'], dtype=np.float64),
                'reflect': float(base['reflect']),
                'water_mode': float(base['water_mode']),
                'star_vis': float(base['star_vis']),
                'headlight_power': float(base['headlight_power']),
                'accent_a': np.array(base['accent_a'], dtype=np.float64),
                'accent_b': np.array(base['accent_b'], dtype=np.float64),
                'weather': str(base['weather']),
                'hue_shift': 0.0,
                'extra_aurora': 0.0,
            }
        else:
            epoch = idx // n_base
            pos = idx % n_base
            if epoch not in self.__epoch_orders:
                rng = random.Random(epoch * 9137 + 4219)
                order = list(range(n_base))
                rng.shuffle(order)
                # Avoid immediate repeat across epoch boundary
                prev_last = (
                    self.__epoch_orders[epoch - 1][-1]
                    if (epoch - 1) in self.__epoch_orders
                    else n_base - 1
                )
                if order[0] == prev_last:
                    order[0], order[1] = order[1], order[0]
                self.__epoch_orders[epoch] = order
                self.__epoch_seeds[epoch] = rng.randint(1, 100000)
                if len(self.__epoch_orders) > 8:
                    old_e = min(self.__epoch_orders.keys())
                    del self.__epoch_orders[old_e]
                    self.__epoch_seeds.pop(old_e, None)

            base_idx = self.__epoch_orders[epoch][pos]
            base = self._BASE_BIOMES[base_idx]
            rng = random.Random(self.__epoch_seeds[epoch] + pos * 577)

            hue_shift = rng.uniform(0.08, 0.92)
            accent_shift = (hue_shift + rng.uniform(0.18, 0.48)) % 1.0
            terrain_shift = (hue_shift * 0.65) % 1.0

            weather = str(base['weather'])
            if rng.random() < 0.35:
                weather = rng.choice(['rain', 'snow', 'fireflies', 'spores', 'none'])
            extra_aurora = 0.72 if (base['kind'] != 'alpine' and rng.random() < 0.24) else 0.0
            reflect = float(base['reflect'])
            if weather == 'rain':
                reflect = max(reflect, 0.82)

            biome = {
                'index': idx,
                'epoch': epoch,
                'kind': base['kind'],
                'sky_top': np.array(_shift_rgb_hue(base['sky_top'], hue_shift), dtype=np.float64),
                'sky_mid': np.array(_shift_rgb_hue(base['sky_mid'], hue_shift), dtype=np.float64),
                'sky_bot': np.array(_shift_rgb_hue(base['sky_bot'], hue_shift), dtype=np.float64),
                'far_col': np.array(_shift_rgb_hue(base['far_col'], terrain_shift), dtype=np.float64),
                'far_rim': np.array(_shift_rgb_hue(base['far_rim'], hue_shift), dtype=np.float64),
                'mid_col': np.array(_shift_rgb_hue(base['mid_col'], terrain_shift), dtype=np.float64),
                'shoulder_col': np.array(_shift_rgb_hue(base['shoulder_col'], terrain_shift), dtype=np.float64),
                'road_col': np.array(_shift_rgb_hue(base['road_col'], terrain_shift, 0.85, 1.0), dtype=np.float64),
                'stripe_col': np.array(_shift_rgb_hue(base['stripe_col'], accent_shift, 0.9, 1.0), dtype=np.float64),
                'lower_col': np.array(_shift_rgb_hue(base['lower_col'], terrain_shift), dtype=np.float64),
                'reflect': reflect,
                'water_mode': float(base['water_mode']),
                'star_vis': max(float(base['star_vis']), 0.65 if extra_aurora > 0 else 0.0),
                'headlight_power': float(base['headlight_power']),
                'accent_a': np.array(_shift_rgb_hue(base['accent_a'], accent_shift), dtype=np.float64),
                'accent_b': np.array(_shift_rgb_hue(base['accent_b'], accent_shift), dtype=np.float64),
                'weather': weather,
                'hue_shift': hue_shift,
                'extra_aurora': extra_aurora,
            }

        self.__biome_cache[idx] = biome
        if len(self.__biome_cache) > 12:
            min_keep = max(0, idx - 4)
            for old_k in list(self.__biome_cache.keys()):
                if old_k < min_keep:
                    del self.__biome_cache[old_k]
        return biome

    def __biome_blend_at(self, dist: float) -> tuple[dict[str, Any], dict[str, Any], float]:
        if dist <= 0.0:
            b0 = self.__get_biome(0)
            return b0, b0, 0.0
        pos = dist / self.__biome_dist
        idx = int(math.floor(pos))
        frac = pos - idx
        blend = _smoothstep(0.76, 1.0, frac)
        return self.__get_biome(idx), self.__get_biome(idx + 1), blend

    def __biome_weight(self, kind: str, ba: dict[str, Any], bb: dict[str, Any], u: float) -> float:
        w = 0.0
        if ba['kind'] == kind:
            w += 1.0 - u
        if bb['kind'] == kind:
            w += u
        return w

    def __weather_weight(self, weather: str, ba: dict[str, Any], bb: dict[str, Any], u: float) -> float:
        w = 0.0
        if ba['weather'] == weather:
            w += 1.0 - u
        if bb['weather'] == weather:
            w += u
        return w

    # ------------------------------------------------------------------
    # ROADSIDE LANDMARKS & PROP SPAWNING
    # ------------------------------------------------------------------

    def __populate_initial_props(self):
        """Seed vivid roadside props right from tick 0 (including desert motel sign!)."""
        w = float(self.__w)
        scale = w / 64.0
        self.__next_prop_x = 4.0 * scale
        self.__next_pole_x = 8.0 * scale
        self.__next_lamp_x = 12.0 * scale
        self.__next_fg_x = 14.0 * scale
        # Place a signature glowing neon diner/motel sign just ahead so after
        # ~60 warm-up ticks it glides heroically across the golden sunset!
        diner_x = 76.0 * scale
        b0 = self.__get_biome(0)
        self.__props.append({
            'x': diner_x,
            'kind': 'diner_sign',
            'height': 11.0 if not self.__small else 6.0,
            'seed': 0.42,
            'col_a': b0['accent_a'].copy(),
            'col_b': b0['accent_b'].copy(),
            'parallax': 0.72,
        })
        self.__next_diner_biome = 0
        self.__ensure_props()

    def __ensure_props(self):
        """Spawn roadside props ahead of right edge and prune props behind camera."""
        w = float(self.__w)
        scale = w / 64.0
        # Layer 3 scrolls at parallax = 0.72 relative to world_dist
        p_cam = self.__world_dist * 0.72
        spawn_horizon = p_cam + w + 26.0 * scale

        # 1. Main biome roadside landmarks
        while self.__next_prop_x < spawn_horizon:
            px = self.__next_prop_x
            # Convert prop parallax x back to world_dist for biome lookup
            approx_world = px / 0.72
            ba, bb, u = self.__biome_blend_at(approx_world)
            dom = bb if u > 0.5 else ba
            kind = dom['kind']
            b_idx = dom['index']

            if kind == 'desert':
                # Spawn a glowing neon diner/motel sign once per desert biome (in addition to initial)
                pos_in_biome = (approx_world % self.__biome_dist) / self.__biome_dist
                if b_idx != self.__next_diner_biome and 0.25 < pos_in_biome < 0.78:
                    self.__next_diner_biome = b_idx
                    self.__props.append({
                        'x': px,
                        'kind': 'diner_sign',
                        'height': 11.0 if not self.__small else 6.0,
                        'seed': random.random(),
                        'col_a': dom['accent_a'].copy(),
                        'col_b': dom['accent_b'].copy(),
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(18.0, 26.0) * scale
                else:
                    self.__props.append({
                        'x': px,
                        'kind': 'cactus',
                        'height': random.uniform(4.5, 8.0) * (self.__h / 32.0),
                        'seed': random.random(),
                        'arm_l': random.uniform(0.35, 0.65),
                        'arm_r': random.uniform(0.45, 0.78),
                        'col_a': dom['mid_col'].copy(),
                        'col_b': dom['far_rim'].copy(),
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(10.0, 19.0) * scale

            elif kind == 'redwoods':
                is_giant = random.random() < 0.68
                self.__props.append({
                    'x': px,
                    'kind': 'redwood' if is_giant else 'pine_bush',
                    'height': (
                        float(self.__sky_h) - random.uniform(0.0, 4.0)
                        if is_giant
                        else random.uniform(5.0, 8.5) * (self.__h / 32.0)
                    ),
                    'width': (2 if (not self.__small and random.random() < 0.55) else 1),
                    'seed': random.random(),
                    'col_a': dom['mid_col'].copy(),
                    'col_b': dom['far_rim'].copy(),
                    'parallax': 0.72,
                })
                self.__next_prop_x += random.uniform(9.5, 16.5) * scale

            elif kind == 'neon_city':
                if random.random() < 0.24:
                    self.__props.append({
                        'x': px,
                        'kind': 'neon_gantry',
                        'height': 11.0 if not self.__small else 6.0,
                        'seed': random.random(),
                        'col_a': dom['accent_a'].copy(),
                        'col_b': dom['accent_b'].copy(),
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(22.0, 32.0) * scale
                else:
                    self.__next_prop_x += random.uniform(12.0, 20.0) * scale

            elif kind == 'alpine':
                if random.random() < 0.16:
                    self.__props.append({
                        'x': px,
                        'kind': 'chalet_lamp',
                        'height': 6.0 if not self.__small else 4.0,
                        'seed': random.random(),
                        'col_a': np.array([255.0, 194.0, 86.0]),
                        'col_b': dom['far_rim'].copy(),
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(14.0, 20.0) * scale
                else:
                    self.__props.append({
                        'x': px,
                        'kind': 'snow_pine',
                        'height': random.uniform(6.0, 11.5) * (self.__h / 32.0),
                        'seed': random.random(),
                        'col_a': dom['mid_col'].copy(),
                        'col_b': dom['far_rim'].copy(),
                        'parallax': 0.72,
                    })
                    self.__next_prop_x += random.uniform(8.5, 15.0) * scale

            elif kind == 'causeway':
                self.__props.append({
                    'x': px,
                    'kind': 'bridge_lamp',
                    'height': 8.5 if not self.__small else 5.0,
                    'seed': random.random(),
                    'col_a': dom['accent_a'].copy(),
                    'col_b': dom['shoulder_col'].copy(),
                    'parallax': 0.72,
                })
                self.__next_prop_x += 17.0 * scale

            else:  # salt_flats
                is_spire = random.random() < 0.58
                self.__props.append({
                    'x': px,
                    'kind': 'crystal_spire' if is_spire else 'spore_stalk',
                    'height': random.uniform(5.0, 11.5) * (self.__h / 32.0),
                    'seed': random.random(),
                    'col_a': dom['accent_a'].copy(),
                    'col_b': dom['accent_b'].copy(),
                    'parallax': 0.72,
                })
                self.__next_prop_x += random.uniform(10.0, 17.0) * scale

        # 2. Rhythmic desert wooden telephone poles (with catenary wires!)
        while self.__next_pole_x < spawn_horizon:
            px = self.__next_pole_x
            ba, bb, u = self.__biome_blend_at(px / 0.72)
            dom = bb if u > 0.5 else ba
            if dom['kind'] == 'desert':
                self.__props.append({
                    'x': px,
                    'kind': 'tel_pole',
                    'height': 9.0 if not self.__small else 5.0,
                    'seed': 0.0,
                    'col_a': np.array([34.0, 18.0, 22.0]),
                    'col_b': dom['far_rim'].copy(),
                    'parallax': 0.72,
                })
            self.__next_pole_x += 21.0 * scale

        # 3. Rhythmic overhead streetlamps in Neon Overpass
        while self.__next_lamp_x < spawn_horizon:
            px = self.__next_lamp_x
            ba, bb, u = self.__biome_blend_at(px / 0.72)
            dom = bb if u > 0.5 else ba
            if dom['kind'] == 'neon_city':
                use_cyan = (int(px / max(1.0, 19.0 * scale)) % 2) == 1
                lamp_col = dom['accent_a'].copy() if use_cyan else np.array([255.0, 186.0, 74.0])
                self.__props.append({
                    'x': px,
                    'kind': 'streetlamp',
                    'height': 12.0 if not self.__small else 6.0,
                    'seed': 1.0 if use_cyan else 0.0,
                    'col_a': lamp_col,
                    'col_b': np.array([38.0, 44.0, 62.0]),
                    'parallax': 0.72,
                })
            self.__next_lamp_x += 19.0 * scale

        # 4. Ultra-fast foreground road-edge speed markers (1.42x parallax)
        fg_cam = self.__world_dist * 1.42
        while self.__next_fg_x < fg_cam + w + 24.0 * scale:
            self.__fg_posts.append(self.__next_fg_x)
            self.__next_fg_x += random.uniform(22.0, 36.0) * scale

        # Prune off-screen props strictly for O(1) memory
        prune_x = p_cam - 28.0 * scale
        if self.__props and len(self.__props) > 4:
            self.__props = [p for p in self.__props if p['x'] >= prune_x]
        fg_prune = fg_cam - 12.0 * scale
        if self.__fg_posts and self.__fg_posts[0] < fg_prune:
            self.__fg_posts = [fx for fx in self.__fg_posts if fx >= fg_prune]

    # ------------------------------------------------------------------
    # MAIN SIMULATION & RENDER TICK
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        self.__world_dist += self.__road_speed * dt
        self.__wheel_phase += self.__road_speed * dt * 0.95
        self.__car_bob = (
            0.22 * math.sin(self.__time * 9.6)
            + 0.09 * math.sin(self.__time * 21.4 + 0.7)
        )

        self.__ensure_props()
        ba, bb, blend_u = self.__biome_blend_at(self.__world_dist)
        self.__update_traffic_and_particles(dt, ba, bb, blend_u)

        # All render passes mutate self.__canvas in-place!
        self.__canvas[:] = 0.0

        self.__render_sky_and_celestials(ba, bb, blend_u)
        self.__render_far_parallax(ba, bb, blend_u)
        self.__render_mid_parallax(ba, bb, blend_u)
        self.__render_roadside_props(ba, bb, blend_u)
        self.__render_road_surface(ba, bb, blend_u)
        self.__render_oncoming_car()
        self.__render_exhaust()
        self.__render_headlight_cone(ba, bb, blend_u)
        self.__render_hero_vehicle(ba, bb, blend_u)
        self.__render_streetlamp_beams()
        self.__render_lower_strip_and_reflections(ba, bb, blend_u)
        self.__render_weather_and_ambients(ba, bb, blend_u)

        frame = np.clip(self.__canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_traffic_and_particles(
        self,
        dt: float,
        ba: dict[str, Any],
        bb: dict[str, Any],
        u: float,
    ):
        w = float(self.__w)
        h = float(self.__h)
        scale = w / 64.0
        ds = self.__road_speed * dt

        # Stars subtle horizontal parallax drift
        for st in self.__stars:
            st['x'] = (st['x'] - ds * st['depth']) % w

        # Occasional oncoming car in far lane
        if self.__oncoming is not None:
            oc = self.__oncoming
            oc['x'] -= oc['speed'] * dt
            if oc['x'] < -14.0 * scale:
                self.__oncoming = None
                self.__next_oncoming = random.uniform(6.5, 12.5)
        else:
            self.__next_oncoming -= dt
            if self.__next_oncoming <= 0.0:
                self.__oncoming = {
                    'x': w + 8.0 * scale,
                    'speed': self.__road_speed * random.uniform(1.85, 2.35),
                    'body_col': random.choice([
                        (44.0, 56.0, 82.0),
                        (68.0, 42.0, 52.0),
                        (42.0, 68.0, 68.0),
                        (58.0, 58.0, 70.0),
                    ]),
                }

        # Subtle exhaust puffs drifting behind tailpipe
        self.__exhaust_accum += dt * (4.2 * self.__drive_speed)
        if self.__exhaust_accum >= 1.0:
            self.__exhaust_accum = 0.0
            if len(self.__exhaust) < 8:
                self.__exhaust.append({
                    'x': self.__car_x - 0.6,
                    'y': float(self.__road_bot) - 0.6 + self.__car_bob * 0.4,
                    'vx': -self.__road_speed * 0.42,
                    'vy': random.uniform(-1.3, -0.4),
                    'age': 0.0,
                    'life': random.uniform(0.32, 0.56),
                })
        alive_ex: list[dict[str, float]] = []
        for puff in self.__exhaust:
            puff['age'] += dt
            if puff['age'] < puff['life']:
                puff['x'] += puff['vx'] * dt
                puff['y'] += puff['vy'] * dt
                puff['vx'] *= max(0.2, 1.0 - 1.8 * dt)
                alive_ex.append(puff)
        self.__exhaust = alive_ex

        # Weather particles (rain / snow / bioluminescent spores)
        rain_w = self.__weather_weight('rain', ba, bb, u)
        snow_w = self.__weather_weight('snow', ba, bb, u)
        spore_w = self.__weather_weight('spores', ba, bb, u)
        for p in self.__particles:
            spd = p['speed']
            if rain_w >= snow_w and rain_w >= spore_w and rain_w > 0.05:
                p['x'] -= (18.0 + self.__road_speed * 0.45) * spd * dt
                p['y'] += 38.0 * spd * dt
            elif snow_w >= spore_w and snow_w > 0.05:
                p['x'] -= (8.0 + self.__road_speed * 0.28) * spd * dt
                p['y'] += (7.5 + 2.5 * math.sin(self.__time * 2.2 + p['phase'])) * spd * dt
            else:
                p['x'] -= (4.5 + self.__road_speed * 0.16) * spd * dt
                p['y'] += (-3.4 + 1.8 * math.sin(self.__time * 2.6 + p['phase'])) * spd * dt
            p['x'] %= w
            p['y'] %= h

        # Fireflies along redwood shoulder
        for ff in self.__fireflies:
            ff['x'] = (ff['x'] + (ff['vx'] - self.__road_speed * 0.24) * dt) % w
            ff['y'] += (ff['vy'] + math.sin(self.__time * 2.8 + ff['phase']) * 1.4) * dt
            y_lo = float(max(4, self.__sky_h - 11))
            y_hi = float(h - 1)
            if ff['y'] < y_lo:
                ff['y'] = y_lo
                ff['vy'] = abs(ff['vy'])
            elif ff['y'] > y_hi:
                ff['y'] = y_hi
                ff['vy'] = -abs(ff['vy'])

        # Dawn seabirds
        for b in self.__birds:
            b['x'] += b['vx'] * dt
            b['phase'] += dt * 7.8
            if b['x'] < -5.0:
                b['x'] = w + random.uniform(2.0, 12.0)
                b['y'] = random.uniform(2.0, max(3.5, self.__sky_h * 0.46))

    # ------------------------------------------------------------------
    # RENDER PASS 1: SKY, STARS, SUN, TWIN MOONS, AURORA & CLOUDS
    # ------------------------------------------------------------------

    def __render_sky_and_celestials(
        self,
        ba: dict[str, Any],
        bb: dict[str, Any],
        u: float,
    ):
        w = self.__w
        sky_h = self.__sky_h
        now = self.__time
        sx = self.__sky_x
        sy = self.__sky_y
        t = self.__sky_t

        # 3-stop smooth sky gradient (zenith -> mid -> horizon)
        top_c = ba['sky_top'] * (1.0 - u) + bb['sky_top'] * u
        mid_c = ba['sky_mid'] * (1.0 - u) + bb['sky_mid'] * u
        bot_c = ba['sky_bot'] * (1.0 - u) + bb['sky_bot'] * u

        lower_half = np.clip((t - 0.52) / 0.48, 0.0, 1.0)[:, :, np.newaxis]
        upper_half = np.clip(t / 0.52, 0.0, 1.0)[:, :, np.newaxis]
        sky_col = np.where(
            t[:, :, np.newaxis] <= 0.52,
            top_c * (1.0 - upper_half) + mid_c * upper_half,
            mid_c * (1.0 - lower_half) + bot_c * lower_half,
        )
        self.__canvas[0:sky_h, :, :] = sky_col

        # Stars
        star_vis = ba['star_vis'] * (1.0 - u) + bb['star_vis'] * u
        if star_vis > 0.04:
            for st in self.__stars:
                tw = 0.56 + 0.44 * math.sin(now * st['speed'] + st['phase'])
                b = st['base_b'] * tw * star_vis
                c = st['col']
                self.__add_subpixel(st['x'], st['y'], (c[0] * b, c[1] * b, c[2] * b), max_y=sky_h)

        # 1. Golden Desert OutRun Striped Setting Sun
        des_w = self.__biome_weight('desert', ba, bb, u)
        if des_w > 0.02:
            dom = bb if bb['kind'] == 'desert' else ba
            hs = dom['hue_shift']
            sun_x = w * 0.72
            sun_y = sky_h * 0.63
            sun_r = max(2.8, min(w, sky_h) * 0.25)
            dx = sx - sun_x
            dy = sy - sun_y
            dist = np.sqrt(dx * dx + dy * dy)
            halo = np.exp(-(dist * dist) / max(12.0, (sun_r * 2.5) ** 2)) * des_w * 0.44
            halo_col = np.array(_shift_rgb_hue((255.0, 132.0, 56.0), hs))
            self.__canvas[0:sky_h] += halo_col * halo[:, :, np.newaxis]

            disk = np.clip((sun_r + 0.45 - dist) / 0.85, 0.0, 1.0) * des_w
            if np.any(disk > 0.01):
                vf = np.clip((sy - (sun_y - sun_r)) / max(1.0, 2.0 * sun_r), 0.0, 1.0)
                # Iconic synthwave horizontal scanlines across lower half of sunset sun
                slit = np.where(
                    vf > 0.52,
                    np.where(((np.floor(sy) % 2.0) < 0.5) | (vf < 0.58), 1.0, 0.16),
                    1.0,
                )
                c_top = np.array(_shift_rgb_hue((255.0, 248.0, 134.0), hs))
                c_bot = np.array(_shift_rgb_hue((255.0, 58.0, 128.0), hs))
                sun_rgb = c_top * (1.0 - vf[:, :, np.newaxis]) + c_bot * vf[:, :, np.newaxis]
                a = (disk * slit)[:, :, np.newaxis]
                self.__canvas[0:sky_h] = self.__canvas[0:sky_h] * (1.0 - a) + sun_rgb * a

        # 2. Coastal Redwoods Pale Moon + Diagonal Silver Moonbeams
        red_w = self.__biome_weight('redwoods', ba, bb, u)
        if red_w > 0.02:
            dom = bb if bb['kind'] == 'redwoods' else ba
            hs = dom['hue_shift']
            mx = w * 0.68
            my = max(2.2, sky_h * 0.21)
            mr = max(1.4, min(w, sky_h) * 0.095)
            dx = sx - mx
            dy = sy - my
            dist = np.sqrt(dx * dx + dy * dy)
            m_halo = np.exp(-(dist * dist) / max(10.0, (mr * 3.4) ** 2)) * red_w * 0.38
            m_disk = np.clip((mr + 0.45 - dist) / 0.85, 0.0, 1.0) * red_w
            m_col = np.array(_shift_rgb_hue((218.0, 238.0, 255.0), hs))
            self.__canvas[0:sky_h] += m_col * (m_halo + m_disk * 0.92)[:, :, np.newaxis]

            # Diagonal moonbeams slanting gently through the upper redwood canopy
            beam_scroll = self.__world_dist * 0.09
            beam_coord = (sx + beam_scroll) * 0.26 + sy * 0.34
            shafts = np.clip(np.sin(beam_coord) * 0.6 + np.sin(beam_coord * 1.9 + 1.2) * 0.4, 0.0, 1.0) ** 3.0
            vert = np.clip(1.0 - t * 0.45, 0.2, 1.0)
            beam_col = np.array(_shift_rgb_hue((136.0, 206.0, 224.0), hs))
            self.__canvas[0:sky_h] += beam_col * (shafts * vert * red_w * 0.22)[:, :, np.newaxis]

        # 3. Alpine Snow & Remixed Realms: Rippling Emerald & Violet Aurora Ribbons!
        aur_w = (
            self.__biome_weight('alpine', ba, bb, u)
            + ba['extra_aurora'] * (1.0 - u)
            + bb['extra_aurora'] * u
        )
        aur_w = min(1.0, aur_w)
        if aur_w > 0.02:
            dom = bb if (bb['kind'] == 'alpine' or bb['extra_aurora'] > 0) else ba
            hs = dom['hue_shift']
            nx = sx / max(1.0, float(w))
            ny = sy / max(1.0, float(sky_h))
            drift = self.__world_dist * 0.004
            c1 = 0.22 + 0.12 * np.sin((nx + drift) * 6.4 + now * 0.52)
            c2 = 0.38 + 0.11 * np.sin((nx + drift * 1.3) * 9.2 - now * 0.40 + 1.7)
            rays1 = np.clip(0.35 + 0.65 * np.sin((nx + drift) * 26.0 + now * 1.15 + np.sin(nx * 6.0) * 1.6), 0.0, 1.0)
            rays2 = np.clip(0.32 + 0.68 * np.sin((nx + drift) * 34.0 - now * 1.35), 0.0, 1.0)
            band1 = np.exp(-((ny - c1) / 0.16) ** 2) * rays1
            band2 = np.exp(-((ny - c2) / 0.14) ** 2) * rays2 * 0.78
            env = np.clip(band1 + band2, 0.0, 1.45) * np.clip((0.86 - ny) * 2.4, 0.0, 1.0)
            c_em = np.array(_shift_rgb_hue((26.0, 255.0, 162.0), hs))
            c_vi = np.array(_shift_rgb_hue((198.0, 72.0, 255.0), hs))
            v_mix = np.clip((0.46 - ny) * 2.1, 0.0, 1.0)[:, :, np.newaxis]
            au_rgb = c_em * (1.0 - v_mix) + c_vi * v_mix
            self.__canvas[0:sky_h] += au_rgb * (env * aur_w * 0.92)[:, :, np.newaxis]

        # 4. Ocean Causeway Rose-Gold Rising Dawn Sun + Pastel Dawn Clouds
        sea_w = self.__biome_weight('causeway', ba, bb, u)
        if sea_w > 0.02:
            dom = bb if bb['kind'] == 'causeway' else ba
            hs = dom['hue_shift']
            sun_x = w * 0.74
            sun_y = sky_h * 0.72
            sun_r = max(2.2, min(w, sky_h) * 0.18)
            dx = sx - sun_x
            dy = sy - sun_y
            dist = np.sqrt(dx * dx + dy * dy)
            corona = np.exp(-(dist * dist) / max(16.0, (sun_r * 3.4) ** 2)) * sea_w * 0.62
            core = np.clip((sun_r + 0.4 - dist) / 0.75, 0.0, 1.0) * sea_w
            cor_col = np.array(_shift_rgb_hue((255.0, 186.0, 96.0), hs))
            sun_col = np.array(_shift_rgb_hue((255.0, 250.0, 206.0), hs))
            self.__canvas[0:sky_h] += cor_col * corona[:, :, np.newaxis]
            a = core[:, :, np.newaxis]
            self.__canvas[0:sky_h] = self.__canvas[0:sky_h] * (1.0 - a) + sun_col * a

            # Backlit wispy rose-gold dawn clouds
            c_scroll = self.__world_dist * 0.045
            cx = (sx + c_scroll) * 0.16
            cy = sy / max(1.0, float(sky_h))
            c_mask = (
                np.exp(-((cy - 0.28) / 0.08) ** 2)
                * np.clip(np.sin(cx) * 0.55 + np.sin(cx * 2.3 + 0.8) * 0.45 - 0.15, 0.0, 1.0)
            )
            cloud_col = np.array(_shift_rgb_hue((255.0, 178.0, 148.0), hs))
            self.__canvas[0:sky_h] += cloud_col * (c_mask * sea_w * 0.44)[:, :, np.newaxis]

        # 5. Alien Salt Flats: Surreal Giant Twin Moons!
        salt_w = self.__biome_weight('salt_flats', ba, bb, u)
        if salt_w > 0.02:
            dom = bb if bb['kind'] == 'salt_flats' else ba
            hs = dom['hue_shift']
            # Primary Giant Ringed Pearl-Lavender Moon
            m1x = w * 0.72
            m1y = sky_h * 0.36
            m1r = max(2.2, min(w, sky_h) * 0.20)
            dx1 = sx - m1x
            dy1 = sy - m1y
            d1 = np.sqrt(dx1 * dx1 + dy1 * dy1)

            # Tilted planetary ring around giant moon
            ang = -0.32
            rx = dx1 * math.cos(ang) + dy1 * math.sin(ang)
            ry = (-dx1 * math.sin(ang) + dy1 * math.cos(ang)) * 3.4
            rell = np.sqrt(rx * rx + ry * ry)
            ring = np.exp(-((rell - m1r * 1.72) / max(0.65, m1r * 0.22)) ** 2)
            ring_col = np.array(_shift_rgb_hue((136.0, 248.0, 242.0), hs))
            back_ring = ring * (ry < 0.0) * (d1 > m1r * 0.90) * salt_w * 0.72
            self.__canvas[0:sky_h] += ring_col * back_ring[:, :, np.newaxis]

            # Subtle moon atmosphere glow
            m1_halo = np.exp(-(d1 * d1) / max(12.0, (m1r * 2.2) ** 2)) * salt_w * 0.32
            self.__canvas[0:sky_h] += np.array(_shift_rgb_hue((140.0, 232.0, 248.0), hs)) * m1_halo[:, :, np.newaxis]

            disk1 = np.clip((m1r + 0.45 - d1) / 0.85, 0.0, 1.0) * salt_w
            if np.any(disk1 > 0.01):
                lit1 = np.clip(0.45 - (dx1 / max(1.0, m1r)) * 0.45 - (dy1 / max(1.0, m1r)) * 0.35, 0.14, 1.0)
                craters = 0.88 + 0.12 * np.sin(dx1 * 1.3 + dy1 * 0.9)
                m1_col = np.array(_shift_rgb_hue((224.0, 206.0, 255.0), hs))
                a1 = disk1[:, :, np.newaxis]
                self.__canvas[0:sky_h] = (
                    self.__canvas[0:sky_h] * (1.0 - a1)
                    + (m1_col * (lit1 * craters)[:, :, np.newaxis]) * a1
                )

            front_ring = ring * (ry >= -0.25) * salt_w * 0.82
            self.__canvas[0:sky_h] += ring_col * front_ring[:, :, np.newaxis]

            # Companion Smaller Luminous Coral-Gold Moon
            m2x = w * 0.56
            m2y = sky_h * 0.25
            m2r = max(1.3, min(w, sky_h) * 0.095)
            dx2 = sx - m2x
            dy2 = sy - m2y
            d2 = np.sqrt(dx2 * dx2 + dy2 * dy2)
            disk2 = np.clip((m2r + 0.45 - d2) / 0.80, 0.0, 1.0) * salt_w
            if np.any(disk2 > 0.01):
                lit2 = np.clip(0.55 - (dx2 / max(1.0, m2r)) * 0.42, 0.22, 1.0)
                m2_col = np.array(_shift_rgb_hue((255.0, 174.0, 128.0), hs))
                a2 = disk2[:, :, np.newaxis]
                self.__canvas[0:sky_h] = (
                    self.__canvas[0:sky_h] * (1.0 - a2)
                    + (m2_col * lit2[:, :, np.newaxis]) * a2
                )

    # ------------------------------------------------------------------
    # RENDER PASS 2: FAR PARALLAX (MESAS, PEAKS, CYBER SKYLINE, SEA)
    # ------------------------------------------------------------------

    def __far_height_for_kind(self, kind: str, wx: np.ndarray, sky_h: float) -> np.ndarray:
        """Vectorized far-horizon silhouette height in pixels above horizon."""
        if kind == 'desert':
            # Iconic stepped flat-topped Southwest red-rock mesas & buttes
            raw = (
                0.28
                + 0.16 * np.sin(wx * 0.055 + 0.4)
                + 0.12 * np.sin(wx * 0.13 + 1.9)
                + 0.05 * np.cos(wx * 0.27)
            )
            # Quantize softly into terraced mesa ledges!
            terraced = np.round(raw * 6.5) / 6.5
            return np.clip(terraced, 0.08, 0.48) * sky_h
        if kind == 'redwoods':
            raw = 0.34 + 0.12 * np.sin(wx * 0.075) + 0.07 * np.cos(wx * 0.19 + 1.1)
            return np.clip(raw, 0.14, 0.50) * sky_h
        if kind == 'neon_city':
            # Stepped cyberpunk skyscraper blocks!
            cell = np.floor(wx / 4.5).astype(np.int64)
            h_arr = np.empty_like(wx)
            for i in range(wx.shape[0]):
                c_id = int(cell[i])
                u = _hash_u(c_id + 101)
                h_arr[i] = 0.16 + 0.48 * (u ** 1.15)
            return h_arr * sky_h
        if kind == 'alpine':
            # Sharp jagged alpine triangular mountain peaks!
            p1 = np.abs(((wx * 0.042 + 0.3) % 2.0) - 1.0)
            p2 = np.abs(((wx * 0.078 + 1.1) % 2.0) - 1.0)
            raw = 0.16 + 0.40 * (1.0 - p1) + 0.18 * (1.0 - p2)
            return np.clip(raw, 0.14, 0.64) * sky_h
        if kind == 'causeway':
            # Distant deep-blue dawn ocean horizon strip!
            return np.full_like(wx, max(1.0, sky_h * 0.13))
        # salt_flats: low faceted crystalline distant spires
        p1 = np.abs(((wx * 0.085) % 2.0) - 1.0)
        raw = 0.08 + 0.22 * ((1.0 - p1) ** 2.2) + 0.06 * np.sin(wx * 0.15)
        return np.clip(raw, 0.06, 0.36) * sky_h

    def __render_far_parallax(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        w = self.__w
        sky_h = self.__sky_h
        wx = self.__col_idx + self.__world_dist * 0.085

        ha = self.__far_height_for_kind(ba['kind'], wx, float(sky_h))
        if ba['kind'] == bb['kind'] or u <= 0.001:
            fh = ha
        else:
            hb = self.__far_height_for_kind(bb['kind'], wx, float(sky_h))
            fh = ha * (1.0 - u) + hb * u

        top_y = np.clip(np.round(sky_h - fh).astype(np.int32), 2, sky_h)
        far_col = ba['far_col'] * (1.0 - u) + bb['far_col'] * u
        far_rim = ba['far_rim'] * (1.0 - u) + bb['far_rim'] * u
        sky_bot = ba['sky_bot'] * (1.0 - u) + bb['sky_bot'] * u

        mask = self.__sky_y >= top_y[np.newaxis, :]
        rim_mask = (self.__sky_y == top_y[np.newaxis, :]) & (top_y[np.newaxis, :] < sky_h)

        # Atmospheric haze near horizon + crisp sunlit/snow/neon top rim!
        haze = np.clip((self.__sky_y - top_y[np.newaxis, :]) / max(3.0, float(sky_h) * 0.45), 0.0, 1.0) * 0.28
        fill = far_col * (1.0 - haze[:, :, np.newaxis]) + sky_bot * haze[:, :, np.newaxis]
        self.__canvas[0:sky_h] = np.where(mask[:, :, np.newaxis], fill, self.__canvas[0:sky_h])

        # Sculpted alpine snow-capped upper peaks (high summits only, softly shaded!)
        alp_w = self.__biome_weight('alpine', ba, bb, u)
        if alp_w > 0.05:
            peak_elev = np.clip((sky_h * 0.64 - top_y[np.newaxis, :]) / max(2.0, sky_h * 0.30), 0.0, 1.0)
            dy_from_ridge = self.__sky_y - top_y[np.newaxis, :]
            snow_depth = np.clip(1.0 - dy_from_ridge / (1.4 + peak_elev * (2.6 if not self.__small else 1.4)), 0.0, 1.0)
            # Subtle directional moonlight shading on mountain ridges
            slope = np.gradient(top_y.astype(np.float64))[np.newaxis, :]
            lit_face = np.clip(0.68 - slope * 0.16, 0.32, 1.0)
            snow_a = mask * snow_depth * (0.28 + 0.62 * peak_elev) * lit_face * alp_w
            a3 = snow_a[:, :, np.newaxis]
            self.__canvas[0:sky_h] = self.__canvas[0:sky_h] * (1.0 - a3) + far_rim * a3
        else:
            rim_a = 0.62
            self.__canvas[0:sky_h] = np.where(
                rim_mask[:, :, np.newaxis],
                self.__canvas[0:sky_h] * (1.0 - rim_a) + far_rim * rim_a,
                self.__canvas[0:sky_h],
            )

        # Cyberpunk City Skyline glowing twinkling windows, rooftop neon, & red beacons!
        city_w = self.__biome_weight('neon_city', ba, bb, u)
        if city_w > 0.05:
            dom = bb if bb['kind'] == 'neon_city' else ba
            c_cyan = dom['accent_a']
            c_mag = dom['accent_b']
            c_amb = np.array([255.0, 198.0, 76.0])
            now = self.__time
            for x in range(w):
                ty = int(top_y[x])
                if ty >= sky_h - 2:
                    continue
                b_cell = int(math.floor(wx[x] / 4.5))
                local_x = int(math.floor(wx[x])) % 5
                # Glowing neon rooftop trim on select skyscrapers
                if _hash_u(b_cell * 19 + 7) > 0.48 and ty >= 1:
                    neon_c = c_cyan if (b_cell % 2 == 0) else c_mag
                    self.__canvas[ty, x] = (
                        self.__canvas[ty, x] * (1.0 - 0.88 * city_w) + neon_c * (0.88 * city_w)
                    )
                # Blinking red aviation beacon on tallest spire centers
                if local_x == 2 and _hash_u(b_cell * 31 + 3) > 0.62 and ty >= 3:
                    blink = 0.35 + 0.65 * max(0.0, math.sin(now * 3.4 + b_cell))
                    if ty - 2 >= 0:
                        self.__canvas[ty - 1, x] = self.__canvas[ty - 1, x] * 0.5 + np.array([28.0, 34.0, 56.0]) * 0.5
                        self.__canvas[ty - 2, x] += np.array([255.0, 38.0, 48.0]) * (blink * city_w)
                # Sparkling skyscraper windows across every tower!
                if local_x in (1, 3):
                    for wy in range(ty + 2, sky_h - 1, 2):
                        hval = _hash_u(b_cell * 97 + wy * 13 + local_x * 7)
                        if hval > 0.32:
                            tw = 0.72 + 0.28 * math.sin(now * 2.1 + hval * 20.0)
                            if hval > 0.78:
                                wcol = c_mag
                            elif hval > 0.54:
                                wcol = c_cyan
                            else:
                                wcol = c_amb
                            a = 0.88 * tw * city_w
                            self.__canvas[wy, x] = self.__canvas[wy, x] * (1.0 - a) + wcol * a

        # Distant Ocean Causeway Shimmering Horizon Sun-Path, Sailboat & Coastal Lighthouse!
        sea_w = self.__biome_weight('causeway', ba, bb, u)
        if sea_w > 0.08:
            dom = bb if bb['kind'] == 'causeway' else ba
            horizon_row = sky_h - (3 if not self.__small else 1)
            # Shimmering golden dawn sunpath across the distant ocean strip (horizon_row..sky_h-1)
            sun_x = w * 0.74
            for sy_row in range(max(0, horizon_row), sky_h):
                depth_r = (sy_row - horizon_row) / max(1.0, float(sky_h - horizon_row))
                sp = 2.4 + 3.6 * depth_r
                gl = np.exp(-(((self.__col_idx - sun_x) / sp) ** 2))
                rip = 0.55 + 0.45 * np.sin(self.__col_idx * 0.75 + sy_row * 2.3 - self.__time * 4.2)
                self.__canvas[sy_row, :, :] += np.array([255.0, 212.0, 128.0]) * (gl * rip * sea_w * 0.82)[:, np.newaxis]

            # Slow parallax sailboat gliding along the distant dawn horizon
            boat_period = float(w) * 1.35
            boat_x = (w * 0.36 - self.__world_dist * 0.065) % boat_period - w * 0.15
            bx = int(round(boat_x))
            if 1 <= bx < w - 2 and horizon_row >= 4:
                hull_c = np.array([28.0, 26.0, 48.0])
                sail_c = np.array([255.0, 224.0, 186.0])
                for ox in (-1, 0, 1):
                    self.__blend_px(bx + ox, horizon_row, hull_c, 0.92 * sea_w)
                self.__blend_px(bx, horizon_row - 1, sail_c, 0.94 * sea_w)
                self.__blend_px(bx + 1, horizon_row - 1, sail_c, 0.72 * sea_w)
                self.__blend_px(bx, horizon_row - 2, sail_c, 0.88 * sea_w)
                if not self.__small and horizon_row >= 5:
                    self.__blend_px(bx, horizon_row - 3, sail_c, 0.62 * sea_w)

            # Distant tiny coastal island lighthouse pulsing softly on the horizon
            lh_x = int(round((w * 0.88 - self.__world_dist * 0.055) % (w * 1.6) - w * 0.2))
            if 1 <= lh_x < w - 1 and horizon_row >= 5:
                lh_c = np.array([34.0, 30.0, 56.0])
                for dy in range(0, 3 if not self.__small else 2):
                    self.__blend_px(lh_x, horizon_row - dy, lh_c, 0.90 * sea_w)
                pulse = max(0.0, math.sin(self.__time * 2.8)) ** 3
                glow_y = horizon_row - (3 if not self.__small else 2)
                if glow_y >= 0:
                    lam_c = dom['accent_a'] * (0.45 + 0.85 * pulse) * sea_w
                    self.__add_subpixel(float(lh_x), float(glow_y), (float(lam_c[0]), float(lam_c[1]), float(lam_c[2])), max_y=sky_h)

    # ------------------------------------------------------------------
    # RENDER PASS 3: MID PARALLAX (RIDGES, REDWOOD CANOPY, CRYSTAL SPIRES)
    # ------------------------------------------------------------------

    def __mid_height_for_kind(self, kind: str, wx: np.ndarray, sky_h: float) -> np.ndarray:
        if kind == 'desert':
            raw = 0.14 + 0.07 * np.sin(wx * 0.11 + 2.0) + 0.04 * np.cos(wx * 0.25)
            return np.clip(raw, 0.06, 0.26) * sky_h
        if kind == 'redwoods':
            # Crisp pointed triangular coastal redwood/pine silhouettes!
            p1 = 1.0 - np.abs(((wx * 0.26) % 2.0) - 1.0)
            p2 = 1.0 - np.abs(((wx * 0.43 + 0.7) % 2.0) - 1.0)
            raw = 0.18 + 0.24 * (p1 ** 1.35) + 0.14 * (p2 ** 1.5)
            return np.clip(raw, 0.14, 0.54) * sky_h
        if kind == 'neon_city':
            # Midground low industrial overpass & warehouse blocks
            cell = np.floor(wx / 6.0).astype(np.int64)
            h_arr = np.empty_like(wx)
            for i in range(wx.shape[0]):
                h_arr[i] = 0.09 + 0.16 * _hash_u(int(cell[i]) + 509)
            return h_arr * sky_h
        if kind == 'alpine':
            teeth = np.abs(np.sin(wx * 0.72)) * 0.08
            raw = 0.16 + 0.07 * np.sin(wx * 0.10 + 0.8) + teeth
            return np.clip(raw, 0.08, 0.34) * sky_h
        if kind == 'causeway':
            # Keep open ocean completely clear!
            return np.zeros_like(wx)
        # salt_flats: low shimmering salt dunes & crystalline ridges
        spire = np.clip(np.sin(wx * 0.28) * np.sin(wx * 0.11 + 0.5), 0.0, 1.0) ** 2.0
        return (0.06 + 0.24 * spire) * sky_h

    def __render_mid_parallax(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        sky_h = self.__sky_h
        wx = self.__col_idx + self.__world_dist * 0.24

        ha = self.__mid_height_for_kind(ba['kind'], wx, float(sky_h))
        if ba['kind'] == bb['kind'] or u <= 0.001:
            mh = ha
        else:
            hb = self.__mid_height_for_kind(bb['kind'], wx, float(sky_h))
            mh = ha * (1.0 - u) + hb * u

        if float(np.max(mh)) > 0.35:
            top_y = np.clip(np.round(sky_h - mh).astype(np.int32), 2, sky_h)
            mid_col = ba['mid_col'] * (1.0 - u) + bb['mid_col'] * u
            mask = self.__sky_y >= top_y[np.newaxis, :]
            self.__canvas[0:sky_h] = np.where(mask[:, :, np.newaxis], mid_col, self.__canvas[0:sky_h])

            # Bioluminescent glowing edge on alien crystal mid-spires!
            salt_w = self.__biome_weight('salt_flats', ba, bb, u)
            if salt_w > 0.05:
                dom = bb if bb['kind'] == 'salt_flats' else ba
                rim = (self.__sky_y == top_y[np.newaxis, :]) & (top_y[np.newaxis, :] < sky_h - 1)
                pulse = 0.70 + 0.30 * math.sin(self.__time * 2.4)
                glow_c = dom['accent_a'] * (0.72 * pulse * salt_w)
                self.__canvas[0:sky_h] += np.where(rim[:, :, np.newaxis], glow_c, 0.0)

        # Redwood low-lying drifting silver-teal forest mist!
        red_w = self.__biome_weight('redwoods', ba, bb, u)
        if red_w > 0.04:
            dom = bb if bb['kind'] == 'redwoods' else ba
            hs = dom['hue_shift']
            m_scroll = self.__world_dist * 0.16
            mist_x = (self.__sky_x + m_scroll) * 0.18
            mist_y = self.__sky_y / max(1.0, float(sky_h))
            wave = 0.55 + 0.45 * np.sin(mist_x + np.sin(mist_x * 0.45) * 1.2)
            band = np.exp(-((mist_y - 0.84) / 0.16) ** 2) * wave
            mist_col = np.array(_shift_rgb_hue((78.0, 148.0, 152.0), hs))
            self.__canvas[0:sky_h] += mist_col * (band * red_w * 0.36)[:, :, np.newaxis]

    # ------------------------------------------------------------------
    # RENDER PASS 4: ROADSIDE LANDMARKS (SAGUARY, DINER, REDWOODS, LAMPS)
    # ------------------------------------------------------------------

    def __headlight_illumination(self, sx: float, sy: float, power: float) -> float:
        """Warm headlight spill factor [0, 1] hitting roadside objects ahead of the car."""
        nose_x = self.__car_x + (10.0 if not self.__small else 6.0)
        dx = sx - nose_x
        cone_len = 32.0 if not self.__small else 16.0
        if dx < 0.0 or dx > cone_len:
            return 0.0
        dy = (self.__road_bot - 1.2) - sy
        if dy < -2.0 or dy > 2.2 + dx * 0.28:
            return 0.0
        along = (1.0 - dx / cone_len) ** 1.35
        vert = max(0.0, 1.0 - max(0.0, dy) / (2.5 + dx * 0.28))
        return min(1.0, along * vert * power * 0.95)

    def __render_roadside_props(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        w = self.__w
        sky_h = self.__sky_h
        base_y = self.__shoulder_y
        now = self.__time
        p_cam = self.__world_dist * 0.72
        hl_power = ba['headlight_power'] * (1.0 - u) + bb['headlight_power'] * u
        warm_hl = np.array([255.0, 232.0, 168.0])

        # First draw catenary telephone wires smoothly connecting visible adjacent desert poles
        poles_sx: list[tuple[float, float]] = []
        for prop in self.__props:
            if prop['kind'] == 'tel_pole':
                sx = prop['x'] - p_cam
                if -26.0 <= sx <= w + 26.0:
                    poles_sx.append((sx, base_y - prop['height'] + 1.0))
        poles_sx.sort(key=lambda item: item[0])
        for i in range(len(poles_sx) - 1):
            x0, y0 = poles_sx[i]
            x1, _y1 = poles_sx[i + 1]
            span = x1 - x0
            if 4.0 < span < 30.0 * (w / 64.0):
                steps = max(4, int(span))
                for s in range(1, steps):
                    f = s / float(steps)
                    wx = x0 + span * f
                    if 0.0 <= wx < w:
                        sag = 1.6 * math.sin(f * math.pi)
                        self.__blend_subpixel(wx, y0 + sag, np.array([28.0, 14.0, 24.0]), 0.48, max_y=sky_h)

        # Draw each roadside landmark
        for prop in self.__props:
            sx = prop['x'] - p_cam
            if sx < -12.0 or sx > w + 12.0:
                continue
            ix = int(round(sx))
            kind = prop['kind']
            ph = max(3, int(round(prop['height'])))

            if kind == 'cactus':
                col = np.array([28.0, 16.0, 26.0])
                hl = self.__headlight_illumination(sx, float(base_y - 2), hl_power)
                c_lit = col * (1.0 - hl * 0.55) + warm_hl * (hl * 0.55)
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        self.__blend_px(ix, py, c_lit if dy < 3 else col, 0.94)
                if not self.__small and ph >= 5:
                    al_y = base_y - int(round(ph * prop['arm_l']))
                    ar_y = base_y - int(round(ph * prop['arm_r']))
                    for ax, ay in ((ix - 1, al_y), (ix - 2, al_y), (ix - 2, al_y - 1), (ix - 2, al_y - 2)):
                        if 0 <= ay < sky_h:
                            self.__blend_px(ax, ay, col, 0.92)
                    for ax, ay in ((ix + 1, ar_y), (ix + 2, ar_y), (ix + 2, ar_y - 1)):
                        if 0 <= ay < sky_h:
                            self.__blend_px(ax, ay, col, 0.92)

            elif kind == 'tel_pole':
                pole_c = np.array([34.0, 18.0, 26.0])
                hl = self.__headlight_illumination(sx, float(base_y - 2), hl_power)
                lit_c = pole_c * (1.0 - hl * 0.65) + warm_hl * (hl * 0.65)
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        self.__blend_px(ix, py, lit_c if dy < 3 else pole_c, 0.90)
                cross_y = base_y - ph + 1
                if 0 <= cross_y < sky_h:
                    self.__blend_px(ix - 1, cross_y, pole_c, 0.85)
                    self.__blend_px(ix + 1, cross_y, pole_c, 0.85)

            elif kind == 'diner_sign':
                # Classic glowing Route 66 Neon Roadside Motel / Diner Sign!
                col_a = prop['col_a']
                col_b = prop['col_b']
                flicker = 0.90 + 0.10 * math.sin(now * 19.0 + prop['seed'] * 12.0)
                if math.sin(now * 7.3 + prop['seed'] * 9.0) > 0.94:
                    flicker *= 0.45
                post_c = np.array([32.0, 20.0, 34.0])
                # Vertical steel post
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        self.__blend_px(ix, py, post_c, 0.95)
                # Glowing vintage stepped diamond/arrow Route 66 marquee!
                top_y = base_y - ph
                if not self.__small:
                    # Sleek stepped vintage sign silhouette (wider center, tapered top/bottom)
                    for bx in range(ix - 3, ix + 4):
                        if 0 <= top_y < sky_h:
                            self.__blend_px(bx, top_y, np.array([22.0, 8.0, 30.0]), 0.94)
                    for bx in range(ix - 2, ix + 3):
                        for by in (top_y - 1, top_y + 1):
                            if 0 <= by < sky_h:
                                self.__blend_px(bx, by, np.array([22.0, 8.0, 30.0]), 0.94)
                    # Glowing turquoise outer chevron & crown + hot-magenta neon center lettering!
                    for bx in range(ix - 2, ix + 3):
                        if 0 <= top_y - 2 < sky_h:
                            self.__blend_px(bx, top_y - 2, col_a * flicker, 0.96)
                    for bx in (ix - 3, ix + 3):
                        if 0 <= top_y < sky_h:
                            self.__blend_px(bx, top_y, col_a * flicker, 0.96)
                        if 0 <= top_y - 1 < sky_h:
                            self.__blend_px(bx, top_y - 1, col_a * flicker * 0.85, 0.94)
                    for bx in (ix - 2, ix - 1, ix + 1, ix + 2):
                        if 0 <= top_y < sky_h:
                            self.__blend_px(bx, top_y, col_b * flicker, 0.98)
                    # Iconic glowing warm-amber neon arrow pointing down-right to diner!
                    for ax, ay in ((ix - 1, top_y + 1), (ix, top_y + 1), (ix + 1, top_y + 1), (ix + 2, top_y + 2)):
                        if 0 <= ay < sky_h:
                            self.__blend_px(ax, ay, np.array([255.0, 214.0, 74.0]) * flicker, 0.96)
                    # Cozy roadside diner building silhouette with neon roof trim & warm windows!
                    for dx in range(2, 8):
                        for dy in range(0, 4):
                            py = base_y - dy
                            if 0 <= py < sky_h:
                                self.__blend_px(ix + dx, py, np.array([24.0, 14.0, 28.0]), 0.95)
                    if 0 <= base_y - 4 < sky_h:
                        for dx in range(2, 8):
                            self.__blend_px(ix + dx, base_y - 4, col_b * 0.94, 0.96)
                    if 0 <= base_y - 2 < sky_h:
                        for dx in (3, 4, 6):
                            self.__blend_px(ix + dx, base_y - 2, np.array([255.0, 206.0, 96.0]), 0.98)
                    self.__add_glow_disk(float(ix), float(top_y), 5.0, col_b * (0.28 * flicker), max_y=sky_h)
                else:
                    for bx in range(ix - 1, ix + 2):
                        if 0 <= top_y < sky_h:
                            self.__blend_px(bx, top_y, col_a * flicker, 0.96)
                    if 0 <= top_y + 1 < sky_h:
                        self.__blend_px(ix, top_y + 1, col_b * flicker, 0.96)

            elif kind == 'redwood':
                # Towering giant coastal redwood trunk with warm bark & silver moonlit rim!
                trunk_w = 2 if not self.__small else 1
                bark_dark = np.array([28.0, 15.0, 16.0])
                bark_rim = np.array([56.0, 96.0, 112.0])
                hl = self.__headlight_illumination(sx, float(base_y - 2), hl_power)
                for dy in range(ph):
                    py = base_y - dy
                    if py < 0 or py >= sky_h:
                        continue
                    lit_amt = hl * max(0.0, 1.0 - dy / 6.0)
                    c_left = bark_dark * (1.0 - lit_amt * 0.72) + warm_hl * (lit_amt * 0.72)
                    self.__blend_px(ix, py, c_left, 0.96)
                    if trunk_w >= 2:
                        self.__blend_px(ix + 1, py, bark_rim * 0.62 + bark_dark * 0.38, 0.95)
                    # Tapered wide buttress roots right at ground level
                    if not self.__small and dy < 3:
                        self.__blend_px(ix - 1, py, c_left * 0.85, 0.85)
                    # Feathered dark redwood canopy branches near top
                    if dy > ph - 7 and ((dy + int(prop['seed'] * 10)) % 2 == 0):
                        b_col = np.array([10.0, 30.0, 30.0])
                        self.__blend_px(ix - 1, py, b_col, 0.88)
                        self.__blend_px(ix + trunk_w, py, b_col, 0.88)

            elif kind == 'pine_bush':
                b_col = np.array([10.0, 26.0, 22.0])
                hl = self.__headlight_illumination(sx, float(base_y - 1), hl_power)
                lit_c = b_col * (1.0 - hl * 0.62) + warm_hl * (hl * 0.62)
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        hw = max(0, (ph - dy) // 3)
                        for ox in range(-hw, hw + 1):
                            self.__blend_px(ix + ox, py, lit_c if (dy < 3 and ox <= 0) else b_col, 0.90)

            elif kind == 'streetlamp':
                # Sleek curved overhead highway streetlamp!
                pole_c = prop['col_b']
                lamp_c = prop['col_a']
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        self.__blend_px(ix, py, pole_c, 0.92)
                top_y = base_y - ph
                if 0 <= top_y < sky_h:
                    self.__blend_px(ix, top_y, pole_c, 0.92)
                    self.__blend_px(ix + 1, top_y, pole_c, 0.92)
                    self.__blend_px(ix + 2, top_y, lamp_c, 1.0)
                    if not self.__small:
                        self.__blend_px(ix + 3, top_y, lamp_c * 0.9, 0.95)
                    # Bright lamp head bloom
                    self.__add_glow_disk(float(ix + 2), float(top_y), 3.6 if not self.__small else 2.2, lamp_c * 0.42, max_y=sky_h)

            elif kind == 'neon_gantry':
                # Overhead cyberpunk neon highway gantry sign!
                col_a = prop['col_a']
                col_b = prop['col_b']
                frame_c = np.array([26.0, 30.0, 46.0])
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        self.__blend_px(ix, py, frame_c, 0.94)
                top_y = base_y - ph
                if not self.__small and 0 <= top_y + 1 < sky_h:
                    for ox in range(-2, 6):
                        self.__blend_px(ix + ox, top_y, frame_c, 0.92)
                        self.__blend_px(ix + ox, top_y + 1, col_a if (ox % 2 == 0) else col_b, 0.95)
                    self.__add_glow_disk(float(ix + 2), float(top_y + 1), 4.2, col_a * 0.28, max_y=sky_h)

            elif kind == 'snow_pine':
                # Rich deep evergreen spruce with natural frosted snow dusted on upper tips!
                pine_c = np.array([14.0, 54.0, 56.0])
                pine_dk = np.array([8.0, 32.0, 40.0])
                snow_c = np.array([162.0, 212.0, 242.0])
                hl = self.__headlight_illumination(sx, float(base_y - 2), hl_power)
                for dy in range(ph):
                    py = base_y - dy
                    if py < 0 or py >= sky_h:
                        continue
                    if dy == 0:
                        self.__blend_px(ix, py, np.array([38.0, 24.0, 26.0]), 0.95)
                        continue
                    hw = max(0, int(((ph - dy) / float(max(2, ph))) * (3.0 if not self.__small else 1.7)))
                    for ox in range(-hw, hw + 1):
                        if dy >= ph - 2:
                            base_c = snow_c
                        elif dy >= ph // 2 and ox == hw and (dy % 2 == 1):
                            base_c = snow_c * 0.78 + pine_c * 0.22
                        else:
                            base_c = pine_c if ox >= 0 else pine_dk
                        if dy <= 3 and ox <= 0 and hl > 0.05:
                            base_c = base_c * (1.0 - hl * 0.55) + warm_hl * (hl * 0.55)
                        self.__blend_px(ix + ox, py, base_c, 0.95)

            elif kind == 'chalet_lamp':
                # Cozy warm roadside alpine trail lantern post
                post_c = np.array([44.0, 32.0, 36.0])
                lamp_c = prop['col_a']
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        self.__blend_px(ix, py, post_c, 0.95)
                ly = base_y - ph
                if 0 <= ly < sky_h:
                    self.__blend_px(ix, ly, lamp_c, 1.0)
                    self.__add_glow_disk(float(ix), float(ly), 3.4, lamp_c * 0.42, max_y=sky_h)

            elif kind == 'bridge_lamp':
                # Sleek Ocean Causeway suspension post & warm dawn deck lamp!
                steel_c = np.array([82.0, 84.0, 114.0])
                lamp_c = prop['col_a']
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        self.__blend_px(ix, py, steel_c, 0.85)
                top_y = base_y - ph
                if 0 <= top_y < sky_h:
                    self.__blend_px(ix, top_y, lamp_c, 0.98)
                    self.__add_glow_disk(float(ix), float(top_y), 2.4, lamp_c * 0.26, max_y=sky_h)
                # Sleek delicate suspension cable swooping left & right to deck
                if not self.__small:
                    for side in (-1, 1):
                        for step in range(1, 7):
                            cx = ix + side * step
                            cy = top_y + int(round((step * step) * 0.20))
                            if 0 <= cy < sky_h:
                                self.__blend_px(cx, cy, steel_c * 0.85, 0.34)

            elif kind == 'crystal_spire':
                # Faceted glowing alien bioluminescent crystal obelisk!
                pulse = 0.72 + 0.28 * math.sin(now * 2.8 + prop['seed'] * 12.0)
                c_a = prop['col_a'] * pulse
                c_b = prop['col_b'] * pulse
                hl = self.__headlight_illumination(sx, float(base_y - 2), hl_power)
                for dy in range(ph):
                    py = base_y - dy
                    if py < 0 or py >= sky_h:
                        continue
                    frac = dy / max(1.0, float(ph - 1))
                    core_c = c_b * (1.0 - frac) + c_a * frac
                    if dy < 3 and hl > 0.05:
                        core_c = core_c * (1.0 - hl * 0.4) + warm_hl * (hl * 0.4)
                    self.__blend_px(ix, py, core_c, 0.95)
                    if not self.__small and frac < 0.65:
                        self.__blend_px(ix - 1, py, core_c * 0.62, 0.82)
                        self.__blend_px(ix + 1, py, core_c * 0.48, 0.72)
                if 0 <= base_y - ph + 1 < sky_h:
                    self.__add_glow_disk(float(ix), float(base_y - ph + 1), 3.4, c_a * 0.32, max_y=sky_h)

            elif kind == 'spore_stalk':
                # Slender glowing alien mushroom/spore stalk
                pulse = 0.68 + 0.32 * math.sin(now * 3.6 + prop['seed'] * 10.0)
                stem_c = np.array([42.0, 26.0, 74.0])
                cap_c = prop['col_a'] * pulse
                for dy in range(ph):
                    py = base_y - dy
                    if 0 <= py < sky_h:
                        self.__blend_px(ix, py, stem_c, 0.88)
                cy = base_y - ph
                if 0 <= cy < sky_h:
                    self.__blend_px(ix, cy, cap_c, 0.98)
                    if not self.__small:
                        self.__blend_px(ix - 1, cy, cap_c * 0.85, 0.90)
                        self.__blend_px(ix + 1, cy, cap_c * 0.85, 0.90)
                    self.__add_glow_disk(float(ix), float(cy), 2.8, cap_c * 0.36, max_y=sky_h)

    # ------------------------------------------------------------------
    # RENDER PASS 5: SHOULDER, HIGHWAY ASPHALT & SUB-PIXEL CENTER DASHES
    # ------------------------------------------------------------------

    def __render_road_surface(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        shoulder_y = self.__shoulder_y
        road_top = self.__road_top
        road_bot = self.__road_bot
        stripe_y = self.__stripe_y

        sh_col = ba['shoulder_col'] * (1.0 - u) + bb['shoulder_col'] * u
        road_col = ba['road_col'] * (1.0 - u) + bb['road_col'] * u
        stripe_col = ba['stripe_col'] * (1.0 - u) + bb['stripe_col'] * u

        # Shoulder / guardrail / snowbank / bridge rail at shoulder_y
        self.__canvas[shoulder_y, :, :] = sh_col
        # Subtle rhythmic reflective guardrail posts along shoulder!
        post_spacing = 8.0 if not self.__small else 6.0
        post_phase = (self.__col_idx + self.__world_dist * 0.86) % post_spacing
        post_hit = np.clip(1.0 - np.abs(post_phase - 1.0) * 1.15, 0.0, 1.0)
        sea_w = self.__biome_weight('causeway', ba, bb, u)
        post_bright = 0.25 + 0.55 * sea_w
        self.__canvas[shoulder_y, :, :] += np.array([95.0, 95.0, 110.0]) * (post_hit * post_bright)[:, np.newaxis]

        # Smooth dark asphalt rows (far lane slightly darker for perspective depth)
        for ry in range(road_top, road_bot + 1):
            depth_mul = 0.82 + 0.24 * ((ry - road_top) / max(1.0, float(road_bot - road_top)))
            self.__canvas[ry, :, :] = road_col * depth_mul

        # Sub-pixel smooth dashed center highway stripes!
        dash_period = 10.0 if not self.__small else 6.0
        dash_len = 4.2 if not self.__small else 2.4
        phase = (self.__col_idx + self.__world_dist) % dash_period
        # Smooth anti-aliased leading & trailing edges of every dash!
        lead = np.clip(phase / 0.85, 0.0, 1.0)
        trail = np.clip((dash_len - phase) / 0.85, 0.0, 1.0)
        dash_alpha = np.clip(np.minimum(lead, trail), 0.0, 1.0) * 0.88
        a = dash_alpha[:, np.newaxis]
        self.__canvas[stripe_y, :, :] = self.__canvas[stripe_y, :, :] * (1.0 - a) + stripe_col * a

        # Subtle bright road edge seam at road_bot
        edge_c = sh_col * 0.45 + np.array([20.0, 22.0, 30.0])
        self.__canvas[road_bot, :, :] = self.__canvas[road_bot, :, :] * 0.85 + edge_c * 0.15

    # ------------------------------------------------------------------
    # RENDER PASS 6: ONCOMING CAR (FAR LANE, BEHIND HERO CAR)
    # ------------------------------------------------------------------

    def __render_oncoming_car(self):
        oc = self.__oncoming
        if oc is None:
            return
        w = self.__w
        ox = oc['x']
        body_c = np.array(oc['body_col'], dtype=np.float64)
        base_y = self.__road_top + (1 if not self.__small else 0)
        car_len = 6 if not self.__small else 4

        # Forward leftward cool-white oncoming headlight mini-cone!
        hl_x = ox - 0.5
        cone_len = 13.0 if not self.__small else 7.0
        x_start = max(0, int(math.floor(hl_x - cone_len)))
        x_end = min(w, int(math.ceil(hl_x + 1.0)))
        if x_end > x_start:
            xs = np.arange(x_start, x_end, dtype=np.float64)
            dx = hl_x - xs
            valid = (dx >= 0.0) & (dx <= cone_len)
            atten = np.where(valid, ((1.0 - np.clip(dx / cone_len, 0.0, 1.0)) ** 1.65) * 0.72, 0.0)
            beam_c = np.array([210.0, 236.0, 255.0])
            for ry in range(max(0, base_y - 1), min(self.__road_bot + 1, base_y + 2)):
                v_mul = 1.0 if ry == base_y else 0.45
                self.__canvas[ry, x_start:x_end, :] += beam_c * (atten * v_mul)[:, np.newaxis]

        # Compact sleek oncoming car silhouette moving right-to-left
        ix = int(round(ox))
        for dx in range(car_len):
            px = ix + dx
            if 0 <= px < w:
                self.__blend_px(px, base_y, body_c, 0.96)
                if 1 <= dx <= car_len - 2 and base_y - 1 >= 0:
                    win_c = np.array([150.0, 190.0, 225.0]) if dx == 1 else body_c * 1.15
                    self.__blend_px(px, base_y - 1, win_c, 0.92)
        # Bright cool-white oncoming headlights at left nose + trailing ruby taillights at right tail!
        self.__add_subpixel(ox - 0.1, float(base_y), (255.0, 252.0, 238.0), max_y=self.__h)
        self.__add_subpixel(ox + float(car_len - 1), float(base_y), (255.0, 32.0, 46.0), max_y=self.__h)
        self.__add_subpixel(ox + float(car_len), float(base_y), (110.0, 14.0, 22.0), max_y=self.__h)

    # ------------------------------------------------------------------
    # RENDER PASS 7: EXHAUST, VOLUMETRIC HEADLIGHT CONE & HERO VEHICLE
    # ------------------------------------------------------------------

    def __render_exhaust(self):
        for puff in self.__exhaust:
            u = puff['age'] / puff['life']
            fade = (1.0 - u) * 0.36
            # Subtle warm taillight tint right near tailpipe fading to pale gray wisp
            r = (175.0 - 75.0 * u) * fade
            g = (95.0 + 35.0 * u) * fade
            b = (115.0 + 45.0 * u) * fade
            self.__add_subpixel(puff['x'], puff['y'], (r, g, b), max_y=self.__h)

    def __render_headlight_cone(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        """Sweeping sculpted volumetric twin headlight cone across the dark asphalt."""
        w = self.__w
        power = ba['headlight_power'] * (1.0 - u) + bb['headlight_power'] * u
        nose_x = self.__car_x + (10.3 if not self.__small else 6.2)
        beam_y = float(self.__road_bot - 0.85) + self.__car_bob * 0.55
        cone_len = 29.0 if not self.__small else 14.5

        x0 = max(0, int(math.floor(nose_x)))
        x1 = min(w, int(math.ceil(nose_x + cone_len)))
        y0 = max(0, self.__road_top - (3 if not self.__small else 2))
        y1 = min(self.__h, self.__road_bot + 1)
        if x1 <= x0 or y1 <= y0:
            return

        gx = self.__gx[y0:y1, x0:x1]
        gy = self.__gy[y0:y1, x0:x1]
        dx = gx - nose_x
        valid = dx >= -0.2
        dx_pos = np.maximum(0.0, dx)

        # Sculpted twin-beam wedge: sleek golden road pool + soft atmospheric upper scatter
        spread_up = 0.28 + dx_pos * 0.125
        spread_dn = 0.72 + dx_pos * 0.055
        dy = gy - beam_y
        dy_c = dy - dx_pos * 0.012

        in_upper = np.where(dy_c < 0.0, np.exp(-((dy_c / spread_up) ** 2) * 1.65), 1.0)
        in_lower = np.where(dy_c > 0.0, np.exp(-((dy_c / spread_dn) ** 2) * 1.80), 1.0)
        core_beam = np.exp(-((dy_c - 0.15) / (0.48 + dx_pos * 0.048)) ** 2)

        along = np.where(valid, np.clip(1.0 - dx_pos / cone_len, 0.0, 1.0), 0.0)
        on_road = (gy >= self.__road_top).astype(np.float64)
        intensity = (
            (along ** 1.45) * in_upper * in_lower * (0.14 + 0.22 * on_road)
            + (along ** 1.65) * core_beam * (0.28 + 0.34 * on_road)
        ) * power

        warm_gold = np.array([255.0, 228.0, 156.0])
        self.__canvas[y0:y1, x0:x1, :] += warm_gold * np.clip(intensity, 0.0, 0.85)[:, :, np.newaxis]

    def __streetlamp_roof_gleam(self) -> np.ndarray:
        """Compute overhead streetlamp color kissing the hero car's roof as it passes under."""
        p_cam = self.__world_dist * 0.72
        car_mid = self.__car_x + (5.0 if not self.__small else 3.0)
        gleam = np.zeros(3, dtype=np.float64)
        for prop in self.__props:
            if prop['kind'] in ('streetlamp', 'bridge_lamp'):
                lx = (prop['x'] - p_cam) + (2.0 if prop['kind'] == 'streetlamp' else 0.0)
                dist = abs(lx - car_mid)
                if dist < 9.0:
                    wgt = math.exp(-((dist / 4.2) ** 2)) * 0.55
                    gleam += prop['col_a'] * wgt
        return gleam

    def __render_hero_vehicle(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        """Render iconic crisp pixel-art Retro Sports Coupe or Vintage Camper Van."""
        x0 = int(round(self.__car_x))
        wy = self.__road_bot
        gleam = self.__streetlamp_roof_gleam()
        # Smooth suspension breathing modulates specular highlight & wheel sheen without detaching roof!
        susp_glow = 1.0 + 0.08 * math.sin(self.__time * 10.5)
        spin = (math.sin(self.__wheel_phase * 2.6) > 0.0)
        hub_c = np.array([182.0, 194.0, 214.0]) if spin else np.array([96.0, 108.0, 126.0])
        tire_c = np.array([8.0, 8.0, 12.0])

        if self.__small:
            # Crisp 7x3 pixel coupe at 32x16
            body = np.array([224.0, 44.0, 58.0]) if self.__vehicle_style == 'coupe' else np.array([48.0, 186.0, 178.0])
            hi = np.minimum(255.0, body * 1.28 * susp_glow + gleam * 0.6)
            cabin = np.array([255.0, 206.0, 106.0])
            for dx in range(1, 6):
                self.__blend_px(x0 + dx, wy, np.array([6.0, 6.0, 10.0]), 0.85)
            self.__blend_px(x0 + 1, wy, tire_c, 1.0)
            self.__blend_px(x0 + 5, wy, tire_c, 1.0)
            self.__blend_px(x0 + 1, wy, hub_c, 0.45 if spin else 0.25)
            self.__blend_px(x0 + 5, wy, hub_c, 0.45 if spin else 0.25)
            for dx in range(1, 6):
                self.__blend_px(x0 + dx, wy - 1, body, 1.0)
            self.__blend_px(x0, wy - 1, np.array([255.0, 26.0, 42.0]), 1.0)
            self.__blend_px(x0 + 6, wy - 1, np.array([255.0, 250.0, 220.0]), 1.0)
            self.__blend_px(x0 + 2, wy - 2, hi, 0.98)
            self.__blend_px(x0 + 3, wy - 2, cabin, 1.0)
            self.__blend_px(x0 + 4, wy - 2, np.array([185.0, 228.0, 252.0]), 0.96)
            self.__add_subpixel(float(x0 - 1), float(wy - 1), (135.0, 14.0, 24.0), max_y=self.__h)
            return

        if self.__vehicle_style == 'coupe':
            # --- RETRO OUTRUN SPORTS COUPE (11x4 pixels, razor-sharp!) ---
            if self.__vehicle_palette == 0:
                body_main = np.array([224.0, 36.0, 54.0])    # Iconic OutRun cherry crimson
                body_dark = np.array([132.0, 18.0, 36.0])
                body_hi = np.array([255.0, 112.0, 118.0])
            else:
                body_main = np.array([194.0, 208.0, 228.0])  # DeLorean / cyber silver
                body_dark = np.array([94.0, 106.0, 128.0])
                body_hi = np.array([248.0, 252.0, 255.0])

            roof_c = np.minimum(255.0, body_hi * susp_glow + gleam * 0.85)
            hood_c = np.minimum(255.0, body_hi * 0.92 * susp_glow + gleam * 0.75)
            win_warm = np.array([255.0, 198.0, 92.0])        # Cozy warm cabin glow
            windshield = np.array([168.0, 226.0, 255.0])     # Sleek glass sheen
            tail_c = np.array([255.0, 22.0, 40.0])           # Glowing ruby taillight
            head_c = np.array([255.0, 252.0, 226.0])         # Bright twin headlight

            # Ground contact shadow & distinct dark tires with subtle spinning alloy glint (row wy = 27)
            for dx in range(1, 10):
                self.__blend_px(x0 + dx, wy, np.array([4.0, 4.0, 8.0]), 0.90)
            for wx_off in (2, 8):
                self.__blend_px(x0 + wx_off, wy, tire_c, 1.0)
                self.__blend_px(x0 + wx_off, wy, hub_c, 0.52 if spin else 0.24)

            by = wy - 1  # row 26: lower body & bumpers
            self.__blend_px(x0 + 0, by, tail_c, 1.0)
            self.__blend_px(x0 + 1, by, body_dark, 1.0)
            self.__blend_px(x0 + 2, by, tire_c, 0.95)        # Rear wheel arch
            self.__blend_px(x0 + 3, by, body_main, 1.0)
            self.__blend_px(x0 + 4, by, body_main, 1.0)
            self.__blend_px(x0 + 5, by, body_main, 1.0)
            self.__blend_px(x0 + 6, by, body_main, 1.0)
            self.__blend_px(x0 + 7, by, body_dark, 1.0)
            self.__blend_px(x0 + 8, by, tire_c, 0.95)        # Front wheel arch
            self.__blend_px(x0 + 9, by, body_main, 1.0)
            self.__blend_px(x0 + 10, by, head_c, 1.0)

            my = wy - 2  # row 25: spoiler, glowing cabin window, raked windshield, low wedge hood
            self.__blend_px(x0 + 0, my, body_hi, 0.98)       # Retro ducktail wing tip
            self.__blend_px(x0 + 1, my, body_dark, 0.98)     # Rear louver deck
            self.__blend_px(x0 + 2, my, body_main, 1.0)      # Fastback C-pillar
            self.__blend_px(x0 + 3, my, win_warm, 1.0)       # Cozy warm cabin glow
            self.__blend_px(x0 + 4, my, win_warm * 0.85, 1.0)
            self.__blend_px(x0 + 5, my, np.array([255.0, 224.0, 148.0]), 1.0)  # Illuminated interior dash
            self.__blend_px(x0 + 6, my, windshield, 0.98)    # Raked front windshield
            self.__blend_px(x0 + 7, my, hood_c, 1.0)         # Sleek hood highlight
            self.__blend_px(x0 + 8, my, body_main, 1.0)
            self.__blend_px(x0 + 9, my, body_hi * 0.92, 0.98)

            ry = wy - 3  # row 24: solid sleek connected roofline!
            if ry >= 0:
                self.__blend_px(x0 + 2, ry, body_dark, 0.90)
                self.__blend_px(x0 + 3, ry, body_main, 0.98)
                self.__blend_px(x0 + 4, ry, roof_c, 1.0)
                self.__blend_px(x0 + 5, ry, roof_c, 1.0)
                self.__blend_px(x0 + 6, ry, body_hi * 0.92, 0.96)

            # Radiant ruby-red taillight trailing bloom + crisp headlight emitter!
            self.__add_glow_disk(float(x0 - 0.6), float(by), 2.8, np.array([225.0, 18.0, 36.0]) * 0.55, max_y=self.__h)
            self.__add_subpixel(float(x0 + 10.3), float(by), (255.0, 246.0, 200.0), max_y=self.__h)

        else:
            # --- VINTAGE CAMPER VAN (10x5 pixels, iconic two-tone VW road-tripper!) ---
            if self.__vehicle_palette == 0:
                lower_c = np.array([36.0, 178.0, 174.0])     # Iconic seafoam turquoise
                lower_dk = np.array([20.0, 112.0, 118.0])
            else:
                lower_c = np.array([224.0, 102.0, 52.0])     # Vintage sunset terracotta
                lower_dk = np.array([144.0, 58.0, 32.0])
            cream_c = np.minimum(255.0, np.array([244.0, 234.0, 208.0]) * susp_glow + gleam * 0.75)
            win_warm = np.array([255.0, 202.0, 92.0])
            windshield = np.array([178.0, 232.0, 255.0])
            tail_c = np.array([255.0, 24.0, 42.0])
            head_c = np.array([255.0, 252.0, 226.0])

            # Contact shadow + crisp dark wheels at wy = 27
            for dx in range(1, 9):
                self.__blend_px(x0 + dx, wy, np.array([4.0, 4.0, 8.0]), 0.90)
            for wx_off in (2, 7):
                self.__blend_px(x0 + wx_off, wy, tire_c, 1.0)
                self.__blend_px(x0 + wx_off, wy, hub_c, 0.52 if spin else 0.24)

            by = wy - 1  # row 26: lower turquoise/terracotta body + taillight + headlight
            self.__blend_px(x0 + 0, by, tail_c, 1.0)
            for dx in range(1, 9):
                c = tire_c if dx in (2, 7) else (lower_dk if dx in (1, 6) else lower_c)
                self.__blend_px(x0 + dx, by, c, 1.0)
            self.__blend_px(x0 + 9, by, head_c, 1.0)

            my = wy - 2  # row 25: crisp two-tone beltline + bright chrome trim
            for dx in range(1, 9):
                self.__blend_px(x0 + dx, my, cream_c if dx == 8 else lower_c * 1.12, 1.0)
            self.__blend_px(x0 + 0, my, lower_dk, 0.96)
            self.__blend_px(x0 + 9, my, cream_c, 0.96)

            uy = wy - 3  # row 24: iconic wrap-around warm glowing camper windows!
            self.__blend_px(x0 + 1, uy, cream_c, 0.98)
            self.__blend_px(x0 + 2, uy, win_warm, 1.0)
            self.__blend_px(x0 + 3, uy, cream_c * 0.88, 0.98)
            self.__blend_px(x0 + 4, uy, win_warm, 1.0)
            self.__blend_px(x0 + 5, uy, cream_c * 0.88, 0.98)
            self.__blend_px(x0 + 6, uy, win_warm, 1.0)
            self.__blend_px(x0 + 7, uy, cream_c, 0.98)
            self.__blend_px(x0 + 8, uy, windshield, 0.98)

            ry = wy - 4  # row 23: solid connected cream pop-top roof + roof rack!
            if ry >= 0:
                for dx in range(2, 8):
                    self.__blend_px(x0 + dx, ry, cream_c, 0.98)
                if ry - 1 >= 0:
                    for dx in (3, 4, 5):
                        self.__blend_px(x0 + dx, ry - 1, np.array([148.0, 98.0, 62.0]), 0.90)

            self.__add_glow_disk(float(x0 - 0.6), float(by), 2.8, np.array([225.0, 18.0, 36.0]) * 0.55, max_y=self.__h)
            self.__add_subpixel(float(x0 + 9.3), float(by), (255.0, 246.0, 200.0), max_y=self.__h)

    # ------------------------------------------------------------------
    # RENDER PASS 8: VOLUMETRIC OVERHEAD STREETLAMP LIGHT CONES
    # ------------------------------------------------------------------

    def __render_streetlamp_beams(self):
        w = self.__w
        p_cam = self.__world_dist * 0.72
        base_y = self.__shoulder_y
        road_bot = self.__road_bot

        for prop in self.__props:
            if prop['kind'] != 'streetlamp':
                continue
            sx = prop['x'] - p_cam + (2.0 if not self.__small else 1.0)
            if sx < -10.0 or sx > w + 10.0:
                continue
            ph = max(4, int(round(prop['height'])))
            ly = max(1, base_y - ph)
            lamp_c = prop['col_a']
            cone_h = max(4, road_bot - ly + 1)
            half_w = 8 if not self.__small else 4
            x0 = max(0, int(math.floor(sx - half_w)))
            x1 = min(w, int(math.ceil(sx + half_w + 1)))
            y0 = max(0, ly + 1)
            y1 = min(self.__h, road_bot + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            gx = self.__gx[y0:y1, x0:x1]
            gy = self.__gy[y0:y1, x0:x1]
            dy = np.maximum(0.5, gy - float(ly))
            frac = dy / float(cone_h)
            spread = 0.8 + frac * (5.2 if not self.__small else 2.6)
            horiz = np.exp(-(((gx - sx) / spread) ** 2) * 1.45)
            # Extra bright wet pool directly on the highway asphalt below the lamp!
            on_road = (gy >= self.__road_top).astype(np.float64)
            inten = horiz * ((1.0 - frac * 0.55) * 0.24 + on_road * 0.34)
            self.__canvas[y0:y1, x0:x1, :] += lamp_c * inten[:, :, np.newaxis]

    # ------------------------------------------------------------------
    # RENDER PASS 9: LOWER STRIP — WET ASPHALT, OCEAN SEA & SALT MIRROR!
    # ------------------------------------------------------------------

    def __render_lower_strip_and_reflections(
        self,
        ba: dict[str, Any],
        bb: dict[str, Any],
        u: float,
    ):
        w = self.__w
        lower_top = self.__lower_top
        lower_h = self.__lower_h
        road_bot = self.__road_bot
        sky_h = self.__sky_h
        now = self.__time

        reflect = ba['reflect'] * (1.0 - u) + bb['reflect'] * u
        water_mode = ba['water_mode'] * (1.0 - u) + bb['water_mode'] * u
        lower_col = ba['lower_col'] * (1.0 - u) + bb['lower_col'] * u
        sea_w = self.__biome_weight('causeway', ba, bb, u)
        salt_w = self.__biome_weight('salt_flats', ba, bb, u)
        city_w = self.__biome_weight('neon_city', ba, bb, u)

        # Build the 4-row lower reflection buffer vectorized!
        ys = np.arange(lower_h, dtype=np.float64)[:, np.newaxis]
        xs = self.__col_idx[np.newaxis, :]
        depth = ys / max(1.0, float(lower_h - 1))

        # Horizontal ripple shimmer (gentle sea waves, wet asphalt sheen, glassy salt mirror)
        rip_amp = 0.45 + 1.15 * water_mode + 0.35 * city_w
        rip = rip_amp * np.sin(ys * 2.8 - now * 4.4 + (xs + self.__world_dist * 0.45) * 0.34)
        sample_x = np.clip(np.round(xs + rip).astype(np.int32), 0, w - 1)

        # 1. Near reflection: mirrors road, car headlights, ruby taillight, tires & streetlamp pools!
        near_src_y = np.clip(road_bot - np.arange(lower_h, dtype=np.int32), 0, road_bot)
        near_refl = self.__canvas[near_src_y[:, np.newaxis], sample_x, :]

        # 2. Far sky/celestial reflection: samples sky & horizon objects (sun, twin moons, aurora, skyline!)
        far_rows = np.clip(
            np.round((sky_h - 2) - depth[:, 0] * max(2.0, sky_h * 0.62)).astype(np.int32),
            0,
            max(0, sky_h - 1),
        )
        far_refl = self.__canvas[far_rows[:, np.newaxis], sample_x, :]

        # Extract bright emissive lights from road & sky for crisp glossy wet streaks
        near_lum = np.max(near_refl, axis=2, keepdims=True)
        near_emissive = np.maximum(0.0, near_refl - 64.0) * np.clip(near_lum / 180.0, 0.0, 0.72)

        # Blend near + far reflection cleanly so wet neon/sea/salt mirror NEVER blows out!
        far_weight = np.clip(0.46 + 0.36 * water_mode + 0.36 * salt_w + 0.20 * city_w, 0.0, 0.88)
        combined = (
            far_refl * far_weight * (0.72 + 0.24 * sea_w)
            + near_refl * (1.0 - far_weight * 0.68) * 0.68
            + near_emissive * (0.28 + 0.20 * city_w)
        )

        # Subtle wave crest modulation
        crest = 0.68 + 0.36 * (
            0.5 + 0.5 * np.sin(ys * 3.4 - now * 4.8 + (xs + self.__world_dist * 0.6) * 0.28)
        )
        atten = (0.82 - 0.36 * depth)[:, :, np.newaxis]

        # Dry roadside ground base vs glossy reflection (water tinted slightly sapphire/deep)
        base_ground = lower_col * (1.0 - 0.26 * depth)[:, :, np.newaxis]
        tex = 0.85 + 0.15 * np.sin((xs + self.__world_dist * 1.15) * 0.42 + ys * 1.9)
        base_ground = base_ground * tex[:, :, np.newaxis]

        sea_tint = np.array([0.78, 0.84, 1.08]) * sea_w + np.array([1.0, 1.0, 1.0]) * (1.0 - sea_w)
        out = (
            base_ground * (1.0 - reflect * 0.72)
            + combined * sea_tint * (reflect * atten * crest[:, :, np.newaxis])
        )

        # Extra dazzling sunrise golden sun-path dancing across Ocean Causeway sea!
        if sea_w > 0.05:
            sun_x = w * 0.74
            spread = 2.4 + 4.8 * depth
            sun_mask = np.exp(-(((xs - sun_x) / spread) ** 2))
            sparkle = np.clip(np.sin(ys * 4.2 - now * 5.2 + (xs + self.__world_dist * 0.3) * 0.65) * 0.6 + 0.45, 0.0, 1.0) ** 1.8
            out += np.array([255.0, 214.0, 124.0]) * (sun_mask * sparkle * sea_w * 0.96)[:, :, np.newaxis]

        # Extra glowing turquoise salt-flat crystalline shimmer + twin-moon mirror reflection!
        if salt_w > 0.05:
            dom = bb if bb['kind'] == 'salt_flats' else ba
            m1x = w * 0.72
            m2x = w * 0.56
            m1_mask = np.exp(-(((xs - m1x) / (4.2 + 1.8 * depth)) ** 2))
            m2_mask = np.exp(-(((xs - m2x) / (2.0 + 1.0 * depth)) ** 2))
            shimmer = 0.68 + 0.32 * np.sin((xs + self.__world_dist * 0.5) * 0.55 - now * 3.8 + ys * 2.5)
            out += np.array([224.0, 198.0, 255.0]) * (m1_mask * shimmer * salt_w * 0.58)[:, :, np.newaxis]
            out += np.array([255.0, 174.0, 128.0]) * (m2_mask * shimmer * salt_w * 0.48)[:, :, np.newaxis]
            out += dom['accent_a'] * (0.12 * shimmer * salt_w)[:, :, np.newaxis]

        # Causeway dark bridge underside & open piers right at row lower_top (y=28)!
        if sea_w > 0.08:
            pier_phase = (self.__col_idx + self.__world_dist * 0.95) % (12.0 if not self.__small else 7.0)
            is_pier = (pier_phase < (2.2 if not self.__small else 1.4)).astype(np.float64)
            deck_alpha = np.clip((0.55 + 0.42 * is_pier) * sea_w, 0.0, 0.96)[:, np.newaxis]
            bridge_dark = np.array([16.0, 18.0, 30.0])
            out[0, :, :] = out[0, :, :] * (1.0 - deck_alpha) + bridge_dark * deck_alpha

        # Tasteful sculpted ruby taillight & warm headlight reflection streaks (no blowout!)
        car_tail_x = self.__car_x
        car_head_x = self.__car_x + (11.5 if not self.__small else 6.5)
        tail_glow = np.exp(-(((xs - car_tail_x) / 2.6) ** 2)) * (0.34 + 0.44 * reflect) * (1.0 - 0.55 * depth)
        head_glow = np.exp(-(((xs - (car_head_x + 5.5)) / 7.5) ** 2)) * (0.08 + 0.22 * reflect) * (1.0 - 0.55 * depth)
        out += np.array([245.0, 22.0, 42.0]) * tail_glow[:, :, np.newaxis]
        out += np.array([255.0, 218.0, 138.0]) * head_glow[:, :, np.newaxis]

        self.__canvas[lower_top:lower_top + lower_h, :, :] = out

        # Ultra-fast foreground speed posts zipping past in dry biomes (desert / redwoods)!
        fg_vis = max(0.0, 1.0 - water_mode * 1.4 - city_w * 0.7 - salt_w * 0.9)
        if fg_vis > 0.15:
            fg_cam = self.__world_dist * 1.42
            post_c = np.array([10.0, 8.0, 14.0])
            for fx in self.__fg_posts:
                sx = fx - fg_cam
                if -2.0 <= sx <= w + 1.0:
                    ix = int(round(sx))
                    for ry in range(lower_top, self.__h):
                        self.__blend_px(ix, ry, post_c, 0.78 * fg_vis)

    # ------------------------------------------------------------------
    # RENDER PASS 10: WEATHER (RAIN, SNOW, FIREFLIES, SEABIRDS, SPORES)
    # ------------------------------------------------------------------

    def __render_weather_and_ambients(self, ba: dict[str, Any], bb: dict[str, Any], u: float):
        h = self.__h
        now = self.__time
        hl_power = ba['headlight_power'] * (1.0 - u) + bb['headlight_power'] * u

        # 1. Crisp Diagonal Silver-Blue Rain Streaks (Neon Overpass & rainy remixes)
        rain_w = self.__weather_weight('rain', ba, bb, u)
        if rain_w > 0.04:
            for p in self.__particles:
                px, py = p['x'], p['y']
                hl = self.__headlight_illumination(px, py, hl_power)
                bright = (0.58 + 0.72 * hl) * rain_w
                r = (158.0 + 95.0 * hl) * bright
                g = (202.0 + 50.0 * hl) * bright
                b = (248.0 + 6.0 * hl) * bright
                self.__add_subpixel(px, py, (r, g, b), max_y=h)
                self.__add_subpixel(px + 0.85, py - 1.35, (r * 0.56, g * 0.56, b * 0.56), max_y=h)

        # 2. Gentle Falling Snowflakes sparkling inside the car's headlights!
        snow_w = self.__weather_weight('snow', ba, bb, u)
        if snow_w > 0.04:
            for p in self.__particles:
                px, py = p['x'], p['y']
                hl = self.__headlight_illumination(px, py, hl_power)
                tw = 0.74 + 0.26 * math.sin(now * 5.2 + p['phase'])
                bright = (0.68 + 0.55 * hl) * tw * snow_w
                r = (224.0 + 31.0 * hl) * bright
                g = (240.0 + 12.0 * hl) * bright
                b = (255.0 - 40.0 * hl) * bright
                self.__add_subpixel(px, py, (r, g, b), max_y=h)

        # 3. Drifting Bioluminescent Alien Spores
        spore_w = self.__weather_weight('spores', ba, bb, u)
        if spore_w > 0.04:
            dom = bb if bb['weather'] == 'spores' else ba
            ca = dom['accent_a']
            cb = dom['accent_b']
            for p in self.__particles:
                pulse = 0.50 + 0.50 * (max(0.0, math.sin(now * 3.4 + p['phase'])) ** 1.5)
                col = ca if p['kind'] < 0.62 else cb
                b = pulse * spore_w * 0.96
                self.__add_subpixel(p['x'], p['y'], (float(col[0]) * b, float(col[1]) * b, float(col[2]) * b), max_y=h)

        # 4. Glowing Coastal Redwood Fireflies with soft luminous halos!
        ff_w = self.__weather_weight('fireflies', ba, bb, u)
        if ff_w > 0.04:
            for ff in self.__fireflies:
                pulse = 0.22 + 0.78 * (max(0.0, math.sin(now * ff['speed'] + ff['phase'])) ** 1.8)
                b = pulse * ff_w
                self.__add_subpixel(ff['x'], ff['y'], (212.0 * b, 255.0 * b, 78.0 * b), max_y=h)
                self.__add_subpixel(ff['x'] + 0.8, ff['y'], (68.0 * b, 92.0 * b, 24.0 * b), max_y=h)
                self.__add_subpixel(ff['x'] - 0.8, ff['y'], (68.0 * b, 92.0 * b, 24.0 * b), max_y=h)

        # 5. Flying Dawn Seabirds (Ocean Causeway)
        bird_w = self.__weather_weight('birds', ba, bb, u)
        if bird_w > 0.05:
            sky_h = self.__sky_h
            bird_c = np.array([36.0, 32.0, 56.0])
            for bd in self.__birds:
                bx = int(round(bd['x']))
                by = int(round(bd['y']))
                flap = -1 if math.sin(bd['phase']) > 0.0 else 0
                if 1 <= bx < self.__w - 1 and 1 <= by < sky_h - 1:
                    self.__blend_px(bx, by, bird_c, 0.88 * bird_w)
                    self.__blend_px(bx - 1, by + flap, bird_c, 0.82 * bird_w)
                    self.__blend_px(bx + 1, by + flap, bird_c, 0.82 * bird_w)

    # ------------------------------------------------------------------
    # SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

    def __blend_px(self, x: int, y: int, rgb: np.ndarray, alpha: float):
        if alpha <= 0.01 or x < 0 or x >= self.__w or y < 0 or y >= self.__h:
            return
        if alpha >= 0.995:
            self.__canvas[y, x, 0] = float(rgb[0])
            self.__canvas[y, x, 1] = float(rgb[1])
            self.__canvas[y, x, 2] = float(rgb[2])
        else:
            inv = 1.0 - alpha
            self.__canvas[y, x, 0] = self.__canvas[y, x, 0] * inv + float(rgb[0]) * alpha
            self.__canvas[y, x, 1] = self.__canvas[y, x, 1] * inv + float(rgb[1]) * alpha
            self.__canvas[y, x, 2] = self.__canvas[y, x, 2] * inv + float(rgb[2]) * alpha

    def __blend_subpixel(self, x: float, y: float, rgb: np.ndarray, alpha: float, max_y: int):
        if alpha <= 0.01:
            return
        x0 = math.floor(x)
        y0 = math.floor(y)
        fx = x - x0
        fy = y - y0
        r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            py = y0 + dy
            if py < 0 or py >= max_y:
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

    def __add_glow_disk(
        self,
        cx: float,
        cy: float,
        radius: float,
        rgb: np.ndarray,
        max_y: int,
    ):
        x0 = max(0, int(math.floor(cx - radius)))
        x1 = min(self.__w, int(math.ceil(cx + radius)) + 1)
        y0 = max(0, int(math.floor(cy - radius)))
        y1 = min(max_y, int(math.ceil(cy + radius)) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        dx = self.__gx[y0:y1, x0:x1] - cx
        dy = self.__gy[y0:y1, x0:x1] - cy
        g = np.exp(-((dx * dx + dy * dy) / max(0.8, (radius * 0.55) ** 2)))
        self.__canvas[y0:y1, x0:x1, :] += rgb * g[:, :, np.newaxis]

    @classmethod
    def get_id(cls) -> str:
        return 'road_trip'

    @classmethod
    def get_name(cls) -> str:
        return 'Endless Road Trip'

    @classmethod
    def get_description(cls) -> str:
        return 'Retro drive through endlessly changing landscapes'
