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


def _shift_rgb_hue(rgb: tuple[float, float, float], hue_shift: float,
                   sat_scale: float = 1.0, val_scale: float = 1.0) -> tuple[float, float, float]:
    """Rotate an RGB 0-255 color's hue smoothly for endless procedural realm mutations."""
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


class Beanstalk(Screensaver):
    """
    Beanstalk — an endless living plant climbing forever through changing realms.

    Camera rises continuously with a braided double-helix vine whose apical shoot
    sprouts unfurling curved leaves, spiral tendrils, and realm-adapted blossoms.
    The ascent journeys seamlessly from sunlit garden soil through forest canopy,
    cloud kingdom, electric thunderhead, aurora stratosphere, ringed-planet space,
    cosmic nebula, floating lantern sky, crystal grotto, and volcanic ember sky —
    then bursts through rugged floating sky-islands into procedurally mutated
    new worlds forever.
    """

    # Handcrafted base realm archetypes. After the first complete ascent through all 10,
    # new epochs procedurally remix realm order, palettes, celestial accents, and blooms.
    _BASE_REALMS: list[dict[str, Any]] = [
        {
            'kind': 'meadow',
            'sky_top': (22, 88, 174),
            'sky_bot': (138, 196, 212),
            'stem_dark': (18, 72, 28),
            'stem_light': (96, 206, 72),
            'leaf_dark': (20, 92, 34),
            'leaf_light': (116, 228, 84),
            'blooms': [(255, 214, 64), (255, 98, 88), (242, 148, 228)],
            'wind': 0.55,
            'star_vis': 0.0,
        },
        {
            'kind': 'canopy',
            'sky_top': (18, 76, 126),
            'sky_bot': (78, 150, 122),
            'stem_dark': (16, 66, 28),
            'stem_light': (88, 198, 74),
            'leaf_dark': (18, 88, 34),
            'leaf_light': (128, 226, 88),
            'blooms': [(255, 190, 62), (255, 118, 92), (255, 242, 142)],
            'wind': 0.70,
            'star_vis': 0.0,
        },
        {
            'kind': 'clouds',
            'sky_top': (24, 68, 156),
            'sky_bot': (200, 152, 142),
            'stem_dark': (22, 82, 52),
            'stem_light': (116, 218, 124),
            'leaf_dark': (28, 108, 68),
            'leaf_light': (148, 242, 154),
            'blooms': [(255, 248, 220), (255, 214, 108), (188, 234, 255)],
            'wind': 0.90,
            'star_vis': 0.05,
        },
        {
            'kind': 'storm',
            'sky_top': (11, 16, 36),
            'sky_bot': (34, 46, 74),
            'stem_dark': (16, 54, 62),
            'stem_light': (62, 168, 174),
            'leaf_dark': (18, 72, 82),
            'leaf_light': (80, 198, 210),
            'blooms': [(112, 240, 255), (180, 218, 255), (255, 228, 120)],
            'wind': 2.00,
            'star_vis': 0.0,
        },
        {
            'kind': 'aurora',
            'sky_top': (4, 8, 22),
            'sky_bot': (18, 38, 74),
            'stem_dark': (12, 58, 66),
            'stem_light': (64, 216, 176),
            'leaf_dark': (14, 84, 90),
            'leaf_light': (88, 240, 196),
            'blooms': [(110, 255, 196), (208, 118, 255), (255, 228, 132)],
            'wind': 0.65,
            'star_vis': 0.78,
        },
        {
            'kind': 'space',
            'sky_top': (2, 3, 10),
            'sky_bot': (7, 10, 26),
            'stem_dark': (44, 54, 96),
            'stem_light': (164, 194, 248),
            'leaf_dark': (54, 74, 134),
            'leaf_light': (186, 218, 255),
            'blooms': [(255, 226, 118), (155, 230, 255), (255, 186, 228)],
            'wind': 0.30,
            'star_vis': 1.0,
        },
        {
            'kind': 'nebula',
            'sky_top': (16, 6, 30),
            'sky_bot': (22, 14, 48),
            'stem_dark': (72, 32, 98),
            'stem_light': (198, 118, 250),
            'leaf_dark': (42, 76, 128),
            'leaf_light': (124, 236, 248),
            'blooms': [(255, 120, 220), (92, 250, 244), (255, 224, 106)],
            'wind': 0.42,
            'star_vis': 0.92,
        },
        {
            'kind': 'lanterns',
            'sky_top': (10, 12, 34),
            'sky_bot': (46, 24, 52),
            'stem_dark': (62, 34, 44),
            'stem_light': (156, 88, 108),
            'leaf_dark': (116, 48, 82),
            'leaf_light': (252, 162, 198),
            'blooms': [(255, 196, 222), (255, 186, 86), (255, 238, 244)],
            'wind': 0.55,
            'star_vis': 0.65,
        },
        {
            'kind': 'crystal',
            'sky_top': (8, 12, 32),
            'sky_bot': (18, 38, 66),
            'stem_dark': (32, 56, 98),
            'stem_light': (104, 232, 242),
            'leaf_dark': (68, 40, 126),
            'leaf_light': (180, 130, 255),
            'blooms': [(118, 254, 250), (220, 148, 255), (244, 250, 255)],
            'wind': 0.40,
            'star_vis': 0.35,
        },
        {
            'kind': 'ember',
            'sky_top': (22, 8, 18),
            'sky_bot': (92, 26, 18),
            'stem_dark': (58, 24, 20),
            'stem_light': (224, 98, 42),
            'leaf_dark': (94, 34, 18),
            'leaf_light': (252, 150, 58),
            'blooms': [(255, 230, 110), (255, 120, 54), (255, 186, 86)],
            'wind': 1.10,
            'star_vis': 0.25,
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 1.0 / 30.0
        self.__time = 0.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h

        tick_sleep = self.get_tick_sleep()
        self.__dt = tick_sleep if tick_sleep and tick_sleep > 0 else (1.0 / 30.0)
        self.__time = 0.0

        speed_mult = max(
            0.25,
            float(Config.get('screensavers.configs.beanstalk.climb_speed', 1.0)),
        )
        realm_duration = max(
            5.0,
            float(Config.get('screensavers.configs.beanstalk.realm_duration', 15.0)),
        )

        # Climb speed in world-altitude pixels per second (scales proportionally with display height)
        self.__climb_speed = 3.8 * speed_mult * (h / 32.0)
        self.__realm_h = self.__climb_speed * realm_duration  # ~57 altitude units on H=32

        # Start just after sprouting out of the sunlit meadow soil so even after
        # a 60-tick live-transition warm-up the cottage, soil, and rising stalk are vivid!
        self.__cam_alt = -max(3.0, h * 0.16)   # Ground sits at alt=0 (~y=26 on H=32)
        self.__tip_alt = max(7.0, h * 0.34)    # Young stalk already emerging lushly from soil
        self.__tip_screen_frac = 0.67          # Growing tip rides around y ~ 10 on H=32

        # Organic sinuous trunk path parameters (randomized per run)
        self.__path_p1 = random.uniform(0.0, 2.0 * math.pi)
        self.__path_p2 = random.uniform(0.0, 2.0 * math.pi)
        self.__twist_phase = random.uniform(0.0, 2.0 * math.pi)

        # Precompute pixel grids for vectorized sky/nebula/aurora/cloud layers
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.__y_frac = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, np.newaxis]

        # Infinite procedural realm generator cache
        self.__realm_cache: dict[int, dict[str, Any]] = {}
        self.__epoch_orders: dict[int, list[int]] = {}
        self.__epoch_seeds: dict[int, int] = {}

        # Rolling list of botanical nodes (leaves, tendrils, blooms) created as tip_alt climbs
        self.__nodes: list[dict[str, Any]] = []
        self.__next_node_alt = 1.8
        self.__next_node_side = random.choice([-1, 1])

        # Ambient parallax stars (persistent wrap-around pool in parallax coordinates)
        self.__stars: list[dict[str, Any]] = []
        num_stars = max(14, int(w * h / 46))
        for _ in range(num_stars):
            tint = random.choice([
                (235, 244, 255),
                (255, 242, 214),
                (190, 224, 255),
                (255, 210, 232),
            ])
            self.__stars.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(0.0, float(h)),
                'depth': random.uniform(0.12, 0.34),
                'color': np.array(tint, dtype=np.float64),
                'base_b': random.uniform(0.32, 0.90),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.4, 3.6),
            })

        # Persistent rolling pool of clouds, floating lanterns, & ambient motes
        self.__clouds: list[dict[str, Any]] = []
        for _ in range(8 if w >= 48 else 5):
            self.__clouds.append({
                'x': random.uniform(-10.0, float(w + 10)),
                'y': random.uniform(0.0, float(h)),
                'rx': random.uniform(5.2, 10.5) * (w / 64.0),
                'ry': random.uniform(1.8, 3.4) * (h / 32.0),
                'vx': random.uniform(0.8, 2.2) * random.choice([-1.0, 1.0]),
                'depth': random.uniform(0.32, 0.72),
                'foreground': random.random() < 0.28,
            })

        self.__lanterns: list[dict[str, Any]] = []
        for _ in range(14 if w >= 48 else 7):
            self.__lanterns.append({
                'x': random.uniform(2.0, float(w - 2)),
                'y': random.uniform(0.0, float(h)),
                'vy': random.uniform(-2.2, -0.9),
                'sway_p': random.uniform(0.0, 2.0 * math.pi),
                'sway_a': random.uniform(0.8, 2.2),
                'depth': random.uniform(0.28, 0.88),
                'foreground': random.random() < 0.25,
                'col': random.choice([
                    (255, 178, 72),
                    (255, 138, 78),
                    (255, 206, 112),
                ]),
            })

        self.__motes: list[dict[str, Any]] = []
        for _ in range(20 if w >= 48 else 10):
            self.__motes.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(0.0, float(h)),
                'vx': random.uniform(-2.5, 2.5),
                'vy': random.uniform(-2.0, 1.5),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(2.0, 4.5),
                'foreground': random.random() < 0.45,
            })

        # Meadow wildflowers along ground surface
        self.__meadow_flowers: list[tuple[int, tuple[float, float, float]]] = []
        for fx in range(2, w - 2, max(4, w // 10)):
            if abs(fx - w * 0.5) < 4 or abs(fx - w * 0.22) < 5:
                continue
            fcol = random.choice([
                (255, 224, 72),
                (255, 118, 128),
                (245, 238, 255),
                (255, 168, 78),
            ])
            self.__meadow_flowers.append((fx, fcol))

        # Storm lightning state (main bolt + secondary fork branch)
        self.__lightning_alpha = 0.0
        self.__lightning_pts: list[tuple[float, float]] = []
        self.__lightning_fork: list[tuple[float, float]] = []
        self.__next_lightning = random.uniform(1.2, 3.0)

        # Shooting star / comet state
        self.__comet: dict[str, Any] | None = None
        self.__next_comet = random.uniform(2.5, 6.0)

        # Meadow fluttering butterfly
        self.__butterfly = {
            'x': w * 0.72,
            'alt': 5.5,
            'vx': -3.2,
            'phase': 0.0,
        }

        self.__ensure_nodes()
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)

    # ------------------------------------------------------------------
    # INFINITE PROCEDURAL REALM SYSTEM
    # ------------------------------------------------------------------

    def __get_realm(self, idx: int) -> dict[str, Any]:
        """Return the realm descriptor for integer realm index `idx` (0 .. infinity)."""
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
                'sky_bot': np.array(base['sky_bot'], dtype=np.float64),
                'stem_dark': np.array(base['stem_dark'], dtype=np.float64),
                'stem_light': np.array(base['stem_light'], dtype=np.float64),
                'leaf_dark': np.array(base['leaf_dark'], dtype=np.float64),
                'leaf_light': np.array(base['leaf_light'], dtype=np.float64),
                'blooms': [np.array(c, dtype=np.float64) for c in base['blooms']],
                'wind': float(base['wind']),
                'star_vis': float(base['star_vis']),
                'hue_shift': 0.0,
                'island_breakthrough': False,
                'planet_side': 1 if (idx % 2 == 0) else -1,
                'accent_hue': (idx * 0.17) % 1.0,
            }
        else:
            epoch = idx // n_base
            pos_in_epoch = idx % n_base
            if epoch not in self.__epoch_orders:
                rng = random.Random(epoch * 7919 + 1337)
                rest = list(range(1, n_base))
                rng.shuffle(rest)
                self.__epoch_orders[epoch] = [0] + rest
                self.__epoch_seeds[epoch] = rng.randint(1, 100000)

            base_idx = self.__epoch_orders[epoch][pos_in_epoch]
            base = self._BASE_REALMS[base_idx]
            rng = random.Random(self.__epoch_seeds[epoch] + pos_in_epoch * 313)

            hue_shift = rng.uniform(0.10, 0.90)
            foliage_shift = (hue_shift * 0.55 + rng.uniform(-0.12, 0.12)) % 1.0
            bloom_shift = (hue_shift + rng.uniform(0.15, 0.45)) % 1.0

            realm = {
                'index': idx,
                'epoch': epoch,
                'kind': base['kind'],
                'sky_top': np.array(_shift_rgb_hue(base['sky_top'], hue_shift), dtype=np.float64),
                'sky_bot': np.array(_shift_rgb_hue(base['sky_bot'], hue_shift), dtype=np.float64),
                'stem_dark': np.array(_shift_rgb_hue(base['stem_dark'], foliage_shift), dtype=np.float64),
                'stem_light': np.array(_shift_rgb_hue(base['stem_light'], foliage_shift), dtype=np.float64),
                'leaf_dark': np.array(_shift_rgb_hue(base['leaf_dark'], foliage_shift), dtype=np.float64),
                'leaf_light': np.array(_shift_rgb_hue(base['leaf_light'], foliage_shift), dtype=np.float64),
                'blooms': [
                    np.array(_shift_rgb_hue(c, bloom_shift), dtype=np.float64)
                    for c in base['blooms']
                ],
                'wind': float(base['wind']) * rng.uniform(0.8, 1.25),
                'star_vis': float(base['star_vis']),
                'hue_shift': hue_shift,
                'island_breakthrough': (pos_in_epoch == 0),
                'planet_side': rng.choice([-1, 1]),
                'accent_hue': rng.random(),
            }

        self.__realm_cache[idx] = realm
        if len(self.__realm_cache) > 16:
            min_keep = max(0, idx - 6)
            for old_k in list(self.__realm_cache.keys()):
                if old_k < min_keep:
                    del self.__realm_cache[old_k]
        return realm

    def __realm_blend_at(self, alt: float) -> tuple[dict[str, Any], dict[str, Any], float]:
        if alt <= 0.0:
            r0 = self.__get_realm(0)
            return r0, r0, 0.0
        pos = alt / self.__realm_h
        idx = int(math.floor(pos))
        frac = pos - idx
        blend = _smoothstep(0.68, 1.0, frac)
        return self.__get_realm(idx), self.__get_realm(idx + 1), blend

    def __realm_weight(self, kind: str, ra: dict[str, Any], rb: dict[str, Any], u: float) -> float:
        w = 0.0
        if ra['kind'] == kind:
            w += (1.0 - u)
        if rb['kind'] == kind:
            w += u
        return w

    def __botanical_colors_at(self, alt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ra, rb, u = self.__realm_blend_at(alt)
        sd = ra['stem_dark'] * (1.0 - u) + rb['stem_dark'] * u
        sl = ra['stem_light'] * (1.0 - u) + rb['stem_light'] * u
        ld = ra['leaf_dark'] * (1.0 - u) + rb['leaf_dark'] * u
        ll = ra['leaf_light'] * (1.0 - u) + rb['leaf_light'] * u
        return sd, sl, ld, ll

    def __stem_center_x(self, alt: float) -> float:
        w = self.__w
        amp1 = w * 0.14
        amp2 = w * 0.06
        ground_env = _smoothstep(0.0, 14.0, max(0.0, alt))
        wave = (
            amp1 * math.sin(alt * 0.058 + self.__path_p1)
            + amp2 * math.sin(alt * 0.024 + self.__path_p2)
        )
        return w * 0.5 + wave * ground_env

    # ------------------------------------------------------------------
    # SIMULATION TICK
    # ------------------------------------------------------------------

    def __ensure_nodes(self):
        step_base = 4.5 if self.__h >= 24 else 3.2
        while self.__next_node_alt <= self.__tip_alt + 2.0:
            alt = self.__next_node_alt
            side = self.__next_node_side
            self.__next_node_side = -side

            ra, rb, u = self.__realm_blend_at(alt)
            dominant = rb if u > 0.5 else ra
            bloom_col = random.choice(dominant['blooms']).copy()

            has_bloom = random.random() < 0.66
            has_tendril = (not has_bloom) or (random.random() < 0.45)
            bloom_style = 'flower'
            if dominant['kind'] == 'meadow' and random.random() < 0.30:
                bloom_style = 'pod'
            elif dominant['kind'] in ('aurora', 'lanterns'):
                bloom_style = 'lantern_pod'
            elif dominant['kind'] in ('space', 'crystal'):
                bloom_style = 'star_crystal'
            elif dominant['kind'] == 'nebula':
                bloom_style = 'prismatic'
            elif dominant['kind'] == 'storm':
                bloom_style = 'spark_bloom'

            self.__nodes.append({
                'alt': alt,
                'side': side,
                'leaf_len': random.uniform(4.8, 7.6) * (self.__w / 64.0),
                'leaf_lift': random.uniform(0.7, 2.4) * (self.__h / 32.0),
                'droop': random.uniform(0.9, 1.9),
                'sway_phase': random.uniform(0.0, 2.0 * math.pi),
                'has_tendril': has_tendril,
                'tendril_dir': -side if random.random() < 0.55 else side,
                'has_bloom': has_bloom,
                'bloom_style': bloom_style,
                'bloom_col': bloom_col,
                'bloom_hue': random.random(),
                'bloom_off': random.uniform(0.55, 0.92),
            })
            self.__next_node_alt += step_base * random.uniform(0.82, 1.22)

        prune_alt = self.__cam_alt - 14.0
        if self.__nodes and self.__nodes[0]['alt'] < prune_alt:
            self.__nodes = [n for n in self.__nodes if n['alt'] >= prune_alt]

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        self.__tip_alt += self.__climb_speed * dt
        target_cam = self.__tip_alt - self.__h * self.__tip_screen_frac
        if target_cam > self.__cam_alt:
            self.__cam_alt += (target_cam - self.__cam_alt) * min(1.0, dt * 3.8)

        self.__ensure_nodes()

        cam_mid_alt = self.__cam_alt + self.__h * 0.52
        ra, rb, blend_u = self.__realm_blend_at(cam_mid_alt)
        wind = ra['wind'] * (1.0 - blend_u) + rb['wind'] * blend_u

        self.__update_ambients(dt, ra, rb, blend_u, wind)

        # --- RENDER PIPELINE (all mutations write in-place into self.__canvas!) ---
        self.__canvas[:] = 0.0

        self.__render_sky()
        self.__render_far_realms(ra, rb, blend_u)
        self.__render_midground(ra, rb, blend_u)
        self.__render_beanstalk(wind)
        self.__render_foreground(ra, rb, blend_u)

        frame = np.clip(self.__canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_ambients(self, dt: float, ra: dict[str, Any], rb: dict[str, Any],
                          u: float, wind: float):
        w, h = self.__w, self.__h
        dy_climb = self.__climb_speed * dt

        for st in self.__stars:
            st['y'] = (st['y'] + dy_climb * st['depth']) % float(h)

        for cl in self.__clouds:
            cl['x'] += (cl['vx'] + wind * 0.8) * dt
            cl['y'] += dy_climb * cl['depth']
            if cl['x'] > w + cl['rx'] + 4:
                cl['x'] = -cl['rx'] - 2
            elif cl['x'] < -cl['rx'] - 4:
                cl['x'] = w + cl['rx'] + 2
            if cl['y'] > h + cl['ry'] + 3:
                cl['y'] = -cl['ry'] - 2
                cl['x'] = random.uniform(-4.0, float(w + 4))

        for lan in self.__lanterns:
            lan['y'] += (lan['vy'] + dy_climb * lan['depth']) * dt
            if lan['y'] > h + 3:
                lan['y'] = -2.0
                lan['x'] = random.uniform(2.0, float(w - 2))
            elif lan['y'] < -3:
                lan['y'] = float(h + 2)
                lan['x'] = random.uniform(2.0, float(w - 2))

        storm_w = self.__realm_weight('storm', ra, rb, u)
        ember_w = self.__realm_weight('ember', ra, rb, u)
        lan_w = self.__realm_weight('lanterns', ra, rb, u)
        for m in self.__motes:
            if storm_w > 0.35:
                m['x'] -= 12.0 * dt
                m['y'] += (28.0 + dy_climb) * dt
            elif ember_w > 0.35:
                m['x'] += (m['vx'] + math.sin(self.__time * 2.5 + m['phase']) * 2.2) * dt
                m['y'] += (-8.5 + dy_climb * 0.5) * dt
            elif lan_w > 0.35:
                # Drifting pink sakura petals floating gently downward and sideways
                m['x'] += (-2.8 + math.sin(self.__time * 2.1 + m['phase']) * 1.4) * dt
                m['y'] += (3.2 + dy_climb * 0.65) * dt
            else:
                m['x'] += (m['vx'] + wind * 0.6) * dt
                m['y'] += (m['vy'] + dy_climb * (0.95 if m['foreground'] else 0.45)) * dt
            m['x'] %= float(w)
            m['y'] %= float(h)

        # Storm lightning bolt with branching fork
        self.__lightning_alpha = max(0.0, self.__lightning_alpha - dt * 3.2)
        if storm_w > 0.25:
            self.__next_lightning -= dt
            if self.__next_lightning <= 0.0:
                self.__next_lightning = random.uniform(1.4, 3.6)
                self.__lightning_alpha = 1.0
                side = random.choice([-1, 1])
                bx = w * (0.17 if side < 0 else 0.83) + random.uniform(-4.0, 4.0)
                by = 0.0
                pts: list[tuple[float, float]] = [(bx, by)]
                while by < h * 0.85:
                    by += random.uniform(2.5, 4.6)
                    bx += random.uniform(-2.6, 2.6)
                    pts.append((bx, by))
                self.__lightning_pts = pts
                # Add a secondary fork branching off mid-bolt
                if len(pts) >= 4:
                    fx, fy = pts[len(pts) // 2]
                    f_dir = -side
                    fork: list[tuple[float, float]] = [(fx, fy)]
                    for _ in range(3):
                        fx += f_dir * random.uniform(1.8, 3.2)
                        fy += random.uniform(2.0, 3.5)
                        fork.append((fx, fy))
                    self.__lightning_fork = fork
                else:
                    self.__lightning_fork = []

        # Shooting star / comet in star-rich realms
        star_vis = ra['star_vis'] * (1.0 - u) + rb['star_vis'] * u
        if self.__comet is not None:
            cm = self.__comet
            cm['age'] += dt
            cm['x'] += cm['vx'] * dt
            cm['y'] += cm['vy'] * dt
            if cm['age'] >= cm['life']:
                self.__comet = None
                self.__next_comet = random.uniform(3.5, 7.5)
        elif star_vis > 0.55:
            self.__next_comet -= dt
            if self.__next_comet <= 0.0:
                d = random.choice([-1.0, 1.0])
                self.__comet = {
                    'x': random.uniform(w * 0.15, w * 0.85),
                    'y': random.uniform(1.0, h * 0.45),
                    'vx': d * random.uniform(18.0, 28.0),
                    'vy': random.uniform(5.0, 11.0),
                    'age': 0.0,
                    'life': random.uniform(0.55, 0.90),
                }

        bf = self.__butterfly
        bf['phase'] += dt * 11.0
        bf['x'] += bf['vx'] * dt
        bf['alt'] += math.sin(bf['phase'] * 0.4) * 1.4 * dt
        if bf['x'] < 4.0 or bf['x'] > w - 4.0:
            bf['vx'] = -bf['vx']

    # ------------------------------------------------------------------
    # RENDER PASSES
    # ------------------------------------------------------------------

    def __render_sky(self):
        h = self.__h
        for y in range(h):
            row_alt = self.__cam_alt + (h - 1 - y)
            ra, rb, u = self.__realm_blend_at(row_alt)
            v_frac = y / max(1.0, float(h - 1))
            col_a = ra['sky_top'] * (1.0 - v_frac) + ra['sky_bot'] * v_frac
            col_b = rb['sky_top'] * (1.0 - v_frac) + rb['sky_bot'] * v_frac
            self.__canvas[y, :, :] = col_a * (1.0 - u) + col_b * u

        if self.__lightning_alpha > 0.05:
            flash = (self.__lightning_alpha ** 1.8) * 52.0
            self.__canvas += np.array([flash * 0.85, flash * 0.92, flash * 1.15])

    def __render_far_realms(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        w, h = self.__w, self.__h
        now = self.__time
        gx, gy = self.__gx, self.__gy

        # 1. Cosmic Nebula swirling volumetric clouds
        neb_w = self.__realm_weight('nebula', ra, rb, u)
        if neb_w > 0.02:
            dom = rb if rb['kind'] == 'nebula' else ra
            alt_scroll = self.__cam_alt * 0.045
            nx = gx / max(1.0, float(w))
            ny = gy / max(1.0, float(h)) - alt_scroll
            f1 = np.sin(nx * 5.4 + ny * 3.8 + np.sin(ny * 4.5 - now * 0.25) * 1.3)
            f2 = np.cos(nx * 8.2 - ny * 6.4 + now * 0.20)
            f3 = np.sin((nx + ny) * 11.0 + f1 * 1.6)
            cloud1 = np.clip((f1 * 0.55 + f2 * 0.45 + 0.15) * 0.85, 0.0, 1.0) ** 1.5
            cloud2 = np.clip((f3 * 0.6 - f1 * 0.4 + 0.10) * 0.85, 0.0, 1.0) ** 1.8

            hs = dom['hue_shift']
            c_mag = np.array(_shift_rgb_hue((195.0, 42.0, 175.0), hs))
            c_teal = np.array(_shift_rgb_hue((28.0, 178.0, 198.0), hs))
            c_gold = np.array(_shift_rgb_hue((235.0, 152.0, 52.0), hs))
            neb = (
                c_mag * (cloud1 * 0.68)[:, :, np.newaxis]
                + c_teal * (cloud2 * 0.62)[:, :, np.newaxis]
                + c_gold * (cloud1 * cloud2 * 0.72)[:, :, np.newaxis]
            )
            self.__canvas += neb * neb_w

        # 2. Starfield & shooting comets
        star_vis = ra['star_vis'] * (1.0 - u) + rb['star_vis'] * u
        if star_vis > 0.03:
            for st in self.__stars:
                tw = 0.58 + 0.42 * math.sin(now * st['speed'] + st['phase'])
                b = st['base_b'] * tw * star_vis
                self.__add_subpixel(st['x'], st['y'], (st['color'][0] * b, st['color'][1] * b, st['color'][2] * b))

            if self.__comet is not None:
                cm = self.__comet
                fade = math.sin((cm['age'] / cm['life']) * math.pi) * star_vis
                spd = math.hypot(cm['vx'], cm['vy'])
                if spd > 0.1 and fade > 0.02:
                    ux, uy = cm['vx'] / spd, cm['vy'] / spd
                    for s in range(9):
                        f = s / 8.0
                        b = ((1.0 - f) ** 1.6) * fade
                        self.__add_subpixel(cm['x'] - ux * f * 6.5, cm['y'] - uy * f * 6.5,
                                            (245.0 * b, 250.0 * b, 255.0 * b))

        # 3. Diagonal golden sunbeams & soft morning sun halo in Meadow & Forest Canopy
        meadow_w = self.__realm_weight('meadow', ra, rb, u)
        sun_w = meadow_w * 0.75 + self.__realm_weight('canopy', ra, rb, u) * 1.0
        if sun_w > 0.02:
            dom = ra if ra['kind'] in ('meadow', 'canopy') else rb
            beam_coord = gx * 0.18 + gy * 0.28 - now * 0.22
            shafts = np.clip(np.sin(beam_coord) * 0.6 + np.sin(beam_coord * 2.1 + 1.0) * 0.4, 0.0, 1.0) ** 2.6
            vert = 1.0 - self.__y_frac * 0.55
            ray_col = np.array(_shift_rgb_hue((255.0, 232.0, 152.0), dom['hue_shift'] * 0.6))
            self.__canvas += ray_col * (shafts * vert * sun_w * 0.26)[:, :, np.newaxis]

        if meadow_w > 0.05:
            dom = ra if ra['kind'] == 'meadow' else rb
            sun_x = w * 0.84
            sun_y = h * 0.18
            sd2 = (gx - sun_x) ** 2 + (gy - sun_y) ** 2
            sun_halo = np.exp(-sd2 / max(18.0, (w * 0.12) ** 2)) * meadow_w * 0.42
            sun_core = np.clip((2.4 - np.sqrt(sd2)) / 1.1, 0.0, 1.0) * meadow_w * 0.85
            sun_col = np.array(_shift_rgb_hue((255.0, 236.0, 162.0), dom['hue_shift'] * 0.5))
            self.__canvas += sun_col * (sun_halo + sun_core)[:, :, np.newaxis]

        # 4. Aurora Stratosphere: glowing planetary limb below + flowing northern lights
        aur_w = self.__realm_weight('aurora', ra, rb, u)
        if aur_w > 0.02:
            dom = rb if rb['kind'] == 'aurora' else ra
            nx = gx / max(1.0, float(w))
            ny = gy / max(1.0, float(h))
            c1 = 0.36 + 0.16 * np.sin(nx * 5.8 + now * 0.36)
            c2 = 0.56 + 0.14 * np.sin(nx * 8.4 - now * 0.28 + 1.5)
            rays1 = np.clip(0.45 + 0.55 * np.sin(nx * 20.0 + now * 0.9 + np.sin(nx * 5.0) * 1.8), 0.0, 1.0)
            rays2 = np.clip(0.42 + 0.58 * np.sin(nx * 28.0 - now * 1.1), 0.0, 1.0)
            env = (
                np.exp(-((ny - c1) / 0.22) ** 2) * rays1
                + np.exp(-((ny - c2) / 0.18) ** 2) * rays2 * 0.68
            )
            hs = dom['hue_shift']
            c_em = np.array(_shift_rgb_hue((34.0, 235.0, 162.0), hs))
            c_vi = np.array(_shift_rgb_hue((172.0, 74.0, 242.0), hs))
            mix = np.clip((0.68 - ny) * 1.4, 0.0, 1.0)[:, :, np.newaxis]
            au_col = c_em * (1.0 - mix) + c_vi * mix
            self.__canvas += au_col * (np.clip(env, 0.0, 1.35) * aur_w * 0.68)[:, :, np.newaxis]

            limb_y = h * 0.92 + ((nx - 0.5) ** 2) * (h * 0.32)
            limb = np.exp(-((gy - limb_y) / 2.2) ** 2) * aur_w * 0.55
            self.__canvas += np.array([75.0, 175.0, 255.0]) * limb[:, :, np.newaxis]

        # 5. Outer Space: dramatic banded Ringed Gas Giant + crescent moon!
        space_w = self.__realm_weight('space', ra, rb, u)
        if space_w > 0.02:
            dom = rb if rb['kind'] == 'space' else ra
            realm_start_alt = dom['index'] * self.__realm_h
            rel_progress = (self.__cam_alt + h * 0.5 - realm_start_alt) / self.__realm_h
            p_side = dom['planet_side']
            px = w * (0.80 if p_side > 0 else 0.20)
            py = h * (0.24 + (rel_progress - 0.15) * 0.72)
            pr = max(2.8, min(w, h) * 0.165)

            dx = gx - px
            dy = gy - py
            dist = np.sqrt(dx * dx + dy * dy)
            hs = dom['hue_shift']

            ang = 0.34 * p_side
            rx = dx * math.cos(ang) + dy * math.sin(ang)
            ry = (-dx * math.sin(ang) + dy * math.cos(ang)) * 3.1
            r_ell = np.sqrt(rx * rx + ry * ry)
            in_ring = np.exp(-((r_ell - pr * 1.72) / max(0.8, pr * 0.28)) ** 2)
            ring_col = np.array(_shift_rgb_hue((236.0, 210.0, 166.0), hs))

            # Back half of ring behind planet sphere
            back_ring = in_ring * (ry < 0.0) * (dist > pr * 0.92) * space_w * 0.85
            self.__canvas += ring_col * back_ring[:, :, np.newaxis]

            # Shaded banded gas giant sphere (in-place blend!)
            in_disk = np.clip((pr + 0.55 - dist) / 1.0, 0.0, 1.0) * space_w
            if np.any(in_disk > 0.01):
                lit = np.clip(0.34 - (dx / max(1.0, pr)) * 0.48 - (dy / max(1.0, pr)) * 0.42, 0.08, 1.0)
                bands = 0.82 + 0.18 * np.sin(dy * 1.4 + dx * 0.28)
                p_base = np.array(_shift_rgb_hue((232.0, 152.0, 92.0), hs))
                p_rgb = p_base * (lit * bands)[:, :, np.newaxis]
                a = in_disk[:, :, np.newaxis]
                self.__canvas[:] = self.__canvas * (1.0 - a) + p_rgb * a

            # Front half of ring crossing cleanly across the planet's equator!
            front_ring = in_ring * (ry >= -0.3) * space_w * 0.92
            self.__canvas += ring_col * front_ring[:, :, np.newaxis]

            # Small glowing crescent moon on opposite side
            mx = w * (0.16 if p_side > 0 else 0.84)
            my = h * (0.72 - (rel_progress - 0.15) * 0.45)
            mr = max(1.5, min(w, h) * 0.075)
            mdx, mdy = gx - mx, gy - my
            mdist = np.sqrt(mdx * mdx + mdy * mdy)
            mdisk = np.clip((mr + 0.5 - mdist) / 1.0, 0.0, 1.0)
            sdist = np.sqrt((mdx - mr * 0.65) ** 2 + (mdy + mr * 0.1) ** 2)
            cres = mdisk * np.clip((sdist - mr * 0.82) / 0.75, 0.08, 1.0) * space_w
            self.__canvas += np.array([240.0, 244.0, 255.0]) * cres[:, :, np.newaxis]

        # 6. Cloud Kingdom: faint rainbow arc + floating sky-island castle with waterfall!
        cloud_w = self.__realm_weight('clouds', ra, rb, u)
        if cloud_w > 0.04:
            dom = rb if rb['kind'] == 'clouds' else ra
            # Subtle pastel rainbow arc sweeping across the left sky behind the clouds
            rcx = w * 0.22
            rcy = h * 1.08
            rdist = np.sqrt((gx - rcx) ** 2 + (gy - rcy) ** 2)
            r_center = h * 0.86
            r_band = np.abs(rdist - r_center)
            if np.any(r_band < 3.5):
                rb_mask = np.clip(1.0 - r_band / 3.5, 0.0, 1.0) * cloud_w * 0.26
                rb_hue = np.clip((rdist - (r_center - 3.2)) / 6.4, 0.0, 1.0) * 0.75
                rr, rg, rb_c = hsv_to_rgb(rb_hue, np.full_like(rb_hue, 0.72), rb_mask)
                self.__canvas[:, :, 0] += rr * 255.0
                self.__canvas[:, :, 1] += rg * 255.0
                self.__canvas[:, :, 2] += rb_c * 255.0

            realm_start_alt = dom['index'] * self.__realm_h
            rel_p = (self.__cam_alt + h * 0.5 - realm_start_alt) / self.__realm_h
            ix = w * (0.80 if dom['planet_side'] > 0 else 0.20)
            iy = h * (0.28 + (rel_p - 0.25) * 0.82)
            self.__draw_floating_castle(ix, iy, cloud_w, dom['hue_shift'])

        # 7. Storm Realm: crisp jagged branching lightning bolts!
        if self.__lightning_alpha > 0.08:
            la = self.__lightning_alpha
            for bolt, scale_b in ((self.__lightning_pts, 1.0), (self.__lightning_fork, 0.65)):
                for i in range(len(bolt) - 1):
                    x0, y0 = bolt[i]
                    x1, y1 = bolt[i + 1]
                    steps = max(3, int(math.hypot(x1 - x0, y1 - y0) * 1.5))
                    for s in range(steps + 1):
                        f = s / float(steps)
                        lx = x0 + (x1 - x0) * f
                        ly = y0 + (y1 - y0) * f
                        a = la * scale_b
                        self.__add_subpixel(lx, ly, (225.0 * a, 244.0 * a, 255.0 * a))
                        self.__add_subpixel(lx - 1.0, ly, (65.0 * a, 120.0 * a, 190.0 * a))
                        self.__add_subpixel(lx + 1.0, ly, (65.0 * a, 120.0 * a, 190.0 * a))

        # 8. Crystal Grotto: faceted glowing crystal clusters jutting diagonally from canyon walls!
        crys_w = self.__realm_weight('crystal', ra, rb, u)
        if crys_w > 0.02:
            dom = rb if rb['kind'] == 'crystal' else ra
            hs = dom['hue_shift']
            c_aq = np.array(_shift_rgb_hue((62.0, 224.0, 238.0), hs))
            c_am = np.array(_shift_rgb_hue((162.0, 86.0, 242.0), hs))
            alt_shift = self.__cam_alt * 0.45
            for side_sign, col in ((-1, c_am), (1, c_aq)):
                for sp_i in range(4):
                    spire_y = ((sp_i * 11.2 + alt_shift) % (h + 10.0)) - 5.0
                    base_x = 0.0 if side_sign < 0 else float(w - 1)
                    tip_len = (7.5 + (sp_i % 3) * 3.2) * (w / 64.0)
                    tilt = -0.34 if sp_i % 2 == 0 else -0.18
                    for k in range(int(tip_len) + 1):
                        f = k / max(1.0, tip_len)
                        px = base_x - side_sign * k
                        half_h = max(0.5, (1.0 - f) * 2.8)
                        for oy in range(-int(half_h) - 1, int(half_h) + 2):
                            py = spire_y + oy + k * tilt
                            if abs(oy) <= half_h:
                                glint = 0.52 + 0.48 * (1.0 - abs(oy) / max(0.5, half_h))
                                self.__add_subpixel(
                                    px, py,
                                    (col[0] * glint * crys_w * 0.68,
                                     col[1] * glint * crys_w * 0.68,
                                     col[2] * glint * crys_w * 0.68),
                                )
                    # Crisp sparkling white crystal tip glint
                    tip_x = base_x - side_sign * tip_len
                    tip_y = spire_y + tip_len * tilt
                    sparkle = 0.55 + 0.45 * math.sin(now * 3.8 + sp_i * 2.1 + side_sign)
                    self.__add_subpixel(tip_x, tip_y, (240.0 * sparkle * crys_w, 250.0 * sparkle * crys_w, 255.0 * sparkle * crys_w))

        # 9. Ember Sky: glowing molten horizon glow
        emb_w = self.__realm_weight('ember', ra, rb, u)
        if emb_w > 0.02:
            glow_v = (self.__y_frac ** 2.2) * (0.72 + 0.28 * np.sin(gx * 0.16 + now * 1.8)) * emb_w * 0.50
            self.__canvas += np.array([255.0, 96.0, 28.0]) * glow_v[:, :, np.newaxis]

        # 10. Nebula Celestial Jellyfish gliding lazily across the void!
        if neb_w > 0.15 and w >= 40:
            jx = (w * 0.18 + now * 1.4) % float(w + 12) - 6.0
            jy = h * 0.36 + math.sin(now * 1.3) * 3.0
            pulse = 0.72 + 0.28 * math.sin(now * 3.2)
            j_a = neb_w * 0.80 * pulse
            for ox in (-1.5, -0.5, 0.5, 1.5):
                arch_y = jy - (1.0 - (ox / 2.0) ** 2) * 1.2
                self.__add_subpixel(jx + ox, arch_y, (135.0 * j_a, 248.0 * j_a, 255.0 * j_a))
            for tx in (-1.0, 0.0, 1.0):
                for seg in range(1, 5):
                    wiggle = math.sin(now * 4.5 + seg * 0.9 + tx) * 0.6
                    fade = (1.0 - seg / 5.5) * j_a * 0.72
                    self.__add_subpixel(jx + tx + wiggle, jy + seg * 0.85,
                                        (245.0 * fade, 118.0 * fade, 238.0 * fade))

    def __draw_floating_castle(self, cx: float, cy: float, alpha: float, hue_shift: float):
        if cy < -8 or cy > self.__h + 8:
            return
        scale = 1.0 if self.__w >= 48 else 0.65
        rock_col = np.array(_shift_rgb_hue((88.0, 102.0, 128.0), hue_shift)) * alpha
        grass_col = np.array(_shift_rgb_hue((92.0, 186.0, 112.0), hue_shift)) * alpha
        tower_col = np.array(_shift_rgb_hue((238.0, 234.0, 245.0), hue_shift)) * alpha
        roof_col = np.array(_shift_rgb_hue((218.0, 96.0, 118.0), hue_shift)) * alpha
        water_col = np.array([150.0, 224.0, 255.0]) * alpha

        for oy in range(0, 3):
            half_w = int(round((4.0 - oy * 1.3) * scale))
            for ox in range(-half_w, half_w + 1):
                px = int(round(cx + ox))
                py = int(round(cy + oy))
                if 0 <= px < self.__w and 0 <= py < self.__h:
                    col = grass_col if oy == 0 else rock_col
                    self.__canvas[py, px] = self.__canvas[py, px] * (1.0 - alpha * 0.85) + col * 0.85

        for tx_off, th in ((-2, 3), (0, 4), (2, 2)):
            px = int(round(cx + tx_off * scale))
            for ty in range(1, th + 1):
                py = int(round(cy - ty))
                if 0 <= px < self.__w and 0 <= py < self.__h:
                    c = roof_col if ty == th else tower_col
                    self.__canvas[py, px] = self.__canvas[py, px] * (1.0 - alpha * 0.9) + c * 0.9

        wx, wy = int(round(cx)), int(round(cy - 2))
        if 0 <= wx < self.__w and 0 <= wy < self.__h:
            self.__canvas[wy, wx] = np.array([255.0, 224.0, 115.0]) * alpha

        wf_x = cx - 2.6 * scale
        for wy_off in range(1, 7):
            sh = 0.55 + 0.45 * math.sin(self.__time * 7.0 - wy_off * 1.4)
            fade = (1.0 - wy_off / 7.5) * sh
            self.__add_subpixel(wf_x, cy + wy_off, (water_col[0] * fade, water_col[1] * fade, water_col[2] * fade))

    def __render_midground(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        w, h = self.__w, self.__h
        now = self.__time

        # 1. Ground Meadow, Cozy Cottage, Wildflowers & Rich Soil Cross-Section (around alt = 0)
        ground_screen_y = (h - 1) - (0.0 - self.__cam_alt)
        if ground_screen_y < h + 6:
            gy_i = int(round(ground_screen_y))
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                hill_h = 3.0 + 2.5 * math.sin(nx * math.pi * 1.8 + 0.5)
                hy0 = max(0, int(round(ground_screen_y - hill_h)))
                hy1 = min(h, max(0, gy_i))
                if hy0 < hy1:
                    self.__canvas[hy0:hy1, x] = np.array([34.0, 108.0, 56.0])

            # Cozy tiny cottage on the left side of the beanstalk
            cot_x = max(3, int(round(w * 0.17)))
            cot_y = gy_i
            if -6 < cot_y < h + 5:
                cw = 5 if w >= 48 else 3
                for dx in range(cw):
                    for dy in range(1, 4):
                        px, py = cot_x + dx, cot_y - dy
                        if 0 <= px < w and 0 <= py < h:
                            self.__canvas[py, px] = np.array([156.0, 134.0, 108.0])
                wx, wy = cot_x + cw // 2, cot_y - 2
                if 0 <= wx < w and 0 <= wy < h:
                    self.__canvas[wy, wx] = np.array([255.0, 218.0, 112.0])
                for dx in range(-1, cw + 1):
                    px, py = cot_x + dx, cot_y - 4
                    if 0 <= px < w and 0 <= py < h:
                        self.__canvas[py, px] = np.array([164.0, 62.0, 54.0])
                for dx in range(1, cw - 1):
                    px, py = cot_x + dx, cot_y - 5
                    if 0 <= px < w and 0 <= py < h:
                        self.__canvas[py, px] = np.array([148.0, 54.0, 48.0])
                for p_i in range(3):
                    age = (now * 0.7 + p_i * 0.33) % 1.0
                    sx = cot_x + cw - 1 + age * 2.5 + math.sin(now * 2.0 + p_i) * 0.5
                    sy = cot_y - 5.5 - age * 5.0
                    fade = (1.0 - age) * 0.48
                    self.__add_subpixel(sx, sy, (220.0 * fade, 226.0 * fade, 238.0 * fade))

            # Distant oak tree silhouette on the right hillside
            if w >= 48:
                tx = int(round(w * 0.80))
                for dy in range(1, 3):
                    py = gy_i - dy
                    if 0 <= py < h:
                        self.__canvas[py, tx] = np.array([82.0, 52.0, 34.0])
                for oy in range(-4, -1):
                    for ox in range(-2, 3):
                        if ox * ox + (oy + 3) ** 2 <= 4:
                            px, py = tx + ox, gy_i + oy
                            if 0 <= px < w and 0 <= py < h:
                                self.__canvas[py, px] = np.array([26.0, 102.0, 42.0]) if oy > -4 else np.array([56.0, 152.0, 62.0])

            # Lush meadow grass & subterranean earth cross-section below alt = 0
            for y in range(max(0, gy_i), h):
                depth = y - gy_i
                for x in range(w):
                    if depth == 0:
                        tuft = 0.85 + 0.15 * math.sin(x * 1.4)
                        self.__canvas[y, x] = np.array([56.0 * tuft, 166.0 * tuft, 64.0 * tuft])
                    elif depth == 1:
                        self.__canvas[y, x] = np.array([42.0, 120.0, 44.0])
                    else:
                        grain = 0.88 + 0.12 * math.sin(x * 2.3 + y * 3.1)
                        self.__canvas[y, x] = np.array([62.0 * grain, 40.0 * grain, 26.0 * grain])

            # Tiny wildflowers dotting the meadow grass
            if 0 <= gy_i - 1 < h:
                for fx, fcol in self.__meadow_flowers:
                    self.__canvas[gy_i - 1, fx] = np.array(fcol, dtype=np.float64)

        # 2. Rugged Floating Sky-Island Breakthrough Crust at the start of every new procedural epoch!
        for r_check in (ra, rb):
            if r_check['island_breakthrough']:
                island_alt = r_check['index'] * self.__realm_h + 2.0
                iy = (h - 1) - (island_alt - self.__cam_alt)
                if -7.0 <= iy <= h + 7.0:
                    hs = r_check['hue_shift']
                    top_col = np.array(_shift_rgb_hue((62.0, 182.0, 76.0), hs * 0.55))
                    rock_col = np.array(_shift_rgb_hue((82.0, 58.0, 52.0), hs * 0.4))
                    root_col = np.array(_shift_rgb_hue((42.0, 126.0, 58.0), hs * 0.55))
                    cx_island = self.__stem_center_x(island_alt)
                    half_span = w * 0.34
                    for x in range(w):
                        dx = abs(x - cx_island) / max(1.0, half_span)
                        if dx < 1.0:
                            # Jagged floating island underside with rocky stalactite contour
                            crag = 1.0 + 0.32 * math.sin(x * 1.15) + 0.22 * math.cos(x * 2.3)
                            thick = max(1.0, 5.2 * (math.cos(dx * math.pi * 0.5) ** 1.3) * crag)
                            for oy in range(int(thick) + 1):
                                py = int(round(iy + oy))
                                if 0 <= py < h:
                                    c = top_col if oy == 0 else rock_col * max(0.35, 1.0 - oy * 0.14)
                                    self.__canvas[py, x] = c
                            # Occasional dangling moss vines hanging off the bottom edge!
                            if x % 5 == 0 and dx < 0.78:
                                vine_len = 2 + (x % 3)
                                for vy in range(1, vine_len + 1):
                                    py = int(round(iy + thick + vy))
                                    if 0 <= py < h:
                                        self.__canvas[py, x] = root_col * (1.0 - vy * 0.2)

        # 3. Canopy framing leafy tree boughs on left and right edges (in-place!)
        can_w = self.__realm_weight('canopy', ra, rb, u)
        if can_w > 0.03:
            dom = rb if rb['kind'] == 'canopy' else ra
            hs = dom['hue_shift']
            fol_dark = np.array(_shift_rgb_hue((14.0, 66.0, 30.0), hs * 0.55))
            fol_lit = np.array(_shift_rgb_hue((58.0, 158.0, 66.0), hs * 0.55))
            scroll = self.__cam_alt * 0.65
            for b_i in range(6):
                side = -1 if b_i % 2 == 0 else 1
                by = ((b_i * 7.2 + scroll) % (h + 12.0)) - 6.0
                bx = (w * 0.06) if side < 0 else (w * 0.94)
                rx = (9.5 + (b_i % 3) * 2.5) * (w / 64.0)
                ry = 3.4 * (h / 32.0)
                dx = (self.__gx - bx) / max(1.0, rx)
                dy = (self.__gy - by) / max(1.0, ry)
                blob = np.clip(1.0 - (dx * dx + dy * dy), 0.0, 1.0) ** 0.7 * can_w * 0.88
                lit = np.clip(0.5 - dy * 0.5, 0.0, 1.0)[:, :, np.newaxis]
                col = fol_dark * (1.0 - lit) + fol_lit * lit
                a = blob[:, :, np.newaxis]
                self.__canvas[:] = self.__canvas * (1.0 - a) + col * a

        # 4. Background & Midground Drifting Clouds
        cloud_w = self.__realm_weight('clouds', ra, rb, u)
        storm_w = self.__realm_weight('storm', ra, rb, u)
        total_cw = min(1.0, cloud_w + storm_w + self.__realm_weight('meadow', ra, rb, u) * 0.22)
        if total_cw > 0.03:
            self.__render_cloud_layer(foreground=False, cloud_w=cloud_w, storm_w=storm_w, alpha_scale=total_cw)

        # 5. Midground Floating Lanterns (Lantern Sky realm)
        lan_w = self.__realm_weight('lanterns', ra, rb, u)
        if lan_w > 0.02:
            self.__render_lantern_layer(foreground=False, alpha=lan_w)

        # 6. Midground ambient motes
        self.__render_mote_layer(foreground=False, ra=ra, rb=rb, u=u)

    def __render_cloud_layer(self, foreground: bool, cloud_w: float, storm_w: float, alpha_scale: float):
        is_storm = storm_w > cloud_w
        if is_storm:
            flash = self.__lightning_alpha * 88.0
            c_top = np.array([64.0 + flash, 74.0 + flash, 102.0 + flash])
            c_bot = np.array([22.0, 28.0, 46.0])
        else:
            c_top = np.array([250.0, 244.0, 236.0])
            c_bot = np.array([154.0, 146.0, 180.0])

        gx, gy = self.__gx, self.__gy
        for cl in self.__clouds:
            if cl['foreground'] != foreground:
                continue
            dx = (gx - cl['x']) / max(1.0, cl['rx'])
            dy = (gy - cl['y']) / max(1.0, cl['ry'])
            d1 = dx * dx + dy * dy
            d2 = ((dx - 0.55) / 0.72) ** 2 + ((dy + 0.25) / 0.85) ** 2
            d = np.minimum(d1, d2)
            mask = np.clip((1.0 - d) * 1.4, 0.0, 1.0) * alpha_scale * (0.44 if foreground else 0.76)
            if not np.any(mask > 0.02):
                continue
            shade = np.clip(0.55 - dy * 0.45, 0.0, 1.0)[:, :, np.newaxis]
            col = c_bot * (1.0 - shade) + c_top * shade
            a = mask[:, :, np.newaxis]
            self.__canvas[:] = self.__canvas * (1.0 - a) + col * a

    def __render_lantern_layer(self, foreground: bool, alpha: float):
        now = self.__time
        for lan in self.__lanterns:
            if lan['foreground'] != foreground:
                continue
            lx = lan['x'] + math.sin(now * 1.3 + lan['sway_p']) * lan['sway_a']
            ly = lan['y']
            flicker = 0.86 + 0.14 * math.sin(now * 5.2 + lan['sway_p'])
            a = alpha * flicker * (0.95 if foreground else 0.78)
            r, g, b = lan['col']
            self.__add_subpixel(lx, ly, (r * a, g * a, b * a))
            self.__add_subpixel(lx, ly - 0.6, (255.0 * a * 0.55, 224.0 * a * 0.55, 145.0 * a * 0.55))
            for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
                self.__add_subpixel(lx + ox, ly + oy, (r * a * 0.26, g * a * 0.22, b * a * 0.14))

    def __render_mote_layer(self, foreground: bool, ra: dict[str, Any], rb: dict[str, Any], u: float):
        storm_w = self.__realm_weight('storm', ra, rb, u)
        ember_w = self.__realm_weight('ember', ra, rb, u)
        crys_w = self.__realm_weight('crystal', ra, rb, u)
        lan_w = self.__realm_weight('lanterns', ra, rb, u)
        meadow_w = self.__realm_weight('meadow', ra, rb, u) + self.__realm_weight('canopy', ra, rb, u)
        now = self.__time

        for m in self.__motes:
            if m['foreground'] != foreground:
                continue
            pulse = 0.55 + 0.45 * math.sin(now * m['speed'] + m['phase'])
            if storm_w > 0.35:
                a = storm_w * 0.58
                self.__add_subpixel(m['x'], m['y'], (160.0 * a, 190.0 * a, 230.0 * a))
                self.__add_subpixel(m['x'] + 0.45, m['y'] - 1.1, (92.0 * a, 118.0 * a, 160.0 * a))
            elif ember_w > 0.35:
                a = ember_w * pulse * 0.94
                self.__add_subpixel(m['x'], m['y'], (255.0 * a, 158.0 * a, 46.0 * a))
            elif crys_w > 0.35:
                a = crys_w * pulse * 0.82
                self.__add_subpixel(m['x'], m['y'], (108.0 * a, 248.0 * a, 244.0 * a))
            elif lan_w > 0.35:
                # Delicate drifting pink sakura petals
                a = lan_w * (0.55 + 0.35 * pulse) * 0.72
                self.__add_subpixel(m['x'], m['y'], (255.0 * a, 175.0 * a, 210.0 * a))
            elif meadow_w > 0.30:
                a = meadow_w * pulse * 0.58
                self.__add_subpixel(m['x'], m['y'], (255.0 * a, 244.0 * a, 158.0 * a))

    # ------------------------------------------------------------------
    # LIVING BOTANICAL RENDERER (STEM, LEAVES, TENDRILS, BLOSSOMS, TIP)
    # ------------------------------------------------------------------

    def __render_beanstalk(self, wind: float):
        w, h = self.__w, self.__h
        now = self.__time
        cam_alt = self.__cam_alt
        tip_alt = self.__tip_alt

        # 1. Spiral curling tendrils behind the trunk
        for node in self.__nodes:
            if not node['has_tendril']:
                continue
            age = tip_alt - node['alt']
            if age < 2.0:
                continue
            sy = (h - 1) - (node['alt'] - cam_alt)
            if sy < -8 or sy > h + 8:
                continue
            grow = _smoothstep(2.0, 9.0, age)
            cx = self.__stem_center_x(node['alt'])
            sd, sl, _, _ = self.__botanical_colors_at(node['alt'])
            t_col = sd * 0.32 + sl * 0.68
            d = node['tendril_dir']
            sway = math.sin(now * (1.8 + wind * 0.9) + node['sway_phase']) * (0.35 + wind * 0.35)
            max_ang = grow * 4.4
            steps = 11
            for s in range(1, steps + 1):
                f = s / float(steps)
                ang = f * max_ang
                rad = 1.65 * (1.0 - f * 0.48) * (w / 64.0)
                tx = cx + d * (1.2 + f * 3.1 * (w / 64.0)) + math.cos(ang) * rad * d
                ty = sy - 0.6 + f * 1.4 + math.sin(ang) * rad + sway * f
                self.__blend_subpixel(tx, ty, t_col, 0.74 * (1.0 - f * 0.25))

        # 2. Unfurling lush curved leaves (dark contrast shadow edge + rich body + sunlit highlight!)
        for node in self.__nodes:
            age = tip_alt - node['alt']
            if age <= 0.3:
                continue
            sy_base = (h - 1) - (node['alt'] - cam_alt)
            if sy_base < -9 or sy_base > h + 9:
                continue

            grow = _smoothstep(0.3, 7.5, age)
            cx = self.__stem_center_x(node['alt'])
            side = node['side']
            _, _, leaf_dark, leaf_light = self.__botanical_colors_at(node['alt'])
            sway = math.sin(now * (1.6 + wind * 1.1) + node['sway_phase']) * (0.28 + wind * 0.45) * grow

            leaf_len = node['leaf_len'] * grow
            lift = node['leaf_lift'] * grow
            droop = node['droop'] * grow

            steps = max(4, int(math.ceil(leaf_len * 2.2)))
            for s in range(steps + 1):
                f = s / float(steps)
                lx = cx + side * (0.85 + leaf_len * f)
                ly = sy_base - lift * math.sin(f * math.pi * 0.72) + droop * (f * f) + sway * f

                # Heart-shaped lush leaf blade envelope (fuller near stem, graceful pointed tip)
                width_env = (math.sin(f * math.pi) ** 0.70) * (1.12 - 0.25 * f)
                lit_col = leaf_light * (0.86 + 0.14 * (1.0 - f))
                mid_col = leaf_dark * 0.35 + leaf_light * 0.65
                self.__blend_subpixel(lx, ly, mid_col, 0.96)
                if width_env > 0.32 and grow > 0.32:
                    self.__blend_subpixel(lx, ly - 0.85 * width_env, lit_col, 0.90 * min(1.0, width_env))
                    self.__blend_subpixel(lx, ly + 0.85 * width_env, leaf_dark * 0.85, 0.90 * min(1.0, width_env))

        # 3. Braided Double-Helix Vine Trunk (with crisp dark silhouette rim + sunlit helix highlights!)
        min_alt = max(0.0, cam_alt - 2.0)
        max_alt = min(tip_alt, cam_alt + h + 1.0)
        if max_alt > min_alt:
            step = 0.45
            n_steps = int((max_alt - min_alt) / step) + 1
            base_twist_r = 1.12 if w >= 48 else 0.65

            for i in range(n_steps):
                alt = min_alt + i * step
                if alt > tip_alt:
                    alt = tip_alt
                sy = (h - 1) - (alt - cam_alt)
                if sy < -2.0 or sy > h + 1.5:
                    continue

                cx = self.__stem_center_x(alt)
                sd, sl, _, _ = self.__botanical_colors_at(alt)

                dist_from_tip = max(0.0, tip_alt - alt)
                taper = _smoothstep(0.0, 5.5, dist_from_tip)
                tip_sway = (1.0 - taper) * math.sin(now * (2.2 + wind) + 0.6) * (0.45 + wind * 0.35)
                cx += tip_sway

                phase = alt * 0.36 + self.__twist_phase
                tw_r = base_twist_r * (0.35 + 0.65 * taper)
                dx_strand = math.sin(phase) * tw_r
                z_order = math.cos(phase)

                # Subtle dark outline core behind strands so stalk pops cleanly even against sunlit clouds!
                outline_col = sd * 0.42
                self.__blend_subpixel(cx, sy, outline_col, 0.82 * (0.45 + 0.55 * taper))

                strands = (
                    ((cx - dx_strand, -z_order), (cx + dx_strand, z_order))
                    if z_order >= 0.0
                    else ((cx + dx_strand, z_order), (cx - dx_strand, -z_order))
                )
                for sx, z in strands:
                    lit = 0.52 + 0.48 * z
                    col = sd * (1.0 - lit) + sl * lit
                    self.__blend_subpixel(sx, sy, col, 0.97)
                    if z > 0.22 and w >= 48:
                        hi = np.minimum(255.0, sl * 1.24 + 20.0)
                        self.__blend_subpixel(sx - 0.35, sy, hi, 0.46 * z)

            # Luminous curling fiddlehead growing tip reaching eagerly skyward!
            tip_sy = (h - 1) - (tip_alt - cam_alt)
            if -3.0 <= tip_sy <= h + 2.0:
                tip_sway = math.sin(now * (2.2 + wind) + 0.6) * (0.45 + wind * 0.35)
                tip_cx = self.__stem_center_x(tip_alt) + tip_sway
                _, sl, _, ll = self.__botanical_colors_at(tip_alt)
                bud_col = np.minimum(255.0, ll * 1.24 + np.array([38.0, 42.0, 24.0]))
                curl_dir = 1.0 if math.sin(tip_alt * 0.36 + self.__twist_phase) >= 0 else -1.0
                for s in range(7):
                    f = s / 6.0
                    ang = f * 3.8
                    bx = tip_cx + curl_dir * math.sin(ang) * 1.25
                    by = tip_sy - f * 2.0 + (1.0 - math.cos(ang)) * 0.50
                    self.__blend_subpixel(bx, by, bud_col, 0.96)
                self.__add_subpixel(tip_cx, tip_sy - 0.9, (sl[0] * 0.40, sl[1] * 0.44, sl[2] * 0.36))

        # 4. Blooming Realm-Adapted Flowers, Hanging Pods, Lantern-Fruits & Star Blossoms!
        for node in self.__nodes:
            if not node['has_bloom']:
                continue
            age = tip_alt - node['alt']
            if age < 3.2:
                continue
            sy_base = (h - 1) - (node['alt'] - cam_alt)
            if sy_base < -7 or sy_base > h + 7:
                continue

            bloom = _smoothstep(3.2, 9.5, age)
            cx = self.__stem_center_x(node['alt'])
            side = node['side']
            sway = math.sin(now * (1.6 + wind * 1.1) + node['sway_phase']) * (0.28 + wind * 0.45)

            f = node['bloom_off']
            bx = cx + side * (0.9 + node['leaf_len'] * f * 0.82)
            by = sy_base - node['leaf_lift'] * math.sin(f * math.pi * 0.72) + node['droop'] * (f * f) + sway * f - 0.7

            style = node['bloom_style']
            if style == 'prismatic':
                r, g, b = hsv_to_rgb((node['bloom_hue'] + now * 0.14) % 1.0, 0.78, 1.0)
                col = np.array([r * 255.0, g * 255.0, b * 255.0])
            else:
                col = node['bloom_col']

            if style == 'pod':
                _, _, ld, ll = self.__botanical_colors_at(node['alt'])
                for seg in range(3):
                    py = by + 1.0 + seg * 0.85 * bloom
                    px = bx + side * 0.25 * seg
                    self.__blend_subpixel(px, py, ll if seg == 1 else ld, 0.95 * bloom)
            elif style == 'lantern_pod':
                ly = by + 1.4 * bloom
                pulse = 0.82 + 0.18 * math.sin(now * 3.8 + node['sway_phase'])
                self.__add_subpixel(bx, ly, (col[0] * bloom * pulse, col[1] * bloom * pulse, col[2] * bloom * pulse))
                for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                    self.__add_subpixel(
                        bx + ox, ly + oy,
                        (col[0] * 0.34 * bloom * pulse, col[1] * 0.34 * bloom * pulse, col[2] * 0.34 * bloom * pulse),
                    )
            elif style == 'star_crystal':
                tw = 0.78 + 0.22 * math.sin(now * 5.0 + node['sway_phase'])
                core = np.array([255.0, 252.0, 238.0]) * bloom * tw
                self.__add_subpixel(bx, by, (float(core[0]), float(core[1]), float(core[2])))
                arm = 1.05 * bloom
                for ox, oy in ((-arm, 0.0), (arm, 0.0), (0.0, -arm), (0.0, arm)):
                    self.__add_subpixel(bx + ox, by + oy,
                                        (col[0] * 0.72 * bloom * tw, col[1] * 0.72 * bloom * tw, col[2] * 0.72 * bloom * tw))
            else:
                spark = 1.0
                if style == 'spark_bloom':
                    spark = 0.82 + 0.35 * (max(0.0, math.sin(now * 14.0 + node['sway_phase'])) ** 3)
                petal_r = 0.92 * bloom
                for ox, oy in ((-petal_r, 0.0), (petal_r, 0.0), (0.0, -petal_r), (0.0, petal_r)):
                    self.__blend_subpixel(bx + ox, by + oy, col * min(1.15, spark), 0.90 * bloom)
                self.__blend_subpixel(bx, by, np.array([255.0, 248.0, 198.0]), 0.96 * bloom)

    def __render_foreground(self, ra: dict[str, Any], rb: dict[str, Any], u: float):
        meadow_w = self.__realm_weight('meadow', ra, rb, u)
        if meadow_w > 0.10:
            bf = self.__butterfly
            by = (self.__h - 1) - (bf['alt'] - self.__cam_alt)
            if -2.0 <= by <= self.__h + 2.0:
                flap = abs(math.sin(bf['phase']))
                a = meadow_w
                self.__add_subpixel(bf['x'], by, (255.0 * a, 180.0 * a, 45.0 * a))
                wing_y = by - 0.5 - flap * 0.8
                self.__add_subpixel(bf['x'] - 0.8, wing_y, (255.0 * a * 0.85, 130.0 * a * 0.85, 35.0 * a * 0.85))
                self.__add_subpixel(bf['x'] + 0.8, wing_y, (255.0 * a * 0.85, 130.0 * a * 0.85, 35.0 * a * 0.85))

        cloud_w = self.__realm_weight('clouds', ra, rb, u)
        storm_w = self.__realm_weight('storm', ra, rb, u)
        fg_cw = min(1.0, cloud_w + storm_w)
        if fg_cw > 0.04:
            self.__render_cloud_layer(foreground=True, cloud_w=cloud_w, storm_w=storm_w, alpha_scale=fg_cw)

        lan_w = self.__realm_weight('lanterns', ra, rb, u)
        if lan_w > 0.04:
            self.__render_lantern_layer(foreground=True, alpha=lan_w)

        self.__render_mote_layer(foreground=True, ra=ra, rb=rb, u=u)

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
                    w = wx * wy
                    if w > 0.01:
                        self.__canvas[py, px, 0] += r * w
                        self.__canvas[py, px, 1] += g * w
                        self.__canvas[py, px, 2] += b * w

    @classmethod
    def get_id(cls) -> str:
        return 'beanstalk'

    @classmethod
    def get_name(cls) -> str:
        return 'Beanstalk'

    @classmethod
    def get_description(cls) -> str:
        return 'Endless beanstalk growing through changing worlds'
