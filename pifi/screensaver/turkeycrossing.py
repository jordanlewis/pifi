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


class TurkeyCrossing(Screensaver):
    """
    Turkey Crossing — wild turkeys owning a twilight November backroad.

    A late-November miniature wildlife cinema piece (calibrated for 64x32 and
    scaling cleanly across matrix resolutions):
    - Continuous late-November sky cycle: burnt-amber dusk, velvet blue hour,
      frosty Beaver Moon midnight, and crisp rose-gold dawn
    - Distant valley ridge with a warm hearth-lit farmhouse and drifting chimney
      woodsmoke — quiet Thanksgiving indoors while the wild rafter rules outside
    - Framing bare late-November oaks & silver-barked birch with clinging copper
      leaves, low dry-stone New England field wall, and swaying frosted verge grass
    - Articulated wild turkeys (Meleagris gallopavo) crossing in living rafters:
      * Sovereign Toms with unfurling scalloped 4-band semicircular tail fans
        (mahogany, copper-bronze rays, dark subterminal bar, toasted-cream tips),
        iridescent emerald-gold chest shimmer, swaying beards, crisp powder-blue
        heads, amber beaks, vivid scarlet wattles & snoods, and frosty-air gobbles
      * Graceful dappled hens with avian head-bobbing gaits, foraging pecks,
        and occasional hops up onto the dry-stone wall
      * Energetic poults/jakes who lag behind investigating leaves, then burst
        into horizontal-necked turkey sprints to catch up
      * Occasional roosting turkeys flapping noisily up onto the bare oak bough
        to perch in silhouette against the twilight sky and moon
    - Cinematic headlight standoffs: approaching halogen cones sweep onto the
      frosty lane, brake and dip for the rafter, ignite structural copper &
      emerald-teal iridescence on the feathers, cast elongated shadows across
      the asphalt, and sweep past with fading ruby taillights and swirling
      autumn leaves once the last straggler clears the road
    """

    # Late-November sky keyframes across normalized cycle phase [0.0, 1.0):
    # (phase, zenith_rgb, mid_rgb, horizon_rgb, star_vis, moon_vis, hearth_vis)
    _SKY_KEYFRAMES: list[
        tuple[
            float,
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            float,
            float,
            float,
        ]
    ] = [
        (0.00, (16, 22, 54), (74, 42, 74), (212, 102, 52), 0.28, 0.72, 0.94),   # Burnt-Amber Dusk
        (0.20, (9, 15, 42), (32, 34, 70), (108, 62, 86), 0.72, 0.94, 1.00),     # Velvet Blue Hour
        (0.44, (5, 9, 25), (14, 24, 50), (34, 52, 78), 1.00, 1.00, 0.96),       # Frosty Beaver Moon
        (0.66, (11, 16, 40), (42, 34, 68), (124, 74, 78), 0.62, 0.80, 0.76),    # Cold Pre-Dawn
        (0.84, (24, 42, 78), (94, 82, 100), (208, 134, 74), 0.16, 0.42, 0.45),  # Crisp November Dawn
        (1.00, (16, 22, 54), (74, 42, 74), (212, 102, 52), 0.28, 0.72, 0.94),   # Wrap to Dusk
    ]

    _LEAF_COLORS: list[tuple[float, float, float]] = [
        (194, 86, 32),   # Burnished copper
        (164, 64, 28),   # Dry russet oak
        (220, 138, 48),  # Late-autumn ochre
        (140, 50, 28),   # Deep mahogany leaf
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 1.0 / 30.0
        self.__time = 0.0
        self.__cycle_phase = 0.04
        self.__cycle_duration = 140.0
        self.__traffic_enabled = True
        self.__flock_frequency = 1.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__scale = min(w / 64.0, h / 32.0)

        tick_sleep = self.get_tick_sleep()
        self.__dt = tick_sleep if tick_sleep and tick_sleep > 0 else (1.0 / 30.0)
        self.__time = 0.0

        self.__cycle_duration = max(
            0.0,
            float(Config.get('screensavers.configs.turkey_crossing.cycle_duration', 140.0)),
        )
        self.__traffic_enabled = bool(
            Config.get('screensavers.configs.turkey_crossing.traffic_enabled', True)
        )
        self.__flock_frequency = max(
            0.25,
            float(Config.get('screensavers.configs.turkey_crossing.flock_frequency', 1.0)),
        )

        # Start in dramatic burnt-amber late-November dusk so warm horizon glow,
        # moon, farmhouse windows, and iridescent turkeys pop right out of warm-up.
        if self.__cycle_duration > 0:
            self.__cycle_phase = random.uniform(0.01, 0.09)
        else:
            self.__cycle_phase = 0.06

        # Spatial bands (calibrated for razor-sharp composition at 64x32,
        # scaling cleanly to smaller/larger matrices).
        self.__wall_top = max(5, min(h - 6, int(round(h * 0.53125))))            # 17 on H=32
        self.__lane_top = max(self.__wall_top + 1, min(h - 4, int(round(h * 0.625))))  # 20 on H=32
        self.__lane_bot = max(self.__lane_top + 3, min(h - 1, int(round(h * 0.90625))))  # 29 on H=32
        self.__lane_mid = 0.5 * (self.__lane_top + self.__lane_bot - 1)          # 24.0 on H=32

        # Coordinate grids for vectorized sky, mist, and volumetric headlights
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.__sky_rows = max(4, self.__lane_top)
        self.__sky_y = self.__gy[:self.__sky_rows, :]
        self.__sky_x = self.__gx[:self.__sky_rows, :]
        self.__sky_t = np.linspace(0.0, 1.0, self.__sky_rows, dtype=np.float64)[:, np.newaxis]

        # Build static late-November landscape
        self.__build_landscape()

        # Moon base properties (starts cleanly right of the left oak roost bough)
        self.__moon_radius = max(1.25, min(w, h) * 0.070)  # ~2.24px on 64x32
        self.__moon_x = w * 0.37
        self.__moon_y = max(2.2, self.__wall_top * 0.28)

        # Sparse autumn starfield
        self.__stars: list[dict[str, Any]] = []
        target_stars = max(8, int(w * self.__wall_top / 58))
        min_d2 = 9.0 if w >= 48 else 4.0
        attempts = 0
        while len(self.__stars) < target_stars and attempts < target_stars * 24:
            attempts += 1
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(1, int(self.__wall_top * 0.66)))
            if self.__tree_mask[sy, sx]:
                continue
            if any((sx - st['x']) ** 2 + (sy - st['y']) ** 2 < min_d2 for st in self.__stars):
                continue
            tint = random.choice([
                (234, 242, 255),
                (255, 240, 212),
                (205, 224, 255),
                (255, 226, 188),
            ])
            self.__stars.append({
                'x': sx,
                'y': sy,
                'color': np.array(tint, dtype=np.float64),
                'base_b': random.uniform(0.26, 0.74),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.1, 2.8),
            })

        # Wind & atmospheric gusts
        self.__wind_base = 1.6
        self.__wind_gust = 0.0
        self.__next_gust = random.uniform(7.0, 14.0)

        # Chimney woodsmoke particles
        self.__smoke: list[dict[str, Any]] = []
        self.__smoke_accum = 0.0
        for i in range(7):
            age = i * 0.48
            self.__smoke.append({
                'x': self.__chimney_x + age * 0.72,
                'y': self.__chimney_y - age * 0.92,
                'age': age,
                'life': 3.8,
                'phase': random.uniform(0.0, 2.0 * math.pi),
            })

        # Drifting late-November copper oak leaves
        self.__leaves: list[dict[str, Any]] = []
        self.__next_leaf = random.uniform(0.8, 2.0)
        for _ in range(3 if w >= 48 else 2):
            self.__spawn_leaf(
                x=random.uniform(w * 0.06, w * 0.92),
                y=random.uniform(2.0, float(self.__lane_bot - 1)),
            )

        # Resting fallen leaves along lane shoulders
        self.__ground_leaves: list[dict[str, Any]] = []
        for _ in range(7 if w >= 48 else 3):
            on_near = random.random() < 0.65
            gy = (
                random.uniform(float(self.__lane_bot - 0.6), float(h - 1.0))
                if on_near
                else random.uniform(float(self.__lane_top - 0.3), float(self.__lane_top + 0.9))
            )
            self.__ground_leaves.append({
                'x': random.uniform(2.0, float(w - 3)),
                'y': gy,
                'col': np.array(random.choice(self._LEAF_COLORS), dtype=np.float64),
                'shade': random.uniform(0.55, 0.92),
            })

        # Frosty gobble breath puffs
        self.__breath_puffs: list[dict[str, Any]] = []

        # Traffic / headlight standoff state
        self.__car: dict[str, Any] | None = None
        self.__next_car = random.uniform(5.0, 7.2)
        self.__last_car_side = -1

        # Turkey rafter simulation state
        self.__turkeys: list[dict[str, Any]] = []
        self.__next_rafter_dir = 1
        self.__rafter_cooldown = 0.0
        self.__rafter_count = 0
        self.__roost_occupied = False
        self.__next_roost_time = random.uniform(8.0, 14.0)

        # Spawn opening rafter immediately so after 60-tick live transition warm-up
        # (~2s) a proud Tom and hens are already mid-crossing!
        self.__spawn_rafter(initial=True)

        # Reusable float canvas buffer
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)

    # ------------------------------------------------------------------
    # STATIC LANDSCAPE CONSTRUCTION
    # ------------------------------------------------------------------

    def __build_landscape(self):
        w, h = self.__w, self.__h
        wall_top = self.__wall_top
        lane_top = self.__lane_top
        lane_bot = self.__lane_bot

        # 1. Distant rolling late-November wooded ridge (extends all the way down
        # to lane_top so wooded gaps beside the stone wall stay dark woodland,
        # never exposing sky slits below the horizon!)
        self.__ridge_top = np.full(w, wall_top, dtype=np.int32)
        self.__ridge_mask = np.zeros((h, w), dtype=bool)
        for x in range(w):
            nx = x / max(1.0, float(w - 1))
            elev = (
                0.78
                - 0.16 * math.exp(-((nx - 0.14) / 0.20) ** 2)
                - 0.15 * math.exp(-((nx - 0.68) / 0.20) ** 2)
                - 0.09 * math.exp(-((nx - 0.93) / 0.14) ** 2)
                - 0.025 * math.sin(nx * 19.0 + 0.4)
            )
            ry = max(3, min(wall_top, int(round(elev * wall_top))))
            self.__ridge_top[x] = ry
            self.__ridge_mask[ry:lane_top, x] = True

        # 2. Distant cozy Thanksgiving farmhouse tucked onto the right-center rise
        self.__house_mask = np.zeros((h, w), dtype=bool)
        self.__house_windows: list[dict[str, Any]] = []
        hx = max(6, min(w - 8, int(round(w * 0.67))))
        h_base = min(wall_top, int(self.__ridge_top[hx]) + 1)
        if w >= 44 and h >= 22:
            # Main farmhouse body + pitched gable roof + chimney
            h_left = hx - 2
            h_right = min(w - 1, hx + 3)
            for y in range(max(0, h_base - 3), h_base):
                self.__house_mask[y, h_left:h_right + 1] = True
            if h_base - 4 >= 0:
                self.__house_mask[h_base - 4, max(0, h_left + 1):min(w, h_right)] = True
            if h_base - 5 >= 0:
                self.__house_mask[h_base - 5, hx] = True
            ch_x = min(w - 1, hx + 2)
            ch_y = max(1, h_base - 5)
            self.__house_mask[ch_y:max(ch_y + 1, h_base - 3), ch_x] = True
            self.__chimney_x = float(ch_x)
            self.__chimney_y = float(ch_y - 0.4)

            win_coords = [
                (h_left + 1, h_base - 2, (255, 198, 86)),
                (h_left + 3, h_base - 2, (255, 174, 70)),
                (h_left + 2, h_base - 3, (255, 218, 122)),
            ]
            for wx, wy, wcol in win_coords:
                if 0 <= wx < w and 0 <= wy < h:
                    self.__house_windows.append({
                        'x': wx,
                        'y': wy,
                        'col': np.array(wcol, dtype=np.float64),
                        'phase': random.uniform(0.0, 2.0 * math.pi),
                        'speed': random.uniform(2.2, 4.2),
                    })
        else:
            h_left = hx - 1
            h_right = min(w - 1, hx + 1)
            for y in range(max(0, h_base - 2), h_base):
                self.__house_mask[y, h_left:h_right + 1] = True
            if h_base - 3 >= 0:
                self.__house_mask[h_base - 3, hx] = True
            self.__chimney_x = float(min(w - 1, hx + 1))
            self.__chimney_y = float(max(0, h_base - 3))
            if 0 <= hx < w and 0 <= h_base - 1 < h:
                self.__house_windows.append({
                    'x': hx,
                    'y': h_base - 1,
                    'col': np.array((255, 194, 82), dtype=np.float64),
                    'phase': 0.7,
                    'speed': 2.8,
                })

        # 3. Low New England dry-stone field wall along far side of the lane
        self.__wall_mask = np.zeros((h, w), dtype=bool)
        self.__wall_shade = np.zeros((h, w), dtype=np.float64)
        self.__wall_top_edge = np.zeros((h, w), dtype=bool)
        self.__wall_gap_l = max(1, int(round(w * 0.08)))
        self.__wall_gap_r = min(w - 2, int(round(w * 0.92)))
        rng = random.Random(1126)
        for x in range(w):
            if x < self.__wall_gap_l or x > self.__wall_gap_r:
                continue
            top_jitter = 1 if (rng.random() < 0.20 and (lane_top - wall_top) >= 3) else 0
            y0 = wall_top + top_jitter
            for y in range(y0, lane_top):
                self.__wall_mask[y, x] = True
                stone_id = ((x + (y % 2) * 2) // 2) + y * 31
                s_rng = random.Random(stone_id * 97 + 13)
                is_mortar = ((x + (y % 2) * 2) % 3 == 0) and (rng.random() < 0.45)
                base_s = 0.46 if is_mortar else s_rng.uniform(0.68, 1.12)
                if y == y0:
                    self.__wall_top_edge[y, x] = True
                    base_s *= 1.16
                self.__wall_shade[y, x] = base_s

        # 4. Framing bare late-November oak trees + silver-barked New England birch
        self.__tree_mask = np.zeros((h, w), dtype=bool)
        self.__tree_birch = np.zeros((h, w), dtype=bool)
        self.__canopy_leaves: list[dict[str, Any]] = []

        def draw_branch(
            x0: float, y0: float, x1: float, y1: float,
            thick: float = 0.7, birch: bool = False
        ):
            steps = max(4, int(math.hypot(x1 - x0, y1 - y0) * 2.4))
            for i in range(steps + 1):
                t = i / float(steps)
                bx = x0 + (x1 - x0) * t
                by = y0 + (y1 - y0) * t
                rad = thick * (1.0 - 0.35 * t)
                ix0 = max(0, int(math.floor(bx - rad - 0.5)))
                ix1 = min(w - 1, int(math.ceil(bx + rad + 0.5)))
                iy0 = max(0, int(math.floor(by - rad - 0.5)))
                iy1 = min(lane_top - 1, int(math.ceil(by + rad + 0.5)))
                for py in range(iy0, iy1 + 1):
                    for px in range(ix0, ix1 + 1):
                        if (px - bx) ** 2 + (py - by) ** 2 <= max(0.30, rad * rad):
                            self.__tree_mask[py, px] = True
                            if birch:
                                self.__tree_birch[py, px] = True

        # Left gnarled bare oak with a clean open roosting bough against twilight sky!
        lt_x = max(1.0, w * 0.045)
        draw_branch(lt_x, float(lane_top), lt_x + w * 0.015, float(h * 0.08), thick=max(0.7, 1.25 * self.__scale))
        roost_start_x = lt_x + w * 0.01
        roost_start_y = h * 0.39
        roost_end_x = w * 0.23
        roost_end_y = h * 0.31
        draw_branch(roost_start_x, roost_start_y, roost_end_x, roost_end_y, thick=max(0.55, 0.72 * self.__scale))
        # Upper arching canopy twigs on left
        draw_branch(lt_x + w * 0.01, h * 0.22, w * 0.16, h * 0.04, thick=max(0.45, 0.62 * self.__scale))
        draw_branch(w * 0.10, h * 0.12, w * 0.24, h * 0.07, thick=max(0.38, 0.48 * self.__scale))
        draw_branch(lt_x + w * 0.01, h * 0.15, 0.0, h * 0.04, thick=max(0.42, 0.52 * self.__scale))
        draw_branch(w * 0.18, h * 0.33, w * 0.25, h * 0.25, thick=max(0.36, 0.44 * self.__scale))

        # Exact perch spot along the open bare oak bough (clear of moon!)
        self.__roost_x = float(w * 0.15)
        self.__roost_y = float(
            roost_start_y + (roost_end_y - roost_start_y)
            * ((self.__roost_x - roost_start_x) / max(1.0, roost_end_x - roost_start_x))
        ) - 0.35

        # Right framing oak + contrasting slender silver-white New England birch
        rt_x = w - 1.0 - max(1.0, w * 0.035)
        draw_branch(rt_x, float(lane_top), rt_x - w * 0.02, float(h * 0.12), thick=max(0.65, 1.15 * self.__scale))
        draw_branch(rt_x - w * 0.01, h * 0.30, w * 0.80, h * 0.18, thick=max(0.45, 0.65 * self.__scale))
        draw_branch(rt_x - w * 0.02, h * 0.16, w * 0.82, h * 0.04, thick=max(0.40, 0.55 * self.__scale))
        draw_branch(w * 0.86, h * 0.22, w * 0.77, h * 0.24, thick=max(0.38, 0.45 * self.__scale))

        birch_x = w * 0.895
        draw_branch(birch_x, float(lane_top), birch_x - w * 0.025, float(h * 0.06), thick=max(0.45, 0.65 * self.__scale), birch=True)
        draw_branch(birch_x - w * 0.015, h * 0.24, w * 0.81, h * 0.12, thick=max(0.35, 0.42 * self.__scale), birch=True)

        # Sparse clinging marcescent late-November russet oak leaf clusters
        twig_anchors = [
            (w * 0.22, h * 0.07),
            (w * 0.17, h * 0.05),
            (w * 0.23, h * 0.26),
            (w * 0.07, h * 0.16),
            (w * 0.81, h * 0.17),
            (w * 0.84, h * 0.07),
            (w * 0.78, h * 0.24),
        ]
        for ax, ay in twig_anchors:
            count = 3 if w >= 48 else 1
            for _ in range(count):
                lx = int(round(ax + rng.uniform(-1.5, 1.5)))
                ly = int(round(ay + rng.uniform(-1.2, 1.2)))
                if 0 <= lx < w and 0 <= ly < wall_top:
                    self.__canopy_leaves.append({
                        'x': float(lx),
                        'y': float(ly),
                        'col': np.array(rng.choice(self._LEAF_COLORS), dtype=np.float64),
                        'phase': rng.uniform(0.0, 2.0 * math.pi),
                        'rustle': rng.uniform(2.0, 4.5),
                    })

        # 5. Road surface micro-texture & weathered dashed center line
        self.__road_grain = np.zeros((h, w), dtype=np.float64)
        for y in range(lane_top, lane_bot):
            for x in range(w):
                self.__road_grain[y, x] = rng.uniform(-0.08, 0.08)

        self.__center_dash_mask = np.zeros((h, w), dtype=bool)
        mid_row = int(round(self.__lane_mid))
        dash_period = max(5, int(round(w * 0.14)))
        dash_len = max(2, int(round(w * 0.06)))
        if lane_top <= mid_row < lane_bot:
            for x in range(w):
                if (x + 2) % dash_period < dash_len:
                    self.__center_dash_mask[mid_row, x] = True

        # 6. Foreground frosted verge grass blades
        self.__grass_blades: list[dict[str, Any]] = []
        blade_step = max(3, int(round(w / 14.0)))
        for bx in range(1, w - 1, blade_step):
            if rng.random() < 0.78:
                self.__grass_blades.append({
                    'x': float(bx + rng.uniform(-0.6, 0.6)),
                    'h': rng.uniform(1.4, 2.6) * max(0.65, self.__scale),
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'tone': rng.uniform(0.65, 1.0),
                })

    # ------------------------------------------------------------------
    # TURKEY RAFTER SPAWNING & AI CHOREOGRAPHY
    # ------------------------------------------------------------------

    def __make_turkey(
        self,
        kind: str,
        x: float,
        foot_y: float,
        direction: int,
        speed: float,
        will_strut: bool = False,
        strut_x: float = 0.0,
        is_straggler: bool = False,
        will_roost: bool = False,
        will_wall_walk: bool = False,
    ) -> dict[str, Any]:
        if kind == 'tom':
            base_size = 1.0
            plumage_shift = random.uniform(-0.10, 0.12)
            irid_phase = random.uniform(0.0, 2.0 * math.pi)
        elif kind == 'hen':
            base_size = 0.79
            plumage_shift = random.uniform(0.04, 0.22)
            irid_phase = random.uniform(0.0, 2.0 * math.pi)
        else:  # 'poult' / young jake
            base_size = 0.62
            plumage_shift = random.uniform(0.08, 0.24)
            irid_phase = random.uniform(0.0, 2.0 * math.pi)

        return {
            'kind': kind,
            'x': x,
            'y': foot_y,
            'dir': direction,
            'base_speed': speed,
            'speed': speed,
            'size': base_size,
            'plumage_shift': plumage_shift,
            'irid_phase': irid_phase,
            'stride': random.uniform(0.0, 2.0 * math.pi),
            'fan': 0.35 if kind == 'tom' else 0.08,
            'target_fan': 0.32 if kind == 'tom' else 0.08,
            'state': 'walk',  # walk, strut, peck, sprint, fly_up, roost, fly_down, wall_hop_up, wall_walk, wall_hop_down
            'state_timer': 0.0,
            'peck_amount': 0.0,
            'peck_phase': 0.0,
            'next_peck': random.uniform(2.0, 5.5) if kind != 'tom' else 999.0,
            'will_strut': will_strut,
            'strut_x': strut_x,
            'has_strutted': False,
            'gobble_cooldown': random.uniform(0.9, 1.8),
            'gobble_shiver': 0.0,
            'is_straggler': is_straggler,
            'sprint_triggered': False,
            'will_roost': will_roost,
            'roost_triggered': False,
            'will_wall_walk': will_wall_walk,
            'wall_triggered': False,
            'wing_phase': 0.0,
            'fly_t': 0.0,
            'fly_dur': 1.2,
            'fly_p0': (x, foot_y),
            'fly_p1': (x, foot_y),
            'home_y': foot_y,
            'head_tilt': 0.0,
        }

    def __spawn_rafter(self, initial: bool = False):
        """Spawn a cohesive, characterful rafter of wild turkeys crossing the lane."""
        w = self.__w
        lane_top = float(self.__lane_top)
        lane_bot = float(self.__lane_bot)
        lane_span = max(2.5, lane_bot - lane_top)
        spd_scale = max(0.55, w / 64.0)
        self.__rafter_count += 1

        if initial:
            scenario = 'family_rafter'
            direction = 1
        elif self.__rafter_count % 3 == 0 and w >= 44:
            scenario = 'two_tom_standoff'
            direction = 1
        else:
            direction = self.__next_rafter_dir
            self.__next_rafter_dir = -self.__next_rafter_dir if random.random() < 0.78 else self.__next_rafter_dir
            scenario = random.choices(
                ['family_rafter', 'strutting_patrol', 'small_group'],
                weights=[0.54, 0.24, 0.22],
                k=1,
            )[0]

        def lane_y(frac: float) -> float:
            return lane_top + max(1.6, lane_span * frac)

        if scenario == 'two_tom_standoff':
            meet_x = w * random.uniform(0.44, 0.56)
            sep = max(8.0, w * 0.22)
            t1 = self.__make_turkey(
                kind='tom',
                x=-7.0 * self.__scale,
                foot_y=lane_y(0.72),
                direction=1,
                speed=random.uniform(5.2, 6.2) * spd_scale,
                will_strut=True,
                strut_x=meet_x - sep * 0.5,
            )
            t2 = self.__make_turkey(
                kind='tom',
                x=w + 7.0 * self.__scale,
                foot_y=lane_y(0.80),
                direction=-1,
                speed=random.uniform(5.2, 6.2) * spd_scale,
                will_strut=True,
                strut_x=meet_x + sep * 0.5,
            )
            hen = self.__make_turkey(
                kind='hen',
                x=-16.0 * self.__scale,
                foot_y=lane_y(0.46),
                direction=1,
                speed=random.uniform(5.6, 6.5) * spd_scale,
                will_roost=(not self.__roost_occupied and self.__w >= 40 and self.__h >= 20),
            )
            self.__turkeys.extend([t1, t2, hen])
            return

        base_spd = random.uniform(5.0, 6.2) * spd_scale
        lead_x = (
            w * 0.20 if initial
            else (-8.0 * self.__scale if direction == 1 else w + 8.0 * self.__scale)
        )

        can_roost = (
            (not initial)
            and (not self.__roost_occupied)
            and (self.__time >= self.__next_roost_time)
            and (self.__w >= 40)
            and (self.__h >= 20)
        )
        can_wall_walk = (
            (not initial)
            and (not can_roost)
            and (self.__w >= 44)
            and (self.__h >= 22)
            and (random.random() < 0.50)
        )

        tom_strut_x = w * (random.uniform(0.38, 0.52) if direction == 1 else random.uniform(0.46, 0.62))
        tom = self.__make_turkey(
            kind='tom',
            x=lead_x,
            foot_y=lane_y(0.84),
            direction=direction,
            speed=base_spd * 0.94,
            will_strut=True,
            strut_x=tom_strut_x,
        )
        if initial:
            tom['fan'] = 0.50
            tom['target_fan'] = 0.45
        self.__turkeys.append(tom)

        num_hens = 2 if (scenario == 'family_rafter' and w >= 40) else 1
        spacing = max(7.5, 12.0 * self.__scale)
        for i in range(num_hens):
            hx = lead_x - direction * spacing * (i + 1.0) * random.uniform(0.88, 1.12)
            hy = lane_y(0.46 + 0.18 * i + random.uniform(-0.04, 0.04))
            roost_this = can_roost and (i == 0)
            if roost_this:
                can_roost = False
            wall_this = can_wall_walk and (i == 0)
            if wall_this:
                can_wall_walk = False
            hen = self.__make_turkey(
                kind='hen',
                x=hx,
                foot_y=hy,
                direction=direction,
                speed=base_spd * random.uniform(0.98, 1.08),
                will_roost=roost_this,
                will_wall_walk=wall_this,
            )
            self.__turkeys.append(hen)

        if scenario in ('family_rafter', 'small_group') and w >= 36:
            px = lead_x - direction * spacing * (num_hens + 1.2)
            py = lane_y(0.64 + random.uniform(-0.08, 0.10))
            poult = self.__make_turkey(
                kind='poult',
                x=px,
                foot_y=py,
                direction=direction,
                speed=base_spd * 0.88,
                is_straggler=True,
            )
            self.__turkeys.append(poult)

    # ------------------------------------------------------------------
    # MAIN SIMULATION TICK
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        if self.__cycle_duration > 0:
            self.__cycle_phase = (self.__cycle_phase + dt / self.__cycle_duration) % 1.0

        zenith, mid, horizon, star_vis, moon_vis, hearth_vis = self.__sample_sky_state()

        # Moon glides gently across the open central sky, clear of framing trees
        moon_arc = (self.__cycle_phase - 0.10) % 1.0
        self.__moon_x = self.__w * (0.35 + 0.18 * math.sin(moon_arc * math.pi))
        self.__moon_y = max(
            2.2,
            self.__wall_top * (0.40 - 0.18 * math.sin(min(1.0, moon_arc * 1.25) * math.pi)),
        )

        self.__update_wind_and_particles(dt)
        self.__update_traffic(dt)
        self.__update_turkeys(dt)

        # --- RENDER PIPELINE ---
        canvas = self.__canvas
        canvas[:] = 0.0

        self.__render_sky_and_moon(zenith, mid, horizon, star_vis, moon_vis)
        self.__render_clouds(horizon, moon_vis)
        self.__render_ridge_farmhouse_and_smoke(horizon, moon_vis, hearth_vis)
        self.__render_valley_mist(horizon, moon_vis)
        self.__render_stone_wall(horizon, moon_vis)
        self.__render_lane_and_headlights(horizon, moon_vis)
        self.__render_trees_and_canopy(horizon, moon_vis)
        self.__render_turkeys_vehicle_and_shadows(horizon, moon_vis)
        self.__render_breath_and_leaves(horizon, moon_vis)
        self.__render_foreground_verge(horizon, moon_vis)

        frame = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __sample_sky_state(self):
        p = self.__cycle_phase
        kfs = self._SKY_KEYFRAMES
        for i in range(len(kfs) - 1):
            p0, z0, m0, h0, s0, mn0, ht0 = kfs[i]
            p1, z1, m1, h1, s1, mn1, ht1 = kfs[i + 1]
            if p0 <= p <= p1:
                u = _smoothstep(p0, p1, p)
                return (
                    _lerp_rgb(z0, z1, u),
                    _lerp_rgb(m0, m1, u),
                    _lerp_rgb(h0, h1, u),
                    s0 * (1.0 - u) + s1 * u,
                    mn0 * (1.0 - u) + mn1 * u,
                    ht0 * (1.0 - u) + ht1 * u,
                )
        _, z, m, h, s, mn, ht = kfs[0]
        return (
            np.array(z, dtype=np.float64),
            np.array(m, dtype=np.float64),
            np.array(h, dtype=np.float64),
            s, mn, ht,
        )

    def __spawn_leaf(self, x: float | None = None, y: float | None = None, vx_boost: float = 0.0):
        w = self.__w
        if x is None:
            from_left = random.random() < 0.62
            x = random.uniform(1.0, w * 0.24) if from_left else random.uniform(w * 0.76, w - 1.0)
        if y is None:
            y = random.uniform(1.5, float(max(3, self.__wall_top * 0.6)))
        self.__leaves.append({
            'x': x,
            'y': y,
            'vx': self.__wind_base + self.__wind_gust + vx_boost + random.uniform(-0.8, 1.6),
            'vy': random.uniform(1.4, 2.8),
            'phase': random.uniform(0.0, 2.0 * math.pi),
            'freq': random.uniform(2.5, 5.0),
            'col': np.array(random.choice(self._LEAF_COLORS), dtype=np.float64),
        })

    def __update_wind_and_particles(self, dt: float):
        self.__next_gust -= dt
        if self.__next_gust <= 0.0:
            self.__wind_gust = random.uniform(2.8, 5.4)
            self.__next_gust = random.uniform(9.0, 18.0)
            for _ in range(random.randint(2, 4)):
                self.__spawn_leaf(vx_boost=random.uniform(1.2, 2.8))
        self.__wind_gust *= math.exp(-dt * 0.95)
        wind = self.__wind_base + self.__wind_gust

        # Chimney woodsmoke
        self.__smoke_accum += dt
        if self.__smoke_accum >= 0.42:
            self.__smoke_accum = 0.0
            self.__smoke.append({
                'x': self.__chimney_x + random.uniform(-0.12, 0.12),
                'y': self.__chimney_y,
                'age': 0.0,
                'life': random.uniform(3.4, 4.8),
                'phase': random.uniform(0.0, 2.0 * math.pi),
            })

        alive_smoke: list[dict[str, Any]] = []
        for sm in self.__smoke:
            sm['age'] += dt
            if sm['age'] < sm['life']:
                sm['x'] += (wind * 0.40 + math.sin(self.__time * 1.4 + sm['phase']) * 0.35) * dt
                sm['y'] -= 1.05 * dt
                alive_smoke.append(sm)
        self.__smoke = alive_smoke

        # Drifting autumn oak leaves
        self.__next_leaf -= dt
        if self.__next_leaf <= 0.0 and len(self.__leaves) < (9 if self.__w >= 48 else 4):
            self.__spawn_leaf()
            self.__next_leaf = random.uniform(1.8, 3.8)

        alive_leaves: list[dict[str, Any]] = []
        for lf in self.__leaves:
            lf['x'] += (lf['vx'] + wind * 0.65 + math.sin(self.__time * lf['freq'] + lf['phase']) * 1.8) * dt
            lf['y'] += (lf['vy'] + math.cos(self.__time * lf['freq'] * 0.7 + lf['phase']) * 0.65) * dt
            lf['vx'] *= math.exp(-dt * 0.5)
            if -3.0 <= lf['x'] <= self.__w + 3.0 and lf['y'] <= self.__h - 0.5:
                alive_leaves.append(lf)
        self.__leaves = alive_leaves

        # Cold-air gobble breath puffs
        alive_breath: list[dict[str, Any]] = []
        for bp in self.__breath_puffs:
            bp['age'] += dt
            if bp['age'] < bp['life']:
                bp['x'] += (bp['vx'] + wind * 0.22) * dt
                bp['y'] += bp['vy'] * dt
                bp['vx'] *= math.exp(-dt * 1.6)
                bp['vy'] = bp['vy'] * math.exp(-dt * 1.05) - 0.55 * dt
                bp['r'] += 0.75 * dt
                alive_breath.append(bp)
        self.__breath_puffs = alive_breath

    # ------------------------------------------------------------------
    # TRAFFIC & VOLUMETRIC HEADLIGHT STANDOFF
    # ------------------------------------------------------------------

    def __turkeys_on_road(self) -> list[dict[str, Any]]:
        return [
            t for t in self.__turkeys
            if t['state'] not in ('roost', 'fly_up', 'fly_down', 'wall_walk')
            and -2.0 <= t['x'] <= self.__w + 2.0
        ]

    _VEHICLE_COLORS: list[tuple[float, float, float]] = [
        (52, 108, 84),   # Classic pine forest green
        (144, 52, 52),   # Vintage New England barn-red burgundy
        (64, 96, 146),   # Twilight steel blue
        (114, 120, 108), # Warm pewter-sage
    ]

    def __car_geometry(self, side: int) -> tuple[float, float, float]:
        """Return (scale, car_len, wheel_y) for right-hand traffic on the two-lane road."""
        s = max(0.50, self.__scale)
        car_len = 16.0 * s
        # Right-hand traffic:
        #   side == -1 (moving left -> right): near/lower lane
        #   side == +1 (moving right -> left): far/upper lane
        if side < 0:
            wheel_y = float(self.__lane_bot) - 1.0 * s
        else:
            wheel_y = float(self.__lane_mid) + 0.6 * s
        return s, car_len, wheel_y

    def __update_traffic(self, dt: float):
        if not self.__traffic_enabled:
            self.__car = None
            return

        w = float(self.__w)
        on_road = self.__turkeys_on_road()

        if self.__car is None:
            self.__next_car -= dt
            if self.__next_car <= 0.0 and on_road:
                # Favor dramatic face-to-face standoffs (headlights arriving from the side
                # the lead Tom is walking TOWARD!) with occasional rear approaches for variety.
                toms = [t for t in on_road if t['kind'] == 'tom']
                if toms and random.random() < 0.78:
                    side = int(toms[0]['dir'])
                else:
                    side = -self.__last_car_side
                self.__last_car_side = side

                s, car_len, wheel_y = self.__car_geometry(side)
                travel_dir = -side
                start_front = (-9.0 * s) if travel_dir > 0 else (w + 9.0 * s)

                # Pull generously onto screen so hood, glowing cab, wheels, and often
                # the entire vehicle + glowing red brake lights are cleanly visible!
                ideal_inset = min(w * 0.34, 19.0 * s)
                safe_gap = 7.5 * s
                # Only guard against turkeys actually near the car's own lane!
                same_lane_tks = [t for t in on_road if abs(t['y'] - wheel_y) < 3.4 * s]
                if travel_dir > 0:
                    stop_front = ideal_inset
                    for t in same_lane_tks:
                        if t['x'] > 0.0:
                            stop_front = min(stop_front, t['x'] - safe_gap)
                    stop_front = max(9.5 * s, stop_front)
                else:
                    stop_front = w - ideal_inset
                    for t in same_lane_tks:
                        if t['x'] < w:
                            stop_front = max(stop_front, t['x'] + safe_gap)
                    stop_front = min(w - 9.5 * s, stop_front)

                self.__car = {
                    'side': side,         # -1 = left edge driving right; +1 = right edge driving left
                    'dir': travel_dir,
                    'kind': random.choice(['pickup', 'wagon']),
                    'color': np.array(random.choice(self._VEHICLE_COLORS), dtype=np.float64),
                    'phase': 'approach',  # approach -> yield -> pass -> taillight
                    't': 0.0,
                    'start_front': start_front,
                    'stop_front': stop_front,
                    'front_x': start_front,
                    'wheel_y': wheel_y,
                    'car_len': car_len,
                    'speed': 0.0,
                    'wheel_rot': 0.0,
                    'intensity': 0.0,
                    'reach': 0.0,
                    'pitch': 0.0,
                    'braking': False,
                    'clear_timer': 0.0,
                    'tail_alpha': 0.0,
                    'gust_kicked': False,
                }
            return

        car = self.__car
        car['t'] += dt
        phase = car['phase']
        travel_dir = int(car['dir'])
        prev_front = car['front_x']

        if phase == 'approach':
            dur = 2.0
            u = min(1.0, car['t'] / dur)
            # Smooth ease-out deceleration into a polite stop
            ease_out = 1.0 - (1.0 - u) ** 2.6
            car['front_x'] = car['start_front'] + (car['stop_front'] - car['start_front']) * ease_out
            car['intensity'] = _smoothstep(0.0, 0.65, u)
            car['reach'] = 0.42 + 0.46 * _smoothstep(0.0, 1.0, u)
            car['braking'] = (u > 0.42)
            # Subtle front suspension brake-dive as it comes to a stop
            car['pitch'] = 0.85 * math.sin(min(1.0, max(0.0, (u - 0.50) / 0.50)) * math.pi)
            if u >= 1.0:
                car['front_x'] = car['stop_front']
                car['phase'] = 'yield'
                car['t'] = 0.0
                car['clear_timer'] = 0.0
                car['braking'] = True
        elif phase == 'yield':
            car['intensity'] = 0.96 + 0.04 * math.sin(self.__time * 22.0)
            car['reach'] = 0.88
            car['pitch'] *= math.exp(-dt * 4.5)
            car['braking'] = True
            # Check if any turkey is still ahead on the road (or directly in front of bumper)
            if not on_road:
                car['clear_timer'] += dt
                if car['clear_timer'] >= 0.75:
                    car['phase'] = 'pass'
                    car['t'] = 0.0
                    car['speed'] = 0.0
                    car['braking'] = False
            else:
                car['clear_timer'] = 0.0
        elif phase == 'pass':
            # Smoothly accelerate and drive cleanly across the entire screen!
            car['braking'] = False
            max_spd = max(24.0, 44.0 * (w / 64.0))
            accel = max_spd * 1.15
            car['speed'] = min(max_spd, car['speed'] + accel * dt)
            car['front_x'] += travel_dir * car['speed'] * dt
            car['intensity'] = 1.0
            car['reach'] = 0.86
            car['pitch'] = -0.35 * math.exp(-car['t'] * 2.2)

            # Slipstream kicks up fallen oak leaves behind the vehicle as it crosses center!
            rear_x = car['front_x'] - travel_dir * car['car_len']
            passed_mid = (travel_dir > 0 and rear_x > w * 0.35) or (travel_dir < 0 and rear_x < w * 0.65)
            if not car['gust_kicked'] and passed_mid:
                car['gust_kicked'] = True
                for _ in range(4 if self.__w >= 48 else 2):
                    self.__spawn_leaf(
                        x=max(2.0, min(w - 2.0, rear_x + random.uniform(-4.0, 4.0))),
                        y=car['wheel_y'] - random.uniform(0.5, 2.5),
                        vx_boost=travel_dir * random.uniform(4.5, 8.5),
                    )
                    if self.__leaves:
                        self.__leaves[-1]['vy'] = random.uniform(-3.4, -1.2)

            exited = (travel_dir > 0 and rear_x > w + 2.0) or (travel_dir < 0 and rear_x < -2.0)
            if exited:
                car['phase'] = 'taillight'
                car['t'] = 0.0
                car['intensity'] = 0.0
                car['tail_alpha'] = 1.0
        else:
            car['intensity'] = 0.0
            car['braking'] = False
            car['tail_alpha'] = max(0.0, 1.0 - car['t'] / 1.4)
            if car['tail_alpha'] <= 0.01:
                self.__car = None
                self.__next_car = random.uniform(9.5, 15.0)

        # Advance wheel rotation in lockstep with actual road distance traveled
        if self.__car is not None:
            dx_car = self.__car['front_x'] - prev_front
            wheel_r = max(0.7, 1.35 * max(0.50, self.__scale))
            self.__car['wheel_rot'] += dx_car / wheel_r

    def __headlight_origin(self) -> tuple[float, float, int]:
        """Exact screen-space origin (ox, oy, light_dir) locked to the vehicle's headlamps."""
        car = self.__car
        assert car is not None
        s = max(0.50, self.__scale)
        light_dir = int(car['dir'])
        ox = float(car['front_x'])
        oy = float(car['wheel_y']) - 2.4 * s + float(car['pitch']) * 0.65 * s
        return ox, oy, light_dir

    def __headlight_at_point(self, x: float, y: float) -> tuple[float, int]:
        """Return (illumination 0..1.35, light_dir +1 if light travels right, -1 if left)."""
        car = self.__car
        if car is None or car['intensity'] <= 0.01:
            return 0.0, 1
        w = float(self.__w)
        ox, oy, light_dir = self.__headlight_origin()

        dx = (x - ox) * light_dir
        if dx < -1.0:
            return 0.0, light_dir
        max_len = w * (car['reach'] + 0.12)
        if dx > max_len:
            return 0.0, light_dir
        dy = abs(y - oy)
        half_cone = 1.9 * self.__scale + max(0.0, dx) * 0.25
        if dy > half_cone * 1.45:
            return 0.0, light_dir

        axial = max(0.0, 1.0 - max(0.0, dx) / max(1.0, max_len)) ** 0.70
        radial = math.exp(-((dy / max(0.9, half_cone)) ** 2.2))
        return float(car['intensity'] * axial * radial * 1.30), light_dir

    # ------------------------------------------------------------------
    # TURKEY BEHAVIOR UPDATE
    # ------------------------------------------------------------------

    def __emit_gobble_breath(self, tk: dict[str, Any]):
        """Emit a crisp frosty November breath puff + feather shiver right from the Tom's beak!"""
        s = self.__turkey_pixel_scale(tk)
        d = float(tk['dir'])
        fan = tk['fan']
        body_y = tk['y'] - (4.65 * s + 0.50 * fan * s)
        body_rx = 3.40 * s * (1.0 + 0.05 * fan)
        body_ry = 2.25 * s * (1.0 + 0.10 * fan)
        neck_base_x = tk['x'] + d * (body_rx * 0.78)
        neck_base_y = body_y - body_ry * 0.38
        head_x = neck_base_x + d * (1.85 * s - 0.35 * fan * s)
        head_y = neck_base_y - (2.95 * s - 0.15 * fan * s)
        beak_x = head_x + d * 1.4
        beak_y = head_y - 0.1
        tk['gobble_shiver'] = 0.45
        for i in range(3):
            self.__breath_puffs.append({
                'x': beak_x + d * (i * 0.6),
                'y': beak_y - i * 0.35,
                'vx': d * random.uniform(2.5, 4.0),
                'vy': random.uniform(-1.9, -1.0),
                'age': 0.0,
                'life': random.uniform(1.05, 1.60),
                'r': 0.65 + i * 0.22,
            })

    def __update_turkeys(self, dt: float):
        w = float(self.__w)
        alive: list[dict[str, Any]] = []
        active_crossers = 0

        for tk in self.__turkeys:
            st = tk['state']
            d = float(tk['dir'])
            tk['gobble_shiver'] = max(0.0, tk['gobble_shiver'] - dt)
            hl_val, _ = self.__headlight_at_point(tk['x'], tk['y'] - 3.0 * self.__scale)

            # Roosting turkey perched high on bare oak bough
            if st == 'roost':
                tk['state_timer'] -= dt
                tk['fan'] += (0.04 - tk['fan']) * min(1.0, dt * 3.0)
                tk['head_tilt'] = math.sin(self.__time * 0.9 + tk['irid_phase']) * 0.45
                if tk['state_timer'] <= 0.0:
                    tk['state'] = 'fly_down'
                    tk['fly_t'] = 0.0
                    tk['fly_dur'] = 1.15
                    tk['fly_p0'] = (tk['x'], tk['y'])
                    land_x = min(w * 0.45, max(w * 0.24, self.__roost_x + w * 0.16))
                    land_y = float(self.__lane_top) + max(2.0, (self.__lane_bot - self.__lane_top) * 0.48)
                    tk['fly_p1'] = (land_x, land_y)
                    tk['dir'] = 1
                    self.__roost_occupied = False
                    self.__next_roost_time = self.__time + random.uniform(20.0, 32.0)
                alive.append(tk)
                continue

            if st == 'fly_up':
                tk['fly_t'] += dt / tk['fly_dur']
                tk['wing_phase'] += dt * 26.0
                u = min(1.0, tk['fly_t'])
                p0x, p0y = tk['fly_p0']
                p1x, p1y = tk['fly_p1']
                arc = math.sin(u * math.pi) * (3.2 * self.__scale)
                tk['x'] = p0x + (p1x - p0x) * _smoothstep(0.0, 1.0, u)
                tk['y'] = p0y + (p1y - p0y) * (u ** 0.78) - arc
                tk['fan'] += (0.28 - tk['fan']) * min(1.0, dt * 6.0)
                if u >= 1.0:
                    tk['x'], tk['y'] = p1x, p1y
                    tk['state'] = 'roost'
                    tk['state_timer'] = random.uniform(14.0, 22.0)
                    tk['dir'] = 1
                    for _ in range(2):
                        self.__spawn_leaf(x=p1x + random.uniform(-2.0, 2.0), y=p1y - 1.0)
                alive.append(tk)
                continue

            if st == 'fly_down':
                tk['fly_t'] += dt / tk['fly_dur']
                tk['wing_phase'] += dt * 20.0
                u = min(1.0, tk['fly_t'])
                p0x, p0y = tk['fly_p0']
                p1x, p1y = tk['fly_p1']
                arc = math.sin(u * math.pi) * (1.8 * self.__scale)
                tk['x'] = p0x + (p1x - p0x) * u
                tk['y'] = p0y + (p1y - p0y) * (u ** 1.35) - arc
                tk['fan'] += (0.35 - tk['fan']) * min(1.0, dt * 5.0)
                if u >= 1.0:
                    tk['x'], tk['y'] = p1x, p1y
                    tk['state'] = 'walk'
                    tk['target_fan'] = 0.08
                alive.append(tk)
                continue

            # Dry-stone wall hop-up / trot along wall / flutter down!
            if st == 'wall_hop_up':
                tk['fly_t'] += dt / tk['fly_dur']
                tk['wing_phase'] += dt * 22.0
                u = min(1.0, tk['fly_t'])
                p0x, p0y = tk['fly_p0']
                p1x, p1y = tk['fly_p1']
                tk['x'] = p0x + (p1x - p0x) * u
                tk['y'] = p0y + (p1y - p0y) * u - math.sin(u * math.pi) * (2.2 * self.__scale)
                if u >= 1.0:
                    tk['x'], tk['y'] = p1x, p1y
                    tk['state'] = 'wall_walk'
                    tk['state_timer'] = random.uniform(2.0, 3.2)
                alive.append(tk)
                continue

            if st == 'wall_walk':
                tk['state_timer'] -= dt
                dx = d * (tk['base_speed'] * 0.72) * dt
                tk['x'] += dx
                self.__advance_stride(tk, dx)
                near_edge = (d > 0 and tk['x'] >= self.__wall_gap_r - 3) or (d < 0 and tk['x'] <= self.__wall_gap_l + 3)
                if tk['state_timer'] <= 0.0 or near_edge:
                    tk['state'] = 'wall_hop_down'
                    tk['fly_t'] = 0.0
                    tk['fly_dur'] = 0.65
                    tk['fly_p0'] = (tk['x'], tk['y'])
                    tk['fly_p1'] = (tk['x'] + d * 4.0 * self.__scale, tk['home_y'])
                alive.append(tk)
                continue

            if st == 'wall_hop_down':
                tk['fly_t'] += dt / tk['fly_dur']
                tk['wing_phase'] += dt * 18.0
                u = min(1.0, tk['fly_t'])
                p0x, p0y = tk['fly_p0']
                p1x, p1y = tk['fly_p1']
                tk['x'] = p0x + (p1x - p0x) * u
                tk['y'] = p0y + (p1y - p0y) * (u ** 1.3) - math.sin(u * math.pi) * (1.2 * self.__scale)
                if u >= 1.0:
                    tk['x'], tk['y'] = p1x, p1y
                    tk['state'] = 'walk'
                alive.append(tk)
                continue

            active_crossers += 1

            # Trigger flight up onto the bare oak roost limb when passing below it!
            if (
                tk['will_roost']
                and not tk['roost_triggered']
                and not self.__roost_occupied
                and abs(tk['x'] - (self.__roost_x + w * 0.05)) < 4.0
            ):
                tk['roost_triggered'] = True
                tk['state'] = 'fly_up'
                tk['fly_t'] = 0.0
                tk['fly_dur'] = 1.20
                tk['fly_p0'] = (tk['x'], tk['y'])
                tk['fly_p1'] = (self.__roost_x, self.__roost_y)
                tk['dir'] = -1 if self.__roost_x < tk['x'] else 1
                self.__roost_occupied = True
                for _ in range(2):
                    self.__spawn_leaf(x=tk['x'], y=tk['y'] - 3.0)
                alive.append(tk)
                continue

            # Trigger hop up onto the New England stone wall for a quick patrol!
            if (
                tk['will_wall_walk']
                and not tk['wall_triggered']
                and (self.__wall_gap_l + 6 <= tk['x'] <= self.__wall_gap_r - 12)
                and hl_val < 0.25
            ):
                tk['wall_triggered'] = True
                tk['state'] = 'wall_hop_up'
                tk['fly_t'] = 0.0
                tk['fly_dur'] = 0.60
                tk['fly_p0'] = (tk['x'], tk['y'])
                tk['fly_p1'] = (tk['x'] + d * 2.5 * self.__scale, float(self.__wall_top))
                alive.append(tk)
                continue

            # Tom Strut / Tail-Fan Display logic!
            if tk['kind'] == 'tom':
                in_beam = hl_val > 0.22 and (w * 0.14 <= tk['x'] <= w * 0.86)
                if st == 'walk':
                    hit_spot = (
                        tk['will_strut']
                        and not tk['has_strutted']
                        and ((d > 0 and tk['x'] >= tk['strut_x']) or (d < 0 and tk['x'] <= tk['strut_x']))
                    )
                    if in_beam or hit_spot:
                        tk['state'] = 'strut'
                        tk['has_strutted'] = True
                        tk['state_timer'] = random.uniform(3.2, 4.8) if not in_beam else random.uniform(4.0, 5.5)
                        tk['target_fan'] = 1.0
                        tk['gobble_cooldown'] = 0.65
                elif st == 'strut':
                    tk['target_fan'] = 1.0
                    tk['state_timer'] -= dt
                    tk['gobble_cooldown'] -= dt
                    strut_spd = tk['base_speed'] * 0.18
                    dx = d * strut_spd * dt
                    tk['x'] += dx
                    self.__advance_stride(tk, dx)
                    if tk['gobble_cooldown'] <= 0.0:
                        self.__emit_gobble_breath(tk)
                        tk['gobble_cooldown'] = random.uniform(1.6, 2.5)
                    if tk['state_timer'] <= 0.0:
                        tk['state'] = 'walk'
                        tk['target_fan'] = 0.34

            # Hen / Poult foraging peck & straggler sprint logic!
            if tk['kind'] in ('hen', 'poult'):
                if st == 'walk':
                    tk['next_peck'] -= dt
                    in_middle = w * 0.14 <= tk['x'] <= w * 0.86
                    if tk['next_peck'] <= 0.0 and in_middle and hl_val < 0.45:
                        tk['state'] = 'peck'
                        tk['state_timer'] = random.uniform(1.2, 2.1)
                        tk['peck_phase'] = 0.0
                        tk['next_peck'] = random.uniform(4.5, 8.5)
                    elif tk['is_straggler'] and not tk['sprint_triggered'] and in_middle:
                        furthest = max(
                            (
                                (o['x'] - tk['x']) * d
                                for o in self.__turkeys
                                if o is not tk and o['dir'] == tk['dir'] and o['state'] not in ('roost', 'fly_up')
                            ),
                            default=0.0,
                        )
                        if furthest > w * 0.24:
                            tk['state'] = 'sprint'
                            tk['sprint_triggered'] = True
                            tk['state_timer'] = random.uniform(1.4, 2.2)
                elif st == 'peck':
                    tk['state_timer'] -= dt
                    tk['peck_phase'] += dt * 8.5
                    if tk['state_timer'] > 0.3:
                        tk['peck_amount'] = min(1.0, tk['peck_amount'] + dt * 6.0)
                    else:
                        tk['peck_amount'] = max(0.0, tk['peck_amount'] - dt * 6.0)
                    if tk['state_timer'] <= 0.0:
                        tk['peck_amount'] = 0.0
                        tk['state'] = 'walk'
                elif st == 'sprint':
                    tk['state_timer'] -= dt
                    sprint_spd = tk['base_speed'] * 2.25
                    dx = d * sprint_spd * dt
                    tk['x'] += dx
                    self.__advance_stride(tk, dx)
                    tk['target_fan'] = 0.03
                    if tk['state_timer'] <= 0.0:
                        tk['state'] = 'walk'
                        tk['target_fan'] = 0.08

            if tk['state'] == 'walk':
                tk['peck_amount'] = max(0.0, tk['peck_amount'] - dt * 7.0)
                spd = tk['base_speed'] * (0.92 if hl_val > 0.35 and tk['kind'] == 'tom' else 1.0)
                dx = d * spd * dt
                tk['x'] += dx
                self.__advance_stride(tk, dx)
                # Polite wildlife realism: if a stopped car sits ahead in the same lane,
                # veer smoothly into the adjacent clear lane to walk right past its bumper!
                car = self.__car
                if car is not None and car['phase'] in ('approach', 'yield'):
                    approaching_bumper = (
                        (d > 0 and car['side'] > 0 and tk['x'] > car['front_x'] - 16.0 * self.__scale)
                        or (d < 0 and car['side'] < 0 and tk['x'] < car['front_x'] + 16.0 * self.__scale)
                    )
                    if approaching_bumper and abs(tk['y'] - car['wheel_y']) < 2.2 * self.__scale:
                        dodge_y = (
                            float(self.__lane_bot) - 1.0 * self.__scale
                            if car['side'] > 0
                            else float(self.__lane_top) + 2.2 * self.__scale
                        )
                        tk['y'] += (dodge_y - tk['y']) * min(1.0, dt * 2.6)
                if tk['kind'] == 'tom':
                    tk['target_fan'] = 0.34 + 0.06 * math.sin(self.__time * 1.3 + tk['irid_phase'])

            fan_rate = 2.8 if tk['target_fan'] > tk['fan'] else 2.0
            tk['fan'] += (tk['target_fan'] - tk['fan']) * min(1.0, dt * fan_rate)

            margin = max(14.0, 18.0 * self.__scale)
            if (d > 0 and tk['x'] < w + margin) or (d < 0 and tk['x'] > -margin):
                alive.append(tk)

        self.__turkeys = alive

        # Wait to spawn the next rafter until any passing car has cleared the road!
        car_passing = self.__car is not None and self.__car['phase'] == 'pass'
        if active_crossers == 0 and not car_passing:
            self.__rafter_cooldown -= dt
            if self.__rafter_cooldown <= 0.0:
                self.__spawn_rafter(initial=False)
                self.__rafter_cooldown = random.uniform(2.4, 4.4) / self.__flock_frequency
        elif active_crossers > 0:
            self.__rafter_cooldown = random.uniform(2.2, 4.0) / self.__flock_frequency

    # ------------------------------------------------------------------
    # RENDER PASSES
    # ------------------------------------------------------------------

    def __render_sky_and_moon(
        self,
        zenith: np.ndarray,
        mid: np.ndarray,
        horizon: np.ndarray,
        star_vis: float,
        moon_vis: float,
    ):
        sky_rows = self.__sky_rows
        t = self.__sky_t
        low = np.clip(t * 2.0, 0.0, 1.0)
        high = np.clip((t - 0.5) * 2.0, 0.0, 1.0)
        top_half = zenith * (1.0 - low[:, :, np.newaxis]) + mid * low[:, :, np.newaxis]
        bot_half = mid * (1.0 - high[:, :, np.newaxis]) + horizon * high[:, :, np.newaxis]
        sky = np.where(t[:, :, np.newaxis] < 0.5, top_half, bot_half)

        # Warm glowing twilight band right above the wooded ridge
        ridge_line_t = self.__wall_top / max(1.0, float(sky_rows))
        h_glow = np.exp(-((t - ridge_line_t * 0.85) / 0.24) ** 2) * 0.22
        sky += horizon * h_glow[:, :, np.newaxis]
        self.__canvas[:sky_rows, :, :] = sky

        # Twinkling autumn stars
        if star_vis > 0.04:
            now = self.__time
            for st in self.__stars:
                sy, sx = st['y'], st['x']
                if sy < sky_rows:
                    tw = 0.60 + 0.40 * math.sin(now * st['speed'] + st['phase'])
                    md2 = (sx - self.__moon_x) ** 2 + (sy - self.__moon_y) ** 2
                    if md2 < (self.__moon_radius + 2.2) ** 2:
                        continue
                    b = st['base_b'] * tw * star_vis
                    self.__canvas[sy, sx] += st['color'] * b

        # Luminous November Beaver Moon + soft atmospheric corona
        if moon_vis > 0.05:
            dx = self.__sky_x - self.__moon_x
            dy = self.__sky_y - self.__moon_y
            dist = np.sqrt(dx * dx + dy * dy)
            r = self.__moon_radius

            halo = np.exp(-(dist * dist) / max(12.0, (r * 3.6) ** 2)) * 0.30 * moon_vis
            halo_col = np.array([235.0, 214.0, 178.0], dtype=np.float64)
            self.__canvas[:sky_rows, :, :] += halo_col * halo[:, :, np.newaxis]

            disc = np.clip((r + 0.55 - dist) / 1.0, 0.0, 1.0) * moon_vis
            if np.any(disc > 0.01):
                mare = 0.90 + 0.10 * np.sin(dx * 1.15 + dy * 0.85) * np.cos(dy * 1.3 - 0.4)
                moon_col = np.array([252.0, 236.0, 198.0], dtype=np.float64) * mare[:, :, np.newaxis]
                a = disc[:, :, np.newaxis]
                self.__canvas[:sky_rows, :, :] = (
                    self.__canvas[:sky_rows, :, :] * (1.0 - a) + moon_col * a
                )

    def __render_clouds(self, horizon: np.ndarray, moon_vis: float):
        sky_rows = self.__sky_rows
        now = self.__time
        nx = self.__sky_x / max(1.0, float(self.__w))
        ny = self.__sky_y / max(1.0, float(sky_rows))

        w1 = np.sin(nx * 5.2 - now * 0.055 + np.sin(ny * 4.0) * 0.8)
        w2 = np.cos(nx * 9.6 - now * 0.085 + ny * 5.5)
        band = np.exp(-((ny - 0.34) / 0.24) ** 2)
        cloud = np.clip((w1 * 0.55 + w2 * 0.45 - 0.12) * 1.1, 0.0, 1.0) * band * 0.26

        md2 = (self.__sky_x - self.__moon_x) ** 2 + (self.__sky_y - self.__moon_y) ** 2
        m_lit = np.exp(-md2 / max(24.0, (self.__w * 0.22) ** 2)) * moon_vis
        c_warm = horizon * 0.52 + np.array([42.0, 34.0, 48.0])
        c_silver = np.array([185.0, 190.0, 210.0])
        c_col = c_warm * (1.0 - m_lit[:, :, np.newaxis]) + c_silver * m_lit[:, :, np.newaxis]
        a = cloud[:, :, np.newaxis]
        self.__canvas[:sky_rows, :, :] = (
            self.__canvas[:sky_rows, :, :] * (1.0 - a) + c_col * a
        )

    def __render_ridge_farmhouse_and_smoke(
        self, horizon: np.ndarray, moon_vis: float, hearth_vis: float
    ):
        ridge_col = horizon * 0.17 + np.array([13.0, 14.0, 26.0])
        self.__canvas[self.__ridge_mask] = ridge_col

        house_col = ridge_col * 0.55 + np.array([4.0, 4.0, 8.0])
        self.__canvas[self.__house_mask] = house_col

        now = self.__time
        for win in self.__house_windows:
            flicker = 0.86 + 0.14 * math.sin(now * win['speed'] + win['phase'])
            wcol = win['col'] * flicker * hearth_vis
            wx, wy = win['x'], win['y']
            self.__canvas[wy, wx] = wcol
            for ox, oy in ((-1, 0), (1, 0), (0, -1)):
                nx, ny = wx + ox, wy + oy
                if 0 <= nx < self.__w and 0 <= ny < self.__wall_top:
                    self.__canvas[ny, nx] += wcol * 0.15

        # Delicate curling chimney woodsmoke (clearly readable against the dusk sky!)
        smoke_col = np.array([168.0, 162.0, 178.0]) * (0.58 + 0.34 * moon_vis) + horizon * 0.20
        for sm in self.__smoke:
            frac = sm['age'] / sm['life']
            alpha = math.sin(frac * math.pi) * (1.0 - frac * 0.38) * 0.52
            if alpha > 0.02:
                self.__blend_subpixel(sm['x'], sm['y'], smoke_col, alpha)

    def __render_valley_mist(self, horizon: np.ndarray, moon_vis: float):
        y0 = max(0, self.__wall_top - max(2, int(round(self.__h * 0.11))))
        y1 = self.__wall_top
        if y1 <= y0:
            return
        now = self.__time
        mx = self.__gx[y0:y1, :] / max(1.0, float(self.__w))
        my = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float64)[:, np.newaxis]
        wave = 0.55 + 0.45 * np.sin(mx * 7.5 - now * 0.18 + np.sin(mx * 13.0) * 0.5)
        mist_a = (my ** 1.3) * wave * (0.19 + 0.12 * moon_vis)
        mist_col = np.array([112.0, 128.0, 154.0]) * (0.65 + 0.35 * moon_vis) + horizon * 0.24
        a = mist_a[:, :, np.newaxis]
        self.__canvas[y0:y1, :, :] = self.__canvas[y0:y1, :, :] * (1.0 - a) + mist_col * a

    def __render_stone_wall(self, horizon: np.ndarray, moon_vis: float):
        base_stone = np.array([46.0, 48.0, 62.0]) + horizon * 0.11
        top_rim = np.array([116.0, 124.0, 144.0]) * (0.45 + 0.45 * moon_vis) + horizon * 0.16

        ys, xs = np.where(self.__wall_mask)
        for py, px in zip(ys.tolist(), xs.tolist()):
            sh = self.__wall_shade[py, px]
            col = base_stone * sh
            if self.__wall_top_edge[py, px]:
                col = col * 0.60 + top_rim * 0.40
            hl, _ = self.__headlight_at_point(float(px), float(py))
            if hl > 0.02:
                col = col + np.array([220.0, 170.0, 96.0]) * (hl * 0.34 * sh)
            self.__canvas[py, px] = col

    def __render_lane_and_headlights(self, horizon: np.ndarray, moon_vis: float):
        lane_top = self.__lane_top
        lane_bot = self.__lane_bot
        w = self.__w

        lane_h = max(1, lane_bot - lane_top)
        v = np.linspace(0.0, 1.0, lane_h, dtype=np.float64)[:, np.newaxis]
        asphalt_far = np.array([22.0, 24.0, 36.0]) + horizon * 0.07
        asphalt_near = np.array([15.0, 17.0, 26.0]) + horizon * 0.04
        lane = asphalt_far * (1.0 - v[:, :, np.newaxis]) + asphalt_near * v[:, :, np.newaxis]

        grain = self.__road_grain[lane_top:lane_bot, :, np.newaxis]
        lane = lane * (1.0 + grain)
        moon_sheen = np.exp(-((self.__gx[lane_top:lane_bot, :] - self.__moon_x) / max(6.0, w * 0.18)) ** 2)
        lane += np.array([46.0, 56.0, 74.0]) * (moon_sheen * 0.28 * moon_vis)[:, :, np.newaxis]

        lane[0, :, :] = lane[0, :, :] * 0.72 + np.array([34.0, 32.0, 30.0]) * 0.28
        self.__canvas[lane_top:lane_bot, :, :] = lane

        dash_col = np.array([86.0, 68.0, 38.0]) + horizon * 0.08
        self.__canvas[self.__center_dash_mask] = dash_col

        car = self.__car
        if car is None:
            return

        if car['intensity'] > 0.01:
            ox, oy, light_dir = self.__headlight_origin()

            dx = (self.__gx - ox) * light_dir
            max_len = float(w) * (car['reach'] + 0.14)
            in_front = (dx >= -0.5) & (dx <= max_len)
            dx_pos = np.maximum(0.0, dx)
            half_cone = 1.9 * self.__scale + dx_pos * 0.25
            dy = np.abs(self.__gy - oy)

            axial = np.where(in_front, np.maximum(0.0, 1.0 - dx_pos / max(1.0, max_len)) ** 0.74, 0.0)
            radial = np.exp(-((dy / np.maximum(0.8, half_cone)) ** 2.2))
            beam = axial * radial * car['intensity']

            on_lane = (self.__gy >= lane_top) & (self.__gy < lane_bot)
            air_haze = (self.__gy >= max(0, lane_top - int(round(6 * self.__scale)))) & (self.__gy < lane_top)

            beam_warm = np.array([255.0, 212.0, 134.0], dtype=np.float64)
            haze_warm = np.array([245.0, 198.0, 126.0], dtype=np.float64)

            self.__canvas += beam_warm * (beam * np.where(on_lane, 0.54, 0.0))[:, :, np.newaxis]
            self.__canvas += haze_warm * (beam * np.where(air_haze, 0.16, 0.0))[:, :, np.newaxis]

            dash_boost = beam * self.__center_dash_mask * 0.55
            self.__canvas += np.array([255.0, 210.0, 95.0]) * dash_boost[:, :, np.newaxis]

        # Soft ruby brake-light glow behind the stopped/braking car, or receding taillight fade!
        if car['phase'] in ('approach', 'yield', 'pass'):
            rear_x = float(car['front_x']) - float(car['dir']) * float(car['car_len'])
            rear_y = float(car['wheel_y']) - 2.3 * max(0.50, self.__scale)
            brake_strength = 0.52 if car['braking'] else 0.18
            # Spill soft red light mostly behind the rear bumper onto the asphalt
            dx_b = (self.__gx - rear_x) * (-float(car['dir']))
            in_rear = dx_b >= -1.0
            d2 = (np.maximum(0.0, dx_b) / max(2.2, 4.8 * self.__scale)) ** 2 + (
                (self.__gy - rear_y) / max(1.5, 2.8 * self.__scale)
            ) ** 2
            red_glow = np.where(in_rear, np.exp(-d2) * brake_strength, 0.0)
            on_road = (self.__gy >= max(0, lane_top - 2)) & (self.__gy < lane_bot)
            self.__canvas += np.array([245.0, 34.0, 28.0]) * (red_glow * on_road)[:, :, np.newaxis]

        if car['tail_alpha'] > 0.01:
            tx = (w - 1.0) if car['side'] < 0 else 0.0
            ty = float(car['wheel_y']) - 1.5 * max(0.50, self.__scale)
            d2 = ((self.__gx - tx) / max(3.5, w * 0.14)) ** 2 + ((self.__gy - ty) / max(2.0, (lane_bot - lane_top) * 0.50)) ** 2
            glow = np.exp(-d2) * car['tail_alpha'] * 0.62
            on_road_or_air = (self.__gy >= max(0, lane_top - 3)) & (self.__gy < lane_bot)
            self.__canvas += np.array([240.0, 38.0, 32.0]) * (glow * on_road_or_air)[:, :, np.newaxis]

    def __render_trees_and_canopy(self, horizon: np.ndarray, moon_vis: float):
        oak_col = np.array([15.0, 14.0, 22.0]) + horizon * 0.04
        birch_col = np.array([132.0, 134.0, 146.0]) * (0.58 + 0.32 * moon_vis) + horizon * 0.14

        ys, xs = np.where(self.__tree_mask)
        for py, px in zip(ys.tolist(), xs.tolist()):
            if self.__tree_birch[py, px]:
                col = birch_col * 0.45 if (py * 3 + px) % 5 == 0 else birch_col
            else:
                col = oak_col
            hl, _ = self.__headlight_at_point(float(px), float(py))
            if hl > 0.04:
                col = col + np.array([165.0, 122.0, 68.0]) * (hl * 0.35)
            self.__canvas[py, px] = col

        now = self.__time
        gust_amp = 0.25 + min(0.85, self.__wind_gust * 0.18)
        for lf in self.__canopy_leaves:
            rx = lf['x'] + math.sin(now * lf['rustle'] + lf['phase']) * gust_amp
            ry = lf['y'] + math.cos(now * lf['rustle'] * 0.8 + lf['phase']) * gust_amp * 0.5
            col = lf['col'] * (0.64 + 0.25 * moon_vis) + horizon * 0.12
            self.__blend_subpixel(rx, ry, col, 0.88)

    # ------------------------------------------------------------------
    # ARTICULATED WILD TURKEY PIXEL-ART RENDERER
    # ------------------------------------------------------------------

    _STANCE_FRAC = 0.56

    def __turkey_pixel_scale(self, tk: dict[str, Any]) -> float:
        if tk['state'] in ('roost', 'fly_up', 'fly_down'):
            depth_mul = 0.82
        elif tk['state'] in ('wall_walk', 'wall_hop_up', 'wall_hop_down'):
            depth_mul = 0.84
        else:
            lane_span = max(1.0, float(self.__lane_bot - self.__lane_top))
            depth_t = max(0.0, min(1.0, (tk['y'] - self.__lane_top) / lane_span))
            depth_mul = 0.88 + 0.16 * depth_t
        base = max(0.54, self.__scale)
        return base * tk['size'] * depth_mul

    def __turkey_leg_amp(self, tk: dict[str, Any]) -> float:
        s = self.__turkey_pixel_scale(tk)
        if tk['state'] == 'sprint':
            return 1.95 * s
        if tk['state'] == 'strut':
            return 1.15 * s
        return 1.65 * s

    def __advance_stride(self, tk: dict[str, Any], dx: float):
        """Advance stride phase in exact lockstep with ground distance traveled
        so planted feet stay pinned to the asphalt without slipping or moonwalking."""
        leg_amp = max(0.4, self.__turkey_leg_amp(tk))
        tk['stride'] += (math.pi * self._STANCE_FRAC / leg_amp) * abs(dx)

    def __render_turkeys_vehicle_and_shadows(self, horizon: np.ndarray, moon_vis: float):
        ordered = sorted(
            self.__turkeys,
            key=lambda t: (-10.0 if t['state'] == 'roost' else t['y']),
        )

        # Pass A: Ground contact shadows + dramatic elongated headlight shadows
        for tk in ordered:
            if tk['state'] in ('roost', 'fly_up', 'fly_down', 'wall_walk', 'wall_hop_up', 'wall_hop_down'):
                continue
            s = self.__turkey_pixel_scale(tk)
            cx = tk['x']
            fy = tk['y']
            sh_rx = 3.2 * s
            for ix in range(max(0, int(math.floor(cx - sh_rx - 1))), min(self.__w, int(math.ceil(cx + sh_rx + 2)))):
                iy = int(round(fy))
                if self.__lane_top <= iy < self.__lane_bot:
                    d = abs(ix - cx) / max(0.8, sh_rx)
                    if d < 1.0:
                        self.__canvas[iy, ix] *= (1.0 - (1.0 - d * d) * 0.48)

            hl, ldir = self.__headlight_at_point(cx, fy - 2.5 * s)
            if hl > 0.16:
                sh_len = (5.5 + 4.8 * tk['fan']) * s
                sh_alpha = min(0.64, hl * 0.58)
                for step in range(1, int(math.ceil(sh_len)) + 1):
                    f = step / max(1.0, sh_len)
                    ix = int(round(cx + ldir * (step + 1.0)))
                    iy = int(round(fy + 0.16 * step))
                    if 0 <= ix < self.__w and self.__lane_top <= iy < self.__lane_bot:
                        atten = (1.0 - f * 0.72) * sh_alpha
                        self.__canvas[iy, ix] *= (1.0 - atten)
                        if iy - 1 >= self.__lane_top and tk['fan'] > 0.45 and f < 0.65:
                            self.__canvas[iy - 1, ix] *= (1.0 - atten * 0.55)

        # Pass B: Depth-sorted draw of turkeys AND the approaching/yielding/passing vehicle!
        car = self.__car
        car_visible = car is not None and car['phase'] in ('approach', 'yield', 'pass')
        car_drawn = False
        car_depth_y = float(car['wheel_y']) if car_visible and car is not None else 999.0

        for tk in ordered:
            tk_depth = -10.0 if tk['state'] == 'roost' else tk['y']
            if car_visible and not car_drawn and tk_depth > car_depth_y:
                self.__draw_vehicle(horizon, moon_vis)
                car_drawn = True
            self.__draw_turkey(tk, horizon, moon_vis)

        if car_visible and not car_drawn:
            self.__draw_vehicle(horizon, moon_vis)

    def __draw_vehicle(self, horizon: np.ndarray, moon_vis: float):
        """Render a crisp twilight country pickup or station wagon silhouette with
        luminous moonlit hood/roofline, warm glowing cab & driver silhouette, spinning
        wheels, bright headlamps, and glowing ruby brake lights."""
        car = self.__car
        if car is None:
            return

        s = max(0.50, self.__scale)
        d = float(car['dir'])        # +1 moving right, -1 moving left
        front_x = float(car['front_x'])
        wheel_y = float(car['wheel_y'])
        car_len = float(car['car_len'])
        pitch = float(car['pitch']) * 0.65 * s
        is_pickup = (car['kind'] == 'pickup')

        # Rich twilight metallic finish with crisp sky/moonlight specular highlight
        paint = car['color'] * (0.82 + 0.24 * moon_vis) + horizon * 0.12
        paint_dark = paint * 0.56
        roof_rim = paint * 0.45 + np.array([154.0, 166.0, 188.0]) * (0.45 + 0.35 * moon_vis)
        chrome = np.array([186.0, 192.0, 206.0]) * (0.65 + 0.30 * moon_vis)
        glass_warm = np.array([232.0, 170.0, 88.0])
        glass_windshield = np.array([154.0, 178.0, 208.0]) * (0.65 + 0.30 * moon_vis)
        glass_driver = np.array([46.0, 34.0, 36.0])
        wood_trim = np.array([142.0, 84.0, 42.0])
        firewood_bark = np.array([112.0, 68.0, 38.0])
        firewood_split = np.array([194.0, 148.0, 92.0])
        tire_col = np.array([14.0, 15.0, 20.0])
        hub_col = np.array([158.0, 166.0, 182.0])
        headlamp_col = np.array([255.0, 248.0, 212.0]) * max(0.45, car['intensity'])
        taillamp_col = (
            np.array([255.0, 48.0, 36.0]) if car['braking'] else np.array([210.0, 36.0, 28.0])
        )

        # Ground contact shadow underneath the chassis
        rear_x = front_x - d * car_len
        x_min = max(0, int(math.floor(min(front_x, rear_x) - 1.0)))
        x_max = min(self.__w - 1, int(math.ceil(max(front_x, rear_x) + 1.0)))
        sh_y = int(round(wheel_y))
        if 0 <= sh_y < self.__h:
            for px in range(x_min, x_max + 1):
                lx = (front_x - px) * d
                if 0.2 * s <= lx <= car_len - 0.2 * s:
                    self.__canvas[sh_y, px] *= 0.40

        wf_lx = 3.1 * s
        wr_lx = car_len - 3.2 * s
        wheel_r = 1.48 * s
        wheel_cy = 1.25 * s

        y_top = max(0, int(math.floor(wheel_y - 8.2 * s)))
        y_bot = min(self.__h - 1, int(math.ceil(wheel_y + 1.0)))

        for py in range(y_top, y_bot + 1):
            for px in range(x_min, x_max + 1):
                lx = (front_x - px) * d
                if lx < -0.5 * s or lx > car_len + 0.5 * s:
                    continue
                u_len = max(0.0, min(1.0, lx / max(1.0, car_len)))
                local_pitch = pitch * (1.0 - u_len)
                ly = (wheel_y + local_pitch) - py
                if ly < -0.2 * s or ly > 7.8 * s:
                    continue

                # 1. Distinct round dark tires with spinning silver hubcaps
                in_wheel = False
                for w_lx in (wf_lx, wr_lx):
                    wd = math.hypot(lx - w_lx, ly - wheel_cy)
                    if wd <= wheel_r + 0.15:
                        in_wheel = True
                        if wd <= wheel_r * 0.52:
                            ang = math.atan2(ly - wheel_cy, lx - w_lx) - car['wheel_rot'] * d
                            glint = 0.72 + 0.28 * math.cos(ang * 2.0)
                            self.__blend_pixel(px, py, hub_col * glint, 0.98)
                        else:
                            self.__blend_pixel(px, py, tire_col, 0.98)
                        break
                if in_wheel:
                    continue

                nx = lx / s
                ny = ly / s

                # 2. Lower body chassis (hood + doors + rear bed/quarter panels)
                in_lower = (0.3 <= nx <= 15.8) and (1.35 <= ny <= 4.05)
                if nx < 1.0 and ny > 3.35:
                    in_lower = False
                for w_nx in (3.1, 12.8):
                    if math.hypot(nx - w_nx, ny - 1.25) < 1.72:
                        in_lower = False

                if in_lower:
                    shade = 0.72 + 0.34 * ((ny - 1.35) / 2.7)
                    col = paint * shade
                    if ny >= 3.55:
                        # Crisp specular highlight along hood & beltline!
                        col = col * 0.55 + roof_rim * 0.45
                    elif (not is_pickup) and (4.4 <= nx <= 14.6) and (2.15 <= ny <= 3.05):
                        # Classic warm wood-panel estate trim
                        col = col * 0.42 + wood_trim * 0.58
                    elif ny < 1.85:
                        col = paint_dark
                    self.__blend_pixel(px, py, col, 0.98)
                    continue

                # 3. Stacked late-November split firewood peeking above the open pickup bed!
                if is_pickup and (10.8 <= nx <= 15.1) and (4.05 < ny <= 5.25):
                    log_edge = (int(round(nx * 1.4)) + int(round(ny * 2.0))) % 2 == 0
                    lcol = firewood_split if (log_edge and ny > 4.4) else firewood_bark
                    lcol = lcol * (0.72 + 0.24 * moon_vis) + horizon * 0.08
                    self.__blend_pixel(px, py, lcol, 0.95)
                    continue

                # 4. Upper cab / estate greenhouse silhouette
                if is_pickup:
                    front_slope = 4.6 + (ny - 4.0) * 0.46
                    in_cab = (4.0 <= ny <= 7.25) and (front_slope <= nx <= 10.3)
                    if in_cab:
                        if ny >= 6.55:
                            col = roof_rim
                        elif (front_slope <= nx < front_slope + 0.95) and (4.2 <= ny <= 6.35):
                            # Cool sky-glinted sloped windshield!
                            col = glass_windshield
                        elif (front_slope + 0.95 <= nx <= 9.55) and (4.3 <= ny <= 6.35):
                            is_driver = (7.4 <= nx <= 8.6) and (ny <= 5.85)
                            col = glass_driver if is_driver else glass_warm
                        else:
                            col = paint * 0.92
                        self.__blend_pixel(px, py, col, 0.98)
                        continue
                else:
                    front_slope = 4.4 + (ny - 4.0) * 0.48
                    rear_slope = 15.6 - (ny - 4.0) * 0.42
                    in_cab = (4.0 <= ny <= 7.05) and (front_slope <= nx <= rear_slope)
                    if in_cab:
                        if ny >= 6.40:
                            col = roof_rim
                        elif (front_slope <= nx < front_slope + 0.95) and (4.2 <= ny <= 6.20):
                            col = glass_windshield
                        elif (front_slope + 0.95 <= nx <= rear_slope - 0.65) and (4.3 <= ny <= 6.20):
                            is_pillar = (9.1 <= nx <= 9.9) or (12.6 <= nx <= 13.2)
                            is_driver = (7.0 <= nx <= 8.2) and (ny <= 5.75)
                            if is_pillar:
                                col = paint * 0.85
                            elif is_driver:
                                col = glass_driver
                            else:
                                col = glass_warm * (0.96 if nx < 9.5 else 0.74)
                        else:
                            col = paint * 0.92
                        self.__blend_pixel(px, py, col, 0.98)
                        continue

        # Crisp chrome bumpers, glowing halogen headlamp, and ruby brake/taillight!
        head_x = int(round(front_x - d * 0.35 * s))
        head_y = int(round(wheel_y + pitch - 2.85 * s))
        bump_f_x = int(round(front_x + d * 0.25 * s))
        bump_y = int(round(wheel_y + pitch - 1.75 * s))
        tail_x = int(round(front_x - d * (car_len - 0.25 * s)))
        tail_y = int(round(wheel_y - 2.85 * s))
        bump_r_x = int(round(front_x - d * (car_len + 0.2 * s)))
        bump_r_y = int(round(wheel_y - 1.75 * s))

        self.__blend_pixel(bump_f_x, bump_y, chrome, 0.95)
        self.__blend_pixel(bump_r_x, bump_r_y, chrome * 0.86, 0.92)
        if car['intensity'] > 0.05:
            self.__blend_pixel(head_x, head_y, headlamp_col, 1.0)
            self.__blend_pixel(head_x + int(car['dir']), head_y, headlamp_col * 0.78, 0.60)
        self.__blend_pixel(tail_x, tail_y, taillamp_col, 1.0)
        if car['braking'] and s >= 0.8:
            self.__blend_pixel(tail_x, tail_y - 1, taillamp_col * 0.82, 0.85)

    def __draw_turkey(self, tk: dict[str, Any], horizon: np.ndarray, moon_vis: float):
        """Render an unmistakable wild turkey with crisp spindly legs, scalloped 4-band
        tail fan, structural copper/emerald iridescence, proud S-neck, powder-blue head,
        amber beak, and vivid scarlet wattle & snood."""
        s = self.__turkey_pixel_scale(tk)
        d = float(tk['dir'])
        cx = tk['x']
        fy = tk['y']
        fan = tk['fan']
        is_tom = (tk['kind'] == 'tom')
        is_roost = (tk['state'] == 'roost')
        is_flying = tk['state'] in ('fly_up', 'fly_down', 'wall_hop_up', 'wall_hop_down')
        is_sprint = (tk['state'] == 'sprint')
        peck = tk['peck_amount']
        shiver = (math.sin(self.__time * 48.0) * 0.35 * s) if tk['gobble_shiver'] > 0.0 else 0.0

        hl, ldir = self.__headlight_at_point(cx, fy - 3.5 * s)
        ambient = 0.68 + 0.16 * moon_vis + min(0.32, float(np.mean(horizon)) / 260.0)
        light_boost = ambient + hl * 0.72

        stride = tk['stride']
        step_bob = 0.0 if (is_roost or is_flying or peck > 0.3) else abs(math.sin(stride)) * 0.32 * s
        head_bob = 0.0 if (is_roost or is_flying or peck > 0.2) else (math.sin(stride * 2.0) * 0.40 * s)

        # Slightly higher body clearance so thin spindly bird legs read crisply!
        strut_lift = (0.50 * fan * s) if is_tom else 0.0
        body_x = cx
        body_y = fy - (1.8 * s if is_roost else (4.65 * s + step_bob + strut_lift))
        body_rx = (3.40 if is_tom else 2.85) * s * (1.0 + 0.05 * fan)
        body_ry = (2.25 if is_tom else 1.75) * s * (1.0 + 0.10 * fan)

        # Naturalistic wild-turkey palette
        ps = tk['plumage_shift']
        body_dark = np.array([54.0 + ps * 42.0, 28.0 + ps * 20.0, 19.0 + ps * 10.0])
        body_mid = np.array([122.0 + ps * 52.0, 64.0 + ps * 32.0, 31.0 + ps * 14.0])
        body_copper = np.array([196.0 + ps * 28.0, 104.0 + ps * 34.0, 40.0])
        irid_teal = np.array([44.0, 182.0, 146.0])
        irid_gold = np.array([238.0, 174.0, 58.0])
        wing_dark = np.array([40.0 + ps * 28.0, 23.0 + ps * 16.0, 17.0])
        wing_bar = np.array([168.0, 120.0, 74.0])
        fan_base = np.array([52.0, 26.0, 17.0])
        fan_covert = np.array([162.0, 102.0, 46.0])
        fan_copper = np.array([182.0, 88.0, 34.0])
        fan_bar = np.array([24.0, 14.0, 12.0])       # Crisp dark subterminal band
        fan_tip = np.array([224.0, 186.0, 128.0])    # Warm toasted-cream feather tips (never clipped white!)
        leg_col = np.array([186.0, 126.0, 82.0]) * min(1.30, light_boost)
        beak_col = np.array([248.0, 194.0, 76.0]) * min(1.35, light_boost)
        wattle_flush = 1.18 if tk['gobble_shiver'] > 0.0 else 1.0
        wattle_col = (
            np.array([242.0, 34.0, 44.0]) if is_tom else np.array([205.0, 66.0, 72.0])
        ) * min(1.30, (0.90 + hl * 0.42) * wattle_flush)
        head_col = (
            np.array([156.0, 190.0, 224.0]) if is_tom else np.array([144.0, 142.0, 154.0])
        ) * min(1.30, light_boost)

        # ---- 1. SCALLOPED BANDED TAIL FAN (behind body, leaving clean room for head!) ----
        tail_ax = body_x - d * (1.75 * s) + shiver
        tail_ay = body_y - (0.35 * s + 0.50 * fan * s)

        if is_roost:
            for step in range(1, max(2, int(round(3.6 * s))) + 1):
                tx = body_x - d * (body_rx * 0.65 + step * 0.65)
                ty = body_y + 0.65 * step
                self.__blend_subpixel(tx, ty, fan_base * ambient * 0.85, 0.92)
        else:
            fan_rad = ((4.0 + 2.30 * fan) if is_tom else (3.30 + 0.95 * fan)) * s
            # Center points cleanly up & back so fan never crowds the Tom's proud neck/head!
            center_ang = 0.28 + 0.54 * fan
            half_spread = (0.28 + 1.14 * fan) if is_tom else (0.22 + 0.40 * fan)
            num_ribs = 9.0 if is_tom else 6.0

            ix0 = max(0, int(math.floor(tail_ax - fan_rad - 1.5)))
            ix1 = min(self.__w - 1, int(math.ceil(tail_ax + fan_rad + 1.5)))
            iy0 = max(0, int(math.floor(tail_ay - fan_rad - 1.5)))
            iy1 = min(self.__h - 1, int(math.ceil(tail_ay + fan_rad * 0.60 + 1.0)))

            for py in range(iy0, iy1 + 1):
                for px in range(ix0, ix1 + 1):
                    vx = (px - tail_ax) * (-d)
                    vy = -(py - tail_ay)
                    dist = math.hypot(vx, vy)
                    if dist < 0.4 or dist > fan_rad + 0.65:
                        continue
                    ang = math.atan2(vy, vx)
                    ang_diff = abs(ang - center_ang)
                    if ang_diff > half_spread + 0.16:
                        continue

                    # Distinct individual scalloped feather rays
                    rib_wave = 0.5 + 0.5 * math.cos((ang - center_ang) * num_ribs * 2.0)
                    local_r = fan_rad * (0.91 + 0.09 * rib_wave)
                    edge_a = max(0.0, min(1.0, (local_r + 0.52 - dist) / 0.80))
                    ang_a = max(0.0, min(1.0, (half_spread + 0.12 - ang_diff) / 0.22))
                    alpha = edge_a * ang_a
                    if alpha <= 0.05:
                        continue

                    rf = dist / max(0.5, local_r)
                    if rf < 0.30:
                        fcol = fan_base
                    elif rf < 0.44:
                        # Secondary upper-tail covert bronze band!
                        fcol = fan_covert * (0.78 + 0.28 * rib_wave)
                    elif rf < 0.70:
                        # Radiating copper-bronze tail feathers with distinct dark quill grooves
                        rib_shade = 0.72 + 0.38 * rib_wave
                        fcol = fan_copper * rib_shade
                        if hl > 0.15 or fan > 0.6:
                            shimmer = 0.5 + 0.5 * math.sin(ang * 5.0 + self.__time * 2.8 + tk['irid_phase'])
                            fcol = fcol * (1.0 - 0.30 * hl) + irid_gold * (0.30 * hl * shimmer)
                    elif rf < 0.84:
                        fcol = fan_bar
                    else:
                        # Scalloped toasted-ivory tips (modulated by feather ribs so it's organic!)
                        fcol = fan_tip * (0.82 + 0.22 * rib_wave)

                    facing_hl = 1.0 if ((px - tail_ax) * (-ldir) >= 0) else 0.58
                    lit = ambient * (0.86 + 0.16 * max(0.0, vy / max(1.0, dist))) + hl * (0.50 * facing_hl)
                    col = fcol * min(1.22, lit)
                    if hl > 0.18 and rf < 0.84:
                        col += np.array([36.0, 22.0, 6.0]) * (hl * 0.38)
                    self.__blend_pixel(px, py, col, alpha)

        # ---- 2. CRISP 1PX GROUND-LOCKED AVIAN LEGS (true forward step & backward hock!) ----
        if not is_roost and not is_flying:
            hip_y = body_y + body_ry * 0.68
            leg_amp = self.__turkey_leg_amp(tk)
            stance = self._STANCE_FRAC
            lift_h = (1.35 if is_sprint else 1.00) * s
            for leg_idx, phase_off in ((0, math.pi), (1, 0.0)):
                # Normalized cycle u in [0, 1):
                #   [0, stance): foot planted firmly on asphalt, sweeping linearly
                #                from +leg_amp (front) to -leg_amp (back) at -body_speed
                #   [stance, 1): foot lifted off ground, arcing forward from -leg_amp to +leg_amp
                u = ((stride + phase_off) / (2.0 * math.pi)) % 1.0
                if u < stance:
                    st_u = u / stance
                    swing = leg_amp * (1.0 - 2.0 * st_u)
                    lift = 0.0
                else:
                    sw_u = (u - stance) / (1.0 - stance)
                    swing = leg_amp * (-1.0 + 2.0 * _smoothstep(0.0, 1.0, sw_u))
                    lift = math.sin(sw_u * math.pi) * lift_h

                hip_x = body_x - d * (0.10 * s) + (-0.30 * s if leg_idx == 0 else 0.30 * s)
                foot_x = hip_x + d * swing
                foot_y_leg = fy - lift
                # Subtle backward-bending avian ankle ("hock") joint
                hock_back = (0.48 + 0.32 * (lift / max(0.5, lift_h))) * s
                hock_x = 0.5 * (hip_x + foot_x) - d * hock_back
                hock_y = hip_y + (foot_y_leg - hip_y) * 0.48
                l_shade = 0.64 if leg_idx == 0 else 1.0
                self.__draw_line_crisp(hip_x, hip_y, hock_x, hock_y, leg_col * l_shade, 0.94)
                self.__draw_line_crisp(hock_x, hock_y, foot_x, foot_y_leg, leg_col * l_shade, 0.94)
                if lift < 0.25 * s:
                    self.__blend_pixel(
                        int(round(foot_x + d * max(0.8, 0.9 * s))),
                        int(round(foot_y_leg)),
                        leg_col * l_shade * 0.88,
                        0.84,
                    )

        # ---- 3. PLUMP IRIDESCENT BODY & WING ----
        ix0 = max(0, int(math.floor(body_x - body_rx - 1.5)))
        ix1 = min(self.__w - 1, int(math.ceil(body_x + body_rx + 1.5)))
        iy0 = max(0, int(math.floor(body_y - body_ry - 1.5)))
        iy1 = min(self.__h - 1, int(math.ceil(body_y + body_ry + 1.5)))

        pitch = (-0.22 * fan if is_tom else 0.0) + (0.22 if is_sprint else 0.0)
        cp, sp = math.cos(pitch * d), math.sin(pitch * d)

        for py in range(iy0, iy1 + 1):
            for px in range(ix0, ix1 + 1):
                rx = px - body_x
                ry = py - body_y
                lx = (rx * cp + ry * sp) / max(0.7, body_rx)
                ly = (-rx * sp + ry * cp) / max(0.7, body_ry)
                forward = lx * d
                dist = math.hypot(lx, ly)
                alpha = max(0.0, min(1.0, (1.12 - dist) / 0.38))
                if alpha <= 0.05:
                    continue

                top_f = max(0.0, min(1.0, 0.55 - ly * 0.55))
                col = body_dark * (1.0 - top_f) + body_mid * top_f

                # Structural bronze-copper & jewel emerald-teal iridescence on breast & upper back!
                if top_f > 0.32 or forward > 0.12:
                    shimmer = 0.5 + 0.5 * math.sin(
                        (px * 0.95 + py * 0.75) * 0.85 + self.__time * 2.4 + tk['irid_phase']
                    )
                    irid_strength = (0.42 if is_tom else 0.16) * (0.42 + hl * 1.05)
                    if is_tom and shimmer > 0.50 and (hl > 0.18 or fan > 0.55):
                        irid_c = body_copper * 0.38 + irid_teal * 0.62
                    else:
                        irid_c = body_copper * (1.0 - shimmer * 0.45) + irid_gold * (shimmer * 0.45)
                    col = col * (1.0 - irid_strength) + irid_c * irid_strength

                # Barred wing coverts along mid-lower flank
                if -0.55 < forward < 0.35 and -0.10 < ly < 0.65:
                    bar_stripe = 0.5 + 0.5 * math.sin(lx * 5.0 + ly * 3.0)
                    w_col = wing_dark * (1.0 - 0.38 * bar_stripe) + wing_bar * (0.38 * bar_stripe)
                    col = col * 0.52 + w_col * 0.48

                face_hl = max(0.28, 0.65 + (rx * (-ldir)) / max(1.0, body_rx * 2.0))
                lit = ambient * (0.78 + 0.34 * top_f) + hl * (0.76 * face_hl)
                col = col * min(1.38, lit)
                if moon_vis > 0.4 and ly < -0.45 and dist > 0.55:
                    col += np.array([70.0, 88.0, 118.0]) * (moon_vis * 0.32)
                if hl > 0.15 and rx * (-ldir) > 0.0:
                    col += np.array([68.0, 44.0, 12.0]) * (hl * 0.40)

                self.__blend_pixel(px, py, col, alpha)

        # ---- 3b. FLAPPING WINGS (during flight to roost or hop onto stone wall!) ----
        if is_flying:
            flap = math.sin(tk['wing_phase'])
            w_tip_x = body_x - d * (1.5 * s)
            w_tip_y = body_y - flap * (4.2 * s)
            self.__draw_line_crisp(body_x, body_y - 0.4 * s, w_tip_x, w_tip_y, body_copper * light_boost, 0.96)
            self.__draw_line_crisp(
                body_x - d * 0.9 * s, body_y, w_tip_x - d * 1.1 * s, w_tip_y + 0.6 * s, wing_bar * light_boost, 0.88
            )

        # ---- 3c. TOM'S SWAYING CHEST BEARD & DROOPING STRUT WINGTIP ----
        if is_tom and not is_roost:
            beard_sway = math.sin(stride + 0.8) * 0.35 * s
            bx = body_x + d * (body_rx * 0.92)
            by = body_y + body_ry * 0.28
            self.__draw_line_crisp(
                bx, by, bx + d * 0.55 * s + beard_sway, by + 1.65 * s,
                np.array([20.0, 16.0, 18.0]), 0.94,
            )
            if fan > 0.55:
                wx = body_x - d * (0.4 * s)
                wy = body_y + body_ry * 0.72
                self.__draw_line_crisp(wx, wy, wx - d * 1.3 * s, wy + 1.25 * s, wing_dark * light_boost, 0.88)

        # ---- 4. PROUD S-NECK, CRISP POWDER-BLUE HEAD, BEAK & VIVID SCARLET WATTLE ----
        neck_base_x = body_x + d * (body_rx * 0.78)
        neck_base_y = body_y - body_ry * 0.38

        if is_roost:
            head_x = body_x + d * (body_rx * 0.82 + tk['head_tilt'] * 0.45)
            head_y = body_y - body_ry * 1.05
        elif is_sprint:
            head_x = neck_base_x + d * (3.2 * s)
            head_y = neck_base_y - 0.75 * s
        elif peck > 0.02:
            tap = abs(math.sin(tk['peck_phase'])) * 0.65 * s
            up_x = neck_base_x + d * (1.75 * s)
            up_y = neck_base_y - (2.65 * s)
            down_x = body_x + d * (body_rx + 2.0 * s)
            down_y = fy - (0.65 * s + tap)
            head_x = up_x * (1.0 - peck) + down_x * peck
            head_y = up_y * (1.0 - peck) + down_y * peck
        else:
            # Keep the head & neck proudly proud and forward of the chest even in full
            # strut, so the powder-blue head + beak + crimson wattle ALWAYS read cleanly!
            retract = (0.35 * fan * s) if is_tom else 0.0
            head_x = neck_base_x + d * ((1.85 * s) - retract + head_bob)
            head_y = neck_base_y - ((2.95 if is_tom else 2.65) * s - 0.15 * fan * s)

        mid_nx = 0.5 * (neck_base_x + head_x) - d * (0.50 * s * (1.0 - peck))
        mid_ny = 0.5 * (neck_base_y + head_y)
        neck_col = (
            np.array([118.0, 96.0, 108.0]) if is_tom else body_mid * 0.94
        ) * min(1.30, light_boost)
        self.__draw_line_crisp(neck_base_x, neck_base_y, mid_nx, mid_ny, neck_col, 0.96)
        self.__draw_line_crisp(mid_nx, mid_ny, head_x, head_y, head_col * 0.92, 0.96)

        # Crisp integer-snapped head, beak & vivid scarlet wattle/snood so they NEVER
        # blur into muted pink — razor-sharp at 64x32 AND at 32x16 / 28x18!
        ihx = int(round(head_x))
        ihy = int(round(head_y))
        di = int(tk['dir'])

        self.__blend_pixel(ihx, ihy, head_col, 1.0)
        if s >= 0.72:
            self.__blend_pixel(ihx - di, ihy, head_col * 0.90, 0.86)

        # Short, stout golden-amber turkey beak (1 crisp pixel, pointing forward or down when pecking)
        if peck > 0.5:
            self.__blend_pixel(ihx + di, ihy + 1, beak_col, 0.98)
        else:
            self.__blend_pixel(ihx + di, ihy, beak_col, 0.98)

        # UNMISTAKABLE VIVID SCARLET WATTLE & DANGLING SNOOD!
        if is_tom:
            self.__blend_pixel(ihx, ihy + 1, wattle_col, 0.98)
            self.__blend_pixel(ihx + di, ihy + 1, wattle_col * 1.04, 0.96)
            if s >= 0.78:
                self.__blend_pixel(ihx, ihy + 2, wattle_col * 0.88, 0.90)
        else:
            self.__blend_pixel(ihx, ihy + 1, wattle_col * 0.85, 0.82)

    # ------------------------------------------------------------------
    # FOREGROUND OVERLAYS: BREATH PUFFS, FALLEN LEAVES, FROSTED VERGE
    # ------------------------------------------------------------------

    def __render_breath_and_leaves(self, horizon: np.ndarray, moon_vis: float):
        # Crisp frosty-air gobble breath vapor (glows golden-silver in headlights!)
        for bp in self.__breath_puffs:
            frac = bp['age'] / bp['life']
            alpha = math.sin(frac * math.pi) * (1.0 - frac * 0.30) * 0.76
            if alpha <= 0.02:
                continue
            hl, _ = self.__headlight_at_point(bp['x'], bp['y'])
            col = np.array([224.0, 234.0, 250.0]) * (0.72 + 0.28 * moon_vis)
            if hl > 0.1:
                col = col * 0.38 + np.array([255.0, 240.0, 194.0]) * (0.62 + hl * 0.42)
            self.__blend_subpixel(bp['x'], bp['y'], col, alpha)
            if bp['r'] > 0.82:
                self.__blend_subpixel(bp['x'] - 0.55, bp['y'] - 0.42, col, alpha * 0.55)

        for gl in self.__ground_leaves:
            hl, _ = self.__headlight_at_point(gl['x'], gl['y'])
            col = gl['col'] * gl['shade'] * (0.55 + 0.22 * moon_vis + hl * 0.85) + horizon * 0.06
            self.__blend_subpixel(gl['x'], gl['y'], col, 0.88)

        for lf in self.__leaves:
            hl, _ = self.__headlight_at_point(lf['x'], lf['y'])
            lit = 0.68 + 0.22 * moon_vis + hl * 0.95
            col = lf['col'] * min(1.5, lit) + horizon * 0.08
            self.__blend_subpixel(lf['x'], lf['y'], col, 0.95)

    def __render_foreground_verge(self, horizon: np.ndarray, moon_vis: float):
        lane_bot = self.__lane_bot
        h = self.__h
        if lane_bot < h:
            verge_top = np.array([18.0, 18.0, 24.0]) + horizon * 0.04
            verge_bot = np.array([10.0, 11.0, 16.0])
            vh = h - lane_bot
            vt = np.linspace(0.0, 1.0, vh, dtype=np.float64)[:, np.newaxis]
            self.__canvas[lane_bot:h, :, :] = (
                verge_top * (1.0 - vt[:, :, np.newaxis]) + verge_bot * vt[:, :, np.newaxis]
            )

        now = self.__time
        wind = self.__wind_base + self.__wind_gust
        grass_base = np.array([42.0, 34.0, 30.0]) + horizon * 0.06
        frost_tip = np.array([118.0, 122.0, 134.0]) * (0.45 + 0.45 * moon_vis) + horizon * 0.10
        for gb in self.__grass_blades:
            sway = wind * 0.16 + math.sin(now * 2.2 + gb['phase']) * 0.35
            x0 = gb['x']
            y0 = float(h - 1)
            x1 = x0 + sway
            y1 = max(float(lane_bot - 1), y0 - gb['h'])
            hl, _ = self.__headlight_at_point(x1, y1)
            col_b = grass_base * gb['tone'] + np.array([120.0, 88.0, 42.0]) * (hl * 0.35)
            col_t = frost_tip * gb['tone'] + np.array([180.0, 140.0, 74.0]) * (hl * 0.45)
            self.__draw_line_crisp(x0, y0, x1, y1, col_b, 0.78)
            self.__blend_subpixel(x1, y1, col_t, 0.65)

    # ------------------------------------------------------------------
    # PIXEL BLENDING HELPERS
    # ------------------------------------------------------------------

    def __blend_pixel(self, x: int, y: int, col: np.ndarray, alpha: float):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            a = max(0.0, min(1.0, alpha))
            self.__canvas[y, x] = self.__canvas[y, x] * (1.0 - a) + col * a

    def __blend_subpixel(self, x: float, y: float, col: np.ndarray, alpha: float):
        if alpha <= 0.01:
            return
        ix = int(math.floor(x))
        iy = int(math.floor(y))
        fx = x - ix
        fy = y - iy
        w, h = self.__w, self.__h
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            py = iy + dy
            if not (0 <= py < h) or wy <= 0.01:
                continue
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                px = ix + dx
                if 0 <= px < w and wx > 0.01:
                    a = min(1.0, alpha * wx * wy)
                    self.__canvas[py, px] = self.__canvas[py, px] * (1.0 - a) + col * a

    def __draw_line_crisp(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        col: np.ndarray,
        alpha: float,
    ):
        """Draw a razor-sharp 1px snapped line (keeps bird legs, necks & twigs crisp!)."""
        ix0, iy0 = int(round(x0)), int(round(y0))
        ix1, iy1 = int(round(x1)), int(round(y1))
        steps = max(1, max(abs(ix1 - ix0), abs(iy1 - iy0)))
        for i in range(steps + 1):
            t = i / float(steps)
            px = int(round(ix0 + (ix1 - ix0) * t))
            py = int(round(iy0 + (iy1 - iy0) * t))
            self.__blend_pixel(px, py, col, alpha)

    # ------------------------------------------------------------------
    # SCREENSAVER METADATA
    # ------------------------------------------------------------------

    @classmethod
    def get_id(cls) -> str:
        return 'turkey_crossing'

    @classmethod
    def get_name(cls) -> str:
        return 'Turkey Crossing'

    @classmethod
    def get_description(cls) -> str:
        return 'Wild turkeys crossing a twilight November backroad, fanning feathers and stopping traffic'
