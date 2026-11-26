import math
import random
from typing import Any

import numpy as np

from pifi.config import Config
from pifi.screensaver.colorutils import hsv_to_rgb
from pifi.screensaver.screensaver import Screensaver


class NightTrain(Screensaver):
    """
    Night Train — a glowing train gliding across a moonlit sea viaduct.

    Designed as a widescreen miniature cinema piece (especially at 64x32):
    - Continuous dusk -> velvet twilight -> starry midnight -> aurora -> rose dawn sky cycle
    - Glowing moon (variable phase with subtle surface detail), atmospheric halo & moonpath
    - Drifting translucent clouds lit by horizon glow, moonlight, and firework bursts
    - Layered misty coastal mountains, a tiny shrine islet, and a terraced cliff village
    - Coastal lighthouse with a 3D-projected rotating volumetric searchlight beam
    - Stone-arch sea viaduct with arched cliff tunnel portal, dynamic per-car bounce light,
      and a tunnel railway signal that flips green for approaching trains and red behind them
    - Sub-pixel smooth trains (steam express with curling plume, midnight electric sleeper
      with cyan pantograph sparks, and solitary coastal railcar) with volumetric headlights
    - Real-time perspective-rippled water reflection with vertical specular light columns
      mirroring train windows, village cottages, lighthouse beam, aurora, and coastal fireworks
    - Drifting foreground lantern boat, fireflies, shooting stars, and passing rain showers
    """

    # Sky color keyframes across normalized cycle phase [0.0, 1.0):
    # (phase, zenith_rgb, mid_rgb, horizon_rgb, star_vis, moon_vis, aurora_vis)
    _SKY_KEYFRAMES = [
        (0.00, (12, 18, 52), (58, 30, 70), (205, 90, 54), 0.35, 0.58, 0.00),  # Golden Dusk
        (0.16, (6, 11, 36), (22, 27, 64), (104, 52, 92), 0.78, 0.88, 0.00),   # Velvet Twilight
        (0.36, (3, 6, 18), (9, 17, 40), (26, 48, 76), 1.00, 1.00, 0.00),      # Deep Midnight
        (0.56, (3, 7, 17), (8, 20, 38), (22, 48, 70), 1.00, 0.94, 1.00),      # Aurora Watch
        (0.76, (11, 15, 42), (40, 28, 66), (138, 68, 82), 0.55, 0.72, 0.06),  # Pre-Dawn
        (0.88, (20, 26, 62), (86, 48, 84), (226, 128, 74), 0.18, 0.42, 0.00), # Rose Dawn
        (1.00, (12, 18, 52), (58, 30, 70), (205, 90, 54), 0.35, 0.58, 0.00),  # Wrap to Dusk
    ]

    _FIREWORK_PALETTES = [
        ((255, 232, 140), (255, 138, 45)),   # Chrysanthemum gold
        ((255, 175, 205), (235, 78, 132)),   # Sakura rose-gold
        ((165, 248, 255), (68, 165, 255)),   # Ice cyan-azure
        ((185, 255, 185), (72, 215, 135)),   # Seafoam emerald
        ((255, 240, 205), (255, 176, 85)),   # Willow silver-amber
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 1.0 / 30.0
        self.__time = 0.0
        self.__cycle_phase = 0.14
        self.__cycle_duration = 150.0
        self.__show_fireworks = True
        self.__show_weather = True
        self.__train_frequency = 1.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h

        tick_sleep = self.get_tick_sleep()
        self.__dt = tick_sleep if tick_sleep and tick_sleep > 0 else (1.0 / 30.0)
        self.__time = 0.0

        self.__cycle_duration = float(
            Config.get('screensavers.configs.night_train.cycle_duration', 150.0)
        )
        self.__show_fireworks = bool(
            Config.get('screensavers.configs.night_train.show_fireworks', True)
        )
        self.__show_weather = bool(
            Config.get('screensavers.configs.night_train.show_weather', True)
        )
        self.__train_frequency = max(
            0.2,
            float(Config.get('screensavers.configs.night_train.train_frequency', 1.0)),
        )

        # Start in dramatic late-dusk / velvet twilight so colors glow immediately
        # and evolve into starry midnight, aurora, and dawn across a 2-minute run.
        if self.__cycle_duration > 0:
            self.__cycle_phase = random.uniform(0.08, 0.24)
        else:
            self.__cycle_phase = 0.36  # Locked at deep starry midnight

        # Core spatial layout (calibrated for razor-sharp pixel art at 64x32,
        # scaling cleanly for arbitrary display sizes such as 32x16 or 128x64).
        self.__horizon_y = max(4, min(h - 3, int(round(h * 0.65625))))  # 21 on H=32
        self.__water_h = h - self.__horizon_y                           # 11 on H=32
        arch_h = max(2, int(round(h * 0.15625)))                        # 5 on H=32
        self.__deck_y = max(3, self.__horizon_y - arch_h)               # 16 on H=32
        self.__tunnel_x = max(8, min(w - 5, int(round(w * 0.78125))))   # 50 on W=64
        self.__arch_span = max(4, int(round(w / 8.0)))                  # 8 on W=64
        self.__pier_w = 2 if w >= 48 else 1

        # Precompute coordinate grids for fast vectorized rendering
        sky_h = self.__horizon_y
        self.__sky_y, self.__sky_x = np.mgrid[0:sky_h, 0:w].astype(np.float64)
        self.__sky_t = np.linspace(0.0, 1.0, sky_h, dtype=np.float64)[:, np.newaxis]

        self.__water_y_idx = np.arange(self.__water_h, dtype=np.float64)[:, np.newaxis]
        self.__water_x_idx = np.arange(w, dtype=np.float64)[np.newaxis, :]
        self.__water_depth = self.__water_y_idx / max(1.0, float(self.__water_h - 1))

        # Build precomputed static scene geometry (mountains, headland, islet,
        # viaduct arches, tunnel portal, lighthouse tower, village windows)
        self.__build_terrain_and_structures()

        # Moon properties (randomized subtle phase & position per run)
        self.__moon_base_x = w * random.uniform(0.20, 0.33)
        self.__moon_base_y = max(2.2, sky_h * random.uniform(0.18, 0.27))
        self.__moon_radius = max(1.3, min(w, h) * 0.068)  # ~2.18px on 64x32
        self.__moon_crescent = random.choice([0.0, 0.42, -0.42])

        # Lighthouse rotation state
        self.__lh_phase = random.uniform(0.0, 2.0 * math.pi)
        self.__lh_speed = (2.0 * math.pi) / 11.0

        # Well-spaced Poisson-like starfield (prevents distracting clumps)
        self.__stars: list[dict[str, Any]] = []
        target_stars = max(8, int(w * sky_h / 54))
        min_star_dist_sq = 9.0 if w >= 48 else 4.0
        attempts = 0
        while len(self.__stars) < target_stars and attempts < target_stars * 20:
            attempts += 1
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(1, int(sky_h * 0.62)))
            # Keep stars clear of the lighthouse tower & immediate moon area
            if abs(sx - self.__lh_x) <= 2 and sy >= self.__lh_top_y - 2:
                continue
            if (sx - self.__moon_base_x) ** 2 + (sy - self.__moon_base_y) ** 2 < (self.__moon_radius + 2.5) ** 2:
                continue
            if any((sx - st['x']) ** 2 + (sy - st['y']) ** 2 < min_star_dist_sq for st in self.__stars):
                continue
            tint = random.choice([
                (230, 240, 255),  # Cool blue-white
                (255, 244, 220),  # Warm cream
                (198, 220, 255),  # Pale sapphire
                (255, 224, 188),  # Soft gold
            ])
            self.__stars.append({
                'x': sx,
                'y': sy,
                'color': np.array(tint, dtype=np.float64),
                'base_b': random.uniform(0.24, 0.72),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.1, 3.0),
            })

        # Shooting star state
        self.__shooting_star: dict[str, Any] | None = None
        self.__next_shooting_star = random.uniform(5.0, 12.0)

        # Train state: spawn first Express Train just off the left edge so after
        # ~60 warm-up ticks (~2s) it is gliding dramatically onto the viaduct!
        self.__train: dict[str, Any] | None = None
        self.__train_cooldown = 0.0
        self.__last_train_dir = -1
        self.__signal_state = 'green'  # 'green', 'red', 'amber'
        self.__signal_timer = 0.0
        self.__spawn_train(initial=True)

        # Steam puffs & electric sparks
        self.__steam_puffs: list[dict[str, Any]] = []
        self.__pantograph_sparks: list[dict[str, Any]] = []

        # Lantern boat state
        self.__boat: dict[str, Any] | None = None
        self.__next_boat = random.uniform(7.0, 15.0)

        # Fireworks state
        self.__fw_rockets: list[dict[str, Any]] = []
        self.__fw_sparks: list[dict[str, Any]] = []
        self.__fw_flash = 0.0
        self.__fw_flash_pos = (w * 0.5, sky_h * 0.3)
        self.__fw_flash_color = np.array([255.0, 220.0, 130.0])
        self.__fw_salvo_remaining = 0
        self.__next_firework = random.uniform(16.0, 26.0)

        # Fireflies
        self.__fireflies: list[dict[str, Any]] = []
        num_ff = 4 if w >= 48 else 2
        for _ in range(num_ff):
            self.__fireflies.append({
                'x': random.uniform(1.0, w * 0.45),
                'y': random.uniform(self.__deck_y - 1.0, h - 2.0),
                'vx': random.uniform(-1.2, 1.2),
                'vy': random.uniform(-0.5, 0.5),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.6, 2.8),
            })

        # Passing rain shower state
        self.__rain_intensity = 0.0
        self.__rain_target = 0.0
        self.__rain_timer = random.uniform(42.0, 70.0)
        self.__raindrops: list[dict[str, float]] = []
        self.__splashes: list[dict[str, float]] = []

        # Reusable float canvas buffer
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)

    def __build_terrain_and_structures(self):
        """Precompute pixel masks for mountains, headland, islet, viaduct, lighthouse, village."""
        w, h = self._width, self._height
        sky_h = self.__horizon_y
        deck_y = self.__deck_y
        tunnel_x = self.__tunnel_x

        # 1. Far misty mountain ridge (x = 0..w-1) with aerial-perspective haze factor
        self.__far_mtn_mask = np.zeros((sky_h, w), dtype=bool)
        self.__far_mtn_haze = np.zeros((sky_h, w), dtype=np.float64)
        for x in range(w):
            nx = x / max(1.0, float(w - 1))
            ridge = (
                0.73
                - 0.14 * math.exp(-((nx - 0.24) / 0.14) ** 2)
                - 0.11 * math.exp(-((nx - 0.44) / 0.12) ** 2)
                - 0.07 * math.exp(-((nx - 0.06) / 0.10) ** 2)
                - 0.035 * math.sin(nx * 14.0 + 0.6)
            )
            top_y = max(3, min(sky_h, int(round(ridge * sky_h))))
            self.__far_mtn_mask[top_y:sky_h, x] = True
            for y in range(top_y, sky_h):
                # Atmospheric mist grows near sea level so open viaduct arches glow softly behind!
                self.__far_mtn_haze[y, x] = max(0.0, (y - deck_y + 2.0) / max(1.0, float(sky_h - deck_y + 2.0)))

        # 2. Small distant pine/shrine islet on the far left (peeks beneath first arch)
        self.__islet_mask = np.zeros((sky_h, w), dtype=bool)
        islet_cx = max(2, int(round(w * 0.095)))  # ~6 on W=64
        islet_rx = max(2.0, w * 0.06)             # ~3.8 on W=64
        islet_h = max(1.5, sky_h * 0.13)          # ~2.7 on H=32
        for x in range(w):
            dx = (x - islet_cx) / islet_rx
            if abs(dx) < 1.0:
                elev = islet_h * math.cos(dx * math.pi * 0.5)
                top_y = max(deck_y + 1, int(round(sky_h - elev)))
                self.__islet_mask[top_y:sky_h, x] = True
        self.__shrine_lantern_pos = (
            min(w - 1, islet_cx),
            max(0, min(sky_h - 1, sky_h - max(2, int(round(islet_h))))),
        )

        # 3. Rocky coastal headland on the right (x >= tunnel_x - 2)
        self.__headland_mask = np.zeros((sky_h, w), dtype=bool)
        self.__headland_top = np.full(w, sky_h, dtype=np.int32)
        cliff_start = max(2, tunnel_x - 2)
        cliff_crown_y = max(4, deck_y - max(2, int(round(h * 0.10))))  # ~13 on H=32
        for x in range(cliff_start, w):
            t = (x - cliff_start) / max(1.0, float(w - 1 - cliff_start))
            if t < 0.34:
                u = t / 0.34
                s = u * u * (3.0 - 2.0 * u)
                top_y = int(round(sky_h - s * (sky_h - cliff_crown_y)))
            else:
                # Natural coastal cliff rise toward the lighthouse promontory
                prom = -1.2 * math.exp(-((t - 0.68) / 0.24) ** 2)
                top_y = int(round(cliff_crown_y + 0.6 + prom))
            top_y = max(3, min(sky_h - 1, top_y))
            self.__headland_top[x] = top_y
            self.__headland_mask[top_y:sky_h, x] = True

        # Sculpted arched tunnel mouth & stone portal surround at viaduct track height
        self.__tunnel_mask = np.zeros((sky_h, w), dtype=bool)
        self.__tunnel_portal_mask = np.zeros((sky_h, w), dtype=bool)
        t_h = 3 if h >= 24 else 2
        t_top = max(0, deck_y - t_h)
        for tx in range(max(0, tunnel_x), min(w, tunnel_x + 2)):
            for ty in range(t_top, min(sky_h, deck_y)):
                # Round the upper inner corner of the tunnel arch on tall displays
                if h >= 24 and tx == tunnel_x + 1 and ty == t_top:
                    self.__tunnel_portal_mask[ty, tx] = True
                else:
                    self.__tunnel_mask[ty, tx] = True
        # Stone arch crown directly over tunnel mouth
        if t_top - 1 >= 0:
            for tx in range(max(0, tunnel_x), min(w, tunnel_x + 2)):
                self.__tunnel_portal_mask[t_top - 1, tx] = True
        if tunnel_x + 2 < w:
            for ty in range(t_top, min(sky_h, deck_y)):
                self.__tunnel_portal_mask[ty, tunnel_x + 2] = True

        # 4. Lighthouse perched on the headland summit
        self.__lh_x = min(w - 3, max(tunnel_x + 3, int(round(w * 0.906))))  # 58 on W=64
        lh_base_y = int(self.__headland_top[self.__lh_x])
        lh_height = max(3, int(round(h * 0.19)))  # 6px tall on H=32
        self.__lh_base_y = lh_base_y
        self.__lh_top_y = max(1, lh_base_y - lh_height)
        self.__lh_lantern_y = min(lh_base_y - 1, self.__lh_top_y + 1)

        # Build lighthouse tower pixel list: (x, y, is_stripe)
        self.__lh_pixels: list[tuple[int, int, bool]] = []
        tower_span = max(1, lh_base_y - self.__lh_lantern_y)
        for ty in range(self.__lh_lantern_y + 1, lh_base_y + 1):
            frac = (ty - self.__lh_lantern_y) / float(tower_span)
            is_stripe = ((ty - self.__lh_lantern_y) % 2) == 1
            self.__lh_pixels.append((self.__lh_x, ty, is_stripe))
            if w >= 48 and frac > 0.35 and self.__lh_x + 1 < w:
                self.__lh_pixels.append((self.__lh_x + 1, ty, is_stripe))
            if w >= 48 and frac > 0.78 and self.__lh_x - 1 >= 0:
                self.__lh_pixels.append((self.__lh_x - 1, ty, is_stripe))

        # 5. Curated terraced coastal village cottage windows on the headland slope
        self.__village_windows: list[dict[str, Any]] = []
        v_candidates: list[tuple[int, int]] = []
        for vx in range(min(w - 1, tunnel_x + 3), w - 1):
            top_y = int(self.__headland_top[vx])
            for vy in range(top_y + 2, sky_h - 1):
                if not self.__tunnel_mask[vy, vx]:
                    v_candidates.append((vx, vy))
        random.shuffle(v_candidates)
        max_windows = 6 if w >= 48 else 3
        chosen: list[tuple[int, int]] = []
        for vx, vy in v_candidates:
            # Keep comfortable spacing so each window reads as its own cozy hillside cottage
            if any(abs(vx - cx) <= 1 and abs(vy - cy) <= 1 for cx, cy in chosen):
                continue
            chosen.append((vx, vy))
            hue_color = random.choice([
                (255, 190, 88),   # Cozy sodium amber
                (255, 218, 134),  # Warm incandescent
                (255, 162, 74),   # Hearth orange
                (242, 224, 182),  # Pale warm window
            ])
            self.__village_windows.append({
                'x': vx,
                'y': vy,
                'color': np.array(hue_color, dtype=np.float64),
                'base_b': random.uniform(0.72, 1.0),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'sleep_start': random.uniform(0.42, 0.64),
                'sleep_end': random.uniform(0.70, 0.86),
                'always_on': random.random() < 0.55,
            })
            if len(self.__village_windows) >= max_windows:
                break

        # 6. Stone-arch sea viaduct spanning x = 0 .. tunnel_x
        self.__viaduct_mask = np.zeros((sky_h, w), dtype=bool)
        self.__viaduct_shade = np.zeros((sky_h, w), dtype=np.float64)
        self.__viaduct_lamps: list[int] = []

        span = self.__arch_span
        pier_w = self.__pier_w
        viaduct_end = min(w, tunnel_x + 1)

        if 0 <= deck_y < sky_h:
            self.__viaduct_mask[deck_y, 0:viaduct_end] = True
            self.__viaduct_shade[deck_y, 0:viaduct_end] = 1.0

        for x in range(viaduct_end):
            pos = x % span
            is_pier = pos < pier_w
            is_spandrel = (pos == pier_w) or (pos == span - 1)
            for y in range(deck_y + 1, sky_h):
                if is_pier:
                    self.__viaduct_mask[y, x] = True
                    self.__viaduct_shade[y, x] = 0.88 if pos == 0 else 0.52
                elif is_spandrel and y == deck_y + 1:
                    self.__viaduct_mask[y, x] = True
                    self.__viaduct_shade[y, x] = 0.65

        lamp_step = span * 2
        for lx in range(span, viaduct_end - 2, lamp_step):
            self.__viaduct_lamps.append(lx)

        # Railway signal lamp right beside the cliff tunnel portal
        self.__signal_x = max(0, tunnel_x - 1)
        self.__signal_y = max(1, deck_y - (3 if h >= 24 else 2))

    def __spawn_train(self, initial: bool = False):
        """Create a new train consist (steam express, midnight electric, or local railcar)."""
        w, h = self.__w, self.__h
        small = (w < 48) or (h < 24)

        if initial:
            direction = 1
            kind = 'steam'
        else:
            direction = -self.__last_train_dir if random.random() < 0.78 else self.__last_train_dir
            kind = random.choices(
                ['steam', 'electric', 'railcar'],
                weights=[0.52, 0.30, 0.18],
                k=1,
            )[0]
        self.__last_train_dir = direction

        car_len = 7 if not small else 5
        gap = 1
        loco_len = 8 if not small else 5

        cars: list[dict[str, Any]] = []
        if kind == 'steam':
            num_cars = 4 if not small else 3
            speed = random.uniform(7.2, 9.2) * (w / 64.0)
            for i in range(num_cars):
                is_dining = (i == 1)
                win_count = 3 if not small else 2
                win_states = []
                for _ in range(win_count):
                    if is_dining:
                        win_states.append((random.uniform(0.94, 1.0), (255, 222, 134)))
                    else:
                        lit = random.random() > 0.14
                        if lit:
                            col = random.choice([
                                (255, 200, 94),
                                (255, 216, 120),
                                (255, 184, 80),
                            ])
                            win_states.append((random.uniform(0.78, 1.0), col))
                        else:
                            win_states.append((0.16, (90, 105, 130)))
                cars.append({
                    'length': car_len,
                    'windows': win_states,
                    'flicker_phase': random.uniform(0.0, 2.0 * math.pi),
                })
        elif kind == 'electric':
            num_cars = 4 if not small else 3
            loco_len = car_len
            speed = random.uniform(9.5, 12.2) * (w / 64.0)
            for _ in range(num_cars):
                win_count = 3 if not small else 2
                win_states = []
                for _ in range(win_count):
                    col = random.choice([
                        (248, 234, 180),
                        (208, 240, 255),
                        (255, 224, 155),
                    ])
                    win_states.append((random.uniform(0.82, 1.0), col))
                cars.append({
                    'length': car_len,
                    'windows': win_states,
                    'flicker_phase': random.uniform(0.0, 2.0 * math.pi),
                })
        else:
            loco_len = 0
            car_len = 11 if not small else 7
            speed = random.uniform(5.8, 7.4) * (w / 64.0)
            win_count = 4 if not small else 3
            win_states = [
                (random.uniform(0.86, 1.0), (255, 208, 104))
                for _ in range(win_count)
            ]
            cars.append({
                'length': car_len,
                'windows': win_states,
                'flicker_phase': random.uniform(0.0, 2.0 * math.pi),
            })

        total_len = (
            loco_len
            + (gap if loco_len > 0 and cars else 0)
            + sum(c['length'] for c in cars)
            + gap * max(0, len(cars) - 1)
        )

        if initial:
            head_x = -2.0
        elif direction == 1:
            head_x = -12.0
        else:
            head_x = float(self.__tunnel_x) + 10.0

        self.__train = {
            'kind': kind,
            'dir': direction,
            'head_x': head_x,
            'speed': speed,
            'loco_len': loco_len,
            'gap': gap,
            'cars': cars,
            'total_len': total_len,
            'steam_accum': 0.0,
            'spark_cooldown': random.uniform(0.7, 1.8),
        }
        self.__signal_state = 'green'

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        if self.__cycle_duration > 0:
            self.__cycle_phase = (self.__cycle_phase + dt / self.__cycle_duration) % 1.0

        self.__lh_phase = (self.__lh_phase + self.__lh_speed * dt) % (2.0 * math.pi)

        zenith, mid, horizon, star_vis, moon_vis, aurora_vis = self.__sample_sky_state()

        self.__update_weather(dt)
        self.__update_shooting_star(dt, star_vis)
        self.__update_train(dt)
        self.__update_steam_and_sparks(dt)
        self.__update_fireworks(dt, star_vis)
        self.__update_boat(dt)
        self.__update_fireflies(dt)

        # --- RENDER PASS 1: ABOVE-WATER WORLD (y = 0 .. horizon_y - 1) ---
        canvas = self.__canvas
        canvas[:] = 0.0

        self.__render_sky_and_aurora(zenith, mid, horizon, aurora_vis)
        self.__render_stars_and_shooting_star(star_vis)
        moon_x, moon_y = self.__render_moon(moon_vis)
        self.__render_clouds(horizon, moon_x, moon_y, moon_vis)
        self.__render_lighthouse_beam(star_vis)
        self.__render_fireworks()
        self.__render_far_mountains_and_islet(horizon, star_vis)
        self.__render_viaduct_and_signal(horizon)
        self.__render_train_and_steam(horizon)
        self.__render_headland_village_and_lighthouse(horizon, star_vis)

        # --- RENDER PASS 2: REAL-TIME RIPPLED WATER REFLECTION (y = horizon_y .. h - 1) ---
        self.__render_water_reflection(horizon, moon_x, moon_vis)

        # --- RENDER PASS 3: FOREGROUND OVERLAYS (boat, rain, splashes, fireflies) ---
        self.__render_boat()
        self.__render_rain_and_splashes()
        self.__render_fireflies(star_vis)

        frame = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __sample_sky_state(self):
        p = self.__cycle_phase
        kfs = self._SKY_KEYFRAMES
        for i in range(len(kfs) - 1):
            p0, z0, m0, h0, s0, mn0, a0 = kfs[i]
            p1, z1, m1, h1, s1, mn1, a1 = kfs[i + 1]
            if p0 <= p <= p1:
                u = (p - p0) / max(1e-6, p1 - p0)
                u = u * u * (3.0 - 2.0 * u)
                zenith = np.array(z0, dtype=np.float64) * (1.0 - u) + np.array(z1, dtype=np.float64) * u
                mid = np.array(m0, dtype=np.float64) * (1.0 - u) + np.array(m1, dtype=np.float64) * u
                horizon = np.array(h0, dtype=np.float64) * (1.0 - u) + np.array(h1, dtype=np.float64) * u
                star_vis = s0 * (1.0 - u) + s1 * u
                moon_vis = mn0 * (1.0 - u) + mn1 * u
                aurora_vis = a0 * (1.0 - u) + a1 * u
                return zenith, mid, horizon, star_vis, moon_vis, aurora_vis
        _, z, m, h, s, mn, a = kfs[0]
        return (
            np.array(z, dtype=np.float64),
            np.array(m, dtype=np.float64),
            np.array(h, dtype=np.float64),
            s, mn, a,
        )

    def __update_weather(self, dt: float):
        if not self.__show_weather:
            self.__rain_intensity = 0.0
            return

        self.__rain_timer -= dt
        if self.__rain_timer <= 0.0:
            if self.__rain_target > 0.0:
                self.__rain_target = 0.0
                self.__rain_timer = random.uniform(45.0, 85.0)
            else:
                if not self.__fw_rockets and not self.__fw_sparks and random.random() < 0.55:
                    self.__rain_target = random.uniform(0.45, 0.85)
                    self.__rain_timer = random.uniform(14.0, 22.0)
                else:
                    self.__rain_timer = random.uniform(20.0, 35.0)

        self.__rain_intensity += (self.__rain_target - self.__rain_intensity) * min(1.0, dt * 0.45)
        if self.__rain_intensity < 0.01 and self.__rain_target == 0.0:
            self.__rain_intensity = 0.0

        if self.__rain_intensity > 0.03:
            target_drops = int(self.__w * 0.38 * self.__rain_intensity)
            while len(self.__raindrops) < target_drops:
                self.__raindrops.append({
                    'x': random.uniform(-4.0, self.__w + 4.0),
                    'y': random.uniform(-4.0, float(self.__h)),
                    'speed': random.uniform(26.0, 38.0),
                    'alpha': random.uniform(0.35, 0.75),
                })

        new_drops: list[dict[str, float]] = []
        for drop in self.__raindrops:
            drop['x'] -= drop['speed'] * 0.24 * dt
            drop['y'] += drop['speed'] * dt
            if drop['y'] < self.__h + 2:
                if (
                    drop['y'] >= self.__horizon_y
                    and random.random() < 0.055 * self.__rain_intensity
                    and len(self.__splashes) < 12
                ):
                    self.__splashes.append({
                        'x': drop['x'],
                        'y': random.uniform(float(self.__horizon_y + 1), float(self.__h - 1)),
                        'age': 0.0,
                        'max_age': random.uniform(0.35, 0.65),
                    })
                new_drops.append(drop)
            elif self.__rain_intensity > 0.03:
                drop['x'] = random.uniform(0.0, self.__w + 8.0)
                drop['y'] = random.uniform(-6.0, -1.0)
                new_drops.append(drop)
        self.__raindrops = new_drops

        alive_splashes: list[dict[str, float]] = []
        for sp in self.__splashes:
            sp['age'] += dt
            if sp['age'] < sp['max_age']:
                alive_splashes.append(sp)
        self.__splashes = alive_splashes

    def __update_shooting_star(self, dt: float, star_vis: float):
        if self.__shooting_star is not None:
            ss = self.__shooting_star
            ss['age'] += dt
            ss['x'] += ss['vx'] * dt
            ss['y'] += ss['vy'] * dt
            if ss['age'] >= ss['life']:
                self.__shooting_star = None
                self.__next_shooting_star = random.uniform(9.0, 19.0)
        else:
            self.__next_shooting_star -= dt
            if self.__next_shooting_star <= 0.0:
                if star_vis > 0.45 and self.__rain_intensity < 0.2:
                    direction = random.choice([-1.0, 1.0])
                    start_x = random.uniform(self.__w * 0.15, self.__w * 0.78)
                    start_y = random.uniform(0.5, max(2.0, self.__horizon_y * 0.28))
                    self.__shooting_star = {
                        'x': start_x,
                        'y': start_y,
                        'vx': direction * random.uniform(22.0, 34.0),
                        'vy': random.uniform(7.0, 13.0),
                        'age': 0.0,
                        'life': random.uniform(0.45, 0.75),
                    }
                else:
                    self.__next_shooting_star = 4.0

    def __update_train(self, dt: float):
        if self.__signal_timer > 0.0:
            self.__signal_timer -= dt
            if self.__signal_timer <= 0.0 and self.__train is None:
                self.__signal_state = 'amber'

        if self.__train is None:
            self.__train_cooldown -= dt
            if self.__train_cooldown <= 0.0:
                self.__spawn_train(initial=False)
            elif self.__train_cooldown < 1.8:
                self.__signal_state = 'green'
            return

        tr = self.__train
        tr['head_x'] += tr['dir'] * tr['speed'] * dt

        if tr['kind'] == 'steam':
            stack_x = tr['head_x'] - tr['dir'] * 1.4
            visible_on_bridge = -2.0 <= stack_x <= self.__tunnel_x + 0.5
            tr['steam_accum'] += dt * tr['speed'] * 1.1
            if visible_on_bridge and tr['steam_accum'] >= 1.0:
                tr['steam_accum'] = 0.0
                self.__steam_puffs.append({
                    'x': stack_x,
                    'y': float(self.__deck_y - 4.2),
                    'vx': -tr['dir'] * random.uniform(1.6, 2.8) - 0.5,
                    'vy': random.uniform(-2.7, -1.7),
                    'age': 0.0,
                    'life': random.uniform(1.5, 2.5),
                    'radius': random.uniform(0.85, 1.25),
                })
        elif tr['kind'] == 'electric':
            tr['spark_cooldown'] -= dt
            if tr['spark_cooldown'] <= 0.0:
                tr['spark_cooldown'] = random.uniform(1.1, 2.8)
                offset = random.uniform(4.0, max(5.0, tr['total_len'] - 4.0))
                sx = tr['head_x'] - tr['dir'] * offset
                if 1.0 <= sx <= self.__tunnel_x - 1.0:
                    self.__pantograph_sparks.append({
                        'x': sx,
                        'y': float(self.__deck_y - 3.3),
                        'age': 0.0,
                        'life': random.uniform(0.12, 0.22),
                    })

        tail_x = tr['head_x'] - tr['dir'] * tr['total_len']
        if tr['dir'] == 1:
            if tr['head_x'] >= self.__tunnel_x - 1.0:
                self.__signal_state = 'red'
                self.__signal_timer = 4.5
            if tail_x > self.__tunnel_x + 8.0:
                self.__train = None
                self.__train_cooldown = random.uniform(5.5, 10.5) / self.__train_frequency
        else:
            if tail_x < self.__tunnel_x - 1.0 and self.__signal_state == 'green':
                self.__signal_state = 'red'
                self.__signal_timer = 4.5
            if tail_x < -10.0:
                self.__train = None
                self.__train_cooldown = random.uniform(5.5, 10.5) / self.__train_frequency

    def __update_steam_and_sparks(self, dt: float):
        alive_puffs: list[dict[str, Any]] = []
        for puff in self.__steam_puffs:
            puff['age'] += dt
            if puff['age'] < puff['life']:
                puff['x'] += puff['vx'] * dt
                puff['y'] += puff['vy'] * dt
                puff['vx'] *= (1.0 - 0.65 * dt)
                puff['vy'] *= (1.0 - 0.55 * dt)
                puff['radius'] += 0.85 * dt
                alive_puffs.append(puff)
        self.__steam_puffs = alive_puffs

        alive_sparks: list[dict[str, Any]] = []
        for sp in self.__pantograph_sparks:
            sp['age'] += dt
            if sp['age'] < sp['life']:
                alive_sparks.append(sp)
        self.__pantograph_sparks = alive_sparks

    def __update_fireworks(self, dt: float, star_vis: float):
        self.__fw_flash = max(0.0, self.__fw_flash - dt * 2.8)

        if self.__show_fireworks:
            self.__next_firework -= dt
            if self.__next_firework <= 0.0:
                if star_vis > 0.42 and self.__rain_intensity < 0.15:
                    if self.__fw_salvo_remaining <= 0:
                        self.__fw_salvo_remaining = random.randint(2, 3)
                    self.__launch_firework()
                    self.__fw_salvo_remaining -= 1
                    if self.__fw_salvo_remaining > 0:
                        self.__next_firework = random.uniform(1.2, 2.3)
                    else:
                        self.__next_firework = random.uniform(26.0, 42.0)
                else:
                    self.__next_firework = 5.0

        alive_rockets: list[dict[str, Any]] = []
        for r in self.__fw_rockets:
            r['age'] += dt
            r['prev_x'] = r['x']
            r['prev_y'] = r['y']
            r['x'] += r['vx'] * dt
            r['y'] += r['vy'] * dt
            r['vy'] += 9.5 * dt
            if r['y'] <= r['apex_y'] or r['vy'] >= -1.0:
                self.__burst_firework(r)
            else:
                alive_rockets.append(r)
        self.__fw_rockets = alive_rockets

        alive_sparks: list[dict[str, Any]] = []
        for sp in self.__fw_sparks:
            sp['age'] += dt
            if sp['age'] < sp['life']:
                sp['prev_x'] = sp['x']
                sp['prev_y'] = sp['y']
                sp['x'] += sp['vx'] * dt
                sp['y'] += sp['vy'] * dt
                sp['vx'] *= (1.0 - 1.35 * dt)
                sp['vy'] = sp['vy'] * (1.0 - 1.30 * dt) + 4.4 * dt
                alive_sparks.append(sp)
        self.__fw_sparks = alive_sparks

    def __launch_firework(self):
        launch_x = random.uniform(self.__w * 0.46, self.__w * 0.76)
        apex_x = random.uniform(self.__w * 0.36, self.__w * 0.72)
        apex_y = random.uniform(max(2.5, self.__horizon_y * 0.18), max(4.0, self.__horizon_y * 0.40))
        flight_t = random.uniform(0.75, 1.05)
        start_y = float(self.__horizon_y - 2)
        vy = (apex_y - start_y - 0.5 * 9.5 * flight_t * flight_t) / flight_t
        vx = (apex_x - launch_x) / flight_t
        pal = random.choice(self._FIREWORK_PALETTES)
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
        self.__fw_flash_color = np.array(core_col, dtype=np.float64)

        # Delicate hanabi spray with wide outer chrysanthemum ring + inner pistil ring
        count = 20 if self.__w >= 48 else 12
        max_spd = max(7.0, min(self.__w, self.__h) * 0.48)
        for i in range(count):
            angle = (2.0 * math.pi * i / count) + random.uniform(-0.12, 0.12)
            ring = 1.0 if i % 3 != 0 else 0.52
            spd = max_spd * ring * random.uniform(0.82, 1.12)
            self.__fw_sparks.append({
                'x': cx,
                'y': cy,
                'prev_x': cx,
                'prev_y': cy,
                'vx': math.cos(angle) * spd,
                'vy': math.sin(angle) * spd * 0.78,
                'age': 0.0,
                'life': random.uniform(1.15, 1.85),
                'core_col': np.array(core_col, dtype=np.float64),
                'tail_col': np.array(tail_col, dtype=np.float64),
                'twinkle': random.uniform(0.0, 2.0 * math.pi),
            })

    def __update_boat(self, dt: float):
        if self.__boat is not None:
            b = self.__boat
            b['x'] += b['dir'] * b['speed'] * dt
            if (b['dir'] == 1 and b['x'] > self.__w + 7.0) or (b['dir'] == -1 and b['x'] < -7.0):
                self.__boat = None
                self.__next_boat = random.uniform(18.0, 34.0)
        else:
            self.__next_boat -= dt
            if self.__next_boat <= 0.0:
                direction = random.choice([-1, 1])
                start_x = -6.0 if direction == 1 else float(self.__w + 6.0)
                base_y = self.__horizon_y + max(2.0, self.__water_h * random.uniform(0.38, 0.56))
                self.__boat = {
                    'x': start_x,
                    'y': min(float(self.__h - 3), base_y),
                    'dir': direction,
                    'speed': random.uniform(1.6, 2.4) * (self.__w / 64.0),
                    'bob_phase': random.uniform(0.0, 2.0 * math.pi),
                }

    def __update_fireflies(self, dt: float):
        for ff in self.__fireflies:
            ff['vx'] += random.uniform(-2.2, 2.2) * dt
            ff['vy'] += random.uniform(-1.4, 1.4) * dt
            ff['vx'] = max(-1.8, min(1.8, ff['vx']))
            ff['vy'] = max(-0.9, min(0.9, ff['vy']))
            ff['x'] += ff['vx'] * dt
            ff['y'] += ff['vy'] * dt
            if ff['x'] < 0.5:
                ff['x'] = 0.5
                ff['vx'] = abs(ff['vx'])
            elif ff['x'] > self.__w * 0.52:
                ff['x'] = self.__w * 0.52
                ff['vx'] = -abs(ff['vx'])
            min_y = max(2.0, float(self.__deck_y - 2))
            max_y = float(self.__h - 1.5)
            if ff['y'] < min_y:
                ff['y'] = min_y
                ff['vy'] = abs(ff['vy'])
            elif ff['y'] > max_y:
                ff['y'] = max_y
                ff['vy'] = -abs(ff['vy'])

    # ------------------------------------------------------------------
    # RENDERING LAYERS
    # ------------------------------------------------------------------

    def __render_sky_and_aurora(self, zenith: np.ndarray, mid: np.ndarray,
                                horizon: np.ndarray, aurora_vis: float):
        sky_h = self.__horizon_y
        t = self.__sky_t

        upper_u = np.clip(t * 2.0, 0.0, 1.0)
        lower_u = np.clip((t - 0.5) * 2.0, 0.0, 1.0)
        upper = zenith * (1.0 - upper_u[:, :, np.newaxis]) + mid * upper_u[:, :, np.newaxis]
        lower = mid * (1.0 - lower_u[:, :, np.newaxis]) + horizon * lower_u[:, :, np.newaxis]
        grad = np.where((t < 0.5)[:, :, np.newaxis], upper, lower)
        self.__canvas[:sky_h, :, :] = grad

        # Flowing northern aurora curtains during Aurora Watch phase
        if aurora_vis > 0.02 and self.__rain_intensity < 0.65:
            au_h = max(3, int(sky_h * 0.68))
            ay = self.__sky_y[:au_h, :]
            ax = self.__sky_x[:au_h, :]
            now = self.__time

            nx = ax / max(1.0, float(self.__w))
            ny = ay / max(1.0, float(au_h))

            # Two layered shimmering curtains with vertical ray striations
            c1_y = 0.44 + 0.19 * np.sin(nx * 5.2 + now * 0.28)
            c2_y = 0.28 + 0.15 * np.sin(nx * 7.8 - now * 0.21 + 1.4)
            rays1 = np.clip(0.45 + 0.55 * np.sin(nx * 19.0 + now * 0.65 + np.sin(nx * 5.0) * 2.0), 0.0, 1.0)
            rays2 = np.clip(0.40 + 0.60 * np.sin(nx * 27.0 - now * 0.82 + 0.8), 0.0, 1.0)

            env1 = np.exp(-((ny - c1_y) / 0.30) ** 2) * rays1
            env2 = np.exp(-((ny - c2_y) / 0.24) ** 2) * rays2 * 0.65
            # Graceful horizontal arch envelope so aurora frames the whole bay
            horiz_env = 0.55 + 0.45 * np.sin(nx * math.pi)
            rain_atten = max(0.0, 1.0 - self.__rain_intensity * 1.1)
            intensity = np.clip((env1 + env2) * horiz_env, 0.0, 1.35) * aurora_vis * rain_atten * 0.66

            # Luminous emerald lower edge sweeping upward into violet-magenta upper rays
            emerald = np.array([32.0, 225.0, 158.0])
            violet = np.array([150.0, 68.0, 232.0])
            blend = np.clip((0.72 - ny) * 1.35, 0.0, 1.0)[:, :, np.newaxis]
            au_col = emerald * (1.0 - blend) + violet * blend
            self.__canvas[:au_h, :, :] += au_col * intensity[:, :, np.newaxis]

    def __render_stars_and_shooting_star(self, star_vis: float):
        effective_vis = star_vis * (1.0 - 0.78 * self.__rain_intensity)
        if effective_vis <= 0.03:
            return

        now = self.__time
        canvas = self.__canvas
        for st in self.__stars:
            twinkle = 0.60 + 0.40 * math.sin(now * st['speed'] + st['phase'])
            b = st['base_b'] * twinkle * effective_vis
            canvas[st['y'], st['x']] += st['color'] * b

        if self.__shooting_star is not None:
            ss = self.__shooting_star
            frac = ss['age'] / ss['life']
            fade = math.sin(frac * math.pi) * effective_vis
            speed = math.hypot(ss['vx'], ss['vy'])
            if speed > 0.1 and fade > 0.02:
                ux = ss['vx'] / speed
                uy = ss['vy'] / speed
                tail_len = 6.0 if self.__w >= 48 else 3.2
                steps = 10
                for s in range(steps):
                    u = s / float(steps - 1)
                    px = ss['x'] - ux * u * tail_len
                    py = ss['y'] - uy * u * tail_len
                    b = ((1.0 - u) ** 1.55) * fade
                    col = (245.0 * b, 250.0 * b, 255.0 * b)
                    self.__add_subpixel(px, py, col, max_y=self.__horizon_y)

    def __render_moon(self, moon_vis: float) -> tuple[float, float]:
        mx = self.__moon_base_x + math.sin(self.__cycle_phase * 2.0 * math.pi) * (self.__w * 0.05)
        my = self.__moon_base_y + math.cos(self.__cycle_phase * 2.0 * math.pi) * 0.8

        vis = moon_vis * (1.0 - 0.68 * self.__rain_intensity)
        if vis <= 0.02:
            return mx, my

        sky_h = self.__horizon_y
        dx = self.__sky_x - mx
        dy = self.__sky_y - my
        dist = np.sqrt(dx * dx + dy * dy)
        r = self.__moon_radius

        halo_r = max(3.5, r * 3.9)
        halo = np.exp(-(dist * dist) / (halo_r * halo_r)) * 0.28 * vis
        halo_col = np.array([145.0, 170.0, 225.0])
        self.__canvas[:sky_h, :, :] += halo[:, :, np.newaxis] * halo_col

        disk = np.clip((r + 0.55 - dist) / 1.0, 0.0, 1.0)
        if abs(self.__moon_crescent) > 0.05:
            sh_dx = dx - self.__moon_crescent * r * 1.08
            sh_dy = dy + r * 0.14
            sh_dist = np.sqrt(sh_dx * sh_dx + sh_dy * sh_dy)
            lit = np.clip((sh_dist - r * 0.86) / 0.82, 0.12, 1.0)
            disk = disk * lit
        else:
            # Subtle lunar maria shading on a full moon so it has texture rather than a flat blob
            mare = 0.90 + 0.10 * np.sin(dx * 1.3 + 0.4) * np.cos(dy * 1.4 - 0.2)
            disk = disk * mare

        moon_col = np.array([252.0, 245.0, 218.0]) * vis
        alpha = disk[:, :, np.newaxis]
        self.__canvas[:sky_h, :, :] = (
            self.__canvas[:sky_h, :, :] * (1.0 - alpha * 0.88) + moon_col * alpha
        )
        return mx, my

    def __render_clouds(self, horizon_col: np.ndarray, moon_x: float, moon_y: float, moon_vis: float):
        sky_h = self.__horizon_y
        sx = self.__sky_x
        sy = self.__sky_y
        now = self.__time

        ny = sy / max(1.0, float(sky_h))
        band = np.exp(-((ny - 0.42) / 0.23) ** 2)
        drift1 = sx * 0.14 - now * 0.24
        drift2 = sx * 0.29 - now * 0.42
        wisp = (
            0.55 * np.sin(drift1 + np.sin(sy * 0.55) * 0.9)
            + 0.45 * np.sin(drift2 + sy * 0.85)
        )
        cloud_density = np.clip((wisp - 0.14) * 0.62, 0.0, 1.0) * band
        cloud_density = np.clip(cloud_density * (0.44 + 0.55 * self.__rain_intensity), 0.0, 0.68)

        moon_dist_sq = (sx - moon_x) ** 2 + (sy - moon_y) ** 2
        lunar_rim = np.exp(-moon_dist_sq / max(18.0, (self.__w * 0.16) ** 2)) * moon_vis * 0.52
        cloud_rgb = (
            horizon_col * 0.42
            + np.array([24.0, 32.0, 54.0])
            + np.array([150.0, 168.0, 210.0]) * lunar_rim[:, :, np.newaxis]
        )

        if self.__fw_flash > 0.02:
            fx, fy = self.__fw_flash_pos
            f_dist_sq = (sx - fx) ** 2 + (sy - fy) ** 2
            f_glow = np.exp(-f_dist_sq / max(36.0, (self.__w * 0.24) ** 2)) * self.__fw_flash * 0.62
            cloud_rgb = cloud_rgb + self.__fw_flash_color * f_glow[:, :, np.newaxis]

        a = cloud_density[:, :, np.newaxis]
        self.__canvas[:sky_h, :, :] = self.__canvas[:sky_h, :, :] * (1.0 - a * 0.52) + cloud_rgb * a

    def __render_lighthouse_beam(self, star_vis: float):
        """Render a crisp 3D-projected rotating volumetric lighthouse beam."""
        sky_h = self.__horizon_y
        lx = float(self.__lh_x)
        ly = float(self.__lh_lantern_y)

        phi = self.__lh_phase
        cos_p = math.cos(phi)
        sin_p = math.sin(phi)

        night_boost = 0.46 + 0.54 * star_vis + 0.18 * self.__rain_intensity
        beam_col = np.array([255.0, 236.0, 158.0])

        dx = self.__sky_x - lx
        dy = self.__sky_y - ly

        for sign, strength in ((1.0, 1.0), (-1.0, 0.44)):
            dir_x = sign * cos_p
            if abs(dir_x) < 0.08:
                continue

            beam_len = max(12.0, self.__w * 0.72 * abs(dir_x))
            tilt_y = 0.06 + 0.07 * sign * sin_p
            norm = math.hypot(dir_x, tilt_y)
            ux = dir_x / norm
            uy = tilt_y / norm

            along = dx * ux + dy * uy
            perp = np.abs(-dx * uy + dy * ux)

            cone_half = 0.48 + np.maximum(0.0, along) * 0.125
            in_front = along > 0.2
            radial_fade = np.exp(-(perp * perp) / np.maximum(0.22, cone_half * cone_half))
            len_fade = np.exp(-np.maximum(0.0, along) / max(5.0, beam_len * 0.62))
            beam = np.where(in_front, radial_fade * len_fade, 0.0)

            alpha = beam * 0.48 * strength * night_boost
            self.__canvas[:sky_h, :, :] += beam_col * alpha[:, :, np.newaxis]

    def __render_fireworks(self):
        sky_h = self.__horizon_y
        for r in self.__fw_rockets:
            self.__add_subpixel(r['x'], r['y'], (255.0, 228.0, 138.0), max_y=sky_h)
            mx = 0.5 * (r['x'] + r['prev_x'])
            my = 0.5 * (r['y'] + r['prev_y'])
            self.__add_subpixel(mx, my, (185.0, 118.0, 52.0), max_y=sky_h)

        now = self.__time
        for sp in self.__fw_sparks:
            u = sp['age'] / sp['life']
            fade = max(0.0, (1.0 - u) ** 1.25)
            glitter = 1.0 if u < 0.52 else (0.50 + 0.50 * math.sin(now * 26.0 + sp['twinkle']))
            col = sp['core_col'] * (1.0 - u) + sp['tail_col'] * u
            # Delicate glowing spark head + soft willow trailing streak
            head_rgb = (
                float(col[0] * fade * glitter * 0.92),
                float(col[1] * fade * glitter * 0.92),
                float(col[2] * fade * glitter * 0.92),
            )
            self.__add_subpixel(sp['x'], sp['y'], head_rgb, max_y=sky_h)
            tail_rgb = (head_rgb[0] * 0.42, head_rgb[1] * 0.42, head_rgb[2] * 0.42)
            self.__add_subpixel(sp['prev_x'], sp['prev_y'], tail_rgb, max_y=sky_h)

        if self.__fw_flash > 0.25:
            fx, fy = self.__fw_flash_pos
            dx = self.__sky_x - fx
            dy = self.__sky_y - fy
            bloom = np.exp(-(dx * dx + dy * dy) / 16.0) * (self.__fw_flash - 0.25) * 0.40
            self.__canvas[:sky_h, :, :] += self.__fw_flash_color * bloom[:, :, np.newaxis]

    def __render_far_mountains_and_islet(self, horizon_col: np.ndarray, star_vis: float):
        sky_h = self.__horizon_y
        # Atmospheric perspective: mountain crests sit in twilight indigo, while lower
        # slopes melt into a gentle luminous coastal sea-mist so viaduct arches pop crisply!
        mtn_dark = horizon_col * 0.22 + np.array([10.0, 15.0, 30.0])
        sea_mist = horizon_col * 0.62 + np.array([14.0, 26.0, 44.0])
        haze = self.__far_mtn_haze[:, :, np.newaxis]
        mtn_rgb = mtn_dark * (1.0 - haze * 0.72) + sea_mist * (haze * 0.72)
        self.__canvas[:sky_h, :, :] = np.where(
            self.__far_mtn_mask[:, :, np.newaxis],
            mtn_rgb,
            self.__canvas[:sky_h, :, :],
        )

        # Left rocky shrine islet + single tiny warm lantern
        islet_col = horizon_col * 0.12 + np.array([8.0, 10.0, 20.0])
        self.__canvas[:sky_h, :, :][self.__islet_mask] = islet_col

        lx, ly = self.__shrine_lantern_pos
        flicker = 0.84 + 0.16 * math.sin(self.__time * 4.3 + 1.1)
        lantern_glow = (0.65 + 0.35 * star_vis) * flicker
        self.__canvas[ly, lx] = np.array([255.0, 148.0, 50.0]) * lantern_glow
        for ox, oy in ((-1, 0), (1, 0), (0, -1)):
            nx, ny = lx + ox, ly + oy
            if 0 <= nx < self.__w and 0 <= ny < sky_h:
                self.__canvas[ny, nx] += np.array([52.0, 26.0, 8.0]) * lantern_glow

    def __render_viaduct_and_signal(self, horizon_col: np.ndarray):
        sky_h = self.__horizon_y
        # Deep sculpted stone arches standing in crisp contrast against the misty sea horizon
        base_stone = horizon_col * 0.08 + np.array([9.0, 12.0, 21.0])
        hi_stone = horizon_col * 0.16 + np.array([24.0, 30.0, 46.0])

        mask = self.__viaduct_mask
        shade = self.__viaduct_shade[:, :, np.newaxis]
        stone_rgb = base_stone * (1.0 - shade * 0.52) + hi_stone * (shade * 0.52)
        self.__canvas[:sky_h, :, :] = np.where(mask[:, :, np.newaxis], stone_rgb, self.__canvas[:sky_h, :, :])

        # Warm sodium-amber bridge lamps nestled along the parapet (drawn behind train)
        lamp_y = self.__deck_y - 1
        if 0 <= lamp_y < sky_h:
            for i, lx in enumerate(self.__viaduct_lamps):
                pulse = 0.88 + 0.12 * math.sin(self.__time * 2.1 + i * 1.7)
                self.__canvas[lamp_y, lx] = np.maximum(
                    self.__canvas[lamp_y, lx],
                    np.array([240.0, 168.0, 74.0]) * pulse,
                )
                for ox, oy, wgt in ((-1, 0, 0.20), (1, 0, 0.20), (0, 1, 0.28), (0, -1, 0.16)):
                    nx, ny = lx + ox, lamp_y + oy
                    if 0 <= nx < self.__w and 0 <= ny < sky_h:
                        self.__canvas[ny, nx] += np.array([175.0, 112.0, 40.0]) * wgt * pulse

        # Railway signal lamp right beside the cliff tunnel entrance
        sx, sy = self.__signal_x, self.__signal_y
        if 0 <= sx < self.__w and 0 <= sy < sky_h:
            for py in range(sy + 1, self.__deck_y):
                self.__canvas[py, sx] = np.array([14.0, 16.0, 24.0])
            if self.__signal_state == 'green':
                sig_col = np.array([58.0, 248.0, 132.0])
            elif self.__signal_state == 'red':
                sig_col = np.array([255.0, 46.0, 52.0])
            else:
                sig_col = np.array([245.0, 175.0, 55.0])
            self.__canvas[sy, sx] = sig_col
            for ox, oy in ((-1, 0), (0, -1), (0, 1)):
                nx, ny = sx + ox, sy + oy
                if 0 <= nx < self.__w and 0 <= ny < sky_h:
                    self.__canvas[ny, nx] += sig_col * 0.20

    def __render_train_and_steam(self, horizon_col: np.ndarray):
        sky_h = self.__horizon_y
        deck_y = self.__deck_y
        tunnel_clip = float(self.__tunnel_x) + 0.4

        # 1. Curling moonlit steam puffs rising from the locomotive stack
        if self.__steam_puffs:
            sx = self.__sky_x
            sy = self.__sky_y
            vis_mask = (sx <= tunnel_clip)[:, :, np.newaxis]
            for puff in self.__steam_puffs:
                u = puff['age'] / puff['life']
                fade = math.sin(min(1.0, u * 4.5) * math.pi * 0.5) * ((1.0 - u) ** 1.35)
                r = puff['radius']
                d2 = (sx - puff['x']) ** 2 + (sy - puff['y']) ** 2
                blob = np.exp(-d2 / max(0.38, r * r)) * fade * 0.56
                warm = max(0.0, 1.0 - u * 3.0)
                col = (
                    np.array([250.0, 165.0, 82.0]) * warm
                    + (horizon_col * 0.35 + np.array([150.0, 170.0, 208.0])) * (1.0 - warm)
                )
                self.__canvas[:sky_h, :, :] += np.where(vis_mask, col * blob[:, :, np.newaxis], 0.0)

        # 2. Active train consist
        tr = self.__train
        if tr is not None:
            direction = tr['dir']
            head_x = tr['head_x']
            small = (self.__w < 48) or (self.__h < 24)

            # Volumetric golden headlight cone projecting ahead along the viaduct
            hl_x = head_x
            hl_y = float(deck_y - (1.8 if not small else 1.2))
            beam_len = 16.0 if not small else 9.0
            sx = self.__sky_x
            sy = self.__sky_y
            along = (sx - hl_x) * direction
            perp = np.abs(sy - hl_y - np.maximum(0.0, along) * 0.03)
            cone_w = 0.55 + np.maximum(0.0, along) * 0.145
            in_cone = (along > -0.2) & (along < beam_len) & (sx <= tunnel_clip)
            cone = np.where(
                in_cone,
                np.exp(-(perp * perp) / np.maximum(0.25, cone_w * cone_w))
                * np.exp(-np.maximum(0.0, along) / (beam_len * 0.48)),
                0.0,
            )
            hl_col = (
                np.array([255.0, 234.0, 168.0])
                if tr['kind'] != 'electric'
                else np.array([220.0, 242.0, 255.0])
            )
            self.__canvas[:sky_h, :, :] += hl_col * (cone * 0.62)[:, :, np.newaxis]

            # Dynamic per-carriage warm bounce light illuminating the stone viaduct arches below!
            loco_len = tr['loco_len']
            gap = tr['gap']
            car_spans: list[tuple[float, float]] = []
            cur_off = loco_len + (gap if loco_len > 0 else 0)
            for car in tr['cars']:
                c_start = head_x - direction * cur_off
                c_end = head_x - direction * (cur_off + car['length'] - 1)
                car_spans.append((min(c_start, c_end), max(c_start, c_end)))
                cur_off += car['length'] + gap

            arch_y0 = deck_y
            arch_y1 = min(sky_h, deck_y + 3)
            bounce_rgb = (
                np.array([92.0, 54.0, 18.0])
                if tr['kind'] != 'electric'
                else np.array([62.0, 74.0, 92.0])
            )
            for x_lo, x_hi in car_spans:
                if x_hi < -1.0 or x_lo > tunnel_clip + 1.0:
                    continue
                for ay in range(arch_y0, arch_y1):
                    falloff_y = 1.0 - (ay - arch_y0) * 0.36
                    for ax in range(max(0, int(x_lo) - 1), min(self.__tunnel_x + 1, int(x_hi) + 2)):
                        if self.__viaduct_mask[ay, ax]:
                            edge_d = min(ax - x_lo, x_hi - ax)
                            env = max(0.0, min(1.0, (edge_d + 1.2) / 1.8))
                            self.__canvas[ay, ax] += bounce_rgb * env * falloff_y

            # Sub-pixel anti-aliased train silhouette + glowing windows
            cursor = 0
            roof_y = deck_y - (3 if not small else 2)
            win_y = deck_y - (2 if not small else 1)
            hull_y = deck_y - 1

            if loco_len > 0:
                if tr['kind'] == 'steam':
                    for i in range(loco_len):
                        wx = head_x - direction * i
                        if wx > tunnel_clip:
                            continue
                        if not small and i == 1 and roof_y - 1 >= 0:
                            self.__blit_col_subpixel(wx, roof_y - 1, (26.0, 30.0, 44.0), 1.0, tunnel_clip)
                        if i >= loco_len - 3:
                            if not small and roof_y - 1 >= 0:
                                self.__blit_col_subpixel(wx, roof_y - 1, (32.0, 38.0, 54.0), 1.0, tunnel_clip)
                            self.__blit_col_subpixel(wx, roof_y, (18.0, 21.0, 32.0), 1.0, tunnel_clip)
                        else:
                            self.__blit_col_subpixel(wx, roof_y, (26.0, 31.0, 46.0), 0.92, tunnel_clip)

                        if i == 0:
                            self.__blit_col_subpixel(wx, win_y, (255.0, 248.0, 215.0), 1.0, tunnel_clip)
                        elif i == loco_len - 2:
                            fb = 0.80 + 0.20 * math.sin(self.__time * 9.5)
                            self.__blit_col_subpixel(wx, win_y, (255.0 * fb, 142.0 * fb, 44.0 * fb), 1.0, tunnel_clip)
                        else:
                            self.__blit_col_subpixel(wx, win_y, (16.0, 19.0, 29.0), 1.0, tunnel_clip)
                        self.__blit_col_subpixel(wx, hull_y, (11.0, 13.0, 22.0), 1.0, tunnel_clip)
                else:
                    for i in range(loco_len):
                        wx = head_x - direction * i
                        if wx > tunnel_clip:
                            continue
                        if i > 0:
                            self.__blit_col_subpixel(wx, roof_y, (36.0, 44.0, 62.0), 1.0, tunnel_clip)
                        if i == 0:
                            self.__blit_col_subpixel(wx, win_y, (242.0, 250.0, 255.0), 1.0, tunnel_clip)
                        elif i == 1:
                            self.__blit_col_subpixel(wx, win_y, (185.0, 234.0, 255.0), 1.0, tunnel_clip)
                        elif i % 2 == 1 and i < loco_len - 1:
                            self.__blit_col_subpixel(wx, win_y, (248.0, 228.0, 168.0), 1.0, tunnel_clip)
                        else:
                            self.__blit_col_subpixel(wx, win_y, (20.0, 25.0, 38.0), 1.0, tunnel_clip)
                        self.__blit_col_subpixel(wx, hull_y, (14.0, 17.0, 28.0), 1.0, tunnel_clip)
                cursor += loco_len + gap

            for c_idx, car in enumerate(tr['cars']):
                clen = car['length']
                wins = car['windows']
                is_last_car = (c_idx == len(tr['cars']) - 1)
                for i in range(clen):
                    wx = head_x - direction * (cursor + i)
                    if wx > tunnel_clip:
                        continue
                    if not small:
                        roof_alpha = 0.72 if (i == 0 or i == clen - 1) else 1.0
                        self.__blit_col_subpixel(wx, roof_y, (28.0, 34.0, 50.0), roof_alpha, tunnel_clip)

                    is_railcar_head = (tr['kind'] == 'railcar' and i == 0)
                    is_tail_lamp = is_last_car and (i == clen - 1)
                    if is_railcar_head:
                        self.__blit_col_subpixel(wx, win_y, (255.0, 245.0, 200.0), 1.0, tunnel_clip)
                    elif is_tail_lamp:
                        self.__blit_col_subpixel(wx, win_y, (255.0, 44.0, 48.0), 1.0, tunnel_clip)
                        self.__add_subpixel(wx, float(win_y), (95.0, 14.0, 16.0), max_y=sky_h)
                    elif i % 2 == 1 and (i // 2) < len(wins):
                        bright, rgb = wins[i // 2]
                        shimmer = 0.94 + 0.06 * math.sin(self.__time * 3.1 + car['flicker_phase'] + i)
                        col = (rgb[0] * bright * shimmer, rgb[1] * bright * shimmer, rgb[2] * bright * shimmer)
                        self.__blit_col_subpixel(wx, win_y, col, 1.0, tunnel_clip)
                        if not small and bright > 0.4:
                            self.__blit_col_subpixel(
                                wx, hull_y,
                                (col[0] * 0.28 + 10.0, col[1] * 0.22 + 12.0, col[2] * 0.14 + 20.0),
                                1.0, tunnel_clip,
                            )
                            continue
                    else:
                        self.__blit_col_subpixel(wx, win_y, (15.0, 18.0, 29.0), 1.0, tunnel_clip)

                    if not small:
                        self.__blit_col_subpixel(wx, hull_y, (12.0, 15.0, 24.0), 1.0, tunnel_clip)
                cursor += clen + gap

        # 3. Crisp cyan-white pantograph sparks (electric train)
        for sp in self.__pantograph_sparks:
            u = sp['age'] / sp['life']
            intensity = max(0.0, 1.0 - u)
            self.__add_subpixel(sp['x'], sp['y'], (225.0 * intensity, 248.0 * intensity, 255.0 * intensity), max_y=sky_h)
            for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0)):
                self.__add_subpixel(
                    sp['x'] + ox, sp['y'] + oy,
                    (78.0 * intensity, 140.0 * intensity, 195.0 * intensity),
                    max_y=sky_h,
                )

    def __render_headland_village_and_lighthouse(self, horizon_col: np.ndarray, star_vis: float):
        sky_h = self.__horizon_y
        canvas = self.__canvas

        # 1. Dark rocky coastal headland (occludes train cleanly as it enters the tunnel!)
        cliff_col = horizon_col * 0.09 + np.array([10.0, 13.0, 22.0])
        canvas[:sky_h, :, :][self.__headland_mask] = cliff_col

        # Sculpted stone tunnel portal arch framing the dark tunnel interior
        portal_col = horizon_col * 0.17 + np.array([28.0, 34.0, 50.0])
        canvas[:sky_h, :, :][self.__tunnel_portal_mask] = portal_col
        canvas[:sky_h, :, :][self.__tunnel_mask] = np.array([3.0, 4.0, 8.0])

        # Subtle moonlit cliff rim along the headland crest
        for x in range(max(0, self.__tunnel_x - 2), self.__w):
            ty = int(self.__headland_top[x])
            if 0 <= ty < sky_h:
                canvas[ty, x] = horizon_col * 0.18 + np.array([22.0, 28.0, 44.0])

        # 2. Terraced coastal village cottage windows
        p = self.__cycle_phase
        now = self.__time
        for vw in self.__village_windows:
            if not vw['always_on'] and (vw['sleep_start'] < p < vw['sleep_end']):
                continue
            flicker = 0.86 + 0.14 * math.sin(now * 2.4 + vw['phase'])
            vis = (0.55 + 0.45 * star_vis) * flicker * vw['base_b']
            vx, vy = vw['x'], vw['y']
            canvas[vy, vx] = vw['color'] * vis
            if vx - 1 >= 0 and not self.__tunnel_mask[vy, vx - 1]:
                canvas[vy, vx - 1] += vw['color'] * (0.14 * vis)

        # 3. Lighthouse tower & rotating pulsing Fresnel lantern
        for tx, ty, is_stripe in self.__lh_pixels:
            if 0 <= tx < self.__w and 0 <= ty < sky_h:
                if is_stripe:
                    col = horizon_col * 0.22 + np.array([82.0, 32.0, 34.0])
                else:
                    col = horizon_col * 0.28 + np.array([98.0, 102.0, 114.0])
                if tx <= self.__lh_x:
                    col = col * 1.15
                canvas[ty, tx] = col

        if 0 <= self.__lh_top_y < sky_h:
            canvas[self.__lh_top_y, self.__lh_x] = np.array([48.0, 28.0, 34.0])

        facing = max(0.0, math.sin(self.__lh_phase))
        flare = 0.60 + 0.40 * (facing ** 2.2)
        ly = self.__lh_lantern_y
        lx = self.__lh_x
        if 0 <= ly < sky_h:
            canvas[ly, lx] = np.array([255.0, 246.0, 198.0]) * min(1.0, flare * 1.15)
            if facing > 0.52:
                glint = ((facing - 0.52) / 0.48) ** 1.5
                for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = lx + ox, ly + oy
                    if 0 <= nx < self.__w and 0 <= ny < sky_h:
                        canvas[ny, nx] += np.array([255.0, 228.0, 145.0]) * (0.62 * glint)

    def __render_water_reflection(self, horizon_col: np.ndarray, moon_x: float, moon_vis: float):
        """Real-time perspective-rippled water mirroring sky + vertical shimmering light columns."""
        sky_h = self.__horizon_y
        w = self.__w
        water_h = self.__water_h
        now = self.__time

        src_y = (sky_h - 0.5) - (self.__water_y_idx + 0.5) * 1.32
        src_y = np.clip(src_y, 0.0, float(sky_h - 1))

        depth = self.__water_depth
        wy = self.__water_y_idx
        wx = self.__water_x_idx
        wave_a = np.sin(wy * 2.1 - now * 2.7 + wx * 0.17)
        wave_b = np.sin(wy * 3.9 + now * 3.6 - wx * 0.29)
        ripple_amp = 0.26 + 1.32 * (depth ** 1.15)
        ripple_dx = ripple_amp * (0.64 * wave_a + 0.36 * wave_b)
        src_x = np.clip(wx + ripple_dx, 0.0, float(w - 1))

        y0 = np.floor(src_y).astype(np.int32)
        y1 = np.minimum(sky_h - 1, y0 + 1)
        fy = (src_y - y0)[:, :, np.newaxis]

        x0 = np.floor(src_x).astype(np.int32)
        x1 = np.minimum(w - 1, x0 + 1)
        fx = (src_x - x0)[:, :, np.newaxis]

        sky_buf = self.__canvas[:sky_h, :, :]
        c00 = sky_buf[y0, x0]
        c01 = sky_buf[y0, x1]
        c10 = sky_buf[y1, x0]
        c11 = sky_buf[y1, x1]
        reflected = (
            (c00 * (1.0 - fx) + c01 * fx) * (1.0 - fy)
            + (c10 * (1.0 - fx) + c11 * fx) * fy
        )

        # Vertical shimmering light-column pass: real water stretches bright point & window
        # lights (train windows, signal lamp, village cottages, lighthouse, fireworks) into
        # glistening vertical broken ribbons across the ripples!
        sky_luma = (0.30 * sky_buf[:, :, 0] + 0.59 * sky_buf[:, :, 1] + 0.11 * sky_buf[:, :, 2]) / 255.0
        emissive_sky = sky_buf * np.clip((sky_luma - 0.36) * 2.1, 0.0, 1.0)[:, :, np.newaxis]
        # 5-tap vertical optical smear in sky space before sampling into ripples
        pad = np.pad(emissive_sky, ((2, 2), (0, 0), (0, 0)), mode='edge')
        smeared_emissive = (
            0.14 * pad[0:sky_h]
            + 0.22 * pad[1:sky_h + 1]
            + 0.28 * pad[2:sky_h + 2]
            + 0.22 * pad[3:sky_h + 3]
            + 0.14 * pad[4:sky_h + 4]
        )
        e00 = smeared_emissive[y0, x0]
        e01 = smeared_emissive[y0, x1]
        e10 = smeared_emissive[y1, x0]
        e11 = smeared_emissive[y1, x1]
        emissive_refl = (
            (e00 * (1.0 - fx) + e01 * fx) * (1.0 - fy)
            + (e10 * (1.0 - fx) + e11 * fx) * fy
        )

        sea_tint = np.array([0.66, 0.78, 0.96])
        depth_atten = (0.78 - 0.30 * depth)[:, :, np.newaxis]
        crest = 0.5 + 0.5 * np.sin(wy * 3.1 - now * 3.4 + wx * 0.22 + wave_b * 1.1)

        water = reflected * sea_tint * depth_atten * (0.82 + 0.24 * crest[:, :, np.newaxis])
        # Add vibrant warm/colored shimmering specular ribbons from bright light sources!
        glint_strip = (0.42 + 0.72 * (crest ** 1.35))[:, :, np.newaxis]
        water += emissive_refl * (0.78 - 0.26 * depth)[:, :, np.newaxis] * glint_strip

        # Deep-sea ambient floor so dark ripples keep subtle liquid motion
        deep_ambient = (horizon_col * 0.08 + np.array([4.0, 10.0, 22.0])) * (0.75 + 0.25 * crest[:, :, np.newaxis])
        water = np.maximum(water, deep_ambient)

        # Shimmering moonpath specular column dancing directly below the moon
        eff_moon = moon_vis * (1.0 - 0.72 * self.__rain_intensity)
        if eff_moon > 0.05:
            spread = 1.5 + 3.2 * depth
            moon_col_mask = np.exp(-((wx - moon_x) / spread) ** 2)
            glint_wave = np.clip(np.sin(wy * 3.6 - now * 3.9 + wx * 0.45) * 0.65 + 0.35, 0.0, 1.0) ** 2.2
            moonpath = moon_col_mask * glint_wave * eff_moon * (0.62 - 0.18 * depth)
            water += np.array([215.0, 218.0, 232.0]) * moonpath[:, :, np.newaxis]

        # Subtle shoreline seam at top water row
        shore_glint = 0.10 + 0.08 * np.sin(wx[0] * 0.7 + now * 2.2)
        water[0, :, :] = (
            water[0, :, :] * 0.84
            + (horizon_col * 0.22 + np.array([24.0, 36.0, 56.0])) * shore_glint[:, np.newaxis]
        )

        self.__canvas[sky_h:sky_h + water_h, :, :] = water

    def __render_boat(self):
        b = self.__boat
        if b is None:
            return

        w, h = self.__w, self.__h
        bx = b['x']
        by = b['y'] + 0.30 * math.sin(self.__time * 2.4 + b['bob_phase'])
        d = b['dir']
        hull_y = int(round(by))

        # Subtle pale V-wake trailing behind the boat
        for step in range(1, 5):
            wx = bx - d * (2.5 + step * 1.3)
            fade = (1.0 - step / 5.5) * 0.38
            self.__add_subpixel(wx, by + 0.35, (82.0 * fade, 102.0 * fade, 134.0 * fade), max_y=h)

        # Crisp dark boat hull silhouette + tiny hooded passenger/cabin
        hull_offsets = (-2, -1, 0, 1, 2) if w >= 48 else (-1, 0, 1)
        for ox in hull_offsets:
            px = int(round(bx + ox))
            if 0 <= px < w and self.__horizon_y <= hull_y < h:
                self.__canvas[hull_y, px] = np.array([8.0, 10.0, 18.0])

        cabin_x = int(round(bx - d * 0.6))
        if 0 <= cabin_x < w and self.__horizon_y <= hull_y - 1 < h:
            self.__canvas[hull_y - 1, cabin_x] = np.array([14.0, 16.0, 28.0])

        # Warm glowing orange-gold bow lantern + shimmering vertical reflection beneath hull
        lan_x = bx + d * (2.0 if w >= 48 else 1.2)
        lan_y = by - 0.9
        flicker = 0.88 + 0.12 * math.sin(self.__time * 6.2 + b['bob_phase'])
        lan_rgb = (255.0 * flicker, 186.0 * flicker, 72.0 * flicker)
        self.__add_subpixel(lan_x, lan_y, lan_rgb, max_y=h)
        for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0)):
            self.__add_subpixel(
                lan_x + ox, lan_y + oy,
                (76.0 * flicker, 44.0 * flicker, 14.0 * flicker),
                max_y=h,
            )
        for r_row in range(1, 5):
            ry = hull_y + r_row
            if ry >= h:
                break
            rip = 0.72 * math.sin(self.__time * 5.0 + r_row * 2.1)
            atten = (1.0 - r_row * 0.20) * (0.72 + 0.28 * math.sin(self.__time * 6.5 + r_row * 1.7))
            self.__add_subpixel(
                lan_x + rip, float(ry),
                (235.0 * atten * flicker, 138.0 * atten * flicker, 40.0 * atten * flicker),
                max_y=h,
            )

    def __render_rain_and_splashes(self):
        if self.__rain_intensity <= 0.01 and not self.__splashes:
            return
        h = self.__h
        for drop in self.__raindrops:
            a = drop['alpha'] * self.__rain_intensity * 0.65
            col = (135.0 * a, 165.0 * a, 205.0 * a)
            self.__add_subpixel(drop['x'], drop['y'], col, max_y=h)
            self.__add_subpixel(drop['x'] + 0.3, drop['y'] - 1.0, (col[0] * 0.5, col[1] * 0.5, col[2] * 0.5), max_y=h)

        for sp in self.__splashes:
            u = sp['age'] / sp['max_age']
            radius = 0.4 + u * 1.8
            fade = (1.0 - u) * 0.65
            col = (140.0 * fade, 175.0 * fade, 215.0 * fade)
            self.__add_subpixel(sp['x'] - radius, sp['y'], col, max_y=h)
            self.__add_subpixel(sp['x'] + radius, sp['y'], col, max_y=h)

    def __render_fireflies(self, star_vis: float):
        vis = (0.35 + 0.65 * star_vis) * max(0.0, 1.0 - self.__rain_intensity * 1.4)
        if vis <= 0.05:
            return
        now = self.__time
        for ff in self.__fireflies:
            pulse = max(0.0, math.sin(now * ff['speed'] + ff['phase'])) ** 2.4
            if pulse < 0.04:
                continue
            r, g, b = hsv_to_rgb(0.18, 0.72, pulse * vis * 0.85)
            self.__add_subpixel(ff['x'], ff['y'], (r * 255.0, g * 255.0, b * 255.0), max_y=self.__h)

    # ------------------------------------------------------------------
    # SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

    def __blit_col_subpixel(self, x: float, y: int, rgb: tuple[float, float, float],
                            alpha: float, clip_x: float):
        if y < 0 or y >= self.__horizon_y:
            return
        x0 = math.floor(x)
        frac = x - x0
        w0 = (1.0 - frac) * alpha
        w1 = frac * alpha
        col = np.array(rgb, dtype=np.float64)
        if 0 <= x0 < self.__w and x0 <= clip_x:
            self.__canvas[y, x0] = self.__canvas[y, x0] * (1.0 - w0) + col * w0
        x1 = x0 + 1
        if 0 <= x1 < self.__w and x1 <= clip_x:
            self.__canvas[y, x1] = self.__canvas[y, x1] * (1.0 - w1) + col * w1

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

    @classmethod
    def get_id(cls) -> str:
        return 'night_train'

    @classmethod
    def get_name(cls) -> str:
        return 'Night Train'

    @classmethod
    def get_description(cls) -> str:
        return 'Glowing train crossing a moonlit sea viaduct'
