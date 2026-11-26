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


class DeepDive(Screensaver):
    """
    Abyssal Dive — a bright-yellow retro pixel bathysphere descending endlessly
    through changing ocean depths.

    The camera descends continuously with an agile submersible whose sweeping
    twin searchlights actively illuminate dark canyon walls, sunken shipwrecks,
    lurking anglerfish, crystal caverns, and ancient Atlantean ruins. After the
    first complete descent through 7 handcrafted ocean realms, it plunges through
    a glowing abyssal rift into procedurally mutated ocean realms forever.
    """

    _BASE_REALMS: list[dict[str, Any]] = [
        {
            'kind': 'coral',
            'water_top': (16, 168, 206),
            'water_bot': (8, 84, 146),
            'wall_ambient': (26, 54, 78),
            'wall_albedo': (120, 142, 138),
            'darkness': 0.14,
            'wall_width': 0.15,
            'current': 0.75,
        },
        {
            'kind': 'kelp_wreck',
            'water_top': (6, 68, 82),
            'water_bot': (3, 30, 44),
            'wall_ambient': (10, 26, 30),
            'wall_albedo': (76, 108, 86),
            'darkness': 0.52,
            'wall_width': 0.13,
            'current': 0.90,
        },
        {
            'kind': 'twilight',
            'water_top': (6, 22, 62),
            'water_bot': (2, 7, 26),
            'wall_ambient': (5, 10, 24),
            'wall_albedo': (52, 74, 118),
            'darkness': 0.80,
            'wall_width': 0.11,
            'current': 0.50,
        },
        {
            'kind': 'jellyfish',
            'water_top': (2, 5, 18),
            'water_bot': (1, 2, 10),
            'wall_ambient': (3, 5, 14),
            'wall_albedo': (48, 62, 102),
            'darkness': 0.94,
            'wall_width': 0.09,
            'current': 0.35,
        },
        {
            'kind': 'trench',
            'water_top': (2, 2, 6),
            'water_bot': (10, 4, 5),
            'wall_ambient': (9, 7, 10),
            'wall_albedo': (118, 72, 54),
            'darkness': 0.98,
            'wall_width': 0.21,
            'current': 0.65,
        },
        {
            'kind': 'crystal',
            'water_top': (3, 14, 28),
            'water_bot': (10, 8, 34),
            'wall_ambient': (12, 18, 36),
            'wall_albedo': (94, 152, 198),
            'darkness': 0.86,
            'wall_width': 0.17,
            'current': 0.40,
        },
        {
            'kind': 'ruins',
            'water_top': (2, 11, 20),
            'water_bot': (2, 6, 16),
            'wall_ambient': (10, 16, 22),
            'wall_albedo': (138, 142, 128),
            'darkness': 0.90,
            'wall_width': 0.14,
            'current': 0.30,
        },
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__sx = w / 64.0
        self.__sy = h / 32.0

        tick_sleep = self.get_tick_sleep()
        self.__dt = tick_sleep if tick_sleep and tick_sleep > 0 else 0.033
        self.__time = 0.0

        raw_speed = Config.get('screensavers.configs.deep_dive.dive_speed', 1.0)
        speed_mult = max(0.25, float(1.0 if raw_speed is None else raw_speed))
        raw_dur = Config.get('screensavers.configs.deep_dive.zone_duration', 15.0)
        zone_duration = max(5.0, float(15.0 if raw_dur is None else raw_dur))

        # World depth units per second (scales proportionally with display height)
        self.__dive_speed = 3.8 * speed_mult * self.__sy
        self.__zone_h = self.__dive_speed * zone_duration

        # Start just above the shimmering ocean surface so at t=0 the waves & sunlit
        # coral reef are immediately visible, and by tick 60 (~2s warm-up) the
        # bathysphere is diving through vivid sunlit coral shallows!
        self.__cam_depth = -4.0 * self.__sy

        # Bathysphere navigation parameters
        self.__sub_p1 = random.uniform(0.0, 2.0 * math.pi)
        self.__sub_p2 = random.uniform(0.0, 2.0 * math.pi)
        self.__sub_x = w * 0.5
        self.__sub_y = h * 0.34
        self.__sub_facing = 1
        self.__sub_beam_dir = 1.0  # smooth horizontal beam aim for seamless turns
        self.__prop_phase = 0.0
        self.__bubble_accum = 0.0

        # Precomputed coordinate grids & reusable in-place buffers
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.__y_frac = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, np.newaxis]
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)
        self.__albedo = np.zeros((h, w, 3), dtype=np.float64)
        self.__solid_mask = np.zeros((h, w), dtype=np.float64)
        self.__beam_field = np.zeros((h, w), dtype=np.float64)
        self.__wall_left = np.zeros(h, dtype=np.float64)
        self.__wall_right = np.full(h, float(w - 1), dtype=np.float64)

        # Infinite procedural realm cache (strictly O(1) bounded)
        self.__realm_cache: dict[int, dict[str, Any]] = {}
        self.__epoch_orders: dict[int, list[int]] = {}
        self.__epoch_seeds: dict[int, int] = {}

        # Rolling bubble stream emitted by the bathysphere propeller
        self.__bubbles: list[dict[str, Any]] = []
        self.__max_bubbles = 18 if w >= 48 else 10

        # Ambient drifting marine snow / bioluminescent spores / sun-motes (fixed pool)
        self.__motes: list[dict[str, Any]] = []
        n_motes = 24 if w >= 48 else 12
        for _ in range(n_motes):
            self.__motes.append({
                'x': random.uniform(0.0, float(w)),
                'y': random.uniform(0.0, float(h)),
                'vx': random.uniform(-1.6, 1.6),
                'vy': random.uniform(-2.6, -0.5),
                'depth_p': random.uniform(0.35, 1.05),
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(1.8, 4.6),
                'hue': random.random(),
                'fg': random.random() < 0.45,
            })

        # Schools of tropical fish (coral realm) & silver lanternfish (twilight realm)
        self.__fish: list[dict[str, Any]] = []
        n_fish = 14 if w >= 48 else 6
        tropical_cols = [
            (255, 224, 48),
            (255, 114, 58),
            (58, 226, 255),
            (255, 92, 168),
            (114, 255, 134),
        ]
        for i in range(n_fish):
            school_id = i % 2
            school_dir = 1.0 if school_id == 0 else -1.0
            base_x = w * (0.24 if school_id == 0 else 0.76) + ((i // 2) * 3.8 - 10.0) * self.__sx
            base_y = h * (0.48 if school_id == 0 else 0.72) + (((i // 2) % 3) - 1) * (2.6 * self.__sy)
            self.__fish.append({
                'x': base_x % float(w),
                'y': max(h * 0.18, min(h * 0.90, base_y)),
                'dir': school_dir,
                'spd': (6.8 if school_id == 0 else 5.6) * self.__sx + random.uniform(-0.4, 0.4),
                'phase': i * 0.55 + random.uniform(-0.3, 0.3),
                'school_id': school_id,
                'col': np.array(tropical_cols[i % len(tropical_cols)], dtype=np.float64),
                'big': (i % 3 == 0) and (w >= 48),
            })

        # Gliding manta ray (Twilight zone hero creature)
        self.__manta: dict[str, Any] = {
            'x': w * 0.36,
            'y': h * 0.68,
            'dir': 1.0,
            'spd': 4.8 * self.__sx,
            'phase': random.uniform(0.0, 2.0 * math.pi),
        }

        # Bioluminescent jellyfish pool (Jellyfish Bloom realm)
        self.__jellies: list[dict[str, Any]] = []
        jelly_palettes = [
            ((36, 246, 255), (110, 178, 255)),
            ((255, 58, 214), (192, 76, 255)),
            ((168, 84, 255), (64, 232, 255)),
            ((54, 255, 198), (38, 192, 255)),
            ((255, 108, 176), (255, 188, 86)),
        ]
        n_jellies = 8 if w >= 48 else 4
        for i in range(n_jellies):
            bell_c, tent_c = jelly_palettes[i % len(jelly_palettes)]
            size = 2 if (i < 4 and w >= 48) else 1
            self.__jellies.append({
                'x': (w * (0.14 + 0.72 * ((i + 0.5) / n_jellies))) + random.uniform(-2.5, 2.5),
                'y': (h * ((i + 0.3) / n_jellies)) % float(h),
                'size': size,
                'pulse_p': i * 1.15,
                'pulse_spd': random.uniform(2.2, 3.0),
                'drift_p': random.uniform(0.0, 2.0 * math.pi),
                'up_spd': random.uniform(1.8, 3.2) * self.__sy,
                'bell_col': np.array(bell_c, dtype=np.float64),
                'tent_col': np.array(tent_c, dtype=np.float64),
            })

        # Hadal trench anglerfish pool (lures glow in dark, bodies revealed by searchlight!)
        self.__anglers: list[dict[str, Any]] = []
        n_anglers = 3 if w >= 48 else 2
        for i in range(n_anglers):
            side = -1.0 if (i % 2 == 0) else 1.0
            self.__anglers.append({
                'x': w * (0.30 if side < 0 else 0.70),
                'y': h * (0.54 + 0.20 * (i % 2)),
                'dir': -side,
                'spd': random.uniform(1.6, 2.6) * self.__sx,
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'lure_col': np.array(
                    (115.0, 248.0, 255.0) if i % 2 == 0 else (255.0, 206.0, 96.0),
                    dtype=np.float64,
                ),
            })

        # Hydrothermal black-smoker vent smoke & glowing ember particles (fixed pool)
        self.__vent_particles: list[dict[str, Any]] = []
        n_vp = 28 if w >= 48 else 12
        for i in range(n_vp):
            self.__vent_particles.append({
                'side': -1 if (i % 2 == 0) else 1,
                'age': random.random(),
                'life': random.uniform(1.1, 2.1),
                'ember': (i % 3 == 0),
                'seed': random.uniform(0.0, 10.0),
                'drift': random.uniform(-1.5, 1.5),
            })

        # Subterranean crystal sea luminous sea-dragons / ribbon eels
        self.__eels: list[dict[str, Any]] = []
        n_eels = 2 if w >= 48 else 1
        for i in range(n_eels):
            self.__eels.append({
                'x': w * (0.34 if i == 0 else 0.68),
                'y': h * (0.58 if i == 0 else 0.78),
                'dir': 1.0 if i == 0 else -1.0,
                'spd': (5.2 if i == 0 else 4.2) * self.__sx,
                'phase': i * 2.1,
                'col': np.array(
                    (66.0, 252.0, 236.0) if i == 0 else (216.0, 114.0, 255.0),
                    dtype=np.float64,
                ),
            })

    # ------------------------------------------------------------------
    # INFINITE PROCEDURAL REALM SYSTEM
    # ------------------------------------------------------------------

    def __get_realm(self, idx: int) -> dict[str, Any]:
        """Return realm descriptor for integer realm index `idx` (0 .. infinity)."""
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
                'water_top': np.array(base['water_top'], dtype=np.float64),
                'water_bot': np.array(base['water_bot'], dtype=np.float64),
                'wall_ambient': np.array(base['wall_ambient'], dtype=np.float64),
                'wall_albedo': np.array(base['wall_albedo'], dtype=np.float64),
                'darkness': float(base['darkness']),
                'wall_width': float(base['wall_width']),
                'current': float(base['current']),
                'hue_shift': 0.0,
                'rift_breakthrough': False,
                'feature_side': 1 if (idx % 2 == 1) else -1,
            }
        else:
            epoch = idx // n_base
            pos = idx % n_base
            if epoch not in self.__epoch_orders:
                rng = random.Random(epoch * 6151 + 4219)
                order = list(range(n_base))
                rng.shuffle(order)
                self.__epoch_orders[epoch] = order
                self.__epoch_seeds[epoch] = rng.randint(1, 100000)

            base_idx = self.__epoch_orders[epoch][pos]
            base = self._BASE_REALMS[base_idx]
            rng = random.Random(self.__epoch_seeds[epoch] + pos * 271)
            hue_shift = rng.uniform(0.12, 0.88)

            # In endless procedural depths, even remixed coral realms stay deeper/alien
            darkness = float(base['darkness'])
            if base['kind'] == 'coral':
                darkness = 0.42

            realm = {
                'index': idx,
                'epoch': epoch,
                'kind': base['kind'],
                'water_top': np.array(
                    _shift_rgb_hue(base['water_top'], hue_shift, val_scale=0.88 if base['kind'] == 'coral' else 1.0),
                    dtype=np.float64,
                ),
                'water_bot': np.array(
                    _shift_rgb_hue(base['water_bot'], hue_shift, val_scale=0.88 if base['kind'] == 'coral' else 1.0),
                    dtype=np.float64,
                ),
                'wall_ambient': np.array(_shift_rgb_hue(base['wall_ambient'], hue_shift), dtype=np.float64),
                'wall_albedo': np.array(_shift_rgb_hue(base['wall_albedo'], hue_shift * 0.7), dtype=np.float64),
                'darkness': darkness,
                'wall_width': float(base['wall_width']) * rng.uniform(0.88, 1.15),
                'current': float(base['current']) * rng.uniform(0.8, 1.25),
                'hue_shift': hue_shift,
                'rift_breakthrough': (pos == 0),
                'feature_side': rng.choice([-1, 1]),
            }

        self.__realm_cache[idx] = realm
        if len(self.__realm_cache) > 12:
            min_keep = max(0, idx - 5)
            for old_k in list(self.__realm_cache.keys()):
                if old_k < min_keep:
                    del self.__realm_cache[old_k]
        return realm

    def __realm_blend_at(self, depth: float) -> tuple[dict[str, Any], dict[str, Any], float]:
        if depth <= 0.0:
            r0 = self.__get_realm(0)
            return r0, r0, 0.0
        pos = depth / self.__zone_h
        idx = int(math.floor(pos))
        frac = pos - idx
        blend = _smoothstep(0.72, 1.0, frac)
        return self.__get_realm(idx), self.__get_realm(idx + 1), blend

    def __realm_weight(
        self, kind: str, ra: dict[str, Any], rb: dict[str, Any], u: float
    ) -> float:
        wt = 0.0
        if ra['kind'] == kind:
            wt += 1.0 - u
        if rb['kind'] == kind:
            wt += u
        return wt

    def __dominant_realm(
        self, kind: str, ra: dict[str, Any], rb: dict[str, Any]
    ) -> dict[str, Any]:
        if rb['kind'] == kind and ra['kind'] != kind:
            return rb
        return ra if ra['kind'] == kind else rb

    # ------------------------------------------------------------------
    # MAIN TICK & SIMULATION
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt
        self.__cam_depth += self.__dive_speed * dt

        mid_depth = self.__cam_depth + self.__h * 0.52
        ra, rb, blend_u = self.__realm_blend_at(mid_depth)
        darkness = ra['darkness'] * (1.0 - blend_u) + rb['darkness'] * blend_u
        current = ra['current'] * (1.0 - blend_u) + rb['current'] * blend_u
        wall_w_frac = ra['wall_width'] * (1.0 - blend_u) + rb['wall_width'] * blend_u

        self.__update_bathysphere(dt, wall_w_frac)
        self.__update_entities(dt, ra, rb, blend_u, current)

        # Reset buffers strictly in-place (never rebind self.__canvas!)
        self.__canvas[:] = 0.0
        self.__albedo[:] = 0.0
        self.__solid_mask[:] = 0.0

        # 1. Water backdrop gradient, surface waves & caustic shafts
        self.__render_water_and_caustics(ra, rb, blend_u)

        # 2. Compute twin volumetric searchlight beam field (needed for active lighting!)
        self.__compute_searchlight_field(darkness)

        # 3. Far & midground realm backdrops (manta, shipwreck, arches, ruins, vents)
        self.__render_canyon_walls(ra, rb, blend_u, wall_w_frac)
        self.__render_realm_landmarks(ra, rb, blend_u)
        self.__render_creatures(ra, rb, blend_u)

        # 4. Apply active searchlight surface illumination & volumetric beam haze!
        self.__apply_searchlight(darkness)

        # 5. Self-luminous overlays (bioluminescent jellyfish, angler lures, runes, embers, crystals)
        self.__render_luminous_overlays(ra, rb, blend_u)

        # 6. Bathysphere bubble trail, hero submersible sprite, foreground plankton
        self.__render_bubbles()
        self.__render_bathysphere()
        self.__render_motes(ra, rb, blend_u, darkness)

        frame = np.clip(self.__canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_bathysphere(self, dt: float, wall_w_frac: float):
        w, h = self.__w, self.__h
        now = self.__time

        # Gentle horizontal exploration weave inside the safe center corridor
        safe_amp = max(2.0, w * (0.21 - wall_w_frac * 0.42))
        prev_x = self.__sub_x
        target_x = (
            w * 0.5
            + safe_amp * math.sin(now * 0.42 + self.__sub_p1)
            + safe_amp * 0.28 * math.sin(now * 0.93 + self.__sub_p2)
        )
        # Keep well clear of canyon walls
        margin = max(6.0, w * (wall_w_frac + 0.14))
        self.__sub_x = max(margin, min(float(w) - margin, target_x))

        # Gentle bobbing in upper-center (y ~ 9..13 on H=32)
        self.__sub_y = h * 0.34 + math.sin(now * 1.45 + self.__sub_p2) * (1.45 * self.__sy)

        vx = (self.__sub_x - prev_x) / max(1e-4, dt)
        if vx > 0.45:
            self.__sub_facing = 1
        elif vx < -0.45:
            self.__sub_facing = -1

        # Smoothly slew beam aim horizontally when turning
        target_dir = float(self.__sub_facing)
        self.__sub_beam_dir += (target_dir - self.__sub_beam_dir) * min(1.0, dt * 4.5)

        self.__prop_phase += dt * 16.0

        # Emit delicate rising silver bubbles from spinning rear propeller
        self.__bubble_accum += dt * 4.2
        while self.__bubble_accum >= 1.0:
            self.__bubble_accum -= 1.0
            tail_off = -4.4 * self.__sub_facing if w >= 48 else -2.3 * self.__sub_facing
            self.__bubbles.append({
                'x': self.__sub_x + tail_off + random.uniform(-0.5, 0.5),
                'y': self.__sub_y + random.uniform(-0.5, 0.5),
                'vy': random.uniform(5.6, 8.8) * self.__sy,
                'vx': -self.__sub_facing * random.uniform(1.2, 2.8) * self.__sx,
                'wobble_p': random.uniform(0.0, 2.0 * math.pi),
                'age': 0.0,
                'life': random.uniform(1.0, 1.8),
                'bright': random.uniform(0.55, 0.95),
            })
            if len(self.__bubbles) > self.__max_bubbles:
                self.__bubbles.pop(0)

        # Update rising bubbles (faster upward because camera is descending!)
        alive_bubbles: list[dict[str, Any]] = []
        for b in self.__bubbles:
            b['age'] += dt
            if b['age'] < b['life']:
                b['y'] -= (b['vy'] + self.__dive_speed * 0.65) * dt
                b['x'] += (b['vx'] + math.sin(now * 5.2 + b['wobble_p']) * 1.4) * dt
                b['vx'] *= max(0.0, 1.0 - dt * 1.8)
                if b['y'] >= -2.0:
                    alive_bubbles.append(b)
        self.__bubbles = alive_bubbles

    def __update_entities(
        self,
        dt: float,
        ra: dict[str, Any],
        rb: dict[str, Any],
        u: float,
        current: float,
    ):
        w, h = self.__w, self.__h
        now = self.__time
        dy_descend = self.__dive_speed * dt

        # Drifting marine snow & bioluminescent motes
        for m in self.__motes:
            m['x'] = (m['x'] + (m['vx'] + math.sin(now * 0.9 + m['phase']) * current) * dt) % float(w)
            m['y'] = (m['y'] + (m['vy'] - dy_descend * m['depth_p'])) % float(h)

        # Fish schools (coral & twilight zones)
        coral_w = self.__realm_weight('coral', ra, rb, u)
        twi_w = self.__realm_weight('twilight', ra, rb, u)
        if coral_w + twi_w > 0.02:
            for f in self.__fish:
                f['x'] += f['dir'] * f['spd'] * dt
                f['y'] += math.sin(now * 3.0 + f['phase']) * 1.4 * dt - dy_descend * 0.22
                # Gently dodge bathysphere
                dx_sub = f['x'] - self.__sub_x
                dy_sub = f['y'] - self.__sub_y
                if abs(dx_sub) < 7.0 * self.__sx and abs(dy_sub) < 4.5 * self.__sy:
                    f['y'] += (3.5 if dy_sub >= 0 else -3.5) * dt
                if f['x'] > w + 4.0:
                    f['x'] = -3.0
                    f['y'] = random.uniform(h * 0.20, h * 0.92)
                elif f['x'] < -4.0:
                    f['x'] = float(w) + 3.0
                    f['y'] = random.uniform(h * 0.20, h * 0.92)
                if f['y'] < -2.0:
                    f['y'] = float(h) + 1.0
                elif f['y'] > h + 2.0:
                    f['y'] = 2.0

        # Manta ray gliding gracefully across Twilight Zone (turns cleanly inside viewport)
        if twi_w > 0.02:
            mt = self.__manta
            mt['phase'] += dt * 3.4
            mt['x'] += mt['dir'] * mt['spd'] * dt
            mt['y'] = h * 0.68 + math.sin(now * 0.85) * (3.2 * self.__sy)
            if mt['x'] > w * 0.84:
                mt['dir'] = -1.0
            elif mt['x'] < w * 0.16:
                mt['dir'] = 1.0

        # Bioluminescent jellyfish pulsing upward past the bathysphere
        jelly_w = self.__realm_weight('jellyfish', ra, rb, u)
        if jelly_w > 0.02:
            for j in self.__jellies:
                pulse_v = math.sin(now * j['pulse_spd'] + j['pulse_p'])
                thrust = max(0.0, pulse_v) ** 2
                j['y'] -= (j['up_spd'] * (0.45 + 1.15 * thrust) + dy_descend * 0.48) * dt
                j['x'] += math.sin(now * 0.85 + j['drift_p']) * 1.4 * dt
                j['x'] = max(w * 0.12, min(w * 0.88, j['x']))
                if j['y'] < -5.5:
                    j['y'] = float(h) + random.uniform(2.0, 5.0)
                    j['x'] = random.uniform(w * 0.14, w * 0.86)

        # Hadal trench anglerfish & hydrothermal vent plumes
        trench_w = self.__realm_weight('trench', ra, rb, u)
        if trench_w > 0.02:
            for ang in self.__anglers:
                ang['phase'] += dt * 2.6
                ang['x'] += ang['dir'] * ang['spd'] * dt
                ang['y'] += math.sin(ang['phase'] * 0.7) * 1.1 * dt
                left_lim = w * 0.24
                right_lim = w * 0.76
                if ang['x'] < left_lim:
                    ang['x'] = left_lim
                    ang['dir'] = 1.0
                elif ang['x'] > right_lim:
                    ang['x'] = right_lim
                    ang['dir'] = -1.0
                ang['y'] = max(h * 0.45, min(h * 0.86, ang['y']))

            for vp in self.__vent_particles:
                vp['age'] += dt / vp['life']
                if vp['age'] >= 1.0:
                    vp['age'] -= 1.0
                    vp['life'] = random.uniform(1.0, 2.0)
                    vp['drift'] = random.uniform(-1.5, 1.5)

        # Crystal sea luminous sea-dragons / ribbon eels (turn cleanly inside cavern)
        crys_w = self.__realm_weight('crystal', ra, rb, u)
        if crys_w > 0.02:
            for eel in self.__eels:
                eel['phase'] += dt * 5.0
                eel['x'] += eel['dir'] * eel['spd'] * dt
                if eel['x'] > w * 0.86:
                    eel['dir'] = -1.0
                elif eel['x'] < w * 0.14:
                    eel['dir'] = 1.0

    # ------------------------------------------------------------------
    # WATER GRADIENT, SURFACE WAVES & ANIMATED CAUSTICS
    # ------------------------------------------------------------------

    def __render_water_and_caustics(
        self, ra: dict[str, Any], rb: dict[str, Any], u: float
    ):
        w, h = self.__w, self.__h
        now = self.__time
        gx, gy = self.__gx, self.__gy

        # Smooth per-row depth-interpolated ocean water backdrop
        for y in range(h):
            row_depth = self.__cam_depth + y
            r_a, r_b, blend = self.__realm_blend_at(row_depth)
            vf = y / max(1.0, float(h - 1))
            ca = r_a['water_top'] * (1.0 - vf) + r_a['water_bot'] * vf
            cb = r_b['water_top'] * (1.0 - vf) + r_b['water_bot'] * vf
            self.__canvas[y, :, :] = ca * (1.0 - blend) + cb * blend

        # Sparkling ocean surface waves & golden sky when near depth = 0 (first descent!)
        if self.__cam_depth < 14.0 * self.__sy:
            surf_y = (
                -self.__cam_depth
                + np.sin(gx * 0.24 + now * 2.8) * (0.85 * self.__sy)
                + np.cos(gx * 0.45 - now * 1.9) * (0.45 * self.__sy)
            )
            above = gy < surf_y
            if np.any(above):
                # Warm sunlit tropical sky above the water surface
                sky_top = np.array([78.0, 186.0, 242.0])
                sky_hor = np.array([255.0, 224.0, 158.0])
                sky_f = np.clip(gy / max(1.0, float(h) * 0.35), 0.0, 1.0)[:, :, np.newaxis]
                sky_rgb = sky_top * (1.0 - sky_f) + sky_hor * sky_f
                self.__canvas[above] = sky_rgb[above]

            # Bright turquoise-white foam crest along the water surface line
            crest_dist = np.abs(gy - surf_y)
            crest = np.exp(-(crest_dist / max(0.7, 1.15 * self.__sy)) ** 2)
            shimmer = 0.72 + 0.28 * np.sin(gx * 0.65 + now * 4.2)
            foam_rgb = np.array([185.0, 248.0, 255.0])
            self.__canvas += foam_rgb * (crest * shimmer * 0.78)[:, :, np.newaxis]

        # Animated diagonal caustic light shafts in Coral Shallows (and faint in Kelp)
        coral_w = self.__realm_weight('coral', ra, rb, u)
        kelp_w = self.__realm_weight('kelp_wreck', ra, rb, u)
        caustic_w = coral_w + kelp_w * 0.34
        if caustic_w > 0.02:
            dom = self.__dominant_realm('coral', ra, rb) if coral_w >= kelp_w * 0.34 else self.__dominant_realm('kelp_wreck', ra, rb)
            hs = dom['hue_shift']
            # Diagonal slanting shafts that dance smoothly with surface wave motion
            ray_u = gx * 0.21 - gy * 0.14
            w1 = np.sin(ray_u * 1.65 + now * 1.15 + np.sin(gy * 0.14 - now * 0.9) * 0.75)
            w2 = np.sin(ray_u * 3.15 - now * 1.45 + 1.2)
            shafts = np.clip(w1 * 0.62 + w2 * 0.38, 0.0, 1.0) ** 2.2
            vert_fade = np.clip(1.15 - self.__y_frac * 0.92, 0.0, 1.0)
            # Only illuminate below the water surface
            under_mask = 1.0
            if self.__cam_depth < 10.0 * self.__sy:
                under_mask = np.clip((gy - (-self.__cam_depth)) * 0.5, 0.0, 1.0)
            ray_col = np.array(_shift_rgb_hue((135.0, 245.0, 232.0), hs * 0.75))
            strength = 0.44 if coral_w > 0.2 else 0.28
            self.__canvas += ray_col * (shafts * vert_fade * under_mask * caustic_w * strength)[:, :, np.newaxis]

        # Faint volcanic molten underglow in Hadal Trench
        trench_w = self.__realm_weight('trench', ra, rb, u)
        if trench_w > 0.02:
            dom = self.__dominant_realm('trench', ra, rb)
            hs = dom['hue_shift']
            glow_v = (self.__y_frac ** 2.5) * (0.65 + 0.35 * np.sin(gx * 0.14 + now * 1.7)) * trench_w * 0.24
            magma_col = np.array(_shift_rgb_hue((255.0, 82.0, 18.0), hs * 0.8))
            self.__canvas += magma_col * glow_v[:, :, np.newaxis]

        # Subtle ethereal abyssal shimmer in Crystal Sea
        crys_w = self.__realm_weight('crystal', ra, rb, u)
        if crys_w > 0.02:
            dom = self.__dominant_realm('crystal', ra, rb)
            hs = dom['hue_shift']
            nx = gx / max(1.0, float(w))
            ny = (gy + self.__cam_depth * 0.25) / max(1.0, float(h))
            sh = np.clip(np.sin(nx * 6.5 + ny * 4.0 + now * 0.6) * np.cos(nx * 4.5 - ny * 5.0 - now * 0.4), 0.0, 1.0)
            c_glow = np.array(_shift_rgb_hue((38.0, 145.0, 188.0), hs))
            self.__canvas += c_glow * (sh * crys_w * 0.22)[:, :, np.newaxis]

    # ------------------------------------------------------------------
    # VOLUMETRIC TWIN SEARCHLIGHT BEAM FIELD
    # ------------------------------------------------------------------

    def __compute_searchlight_field(self, darkness: float):
        w, h = self.__w, self.__h
        now = self.__time
        gx, gy = self.__gx, self.__gy

        # Smoothly sweep twin searchlight beams forward & downward
        aim_x = self.__sub_beam_dir
        sweep_angle = 0.64 + 0.34 * math.sin(now * 0.82) + 0.10 * math.sin(now * 1.85)

        # Twin searchlight origins on the bathysphere nose & lower hull
        nose_dx = 3.9 * aim_x if w >= 48 else 2.0 * aim_x
        lx1 = self.__sub_x + nose_dx
        ly1 = self.__sub_y + 0.15
        lx2 = self.__sub_x + nose_dx * 0.65
        ly2 = self.__sub_y + (1.55 if h >= 24 else 0.85)

        beam_range = max(14.0, w * 0.58)

        # Beam 1: upper-forward sweeping beam
        ang1 = max(0.16, sweep_angle - 0.15)
        bx1 = aim_x * math.cos(ang1)
        by1 = math.sin(ang1)
        b_len1 = math.hypot(bx1, by1)
        bx1 /= max(1e-4, b_len1)
        by1 /= max(1e-4, b_len1)

        dx1 = gx - lx1
        dy1 = gy - ly1
        along1 = dx1 * bx1 + dy1 * by1
        perp1 = np.abs(-dx1 * by1 + dy1 * bx1)
        cone1 = 0.86 + np.maximum(0.0, along1) * 0.21
        ang_fall1 = np.exp(-((perp1 / cone1) ** 2) * 1.75)
        dist_fall1 = np.exp(-np.maximum(0.0, along1) / beam_range) * np.clip(along1 * 0.95, 0.0, 1.0)
        b1 = ang_fall1 * dist_fall1

        # Beam 2: distinct lower-downward twin searchlight cone!
        ang2 = min(1.42, sweep_angle + 0.28)
        bx2 = aim_x * math.cos(ang2)
        by2 = math.sin(ang2)
        b_len2 = math.hypot(bx2, by2)
        bx2 /= max(1e-4, b_len2)
        by2 /= max(1e-4, b_len2)

        dx2 = gx - lx2
        dy2 = gy - ly2
        along2 = dx2 * bx2 + dy2 * by2
        perp2 = np.abs(-dx2 * by2 + dy2 * bx2)
        cone2 = 0.80 + np.maximum(0.0, along2) * 0.19
        ang_fall2 = np.exp(-((perp2 / cone2) ** 2) * 1.85)
        dist_fall2 = np.exp(-np.maximum(0.0, along2) / (beam_range * 0.86)) * np.clip(along2 * 0.95, 0.0, 1.0)
        b2 = ang_fall2 * dist_fall2 * 0.84

        # Combine twin cones cleanly into pre-allocated beam field
        combined = np.clip(b1 + b2 - b1 * b2 * 0.28, 0.0, 1.12)
        # Keep beam subtly visible in shallows and vivid in deep zones
        vis_scale = 0.24 + 0.76 * _smoothstep(0.15, 0.88, darkness)
        self.__beam_field[:] = combined * vis_scale

    def __apply_searchlight(self, darkness: float):
        """Illuminate solid geometry via albedo buffer and add volumetric water scatter."""
        beam = self.__beam_field
        # 1. Active surface illumination with soft highlight compression so fluted marble
        #    columns, shipwreck planks, and anglerfish teeth never blow out to solid white!
        lit_raw = beam * (0.52 + 0.76 * darkness)
        lit_factor = lit_raw / (1.0 + lit_raw * 0.38)
        self.__canvas += self.__albedo * lit_factor[:, :, np.newaxis]

        # 2. Volumetric water scatter cone (warm pale-gold near lamp, cool cyan far out)
        open_water = 1.0 - self.__solid_mask * 0.72
        scatter = beam * open_water * (0.14 + 0.27 * darkness)
        warm_mix = np.clip(beam * 1.05, 0.0, 1.0)[:, :, np.newaxis]
        near_col = np.array([252.0, 240.0, 178.0])
        far_col = np.array([86.0, 210.0, 240.0])
        beam_rgb = far_col * (1.0 - warm_mix) + near_col * warm_mix
        self.__canvas += beam_rgb * scatter[:, :, np.newaxis]

    # ------------------------------------------------------------------
    # CANYON WALLS, CORAL REEFS, TRENCH MAGMA & CRYSTALS
    # ------------------------------------------------------------------

    def __render_canyon_walls(
        self, ra: dict[str, Any], rb: dict[str, Any], u: float, wall_w_frac: float
    ):
        w, h = self.__w, self.__h
        now = self.__time
        gx = self.__gx

        coral_w = self.__realm_weight('coral', ra, rb, u)
        trench_w = self.__realm_weight('trench', ra, rb, u)
        crys_w = self.__realm_weight('crystal', ra, rb, u)
        ruins_w = self.__realm_weight('ruins', ra, rb, u)

        # Compute organic craggy left & right wall contours anchored to world depth
        base_w = max(2.2, w * wall_w_frac)
        rows = np.arange(h, dtype=np.float64)
        world_d = self.__cam_depth + rows

        # Smooth below surface so coral reefs emerge below depth = 2
        surf_env = np.clip((world_d - 1.5) / 5.5, 0.0, 1.0)
        crag_amp = 1.0 + trench_w * 0.65 + crys_w * 0.35

        left_edge = (
            base_w
            + (
                np.sin(world_d * 0.14 + 0.4) * (2.6 * self.__sx)
                + np.sin(world_d * 0.37 + 1.9) * (1.4 * self.__sx)
                + np.cos(world_d * 0.71) * (0.7 * self.__sx)
            )
            * crag_amp
        ) * surf_env

        right_edge = (
            float(w - 1)
            - (
                base_w
                + (
                    np.sin(world_d * 0.13 + 2.5) * (2.6 * self.__sx)
                    + np.sin(world_d * 0.33 + 0.7) * (1.4 * self.__sx)
                    + np.cos(world_d * 0.67 + 1.1) * (0.7 * self.__sx)
                )
                * crag_amp
            )
            * surf_env
        )

        # Ensure a generous open diving channel in the middle
        min_center_gap = max(14.0, w * 0.44)
        mid_x = w * 0.5
        left_edge = np.minimum(left_edge, mid_x - min_center_gap * 0.5)
        right_edge = np.maximum(right_edge, mid_x + min_center_gap * 0.5)

        self.__wall_left[:] = left_edge
        self.__wall_right[:] = right_edge

        left_dist = left_edge[:, np.newaxis] - gx
        right_dist = gx - right_edge[:, np.newaxis]
        wall_dist = np.maximum(left_dist, right_dist)
        in_wall = wall_dist >= 0.0

        if np.any(in_wall):
            # Layered rock strata & pixel grain anchored to world depth
            wd_2d = world_d[:, np.newaxis]
            strata = 0.78 + 0.22 * np.sin(wd_2d * 0.55 + gx * 0.32 + np.sin(wd_2d * 0.18) * 1.4)
            edge_rim = np.exp(-((np.maximum(0.0, wall_dist)) / 1.4) ** 2)

            amb_col = ra['wall_ambient'] * (1.0 - u) + rb['wall_ambient'] * u
            alb_col = ra['wall_albedo'] * (1.0 - u) + rb['wall_albedo'] * u

            # Subtle edge rim highlight on canyon rock face
            amb_rgb = amb_col * (strata * (0.78 + 0.45 * edge_rim))[:, :, np.newaxis]
            alb_rgb = alb_col * (strata * (0.70 + 0.65 * edge_rim))[:, :, np.newaxis]

            self.__canvas[in_wall] = amb_rgb[in_wall]
            self.__albedo[in_wall] = alb_rgb[in_wall]
            self.__solid_mask[in_wall] = 1.0

            # Glowing molten-orange magma fissures carved deep inside Hadal Trench walls!
            if trench_w > 0.03:
                dom = self.__dominant_realm('trench', ra, rb)
                hs = dom['hue_shift']
                fissure_wave = np.abs(np.sin(wd_2d * 0.34 + gx * 0.46 + np.sin(wd_2d * 0.19) * 1.8))
                fissure_mask = in_wall & (wall_dist >= 1.1) & (fissure_wave < 0.14)
                if np.any(fissure_mask):
                    pulse = 0.72 + 0.28 * np.sin(now * 2.8 + wd_2d * 0.25)
                    core_hot = np.clip(1.0 - fissure_wave / 0.14, 0.0, 1.0)
                    c_red = np.array(_shift_rgb_hue((225.0, 44.0, 12.0), hs * 0.7))
                    c_gold = np.array(_shift_rgb_hue((255.0, 186.0, 42.0), hs * 0.7))
                    m_rgb = (c_red * (1.0 - core_hot[:, :, np.newaxis]) + c_gold * core_hot[:, :, np.newaxis])
                    intensity = (pulse * trench_w * 0.95)[:, :, np.newaxis]
                    self.__canvas[fissure_mask] = np.maximum(
                        self.__canvas[fissure_mask], (m_rgb * intensity)[fissure_mask]
                    )

        # Branching colorful pixel corals & seagrass tufts on Coral Shallows shelves!
        if coral_w > 0.04:
            dom = self.__dominant_realm('coral', ra, rb)
            hs = dom['hue_shift']
            coral_palette = [
                _shift_rgb_hue((255.0, 82.0, 118.0), hs),
                _shift_rgb_hue((255.0, 148.0, 44.0), hs),
                _shift_rgb_hue((255.0, 214.0, 56.0), hs),
                _shift_rgb_hue((198.0, 96.0, 250.0), hs),
                _shift_rgb_hue((52.0, 232.0, 142.0), hs),
            ]
            step_d = 6.5 if h >= 24 else 4.5
            d_start = max(4.0, math.floor((self.__cam_depth - 4.0) / step_d) * step_d)
            d_cur = d_start
            while d_cur < self.__cam_depth + h + 5.0:
                sy = d_cur - self.__cam_depth
                iy = int(round(sy))
                if 0 <= iy < h:
                    ci = int(round(d_cur / step_d))
                    for side in (-1, 1):
                        if (ci + (0 if side < 0 else 1)) % 3 == 2:
                            continue
                        anchor_x = self.__wall_left[iy] if side < 0 else self.__wall_right[iy]
                        inward = 1.0 if side < 0 else -1.0
                        col = np.array(coral_palette[(ci * 3 + (1 if side > 0 else 0)) % len(coral_palette)])
                        style = (ci + (1 if side > 0 else 0)) % 3
                        if style == 0:
                            # Branching staghorn pixel coral reaching into the turquoise water
                            b_len = 3 if w >= 48 else 2
                            for k in range(b_len + 1):
                                px = int(round(anchor_x + inward * k))
                                py = iy - (1 if k >= 2 else 0)
                                self.__blend_pixel(px, py, col * (0.78 + 0.22 * (k / max(1, b_len))), coral_w * 0.95)
                                if k >= 1:
                                    self.__blend_pixel(px, iy + 1, col * 0.72, coral_w * 0.88)
                            # Coral tip branch
                            self.__blend_pixel(
                                int(round(anchor_x + inward * b_len)),
                                iy - 2 if b_len >= 3 else iy - 1,
                                np.minimum(255.0, col * 1.15),
                                coral_w * 0.95,
                            )
                        elif style == 1:
                            # Glowing domed brain/anemone coral cluster
                            for ox in range(0, 3 if w >= 48 else 2):
                                for oy in (-1, 0, 1):
                                    if ox == 2 and abs(oy) == 1:
                                        continue
                                    px = int(round(anchor_x + inward * ox))
                                    py = iy + oy
                                    lit = 1.08 if oy < 0 else (0.90 if oy == 0 else 0.68)
                                    self.__blend_pixel(px, py, np.minimum(255.0, col * lit), coral_w * 0.92)
                        else:
                            # Swaying emerald seagrass frond
                            sway = math.sin(now * 2.8 + d_cur * 0.6) * 0.85
                            g_col = np.array(_shift_rgb_hue((38.0, 206.0, 108.0), hs * 0.6))
                            for seg in range(1, 5 if h >= 24 else 3):
                                fx = anchor_x + inward * (0.8 + seg * 0.45) + sway * (seg * 0.25)
                                fy = sy - seg * 0.85
                                self.__blend_subpixel(fx, fy, g_col * (0.72 + 0.08 * seg), coral_w * 0.88)
                d_cur += step_d

        # Faceted Aqua & Amethyst Crystal Spires jutting from Crystal Sea walls!
        if crys_w > 0.03:
            dom = self.__dominant_realm('crystal', ra, rb)
            hs = dom['hue_shift']
            c_aq = np.array(_shift_rgb_hue((48.0, 238.0, 246.0), hs))
            c_am = np.array(_shift_rgb_hue((186.0, 88.0, 252.0), hs))
            step_d = 9.0 if h >= 24 else 6.0
            d_start = math.floor((self.__cam_depth - 6.0) / step_d) * step_d
            d_cur = d_start
            while d_cur < self.__cam_depth + h + 8.0:
                sy = d_cur - self.__cam_depth
                ci = int(round(d_cur / step_d))
                for side_idx, side in enumerate((-1, 1)):
                    col = c_aq if ((ci + side_idx) % 2 == 0) else c_am
                    iy = max(0, min(h - 1, int(round(sy))))
                    base_x = (self.__wall_left[iy] - 1.5) if side < 0 else (self.__wall_right[iy] + 1.5)
                    inward = 1.0 if side < 0 else -1.0
                    c_len = (6.5 + (ci % 3) * 2.2) * self.__sx
                    tilt = -0.34 if ((ci + side_idx) % 2 == 0) else 0.26
                    steps = max(3, int(round(c_len)))
                    for k in range(steps + 1):
                        f = k / max(1.0, float(steps))
                        cx = base_x + inward * (k * c_len / max(1, steps))
                        cy = sy + k * tilt
                        half_t = max(0.4, (1.0 - f) * (2.1 * self.__sy))
                        for oy in range(-int(math.ceil(half_t)), int(math.ceil(half_t)) + 1):
                            if abs(oy) <= half_t + 0.1:
                                px = int(round(cx))
                                py = int(round(cy + oy))
                                if 0 <= px < w and 0 <= py < h:
                                    # Faceted top highlight vs deep crystal body
                                    facet = 1.18 if oy < 0 else (0.86 if oy == 0 else 0.56)
                                    c_val = np.minimum(255.0, col * facet) * crys_w
                                    self.__canvas[py, px] = self.__canvas[py, px] * (1.0 - crys_w * 0.72) + c_val * 0.72
                                    self.__albedo[py, px] = np.minimum(255.0, col * 1.25) * crys_w
                                    self.__solid_mask[py, px] = max(self.__solid_mask[py, px], crys_w * 0.8)
                    # Crisp twinkling crystal tip glint
                    tip_x = base_x + inward * c_len
                    tip_y = sy + steps * tilt
                    tw = 0.58 + 0.42 * math.sin(now * 3.9 + ci * 1.9 + side)
                    self.__add_subpixel(tip_x, tip_y, (240.0 * tw * crys_w, 252.0 * tw * crys_w, 255.0 * tw * crys_w))
                d_cur += step_d

        # Suppress unused var lint if ruins_w isn't used in walls
        _ = ruins_w

    # ------------------------------------------------------------------
    # REALM LANDMARKS (KELP, SHIPWRECK, ARCHWAYS, COLUMNS, VENTS, RIFTS)
    # ------------------------------------------------------------------

    def __render_realm_landmarks(
        self, ra: dict[str, Any], rb: dict[str, Any], u: float
    ):
        h = self.__h

        # 1. Kelp Forest & Sunken Shipwreck
        kelp_w = self.__realm_weight('kelp_wreck', ra, rb, u)
        if kelp_w > 0.02:
            dom = self.__dominant_realm('kelp_wreck', ra, rb)
            hs = dom['hue_shift']
            self.__render_kelp_forest(kelp_w, hs)
            # Sunken wooden shipwreck resting along one flank in the middle of the zone!
            zone_start = dom['index'] * self.__zone_h
            wreck_depth = zone_start + self.__zone_h * 0.48
            wreck_sy = wreck_depth - self.__cam_depth
            if -16.0 <= wreck_sy <= h + 14.0:
                self.__render_shipwreck(wreck_sy, dom['feature_side'], kelp_w, hs)

        # 2. Hydrothermal Black-Smoker Chimneys & Rising Dark Smoke Plumes
        trench_w = self.__realm_weight('trench', ra, rb, u)
        if trench_w > 0.03:
            dom = self.__dominant_realm('trench', ra, rb)
            self.__render_hydrothermal_vents(trench_w, dom['hue_shift'])

        # 3. Subterranean Crystal Sea Entrance Arch!
        crys_w = self.__realm_weight('crystal', ra, rb, u)
        if crys_w > 0.03:
            dom = self.__dominant_realm('crystal', ra, rb)
            arch_depth = dom['index'] * self.__zone_h + self.__zone_h * 0.14
            arch_sy = arch_depth - self.__cam_depth
            if -10.0 <= arch_sy <= h + 10.0:
                self.__render_crystal_arch(arch_sy, crys_w, dom['hue_shift'])

        # 4. Sunken Atlantean Ruins: Fluted Columns & Mossy Archways!
        ruins_w = self.__realm_weight('ruins', ra, rb, u)
        if ruins_w > 0.03:
            dom = self.__dominant_realm('ruins', ra, rb)
            self.__render_atlantean_ruins(dom, ruins_w)

        # 5. Infinite Procedural Epoch Breakthrough: Glowing Abyssal Rift Arch!
        for r_chk in (ra, rb):
            if r_chk['rift_breakthrough']:
                rift_depth = r_chk['index'] * self.__zone_h + self.__zone_h * 0.12
                rift_sy = rift_depth - self.__cam_depth
                if -10.0 <= rift_sy <= h + 10.0:
                    self.__render_abyssal_rift(rift_sy, r_chk['hue_shift'])

    def __render_kelp_forest(self, alpha: float, hue_shift: float):
        w, h = self.__w, self.__h
        now = self.__time
        k_dark = np.array(_shift_rgb_hue((12.0, 62.0, 42.0), hue_shift * 0.6))
        k_lit = np.array(_shift_rgb_hue((48.0, 152.0, 82.0), hue_shift * 0.6))
        k_alb = np.array(_shift_rgb_hue((96.0, 198.0, 112.0), hue_shift * 0.6))

        # Two parallax bands of tall undulating kelp fronds on left & right flanks
        frond_xs = (
            [0.08, 0.16, 0.23, 0.77, 0.84, 0.92]
            if w >= 48
            else [0.11, 0.22, 0.78, 0.89]
        )
        for fi, xf in enumerate(frond_xs):
            base_x = w * xf
            bg_layer = (fi % 2 == 1)
            par_scale = 0.58 if bg_layer else 0.92
            layer_a = alpha * (0.62 if bg_layer else 0.94)
            col_stem = k_dark * (0.75 if bg_layer else 1.0)
            col_leaf = k_lit * (0.68 if bg_layer else 1.0)

            for y in range(h):
                wd = self.__cam_depth * par_scale + y
                sway = (
                    math.sin(wd * 0.22 - now * 1.85 + fi * 1.7) * (1.8 * self.__sx)
                    + math.cos(wd * 0.09 + now * 0.9 + fi) * (0.9 * self.__sx)
                )
                sx = int(round(base_x + sway))
                if 0 <= sx < w:
                    self.__blend_pixel(sx, y, col_stem, layer_a)
                    self.__albedo[y, sx] = np.maximum(self.__albedo[y, sx], k_alb * (layer_a * 0.75))
                    # Alternating serrated pixel kelp blades along the stalk
                    blade_phase = int(math.floor(wd * 0.55))
                    if blade_phase % 2 == 0:
                        b_side = 1 if ((blade_phase // 2 + fi) % 2 == 0) else -1
                        lx = sx + b_side
                        if 0 <= lx < w:
                            self.__blend_pixel(lx, y, col_leaf, layer_a * 0.9)
                            self.__albedo[y, lx] = np.maximum(self.__albedo[y, lx], k_alb * layer_a)
                            if w >= 48 and not bg_layer and (0 <= lx + b_side < w):
                                self.__blend_pixel(lx + b_side, y, col_leaf * 0.78, layer_a * 0.65)

    def __render_shipwreck(
        self, center_sy: float, side: int, alpha: float, hue_shift: float
    ):
        """Draw a haunting canted wooden shipwreck hull + broken mast; details light up under searchlight!"""
        w, h = self.__w, self.__h
        sx_s, sy_s = self.__sx, self.__sy

        # Anchor hull on left or right side of the channel, tilted dramatically
        cx = w * (0.76 if side > 0 else 0.24)
        cy = center_sy
        tilt = -0.22 * side  # nose/bow angled inward & slightly up

        hull_amb = np.array(_shift_rgb_hue((14.0, 32.0, 44.0), hue_shift * 0.5))
        hull_rim = np.array(_shift_rgb_hue((38.0, 74.0, 86.0), hue_shift * 0.5))
        wood_alb = np.array(_shift_rgb_hue((182.0, 118.0, 66.0), hue_shift * 0.4))
        plank_dark = np.array(_shift_rgb_hue((94.0, 56.0, 32.0), hue_shift * 0.4))
        brass_alb = np.array((250.0, 206.0, 96.0))
        sail_amb = np.array(_shift_rgb_hue((24.0, 48.0, 60.0), hue_shift * 0.5))

        half_len = int(round(11.0 * sx_s))
        hull_h = max(3, int(round(6.0 * sy_s)))

        # 1. Curved wooden hull body with plank striations & round porthole cutouts
        for dx in range(-half_len, half_len + 1):
            fx = dx / max(1.0, float(half_len))
            # Pointed bow toward center of channel, squared stern toward wall
            bow_taper = (1.0 - max(0.0, (-side * fx)) ** 1.7)
            keel_depth = max(1, int(round(hull_h * (0.45 + 0.55 * bow_taper))))
            deck_y = cy + dx * tilt
            for dy in range(0, keel_depth + 1):
                px = int(round(cx + dx))
                py = int(round(deck_y + dy))
                if 0 <= px < w and 0 <= py < h:
                    is_deck = (dy == 0)
                    # Horizontal plank shading revealed by searchlight
                    is_plank_seam = (dy % 2 == 1)
                    amb = hull_rim if is_deck else hull_amb * (0.85 + 0.15 * (1.0 - dy / max(1, keel_depth)))
                    alb = plank_dark if is_plank_seam else wood_alb
                    # Tiny brass portholes along mid-hull
                    if dy == max(1, hull_h // 2 - 1) and abs(dx) in (2, 5, 8):
                        amb = np.array((4.0, 10.0, 16.0))
                        alb = brass_alb
                    self.__blend_pixel(px, py, amb, alpha * 0.94)
                    self.__albedo[py, px] = alb * alpha
                    self.__solid_mask[py, px] = max(self.__solid_mask[py, px], alpha)

        # 2. Broken mainmast + crosstree + tattered swaying sail shreds
        mast_x = cx - side * (2.5 * sx_s)
        mast_base_y = cy - side * (2.5 * sx_s) * tilt
        mast_h = int(round(10.0 * sy_s))
        for m in range(1, mast_h + 1):
            mx = int(round(mast_x + m * (-tilt * 0.65)))
            my = int(round(mast_base_y - m))
            if 0 <= mx < w and 0 <= my < h:
                self.__blend_pixel(mx, my, hull_rim * 0.9, alpha * 0.92)
                self.__albedo[my, mx] = wood_alb * 0.9 * alpha
                self.__solid_mask[my, mx] = max(self.__solid_mask[my, mx], alpha * 0.9)

        # Yardarm crossbar + ragged fluttering dark sail shreds
        yard_y = int(round(mast_base_y - mast_h * 0.68))
        yard_cx = int(round(mast_x + mast_h * 0.68 * (-tilt * 0.65)))
        yard_half = max(2, int(round(4.5 * sx_s)))
        for ox in range(-yard_half, yard_half + 1):
            px = yard_cx + ox
            if 0 <= px < w and 0 <= yard_y < h:
                self.__blend_pixel(px, yard_y, hull_rim * 0.85, alpha * 0.9)
                self.__albedo[yard_y, px] = wood_alb * 0.85 * alpha
            # Tattered sail curtains hanging down & undulating gently
            if abs(ox) <= yard_half - 1 and (ox % 2 != 0 or abs(ox) <= 1):
                shred_len = max(1, int(round((3.2 - abs(ox) * 0.45) * sy_s)))
                flutter = math.sin(self.__time * 2.4 + ox * 0.9) * 0.7
                for sy_off in range(1, shred_len + 1):
                    sx_p = int(round(px + flutter * (sy_off / max(1, shred_len))))
                    sy_p = yard_y + sy_off
                    if 0 <= sx_p < w and 0 <= sy_p < h:
                        self.__blend_pixel(sx_p, sy_p, sail_amb, alpha * 0.72)
                        self.__albedo[sy_p, sx_p] = np.array((148.0, 146.0, 126.0)) * alpha * 0.75

    def __render_hydrothermal_vents(self, alpha: float, hue_shift: float):
        """Black-smoker hydrothermal chimneys on trench ledges belching dark smoke plumes."""
        w, h = self.__w, self.__h
        now = self.__time
        # Place two chimneys along the walls, repeating smoothly with world depth
        step_d = 20.0 * self.__sy
        d_start = math.floor((self.__cam_depth - 6.0) / step_d) * step_d
        d_cur = d_start
        vent_mouths: list[tuple[float, float, int]] = []
        while d_cur < self.__cam_depth + h + 8.0:
            sy = d_cur - self.__cam_depth
            vi = int(round(d_cur / step_d))
            side = -1 if (vi % 2 == 0) else 1
            iy = max(0, min(h - 1, int(round(sy))))
            wall_x = self.__wall_left[iy] if side < 0 else self.__wall_right[iy]
            inward = 1.0 if side < 0 else -1.0
            vx = wall_x + inward * (2.2 * self.__sx)
            vent_mouths.append((vx, sy, side))

            # Draw jagged volcanic vent chimney (dark basalt ambient, warm mineral albedo, glowing throat!)
            chim_h = max(3, int(round(5.5 * self.__sy)))
            for dy in range(chim_h):
                py = int(round(sy + dy))
                if py < 0 or py >= h:
                    continue
                half_w = 1 + (dy // 2)
                for ox in range(-half_w, half_w + 1):
                    px = int(round(vx + ox))
                    if 0 <= px < w:
                        rim = 1.6 if abs(ox) == half_w else 1.0
                        self.__blend_pixel(px, py, np.array((24.0 * rim, 16.0 * rim, 18.0 * rim)), alpha * 0.96)
                        self.__albedo[py, px] = np.array((144.0, 92.0, 60.0)) * alpha
                        self.__solid_mask[py, px] = max(self.__solid_mask[py, px], alpha)
            # Superheated glowing molten throat at top of chimney!
            glow_p = 0.78 + 0.22 * math.sin(now * 4.5 + vi * 2.3)
            throat_c = _shift_rgb_hue((255.0, 142.0, 34.0), hue_shift * 0.7)
            self.__add_subpixel(vx, sy - 0.2, (throat_c[0] * glow_p * alpha, throat_c[1] * glow_p * alpha, throat_c[2] * glow_p * alpha))
            self.__add_subpixel(vx - 0.8, sy + 0.2, (throat_c[0] * 0.55 * glow_p * alpha, throat_c[1] * 0.40 * glow_p * alpha, throat_c[2] * 0.25 * glow_p * alpha))
            self.__add_subpixel(vx + 0.8, sy + 0.2, (throat_c[0] * 0.55 * glow_p * alpha, throat_c[1] * 0.40 * glow_p * alpha, throat_c[2] * 0.25 * glow_p * alpha))
            d_cur += step_d

        # Rising dark charcoal smoke billows from visible vent mouths (warm orange underglow at base!)
        for vx, vy, side in vent_mouths:
            for vp in self.__vent_particles:
                if vp['side'] != side or vp['ember']:
                    continue
                age = vp['age']
                px = vx + math.sin(now * 2.2 + vp['seed'] + age * 4.2) * (1.6 + age * 2.4) + vp['drift'] * age * 1.4
                py = vy - 0.8 - age * (14.5 * self.__sy)
                if -2.0 <= py <= h + 2.0 and -2.0 <= px <= w + 2.0:
                    fade = (1.0 - age) * math.sin(min(1.0, age * 4.0) * math.pi * 0.5) * alpha
                    ix, iy = int(round(px)), int(round(py))
                    if 0 <= ix < w and 0 <= iy < h:
                        # Subtle molten orange underglow near mouth fading to charcoal-ash smoke higher up
                        heat = max(0.0, 1.0 - age * 2.8)
                        smoke_col = np.array((
                            32.0 + 95.0 * heat,
                            24.0 + 38.0 * heat,
                            28.0 + 8.0 * heat,
                        ))
                        self.__blend_pixel(ix, iy, smoke_col, fade * 0.78)
                        self.__albedo[iy, ix] = np.maximum(
                            self.__albedo[iy, ix], np.array((116.0, 96.0, 84.0)) * fade * 0.85
                        )

    def __render_crystal_arch(self, arch_sy: float, alpha: float, hue_shift: float):
        """Glowing mineral stalactite/crystal arch at the entrance of the Subterranean Crystal Sea."""
        w, h = self.__w, self.__h
        c_aq = np.array(_shift_rgb_hue((58.0, 238.0, 248.0), hue_shift))
        c_am = np.array(_shift_rgb_hue((178.0, 86.0, 255.0), hue_shift))
        c_rock = np.array(_shift_rgb_hue((20.0, 28.0, 52.0), hue_shift))

        half_span = w * 0.50
        for x in range(w):
            nx = (x - w * 0.5) / max(1.0, half_span)
            # Graceful stone-and-crystal arch vault rising over the center channel
            arch_curve = (nx * nx) * (7.2 * self.__sy)
            top_y = arch_sy - 3.0 * self.__sy + arch_curve * 0.35
            bot_y = arch_sy + 1.2 * self.__sy + arch_curve
            # Leave a crisp passable opening in the middle, thicker mineral pillars at sides
            thick = max(0.0, (abs(nx) - 0.16) * (6.2 * self.__sy)) + 1.6 * self.__sy
            if abs(nx) < 0.18:
                thick *= 0.55
            y0 = int(round(top_y))
            y1 = int(round(min(bot_y, top_y + thick)))
            for py in range(max(0, y0), min(h, y1 + 1)):
                is_edge = (py == y1 or py == y0)
                col = (c_aq if (x % 3 != 0) else c_am) if is_edge else c_rock
                a = alpha * (0.92 if is_edge else 0.85)
                self.__blend_pixel(x, py, col, a)
                self.__albedo[py, x] = (c_aq * 0.7 + c_am * 0.3) * alpha
                self.__solid_mask[py, x] = max(self.__solid_mask[py, x], a)
            # Hanging crystalline icicles / stalactites beneath the arch!
            if x % 4 == 0 and abs(nx) > 0.20:
                sp_len = 2 + (x % 3)
                col_s = c_aq if ((x // 4) % 2 == 0) else c_am
                for k in range(1, sp_len + 1):
                    py = y1 + k
                    if 0 <= py < h:
                        self.__blend_pixel(x, py, col_s * (1.0 - k * 0.15), alpha * 0.9)

    def __render_atlantean_ruins(self, dom: dict[str, Any], alpha: float):
        """Ancient fluted marble/obsidian columns, mossy archways, and carved obelisks."""
        w, h = self.__w, self.__h
        hs = dom['hue_shift']
        zone_start = dom['index'] * self.__zone_h

        col_amb = np.array(_shift_rgb_hue((20.0, 34.0, 46.0), hs * 0.5))
        col_flute = np.array(_shift_rgb_hue((9.0, 15.0, 22.0), hs * 0.5))
        marble_alb = np.array(_shift_rgb_hue((176.0, 174.0, 154.0), hs * 0.35))
        flute_alb = np.array(_shift_rgb_hue((64.0, 74.0, 82.0), hs * 0.35))
        moss_amb = np.array(_shift_rgb_hue((16.0, 56.0, 48.0), hs * 0.5))
        moss_alb = np.array(_shift_rgb_hue((72.0, 158.0, 112.0), hs * 0.5))

        # 1. Grand Mossy Stone Archways spanning the background at 25% and 70% of the zone
        for arch_frac in (0.26, 0.70):
            arch_sy = (zone_start + self.__zone_h * arch_frac) - self.__cam_depth
            if -8.0 <= arch_sy <= h + 10.0:
                for x in range(int(w * 0.14), int(w * 0.86)):
                    nx = (x - w * 0.5) / max(1.0, w * 0.36)
                    if abs(nx) <= 1.0:
                        vault_y = arch_sy + (nx * nx) * (6.5 * self.__sy)
                        arch_thick = 2 if h >= 24 else 1
                        for oy in range(arch_thick):
                            py = int(round(vault_y + oy))
                            if 0 <= py < h:
                                # Keystone slightly brighter/taller at center
                                is_key = abs(x - w // 2) <= 1
                                c_a = col_amb * (1.25 if is_key else 0.95)
                                self.__blend_pixel(x, py, c_a, alpha * 0.88)
                                self.__albedo[py, x] = marble_alb * (0.95 if is_key else 0.78) * alpha
                                self.__solid_mask[py, x] = max(self.__solid_mask[py, x], alpha * 0.85)
                        # Hanging sea-moss tendrils dripping from the stone arch
                        if x % 5 == 0:
                            m_len = 2 + (x % 3)
                            for my in range(1, m_len + 1):
                                py = int(round(vault_y + arch_thick + my - 1))
                                if 0 <= py < h:
                                    self.__blend_pixel(x, py, moss_amb, alpha * 0.78)
                                    self.__albedo[py, x] = moss_alb * alpha * 0.8

        # 2. Monumental Fluted Classical Columns standing along left & right flanks
        col_specs = (
            [(0.12, 0.0, 18.0), (0.22, 11.0, 15.0), (0.78, 5.0, 17.0), (0.88, 16.0, 19.0)]
            if w >= 48
            else [(0.15, 0.0, 11.0), (0.85, 6.0, 11.0)]
        )
        col_half_w = 2 if w >= 48 else 1
        period = 28.0 * self.__sy
        for ci, (xf, phase_d, col_h_base) in enumerate(col_specs):
            cx = int(round(w * xf))
            col_h = col_h_base * self.__sy
            # Repeat tall columns cleanly down the ruins realm
            d_start = math.floor((self.__cam_depth - col_h) / period) * period + phase_d * self.__sy
            d_cur = d_start
            while d_cur < self.__cam_depth + h + col_h:
                top_sy = d_cur - self.__cam_depth
                bot_sy = top_sy + col_h
                if bot_sy >= 0 and top_sy < h:
                    y0 = max(0, int(round(top_sy)))
                    y1 = min(h - 1, int(round(bot_sy)))
                    for py in range(y0, y1 + 1):
                        # Stepped Doric/Ionic capital at top & plinth at bottom
                        is_cap = (py - int(round(top_sy))) <= 1
                        is_base = (int(round(bot_sy)) - py) <= 1
                        hw = col_half_w + (1 if (is_cap or is_base) else 0)
                        for ox in range(-hw, hw + 1):
                            px = cx + ox
                            if 0 <= px < w:
                                # Vertical fluting stripes on shaft (crisp contrast even in bright beam!)
                                fluted = (not is_cap) and (not is_base) and (ox % 2 != 0)
                                c_a = col_flute if fluted else col_amb
                                c_l = flute_alb if fluted else marble_alb
                                # Subtle mossy top edge on broken capitals
                                if is_cap and (py == int(round(top_sy))) and ((px + ci) % 2 == 0):
                                    c_a = moss_amb
                                    c_l = moss_alb
                                self.__blend_pixel(px, py, c_a, alpha * 0.94)
                                self.__albedo[py, px] = c_l * alpha
                                self.__solid_mask[py, px] = max(self.__solid_mask[py, px], alpha)
                d_cur += period

    def __render_abyssal_rift(self, rift_sy: float, hue_shift: float):
        """Glowing prismatic dimensional rift arch marking each new infinite procedural epoch."""
        w, h = self.__w, self.__h
        now = self.__time
        r1, g1, b1 = hsv_to_rgb((hue_shift + now * 0.12) % 1.0, 0.85, 1.0)
        r2, g2, b2 = hsv_to_rgb((hue_shift + 0.42 + now * 0.12) % 1.0, 0.85, 1.0)
        c1 = np.array([r1 * 255.0, g1 * 255.0, b1 * 255.0])
        c2 = np.array([r2 * 255.0, g2 * 255.0, b2 * 255.0])

        for x in range(w):
            nx = (x - w * 0.5) / max(1.0, w * 0.5)
            arch_y = rift_sy + (nx * nx) * (5.5 * self.__sy) + math.sin(x * 0.55 + now * 4.5) * 0.7
            # Glowing crackle band framing left & right, shimmering energy veil across center
            pulse = 0.72 + 0.28 * math.sin(now * 6.0 + x * 0.4)
            col = c1 * (0.5 + 0.5 * math.sin(x * 0.25 + now * 2.5)) + c2 * (0.5 - 0.5 * math.sin(x * 0.25 + now * 2.5))
            if abs(nx) > 0.32:
                for oy in range(-2, 3):
                    py = int(round(arch_y + oy))
                    if 0 <= py < h:
                        if oy == 0:
                            self.__canvas[py, x] = np.minimum(255.0, self.__canvas[py, x] + col * pulse * 0.95)
                        else:
                            self.__blend_pixel(x, py, np.array((16.0, 12.0, 26.0)), 0.85)
                            self.__albedo[py, x] = col * 0.85
            else:
                # Translucent shimmering energy veil the bathysphere slices through!
                self.__add_subpixel(float(x), arch_y, (col[0] * pulse * 0.65, col[1] * pulse * 0.65, col[2] * pulse * 0.65))

    # ------------------------------------------------------------------
    # MARINE CREATURES (FISH, MANTA RAY, ANGLERFISH BODIES)
    # ------------------------------------------------------------------

    def __render_creatures(
        self, ra: dict[str, Any], rb: dict[str, Any], u: float
    ):
        w, h = self.__w, self.__h
        now = self.__time

        # 1. Schools of Neon Tropical Fish (Coral Shallows) & Silver Lanternfish (Twilight)
        coral_w = self.__realm_weight('coral', ra, rb, u)
        twi_w = self.__realm_weight('twilight', ra, rb, u)
        if coral_w > 0.03:
            dom = self.__dominant_realm('coral', ra, rb)
            hs = dom['hue_shift']
            for f in self.__fish:
                fx, fy = f['x'], f['y']
                if fy < max(1.5, -self.__cam_depth + 1.5):
                    continue
                d = 1.0 if f['dir'] >= 0 else -1.0
                col = np.array(_shift_rgb_hue((float(f['col'][0]), float(f['col'][1]), float(f['col'][2])), hs))
                tail_wag = math.sin(now * 14.0 + f['phase']) * 0.45
                # Crisp 3px neon tropical fish (body + highlight + wagging tail!)
                self.__blend_subpixel(fx, fy, col, coral_w * 0.96)
                self.__blend_subpixel(fx + d * 0.9, fy, np.minimum(255.0, col * 1.15), coral_w * 0.92)
                self.__blend_subpixel(fx - d * 1.0, fy + tail_wag, col * 0.72, coral_w * 0.88)
                if f['big']:
                    self.__blend_subpixel(fx, fy - 0.7, np.minimum(255.0, col * 1.18), coral_w * 0.82)

        if twi_w > 0.03:
            dom = self.__dominant_realm('twilight', ra, rb)
            hs = dom['hue_shift']
            silv = np.array(_shift_rgb_hue((138.0, 178.0, 224.0), hs * 0.5))
            phot = _shift_rgb_hue((95.0, 240.0, 255.0), hs)
            for f in self.__fish:
                fx, fy = f['x'], f['y']
                d = 1.0 if f['dir'] >= 0 else -1.0
                self.__blend_subpixel(fx, fy, silv * 0.65, twi_w * 0.86)
                self.__blend_subpixel(fx - d * 1.0, fy, silv * 0.42, twi_w * 0.75)
                # Tiny shimmering cyan lanternfish photophore dot!
                tw = 0.65 + 0.35 * math.sin(now * 6.5 + f['phase'])
                self.__add_subpixel(fx + d * 0.5, fy + 0.3, (phot[0] * tw * twi_w * 0.85, phot[1] * tw * twi_w * 0.85, phot[2] * tw * twi_w * 0.85))

        # 2. Graceful Gliding Manta Ray Silhouette (Twilight Zone!)
        if twi_w > 0.04:
            dom = self.__dominant_realm('twilight', ra, rb)
            hs = dom['hue_shift']
            mt = self.__manta
            mx, my = mt['x'], mt['y']
            d = mt['dir']
            flap = math.sin(mt['phase'])
            m_amb = np.array(_shift_rgb_hue((18.0, 38.0, 82.0), hs * 0.5))
            m_rim = np.array(_shift_rgb_hue((64.0, 128.0, 206.0), hs * 0.5))
            m_alb = np.array(_shift_rgb_hue((154.0, 202.0, 244.0), hs * 0.5))

            # Wide majestic diamond wingspan + graceful flapping wingtips + cephalic lobes + whip tail!
            span = 7 if w >= 48 else 4
            for wx in range(-span, span + 1):
                f_wing = abs(wx) / max(1.0, float(span))
                wing_y = my + flap * (f_wing * f_wing) * (2.8 * self.__sy) - (1.0 - f_wing) * 0.7
                thickness = max(1, int(round((1.0 - f_wing * 0.72) * (3.2 * self.__sy))))
                for ty in range(-thickness // 2, thickness // 2 + 1):
                    px = int(round(mx + wx * d))
                    py = int(round(wing_y + ty))
                    if 0 <= px < w and 0 <= py < h:
                        is_top = (ty == -thickness // 2)
                        self.__blend_pixel(px, py, m_rim if is_top else m_amb, twi_w * 0.96)
                        self.__albedo[py, px] = m_alb * (1.0 if not is_top else 0.78) * twi_w
                        self.__solid_mask[py, px] = max(self.__solid_mask[py, px], twi_w * 0.92)
            # Subtle pale cephalic horn lobe at front nose
            nose_x = int(round(mx + d * (span * 0.35 + 1.5)))
            nose_y = int(round(my - 0.5))
            self.__blend_pixel(nose_x, nose_y, m_rim, twi_w * 0.85)
            # Trailing graceful whip tail behind the manta ray
            tail_len = 7 if w >= 48 else 4
            for tk in range(1, tail_len + 1):
                tx = int(round(mx - d * (span * 0.45 + tk)))
                ty = int(round(my + 0.4 + math.sin(mt['phase'] - tk * 0.62) * 0.95))
                if 0 <= tx < w and 0 <= ty < h:
                    self.__blend_pixel(tx, ty, m_rim * 0.68, twi_w * max(0.25, 0.90 - tk * 0.09))
                    self.__albedo[ty, tx] = m_alb * 0.68 * twi_w

        # 3. Eerie Anglerfish Silhouettes in Hadal Trench (dark in ambient, revealed vividly by searchlight!)
        trench_w = self.__realm_weight('trench', ra, rb, u)
        if trench_w > 0.04:
            dom = self.__dominant_realm('trench', ra, rb)
            hs = dom['hue_shift']
            body_amb = np.array((8.0, 5.0, 10.0))
            body_alb = np.array(_shift_rgb_hue((152.0, 52.0, 68.0), hs * 0.6))
            fin_alb = np.array(_shift_rgb_hue((112.0, 38.0, 54.0), hs * 0.6))
            teeth_alb = np.array((248.0, 242.0, 224.0))

            for ang in self.__anglers:
                ax, ay = ang['x'], ang['y']
                d = 1 if ang['dir'] >= 0 else -1
                # Menacing bulbous deep-sea body (~6x4 on 64x32, ~4x3 on 32x16)
                bw = 3 if w >= 48 else 2
                bh = 2 if h >= 24 else 1
                for oy in range(-bh, bh + 1):
                    for ox in range(-bw, bw + 1):
                        # Rounded bulbous body with open jaw notch in front
                        if (ox * ox) / max(1.0, float(bw * bw)) + (oy * oy) / max(1.0, float((bh + 0.3) ** 2)) > 1.15:
                            continue
                        if ox == bw and oy == 0:
                            continue  # gaping dark mouth cavity!
                        px = int(round(ax + ox * d))
                        py = int(round(ay + oy))
                        if 0 <= px < w and 0 <= py < h:
                            is_tooth = (ox >= bw - 1 and abs(oy) == 1)
                            self.__blend_pixel(px, py, body_amb, trench_w * 0.92)
                            self.__albedo[py, px] = (teeth_alb if is_tooth else body_alb) * trench_w
                            self.__solid_mask[py, px] = max(self.__solid_mask[py, px], trench_w)
                # Tail fin wagging behind anglerfish
                tail_x = int(round(ax - d * (bw + 1)))
                tail_wag = int(round(math.sin(ang['phase'] * 2.5) * 0.7))
                for oy in (-1, 0, 1):
                    py = int(round(ay + oy + tail_wag))
                    if 0 <= tail_x < w and 0 <= py < h:
                        self.__blend_pixel(tail_x, py, body_amb, trench_w * 0.85)
                        self.__albedo[py, tail_x] = fin_alb * trench_w

    # ------------------------------------------------------------------
    # SELF-LUMINOUS OVERLAYS (JELLYFISH, ANGLER LURES, EMBERS, EELS, RUNES)
    # ------------------------------------------------------------------

    def __render_luminous_overlays(
        self, ra: dict[str, Any], rb: dict[str, Any], u: float
    ):
        w, h = self.__w, self.__h
        now = self.__time

        # 1. Pulsing Neon Translucent Bioluminescent Jellyfish!
        jelly_w = self.__realm_weight('jellyfish', ra, rb, u)
        if jelly_w > 0.02:
            dom = self.__dominant_realm('jellyfish', ra, rb)
            hs = dom['hue_shift']
            for j in self.__jellies:
                jx, jy = j['x'], j['y']
                if jy < -6.0 or jy > h + 7.0:
                    continue
                pulse = math.sin(now * j['pulse_spd'] + j['pulse_p'])
                contract = 0.84 + 0.22 * pulse
                bright = (0.86 + 0.22 * max(0.0, pulse)) * jelly_w
                bell_c = np.array(_shift_rgb_hue((float(j['bell_col'][0]), float(j['bell_col'][1]), float(j['bell_col'][2])), hs))
                tent_c = np.array(_shift_rgb_hue((float(j['tent_col'][0]), float(j['tent_col'][1]), float(j['tent_col'][2])), hs))
                core_c = np.minimum(255.0, bell_c * 0.45 + 152.0)

                sz = j['size']
                ix, iy = int(round(jx)), int(round(jy))
                bell_rx = (2.6 if sz == 2 else 1.5) * contract
                bell_ry = (2.1 if sz == 2 else 1.3) / max(0.80, contract)

                # Rich soft radial bioluminescent halo lighting the midnight indigo water!
                rad_x = 4 if sz == 2 else 2
                rad_y = 3 if sz == 2 else 2
                for oy in range(-rad_y, rad_y + 1):
                    for ox in range(-rad_x, rad_x + 1):
                        d2 = (ox / (bell_rx + 1.9)) ** 2 + ((oy + 0.6) / (bell_ry + 1.6)) ** 2
                        if d2 < 1.0:
                            aura = ((1.0 - d2) ** 1.6) * bright * 0.34
                            self.__add_pixel(ix + ox, iy + oy, (bell_c[0] * aura, bell_c[1] * aura, bell_c[2] * aura))

                # Crisp glowing translucent umbrella dome (filled pixel bell + luminous rim + bright core!)
                bx_lim = 2 if sz == 2 else 1
                by_lim = 2 if sz == 2 else 1
                for oy in range(-by_lim, 1):
                    for ox in range(-bx_lim, bx_lim + 1):
                        # Rounded dome top corners cut cleanly
                        if oy == -by_lim and abs(ox) == bx_lim:
                            continue
                        px, py = ix + ox, iy + oy
                        if 0 <= px < w and 0 <= py < h:
                            if oy == -1 and ox == 0:
                                c = core_c * bright
                            elif oy == 0:
                                # Bright glowing scalloped lower fringe!
                                fringe = 1.05 if (ox % 2 == 0) else 0.78
                                c = np.minimum(255.0, bell_c * fringe) * bright
                            else:
                                c = bell_c * (0.94 * bright)
                            self.__canvas[py, px] = np.minimum(255.0, self.__canvas[py, px] * 0.35 + c)

                # Vibrant undulating trailing bioluminescent tentacles!
                t_offsets = (-1.6, -0.55, 0.55, 1.6) if sz == 2 else (-0.85, 0.0, 0.85)
                t_len = 7 if sz == 2 else 5
                for ti, tox in enumerate(t_offsets):
                    for seg in range(1, t_len + 1):
                        wig = math.sin(now * 4.6 + j['pulse_p'] - seg * 0.78 + ti * 1.15) * (0.35 + seg * 0.16)
                        tx = jx + tox * contract + wig
                        ty = jy + seg * 0.92
                        tfade = ((1.0 - seg / (t_len + 2.4)) ** 0.85) * bright * 0.95
                        self.__add_subpixel(tx, ty, (tent_c[0] * tfade, tent_c[1] * tfade, tent_c[2] * tfade))

        # 2. Hadal Trench: Glowing Anglerfish Lures & Superheated Rising Vent Embers!
        trench_w = self.__realm_weight('trench', ra, rb, u)
        if trench_w > 0.03:
            dom = self.__dominant_realm('trench', ra, rb)
            hs = dom['hue_shift']
            for ang in self.__anglers:
                ax, ay = ang['x'], ang['y']
                d = 1.0 if ang['dir'] >= 0 else -1.0
                bob = math.sin(ang['phase'] * 2.2) * 0.65
                lure_x = ax + d * (4.6 if w >= 48 else 2.8)
                lure_y = ay - (1.8 if h >= 24 else 1.2) + bob
                lc = _shift_rgb_hue((float(ang['lure_col'][0]), float(ang['lure_col'][1]), float(ang['lure_col'][2])), hs)
                pulse = (0.74 + 0.26 * math.sin(now * 5.2 + ang['phase'])) * trench_w

                # Faint glowing esca stalk arching forward from forehead
                stalk_x = ax + d * (2.6 if w >= 48 else 1.6)
                stalk_y = ay - (2.3 if h >= 24 else 1.4) + bob * 0.4
                self.__add_subpixel(stalk_x, stalk_y, (lc[0] * 0.25 * pulse, lc[1] * 0.25 * pulse, lc[2] * 0.25 * pulse))

                # Bright eerie glowing bulb lure + soft bioluminescent halo!
                self.__add_subpixel(lure_x, lure_y, (min(255.0, lc[0] + 55.0) * pulse, min(255.0, lc[1] + 55.0) * pulse, min(255.0, lc[2] + 55.0) * pulse))
                for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
                    self.__add_subpixel(lure_x + ox, lure_y + oy, (lc[0] * 0.34 * pulse, lc[1] * 0.34 * pulse, lc[2] * 0.34 * pulse))

                # Tiny menacing glowing eye glint on anglerfish head
                eye_x = ax + d * (1.2 if w >= 48 else 0.7)
                eye_y = ay - (0.7 if h >= 24 else 0.4)
                self.__add_subpixel(eye_x, eye_y, (255.0 * 0.55 * trench_w, 90.0 * 0.55 * trench_w, 40.0 * 0.55 * trench_w))

            # Rising glowing orange/amber hydrothermal vent embers!
            step_d = 20.0 * self.__sy
            d_start = math.floor((self.__cam_depth - 6.0) / step_d) * step_d
            d_cur = d_start
            e_col = _shift_rgb_hue((255.0, 152.0, 36.0), hs * 0.7)
            while d_cur < self.__cam_depth + h + 8.0:
                sy = d_cur - self.__cam_depth
                vi = int(round(d_cur / step_d))
                side = -1 if (vi % 2 == 0) else 1
                iy = max(0, min(h - 1, int(round(sy))))
                wall_x = self.__wall_left[iy] if side < 0 else self.__wall_right[iy]
                vx = wall_x + (2.2 if side < 0 else -2.2) * self.__sx
                for vp in self.__vent_particles:
                    if vp['side'] != side or not vp['ember']:
                        continue
                    age = vp['age']
                    px = vx + math.sin(now * 3.8 + vp['seed'] + age * 6.0) * (1.2 + age * 1.8) + vp['drift'] * age
                    py = sy - 0.5 - age * (16.0 * self.__sy)
                    if -1.0 <= py <= h + 1.0:
                        fl = (1.0 - age) * (0.72 + 0.28 * math.sin(now * 12.0 + vp['seed'])) * trench_w
                        self.__add_subpixel(px, py, (e_col[0] * fl, e_col[1] * fl, e_col[2] * fl))
                d_cur += step_d

        # 3. Subterranean Crystal Sea: Luminous Undulating Sea-Dragons / Ribbon Eels!
        crys_w = self.__realm_weight('crystal', ra, rb, u)
        if crys_w > 0.03:
            dom = self.__dominant_realm('crystal', ra, rb)
            hs = dom['hue_shift']
            for eel in self.__eels:
                ec = _shift_rgb_hue((float(eel['col'][0]), float(eel['col'][1]), float(eel['col'][2])), hs)
                d = eel['dir']
                segs = 13 if w >= 48 else 7
                for s in range(segs):
                    f = s / float(max(1, segs - 1))
                    ex = eel['x'] - d * s * 1.08
                    ey = eel['y'] + math.sin(eel['phase'] - s * 0.62) * (2.5 * self.__sy)
                    bright = (1.0 - f * 0.52) * crys_w
                    self.__add_subpixel(ex, ey, (ec[0] * bright, ec[1] * bright, ec[2] * bright))
                    if s == 0:
                        # Bright luminous sea-dragon head + glowing horns/whiskers
                        self.__add_subpixel(ex + d * 0.8, ey, (255.0 * crys_w, 252.0 * crys_w, 255.0 * crys_w))
                        self.__add_subpixel(ex - d * 0.5, ey - 1.1, (ec[0] * 0.92 * crys_w, ec[1] * 0.92 * crys_w, ec[2] * 0.92 * crys_w))
                        self.__add_subpixel(ex - d * 0.5, ey + 1.0, (ec[0] * 0.65 * crys_w, ec[1] * 0.65 * crys_w, ec[2] * 0.65 * crys_w))
                    elif s % 2 == 1 and f < 0.82:
                        # Translucent glowing dorsal & ventral fin crests
                        self.__add_subpixel(ex, ey - 0.95, (ec[0] * bright * 0.72, ec[1] * bright * 0.72, ec[2] * bright * 0.72))

        # 4. Sunken Atlantean Ruins: Softly Pulsing Golden Rune Glyphs & Arch Keystones!
        ruins_w = self.__realm_weight('ruins', ra, rb, u)
        if ruins_w > 0.03:
            dom = self.__dominant_realm('ruins', ra, rb)
            hs = dom['hue_shift']
            rune_gold = _shift_rgb_hue((255.0, 206.0, 72.0), hs * 0.5)
            rune_cyan = _shift_rgb_hue((110.0, 242.0, 224.0), hs * 0.5)

            # Glowing golden keystone glyph centered in each mossy Atlantean archway!
            zone_start = dom['index'] * self.__zone_h
            for arch_frac in (0.26, 0.70):
                arch_sy = (zone_start + self.__zone_h * arch_frac) - self.__cam_depth
                if 0.0 <= arch_sy < float(h):
                    kp = (0.62 + 0.38 * math.sin(now * 2.4 + arch_frac * 6.0)) * ruins_w
                    kx, ky = w // 2, int(round(arch_sy))
                    self.__add_pixel(kx, ky, (rune_gold[0] * kp, rune_gold[1] * kp, rune_gold[2] * kp))
                    self.__add_pixel(kx - 1, ky, (rune_gold[0] * kp * 0.55, rune_gold[1] * kp * 0.55, rune_gold[2] * kp * 0.55))
                    self.__add_pixel(kx + 1, ky, (rune_gold[0] * kp * 0.55, rune_gold[1] * kp * 0.55, rune_gold[2] * kp * 0.55))

            col_xs = [0.12, 0.22, 0.78, 0.88] if w >= 48 else [0.15, 0.85]
            step_r = 8.0 * self.__sy
            d_start = math.floor((self.__cam_depth - 4.0) / step_r) * step_r
            d_cur = d_start
            while d_cur < self.__cam_depth + h + 4.0:
                sy = d_cur - self.__cam_depth
                ri = int(round(d_cur / step_r))
                for ci, xf in enumerate(col_xs):
                    if (ri + ci) % 2 != 0:
                        continue
                    rx = w * xf
                    ry = sy
                    if 0.0 <= ry < float(h):
                        pulse = (0.48 + 0.52 * (0.5 + 0.5 * math.sin(now * 2.1 + ri * 1.4 + ci * 2.1))) * ruins_w
                        rc = rune_gold if ((ri + ci // 2) % 3 != 0) else rune_cyan
                        ix, iy = int(round(rx)), int(round(ry))
                        self.__add_pixel(ix, iy, (rc[0] * pulse, rc[1] * pulse, rc[2] * pulse))
                        self.__add_pixel(ix, iy - 1, (rc[0] * pulse * 0.65, rc[1] * pulse * 0.65, rc[2] * pulse * 0.65))
                        self.__add_pixel(ix, iy + 1, (rc[0] * pulse * 0.65, rc[1] * pulse * 0.65, rc[2] * pulse * 0.65))
                        if w >= 48:
                            self.__add_pixel(ix - 1, iy, (rc[0] * pulse * 0.52, rc[1] * pulse * 0.52, rc[2] * pulse * 0.52))
                            self.__add_pixel(ix + 1, iy, (rc[0] * pulse * 0.52, rc[1] * pulse * 0.52, rc[2] * pulse * 0.52))
                d_cur += step_r

    # ------------------------------------------------------------------
    # HERO BATHYSPHERE, RISING BUBBLE STREAM & MARINE SNOW
    # ------------------------------------------------------------------

    def __render_bubbles(self):
        for b in self.__bubbles:
            frac = b['age'] / b['life']
            fade = math.sin(min(1.0, frac * 5.0) * math.pi * 0.5) * (1.0 - frac * 0.78) * b['bright']
            # Crisp delicate individual silver-cyan air bubble
            ix, iy = int(round(b['x'])), int(round(b['y']))
            self.__add_pixel(ix, iy, (148.0 * fade, 218.0 * fade, 255.0 * fade))

    def __render_bathysphere(self):
        """Render the iconic bright-yellow retro pixel bathysphere / submersible."""
        w, h = self.__w, self.__h
        cx = int(round(self.__sub_x))
        cy = int(round(self.__sub_y))
        d = self.__sub_facing
        now = self.__time

        # Vibrant retro pixel-art palette
        c_top_hi = np.array((255.0, 238.0, 82.0))     # sunlit canary highlight
        c_yellow = np.array((252.0, 206.0, 32.0))     # iconic submersible yellow
        c_ochre = np.array((204.0, 134.0, 16.0))      # shaded lower hull gold
        c_red = np.array((236.0, 44.0, 44.0))         # crisp red hull stripe
        c_skid = np.array((42.0, 50.0, 64.0))         # dark steel bottom skid
        c_glass_c = np.array((98.0, 248.0, 255.0))    # glowing cyan viewport glint
        c_glass_w = np.array((255.0, 218.0, 108.0))   # warm amber interior cabin glow
        c_lamp = np.array((255.0, 252.0, 218.0))      # bright headlamp emitter
        c_prop_hi = np.array((214.0, 232.0, 245.0))   # silver propeller blade
        c_prop_lo = np.array((118.0, 142.0, 162.0))   # shaded propeller hub
        c_shadow = np.array((4.0, 12.0, 22.0))        # subtle silhouette contrast rim

        if w < 48 or h < 24:
            # Compact crisp 5x3 mini-bathysphere for 32x16 displays
            mini_pixels = [
                (-1, -1, c_yellow), (0, -1, c_top_hi),
                (-1, 0, c_red), (0, 0, c_yellow), (1, 0, c_glass_c), (2, 0, c_lamp),
                (-1, 1, c_ochre), (0, 1, c_ochre), (1, 1, c_skid),
            ]
            # Spinning rear propeller
            prop_spin = int(self.__prop_phase) % 2
            mini_pixels.append((-2, 0, c_prop_hi if prop_spin == 0 else c_prop_lo))
            for ox, oy, col in mini_pixels:
                px, py = cx + ox * d, cy + oy
                if 0 <= px < w and 0 <= py < h:
                    self.__canvas[py, px] = col
            return

        # Full iconic 9x5 pixel bathysphere for 64x32 hero display!
        # Subtle dark contrast shadow halo behind hull so bright yellow pops cleanly in bright shallows
        for oy in (-2, -1, 0, 1, 2):
            for ox in (-3, -2, -1, 0, 1, 2, 3, 4):
                if abs(oy) == 2 and (ox < -2 or ox > 2):
                    continue
                px, py = cx + ox * d, cy + oy
                if 0 <= px < w and 0 <= py < h:
                    self.__canvas[py, px] = self.__canvas[py, px] * 0.62 + c_shadow * 0.38

        # Conning tower / top hatch (dy = -2)
        strobe_on = math.sin(now * 4.5) > 0.45
        c_tower_tip = np.array((255.0, 96.0, 62.0)) if strobe_on else c_top_hi

        hull_pixels: list[tuple[int, int, np.ndarray]] = [
            # dy = -2: conning tower + tiny blinking beacon
            (-1, -2, c_ochre),
            (0, -2, c_yellow),
            (1, -2, c_tower_tip),
            # dy = -1: rounded sunlit upper yellow hull
            (-2, -1, c_yellow),
            (-1, -1, c_top_hi),
            (0, -1, c_top_hi),
            (1, -1, c_yellow),
            (2, -1, c_yellow),
            (3, -1, c_ochre),
            # dy = 0: mid hull with stern cap, red accent band, central cyan+amber porthole, yellow nose & headlamp!
            (-3, 0, c_ochre),
            (-2, 0, c_red),
            (-1, 0, c_yellow),
            (0, 0, c_glass_c),
            (1, 0, c_glass_w),
            (2, 0, c_yellow),
            (3, 0, c_yellow),
            (4, 0, c_lamp),
            # dy = +1: shaded lower gold hull with red accent stripe continuing
            (-2, 1, c_ochre),
            (-1, 1, c_red),
            (0, 1, c_ochre),
            (1, 1, c_ochre),
            (2, 1, c_ochre),
            (3, 1, c_skid),
            # dy = +2: gunmetal ballast skid / bottom bumper
            (-1, 2, c_skid),
            (0, 2, c_skid),
            (1, 2, c_skid),
            (2, 2, c_skid),
        ]

        # Animated spinning rear propeller at dx = -4
        spin_frame = int(self.__prop_phase) % 3
        if spin_frame == 0:
            hull_pixels.extend([(-4, -1, c_prop_hi), (-4, 0, c_prop_lo), (-4, 1, c_prop_hi)])
        elif spin_frame == 1:
            hull_pixels.extend([(-4, 0, c_prop_hi)])
        else:
            hull_pixels.extend([(-4, -1, c_prop_lo), (-4, 0, c_prop_hi), (-4, 1, c_prop_lo)])

        for ox, oy, col in hull_pixels:
            px = cx + ox * d
            py = cy + oy
            if 0 <= px < w and 0 <= py < h:
                self.__canvas[py, px] = col

        # Soft warm glow halo right on the nose headlamp & viewport!
        self.__add_pixel(cx + 5 * d, cy, (145.0, 140.0, 95.0))
        self.__add_pixel(cx + 4 * d, cy + 1, (110.0, 115.0, 82.0))

    def __render_motes(
        self, ra: dict[str, Any], rb: dict[str, Any], u: float, darkness: float
    ):
        w, h = self.__w, self.__h
        now = self.__time
        coral_w = self.__realm_weight('coral', ra, rb, u)
        kelp_w = self.__realm_weight('kelp_wreck', ra, rb, u)
        twi_w = self.__realm_weight('twilight', ra, rb, u)
        jelly_w = self.__realm_weight('jellyfish', ra, rb, u)
        crys_w = self.__realm_weight('crystal', ra, rb, u)
        ruins_w = self.__realm_weight('ruins', ra, rb, u)

        dom = rb if u > 0.5 else ra
        hs = dom['hue_shift']

        for m in self.__motes:
            mx, my = m['x'], m['y']
            if my < max(0.0, -self.__cam_depth + 1.0):
                continue
            ix = max(0, min(w - 1, int(mx)))
            iy = max(0, min(h - 1, int(my)))
            if self.__solid_mask[iy, ix] > 0.5:
                continue

            twinkle = 0.45 + 0.55 * math.sin(now * m['speed'] + m['phase'])
            in_beam = float(self.__beam_field[iy, ix])

            # Realm-themed ambient sparkle (sun-motes, bioluminescent plankton, crystal spores, golden dust)
            if jelly_w > 0.25:
                col = _shift_rgb_hue((62.0, 238.0, 255.0) if m['hue'] < 0.5 else (248.0, 96.0, 228.0), hs)
                a = jelly_w * twinkle * 0.72
            elif crys_w > 0.25:
                col = _shift_rgb_hue((88.0, 252.0, 244.0) if m['hue'] < 0.55 else (196.0, 128.0, 255.0), hs)
                a = crys_w * twinkle * 0.68
            elif ruins_w > 0.25:
                col = _shift_rgb_hue((255.0, 214.0, 96.0), hs * 0.5)
                a = ruins_w * twinkle * 0.56
            elif twi_w > 0.25:
                col = _shift_rgb_hue((78.0, 224.0, 255.0), hs)
                a = twi_w * twinkle * 0.58
            elif coral_w + kelp_w > 0.25:
                col = _shift_rgb_hue((220.0, 252.0, 212.0), hs * 0.5)
                a = (coral_w + kelp_w) * twinkle * 0.44
            else:
                col = (180.0, 200.0, 215.0)
                a = 0.14 * twinkle

            # Volumetric sparkle boost whenever a marine-snow speck drifts through the searchlight cone!
            beam_spark = in_beam * (0.45 + 0.55 * darkness) * (0.65 + 0.35 * twinkle)
            r = col[0] * a + 245.0 * beam_spark * 0.65
            g = col[1] * a + 248.0 * beam_spark * 0.65
            b = col[2] * a + 220.0 * beam_spark * 0.65
            if r + g + b > 4.0:
                self.__add_subpixel(mx, my, (r, g, b))

    # ------------------------------------------------------------------
    # FAST PIXEL & SUB-PIXEL COMPOSITING HELPERS
    # ------------------------------------------------------------------

    def __blend_pixel(self, px: int, py: int, rgb: np.ndarray, alpha: float):
        if alpha <= 0.01 or px < 0 or px >= self.__w or py < 0 or py >= self.__h:
            return
        a = min(1.0, alpha)
        inv = 1.0 - a
        self.__canvas[py, px, 0] = self.__canvas[py, px, 0] * inv + float(rgb[0]) * a
        self.__canvas[py, px, 1] = self.__canvas[py, px, 1] * inv + float(rgb[1]) * a
        self.__canvas[py, px, 2] = self.__canvas[py, px, 2] * inv + float(rgb[2]) * a

    def __add_pixel(self, px: int, py: int, rgb: tuple[float, float, float]):
        if px < 0 or px >= self.__w or py < 0 or py >= self.__h:
            return
        self.__canvas[py, px, 0] += rgb[0]
        self.__canvas[py, px, 1] += rgb[1]
        self.__canvas[py, px, 2] += rgb[2]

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
        return 'deep_dive'

    @classmethod
    def get_name(cls) -> str:
        return 'Abyssal Dive'

    @classmethod
    def get_description(cls) -> str:
        return 'Bathysphere descending through changing ocean depths'
