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


def _hash_u32(n: int) -> int:
    """Fast deterministic integer hash for procedural dungeon columns."""
    x = (n * 0x27D4EB2D) & 0xFFFFFFFF
    x ^= (x >> 15)
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= (x >> 13)
    return x


def _hash_float(a: int, b: int = 0) -> float:
    """Deterministic float in [0.0, 1.0) from integer coordinates."""
    return (_hash_u32(a * 73856093 ^ b * 19349663) & 0xFFFFFF) / 16777216.0


def _shift_rgb_hue(
    rgb: tuple[float, float, float],
    hue_shift: float,
    sat_scale: float = 1.0,
    val_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Rotate an RGB 0-255 color's hue smoothly for endless procedural dungeon mutations."""
    if abs(hue_shift) < 1e-4 and abs(sat_scale - 1.0) < 1e-4 and abs(val_scale - 1.0) < 1e-4:
        return rgb
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    diff = mx - mn
    if diff < 1e-6:
        h = 0.0
    elif mx == r:
        h = (((g - b) / diff) % 6.0) / 6.0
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


def _scale_rgb(rgb: tuple[float, float, float], factor: float) -> tuple[float, float, float]:
    return (
        min(255.0, rgb[0] * factor),
        min(255.0, rgb[1] * factor),
        min(255.0, rgb[2] * factor),
    )


class MicroRogue(Screensaver):
    """
    Micro Rogue — an endlessly unfolding 64x32 side-view generative dungeon crawler.

    A tiny animated pixel adventurer strides left-to-right carrying a flickering golden
    torch that casts real-time normal-mapped dynamic lighting across scrolling dungeon
    architecture:
    - Biome 0: Torchlit Stone Crypt (mossy brick arches, chains, cobwebs, sconces, slimes)
    - Biome 1: Bioluminescent Crystal Cavern (stalactites, amethyst & aqua crystals, wisps)
    - Biome 2: Magma Forge & Obsidian Halls (bubbling lava pools with upward glow, bridges, imps)
    - Biome 3: Sunken Flooded Catacombs (rippled water reflection, waterfalls, blue lanterns, wraiths)
    - Biome 4: Ancient Starlit Library (colorful bookshelves, moonlit stained-glass shafts, candles)
    - Biome 5+: Endless procedurally mutated dungeons (hue-shifted eldritch temples, golden vaults,
      frozen caverns, overgrown vine ruins) with bounded O(1) memory.
    """

    # Column metadata bitflags
    _META_WALL = 0
    _META_ARCH = 1
    _META_PILLAR = 2
    _META_FLOOR = 4
    _META_LAVA = 8
    _META_WATER = 16
    _META_WINDOW = 32
    _META_WATERFALL = 64

    # Handcrafted core dungeon biomes (0..4)
    _CORE_BIOMES: list[dict[str, Any]] = [
        {
            'kind': 'crypt',
            'name': 'Stone Crypt',
            'ambient': (0.14, 0.16, 0.27),
            'wall_a': (62.0, 68.0, 88.0),
            'wall_b': (46.0, 52.0, 72.0),
            'mortar': (24.0, 27.0, 42.0),
            'arch': (98.0, 102.0, 122.0),
            'pillar': (112.0, 114.0, 134.0),
            'floor_top': (128.0, 126.0, 138.0),
            'floor_body': (68.0, 70.0, 86.0),
            'accent': (62.0, 122.0, 68.0),       # Crypt moss
            'light_a': (1.42, 0.82, 0.26),       # Warm sconce fire
            'light_b': (1.35, 0.68, 0.20),
            'portal_a': (72.0, 228.0, 255.0),
            'portal_b': (178.0, 86.0, 255.0),
            'enemy_kind': 'slime',
            'enemy_col': (62.0, 232.0, 104.0),
            'enemy_glow': (0.28, 0.85, 0.35),
        },
        {
            'kind': 'crystal',
            'name': 'Crystal Cavern',
            'ambient': (0.07, 0.10, 0.19),
            'wall_a': (30.0, 34.0, 58.0),
            'wall_b': (20.0, 24.0, 44.0),
            'mortar': (14.0, 16.0, 30.0),
            'arch': (50.0, 56.0, 88.0),
            'pillar': (62.0, 68.0, 102.0),
            'floor_top': (82.0, 102.0, 138.0),
            'floor_body': (34.0, 44.0, 72.0),
            'accent': (52.0, 244.0, 238.0),      # Bioluminescent aqua
            'accent_b': (216.0, 72.0, 255.0),    # Amethyst magenta
            'light_a': (0.28, 1.32, 1.42),       # Aqua crystal pool
            'light_b': (1.28, 0.36, 1.48),       # Amethyst crystal pool
            'portal_a': (90.0, 250.0, 240.0),
            'portal_b': (225.0, 96.0, 255.0),
            'enemy_kind': 'wisp',
            'enemy_col': (92.0, 245.0, 255.0),
            'enemy_glow': (0.30, 1.05, 1.25),
        },
        {
            'kind': 'magma',
            'name': 'Magma Forge',
            'ambient': (0.14, 0.08, 0.13),
            'wall_a': (58.0, 48.0, 58.0),
            'wall_b': (40.0, 32.0, 42.0),
            'mortar': (20.0, 16.0, 22.0),
            'arch': (92.0, 78.0, 88.0),
            'pillar': (108.0, 94.0, 104.0),
            'floor_top': (146.0, 134.0, 146.0),
            'floor_body': (62.0, 52.0, 62.0),
            'accent': (255.0, 110.0, 26.0),      # Molten magma core
            'accent_b': (255.0, 230.0, 102.0),   # White-gold magma vein
            'light_a': (1.56, 0.48, 0.13),       # Lava underglow
            'light_b': (1.40, 0.72, 0.22),       # Forge grate glow
            'portal_a': (255.0, 178.0, 62.0),
            'portal_b': (245.0, 62.0, 138.0),
            'enemy_kind': 'imp',
            'enemy_col': (255.0, 92.0, 34.0),
            'enemy_glow': (1.25, 0.42, 0.12),
        },
        {
            'kind': 'sunken',
            'name': 'Sunken Catacombs',
            'ambient': (0.10, 0.17, 0.27),
            'wall_a': (52.0, 74.0, 92.0),
            'wall_b': (36.0, 54.0, 70.0),
            'mortar': (16.0, 28.0, 42.0),
            'arch': (84.0, 108.0, 124.0),
            'pillar': (96.0, 122.0, 136.0),
            'floor_top': (106.0, 134.0, 146.0),
            'floor_body': (38.0, 64.0, 82.0),
            'accent': (72.0, 204.0, 198.0),      # Wet lichen / waterfall foam
            'light_a': (0.36, 1.18, 1.50),       # Ghostly blue lantern
            'light_b': (0.55, 1.32, 1.38),
            'portal_a': (86.0, 245.0, 212.0),
            'portal_b': (78.0, 142.0, 255.0),
            'enemy_kind': 'wraith',
            'enemy_col': (122.0, 232.0, 255.0),
            'enemy_glow': (0.35, 0.95, 1.30),
        },
        {
            'kind': 'library',
            'name': 'Starlit Library',
            'ambient': (0.09, 0.10, 0.20),
            'wall_a': (72.0, 46.0, 34.0),        # Deep mahogany shelf back
            'wall_b': (48.0, 30.0, 24.0),
            'mortar': (26.0, 18.0, 16.0),
            'arch': (108.0, 76.0, 50.0),         # Carved oak ribs
            'pillar': (118.0, 84.0, 56.0),
            'floor_top': (122.0, 96.0, 78.0),    # Polished wood & stone tiles
            'floor_body': (58.0, 42.0, 36.0),
            'accent': (112.0, 178.0, 255.0),     # Moonlight sapphire
            'light_a': (1.35, 0.96, 0.36),       # Floating candle glow
            'light_b': (0.52, 0.86, 1.55),       # Moonlight shaft
            'portal_a': (255.0, 214.0, 102.0),
            'portal_b': (126.0, 152.0, 255.0),
            'enemy_kind': 'tome',
            'enemy_col': (210.0, 118.0, 255.0),
            'enemy_glow': (0.85, 0.45, 1.25),
        },
    ]

    # Curated colorful pixel book-spine palette for Ancient Starlit Library
    _BOOK_PALETTE: list[tuple[float, float, float]] = [
        (196.0, 52.0, 56.0),    # Crimson leather
        (56.0, 118.0, 198.0),   # Royal cobalt
        (54.0, 154.0, 96.0),    # Emerald folio
        (214.0, 168.0, 58.0),   # Gilded ochre
        (146.0, 74.0, 178.0),   # Arcane plum
        (194.0, 178.0, 142.0),  # Aged parchment
        (168.0, 88.0, 48.0),    # Chestnut binding
        (68.0, 162.0, 176.0),   # Teal grimoire
    ]

    # Curated post-cycle mutation recipes (combined with seeded procedural shifts forever)
    _MUTATION_THEMES: list[dict[str, Any]] = [
        {'hue': 0.36, 'light_hue': 0.28, 'sat': 1.15, 'val': 1.02},  # Eldritch Jade / Violet
        {'hue': 0.12, 'light_hue': 0.08, 'sat': 1.18, 'val': 1.08},  # Gilded Pharaoh Vault
        {'hue': 0.56, 'light_hue': 0.52, 'sat': 1.10, 'val': 1.06},  # Frozen Ice Sanctum
        {'hue': 0.78, 'light_hue': 0.72, 'sat': 1.20, 'val': 1.04},  # Void Amethyst Temple
        {'hue': 0.24, 'light_hue': 0.18, 'sat': 1.12, 'val': 1.04},  # Overgrown Emerald Ruins
    ]

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__time = 0.0
        self.__walk_speed_mult = 1.0
        self.__biome_duration = 18.0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__small = (w < 48) or (h < 24)

        tick_sleep = self.get_tick_sleep()
        if not tick_sleep or tick_sleep <= 0:
            cfg_ts = Config.get('screensavers.configs.micro_rogue.tick_sleep', 0.033)
            tick_sleep = float(cfg_ts) if cfg_ts is not None and float(cfg_ts) > 0 else 0.033
        self.__dt = float(tick_sleep)
        self.__time = 0.0

        cfg_ws = Config.get('screensavers.configs.micro_rogue.walk_speed', 1.0)
        self.__walk_speed_mult = max(0.25, float(cfg_ws if cfg_ws is not None else 1.0))

        cfg_bd = Config.get('screensavers.configs.micro_rogue.biome_duration', 18.0)
        self.__biome_duration = max(6.0, float(cfg_bd if cfg_bd is not None else 18.0))

        # Layout geometry calibrated for razor-sharp 64x32 pixel art, scaling cleanly to 32x16
        self.__floor_y = max(6, min(h - 3, int(round(h * 0.8125))))  # 26 on H=32, 13 on H=16
        self.__ceil_base = max(1, int(round(h * 0.125)))             # 4 on H=32, 2 on H=16
        self.__water_y = min(h - 1, self.__floor_y + 1)              # 27 on H=32 (5 rows), 14 on H=16
        self.__lava_y = min(h - 1, self.__floor_y + (2 if h >= 24 else 1))
        self.__hero_anchor_x = max(6.0, round(w * 0.28))             # 18.0 on W=64, 9.0 on W=32

        # Base walking speed in pixels/sec (scales proportionally with display width)
        self.__base_speed = 10.6 * self.__walk_speed_mult * (w / 64.0)

        # Precompute float32 pixel coordinate grids for fast vectorized lighting
        self.__gx = np.arange(w, dtype=np.float32)[np.newaxis, :]
        self.__gy = np.arange(h, dtype=np.float32)[:, np.newaxis]
        self.__x_offsets = np.arange(w, dtype=np.int32)

        # Rolling ring buffer for scrolling architectural columns (bounded O(1) memory!)
        self.__buf_w = max(96, w * 2)
        self.__bg_albedo = np.zeros((h, self.__buf_w, 3), dtype=np.float32)
        self.__bg_nx = np.zeros((h, self.__buf_w), dtype=np.float32)
        self.__bg_ny = np.zeros((h, self.__buf_w), dtype=np.float32)
        self.__bg_emissive = np.zeros((h, self.__buf_w, 3), dtype=np.float32)
        self.__bg_meta = np.zeros((h, self.__buf_w), dtype=np.uint8)
        self.__col_floor_y = np.full(self.__buf_w, self.__floor_y, dtype=np.int32)
        self.__col_is_gap = np.zeros(self.__buf_w, dtype=bool)
        self.__col_is_lava = np.zeros(self.__buf_w, dtype=bool)
        self.__col_window_top = np.full(self.__buf_w, -1, dtype=np.int32)
        self.__col_window_bot = np.full(self.__buf_w, -1, dtype=np.int32)
        self.__col_has_waterfall = np.zeros(self.__buf_w, dtype=bool)
        self.__col_wf_top = np.zeros(self.__buf_w, dtype=np.int32)

        # Reusable frame buffers (never rebind self.__canvas!)
        self.__albedo = np.zeros((h, w, 3), dtype=np.float32)
        self.__nx = np.zeros((h, w), dtype=np.float32)
        self.__ny = np.zeros((h, w), dtype=np.float32)
        self.__light = np.zeros((h, w, 3), dtype=np.float32)
        self.__emissive = np.zeros((h, w, 3), dtype=np.float32)
        self.__canvas = np.zeros((h, w, 3), dtype=np.float64)

        # Biome progression & infinite procedural sequence state
        self.__run_seed = random.randint(1, 999999)
        self.__biome_idx = 0
        self.__biome_order: list[int] = []
        self.__biome: dict[str, Any] = {}

        # World & entity state (reset per biome)
        self.__cam_x = 0.0
        self.__generated_to_wx = -1
        self.__portal_wx = 0.0
        self.__biome_start_time = 0.0

        # Hero state machine
        self.__hero_wx = self.__hero_anchor_x
        self.__hero_state = 'walk'
        self.__hero_state_t = 0.0
        self.__hero_walk_phase = 0.0
        self.__hero_hop_t = -1.0
        self.__hero_hop_dur = 0.34
        self.__hero_hop_h = 2.6 if not self.__small else 1.5
        self.__hero_target_entity: dict[str, Any] | None = None
        self.__hero_y_smooth = float(self.__floor_y)

        # Portal warp transition state
        self.__warp_t = 0.0
        self.__warp_dur = 0.92
        self.__warp_swapped = False
        self.__warp_origin_x = w * 0.72
        self.__warp_origin_y = float(self.__floor_y - (4 if not self.__small else 2))
        self.__arrival_portal_alpha = 0.0
        self.__arrival_portal_wx = 0.0

        # Dynamic world entities & particle pools (bounded lists, pruned behind camera)
        self.__props: list[dict[str, Any]] = []
        self.__chests: list[dict[str, Any]] = []
        self.__enemies: list[dict[str, Any]] = []
        self.__bats: list[dict[str, Any]] = []
        self.__particles: list[dict[str, Any]] = []
        self.__slash_fx: dict[str, Any] | None = None
        self.__motes: list[dict[str, Any]] = []

        # Initialize biome 0 immediately with vivid first-frame composition
        self.__init_biome(0, first_boot=True)

    # ------------------------------------------------------------------
    # PROCEDURAL BIOME GENERATOR (5 CORE + INFINITE MUTATIONS)
    # ------------------------------------------------------------------

    def __build_biome_descriptor(self, idx: int) -> dict[str, Any]:
        """Build biome palette, architecture style, and lighting profile for index `idx`."""
        n_core = len(self._CORE_BIOMES)
        if idx < n_core:
            base = self._CORE_BIOMES[idx]
            desc = dict(base)
            desc['index'] = idx
            desc['seed'] = self.__run_seed + idx * 9173
            desc['hue_shift'] = 0.0
            desc['mutated'] = False
            return desc

        # Infinite procedural mutation for idx >= 5
        epoch = idx // n_core
        pos = idx % n_core
        rng = random.Random(self.__run_seed + epoch * 4999 + 131)
        order = list(range(n_core))
        rng.shuffle(order)
        # Prevent repeating the immediately preceding biome's structural archetype
        prev_kind = self.__biome.get('kind') if self.__biome else None
        base_idx = order[pos]
        if prev_kind and self._CORE_BIOMES[base_idx]['kind'] == prev_kind:
            base_idx = order[(pos + 1) % n_core]

        base = self._CORE_BIOMES[base_idx]
        mrng = random.Random(self.__run_seed + idx * 6271 + 77)
        theme = self._MUTATION_THEMES[(idx - n_core) % len(self._MUTATION_THEMES)]
        hue_shift = (theme['hue'] + mrng.uniform(-0.08, 0.08)) % 1.0
        light_shift = (theme['light_hue'] + mrng.uniform(-0.10, 0.10)) % 1.0
        sat_s = float(theme['sat'])
        val_s = float(theme['val'])

        def sh(col: tuple[float, float, float], hs: float = hue_shift) -> tuple[float, float, float]:
            return _shift_rgb_hue(col, hs, sat_s, val_s)

        def sh_light(col: tuple[float, float, float]) -> tuple[float, float, float]:
            scaled = (min(255.0, col[0] * 140.0), min(255.0, col[1] * 140.0), min(255.0, col[2] * 140.0))
            out = _shift_rgb_hue(scaled, light_shift, 1.1, 1.0)
            return (out[0] / 140.0, out[1] / 140.0, out[2] / 140.0)

        amb = base['ambient']
        amb_rgb = _shift_rgb_hue((amb[0] * 255.0, amb[1] * 255.0, amb[2] * 255.0), hue_shift * 0.8)

        desc = dict(base)
        desc['index'] = idx
        desc['seed'] = self.__run_seed + idx * 9173
        desc['hue_shift'] = hue_shift
        desc['mutated'] = True
        desc['ambient'] = (
            max(0.09, min(0.24, amb_rgb[0] / 255.0)),
            max(0.09, min(0.24, amb_rgb[1] / 255.0)),
            max(0.14, min(0.30, amb_rgb[2] / 255.0)),
        )
        for k in ('wall_a', 'wall_b', 'mortar', 'arch', 'pillar', 'floor_top', 'floor_body', 'accent'):
            desc[k] = sh(base[k])
        if 'accent_b' in base:
            desc['accent_b'] = sh(base['accent_b'], (hue_shift + 0.18) % 1.0)
        desc['light_a'] = sh_light(base['light_a'])
        desc['light_b'] = sh_light(base['light_b'])
        desc['portal_a'] = sh(base['portal_a'], light_shift)
        desc['portal_b'] = sh(base['portal_b'], (light_shift + 0.25) % 1.0)
        desc['enemy_col'] = sh(base['enemy_col'], (light_shift + 0.35) % 1.0)
        desc['enemy_glow'] = sh_light(base['enemy_glow'])
        return desc

    def __init_biome(self, idx: int, first_boot: bool = False):
        """Reset scrolling world state and populate the new dungeon biome."""
        self.__biome_idx = idx
        self.__biome = self.__build_biome_descriptor(idx)
        self.__biome_start_time = self.__time

        self.__cam_x = 0.0
        self.__generated_to_wx = -1

        # Compute biome corridor length so hero arrives at the swirling portal near biome_duration
        # Reserve ~2.4s for combat/chest beats + portal walk-in
        travel_sec = max(4.5, self.__biome_duration - 2.6)
        corridor_len = max(float(self.__w) * 1.45, self.__base_speed * travel_sec)
        self.__portal_wx = round(self.__hero_anchor_x + corridor_len)

        self.__props = []
        self.__chests = []
        self.__enemies = []
        self.__bats = []
        self.__particles = []
        self.__slash_fx = None

        if first_boot:
            self.__hero_wx = self.__hero_anchor_x
            self.__hero_state = 'walk'
            self.__hero_state_t = 0.0
            self.__arrival_portal_alpha = 0.0
        else:
            self.__hero_wx = max(4.0, self.__hero_anchor_x - (8.0 if not self.__small else 4.0))
            self.__hero_state = 'portal_exit'
            self.__hero_state_t = 0.0
            self.__arrival_portal_wx = max(3.0, self.__hero_wx - 2.0)
            self.__arrival_portal_alpha = 1.0

        self.__hero_hop_t = -1.0
        self.__hero_target_entity = None
        self.__hero_y_smooth = float(self.__floor_y)

        # Ambient floating dust motes / fire embers / arcane spores
        self.__motes = []
        n_motes = 14 if not self.__small else 6
        kind = self.__biome['kind']
        for _ in range(n_motes):
            if kind == 'magma':
                vx, vy = random.uniform(-1.5, 2.2), random.uniform(-7.5, -3.2)
            elif kind == 'crystal':
                vx, vy = random.uniform(-1.4, 1.4), random.uniform(-2.0, -0.4)
            elif kind == 'library':
                vx, vy = random.uniform(-0.8, 0.8), random.uniform(-1.2, 0.9)
            else:
                vx, vy = random.uniform(-1.2, 1.2), random.uniform(-1.4, 1.0)
            self.__motes.append({
                'x': random.uniform(0.0, float(self.__w)),
                'y': random.uniform(float(self.__ceil_base + 1), float(self.__floor_y - 1)),
                'vx': vx,
                'vy': vy,
                'phase': random.uniform(0.0, 2.0 * math.pi),
                'speed': random.uniform(2.0, 4.5),
            })

        # Generate initial screen + lookahead buffer and seed encounters
        self.__generate_columns_up_to(int(self.__cam_x) + self.__w + 14)
        self.__populate_biome_encounters()

        # Seed a few ceiling cave bats in cavern/crypt/sunken biomes
        if kind in ('crypt', 'crystal', 'sunken'):
            n_bats = 3 if not self.__small else 1
            for i in range(n_bats):
                self.__bats.append({
                    'wx': self.__hero_wx + 22.0 + i * (32.0 if not self.__small else 18.0),
                    'y': float(self.__ceil_base + random.uniform(1.5, 3.8)),
                    'base_y': float(self.__ceil_base + random.uniform(1.5, 3.8)),
                    'vx': random.uniform(-5.5, -2.8) * (self.__w / 64.0),
                    'phase': random.uniform(0.0, 2.0 * math.pi),
                })

    def __populate_biome_encounters(self):
        """Schedule well-paced enemies and treasure chests along the biome corridor."""
        rng = random.Random(self.__biome['seed'] + 4242)
        kind = self.__biome['kind']
        scale = self.__w / 64.0
        min_step = max(14.0, 26.0 * scale)
        max_step = max(20.0, 38.0 * scale)

        # Place the very first encounter early enough that it is on-screen right after
        # a 60-tick warm-up (~2 seconds) so startup looks immediately alive and storytelling!
        cursor_wx = self.__hero_anchor_x + max(18.0, 36.0 * scale)
        portal_margin = max(14.0, 26.0 * scale)
        toggle_chest = (self.__biome_idx % 2 == 1)

        while cursor_wx < self.__portal_wx - portal_margin:
            wx_int = int(round(cursor_wx))
            # Avoid placing chests right over open floor gaps
            is_gap = self.__is_gap_at(wx_int) or self.__is_gap_at(wx_int + 1) or self.__is_gap_at(wx_int - 1)
            if toggle_chest and not is_gap:
                fy = self.__floor_y_at(wx_int)
                self.__chests.append({
                    'wx': float(wx_int),
                    'y': float(fy),
                    'opened': False,
                    'open_t': 0.0,
                    'glint_phase': rng.uniform(0.0, 2.0 * math.pi),
                })
            else:
                fy = self.__floor_y_at(wx_int)
                ekind = self.__biome['enemy_kind']
                floating = ekind in ('wisp', 'imp', 'wraith', 'tome')
                base_y = float(fy - (5 if not self.__small else 3)) if floating else float(fy)
                self.__enemies.append({
                    'kind': ekind,
                    'wx': float(wx_int),
                    'home_wx': float(wx_int),
                    'y': base_y,
                    'base_y': base_y,
                    'phase': rng.uniform(0.0, 2.0 * math.pi),
                    'alive': True,
                    'hp_flash': 0.0,
                    'col': self.__biome['enemy_col'],
                    'glow': self.__biome['enemy_glow'],
                    'patrol_amp': rng.uniform(2.0, 4.5) * scale,
                })
            toggle_chest = not toggle_chest
            cursor_wx += rng.uniform(min_step, max_step)

        # Ensure at least one chest and one enemy in short/custom-duration runs
        if not self.__chests and self.__portal_wx > self.__hero_anchor_x + 28.0 * scale:
            cwx = int(round((self.__hero_anchor_x + self.__portal_wx) * 0.5))
            self.__chests.append({
                'wx': float(cwx),
                'y': float(self.__floor_y),
                'opened': False,
                'open_t': 0.0,
                'glint_phase': 0.0,
            })
        if kind == 'crypt' and len(self.__enemies) == 0:
            ewx = int(round(self.__hero_anchor_x + 24.0 * scale))
            self.__enemies.append({
                'kind': 'slime',
                'wx': float(ewx),
                'home_wx': float(ewx),
                'y': float(self.__floor_y),
                'base_y': float(self.__floor_y),
                'phase': 0.0,
                'alive': True,
                'hp_flash': 0.0,
                'col': self.__biome['enemy_col'],
                'glow': self.__biome['enemy_glow'],
                'patrol_amp': 2.5 * scale,
            })

    # ------------------------------------------------------------------
    # PROCEDURAL SCROLLING ARCHITECTURE COLUMN SYNTHESIZER
    # ------------------------------------------------------------------

    def __bay_width(self) -> int:
        kind = self.__biome['kind']
        if self.__small:
            return 10 if kind in ('magma', 'library') else 8
        if kind == 'library':
            return 20
        return 18 if kind == 'magma' else 16

    def __is_gap_at(self, wx: int) -> bool:
        """Deterministic small floor gap check (hero smoothly hops over these!)."""
        kind = self.__biome['kind']
        if kind not in ('crypt', 'magma'):
            return False
        # Never place gaps near spawn or near the end portal
        if wx < int(self.__hero_anchor_x + 12) or abs(wx - int(self.__portal_wx)) < 16:
            return False
        bay_w = self.__bay_width()
        bay_id = wx // bay_w
        bx = wx % bay_w
        if kind == 'magma':
            # Occasional broken 2-3px bridge gap above molten lava
            if (bay_id % 3 == 2) and (_hash_float(bay_id, self.__biome['seed'] + 9) < 0.75):
                mid = bay_w // 2
                gap_half = 1 if not self.__small else 0
                return abs(bx - mid) <= gap_half
        elif kind == 'crypt':
            # Subtle 2px cracked stone chasm in select bays
            if (bay_id % 4 == 3) and (_hash_float(bay_id, self.__biome['seed'] + 17) < 0.65):
                mid = bay_w // 2
                return mid <= bx <= (mid + (1 if not self.__small else 0))
        return False

    def __floor_y_at(self, wx: int) -> int:
        """Return walkable floor surface row for integer world column `wx`."""
        kind = self.__biome['kind']
        fy = self.__floor_y
        if kind == 'crystal' and not self.__small:
            # Gentle rocky undulation (+0 or -1px shelves), flat near portal
            if abs(wx - int(self.__portal_wx)) < 12:
                return fy
            wave = math.sin(wx * 0.11 + (self.__biome['seed'] % 100) * 0.1)
            return fy - 1 if wave > 0.45 else fy
        return fy

    def __generate_columns_up_to(self, target_wx: int):
        while self.__generated_to_wx < target_wx:
            self.__generated_to_wx += 1
            self.__synthesize_column(self.__generated_to_wx)

    def __synthesize_column(self, wx: int):
        """Synthesize a single dungeon column into the rolling ring buffer."""
        b = wx % self.__buf_w
        h = self.__h
        fy = self.__floor_y_at(wx)
        biome = self.__biome
        kind = biome['kind']
        seed = biome['seed']
        bay_w = self.__bay_width()
        bay_id = wx // bay_w
        bx = wx % bay_w
        small = self.__small

        # Reset column buffers
        alb = self.__bg_albedo[:, b, :]
        nx = self.__bg_nx[:, b]
        ny = self.__bg_ny[:, b]
        emi = self.__bg_emissive[:, b, :]
        meta = self.__bg_meta[:, b]

        alb[:] = 0.0
        nx[:] = 0.0
        ny[:] = 0.0
        emi[:] = 0.0
        meta[:] = self._META_WALL

        self.__col_floor_y[b] = fy
        is_gap = self.__is_gap_at(wx)
        self.__col_is_gap[b] = is_gap
        self.__col_is_lava[b] = False
        self.__col_window_top[b] = -1
        self.__col_window_bot[b] = -1
        self.__col_has_waterfall[b] = False
        self.__col_wf_top[b] = 0

        # Portal zone gets a clean grand stone sanctuary alcove!
        dist_portal = abs(wx - int(self.__portal_wx))
        in_portal_zone = dist_portal <= (7 if not small else 4)

        if kind == 'crypt':
            self.__synth_crypt_col(wx, bx, bay_id, bay_w, fy, is_gap, in_portal_zone,
                                   alb, nx, ny, emi, meta, biome, seed, b)
        elif kind == 'crystal':
            self.__synth_crystal_col(wx, bx, bay_id, bay_w, fy, in_portal_zone,
                                     alb, nx, ny, emi, meta, biome, seed, b)
        elif kind == 'magma':
            self.__synth_magma_col(wx, bx, bay_id, bay_w, fy, is_gap, in_portal_zone,
                                   alb, nx, ny, emi, meta, biome, seed, b)
        elif kind == 'sunken':
            self.__synth_sunken_col(wx, bx, bay_id, bay_w, fy, in_portal_zone,
                                    alb, nx, ny, emi, meta, biome, seed, b)
        else:
            self.__synth_library_col(wx, bx, bay_id, bay_w, fy, in_portal_zone,
                                     alb, nx, ny, emi, meta, biome, seed, b)

        # Grand carved portal archway framing the biome exit
        p_half = 4 if not small else 2
        if dist_portal <= p_half + 1:
            p_top = max(self.__ceil_base + 1, fy - (11 if not small else 6))
            arch_col = biome['pillar']
            if dist_portal == p_half or dist_portal == p_half + 1:
                for y in range(p_top, fy):
                    alb[y] = _scale_rgb(arch_col, 1.05 if dist_portal == p_half else 0.78)
                    nx[y] = -0.85 if wx < self.__portal_wx else 0.85
                    ny[y] = 0.0
                    meta[y] = self._META_PILLAR
            elif dist_portal < p_half:
                # Arched lintel crown over portal vortex
                crown = p_top + (1 if dist_portal >= p_half - 1 else 0)
                if 0 <= crown - 1 < h:
                    alb[crown - 1] = _scale_rgb(arch_col, 1.12)
                    ny[crown - 1] = 0.75
                    meta[crown - 1] = self._META_ARCH
                if 0 <= crown < h:
                    alb[crown] = _scale_rgb(arch_col, 0.85)
                    ny[crown] = 0.90
                    meta[crown] = self._META_ARCH
                # Deep obsidian void recessed behind the swirling vortex
                for y in range(crown + 1, fy):
                    alb[y] = (10.0, 10.0, 18.0)
                    emi[y] = (0.0, 0.0, 0.0)

    def __fill_brick_wall(
        self,
        wx: int,
        y_start: int,
        y_end: int,
        alb: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
        biome: dict[str, Any],
        seed: int,
        moss_prob: float = 0.0,
    ):
        """Fill recessed masonry brick courses with mortar grooves & subtle normal bevels."""
        w_a = biome['wall_a']
        w_b = biome['wall_b']
        mortar = biome['mortar']
        accent = biome['accent']
        course_h = 3 if not self.__small else 2
        brick_w = 5 if not self.__small else 4

        for y in range(max(0, y_start), min(self.__h, y_end)):
            row_in_c = y % course_h
            course_id = y // course_h
            stagger = (brick_w // 2) if (course_id % 2 == 1) else 0
            bx_in = (wx + stagger) % brick_w
            brick_id = (wx + stagger) // brick_w

            is_h_mortar = (row_in_c == course_h - 1)
            is_v_mortar = (bx_in == 0)

            if is_h_mortar or is_v_mortar:
                alb[y] = mortar
                nx[y] = 0.0
                ny[y] = 0.35 if is_h_mortar else 0.0
            else:
                v = _hash_float(brick_id * 31 + course_id * 17, seed)
                base = w_a if v > 0.45 else w_b
                tint = 0.84 + 0.32 * _hash_float(brick_id * 13 + course_id * 7, seed + 3)
                col = _scale_rgb(base, tint)
                if moss_prob > 0.0 and _hash_float(wx * 7 + y * 29, seed + 19) < moss_prob:
                    col = (
                        col[0] * 0.48 + accent[0] * 0.52,
                        col[1] * 0.48 + accent[1] * 0.52,
                        col[2] * 0.48 + accent[2] * 0.52,
                    )
                alb[y] = col
                # Subtle chamfered brick normals catch grazing torchlight!
                nx[y] = -0.35 if bx_in == 1 else (0.35 if bx_in == brick_w - 1 else 0.0)
                ny[y] = -0.30 if row_in_c == 0 else 0.15

    def __fill_stone_floor(
        self,
        wx: int,
        fy: int,
        alb: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
        meta: np.ndarray,
        biome: dict[str, Any],
        seed: int,
        moss_prob: float = 0.0,
    ):
        """Fill solid stone flagstones from fy down to bottom of screen."""
        f_top = biome['floor_top']
        f_body = biome['floor_body']
        mortar = biome['mortar']
        accent = biome['accent']
        tile_w = 5 if not self.__small else 4

        for y in range(max(0, fy), self.__h):
            meta[y] = self._META_FLOOR
            if y == fy:
                # Chamfered top stone bevel catches warm torchlight brilliantly
                is_joint = (wx % tile_w == 0)
                if is_joint:
                    alb[y] = mortar
                    ny[y] = -0.2
                else:
                    var = 0.90 + 0.20 * _hash_float(wx // tile_w, seed + 51)
                    col = _scale_rgb(f_top, var)
                    if moss_prob > 0.0 and _hash_float(wx * 11, seed + 71) < moss_prob:
                        col = (
                            col[0] * 0.55 + accent[0] * 0.45,
                            col[1] * 0.55 + accent[1] * 0.45,
                            col[2] * 0.55 + accent[2] * 0.45,
                        )
                    alb[y] = col
                    ny[y] = -0.92  # Faces strongly upward toward torch!
            else:
                depth = y - fy
                course = depth // 2
                stagger = (tile_w // 2) if (course % 2 == 1) else 0
                is_joint = ((wx + stagger) % tile_w == 0) or (depth % 2 == 0 and depth > 1)
                fade = max(0.35, 1.0 - depth * 0.13)
                if is_joint:
                    alb[y] = _scale_rgb(mortar, fade)
                else:
                    var = 0.85 + 0.28 * _hash_float((wx + stagger) // tile_w + course * 19, seed + 61)
                    alb[y] = _scale_rgb(f_body, var * fade)
                ny[y] = -0.25

    def __synth_crypt_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        is_gap: bool,
        in_portal_zone: bool,
        alb: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
        emi: np.ndarray,
        meta: np.ndarray,
        biome: dict[str, Any],
        seed: int,
        b_idx: int,
    ):
        """Biome 0: Torchlit Stone Crypt — mossy arches, fluted pillars, chains, cobwebs, sconces."""
        small = self.__small
        pillar_w = 2 if not small else 1
        is_pillar = bx < pillar_w
        span = max(1, bay_w - pillar_w)
        # Semicircular vaulted ceiling arch profile across each bay
        u = ((bx - pillar_w) + 0.5) / float(span) if not is_pillar else 0.0
        arch_lift = math.sin(max(0.0, min(1.0, u)) * math.pi)
        arch_y = int(round(self.__ceil_base + (4.2 if not small else 1.8) * (1.0 - arch_lift)))
        arch_y = max(1, min(fy - 5, arch_y))

        # Recessed brick wall
        self.__fill_brick_wall(wx, arch_y, fy, alb, nx, ny, biome, seed, moss_prob=0.14)

        # Ceiling vault stone & arch rib rim
        for y in range(0, min(fy, arch_y + 1)):
            if y == arch_y:
                alb[y] = _scale_rgb(biome['arch'], 1.04)
                ny[y] = 0.85  # Underside of arch catches warm upward torchlight!
                nx[y] = -0.45 if u < 0.45 else (0.45 if u > 0.55 else 0.0)
                meta[y] = self._META_ARCH
            else:
                fade = max(0.32, 0.55 + 0.45 * (y / max(1.0, float(arch_y))))
                alb[y] = _scale_rgb(biome['wall_b'], fade)
                ny[y] = 0.40
                meta[y] = self._META_ARCH

        # Fluted stone pillars separating bays
        if is_pillar and not in_portal_zone:
            for y in range(0, fy):
                is_cap = (y <= self.__ceil_base + 2) or (y >= fy - 2)
                shade = 1.10 if is_cap else (0.98 if bx == 0 else 0.72)
                alb[y] = _scale_rgb(biome['pillar'], shade)
                nx[y] = -0.88 if bx == 0 else 0.78
                ny[y] = 0.0
                meta[y] = self._META_PILLAR
        elif not in_portal_zone:
            # Corner cobwebs tucked delicately beneath arch spandrels
            if not small and ((bx == pillar_w and arch_y + 2 < fy) or (bx == bay_w - 1 and arch_y + 2 < fy)):
                if _hash_float(bay_id, seed + 101) < 0.68:
                    for wy in range(arch_y + 1, min(fy - 4, arch_y + 4)):
                        if (wy + bx) % 2 == 0:
                            alb[wy] = (
                                alb[wy, 0] * 0.45 + 145.0 * 0.55,
                                alb[wy, 1] * 0.45 + 150.0 * 0.55,
                                alb[wy, 2] * 0.45 + 166.0 * 0.55,
                            )

            # Hanging iron chains dangling from the arch crown
            mid_bay = pillar_w + span // 2
            if not small and bx == mid_bay - 2 and _hash_float(bay_id, seed + 107) < 0.58:
                chain_len = 5 + int(_hash_float(bay_id, seed + 111) * 5)
                for cy in range(arch_y + 1, min(fy - 7, arch_y + 1 + chain_len)):
                    c_col = (84.0, 90.0, 108.0) if (cy % 2 == 0) else (46.0, 50.0, 64.0)
                    alb[cy] = c_col
                    nx[cy] = -0.5

            # Recessed carved skull alcove in alternate bays
            if not small and (bay_id % 2 == 1) and abs(bx - mid_bay) <= 1:
                sy = fy - 7
                if 2 <= sy < fy - 3:
                    # Dark arched alcove niche
                    for ny_i in range(sy - 1, sy + 3):
                        alb[ny_i] = (20.0, 22.0, 34.0)
                    if bx == mid_bay:
                        alb[sy] = (176.0, 170.0, 156.0)      # Skull cranium
                        alb[sy + 1] = (128.0, 122.0, 112.0)  # Jaw
                        ny[sy] = -0.4
                    else:
                        alb[sy] = (146.0, 140.0, 130.0)
                        alb[sy + 1] = (34.0, 30.0, 36.0)     # Eye socket shadow

            # Wall sconce / torch bracket in center of alternating bays (casts live light!)
            if bx == mid_bay and (bay_id % 2 == 0 or small):
                sconce_y = max(arch_y + 3, fy - (9 if not small else 5))
                if sconce_y < fy - 2:
                    # Wrought-iron bracket
                    alb[sconce_y + 1] = (64.0, 58.0, 62.0)
                    if sconce_y + 2 < fy:
                        alb[sconce_y + 2] = (48.0, 44.0, 50.0)
                    self.__props.append({
                        'kind': 'sconce',
                        'wx': float(wx),
                        'y': float(sconce_y),
                        'col': biome['light_a'],
                        'phase': _hash_float(bay_id, seed + 131) * 6.28,
                    })

        # Floor or small cracked chasm gap
        if is_gap:
            for y in range(fy, self.__h):
                alb[y] = (8.0, 9.0, 16.0)
                meta[y] = self._META_WALL
        else:
            self.__fill_stone_floor(wx, fy, alb, nx, ny, meta, biome, seed, moss_prob=0.16)

    def __synth_crystal_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        in_portal_zone: bool,
        alb: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
        emi: np.ndarray,
        meta: np.ndarray,
        biome: dict[str, Any],
        seed: int,
        b_idx: int,
    ):
        """Biome 1: Bioluminescent Crystal Cavern — stalactites, amethyst & aqua clusters, waterfalls."""
        small = self.__small
        s0 = (seed % 997) * 0.1
        # Multi-octave organic jagged cave ceiling with sharp hanging stalactites
        c_wave = (
            math.sin(wx * 0.16 + s0) * 1.8
            + math.sin(wx * 0.43 + s0 * 2.1) * 1.1
            + math.cos(wx * 0.85 + s0 * 0.7) * 0.8
        )
        stalactite = 0.0
        if not in_portal_zone and (wx % (7 if not small else 5) == 3):
            stalactite = (3.4 if not small else 1.4) * _hash_float(wx, seed + 21)
        elif not in_portal_zone and (wx % (7 if not small else 5) in (2, 4)):
            stalactite = (1.5 if not small else 0.5) * _hash_float(wx - 1, seed + 21)

        ceil_y = int(round(self.__ceil_base + (2.0 if not small else 0.8) + c_wave * (0.85 if not small else 0.35) + stalactite))
        ceil_y = max(1, min(fy - (7 if not small else 4), ceil_y))

        # Deep rocky cavern back wall with faint sparkling crystalline mineral veins
        for y in range(ceil_y, fy):
            nval = math.sin(wx * 0.25 + y * 0.35 + s0) * 0.5 + 0.5
            base = biome['wall_a'] if nval > 0.5 else biome['wall_b']
            grain = 0.82 + 0.30 * _hash_float(wx * 13 + y * 23, seed + 7)
            alb[y] = _scale_rgb(base, grain)
            nx[y] = 0.35 * math.cos(wx * 0.25 + y * 0.35 + s0)
            ny[y] = 0.25 * math.sin(wx * 0.25 + y * 0.35 + s0)
            # Tiny shimmering crystal flecks embedded in cavern rock
            if _hash_float(wx * 37 + y * 53, seed + 29) < 0.025:
                fleck = biome['accent'] if (wx + y) % 2 == 0 else biome.get('accent_b', biome['accent'])
                emi[y] = _scale_rgb(fleck, 0.48)

        # Jagged cavern rock ceiling + stalactites
        for y in range(0, ceil_y + 1):
            fade = max(0.35, 0.50 + 0.50 * (y / max(1.0, float(ceil_y))))
            alb[y] = _scale_rgb(biome['arch'], fade)
            ny[y] = 0.88 if y == ceil_y else 0.45
            nx[y] = -0.35 if (wx % 2 == 0) else 0.35
            meta[y] = self._META_ARCH

        # Sparkling subterranean crystal waterfall every ~2 bays
        wf_x = bay_w // 2 + 2
        if not in_portal_zone and (bay_id % 2 == 1) and (bx == wf_x or (not small and bx == wf_x + 1)):
            self.__col_has_waterfall[b_idx] = True
            self.__col_wf_top[b_idx] = ceil_y + 1
            for y in range(ceil_y + 1, fy):
                meta[y] = self._META_WATERFALL

        # Bioluminescent crystal clusters (floor & ceiling) casting colored light pools!
        if not in_portal_zone:
            c_slot = wx % (14 if not small else 8)
            cluster_id = wx // (14 if not small else 8)
            is_amethyst = (cluster_id % 2 == 1)
            c_col = biome.get('accent_b', biome['accent']) if is_amethyst else biome['accent']
            l_col = biome['light_b'] if is_amethyst else biome['light_a']

            # Floor crystal cluster (asymmetric angled spires at c_slot = 2, 3, 4)
            if c_slot in (2, 3, 4):
                spire_h = (6 if c_slot == 3 else (3 if c_slot == 2 else 2)) if not small else (3 if c_slot == 3 else 2)
                for dy in range(1, spire_h + 1):
                    cy = fy - dy
                    if cy > ceil_y + 2:
                        frac = dy / float(spire_h)
                        alb[cy] = _scale_rgb(c_col, 0.65 + 0.35 * frac)
                        emi[cy] = _scale_rgb(c_col, 0.38 + 0.62 * frac)
                        if dy == spire_h:
                            emi[cy] = (
                                min(255.0, emi[cy, 0] + 92.0),
                                min(255.0, emi[cy, 1] + 92.0),
                                min(255.0, emi[cy, 2] + 92.0),
                            )
                if c_slot == 3:
                    self.__props.append({
                        'kind': 'crystal',
                        'wx': float(wx),
                        'y': float(fy - spire_h * 0.65),
                        'col': l_col,
                        'phase': _hash_float(cluster_id, seed + 173) * 6.28,
                    })

            # Ceiling hanging crystal cluster (offset slot = 9, 10)
            if not small and c_slot in (9, 10):
                ch = 4 if c_slot == 9 else 2
                c2_col = biome['accent'] if is_amethyst else biome.get('accent_b', biome['accent'])
                l2_col = biome['light_a'] if is_amethyst else biome['light_b']
                for dy in range(1, ch + 1):
                    cy = ceil_y + dy
                    if cy < fy - 6:
                        tip_boost = 1.0 if dy == ch else 0.58
                        alb[cy] = _scale_rgb(c2_col, 0.80)
                        emi[cy] = _scale_rgb(c2_col, 0.65 * tip_boost)
                if c_slot == 9:
                    self.__props.append({
                        'kind': 'crystal',
                        'wx': float(wx),
                        'y': float(ceil_y + ch),
                        'col': l2_col,
                        'phase': _hash_float(cluster_id, seed + 199) * 6.28,
                    })

        # Crystalline stone bedrock floor with glowing inlaid mineral veins
        self.__fill_stone_floor(wx, fy, alb, nx, ny, meta, biome, seed, moss_prob=0.0)
        if not small and (wx % 5 == 2) and fy + 2 < self.__h:
            vein_col = biome['accent'] if ((wx // 5) % 2 == 0) else biome.get('accent_b', biome['accent'])
            emi[fy + 2] = _scale_rgb(vein_col, 0.45)

    def __synth_magma_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        is_gap: bool,
        in_portal_zone: bool,
        alb: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
        emi: np.ndarray,
        meta: np.ndarray,
        biome: dict[str, Any],
        seed: int,
        b_idx: int,
    ):
        """Biome 2: Magma Forge & Obsidian Halls — lava pools under bridges, iron chains, furnace grates."""
        small = self.__small
        pier_w = 3 if not small else 2
        is_pier = bx < pier_w
        span = max(1, bay_w - pier_w)
        u = ((bx - pier_w) + 0.5) / float(span) if not is_pier else 0.0

        # Angular chamfered obsidian vault arch
        edge_dist = min(u, 1.0 - u)
        arch_drop = max(0.0, 1.0 - edge_dist * 4.0) * (3.5 if not small else 1.5)
        arch_y = max(1, min(fy - 5, int(round(self.__ceil_base + arch_drop))))

        # Dark obsidian brick back wall
        self.__fill_brick_wall(wx, arch_y, fy, alb, nx, ny, biome, seed, moss_prob=0.0)

        # Ceiling obsidian beam & riveted iron cornice
        for y in range(0, arch_y + 1):
            if y == arch_y:
                alb[y] = _scale_rgb(biome['arch'], 1.08)
                ny[y] = 0.90  # Strongly catches crimson lava underglow from below!
                meta[y] = self._META_ARCH
            else:
                alb[y] = _scale_rgb(biome['wall_b'], 0.60)
                ny[y] = 0.45
                meta[y] = self._META_ARCH

        # Massive obsidian piers extending all the way down through the magma!
        if is_pier and not in_portal_zone:
            for y in range(0, self.__h):
                shade = 1.08 if bx == 0 else (0.85 if bx == 1 else 0.65)
                alb[y] = _scale_rgb(biome['pillar'], shade)
                nx[y] = -0.90 if bx == 0 else (0.85 if bx == pier_w - 1 else 0.0)
                ny[y] = 0.0
                meta[y] = self._META_PILLAR
            # Glowing iron forge rivet bands on piers
            if not small and bx == 1:
                for ry in (self.__ceil_base + 3, fy - 4):
                    if 0 <= ry < fy:
                        alb[ry] = (145.0, 128.0, 132.0)
        else:
            mid_bay = pier_w + span // 2
            # Glowing recessed forge furnace grate in the back wall
            if not small and not in_portal_zone and abs(bx - mid_bay) <= 2:
                g_top = max(arch_y + 3, fy - 11)
                g_bot = fy - 4
                for gy in range(g_top, g_bot):
                    is_bar = (bx == mid_bay) or ((gy - g_top) % 2 == 0)
                    if is_bar:
                        alb[gy] = (34.0, 28.0, 32.0)
                    else:
                        heat = 0.55 + 0.45 * ((gy - g_top) / max(1.0, float(g_bot - g_top)))
                        emi[gy] = _scale_rgb(biome['accent'], 0.72 * heat)
                        alb[gy] = (40.0, 20.0, 16.0)
                if bx == mid_bay:
                    self.__props.append({
                        'kind': 'forge_grate',
                        'wx': float(wx),
                        'y': float((g_top + g_bot) * 0.5),
                        'col': biome['light_b'],
                        'phase': _hash_float(bay_id, seed + 223) * 6.28,
                    })

            # Hanging heavy iron chains flanking the furnace
            if not small and not in_portal_zone and bx in (pier_w + 2, bay_w - 3):
                c_len = 6 + int(_hash_float(bay_id * 3 + bx, seed + 229) * 5)
                for cy in range(arch_y + 1, min(fy - 5, arch_y + 1 + c_len)):
                    alb[cy] = (96.0, 86.0, 92.0) if (cy % 2 == 0) else (44.0, 38.0, 44.0)
                    nx[cy] = -0.5

        # Bridge deck (fy..lava_y-1) + open bubbling molten lava pool below (lava_y..h-1)!
        lava_y = self.__lava_y
        if is_pier and not in_portal_zone:
            # Pier already spans to bottom; give top walkable surface normal
            alb[fy] = _scale_rgb(biome['floor_top'], 1.05)
            ny[fy] = -0.90
            meta[fy] = self._META_FLOOR
        else:
            if not is_gap:
                # Stone bridge deck over the magma channel
                for y in range(fy, min(self.__h, lava_y)):
                    meta[y] = self._META_FLOOR
                    if y == fy:
                        is_j = (wx % 4 == 0)
                        alb[y] = biome['mortar'] if is_j else biome['floor_top']
                        ny[y] = -0.92
                    else:
                        # Underside of stone bridge catches fierce lava underglow!
                        alb[y] = biome['floor_body']
                        ny[y] = 0.85
            else:
                # Broken bridge gap revealing glowing lava straight below!
                for y in range(fy, min(self.__h, lava_y)):
                    alb[y] = (14.0, 8.0, 10.0)
                    meta[y] = self._META_WALL

            # Molten lava pool fills lava_y .. h-1
            self.__col_is_lava[b_idx] = True
            for y in range(lava_y, self.__h):
                meta[y] = self._META_LAVA
                alb[y] = (30.0, 10.0, 8.0)

    def __synth_sunken_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        in_portal_zone: bool,
        alb: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
        emi: np.ndarray,
        meta: np.ndarray,
        biome: dict[str, Any],
        seed: int,
        b_idx: int,
    ):
        """Biome 3: Sunken Flooded Catacombs — ancient wet pillars, waterfalls, lanterns, water reflection."""
        small = self.__small
        pillar_w = 2 if not small else 1
        is_pillar = bx < pillar_w
        span = max(1, bay_w - pillar_w)
        u = ((bx - pillar_w) + 0.5) / float(span) if not is_pillar else 0.0
        arch_lift = math.sin(max(0.0, min(1.0, u)) * math.pi)
        arch_y = max(1, min(fy - 5, int(round(self.__ceil_base + (3.6 if not small else 1.5) * (1.0 - arch_lift)))))

        # Damp mossy stone brick wall
        self.__fill_brick_wall(wx, arch_y, fy, alb, nx, ny, biome, seed, moss_prob=0.20)

        # Ceiling vault
        for y in range(0, arch_y + 1):
            if y == arch_y:
                alb[y] = _scale_rgb(biome['arch'], 1.02)
                ny[y] = 0.85
                meta[y] = self._META_ARCH
            else:
                alb[y] = _scale_rgb(biome['wall_b'], 0.58)
                ny[y] = 0.40
                meta[y] = self._META_ARCH

        # Ancient drowned pillars rising out of the water
        if is_pillar and not in_portal_zone:
            for y in range(0, fy + 1):
                is_band = (y == fy - 1) or (y == self.__ceil_base + 2)
                shade = 1.08 if is_band else (0.96 if bx == 0 else 0.68)
                col = _scale_rgb(biome['pillar'], shade)
                # Wet turquoise moss near waterline
                if y >= fy - 3:
                    col = (
                        col[0] * 0.65 + biome['accent'][0] * 0.35,
                        col[1] * 0.65 + biome['accent'][1] * 0.35,
                        col[2] * 0.65 + biome['accent'][2] * 0.35,
                    )
                alb[y] = col
                nx[y] = -0.88 if bx == 0 else 0.78
                meta[y] = self._META_PILLAR
        elif not in_portal_zone:
            mid_bay = pillar_w + span // 2
            # Cascading subterranean aqueduct waterfall in odd bays
            if (bay_id % 2 == 1) and (bx == mid_bay or (not small and bx == mid_bay + 1)):
                wf_top = max(arch_y + 2, fy - (12 if not small else 6))
                # Dark arched wall spout
                if wf_top - 1 >= 0:
                    alb[wf_top - 1] = (22.0, 34.0, 44.0)
                self.__col_has_waterfall[b_idx] = True
                self.__col_wf_top[b_idx] = wf_top
                for y in range(wf_top, fy + 1):
                    meta[y] = self._META_WATERFALL
            # Hanging ghostly blue iron lantern in even bays
            elif bx == mid_bay and (bay_id % 2 == 0 or small):
                lan_y = max(arch_y + 4, fy - (10 if not small else 5))
                for cy in range(arch_y + 1, lan_y):
                    alb[cy] = (54.0, 68.0, 80.0)
                self.__props.append({
                    'kind': 'lantern',
                    'wx': float(wx),
                    'y': float(lan_y),
                    'col': biome['light_a'],
                    'phase': _hash_float(bay_id, seed + 307) * 6.28,
                })

        # Ankle-deep wet stepping stones at fy, shimmering reflective water from water_y .. h-1!
        is_step = (wx % 4 != 0) or in_portal_zone
        if is_step:
            alb[fy] = _scale_rgb(biome['floor_top'], 0.90)
            ny[fy] = -0.88
            meta[fy] = self._META_FLOOR
        else:
            alb[fy] = (24.0, 56.0, 74.0)
            ny[fy] = -0.60
            meta[fy] = self._META_WATER

        for y in range(self.__water_y, self.__h):
            meta[y] = self._META_WATER
            alb[y] = (14.0, 34.0, 52.0)

    def __synth_library_col(
        self,
        wx: int,
        bx: int,
        bay_id: int,
        bay_w: int,
        fy: int,
        in_portal_zone: bool,
        alb: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
        emi: np.ndarray,
        meta: np.ndarray,
        biome: dict[str, Any],
        seed: int,
        b_idx: int,
    ):
        """Biome 4: Ancient Starlit Library — colorful bookshelves, stained-glass windows, floating candles."""
        small = self.__small
        shelf_end = 11 if not small else 5
        win_start = shelf_end + 1
        win_end = bay_w - 1

        # Vaulted dark timber ceiling
        for y in range(0, self.__ceil_base + 1):
            if y == self.__ceil_base:
                alb[y] = _scale_rgb(biome['arch'], 1.05)
                ny[y] = 0.85
                meta[y] = self._META_ARCH
            else:
                alb[y] = _scale_rgb(biome['wall_b'], 0.62)
                ny[y] = 0.40
                meta[y] = self._META_ARCH

        # Tall carved oak divider columns between bookshelf & stained-glass window
        if bx in (0, shelf_end) and not in_portal_zone:
            for y in range(self.__ceil_base, fy):
                alb[y] = _scale_rgb(biome['pillar'], 1.02 if bx == 0 else 0.86)
                nx[y] = -0.85 if bx == 0 else 0.75
                meta[y] = self._META_PILLAR
        elif bx < shelf_end and not in_portal_zone:
            # Towering wooden bookshelves packed with colorful tiny pixel book spines!
            shelf_step = 4 if not small else 3
            for y in range(self.__ceil_base + 1, fy):
                rel = (y - (self.__ceil_base + 1)) % shelf_step
                shelf_row = (y - (self.__ceil_base + 1)) // shelf_step
                if rel == shelf_step - 1:
                    # Horizontal mahogany shelf plank
                    alb[y] = _scale_rgb(biome['arch'], 0.92)
                    ny[y] = -0.55
                else:
                    # Individual 1px-wide colorful pixel books of varying height!
                    book_hash = _hash_u32(wx * 97 ^ (shelf_row * 313 + seed))
                    empty_gap = (book_hash & 0xF) == 0
                    short_book = (rel == 0) and ((book_hash >> 4) & 3 == 0)
                    if empty_gap or short_book:
                        alb[y] = (24.0, 16.0, 14.0)  # Dark shadow behind books
                    else:
                        bcol = self._BOOK_PALETTE[(book_hash >> 6) % len(self._BOOK_PALETTE)]
                        if biome.get('mutated'):
                            bcol = _shift_rgb_hue(bcol, biome['hue_shift'] * 0.65)
                        shade = 1.06 if rel == 0 else (0.94 if rel == 1 else 0.78)
                        alb[y] = _scale_rgb(bcol, shade)
                        nx[y] = -0.25 if (wx % 2 == 0) else 0.25
        elif win_start <= bx < win_end and not in_portal_zone:
            # Tall pointed Gothic stained-glass window showing starry night sky & moonlight!
            win_w = max(1, win_end - win_start)
            wu = ((bx - win_start) + 0.5) / float(win_w)
            arch_curve = math.sin(max(0.0, min(1.0, wu)) * math.pi)
            w_top = self.__ceil_base + 1 + int(round((2.4 if not small else 1.0) * (1.0 - arch_curve)))
            w_bot = max(w_top + 2, fy - (5 if not small else 2))

            # Stone masonry surround above & below window
            self.__fill_brick_wall(wx, self.__ceil_base + 1, fy, alb, nx, ny, biome, seed)
            self.__col_window_top[b_idx] = w_top
            self.__col_window_bot[b_idx] = w_bot

            mid_win = win_start + win_w // 2
            for y in range(w_top, w_bot):
                meta[y] = self._META_WINDOW
                # Mullion tracery bars
                is_mullion = (not small) and (bx == mid_win or y == w_top + (w_bot - w_top) // 2)
                if is_mullion:
                    alb[y] = (46.0, 44.0, 58.0)
                    emi[y] = (0.0, 0.0, 0.0)
                else:
                    # Deep starlit moonlit stained glass pane
                    frac_y = (y - w_top) / max(1.0, float(w_bot - w_top))
                    if y == w_top:
                        # Golden-sapphire crown glass at window apex
                        glass = (128.0, 178.0, 255.0)
                    else:
                        glass = (
                            32.0 + 44.0 * frac_y,
                            68.0 + 78.0 * frac_y,
                            138.0 + 88.0 * frac_y,
                        )
                    if biome.get('mutated'):
                        glass = _shift_rgb_hue(glass, biome['hue_shift'] * 0.5)
                    alb[y] = (20.0, 26.0, 44.0)
                    emi[y] = _scale_rgb(glass, 0.78)
                    # Tiny gleaming night star visible through upper glass!
                    if not small and frac_y < 0.45 and _hash_float(wx * 41 + y * 19, seed + 409) < 0.14:
                        emi[y] = (225.0, 238.0, 255.0)
        else:
            # Stone/wood wall panel near portal or bay edge
            self.__fill_brick_wall(wx, self.__ceil_base + 1, fy, alb, nx, ny, biome, seed)

        # Floating enchanted candles bobbing mid-air!
        if not in_portal_zone and bx in (5 if not small else 3, bay_w - 2):
            if _hash_float(bay_id * 7 + bx, seed + 433) < 0.78:
                cy = self.__ceil_base + (5 if not small else 2) + int(_hash_float(bay_id + bx, seed + 439) * (6 if not small else 2))
                self.__props.append({
                    'kind': 'candle',
                    'wx': float(wx),
                    'y': float(min(fy - 4, cy)),
                    'col': biome['light_a'],
                    'phase': _hash_float(bay_id * 11 + bx, seed + 443) * 6.28,
                })

        # Polished checkered oak & stone floor
        self.__fill_stone_floor(wx, fy, alb, nx, ny, meta, biome, seed, moss_prob=0.0)
        if wx % 3 == 0:
            alb[fy] = _scale_rgb(biome['floor_top'], 1.12)

    # ------------------------------------------------------------------
    # MAIN TICK LOOP (SIMULATION + DYNAMIC LIGHTING + RENDERING)
    # ------------------------------------------------------------------

    def _tick(self):
        dt = self.__dt
        self.__time += dt

        self.__update_simulation(dt)

        # Ensure rolling column buffer covers visible screen + margin
        cam_ix = int(math.floor(self.__cam_x))
        self.__generate_columns_up_to(cam_ix + self.__w + 8)

        # --- RENDER PIPELINE (all mutations write in-place into self.__canvas!) ---
        self.__render_world(cam_ix)

        frame = np.clip(self.__canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    def __update_simulation(self, dt: float):
        w = self.__w
        biome = self.__biome
        kind = biome['kind']
        speed = self.__base_speed

        # Update arrival portal fade-out
        if self.__arrival_portal_alpha > 0.0:
            self.__arrival_portal_alpha = max(0.0, self.__arrival_portal_alpha - dt * 1.1)

        # --- HERO STATE MACHINE ---
        st = self.__hero_state
        self.__hero_state_t += dt

        if st == 'portal_warp':
            self.__warp_t += dt
            mid = self.__warp_dur * 0.48
            if not self.__warp_swapped and self.__warp_t >= mid:
                self.__warp_swapped = True
                self.__init_biome(self.__biome_idx + 1, first_boot=False)
                # Keep warp iris opening smoothly over the fresh biome!
                self.__hero_state = 'portal_warp'
                self.__hero_state_t = 0.0
                self.__warp_origin_x = self.__hero_wx - self.__cam_x
                self.__warp_origin_y = float(self.__floor_y - (4 if not self.__small else 2))
            elif self.__warp_t >= self.__warp_dur:
                self.__hero_state = 'portal_exit'
                self.__hero_state_t = 0.0
                self.__warp_t = 0.0
                self.__warp_swapped = False
            self.__update_particles_and_ambients(dt, 0.0)
            return

        cam_dx = 0.0
        if st == 'portal_exit':
            # Emerge smoothly from left arrival vortex to hero_anchor_x
            target_wx = self.__cam_x + self.__hero_anchor_x
            step = speed * 0.95 * dt
            self.__hero_wx = min(target_wx, self.__hero_wx + step)
            self.__hero_walk_phase += dt * 10.5 * self.__walk_speed_mult
            if self.__hero_wx >= target_wx - 0.15 or self.__hero_state_t > 1.1:
                self.__hero_wx = target_wx
                self.__hero_state = 'walk'
                self.__hero_state_t = 0.0

        elif st == 'portal_enter':
            # Camera holds steady framing the swirling portal; hero strides into it!
            step = speed * 1.05 * dt
            self.__hero_wx += step
            self.__hero_walk_phase += dt * 11.0 * self.__walk_speed_mult
            if self.__hero_wx >= self.__portal_wx - 0.5:
                self.__hero_state = 'portal_warp'
                self.__hero_state_t = 0.0
                self.__warp_t = 0.0
                self.__warp_swapped = False
                self.__warp_origin_x = self.__portal_wx - self.__cam_x
                self.__warp_origin_y = float(self.__floor_y - (4 if not self.__small else 2))
                self.__spawn_portal_burst(self.__portal_wx, float(self.__floor_y - 4))

        elif st == 'windup':
            # Brief heroic anticipation crouch before unleashing sword slash
            if self.__hero_state_t >= 0.11:
                self.__hero_state = 'slash'
                self.__hero_state_t = 0.0
                self.__slash_fx = {
                    'wx': self.__hero_wx + (3.2 if not self.__small else 2.0),
                    'y': self.__hero_y_smooth - (3.0 if not self.__small else 1.8),
                    'age': 0.0,
                    'dur': 0.25,
                }
                # Strike target enemy on peak slash
                ent = self.__hero_target_entity
                if ent is not None and ent.get('alive', False):
                    ent['alive'] = False
                    self.__spawn_enemy_burst(ent['wx'], ent['y'], ent['col'])
                    self.__hero_target_entity = None

        elif st == 'slash':
            if self.__hero_state_t >= 0.24:
                self.__hero_state = 'walk'
                self.__hero_state_t = 0.0

        elif st == 'chest_pause':
            if self.__hero_state_t >= 0.22:
                self.__hero_state = 'walk'
                self.__hero_state_t = 0.0

        else:  # 'walk'
            step = speed * dt
            self.__hero_wx += step
            self.__hero_walk_phase += dt * 10.5 * self.__walk_speed_mult

            # Camera tracks hero cleanly until portal comes into frame on the right
            portal_stop_cam = self.__portal_wx - max(18.0, w * 0.74)
            target_cam = min(portal_stop_cam, self.__hero_wx - self.__hero_anchor_x)
            if target_cam > self.__cam_x:
                cam_dx = target_cam - self.__cam_x
                self.__cam_x = target_cam

            # Trigger automatic hop over upcoming small floor gaps or step-ups!
            if self.__hero_hop_t < 0.0:
                ahead_wx = int(round(self.__hero_wx + 2.0))
                cur_fy = self.__floor_y_at(int(round(self.__hero_wx)))
                next_fy = self.__floor_y_at(ahead_wx)
                if self.__is_gap_at(ahead_wx) or next_fy < cur_fy:
                    self.__hero_hop_t = 0.0

            # Sunken Catacombs: tiny ankle-deep water splash on footfalls!
            if kind == 'sunken' and self.__hero_hop_t < 0.0 and random.random() < dt * 7.5:
                self.__particles.append({
                    'wx': self.__hero_wx - 0.6,
                    'y': float(self.__floor_y),
                    'vx': random.uniform(-3.5, -0.5),
                    'vy': random.uniform(-6.5, -3.2),
                    'g': 22.0,
                    'age': 0.0,
                    'life': random.uniform(0.22, 0.38),
                    'col': (165.0, 232.0, 248.0),
                    'bounce': False,
                })

            # Check for nearby dungeon denizen -> sword slash!
            slash_dist = 6.2 if not self.__small else 3.6
            for ent in self.__enemies:
                if ent['alive']:
                    dist = ent['wx'] - self.__hero_wx
                    if 1.0 <= dist <= slash_dist:
                        self.__hero_state = 'windup'
                        self.__hero_state_t = 0.0
                        self.__hero_target_entity = ent
                        break

            # Check for nearby treasure chest -> pop open with gold coin burst!
            if self.__hero_state == 'walk':
                chest_dist = 4.6 if not self.__small else 2.8
                for ch in self.__chests:
                    if not ch['opened']:
                        dist = ch['wx'] - self.__hero_wx
                        if -0.5 <= dist <= chest_dist:
                            ch['opened'] = True
                            ch['open_t'] = 0.0
                            self.__spawn_chest_coins(ch['wx'], ch['y'] - 2.0)
                            self.__hero_state = 'chest_pause'
                            self.__hero_state_t = 0.0
                            if self.__hero_hop_t < 0.0:
                                self.__hero_hop_t = 0.0  # Joyful tiny hop!
                            break

            # Check if hero has reached the end-of-biome portal approach
            if self.__hero_state == 'walk' and (self.__portal_wx - self.__hero_wx) <= max(14.0, w * 0.44):
                if self.__cam_x >= portal_stop_cam - 0.5:
                    self.__hero_state = 'portal_enter'
                    self.__hero_state_t = 0.0

        # Smooth hero ground-Y tracking & parabolic hop
        if self.__hero_hop_t >= 0.0:
            self.__hero_hop_t += dt
            if self.__hero_hop_t >= self.__hero_hop_dur:
                self.__hero_hop_t = -1.0

        ground_y = float(self.__floor_y_at(int(round(self.__hero_wx))))
        self.__hero_y_smooth += (ground_y - self.__hero_y_smooth) * min(1.0, dt * 14.0)

        # Torch sparks drifting gently backward from hero's torch
        if random.random() < dt * (7.5 if not self.__small else 3.5):
            ty = self.__current_hero_y() - (4.2 if not self.__small else 2.4)
            self.__particles.append({
                'wx': self.__hero_wx + (2.3 if not self.__small else 1.4),
                'y': ty,
                'vx': random.uniform(-4.5, -1.2),
                'vy': random.uniform(-5.5, -2.0),
                'g': -1.0,
                'age': 0.0,
                'life': random.uniform(0.28, 0.58),
                'col': random.choice([(255.0, 224.0, 110.0), (255.0, 148.0, 48.0)]),
                'bounce': False,
            })

        self.__update_particles_and_ambients(dt, cam_dx)

    def __current_hero_y(self) -> float:
        y = self.__hero_y_smooth
        if self.__hero_hop_t >= 0.0:
            u = self.__hero_hop_t / self.__hero_hop_dur
            y -= 4.0 * u * (1.0 - u) * self.__hero_hop_h
        return y

    def __update_particles_and_ambients(self, dt: float, cam_dx: float):
        w = self.__w
        biome = self.__biome
        kind = biome['kind']

        # Update slash effect
        if self.__slash_fx is not None:
            self.__slash_fx['age'] += dt
            if self.__slash_fx['age'] >= self.__slash_fx['dur']:
                self.__slash_fx = None

        # Update chests
        for ch in self.__chests:
            if ch['opened']:
                ch['open_t'] += dt

        # Update dungeon denizens (bouncing slimes, floating wisps/imps/wraiths/tomes)
        for ent in self.__enemies:
            if not ent['alive']:
                continue
            ent['phase'] += dt * (4.2 if ent['kind'] == 'slime' else 3.2)
            if ent['kind'] == 'slime':
                ent['wx'] = ent['home_wx'] + math.sin(ent['phase'] * 0.45) * ent['patrol_amp']
                bounce = abs(math.sin(ent['phase']))
                ent['y'] = ent['base_y'] - bounce * (2.6 if not self.__small else 1.3)
            else:
                ent['wx'] = ent['home_wx'] + math.sin(ent['phase'] * 0.65) * ent['patrol_amp']
                ent['y'] = ent['base_y'] + math.sin(ent['phase'] * 1.15) * (1.6 if not self.__small else 0.8)
                # Subtle trailing spark from fire-imps & arcane tomes
                if ent['kind'] in ('imp', 'tome') and random.random() < dt * 5.0:
                    self.__particles.append({
                        'wx': ent['wx'],
                        'y': ent['y'],
                        'vx': random.uniform(-2.0, 2.0),
                        'vy': random.uniform(-3.5, -1.0),
                        'g': -0.8,
                        'age': 0.0,
                        'life': random.uniform(0.25, 0.45),
                        'col': ent['col'],
                        'bounce': False,
                    })

        # Update fluttering cave bats
        for bat in self.__bats:
            bat['phase'] += dt * 13.0
            bat['wx'] += bat['vx'] * dt
            bat['y'] = bat['base_y'] + math.sin(bat['phase'] * 0.28) * 1.3
            if bat['wx'] < self.__cam_x - 8.0:
                bat['wx'] = self.__cam_x + w + random.uniform(10.0, 36.0)
                bat['base_y'] = float(self.__ceil_base + random.uniform(1.5, 4.2 if not self.__small else 2.2))

        # Magma Forge rising fire sparks + lava bubble pops
        if kind == 'magma' and random.random() < dt * (11.0 if not self.__small else 4.0):
            sx = self.__cam_x + random.uniform(2.0, float(w - 2))
            if self.__col_is_lava[int(sx) % self.__buf_w]:
                self.__particles.append({
                    'wx': sx,
                    'y': float(self.__lava_y),
                    'vx': random.uniform(-2.2, 2.2),
                    'vy': random.uniform(-11.5, -5.5),
                    'g': 5.0,
                    'age': 0.0,
                    'life': random.uniform(0.45, 0.95),
                    'col': random.choice([biome['accent'], biome.get('accent_b', (255.0, 230.0, 110.0))]),
                    'bounce': False,
                })

        # Swirling portal orbiting motes when portal is on screen
        if abs(self.__portal_wx - (self.__cam_x + w * 0.5)) < w * 0.8 and random.random() < dt * 10.0:
            ang = random.uniform(0.0, 2.0 * math.pi)
            rad = random.uniform(2.2, 4.8 if not self.__small else 2.6)
            self.__particles.append({
                'wx': self.__portal_wx + math.cos(ang) * rad * 0.65,
                'y': float(self.__floor_y - (5 if not self.__small else 3)) + math.sin(ang) * rad,
                'vx': -math.sin(ang) * 4.5,
                'vy': math.cos(ang) * 4.5,
                'g': 0.0,
                'age': 0.0,
                'life': random.uniform(0.32, 0.58),
                'col': biome['portal_a'] if random.random() < 0.5 else biome['portal_b'],
                'bounce': False,
            })

        # Update active particles (coins, slash sparkles, sparks, splashes)
        alive_p: list[dict[str, Any]] = []
        floor_f = float(self.__floor_y)
        for p in self.__particles:
            p['age'] += dt
            if p['age'] >= p['life']:
                continue
            p['wx'] += p['vx'] * dt
            p['vy'] += p['g'] * dt
            p['y'] += p['vy'] * dt
            if p['bounce'] and p['y'] >= floor_f:
                p['y'] = floor_f
                p['vy'] = -abs(p['vy']) * 0.42
                p['vx'] *= 0.72
            alive_p.append(p)
        if len(alive_p) > 80:
            alive_p = alive_p[-80:]
        self.__particles = alive_p

        # Update ambient screen-space floating motes (parallax scroll)
        for m in self.__motes:
            m['x'] = (m['x'] + m['vx'] * dt - cam_dx * 0.55) % float(w)
            m['y'] += m['vy'] * dt
            if m['y'] < float(self.__ceil_base):
                m['y'] = float(self.__floor_y - 1)
            elif m['y'] > float(self.__floor_y - 1):
                m['y'] = float(self.__ceil_base + 1)

        # Prune off-screen world props, chests, and defeated enemies behind camera -> O(1) memory!
        prune_x = self.__cam_x - 24.0
        if self.__props and self.__props[0]['wx'] < prune_x:
            self.__props = [pr for pr in self.__props if pr['wx'] >= prune_x]
        if self.__chests and self.__chests[0]['wx'] < prune_x:
            self.__chests = [ch for ch in self.__chests if ch['wx'] >= prune_x]
        if self.__enemies and self.__enemies[0]['wx'] < prune_x:
            self.__enemies = [en for en in self.__enemies if en['wx'] >= prune_x]

    def __spawn_chest_coins(self, wx: float, y: float):
        """Fountain sparkling gold coins & gems out of an opened treasure chest."""
        count = 13 if not self.__small else 6
        for i in range(count):
            ang = -math.pi * 0.5 + random.uniform(-0.72, 0.72)
            spd = random.uniform(16.0, 26.0) * (self.__h / 32.0)
            col = (255.0, 232.0, 64.0) if i % 4 != 0 else random.choice([
                (255.0, 252.0, 195.0),
                (82.0, 255.0, 215.0),
                (255.0, 88.0, 122.0),
            ])
            self.__particles.append({
                'wx': wx + random.uniform(-1.0, 1.0),
                'y': y,
                'vx': math.cos(ang) * spd,
                'vy': math.sin(ang) * spd,
                'g': 42.0 * (self.__h / 32.0),
                'age': 0.0,
                'life': random.uniform(0.75, 1.25),
                'col': col,
                'bounce': True,
                'crisp': True,
            })

    def __spawn_enemy_burst(self, wx: float, y: float, col: tuple[float, float, float]):
        """Burst defeated dungeon monster into sparkling magical motes."""
        count = 13 if not self.__small else 7
        for i in range(count):
            ang = (i / float(count)) * 2.0 * math.pi + random.uniform(-0.2, 0.2)
            spd = random.uniform(6.0, 16.0) * (self.__h / 32.0)
            p_col = (235.0, 252.0, 255.0) if i % 3 == 0 else col
            self.__particles.append({
                'wx': wx,
                'y': y - 1.5,
                'vx': math.cos(ang) * spd,
                'vy': math.sin(ang) * spd - 3.5,
                'g': 16.0,
                'age': 0.0,
                'life': random.uniform(0.35, 0.65),
                'col': p_col,
                'bounce': False,
            })

    def __spawn_portal_burst(self, wx: float, y: float):
        count = 14 if not self.__small else 7
        for i in range(count):
            ang = (i / float(count)) * 2.0 * math.pi
            spd = random.uniform(8.0, 17.0)
            self.__particles.append({
                'wx': wx,
                'y': y,
                'vx': math.cos(ang) * spd,
                'vy': math.sin(ang) * spd,
                'g': 0.0,
                'age': 0.0,
                'life': random.uniform(0.35, 0.65),
                'col': self.__biome['portal_a'] if i % 2 == 0 else (255.0, 250.0, 225.0),
                'bounce': False,
            })

    # ------------------------------------------------------------------
    # REAL-TIME VECTORIZED DYNAMIC LIGHTING & COMPOSITING PIPELINE
    # ------------------------------------------------------------------

    def __render_world(self, cam_ix: int):
        w = self.__w
        now = self.__time
        biome = self.__biome
        kind = biome['kind']
        cols = (cam_ix + self.__x_offsets) % self.__buf_w

        # 1. Gather scrolling architecture buffers in one fast vectorized op
        self.__albedo[:] = self.__bg_albedo[:, cols, :]
        self.__nx[:] = self.__bg_nx[:, cols]
        self.__ny[:] = self.__bg_ny[:, cols]
        self.__emissive[:] = self.__bg_emissive[:, cols, :]

        # 2. Initialize lighting buffer with moody biome ambient light
        amb = biome['ambient']
        self.__light[:, :, 0] = amb[0]
        self.__light[:, :, 1] = amb[1]
        self.__light[:, :, 2] = amb[2]

        # 3. Animated environmental layers that write into emissive / lighting
        if kind == 'magma':
            self.__render_magma_lava_and_underglow(cols, cam_ix, now)
        elif kind == 'library':
            self.__render_library_moonlight_shafts(cols, now)
        if kind in ('crystal', 'sunken'):
            self.__render_waterfalls(cols, now)

        # 4. Collect & evaluate dynamic real-time point lights!
        lights: list[tuple[float, float, float, float, float, float, bool]] = []

        # Hero's flickering golden torch (with normal-mapped 3D brick relief!)
        hero_sx = self.__hero_wx - cam_ix
        hero_sy = self.__current_hero_y()
        torch_sx = hero_sx + (3.2 if not self.__small else 1.8)
        torch_sy = hero_sy - (4.4 if not self.__small else 2.6)
        flicker = (
            1.0
            + 0.08 * math.sin(now * 17.3)
            + 0.05 * math.sin(now * 29.7 + 1.4)
            + 0.03 * math.sin(now * 47.1)
        )
        torch_rad = (20.5 if not self.__small else 11.5) * (0.96 + 0.04 * flicker)
        if self.__hero_state != 'portal_warp' or self.__warp_t < self.__warp_dur * 0.48:
            lights.append((
                torch_sx,
                torch_sy,
                1.74 * flicker,
                1.10 * flicker,
                0.42 * flicker,
                torch_rad,
                True,  # Normal-mapped!
            ))

        # Local biome lights (sconces, crystals, blue lanterns, floating candles, furnace grates)
        for pr in self.__props:
            psx = pr['wx'] - cam_ix
            if psx < -14.0 or psx > w + 14.0:
                continue
            pkind = pr['kind']
            ph = pr['phase']
            lc = pr['col']
            if pkind == 'sconce':
                fl = 0.88 + 0.14 * math.sin(now * 14.0 + ph) + 0.06 * math.sin(now * 27.0 + ph * 2.0)
                lights.append((psx, pr['y'], lc[0] * fl, lc[1] * fl, lc[2] * fl, 14.0 if not self.__small else 8.0, True))
                self.__draw_flame(psx, pr['y'], now, ph, (255.0, 178.0, 58.0))
            elif pkind == 'crystal':
                pulse = 0.84 + 0.22 * math.sin(now * 2.8 + ph)
                lights.append((psx, pr['y'], lc[0] * pulse * 0.92, lc[1] * pulse * 0.92, lc[2] * pulse * 0.92, 11.2 if not self.__small else 6.8, True))
            elif pkind == 'lantern':
                sway = math.sin(now * 2.2 + ph) * 0.6
                pulse = 0.90 + 0.12 * math.sin(now * 5.2 + ph)
                lights.append((psx + sway, pr['y'], lc[0] * pulse, lc[1] * pulse, lc[2] * pulse, 15.0 if not self.__small else 8.5, True))
                self.__draw_lantern_sprite(psx + sway, pr['y'], lc)
            elif pkind == 'candle':
                bob = math.sin(now * 2.4 + ph) * (1.2 if not self.__small else 0.5)
                fl = 0.90 + 0.10 * math.sin(now * 12.0 + ph)
                cy = pr['y'] + bob
                lights.append((psx, cy - 1.0, lc[0] * fl, lc[1] * fl, lc[2] * fl, 11.5 if not self.__small else 6.5, False))
                self.__draw_floating_candle(psx, cy, now, ph)
            elif pkind == 'forge_grate':
                fl = 0.82 + 0.20 * math.sin(now * 5.5 + ph)
                lights.append((psx, pr['y'], lc[0] * fl * 0.65, lc[1] * fl * 0.65, lc[2] * fl * 0.65, 11.0, False))

        # Chest golden light glow (bright burst when opened!)
        for ch in self.__chests:
            csx = ch['wx'] - cam_ix
            if -8.0 <= csx <= w + 8.0:
                if ch['opened']:
                    burst = max(0.28, 1.35 * math.exp(-ch['open_t'] * 1.4))
                    lights.append((csx, ch['y'] - 2.0, 1.35 * burst, 1.05 * burst, 0.30 * burst, 12.0 if not self.__small else 7.0, False))
                else:
                    glint = 0.25 + 0.15 * max(0.0, math.sin(now * 3.0 + ch['glint_phase']))
                    lights.append((csx, ch['y'] - 1.5, 0.85 * glint, 0.65 * glint, 0.18 * glint, 6.5, False))

        # Living dungeon enemy bioluminescent aura
        for ent in self.__enemies:
            if not ent['alive']:
                continue
            esx = ent['wx'] - cam_ix
            if -10.0 <= esx <= w + 10.0:
                eg = ent['glow']
                pulse = 0.85 + 0.18 * math.sin(now * 5.5 + ent['phase'])
                lights.append((esx, ent['y'] - 1.5, eg[0] * pulse, eg[1] * pulse, eg[2] * pulse, 9.5 if not self.__small else 5.5, False))

        # Brief bright silver-cyan flash during sword-slash!
        if self.__slash_fx is not None:
            sfx = self.__slash_fx
            f = 1.0 - sfx['age'] / sfx['dur']
            ssx = sfx['wx'] - cam_ix
            lights.append((ssx, sfx['y'], 0.85 * f, 1.45 * f, 1.65 * f, 14.0 if not self.__small else 8.0, False))

        # Swirling warp portal intense radial glow!
        portal_sx = self.__portal_wx - cam_ix
        portal_cy = float(self.__floor_y - (5 if not self.__small else 3))
        if -14.0 <= portal_sx <= w + 14.0:
            pp = 0.88 + 0.16 * math.sin(now * 6.5)
            pa = biome['portal_a']
            pb = biome['portal_b']
            mix = 0.5 + 0.5 * math.sin(now * 3.2)
            pr_l = (pa[0] * mix + pb[0] * (1.0 - mix)) / 145.0 * pp
            pg_l = (pa[1] * mix + pb[1] * (1.0 - mix)) / 145.0 * pp
            pb_l = (pa[2] * mix + pb[2] * (1.0 - mix)) / 145.0 * pp
            lights.append((portal_sx, portal_cy, pr_l, pg_l, pb_l, 18.0 if not self.__small else 10.0, True))

        # Arrival portal fading glow on biome entry
        if self.__arrival_portal_alpha > 0.04:
            asx = self.__arrival_portal_wx - cam_ix
            aa = self.__arrival_portal_alpha
            pa = biome['portal_a']
            lights.append((asx, portal_cy, pa[0] / 170.0 * aa, pa[1] / 170.0 * aa, pa[2] / 170.0 * aa, 13.0 * aa + 4.0, False))

        # Accumulate all dynamic lights in vectorized float32!
        gx, gy = self.__gx, self.__gy
        nx_arr, ny_arr = self.__nx, self.__ny
        light_buf = self.__light
        for lx, ly, lr, lg, lb, rad, use_normal in lights:
            dx = gx - lx
            dy = gy - ly
            d2 = dx * dx + dy * dy + 1.35
            inv_r2 = 1.0 / (rad * rad)
            atten = np.maximum(0.0, 1.0 - d2 * inv_r2)
            atten *= atten
            if use_normal:
                inv_d = 1.0 / np.sqrt(d2)
                ndotl = np.clip((-dx * nx_arr - dy * ny_arr) * inv_d, -0.35, 1.0)
                atten *= (0.78 + 0.44 * ndotl)
            light_buf[:, :, 0] += atten * lr
            light_buf[:, :, 1] += atten * lg
            light_buf[:, :, 2] += atten * lb

        # 5. Draw lit world entities into albedo (before lighting multiply)
        self.__render_chests(cam_ix, now)
        self.__render_bats(cam_ix)
        self.__render_enemies(cam_ix, now)

        # 6. Combine Albedo * Dynamic Light + Emissive into self.__canvas (in-place!)
        lit = self.__albedo * self.__light
        # Soft-knee highlight rolloff keeps bright torch zones rich & warm without harsh washout
        combined = lit + self.__emissive
        self.__canvas[:] = combined / (1.0 + np.maximum(0.0, combined - 195.0) * 0.0022)

        # 7. Crisp foreground hero & emissive VFX (portals, sword slash arc, coins, sparkles, motes)
        if self.__arrival_portal_alpha > 0.04:
            self.__render_portal_vortex(self.__arrival_portal_wx - cam_ix, portal_cy, now, self.__arrival_portal_alpha)
        if -8.0 <= portal_sx <= w + 8.0:
            self.__render_portal_vortex(portal_sx, portal_cy, now, 1.0)

        if self.__hero_state != 'portal_warp' or self.__warp_t < self.__warp_dur * 0.48:
            self.__render_hero(hero_sx, hero_sy, now)

        self.__render_slash_fx(cam_ix)
        self.__render_particles(cam_ix)
        self.__render_motes(now)

        # 8. Real-time rippled water reflection in Sunken Flooded Catacombs (bottom 4-5 rows!)
        if kind == 'sunken':
            self.__render_sunken_water_reflection(now, cam_ix)

        # 9. Luminous expanding iris / flash during biome portal warp transition!
        if self.__hero_state == 'portal_warp':
            self.__render_portal_warp_overlay()

    # ------------------------------------------------------------------
    # SPECIAL BIOME EFFECTS (LAVA, MOONLIGHT, WATERFALLS, WATER REFLECTION)
    # ------------------------------------------------------------------

    def __render_magma_lava_and_underglow(self, cols: np.ndarray, cam_ix: int, now: float):
        h = self.__h
        lava_y = self.__lava_y
        lava_cols = self.__col_is_lava[cols]
        if not np.any(lava_cols):
            return

        biome = self.__biome
        c_hot = np.array(biome.get('accent_b', (255.0, 232.0, 118.0)), dtype=np.float32)
        c_mid = np.array(biome['accent'], dtype=np.float32)
        c_dark = np.array(_scale_rgb(biome['accent'], 0.42), dtype=np.float32)

        # Animated bubbling convective magma surface in rows lava_y .. h-1
        wx_row = (cam_ix + self.__x_offsets).astype(np.float32)[np.newaxis, :]
        ly_col = np.arange(lava_y, h, dtype=np.float32)[:, np.newaxis]
        wave1 = np.sin(wx_row * 0.36 + now * 2.6 + ly_col * 0.9)
        wave2 = np.cos(wx_row * 0.72 - now * 3.8 - ly_col * 1.3)
        crust = np.clip(0.50 + 0.32 * wave1 + 0.24 * wave2, 0.0, 1.0)
        # Brighter boiling hot crest right at the top lava surface row
        top_boost = np.zeros_like(crust)
        top_boost[0, :] = 0.25
        heat = np.clip(crust + top_boost, 0.0, 1.0)

        m_mask = lava_cols[np.newaxis, :, np.newaxis]
        # Blend dark crust -> molten orange -> white-gold veins
        low = np.clip(heat * 2.0, 0.0, 1.0)[:, :, np.newaxis]
        high = np.clip((heat - 0.52) * 2.2, 0.0, 1.0)[:, :, np.newaxis]
        lava_rgb = c_dark * (1.0 - low) + c_mid * low
        lava_rgb = lava_rgb * (1.0 - high) + c_hot * high

        self.__emissive[lava_y:h, :, :] = np.where(m_mask, lava_rgb, self.__emissive[lava_y:h, :, :])

        # Smooth upward crimson-orange underglow radiating onto bridge undersides & arches!
        glow_x = lava_cols.astype(np.float32)
        # Fast 1D blur over x so lava glow spills softly onto neighboring piers
        kernel = np.array([0.08, 0.16, 0.24, 0.28, 0.24, 0.16, 0.08], dtype=np.float32)
        kernel /= np.sum(kernel)
        glow_x = np.convolve(glow_x, kernel, mode='same')
        shimmer = 0.86 + 0.14 * np.sin(wx_row[0] * 0.25 + now * 4.4)
        glow_x *= shimmer

        dist_up = np.maximum(0.0, float(lava_y) - self.__gy)
        vert = np.exp(-dist_up / (9.5 if not self.__small else 5.0))
        # Downward-facing undersides (ny > 0) catch extra dramatic lava underglow!
        under_boost = 0.75 + 0.55 * np.maximum(0.0, self.__ny)
        glow_2d = vert * glow_x[np.newaxis, :] * under_boost

        la = biome['light_a']
        self.__light[:, :, 0] += glow_2d * la[0] * 0.85
        self.__light[:, :, 1] += glow_2d * la[1] * 0.85
        self.__light[:, :, 2] += glow_2d * la[2] * 0.85

    def __render_library_moonlight_shafts(self, cols: np.ndarray, now: float):
        w, h = self.__w, self.__h
        w_tops = self.__col_window_top[cols]
        w_bots = self.__col_window_bot[cols]
        has_win = w_tops >= 0
        if not np.any(has_win):
            return

        # Diagonal cool silvery-blue moonlight beams slanting down-left from Gothic windows
        lb = self.__biome['light_b']
        gx = self.__gx
        gy = self.__gy
        fy = float(self.__floor_y)
        beam_acc = np.zeros((h, w), dtype=np.float32)

        # Find contiguous window spans (only 1-3 windows visible on screen -> super fast!)
        in_span = False
        s0 = 0
        spans: list[tuple[int, int, int, int]] = []
        for x in range(w):
            if has_win[x] and not in_span:
                in_span = True
                s0 = x
            elif not has_win[x] and in_span:
                in_span = False
                spans.append((s0, x - 1, int(np.min(w_tops[s0:x])), int(np.max(w_bots[s0:x]))))
        if in_span:
            spans.append((s0, w - 1, int(np.min(w_tops[s0:w])), int(np.max(w_bots[s0:w]))))

        for x0, x1, wt, _wb in spans:
            cx = 0.5 * (x0 + x1)
            half_w = max(1.2, 0.5 * (x1 - x0 + 1))
            # Shaft tilts slightly leftward as it descends to floor
            dy = np.maximum(0.0, gy - float(wt))
            shift_x = cx - dy * 0.34
            dx = np.abs(gx - shift_x) / (half_w + dy * 0.08)
            horiz = np.clip(1.0 - dx * dx, 0.0, 1.0)
            vert = ((gy >= wt) & (gy <= fy + 0.5)).astype(np.float32) * (0.45 + 0.55 * np.clip((gy - wt) / max(1.0, fy - wt), 0.0, 1.0))
            shimmer = 0.90 + 0.10 * np.sin(now * 1.6 + cx * 0.2)
            beam_acc += horiz * vert * shimmer

        beam_acc = np.clip(beam_acc, 0.0, 1.25)
        # Illuminates floor & shelves softly + adds translucent atmospheric moonbeam haze
        self.__light[:, :, 0] += beam_acc * lb[0] * 0.62
        self.__light[:, :, 1] += beam_acc * lb[1] * 0.66
        self.__light[:, :, 2] += beam_acc * lb[2] * 0.78
        self.__emissive[:, :, 0] += beam_acc * 26.0
        self.__emissive[:, :, 1] += beam_acc * 44.0
        self.__emissive[:, :, 2] += beam_acc * 74.0

    def __render_waterfalls(self, cols: np.ndarray, now: float):
        has_wf = self.__col_has_waterfall[cols]
        if not np.any(has_wf):
            return
        w_tops = self.__col_wf_top[cols]
        fy = self.__floor_y
        accent = self.__biome['accent']
        is_crystal = (self.__biome['kind'] == 'crystal')
        for x in range(self.__w):
            if not has_wf[x]:
                continue
            is_right_edge = (x > 0 and has_wf[x - 1])
            top_y = int(w_tops[x])
            for y in range(max(0, top_y), min(self.__h, fy + 1)):
                flow = 0.50 + 0.50 * math.sin(y * 1.25 - now * 17.0 + x * 2.1)
                droplet = max(0.0, math.sin(y * 0.85 - now * 22.0 + x * 3.7)) ** 3.0
                if y >= fy - 1:
                    # Bright splashing foam mist at waterfall base!
                    foam = 0.72 + 0.28 * math.sin(now * 19.0 + x * 3.1)
                    self.__emissive[y, x, 0] += 135.0 * foam
                    self.__emissive[y, x, 1] += 218.0 * foam
                    self.__emissive[y, x, 2] += 242.0 * foam
                else:
                    # Translucent liquid stream: crisp bright core + sparkling droplet edge
                    edge_atten = 0.48 if is_right_edge else 0.78
                    glow = (0.24 + 0.44 * flow + 0.48 * droplet) * edge_atten
                    if is_crystal:
                        self.__emissive[y, x, 0] += (accent[0] * 0.70 + 48.0 * droplet) * glow
                        self.__emissive[y, x, 1] += (accent[1] * 0.82 + 52.0 * droplet) * glow
                        self.__emissive[y, x, 2] += (accent[2] * 0.90 + 55.0 * droplet) * glow
                    else:
                        self.__emissive[y, x, 0] += (52.0 + 90.0 * droplet) * glow
                        self.__emissive[y, x, 1] += (138.0 + 82.0 * droplet) * glow
                        self.__emissive[y, x, 2] += (178.0 + 68.0 * droplet) * glow

    def __render_sunken_water_reflection(self, now: float, cam_ix: int):
        """Real-time rippled water reflection along bottom 4-5 rows in Sunken Catacombs!"""
        wy = self.__water_y
        h, w = self.__h, self.__w
        water_h = h - wy
        if water_h <= 0 or wy <= 1:
            return

        # Mirror rows directly above waterline (wy - 1 upward) with perspective ripple distortion
        dy_idx = np.arange(water_h, dtype=np.float32)[:, np.newaxis]
        src_y = np.clip(np.round(wy - 1.2 - dy_idx * 1.25).astype(np.int32), 0, wy - 1)
        x_base = np.arange(w, dtype=np.int32)[np.newaxis, :]

        ripple = np.sin(now * 4.2 + dy_idx * 1.75 + (x_base + cam_ix) * 0.34) * (0.55 + 0.28 * dy_idx)
        src_x = np.clip(x_base + np.round(ripple).astype(np.int32), 0, w - 1)

        reflected = self.__canvas[src_y, src_x, :].copy()
        depth_fade = (0.66 - 0.34 * (dy_idx / max(1.0, float(water_h - 1))))[:, :, np.newaxis]

        # Subtle aquatic tint harmonized with biome palette (works in mutated sunken dungeons too!)
        shimmer = (0.86 + 0.22 * np.sin(now * 6.5 - dy_idx * 2.1 + (x_base + cam_ix) * 0.55))[:, :, np.newaxis]
        amb = self.__biome['ambient']
        tint = np.array([0.78, 0.92, 1.06], dtype=np.float64)[np.newaxis, np.newaxis, :]
        water_base = np.array([
            amb[0] * 75.0,
            amb[1] * 110.0,
            amb[2] * 125.0,
        ], dtype=np.float64)[np.newaxis, np.newaxis, :]

        ref_final = water_base + reflected * depth_fade * shimmer * tint
        # Crisp bright surface tension glint along top water row
        glint = np.clip(np.sin((x_base[0] + cam_ix) * 0.65 + now * 3.8), 0.0, 1.0) ** 4.0
        acc = self.__biome['accent']
        ref_final[0, :, 0] += glint * acc[0] * 0.22
        ref_final[0, :, 1] += glint * acc[1] * 0.26
        ref_final[0, :, 2] += glint * acc[2] * 0.30

        self.__canvas[wy:h, :, :] = ref_final

    # ------------------------------------------------------------------
    # PIXEL ART SPRITE RENDERERS (HERO, CHESTS, DENIZENS, PROPS, PORTAL)
    # ------------------------------------------------------------------

    def __set_albedo_px(self, x: int, y: int, rgb: tuple[float, float, float], lit_min: float = 0.0):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            self.__albedo[y, x, 0] = rgb[0]
            self.__albedo[y, x, 1] = rgb[1]
            self.__albedo[y, x, 2] = rgb[2]
            if lit_min > 0.0:
                self.__light[y, x, 0] = max(float(self.__light[y, x, 0]), lit_min)
                self.__light[y, x, 1] = max(float(self.__light[y, x, 1]), lit_min)
                self.__light[y, x, 2] = max(float(self.__light[y, x, 2]), lit_min)

    def __add_emissive_px(self, x: int, y: int, rgb: tuple[float, float, float]):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            self.__emissive[y, x, 0] += rgb[0]
            self.__emissive[y, x, 1] += rgb[1]
            self.__emissive[y, x, 2] += rgb[2]

    def __add_canvas_subpixel(self, x: float, y: float, rgb: tuple[float, float, float]):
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
                    if wt > 0.02:
                        self.__canvas[py, px, 0] += r * wt
                        self.__canvas[py, px, 1] += g * wt
                        self.__canvas[py, px, 2] += b * wt

    def __set_canvas_px(self, x: int, y: int, rgb: tuple[float, float, float]):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            self.__canvas[y, x, 0] = rgb[0]
            self.__canvas[y, x, 1] = rgb[1]
            self.__canvas[y, x, 2] = rgb[2]

    def __render_hero(self, sx: float, sy: float, now: float):
        """Render the crisp animated autonomous pixel adventurer directly onto canvas for razor-sharp readability."""
        hx = int(round(sx))
        stride_idx = int(self.__hero_walk_phase) % 4
        bob = -1 if (self.__hero_state == 'walk' and stride_idx in (1, 3) and self.__hero_hop_t < 0.0 and not self.__small) else 0
        crouch = 1 if (self.__hero_state == 'windup' and not self.__small) else 0
        hy = int(round(sy)) + bob + crouch

        # High-contrast 16-bit adventurer palette (un-blown-out by close-range torch multiply!)
        helm_hi = (224.0, 236.0, 255.0)
        helm_lo = (118.0, 136.0, 168.0)
        visor_dk = (28.0, 34.0, 52.0)
        face_col = (248.0, 198.0, 148.0)
        tunic_hi = (36.0, 186.0, 212.0)    # Crisp royal teal tunic
        tunic_lo = (22.0, 112.0, 138.0)
        cape_hi = (238.0, 42.0, 56.0)      # Vivid scarlet crimson cape
        cape_lo = (148.0, 22.0, 38.0)
        belt_gold = (248.0, 198.0, 62.0)
        boot_col = (84.0, 58.0, 52.0)
        torch_wood = (146.0, 88.0, 42.0)

        if self.__small:
            # Compact crisp 3x4px hero for 32x16 displays
            self.__set_canvas_px(hx, hy - 3, helm_hi)
            self.__set_canvas_px(hx, hy - 2, tunic_hi)
            self.__set_canvas_px(hx - 1, hy - 2, cape_hi)
            flutter = -1 if int(now * 8.0) % 2 == 0 else 0
            self.__set_canvas_px(hx - 2, hy - 2 + flutter, cape_lo)
            if stride_idx in (0, 2):
                self.__set_canvas_px(hx, hy - 1, boot_col)
            else:
                self.__set_canvas_px(hx - 1, hy - 1, boot_col)
                self.__set_canvas_px(hx + 1, hy - 1, boot_col)
            # Outstretched torch separated 1px ahead
            self.__set_canvas_px(hx + 1, hy - 2, torch_wood)
            self.__set_canvas_px(hx + 2, hy - 3, (255.0, 234.0, 128.0))
            return

        # Subtle dark silhouette backdrop right behind hero body so hero pops off bright bricks/books!
        for dy in range(-6, 0):
            py = hy + dy
            if 0 <= py < self.__h:
                for dx in range(-2, 3):
                    px = hx + dx
                    if 0 <= px < self.__w:
                        self.__canvas[py, px, :] *= 0.58

        # 1. Flowing crimson cape fluttering behind hero
        wave1 = int(round(math.sin(now * 10.5) * 0.6))
        wave2 = int(round(math.sin(now * 10.5 - 1.3) * 0.9))
        hop_lift = -1 if self.__hero_hop_t >= 0.0 else 0
        self.__set_canvas_px(hx - 1, hy - 4, cape_hi)
        self.__set_canvas_px(hx - 1, hy - 3, cape_hi)
        self.__set_canvas_px(hx - 2, hy - 3 + hop_lift + (1 if wave1 > 0 else 0), cape_hi)
        self.__set_canvas_px(hx - 2, hy - 2 + hop_lift, cape_lo)
        self.__set_canvas_px(hx - 3, hy - 2 + hop_lift + (1 if wave2 > 0 else 0), cape_lo)

        # 2. Gleaming steel helmet & crisp dark visor + warm face
        self.__set_canvas_px(hx - 1, hy - 6, helm_lo)
        self.__set_canvas_px(hx, hy - 6, helm_hi)
        self.__set_canvas_px(hx + 1, hy - 6, helm_hi)
        self.__set_canvas_px(hx, hy - 5, visor_dk)
        self.__set_canvas_px(hx + 1, hy - 5, face_col)

        # 3. Torso armor tunic & golden belt buckle
        self.__set_canvas_px(hx, hy - 4, tunic_hi)
        self.__set_canvas_px(hx + 1, hy - 4, tunic_hi)
        self.__set_canvas_px(hx, hy - 3, tunic_lo)
        self.__set_canvas_px(hx + 1, hy - 3, belt_gold)
        self.__set_canvas_px(hx, hy - 2, tunic_lo)
        self.__set_canvas_px(hx + 1, hy - 2, tunic_lo)

        # 4. Animated 4-phase walking stride legs (or tucked hop legs!)
        if self.__hero_hop_t >= 0.0:
            self.__set_canvas_px(hx - 1, hy - 1, boot_col)
            self.__set_canvas_px(hx + 1, hy - 2, boot_col)
        elif stride_idx == 0:
            self.__set_canvas_px(hx - 1, hy - 1, boot_col)
            self.__set_canvas_px(hx + 1, hy - 1, boot_col)
        elif stride_idx == 1:
            self.__set_canvas_px(hx, hy - 1, boot_col)
            self.__set_canvas_px(hx + 1, hy - 1, boot_col)
        elif stride_idx == 2:
            self.__set_canvas_px(hx, hy - 1, boot_col)
            self.__set_canvas_px(hx + 2, hy - 1, boot_col)
        else:
            self.__set_canvas_px(hx, hy - 1, boot_col)

        # 5. Outstretched arm + clearly separated torch stick + vibrant golden flame at hx+3!
        arm_y = hy - 4 if self.__hero_state == 'chest_pause' else hy - 3
        self.__set_canvas_px(hx + 2, arm_y, tunic_hi)
        self.__set_canvas_px(hx + 3, arm_y, torch_wood)
        # Crisp bright white-gold core + dancing orange flame tip (leaving clear dark gap beside helmet!)
        self.__set_canvas_px(hx + 3, arm_y - 1, (255.0, 244.0, 168.0))
        tip_dx = -1 if math.sin(now * 19.0) < -0.55 else (1 if math.sin(now * 23.0) > 0.65 else 0)
        tip_b = 0.78 + 0.22 * math.sin(now * 28.0)
        self.__set_canvas_px(hx + 3 + tip_dx, arm_y - 2, (255.0 * tip_b, 152.0 * tip_b, 42.0 * tip_b))

    def __draw_flame(
        self,
        sx: float,
        sy: float,
        now: float,
        phase: float,
        tip_col: tuple[float, float, float],
        is_hero: bool = False,
    ):
        fx = int(round(sx))
        fy = int(round(sy))
        # Hot white-gold flame core
        self.__add_emissive_px(fx, fy, (255.0, 242.0, 178.0) if is_hero else (255.0, 218.0, 118.0))
        # Dancing flame tip flickering up and subtly left/right
        tip_dx = -1 if math.sin(now * 18.0 + phase) < -0.45 else (1 if math.sin(now * 23.0 + phase) > 0.65 else 0)
        tip_b = 0.72 + 0.28 * math.sin(now * 26.0 + phase)
        self.__add_emissive_px(fx + tip_dx, fy - 1, _scale_rgb(tip_col, tip_b))

    def __draw_lantern_sprite(self, sx: float, sy: float, light_col: tuple[float, float, float]):
        lx = int(round(sx))
        ly = int(round(sy))
        self.__set_albedo_px(lx, ly - 1, (64.0, 78.0, 92.0), lit_min=0.6)
        self.__set_albedo_px(lx, ly + 1, (54.0, 68.0, 80.0), lit_min=0.6)
        glow_rgb = (
            min(255.0, light_col[0] * 175.0 + 45.0),
            min(255.0, light_col[1] * 175.0 + 55.0),
            min(255.0, light_col[2] * 175.0 + 65.0),
        )
        self.__add_emissive_px(lx, ly, glow_rgb)

    def __draw_floating_candle(self, sx: float, sy: float, now: float, phase: float):
        cx = int(round(sx))
        cy = int(round(sy))
        self.__set_albedo_px(cx, cy, (238.0, 228.0, 198.0), lit_min=0.92)
        if not self.__small:
            self.__set_albedo_px(cx, cy + 1, (206.0, 194.0, 166.0), lit_min=0.80)
        fl = 0.85 + 0.15 * math.sin(now * 16.0 + phase)
        self.__add_emissive_px(cx, cy - 1, (255.0 * fl, 228.0 * fl, 124.0 * fl))

    def __render_chests(self, cam_ix: int, now: float):
        wood = (146.0, 82.0, 38.0)
        wood_dk = (96.0, 52.0, 24.0)
        gold = (252.0, 206.0, 68.0)

        for ch in self.__chests:
            cx = int(round(ch['wx'] - cam_ix))
            cy = int(round(ch['y']))
            if cx < -4 or cx > self.__w + 4:
                continue

            if self.__small:
                self.__set_albedo_px(cx, cy - 1, wood, lit_min=0.55)
                self.__set_albedo_px(cx + 1, cy - 1, wood, lit_min=0.55)
                if ch['opened']:
                    self.__add_emissive_px(cx, cy - 2, (255.0, 224.0, 88.0))
                else:
                    self.__add_emissive_px(cx, cy - 1, (140.0, 110.0, 24.0))
                continue

            # 4x3px ornate wooden treasure chest with brass trim & glowing lock
            for dx in (-1, 0, 1, 2):
                self.__set_albedo_px(cx + dx, cy - 1, wood_dk if dx in (-1, 2) else wood, lit_min=0.45)
                self.__set_albedo_px(cx + dx, cy - 2, gold if dx in (-1, 2) else wood, lit_min=0.55)

            if ch['opened']:
                # Hinged lid flipped upward + radiant golden treasure glow pouring out!
                for dx in (-1, 0, 1, 2):
                    self.__set_albedo_px(cx + dx, cy - 4, wood_dk if dx in (-1, 2) else wood, lit_min=0.65)
                glow = max(0.35, 1.0 - ch['open_t'] * 0.25)
                self.__add_emissive_px(cx, cy - 3, (255.0 * glow, 228.0 * glow, 92.0 * glow))
                self.__add_emissive_px(cx + 1, cy - 3, (255.0 * glow, 212.0 * glow, 72.0 * glow))
            else:
                # Closed rounded lid + shimmering golden clasp
                for dx in (-1, 0, 1, 2):
                    self.__set_albedo_px(cx + dx, cy - 3, gold if dx in (0, 1) else wood_dk, lit_min=0.55)
                shimmer = max(0.0, math.sin(now * 3.8 + ch['glint_phase'])) ** 3.0
                self.__add_emissive_px(cx, cy - 2, (210.0 * (0.35 + 0.65 * shimmer), 175.0 * (0.35 + 0.65 * shimmer), 42.0))
                self.__add_emissive_px(cx + 1, cy - 2, (210.0 * (0.35 + 0.65 * shimmer), 175.0 * (0.35 + 0.65 * shimmer), 42.0))

    def __render_enemies(self, cam_ix: int, now: float):
        for ent in self.__enemies:
            if not ent['alive']:
                continue
            ex = int(round(ent['wx'] - cam_ix))
            ey = int(round(ent['y']))
            if ex < -5 or ex > self.__w + 5:
                continue

            ek = ent['kind']
            col = ent['col']
            dark = _scale_rgb(col, 0.55)
            hi = (min(255.0, col[0] + 90.0), min(255.0, col[1] + 90.0), min(255.0, col[2] + 90.0))

            if self.__small:
                self.__add_emissive_px(ex, ey - 1, _scale_rgb(col, 0.85))
                self.__add_emissive_px(ex + 1, ey - 1, _scale_rgb(col, 0.65))
                self.__add_emissive_px(ex, ey - 2, hi)
                continue

            if ek == 'slime':
                # Bouncing emerald jelly slime with squash-and-stretch + bright eyes
                in_air = (ent['base_y'] - ent['y']) > 0.7
                if in_air:
                    # Stretched mid-hop dome
                    self.__set_albedo_px(ex, ey - 3, hi, lit_min=0.9)
                    self.__set_albedo_px(ex + 1, ey - 3, col, lit_min=0.85)
                    self.__set_albedo_px(ex - 1, ey - 2, col, lit_min=0.85)
                    self.__set_albedo_px(ex, ey - 2, dark, lit_min=0.8)
                    self.__set_albedo_px(ex + 1, ey - 2, dark, lit_min=0.8)
                    self.__set_albedo_px(ex + 2, ey - 2, col, lit_min=0.85)
                    for dx in (-1, 0, 1, 2):
                        self.__set_albedo_px(ex + dx, ey - 1, dark, lit_min=0.8)
                    self.__add_emissive_px(ex, ey - 2, (215.0, 255.0, 225.0))
                else:
                    # Squashed wide jelly base
                    for dx in (-1, 0, 1, 2):
                        self.__set_albedo_px(ex + dx, ey - 1, dark if dx in (-1, 2) else col, lit_min=0.88)
                    self.__set_albedo_px(ex, ey - 2, hi, lit_min=0.95)
                    self.__set_albedo_px(ex + 1, ey - 2, col, lit_min=0.90)
                    self.__add_emissive_px(ex, ey - 1, (220.0, 255.0, 225.0))
                    self.__add_emissive_px(ex - 1, ey - 2, _scale_rgb(col, 0.45))

            elif ek in ('wisp', 'wraith'):
                # Drifting luminous cyan ghost / spectral wraith with trailing wispy tail
                tail_dx = 1 if math.sin(now * 8.0 + ent['phase']) > 0 else 2
                self.__add_emissive_px(ex, ey - 3, hi)
                self.__add_emissive_px(ex + 1, ey - 3, col)
                self.__add_emissive_px(ex - 1, ey - 2, col)
                self.__add_emissive_px(ex, ey - 2, (235.0, 252.0, 255.0))   # Glowing spectral eye
                self.__add_emissive_px(ex + 1, ey - 2, col)
                self.__add_emissive_px(ex, ey - 1, _scale_rgb(col, 0.72))
                self.__add_emissive_px(ex + 1, ey - 1, _scale_rgb(col, 0.55))
                self.__add_emissive_px(ex + tail_dx, ey, _scale_rgb(col, 0.40))

            elif ek == 'imp':
                # Fiery horned magma imp with incandescent yellow-white eyes
                wing = -1 if int(now * 12.0 + ent['phase']) % 2 == 0 else 0
                self.__add_emissive_px(ex - 1, ey - 4, (255.0, 165.0, 48.0))  # Horns
                self.__add_emissive_px(ex + 1, ey - 4, (255.0, 165.0, 48.0))
                self.__add_emissive_px(ex, ey - 3, (255.0, 245.0, 158.0))     # Bright eyes
                self.__add_emissive_px(ex + 1, ey - 3, col)
                self.__add_emissive_px(ex - 1, ey - 2, col)
                self.__add_emissive_px(ex, ey - 2, (255.0, 152.0, 44.0))
                self.__add_emissive_px(ex + 1, ey - 2, col)
                self.__add_emissive_px(ex + 2, ey - 3 + wing, (215.0, 56.0, 28.0))  # Wing flap
                self.__add_emissive_px(ex, ey - 1, (220.0, 62.0, 24.0))

            else:  # 'tome' — hovering arcane library spellbook!
                flap = -1 if int(now * 9.0 + ent['phase']) % 2 == 0 else 0
                self.__add_emissive_px(ex - 1, ey - 2 + flap, (248.0, 236.0, 185.0))
                self.__add_emissive_px(ex + 2, ey - 2 + flap, (248.0, 236.0, 185.0))
                self.__add_emissive_px(ex, ey - 2, col)
                self.__add_emissive_px(ex + 1, ey - 2, col)
                self.__add_emissive_px(ex, ey - 1, (255.0, 218.0, 96.0))
                self.__add_emissive_px(ex + 1, ey - 1, (255.0, 218.0, 96.0))

    def __render_bats(self, cam_ix: int):
        for bat in self.__bats:
            bx = int(round(bat['wx'] - cam_ix))
            by = int(round(bat['y']))
            if bx < -3 or bx > self.__w + 3:
                continue
            wing_up = math.sin(bat['phase']) > 0.0
            body_col = (56.0, 44.0, 74.0)
            self.__set_albedo_px(bx, by, body_col, lit_min=0.55)
            # Tiny gleaming amber-red eye
            self.__add_emissive_px(bx, by, (145.0, 52.0, 62.0))
            wy = by - 1 if wing_up else by + 1
            self.__set_albedo_px(bx - 1, wy, body_col, lit_min=0.45)
            self.__set_albedo_px(bx + 1, wy, body_col, lit_min=0.45)

    def __render_slash_fx(self, cam_ix: int):
        """Render crisp sweeping silver-cyan pixel sword-slash crescent arc!"""
        sfx = self.__slash_fx
        if sfx is None:
            return
        u = sfx['age'] / sfx['dur']
        cx = sfx['wx'] - cam_ix - (0.8 if not self.__small else 0.4)
        cy = sfx['y']
        rx = 5.4 if not self.__small else 2.8
        ry = 4.6 if not self.__small else 2.4
        fade = math.sin(min(1.0, u) * math.pi)
        head_ang = -1.35 + u * 2.65
        steps = 15 if not self.__small else 8
        for i in range(steps):
            frac = i / float(max(1, steps - 1))
            ang = head_ang - frac * 1.65
            if ang < -1.45 or ang > 1.30:
                continue
            px = cx + math.cos(ang) * rx
            py = cy + math.sin(ang) * ry
            tail = (1.0 - frac) ** 1.25
            b = fade * tail
            if frac < 0.30:
                # Blazing pure silver-white blade leading edge
                ix = int(round(px))
                iy = int(round(py))
                if 0 <= ix < self.__w and 0 <= iy < self.__h:
                    self.__canvas[iy, ix, 0] = min(255.0, self.__canvas[iy, ix, 0] * 0.25 + 255.0 * b)
                    self.__canvas[iy, ix, 1] = min(255.0, self.__canvas[iy, ix, 1] * 0.25 + 255.0 * b)
                    self.__canvas[iy, ix, 2] = min(255.0, self.__canvas[iy, ix, 2] * 0.25 + 255.0 * b)
            col = (52.0 * b, 224.0 * b, 255.0 * b) if frac < 0.65 else (32.0 * b, 138.0 * b, 255.0 * b)
            self.__add_canvas_subpixel(px, py, col)
            if frac < 0.55 and not self.__small:
                inx = cx + math.cos(ang) * (rx - 1.2)
                iny = cy + math.sin(ang) * (ry - 1.0)
                self.__add_canvas_subpixel(inx, iny, (132.0 * b * 0.72, 238.0 * b * 0.72, 255.0 * b * 0.72))

    def __render_portal_vortex(self, cx: float, cy: float, now: float, alpha: float):
        """Render swirling concentric oval magic portal vortex (cyan/violet/gold)."""
        rx = 2.9 if not self.__small else 1.7
        ry = 4.6 if not self.__small else 2.6
        pa = self.__biome['portal_a']
        pb = self.__biome['portal_b']

        x0 = max(0, int(math.floor(cx - rx - 1)))
        x1 = min(self.__w - 1, int(math.ceil(cx + rx + 1)))
        y0 = max(0, int(math.floor(cy - ry - 1)))
        y1 = min(self.__h - 1, int(math.ceil(cy + ry + 1)))

        for py in range(y0, y1 + 1):
            dy = (py - cy) / ry
            for px in range(x0, x1 + 1):
                dx = (px - cx) / rx
                r = math.hypot(dx, dy)
                if r > 1.22:
                    continue
                ang = math.atan2(dy, dx)
                swirl = 0.5 + 0.5 * math.sin(ang * 3.0 - now * 7.5 + r * 5.2)
                if r < 0.34:
                    # Hot white-gold spinning singularity core
                    b = (1.0 - r / 0.42) * alpha
                    col = (255.0 * b, 246.0 * b, 212.0 * b)
                elif r <= 1.05:
                    # Swirling cyan-violet luminous vortex rings
                    ring = math.sin(r * math.pi) * (0.55 + 0.45 * swirl) * alpha
                    m = 0.5 + 0.5 * math.sin(ang * 2.0 + now * 5.0 - r * 4.0)
                    col = (
                        (pa[0] * m + pb[0] * (1.0 - m)) * ring,
                        (pa[1] * m + pb[1] * (1.0 - m)) * ring,
                        (pa[2] * m + pb[2] * (1.0 - m)) * ring,
                    )
                else:
                    # Outer soft arcane rim halo
                    rim = max(0.0, 1.0 - (r - 1.05) / 0.18) * 0.45 * alpha
                    col = (pb[0] * rim, pb[1] * rim, pb[2] * rim)
                self.__canvas[py, px, 0] += col[0]
                self.__canvas[py, px, 1] += col[1]
                self.__canvas[py, px, 2] += col[2]

    def __render_particles(self, cam_ix: int):
        for p in self.__particles:
            sx = p['wx'] - cam_ix
            sy = p['y']
            if sx < -2.0 or sx > self.__w + 2.0 or sy < -2.0 or sy > self.__h + 2.0:
                continue
            life_frac = 1.0 - p['age'] / p['life']
            b = min(1.0, life_frac * 1.45)
            c = p['col']
            if p.get('crisp'):
                # Razor-sharp gleaming gold coins & jewels that pop vividly on LEDs
                px = int(round(sx))
                py = int(round(sy))
                if 0 <= px < self.__w and 0 <= py < self.__h:
                    self.__canvas[py, px, 0] = min(255.0, self.__canvas[py, px, 0] * 0.25 + c[0] * b)
                    self.__canvas[py, px, 1] = min(255.0, self.__canvas[py, px, 1] * 0.25 + c[1] * b)
                    self.__canvas[py, px, 2] = min(255.0, self.__canvas[py, px, 2] * 0.25 + c[2] * b)
            else:
                self.__add_canvas_subpixel(sx, sy, (c[0] * b, c[1] * b, c[2] * b))

    def __render_motes(self, now: float):
        kind = self.__biome['kind']
        if kind == 'magma':
            base_c = self.__biome['accent']
        elif kind == 'crystal':
            base_c = self.__biome['accent']
        elif kind == 'library':
            base_c = (240.0, 224.0, 158.0)
        elif kind == 'sunken':
            base_c = (128.0, 226.0, 245.0)
        else:
            base_c = (218.0, 198.0, 146.0)

        for m in self.__motes:
            tw = 0.25 + 0.75 * max(0.0, math.sin(now * m['speed'] + m['phase']))
            b = 0.36 * tw
            self.__add_canvas_subpixel(m['x'], m['y'], (base_c[0] * b, base_c[1] * b, base_c[2] * b))

    def __render_portal_warp_overlay(self):
        """Swirling luminous cyan/violet/gold arcane vortex iris bridging biomes seamlessly."""
        u = max(0.0, min(1.0, self.__warp_t / max(1e-4, self.__warp_dur)))
        peak = math.sin(u * math.pi)  # 0 -> 1 at swap midpoint -> 0
        ox, oy = self.__warp_origin_x, self.__warp_origin_y
        dx = self.__gx - ox
        dy = self.__gy - oy
        max_r = math.hypot(max(ox, self.__w - ox), max(oy, self.__h - oy)) + 3.0
        dist = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)

        # Swirling arcane iris edge + rotating energy rays inside the warp!
        iris_r = max_r * (peak ** 0.85)
        ring = np.exp(-((dist - iris_r) / 2.6) ** 2)
        inside = np.clip((iris_r + 1.5 - dist) / 3.8, 0.0, 1.0) * (peak ** 1.25)

        swirl = 0.5 + 0.5 * np.sin(ang * 5.0 - self.__time * 14.0 + dist * 0.42)
        rays = np.clip(0.45 + 0.55 * np.sin(ang * 8.0 + self.__time * 10.0), 0.0, 1.0) ** 2.0
        core_glow = np.exp(-((dist / max(4.0, max_r * 0.22)) ** 2)) * peak

        pa = np.array(self.__biome['portal_a'], dtype=np.float64)
        pb = np.array(self.__biome['portal_b'], dtype=np.float64)
        white_gold = np.array([255.0, 246.0, 205.0], dtype=np.float64)

        # Rich violet-cyan swirling interior rather than flat gray wash
        vortex_rgb = (
            pb * (0.45 + 0.35 * (1.0 - swirl))[:, :, np.newaxis]
            + pa * (0.25 + 0.65 * swirl + 0.30 * rays)[:, :, np.newaxis]
        ) * 0.72 + white_gold * (core_glow * 0.85)[:, :, np.newaxis]

        wash = np.clip(inside * 0.94, 0.0, 0.96)[:, :, np.newaxis]
        self.__canvas[:] = self.__canvas * (1.0 - wash) + vortex_rgb * wash
        # Blazing cyan-white-gold iris shockwave ring!
        ring_rgb = pa * 0.45 + white_gold * 0.55
        self.__canvas += ring_rgb * (ring * peak * 1.25)[:, :, np.newaxis]

    @classmethod
    def get_id(cls) -> str:
        return 'micro_rogue'

    @classmethod
    def get_name(cls) -> str:
        return 'Micro Rogue'

    @classmethod
    def get_description(cls) -> str:
        return 'Torchlit pixel adventurer exploring endless dungeons'
