import math
import random

import numpy as np

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver


# Material IDs ordered by simulation pass for fast range-checks:
# 0..1: skipped in main physics pass
# 2..13: bottom-to-top pass (solids, granular, liquids, flora)
# 14..17: top-to-bottom pass (buoyant gases & flames)
MAT_EMPTY = 0
MAT_STONE = 1
MAT_OBSIDIAN = 2
MAT_SOIL = 3
MAT_ASH = 4
MAT_SAND = 5
MAT_SNOW = 6
MAT_ICE = 7
MAT_CRYSTAL = 8
MAT_WATER = 9
MAT_LAVA = 10
MAT_SEED = 11
MAT_PLANT = 12
MAT_FLOWER = 13
MAT_STEAM = 14
MAT_CLOUD = 15
MAT_FIRE = 16
MAT_EMBER = 17
_NUM_MATERIALS = 18

# Water `life` bit flags:
# bits 0..1: flow direction (1 = left, 2 = right)
# bit 2 (4): falling / cascading waterfall foam
_WATER_DIR_MASK = 3
_WATER_FOAM_BIT = 4

# Sky palette keyframes across normalized cycle phase [0.0, 1.0):
# (phase, top_rgb, mid_rgb, horizon_rgb, star_vis, sun_vis, moon_vis)
# Horizon is mapped to ~76% screen height so dawn/sunset glow shines right behind cliffs!
_SKY_KEYFRAMES: tuple[
    tuple[float, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float, float, float],
    ...,
] = (
    (0.00, (12.0, 26.0, 76.0), (34.0, 68.0, 128.0), (192.0, 118.0, 82.0), 0.10, 0.85, 0.00),   # Golden Alpine Dawn
    (0.18, (12.0, 48.0, 134.0), (28.0, 96.0, 166.0), (96.0, 152.0, 178.0), 0.00, 1.00, 0.00),  # Crisp Sunlit Day
    (0.42, (24.0, 18.0, 72.0), (94.0, 36.0, 86.0), (206.0, 86.0, 48.0), 0.20, 0.65, 0.10),     # Dramatic Amber Sunset
    (0.62, (4.0, 8.0, 24.0), (10.0, 20.0, 48.0), (22.0, 40.0, 74.0), 1.00, 0.00, 1.00),        # Deep Starry Night
    (0.84, (10.0, 14.0, 48.0), (42.0, 30.0, 86.0), (138.0, 66.0, 86.0), 0.45, 0.15, 0.45),     # Rose Pre-Dawn
    (1.00, (12.0, 26.0, 76.0), (34.0, 68.0, 128.0), (192.0, 118.0, 82.0), 0.10, 0.85, 0.00),   # Wrap to Dawn
)

# Jewel blossom hues indexed by flower `life & 3`
_FLOWER_COLORS = np.array(
    [
        [255.0, 218.0, 52.0],   # Sunburst gold
        [255.0, 76.0, 108.0],   # Hibiscus coral-crimson
        [244.0, 104.0, 250.0],  # Vivid orchid magenta
        [255.0, 244.0, 208.0],  # Warm blossom cream
    ],
    dtype=np.float32,
)


def _build_material_lut() -> np.ndarray:
    """Build (NUM_MATERIALS, 4, 3) float32 RGB base lookup table with per-grain micro-variation."""
    lut = np.zeros((_NUM_MATERIALS, 4, 3), dtype=np.float32)

    # STONE: cool granite / slate / warm mountain cliff tones
    lut[MAT_STONE] = [
        [72.0, 76.0, 90.0],
        [84.0, 86.0, 98.0],
        [62.0, 66.0, 80.0],
        [92.0, 90.0, 100.0],
    ]
    # OBSIDIAN: sleek dark volcanic indigo-glass (cooling glow added dynamically)
    lut[MAT_OBSIDIAN] = [
        [30.0, 22.0, 48.0],
        [40.0, 28.0, 62.0],
        [22.0, 18.0, 38.0],
        [48.0, 36.0, 72.0],
    ]
    # SOIL: rich dark loamy earth
    lut[MAT_SOIL] = [
        [94.0, 58.0, 32.0],
        [108.0, 68.0, 38.0],
        [78.0, 48.0, 26.0],
        [116.0, 74.0, 44.0],
    ]
    # ASH: warm charcoal-silver volcanic/wildfire ash
    lut[MAT_ASH] = [
        [124.0, 118.0, 126.0],
        [102.0, 98.0, 108.0],
        [138.0, 132.0, 138.0],
        [88.0, 86.0, 96.0],
    ]
    # SAND: warm golden / ochre / amber / sun-rose grains
    lut[MAT_SAND] = [
        [244.0, 196.0, 90.0],
        [230.0, 174.0, 74.0],
        [252.0, 214.0, 116.0],
        [222.0, 156.0, 82.0],
    ]
    # SNOW: crisp cool-white / pale frost-blue powder
    lut[MAT_SNOW] = [
        [238.0, 246.0, 255.0],
        [216.0, 234.0, 254.0],
        [250.0, 252.0, 255.0],
        [204.0, 226.0, 250.0],
    ]
    # ICE: luminous translucent glacier cyan-white
    lut[MAT_ICE] = [
        [130.0, 228.0, 255.0],
        [162.0, 240.0, 255.0],
        [104.0, 208.0, 246.0],
        [184.0, 246.0, 255.0],
    ]
    # CRYSTAL: electric cyan-aqua base (amethyst-magenta variants blended via `life`)
    lut[MAT_CRYSTAL] = [
        [62.0, 244.0, 255.0],
        [98.0, 252.0, 255.0],
        [40.0, 214.0, 246.0],
        [142.0, 255.0, 255.0],
    ]
    # WATER: vibrant azure / cerulean / aqua
    lut[MAT_WATER] = [
        [26.0, 148.0, 242.0],
        [36.0, 168.0, 250.0],
        [20.0, 132.0, 226.0],
        [44.0, 182.0, 254.0],
    ]
    # LAVA: incandescent molten magma (pulsing yellow-orange core + crimson crust)
    lut[MAT_LAVA] = [
        [255.0, 132.0, 18.0],
        [255.0, 178.0, 36.0],
        [236.0, 76.0, 14.0],
        [255.0, 206.0, 56.0],
    ]
    # SEED: bright golden-lime germinating pip
    lut[MAT_SEED] = [
        [188.0, 242.0, 74.0],
        [216.0, 246.0, 94.0],
        [164.0, 222.0, 64.0],
        [232.0, 238.0, 112.0],
    ]
    # PLANT: vibrant emerald / jade / forest leaf variations
    lut[MAT_PLANT] = [
        [36.0, 178.0, 66.0],
        [52.0, 204.0, 76.0],
        [26.0, 150.0, 56.0],
        [74.0, 218.0, 86.0],
    ]
    # FLOWER: overridden per-cell by _FLOWER_COLORS
    lut[MAT_FLOWER] = _FLOWER_COLORS
    # STEAM / CLOUD: base mist color (alpha-blended in renderer)
    lut[MAT_STEAM] = [
        [218.0, 230.0, 246.0],
        [232.0, 240.0, 250.0],
        [202.0, 216.0, 236.0],
        [242.0, 246.0, 254.0],
    ]
    lut[MAT_CLOUD] = [
        [228.0, 236.0, 248.0],
        [240.0, 244.0, 252.0],
        [208.0, 218.0, 236.0],
        [248.0, 250.0, 255.0],
    ]
    # FIRE / EMBER: dynamic temperature color applied in renderer
    lut[MAT_FIRE] = [
        [255.0, 168.0, 28.0],
        [255.0, 212.0, 54.0],
        [242.0, 96.0, 18.0],
        [255.0, 238.0, 112.0],
    ]
    lut[MAT_EMBER] = [
        [255.0, 212.0, 76.0],
        [255.0, 152.0, 36.0],
        [255.0, 236.0, 128.0],
        [255.0, 118.0, 24.0],
    ]
    return lut


_MATERIAL_LUT = _build_material_lut()


class SandWorld(Screensaver):
    """
    Sand World — a living 64x32 falling-sand cellular physics terrarium.

    Inspired by Noita and classic falling-sand worlds, every pixel is a physical
    material with per-grain color variation, authentic interactions, and luminous
    glow against an evolving dawn-to-starry-night sky:
    - Hydrologic cycle: alpine waterfalls -> shimmering terraced pools -> rising
      steam -> cohesive drifting clouds -> falling rain -> lush blooming plants & flowers
    - Sand cascades piling at realistic angles of repose & drifting underwater
    - Summer lightning strikes igniting dramatic canopy wildfires with glowing
      embers, quenched by storm rain into fertilizing ash and richer rebirth
    - Volcanic fissures pouring molten lava down basalt steps into the lake, boiling
      up billowing steam plumes and forging glowing violet-cooling obsidian terraces
    - Winter snowfall & delicate lake frost that gently thaws back into meltwater
    - Faceted glowing cyan & amethyst crystal spires sprouting along rock ledges
    - Periodic tectonic shifts reshaping the world into fresh terraced landscapes
    """

    _EPOCH_ORDER: tuple[str, ...] = (
        'bloom',
        'sandstorm',
        'wildfire',
        'volcano',
        'winter',
        'crystal',
    )

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__dt = 0.033
        self.__event_rate = 1.0
        self.__time = 0.0
        self.__tick_num = 0

    def _setup(self):
        w, h = self._width, self._height
        self.__w = w
        self.__h = h
        self.__size = w * h

        cfg_tick_sleep = Config.get('screensavers.configs.sand_world.tick_sleep', 0.033)
        tick_sleep = self.get_tick_sleep()
        if tick_sleep and tick_sleep > 0:
            dt_val = float(tick_sleep)
        elif cfg_tick_sleep is not None and float(cfg_tick_sleep) > 0:
            dt_val = float(cfg_tick_sleep)
        else:
            dt_val = 0.033
        self.__dt = max(0.005, min(0.1, dt_val))

        raw_rate = Config.get('screensavers.configs.sand_world.event_rate', 1.0)
        self.__event_rate = max(0.1, float(raw_rate) if raw_rate is not None else 1.0)

        self.__time = 0.0
        self.__tick_num = 0
        self.__sky_cycle_duration = 104.0
        self.__sky_phase = 0.02  # Start in warm Golden Alpine Dawn -> bright Sunlit Day

        # Zero-copy bytearray cellular buffers + NumPy views for blazing-fast rendering
        self.__mat = bytearray(self.__size)
        self.__var = bytearray(self.__size)
        self.__life = bytearray(self.__size)
        self.__updated = bytearray(self.__size)
        self.__zero_bytes = bytes(self.__size)
        self.__stamp = 1

        self.__mat_view = np.frombuffer(self.__mat, dtype=np.uint8).reshape((h, w))
        self.__var_view = np.frombuffer(self.__var, dtype=np.uint8).reshape((h, w))
        self.__life_view = np.frombuffer(self.__life, dtype=np.uint8).reshape((h, w))

        # Reusable float32 render & glow buffers (always mutated in-place!)
        self.__canvas = np.zeros((h, w, 3), dtype=np.float32)
        self.__glow = np.zeros((h, w, 3), dtype=np.float32)
        self.__sky_rows = np.zeros((h, 3), dtype=np.float32)
        # Map horizon gradient to ~76% of height so warm dawn/sunset glows cleanly behind cliffs!
        horizon_row = max(1.0, float(h - 1) * 0.76)
        self.__y_frac = np.clip(np.arange(h, dtype=np.float32) / horizon_row, 0.0, 1.0)
        self.__gy, self.__gx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Precomputed sedimentary stone strata shading (subtle tactile rock texture)
        strata = 0.90 + 0.14 * np.sin(self.__gy * 0.95 + np.sin(self.__gx * 0.22) * 1.1)
        self.__strata_shade = strata[:, :, np.newaxis].astype(np.float32)

        # Carefully calibrated ecological capacity budgets (prevents basin flooding or mud!)
        self.__cloud_ceiling = max(2, min(5, int(round(h * 0.15))))
        self.__lake_crest_y = max(4, int(round(h * 0.69)))  # ~y=22 on H=32 (keeps garden dry!)
        self.__target_water = max(26, int(round(self.__size * 0.068)))   # ~140 on 64x32
        self.__max_water = max(38, int(round(self.__size * 0.088)))      # ~180 on 64x32
        self.__max_clouds = max(12, int(round(self.__size * 0.032)))     # ~65 on 64x32
        self.__max_crystals = max(18, int(round(self.__size * 0.030)))   # ~60 on 64x32
        self.__max_sand = max(30, int(round(self.__size * 0.075)))       # ~154 on 64x32
        self.__max_snow = max(22, int(round(self.__size * 0.055)))       # ~112 on 64x32

        # Ambient background starfield (only drawn on MAT_EMPTY sky pixels at night)
        self.__stars: list[tuple[int, int, float, float, float, tuple[float, float, float]]] = []
        n_stars = max(10, int(w * h / 68))
        for _ in range(n_stars):
            sx = random.randint(0, w - 1)
            sy = random.randint(0, max(1, int(h * 0.66)))
            tint = random.choice([
                (230.0, 240.0, 255.0),
                (255.0, 242.0, 214.0),
                (192.0, 224.0, 255.0),
                (255.0, 218.0, 232.0),
            ])
            self.__stars.append((
                sx,
                sy,
                random.uniform(0.32, 0.88),
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(1.3, 3.2),
                tint,
            ))

        # Geological layout & Nature Director state
        self.__layout_index = 0
        self.__epoch_cursor = 0
        self.__epoch_queue: list[str] = list(self._EPOCH_ORDER)
        self.__epoch = 'bloom'
        self.__epoch_elapsed = 0.0
        self.__epoch_duration = 13.0 / self.__event_rate
        self.__world_age = 0.0
        self.__tectonic_period = 92.0
        self.__tectonic_timer = 0.0
        self.__tectonic_phase = 0  # 0=normal, 1=eroding out, 2=settling in

        # Dynamic feature coordinates populated by landscape builder
        self.__spring_sources: list[tuple[int, int]] = []
        self.__lava_vents: list[tuple[int, int]] = []
        self.__sand_nozzle_x = float(w) * 0.5
        self.__sand_nozzle_vx = 6.0 * (w / 64.0)

        # Storm / Lightning / Wildfire choreography state
        self.__storm_darkness = 0.0
        self.__lightning_alpha = 0.0
        self.__lightning_pts: list[tuple[int, int]] = []
        self.__lightning_strikes_left = 0
        self.__next_lightning_t = 0.0
        self.__wildfire_rain_started = False

        # Volcanic / Crystal choreography state
        self.__lava_budget = 0
        self.__crystal_phase = 0

        # Cached material counts updated once per tick
        self.__counts = [0] * _NUM_MATERIALS

        # Build the iconic initial landscape (Layout 0: Emerald Waterfall & Volcanic Cove)
        self.__build_landscape(0)
        for _ in range(18):
            self.__step_physics()

    # ------------------------------------------------------------------
    # SCULPTED PROCEDURAL LANDSCAPES (4 DISTINCT GEOLOGICAL BIOMES)
    # ------------------------------------------------------------------

    def __set_cell(self, x: int, y: int, mat: int, life: int = 0, var: int | None = None):
        if 0 <= x < self.__w and 0 <= y < self.__h:
            idx = y * self.__w + x
            self.__mat[idx] = mat
            self.__life[idx] = life & 255
            self.__var[idx] = random.randint(0, 3) if var is None else (var & 3)

    def __fill_column_stone(self, x: int, y_top: int, y_bot: int | None = None):
        h = self.__h
        end_y = h if y_bot is None else min(h, y_bot)
        start_y = max(0, y_top)
        for y in range(start_y, end_y):
            self.__set_cell(x, y, MAT_STONE)

    def __spawn_cloud_puff(self, cx: int, cy: int, span: int, moisture: int):
        """Place a cohesive sculpted pixel-art cloud puff (rounded dome + flat belly)."""
        w = self.__w
        mat = self.__mat
        half = max(1, span // 2)
        for dx in range(-half, half + 1):
            nx = (cx + dx) % w
            if 0 <= cy < self.__h and mat[cy * w + nx] == MAT_EMPTY:
                self.__set_cell(nx, cy, MAT_CLOUD, life=moisture)
            if cy > 0 and abs(dx) < half and mat[(cy - 1) * w + nx] == MAT_EMPTY:
                if abs(dx) <= max(0, half - 1):
                    self.__set_cell(nx, cy - 1, MAT_CLOUD, life=max(20, moisture - 10))

    def __seed_lush_flora(self, x_start: int, x_end: int, density: float = 0.60, tall_scale: float = 1.0):
        """Grow pre-sculpted organic pixel trees, vines, and jewel blossoms atop soil surfaces."""
        w, h = self.__w, self.__h
        mat = self.__mat
        x = max(1, x_start)
        last_x = min(w - 2, x_end)
        while x <= last_x:
            ground_y = -1
            for y in range(self.__cloud_ceiling + 2, h - 1):
                m = mat[y * w + x]
                if m in (MAT_SOIL, MAT_SAND, MAT_STONE):
                    ground_y = y
                    break
            if ground_y > self.__cloud_ceiling + 3 and mat[ground_y * w + x] == MAT_SOIL:
                if random.random() < density:
                    max_stem = max(2, int(round((h * 0.19 + random.uniform(0.0, h * 0.11)) * tall_scale)))
                    cx = x
                    cy = ground_y - 1
                    for step in range(max_stem):
                        if cy <= self.__cloud_ceiling + 1:
                            break
                        if mat[cy * w + cx] != MAT_EMPTY:
                            break
                        energy = max(1, (max_stem - step) * 2)
                        self.__set_cell(cx, cy, MAT_PLANT, life=energy)
                        if step >= 1:
                            for dx in (-1, 1):
                                nx = cx + dx
                                if 1 <= nx < w - 1 and mat[cy * w + nx] == MAT_EMPTY and random.random() < 0.56:
                                    self.__set_cell(nx, cy, MAT_PLANT, life=max(1, energy - 2))
                                    if step >= max_stem - 2 and random.random() < 0.48 and cy - 1 > self.__cloud_ceiling:
                                        if mat[(cy - 1) * w + nx] == MAT_EMPTY:
                                            self.__set_cell(nx, cy - 1, MAT_FLOWER, life=random.randint(0, 3))
                        if step >= 1 and random.random() < 0.35:
                            nx = cx + random.choice((-1, 1))
                            if 1 <= nx < w - 1 and mat[(cy - 1) * w + nx] == MAT_EMPTY:
                                cx = nx
                        cy -= 1
                    # Bright jewel blossom on crown (varied hues across adjacent trees)
                    if cy > self.__cloud_ceiling and mat[cy * w + cx] == MAT_EMPTY and random.random() < 0.85:
                        self.__set_cell(cx, cy, MAT_FLOWER, life=(cx + random.randint(0, 2)) & 3)
                    x += 2 if w >= 48 else 1
                    continue
            x += 1

    def __build_landscape(self, layout_idx: int):
        """Construct one of four handcrafted, scale-invariant geological terrarium layouts."""
        w, h = self.__w, self.__h
        self.__mat[:] = self.__zero_bytes
        self.__var[:] = self.__zero_bytes
        self.__life[:] = self.__zero_bytes
        self.__updated[:] = self.__zero_bytes

        self.__layout_index = layout_idx % 4
        self.__spring_sources = []
        self.__lava_vents = []
        self.__lightning_alpha = 0.0
        self.__lightning_pts = []
        self.__storm_darkness = 0.0

        sx = w / 64.0
        sy = h / 32.0

        def px(v: float) -> int:
            return max(0, min(w - 1, int(round(v * sx))))

        def py(v: float) -> int:
            return max(0, min(h - 1, int(round(v * sy))))

        layout = self.__layout_index

        if layout == 0:
            # --- LAYOUT 0: EMERALD WATERFALL & VOLCANIC COVE ---
            # Left (x=0..15): Lush elevated terraced forest meadow (stays HIGH & DRY!)
            # Left-mid (x=15..22): Alpine spring crag spilling a sparkling 11px waterfall!
            # Center (x=22..46): Wide crystal turquoise lake with warm golden sand shoal
            # Right (x=46..63): Stepped basalt volcanic cliff sloping DIRECTLY into the lake!
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                if nx < 0.23:
                    # Lush sunlit garden terrace rising gently toward left edge
                    t = nx / 0.23
                    soil_top = py(18.5 + t * 2.5 - 1.2 * math.sin(t * math.pi))
                    rock_top = min(h - 1, soil_top + max(2, int(round(2.8 * sy))))
                    self.__fill_column_stone(x, rock_top)
                    for y in range(soil_top, rock_top):
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                elif nx < 0.35:
                    # Sculpted alpine spring crag with small pool & waterfall lip at nx ~ 0.33
                    t = (nx - 0.23) / 0.12
                    if 0.22 <= t <= 0.72:
                        # Recessed alpine spring basin
                        top = py(14.0)
                    elif t < 0.22:
                        top = py(12.0)
                    elif t < 0.86:
                        # Waterfall spillway lip
                        top = py(13.0)
                    else:
                        top = py(16.0 + (t - 0.86) * 80.0)
                    self.__fill_column_stone(x, min(h - 1, top))
                elif nx < 0.72:
                    # Wide central turquoise lake basin
                    t = (nx - 0.35) / 0.37
                    bed = py(28.5 + 1.1 * math.sin(t * math.pi))
                    self.__fill_column_stone(x, min(h - 1, bed))
                else:
                    # Stepped volcanic basalt cliff rising cleanly out of the lake's eastern shore
                    t = (nx - 0.72) / 0.28
                    # Natural basalt steps so molten lava cascades visibly down ledges into the lake!
                    raw_y = 26.5 - 15.5 * (t ** 0.82)
                    stepped_y = round(raw_y / 2.2) * 2.2
                    self.__fill_column_stone(x, min(h - 1, py(stepped_y)))

            # Tiny rocky splash-ledge halfway down the waterfall for dynamic foaming bounce
            ledge_y = py(18.5)
            for x in range(px(23), px(25)):
                self.__set_cell(x, ledge_y, MAT_STONE)

            # Upper spring basin water + active sparkling waterfall + central turquoise lake
            for x in range(px(16), px(21)):
                for y in range(py(12), py(14)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=2)
            for y in range(py(13), py(24)):
                wf_x = px(22) + (1 if y >= ledge_y else 0)
                if 0 <= wf_x < w and self.__mat[y * w + wf_x] == MAT_EMPTY:
                    self.__set_cell(wf_x, y, MAT_WATER, life=2 | _WATER_FOAM_BIT)
            for x in range(px(22), px(47)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=random.choice((1, 2)))

            # Warm golden sand shoal & sunny cove beach along left-center lake bed
            for x in range(px(24), px(34)):
                sand_top = py(26.2 + abs(x - px(29)) * 0.28)
                for y in range(sand_top, py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)

            # Cozy secondary soil pocket on a low basalt ledge on right shore (ignites during volcano!)
            for x in range(px(45), px(50)):
                for y in range(py(21), py(26)):
                    if self.__mat[y * w + x] == MAT_STONE and y > 0 and self.__mat[(y - 1) * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        break

            # Lush branching emerald forest & jewel flowers on left terrace + right accent tree
            self.__seed_lush_flora(px(1), px(14), density=0.78, tall_scale=1.08)
            self.__seed_lush_flora(px(45), px(50), density=0.55, tall_scale=0.65)

            self.__spring_sources = [(px(18), py(11))]
            self.__lava_vents = [(px(58), py(11)), (px(55), py(13))]

        elif layout == 1:
            # --- LAYOUT 1: TWIN CANYON ARCH ---
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                if 0.22 <= nx <= 0.78:
                    bed = py(28.5 + 1.0 * math.sin((nx - 0.22) / 0.56 * math.pi))
                    self.__fill_column_stone(x, min(h - 1, bed))
                elif nx < 0.22:
                    cliff = py(11.0 + (nx / 0.22) ** 1.4 * 7.0)
                    self.__fill_column_stone(x, cliff)
                else:
                    cliff = py(11.0 + ((1.0 - nx) / 0.22) ** 1.4 * 7.0)
                    self.__fill_column_stone(x, cliff)

            arch_l, arch_r = px(15), px(49)
            for x in range(arch_l, arch_r + 1):
                t = (x - arch_l) / max(1.0, float(arch_r - arch_l))
                arch_top = py(18.0 - 2.6 * math.sin(t * math.pi))
                thickness = max(2, int(round((2.6 - 0.6 * math.sin(t * math.pi)) * sy)))
                for y in range(arch_top, min(h - 2, arch_top + thickness)):
                    self.__set_cell(x, y, MAT_STONE)
                if 0.18 <= t <= 0.82 and arch_top - 1 >= 0:
                    self.__set_cell(x, arch_top, MAT_SOIL, life=1)
                    if sy >= 0.8 and arch_top - 1 >= 0:
                        self.__set_cell(x, arch_top - 1, MAT_SOIL, life=1)

            for x in range(px(14), px(50)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=random.choice((1, 2)))

            for x in range(px(27), px(37)):
                for y in range(py(26), py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)

            self.__seed_lush_flora(px(20), px(44), density=0.68, tall_scale=0.95)
            self.__spring_sources = [(px(11), py(11)), (px(52), py(11))]
            self.__lava_vents = [(px(55), py(10)), (px(8), py(10))]

        elif layout == 2:
            # --- LAYOUT 2: VOLCANIC CALDERA ISLAND ---
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                dist_c = abs(nx - 0.5)
                if dist_c < 0.08:
                    top = py(16.0)
                elif dist_c < 0.24:
                    t = (dist_c - 0.08) / 0.16
                    top = py(13.0 + t * 14.5)
                elif dist_c < 0.44:
                    top = py(28.5)
                else:
                    t = (dist_c - 0.44) / 0.06
                    top = py(27.0 - t * 6.0)
                self.__fill_column_stone(x, min(h - 1, top))

            for x in range(px(20), px(27)):
                for y in range(py(18), py(26)):
                    if self.__mat[y * w + x] == MAT_STONE and y > 0 and self.__mat[(y - 1) * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        self.__set_cell(x, max(0, y - 1), MAT_SOIL, life=1)
                        break
            for x in range(px(37), px(44)):
                for y in range(py(18), py(26)):
                    if self.__mat[y * w + x] == MAT_STONE and y > 0 and self.__mat[(y - 1) * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        self.__set_cell(x, max(0, y - 1), MAT_SOIL, life=1)
                        break

            for x in range(px(3), px(20)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=2)
            for x in range(px(44), px(61)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)
            for x in range(px(28), px(36)):
                for y in range(py(13), py(16)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)

            for x in range(px(16), px(22)):
                for y in range(py(26), py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)
            for x in range(px(42), px(48)):
                for y in range(py(26), py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)

            self.__seed_lush_flora(px(19), px(27), density=0.72, tall_scale=0.95)
            self.__seed_lush_flora(px(37), px(45), density=0.72, tall_scale=0.95)
            self.__spring_sources = [(px(31), py(11))]
            self.__lava_vents = [(px(31), py(12)), (px(33), py(12))]

        else:
            # --- LAYOUT 3: TERRACED HANGING GARDENS ---
            for x in range(w):
                nx = x / max(1.0, float(w - 1))
                if nx > 0.76:
                    top = py(13.0 if nx < 0.90 else 9.5)
                elif nx > 0.45:
                    top = py(20.5 if nx < 0.64 else 18.5)
                elif nx > 0.14:
                    top = py(28.5)
                else:
                    t = (0.14 - nx) / 0.14
                    top = py(24.0 - t * 6.5)
                self.__fill_column_stone(x, min(h - 1, top))

            for x in range(px(1), px(10)):
                for y in range(py(16), py(24)):
                    if self.__mat[y * w + x] == MAT_STONE:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        if y > 0:
                            self.__set_cell(x, y - 1, MAT_SOIL, life=1)
                        break
            for x in range(px(38), px(48)):
                for y in range(py(17), py(21)):
                    if self.__mat[y * w + x] == MAT_STONE:
                        self.__set_cell(x, y, MAT_SOIL, life=1)
                        if y > 0:
                            self.__set_cell(x, y - 1, MAT_SOIL, life=1)
                        break

            for x in range(px(49), px(58)):
                for y in range(py(10), py(13)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)
            for x in range(px(30), px(40)):
                for y in range(py(18), py(21)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)
            for x in range(px(10), px(30)):
                for y in range(py(24), py(29)):
                    if self.__mat[y * w + x] == MAT_EMPTY:
                        self.__set_cell(x, y, MAT_WATER, life=1)

            for x in range(px(23), px(31)):
                for y in range(py(26), py(29)):
                    if self.__mat[y * w + x] in (MAT_EMPTY, MAT_WATER):
                        self.__set_cell(x, y, MAT_SAND)

            self.__seed_lush_flora(px(1), px(10), density=0.72, tall_scale=0.90)
            self.__seed_lush_flora(px(38), px(48), density=0.68, tall_scale=0.85)
            self.__spring_sources = [(px(55), py(9))]
            self.__lava_vents = [(px(60), py(8)), (px(58), py(9))]

        # Sculpt 2-3 cohesive fluffy pixel clouds gliding across the upper sky
        num_puffs = 3 if w >= 48 else 2
        for i in range(num_puffs):
            cx = int(w * (0.16 + i * 0.34)) + random.randint(-2, 2)
            cy = max(1, min(self.__cloud_ceiling - 1, random.randint(1, max(2, self.__cloud_ceiling - 1))))
            span = random.randint(5, 8) if w >= 48 else random.randint(3, 4)
            self.__spawn_cloud_puff(cx, cy, span, moisture=random.randint(55, 85))

    # ------------------------------------------------------------------
    # NATURE DIRECTOR (SELF-SUSTAINING ELEMENTAL CHOREOGRAPHY)
    # ------------------------------------------------------------------

    def __pick_next_epoch(self):
        """Advance cleanly to the next elemental story; shuffle after the first complete tour."""
        self.__epoch_cursor += 1
        if self.__epoch_cursor >= len(self.__epoch_queue):
            next_cycle = list(self._EPOCH_ORDER)
            random.shuffle(next_cycle)
            if next_cycle[0] == self.__epoch:
                next_cycle.append(next_cycle.pop(0))
            self.__epoch_queue = next_cycle
            self.__epoch_cursor = 0

        self.__epoch = self.__epoch_queue[self.__epoch_cursor]
        self.__epoch_elapsed = 0.0
        self.__wildfire_rain_started = False

        durations = {
            'bloom': 13.0,
            'sandstorm': 12.0,
            'wildfire': 14.5,
            'volcano': 15.5,
            'winter': 13.5,
            'crystal': 14.5,
        }
        self.__epoch_duration = durations.get(self.__epoch, 14.0) / self.__event_rate

        w = self.__w
        if self.__epoch == 'sandstorm':
            self.__sand_nozzle_x = random.uniform(w * 0.30, w * 0.72)
            self.__sand_nozzle_vx = random.choice((-1.0, 1.0)) * random.uniform(5.0, 8.0) * (w / 64.0)
        elif self.__epoch == 'wildfire':
            self.__lightning_strikes_left = 3
            self.__next_lightning_t = 1.4 / self.__event_rate
            # Ensure abundant dry lush foliage ready to blaze dramatically!
            if self.__counts[MAT_PLANT] < max(18, self.__size // 50):
                self.__seed_lush_flora(1, w - 2, density=0.68, tall_scale=1.0)
        elif self.__epoch == 'volcano':
            # Sculptural lava eruption that cascades into the lake -> obsidian terraces + billowing steam!
            self.__lava_budget = max(26, int(round(self.__size * 0.036)))
        elif self.__epoch == 'crystal':
            self.__crystal_phase = random.randint(0, 1)

    def __trigger_lightning_strike(self):
        """Generate a jagged lightning bolt from storm clouds straight into a lush treetop."""
        w, h = self.__w, self.__h
        mat = self.__mat

        # Find prime target: topmost dry PLANT or FLOWER pixel
        targets: list[tuple[int, int]] = []
        for x in range(1, w - 1):
            for y in range(self.__cloud_ceiling + 1, h - 2):
                m = mat[y * w + x]
                if m == MAT_PLANT or m == MAT_FLOWER:
                    targets.append((x, y))
                    break
        if targets:
            tx, ty = random.choice(targets)
        else:
            tx = random.randint(max(2, w // 4), min(w - 3, (3 * w) // 4))
            ty = max(self.__cloud_ceiling + 2, int(h * 0.65))
            for y in range(self.__cloud_ceiling + 1, h - 2):
                if mat[y * w + tx] != MAT_EMPTY:
                    ty = y
                    break

        pts: list[tuple[int, int]] = []
        bx = max(1, min(w - 2, tx + random.randint(-4, 4)))
        for by in range(0, ty + 1):
            frac = by / max(1.0, float(ty))
            desired = int(round(bx * (1.0 - frac) + tx * frac))
            if by < ty - 1:
                desired += random.randint(-1, 1)
            desired = max(0, min(w - 1, desired))
            pts.append((desired, by))
            if by > 0 and abs(desired - pts[-2][0]) > 1:
                mid_x = (desired + pts[-2][0]) // 2
                pts.insert(-1, (mid_x, by))
        self.__lightning_pts = pts
        self.__lightning_alpha = 1.0

        # Ignite a vibrant crown fire + burst of rising golden embers!
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = tx + dx, ty + dy
                if 0 <= nx < w and 0 <= ny < h:
                    idx = ny * w + nx
                    m = mat[idx]
                    if m in (MAT_PLANT, MAT_FLOWER, MAT_SEED):
                        self.__set_cell(nx, ny, MAT_FIRE, life=random.randint(22, 34))
                    elif m == MAT_EMPTY and abs(dx) <= 1 and dy <= 0:
                        if random.random() < 0.65:
                            self.__set_cell(nx, ny, MAT_FIRE, life=random.randint(16, 26))
                        else:
                            self.__set_cell(nx, ny, MAT_EMBER, life=random.randint(20, 34))

    def __update_director(self):
        """Guide natural elemental stories so the world evolves continuously and never stagnates."""
        dt = self.__dt
        w, h = self.__w, self.__h
        mat = self.__mat
        tick = self.__tick_num

        # Smooth tectonic world transition (dissolve old -> reveal fresh geological biome)
        if self.__tectonic_phase > 0:
            self.__tectonic_timer += dt
            if self.__tectonic_phase == 1:
                erode_count = max(20, self.__size // 20)
                for _ in range(erode_count):
                    rx = random.randint(0, w - 1)
                    ry = random.randint(0, h - 1)
                    idx = ry * w + rx
                    m = mat[idx]
                    if m in (MAT_STONE, MAT_OBSIDIAN, MAT_SOIL, MAT_ICE, MAT_CRYSTAL):
                        if random.random() < 0.62:
                            self.__set_cell(rx, ry, MAT_SAND)
                        else:
                            self.__set_cell(rx, ry, MAT_EMPTY)
                    elif m in (MAT_PLANT, MAT_FLOWER, MAT_LAVA):
                        self.__set_cell(rx, ry, MAT_EMBER, life=random.randint(8, 16))
                base_row = (h - 1) * w
                for x in range(w):
                    if mat[base_row + x] != MAT_EMPTY:
                        mat[base_row + x] = MAT_EMPTY
                if self.__tectonic_timer >= 1.35:
                    self.__build_landscape(self.__layout_index + 1)
                    for _ in range(16):
                        self.__step_physics()
                    self.__tectonic_phase = 2
                    self.__tectonic_timer = 0.0
            else:
                if self.__tectonic_timer >= 0.85:
                    self.__tectonic_phase = 0
                    self.__tectonic_timer = 0.0
                    self.__world_age = 0.0
                    self.__epoch = 'bloom'
                    self.__epoch_elapsed = 0.0
                    self.__epoch_duration = 13.0 / self.__event_rate
            return

        self.__world_age += dt * self.__event_rate
        self.__epoch_elapsed += dt

        if self.__lightning_alpha > 0.0:
            self.__lightning_alpha = max(0.0, self.__lightning_alpha - dt * 2.2)

        if self.__world_age >= self.__tectonic_period:
            self.__tectonic_phase = 1
            self.__tectonic_timer = 0.0
            return

        if self.__epoch_elapsed >= self.__epoch_duration:
            self.__pick_next_epoch()

        # --- ALWAYS-ON ALPINE SPRING WATERFALL FEED ---
        # Feeds a lively, continuous sparkling waterfall while evaporation keeps the lake steady!
        water_cnt = self.__counts[MAT_WATER]
        spring_interval = 1 if self.__epoch in ('bloom', 'volcano', 'crystal') else 2
        if water_cnt < self.__max_water + 12 and (tick % spring_interval == 0):
            for sx, sy in self.__spring_sources:
                for ox in (0, 1, -1):
                    nx = sx + ox
                    if 0 <= nx < w and mat[sy * w + nx] == MAT_EMPTY:
                        self.__set_cell(nx, sy, MAT_WATER, life=2 | _WATER_FOAM_BIT)
                        break

        ep = self.__epoch
        prog = self.__epoch_elapsed / max(0.1, self.__epoch_duration)

        target_storm = 0.56 if (ep == 'wildfire' and prog < 0.86) else (0.18 if ep == 'winter' else 0.0)
        self.__storm_darkness += (target_storm - self.__storm_darkness) * min(1.0, dt * 1.5)

        if ep == 'bloom':
            # Occasional fresh cohesive cloud puff + drifting seeds -> vibrant blooms
            if self.__counts[MAT_CLOUD] < self.__max_clouds and (tick % 45 == 0):
                cx = random.randint(4, max(4, w - 5))
                cy = random.randint(1, max(1, self.__cloud_ceiling - 1))
                self.__spawn_cloud_puff(cx, cy, random.randint(4, 7) if w >= 48 else 3, random.randint(55, 90))
            if self.__counts[MAT_SEED] < 5 and random.random() < 0.08:
                sx = random.randint(1, w - 2)
                if mat[sx] == MAT_EMPTY:
                    self.__set_cell(sx, 0, MAT_SEED, life=12)

        elif ep == 'sandstorm':
            # Sculptural golden sand streams cascading onto cliffs & slopes + sunlit rain!
            self.__sand_nozzle_x += self.__sand_nozzle_vx * dt
            if self.__sand_nozzle_x < w * 0.24:
                self.__sand_nozzle_x = w * 0.24
                self.__sand_nozzle_vx = abs(self.__sand_nozzle_vx)
            elif self.__sand_nozzle_x > w * 0.84:
                self.__sand_nozzle_x = w * 0.84
                self.__sand_nozzle_vx = -abs(self.__sand_nozzle_vx)

            if prog < 0.78 and self.__counts[MAT_SAND] < self.__max_sand:
                nx = int(round(self.__sand_nozzle_x))
                for dx in (0, 1):
                    px = nx + dx
                    if 0 <= px < w and mat[px] == MAT_EMPTY and random.random() < 0.55:
                        self.__set_cell(px, 0, MAT_SAND)
            # Accompanying rain shower from cohesive cloud bank
            if self.__counts[MAT_CLOUD] < self.__max_clouds and (tick % 32 == 0):
                cx = random.randint(4, max(4, w - 5))
                self.__spawn_cloud_puff(cx, max(1, self.__cloud_ceiling - 1), 6 if w >= 48 else 3, 95)
            if prog > 0.25 and water_cnt < self.__max_water and random.random() < 0.24:
                rx = random.randint(2, w - 3)
                ry = min(h - 2, self.__cloud_ceiling)
                if mat[ry * w + rx] == MAT_EMPTY:
                    self.__set_cell(rx, ry, MAT_WATER, life=random.choice((1, 2)) | _WATER_FOAM_BIT)

        elif ep == 'wildfire':
            # Gather dramatic storm cloud puffs -> strike dry treetops with lightning -> blazing wildfire -> rain!
            if self.__counts[MAT_CLOUD] < int(self.__max_clouds * 1.25) and (tick % 20 == 0):
                cx = random.randint(3, max(3, w - 4))
                self.__spawn_cloud_puff(cx, max(1, self.__cloud_ceiling - 1), 7 if w >= 48 else 3, 115)

            if self.__lightning_strikes_left > 0:
                self.__next_lightning_t -= dt
                if self.__next_lightning_t <= 0.0:
                    self.__trigger_lightning_strike()
                    self.__lightning_strikes_left -= 1
                    self.__next_lightning_t = random.uniform(2.2, 3.2) / self.__event_rate

            # Cleansing rainstorm sweeps in during final third to douse fire & spark lush ash rebirth
            if prog > 0.68:
                self.__wildfire_rain_started = True
                if water_cnt < self.__max_water:
                    drops = 2 if w >= 48 else 1
                    for _ in range(drops):
                        if random.random() < 0.50:
                            rx = random.randint(1, w - 2)
                            ry = min(h - 2, self.__cloud_ceiling)
                            if mat[ry * w + rx] == MAT_EMPTY:
                                self.__set_cell(rx, ry, MAT_WATER, life=random.choice((1, 2)) | _WATER_FOAM_BIT)
                if prog > 0.80 and random.random() < 0.16:
                    sx = random.randint(1, w - 2)
                    if mat[sx] == MAT_EMPTY:
                        self.__set_cell(sx, 0, MAT_SEED, life=14)

        elif ep == 'volcano':
            # Volcanic fissure erupts steady river of glowing molten lava down the basalt steps into the lake!
            if self.__lava_budget > 0 and prog < 0.72 and (tick % 2 == 0):
                vx, vy = self.__lava_vents[0] if (tick % 4 == 0 or len(self.__lava_vents) < 2) else self.__lava_vents[1]
                spawned = False
                for ox in (0, -1, 1, -2):
                    for oy in (0, -1, 1):
                        nx, ny = vx + ox, vy + oy
                        if 0 <= nx < w and 0 <= ny < h:
                            m = mat[ny * w + nx]
                            if m in (MAT_EMPTY, MAT_SNOW, MAT_ICE, MAT_PLANT, MAT_SAND):
                                self.__set_cell(nx, ny, MAT_LAVA, life=random.randint(175, 240))
                                self.__lava_budget -= 1
                                spawned = True
                                break
                    if spawned:
                        break
                if random.random() < 0.55 and vy > 1:
                    sx = max(0, min(w - 1, vx + random.randint(-1, 1)))
                    if mat[(vy - 1) * w + sx] == MAT_EMPTY:
                        self.__set_cell(sx, vy - 1, MAT_EMBER, life=random.randint(20, 34))

        elif ep == 'winter':
            # Gentle snowfall blanketing cliffs & trees + delicate frost on lake surface
            if prog < 0.72 and self.__counts[MAT_SNOW] < self.__max_snow:
                flakes = 2 if w >= 48 else 1
                for _ in range(flakes):
                    if random.random() < 0.48:
                        sx = random.randint(0, w - 1)
                        if mat[sx] == MAT_EMPTY:
                            self.__set_cell(sx, 0, MAT_SNOW, life=random.randint(40, 85))
            if self.__counts[MAT_CLOUD] < self.__max_clouds and (tick % 38 == 0):
                cx = random.randint(4, max(4, w - 5))
                self.__spawn_cloud_puff(cx, 1, 6 if w >= 48 else 3, 70)

        elif ep == 'crystal':
            # Sparkling cyan & amethyst crystal spires sprouting vigorously along cliffs & obsidian!
            if prog < 0.88 and self.__counts[MAT_CRYSTAL] < self.__max_crystals and (tick % 2 == 0):
                for _ in range(18):
                    rx = random.randint(1, w - 2)
                    ry = random.randint(self.__cloud_ceiling + 2, h - 2)
                    idx = ry * w + rx
                    m_cur = mat[idx]
                    below = mat[idx + w]
                    if m_cur in (MAT_EMPTY, MAT_SNOW) and below in (MAT_STONE, MAT_OBSIDIAN):
                        if mat[idx - 1] != MAT_CRYSTAL and mat[idx + 1] != MAT_CRYSTAL:
                            # Split cyan-aqua (0) on one half & amethyst-magenta (1) on the other for jewel contrast!
                            hue_bit = (self.__crystal_phase ^ (1 if rx < w // 2 else 0)) & 1
                            energy = random.randint(3, 6)
                            self.__set_cell(rx, ry, MAT_CRYSTAL, life=(energy << 1) | hue_bit)
                            break

    # ------------------------------------------------------------------
    # LEAN CELLULAR PHYSICS STEP (< 1.2 ms at 64x32!)
    # ------------------------------------------------------------------

    def __shift_clouds_cohesively(self, wind_dir: int):
        """Shift all MAT_CLOUD cells together by 1px horizontally so clouds stay fluffy & cohesive!"""
        w = self.__w
        mat = self.__mat
        var = self.__var
        life = self.__life
        max_y = min(self.__h - 1, self.__cloud_ceiling + 1)

        for y in range(max_y + 1):
            row = y * w
            # Copy cloud pixels in this row into a small list before writing shifted positions
            clouds_in_row: list[tuple[int, int, int]] = []
            for x in range(w):
                idx = row + x
                if mat[idx] == MAT_CLOUD:
                    clouds_in_row.append((x, var[idx], life[idx]))
                    mat[idx] = MAT_EMPTY
            for x, v, lv in clouds_in_row:
                nx = (x + wind_dir) % w
                ni = row + nx
                if mat[ni] == MAT_EMPTY:
                    mat[ni] = MAT_CLOUD
                    var[ni] = v
                    life[ni] = lv
                else:
                    # Keep in place if destination blocked
                    mat[row + x] = MAT_CLOUD
                    var[row + x] = v
                    life[row + x] = lv

    def __step_physics(self):
        w, h = self.__w, self.__h
        mat = self.__mat
        var = self.__var
        life = self.__life
        updated = self.__updated

        self.__stamp = (self.__stamp + 1) & 255
        if self.__stamp == 0:
            updated[:] = self.__zero_bytes
            self.__stamp = 1
        stamp = self.__stamp

        tick = self.__tick_num
        ep = self.__epoch
        is_winter = (ep == 'winter') and (self.__epoch_elapsed < self.__epoch_duration * 0.74)
        is_warm = (ep in ('bloom', 'sandstorm', 'volcano', 'wildfire', 'crystal'))
        water_cnt = self.__counts[MAT_WATER]
        water_over = water_cnt > self.__target_water
        water_full = water_cnt > self.__max_water
        sand_over = self.__counts[MAT_SAND] > int(self.__max_sand * 0.85)
        cloud_ceil = self.__cloud_ceiling
        lake_crest_y = self.__lake_crest_y
        rnd = random.random

        # Cohesive cloud breeze drift every 8 ticks (keeps clouds crisp & fluffy!)
        wind_dir = 1 if (math.sin(self.__time * 0.14) >= -0.25) else -1
        if (tick % 8) == 0 and self.__counts[MAT_CLOUD] > 0:
            self.__shift_clouds_cohesively(wind_dir)

        # --- PASS 1: BOTTOM-TO-TOP (solids, granular, liquids, flora) ---
        for y in range(h - 1, -1, -1):
            row = y * w
            left_to_right = ((y + tick) & 1) == 0
            x_iter = range(w) if left_to_right else range(w - 1, -1, -1)

            for x in x_iter:
                idx = row + x
                m = mat[idx]
                if m <= 1 or m >= 14 or updated[idx] == stamp:
                    continue

                # --- OBSIDIAN: cool down radiant violet sheen ---
                if m == MAT_OBSIDIAN:
                    lv = life[idx]
                    if lv > 0:
                        life[idx] = lv - 1
                    continue

                # --- SAND: golden granular physics (45 deg dunes, sinks in water!) ---
                if m == MAT_SAND:
                    # Subtle compaction of deeply buried excess sand so lake bed never fills solid
                    if sand_over and ep != 'sandstorm' and y >= h - 4 and mat[idx - w] == MAT_SAND and rnd() < 0.008:
                        mat[idx] = MAT_EMPTY
                        continue

                    if y < h - 1:
                        below = idx + w
                        bm = mat[below]
                        if bm == MAT_EMPTY or bm >= 14:
                            mat[below] = MAT_SAND
                            var[below] = var[idx]
                            life[below] = 0
                            mat[idx] = MAT_EMPTY
                            updated[below] = stamp
                            continue
                        if bm == MAT_WATER and rnd() < 0.72:
                            mat[below] = MAT_SAND
                            mat[idx] = MAT_WATER
                            var[below], var[idx] = var[idx], var[below]
                            life[below], life[idx] = 0, life[below]
                            updated[below] = stamp
                            updated[idx] = stamp
                            continue
                        d1 = -1 if ((x + y + tick) & 1) == 0 else 1
                        for dx in (d1, -d1):
                            nx = x + dx
                            if 0 <= nx < w:
                                ni = below + dx
                                nm = mat[ni]
                                if nm == MAT_EMPTY or nm >= 14:
                                    mat[ni] = MAT_SAND
                                    var[ni] = var[idx]
                                    life[ni] = 0
                                    mat[idx] = MAT_EMPTY
                                    updated[ni] = stamp
                                    break
                                if nm == MAT_WATER and rnd() < 0.45:
                                    mat[ni] = MAT_SAND
                                    mat[idx] = MAT_WATER
                                    var[ni], var[idx] = var[idx], var[ni]
                                    life[ni], life[idx] = 0, life[ni]
                                    updated[ni] = stamp
                                    updated[idx] = stamp
                                    break
                    continue

                # --- SOIL: cohesive fertile loam ---
                if m == MAT_SOIL:
                    if y < h - 1:
                        below = idx + w
                        bm = mat[below]
                        if bm == MAT_EMPTY or bm >= 14:
                            mat[below] = MAT_SOIL
                            var[below] = var[idx]
                            life[below] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[below] = stamp
                            continue
                        if bm == MAT_WATER and rnd() < 0.50:
                            mat[below] = MAT_SOIL
                            mat[idx] = MAT_WATER
                            var[below], var[idx] = var[idx], var[below]
                            life[below] = 1
                            updated[below] = stamp
                            updated[idx] = stamp
                            continue
                        if rnd() < 0.25:
                            d1 = -1 if ((x + tick) & 1) == 0 else 1
                            nx = x + d1
                            if 0 <= nx < w:
                                ni = below + d1
                                if mat[ni] == MAT_EMPTY:
                                    mat[ni] = MAT_SOIL
                                    var[ni] = var[idx]
                                    life[ni] = life[idx]
                                    mat[idx] = MAT_EMPTY
                                    updated[ni] = stamp
                                    continue
                    # Spontaneous lush rebirth on moist soil with open sky above
                    if y > cloud_ceil + 2 and mat[idx - w] == MAT_EMPTY:
                        moist = life[idx] > 0
                        if not moist:
                            if (x > 0 and mat[idx - 1] == MAT_WATER) or (x < w - 1 and mat[idx + 1] == MAT_WATER):
                                life[idx] = 1
                                moist = True
                        if moist and not is_winter and self.__counts[MAT_PLANT] < (self.__size // 14) and rnd() < 0.0022:
                            mat[idx - w] = MAT_PLANT
                            var[idx - w] = random.randint(0, 3)
                            life[idx - w] = random.randint(8, 14)
                            updated[idx - w] = stamp
                    continue

                # --- ASH: light drifting fertilizing powder ---
                if m == MAT_ASH:
                    if y < h - 1:
                        below = idx + w
                        bm = mat[below]
                        if bm == MAT_EMPTY and rnd() < 0.72:
                            drift = 0
                            if rnd() < 0.28:
                                d = -1 if rnd() < 0.5 else 1
                                if 0 <= x + d < w and mat[below + d] == MAT_EMPTY:
                                    drift = d
                            ni = below + drift
                            mat[ni] = MAT_ASH
                            var[ni] = var[idx]
                            mat[idx] = MAT_EMPTY
                            updated[ni] = stamp
                            continue
                        if bm == MAT_WATER:
                            mat[idx] = MAT_SOIL
                            life[idx] = 1
                            continue
                        d1 = -1 if ((x + tick) & 1) == 0 else 1
                        for dx in (d1, -d1):
                            nx = x + dx
                            if 0 <= nx < w and mat[below + dx] == MAT_EMPTY:
                                ni = below + dx
                                mat[ni] = MAT_ASH
                                var[ni] = var[idx]
                                mat[idx] = MAT_EMPTY
                                updated[ni] = stamp
                                break
                    if y > cloud_ceil + 2 and mat[idx - w] == MAT_EMPTY and not is_winter and rnd() < 0.006:
                        mat[idx] = MAT_SOIL
                        life[idx] = 1
                        mat[idx - w] = MAT_PLANT
                        var[idx - w] = random.randint(0, 3)
                        life[idx - w] = random.randint(10, 16)
                        updated[idx - w] = stamp
                    continue

                # --- SNOW: gentle fluttering winter powder that melts cleanly after winter ---
                if m == MAT_SNOW:
                    melted = False
                    if y > 0 and mat[idx - w] in (MAT_FIRE, MAT_EMBER, MAT_LAVA):
                        melted = True
                    elif y < h - 1 and mat[idx + w] in (MAT_FIRE, MAT_LAVA):
                        melted = True
                    elif (x > 0 and mat[idx - 1] in (MAT_FIRE, MAT_LAVA)) or (x < w - 1 and mat[idx + 1] in (MAT_FIRE, MAT_LAVA)):
                        melted = True
                    if melted:
                        mat[idx] = MAT_STEAM if rnd() < 0.65 else MAT_WATER
                        life[idx] = 26 if mat[idx] == MAT_STEAM else 2
                        continue

                    if not is_winter:
                        thaw_p = 0.042 if is_warm else 0.015
                        if rnd() < thaw_p:
                            mat[idx] = MAT_WATER if (water_cnt < self.__target_water and rnd() < 0.35) else MAT_EMPTY
                            life[idx] = 2
                            continue

                    if y < h - 1:
                        below = idx + w
                        bm = mat[below]
                        if bm == MAT_EMPTY:
                            if rnd() < 0.50:
                                drift = 0
                                if rnd() < 0.36:
                                    d = -1 if rnd() < 0.5 else 1
                                    if 0 <= x + d < w and mat[below + d] == MAT_EMPTY:
                                        drift = d
                                ni = below + drift
                                mat[ni] = MAT_SNOW
                                var[ni] = var[idx]
                                life[ni] = life[idx]
                                mat[idx] = MAT_EMPTY
                                updated[ni] = stamp
                            continue
                        if bm == MAT_WATER:
                            # Delicate lacy frost on cold water, not a solid thick wall
                            if is_winter and rnd() < 0.22:
                                mat[idx] = MAT_ICE
                                life[idx] = 90
                            else:
                                mat[idx] = MAT_EMPTY
                            continue
                        if bm == MAT_ICE and y > 1 and mat[idx - w] == MAT_SNOW:
                            # Keep snow over lake ice a delicate 1px dusting
                            mat[idx] = MAT_EMPTY
                            continue
                        if rnd() < 0.42:
                            d1 = -1 if ((x + tick) & 1) == 0 else 1
                            for dx in (d1, -d1):
                                nx = x + dx
                                if 0 <= nx < w and mat[below + dx] == MAT_EMPTY:
                                    ni = below + dx
                                    mat[ni] = MAT_SNOW
                                    var[ni] = var[idx]
                                    life[ni] = life[idx]
                                    mat[idx] = MAT_EMPTY
                                    updated[ni] = stamp
                                    break
                    continue

                # --- ICE: translucent frosted water ---
                if m == MAT_ICE:
                    hot = (
                        (y > 0 and mat[idx - w] in (MAT_FIRE, MAT_LAVA))
                        or (y < h - 1 and mat[idx + w] in (MAT_FIRE, MAT_LAVA))
                        or (x > 0 and mat[idx - 1] in (MAT_FIRE, MAT_LAVA))
                        or (x < w - 1 and mat[idx + 1] in (MAT_FIRE, MAT_LAVA))
                    )
                    if hot:
                        mat[idx] = MAT_WATER
                        life[idx] = 2 | _WATER_FOAM_BIT
                        continue
                    if not is_winter and rnd() < (0.032 if is_warm else 0.012):
                        mat[idx] = MAT_WATER if water_cnt < self.__max_water else MAT_EMPTY
                        life[idx] = 2
                    continue

                # --- CRYSTAL: sparkling mineral spires ---
                if m == MAT_CRYSTAL:
                    if (
                        (y > 0 and mat[idx - w] == MAT_LAVA)
                        or (x > 0 and mat[idx - 1] == MAT_LAVA)
                        or (x < w - 1 and mat[idx + 1] == MAT_LAVA)
                    ):
                        mat[idx] = MAT_OBSIDIAN
                        life[idx] = 65
                        continue
                    energy = life[idx] >> 1
                    hue_bit = life[idx] & 1
                    if ep == 'crystal' and energy > 1 and self.__counts[MAT_CRYSTAL] < self.__max_crystals and rnd() < 0.065:
                        dx = 0 if rnd() < 0.56 else (-1 if rnd() < 0.5 else 1)
                        nx = x + dx
                        ny = y - 1
                        if 1 <= nx < w - 1 and ny > cloud_ceil + 2:
                            ni = ny * w + nx
                            if mat[ni] in (MAT_EMPTY, MAT_SNOW):
                                adj_c = 0
                                if mat[ni - 1] == MAT_CRYSTAL:
                                    adj_c += 1
                                if mat[ni + 1] == MAT_CRYSTAL:
                                    adj_c += 1
                                if adj_c == 0:
                                    mat[ni] = MAT_CRYSTAL
                                    var[ni] = random.randint(0, 3)
                                    life[ni] = ((energy - 1) << 1) | hue_bit
                                    life[idx] = (1 << 1) | hue_bit
                                    updated[ni] = stamp
                    elif ep in ('sandstorm', 'volcano') and rnd() < 0.004:
                        mat[idx] = MAT_EMPTY
                    continue

                # --- WATER: shimmering cascading liquid with self-regulating lake level ---
                if m == MAT_WATER:
                    # 1. Check lava quenching (WATER + LAVA -> glowing OBSIDIAN + billowing STEAM plume!)
                    quenched = False
                    for ox, oy in ((0, 1), (-1, 0), (1, 0), (0, -1)):
                        nx, ny = x + ox, y + oy
                        if 0 <= nx < w and 0 <= ny < h:
                            ni = ny * w + nx
                            if mat[ni] == MAT_LAVA:
                                # 62% forges glowing purple obsidian terrace; 38% boils violently into steam!
                                if rnd() < 0.62:
                                    mat[ni] = MAT_OBSIDIAN
                                    var[ni] = random.randint(0, 3)
                                    life[ni] = random.randint(72, 102)
                                else:
                                    mat[ni] = MAT_STEAM
                                    life[ni] = random.randint(40, 64)
                                mat[idx] = MAT_STEAM
                                life[idx] = random.randint(42, 66)
                                # Erupt a billowing plume of rising steam + occasional spark!
                                for sx in (-1, 0, 1):
                                    px = x + sx
                                    py = y - 1
                                    if 0 <= px < w and py > 0 and mat[py * w + px] == MAT_EMPTY:
                                        if sx == 0 or rnd() < 0.65:
                                            mat[py * w + px] = MAT_EMBER if (sx == 0 and rnd() < 0.22) else MAT_STEAM
                                            life[py * w + px] = random.randint(28, 54)
                                quenched = True
                                break
                            if mat[ni] == MAT_FIRE:
                                mat[ni] = MAT_STEAM
                                life[ni] = random.randint(24, 42)
                    if quenched:
                        continue

                    # 2. Delicate winter frost on top-surface lake water (leaves sapphire water visible!)
                    if is_winter and y >= lake_crest_y and mat[idx - w] == MAT_EMPTY and rnd() < 0.0052:
                        mat[idx] = MAT_ICE
                        var[idx] = random.randint(0, 3)
                        life[idx] = 90
                        continue

                    # 3. Natural evaporation + aquifer seepage so lake NEVER floods garden hill!
                    if y > 0 and mat[idx - w] == MAT_EMPTY:
                        if water_full and y >= lake_crest_y - 1:
                            if rnd() < 0.065:
                                mat[idx] = MAT_STEAM if rnd() < 0.30 else MAT_EMPTY
                                life[idx] = random.randint(28, 48)
                                continue
                        elif y >= lake_crest_y - 1:
                            evap_p = 0.018 if water_over else 0.0018
                            if is_winter:
                                evap_p *= 0.25
                            if rnd() < evap_p:
                                mat[idx] = MAT_STEAM
                                var[idx] = random.randint(0, 3)
                                life[idx] = random.randint(34, 54)
                                continue
                    elif water_full and y >= h - 4 and rnd() < 0.028:
                        mat[idx] = MAT_EMPTY
                        continue

                    lv = life[idx]
                    cur_dir = -1 if (lv & _WATER_DIR_MASK) == 1 else 1

                    # Waterfall splash spray mist when foaming falling water lands on the lake!
                    if (
                        (lv & _WATER_FOAM_BIT) != 0
                        and y >= lake_crest_y - 1
                        and y < h - 1
                        and mat[idx + w] == MAT_WATER
                        and y > 1
                        and mat[idx - w] == MAT_EMPTY
                        and rnd() < 0.14
                    ):
                        mat[idx - w] = MAT_STEAM
                        var[idx - w] = random.randint(0, 3)
                        life[idx - w] = random.randint(10, 18)

                    # 4. Fall straight down (creates sparkling white-cyan waterfall foam!)
                    if y < h - 1:
                        below = idx + w
                        bm = mat[below]
                        if bm == MAT_EMPTY or bm == MAT_STEAM or bm == MAT_FIRE or bm == MAT_EMBER:
                            if bm == MAT_FIRE:
                                mat[idx] = MAT_STEAM
                                life[idx] = 28
                            else:
                                mat[idx] = MAT_EMPTY
                            mat[below] = MAT_WATER
                            var[below] = var[idx]
                            life[below] = (lv & _WATER_DIR_MASK) | _WATER_FOAM_BIT
                            updated[below] = stamp
                            continue

                        # Diagonal cascade down-left / down-right
                        moved = False
                        for dx in (cur_dir, -cur_dir):
                            nx = x + dx
                            if 0 <= nx < w:
                                ni = below + dx
                                nm = mat[ni]
                                if nm == MAT_EMPTY or nm == MAT_STEAM:
                                    mat[ni] = MAT_WATER
                                    var[ni] = var[idx]
                                    life[ni] = (1 if dx < 0 else 2) | _WATER_FOAM_BIT
                                    mat[idx] = MAT_EMPTY
                                    updated[ni] = stamp
                                    moved = True
                                    break
                        if moved:
                            continue

                    # 5. Horizontal liquid dispersion (up to 3 cells so pools level cleanly!)
                    flowed = False
                    for try_dir in (cur_dir, -cur_dir):
                        best_nx = -1
                        for step in range(1, 4):
                            nx = x + try_dir * step
                            if nx < 0 or nx >= w:
                                break
                            nm = mat[row + nx]
                            if nm == MAT_EMPTY or nm == MAT_STEAM:
                                best_nx = nx
                                if y < h - 1 and mat[row + w + nx] == MAT_EMPTY:
                                    break
                            else:
                                break
                        if best_nx >= 0:
                            ni = row + best_nx
                            mat[ni] = MAT_WATER
                            var[ni] = var[idx]
                            life[ni] = 1 if try_dir < 0 else 2
                            mat[idx] = MAT_EMPTY
                            updated[ni] = stamp
                            flowed = True
                            break
                    if not flowed:
                        life[idx] = lv & _WATER_DIR_MASK
                    continue

                # --- LAVA: sluggish incandescent molten magma ---
                if m == MAT_LAVA:
                    quenched = False
                    for ox, oy in ((0, 1), (-1, 0), (1, 0), (0, -1)):
                        nx, ny = x + ox, y + oy
                        if 0 <= nx < w and 0 <= ny < h:
                            ni = ny * w + nx
                            nm = mat[ni]
                            if nm == MAT_WATER:
                                if rnd() < 0.62:
                                    mat[idx] = MAT_OBSIDIAN
                                    life[idx] = random.randint(74, 102)
                                else:
                                    mat[idx] = MAT_STEAM
                                    life[idx] = random.randint(42, 66)
                                mat[ni] = MAT_STEAM
                                life[ni] = random.randint(42, 66)
                                for sx in (-1, 0, 1):
                                    px = nx + sx
                                    py = ny - 1
                                    if 0 <= px < w and py > 0 and mat[py * w + px] == MAT_EMPTY:
                                        if sx == 0 or rnd() < 0.70:
                                            mat[py * w + px] = MAT_STEAM
                                            life[py * w + px] = random.randint(32, 56)
                                quenched = True
                                break
                            if nm in (MAT_PLANT, MAT_FLOWER, MAT_SEED):
                                mat[ni] = MAT_FIRE
                                life[ni] = random.randint(20, 30)
                            elif nm in (MAT_SNOW, MAT_ICE):
                                mat[ni] = MAT_STEAM
                                life[ni] = random.randint(28, 46)
                    if quenched:
                        continue

                    # Hot lava resting near freshly quenched obsidian boils steam & tosses embers!
                    if y > 1 and mat[idx - w] == MAT_EMPTY:
                        over_obs = y < h - 1 and mat[idx + w] == MAT_OBSIDIAN
                        if over_obs and rnd() < 0.14:
                            mat[idx - w] = MAT_STEAM
                            var[idx - w] = random.randint(0, 3)
                            life[idx - w] = random.randint(30, 52)
                        elif rnd() < 0.055:
                            mat[idx - w] = MAT_EMBER if rnd() < 0.55 else MAT_FIRE
                            var[idx - w] = random.randint(0, 3)
                            life[idx - w] = random.randint(14, 26)

                    lv = life[idx]
                    cool_step = 1 if (ep != 'volcano' or self.__lava_budget <= 0) else 0
                    if lv <= cool_step:
                        # Exposed volcanic crust cools into obsidian near slopes, or dissipates if over deep water
                        mat[idx] = MAT_OBSIDIAN if rnd() < 0.65 else MAT_ASH
                        life[idx] = random.randint(58, 86) if mat[idx] == MAT_OBSIDIAN else 0
                        continue
                    if cool_step and (tick & 1) == 0:
                        life[idx] = lv - 1

                    # Viscous flow (sluggish yet reliably reaches the lake down basalt steps!)
                    if rnd() > 0.58:
                        continue

                    if y < h - 1:
                        below = idx + w
                        bm = mat[below]
                        if bm == MAT_EMPTY or bm >= 14:
                            mat[below] = MAT_LAVA
                            var[below] = var[idx]
                            life[below] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[below] = stamp
                            continue
                        d1 = -1 if ((x + tick) & 1) == 0 else 1
                        moved = False
                        for dx in (d1, -d1):
                            nx = x + dx
                            if 0 <= nx < w:
                                ni = below + dx
                                if mat[ni] == MAT_EMPTY or mat[ni] >= 14:
                                    mat[ni] = MAT_LAVA
                                    var[ni] = var[idx]
                                    life[ni] = life[idx]
                                    mat[idx] = MAT_EMPTY
                                    updated[ni] = stamp
                                    moved = True
                                    break
                        if moved:
                            continue

                    # Lateral ooze (up to 2 px so lava spills cleanly off flat basalt steps!)
                    d1 = -1 if ((x + y + tick) & 1) == 0 else 1
                    for dx in (d1, -d1):
                        best_nx = -1
                        for step in (1, 2):
                            nx = x + dx * step
                            if 0 <= nx < w and mat[row + nx] == MAT_EMPTY:
                                best_nx = nx
                                if y < h - 1 and mat[row + w + nx] == MAT_EMPTY:
                                    break
                            else:
                                break
                        if best_nx >= 0:
                            ni = row + best_nx
                            mat[ni] = MAT_LAVA
                            var[ni] = var[idx]
                            life[ni] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[ni] = stamp
                            break
                    continue

                # --- SEED: falls from sky and germinates on fertile soil/ash ---
                if m == MAT_SEED:
                    if y < h - 1:
                        below = idx + w
                        bm = mat[below]
                        if bm == MAT_EMPTY or bm == MAT_STEAM:
                            mat[below] = MAT_SEED
                            var[below] = var[idx]
                            life[below] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[below] = stamp
                            continue
                        if bm == MAT_WATER and rnd() < 0.65:
                            mat[below] = MAT_SEED
                            mat[idx] = MAT_WATER
                            life[below], life[idx] = life[idx], life[below]
                            updated[below] = stamp
                            updated[idx] = stamp
                            continue
                        if bm in (MAT_SOIL, MAT_ASH):
                            mat[idx] = MAT_PLANT
                            var[idx] = random.randint(0, 3)
                            life[idx] = random.randint(10, 16) if bm == MAT_ASH else random.randint(8, 13)
                            if bm == MAT_ASH:
                                mat[below] = MAT_SOIL
                                life[below] = 1
                            continue
                        if bm == MAT_SAND and rnd() < 0.22:
                            mat[idx] = MAT_PLANT
                            life[idx] = random.randint(5, 9)
                            continue
                        d1 = -1 if ((x + tick) & 1) == 0 else 1
                        nx = x + d1
                        if 0 <= nx < w and mat[below + d1] == MAT_EMPTY:
                            ni = below + d1
                            mat[ni] = MAT_SEED
                            life[ni] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[ni] = stamp
                        elif rnd() < 0.03:
                            mat[idx] = MAT_EMPTY
                    continue

                # --- PLANT: organic branching vines/trees blooming with pixel flowers ---
                if m == MAT_PLANT:
                    lv = life[idx]
                    if lv > 0 and not is_winter and y > cloud_ceil + 2:
                        hydrated = (
                            (y > 0 and mat[idx - w] == MAT_WATER)
                            or (x > 0 and mat[idx - 1] == MAT_WATER)
                            or (x < w - 1 and mat[idx + 1] == MAT_WATER)
                        )
                        grow_p = 0.065 if hydrated else 0.018
                        if rnd() < grow_p and self.__counts[MAT_PLANT] < (self.__size // 10):
                            dx = 0 if rnd() < 0.58 else (-1 if rnd() < 0.5 else 1)
                            nx = x + dx
                            ny = y - 1
                            if 1 <= nx < w - 1 and ny > cloud_ceil + 1:
                                ni = ny * w + nx
                                if mat[ni] == MAT_EMPTY:
                                    adj = 0
                                    if mat[ni - 1] == MAT_PLANT:
                                        adj += 1
                                    if mat[ni + 1] == MAT_PLANT:
                                        adj += 1
                                    if adj <= 1:
                                        if lv <= 2 or (lv <= 4 and rnd() < 0.38):
                                            mat[ni] = MAT_FLOWER
                                            var[ni] = random.randint(0, 3)
                                            life[ni] = random.randint(0, 3)
                                            life[idx] = 0
                                        else:
                                            mat[ni] = MAT_PLANT
                                            var[ni] = random.randint(0, 3)
                                            life[ni] = lv - 2
                                            if lv >= 5 and rnd() < 0.44:
                                                sx = x + (-1 if dx >= 0 else 1)
                                                if 1 <= sx < w - 1 and mat[row + sx] == MAT_EMPTY:
                                                    mat[row + sx] = MAT_PLANT
                                                    var[row + sx] = random.randint(0, 3)
                                                    life[row + sx] = max(1, lv - 4)
                                            life[idx] = 0
                                        updated[ni] = stamp
                    continue

                # --- FLOWER: stays nested on plant crown; drops gently if plant burns ---
                if m == MAT_FLOWER:
                    has_support = (
                        (y < h - 1 and mat[idx + w] in (MAT_PLANT, MAT_SOIL, MAT_STONE))
                        or (x > 0 and mat[idx - 1] == MAT_PLANT)
                        or (x < w - 1 and mat[idx + 1] == MAT_PLANT)
                    )
                    if not has_support:
                        if y < h - 1 and mat[idx + w] == MAT_EMPTY:
                            mat[idx + w] = MAT_FLOWER
                            life[idx + w] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[idx + w] = stamp
                        elif rnd() < 0.15:
                            mat[idx] = MAT_SEED
                            life[idx] = 10
                    continue

        # --- PASS 2: TOP-TO-BOTTOM (buoyant rising STEAM, CLOUD, FIRE, EMBER) ---
        for y in range(h):
            row = y * w
            left_to_right = ((y + tick) & 1) == 0
            x_iter = range(w) if left_to_right else range(w - 1, -1, -1)

            for x in x_iter:
                idx = row + x
                m = mat[idx]
                if m < 14 or updated[idx] == stamp:
                    continue

                # --- STEAM: buoyant rising mist that condenses onto clouds ---
                if m == MAT_STEAM:
                    lv = life[idx]
                    if lv <= 1:
                        mat[idx] = MAT_EMPTY
                        continue
                    life[idx] = lv - 1

                    if y <= cloud_ceil:
                        # Prefer condensing adjacent to existing clouds so they stay puffy, not confetti!
                        near_cloud = (
                            (x > 0 and mat[idx - 1] == MAT_CLOUD)
                            or (x < w - 1 and mat[idx + 1] == MAT_CLOUD)
                            or (y > 0 and mat[idx - w] == MAT_CLOUD)
                        )
                        if self.__counts[MAT_CLOUD] < int(self.__max_clouds * 1.25):
                            if (near_cloud and rnd() < 0.45) or (y <= 1 and rnd() < 0.08):
                                mat[idx] = MAT_CLOUD
                                var[idx] = random.randint(0, 3)
                                life[idx] = random.randint(55, 100)
                                continue
                        if y == 0 and rnd() < 0.35:
                            mat[idx] = MAT_EMPTY
                            continue

                    if y > 0:
                        above = idx - w
                        if mat[above] == MAT_EMPTY and rnd() < 0.72:
                            drift = 0
                            if rnd() < 0.34:
                                d = -1 if rnd() < 0.5 else 1
                                if 0 <= x + d < w and mat[above + d] == MAT_EMPTY:
                                    drift = d
                            ni = above + drift
                            mat[ni] = MAT_STEAM
                            var[ni] = var[idx]
                            life[ni] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[ni] = stamp
                            continue
                        d1 = -1 if ((x + tick) & 1) == 0 else 1
                        moved = False
                        for dx in (d1, -d1):
                            nx = x + dx
                            if 0 <= nx < w and mat[above + dx] == MAT_EMPTY:
                                ni = above + dx
                                mat[ni] = MAT_STEAM
                                var[ni] = var[idx]
                                life[ni] = life[idx]
                                mat[idx] = MAT_EMPTY
                                updated[ni] = stamp
                                moved = True
                                break
                        if not moved and rnd() < 0.35:
                            nx = x + d1
                            if 0 <= nx < w and mat[row + nx] == MAT_EMPTY:
                                ni = row + nx
                                mat[ni] = MAT_STEAM
                                var[ni] = var[idx]
                                life[ni] = life[idx]
                                mat[idx] = MAT_EMPTY
                                updated[ni] = stamp
                    continue

                # --- CLOUD: cohesive drifting clouds that precipitate rain/snow! ---
                if m == MAT_CLOUD:
                    lv = life[idx]
                    # Cull isolated 1-pixel orphan cloud dots quickly so skies stay crisp!
                    has_neighbor = (
                        (x > 0 and mat[idx - 1] == MAT_CLOUD)
                        or (x < w - 1 and mat[idx + 1] == MAT_CLOUD)
                        or (y > 0 and mat[idx - w] == MAT_CLOUD)
                        or (y < h - 1 and mat[idx + w] == MAT_CLOUD)
                    )
                    if not has_neighbor and rnd() < 0.14:
                        mat[idx] = MAT_EMPTY
                        continue

                    rain_p = 0.018 if (ep == 'wildfire' and self.__wildfire_rain_started) else 0.0045
                    if ep == 'winter':
                        rain_p = 0.008
                    if lv > 28 and y < h - 2 and mat[idx + w] == MAT_EMPTY and rnd() < rain_p:
                        if ep == 'winter' and self.__counts[MAT_SNOW] < self.__max_snow:
                            mat[idx + w] = MAT_SNOW
                            life[idx + w] = 60
                            life[idx] = max(1, lv - 16)
                        elif ep != 'winter' and water_cnt < self.__max_water:
                            mat[idx + w] = MAT_WATER
                            var[idx + w] = random.randint(0, 3)
                            life[idx + w] = (1 if rnd() < 0.5 else 2) | _WATER_FOAM_BIT
                            life[idx] = max(1, lv - 22)
                            updated[idx + w] = stamp

                    if rnd() < 0.010:
                        if lv <= 2:
                            mat[idx] = MAT_EMPTY
                            continue
                        life[idx] = lv - 1
                    continue

                # --- FIRE: rising flickering flame that sweeps dramatically across canopy ---
                if m == MAT_FIRE:
                    lv = life[idx]
                    if lv <= 1:
                        r_end = rnd()
                        if r_end < 0.24:
                            mat[idx] = MAT_ASH
                            var[idx] = random.randint(0, 3)
                            life[idx] = 0
                        elif r_end < 0.46:
                            mat[idx] = MAT_STEAM
                            var[idx] = random.randint(0, 3)
                            life[idx] = random.randint(14, 24)
                        else:
                            mat[idx] = MAT_EMPTY
                        continue

                    extinguished = False
                    near_fuel = False
                    for ox, oy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
                        nx, ny = x + ox, y + oy
                        if 0 <= nx < w and 0 <= ny < h:
                            ni = ny * w + nx
                            nm = mat[ni]
                            if nm == MAT_WATER or nm == MAT_SNOW:
                                mat[idx] = MAT_STEAM
                                life[idx] = random.randint(22, 38)
                                extinguished = True
                                break
                            if nm in (MAT_PLANT, MAT_FLOWER, MAT_SEED):
                                near_fuel = True
                                if rnd() < 0.48:
                                    mat[ni] = MAT_FIRE
                                    var[ni] = random.randint(0, 3)
                                    life[ni] = random.randint(20, 32)
                                    updated[ni] = stamp
                                    if ny > 1 and mat[ni - w] == MAT_EMPTY and rnd() < 0.42:
                                        mat[ni - w] = MAT_EMBER
                                        life[ni - w] = random.randint(20, 36)
                                        updated[ni - w] = stamp
                    if extinguished:
                        continue

                    # Fuel keeps base flames roaring brightly while tips flicker & toss golden embers
                    decay = 1 if (near_fuel or rnd() < 0.65) else 2
                    life[idx] = max(1, lv - decay)

                    if y > 1 and mat[idx - w] == MAT_EMPTY and lv > 12 and rnd() < 0.16:
                        mat[idx - w] = MAT_EMBER
                        var[idx - w] = random.randint(0, 3)
                        life[idx - w] = random.randint(22, 38)
                        updated[idx - w] = stamp
                    elif y > 0 and rnd() < (0.42 if near_fuel else 0.72):
                        dx = 0 if rnd() < 0.55 else (-1 if rnd() < 0.5 else 1)
                        nx = x + dx
                        if 0 <= nx < w:
                            ni = (y - 1) * w + nx
                            if mat[ni] == MAT_EMPTY:
                                mat[ni] = MAT_FIRE
                                var[ni] = random.randint(0, 3)
                                life[ni] = life[idx]
                                mat[idx] = MAT_EMPTY
                                updated[ni] = stamp
                    continue

                # --- EMBER: bright glowing rising sparks ---
                if m == MAT_EMBER:
                    lv = life[idx]
                    if lv <= 1 or y == 0:
                        mat[idx] = MAT_EMPTY
                        continue
                    life[idx] = lv - 1
                    dx = wind_dir if rnd() < 0.45 else (-1 if rnd() < 0.5 else 1)
                    nx = x + (dx if rnd() < 0.65 else 0)
                    ny = y - (1 if rnd() < 0.72 else 0)
                    if 0 <= nx < w and 0 <= ny < h:
                        ni = ny * w + nx
                        if mat[ni] == MAT_EMPTY:
                            mat[ni] = MAT_EMBER
                            var[ni] = var[idx]
                            life[ni] = life[idx]
                            mat[idx] = MAT_EMPTY
                            updated[ni] = stamp
                        elif mat[ni] in (MAT_PLANT, MAT_FLOWER) and rnd() < 0.28:
                            mat[ni] = MAT_FIRE
                            life[ni] = random.randint(18, 28)
                            mat[idx] = MAT_EMPTY
                        elif mat[ni] == MAT_WATER:
                            mat[idx] = MAT_STEAM
                            life[idx] = 18

        bc = np.bincount(self.__mat_view.ravel(), minlength=_NUM_MATERIALS)
        for i in range(_NUM_MATERIALS):
            self.__counts[i] = int(bc[i])

    # ------------------------------------------------------------------
    # ATMOSPHERIC & LUMINOUS VECTORIZED RENDERING
    # ------------------------------------------------------------------

    def __sample_sky(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        p = self.__sky_phase
        kfs = _SKY_KEYFRAMES
        for i in range(len(kfs) - 1):
            p0, t0, m0, h0, s0, sun0, mn0 = kfs[i]
            p1, t1, m1, h1, s1, sun1, mn1 = kfs[i + 1]
            if p0 <= p <= p1:
                u = (p - p0) / max(1e-6, p1 - p0)
                u = u * u * (3.0 - 2.0 * u)
                inv = 1.0 - u
                top = np.array(t0, dtype=np.float32) * inv + np.array(t1, dtype=np.float32) * u
                mid = np.array(m0, dtype=np.float32) * inv + np.array(m1, dtype=np.float32) * u
                hor = np.array(h0, dtype=np.float32) * inv + np.array(h1, dtype=np.float32) * u
                return (
                    top,
                    mid,
                    hor,
                    s0 * inv + s1 * u,
                    sun0 * inv + sun1 * u,
                    mn0 * inv + mn1 * u,
                )
        _, t0, m0, h0, s0, sun0, mn0 = kfs[0]
        return (
            np.array(t0, dtype=np.float32),
            np.array(m0, dtype=np.float32),
            np.array(h0, dtype=np.float32),
            s0,
            sun0,
            mn0,
        )

    def __render_frame(self):
        w, h = self.__w, self.__h
        now = self.__time
        canvas = self.__canvas
        glow = self.__glow
        mat_v = self.__mat_view
        var_v = self.__var_view
        life_v = self.__life_view

        # 1. Atmospheric evolving sky gradient (dawn -> day -> sunset -> starry night)
        top_c, mid_c, hor_c, star_vis, sun_vis, moon_vis = self.__sample_sky()
        storm = self.__storm_darkness
        if storm > 0.01:
            storm_tint = np.array([16.0, 20.0, 36.0], dtype=np.float32)
            top_c = top_c * (1.0 - storm * 0.68) + storm_tint * (storm * 0.68)
            mid_c = mid_c * (1.0 - storm * 0.62) + storm_tint * (storm * 0.62)
            hor_c = hor_c * (1.0 - storm * 0.58) + storm_tint * (storm * 0.58)
            star_vis *= max(0.0, 1.0 - storm * 1.4)
            sun_vis *= max(0.0, 1.0 - storm * 1.4)

        yf = self.__y_frac
        upper = np.clip(yf * 2.0, 0.0, 1.0)[:, np.newaxis]
        lower = np.clip((yf - 0.5) * 2.0, 0.0, 1.0)[:, np.newaxis]
        sky_rows = self.__sky_rows
        sky_rows[:] = np.where(
            (yf < 0.5)[:, np.newaxis],
            top_c * (1.0 - upper) + mid_c * upper,
            mid_c * (1.0 - lower) + hor_c * lower,
        )
        canvas[:] = sky_rows[:, np.newaxis, :]

        # Subtle glowing Sun or Moon orb arcing calmly across upper sky
        if sun_vis > 0.08:
            sun_arc = max(0.0, min(1.0, self.__sky_phase / 0.48))
            sx = w * (0.76 - sun_arc * 0.50)
            sy = h * (0.28 - 0.14 * math.sin(sun_arc * math.pi))
            r_halo = max(3.0, min(w, h) * 0.16)
            x0, x1 = max(0, int(sx - r_halo * 2)), min(w, int(sx + r_halo * 2) + 1)
            y0, y1 = max(0, int(sy - r_halo * 2)), min(h, int(sy + r_halo * 2) + 1)
            if x1 > x0 and y1 > y0:
                dx = self.__gx[y0:y1, x0:x1] - sx
                dy = self.__gy[y0:y1, x0:x1] - sy
                d2 = dx * dx + dy * dy
                halo = np.exp(-d2 / (r_halo * r_halo)) * (0.45 * sun_vis)
                core_r = 1.50 if h >= 24 else 1.12
                core = np.clip((core_r - np.sqrt(d2)) / 0.80, 0.0, 1.0) * (0.85 * sun_vis)
                sun_rgb = np.array([255.0, 224.0, 146.0], dtype=np.float32)
                canvas[y0:y1, x0:x1, :] += sun_rgb * (halo + core)[:, :, np.newaxis]

        if moon_vis > 0.08:
            moon_arc = max(0.0, min(1.0, (self.__sky_phase - 0.42) / 0.52))
            mx = w * (0.74 - moon_arc * 0.48)
            my = h * (0.26 - 0.13 * math.sin(moon_arc * math.pi))
            r_m = max(2.2, min(w, h) * 0.11)
            x0, x1 = max(0, int(mx - r_m * 2.5)), min(w, int(mx + r_m * 2.5) + 1)
            y0, y1 = max(0, int(my - r_m * 2.5)), min(h, int(my + r_m * 2.5) + 1)
            if x1 > x0 and y1 > y0:
                dx = self.__gx[y0:y1, x0:x1] - mx
                dy = self.__gy[y0:y1, x0:x1] - my
                d = np.sqrt(dx * dx + dy * dy)
                halo = np.exp(-(d * d) / (r_m * r_m * 2.4)) * (0.30 * moon_vis)
                core = np.clip((1.55 - d) / 0.85, 0.0, 1.0) * (0.88 * moon_vis)
                moon_rgb = np.array([222.0, 236.0, 255.0], dtype=np.float32)
                canvas[y0:y1, x0:x1, :] += moon_rgb * (halo + core)[:, :, np.newaxis]

        # Twinkling night stars on empty sky pixels
        if star_vis > 0.05:
            mat_flat = self.__mat
            for st_x, st_y, base_b, phase, spd, tint in self.__stars:
                if mat_flat[st_y * w + st_x] == MAT_EMPTY:
                    tw = 0.52 + 0.48 * math.sin(now * spd + phase)
                    b = base_b * tw * star_vis
                    canvas[st_y, st_x, 0] += tint[0] * b
                    canvas[st_y, st_x, 1] += tint[1] * b
                    canvas[st_y, st_x, 2] += tint[2] * b

        # 2. Vectorized Material Color Lookup & Tactile Pixel-Art Shading
        rgb = _MATERIAL_LUT[mat_v, var_v]

        above_mat = np.zeros_like(mat_v)
        above_mat[1:, :] = mat_v[:-1, :]
        below_mat = np.full_like(mat_v, MAT_STONE)
        below_mat[:-1, :] = mat_v[1:, :]

        above_open = (above_mat == MAT_EMPTY) | (above_mat >= MAT_STEAM) | (above_mat == MAT_WATER)
        above_empty = (above_mat == MAT_EMPTY) | (above_mat >= MAT_STEAM)

        # STONE: sedimentary strata + crisp sunlit rim highlight
        is_stone = mat_v == MAT_STONE
        if np.any(is_stone):
            rgb[is_stone] *= self.__strata_shade[is_stone]
            stone_rim = is_stone & above_empty
            if np.any(stone_rim):
                rgb[stone_rim] = rgb[stone_rim] * 1.24 + np.array([18.0, 20.0, 18.0], dtype=np.float32)
            stone_wet = is_stone & (above_mat == MAT_WATER)
            if np.any(stone_wet):
                rgb[stone_wet] = rgb[stone_wet] * 0.78 + np.array([8.0, 26.0, 32.0], dtype=np.float32)

        # SOIL: rich darker moist earth + warm grassy top rim
        is_soil = mat_v == MAT_SOIL
        if np.any(is_soil):
            moist_soil = is_soil & (life_v > 0)
            if np.any(moist_soil):
                rgb[moist_soil] *= 0.84
            soil_rim = is_soil & above_empty
            if np.any(soil_rim):
                rgb[soil_rim] = rgb[soil_rim] * 0.70 + np.array([28.0, 68.0, 24.0], dtype=np.float32)

        # OBSIDIAN: gleaming volcanic glass + radiant cooling violet-magenta glow!
        is_obs = mat_v == MAT_OBSIDIAN
        obs_hot = is_obs & (life_v > 0)
        if np.any(obs_hot):
            heat = np.clip(life_v[obs_hot].astype(np.float32) / 84.0, 0.0, 1.0)[:, np.newaxis]
            violet = np.array([204.0, 68.0, 255.0], dtype=np.float32)
            hot_core = np.array([248.0, 174.0, 255.0], dtype=np.float32)
            glow_col = violet * (1.0 - heat * 0.45) + hot_core * (heat * 0.45)
            rgb[obs_hot] = rgb[obs_hot] * (1.0 - heat) + glow_col * heat
        obs_rim = is_obs & above_empty & (life_v == 0)
        if np.any(obs_rim):
            rgb[obs_rim] += np.array([26.0, 22.0, 44.0], dtype=np.float32)

        # WATER: depth shading, animated shimmer ripples & sparkling white-cyan waterfall foam!
        is_water = mat_v == MAT_WATER
        if np.any(is_water):
            shimmer = (0.88 + 0.16 * np.sin(self.__gx * 0.55 + now * 3.8 + self.__gy * 0.85)).astype(np.float32)
            rgb[is_water] *= shimmer[is_water, np.newaxis]
            water_surf = is_water & above_empty
            if np.any(water_surf):
                rgb[water_surf] += np.array([34.0, 58.0, 32.0], dtype=np.float32)
            water_foam = is_water & (((life_v & _WATER_FOAM_BIT) != 0) | (below_mat == MAT_EMPTY))
            if np.any(water_foam):
                foam_pulse = (0.68 + 0.32 * np.sin(self.__gy * 1.9 - now * 11.0 + self.__gx * 0.7)).astype(np.float32)
                f = foam_pulse[water_foam, np.newaxis]
                foam_col = np.array([224.0, 252.0, 255.0], dtype=np.float32)
                rgb[water_foam] = rgb[water_foam] * (1.0 - f * 0.76) + foam_col * (f * 0.76)

        # LAVA: incandescent pulsing molten core & deep crimson crust!
        is_lava = mat_v == MAT_LAVA
        if np.any(is_lava):
            pulse = (0.5 + 0.5 * np.sin(self.__gx * 0.8 + self.__gy * 0.6 - now * 4.2 + var_v * 1.4)).astype(np.float32)
            p = pulse[is_lava, np.newaxis]
            c_crust = np.array([212.0, 40.0, 12.0], dtype=np.float32)
            c_core = np.array([255.0, 220.0, 60.0], dtype=np.float32)
            rgb[is_lava] = c_crust * (1.0 - p) + c_core * p
            lava_surf = is_lava & above_open
            if np.any(lava_surf):
                rgb[lava_surf] += np.array([24.0, 30.0, 10.0], dtype=np.float32)

        # PLANT: sunlit vibrant canopy tips vs deeper woody stems
        is_plant = mat_v == MAT_PLANT
        if np.any(is_plant):
            plant_tip = is_plant & above_empty
            if np.any(plant_tip):
                rgb[plant_tip] += np.array([24.0, 36.0, 12.0], dtype=np.float32)
            plant_trunk = is_plant & (above_mat == MAT_PLANT) & (below_mat == MAT_PLANT)
            if np.any(plant_trunk):
                rgb[plant_trunk] = rgb[plant_trunk] * 0.68 + np.array([28.0, 16.0, 8.0], dtype=np.float32)

        # FLOWER: crisp jewel blossoms
        is_flower = mat_v == MAT_FLOWER
        if np.any(is_flower):
            rgb[is_flower] = _FLOWER_COLORS[life_v[is_flower] & 3]

        # CRYSTAL: cyan-aqua vs amethyst-magenta facets with animated diamond twinkle!
        is_crys = mat_v == MAT_CRYSTAL
        if np.any(is_crys):
            is_amethyst = is_crys & ((life_v & 1) == 1)
            if np.any(is_amethyst):
                rgb[is_amethyst] = np.array([224.0, 88.0, 255.0], dtype=np.float32) + (var_v[is_amethyst, np.newaxis] * 8.0)
            glint = np.sin(self.__gx * 1.7 + self.__gy * 2.3 + now * 4.8) > 0.78
            crys_glint = is_crys & glint
            if np.any(crys_glint):
                rgb[crys_glint] = np.array([248.0, 254.0, 255.0], dtype=np.float32)

        # FIRE: vibrant white-yellow core -> fierce orange -> crimson tips
        is_fire = mat_v == MAT_FIRE
        if np.any(is_fire):
            ft = np.clip(life_v[is_fire].astype(np.float32) / 26.0, 0.0, 1.0)[:, np.newaxis]
            c_red = np.array([218.0, 36.0, 10.0], dtype=np.float32)
            c_org = np.array([255.0, 140.0, 22.0], dtype=np.float32)
            c_hot = np.array([255.0, 246.0, 160.0], dtype=np.float32)
            rgb[is_fire] = np.where(
                ft < 0.5,
                c_red * (1.0 - ft * 2.0) + c_org * (ft * 2.0),
                c_org * (1.0 - (ft - 0.5) * 2.0) + c_hot * ((ft - 0.5) * 2.0),
            )

        # EMBER: flickering hot gold sparks
        is_ember = mat_v == MAT_EMBER
        if np.any(is_ember):
            et = np.clip(life_v[is_ember].astype(np.float32) / 24.0, 0.25, 1.0)[:, np.newaxis]
            rgb[is_ember] = np.array([255.0, 206.0, 74.0], dtype=np.float32) * et + np.array([40.0, 10.0, 0.0], dtype=np.float32)

        # Composite opaque solids + slightly glass-like water/ice onto canvas (in-place!)
        solid_opaque = (
            (mat_v != MAT_EMPTY)
            & (mat_v != MAT_STEAM)
            & (mat_v != MAT_CLOUD)
            & (mat_v != MAT_WATER)
            & (mat_v != MAT_ICE)
        )
        canvas[solid_opaque] = rgb[solid_opaque]

        if np.any(is_water):
            canvas[is_water] = canvas[is_water] * 0.14 + rgb[is_water] * 0.86
        is_ice = mat_v == MAT_ICE
        if np.any(is_ice):
            canvas[is_ice] = canvas[is_ice] * 0.16 + rgb[is_ice] * 0.84

        # Translucent STEAM alpha-blending (billowy silver-white mist tinted by horizon)
        is_steam = mat_v == MAT_STEAM
        if np.any(is_steam):
            sa = np.clip(life_v[is_steam].astype(np.float32) / 38.0, 0.18, 0.78)[:, np.newaxis]
            steam_col = rgb[is_steam] * 0.84 + hor_c * 0.16
            canvas[is_steam] = canvas[is_steam] * (1.0 - sa) + steam_col * sa

        # Translucent CLOUD alpha-blending (sunlit rounded tops, shaded rain-bellied undersides!)
        is_cloud = mat_v == MAT_CLOUD
        if np.any(is_cloud):
            ca = np.clip(0.58 + life_v[is_cloud].astype(np.float32) / 240.0, 0.58, 0.88)[:, np.newaxis]
            cloud_col = rgb[is_cloud].copy()
            # Shade lower cloud belly slightly darker than sunlit top edge
            is_belly = (above_mat == MAT_CLOUD)[is_cloud]
            cloud_col[is_belly] *= 0.80
            if storm > 0.05:
                cloud_col = cloud_col * (1.0 - storm * 0.54) + np.array([54.0, 64.0, 92.0], dtype=np.float32) * (storm * 0.54)
            cloud_col = cloud_col * 0.80 + hor_c * 0.20
            canvas[is_cloud] = canvas[is_cloud] * (1.0 - ca) + cloud_col * ca

        # 3. Fast 1-Pixel Luminous Glow Halo around emissive materials (Noita-style radiance!)
        glow[:] = 0.0
        has_glow = False
        if np.any(is_lava):
            glow[is_lava] = np.array([112.0, 42.0, 6.0], dtype=np.float32)
            has_glow = True
        if np.any(is_fire):
            glow[is_fire] = np.array([94.0, 40.0, 8.0], dtype=np.float32)
            has_glow = True
        if np.any(is_ember):
            glow[is_ember] = np.array([62.0, 30.0, 6.0], dtype=np.float32)
            has_glow = True
        if np.any(obs_hot):
            oh_str = np.clip(life_v[obs_hot].astype(np.float32) / 84.0, 0.0, 1.0)[:, np.newaxis]
            glow[obs_hot] = np.array([64.0, 18.0, 88.0], dtype=np.float32) * oh_str
            has_glow = True
        if np.any(is_crys):
            is_crys_am = is_crys & ((life_v & 1) == 1)
            is_crys_cy = is_crys & ((life_v & 1) == 0)
            if np.any(is_crys_cy):
                glow[is_crys_cy] = np.array([14.0, 52.0, 64.0], dtype=np.float32)
            if np.any(is_crys_am):
                glow[is_crys_am] = np.array([56.0, 16.0, 68.0], dtype=np.float32)
            has_glow = True

        if has_glow:
            canvas[1:, :, :] += glow[:-1, :, :] * 0.44
            canvas[:-1, :, :] += glow[1:, :, :] * 0.44
            canvas[:, 1:, :] += glow[:, :-1, :] * 0.44
            canvas[:, :-1, :] += glow[:, 1:, :] * 0.44

        # 4. Electric Lightning Bolt & Atmospheric Flash Overlay
        if self.__lightning_alpha > 0.02 and self.__lightning_pts:
            la = self.__lightning_alpha
            flash = (la ** 2.0) * 42.0
            canvas += np.array([flash * 0.78, flash * 0.90, flash * 1.15], dtype=np.float32)
            bolt_core = np.array([242.0, 250.0, 255.0], dtype=np.float32) * la
            bolt_halo = np.array([72.0, 168.0, 255.0], dtype=np.float32) * (la * 0.65)
            for bx, by in self.__lightning_pts:
                if 0 <= bx < w and 0 <= by < h:
                    canvas[by, bx] = np.maximum(canvas[by, bx], bolt_core)
                    if bx > 0:
                        canvas[by, bx - 1] += bolt_halo
                    if bx < w - 1:
                        canvas[by, bx + 1] += bolt_halo

        frame = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
        self._led_frame_player.play_frame(frame)

    # ------------------------------------------------------------------
    # MAIN TICK LOOP & METADATA
    # ------------------------------------------------------------------

    def _tick(self):
        self.__tick_num += 1
        self.__time += self.__dt
        self.__sky_phase = (self.__sky_phase + self.__dt / self.__sky_cycle_duration) % 1.0

        self.__update_director()
        self.__step_physics()
        self.__render_frame()

    @classmethod
    def get_id(cls) -> str:
        return 'sand_world'

    @classmethod
    def get_name(cls) -> str:
        return 'Sand World'

    @classmethod
    def get_description(cls) -> str:
        return 'Falling-sand pixel physics ecosystem'
