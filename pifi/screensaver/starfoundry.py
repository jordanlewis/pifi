"""A clockwork factory that stamps stars for the night sky, one at a time."""

import math
import random
from bisect import bisect_right
from itertools import accumulate, pairwise

import numpy as np
from PIL import Image, ImageDraw

from pifi.screensaver.foundryzodiac import Chart, ZODIAC, miniature
from pifi.screensaver.screensaver import Screensaver
from pifi.screensaver.textutils import draw_text


# Artwork and choreography share the same 64 x 32 grid. The right lip of the
# oven, the press die and the launch cup all meet the belt at row 24.
SIZE = (64, 32)
BEAT = 72
ENCORE = 96
INK = '#15182d'
IRON = '#31465a'
STEEL = '#678887'
BRASS = '#dc9654'
HOT = '#ff983d'
GOLD = '#ffcf74'
WHITE = '#fff0be'

# Vertex order is the delivery route. An edge lights when both ends arrive.
FISH = Chart('Flying Fish', ((30, 8), (37, 3), (46, 4), (50, 7), (57, 3), (56, 12), (39, 12)),
             ((0, 1, 2, 3, 4, 5, 3, 6, 0),))
SHIP = Chart('Sailboat', ((42, 2), (42, 8), (33, 8), (30, 10), (36, 14), (49, 14), (56, 10)),
             ((0, 1, 2, 0), (3, 4, 5, 6, 3)))
# The original night-shift commissions are interludes halfway around the zodiac.
ORDERS = (*ZODIAC[:6], FISH, *ZODIAC[6:], SHIP)
SHIFT_STARTS = tuple(accumulate((len(chart.stars) * BEAT + ENCORE for chart in ORDERS), initial=0))


# Cast iron, oxidized edges, brass plumbing and firebrick.
METAL = {
    '.': None, '#': INK, 'o': IRON, '+': STEEL, '=': '#95b3a1',
    'b': '#874b42', 'B': BRASS, 'r': '#ad4939', 'f': HOT, 'w': WHITE,
}


def casting(rows):
    """Paint a transparent machine part from its foundry pattern."""
    image = Image.new('RGBA', (max(map(len, rows)), len(rows)))
    pen = ImageDraw.Draw(image)
    for y, row in enumerate(rows):
        for x, mark in enumerate(row):
            color = METAL[mark]
            if color:
                pen.point((x, y), color)
    return image


OVEN = (
    '..+++++........',  # flared chimney cap
    '..#ooo#........',
    '...+o#.........',
    '...+o#.........',
    '...bb#.........',
    '...+o#.........',
    '..=+++o........',
    '.+ooooboo......',
    '+ooBooob++o....',
    'o+oo++oobB+o...',
    'oo++#ooobbB+o..',
    'o+o#rrbbbbB#+o.',
    'o+#rffffrrr##o.',
    'oo#fwwffffr##o.',
    'o+#fwfffrrr##o.',
    'oB#ffrrrbrb##o.',
    'ob##########oo.',
    'o++++oooooBooo.',
)

PRESS = (
    '.....=+++++++o.',
    '...++oooBooBo#.',
    '..+oo+######o#.',
    '.+oo+#...bBB#..',
    '.+o+#.....o+#..',
    '.+o#...........',
    '.+o#...........',
    '.+o#...........',
    '.+o#...........',
    '.+o#...........',
    '+=++o..........',
)

# The little black cat on the outfeed housing has its own silhouette so the
# two ears and the negative space under its chin survive at panel resolution.
CAT = ('#..#..', '####..', '#w##..', '.###..', '.####.', '.#####')


def ease(value):
    t = max(0.0, min(1.0, value))
    return t * t * (3 - 2 * t)


def flight(t, target):
    """A near-vertical takeoff that curls over into the chosen socket."""
    u = 1 - t
    return (round(u*u*50 + 2*u*t*58 + t*t*target[0]),
            round(u*u*21 - 2*u*t*2 + t*t*target[1]))


def star(pen, x, y, large):
    if large:
        pen.line((x - 2, y, x + 2, y), GOLD)
        pen.line((x, y - 2, x, y + 1), GOLD)
        pen.point((x - 1, y + 2), HOT)
        pen.point((x + 1, y + 2), HOT)
    else:
        pen.point((x, y - 1), GOLD)
        pen.point((x + 1, y), HOT)
    pen.point((x, y), WHITE)


class StarFoundry(Screensaver):
    @classmethod
    def get_id(cls):
        return 'star_foundry'

    @classmethod
    def get_name(cls):
        return 'Star Foundry'

    @classmethod
    def get_description(cls):
        return 'A clockwork press forges the zodiac, a flying fish and a sailboat from stars'

    def _setup(self):
        # A fresh shift can open anywhere on the zodiac during a short rotation.
        opening = random.choice(ZODIAC)
        self.opening_tick = SHIFT_STARTS[ORDERS.index(opening)] + (len(opening.stars) - 2) * BEAT
        # Violet dusk, with the last apricot light pooled behind the roofs.
        self.sky = Image.new('RGB', SIZE)
        sky = ImageDraw.Draw(self.sky)
        for y in range(32):
            depth = min(1, y / 23) ** 1.5
            sky.line((0, y, 63, y), (int(12 + 118*depth), int(18 + 46*depth), int(44 + 48*depth)))
        sky.line((6, 16, 17, 16), '#724263')
        sky.line((10, 15, 20, 15), '#643e60')
        sky.line((53, 18, 63, 18), '#88516a')

        self.works = Image.new('RGBA', SIZE)
        yard = ImageDraw.Draw(self.works)
        yard.polygon([(0, 19), (4, 16), (8, 19), (17, 19), (19, 16), (22, 19),
                      (33, 19), (38, 16), (38, 19), (44, 16), (44, 19), (54, 19),
                      (60, 16), (63, 18), (63, 31), (0, 31)], '#493955')
        for x, y in ((17, 21), (34, 21), (37, 21), (42, 20), (59, 21)):
            yard.line((x, y, x + 1, y), '#b37572')

        yard.rectangle((0, 29, 63, 31), INK)
        for x in (3, 18, 33, 46):
            yard.polygon([(x, 26), (x + 8, 26), (x + 2, 31), (x, 31)], IRON)
            yard.line((x + 1, 27, x + 4, 27), STEEL)
        yard.rounded_rectangle((7, 24, 52, 28), radius=2, fill=INK)
        yard.line((9, 24, 50, 24), STEEL)
        yard.line((10, 28, 49, 28), IRON)
        # Outfeed housing with three cooling slots and a pressure lamp.
        yard.rectangle((56, 23, 63, 31), IRON)
        yard.line((55, 23, 63, 23), STEEL)
        for x in (58, 60, 62):
            yard.line((x, 26, x, 28), INK)
        oven = casting(OVEN)
        self.works.alpha_composite(oven, (0, 9))
        self.works.alpha_composite(casting(PRESS), (16, 13))
        self.cat = casting(CAT)
        self.nameplates = {}
        for chart in ZODIAC:
            width = len(chart.name) * 4 + 3
            plate = np.full((7, width, 3), (29, 35, 49), dtype=np.uint8)
            draw_text(plate, chart.name, 2, 1, (255, 205, 135), width, 7)
            self.nameplates[chart.name] = Image.fromarray(plate)

    def _classic_constellation(self, pen, chart, delivered, age, phase):
        is_fish = chart is FISH
        # Allow the last star to settle before the drawing leaves the paper.
        life = ease((age - 8) / 18)
        travel = ease((age - 28) / 66)
        if not is_fish:
            travel *= 1.3  # Carry the wake beyond the right edge.
        points = []
        for x, y in chart.stars:
            if is_fish:
                tail = max(0, (x - 46) / 11)
                dx = -61 * travel - life * tail * (1 + math.sin(age * 0.21))
                dy = life * (math.sin(age * 0.12 + x * 0.14) * (1 + tail))
            else:
                dx = 36 * travel
                dy = life * math.sin(age * 0.14 + x * 0.08)
            points.append((round(x + dx), round(y + dy)))

        # A wash of color appears inside the finished outline. The joints
        # stay visible as stars while the fish swims or the sail fills.
        if life > 0:
            if is_fish:
                wash = (int(20 + 9*life), int(26 + 76*life), int(52 + 65*life))
                pen.polygon([points[i] for i in (0, 1, 2, 3, 6)], wash)
                pen.polygon([points[i] for i in (3, 4, 5)], wash)
                nx, ny = points[0]
                pen.polygon([points[0], (nx + 10, ny + 1), points[3], points[6]], '#467d8c')
                pen.line((nx + 4, ny - 1, nx + 5, ny - 1), INK)
                pen.point((nx + 5, ny - 1), WHITE)
                pen.line((nx + 8, ny - 1, nx + 7, ny + 1), '#88d4b1')
                pen.line((nx + 12, ny, nx + 10, ny + 2), '#88d4b1')
            else:
                pen.polygon(points[0:3], (int(35 + 159*life), int(32 + 68*life), 91))
                pen.polygon(points[3:], (int(44 + 79*life), 51, 78))
                mx, my = points[0]
                pen.polygon([(mx + 2, my + 1), (mx + 2, my + 6), (mx + 9, my + 6)], GOLD)
                pen.line((mx + 1, my, mx + 3, my - 1), HOT)
                for i in range(3):
                    x, y = points[4]
                    pen.line((x - 6 - i*4, y + 1 + i % 2, x - 4 - i*4, y + 1 + i % 2), STEEL)

        self._draw_chart(pen, chart, points, delivered, phase, age, life)
        if not is_fish and delivered == len(chart.stars):
            x, y = points[1]
            pen.line((x, y, x, y + 2), STEEL)

    @staticmethod
    def _draw_chart(pen, chart, points, delivered, phase, age, life: float = 0):
        for stroke in chart.strokes:
            for a, b in pairwise(stroke):
                newest = max(a, b)
                if newest >= delivered:
                    continue
                start = points[newest]
                end = points[min(a, b)]
                color = '#88d4c4' if life else '#648598'
                if newest == delivered - 1 and phase < 9 and age < 9:
                    progress = ease((phase + 1) / 9)
                    end = tuple(round(p + (q-p)*progress) for p, q in zip(start, end))
                    color = GOLD
                pen.line((start, end), color)
        for x, y in points[:delivered]:
            pen.point((x, y), WHITE)

    def _sky_figure(self, frame, chart: Chart, delivered, phase, age):
        pen = ImageDraw.Draw(frame)
        if chart.paint is None:
            self._classic_constellation(pen, chart, delivered, age, phase)
            return frame

        # Hold the complete map in view, then crossfade its threads into ink.
        reveal = ease((age - 22) / 12)
        if reveal == 0:
            self._draw_chart(pen, chart, chart.stars, delivered, phase, age)
            return frame
        picture = frame.copy()
        cel = ((age - 22) // 2) % 24
        figure = miniature(chart.paint, cel)
        lift = round(18 * ease((age - 75) / 20))
        picture.paste(figure, (28, 1 - lift), figure)
        if reveal < 1:
            self._draw_chart(pen, chart, chart.stars, delivered, phase, age)
            return Image.blend(frame, picture, reveal)
        return picture

    def _machinery(self, frame, tick, phase, target):
        pen = ImageDraw.Draw(frame)
        running = target is not None
        # Steam purls away from the stack. Each puff opens up and dissolves.
        for i in range(4):
            t = ((tick + 15*i) % 60) / 60
            x = round(4 + t*t*16)
            y = round(9 - 8*t)
            r = round(2*t)
            color = (int(114 - 88*t), int(101 - 73*t), int(115 - 62*t))
            pen.ellipse((x-r, y-1, x+r+1, y), color)
        frame.paste(self.works, (0, 0), self.works)
        for i in range(5):
            x = 3 + i
            y = 23 - round(1.2 * math.sin(tick*0.32 + i*1.9))
            pen.line((x, 24, x, y), GOLD)
        # Rollers and the exposed flywheel have eccentric brass crank pins.
        for x in (12, 21, 30, 39, 48):
            pen.line((x + (tick//2) % 4, 26, x + (tick//2) % 4 + 1, 26), IRON)
        pen.ellipse((0, 24, 8, 32), fill=IRON, outline=BRASS)
        cx = 4 + round(2.6 * math.cos(tick * 0.22))
        cy = 28 + round(2.6 * math.sin(tick * 0.22))
        pen.line((cx, cy, 12, 28), STEEL)
        pen.point((cx, cy), GOLD)

        if target is not None:
            self._workpiece(pen, phase, target)
        stroke = 0
        if running:
            stroke = round(4 * (ease((phase - 15) / 4) - ease((phase - 23) / 7)))
        pen.rectangle((26, 17, 27, 18 + stroke), STEEL)
        pen.rectangle((24, 18 + stroke, 30, 19 + stroke), IRON)
        pen.line((24, 19 + stroke, 30, 19 + stroke), BRASS)

        # The spring compresses under load and overshoots as the star leaves.
        dip = 0
        if running:
            dip = round(2*ease((phase - 45) / 5) - 4*ease((phase - 50) / 2)
                        + 2*ease((phase - 52) / 7))
        pen.line([(49, 29), (52, 28), (48, 26 + dip), (51, 25 + dip)], STEEL)
        pen.line([(47, 23 + dip), (48, 24 + dip), (52, 24 + dip), (53, 23 + dip)], BRASS)

        frame.paste(self.cat, (56, 17), self.cat)
        pen.line([(60, 22), (62, 21), (63, 19), (62, 18 + round(math.sin(tick*0.09)))], INK)
        if tick % 96 < 4 or (running and 52 <= phase < 65):
            pen.point((57, 19), INK)
            if running and 52 <= phase < 65:
                pen.point((57, 18), GOLD)
        pen.point((57, 25), GOLD if running and phase >= 45 else '#986059')

    def _workpiece(self, pen, phase, target: tuple[int, int]):
        if phase < 20:
            x = round(9 + 18 * ease(phase / 15))
            pen.rectangle((x-2, 22, x+2, 23), HOT)
            pen.line((x-1, 21, x+1, 21), GOLD)
        elif phase < 29:
            # Two fans of hot scale fly from under the die on impact.
            t = (phase - 20) / 9
            for side in (-1, 1):
                x = round(27 + side * (4 + 5*t))
                y = round(22 - 10*t*(1-t))
                pen.point((x, y), GOLD)
                pen.point((x + side, y + 2), HOT)
            pen.line((25, 23, 29, 23), WHITE)
        elif phase < 52:
            x = round(27 + 23 * ease((phase - 29) / 17))
            y = 21 + round(2 * ease((phase - 45) / 5))
            pen.line((x-2, 24, x+2, 24), BRASS)
            star(pen, x, y, True)
        elif phase < 70:
            t = (phase - 52) / 18
            for lag, color in ((0.17, '#97616a'), (0.09, HOT)):
                pen.line((flight(max(0, t-lag), target), flight(t, target)), color)
            x, y = flight(t, target)
            star(pen, x, y, t < 0.85)
        else:
            star(pen, *target, True)

    def _tick(self):
        tick = self.get_last_tick() + self.opening_tick
        cycle_tick = tick % SHIFT_STARTS[-1]
        shift = bisect_right(SHIFT_STARTS, cycle_tick) - 1
        chart = ORDERS[shift]
        local = cycle_tick - SHIFT_STARTS[shift]
        production = len(chart.stars) * BEAT
        count, phase = divmod(min(local, production), BEAT)
        frame = self.sky.copy()
        pen = ImageDraw.Draw(frame)
        for i, (x, y) in enumerate(((1, 3), (17, 6), (22, 2), (25, 10), (48, 1), (61, 6), (59, 13))):
            v = round(80 + 22 * math.sin(tick * 0.06 + i))
            pen.point((x, y), (v, v, v + 30))
        age = local - production
        frame = self._sky_figure(frame, chart, count, local % BEAT, age)
        self._machinery(frame, tick, phase, chart.stars[count] if count < len(chart.stars) else None)
        if 0 <= age < ENCORE - 4 and chart.paint is not None:
            plate = self.nameplates[chart.name]
            frame.paste(plate, (32 - plate.width // 2, 25))
        if frame.size != (self._width, self._height):
            scale_filter = Image.Resampling.BOX if self._width < 64 or self._height < 32 else Image.Resampling.NEAREST
            frame = frame.resize((self._width, self._height), scale_filter)
        self._led_frame_player.play_frame(np.asarray(frame))
