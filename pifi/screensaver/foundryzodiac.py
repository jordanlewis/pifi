"""Star Foundry's zodiac charts and their 32 x 16 illuminated miniatures."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from PIL import Image, ImageDraw, ImageOps


CREAM = '#fff1c2'
GOLD = '#ffbf63'
INK = '#30253e'
AQUA = '#86e4da'
COPPER = '#b96352'


def sprite(shadow, body, light, *rows):
    palette = {'s': shadow, 'x': body, '+': light, 'w': CREAM, '*': GOLD, '#': INK}
    im = Image.new('RGBA', (max(map(len, rows)), len(rows)))
    pen = ImageDraw.Draw(im)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != '.':
                pen.point((x, y), palette[ch])
    return im


RAM = sprite('#8c708a', '#d0b7a2', '#f6e3bb',
    '.....****',
    '....*sssw*..+++.+++',
    '...*s**s*w.++++x++++',
    '...+**ss*w+++++++xx++',
    '..+++***sxxxxxxx+++xx',
    '.+#+x..ssxxxxsxxxxxxs',
    '++++s...xsssssxxxsss',
    '.ss.....ss....ss..s')

BULL = sprite('#854952', '#ce7053', '#efad73',
    'w................w',
    'ww..............ww',
    '.w*............*w',
    '..***..++++..***',
    '...s**+xxxx+**s',
    '.xxxx+xxxxxx+xxxx',
    '..sssx+xxxx+xsss',
    '.....x#wxxw#x',
    '.....sxxxxxxs',
    '......sxxxxs',
    '......++xx++',
    '......+#++#+',
    '.......ssss')

TWIN = sprite('#585384', '#9b8ac6', '#f4c285',
    '..***..',
    '.sxx*..',
    '.s++#+.',
    '..+++..',
    '...x...',
    '..xxx..',
    '.+xxxs.',
    '+.sxss+',
    '..sxs..',
    '..x.x..',
    '.s..s..')

CRAB = sprite('#9f4b64', '#ee786b', '#ffa782',
    '..w...w..',
    '..#...#..',
    '.+++++xx.',
    '++xxxxxxx',
    'xx+xxxxx+',
    '.sssssss.')

LION = sprite('#974559', '#e28352', '#ffd079',
    '....xxxxx.....',
    '..xxxxx++xx...',
    '.xs+xxx+xxsx..',
    'xx++x++++x++x.',
    'xxx+++++++xxx.',
    'sxx+#+x+#+xxs.',
    '.xx+++x+++xs..',
    '.xsx+x#x+xxs..',
    '..sx+www+xs...',
    '...sx+++xs....',
    '....sxxss.....',
    '.....ss.......')

MAIDEN = sprite('#565a90', '#9c9ccc', '#d6c9e0',
    '....***...',
    '...**+++..',
    '...*s+#+..',
    '...*s++++.',
    '..**..++..',
    '..*..sxx..',
    '.*..sx+xx.',
    '.*..sx++x+',
    '*...sxx+..',
    '...sxxx+..',
    '..sxxx+x..',
    '.sxxx+xx+.',
    'ssxx++++++')

GOAT = sprite('#5c769f', '#55b9b8', '#a4e0cb',
    '......*..*',
    '.....**.**',
    '....**.**',
    '....x+*+..++',
    '...+++++++s',
    '..+#++++xs',
    '.+++++xxxs',
    '..ss.xxx+x.....++',
    '...s..+xx++++++xs',
    '......+xxxxxxxs',
    '.......xssssss',
    '......xs....s',
    '.....x.....s')

JUG = sprite('#985064', '#db8165', '#f7bb83',
    '.....++++++...',
    '.....sxxxxs...',
    '..xx..xxxx....',
    '.x..xx+++++...',
    '.x..+xxxx++x..',
    '..xx+xxxxx++x.',
    '...+w*w*w*++x.',
    '...x*x*x*x+xs.',
    '....xxxxxxxs..',
    '.....ssssss...')

FISH = sprite('#437ca6', '#6ac9c2', '#aff3cf',
    '....++.....+',
    '..++++xx..++',
    '.+#++++xxxxx',
    '+++xxxxxxxss',
    '..xxxxxss.ss',
    '....ss.....s')


def aries(im, t):
    stride = round(math.sin(t) * 2)
    lift = round(abs(math.sin(t)))
    d = ImageDraw.Draw(im)
    for x, foot in ((13, -stride), (16, stride), (22, stride), (25, -stride)):
        d.line((x, 9-lift, x+foot, 13-lift), '#ba9e96')
        d.point((x+foot, 14-lift), GOLD)
    im.alpha_composite(RAM, (4, 2-lift))


def taurus(im, t):
    nod = round(max(0, math.sin(t)))
    im.alpha_composite(BULL, (7, 1+nod))
    d = ImageDraw.Draw(im)
    breath = (t / math.tau) % 1
    for x, direction in ((13, -1), (18, 1)):
        reach = round(6 * breath)
        y = 12 + nod - round(3*breath)
        d.line((x+direction*reach, y, x+direction*(reach+1), y-1), '#a198aa')


def gemini(im, t):
    sway = round(1.3 * math.sin(t))
    im.alpha_composite(TWIN, (5, 2+sway))
    im.alpha_composite(ImageOps.mirror(TWIN), (20, 2-sway))
    d = ImageDraw.Draw(im)
    d.line([(11, 9+sway), (15, 8), (20, 9-sway)], GOLD)
    d.point((15, 6-round(math.cos(t)*2)), CREAM)


def cancer(im, t):
    step = round(math.sin(t))
    d = ImageDraw.Draw(im)
    for side in (-1, 1):
        def p(x, y):
            return 15 + side*x, y
        for i in range(3):
            d.line([p(3, 8+i), p(6+i, 7+i*2), p(9+i+step*(-1)**i, 9+i*2)], '#ef9776')
        d.line([p(4, 8), p(8, 6), p(9, 4)], '#de7065', width=2)
        d.polygon([p(7, 3), p(9, 1+step), p(9, 4), p(11, 3), p(12, 1),
                   p(12, 4), p(10, 6), p(8, 5)], '#ff9474')
        d.point(p(12, 1), CREAM)
    im.alpha_composite(CRAB, (11, 5))


def leo(im, t):
    d = ImageDraw.Draw(im)
    reach = round(1.5 * math.sin(t))
    # Tail curls behind the haunch before the mane is laid over the body.
    d.line([(21, 10), (25, 9), (26+reach, 6), (26+reach, 4)], '#eda05e', width=2)
    d.ellipse((25+reach, 2, 28+reach, 5), '#bc6550')
    d.ellipse((12, 6, 24, 12), '#e6a25b')
    for x, foot in ((14, reach), (20, -reach)):
        d.line((x, 11, x+foot, 14), '#c48857', width=2)
    im.alpha_composite(LION, (3, 1))


def virgo(im, t):
    im.alpha_composite(MAIDEN, (5, 2))
    d = ImageDraw.Draw(im)
    sway = round(2 * math.sin(t))
    d.line((13, 10, 18, 8), '#eac3aa')
    # A sheaf of ripe wheat leaning into the maiden's hand.
    for x, top in ((17, 4), (21, 1), (25, 3)):
        tip = x + sway
        d.line((17, 14, tip, top), '#c9b47c')
        for i in range(3):
            j = round(tip + (17-tip)*i/9)
            d.line((j-1, top+i*2, j, top+i*2+1), GOLD)
            d.point((j+1, top+i*2-1), CREAM)


def libra(im, t):
    tilt = round(2.4 * math.sin(t))
    d = ImageDraw.Draw(im)
    d.polygon([(12, 14), (15, 11), (17, 11), (20, 14)], COPPER)
    d.line((16, 3, 16, 12), GOLD)
    d.line([(4, 4-tilt), (16, 3), (27, 4+tilt)], GOLD)
    d.point((16, 2), CREAM)
    for x, y in ((5, 4-tilt), (26, 4+tilt)):
        d.line([(x-4, y+6), (x, y), (x+4, y+6)], '#92c6c1')
        d.polygon([(x-4, y+6), (x+4, y+6), (x+2, y+8), (x-2, y+8)], COPPER)
        d.line((x-4, y+6, x+4, y+6), CREAM)


def scorpio(im, t):
    curl = round(2 * math.sin(t))
    d = ImageDraw.Draw(im)
    for x in (10, 13, 16):
        d.line([(x, 10), (x+2, 13), (x+1, 14)], '#ac87b0')
    tail = [(16, 10), (20, 11), (24, 9), (26, 6), (25, 3), (22, 2), (20+curl, 3)]
    d.line(tail, '#c47791', width=3)
    for x, y in tail:
        d.point((x, y-1), '#fac0a5')
    d.polygon([(20+curl, 2), (19+curl, 3), (18+curl, 6), (21+curl, 4)], GOLD)
    d.ellipse((7, 7, 18, 12), '#b45f81')
    for x in (10, 13, 16):
        d.line((x, 8, x+1, 10), '#e9999a')
    for y, offset in ((6, -1), (12, 1)):
        d.line([(9, 9), (5, y), (2, y+offset)], '#db8592', width=2)
        d.line([(5, y), (3, y-offset), (1, y-offset)], '#f7ba9b')
    d.point((8, 8), CREAM)


def sagittarius(im, t):
    d = ImageDraw.Draw(im)
    phase = t / math.tau
    draw = min(1, phase / 0.65)
    grip = round(11 - 7*draw) if phase < 0.72 else 12
    d.line([(8, 1), (13, 2), (16, 5), (17, 8), (16, 11), (13, 14), (8, 15)],
           '#da965e', width=2)
    d.line([(8, 1), (grip, 8), (8, 15)], '#aed2ca')
    x = grip if phase < 0.72 else round(4 + 46*(phase-0.72)/0.28)
    d.line((x, 8, x+14, 8), GOLD)
    d.polygon([(x+11, 6), (x+16, 8), (x+11, 10)], CREAM)
    d.line([(x-2, 6), (x, 8), (x-2, 10)], '#ed8e85')


def capricorn(im, t):
    flick = round(2 * math.sin(t))
    d = ImageDraw.Draw(im)
    d.polygon([(17, 11), (21, 8), (25, 7+flick), (29, 3+flick), (28, 7+flick),
               (26, 9+flick), (30, 11+flick), (26, 12+flick), (22, 10), (18, 12)], '#57b6b4')
    d.line([(21, 9), (24, 8+flick), (28, 4+flick)], '#b0f0cd')
    im.alpha_composite(GOAT, (2, 1))


def aquarius(im, t):
    im.alpha_composite(JUG.rotate(37, Image.Resampling.NEAREST, expand=True), (8, -1))
    d = ImageDraw.Draw(im)
    # The lip faces left. Drops break from the stream at regular intervals.
    for i in range(8):
        u = (i/8 + t/math.tau) % 1
        x = round(15 - 12*u)
        y = round(3 - 2*math.sin(math.pi*u) + 12*u*u)
        d.line((x, y, x-1, y+1), AQUA if i % 2 else '#5b9dc1')


def pisces(im, t):
    drift = round(2 * math.sin(t))
    rise = round(math.cos(t))
    im.alpha_composite(FISH, (4-drift, 2+rise))
    im.alpha_composite(ImageOps.mirror(FISH), (16+drift, 8-rise))
    d = ImageDraw.Draw(im)
    d.point((2-drift, 3+rise), AQUA)
    d.point((29+drift, 9-rise), AQUA)


type Point = tuple[int, int]
type Painter = Callable[[Image.Image, float], None]


@dataclass(frozen=True)
class Chart:
    name: str
    stars: tuple[Point, ...]
    strokes: tuple[tuple[int, ...], ...]
    paint: Painter | None = None


@cache
def miniature(paint: Painter, cel: int) -> Image.Image:
    im = Image.new('RGBA', (32, 16))
    paint(im, math.tau * cel / 24)
    return im


# Selected star positions projected and rounded onto the panel (east left,
# north up). Branches share vertex indices so the press mints each star once.
# Map source: D3-Celestial, Olaf Frohn. See docs/licenses/d3-celestial.txt.
ZODIAC = (
    Chart('Aries', ((30, 2), (50, 8), (56, 12), (57, 14)),
          ((0, 1, 2, 3),), aries),
    Chart('Taurus', ((34, 5), (43, 7), (45, 7), (44, 6), (35, 2), (54, 10), (48, 12), (52, 14)),
          ((0, 1, 2, 3, 4), (2, 5, 6), (5, 7)), taurus),
    Chart('Gemini', ((54, 8), (47, 6), (41, 3), (36, 2), (34, 4), (39, 8), (48, 12), (47, 14), (40, 12)),
          ((0, 1, 2, 3, 4, 5, 6, 7), (5, 8)), gemini),
    Chart('Cancer', ((34, 13), (40, 9), (41, 6), (39, 2), (54, 14)),
          ((0, 1, 2, 3), (1, 4)), cancer),
    Chart('Leo', ((52, 14), (53, 10), (50, 7), (37, 7), (30, 12), (37, 11), (50, 4), (56, 2), (58, 4)),
          ((0, 1, 2, 3, 4, 5, 0), (2, 6, 7, 8)), leo),
    Chart('Virgo', ((58, 4), (57, 7), (49, 9), (44, 11), (42, 14), (30, 11), (46, 2), (36, 7), (30, 7)),
          ((0, 1, 2, 3, 4, 5), (2, 6), (3, 7, 8)), virgo),
    Chart('Libra', ((48, 12), (54, 6), (43, 2), (35, 5), (34, 14)),
          ((0, 1, 2, 3, 4), (1, 3)), libra),
    Chart('Scorpio', ((54, 5), (53, 3), (52, 2), (48, 5), (44, 12), (43, 14), (35, 14), (34, 13), (36, 11)),
          ((0, 1, 2), (1, 3, 4, 5, 6, 7, 8)), scorpio),
    Chart('Sagittarius', ((40, 7), (49, 10), (54, 11), (47, 14), (35, 10), (34, 8), (37, 7), (38, 3), (37, 2), (34, 2), (46, 6)),
          ((0, 1, 2, 3, 4, 5, 6, 0), (6, 7, 8, 9, 6), (10, 1), (0, 10)), sagittarius),
    Chart('Capricorn', ((55, 2), (52, 6), (46, 14), (37, 10), (32, 5), (43, 6)),
          ((0, 1, 2, 3, 4, 5, 0),), capricorn),
    Chart('Aquarius', ((58, 8), (50, 6), (45, 2), (41, 2), (37, 7), (33, 8), (35, 14), (45, 10), (42, 2), (30, 13)),
          ((0, 1, 2, 3, 4, 5, 6), (1, 7), (3, 8), (5, 9)), aquarius),
    # Widen both loops by a few pixels so the two fish remain distinct.
    Chart('Pisces', ((40, 5), (41, 1), (37, 3), (37, 8), (33, 14), (42, 11), (51, 10), (56, 9), (57, 13), (52, 14)),
          ((0, 1, 2, 0, 3, 4, 5, 6, 7, 8, 9, 6),), pisces),
)
