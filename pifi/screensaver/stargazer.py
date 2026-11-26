import math
import random
import threading
import time

import numpy as np

from pifi.config import Config
from pifi.screensaver.screensaver import Screensaver

_F = np.float32

# Each level is drawn at _ZOOM times the display resolution, and contains the
# next level shrunk by _ZOOM. Zooming a level from 1x to _ZOOM x therefore lands
# pixel-for-pixel on the next level at 1x.
_ZOOM = 8
_NUM_LEVELS = 8

# Scenes are authored in a 512x256 "design" coordinate space.
_DESIGN_W = 512.0
_DESIGN_H = 256.0

# Galaxy geometry: disc rotation, inclination squash, and spiral winding.
_GAL_ROT = -0.38
_GAL_Q = 0.52
_GAL_B = 2.4
_GAL_R0 = 10.0

# Solar system: an orrery seen at a tilt. Its light has to die away before the
# edge of the frame, because from the galaxy this whole scene is a single star.
_SUN_X, _SUN_Y, _SUN_R = 120.0, 128.0, 24.0
_ORBIT_Q = 0.45
_EARTH_R = 88.0  # In planet-level design units; _EARTH_R / _ZOOM in the solar scene.

_CITY_ROT = 0.21

# Stargazer anatomy, in picnic-level design units.
_HEAD_RX, _HEAD_RY = 9.5, 12.0
_EYE_DX, _EYE_DY = 4.3, -1.5
_EYE_HW = 2.4
_IRIS_R = 1.42
_PUPIL_R = 0.66

_TWINKLE_OMEGA = 2.0 * math.pi / 1.9

_SKIN_TONES = [
    (0.97, 0.78, 0.64),
    (0.90, 0.66, 0.50),
    (0.76, 0.53, 0.38),
    (0.55, 0.36, 0.25),
]
_HAIR_COLORS = [
    (0.10, 0.07, 0.06),
    (0.28, 0.16, 0.08),
    (0.72, 0.52, 0.24),
    (0.55, 0.19, 0.10),
    (0.07, 0.07, 0.10),
]
_IRIS_COLORS = [
    (0.20, 0.48, 0.90),
    (0.22, 0.62, 0.36),
    (0.62, 0.42, 0.14),
    (0.42, 0.25, 0.12),
    (0.42, 0.56, 0.66),
]
_SHIRT_COLORS = [
    ((0.92, 0.90, 0.84), (0.12, 0.18, 0.42)),
    ((0.95, 0.78, 0.22), (0.85, 0.42, 0.10)),
    ((0.30, 0.62, 0.60), (0.92, 0.92, 0.86)),
    ((0.80, 0.30, 0.34), (0.95, 0.85, 0.80)),
]


def _sstep(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _over(img, color, alpha):
    """Alpha-composite color (a tuple or an (h, w, 3) array) over img in place."""
    alpha = np.asarray(alpha, dtype=_F)
    img += (np.asarray(color, dtype=_F) - img) * alpha[..., None]


def _add(img, color, amount):
    img += np.asarray(amount, dtype=_F)[..., None] * np.asarray(color, dtype=_F)


def _vnoise(lat, x, y):
    """Smooth value noise in [0, 1], sampled at arbitrary coordinates.

    lat is a square power-of-two lattice of random values that tiles. Because
    the noise is a pure function of coordinates, any scene built from it can
    be re-rendered at any zoom and stay consistent with itself.
    """
    m = lat.shape[0] - 1
    xf = np.floor(x)
    yf = np.floor(y)
    tx = x - xf
    ty = y - yf
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)
    xi = xf.astype(np.int64) & m
    yi = yf.astype(np.int64) & m
    xj = (xi + 1) & m
    yj = (yi + 1) & m
    a = lat[yi, xi]
    b = lat[yi, xj]
    c = lat[yj, xi]
    d = lat[yj, xj]
    top = a + (b - a) * tx
    bot = c + (d - c) * tx
    return top + (bot - top) * ty


def _fbm(lat, x, y, octaves=4) -> np.ndarray:
    total = 0.5 * _vnoise(lat, x, y)
    amp = 0.25
    norm = 0.5
    f = 2.0
    for o in range(1, octaves):
        total = total + amp * _vnoise(lat, x * f + 19.7 * o, y * f + 7.3 * o)
        norm += amp
        amp *= 0.5
        f *= 2.0
    return total / norm


def _seg(x, y, ax, ay, bx, by):
    """Distance to segment a-b, and the 0..1 position of the nearest point."""
    px = x - ax
    py = y - ay
    dx = bx - ax
    dy = by - ay
    t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(px - t * dx, py - t * dy), t


class _Canvas:
    """A pixel grid plus the scene coordinates of each pixel center.

    Scenes draw as functions of (x, y), so the same scene code renders a
    whole level, a zoomed-in backdrop for a deeper level, or a tiny window.
    gc / gs optionally collect the cos / sin components of twinkling light.
    """

    def __init__(self, x0, y0, pitch, h, w, gc=None, gs=None):
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.pitch = float(pitch)
        self.h = h
        self.w = w
        self.x = (self.x0 + (np.arange(w, dtype=np.float64) + 0.5) * self.pitch).astype(_F)[None, :]
        self.y = (self.y0 + (np.arange(h, dtype=np.float64) + 0.5) * self.pitch).astype(_F)[:, None]
        self.gc = gc
        self.gs = gs

    def new_image(self):
        return np.zeros((self.h, self.w, 3), dtype=_F)

    def sub(self, ox, oy, k, share_glints=False):
        """The same pixels seen in a parent's coordinates: xp = ox + x * k."""
        return _Canvas(
            ox + self.x0 * k, oy + self.y0 * k, self.pitch * k, self.h, self.w,
            self.gc if share_glints else None, self.gs if share_glints else None,
        )

    def window(self, xa, ya, xb, yb):
        """Sub-canvas covering a scene-coordinate box, or None if off-canvas.

        Returns (slices, canvas); slices index the parent image.
        """
        j0 = max(0, int(math.floor((xa - self.x0) / self.pitch)))
        j1 = min(self.w, int(math.ceil((xb - self.x0) / self.pitch)))
        i0 = max(0, int(math.floor((ya - self.y0) / self.pitch)))
        i1 = min(self.h, int(math.ceil((yb - self.y0) / self.pitch)))
        if j1 <= j0 or i1 <= i0:
            return None
        sl = (slice(i0, i1), slice(j0, j1))
        gc = self.gc[sl] if self.gc is not None else None
        gs = self.gs[sl] if self.gs is not None else None
        return sl, _Canvas(
            self.x0 + j0 * self.pitch, self.y0 + i0 * self.pitch, self.pitch,
            i1 - i0, j1 - j0, gc, gs,
        )

    def blob(self, img, x, y, sigma, color, amp=1.0, twinkle=0.0, phase=0.0):
        """Add a gaussian point of light. twinkle is its relative flicker depth."""
        px = (x - self.x0) / self.pitch
        py = (y - self.y0) / self.pitch
        s = sigma / self.pitch
        if s < 0.5:
            # Sub-pixel lights keep their total energy instead of vanishing.
            amp *= (s / 0.5) ** 2
            s = 0.5
        r = int(3.0 * s) + 1
        j0 = max(0, int(px) - r)
        j1 = min(self.w, int(px) + r + 1)
        i0 = max(0, int(py) - r)
        i1 = min(self.h, int(py) + r + 1)
        if j1 <= j0 or i1 <= i0:
            return
        jj = (np.arange(j0, j1, dtype=_F) + 0.5 - px) ** 2
        ii = (np.arange(i0, i1, dtype=_F) + 0.5 - py) ** 2
        g = (amp * np.exp(-(ii[:, None] + jj[None, :]) / (2.0 * s * s)))[..., None] * np.asarray(color, dtype=_F)
        img[i0:i1, j0:j1] += g
        if twinkle and self.gc is not None and self.gs is not None:
            self.gc[i0:i1, j0:j1] += g * (twinkle * math.cos(phase))
            self.gs[i0:i1, j0:j1] += g * (twinkle * math.sin(phase))


class Stargazer(Screensaver):
    """
    Stargazer — one endless, seamless zoom.

    A spiral galaxy -> a solar system in one of its arms -> a blue planet ->
    the lights of a city on its night side -> a park in that city -> someone
    lying on a picnic blanket, looking up -> their face -> their eye -> and in
    the dark of the pupil, the reflection of the galaxy they are looking at,
    which is where the zoom began. The loop has no cut anywhere.

    How it works: there are eight levels, each painted procedurally at 8x the
    display resolution. Every level contains the next one, shrunk 8x, pasted
    at its zoom target (the last contains the first). Zooming a level from 1x
    to 8x toward that target therefore ends on exactly the next level at 1x,
    and the camera just keeps diving. Frames are resampled from the oversized
    paintings with a summed-area table, so every frame is an exact box-filtered
    (antialiased) view at any fractional zoom, for the cost of a few thousand
    table lookups.

    The scenes are functions of continuous coordinates rather than pixel art,
    which is what keeps the seams invisible: each level uses its parent scene,
    re-rendered 8x closer, as its backdrop. The planet level is the solar
    system scene seen closer; the face and the eye are the picnic scene seen
    8x and 64x closer.

    Stars, city lights, lamps and fireflies twinkle via two extra layers per
    level (the cos and sin components of the flicker). The stargazer's skin,
    hair, eyes and clothes, and the galaxy, planet and city, differ every run.
    """

    def __init__(self, led_frame_player=None):
        super().__init__(led_frame_player)
        self.__builder: threading.Thread | None = None
        self.__cancel = threading.Event()
        self.__build_error: BaseException | None = None

    def _setup(self):
        w, h = self._width, self._height
        self.__W = w * _ZOOM
        self.__H = h * _ZOOM

        self.__level_duration = max(
            1.0, float(Config.get('screensavers.configs.stargazer.level_duration', 9.0))
        )

        # Design-space mapping. The 512x256 design box is fitted inside the
        # canvas and centered; scenes simply continue past its edges.
        self.__s = min(self.__H / _DESIGN_H, self.__W / _DESIGN_W)
        self.__xd0 = _DESIGN_W / 2.0 - self.__W / (2.0 * self.__s)
        self.__yd0 = _DESIGN_H / 2.0 - self.__H / (2.0 * self.__s)

        self.__seed = random.randrange(1 << 30)
        rng = np.random.default_rng(self.__seed)
        self.__lat = rng.random((64, 64), dtype=_F)
        self.__lat2 = rng.random((64, 64), dtype=_F)
        self.__skin = np.array(_SKIN_TONES[rng.integers(len(_SKIN_TONES))], dtype=_F)
        self.__hair = np.array(_HAIR_COLORS[rng.integers(len(_HAIR_COLORS))], dtype=_F)
        self.__iris = np.array(_IRIS_COLORS[rng.integers(len(_IRIS_COLORS))], dtype=_F)
        shirt = _SHIRT_COLORS[rng.integers(len(_SHIRT_COLORS))]
        self.__shirt_a = np.array(shirt[0], dtype=_F)
        self.__shirt_b = np.array(shirt[1], dtype=_F)

        self.__gal_c = math.cos(_GAL_ROT)
        self.__gal_s = math.sin(_GAL_ROT)

        # Zoom targets. Each is snapped to the pixel grid, and the scenes then
        # place their subject at the snapped position so levels line up exactly.
        nominal = [
            self.__galaxy_target(),   # galaxy: a quiet spot beside a spiral arm
            (318.0, 142.0),           # solar system: the blue planet
            (292.0, 136.0),           # planet: a city on the night side
            (306.0, 100.0),           # city: the park
            (262.0, 120.0),           # park: the picnic blanket
            (252.0, 58.0),            # picnic: the stargazer's head
            (256.0 + _EYE_DX * _ZOOM, 128.0 + _EYE_DY * _ZOOM),  # face: an eye
            (256.0, 128.0),           # eye: the pupil
        ]
        # (col, row) of each level's patch in hi-res pixels, then the design
        # coords of the patch's top-left corner and of its center.
        self.__patch_px: list[tuple[int, int]] = []
        self.__origin: list[tuple[float, float]] = []
        self.__pc: list[tuple[float, float]] = []
        for cx, cy in nominal:
            pj = int(round((cx - self.__xd0) * self.__s - w / 2.0))
            pi = int(round((cy - self.__yd0) * self.__s - h / 2.0))
            pj = min(max(pj, 0), self.__W - w)
            pi = min(max(pi, 0), self.__H - h)
            ox = self.__xd0 + pj / self.__s
            oy = self.__yd0 + pi / self.__s
            self.__patch_px.append((pj, pi))
            self.__origin.append((ox, oy))
            self.__pc.append((ox + w / (2.0 * self.__s), oy + h / (2.0 * self.__s)))

        k = 1.0 / _ZOOM
        # Where things are, expressed in the coordinates of the scene that draws them.
        self.__city_n = (
            (self.__pc[2][0] - 256.0) / _EARTH_R,
            (self.__pc[2][1] - 128.0) / _EARTH_R,
        )
        self.__head = self.__pc[5]
        o5, o6 = self.__origin[5], self.__origin[6]
        self.__eye = (o5[0] + self.__pc[6][0] * k, o5[1] + self.__pc[6][1] * k)
        self.__pupil = (
            o5[0] + (o6[0] + self.__pc[7][0] * k) * k,
            o5[1] + (o6[1] + self.__pc[7][1] * k) * k,
        )
        # Sunlight arrives from the sun's side of the frame, slightly from behind,
        # so the planet shows a lit crescent and a broad night side.
        sdx, sdy = _SUN_X - self.__pc[1][0], _SUN_Y - self.__pc[1][1]
        self.__earth_light = self.__light_from(sdx, sdy)
        self.__lantern = (self.__head[0] + 78.0, self.__head[1] - 6.0)
        o4 = self.__origin[4]
        self.__lantern_park = (o4[0] + self.__lantern[0] * k, o4[1] + self.__lantern[1] * k)

        # Galaxy glow behind the planet, used as a flat backdrop when the solar
        # system is only a backdrop for the city (where the globe hides it anyway).
        o0 = self.__origin[0]
        probe = _Canvas(o0[0] + self.__pc[1][0] * k - 0.005, o0[1] + self.__pc[1][1] * k - 0.005, 0.01, 1, 1)
        self.__ambient0 = self.__galaxy_glow(probe)[0, 0].copy()

        # Camera pan profile: the view drifts toward the target in the middle
        # of each level and is still at both ends, so the pan has no kink where
        # one level hands off to the next.
        us = np.linspace(0.0, 1.0, 513)
        vel = np.sin(np.pi * us) ** 2 * (_ZOOM ** -us)
        g = np.concatenate([[0.0], np.cumsum((vel[1:] + vel[:-1]) * 0.5)])
        self.__pan_u = us
        self.__pan_g = g / g[-1]

        self.__art: list[np.ndarray | None] = [None] * _NUM_LEVELS
        self.__gc: list[np.ndarray | None] = [None] * _NUM_LEVELS
        self.__gs: list[np.ndarray | None] = [None] * _NUM_LEVELS
        self.__version = 0
        self.__all_built = False
        self.__sat_key = None
        self.__sats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        # Paint the first two levels now so there is something to show, and
        # the rest on a background thread while the galaxy is on screen.
        self.__build_level(0)
        self.__build_level(1)
        self.__paste_child(0)

        self.__cancel.clear()
        self.__build_error = None
        self.__builder = threading.Thread(
            target=self.__build_remaining, name='stargazer-builder', daemon=True
        )
        self.__builder.start()

        self.__t = 0.0
        self.__last_time = None

    def _teardown(self):
        self.__cancel.set()
        if self.__builder is not None:
            self.__builder.join()
            self.__builder = None
        self.__art = [None] * _NUM_LEVELS
        self.__gc = [None] * _NUM_LEVELS
        self.__gs = [None] * _NUM_LEVELS
        self.__sats = None
        self.__sat_key = None

    def _tick(self):
        # Advance by real elapsed time so the zoom speed doesn't depend on how
        # fast the hardware renders. Warm-up ticks arrive back to back, so they
        # advance by at least a nominal frame each.
        now = time.monotonic()
        min_dt = max(self.get_tick_sleep(), 0.02)
        if self.__last_time is None:
            dt = min_dt
        else:
            dt = min(max(now - self.__last_time, min_dt), 0.15)
        self.__last_time = now
        self.__t += dt

        pos = self.__t / self.__level_duration
        level = int(pos) % _NUM_LEVELS
        u = pos - int(pos)

        if self.__build_error is not None:
            raise RuntimeError('Stargazer failed to paint its levels') from self.__build_error
        if not self.__all_built and pos >= 0.999:
            # Slow hardware: the deeper levels aren't painted yet. Hover at the
            # end of the galaxy rather than blocking the render loop.
            self.__t = 0.999 * self.__level_duration
            pos = 0.999
            level, u = 0, pos

        key = (level, self.__version)
        if self.__sat_key != key:
            self.__sats = (
                self.__make_sat(self.__art[level]),
                self.__make_sat(self.__gc[level]),
                self.__make_sat(self.__gs[level]),
            )
            self.__sat_key = key
        assert self.__sats is not None
        base, sat_c, sat_s = self.__sats

        W, H = self.__W, self.__H
        z = _ZOOM ** u
        ww = W / z
        wh = H / z
        g = float(np.interp(u, self.__pan_u, self.__pan_g))
        pj, pi = self.__patch_px[level]
        cx = W / 2.0 + (pj + self._width / 2.0 - W / 2.0) * g
        cy = H / 2.0 + (pi + self._height / 2.0 - H / 2.0) * g
        x0 = min(max(cx - ww / 2.0, 0.0), W - ww)
        y0 = min(max(cy - wh / 2.0, 0.0), H - wh)

        corners = self.__corner_weights(x0, y0, x0 + ww, y0 + wh)
        frame = self.__box(base, corners)

        # Twinkle fades out toward each handoff, because the shrunken copy of
        # the next level inside this one is a still image.
        env = float(_sstep(0.04, 0.3, u) * (1.0 - _sstep(0.72, 0.97, u)))
        if env > 0.0:
            ph = self.__t * _TWINKLE_OMEGA
            frame += self.__box(sat_c, corners) * (env * math.cos(ph) / 254.0 * 255.0)
            frame += self.__box(sat_s, corners) * (env * math.sin(ph) / 254.0 * 255.0)

        self._led_frame_player.play_frame(np.clip(frame + 0.5, 0, 255).astype(np.uint8))

    # ------------------------------------------------------------------
    # Resampling
    # ------------------------------------------------------------------

    def __make_sat(self, layer):
        """Summed-area table with a zero row/column, so sat[i, j] sums layer[:i, :j]."""
        sat = np.zeros((self.__H + 1, self.__W + 1, 3), dtype=np.int32)
        np.cumsum(layer, axis=0, dtype=np.int32, out=sat[1:, 1:])
        np.cumsum(sat[1:, 1:], axis=1, out=sat[1:, 1:])
        return sat

    def __corner_weights(self, x0, y0, x1, y1):
        """Lookup indices and bilinear weights for a display-pixel grid over a window."""
        xs = np.clip(np.linspace(x0, x1, self._width + 1), 0.0, self.__W)
        ys = np.clip(np.linspace(y0, y1, self._height + 1), 0.0, self.__H)
        xi = np.minimum(xs.astype(np.intp), self.__W - 1)
        yi = np.minimum(ys.astype(np.intp), self.__H - 1)
        xf = (xs - xi)[None, :, None]
        yf = (ys - yi)[:, None, None]
        area = (xs[1:] - xs[:-1])[None, :, None] * (ys[1:] - ys[:-1])[:, None, None]
        return yi[:, None], xi[None, :], yf, xf, area

    def __box(self, sat, corners):
        """Exact mean of the layer over each display pixel's (fractional) footprint.

        Bilinearly interpolating a summed-area table gives the exact integral
        of the piecewise-constant image up to any fractional corner.
        """
        yi, xi, yf, xf, area = corners
        top = sat[yi, xi] * (1.0 - xf) + sat[yi, xi + 1] * xf
        bot = sat[yi + 1, xi] * (1.0 - xf) + sat[yi + 1, xi + 1] * xf
        p = top * (1.0 - yf) + bot * yf
        return (p[1:, 1:] - p[:-1, 1:] - p[1:, :-1] + p[:-1, :-1]) / area

    # ------------------------------------------------------------------
    # Level construction
    # ------------------------------------------------------------------

    def __build_remaining(self):
        try:
            for i in range(2, _NUM_LEVELS):
                if self.__cancel.is_set():
                    return
                self.__build_level(i)
            # Nest every level inside its parent. Repeating the pass carries
            # each level's own nested child (and grandchild) into the copies.
            for _ in range(3):
                for i in range(_NUM_LEVELS):
                    self.__paste_child(i)
            self.__all_built = True
            self.__version += 1
        except BaseException as e:  # surfaced on the render thread by _tick
            self.__build_error = e

    def __build_level(self, i):
        H, W = self.__H, self.__W
        gc = np.zeros((H, W, 3), dtype=_F)
        gs = np.zeros((H, W, 3), dtype=_F)
        cv = _Canvas(self.__xd0, self.__yd0, 1.0 / self.__s, H, W, gc, gs)
        k = 1.0 / _ZOOM
        if i == 0:
            img = self.__scene_galaxy(cv)
        elif i == 1:
            img = self.__scene_solar(cv, deep=True)
        elif i == 2:
            img = self.__scene_planet(cv)
        elif i == 3:
            img = self.__scene_city(cv)
        elif i == 4:
            img = self.__scene_park(cv)
        elif i == 5:
            img = self.__scene_picnic(cv)
        elif i == 6:
            img = self.__scene_picnic(cv.sub(*self.__origin[5], k, share_glints=True))
        else:
            face = cv.sub(*self.__origin[6], k, share_glints=True)
            img = self.__scene_picnic(face.sub(*self.__origin[5], k, share_glints=True))

        # No twinkle under the nested child (it has to match the child exactly),
        # easing back in with distance so flicker never outlines the patch.
        pj, pi = self.__patch_px[i]
        jj = np.arange(W, dtype=_F)
        ii = np.arange(H, dtype=_F)
        out_x = np.maximum(np.maximum(pj - jj, jj - (pj + self._width - 1)), 0.0)
        out_y = np.maximum(np.maximum(pi - ii, ii - (pi + self._height - 1)), 0.0)
        still = _sstep(0.0, 1.5 * self._height, np.hypot(out_x[None, :], out_y[:, None]))[..., None]
        gc *= still
        gs *= still

        self.__art[i] = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        self.__gc[i] = np.clip(np.rint(gc * 254.0), -127, 127).astype(np.int8)
        self.__gs[i] = np.clip(np.rint(gs * 254.0), -127, 127).astype(np.int8)

    def __paste_child(self, i):
        """Paste level i+1, shrunk to display size, at level i's zoom target."""
        parent = self.__art[i]
        child = self.__art[(i + 1) % _NUM_LEVELS]
        assert parent is not None and child is not None
        h, w = self._height, self._width
        thumb = child.reshape(h, _ZOOM, w, _ZOOM, 3).mean(axis=(1, 3))
        pj, pi = self.__patch_px[i]
        parent[pi:pi + h, pj:pj + w] = (thumb + 0.5).astype(np.uint8)

    # ------------------------------------------------------------------
    # Level 0: galaxy
    # ------------------------------------------------------------------

    def __galaxy_to_screen(self, r, th):
        u = r * math.cos(th)
        v = r * math.sin(th) * _GAL_Q
        c, s = self.__gal_c, self.__gal_s
        return 256.0 + u * c - v * s, 128.0 + u * s + v * c

    def __galaxy_target(self):
        # Just off the crest of an arm (like our own sun), on whichever of the
        # two arms puts it right of the core.
        r = 86.0
        th = _GAL_B * math.log(r / _GAL_R0) + 0.3 * math.pi
        a = self.__galaxy_to_screen(r, th)
        b = self.__galaxy_to_screen(r, th + math.pi)
        return a if a[0] > b[0] else b

    def __galaxy_glow(self, cv):
        """The galaxy's diffuse light (everything except individual stars)."""
        c, s = self.__gal_c, self.__gal_s
        dx = cv.x - 256.0
        dy = cv.y - 128.0
        u = dx * c + dy * s
        v = (dy * c - dx * s) / _GAL_Q
        r = np.sqrt(u * u + v * v) + 0.5
        th = np.arctan2(v, u)
        n = _fbm(self.__lat, u * 0.03, v * 0.03, 3)
        n2 = _fbm(self.__lat2, u * 0.1, v * 0.1, 3)
        ph = 2.0 * (th - _GAL_B * np.log(r / _GAL_R0)) + (n - 0.5) * 2.4
        arm = (0.5 + 0.5 * np.cos(ph)) ** 2
        dust = (0.5 + 0.5 * np.cos(ph + 1.15)) ** 5 * np.clip(1.5 - r / 80.0, 0.0, 1.0)
        disk = np.exp(-r / 50.0) * (1.0 - _sstep(140.0, 200.0, r))
        haze = disk * (0.2 + 2.1 * arm) * (0.5 + 1.0 * n2) * (1.0 - 0.6 * dust)
        core = np.exp(-((u / 21.0) ** 2 + (v / 11.0) ** 2))
        bulge = np.exp(-r / 13.0)

        img = cv.new_image()
        _add(img, (0.40, 0.58, 1.0), haze)
        _add(img, (0.55, 0.10, 0.28), haze * arm * n2 * 0.7)
        _add(img, (1.0, 0.74, 0.42), core * 0.85)
        _add(img, (1.0, 0.92, 0.78), bulge * 1.3)
        return img

    def __scene_galaxy(self, cv):
        rng = np.random.default_rng([self.__seed, 0])
        img = self.__galaxy_glow(cv)

        # The solar system lives here, so keep stray galaxy stars out of it.
        tx, ty = self.__pc[0]

        def clear(x, y):
            return abs(x - tx) > 40.0 or abs(y - ty) > 22.0

        # Field stars
        for _ in range(150):
            x = rng.uniform(-60.0, 572.0)
            y = rng.uniform(-40.0, 296.0)
            sig = rng.uniform(0.7, 2.3)
            amp = rng.uniform(0.45, 1.0)
            tint = rng.uniform(0.75, 1.0, 3)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            if clear(x, y):
                cv.blob(img, x, y, sig, tint, amp, twinkle=0.6, phase=phase)

        # Bright young stars and pink nebulae strung along the arms
        for _ in range(130):
            r = min(18.0 + rng.exponential(48.0), 175.0)
            th = _GAL_B * math.log(r / _GAL_R0) + math.pi * rng.integers(2) + rng.normal(0.0, 0.2)
            x, y = self.__galaxy_to_screen(r, th)
            pink = rng.random() < 0.22
            sig = rng.uniform(1.8, 3.4) if pink else rng.uniform(0.8, 2.0)
            amp = rng.uniform(0.5, 0.9)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            color = (1.0, 0.32, 0.55) if pink else (0.72, 0.84, 1.0)
            if clear(x, y):
                cv.blob(img, x, y, sig, color, amp, twinkle=0.0 if pink else 0.5, phase=phase)
        return img

    # ------------------------------------------------------------------
    # Levels 1 and 2: solar system, and the planet (the same scene, closer)
    # ------------------------------------------------------------------

    @staticmethod
    def __light_from(dx, dy):
        """Unit vector toward a light that is at screen offset (dx, dy) and a little behind."""
        d = math.hypot(dx, dy)
        return (0.965 * dx / d, 0.965 * dy / d, -0.262)

    def __sphere(self, img, cv, cx, cy, r, albedo_fn):
        """Shade a sunlit ball. albedo_fn(nx, ny, nz, canvas) -> color array."""
        light = self.__light_from(_SUN_X - cx, _SUN_Y - cy)
        win = cv.window(cx - r - cv.pitch, cy - r - cv.pitch, cx + r + cv.pitch, cy + r + cv.pitch)
        if win is None:
            return
        sl, c = win
        nx = (c.x - cx) / r
        ny = (c.y - cy) / r
        rr = nx * nx + ny * ny
        nz = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
        mask = np.clip((1.0 - np.sqrt(rr)) * r / c.pitch + 0.5, 0.0, 1.0)
        lit = _sstep(-0.1, 0.3, nx * light[0] + ny * light[1] + nz * light[2])
        col = albedo_fn(nx, ny, nz, c) * (0.035 + 0.965 * lit)[..., None]
        _over(img[sl], col, mask)

    def __earth_height(self, nx, ny, nz):
        """Terrain height on the globe (> 0.5 is land), and squared distance to the city."""
        lon = np.arctan2(nx, nz + 1e-4)
        lat = np.arcsin(np.clip(ny, -1.0, 1.0))
        h = _fbm(self.__lat, lon * 1.9 + 3.1, lat * 1.9 + 1.7, 5)
        d2 = (nx - self.__city_n[0]) ** 2 + (ny - self.__city_n[1]) ** 2
        # Make sure the city has a continent to stand on.
        return h + 0.36 * np.exp(-d2 / (2.0 * 0.3 ** 2)) - 0.03, d2, lon, lat

    def __draw_earth(self, img, cv, cx, cy, r):
        halo = 0.09 * r
        win = cv.window(cx - r - halo, cy - r - halo, cx + r + halo, cy + r + halo)
        if win is None:
            return
        sl, c = win
        nx = (c.x - cx) / r
        ny = (c.y - cy) / r
        rr = nx * nx + ny * ny
        rad = np.sqrt(rr)
        nz = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
        mask = np.clip((1.0 - rad) * r / c.pitch + 0.5, 0.0, 1.0)
        light = self.__earth_light
        sun = nx * light[0] + ny * light[1] + nz * light[2]
        lit = _sstep(-0.12, 0.28, sun)

        h, d2, lon, lat = self.__earth_height(nx, ny, nz)
        land = _sstep(0.5, 0.512, h)
        dry = _fbm(self.__lat2, lon * 3.3 + 8.0, lat * 3.3 + 2.0, 3)

        ocean = np.empty(land.shape + (3,), dtype=_F)
        shallow = _sstep(0.4, 0.5, h)[..., None]
        ocean[:] = np.array((0.02, 0.10, 0.36), dtype=_F)
        ocean += (np.array((0.05, 0.32, 0.56), dtype=_F) - ocean) * shallow
        ground = np.empty_like(ocean)
        ground[:] = np.array((0.10, 0.36, 0.09), dtype=_F)
        _over(ground, (0.58, 0.46, 0.24), _sstep(0.45, 0.65, dry))
        day = ocean
        _over(day, ground, land)
        _over(day, (0.95, 0.97, 1.0), _sstep(0.80, 0.9, np.abs(ny)))

        clouds = _fbm(self.__lat2, lon * 2.6 + 9.0, lat * 3.6 + 4.0, 4)
        cloud = _sstep(0.54, 0.72, clouds) * 0.9 * (1.0 - np.exp(-d2 / (2.0 * 0.34 ** 2)))
        _over(day, (1.0, 1.0, 1.0), cloud)
        day *= (0.3 + 0.7 * np.clip(sun + 0.25, 0.0, 1.0))[..., None]

        # Night side: dark, with the lights of towns across the land.
        night = np.empty_like(day)
        night[:] = np.array((0.010, 0.016, 0.040), dtype=_F)
        _over(night, (0.022, 0.026, 0.036), land)
        towns = _sstep(0.58, 0.80, _fbm(self.__lat2, lon * 6.0 + 1.0, lat * 6.0 + 5.0, 3))
        towns = towns * (1.0 - np.exp(-d2 / (2.0 * 0.36 ** 2)))
        _add(night, (1.0, 0.66, 0.28), towns * land * (1.0 - cloud) * 0.6)
        _add(night, (1.0, 0.70, 0.32), np.exp(-d2 / (2.0 * 0.03 ** 2)) * 0.45)
        _add(night, (0.05, 0.06, 0.08), cloud)

        col = night
        _over(col, day, lit)
        _add(col, (1.0, 0.45, 0.15), np.exp(-((sun - 0.02) / 0.09) ** 2) * 0.10)
        _add(col, (0.25, 0.52, 1.0), (1.0 - nz) ** 3 * (0.12 + 0.88 * lit) * 0.9)
        _over(img[sl], col, mask)

        # Thin shell of atmosphere glowing past the limb on the sunward side.
        rim_light = _sstep(-0.3, 0.5, (nx * light[0] + ny * light[1]) / np.maximum(rad, 1e-3))
        rim = np.exp(-np.clip(rad - 1.0, 0.0, None) / 0.03) * (1.0 - mask) * rim_light
        _add(img[sl], (0.25, 0.55, 1.0), rim * 0.7)

    def __scene_solar(self, cv, deep):
        rng = np.random.default_rng([self.__seed, 1])
        k = 1.0 / _ZOOM
        if deep:
            img = self.__galaxy_glow(cv.sub(*self.__origin[0], k))
        else:
            img = cv.new_image()
            img[:] = self.__ambient0

        ex, ey = self.__pc[1]
        earth_r = _EARTH_R * k
        aa = cv.pitch

        def orbit_xy(radius, phi):
            return _SUN_X + radius * math.cos(phi), _SUN_Y + radius * _ORBIT_Q * math.sin(phi)

        def rocky(color, rough):
            def fn(nx, ny, nz, c):
                n = _fbm(self.__lat, nx * rough + 5.0, ny * rough + 9.0, 3)
                return np.asarray(color, dtype=_F) * (0.6 + 0.8 * n)[..., None]
            return fn

        def venus(nx, ny, nz, c):
            n = _fbm(self.__lat2, nx * 1.5 + 2.0, ny * 6.0 + 1.0, 3)
            return np.asarray((1.0, 0.86, 0.55), dtype=_F) * (0.7 + 0.5 * n)[..., None]

        def mars(nx, ny, nz, c):
            n = _fbm(self.__lat, nx * 3.0 + 1.0, ny * 3.0 + 4.0, 3)
            col = np.asarray((0.95, 0.38, 0.16), dtype=_F) * (0.55 + 0.8 * n)[..., None]
            _over(col, (1.0, 0.97, 0.95), _sstep(0.78, 0.9, -ny))
            return col

        def jupiter(nx, ny, nz, c):
            wob = _fbm(self.__lat, nx * 2.5 + 3.0, ny * 9.0 + 6.0, 3) - 0.5
            band = 0.5 + 0.5 * np.sin((ny + wob * 0.16) * 13.0)
            col = np.empty(band.shape + (3,), dtype=_F)
            col[:] = np.array((0.93, 0.80, 0.62), dtype=_F)
            _over(col, (0.72, 0.42, 0.22), band)
            spot = np.exp(-(((nx + 0.25) / 0.2) ** 2 + ((ny - 0.32) / 0.11) ** 2))
            _over(col, (0.85, 0.25, 0.12), np.clip(spot * 1.4, 0.0, 1.0))
            return col

        def moon(nx, ny, nz, c):
            n = _fbm(self.__lat2, nx * 2.6 + 4.0, ny * 2.6 + 7.0, 4)
            return np.asarray((0.78, 0.77, 0.74), dtype=_F) * (0.45 + 1.0 * n)[..., None]

        earth_orbit = math.hypot(ex - _SUN_X, (ey - _SUN_Y) / _ORBIT_Q)
        planets = [
            (orbit_xy(78.0, 1.2), 3.6, rocky((0.68, 0.60, 0.52), 4.0), 78.0),
            (orbit_xy(135.0, -1.0), 7.0, venus, 135.0),
            ((ex, ey), earth_r, None, earth_orbit),
            (orbit_xy(262.0, 0.75), 5.2, mars, 262.0),
            (orbit_xy(330.0, -0.5), 17.0, jupiter, 330.0),
        ]

        # Sun: glow first, then the limb-darkened disc.
        dx = cv.x - _SUN_X
        dy = cv.y - _SUN_Y
        d = np.hypot(dx, dy)
        edge = np.clip(d - _SUN_R, 0.0, None)
        _add(img, (1.0, 0.56, 0.16), np.exp(-edge / 9.0) * 0.9 + np.exp(-edge / 26.0) * 0.4)
        win = cv.window(_SUN_X - _SUN_R - aa, _SUN_Y - _SUN_R - aa, _SUN_X + _SUN_R + aa, _SUN_Y + _SUN_R + aa)
        if win is not None:
            sl, c = win
            sd = np.hypot(c.x - _SUN_X, c.y - _SUN_Y)
            mu = np.sqrt(np.clip(1.0 - (sd / _SUN_R) ** 2, 0.0, 1.0))
            gran = _fbm(self.__lat, c.x * 0.3, c.y * 0.3, 3)
            sun = np.stack([np.ones_like(mu), 0.66 + 0.32 * mu, 0.22 + 0.62 * mu], axis=-1)
            sun *= ((0.8 + 0.2 * mu) * (0.84 + 0.32 * gran))[..., None]
            _over(img[sl], sun, np.clip((_SUN_R - sd) / aa + 0.5, 0.0, 1.0))

        # Orbit lines, fading out around each planet.
        dq = dy / _ORBIT_Q
        de = np.sqrt(dx * dx + dq * dq) + 1e-3
        slope = np.sqrt(dx * dx + (dq / _ORBIT_Q) ** 2) / de
        for (px, py), pr, _, orbit_r in planets:
            line = np.clip((1.2 - np.abs(de - orbit_r) / slope) / aa + 0.5, 0.0, 1.0)
            if not line.any():
                continue
            gap = _sstep(3.2 * pr, 6.0 * pr, np.hypot(cv.x - px, cv.y - py))
            _over(img, (0.45, 0.58, 0.85), line * gap * 0.55)

        # Stars, kept clear of the sun and of the planet's neighbourhood.
        for _ in range(110):
            x = rng.uniform(-60.0, 572.0)
            y = rng.uniform(-40.0, 296.0)
            sig = rng.uniform(0.7, 2.0)
            amp = rng.uniform(0.4, 1.0)
            tint = rng.uniform(0.75, 1.0, 3)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            if math.hypot(x - _SUN_X, y - _SUN_Y) < _SUN_R + 22.0:
                continue
            if abs(x - ex) < 42.0 and abs(y - ey) < 24.0:
                continue
            cv.blob(img, x, y, sig, tint, amp, twinkle=0.6, phase=phase)

        for (px, py), pr, fn, _ in planets:
            if fn is None:
                self.__draw_earth(img, cv, px, py, pr)
            else:
                self.__sphere(img, cv, px, py, pr, fn)
        self.__sphere(img, cv, ex + 21.0, ey - 9.5, 2.5, moon)
        return img

    def __scene_planet(self, cv):
        rng = np.random.default_rng([self.__seed, 2])
        img = self.__scene_solar(cv.sub(*self.__origin[1], 1.0 / _ZOOM), deep=True)
        for _ in range(90):
            x = rng.uniform(-60.0, 572.0)
            y = rng.uniform(-40.0, 296.0)
            sig = rng.uniform(0.7, 2.0)
            amp = rng.uniform(0.4, 1.0)
            tint = rng.uniform(0.75, 1.0, 3)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            if math.hypot(x - 256.0, y - 128.0) < _EARTH_R * 1.13:
                continue
            if math.hypot(x - 424.0, y - 52.0) < 30.0:  # the moon
                continue
            cv.blob(img, x, y, sig, tint, amp, twinkle=0.6, phase=phase)
        return img

    # ------------------------------------------------------------------
    # Level 3: city lights
    # ------------------------------------------------------------------

    def __scene_city(self, cv):
        k = 1.0 / _ZOOM
        o2 = self.__origin[2]
        img = self.__scene_solar(cv.sub(*o2, k).sub(*self.__origin[1], k), deep=False)

        # Streets only run on land; find the coast on the globe beneath us.
        nx = (o2[0] + cv.x * k - 256.0) / _EARTH_R
        ny = (o2[1] + cv.y * k - 128.0) / _EARTH_R
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        land = _sstep(0.5, 0.512, self.__earth_height(nx, ny, nz)[0])

        aa = cv.pitch
        c, s = math.cos(_CITY_ROT), math.sin(_CITY_ROT)
        dx = cv.x - 256.0
        dy = cv.y - 128.0
        a = dx * c + dy * s
        b = dy * c - dx * s

        rho2 = (a / 132.0) ** 2 + (b / 68.0) ** 2
        # The city gives way to dark countryside before the edge of the frame,
        # so that from orbit it is a pool of light rather than a rectangle.
        fringe = 1.0 - _sstep(0.7, 1.0, np.maximum(np.abs(dx) / 256.0, np.abs(dy) / 128.0))
        district = _fbm(self.__lat, a * 0.011 + 3.0, b * 0.011 + 8.0, 3)
        dens = np.exp(-rho2) * (0.35 + 1.3 * district) * land * fringe
        downtown = np.exp(-rho2 * 7.0)

        river_y = 62.0 + 20.0 * np.sin(a / 70.0) + 8.0 * np.sin(a / 23.0 + 1.0)
        river = np.clip((7.5 - np.abs(b - river_y)) / aa + 0.5, 0.0, 1.0)
        _over(img, (0.008, 0.016, 0.045), river * np.clip(dens * 3.0, 0.0, 1.0))
        dry = 1.0 - river

        def lines(coord, spacing, width):
            dist = np.abs(coord / spacing - np.rint(coord / spacing)) * spacing
            return np.clip((width - dist) / aa + 0.5, 0.0, 1.0)

        # Lit windows, one random brightness per city block.
        bi = np.floor(a / 12.0).astype(np.int64) & 63
        bj = np.floor(b / 12.0).astype(np.int64) & 63
        block = self.__lat2[bj, bi]
        inner = (1.0 - lines(a, 12.0, 2.6)) * (1.0 - lines(b, 12.0, 2.6))
        glow = inner * dry * dens * (_sstep(0.45, 0.95, block) * 0.5 + downtown * block * 1.4)
        _add(img, (0.75, 0.80, 0.70), glow * 0.5)

        # Streets are strings of sodium lamps; avenues are wider and whiter.
        beads_a = 0.62 + 0.38 * np.cos(b * (2.0 * math.pi / 3.0))
        beads_b = 0.62 + 0.38 * np.cos(a * (2.0 * math.pi / 3.0))
        streets = np.maximum(lines(a, 12.0, 0.75) * beads_a, lines(b, 12.0, 0.75) * beads_b)
        _add(img, (1.0, 0.56, 0.16), streets * dry * dens * 1.25)
        avenues = np.maximum(lines(a, 48.0, 1.6) * beads_a, lines(b, 48.0, 1.6) * beads_b)
        boulevard = lines(a * 0.62 + b * 0.78 - 30.0, 400.0, 1.6)
        ring = np.clip((1.6 - np.abs(np.sqrt(rho2) - 0.95) * 68.0) / aa + 0.5, 0.0, 1.0)
        big = np.maximum(avenues, np.maximum(boulevard, ring * 0.8))
        _add(img, (1.0, 0.86, 0.58), big * np.clip(dens * 1.6, 0.0, 1.3) * 1.1)

        if cv.gc is not None:
            # A slow shimmer across the districts.
            ph = district * 40.0
            lights = (streets * dry * dens)[..., None] * np.array((1.0, 0.56, 0.16), dtype=_F) * 0.3
            cv.gc += lights * np.cos(ph)[..., None]
            cv.gs += lights * np.sin(ph)[..., None]

        # The park is the real park scene, seen from eight times farther up.
        px, py = self.__pc[3]
        o3 = self.__origin[3]
        win = cv.window(px - 66.0, py - 46.0, px + 66.0, py + 46.0)
        if win is not None:
            sl, wc = win
            pa = (wc.x - px) * c + (wc.y - py) * s
            pb = (wc.y - py) * c - (wc.x - px) * s
            qx = np.abs(pa) - 49.0
            qy = np.abs(pb) - 26.0
            sdf = np.hypot(np.clip(qx, 0.0, None), np.clip(qy, 0.0, None)) \
                + np.minimum(np.maximum(qx, qy), 0.0) - 6.0
            park = self.__scene_park(wc.sub(-o3[0] * _ZOOM, -o3[1] * _ZOOM, float(_ZOOM)))
            _over(img[sl], park, np.clip(-sdf / aa + 0.5, 0.0, 1.0))
        return img

    # ------------------------------------------------------------------
    # Level 4: the park
    # ------------------------------------------------------------------

    def __path_a(self, x):
        return self.__pc[4][1] + 80.0 + 24.0 * np.sin(x / 95.0 + 0.6)

    def __path_b(self, y):
        return self.__pc[4][0] - 150.0 + 28.0 * np.sin(y / 80.0)

    def __park_lamps(self, cv):
        """Lamp posts along both paths that are close enough to light the canvas."""
        reach = 110.0
        xa, xb = cv.x0 - reach, cv.x0 + cv.w * cv.pitch + reach
        ya, yb = cv.y0 - reach, cv.y0 + cv.h * cv.pitch + reach
        cx, cy = self.__pc[4]
        lamps = []
        for i in range(int(math.floor((xa - cx) / 130.0 - 0.5)), int(math.ceil((xb - cx) / 130.0 - 0.5)) + 1):
            x = cx + (i + 0.5) * 130.0
            y = float(self.__path_a(x)) - 11.0
            if xa <= x <= xb and ya <= y <= yb:
                lamps.append((x, y))
        for i in range(int(math.floor((ya - cy) / 150.0 - 0.5)), int(math.ceil((yb - cy) / 150.0 - 0.5)) + 1):
            y = cy + (i + 0.5) * 150.0
            x = float(self.__path_b(y)) + 11.0
            if xa <= x <= xb and ya <= y <= yb:
                lamps.append((x, y))
        return lamps

    def __park_light(self, cv):
        """Night lighting in the park: moonlight, lamp posts, and the picnic lantern."""
        light = np.empty((cv.h, cv.w, 3), dtype=_F)
        light[:] = np.array((0.19, 0.23, 0.33), dtype=_F)
        for lx, ly in self.__park_lamps(cv):
            d2 = (cv.x - lx) ** 2 + (cv.y - ly) ** 2
            _add(light, (1.0, 0.74, 0.42), 1.15 * np.exp(-d2 / (2.0 * 32.0 ** 2)))
        lx, ly = self.__lantern_park
        d2 = (cv.x - lx) ** 2 + (cv.y - ly) ** 2
        _add(light, (1.0, 0.72, 0.42), 1.25 * np.exp(-d2 / (2.0 * 13.0 ** 2)))
        return light

    def __scene_park(self, cv):
        rng = np.random.default_rng([self.__seed, 4])
        aa = cv.pitch
        x, y = cv.x, cv.y
        cx, cy = self.__pc[4]

        # Lawn, with mowing stripes
        n = _fbm(self.__lat, x * 0.02, y * 0.02, 4)
        grain = _fbm(self.__lat2, x * 0.8, y * 0.8, 3)
        stripes = 1.0 + 0.07 * np.sin((x * 0.8 + y * 0.6) * (2.0 * math.pi / 22.0))
        alb = np.empty((cv.h, cv.w, 3), dtype=_F)
        alb[:] = np.array((0.13, 0.37, 0.10), dtype=_F)
        alb *= ((0.68 + 0.55 * n) * (0.86 + 0.28 * grain) * stripes)[..., None]

        # Gravel paths
        ya = self.__path_a(x)
        da = np.abs(y - ya) / np.sqrt(1.0 + (24.0 / 95.0 * np.cos(x / 95.0 + 0.6)) ** 2)
        xb = self.__path_b(y)
        db = np.abs(x - xb) / np.sqrt(1.0 + (28.0 / 80.0 * np.cos(y / 80.0)) ** 2)
        path = np.clip((6.0 - np.minimum(da, db)) / aa + 0.5, 0.0, 1.0)
        gravel = np.array((0.52, 0.47, 0.38), dtype=_F) * (0.85 + 0.3 * grain)[..., None]
        _over(alb, gravel, path)

        # Pond
        pond_x, pond_y = cx + 150.0, cy - 58.0
        pd = np.hypot((x - pond_x) / 1.35, y - pond_y)
        shore = 38.0 + 16.0 * (_vnoise(self.__lat, x * 0.045 + 5.0, y * 0.045 + 2.0) - 0.5)
        _over(alb, (0.09, 0.22, 0.08), np.clip((shore + 4.0 - pd) / aa + 0.5, 0.0, 1.0))
        water = np.clip((shore - pd) / aa + 0.5, 0.0, 1.0)
        ripple = 0.85 + 0.15 * np.sin(pd * 1.1 + 6.0 * _vnoise(self.__lat2, x * 0.07, y * 0.07))
        _over(alb, np.array((0.05, 0.16, 0.34), dtype=_F) * ripple[..., None], water)

        img = alb * self.__park_light(cv)

        # Moon on the water
        cv.blob(img, pond_x - 9.0, pond_y - 5.0, 4.5, (0.80, 0.86, 1.0), 0.75, twinkle=0.25, phase=1.0)

        # Trees: one candidate per grid cell, wherever there is room for one.
        cell = 44.0
        i0 = int(math.floor((cv.x0 - 30.0) / cell))
        i1 = int(math.floor((cv.x0 + cv.w * cv.pitch + 30.0) / cell))
        j0 = int(math.floor((cv.y0 - 30.0) / cell))
        j1 = int(math.floor((cv.y0 + cv.h * cv.pitch + 30.0) / cell))
        for cj in range(j0, j1 + 1):
            for ci in range(i0, i1 + 1):
                h1 = float(self.__lat[cj & 63, ci & 63])
                h2 = float(self.__lat2[cj & 63, ci & 63])
                if h1 < 0.42:
                    continue
                tx = (ci + 0.2 + 0.6 * h2) * cell
                ty = (cj + 0.2 + 0.6 * ((h1 * 7.0) % 1.0)) * cell
                tr = 10.0 + 9.0 * ((h2 * 13.0) % 1.0)
                if math.hypot(tx - cx, ty - cy) < 62.0 + tr:
                    continue
                if abs(ty - float(self.__path_a(tx))) < tr + 9.0 or abs(tx - float(self.__path_b(ty))) < tr + 9.0:
                    continue
                if math.hypot((tx - pond_x) / 1.35, ty - pond_y) < 50.0 + tr:
                    continue
                win = cv.window(tx - tr * 1.3 - 8.0, ty - tr * 1.3 - 8.0, tx + tr * 1.3 + 10.0, ty + tr * 1.3 + 11.0)
                if win is None:
                    continue
                sl, c = win
                shadow = np.clip((tr - np.hypot(c.x - tx - 4.0, c.y - ty - 5.0)) / 5.0 + 0.5, 0.0, 1.0)
                img[sl] *= (1.0 - 0.5 * shadow)[..., None]
                bumpy = tr * (1.0 + 0.36 * (_vnoise(self.__lat, c.x * 0.22, c.y * 0.22) - 0.5))
                dist = np.hypot(c.x - tx, c.y - ty)
                canopy = np.clip((bumpy - dist) / aa + 0.5, 0.0, 1.0)
                lit = np.clip(0.55 - ((c.x - tx) + (c.y - ty)) / (2.6 * tr), 0.0, 1.0)
                clumps = _vnoise(self.__lat2, c.x * 0.33 + 3.0, c.y * 0.33)
                leaf = np.array((0.05, 0.22, 0.07), dtype=_F) * (0.35 + 1.5 * lit * (0.5 + clumps))[..., None]
                leaf *= self.__park_light(c) * 1.8
                _over(img[sl], leaf, canopy)

        # Lamp heads
        for lx, ly in self.__park_lamps(cv):
            cv.blob(img, lx, ly, 1.5, (1.0, 0.90, 0.66), 1.3, twinkle=0.12, phase=lx)

        # Fireflies, away from the picnic so they don't loom when we get there
        for _ in range(26):
            fx = cx + rng.uniform(-330.0, 330.0)
            fy = cy + rng.uniform(-190.0, 190.0)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            if math.hypot(fx - cx, fy - cy) > 70.0:
                cv.blob(img, fx, fy, 1.3, (0.75, 1.0, 0.25), 0.55, twinkle=1.0, phase=phase)
        return img

    # ------------------------------------------------------------------
    # Levels 5, 6 and 7: the picnic, the face, the eye (one scene, three zooms)
    # ------------------------------------------------------------------

    def __scene_picnic(self, cv):
        rng = np.random.default_rng([self.__seed, 5])
        k = 1.0 / _ZOOM
        park_cv = cv.sub(*self.__origin[4], k)
        img = self.__scene_park(park_cv)
        light = self.__park_light(park_cv)
        aa = cv.pitch
        hx, hy = self.__head
        lx, ly = self.__lantern

        # --- Gingham blanket ---
        bx, by = hx + 6.0, hy + 78.0
        c, s = math.cos(0.05), math.sin(0.05)
        u = (cv.x - bx) * c + (cv.y - by) * s
        v = (cv.y - by) * c - (cv.x - bx) * s
        qx = np.abs(u) - 112.0
        qy = np.abs(v) - 100.0
        sdf = np.hypot(np.clip(qx, 0.0, None), np.clip(qy, 0.0, None)) + np.minimum(np.maximum(qx, qy), 0.0) - 5.0
        blanket = np.clip(-sdf / aa + 0.5, 0.0, 1.0)
        if blanket.any():
            fq = math.pi / 15.0
            su = np.clip(np.sin(u * fq) / (aa * fq) + 0.5, 0.0, 1.0)
            sv = np.clip(np.sin(v * fq) / (aa * fq) + 0.5, 0.0, 1.0)
            weave = (su + sv) * 0.5
            cloth = np.empty((cv.h, cv.w, 3), dtype=_F)
            cloth[:] = np.array((0.93, 0.88, 0.76), dtype=_F)
            _over(cloth, (0.78, 0.10, 0.10), weave)
            folds = _fbm(self.__lat, u * 0.035 + 2.0, v * 0.035 + 6.0, 3)
            thread = _vnoise(self.__lat2, u * 2.2, v * 2.2)
            cloth *= ((0.78 + 0.4 * folds) * (0.93 + 0.14 * thread))[..., None]
            _over(img, cloth * light, blanket)

        # --- Things on the blanket ---
        self.__draw_dog(img, cv, light, hx + 72.0, hy + 112.0)
        self.__draw_book(img, cv, light, hx - 64.0, hy + 74.0)
        self.__draw_thermos(img, cv, light, hx - 70.0, hy + 22.0)

        # --- The stargazer ---
        win = cv.window(hx - 46.0, hy - 28.0, hx + 46.0, hy + 178.0)
        if win is not None:
            sl, c = win
            self.__draw_person(img[sl], c, light[sl])

        # --- Lantern ---
        win = cv.window(lx - 9.0, ly - 9.0, lx + 9.0, ly + 9.0)
        if win is not None:
            sl, c = win
            d = np.hypot(c.x - lx, c.y - ly)
            _over(img[sl], (0.10, 0.09, 0.08), np.clip((6.2 - d) / aa + 0.5, 0.0, 1.0))
            _over(img[sl], (1.0, 0.80, 0.42), np.clip((4.6 - d) / aa + 0.5, 0.0, 1.0))
            _over(img[sl], (1.0, 0.97, 0.85), np.clip((2.4 - d) / aa + 0.5, 0.0, 1.0))
        cv.blob(img, lx, ly, 9.0, (1.0, 0.62, 0.25), 0.4)

        if cv.gc is not None:
            # The lantern flame wavers, and everything it lights wavers with it.
            d2 = (cv.x - lx) ** 2 + (cv.y - ly) ** 2
            cv.gc += img * (0.07 * np.exp(-d2 / (2.0 * 104.0 ** 2)))[..., None]

        # Fireflies over the grass on either side
        for _ in range(12):
            side = -1.0 if rng.random() < 0.5 else 1.0
            fx = bx + side * rng.uniform(128.0, 250.0)
            fy = rng.uniform(10.0, 246.0)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            cv.blob(img, fx, fy, 2.2, (0.75, 1.0, 0.25), 0.5, twinkle=1.0, phase=phase)
        return img

    def __draw_dog(self, img, cv, light, dx, dy):
        """A dog curled up asleep, seen from above."""
        win = cv.window(dx - 30.0, dy - 26.0, dx + 30.0, dy + 26.0)
        if win is None:
            return
        sl, c = win
        aa = c.pitch
        fur = np.array((0.66, 0.44, 0.20), dtype=_F)
        alb = np.zeros((c.h, c.w, 3), dtype=_F)
        cover = np.zeros((c.h, c.w), dtype=_F)

        def put(mask, color):
            nonlocal cover
            _over(alb, color, mask)
            cover = cover + mask * (1.0 - cover)

        def ellipse(ex, ey, rx, ry, rot):
            cr, sr = math.cos(rot), math.sin(rot)
            eu = (c.x - ex) * cr + (c.y - ey) * sr
            ev = (c.y - ey) * cr - (c.x - ex) * sr
            return np.clip((1.0 - np.hypot(eu / rx, ev / ry)) * min(rx, ry) / aa + 0.5, 0.0, 1.0)

        shade = 0.75 + 0.5 * _fbm(self.__lat, c.x * 0.5, c.y * 0.5, 3)
        tail_d, _ = _seg(c.x, c.y, dx - 15.0, dy + 6.0, dx - 2.0, dy + 15.0)
        put(np.clip((3.2 - tail_d) / aa + 0.5, 0.0, 1.0), fur * 0.8)
        put(ellipse(dx, dy, 19.0, 13.5, 0.3), fur * shade[..., None])
        put(ellipse(dx + 4.0, dy + 9.0, 8.0, 4.5, 0.2), fur * 0.86)   # haunch
        put(ellipse(dx + 13.0, dy - 8.0, 8.5, 7.0, 0.5), fur * 1.08)  # head
        put(ellipse(dx + 20.0, dy - 5.5, 4.2, 3.4, 0.5), fur * 1.22)  # muzzle
        put(ellipse(dx + 23.0, dy - 4.6, 1.5, 1.2, 0.0), (0.06, 0.05, 0.05))  # nose
        put(ellipse(dx + 9.0, dy - 14.0, 4.6, 2.8, -0.5), fur * 0.5)  # ears
        put(ellipse(dx + 16.5, dy - 0.8, 4.2, 2.6, 0.9), fur * 0.5)
        _over(img[sl], alb * light[sl], cover)

    def __draw_book(self, img, cv, light, bx, by):
        win = cv.window(bx - 22.0, by - 22.0, bx + 22.0, by + 22.0)
        if win is None:
            return
        sl, c = win
        aa = c.pitch
        cr, sr = math.cos(-0.3), math.sin(-0.3)
        u = (c.x - bx) * cr + (c.y - by) * sr
        v = (c.y - by) * cr - (c.x - bx) * sr
        box = np.minimum(15.0 - np.abs(u), 10.0 - np.abs(v))
        cover = np.clip(box / aa + 0.5, 0.0, 1.0)
        pages = np.clip((box - 1.3) / aa + 0.5, 0.0, 1.0)
        alb = np.empty((c.h, c.w, 3), dtype=_F)
        alb[:] = np.array((0.16, 0.22, 0.45), dtype=_F)
        _over(alb, (0.95, 0.93, 0.85), pages)
        text = np.clip(np.sin(v * (2.0 * math.pi / 2.4)) / (aa * 2.6) + 0.5, 0.0, 1.0)
        text = text * np.clip((np.abs(u) - 2.2) / aa, 0.0, 1.0) * np.clip((12.2 - np.abs(u)) / aa, 0.0, 1.0)
        _over(alb, (0.42, 0.40, 0.38), text * pages * 0.6)
        _over(alb, (0.55, 0.52, 0.47), np.clip((0.5 - np.abs(u)) / aa + 0.5, 0.0, 1.0) * pages)
        _over(img[sl], alb * light[sl], cover)

    def __draw_thermos(self, img, cv, light, tx, ty):
        win = cv.window(tx - 10.0, ty - 10.0, tx + 24.0, ty + 22.0)
        if win is None:
            return
        sl, c = win
        aa = c.pitch
        alb = np.zeros((c.h, c.w, 3), dtype=_F)
        cover = np.zeros((c.h, c.w), dtype=_F)

        def disc(px, py, r, color):
            nonlocal cover
            m = np.clip((r - np.hypot(c.x - px, c.y - py)) / aa + 0.5, 0.0, 1.0)
            _over(alb, color, m)
            cover = cover + m * (1.0 - cover)

        disc(tx, ty, 6.0, (0.20, 0.42, 0.36))
        disc(tx, ty, 4.2, (0.70, 0.74, 0.76))
        disc(tx - 1.0, ty - 1.0, 1.6, (0.95, 0.97, 1.0))
        disc(tx + 14.0, ty + 11.0, 4.6, (0.92, 0.90, 0.86))
        disc(tx + 14.0, ty + 11.0, 3.4, (0.22, 0.12, 0.06))
        _over(img[sl], alb * light[sl], cover)

    def __draw_person(self, img, c, light):
        """The stargazer, lying on their back. Drawn in vector form, so the same
        code serves the picnic view, the face close-up, and the eye macro."""
        aa = c.pitch
        x, y = c.x, c.y
        hx, hy = self.__head
        fx = x - hx
        fy = y - hy
        skin = self.__skin
        hair = self.__hair
        denim = np.array((0.15, 0.25, 0.52), dtype=_F)

        alb = np.zeros((c.h, c.w, 3), dtype=_F)
        cover = np.zeros((c.h, c.w), dtype=_F)
        emit = np.zeros((c.h, c.w, 3), dtype=_F)

        def put(mask, color):
            nonlocal cover
            _over(alb, color, mask)
            cover = cover + mask * (1.0 - cover)

        def limb(ax, ay, bx, by, r0, r1, color):
            d, t = _seg(x, y, ax, ay, bx, by)
            put(np.clip((r0 + (r1 - r0) * t - d) / aa + 0.5, 0.0, 1.0), color)

        def ellipse(ex, ey, rx, ry, rot=0.0):
            cr, sr = math.cos(rot), math.sin(rot)
            eu = (x - ex) * cr + (y - ey) * sr
            ev = (y - ey) * cr - (x - ex) * sr
            return np.clip((1.0 - np.hypot(eu / rx, ev / ry)) * min(rx, ry) / aa + 0.5, 0.0, 1.0)

        # Soft shadow on the blanket, thrown away from the lantern
        sh_d, _ = _seg(x, y, hx - 5.0, hy + 4.0, hx - 6.0, hy + 150.0)
        img *= (1.0 - 0.42 * np.clip((24.0 - sh_d) / 16.0, 0.0, 1.0))[..., None]

        # Legs, shoes
        cloth = (0.85 + 0.3 * _fbm(self.__lat, x * 0.4, y * 0.12, 3))[..., None]
        limb(hx - 8.0, hy + 76.0, hx - 11.0, hy + 118.0, 7.6, 6.4, denim * cloth)
        limb(hx - 11.0, hy + 118.0, hx - 9.0, hy + 156.0, 6.4, 5.2, denim * cloth)
        limb(hx + 8.0, hy + 76.0, hx + 27.0, hy + 110.0, 7.6, 6.4, denim * cloth)
        limb(hx + 27.0, hy + 110.0, hx + 14.0, hy + 146.0, 6.4, 5.2, denim * cloth * 0.9)
        put(ellipse(hx - 10.0, hy + 164.0, 5.6, 9.5, -0.12), (0.90, 0.90, 0.86))
        put(ellipse(hx - 10.4, hy + 169.0, 3.6, 4.0, -0.12), (0.80, 0.18, 0.16))
        put(ellipse(hx + 12.0, hy + 154.0, 5.6, 9.5, 0.35), (0.90, 0.90, 0.86))
        put(ellipse(hx + 10.6, hy + 158.6, 3.6, 4.0, 0.35), (0.80, 0.18, 0.16))

        # Left arm, folded up behind the head (the hair will cover the hand)
        limb(hx - 16.0, hy + 21.0, hx - 33.0, hy + 6.0, 5.4, 4.8, self.__shirt_a * 0.92)
        limb(hx - 33.0, hy + 6.0, hx - 13.0, hy - 9.0, 4.4, 3.8, skin * 0.9)

        # Torso: a striped shirt
        top = hy + 14.0 + 5.5 * (fx / 17.0) ** 2
        half = 17.0 - 3.0 * _sstep(hy + 26.0, hy + 72.0, y)
        body = np.clip(np.minimum(np.minimum(half - np.abs(fx), y - top), hy + 80.0 - y) / aa + 0.5, 0.0, 1.0)
        fq = 2.0 * math.pi / 6.5
        stripe = np.clip(np.sin((y - hy) * fq) / (aa * fq) + 0.5, 0.0, 1.0)
        shirt = self.__shirt_a + (self.__shirt_b - self.__shirt_a) * stripe[..., None]
        shirt = shirt * (0.82 + 0.3 * _fbm(self.__lat2, x * 0.2, y * 0.2, 3))[..., None]
        shirt = shirt * (1.0 - 0.25 * (fx / 17.0) ** 2)[..., None]
        put(body, shirt)

        # Right arm, resting across the stomach
        limb(hx + 16.0, hy + 21.0, hx + 31.0, hy + 46.0, 5.4, 4.8, self.__shirt_a * 0.92)
        limb(hx + 31.0, hy + 46.0, hx + 9.0, hy + 51.0, 4.4, 3.8, skin * 0.92)
        put(ellipse(hx + 7.0, hy + 51.0, 4.6, 3.8, 0.1), skin * 0.96)

        # Hair fanned out on the blanket
        ang = np.arctan2(fy + 2.5, fx)
        strands = _fbm(self.__lat, np.cos(ang) * 7.0 + 11.0, np.sin(ang) * 7.0 + 11.0, 3)
        fan = 1.0 + 0.16 * (_vnoise(self.__lat2, np.cos(ang) * 4.0 + 9.0, np.sin(ang) * 4.0 + 9.0) - 0.5)
        fan_d = np.hypot(fx / (13.6 * fan), (fy + 2.5) / (15.2 * fan))
        hair_col = hair * (0.55 + 1.1 * strands)[..., None]
        put(np.clip((1.0 - fan_d) * 13.6 / aa + 0.5, 0.0, 1.0), hair_col)

        # Neck, ears
        limb(hx, hy + 8.0, hx, hy + 17.0, 3.9, 4.3, skin * 0.8)
        put(ellipse(hx - 9.3, hy + 0.4, 1.6, 2.5), skin * 0.82)
        put(ellipse(hx + 9.3, hy + 0.4, 1.6, 2.5), skin * 0.86)

        # Head: an oval narrowing toward the chin, lit from the lantern side
        jaw = _HEAD_RX * (1.0 - 0.17 * _sstep(0.0, _HEAD_RY, fy))
        head_q = np.hypot(fx / jaw, fy / _HEAD_RY)
        head = np.clip((1.0 - head_q) * _HEAD_RX / aa + 0.5, 0.0, 1.0)
        pores = _fbm(self.__lat2, x * 1.7, y * 1.7, 3)
        shade = (1.0 - 0.24 * head_q ** 2.5) * (1.0 + 0.10 * fx / _HEAD_RX) * (0.965 + 0.07 * pores)
        face = skin * shade[..., None]

        # Blush, nose, mouth
        for side in (-1.0, 1.0):
            d2 = (fx - side * 5.5) ** 2 + (fy - 3.5) ** 2
            _over(face, (0.95, 0.42, 0.42), 0.24 * np.exp(-d2 / (2.0 * 1.9 ** 2)))
        dark = skin * 0.55
        _over(face, dark, 0.14 * np.clip(1.0 - np.abs(fx + 1.0) / 0.7, 0.0, 1.0) * _sstep(-1.5, 0.5, fy) * (1.0 - _sstep(2.6, 3.8, fy)))
        for side in (-1.0, 1.0):
            nd = np.hypot((fx - side * 1.05) / 0.6, (fy - 4.25) / 0.34)
            _over(face, dark, 0.6 * np.clip((1.0 - nd) * 0.34 / aa + 0.5, 0.0, 1.0))
        tip = np.exp(-((fx - 0.25) ** 2 + (fy - 3.2) ** 2) / (2.0 * 0.6 ** 2))
        face *= (1.0 + 0.10 * tip)[..., None]
        _over(face, dark, 0.3 * np.clip((0.12 - np.abs(fy - 4.75 + 0.25 * (fx / 1.7) ** 2)) / aa + 0.5, 0.0, 1.0) * (np.abs(fx) < 1.7))

        mp = fx / 3.1
        mm = np.clip(1.0 - mp * mp, 0.0, 1.0)
        mid = 7.5 - 0.5 * mp * mp
        lip_top = mid - 0.52 * mm ** 0.7 * (1.0 - 0.28 * np.exp(-(mp / 0.2) ** 2))
        lip_bot = mid + 0.8 * mm ** 0.75
        in_mouth = np.abs(mp) < 1.0
        lip = skin * 0.35 + np.array((0.80, 0.28, 0.30), dtype=_F) * 0.65
        upper = np.clip(np.minimum(fy - lip_top, mid - fy) / aa + 0.5, 0.0, 1.0) * in_mouth
        lower = np.clip(np.minimum(fy - mid, lip_bot - fy) / aa + 0.5, 0.0, 1.0) * in_mouth
        _over(face, lip * 0.82, upper)
        _over(face, lip * (1.0 + 0.2 * np.exp(-((fy - mid - 0.38) / 0.2) ** 2))[..., None], lower)
        _over(face, lip * 0.35, np.clip((0.07 - np.abs(fy - mid)) / aa + 0.5, 0.0, 1.0) * (np.abs(mp) < 1.06))

        # Eyes. The right-hand one is the zoom target and holds the galaxy.
        ex, ey = self.__eye
        ix, iy = self.__pupil
        for side in (1.0, -1.0):
            ecx = ex if side > 0 else 2.0 * hx - ex
            icx = ix if side > 0 else 2.0 * hx - ix
            p = (x - ecx) / _EYE_HW
            q = y - ey + 0.1 * p * side
            pp = np.clip(1.0 - p * p, 0.0, 1.0)
            up = 1.28 * pp ** 0.6
            lo = 0.92 * pp ** 0.8
            inside = np.abs(p) < 1.0
            opening = np.clip(np.minimum(q + up, lo - q) / aa + 0.5, 0.0, 1.0) * inside
            lid_shadow = np.clip(1.0 - (q + up) / 0.55, 0.0, 1.0)

            eye = np.empty((c.h, c.w, 3), dtype=_F)
            eye[:] = np.array((0.96, 0.94, 0.92), dtype=_F)
            eye *= ((1.0 - 0.2 * p * p) * (1.0 - 0.3 * lid_shadow))[..., None]
            _over(eye, (0.92, 0.62, 0.60), 0.35 * _sstep(0.6, 1.0, np.abs(p)))

            ir = np.hypot(x - icx, y - iy)
            t = ir / _IRIS_R
            ia = np.arctan2(y - iy, x - icx)
            fibres = _fbm(self.__lat, np.cos(ia) * 9.0 + 20.0 + t * 0.8, np.sin(ia) * 9.0 + 20.0, 3)
            iris = self.__iris * (0.45 + 1.0 * fibres)[..., None]
            _over(iris, (0.95, 0.70, 0.25), 0.5 * np.exp(-((t - 0.52) / 0.1) ** 2) * fibres)
            iris *= ((1.0 - 0.8 * _sstep(0.78, 1.0, t)) * (1.0 - 0.35 * lid_shadow))[..., None]
            _over(eye, iris, np.clip((_IRIS_R - ir) / aa + 0.5, 0.0, 1.0))
            _over(eye, (0.0, 0.0, 0.0), np.clip((_PUPIL_R - ir) / (aa + 0.03) + 0.5, 0.0, 1.0))
            _over(face, eye, opening)

            # Lantern caught in the eye: kept above the pupil's centre, which
            # is where the galaxy goes.
            glint = np.clip((0.21 - np.hypot(x - icx - 0.50, y - iy + 0.56)) / (aa + 0.04) + 0.5, 0.0, 1.0)
            glint = glint + 0.6 * np.clip((0.09 - np.hypot(x - icx + 0.5, y - iy - 0.52)) / (aa + 0.03) + 0.5, 0.0, 1.0)
            emit += (glint * opening)[..., None] * np.array((1.0, 0.93, 0.80), dtype=_F)

            # Lash line, lower lid, crease, brow
            lash = np.clip((0.19 * (0.45 + 0.55 * pp) - np.abs(q + up)) / aa + 0.5, 0.0, 1.0) * (np.abs(p) < 1.08)
            _over(face, hair * 0.5, lash * 0.92)
            _over(face, dark, 0.4 * np.clip((0.06 - np.abs(q - lo)) / aa + 0.5, 0.0, 1.0) * inside)
            _over(face, dark, 0.3 * np.clip((0.07 - np.abs(q + up + 0.62)) / aa + 0.5, 0.0, 1.0) * (np.abs(p) < 0.92))
            brow_y = -2.75 - 0.4 * pp + 0.12 * p * side
            brow = np.clip((0.36 * (0.5 + 0.5 * pp) - np.abs(q - brow_y)) / aa + 0.5, 0.0, 1.0) * (np.abs(p) < 1.12)
            _over(face, hair * 0.75, brow * 0.9)

        # Fringe across the forehead
        fringe_y = -7.2 + 2.4 * (fx / _HEAD_RX) ** 2 + 0.5 * np.sin(fx * 1.25 + 1.0)
        fringe = np.clip((fringe_y - fy) / (aa + 0.15) + 0.5, 0.0, 1.0)
        tuft = _fbm(self.__lat, x * 2.3, y * 0.5, 3)
        _over(face, hair * (0.6 + 1.0 * tuft)[..., None], fringe)

        put(head, face)

        lit = alb * np.maximum(light, 0.30)
        lit += emit * cover[..., None]
        _over(img, lit, cover)
        if c.gc is not None:
            c.gc += emit * (0.3 * cover)[..., None]

    @classmethod
    def get_id(cls) -> str:
        return 'stargazer'

    @classmethod
    def get_name(cls) -> str:
        return 'Stargazer'

    @classmethod
    def get_description(cls) -> str:
        return 'Endless seamless zoom from a galaxy into the eye of someone gazing at it'
