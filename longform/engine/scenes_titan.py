"""Scene library for the Titan long-form video. Every visual is generated in code (no downloaded footage or images).
Reuses titan_haze, titan_lakes, huygens_landing and dragonfly from scenes_saturn."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, texture, space_bg, glow, smoothstep, fbm, ramp, add_layer
from scenes import ease, camera, draw_probe, TAU
from scenes_saturn import Ringed, sat_tex, _sat_sea

TITAN_ATM = (255, 170, 70)   # RGB haze rim
LIGHT = (-0.6, 0.3, 0.74)
_tex = {}


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def titan_tex(kind="haze"):
    """kind 'haze': the orange smog seen from space (soft bands, darker north hood).
    kind 'surface': the ground under the haze, as radar/infrared might show it: dark equatorial dune belt,
    bright highlands, and dark methane seas near the north pole (made-up layout)."""
    if kind in _tex:
        return _tex[kind]
    th, tw = 1024, 2048
    v = np.linspace(0, 1, th, dtype=np.float32)[:, None]
    lat = (0.5 - v) * 180.0
    a = fbm(th, tw, 2.2, 7101)
    b = fbm(th, tw, 1.5, 7102, ax=6.0, ay=1.0)
    if kind == "haze":
        band = 0.5 + 0.5 * np.cos(np.radians(lat) * 5.0 + 0.4)
        x = 0.25 * a + 0.35 * b + 0.4 * band
        t = ramp(x, [(0, (190, 120, 45)), (0.5, (220, 150, 62)), (1, (240, 185, 95))])
        t = np.broadcast_to(t, (th, tw, 3)).copy()
        hood = smoothstep(45, 70, lat)
        t = t * (1 - 0.35 * hood[..., None]) + np.array([140, 95, 45], np.float32) * 0.35 * hood[..., None]
        t = cv2.GaussianBlur(t, (0, 0), 3.0)
    else:
        c = fbm(th, tw, 2.4, 7103)
        bright = ramp(0.6 * a + 0.4 * c, [(0, (150, 120, 85)), (1, (225, 200, 160))])
        dunes = smoothstep(32, 18, np.abs(lat + 3 * (c - 0.5) * 10)) * smoothstep(0.35, 0.55, a)
        dune_c = np.array([70, 55, 40], np.float32)
        t = bright * (1 - dunes[..., None]) + dune_c * dunes[..., None]
        seamask = smoothstep(62, 70, lat) * smoothstep(0.45, 0.52, c)
        seamask = np.maximum(seamask, smoothstep(80, 84, lat) * 0.9)
        sea_c = np.array([18, 16, 22], np.float32)
        t = t * (1 - seamask[..., None]) + sea_c * seamask[..., None]
        t = cv2.GaussianBlur(t, (0, 0), 1.2)
    return _store(kind, t)


def titan_sphere(R, incl=0.15, light=LIGHT):
    return Sphere(R, light=light, incl=incl, atm=TITAN_ATM, atm_k=1.6, halo=0.2)


def _vgrad(top, bot, h=H, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    g = np.array(top, np.float32) * (1 - k) + np.array(bot, np.float32) * k
    return np.broadcast_to(g, (h, w, 3)).copy()


# ------------------------------------------------------------------ scenes
class TitanGlobe:
    """Variants: 0 intro approach, 1 slow drift with the surface glimpsed through the haze, 2 outro with Saturn behind."""

    def __init__(self, dur, variant=0, **_):
        self.v = min(variant, 2)
        if self.v == 2:
            self.sat = Ringed(150, B=0.3, light=LIGHT)
            self.sph = titan_sphere(300)
        else:
            self.sph = titan_sphere(380)

    def frame(self, t, p):
        f = space_bg(t, (3, 1))
        if self.v == 0:
            sc = 0.3 + 0.7 * ease(min(1, p * 1.3))
            self.sph.composite(f, 960, 540, titan_tex("haze"), 0.2 + t * 0.004, scale=sc)
            return camera(f, 1.0 + 0.03 * p)
        if self.v == 1:
            mix = 0.25 + 0.2 * math.sin(t * 0.25)
            self.sph.composite(f, 960, 540, titan_tex("haze"), 0.5 + t * 0.004, tex2=titan_tex("surface"), mix=mix)
            return camera(f, 1.0 + 0.06 * p, -20 * p, 0)
        self.sat.draw(f, 1450, 330, sat_tex(), 0.3 + t * 0.004)
        self.sph.composite(f, 800, 600, titan_tex("haze"), 0.8 + t * 0.004)
        return camera(f, 1.1 - 0.1 * ease(p))


class TitanDiscovery:
    """Through an old telescope: Saturn with a small moving dot of light beside it."""

    def __init__(self, dur, **_):
        self.sat = Ringed(80, B=0.35, light=(-0.3, 0.2, 0.93))
        self.dur = max(dur, 1)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt((xx - 960) ** 2 + (yy - 540) ** 2) / 470
        self.vig = smoothstep(1.02, 0.9, d)[..., None]

    def frame(self, t, p):
        f = space_bg(t, (0.5, 0))
        cx, cy = 960, 540
        f = cv2.GaussianBlur(f, (0, 0), 0.8)
        self.sat.draw(f, cx, cy, sat_tex(), 0.3)
        q = -0.6 + 1.4 * p
        a = 300
        x, y = cx + a * math.cos(q), cy + a * 0.18 * math.sin(q)
        glow(f, x, y, 7, (200, 230, 255), 1.0)
        cv2.circle(f, (int(x), int(y)), 4, (225, 240, 255), -1, cv2.LINE_AA)
        f = cv2.GaussianBlur(f, (0, 0), 1.2)
        self._pos = (int(x), int(y))
        f = (f.astype(np.float32) * self.vig).astype(np.uint8)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        x, y = getattr(self, "_pos", (1260, 540))
        return [("Titan", x, y - 60)]

    def hud(self, t, p):
        return "Telescope view (illustration)"


class TitanScale:
    """Our Moon, Titan and part of Earth, to scale."""

    def __init__(self, dur, **_):
        from scenes_moon import moon_sphere, moon_tex
        self.R = 220
        self.ti = titan_sphere(self.R, light=(-0.5, 0.25, 0.83))
        self.mo = moon_sphere(int(self.R * 3474 / 5150), light=(-0.5, 0.25, 0.83))
        self.mtex = moon_tex()
        self.er = int(self.R * 12742 / 5150)
        self.ea = Sphere(self.er, light=(-0.5, 0.25, 0.83), atm=(130, 180, 255), atm_k=1.2, halo=0.04)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.mo.composite(f, 260, 560, self.mtex, 0.1 + t * 0.003)
        self.ti.composite(f, 760, 560, titan_tex("haze"), 0.3 + t * 0.004)
        self.ea.composite(f, 1270 + self.er, 560, texture("earth"), 0.2 + t * 0.003)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [("Moon", 260, 420), ("Titan", 760, 290), ("Earth", 1560, 150)]


class TitanAtmosphere:
    """Side by side: Earth's thin air layer vs Titan's towering haze (heights roughly to scale)."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(7201)
        self.pts = [(r.uniform(1050, 1690), r.uniform(0, 1), r.uniform(0.4, 1.0)) for _ in range(160)]
        n = fbm(256, 512, 2.0, 7202)
        self.haze = cv2.resize(n, (640, 600))

    def frame(self, t, p):
        f = _vgrad((14, 8, 6), (30, 18, 12)).astype(np.uint8)
        g = ease(min(1, p * 3.0))
        ground = 820
        self._th = int(600 * g)
        # Earth column
        eh = int(60 * g)
        cv2.rectangle(f, (230, ground), (870, H), (70, 110, 60), -1)
        for k in range(eh):
            a = 1 - k / max(eh, 1)
            cv2.line(f, (230, ground - k), (870, ground - k), (int(255 * a * 0.9), int(170 * a * 0.9), int(90 * a * 0.6)), 1)
        # Titan column: 10x taller
        th = int(600 * g)
        cv2.rectangle(f, (1050, ground), (1690, H), (60, 95, 140), -1)
        if th > 2:
            region = f[ground - th:ground, 1050:1690].astype(np.float32)
            k = np.linspace(1, 0, th, dtype=np.float32)[:, None, None]
            hz = self.haze[-th:, :, None]
            col = np.array([60, 140, 230], np.float32)
            a = (0.25 + 0.65 * k ** 1.5) * (0.8 + 0.4 * hz)
            f[ground - th:ground, 1050:1690] = np.clip(region * (1 - a) + col * a, 0, 255).astype(np.uint8)
            for x, y0, sp in self.pts:
                y = ground - ((y0 + t * 0.03 * sp) % 1) * th
                cv2.circle(f, (int(x), int(y)), 2, (150, 200, 245), -1, cv2.LINE_AA)
        if g > 0.95:
            cv2.line(f, (1730, ground), (1730, ground - 600), (230, 230, 230), 2, cv2.LINE_AA)
            cv2.line(f, (1715, ground - 600), (1745, ground - 600), (230, 230, 230), 2, cv2.LINE_AA)
        return f

    def labels(self, t):
        return [("Earth", 550, 820 - 110), ("Titan", 1370, 820 - getattr(self, "_th", 600) - 50), ("~600 km", 1810, 230)]

    def hud(self, t, p):
        return "Height of the atmosphere"


class TitanVoyager:
    """A spacecraft drifts past a featureless orange ball."""

    def __init__(self, dur, **_):
        self.sph = titan_sphere(360, incl=0.1)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.sph.composite(f, 1150, 600, titan_tex("haze"), 0.1 + t * 0.003)
        draw_probe(f, -200 + 1700 * p, 250 - 80 * p, 0.6, t)
        return camera(f, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "Voyager 1 flyby, 1980 (illustration)"


class TitanSurface:
    """The ground at a landing site: dim orange haze, a hint of the Sun, rounded ice pebbles.
    Second use adds a small landed probe."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant
        bw, bh = W + 240, H
        hy = int(bh * 0.42)
        img = _vgrad((70, 120, 185), (110, 170, 230), hy, bw)
        n = fbm(512, 1024, 2.0, 7301)
        gr = _vgrad((95, 140, 190), (40, 70, 110), bh - hy, bw)
        tex = cv2.resize(n, (bw, bh - hy))[..., None]
        gr = gr * (0.8 + 0.35 * tex)
        img = np.concatenate([img, gr], 0)
        r = np.random.default_rng(7302)
        for _ in range(170):
            yy = r.uniform(0, 1) ** 1.6
            y = hy + 8 + yy * (bh - hy - 10)
            s = 4 + yy * 70 * r.uniform(0.4, 1.0)
            x = r.uniform(0, bw)
            ax, ay = int(s * r.uniform(1.0, 1.5)), int(s * 0.6)
            cv2.ellipse(img, (int(x), int(y + ay * 0.5)), (ax, int(ay * 0.5)), 0, 0, 360, (30, 50, 80), -1, cv2.LINE_AA)
            base = r.uniform(150, 215)
            cv2.ellipse(img, (int(x), int(y)), (ax, ay), 0, 0, 360, (base * 0.75, base * 0.88, base), -1, cv2.LINE_AA)
            cv2.ellipse(img, (int(x - ax * 0.25), int(y - ay * 0.35)), (max(1, ax // 3), max(1, ay // 3)), 0, 0, 360,
                        (min(255, base * 0.9), min(255, base * 1.0), min(255, base * 1.1)), -1, cv2.LINE_AA)
        img = np.clip(img, 0, 255).astype(np.uint8)
        glow(img, bw * 0.7, hy * 0.45, 60, (90, 140, 190), 0.5)
        if self.v >= 1:
            x, y = 330, int(bh * 0.80)
            cv2.ellipse(img, (x, y + 10), (150, 34), 0, 0, 360, (25, 40, 60), -1, cv2.LINE_AA)
            cv2.ellipse(img, (x, y - 10), (120, 40), 0, 0, 360, (150, 160, 175), -1, cv2.LINE_AA)
            cv2.ellipse(img, (x, y - 30), (80, 28), 0, 0, 360, (200, 205, 215), -1, cv2.LINE_AA)
        self.bg = cv2.GaussianBlur(img, (0, 0), 0.7)
        rr = np.random.default_rng(7303)
        self.dust = [(rr.uniform(0, W), rr.uniform(0, H), rr.uniform(0.3, 1.0)) for _ in range(70)]

    def frame(self, t, p):
        ox = int(240 * p) if self.v == 0 else int(240 * (1 - p))
        f = self.bg[:, ox:ox + W].copy()
        ov = np.zeros_like(f)
        for x, y, sp in self.dust:
            xx = (x + t * 25 * sp) % W
            cv2.circle(ov, (int(xx), int(y)), 2, (120, 170, 220), -1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.35, 0)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Titan's surface (artist's view)"


class TitanCycle:
    """Diagram of the methane cycle: clouds, rain, rivers, a lake, evaporation."""

    def __init__(self, dur, **_):
        img = _vgrad((50, 95, 160), (100, 160, 225))
        gy = 760
        pts = [(0, gy), (0, 520), (180, 430), (330, 520), (470, 380), (640, 560), (820, 640), (1000, gy)]
        cv2.fillPoly(img, [np.array(pts + [(1000, H), (0, H)], np.int32)], (60, 95, 140), cv2.LINE_AA)
        cv2.rectangle(img, (0, gy), (W, H), (60, 95, 140), -1)
        cv2.ellipse(img, (1450, gy + 40), (420, 70), 0, 0, 360, (35, 30, 30), -1, cv2.LINE_AA)
        self.bg = np.clip(img, 0, 255).astype(np.uint8)
        self.river = [(470, 400), (560, 520), (700, 600), (860, 690), (1000, 760), (1100, 790)]
        r = np.random.default_rng(7401)
        self.rain = [(r.uniform(150, 700), r.uniform(0, 1), r.uniform(0.7, 1.1)) for _ in range(90)]

    def frame(self, t, p):
        f = self.bg.copy()
        for k, (cx, cy) in enumerate([(300, 170), (440, 150), (560, 190), (380, 210)]):
            cv2.ellipse(f, (int(cx + 10 * math.sin(t * 0.3 + k)), cy), (150, 60), 0, 0, 360, (150, 175, 200), -1, cv2.LINE_AA)
        for x, y0, sp in self.rain:
            y = 230 + ((y0 + t * 0.12 * sp) % 1) * 300
            cv2.ellipse(f, (int(x), int(y)), (4, 7), 0, 0, 360, (130, 190, 240), -1, cv2.LINE_AA)
        cv2.polylines(f, [np.array(self.river, np.int32)], False, (40, 35, 35), 14, cv2.LINE_AA)
        for i in range(len(self.river) - 1):
            (x0, y0), (x1, y1) = self.river[i], self.river[i + 1]
            k = (t * 0.4 + i * 0.2) % 1
            cv2.circle(f, (int(x0 + (x1 - x0) * k), int(y0 + (y1 - y0) * k)), 5, (120, 140, 160), -1, cv2.LINE_AA)
        for j, bx in enumerate((1250, 1450, 1650)):
            for s in range(3):
                k = (t * 0.15 + s / 3 + j * 0.1) % 1
                pts = [(int(bx + 18 * math.sin((k * 300 - yy) * 0.05)), int(780 - k * 420 - yy)) for yy in range(0, 90, 10)]
                c = int(230 * (1 - k))
                cv2.polylines(f, [np.array(pts, np.int32)], False, (c, c, c), 3, cv2.LINE_AA)
        return camera(f, 1.0 + 0.02 * p)

    def labels(self, t):
        return [("Clouds", 440, 70), ("Methane rain", 430, 600), ("Rivers", 930, 640), ("Lake", 1800, 740), ("Evaporation", 1450, 300)]

    def hud(self, t, p):
        return "Titan's methane cycle"


class TitanSeas:
    """Titan tipped to show its north pole; a radar view replaces the haze, revealing dark seas."""

    def __init__(self, dur, **_):
        self.sph = titan_sphere(420, incl=0.85, light=(-0.3, 0.45, 0.84))

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        mix = ease(min(1, max(0, (p - 0.15) / 0.45)))
        self.sph.composite(f, 960, 560, titan_tex("haze"), 0.1 + t * 0.003, tex2=titan_tex("surface"), mix=mix)
        if 0.1 < p < 0.65:
            ang = (p - 0.1) / 0.55 * TAU
            cv2.line(f, (960, 560), (int(960 + 430 * math.cos(ang)), int(560 + 430 * math.sin(ang))), (160, 230, 160), 2, cv2.LINE_AA)
        return camera(f, 1.0 + 0.05 * p)

    def hud(self, t, p):
        return "North pole, radar view (illustration)"


def _dune_sea():
    sea = gfx.CloudSea(seed=7501)
    n = fbm(1024, 1024, 2.0, 7502)
    m = fbm(1024, 1024, 1.6, 7503)
    xs = np.linspace(0, 1, 1024, dtype=np.float32)[None, :]
    ridge = 0.5 + 0.5 * np.sin((xs * 26 + 1.5 * n) * TAU)
    ridge = ridge ** 3
    x = 0.65 * ridge + 0.2 * n + 0.15 * m
    sea.tex = ramp(x, [(0, (55, 40, 28)), (0.5, (95, 70, 45)), (1, (165, 120, 75))])[..., ::-1].astype(np.float32).copy()
    return sea


class TitanDunes:
    """Low flight along dark parallel dunes under an orange sky."""

    def __init__(self, dur, **_):
        self.sea = _dune_sea()

    def frame(self, t, p):
        img = self.sea.render(t, horizon=0.36, speed=7.0, sky_top=(40, 90, 150), sky_hor=(95, 160, 220))
        return camera(img, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "Equatorial dunes (artist's view)"


class TitanFlying:
    """A person in a spacesuit with strap-on wings, flapping slowly over the dunes."""

    def __init__(self, dur, **_):
        self.sea = _dune_sea()

    def frame(self, t, p):
        img = self.sea.render(t, horizon=0.5, speed=9.0, sky_top=(40, 90, 150), sky_hor=(95, 160, 220))
        cx = 900 + 140 * math.sin(t * 0.2)
        cy = 330 + 30 * math.sin(t * 0.5)
        flap = math.sin(t * 2.2)
        for side in (-1, 1):
            tipx = cx + side * 330
            tipy = cy - 40 - 110 * flap
            midx = cx + side * 170
            midy = cy - 20 - 50 * flap
            wing = np.array([[cx + side * 20, cy - 25], [midx, midy - 20], [tipx, tipy], [midx, midy + 40], [cx + side * 20, cy + 15]], np.int32)
            cv2.fillPoly(img, [wing], (220, 225, 230), cv2.LINE_AA)
            cv2.polylines(img, [wing], True, (120, 130, 140), 2, cv2.LINE_AA)
        x, y = int(cx), int(cy)
        cv2.ellipse(img, (x, y + 10), (34, 70), 0, 0, 360, (235, 238, 240), -1, cv2.LINE_AA)
        for side in (-1, 1):
            cv2.line(img, (x + side * 14, y + 70), (x + side * 22, y + 135), (225, 228, 232), 16, cv2.LINE_AA)
        cv2.circle(img, (x, y - 70), 32, (235, 238, 240), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y - 70), (22, 16), 0, 0, 360, (90, 60, 40), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x - 6, y - 75), (8, 5), 0, 0, 360, (200, 170, 140), -1, cv2.LINE_AA)
        cv2.rectangle(img, (x - 26, y - 30), (x + 26, y - 5), (60, 120, 200), -1, cv2.LINE_AA)
        return camera(img, 1.0 + 0.02 * p)

    def hud(self, t, p):
        return "Flying on Titan (artist's idea)"


class TitanInterior:
    """Cutaway: icy crust, liquid water ocean, ice-and-rock interior (thicknesses not to scale)."""
    LAYERS = [(1.00, (200, 185, 160), "Icy crust"), (0.93, (60, 110, 200), "Water ocean"),
              (0.78, (140, 130, 120), "Ice and rock interior")]

    def __init__(self, dur, **_):
        self.R = 420
        self.sph = titan_sphere(self.R, incl=0.15)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy, R = 700, 560, self.R
        rgb, a = self.sph.layer(titan_tex("haze"), 0.3 + t * 0.004)
        add_layer(f, rgb, a, cx, cy)
        wob = 0.05 * math.sin(t * 1.1)
        for fr, col, _ in self.LAYERS:
            c = tuple(int(min(255, v * (1 + wob))) for v in col[::-1])
            cv2.ellipse(f, (cx, cy), (int(R * fr), int(R * fr)), 0, -90, 90, c, -1, cv2.LINE_AA)
        cv2.line(f, (cx, cy - R), (cx, cy + R), (60, 60, 60), 2, cv2.LINE_AA)
        for (fr, _, _), y in zip(self.LAYERS, [300, 520, 740]):
            ex = cx + int(R * (fr - 0.04)) if fr < 1 else cx + int(R * 0.97 * math.cos(-0.9))
            ey = cy if fr < 1 else cy + int(R * 0.97 * math.sin(-0.9))
            if fr == 0.78:
                ex = cx + int(R * 0.35)
            if fr == 0.93:
                ex, ey = cx + int(R * 0.855), cy + 40
            cv2.line(f, (ex, ey), (1250, y), (235, 235, 235), 2, cv2.LINE_AA)
            cv2.circle(f, (ex, ey), 6, (255, 255, 255), -1, cv2.LINE_AA)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [(n, 1520, y) for (_, _, n), y in zip(self.LAYERS, [300, 520, 740])]

    def hud(self, t, p):
        return "Inside Titan (not to scale)"


TABLE = {
    "titan_discovery": TitanDiscovery, "titan_scale": TitanScale, "titan_atmosphere": TitanAtmosphere,
    "titan_voyager": TitanVoyager, "titan_cycle": TitanCycle, "titan_seas": TitanSeas, "titan_dunes": TitanDunes,
    "titan_flying": TitanFlying, "titan_interior": TitanInterior,
}
VARIANT = {"titan_globe": TitanGlobe, "titan_surface": TitanSurface}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual in VARIANT:
        return VARIANT[visual](dur, variant=occurrence)
    return TABLE[visual](dur)
