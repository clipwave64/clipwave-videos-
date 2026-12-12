"""Scene library for the Pluto long-form video. Every visual is generated in code (no downloaded footage)."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, texture, space_bg, glow, smoothstep, fbm, ramp, add_layer
from scenes import ease, camera, TAU

SUN_BGR = (150, 225, 255)
_tex = {}


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def _heart_mask(th, tw, cu, cv, size):
    """Implicit heart curve on an equirectangular map, centred at (cu, cv) in 0..1, 'size' in map-height units."""
    ys, xs = np.mgrid[0:th, 0:tw].astype(np.float32)
    x = (xs / tw - cu) * 2.0 / size          # longitude stretched (2:1 map)
    y = -(ys / th - cv) / size
    y = y * 1.15 - 0.15
    x2 = x * x * 1.1
    val = (x2 + y * y - 1) ** 3 - x2 * y ** 3
    return (val < 0).astype(np.float32), xs / tw, ys / th


def pluto_tex():
    """Pluto map (BGR): beige/orange crust, dark red-brown equatorial band, bright heart (smooth left lobe)."""
    if "pluto" in _tex:
        return _tex["pluto"]
    th, tw = 1024, 2048
    lat = np.linspace(math.pi / 2, -math.pi / 2, th, dtype=np.float32)[:, None]
    a = fbm(th, tw, 2.1, 2101)
    b = fbm(th, tw, 1.5, 2102, ax=1.4)
    base = ramp(0.7 * a + 0.3 * b, [(0, (150, 112, 82)), (0.5, (198, 162, 124)), (0.8, (226, 200, 166)), (1, (240, 226, 204))])
    # dark reddish equatorial belt (broken into patches)
    belt = np.exp(-((lat + 0.12) / 0.32) ** 2) * smoothstep(0.42, 0.62, fbm(th, tw, 1.8, 2103, ax=0.7))
    dark = np.array([88, 46, 30], np.float32)
    t = base * (1 - 0.85 * belt[..., None]) + dark * 0.85 * belt[..., None]
    # bright polar cap tint
    pol = smoothstep(0.9, 1.3, lat) * 0.4
    t = t * (1 - pol[..., None]) + np.array([232, 214, 190], np.float32) * pol[..., None]
    img = t.astype(np.float32)
    # craters (outside the heart)
    r = np.random.default_rng(2104)
    for _ in range(260):
        rad = int(min(28, r.pareto(2.4) * 4 + 2))
        x0, y0 = int(r.uniform(0, tw)), int(r.uniform(rad + 10, th - rad - 10))
        base_c = img[y0, x0].copy()
        cv2.circle(img, (x0, y0), rad, tuple(float(c) * 0.85 for c in base_c), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x0, y0), (rad, rad), 0, 200, 340, tuple(min(255.0, float(c) * 1.15) for c in base_c), max(1, rad // 6), cv2.LINE_AA)
    # the heart (Tombaugh Regio), centred near u=0.5, a little north of the equator
    m, U, V = _heart_mask(th, tw, 0.5, 0.42, 0.16)
    m = cv2.GaussianBlur(m, (0, 0), 3)
    left = m * smoothstep(0.505, 0.47, U)          # Sputnik Planitia: smoother, whiter
    heart_col = np.array([246, 238, 226], np.float32)
    grain = fbm(th, tw, 1.6, 2105)[..., None]
    img = img * (1 - m[..., None]) + (heart_col * (0.88 + 0.12 * grain)) * m[..., None]
    img = img * (1 - 0.06 * left[..., None]) + np.array([240, 246, 250], np.float32) * 0.06 * left[..., None]
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return _store("pluto", img)


def charon_tex():
    if "charon" in _tex:
        return _tex["charon"]
    th, tw = 512, 1024
    lat = np.linspace(math.pi / 2, -math.pi / 2, th, dtype=np.float32)[:, None]
    a = fbm(th, tw, 2.0, 2111)
    t = ramp(a, [(0, (110, 108, 106)), (0.5, (160, 156, 152)), (1, (200, 196, 190))])
    cap = smoothstep(0.95, 1.3, lat)[..., None] * np.ones((1, tw, 1), np.float32)
    t = t * (1 - 0.8 * cap) + np.array([120, 60, 40], np.float32) * 0.8 * cap
    img = t.astype(np.float32)
    r = np.random.default_rng(2112)
    for _ in range(140):
        rad = int(min(18, r.pareto(2.4) * 3 + 2))
        x0, y0 = int(r.uniform(0, tw)), int(r.uniform(rad + 5, th - rad - 5))
        bc = img[y0, x0].copy()
        cv2.circle(img, (x0, y0), rad, tuple(float(c) * 0.8 for c in bc), -1, cv2.LINE_AA)
    return _store("charon", cv2.GaussianBlur(img, (0, 0), 0.8))


def pluto_sphere(R, light=(-0.6, 0.25, 0.76), incl=0.25):
    return Sphere(R, light=light, incl=incl, atm=(150, 190, 255), atm_k=0.12, halo=0.03, ambient=0.01)


def charon_sphere(R, light=(-0.6, 0.25, 0.76)):
    return Sphere(R, light=light, incl=0.25, atm_k=0.0, halo=0.02, ambient=0.01)


def sun(f, x, y, r, k=1.0):
    glow(f, x, y, r * 2.2, (60, 150, 255), 0.5 * k)
    glow(f, x, y, r * 1.1, SUN_BGR, 0.9 * k)
    cv2.circle(f, (int(x), int(y)), int(r), (220, 248, 255), -1, cv2.LINE_AA)


def draw_nh(f, x, y, s, ang=0.0):
    """New Horizons, simplified: triangular body, big white dish, one RTG boom (no solar panels)."""
    ca, sa = math.cos(ang), math.sin(ang)

    def P(px, py):
        return (int(x + (px * ca - py * sa) * s), int(y + (px * sa + py * ca) * s))
    body = np.array([P(-50, 40), P(55, 40), P(10, -45)], np.int32)
    cv2.fillPoly(f, [body], (60, 150, 200), cv2.LINE_AA)       # gold foil
    cv2.polylines(f, [body], True, (150, 210, 235), 2, cv2.LINE_AA)
    cv2.line(f, P(30, 20), P(150, 70), (170, 170, 175), max(1, int(4 * s)), cv2.LINE_AA)   # RTG boom
    c = P(150, 70)
    cv2.circle(f, c, max(2, int(14 * s)), (60, 60, 65), -1, cv2.LINE_AA)
    cv2.ellipse(f, P(0, -60), (max(3, int(72 * s)), max(2, int(26 * s))), math.degrees(ang), 0, 360, (235, 235, 240), -1, cv2.LINE_AA)
    cv2.ellipse(f, P(0, -60), (max(3, int(72 * s)), max(2, int(26 * s))), math.degrees(ang), 0, 360, (150, 150, 160), 2, cv2.LINE_AA)
    cv2.line(f, P(0, -60), P(0, -95), (200, 200, 205), max(1, int(3 * s)), cv2.LINE_AA)


def _arrow(f, p0, p1, col, th=4):
    cv2.arrowedLine(f, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, th, cv2.LINE_AA, tipLength=0.15)


def kepler(M, e):
    E = M
    for _ in range(8):
        E = E - (E - e * math.sin(E) - M) / (1 - e * math.cos(E))
    return E


def dim_bg(t, k=0.7):
    return (space_bg(t, (1, 0)) * k).astype(np.uint8)


# ------------------------------------------------------------------ scenes
class PlutoCloseup:
    """Variants: 0 intro approach, 1 side drift, 2 outro pull-back with Charon."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant % 3
        self.s = pluto_sphere(400 if self.v != 1 else 440, light=(-0.65, 0.3, 0.7) if self.v != 1 else (0.7, 0.25, 0.67))
        self.c = charon_sphere(110)

    def frame(self, t, p):
        f = space_bg(t, (4, 1.5))
        if self.v == 0:
            sc = 0.3 + 0.7 * ease(min(1, p * 1.2))
            self.s.composite(f, 1060, 560, pluto_tex(), 0.32 + t * 0.004, scale=sc)
            return camera(f, 1 + 0.03 * p)
        if self.v == 1:
            self.s.composite(f, 800, 560, pluto_tex(), 0.62 + t * 0.004)
            return camera(f, 1.0 + 0.08 * p, -30 * p, 0)
        self.c.composite(f, 1600, 260, charon_tex(), 0.3 + t * 0.004)
        self.s.composite(f, 860, 580, pluto_tex(), 0.38 + t * 0.004)
        return camera(f, 1.12 - 0.12 * ease(p))


class PlanetX:
    """Outer solar system: Uranus and Neptune on their orbits, a faint '?' world searched for beyond."""

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = dim_bg(t)
        cx, cy = 260, 540
        sun(f, cx, cy, 26)
        ov = np.zeros_like(f)
        for rr in (560, 880):
            cv2.ellipse(ov, (cx, cy), (rr, int(rr * 0.42)), 0, -60, 60, (150, 150, 150), 2, cv2.LINE_AA)
        cv2.ellipse(ov, (cx, cy), (1300, int(1300 * 0.42)), 0, -40, 40, (90, 120, 200), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.6, 0)
        qu, qn = -0.35 + t * 0.01, 0.25 + t * 0.006
        self.u = (cx + 560 * math.cos(qu), cy + 560 * 0.42 * math.sin(qu))
        self.n = (cx + 880 * math.cos(qn), cy + 880 * 0.42 * math.sin(qn))
        for (x, y), col in ((self.u, (230, 230, 170)), (self.n, (240, 160, 80))):
            glow(f, x, y, 18, col, 0.6)
            cv2.circle(f, (int(x), int(y)), 13, col, -1, cv2.LINE_AA)
        # pulsing search ring around an empty spot
        sx, sy = cx + 1300 * math.cos(0.1), cy + 1300 * 0.42 * math.sin(0.1)
        k = 0.5 + 0.5 * math.sin(t * 2)
        cv2.circle(f, (int(sx), int(sy)), int(50 + 20 * k), (90, 160, 255), 2, cv2.LINE_AA)
        self.x = (sx, sy)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("Uranus", int(self.u[0]), int(self.u[1] + 44)), ("Neptune", int(self.n[0]), int(self.n[1] + 44)),
                ("Planet X ?", int(self.x[0]), int(self.x[1] + 100))]

    def hud(self, t, p):
        return "Lowell's search, 1906 (diagram)"


class PlutoFarm:
    """Night over flat Kansas farmland: a farmhouse, a windmill and a homemade telescope on a tripod."""

    def __init__(self, dur, **_):
        yy = np.arange(H, dtype=np.float32)[:, None]
        k = np.clip(yy / (H * 0.72), 0, 1)
        sky = (np.array([40, 18, 8], np.float32) * (1 - k) + np.array([110, 70, 40], np.float32) * k)
        self.sky = np.repeat(sky[:, None, :], W, axis=1).reshape(H, W, 3)
        self.ground_y = 820

    def frame(self, t, p):
        st = space_bg(t, (2, 0)).astype(np.float32)
        f = np.clip(self.sky + st * 0.9, 0, 255).astype(np.uint8)
        gy = self.ground_y
        cv2.rectangle(f, (0, gy), (W, H), (14, 18, 16), -1)
        # wheat-field rows
        for i in range(12):
            y = gy + int((i / 12) ** 1.6 * (H - gy))
            cv2.line(f, (0, y), (W, y), (22, 30, 28), 2)
        # farmhouse
        hx = 260
        cv2.rectangle(f, (hx, gy - 150), (hx + 260, gy), (10, 10, 12), -1)
        cv2.fillPoly(f, [np.array([(hx - 20, gy - 150), (hx + 130, gy - 250), (hx + 280, gy - 150)], np.int32)], (10, 10, 12), cv2.LINE_AA)
        cv2.rectangle(f, (hx + 40, gy - 110), (hx + 90, gy - 60), (80, 170, 230), -1)
        glow(f, hx + 65, gy - 85, 40, (40, 110, 180), 0.35)
        # windmill
        wx = 600
        cv2.line(f, (wx - 40, gy), (wx, gy - 330), (12, 12, 14), 6, cv2.LINE_AA)
        cv2.line(f, (wx + 40, gy), (wx, gy - 330), (12, 12, 14), 6, cv2.LINE_AA)
        for k in range(8):
            a = t * 0.6 + k * TAU / 8
            cv2.line(f, (wx, gy - 330), (int(wx + 80 * math.cos(a)), int(gy - 330 + 80 * math.sin(a))), (12, 12, 14), 7, cv2.LINE_AA)
        # telescope on tripod, slowly sweeping
        tx, ty = 1350, gy - 170
        for dx in (-90, 0, 90):
            cv2.line(f, (tx, ty), (tx + dx, gy), (12, 12, 14), 7, cv2.LINE_AA)
        a = -0.75 + 0.06 * math.sin(t * 0.25)
        L = 260
        p0 = (int(tx - 0.35 * L * math.cos(a)), int(ty - 0.35 * L * math.sin(a)))
        p1 = (int(tx + 0.65 * L * math.cos(a)), int(ty + 0.65 * L * math.sin(a)))
        cv2.line(f, p0, p1, (12, 12, 14), 34, cv2.LINE_AA)
        cv2.line(f, p0, p1, (40, 40, 46), 2, cv2.LINE_AA)
        glow(f, 1700, 230, 22, (230, 200, 160), 0.5)   # a bright planet (Jupiter) in the sky
        cv2.circle(f, (1700, 230), 6, (225, 235, 245), -1, cv2.LINE_AA)
        return camera(f, 1.0 + 0.05 * p)

    def hud(self, t, p):
        return "Burdett, Kansas (artist's view)"


class PlutoDiscovery:
    """A blink comparator: two negative plates (black stars on white) alternate; one dot jumps."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(2121)
        self.stars = [(r.uniform(260, 1660), r.uniform(150, 930), r.choice([2, 2, 3, 3, 4, 6])) for _ in range(650)]
        self.a = (1010, 520)
        self.b = (1046, 528)

    def plate(self, which):
        f = np.full((H, W, 3), (40, 40, 44), np.uint8)
        cv2.rectangle(f, (220, 110), (1700, 970), (226, 228, 222), -1)
        for x, y, s in self.stars:
            cv2.circle(f, (int(x), int(y)), int(s), (40, 40, 40), -1, cv2.LINE_AA)
        x, y = self.a if which == 0 else self.b
        cv2.circle(f, (x, y), 3, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.rectangle(f, (220, 110), (1700, 970), (120, 120, 120), 3)
        return f

    def frame(self, t, p):
        if not hasattr(self, "_p"):
            self._p = (self.plate(0), self.plate(1))
        which = int(t / 0.7) % 2
        f = self._p[which].copy()
        if p > 0.55:
            k = min(1, (p - 0.55) / 0.08)
            cx, cy = (self.a[0] + self.b[0]) // 2, (self.a[1] + self.b[1]) // 2
            cv2.circle(f, (cx, cy), 70, (40, 60, 230), int(2 + 2 * k), cv2.LINE_AA)
        z = 1.0 + 0.5 * ease(smoothstep(0.5, 0.9, np.float32(p)).item())
        cx, cy = (self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2
        return camera(f, z, (cx - W / 2) * (z - 1) / z * 0.9, (cy - H / 2) * (z - 1) / z * 0.9)

    def hud(self, t, p):
        return f"Plate: January {23 if int(t / 0.7) % 2 == 0 else 29}, 1930"


class PlutoNaming:
    def __init__(self, dur, **_):
        self.s = pluto_sphere(300)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.s.composite(f, 1380, 560, pluto_tex(), 0.3 + t * 0.005)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("PLUTO", 560, 470), ("P . L .  =  Percival Lowell", 560, 560)]


class PlutoScale:
    """Earth, the Moon, Pluto and Charon to scale (radii 6371 / 1737 / 1188 / 606 km)."""

    def __init__(self, dur, **_):
        L = (-0.5, 0.25, 0.83)
        self.e = Sphere(330, light=L, atm=(130, 180, 255), atm_k=1.2)
        self.mo = Sphere(90, light=L, atm_k=0.0, halo=0.02)
        self.p = pluto_sphere(62, light=L)
        self.c = charon_sphere(31, light=L)

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.e.composite(f, 520, 540, texture("earth"), 0.3 + t * 0.01)
        self.mo.composite(f, 1060, 540, texture("rock_small"), t * 0.006)
        self.p.composite(f, 1400, 540, pluto_tex(), 0.4 + t * 0.006)
        self.c.composite(f, 1640, 540, charon_tex(), t * 0.006)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("EARTH", 520, 178), ("MOON", 1060, 400), ("PLUTO", 1400, 420), ("CHARON", 1640, 450)]


class PlutoOrbit:
    """Pluto's stretched, tilted orbit dipping inside Neptune's near-circle."""

    def __init__(self, dur, **_):
        self.S, self.tilt = 13.5, 0.5
        self.dur = dur

    def proj(self, x, y, z=0.0):
        return 960 + x * self.S, 520 + (y * self.tilt - z * 0.85) * self.S

    def frame(self, t, p):
        f = dim_bg(t)
        ov = np.zeros_like(f)
        th = np.linspace(0, TAU, 500)
        for a, col in ((19.2, (150, 150, 150)), (30.1, (230, 160, 90))):
            pts = np.array([self.proj(a * math.cos(q), a * math.sin(q)) for q in th], np.int32)
            cv2.polylines(ov, [pts], True, col, 2, cv2.LINE_AA)
        a, e, inc = 39.5, 0.249, math.radians(17)
        b = a * math.sqrt(1 - e * e)

        def pos(E):
            x, y = a * (math.cos(E) - e), b * math.sin(E)
            return self.proj(x, y * math.cos(inc), y * math.sin(inc) * 0.6)
        pts = np.array([pos(E) for E in th], np.int32)
        cv2.polylines(ov, [pts], True, (120, 200, 255), 3, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.75, 0)
        sun(f, 960, 520, 16)
        yrs = t * 248 * 1.15 / max(self.dur, 1)
        E = kepler(TAU * yrs / 248 + math.pi * 0.85, e)
        x, y = pos(E)
        glow(f, x, y, 14, (190, 210, 230), 0.6)
        cv2.circle(f, (int(x), int(y)), 9, (200, 215, 235), -1, cv2.LINE_AA)
        qn = TAU * yrs / 164.8 - 3.866   # keeps Neptune well away from Pluto (3:2 resonance)
        nx, ny = self.proj(30.1 * math.cos(qn), 30.1 * math.sin(qn))
        cv2.circle(f, (int(nx), int(ny)), 10, (240, 160, 80), -1, cv2.LINE_AA)
        self._pos = [("Pluto", int(x), int(y + 36)), ("Neptune", int(nx), int(ny + 36))]
        self._y = yrs % 248
        return f

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return f"Year {getattr(self, '_y', 0):.0f} of 248"


def pluto_terrain(kind="plain"):
    key = "terr_" + kind
    if key in _tex:
        return _tex[key]
    tr = gfx.Terrain(seed=2131 if kind == "plain" else 2141, kind="hills")
    s = tr.size
    ys, xs = np.mgrid[0:s, 0:s].astype(np.float32)
    if kind == "plain":
        tr.h = tr.h * 0.35
        col_stops = [(0, (150, 128, 112)), (0.5, (200, 186, 170)), (1, (236, 228, 218))]
    else:
        # blocky water-ice mountains on one side, a flat nitrogen plain on the other
        blocks = np.floor(fbm(s, s, 1.2, 2142) * 9) / 9
        mtn = cv2.GaussianBlur(tr.h, (0, 0), 4) * 1.1 + cv2.GaussianBlur(blocks, (0, 0), 3) * 40
        side = smoothstep(380, 560, (ys + 60 * np.sin(xs / 90.0)))
        flat = np.full_like(tr.h, float(tr.h.min()) + 4) + fbm(s, s, 2.2, 2143) * 2
        tr.h = (mtn * (1 - side) + flat * side).astype(np.float32)
        tr._plain = side
        col_stops = [(0, (120, 96, 82)), (0.5, (190, 170, 150)), (1, (238, 232, 224))]
    tr.h = cv2.GaussianBlur(tr.h.astype(np.float32), (0, 0), 1.2)
    gy, gx = np.gradient(tr.h)
    n = np.dstack([-gx, -gy, np.ones_like(gx) * 1.4]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([0.6, -0.2, 0.55]); L /= np.linalg.norm(L)
    lam = np.clip((n * L).sum(2), 0, 1)
    tone = fbm(s, s, 1.6, 2133)
    col = ramp(tone, col_stops)
    if kind != "plain":
        col = col * (1 - tr._plain[..., None]) + np.array([235, 236, 238], np.float32) * tr._plain[..., None] * (0.9 + 0.1 * tone[..., None])
    col *= (0.25 + 0.9 * lam)[..., None]
    tr.col = np.clip(col, 0, 255).astype(np.float32)[..., ::-1].copy()
    _tex[key] = tr
    return tr


class PlutoSurface:
    """Icy plain under a black sky, the Sun a tiny brilliant star, Charon hanging still."""

    def __init__(self, dur, **_):
        self.tr = pluto_terrain("plain")
        self.c = charon_sphere(70, light=(-0.9, 0.2, 0.4))

    def frame(self, t, p):
        img = self.tr.render(300 + t * 1.2, 400, 0.4, cam_alt=12.0, pitch=0.06, fog_col=(70, 60, 55), fog_dist=900,
                             sky_top=(8, 4, 2), sky_hor=(40, 26, 20))
        sky = (img.mean(axis=2) < 45).astype(np.float32)
        sky = cv2.GaussianBlur(cv2.erode(sky, np.ones((3, 3), np.uint8)), (0, 0), 1.5)[..., None]
        ov = np.zeros_like(img)
        st = space_bg(t, (0.5, 0))
        ov = np.maximum(ov, (st * 0.8).astype(np.uint8))
        glow(ov, 520, 180, 18, SUN_BGR, 1.0)
        cv2.circle(ov, (520, 180), 5, (255, 255, 255), -1, cv2.LINE_AA)
        self.c.composite(ov, 1450, 170, charon_tex(), 0.2)
        out = np.clip(img.astype(np.float32) * (1 - sky * 0.6) + ov.astype(np.float32) * sky, 0, 255).astype(np.uint8)
        return out

    def hud(self, t, p):
        return "On Pluto (artist's view)"


class PlutoCharon:
    """Pluto and Charon circling a point in space between them, always facing each other."""

    def __init__(self, dur, **_):
        self.p = pluto_sphere(130)
        self.c = charon_sphere(66)

    def frame(self, t, p):
        f = space_bg(t, (1.5, 0))
        cx, cy = 960, 540
        q = TAU * t / 16.0
        D, mr = 760, 0.108
        px, py = cx - D * mr * math.cos(q), cy - D * mr * math.sin(q) * 0.38
        qx, qy = cx + D * (1 - mr) * math.cos(q), cy + D * (1 - mr) * math.sin(q) * 0.38
        ov = np.zeros_like(f)
        cv2.ellipse(ov, (cx, cy), (int(D * (1 - mr)), int(D * (1 - mr) * 0.38)), 0, 0, 360, (150, 150, 160), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.5, 0)
        face = 0.45 + q / TAU            # same faces toward each other
        order = [(qx, qy, self.c, charon_tex(), face + 0.5), (px, py, self.p, pluto_tex(), face)]
        if math.sin(q) > 0:
            order = order[::-1]
        for x, y, s, tx, lo in order:
            s.composite(f, x, y, tx, lo % 1.0)
        cv2.drawMarker(f, (cx, cy), (90, 200, 255), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
        self._pos = [("Pluto", int(px), int(py + 150)), ("Charon", int(qx), int(qy + 95))]
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "Both circle a point between them (not to scale)"


class PlutoMoons:
    MOONS = [("Styx", 300, 9.0), ("Nix", 380, 12.0), ("Kerberos", 460, 15.0), ("Hydra", 540, 18.0)]

    def __init__(self, dur, **_):
        self.p = pluto_sphere(60)
        self.c = charon_sphere(30)

    def frame(self, t, p):
        f = dim_bg(t, 0.8)
        cx, cy = 960, 500
        ov = np.zeros_like(f)
        for _, r, _ in [("Charon", 190, 0)] + self.MOONS:
            cv2.ellipse(ov, (cx, cy), (int(r * 1.6), int(r * 0.5)), 0, 0, 360, (140, 140, 150), 1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.6, 0)
        self.p.composite(f, cx, cy, pluto_tex(), 0.4 + t * 0.01)
        qc = TAU * t / 6.0
        self.c.composite(f, cx + 190 * 1.6 * math.cos(qc), cy + 190 * 0.5 * math.sin(qc), charon_tex(), 0.3)
        self._pos = [("Charon", int(cx + 190 * 1.6 * math.cos(qc)), int(cy + 190 * 0.5 * math.sin(qc) + 50))]
        for i, (name, r, per) in enumerate(self.MOONS):
            q = TAU * t / per + i * 1.7
            x, y = cx + r * 1.6 * math.cos(q), cy + r * 0.5 * math.sin(q)
            glow(f, x, y, 8, (200, 200, 210), 0.5)
            cv2.circle(f, (int(x), int(y)), 5, (215, 215, 220), -1, cv2.LINE_AA)
            self._pos.append((name, int(x), int(y + 32)))
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "Pluto's 5 moons (not to scale)"


class PlutoKuiper:
    """Top-down: the giant planets' orbits and a wide ring of icy bodies beyond Neptune."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(2151)
        n = 2600
        self.a = r.uniform(30, 50, n) ** 1.0
        self.a = np.where(r.random(n) < 0.3, 39.4 + r.normal(0, 0.6, n), self.a)
        self.q0 = r.uniform(0, TAU, n)
        self.br = r.uniform(0.3, 1.0, n)
        self.S, self.tilt = 14.0, 0.55

    def frame(self, t, p):
        f = dim_bg(t, 0.6)
        cx, cy = 960, 540
        ov = np.zeros_like(f)
        for a in (5.2, 9.5, 19.2, 30.1):
            cv2.ellipse(ov, (cx, cy), (int(a * self.S), int(a * self.S * self.tilt)), 0, 0, 360, (150, 150, 150), 1, cv2.LINE_AA)
        q = self.q0 + TAU * t / (self.a ** 1.5) * 1.2
        x = (cx + self.a * self.S * np.cos(q)).astype(np.int32)
        y = (cy + self.a * self.S * self.tilt * np.sin(q)).astype(np.int32)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        ov[y[ok], x[ok]] = (np.array([200, 210, 225])[None, :] * self.br[ok, None]).astype(np.uint8)
        ov = cv2.dilate(ov, np.ones((2, 2), np.uint8))
        f = cv2.addWeighted(f, 1, ov, 0.9, 0)
        sun(f, cx, cy, 12)
        qp = 2.2 + TAU * t / (39.5 ** 1.5) * 1.2
        px, py = cx + 39.5 * self.S * math.cos(qp), cy + 39.5 * self.S * self.tilt * math.sin(qp)
        glow(f, px, py, 14, (120, 200, 255), 0.9)
        cv2.circle(f, (int(px), int(py)), 7, (150, 215, 255), -1, cv2.LINE_AA)
        self._pos = [("Pluto", int(px), int(py + 34))]
        if p > 0.55:
            ex, ey = cx + 70 * self.S * math.cos(5.0), cy + 70 * self.S * self.tilt * math.sin(5.0)
            k = min(1.0, (p - 0.55) / 0.1)
            glow(f, ex, ey, 14, (90, 120, 255), 0.9 * k)
            cv2.circle(f, (int(ex), int(ey)), 7, (130, 160, 255), -1, cv2.LINE_AA)
            self._pos.append(("A world as big as Pluto", int(ex), int(ey + 34)))
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "The Kuiper Belt (diagram)"


class PlutoVote:
    """Nine planets in a row; Pluto slides down out of the line to become a dwarf planet."""
    PL = [("Mercury", 12, (175, 172, 168)), ("Venus", 22, (225, 205, 160)), ("Earth", 23, (90, 150, 230)),
          ("Mars", 15, (200, 110, 70)), ("Jupiter", 60, (215, 185, 150)), ("Saturn", 52, (225, 205, 155)),
          ("Uranus", 34, (170, 225, 230)), ("Neptune", 33, (90, 140, 240)), ("Pluto", 8, (215, 195, 170))]

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = dim_bg(t, 0.8)
        xs = np.linspace(170, 1760, 9)
        drop = ease(smoothstep(0.45, 0.8, np.float32(p)).item())
        self._pos = []
        for (name, r, col), x in zip(self.PL, xs):
            y = 470
            if name == "Pluto":
                y += 260 * drop
            bgr = col[::-1]
            glow(f, x, y, r * 1.3, bgr, 0.35)
            cv2.circle(f, (int(x), int(y)), r, bgr, -1, cv2.LINE_AA)
            cv2.ellipse(f, (int(x), int(y)), (r, r), 0, 30, 150, tuple(int(c * 0.6) for c in bgr), max(2, r // 3), cv2.LINE_AA)
            if name == "Saturn":
                cv2.ellipse(f, (int(x), int(y)), (int(r * 1.8), int(r * 0.45)), -12, 0, 360, (170, 200, 220), 3, cv2.LINE_AA)
            self._pos.append((name if not (name == "Pluto" and drop > 0.5) else "Pluto: dwarf planet", int(x), int(y + max(r, 20) + 40)))
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "Prague, August 24, 2006"


class NHJourney:
    """Earth to Jupiter to Pluto: the trajectory drawn as the year counter runs 2006 to 2015."""

    def __init__(self, dur, **_):
        self.S, self.tilt = 20.0, 0.5

    def proj(self, a, q):
        return 380 + a * self.S * math.cos(q), 540 + a * self.S * self.tilt * math.sin(q)

    def frame(self, t, p):
        f = dim_bg(t)
        ov = np.zeros_like(f)
        th = np.linspace(-1.2, 1.2, 300)
        for a in (1.0, 5.2, 9.5, 19.2, 30.1):
            pts = np.array([self.proj(a, q) for q in np.linspace(0, TAU, 400)], np.int32) if a < 6 else \
                np.array([self.proj(a, q) for q in th], np.int32)
            cv2.polylines(ov, [pts], a < 6, (130, 130, 140), 1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.7, 0)
        sun(f, 380, 540, 14)
        # path: Earth (1 AU, q=-0.4) -> Jupiter (5.2, q=0.1) -> Pluto (32.9 AU, q=0.35)
        k = ease(p)
        n = 200
        s = np.linspace(0, 1, n)
        a = 1.0 + (32.9 - 1.0) * s ** 1.35
        q = -0.4 + 0.75 * (1 - (1 - s) ** 2.2)
        pts = np.array([self.proj(ai, qi) for ai, qi in zip(a, q)], np.int32)
        m = max(2, int(n * k))
        cv2.polylines(f, [pts[:m]], False, (120, 220, 255), 3, cv2.LINE_AA)
        jx, jy = self.proj(5.2, 0.1)
        cv2.circle(f, (int(jx), int(jy)), 12, (150, 185, 215), -1, cv2.LINE_AA)
        px, py = self.proj(32.9, 0.35)
        glow(f, px, py, 12, (190, 210, 230), 0.6)
        cv2.circle(f, (int(px), int(py)), 7, (200, 215, 235), -1, cv2.LINE_AA)
        ex, ey = self.proj(1.0, -0.4 + t * 0.4)
        cv2.circle(f, (int(ex), int(ey)), 7, (235, 170, 90), -1, cv2.LINE_AA)
        hx, hy = pts[m - 1]
        draw_nh(f, hx, hy - 10, 0.22)
        self._yr = 2006 + 9.5 * k
        self._pos = [("Jupiter", int(jx), int(jy + 40)), ("Pluto", int(px), int(py + 36))]
        return f

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return f"Year {int(getattr(self, '_yr', 2006))}"


class NHFlyby:
    def __init__(self, dur, **_):
        self.s = pluto_sphere(380, light=(-0.6, 0.25, 0.76))
        self.c = charon_sphere(70)

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.c.composite(f, 360, 300, charon_tex(), 0.3)
        self.s.composite(f, 1230, 640, pluto_tex(), 0.42 + t * 0.003)
        draw_nh(f, -150 + 1250 * p, 200 + 90 * p, 0.85, ang=0.15)
        return f

    def hud(self, t, p):
        return "New Horizons flyby, 2015 (artist's view)"


class PlutoHeart:
    def __init__(self, dur, **_):
        self.s = pluto_sphere(440, light=(-0.45, 0.3, 0.84), incl=0.1)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.s.composite(f, 960, 540, pluto_tex(), 0.30 + 0.2 * ease(p))
        return camera(f, 1.0 + 0.22 * ease(p))

    def labels(self, t):
        return [("Tombaugh Regio", 1150, 250)] if t > 1.0 else []

    def hud(self, t, p):
        return "Pluto's heart (artist's view)"


class PlutoCells:
    """Top-down view of nitrogen-ice cells: bright cell centres, dark troughs, slowly churning."""

    def __init__(self, dur, **_):
        s = 2048
        r = np.random.default_rng(2161)
        pts = r.uniform(0, s, (150, 2))
        # periodic Voronoi: tile seeds 3x3, draw the cell edges on one tile
        allp = [(x + dx, y + dy) for x, y in pts for dx in (-s, 0, s) for dy in (-s, 0, s)]
        sub = cv2.Subdiv2D((-s, -s, 3 * s, 3 * s))
        for q in allp:
            sub.insert((float(q[0]), float(q[1])))
        facets, _ = sub.getVoronoiFacetList([])
        edges = np.zeros((s, s), np.uint8)
        for fct in facets:
            poly = np.round(np.array(fct)).astype(np.int32)
            cv2.polylines(edges, [poly], True, 255, 2, cv2.LINE_AA)
        dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5).astype(np.float32)
        tr = smoothstep(0, 6, dist)
        grain = fbm(s, s, 1.8, 2162)
        base = ramp(grain, [(0, (205, 200, 196)), (1, (246, 244, 240))])
        img = base * (0.62 + 0.38 * tr[..., None])
        img = img * (1 - 0.3 * (1 - tr[..., None])) + np.array([150, 125, 105], np.float32) * 0.3 * (1 - tr[..., None])
        img = cv2.GaussianBlur(img, (0, 0), 1.5)
        self.img = np.clip(img, 0, 255).astype(np.float32)[..., ::-1].copy()
        self.cen = smoothstep(30, 110, dist).astype(np.float32)

    def frame(self, t, p):
        ox, oy = int(80 + t * 6), int(120 + t * 3)
        n = self.img.shape[0]
        iy = (np.arange(oy, oy + H) % n)[:, None]
        ix = (np.arange(ox, ox + W) % n)[None, :]
        crop = self.img[iy, ix]
        glowc = self.cen[iy, ix][..., None]
        pulse = 0.5 + 0.5 * math.sin(t * 0.6)
        f = np.clip(crop + glowc * np.array([10, 18, 26], np.float32) * (0.5 + pulse), 0, 255).astype(np.uint8)
        return camera(f, 1.0 + 0.05 * p)

    def hud(self, t, p):
        return "Sputnik Planitia from above (artist's view)"


class PlutoMountains:
    def __init__(self, dur, **_):
        self.tr = pluto_terrain("mountains")

    def frame(self, t, p):
        return self.tr.render(500 + t * 2.0, 760, -math.pi / 2 + 0.12 + 0.03 * math.sin(t * 0.1), cam_alt=26 + 6 * p,
                              pitch=0.04, fog_col=(70, 55, 45), fog_dist=800, sky_top=(6, 3, 2), sky_hor=(60, 40, 28))

    def hud(self, t, p):
        return "Ice mountains and nitrogen plain (artist's view)"


class PlutoHaze:
    """Backlit Pluto: a dark disc ringed by thin layers of blue haze."""

    def __init__(self, dur, **_):
        self.R = 360
        size = int(self.R * 2.6)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        d = np.hypot(xx - size / 2, yy - size / 2) / self.R
        alt = np.clip(d - 1, 0, None)
        layers = np.zeros_like(d)
        for k, h in enumerate((0.015, 0.035, 0.06, 0.09, 0.12)):
            layers += np.exp(-((alt - h) / 0.006) ** 2) * (1 - k * 0.15)
        haze = np.exp(-alt / 0.07) * 0.6 + layers * 0.5
        haze *= (d >= 1.0)
        self.hz = haze.astype(np.float32)
        self.size = size

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy = 960, 560
        sx, sy = cx + 40, cy - 60
        glow(f, sx, sy, 120, SUN_BGR, 0.35)
        col = (255, 175, 90)
        k = 0.85 + 0.15 * math.sin(t * 0.7)
        lay = self.hz[..., None] * np.array(col, np.float32) * k * (0.6 + 0.4 * ease(min(1, p * 2)))
        a = np.zeros(self.hz.shape, np.float32)
        add_layer(f, lay, a, cx, cy)
        cv2.circle(f, (cx, cy), self.R, (8, 6, 6), -1, cv2.LINE_AA)
        return camera(f, 1.0 + 0.05 * p)

    def hud(self, t, p):
        return "Backlit haze layers (artist's view)"


class PlutoSeasons:
    """Pluto's atmosphere puffs up near the Sun and shrinks as it heads out."""

    def __init__(self, dur, **_):
        self.dur = dur

    def frame(self, t, p):
        f = dim_bg(t)
        cx, cy = 760, 540
        a, e = 640, 0.249
        b = a * math.sqrt(1 - e * e)
        c = a * e
        ov = np.zeros_like(f)
        cv2.ellipse(ov, (int(cx + c), cy), (a, int(b * 0.5)), 0, 0, 360, (120, 200, 255), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.7, 0)
        sun(f, cx, cy, 20)
        E = kepler(TAU * (t / max(self.dur, 1)) * 0.9 + 0.3, e)
        x, y = cx + c - a * math.cos(E), cy + b * 0.5 * math.sin(E)
        dist = math.hypot(x - cx, (y - cy) * 2) / (a * (1 + e))
        atm = 1.0 - smoothstep(0.55, 0.95, np.float32(dist)).item()
        glow(f, x, y, 30 + 45 * atm, (255, 170, 100), 0.25 + 0.55 * atm)
        cv2.circle(f, (int(x), int(y)), 14, (200, 215, 235), -1, cv2.LINE_AA)
        if atm < 0.4:
            r = np.random.default_rng(int(t * 8))
            for _ in range(14):
                dx, dy = r.uniform(-30, 30), r.uniform(-30, 30)
                cv2.circle(f, (int(x + dx), int(y + dy)), 2, (240, 240, 250), -1, cv2.LINE_AA)
        self._pos = [("Pluto", int(x), int(y + 60))]
        self._s = "Air grows" if atm > 0.6 else ("Air freezes out" if atm < 0.4 else "")
        return f

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        s = getattr(self, "_s", "")
        return f"Seasons (diagram){': ' + s if s else ''}"


class PlutoInterior:
    LAYERS = [(1.00, (225, 215, 200), "Icy crust"), (0.82, (90, 150, 230), "Possible ocean?"), (0.68, (120, 100, 85), "Rocky core")]

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy, R = 700, 540, 400
        for fr, col, name in self.LAYERS:
            c = col
            if "ocean" in name:
                k = 0.85 + 0.15 * math.sin(t * 1.2)
                c = tuple(int(v * k) for v in col)
            cv2.circle(f, (cx, cy), int(R * fr), c[::-1], -1, cv2.LINE_AA)
        # cut-away wedge outline
        cv2.circle(f, (cx, cy), R, (250, 245, 240), 2, cv2.LINE_AA)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [(n, 1440, y) for (_, _, n), y in zip(self.LAYERS, [360, 540, 720])]

    def hud(self, t, p):
        return "Inside Pluto (diagram)"


def _aniso(f, sph, tex, lon, cx, cy, sx, sy):
    rgb, a = sph.layer(tex, lon)
    w, h = max(4, int(rgb.shape[1] * sx)), max(4, int(rgb.shape[0] * sy))
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    sub = rgb[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    aa = a[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0][..., None]
    reg = f[fy0:fy1, fx0:fx1].astype(np.float32)
    f[fy0:fy1, fx0:fx1] = np.clip(reg * (1 - aa) + sub * aa, 0, 255).astype(np.uint8)


def arrokoth_tex():
    if "arro" in _tex:
        return _tex["arro"]
    th, tw = 512, 1024
    a = fbm(th, tw, 2.0, 2171)
    t = ramp(a, [(0, (110, 50, 35)), (0.5, (160, 80, 55)), (1, (200, 120, 85))])
    img = t.astype(np.float32)
    r = np.random.default_rng(2172)
    for _ in range(40):
        rad = int(r.uniform(3, 14))
        x0, y0 = int(r.uniform(0, tw)), int(r.uniform(rad + 5, th - rad - 5))
        bc = img[y0, x0].copy()
        cv2.circle(img, (x0, y0), rad, tuple(float(c) * 0.8 for c in bc), -1, cv2.LINE_AA)
    return _store("arro", img)


class Arrokoth:
    """Two flattened lobes stuck together, slowly turning."""

    def __init__(self, dur, **_):
        L = (-0.6, 0.3, 0.74)
        self.big = Sphere(230, light=L, incl=0.1, atm_k=0.0, halo=0.01, ambient=0.02)
        self.small = Sphere(170, light=L, incl=0.1, atm_k=0.0, halo=0.01, ambient=0.02)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        q = 0.35 * math.sin(t * 0.08)
        c, s = math.cos(q), math.sin(q)
        # lobe centres along a rotating axis (seen roughly edge-on so lengths change)
        bx, by = 960 - 200 * c, 540 - 40 * s
        sx_, sy_ = 960 + 175 * c, 540 + 35 * s
        flat = 0.62 + 0.2 * abs(s)
        order = [(bx, by, self.big, 0.95), (sx_, sy_, self.small, 1.0)]
        if s < 0:
            order = order[::-1]
        for x, y, sph, k in order:
            _aniso(f, sph, arrokoth_tex(), q * 0.2, x, y, 1.0 * k, flat * k)
        return camera(f, 1.0 + 0.05 * p)

    def hud(self, t, p):
        return "Arrokoth, January 1, 2019 (artist's view)"


TABLE = {
    "pluto_planetx": PlanetX, "pluto_farm": PlutoFarm, "pluto_discovery": PlutoDiscovery, "pluto_naming": PlutoNaming,
    "pluto_scale": PlutoScale, "pluto_orbit": PlutoOrbit, "pluto_surface": PlutoSurface, "pluto_charon": PlutoCharon,
    "pluto_moons": PlutoMoons, "pluto_kuiper": PlutoKuiper, "pluto_vote": PlutoVote, "nh_journey": NHJourney,
    "nh_flyby": NHFlyby, "pluto_heart": PlutoHeart, "pluto_cells": PlutoCells, "pluto_mountains": PlutoMountains,
    "pluto_haze": PlutoHaze, "pluto_seasons": PlutoSeasons, "pluto_interior": PlutoInterior, "arrokoth": Arrokoth,
}
VARIANT = {"pluto_closeup": PlutoCloseup}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual in VARIANT:
        return VARIANT[visual](dur, variant=0 if occurrence == 0 else 2)
    return TABLE[visual](dur)
