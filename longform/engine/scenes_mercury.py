"""Scene library for the Mercury long-form video. Every visual is generated in code (no downloaded footage)."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, texture, space_bg, glow, smoothstep, fbm, ramp
from scenes import ease, camera, draw_probe, TAU

SUN_BGR = (120, 215, 255)
_tex = {}


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def merc_tex():
    """Mercury map (BGR): grey cratered crust, smooth plains, bright rayed craters and the ringed Caloris Basin."""
    if "merc" in _tex:
        return _tex["merc"]
    th, tw = 1024, 2048
    a = fbm(th, tw, 2.0, 1301)
    b = fbm(th, tw, 1.4, 1302, ax=1.5)
    plains = smoothstep(0.55, 0.7, b)
    x = 0.75 * a + 0.25 * b
    t = ramp(x, [(0, (70, 66, 62)), (0.45, (112, 106, 99)), (0.75, (150, 143, 134)), (1, (182, 175, 166))])
    t = t * (1 - 0.12 * plains[..., None])
    img = t.astype(np.float32)
    r = np.random.default_rng(1303)
    # craters: dark floor, bright sunward rim, dark far rim
    for _ in range(900):
        rad = int(min(70, r.pareto(2.2) * 6 + 3))
        x0, y0 = int(r.uniform(0, tw)), int(r.uniform(rad + 10, th - rad - 10))
        base = img[y0, x0].copy()
        cv2.circle(img, (x0, y0), rad, tuple(float(c) * 0.78 for c in base), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x0, y0), (rad, rad), 0, 200, 340, tuple(min(255.0, float(c) * 1.3) for c in base), max(1, rad // 6), cv2.LINE_AA)
        cv2.ellipse(img, (x0, y0), (rad, rad), 0, 20, 160, tuple(float(c) * 0.6 for c in base), max(1, rad // 7), cv2.LINE_AA)
    # Caloris Basin: big ringed basin, lighter fill
    cx, cy = int(tw * 0.30), int(th * 0.36)
    cv2.circle(img, (cx, cy), 120, (150, 146, 140), -1, cv2.LINE_AA)
    for rr, k in ((120, 1.25), (138, 0.75), (155, 1.15)):
        cv2.circle(img, (cx, cy), rr, (int(130 * k), int(126 * k), int(120 * k)), 5, cv2.LINE_AA)
    # bright rayed young craters
    rays = np.zeros_like(img)
    for _ in range(4):
        x0, y0 = int(r.uniform(0, tw)), int(r.uniform(200, th - 200))
        for q in r.uniform(0, TAU, 14):
            L = r.uniform(40, 130)
            cv2.line(rays, (x0, y0), (int(x0 + L * math.cos(q)), int(y0 + L * math.sin(q))), (40, 40, 40), 1, cv2.LINE_AA)
        cv2.circle(img, (x0, y0), 6, (215, 212, 206), -1, cv2.LINE_AA)
    img = img + cv2.GaussianBlur(rays, (0, 0), 1.5)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return _store("merc", img)


def sun(f, x, y, r, k=1.0):
    glow(f, x, y, r * 2.2, (60, 150, 255), 0.55 * k)
    glow(f, x, y, r * 1.1, SUN_BGR, 0.9 * k)
    cv2.circle(f, (int(x), int(y)), int(r), (210, 245, 255), -1, cv2.LINE_AA)


def _arrow(f, p0, p1, col, th=4):
    cv2.arrowedLine(f, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, th, cv2.LINE_AA, tipLength=0.15)


def merc_sphere(R, light=(-0.6, 0.25, 0.76), incl=0.2):
    return Sphere(R, light=light, incl=incl, atm=(180, 180, 180), atm_k=0.05, halo=0.02, ambient=0.01)


# ------------------------------------------------------------------ scenes
class MercuryCloseup:
    """Variants: 0 intro approach with the Sun's glare, 1 side drift, 2 outro pull-back."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant % 3
        self.s = merc_sphere(380 if self.v != 1 else 430, light=(-0.75, 0.2, 0.62) if self.v != 1 else (0.7, 0.2, 0.68))

    def frame(self, t, p):
        f = space_bg(t, (4, 1.5))
        if self.v == 0:
            glow(f, 80, 160, 260, (60, 160, 255), 0.6)
            sc = 0.35 + 0.65 * ease(min(1, p * 1.25))
            self.s.composite(f, 1060, 560, merc_tex(), 0.1 + t * 0.004, scale=sc)
            return camera(f, 1 + 0.03 * p)
        if self.v == 1:
            glow(f, 1900, 200, 240, (60, 160, 255), 0.5)
            self.s.composite(f, 820, 560, merc_tex(), 0.5 + t * 0.004)
            return camera(f, 1.0 + 0.08 * p, -30 * p, 0)
        glow(f, 60, 140, 260, (60, 160, 255), 0.55)
        self.s.composite(f, 960, 540, merc_tex(), 0.8 + t * 0.004)
        return camera(f, 1.12 - 0.12 * ease(p))


class MercuryScale:
    """Earth, Mercury and the Moon to scale (radii 6371 / 2440 / 1737 km)."""

    def __init__(self, dur, **_):
        L = (-0.5, 0.25, 0.83)
        self.e = Sphere(330, light=L, atm=(130, 180, 255), atm_k=1.2)
        self.m = merc_sphere(126, light=L)
        self.mo = Sphere(90, light=L, atm_k=0.0, halo=0.02)

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.e.composite(f, 560, 540, texture("earth"), 0.3 + t * 0.01)
        self.m.composite(f, 1180, 540, merc_tex(), 0.2 + t * 0.006)
        self.mo.composite(f, 1600, 540, texture("rock_small"), t * 0.006)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("EARTH", 560, 170), ("MERCURY", 1180, 370), ("MOON", 1600, 400)]


class MercuryOrbit:
    """Mercury's stretched orbit (Sun off-centre) inside Venus's and Earth's near-circles."""

    def __init__(self, dur, **_):
        self.S, self.tilt = 330, 0.5
        self.e = 0.2056
        self.dur = dur

    def proj(self, x, y):
        return 960 + x * self.S, 540 + y * self.S * self.tilt

    def frame(self, t, p):
        f = (space_bg(t, (1, 0)) * 0.7).astype(np.uint8)
        ov = np.zeros_like(f)
        th = np.linspace(0, TAU, 400)
        for a in (0.723, 1.0):
            pts = np.array([self.proj(a * 1.4 * math.cos(q), a * 1.4 * math.sin(q)) for q in th], np.int32)
            cv2.polylines(ov, [pts], True, (160, 160, 160), 2, cv2.LINE_AA)
        a, e = 0.387 * 1.4, self.e
        b = a * math.sqrt(1 - e * e)
        c = a * e
        pts = np.array([self.proj(c + a * math.cos(q), b * math.sin(q)) for q in th], np.int32)  # Sun at a focus (origin)
        cv2.polylines(ov, [pts], True, (90, 190, 255), 3, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.7, 0)
        sun(f, 960, 540, 26)
        # Mercury moves faster near the Sun: solve Kepler's equation
        days = t * 88 * 3.2 / max(self.dur, 1)
        M = TAU * days / 88.0
        E = M
        for _ in range(6):
            E = E - (E - e * math.sin(E) - M) / (1 - e * math.cos(E))
        x, y = self.proj(a * (math.cos(E) - e) * -1, b * math.sin(E))
        glow(f, x, y, 16, (200, 200, 200), 0.6)
        cv2.circle(f, (int(x), int(y)), 11, (190, 190, 195), -1, cv2.LINE_AA)
        self._pos = [("Mercury", int(x), int(y + 40))]
        self._days = days % 88
        return f

    def labels(self, t):
        return getattr(self, "_pos", []) + [("Venus", 960, int(540 + 0.723 * 1.4 * self.S * self.tilt + 34)),
                                              ("Earth", 960, int(540 + 1.4 * self.S * self.tilt + 34))]

    def hud(self, t, p):
        return f"Day {getattr(self, '_days', 0):.0f} of 88"


class MercuryClosest:
    """Earth on the outer orbit; lines to Venus and Mercury change length as they orbit (averages shown)."""

    def __init__(self, dur, **_):
        self.S, self.tilt = 300, 0.55

    def proj(self, a, q):
        return 960 + a * self.S * math.cos(q), 520 + a * self.S * self.tilt * math.sin(q)

    def frame(self, t, p):
        f = (space_bg(t, (1, 0)) * 0.7).astype(np.uint8)
        ov = np.zeros_like(f)
        th = np.linspace(0, TAU, 400)
        for a in (0.387 * 1.2, 0.723 * 1.2, 1.2):
            pts = np.array([self.proj(a, q) for q in th], np.int32)
            cv2.polylines(ov, [pts], True, (160, 160, 160), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.6, 0)
        sun(f, 960, 520, 22)
        yr = t / 6.0
        ex, ey = self.proj(1.2, TAU * yr)
        vx, vy = self.proj(0.723 * 1.2, TAU * yr / 0.615 + 2.0)
        mx, my = self.proj(0.387 * 1.2, TAU * yr / 0.241 + 0.7)
        cv2.line(f, (int(ex), int(ey)), (int(vx), int(vy)), (120, 200, 255), 2, cv2.LINE_AA)
        cv2.line(f, (int(ex), int(ey)), (int(mx), int(my)), (255, 200, 120), 3, cv2.LINE_AA)
        for x, y, col, r in ((ex, ey, (235, 170, 90), 12), (vx, vy, (150, 220, 245), 11), (mx, my, (190, 190, 195), 8)):
            glow(f, x, y, r * 1.6, col, 0.5)
            cv2.circle(f, (int(x), int(y)), r, col, -1, cv2.LINE_AA)
        self._pos = [("Earth", int(ex), int(ey + 36)), ("Venus", int(vx), int(vy + 34)), ("Mercury", int(mx), int(my + 30))]
        return f

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "Average distance: Venus 1.14 AU, Mercury 1.04 AU"


class MercurySpin:
    """3:2 spin-orbit lock: a marker on Mercury shows it turning 3 times for every 2 orbits."""

    def __init__(self, dur, **_):
        self.dur = dur
        self.R = 360

    def frame(self, t, p):
        f = (space_bg(t, (1, 0)) * 0.7).astype(np.uint8)
        cx, cy = 960, 560
        cv2.ellipse(f, (cx, cy), (self.R, int(self.R * 0.55)), 0, 0, 360, (110, 110, 110), 2, cv2.LINE_AA)
        sun(f, cx, cy, 30)
        orbits = t / 12.0           # one orbit every 12 s of video
        q = TAU * orbits
        x, y = cx + self.R * math.cos(q), cy + self.R * 0.55 * math.sin(q)
        r = 54
        # day side faces the Sun
        cv2.circle(f, (int(x), int(y)), r, (60, 60, 62), -1, cv2.LINE_AA)
        ang_sun = math.degrees(math.atan2(cy - y, cx - x))
        cv2.ellipse(f, (int(x), int(y)), (r, r), ang_sun, -90, 90, (175, 172, 168), -1, cv2.LINE_AA)
        spin = TAU * orbits * 1.5   # 3 spins per 2 orbits
        mx, my = x + r * 1.35 * math.cos(spin), y + r * 1.35 * math.sin(spin)
        cv2.line(f, (int(x), int(y)), (int(mx), int(my)), (60, 90, 255), 4, cv2.LINE_AA)
        cv2.circle(f, (int(mx), int(my)), 8, (60, 90, 255), -1, cv2.LINE_AA)
        self._n = (orbits, orbits * 1.5)
        return camera(f, 1.0 + 0.03 * p)

    def hud(self, t, p):
        o, s = getattr(self, "_n", (0, 0))
        return f"Orbits {o:.1f}  |  Spins {s:.1f}"


def merc_terrain(kind="plains"):
    key = "terr_" + kind
    if key in _tex:
        return _tex[key]
    tr = gfx.Terrain(seed=1311 if kind == "plains" else 1321, kind="plains" if kind == "plains" else "hills")
    s = tr.size
    ys, xs = np.mgrid[0:s, 0:s].astype(np.float32)
    tr.h = tr.h * 0.5
    r = np.random.default_rng(1312)
    for _ in range(60):   # bowl craters with raised rims
        x0, y0, rad = r.uniform(0, s), r.uniform(0, s), r.uniform(8, 60)
        dx = (xs - x0 + s / 2) % s - s / 2
        dy = (ys - y0 + s / 2) % s - s / 2
        d = np.sqrt(dx * dx + dy * dy) / rad
        tr.h += (-(1 - np.clip(d, 0, 1) ** 2) * rad * 0.35 + np.exp(-((d - 1) / 0.18) ** 2) * rad * 0.12)
    if kind == "scarp":
        # a long lobate scarp: a winding step in the ground
        line = 520 + 60 * np.sin(xs / 140.0) + 30 * fbm(s, s, 2.0, 1322)
        tr.h += 70 * smoothstep(-14, 14, (line - ys))
    tr.h = cv2.GaussianBlur(tr.h.astype(np.float32), (0, 0), 1.2)
    gy, gx = np.gradient(tr.h)
    n = np.dstack([-gx, -gy, np.ones_like(gx) * 1.4]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([0.6, -0.2, 0.55]); L /= np.linalg.norm(L)
    lam = np.clip((n * L).sum(2), 0, 1)
    tone = fbm(s, s, 1.6, 1313)
    col = ramp(tone, [(0, (85, 82, 78)), (0.5, (128, 123, 116)), (1, (170, 164, 155))])
    col *= (0.12 + 1.05 * lam)[..., None]
    tr.col = np.clip(col, 0, 255).astype(np.float32)[..., ::-1].copy()
    _tex[key] = tr
    return tr


class MercurySunrise:
    """Black sky, a big Sun near the horizon that rises, dips back down, then rises again."""

    def __init__(self, dur, **_):
        self.tr = merc_terrain("plains")
        self.dur = dur

    def frame(self, t, p):
        # sun height: up, back down, up again
        h = 0.17 * p + 0.11 * math.sin(p * TAU) - 0.06
        img = self.tr.render(300 + t * 0.8, 400, 0.4, cam_alt=14.0, pitch=0.12, fog_col=(40, 40, 42), fog_dist=900,
                             sky_top=(0, 0, 0), sky_hor=(0, 0, 0))
        colsky = img[:, 1300].max(axis=1) < 14
        hy = int(np.argmin(colsky)) if not colsky.all() else H
        sy = int(hy + 60 - h * 2.2 * H)
        ov = np.zeros_like(img)
        sun(ov, 1300, sy, 95, 1.0)
        mask = np.zeros((H, W), np.float32)
        # only draw sun above the ground: ground pixels are those not black-ish sky
        sky = (img.max(axis=2) < 14).astype(np.float32)
        sky = cv2.erode(sky, np.ones((3, 3), np.uint8))
        mask = cv2.GaussianBlur(sky, (0, 0), 1.5)[..., None]
        out = np.clip(img.astype(np.float32) + ov.astype(np.float32) * mask, 0, 255).astype(np.uint8)
        return out

    def hud(self, t, p):
        return "Double sunrise (artist's view)"


class MercuryTemps:
    def __init__(self, dur, **_):
        self.s = merc_sphere(400, light=(-1.0, 0.0, 0.05), incl=0.05)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        glow(f, -60, 540, 300, (60, 160, 255), 0.7)
        rgb, a = self.s.layer(merc_tex(), 0.3 + t * 0.003)
        # warm tint on the day side, blue tint on the night side
        R = 400
        pad = self.s.pad
        xs = (np.arange(rgb.shape[1], dtype=np.float32) - pad) / R
        warm = np.clip(-xs, 0, 1)[None, :, None]
        cold = np.clip(xs, 0, 1)[None, :, None]
        rgb = rgb * (1 + 0.5 * warm * np.array([0.2, 0.6, 1.0], np.float32))
        rgb = rgb + a[..., None] * cold * np.array([60, 25, 0], np.float32) * (0.6 + 0.4 * math.sin(t))
        gfx.add_layer(f, rgb, a, 960, 540)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("DAY  +430°C", 640, 250), ("NIGHT  -180°C", 1300, 250)]


class MercuryInterior:
    LAYERS = [(1.00, (150, 145, 138), "Thin rocky crust and mantle"), (0.85, (190, 120, 60), "Huge iron core (85% of radius)")]

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy, R = 700, 540, 400
        ov = f.copy()
        for fr, col, _ in self.LAYERS:
            cv2.circle(ov, (cx, cy), int(R * fr), col[::-1], -1, cv2.LINE_AA)
        if not hasattr(self, "heat"):
            small = np.zeros((H // 8, W // 8, 3), np.float32)
            cv2.circle(small, (cx // 8, cy // 8), int(R * 0.8) // 8, (40, 110, 255), -1, cv2.LINE_AA)
            self.heat = cv2.resize(cv2.GaussianBlur(small, (0, 0), 7), (W, H))
        pulse = 0.5 + 0.5 * math.sin(t * 1.1)
        ov = np.clip(ov.astype(np.float32) * 0.92 + self.heat * (0.2 + 0.2 * pulse), 0, 255).astype(np.uint8)
        return camera(ov, 1.0 + 0.04 * p)

    def labels(self, t):
        return [(n, 1440, y) for (_, _, n), y in zip(self.LAYERS, [380, 640])]


class MercuryScarps:
    def __init__(self, dur, **_):
        self.tr = merc_terrain("scarp")

    def frame(self, t, p):
        return self.tr.render(380 + t * 2.0, 700, -math.pi / 2 + 0.25 + 0.04 * math.sin(t * 0.1), cam_alt=22 + 6 * p,
                              pitch=0.02, fog_col=(10, 10, 12), fog_dist=900, sky_top=(0, 0, 0), sky_hor=(6, 6, 8))

    def hud(self, t, p):
        return "A lobate scarp (artist's view)"


class MercuryCaloris:
    def __init__(self, dur, **_):
        self.s = merc_sphere(460, light=(-0.55, 0.3, 0.78), incl=0.4)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        # turn so the basin (u ~0.30) swings toward the viewer
        self.s.composite(f, 960, 560, merc_tex(), 0.12 + 0.18 * ease(p))
        return camera(f, 1.0 + 0.25 * ease(p), 0, 60 * ease(p))

    def hud(self, t, p):
        return "Caloris Basin (artist's view)"


class MercuryIce:
    """Cross-section of a polar crater: low sunlight skims over the rim, the floor stays in permanent shadow with ice under a dark layer."""

    def __init__(self, dur, **_):
        xs = np.arange(W, dtype=np.float32)
        d = (xs - 1000) / 560
        bowl = 300 * np.clip(1 - d * d, 0, 1) ** 0.8
        rim = 70 * np.exp(-((np.abs(d) - 1.0) / 0.14) ** 2)
        self.ground = (560 + bowl - rim + 8 * fbm(1, W, 2.0, 1340)[0]).astype(np.float32)
        self.sun_xy = (90, 430)
        # shadow: a ray from the sun grazing the left rim top
        lx = int(np.argmin(self.ground[:1000]))
        self.rim = (lx, float(self.ground[lx]))
        sx, sy = self.sun_xy
        self.slope = (self.rim[1] - sy) / (self.rim[0] - sx)

    def frame(self, t, p):
        f = (space_bg(t, (0.5, 0)) * 0.6).astype(np.uint8)
        X = np.arange(W)[None, :]
        Y = np.arange(H, dtype=np.float32)[:, None]
        g = Y >= self.ground[None, :]
        f[g] = (62, 64, 68)
        ray_y = self.rim[1] + (X - self.rim[0]) * self.slope
        surf = g & (Y < self.ground[None, :] + 14)
        lit = surf & ((X <= self.rim[0]) | (self.ground[None, :] <= ray_y + 2))
        f[surf] = (48, 50, 54)
        f[lit] = (150, 165, 180)
        floor = np.abs(np.arange(W) - 1000) < 300
        for x in np.where(floor)[0]:
            y0 = int(self.ground[x])
            cv2.line(f, (int(x), y0), (int(x), y0 + 9), (30, 30, 34), 1)
            cv2.line(f, (int(x), y0 + 10), (int(x), y0 + 30), (250, 232, 205), 1)
        ov = np.zeros_like(f)
        sx, sy = self.sun_xy
        pts = np.array([(sx, sy - 40), (W, int(sy - 40 + (W - sx) * self.slope) - 160), (W, int(sy + (W - sx) * self.slope)),
                        (sx, sy + 10)], np.int32)
        cv2.fillConvexPoly(ov, pts, (60, 140, 200), cv2.LINE_AA)
        ov[g] = 0
        f = cv2.addWeighted(f, 1, cv2.GaussianBlur(ov, (0, 0), 12), 0.22 + 0.04 * math.sin(t), 0)
        sun(f, sx, sy, 34, 0.8)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("Permanent shadow", 1000, 640), ("Ice under a dark layer", 1560, 800)]

    def hud(self, t, p):
        return "Polar crater, cross-section (diagram)"


class MercuryTransfer:
    """A probe falling toward the Sun speeds up; trail gets longer as it gets closer."""

    def __init__(self, dur, **_):
        self.dur = dur

    def frame(self, t, p):
        f = (space_bg(t, (1, 0)) * 0.7).astype(np.uint8)
        sun(f, 360, 540, 60)
        cv2.circle(f, (1700, 540), 14, (235, 170, 90), -1, cv2.LINE_AA)
        q = ease(p) ** 1.8
        x = 1660 - (1660 - 600) * q
        y = 540 - 220 * math.sin(math.pi * q)
        prev = 1660 - (1660 - 600) * max(0, q - 0.06)
        _arrow(f, (prev, 540 - 220 * math.sin(math.pi * max(0, q - 0.06))), (x, y), (120, 220, 255), 3)
        draw_probe(f, x, y, 0.35, t)
        return f

    def labels(self, t):
        return [("Earth", 1700, 600), ("Sun", 360, 680)]

    def hud(self, t, p):
        return "Falling toward the Sun = speeding up"


class Mariner10:
    def __init__(self, dur, **_):
        self.s = merc_sphere(330, light=(-0.6, 0.25, 0.76))

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.s.composite(f, 1250, 620, merc_tex(), 0.2 + t * 0.003)
        draw_probe(f, -150 + 1250 * p, 220 + 100 * p, 0.6, t)
        return f

    def hud(self, t, p):
        return "Mariner 10 flyby, 1974"


class MessengerOrbit:
    def __init__(self, dur, **_):
        self.s = merc_sphere(250, light=(-0.6, 0.25, 0.76))

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy = 960, 560
        a, b, ang = 620, 220, -25
        q = TAU * t / 14.0
        x0, y0 = a * math.cos(q) + 300, b * math.sin(q)
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        x, y = cx + x0 * ca - y0 * sa, cy + x0 * sa + y0 * ca
        ov = np.zeros_like(f)
        cv2.ellipse(ov, (int(cx + 300 * ca), int(cy + 300 * sa)), (a, b), ang, 0, 360, (150, 200, 255), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.5, 0)
        behind = math.sin(q) < 0 and abs(x - cx) < 250
        if behind:
            draw_probe(f, x, y, 0.3, t)
        self.s.composite(f, cx, cy, merc_tex(), 0.4 + t * 0.004)
        if not behind:
            draw_probe(f, x, y, 0.3, t)
        return camera(f, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "MESSENGER in orbit, 2011-2015"


class BepiJourney:
    """Inner solar system: a probe spirals inward; flyby markers light up one by one (1 Earth, 2 Venus, 6 Mercury)."""

    def __init__(self, dur, **_):
        self.S, self.tilt = 330, 0.55
        r = np.random.default_rng(1350)
        self.marks = [(1.0, 0.3, "E")] + [(0.723, a, "V") for a in (2.2, 4.1)] + [(0.387, a, "M") for a in r.uniform(0, TAU, 6)]

    def proj(self, a, q):
        return 960 + a * self.S * math.cos(q), 540 + a * self.S * self.tilt * math.sin(q)

    def frame(self, t, p):
        f = (space_bg(t, (1, 0)) * 0.7).astype(np.uint8)
        ov = np.zeros_like(f)
        th = np.linspace(0, TAU, 400)
        for a in (0.387, 0.723, 1.0):
            pts = np.array([self.proj(a * 1.25, q) for q in th], np.int32)
            cv2.polylines(ov, [pts], True, (150, 150, 150), 2, cv2.LINE_AA)
        # inward spiral path drawn progressively
        n = int(10 + 590 * p)
        qs = np.linspace(0, TAU * 3.2, 600)[:n]
        rad = 1.0 - 0.613 * (qs / (TAU * 3.2)) + 0.04 * np.sin(qs * 2.0)
        pts = np.array([self.proj(r * 1.25, q + 0.3) for r, q in zip(rad, qs)], np.int32)
        cv2.polylines(ov, [pts], False, (120, 220, 255), 3, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.8, 0)
        sun(f, 960, 540, 22)
        k = int(p * 9.5)
        for i, (a, q, lab) in enumerate(self.marks[:k]):
            x, y = self.proj(a * 1.25, q)
            col = {"E": (235, 170, 90), "V": (150, 220, 245), "M": (200, 200, 205)}[lab]
            glow(f, x, y, 14, col, 0.8)
            cv2.circle(f, (int(x), int(y)), 7, col, -1, cv2.LINE_AA)
        if len(pts):
            draw_probe(f, pts[-1][0], pts[-1][1], 0.22, t)
        self._k = min(9, k)
        return f

    def hud(self, t, p):
        return f"Flybys: {getattr(self, '_k', 0)} of 9 (diagram)"


class BepiArrival:
    """Two orbiters, stacked at first, drift apart near Mercury."""

    def __init__(self, dur, **_):
        self.s = merc_sphere(360, light=(-0.6, 0.25, 0.76))

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.s.composite(f, 1250, 640, merc_tex(), 0.6 + t * 0.003)
        sep = 260 * smoothstep(0.35, 1.0, np.float32(p)).item()
        draw_probe(f, 520 - sep * 0.6, 300 - sep * 0.15, 0.5, t)
        # Mio: an octagonal drum
        mx, my = 520 + sep * 0.5, 330 + sep * 0.3
        oct_ = np.array([(mx + 46 * math.cos(a + 0.39), my + 46 * math.sin(a + 0.39)) for a in np.linspace(0, TAU, 9)[:-1]], np.int32)
        cv2.fillConvexPoly(f, oct_, (70, 110, 160), cv2.LINE_AA)
        cv2.polylines(f, [oct_], True, (200, 210, 220), 2, cv2.LINE_AA)
        cv2.line(f, (int(mx), int(my - 46)), (int(mx), int(my - 110)), (210, 210, 210), 2, cv2.LINE_AA)
        if sep < 120:
            self._pos = [("BepiColombo", 520, 430)]
        else:
            self._pos = [("MPO (ESA)", int(520 - sep * 0.6), int(300 - sep * 0.15) + 95), ("Mio (JAXA)", int(mx), int(my) + 85)]
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "BepiColombo at Mercury (artist's view)"


TABLE = {
    "mercury_scale": MercuryScale, "mercury_orbit": MercuryOrbit, "mercury_closest": MercuryClosest,
    "mercury_spin": MercurySpin, "mercury_sunrise": MercurySunrise, "mercury_temps": MercuryTemps,
    "mercury_interior": MercuryInterior, "mercury_scarps": MercuryScarps, "mercury_caloris": MercuryCaloris,
    "mercury_ice": MercuryIce, "mercury_transfer": MercuryTransfer, "mariner10_flyby": Mariner10,
    "messenger_orbit": MessengerOrbit, "bepi_journey": BepiJourney, "bepi_arrival": BepiArrival,
}
VARIANT = {"mercury_closeup": MercuryCloseup}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual in VARIANT:
        return VARIANT[visual](dur, variant=min(occurrence, 2))
    return TABLE[visual](dur)
