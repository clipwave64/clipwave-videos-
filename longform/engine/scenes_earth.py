"""Scene library for the Earth long-form video. Every visual is generated in code (no downloaded footage or images)."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, texture, space_bg, glow, smoothstep, fbm, ramp, add_layer
from scenes import ease, camera, TAU
from scenes_moon import moon_sphere, moon_tex, lunar_view, NEAR, MoonImpact

EARTH_ATM = (150, 200, 255)
SUN_BGR = (150, 225, 255)
_tex = {}


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def _land_mask(th, tw, seed=5101):
    a = fbm(th, tw, 2.35, seed)
    b = fbm(th, tw, 1.6, seed + 1)
    x = 0.8 * a + 0.2 * b
    x = (x - x.min()) / (x.max() - x.min())
    return x


def earth_tex(kind="day"):
    """Earth map (BGR). kinds: day (with clouds), clear (no clouds), ice (snowball), dry (far future)."""
    if kind in _tex:
        return _tex[kind]
    th, tw = 1024, 2048
    lat = np.linspace(math.pi / 2, -math.pi / 2, th, dtype=np.float32)[:, None]
    x = _land_mask(th, tw)
    sea_lvl = 0.6
    land = smoothstep(sea_lvl, sea_lvl + 0.012, x)
    depth = np.clip((sea_lvl - x) / sea_lvl, 0, 1)
    sea = ramp(1 - depth, [(0, (4, 18, 60)), (0.7, (10, 45, 110)), (0.95, (25, 90, 150)), (1, (40, 120, 165))])
    alat = np.abs(lat) * np.ones((1, tw), np.float32)
    moist = fbm(th, tw, 2.0, 5111)
    desert = smoothstep(0.25, 0.45, 1 - np.abs(alat - 0.42) / 0.42) * smoothstep(0.45, 0.7, moist)
    green = ramp(fbm(th, tw, 1.9, 5112), [(0, (40, 85, 35)), (0.5, (70, 110, 45)), (1, (110, 125, 70))])
    sand = ramp(moist, [(0, (170, 140, 95)), (1, (205, 175, 125))])
    high = smoothstep(0.78, 0.9, x)
    ground = green * (1 - desert[..., None]) + sand * desert[..., None]
    ground = ground * (1 - high[..., None]) + np.array([120, 105, 90], np.float32) * high[..., None]
    if kind == "dry":
        ground = ramp(moist, [(0, (150, 95, 55)), (1, (200, 150, 100))])
        sea = ramp(1 - depth, [(0, (120, 85, 60)), (1, (175, 135, 95))])   # dried basins
    t = sea * (1 - land[..., None]) + ground * land[..., None]
    if kind != "dry":
        polar = smoothstep(1.12, 1.26, alat + 0.15 * (x - 0.5))
        t = t * (1 - polar[..., None]) + np.array([235, 242, 248], np.float32) * polar[..., None]
    if kind == "ice":
        ice = ramp(fbm(th, tw, 1.8, 5113), [(0, (200, 220, 235)), (1, (245, 250, 255))])
        crack = (np.abs(fbm(th, tw, 2.4, 5114) - 0.5) < 0.008)[..., None]
        t = ice * (1 - 0.25 * crack) + np.array([120, 170, 210], np.float32) * 0.25 * crack
    if kind in ("day", "ice"):
        c = fbm(th, tw, 2.1, 5121, ax=2.2)
        band = 0.12 * np.cos(lat * 6)          # cloud belts
        cl = smoothstep(0.55, 0.85, c + band)
        t = t * (1 - 0.85 * cl[..., None]) + 250 * 0.85 * cl[..., None]
    if kind == "dry":
        c = fbm(th, tw, 2.1, 5122, ax=2.2)
        cl = smoothstep(0.7, 0.95, c) * 0.4
        t = t * (1 - cl[..., None]) + np.array([220, 190, 150], np.float32) * cl[..., None]
    return _store(kind, t)


def earth_sphere(R, light=(-0.55, 0.25, 0.8), incl=0.35, tilt=0.0):
    return Sphere(R, light=light, incl=incl, tilt=tilt, atm=EARTH_ATM, atm_k=1.0, halo=0.12)


def dark_bg(t, k=0.7):
    return (space_bg(t, (1, 0)) * k).astype(np.uint8)


def dot_sun(f, x, y, r, k=1.0):
    glow(f, x, y, r * 2.2, (30, 120, 255), 0.6 * k)
    glow(f, x, y, r * 1.1, (120, 215, 255), 0.9 * k)
    cv2.circle(f, (int(x), int(y)), int(r), (210, 245, 255), -1, cv2.LINE_AA)


# ------------------------------------------------------------------ scenes
class EarthCloseup:
    """Variants: 0 intro approach, 2 outro pull-back with the Moon."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant
        self.s = earth_sphere(430)
        self.m = moon_sphere(60, light=(-0.6, 0.25, 0.76))

    def frame(self, t, p):
        f = space_bg(t, (4, 1.5))
        if self.v == 0:
            sc = 0.3 + 0.7 * ease(min(1, p * 1.2))
            self.s.composite(f, 1020, 560, earth_tex(), 0.1 + t * 0.004, scale=sc)
            return camera(f, 1 + 0.03 * p)
        self.m.composite(f, 1650, 240, moon_tex(), NEAR)
        self.s.composite(f, 820, 600, earth_tex(), 0.4 + t * 0.003)
        return camera(f, 1.12 - 0.12 * ease(p))


class EarthFormation:
    """A dusty disk circles the young Sun; one clump at Earth's distance grows into a glowing molten planet."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(5201)
        n = 2400
        self.rad = r.uniform(0.12, 1.0, n)
        self.ang = r.uniform(0, TAU, n)
        self.col = r.uniform(0.5, 1.0, n)
        self.sz = r.choice([1, 2, 2, 3], n)
        self.pl = Sphere(70, light=(-1, 0.1, 0.4), atm=(255, 140, 60), atm_k=0.8, halo=0.1)

    def frame(self, t, p):
        f = dark_bg(t, 0.5)
        cx, cy, S = 960, 560, 860
        glow(f, cx, cy, 120, (40, 140, 255), 0.6)
        dot_sun(f, cx, cy, 34)
        c = ease(min(1, p * 1.3))
        ang = self.ang + t * 0.25 / (self.rad ** 1.5 + 0.05)
        pa = 0.5 + t * 0.25 / (0.55 ** 1.5 + 0.05)
        near = np.abs(self.rad - 0.55) < 0.07 * (1 - c) + 0.01
        keep = ~near | (np.random.default_rng(int(t * 3)).random(len(self.rad)) > c)
        xs = cx + self.rad * np.cos(ang) * S
        ys = cy + self.rad * np.sin(ang) * S * 0.32
        ov = np.zeros_like(f)
        for x, y, cc, s, k in zip(xs.astype(int), ys.astype(int), self.col, self.sz, keep):
            if k and 0 <= x < W and 0 <= y < H:
                cv2.circle(ov, (x, y), int(s), (int(110 * cc), int(160 * cc), int(210 * cc)), -1)
        ov = cv2.GaussianBlur(ov, (0, 0), 1.6)
        f = cv2.add(f, ov)
        px, py = cx + 0.55 * math.cos(pa) * S, cy + 0.55 * math.sin(pa) * S * 0.32
        g = smoothstep(0.1, 0.8, p)
        glow(f, px, py, 30 + 50 * g, (40, 110, 255), 0.5 * g + 0.1)
        self.pl.composite(f, px, py, texture("molten"), t * 0.05, scale=0.08 + 0.92 * g)
        self._pl = (int(px), int(py))
        return camera(f, 1.0 + 0.05 * p)

    def labels(self, t):
        return [("Young Earth", self._pl[0], self._pl[1] + 110)] if t > 4 else []

    def hud(self, t, p):
        return "Artist's view, not to scale"


class EarthZircon:
    """A slowly turning zircon crystal (illustration) above a young ocean world."""

    def __init__(self, dur, **_):
        h = 1.6
        ring = [(math.cos(k * TAU / 4 + 0.785), math.sin(k * TAU / 4 + 0.785)) for k in range(4)]
        self.v = [(x, -h / 2, z) for x, z in ring] + [(x, h / 2, z) for x, z in ring] + [(0, -h / 2 - 0.9, 0), (0, h / 2 + 0.9, 0)]
        self.faces = [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)]
        self.faces += [(8, (i + 1) % 4, i) for i in range(4)] + [(9, 4 + i, 4 + (i + 1) % 4) for i in range(4)]
        self.e = earth_sphere(330, light=(-0.7, 0.4, 0.6))
        r = np.random.default_rng(5301)
        self.sp = r.uniform(0, 1, (80, 3))

    def frame(self, t, p):
        f = dark_bg(t, 0.6)
        self.e.composite(f, 1500, 1000, earth_tex("clear"), 0.6 + t * 0.003)
        a, b = t * 0.25, 0.35
        ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
        cx, cy, S = 760, 520, 210
        P = []
        for x, y, z in self.v:
            x2, z2 = x * ca + z * sa, -x * sa + z * ca
            y2, z3 = y * cb - z2 * sb, y * sb + z2 * cb
            P.append((cx + x2 * S, cy + y2 * S, z3))
        L = np.array([-0.5, -0.6, 0.62]); L /= np.linalg.norm(L)
        polys = []
        for fc in self.faces:
            pts = np.array([P[i][:2] for i in fc], np.float32)
            v1, v2 = pts[1] - pts[0], pts[2] - pts[0]
            if v1[0] * v2[1] - v1[1] * v2[0] >= 0:
                continue
            q = [np.array(self.v[i]) for i in fc]
            n3 = np.cross(q[1] - q[0], q[2] - q[0])
            n3 = np.array([n3[0] * ca + n3[2] * sa, n3[1], -n3[0] * sa + n3[2] * ca])
            n3 = np.array([n3[0], n3[1] * cb - n3[2] * sb, n3[1] * sb + n3[2] * cb])
            n3 /= np.linalg.norm(n3) + 1e-6
            lam = abs(float(n3 @ L))
            depth = np.mean([P[i][2] for i in fc])
            polys.append((depth, pts, lam))
        glow(f, cx, cy, 260, (120, 90, 200), 0.35)
        for sx, sy, ph in self.sp:
            k = 0.5 + 0.5 * math.sin(t * 2 + ph * 20)
            cv2.circle(f, (int(cx - 330 + sx * 660), int(cy - 330 + sy * 660)), 2, (int(200 * k), int(200 * k), int(255 * k)), -1, cv2.LINE_AA)
        for _, pts, lam in sorted(polys, key=lambda z: z[0]):
            col = (int(110 + 120 * lam), int(100 + 90 * lam), int(170 + 80 * lam))
            cv2.fillPoly(f, [pts.astype(np.int32)], col, cv2.LINE_AA)
            cv2.polylines(f, [pts.astype(np.int32)], True, (235, 220, 255), 2, cv2.LINE_AA)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Zircon crystal (illustration)"


class EarthOceans:
    """Earth turned to show its oceans; a gauge fills to about 71 percent."""

    def __init__(self, dur, **_):
        self.s = earth_sphere(400, light=(-0.5, 0.3, 0.81))

    def frame(self, t, p):
        f = space_bg(t, (2, 0.5))
        self.s.composite(f, 680, 560, earth_tex(), 0.82 + t * 0.006)
        cx, cy, r = 1480, 520, 190
        cv2.circle(f, (cx, cy), r, (70, 60, 50), 26, cv2.LINE_AA)
        k = 71 * ease(min(1, p * 1.6))
        cv2.ellipse(f, (cx, cy), (r, r), -90, 0, 360 * k / 100, (230, 160, 40), 26, cv2.LINE_AA)
        self._k = k
        return f

    def labels(self, t):
        return [(f"{int(round(self._k))}%", 1480, 520), ("of the surface is ocean", 1480, 790)]


class EarthLayers:
    """Half globe, half cutaway: crust, mantle, liquid outer core, solid inner core (radii to scale)."""
    LAYERS = [(1.00, (150, 110, 80), "Crust (very thin)"), (0.99, (215, 95, 45), "Mantle"),
              (0.546, (250, 170, 50), "Liquid outer core"), (0.19, (255, 240, 170), "Solid inner core")]

    def __init__(self, dur, **_):
        self.R = 430
        self.s = earth_sphere(self.R, light=(-0.4, 0.3, 0.87), incl=0.2)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy, R = 700, 540, self.R
        noise = 0.04 * math.sin(t * 1.3)
        for fr, col, _ in self.LAYERS:
            c = tuple(int(min(255, v * (1 + noise))) for v in col[::-1])
            cv2.circle(f, (cx, cy), int(R * fr), c, -1, cv2.LINE_AA)
        glow(f, cx, cy, R * 0.22, (120, 220, 255), 0.35 + 0.1 * math.sin(t))
        cv2.circle(f, (cx, cy), R, (110, 80, 60), 6, cv2.LINE_AA)
        rgb, a = self.s.layer(earth_tex(), 0.3 + t * 0.004)
        a = a.copy()
        a[:, a.shape[1] // 2:] = 0
        rgb = rgb.copy()
        rgb[:, rgb.shape[1] // 2:] = 0
        add_layer(f, rgb, a, cx, cy)
        for (fr, _, _), y in zip(self.LAYERS, [250, 430, 610, 760]):
            r = R * fr
            ang = {1.0: -1.25, 0.99: -0.7, 0.546: 0.0, 0.19: 0.3}[fr]
            ex = cx + int((r - 12) * math.cos(ang)) if fr < 0.9 else cx + int(r * math.cos(ang))
            ey = cy + int((r - 12) * math.sin(ang)) if fr < 0.9 else cy + int(r * math.sin(ang))
            if fr == 0.546:
                ex, ey = cx + int(R * 0.37), cy
            if fr == 0.19:
                ex, ey = cx + int(R * 0.1), cy + int(R * 0.05)
            cv2.line(f, (ex, ey), (1250, y), (235, 235, 235), 2, cv2.LINE_AA)
            cv2.circle(f, (ex, ey), 6, (255, 255, 255), -1, cv2.LINE_AA)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [(n, 1500, y) for (_, _, n), y in zip(self.LAYERS, [250, 430, 610, 760])]

    def hud(self, t, p):
        return "Inside the Earth (cutaway)"


def _flat_map(kind="clear"):
    key = "flat_" + kind
    if key in _tex:
        return _tex[key]
    m = cv2.resize(earth_tex(kind), (W + 400, H + 220), interpolation=cv2.INTER_AREA)
    _tex[key] = m
    return m


class EarthPlates:
    """A flat map with plate boundaries (made-up layout); arrows show plates drifting, flashes mark quakes."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(5401)
        n = 11
        self.seeds = np.c_[r.uniform(0, W + 400, n), r.uniform(0, H + 220, n)]
        self.vel = r.normal(0, 1, (n, 2))
        hh, ww = (H + 220) // 2, (W + 400) // 2
        ys, xs = np.mgrid[0:hh, 0:ww].astype(np.float32) * 2
        wob = (fbm(hh, ww, 2.0, 5402) - 0.5) * 140
        d = np.stack([(xs + wob - sx) ** 2 + (ys - wob - sy) ** 2 for sx, sy in self.seeds])
        lab = np.argmin(d, 0).astype(np.uint8)
        edge = (lab != np.roll(lab, 1, 0)) | (lab != np.roll(lab, 1, 1))
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8))
        self.edge = cv2.resize(edge, (W + 400, H + 220), interpolation=cv2.INTER_NEAREST).astype(bool)
        self.lab = cv2.resize(lab, (W + 400, H + 220), interpolation=cv2.INTER_NEAREST)
        ey, ex = np.nonzero(edge)
        idx = r.choice(len(ey), 14, replace=False)
        self.quakes = [(int(ex[i] * 2), int(ey[i] * 2), r.uniform(0, 6)) for i in idx]

    def frame(self, t, p):
        ox, oy = int(200 - 120 * p), 110
        m = _flat_map().copy()
        m[self.edge] = (40, 120, 255)
        f = (m[oy:oy + H, ox:ox + W].astype(np.float32) * 0.9).astype(np.uint8)
        for (sx, sy), (vx, vy) in zip(self.seeds, self.vel):
            x, y = sx - ox, sy - oy
            if 40 < x < W - 40 and 40 < y < H - 40:
                k = (t * 0.35) % 1
                n = math.hypot(vx, vy) + 1e-6
                dx, dy = vx / n * 90, vy / n * 90
                x0, y0 = x - dx * 0.5 + dx * 0.4 * k, y - dy * 0.5 + dy * 0.4 * k
                cv2.arrowedLine(f, (int(x0), int(y0)), (int(x0 + dx), int(y0 + dy)), (255, 255, 255), 5, cv2.LINE_AA, tipLength=0.35)
        for qx, qy, ph in self.quakes:
            c = (t + ph) % 6
            if c < 1.2:
                rr = int(10 + 60 * c)
                a = 1 - c / 1.2
                cv2.circle(f, (qx - ox, qy - oy), rr, (int(80 * a), int(220 * a), int(255 * a)), 3, cv2.LINE_AA)
        return f

    def hud(self, t, p):
        return "Plate boundaries (diagram)"


class EarthPangaea:
    """Simplified continents start joined as one supercontinent and slowly drift apart."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(5501)
        self.blobs = []
        # (joined position, today's position, size)
        spots = [((820, 430), (430, 330), 150), ((900, 560), (560, 640), 120), ((1010, 430), (1060, 330), 140),
                 ((1020, 590), (1080, 640), 135), ((1140, 470), (1460, 360), 190), ((1110, 660), (1520, 760), 90),
                 ((960, 720), (1000, 930), 120)]
        for (j, n, s) in spots:
            ang = np.linspace(0, TAU, 60, endpoint=False)
            rad = s * (1 + 0.25 * np.sin(ang * 3 + r.uniform(0, 6)) + 0.12 * np.sin(ang * 7 + r.uniform(0, 6)))
            self.blobs.append((np.array(j, np.float32), np.array(n, np.float32), np.c_[np.cos(ang) * rad, np.sin(ang) * rad * 0.8]))
        g = fbm(H // 2, W // 2, 2.2, 5502)
        sea = ramp(g, [(0, (8, 40, 100)), (1, (25, 80, 140))])[..., ::-1]
        self.sea = cv2.resize(np.clip(sea, 0, 255).astype(np.uint8), (W, H))
        self.tex = cv2.resize(earth_tex("clear")[300:700, 200:900], (W, H))

    def frame(self, t, p):
        f = self.sea.copy()
        q = ease(smoothstep(0.15, 0.95, np.float32(p)).item())
        mask = np.zeros((H, W), np.uint8)
        for j, n, shape in self.blobs:
            c = j * (1 - q) + n * q
            cv2.fillPoly(mask, [(shape + c).astype(np.int32)], 255, cv2.LINE_AA)
        land = cv2.GaussianBlur(mask, (0, 0), 2).astype(np.float32)[..., None] / 255
        green = np.array([45, 105, 70], np.float32) * 0.6 + self.tex.astype(np.float32) * 0.0
        ground = np.full((H, W, 3), (60, 120, 90), np.float32)
        ground = ground * 0.55 + green * 0.45
        shade = fbm(H // 4, W // 4, 2.0, 5503)
        shade = cv2.resize(shade, (W, H))[..., None]
        ground = ground * (0.75 + 0.5 * shade)
        coast = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        f = f.astype(np.float32) * (1 - land) + ground * land
        f[coast > 0] = (150, 200, 220)
        self._q = q
        return camera(np.clip(f, 0, 255).astype(np.uint8), 1.0 + 0.03 * p)

    def hud(self, t, p):
        q = getattr(self, "_q", 0)
        return "Pangea (simplified map)" if q < 0.15 else ("Drifting apart" if q < 0.9 else "Today (simplified map)")


class EarthMagnetic:
    """Earth's dipole field lines with glowing particles flowing along them; solar wind bends around."""

    def __init__(self, dur, **_):
        self.e = earth_sphere(110, light=(-0.95, 0.1, 0.3), incl=0.3)
        self.lines = []
        for Ls in (1.8, 2.6, 3.6, 4.8):
            for side in (-1, 1):
                th = np.linspace(0.12, math.pi - 0.12, 120)
                r = Ls * np.sin(th) ** 2
                comp = 0.75 if side < 0 else 1.25          # squashed toward the Sun, stretched away
                x = side * r * np.sin(th) * comp
                y = -r * np.cos(th)
                self.lines.append(np.c_[x, y])
        r = np.random.default_rng(5601)
        self.y0 = r.uniform(80, 1000, 420)
        self.ph = r.uniform(0, 1, 420)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy, S = 1150, 540, 110
        ov = np.zeros_like(f)
        for ln in self.lines:
            pts = np.c_[cx + ln[:, 0] * S, cy + ln[:, 1] * S].astype(np.int32)
            cv2.polylines(ov, [pts], False, (255, 170, 90), 2, cv2.LINE_AA)
            k = int(((t * 0.15) % 1) * len(pts))
            for j in (k, (k + len(pts) // 2) % len(pts)):
                cv2.circle(ov, tuple(pts[j]), 5, (255, 230, 180), -1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.7, 0)
        u = (self.ph + t * 0.1) % 1
        xs = u * (cx - 120)
        dy = self.y0 - cy
        bow = np.clip(1 - np.abs(dy) / 520, 0, 1)
        push = np.sign(dy + 1e-3) * bow * 380 * smoothstep(cx - 900, cx - 300, xs)
        ys = self.y0 + push
        for x, y in zip(xs.astype(int), ys.astype(int)):
            cv2.circle(f, (x, y), 2, (170, 230, 255), -1, cv2.LINE_AA)
        glow(f, -80, 540, 200, SUN_BGR, 0.6)
        self.e.composite(f, cx, cy, earth_tex(), t * 0.02)
        return f

    def labels(self, t):
        return [("Solar wind", 330, 150), ("Magnetic field", 1640, 330)]


class EarthOxygen:
    """Shallow ancient sea with microbial mounds; bubbles rise and the hazy sky slowly turns blue."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(5701)
        self.mounds = [(int(x), int(r.uniform(40, 110)), int(r.uniform(60, 130))) for x in np.linspace(80, 1840, 14) + r.normal(0, 30, 14)]
        self.bub = r.uniform(0, 1, (160, 3))
        self.wave = fbm(1, 4096, 1.8, 5702)[0]

    def frame(self, t, p):
        k = smoothstep(0.25, 0.9, p)
        top0, hor0 = np.array([40, 90, 150], np.float32), np.array([90, 150, 210], np.float32)       # hazy orange (BGR)
        top1, hor1 = np.array([170, 90, 30], np.float32), np.array([240, 200, 150], np.float32)      # blue sky
        top, hor = top0 * (1 - k) + top1 * k, hor0 * (1 - k) + hor1 * k
        yy = np.linspace(0, 1, 420, dtype=np.float32)[:, None, None]
        sky = top * (1 - yy) + hor * yy
        f = np.empty((H, W, 3), np.float32)
        f[:420] = sky
        wy = np.linspace(0, 1, H - 420, dtype=np.float32)[:, None, None]
        f[420:] = np.array([110, 120, 40], np.float32) * (1 - wy) + np.array([50, 60, 15], np.float32) * wy
        f = f.astype(np.uint8)
        glow(f, 1500, 160, 90, (150, 230, 255), 0.6 + 0.4 * k)
        for x in range(0, W, 6):
            y = 420 + int(6 * math.sin(x / 60 + t * 1.5) + 10 * (self.wave[(x + int(t * 40)) % 4096] - 0.5))
            cv2.line(f, (x, y - 2), (x + 6, y - 2), (200, 220, 220), 2, cv2.LINE_AA)
        base = 980
        for x, h, w in self.mounds:
            cv2.ellipse(f, (x, base), (w, h * 2), 0, 180, 360, (40, 70, 60), -1, cv2.LINE_AA)
            for b in range(1, 4):
                cv2.ellipse(f, (x, base), (int(w * (1 - b * 0.22)), int(h * 2 * (1 - b * 0.22))), 0, 190, 350, (70, 120, 90), 2, cv2.LINE_AA)
        cv2.rectangle(f, (0, base), (W, H), (40, 70, 85), -1)
        for bx, ph, s in self.bub:
            u = (ph + t * (0.05 + 0.05 * s)) % 1
            x = int(80 + bx * 1760 + 10 * math.sin(t * 2 + ph * 10))
            y = int(base - 40 - u * (base - 470))
            cv2.circle(f, (x, y), int(3 + 4 * s), (230, 240, 230), 1, cv2.LINE_AA)
        self._k = k
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Oxygen builds up in the air" if self._k > 0.1 else "Microbes in a shallow sea (illustration)"


class EarthSnowball:
    """Ice creeps from the poles until the whole planet is white, then the thaw begins."""

    def __init__(self, dur, **_):
        self.s = earth_sphere(420, light=(-0.5, 0.3, 0.81))

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        mix = smoothstep(0.05, 0.75, p) * (1 - 0.6 * smoothstep(0.85, 1.0, p))
        self.s.composite(f, 960, 560, earth_tex("clear"), 0.2 + t * 0.006, tex2=earth_tex("ice"), mix=mix)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Snowball Earth (artist's view)"


class EarthSeasons:
    """Earth circles the Sun with its axis always tilted the same way; the lit half changes through the year."""

    def __init__(self, dur, **_):
        self.dur = dur
        self.cache = {}

    def frame(self, t, p):
        f = dark_bg(t, 0.6)
        cx, cy, a, b = 960, 560, 640, 260
        cv2.ellipse(f, (cx, cy), (a, b), 0, 0, 360, (130, 130, 140), 2, cv2.LINE_AA)
        dot_sun(f, cx, cy, 60)
        q = TAU * (0.25 + 1.1 * p)
        ex, ey = cx + a * math.cos(q), cy + b * math.sin(q)
        L = np.array([cx - ex, -(cy - ey), -450 * math.sin(q)], np.float64); L /= np.linalg.norm(L) + 1e-6
        key = round(q, 2)
        sph = Sphere(95, light=tuple(L), tilt=-0.41, incl=0.15, atm=EARTH_ATM, atm_k=1.0, halo=0.12, terminator=0.08)
        sph.composite(f, ex, ey, earth_tex("clear"), t * 0.08)
        dx, dy = math.sin(0.41) * 130, -math.cos(0.41) * 130
        cv2.line(f, (int(ex - dx), int(ey - dy)), (int(ex + dx), int(ey + dy)), (255, 255, 255), 3, cv2.LINE_AA)
        self._pos = (int(ex), int(ey))
        m = (q / TAU) % 1
        lean = math.cos(q)
        self._lab = "North leans toward the Sun" if lean < -0.7 else ("North leans away from the Sun" if lean > 0.7 else "")
        return f

    def labels(self, t):
        return [("Sun", 960, 680)] + ([(self._lab, min(1500, max(420, self._pos[0])), self._pos[1] - 165)] if self._lab else [])

    def hud(self, t, p):
        return "Diagram, not to scale"


class EarthSpin:
    """Earth spins while the Moon circles and slowly drifts outward; the clock shows the length of a day."""

    def __init__(self, dur, **_):
        self.e = earth_sphere(170, light=(-0.7, 0.3, 0.65))
        self.m = moon_sphere(46, light=(-0.7, 0.3, 0.65))

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy = 900, 540
        ov = np.zeros_like(f)
        cv2.ellipse(ov, (cx, cy), (210, 180), 15 + t * 3, 0, 360, (230, 160, 60), 3, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.18, 0)
        d = 380 + 260 * ease(p)
        q = t * 0.18 + 1.0
        mx, my = cx + d * math.cos(q), cy + d * 0.45 * math.sin(q)
        cv2.ellipse(f, (cx, cy), (int(d), int(d * 0.45)), 0, 0, 360, (120, 120, 130), 1, cv2.LINE_AA)
        behind = math.sin(q) < 0
        if behind:
            self.m.composite(f, mx, my, moon_tex(), NEAR)
        self.e.composite(f, cx, cy, earth_tex(), t * 0.06)
        if not behind:
            self.m.composite(f, mx, my, moon_tex(), NEAR)
        self._h = 18.0 + 6.0 * ease(p)
        return f

    def hud(self, t, p):
        h = self._h
        return f"Length of a day: {int(h)} h {int((h % 1) * 60):02d} min (diagram)"


class EarthFromMoon:
    """From lunar orbit: the blue Earth rises over the grey horizon of the Moon."""

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        q = ease(min(1, p * 1.15))
        ey = 0.50 - 0.20 * q
        img = lunar_view(t, 400 + t * 6.0, 520, 0.6, alt=24, pitch=-0.03, earth=None)
        sky = (img.astype(np.int32).sum(2) < 4).astype(np.float32)
        lay = np.zeros_like(img)
        earth_sphere(70, light=(0.85, 0.1, 0.5), incl=0.5).composite(lay, 0.6 * W, ey * H, earth_tex(), 0.5 + t * 0.003)
        img = np.clip(img.astype(np.float32) + lay.astype(np.float32) * sky[..., None], 0, 255).astype(np.uint8)
        return img

    def hud(self, t, p):
        return "Earthrise (re-created view)"


class EarthPaleDot:
    """Pull back from Earth until it is a single bright point inside a band of scattered sunlight."""

    def __init__(self, dur, **_):
        self.s = earth_sphere(380, light=(-0.6, 0.3, 0.74))
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        u = (xs * 0.94 + ys * 0.34) / 100
        bands = np.zeros((H, W, 3), np.float32)
        for c, col, wdt in ((10.5, (90, 120, 200), 1.2), (12.5, (80, 150, 210), 0.9), (15.0, (120, 100, 190), 1.4)):
            bands += np.exp(-((u - c) / wdt) ** 2)[..., None] * np.array(col, np.float32) * 0.55
        self.bands = bands

    def frame(self, t, p):
        k = smoothstep(0.08, 0.5, p)
        f = (space_bg(t, (0.3, 0)) * 0.6).astype(np.float32)
        f = f + self.bands * k
        f = np.clip(f, 0, 255).astype(np.uint8)
        x, y = 1180, 520
        sc = max(0.006, (1 - ease(min(1, p / 0.45))) ** 3)
        if sc > 0.02:
            self.s.composite(f, x, y, earth_tex(), t * 0.01, scale=sc)
        else:
            glow(f, x, y, 6, (255, 220, 170), 0.8)
            cv2.circle(f, (x, y), 2, (255, 235, 200), -1, cv2.LINE_AA)
        self._dot = sc <= 0.02
        return f

    def labels(self, t):
        return [("Earth", 1180, 590)] if getattr(self, "_dot", False) else []

    def hud(self, t, p):
        return "Re-created view, not the real photo"


class EarthFuture:
    """The Sun slowly brightens; over a billion years Earth's oceans could dry up (artist's idea)."""

    def __init__(self, dur, **_):
        self.s = earth_sphere(330, light=(-0.9, 0.15, 0.4))

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        k = smoothstep(0.1, 0.9, p)
        glow(f, -100, 540, 420, (60, 170, 255), 0.6 + 0.7 * k)
        dot_sun(f, -60, 540, 170, k=0.8 + 0.5 * k)
        self.s.composite(f, 1250, 560, earth_tex(), 0.3 + t * 0.006, tex2=earth_tex("dry"), mix=k)
        self._yr = k
        return camera(f, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "Today" if self._yr < 0.05 else ("Roughly a billion years from now (artist's idea)" if self._yr > 0.9 else "The Sun slowly brightens")


TABLE = {
    "earth_formation": EarthFormation, "earth_zircon": EarthZircon, "earth_oceans": EarthOceans,
    "earth_layers": EarthLayers, "earth_plates": EarthPlates, "earth_pangaea": EarthPangaea,
    "earth_magnetic": EarthMagnetic, "earth_oxygen": EarthOxygen, "earth_snowball": EarthSnowball,
    "earth_seasons": EarthSeasons, "earth_spin": EarthSpin, "earth_from_moon": EarthFromMoon,
    "earth_pale_dot": EarthPaleDot, "earth_future": EarthFuture, "earth_impact": MoonImpact,
}
VARIANT = {"earth_closeup": EarthCloseup}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual == "earth_closeup":
        return EarthCloseup(dur, variant=0 if occurrence == 0 else 2)
    return TABLE[visual](dur)
