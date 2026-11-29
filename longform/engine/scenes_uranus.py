"""Scene library for the Uranus long-form video. Every visual is generated in code (no downloaded footage)."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, texture, space_bg, glow, smoothstep, fbm, ramp
from scenes import ease, camera, draw_probe, TAU

URA_ATM = (150, 225, 235)   # RGB rim colour
TILT = math.radians(98)     # screen roll that lays the spin axis (almost) on its side

# ring radii in Uranus radii (approximate, the 13 rings drawn as thin lines; epsilon brightest)
RINGS = [(1.50, 0.18), (1.63, 0.22), (1.65, 0.22), (1.67, 0.22), (1.75, 0.25), (1.79, 0.25), (1.80, 0.25),
         (1.83, 0.30), (1.86, 0.30), (1.95, 0.75), (2.0, 0.10), (3.83, 0.10), (2.62, 0.08)]

_tex = {}


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def ura_tex():
    """Uranus map (BGR): pale cyan with very faint bands, a bright polar cap and a few small bright clouds."""
    if "ura" in _tex:
        return _tex["ura"]
    th, tw = 1024, 2048
    v = np.linspace(0, 1, th, dtype=np.float32)[:, None]
    lat = (0.5 - v) * 180.0
    turb = fbm(th, tw, 2.6, 701, ax=8.0, ay=1.0)
    fine = fbm(th, tw, 1.8, 702, ax=10.0, ay=1.0)
    latw = lat + 2.5 * (turb - 0.5)
    band = 0.5 + 0.18 * np.cos(np.radians(latw) * 9.0) + 0.08 * np.cos(np.radians(latw) * 23.0 + 0.5)
    x = 0.75 * band + 0.15 * fine + 0.1 * turb
    t = ramp(x, [(0, (120, 185, 200)), (0.45, (150, 210, 220)), (0.7, (175, 225, 232)), (1, (200, 238, 242))])
    cap = smoothstep(55, 78, latw)
    t = t * (1 - 0.6 * cap[..., None]) + np.array([228, 246, 248], np.float32) * 0.6 * cap[..., None]
    r = np.random.default_rng(703)
    img = t.copy()
    for _ in range(6):
        cx, cy = int(r.uniform(0, tw)), int(th * r.uniform(0.25, 0.45))
        cv2.ellipse(img, (cx, cy), (int(r.uniform(20, 45)), 7), 0, 0, 360, (235, 250, 252), -1, cv2.LINE_AA)
    t = cv2.GaussianBlur(img, (0, 0), 1.5)
    return _store("ura", t)


def moon_tex(name):
    if name in _tex:
        return _tex[name]
    th, tw = 1024, 2048
    seed = sum(map(ord, name))
    a = fbm(th, tw, 2.1, 800 + seed)
    b = fbm(th, tw, 1.6, 900 + seed)
    r = np.random.default_rng(1000 + seed)
    pal = {"miranda": [(0, (120, 118, 115)), (1, (205, 202, 198))], "ariel": [(0, (150, 150, 152)), (1, (225, 225, 228))],
           "umbriel": [(0, (60, 60, 62)), (1, (125, 124, 122))], "titania": [(0, (130, 120, 115)), (1, (205, 195, 188))],
           "oberon": [(0, (105, 92, 85)), (1, (180, 165, 155))]}[name]
    t = ramp(0.65 * a + 0.35 * b, pal)
    img = t.copy()
    for _ in range(260):
        cx, cy, rad = int(r.uniform(0, tw)), int(r.uniform(30, th - 30)), int(r.uniform(2, 10) ** 1.2)
        cv2.circle(img, (cx, cy), rad, tuple(int(c * 0.75) for c in t[cy, cx]), 2, cv2.LINE_AA)
    if name == "miranda":   # patchwork "coronae": chevron-like grooved regions
        for k in range(3):
            cx, cy = int(tw * (0.2 + 0.3 * k)), int(th * (0.4 + 0.1 * k))
            for j in range(9):
                cv2.ellipse(img, (cx, cy), (150 - 14 * j, 110 - 10 * j), 30 * k, 0, 360,
                            (95, 95, 92) if j % 2 else (210, 208, 204), 5, cv2.LINE_AA)
    return _store(name, cv2.GaussianBlur(img, (0, 0), 1.2))


# ------------------------------------------------------------------ the sideways planet with rings
class Uranus:
    """Uranus with thin rings around its sideways equator. `incl` tips the pole toward the viewer
    (large incl = pole-on, bullseye rings as Webb saw them in 2023)."""

    def __init__(self, R, incl=0.35, roll=TILT, light=(-0.55, 0.3, 0.78), rings=True, ring_k=1.0):
        self.R, self.incl, self.roll, self.rings, self.ring_k = R, incl, roll, rings, ring_k
        self.sph = Sphere(R, light=light, tilt=roll, incl=incl, atm=URA_ATM, atm_k=0.7, halo=0.1)

    def _ring_half(self, f, cx, cy, front, scale=1.0):
        if not self.rings:
            return
        ov = np.zeros_like(f)
        ang = math.degrees(self.roll)  # ring major axis is perpendicular to the projected spin axis
        sb = max(abs(math.sin(self.incl)), 0.02)
        rng = (0, 180) if front else (180, 360)
        for rr, k in RINGS:
            if rr > 2.1:
                continue
            a = rr * self.R * scale
            c = int(255 * min(1, k * self.ring_k))
            cv2.ellipse(ov, (int(cx), int(cy)), (int(a), int(a * sb)), ang, rng[0], rng[1], (c, c, int(c * 0.95)),
                        2 if k > 0.5 else 1, cv2.LINE_AA)
        f[:] = np.clip(f.astype(np.int16) + (ov.astype(np.float32) * 0.8).astype(np.int16), 0, 255).astype(np.uint8)

    def draw(self, f, cx, cy, lon, scale=1.0):
        self._ring_half(f, cx, cy, False, scale)
        self.sph.composite(f, cx, cy, ura_tex(), lon, scale=scale)
        self._ring_half(f, cx, cy, True, scale)
        return f


def _axis(f, cx, cy, L, roll, incl=0.0, col=(120, 230, 255), th=3):
    """Dashed spin axis through the planet centre."""
    dx, dy = math.sin(roll) * math.cos(incl), -math.cos(roll) * math.cos(incl)
    for s in range(-10, 10):
        if s % 2:
            continue
        a, b = s / 10 * L, (s + 1) / 10 * L
        cv2.line(f, (int(cx + dx * a), int(cy + dy * a)), (int(cx + dx * b), int(cy + dy * b)), col, th, cv2.LINE_AA)


def _arrow(f, p0, p1, col, th=4):
    cv2.arrowedLine(f, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, th, cv2.LINE_AA, tipLength=0.12)


# ------------------------------------------------------------------ scenes
class UranusCloseup:
    """Variants: 0 intro approach, 1 side drift, 2 pole-on (Webb view), 3 slow spin, 4 outro pull-back."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant % 5
        if self.v == 2:
            self.u = Uranus(330, incl=1.2, roll=0.4, light=(-0.3, 0.2, 0.93))
        elif self.v == 1:
            self.u = Uranus(300, incl=0.3, light=(0.6, 0.25, 0.76))
        else:
            self.u = Uranus(270, incl=0.35)

    def frame(self, t, p):
        f = space_bg(t, (4, 1.5))
        if self.v == 0:
            sc = 0.35 + 0.65 * ease(min(1, p * 1.25))
            self.u.draw(f, 960, 540, 0.3 + t * 0.01, scale=sc)
            return camera(f, 1 + 0.03 * p)
        if self.v == 1:
            self.u.draw(f, 900, 560, 0.2 + t * 0.01)
            return camera(f, 1.0 + 0.08 * p, -30 * p, 0)
        if self.v == 2:
            self.u.draw(f, 960, 540, 0.1 + t * 0.01)
            return camera(f, 1.05 + 0.05 * p)
        if self.v == 4:
            self.u.draw(f, 960, 520, 0.5 + t * 0.01)
            return camera(f, 1.12 - 0.12 * ease(p))
        self.u.draw(f, 960, 540, 0.5 + t * 0.01)
        return camera(f, 1.0 + 0.05 * p)


class UranusScale:
    def __init__(self, dur, **_):
        self.u = Uranus(300, incl=0.3, light=(-0.4, 0.25, 0.88))
        self.e = Sphere(75, light=(-0.4, 0.25, 0.88), atm=(130, 180, 255), atm_k=1.2)

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.u.draw(f, 740, 520, 0.55 + t * 0.01)
        self.e.composite(f, 1550, 520, texture("earth"), 0.3 + t * 0.02)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("URANUS", 330, 520), ("EARTH", 1550, 640)]


class UranusOrbits:
    def __init__(self, dur, **_):
        self.S, self.tilt = 22, 0.34
        self.planets = [("earth", 1.0, 365.25, 9, 0.4), ("saturn", 9.5, 10759.0, 14, 2.0), ("uranus", 19.2, 30687.0, 16, 3.5)]
        self.days_per_sec = (30687 * 1.02) / max(dur, 1)

    def proj(self, x, y):
        return 960 + x * self.S * 2.0, 540 + y * self.S * 2.0 * self.tilt

    def frame(self, t, p):
        f = (space_bg(t, (1, 0)) * 0.7).astype(np.uint8)
        ov = np.zeros_like(f)
        th = np.linspace(0, TAU, 400)
        for name, a, per, r, ph in self.planets:
            pts = np.array([self.proj(a * math.cos(q), a * math.sin(q)) for q in th], np.int32)
            cv2.polylines(ov, [pts], True, (230, 220, 140) if name == "uranus" else (170, 170, 170), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.5, 0)
        days = t * self.days_per_sec
        glow(f, 960, 540, 26, (110, 200, 255), 1.0)
        cv2.circle(f, (960, 540), 11, (225, 250, 255), -1, cv2.LINE_AA)
        self._pos = []
        for name, a, per, r, ph in self.planets:
            q = ph + TAU * days / per
            sx, sy = self.proj(a * math.cos(q), a * math.sin(q))
            col = {"earth": (235, 170, 90), "saturn": (140, 200, 230), "uranus": (225, 235, 160)}[name]
            glow(f, sx, sy, r * 1.6, col, 0.5)
            cv2.circle(f, (int(sx), int(sy)), r // 2 + 3, col, -1, cv2.LINE_AA)
            self._pos.append((name.capitalize(), int(sx), int(sy + r + 22)))
        return camera(f, 1.03 - 0.03 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return f"{min(84.0, t * self.days_per_sec / 365.25):.0f} Earth years"


class UranusTilt:
    """Earth (23.5 deg) and Uranus (98 deg) side by side with their spin axes."""

    def __init__(self, dur, **_):
        self.e = Sphere(170, light=(-0.5, 0.2, 0.84), tilt=math.radians(23.5), incl=0.0, atm=(130, 180, 255), atm_k=1.1)
        self.u = Uranus(220, incl=0.12, light=(-0.5, 0.2, 0.84), ring_k=0.8)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.e.composite(f, 520, 540, texture("earth"), t * 0.12)
        _axis(f, 520, 540, 300, math.radians(23.5))
        self.u.draw(f, 1350, 540, t * 0.12)
        _axis(f, 1350, 540, 380, TILT)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [("EARTH: 23.5 degrees", 520, 860), ("URANUS: about 98 degrees", 1350, 860)]


class UranusSeasons:
    """Uranus circling the Sun with its axis fixed in space: pole-on to the Sun, then side-on, then the other pole."""

    def __init__(self, dur, **_):
        self.dur = dur
        self.spheres = {}

    def _sph(self, ang):
        k = round(ang / 0.2) * 0.2
        if k not in self.spheres:
            L = (math.cos(k), 0.0, math.sin(k) * 0.6 + 0.2)
            self.spheres[k] = Sphere(70, light=L, tilt=TILT, incl=0.15, atm=URA_ATM, atm_k=0.6)
        return self.spheres[k]

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy, A, B = 960, 520, 650, 250
        cv2.ellipse(f, (cx, cy), (A, B), 0, 0, 360, (120, 120, 130), 2, cv2.LINE_AA)
        glow(f, cx, cy, 60, (120, 210, 255), 1.0)
        cv2.circle(f, (cx, cy), 32, (225, 250, 255), -1, cv2.LINE_AA)
        q = math.pi + TAU * 0.85 * p
        x, y = cx + A * math.cos(q), cy + B * math.sin(q)
        to_sun = math.atan2(-(cy - y), cx - x)   # screen-space angle toward the Sun
        s = self._sph(to_sun)
        s.composite(f, x, y, ura_tex(), t * 0.3)
        _axis(f, x, y, 180, TILT, col=(120, 230, 255), th=2)
        return f

    def hud(self, t, p):
        return f"Year {min(84, int(p * 0.85 * 84) + 1)} of 84"


class UranusImpact:
    """A large body strikes young Uranus and knocks it over (artist's idea)."""

    def __init__(self, dur, **_):
        self.u = Sphere(260, light=(-0.5, 0.3, 0.8), tilt=0.0, incl=0.2, atm=URA_ATM, atm_k=0.6)
        self.rock = Sphere(80, light=(-0.5, 0.3, 0.8), atm_k=0.0, halo=0.02)
        r = np.random.default_rng(710)
        self.debris = [(r.uniform(-2.2, 0.6), r.uniform(4, 16), r.uniform(2, 6)) for _ in range(160)]

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy = 1050, 560
        hit = 0.45
        roll = 0.0 if p < hit else TILT * ease(min(1, (p - hit) / 0.5))
        self.u.tilt = roll
        sph = Sphere(260, light=(-0.5, 0.3, 0.8), tilt=roll, incl=0.2, atm=URA_ATM, atm_k=0.6) if p >= hit else self.u
        sph.composite(f, cx, cy, ura_tex(), t * 0.2)
        _axis(f, cx, cy, 420, roll, th=2)
        if p < hit:
            k = ease(p / hit)
            rx, ry = 200 + (cx - 300 - 200) * k, 140 + (cy - 150 - 140) * k
            self.rock.composite(f, rx, ry, moon_tex("umbriel"), t * 0.3)
        else:
            q = (p - hit) / (1 - hit)
            glow(f, cx - 220, cy - 140, 80 + 300 * q, (200, 230, 255), max(0, 1.4 - 2.2 * q))
            for a, sp, sz in self.debris:
                d = sp * q * 60
                x, y = cx - 220 + d * math.cos(a), cy - 140 + d * math.sin(a)
                cv2.circle(f, (int(x), int(y)), int(sz), (170, 180, 190), -1, cv2.LINE_AA)
        return camera(f, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "One idea: a giant impact (artist's view)"


class UranusHerschel:
    """Through Herschel's telescope: stars as points, one tiny fuzzy disk that slowly moves."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(720)
        self.stars = [(r.uniform(560, 1360), r.uniform(140, 940), r.uniform(1, 3.5)) for _ in range(70)]

    def frame(self, t, p):
        cx, cy, R = 960, 540, 420
        img = np.zeros((H, W, 3), np.uint8)
        for x, y, s in self.stars:
            cv2.circle(img, (int(x), int(y)), int(s), (235, 235, 240), -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (0, 0), 1.1)
        ux, uy = 900 + 90 * p, 500 + 20 * p
        disk = np.zeros_like(img)
        cv2.circle(disk, (int(ux), int(uy)), 9, (225, 235, 190), -1, cv2.LINE_AA)
        disk = cv2.GaussianBlur(disk, (0, 0), 2.5)
        img = np.maximum(img, np.clip(disk.astype(np.float32) * 1.6, 0, 255).astype(np.uint8))
        mask = np.zeros((H, W), np.uint8)
        cv2.circle(mask, (cx, cy), R, 255, -1, cv2.LINE_AA)
        f = np.where(mask[..., None] > 0, img, np.zeros_like(img))
        cv2.circle(f, (cx, cy), R, (60, 60, 70), 6, cv2.LINE_AA)
        cv2.circle(f, (int(ux), int(uy)), 36, (90, 200, 255), 2, cv2.LINE_AA)
        return f

    def hud(self, t, p):
        return "March 13, 1781"


class UranusNeptune:
    """Uranus on its orbit gets tugged by an unseen outer planet; then Neptune appears."""

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = (space_bg(t, (1, 0)) * 0.7).astype(np.uint8)
        cx, cy = 960, 560
        glow(f, cx, cy, 24, (110, 200, 255), 1.0)
        cv2.circle(f, (cx, cy), 10, (225, 250, 255), -1, cv2.LINE_AA)
        for a, col in ((300, (230, 220, 140)), (470, (160, 160, 170))):
            cv2.ellipse(f, (cx, cy), (a, int(a * 0.36)), 0, 0, 360, col, 2, cv2.LINE_AA)
        qu = 1.2 + 0.9 * p
        qn = 1.0 + 0.45 * p
        ux, uy = cx + 300 * math.cos(qu), cy + 300 * 0.36 * math.sin(qu)
        nx, ny = cx + 470 * math.cos(qn), cy + 470 * 0.36 * math.sin(qn)
        cv2.circle(f, (int(ux), int(uy)), 14, (225, 235, 160), -1, cv2.LINE_AA)
        d = np.array([nx - ux, ny - uy]); d /= np.linalg.norm(d)
        _arrow(f, (ux, uy), (ux + d[0] * 90, uy + d[1] * 90), (120, 200, 255), 3)
        vis = ease(max(0, (p - 0.55) / 0.35))
        if vis > 0:
            glow(f, nx, ny, 40, (255, 150, 80), 0.6 * vis)
            cv2.circle(f, (int(nx), int(ny)), int(16 * vis) + 1, (255, 130, 60), -1, cv2.LINE_AA)
        else:
            cv2.putText(f, "?", (int(nx) - 14, int(ny) + 16), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (200, 200, 210), 3, cv2.LINE_AA)
        self._pos = [("Uranus", int(ux), int(uy + 46))] + ([("Neptune", int(nx), int(ny + 50))] if vis > 0.3 else [])
        return f

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "1846: Neptune found"


def _ura_sea(seed=730):
    sea = gfx.CloudSea(seed=seed)
    n = fbm(1024, 1024, 2.2, seed + 1, ax=3.0)
    n2 = fbm(1024, 1024, 1.6, seed + 2)
    pal = [(0, (70, 140, 160)), (0.45, (110, 185, 200)), (0.7, (150, 210, 220)), (1, (200, 238, 242))]
    sea.tex = ramp(0.7 * n + 0.3 * n2, pal)[..., ::-1].astype(np.float32).copy()
    return sea


class UranusDive:
    """Gliding over the hazy blue-green cloud tops."""

    def __init__(self, dur, **_):
        self.sea = _ura_sea()

    def frame(self, t, p):
        img = self.sea.render(t, horizon=0.40, speed=14.0, sky_top=(70, 40, 20), sky_hor=(220, 210, 150))
        return camera(img, 1.0 + 0.03 * p)


class UranusInterior:
    LAYERS = [(1.00, (150, 215, 225), "Hydrogen, helium, methane"), (0.80, (70, 120, 170), "Hot, dense icy fluid"),
              (0.30, (120, 90, 70), "Small rocky core")]

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy, R = 720, 480, 360
        ov = f.copy()
        for fr, col, _ in self.LAYERS:
            cv2.circle(ov, (cx, cy), int(R * fr), col[::-1], -1, cv2.LINE_AA)
        core = np.zeros_like(f, np.float32)
        pulse = 0.5 + 0.5 * math.sin(t * 1.2)
        cv2.circle(core, (cx, cy), int(R * 0.3), (90, 140, 255), -1, cv2.LINE_AA)
        core = cv2.GaussianBlur(core, (0, 0), 40)
        ov = np.clip(ov.astype(np.float32) * 0.9 + core * (0.3 + 0.2 * pulse), 0, 255).astype(np.uint8)
        return camera(ov, 1.0 + 0.04 * p)

    def labels(self, t):
        return [(n, 1500, y) for (_, _, n), y in zip(self.LAYERS, [260, 480, 700])]


class UranusDiamondRain:
    """Deep inside: glittering diamonds slowly sinking through dark blue fluid."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(740)
        self.d = [(r.uniform(0, W), r.uniform(0, H), r.uniform(4, 13), r.uniform(15, 45), r.uniform(0, TAU)) for _ in range(140)]
        g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        top, bot = np.array([90, 55, 20], np.float32), np.array([40, 18, 8], np.float32)
        self.bg = np.broadcast_to(top * (1 - g) + bot * g, (H, W, 3)).astype(np.uint8).copy()

    def frame(self, t, p):
        f = self.bg.copy()
        ov = np.zeros_like(f)
        for x, y0, s, sp, ph in self.d:
            y = (y0 + t * sp) % (H + 40) - 20
            xx = x + 12 * math.sin(t * 0.4 + ph)
            pts = np.array([(xx, y - s * 1.3), (xx + s, y), (xx, y + s * 1.3), (xx - s, y)], np.int32)
            tw = 0.6 + 0.4 * math.sin(t * 3 + ph)
            cv2.fillConvexPoly(ov, pts, (int(255 * tw), int(250 * tw), int(230 * tw)), cv2.LINE_AA)
        f = cv2.add(f, cv2.GaussianBlur(ov, (0, 0), 3))
        f = cv2.add(f, ov)
        return camera(f, 1.02 + 0.03 * p)

    def hud(self, t, p):
        return "Diamond rain? (artist's idea)"


class UranusMagnetic:
    """The magnetic field: tilted ~60 deg from the spin axis and offset from the centre."""

    def __init__(self, dur, **_):
        self.u = Uranus(200, incl=0.15, rings=False)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy = 960, 540
        self.u.draw(f, cx, cy, t * 0.1)
        _axis(f, cx, cy, 360, TILT, col=(120, 230, 255), th=2)
        mang = TILT + math.radians(59) + 0.15 * math.sin(t * 0.5)   # wobbles as the planet turns
        ox, oy = cx + 0.33 * 200 * math.cos(t * 0.5), cy + 0.33 * 200 * math.sin(t * 0.5) * 0.4
        ov = np.zeros_like(f)
        ca, sa = math.cos(mang), math.sin(mang)
        for L in (1.6, 2.2, 3.0, 4.0):
            pts = []
            for k in np.linspace(-1.35, 1.35, 120):
                r = L * 200 * math.cos(k) ** 2
                x, y = r * math.cos(k), r * math.sin(k)
                for sgn in (1,):
                    pts.append((ox + (x * ca - y * sa) * sgn, oy + (x * sa + y * ca) * sgn))
            for sgn in (1, -1):
                arr = np.array([(ox + sgn * (px - ox), oy + sgn * (py - oy)) for px, py in pts], np.int32)
                cv2.polylines(ov, [arr], False, (255, 160, 200), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.55, 0)
        cv2.circle(f, (int(ox), int(oy)), 7, (255, 180, 220), -1, cv2.LINE_AA)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [("spin axis (yellow)   magnetic field (pink)", 960, 990)]


class UranusAurora:
    def __init__(self, dur, **_):
        self.u = Uranus(330, incl=0.9, roll=0.6, light=(0.75, 0.1, 0.35), rings=False)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy = 960, 540
        self.u.draw(f, cx, cy, t * 0.01)
        ov = np.zeros_like(f, np.float32)
        for a0, rr in ((0.9, 0.55), (4.0, 0.62)):
            for k in range(70):
                q = a0 + k * 0.03
                x, y = cx + rr * 330 * math.cos(q), cy + rr * 330 * math.sin(q) * 0.7
                s = 0.6 + 0.4 * math.sin(t * 2 + k * 0.3)
                cv2.circle(ov, (int(x), int(y)), 16, (180 * s, 255 * s, 120 * s), -1, cv2.LINE_AA)
        ov = cv2.GaussianBlur(ov, (0, 0), 14)
        f = np.clip(f.astype(np.float32) + ov * 0.8, 0, 255).astype(np.uint8)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Aurora (artist's view)"


class UranusOccultation:
    """1977: a star passes behind Uranus and blinks on and off; the light curve is drawn below."""

    DIPS = [-1.95, -1.86, -1.80, -1.67, -1.63, 1.63, 1.67, 1.80, 1.86, 1.95]

    def __init__(self, dur, **_):
        self.u = Uranus(150, incl=0.6, roll=0.25, rings=True, ring_k=0.25)

    def bright(self, x):
        b = 1.0
        if abs(x) < 1.0:
            b = 0.0
        for d in self.DIPS:
            b *= 1 - 0.85 * math.exp(-((x - d) / 0.018) ** 2)
        return b

    def frame(self, t, p):
        f = space_bg(t, (0, 0))
        cx, cy = 960, 360
        self.u.draw(f, cx, cy, 0.2)
        x = -2.6 + 5.2 * p
        sx = cx + x * 150
        b = self.bright(x)
        glow(f, sx, cy + 20, 30, (255, 245, 220), 1.2 * b)
        cv2.circle(f, (int(sx), int(cy + 20)), 5, (255, 255, 255) if b > 0.5 else (60, 60, 60), -1, cv2.LINE_AA)
        x0, y0, wpx, hpx = 260, 980, 1400, 220
        cv2.rectangle(f, (x0 - 10, y0 - hpx - 20), (x0 + wpx + 10, y0 + 20), (25, 20, 18), -1)
        xs = np.linspace(-2.6, x, max(2, int(800 * p)))
        pts = np.array([(x0 + (q + 2.6) / 5.2 * wpx, y0 - self.bright(q) * hpx) for q in xs], np.int32)
        cv2.polylines(f, [pts], False, (120, 230, 255), 3, cv2.LINE_AA)
        return f

    def labels(self, t):
        return [("brightness of the star", 960, 1050)]

    def hud(self, t, p):
        return "March 10, 1977"


class UranusRings:
    """Close sweep along the dark, narrow rings with the bright epsilon ring."""

    def __init__(self, dur, **_):
        self.u = Uranus(260, incl=1.15, roll=0.3, light=(-0.3, 0.2, 0.93), ring_k=1.3)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.u.draw(f, 980, 560, t * 0.01, scale=1.0 + 0.25 * ease(p))
        return camera(f, 1.0 + 0.08 * p, -40 * p, 0)

    def hud(self, t, p):
        return "13 known rings"


MOONS = [("Miranda", 1.41, 170, 22, "miranda"), ("Ariel", 2.52, 250, 34, "ariel"), ("Umbriel", 4.14, 340, 34, "umbriel"),
         ("Titania", 8.71, 450, 44, "titania"), ("Oberon", 13.46, 560, 43, "oberon")]


class UranusMoons:
    """The five big moons on near-circular orbits around the tipped planet (seen almost pole-on)."""

    def __init__(self, dur, **_):
        self.u = Uranus(90, incl=1.1, roll=0.3, light=(-0.3, 0.2, 0.93), ring_k=0.7)
        self.ms = {k: Sphere(r, light=(-0.4, 0.3, 0.86), atm_k=0.0, halo=0.02) for _, _, _, r, k in MOONS}
        self.dur = dur

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy = 960, 520
        ov = np.zeros_like(f)
        for _, _, a, _, _ in MOONS:
            cv2.ellipse(ov, (cx, cy), (a, int(a * 0.8)), 17, 0, 360, (150, 150, 160), 1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.4, 0)
        self.u.draw(f, cx, cy, t * 0.02)
        days = t / max(self.dur, 1) * 12
        self._pos = []
        ang = math.radians(17)
        for name, per, a, r, key in MOONS:
            q = TAU * days / per + len(name)
            x0, y0 = a * math.cos(q), a * 0.8 * math.sin(q)
            x, y = x0 * math.cos(ang) - y0 * math.sin(ang), x0 * math.sin(ang) + y0 * math.cos(ang)
            self.ms[key].composite(f, cx + x, cy + y, moon_tex(key), t * 0.05)
            self._pos.append((name, int(cx + x), int(cy + y + r + 28)))
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])


class MirandaCliff:
    """Standing at the foot of Verona Rupes: a towering grey cliff, Uranus hanging in the black sky."""

    def __init__(self, dur, **_):
        self.u = Uranus(100, incl=0.5, light=(-0.6, 0.2, 0.77), ring_k=0.5)
        r = np.random.default_rng(760)
        xs = np.arange(W + 1)
        self.top = (360 + 60 * fbm(1, W + 1, 2.0, 761)[0] + 25 * np.sin(xs / 260)).astype(np.float32)
        self.ground = (880 + 40 * fbm(1, W + 1, 2.0, 762)[0]).astype(np.float32)
        tex = ramp(fbm(H, W, 1.8, 763, ax=1.0, ay=4.0), [(0, (70, 70, 72)), (1, (170, 168, 165))])
        self.rock = np.clip(tex, 0, 255).astype(np.uint8)
        self.boulders = [(r.uniform(0, W), r.uniform(900, 1060), r.uniform(6, 30)) for _ in range(60)]

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        self.u.draw(f, 1450, 150, 0.3 + t * 0.01)
        ys = np.arange(H, dtype=np.float32)[:, None]
        cliff = (ys > self.top[None, :W]) & (ys < self.ground[None, :W])
        shade = np.clip(0.45 + 0.5 * (ys - self.top[None, :W]) / 700, 0.3, 1.0)[..., None]
        f = np.where(cliff[..., None], (self.rock * shade * 0.8).astype(np.uint8), f)
        gnd = ys >= self.ground[None, :W]
        f = np.where(gnd[..., None], (self.rock * 0.9).astype(np.uint8), f)
        for x, y, s in self.boulders:
            cv2.circle(f, (int(x), int(y)), int(s), (95, 95, 98), -1, cv2.LINE_AA)
        # a rock slowly falling from the top in the low gravity
        k = (p * 1.5) % 1
        ry = self.top[700] + (self.ground[700] - self.top[700]) * k * k
        cv2.circle(f, (700, int(ry)), 10, (200, 198, 195), -1, cv2.LINE_AA)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Verona Rupes, Miranda (artist's view)"


class UranusMoonOcean:
    """Cutaway of an icy moon: crust, possible ocean layer, rocky interior."""

    def __init__(self, dur, **_):
        self.m = Sphere(330, light=(-0.5, 0.3, 0.81), atm_k=0.0, halo=0.02)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy, R = 760, 540, 330
        self.m.composite(f, cx, cy, moon_tex("titania"), t * 0.03)
        open_ = ease(min(1, p * 2))
        ang = int(90 * open_)
        if ang > 0:
            for rr, col in ((1.0, (200, 200, 205)), (0.86, (150, 90, 30)), (0.68, (70, 100, 130))):
                cv2.ellipse(f, (cx, cy), (int(R * rr), int(R * rr)), 0, -ang, 0, col, -1, cv2.LINE_AA)
            wave = 0.5 + 0.5 * math.sin(t * 2)
            cv2.ellipse(f, (cx, cy), (int(R * 0.77), int(R * 0.77)), 0, -ang, 0, (int(180 + 60 * wave), 140, 40), 3, cv2.LINE_AA)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [("ice crust", 1430, 330), ("possible ocean", 1430, 470), ("rock", 1430, 610)]

    def hud(self, t, p):
        return "Titania cutaway (artist's view)"


class VoyagerUranus:
    def __init__(self, dur, **_):
        self.u = Uranus(300, incl=0.9, roll=0.3, light=(-0.4, 0.25, 0.88))

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.u.draw(f, 1200, 600, 0.2 + t * 0.01)
        draw_probe(f, -150 + 1300 * p, 220 + 120 * p, 0.8, t)
        return f

    def hud(self, t, p):
        return "Voyager 2, January 24, 1986"


class UranusFuture:
    """A future orbiter releases an atmospheric probe that falls toward the clouds (concept)."""

    def __init__(self, dur, **_):
        self.u = Uranus(330, incl=0.5, light=(-0.5, 0.3, 0.81))

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy = 1250, 560
        self.u.draw(f, cx, cy, 0.4 + t * 0.01)
        ox, oy = 420 + 300 * p, 260 + 40 * p
        draw_probe(f, ox, oy, 0.6, t)
        if p > 0.35:
            q = ease((p - 0.35) / 0.65)
            px, py = ox + 40 + q * (cx - 330 - ox), oy + 40 + q * (cy - 260 - oy)
            cv2.ellipse(f, (int(px), int(py)), (16, 12), 0, 0, 360, (200, 200, 205), -1, cv2.LINE_AA)
            cv2.ellipse(f, (int(px), int(py) + 4), (16, 7), 0, 0, 180, (90, 110, 140), -1, cv2.LINE_AA)
            glow(f, px, py, 22, (160, 220, 255), 0.4 * q)
        return camera(f, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "Uranus Orbiter and Probe (concept)"


TABLE = {
    "uranus_scale": UranusScale, "uranus_orbits": UranusOrbits, "uranus_tilt": UranusTilt, "uranus_seasons": UranusSeasons,
    "uranus_impact": UranusImpact, "uranus_herschel": UranusHerschel, "uranus_neptune": UranusNeptune,
    "uranus_dive": UranusDive, "uranus_interior": UranusInterior, "uranus_diamond_rain": UranusDiamondRain,
    "uranus_magnetic": UranusMagnetic, "uranus_aurora": UranusAurora, "uranus_occultation": UranusOccultation,
    "uranus_rings": UranusRings, "uranus_moons": UranusMoons, "miranda_cliff": MirandaCliff,
    "uranus_moon_ocean": UranusMoonOcean, "voyager_uranus": VoyagerUranus, "uranus_future": UranusFuture,
}
VARIANT = {"uranus_closeup": UranusCloseup}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual in VARIANT:
        return VARIANT[visual](dur, variant=occurrence if occurrence < 3 else 4)
    return TABLE[visual](dur)
