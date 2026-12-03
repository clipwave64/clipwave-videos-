"""Scene library for the Neptune long-form video. Every visual is generated in code (no downloaded footage)."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, texture, space_bg, glow, smoothstep, fbm, ramp
from scenes import ease, camera, draw_probe, TAU

NEP_ATM = (110, 160, 255)    # RGB rim colour
TILT = math.radians(28)      # Neptune's axial tilt (~28 degrees)

# rings in Neptune radii: Galle, Le Verrier, Lassell, Arago, Adams (faint, dark; Adams has the bright arcs)
RINGS = [(1.69, 0.10), (2.15, 0.22), (2.30, 0.08), (2.31, 0.10), (2.54, 0.25)]
ARCS = [(0.0, 0.10), (0.18, 0.06), (0.28, 0.12), (0.45, 0.04)]   # (start angle, length) in radians, Adams ring

_tex = {}


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def nep_tex():
    """Neptune map (BGR): pale-to-deep blue bands, a dark oval storm with white companion clouds, white streaks."""
    if "nep" in _tex:
        return _tex["nep"]
    th, tw = 1024, 2048
    v = np.linspace(0, 1, th, dtype=np.float32)[:, None]
    lat = (0.5 - v) * 180.0
    turb = fbm(th, tw, 2.5, 901, ax=8.0, ay=1.0)
    fine = fbm(th, tw, 1.8, 902, ax=12.0, ay=1.0)
    latw = lat + 3.0 * (turb - 0.5)
    band = 0.5 + 0.2 * np.cos(np.radians(latw) * 7.0) + 0.1 * np.cos(np.radians(latw) * 19.0 + 0.7)
    x = 0.7 * band + 0.18 * fine + 0.12 * turb
    t = ramp(x, [(0, (40, 75, 160)), (0.45, (70, 115, 205)), (0.7, (100, 150, 225)), (1, (150, 195, 240))])
    img = t.copy()
    # Great Dark Spot (southern hemisphere) with bright companion clouds
    cx, cy = int(tw * 0.42), int(th * 0.62)
    cv2.ellipse(img, (cx, cy), (120, 48), 0, 0, 360, (25, 45, 105), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 10, cy + 2), (80, 30), 0, 0, 360, (18, 35, 90), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 40, cy - 52), (110, 14), -4, 0, 360, (235, 245, 252), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx - 130, cy + 30), (40, 9), 0, 0, 360, (220, 235, 250), -1, cv2.LINE_AA)
    r = np.random.default_rng(903)
    for _ in range(14):   # thin white methane-ice streaks
        sx, sy = int(r.uniform(0, tw)), int(th * r.uniform(0.2, 0.8))
        cv2.ellipse(img, (sx, sy), (int(r.uniform(40, 140)), int(r.uniform(3, 8))), 0, 0, 360, (225, 238, 250), -1, cv2.LINE_AA)
    t = cv2.GaussianBlur(img, (0, 0), 2.0)
    return _store("nep", t)


def triton_tex():
    if "triton" in _tex:
        return _tex["triton"]
    th, tw = 1024, 2048
    a = fbm(th, tw, 2.2, 950)
    b = fbm(th, tw, 1.5, 951, ax=2.0)
    v = np.linspace(0, 1, th, dtype=np.float32)[:, None]
    # pinkish southern cap, greenish-grey "cantaloupe" terrain in the north
    cap = smoothstep(0.55, 0.7, v + 0.08 * (b - 0.5))
    t1 = ramp(0.6 * a + 0.4 * b, [(0, (150, 150, 140)), (1, (205, 205, 195))])
    t2 = ramp(a, [(0, (215, 190, 185)), (1, (245, 230, 225))])
    t = t1 * (1 - cap[..., None]) + t2 * cap[..., None]
    img = t.copy()
    r = np.random.default_rng(952)
    for _ in range(500):   # dimpled cantaloupe terrain
        x, y = int(r.uniform(0, tw)), int(r.uniform(60, th * 0.55))
        cv2.circle(img, (x, y), int(r.uniform(5, 14)), tuple(int(c * 0.86) for c in t[y, x]), 2, cv2.LINE_AA)
    for _ in range(40):   # dark plume streaks on the cap
        x, y = int(r.uniform(0, tw)), int(r.uniform(th * 0.62, th * 0.85))
        cv2.ellipse(img, (x, y), (int(r.uniform(20, 50)), 5), -20, 0, 360, (95, 85, 85), -1, cv2.LINE_AA)
    return _store("triton", cv2.GaussianBlur(img, (0, 0), 1.2))


class Neptune:
    """Neptune with faint dark rings and the Adams ring arcs. `incl` tips the ring plane toward the viewer."""

    def __init__(self, R, incl=0.3, roll=TILT * 0.5, light=(-0.55, 0.3, 0.78), rings=True, ring_k=1.0):
        self.R, self.incl, self.roll, self.rings, self.ring_k = R, incl, roll, rings, ring_k
        self.sph = Sphere(R, light=light, tilt=roll, incl=incl, atm=NEP_ATM, atm_k=0.8, halo=0.12)

    def _ring_half(self, f, cx, cy, front, scale, t):
        if not self.rings:
            return
        ov = np.zeros_like(f)
        ang = math.degrees(self.roll)
        sb = max(abs(math.sin(self.incl)), 0.02)
        rng = (0, 180) if front else (180, 360)
        for rr, k in RINGS:
            a = rr * self.R * scale
            c = int(150 * min(1, k * self.ring_k))
            cv2.ellipse(ov, (int(cx), int(cy)), (int(a), int(a * sb)), ang, rng[0], rng[1], (c, c, int(c * 0.9)),
                        2 if k > 0.2 else 1, cv2.LINE_AA)
        # bright arcs on the Adams ring, slowly orbiting
        a = RINGS[-1][0] * self.R * scale
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        for s0, L in ARCS:
            for q in np.linspace(s0, s0 + L, 12):
                q = q + 0.05 * t + (0.0 if front else math.pi)
                if (math.sin(q) > 0) != front:
                    continue
                x0, y0 = a * math.cos(q), a * sb * math.sin(q)
                x, y = cx + x0 * ca - y0 * sa, cy + x0 * sa + y0 * ca
                cv2.circle(ov, (int(x), int(y)), 3, (235, 235, 225), -1, cv2.LINE_AA)
        f[:] = np.clip(f.astype(np.int16) + (ov.astype(np.float32) * 0.8).astype(np.int16), 0, 255).astype(np.uint8)

    def draw(self, f, cx, cy, lon, scale=1.0, t=0.0):
        self._ring_half(f, cx, cy, False, scale, t)
        self.sph.composite(f, cx, cy, nep_tex(), lon, scale=scale)
        self._ring_half(f, cx, cy, True, scale, t)
        return f


def _arrow(f, p0, p1, col, th=4):
    cv2.arrowedLine(f, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, th, cv2.LINE_AA, tipLength=0.15)


# ------------------------------------------------------------------ scenes
class NeptuneCloseup:
    """Variants: 0 intro approach, 1 side drift, 2 slow spin close, 3 tilted view, 4 outro pull-back."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant % 5
        if self.v == 1:
            self.n = Neptune(300, incl=0.25, light=(0.6, 0.25, 0.76))
        elif self.v == 2:
            self.n = Neptune(360, incl=0.2, rings=False)
        elif self.v == 3:
            self.n = Neptune(280, incl=0.6, light=(-0.3, 0.2, 0.93))
        else:
            self.n = Neptune(270, incl=0.3)

    def frame(self, t, p):
        f = space_bg(t, (4, 1.5))
        if self.v == 0:
            sc = 0.35 + 0.65 * ease(min(1, p * 1.25))
            self.n.draw(f, 960, 540, 0.3 + t * 0.012, scale=sc, t=t)
            return camera(f, 1 + 0.03 * p)
        if self.v == 1:
            self.n.draw(f, 900, 560, 0.2 + t * 0.012, t=t)
            return camera(f, 1.0 + 0.08 * p, -30 * p, 0)
        if self.v == 2:
            self.n.draw(f, 960, 540, 1.0 + t * 0.015, t=t)
            return camera(f, 1.05 + 0.05 * p)
        if self.v == 4:
            self.n.draw(f, 960, 520, 0.5 + t * 0.012, t=t)
            return camera(f, 1.12 - 0.12 * ease(p))
        self.n.draw(f, 960, 540, 0.8 + t * 0.012, t=t)
        return camera(f, 1.0 + 0.05 * p)


class NeptuneScale:
    def __init__(self, dur, **_):
        self.n = Neptune(300, incl=0.25, light=(-0.4, 0.25, 0.88), ring_k=0.6)
        self.e = Sphere(77, light=(-0.4, 0.25, 0.88), atm=(130, 180, 255), atm_k=1.2)

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.n.draw(f, 740, 520, 0.55 + t * 0.01, t=t)
        self.e.composite(f, 1600, 520, texture("earth"), 0.3 + t * 0.02)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("NEPTUNE", 740, 150), ("EARTH", 1600, 640)]


class NeptuneOrbits:
    def __init__(self, dur, **_):
        self.S, self.tilt = 14.5, 0.34
        self.planets = [("earth", 1.0, 365.25, 9, 0.4), ("jupiter", 5.2, 4333.0, 14, 1.2), ("saturn", 9.5, 10759.0, 13, 2.0),
                        ("uranus", 19.2, 30687.0, 12, 3.5), ("neptune", 30.1, 60190.0, 14, 4.6)]
        self.days_per_sec = (60190 * 1.02) / max(dur, 1)

    def proj(self, x, y):
        return 960 + x * self.S * 2.0, 520 + y * self.S * 2.0 * self.tilt

    def frame(self, t, p):
        f = (space_bg(t, (1, 0)) * 0.7).astype(np.uint8)
        ov = np.zeros_like(f)
        th = np.linspace(0, TAU, 500)
        for name, a, per, r, ph in self.planets:
            pts = np.array([self.proj(a * math.cos(q), a * math.sin(q)) for q in th], np.int32)
            cv2.polylines(ov, [pts], True, (255, 170, 90) if name == "neptune" else (170, 170, 170), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.5, 0)
        days = t * self.days_per_sec
        glow(f, 960, 520, 22, (110, 200, 255), 1.0)
        cv2.circle(f, (960, 520), 9, (225, 250, 255), -1, cv2.LINE_AA)
        self._pos = []
        for name, a, per, r, ph in self.planets:
            q = ph + TAU * days / per
            sx, sy = self.proj(a * math.cos(q), a * math.sin(q))
            col = {"earth": (235, 170, 90), "jupiter": (150, 190, 225), "saturn": (140, 200, 230),
                   "uranus": (225, 235, 160), "neptune": (255, 150, 70)}[name]
            glow(f, sx, sy, r * 1.6, col, 0.5)
            cv2.circle(f, (int(sx), int(sy)), r // 2 + 3, col, -1, cv2.LINE_AA)
            if name in ("earth", "uranus", "neptune"):
                self._pos.append((name.capitalize(), int(sx), int(sy + r + 22)))
        return f

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return f"{min(165.0, t * self.days_per_sec / 365.25):.0f} Earth years"


class NeptuneDiscovery:
    """Through Galle's telescope: a star chart with a predicted cross; a tiny blue disk sits right next to it."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(920)
        self.stars = [(r.uniform(560, 1360), r.uniform(140, 940), r.uniform(1, 3.5)) for _ in range(80)]

    def frame(self, t, p):
        cx, cy, R = 960, 540, 420
        img = np.zeros((H, W, 3), np.uint8)
        for x, y, s in self.stars:
            cv2.circle(img, (int(x), int(y)), int(s), (235, 235, 240), -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (0, 0), 1.1)
        nx, ny = 1000 + 25 * p, 500 + 6 * p
        disk = np.zeros_like(img)
        cv2.circle(disk, (int(nx), int(ny)), 8, (255, 190, 120), -1, cv2.LINE_AA)
        img = np.maximum(img, np.clip(cv2.GaussianBlur(disk, (0, 0), 2.5).astype(np.float32) * 1.6, 0, 255).astype(np.uint8))
        # predicted position (cross), fades in first
        k = ease(min(1, p * 3))
        px, py = 960, 530
        col = (int(90 * k), int(200 * k), int(255 * k))
        cv2.line(img, (px - 30, py), (px + 30, py), col, 2, cv2.LINE_AA)
        cv2.line(img, (px, py - 30), (px, py + 30), col, 2, cv2.LINE_AA)
        mask = np.zeros((H, W), np.uint8)
        cv2.circle(mask, (cx, cy), R, 255, -1, cv2.LINE_AA)
        f = np.where(mask[..., None] > 0, img, np.zeros_like(img))
        cv2.circle(f, (cx, cy), R, (60, 60, 70), 6, cv2.LINE_AA)
        if p > 0.45:
            q = ease(min(1, (p - 0.45) / 0.3))
            cv2.circle(f, (int(nx), int(ny)), int(36 + 20 * (1 - q)), (int(120 * q), int(230 * q), int(120 * q)), 2, cv2.LINE_AA)
        return f

    def labels(self, t):
        return [("+ = predicted position", 1600, 540)]

    def hud(self, t, p):
        return "Telescope view (artist's view)"


class NeptuneWinds:
    """Flat band map of Neptune with wind arrows: backwards (westward) at the equator, eastward at higher latitudes."""

    def __init__(self, dur, **_):
        self.tex = cv2.resize(nep_tex(), (W, H))

    def frame(self, t, p):
        sh = int(t * 30) % W
        f = np.roll(self.tex, -sh, axis=1).copy()
        f = (f.astype(np.float32) * 0.8).astype(np.uint8)
        for lat_y, direction, speed in ((540, -1, 1.0), (430, -1, 0.6), (650, -1, 0.6), (250, 1, 0.5), (830, 1, 0.5)):
            L = int(240 * speed)
            for k in range(4):
                x = (k * 520 + direction * t * 120 * speed) % (W + 400) - 200
                _arrow(f, (x, lat_y), (x + direction * L, lat_y), (255, 255, 255), 5)
        return f

    def labels(self, t):
        return [("EQUATOR: winds blow backwards (westward)", 960, 600)]

    def hud(self, t, p):
        return "Wind map (artist's view)"


class NeptuneDarkSpot:
    """Zooming toward the Great Dark Spot as the planet turns, with an Earth-sized outline."""

    def __init__(self, dur, **_):
        self.n = Neptune(420, incl=0.1, rings=False, light=(-0.3, 0.2, 0.93))

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        self.n.draw(f, 960, 420, 0.36 + 0.003 * t, t=t)
        return camera(f, 1.0 + 0.25 * ease(p), 0, -60 * ease(p))

    def hud(self, t, p):
        return "Great Dark Spot, 1989 (artist's view)"


class NeptuneInterior:
    LAYERS = [(1.00, (110, 160, 230), "Hydrogen, helium, methane"), (0.85, (40, 70, 150), "Hot, dense icy fluid"),
              (0.28, (120, 90, 70), "Rocky core (about Earth's mass)")]

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy, R = 720, 520, 380
        ov = f.copy()
        for fr, col, _ in self.LAYERS:
            cv2.circle(ov, (cx, cy), int(R * fr), col[::-1], -1, cv2.LINE_AA)
        heat = np.zeros_like(f, np.float32)
        pulse = 0.5 + 0.5 * math.sin(t * 1.1)
        cv2.circle(heat, (cx, cy), int(R * 0.35), (80, 140, 255), -1, cv2.LINE_AA)
        heat = cv2.GaussianBlur(heat, (0, 0), 50)
        ov = np.clip(ov.astype(np.float32) * 0.9 + heat * (0.35 + 0.25 * pulse), 0, 255).astype(np.uint8)
        return camera(ov, 1.0 + 0.04 * p)

    def labels(self, t):
        return [(n, 1500, y) for (_, _, n), y in zip(self.LAYERS, [300, 520, 740])]


class NeptuneDiamondRain:
    def __init__(self, dur, **_):
        r = np.random.default_rng(940)
        self.d = [(r.uniform(0, W), r.uniform(0, H), r.uniform(4, 13), r.uniform(15, 45), r.uniform(0, TAU)) for _ in range(150)]
        g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        top, bot = np.array([110, 40, 15], np.float32), np.array([45, 12, 5], np.float32)
        self.bg = np.broadcast_to(top * (1 - g) + bot * g, (H, W, 3)).astype(np.uint8).copy()

    def frame(self, t, p):
        f = self.bg.copy()
        ov = np.zeros_like(f)
        for x, y0, s, sp, ph in self.d:
            y = (y0 + t * sp) % (H + 40) - 20
            xx = x + 12 * math.sin(t * 0.4 + ph)
            pts = np.array([(xx, y - s * 1.3), (xx + s, y), (xx, y + s * 1.3), (xx - s, y)], np.int32)
            tw = 0.6 + 0.4 * math.sin(t * 3 + ph)
            cv2.fillConvexPoly(ov, pts, (int(255 * tw), int(245 * tw), int(225 * tw)), cv2.LINE_AA)
        f = cv2.add(f, cv2.GaussianBlur(ov, (0, 0), 3))
        f = cv2.add(f, ov)
        return camera(f, 1.02 + 0.03 * p)

    def hud(self, t, p):
        return "Diamond rain? (artist's idea)"


class NeptuneRings:
    def __init__(self, dur, **_):
        self.n = Neptune(220, incl=0.55, roll=0.15, light=(-0.3, 0.2, 0.93), ring_k=2.6)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.n.draw(f, 960, 540, t * 0.01, scale=1.0 + 0.2 * ease(p), t=t * 3)
        return camera(f, 1.0 + 0.06 * p, -30 * p, 0)

    def hud(self, t, p):
        return "Rings and the Adams ring arcs (brightened)"


class NeptuneMoons:
    """Inner moons circle one way; Triton circles the other way on a tilted orbit."""

    def __init__(self, dur, **_):
        self.n = Neptune(90, incl=0.6, roll=0.1, ring_k=1.2)
        self.tr = Sphere(30, light=(-0.4, 0.3, 0.86), atm_k=0.0, halo=0.02)
        self.dur = dur

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy = 960, 520
        ov = np.zeros_like(f)
        inner = [(210, 3.0), (270, 4.4)]
        for a, _ in inner:
            cv2.ellipse(ov, (cx, cy), (a, int(a * 0.55)), 5, 0, 360, (150, 150, 160), 1, cv2.LINE_AA)
        cv2.ellipse(ov, (cx, cy), (470, int(470 * 0.35)), -18, 0, 360, (120, 200, 255), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.5, 0)
        self.n.draw(f, cx, cy, t * 0.02, t=t)
        self._pos = []
        for (a, per), name in zip(inner, ("Proteus", "Nereid")):
            q = TAU * t / per / 4 + a
            x0, y0 = a * math.cos(q), a * 0.55 * math.sin(q)
            ang = math.radians(5)
            x, y = cx + x0 * math.cos(ang) - y0 * math.sin(ang), cy + x0 * math.sin(ang) + y0 * math.cos(ang)
            cv2.circle(f, (int(x), int(y)), 6, (190, 190, 190), -1, cv2.LINE_AA)
            _arrow(f, (x, y), (x - 40 * math.sin(q), y + 22 * math.cos(q)), (190, 190, 190), 2)
        q = -TAU * t / 30.0 + 1.0     # backwards
        ang = math.radians(-18)
        x0, y0 = 470 * math.cos(q), 470 * 0.35 * math.sin(q)
        x, y = cx + x0 * math.cos(ang) - y0 * math.sin(ang), cy + x0 * math.sin(ang) + y0 * math.cos(ang)
        self.tr.composite(f, x, y, triton_tex(), t * 0.05)
        self._pos.append(("Triton", int(x), int(y + 62)))
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "Triton orbits backwards"


class TritonCloseup:
    def __init__(self, dur, **_):
        self.m = Sphere(330, light=(-0.5, 0.3, 0.81), tilt=0.2, incl=-0.35, atm_k=0.25, atm=(200, 210, 230), halo=0.03)
        self.n = Neptune(120, incl=0.3, ring_k=0.6)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.n.draw(f, 1600, 230, 0.4 + t * 0.01, t=t)
        self.m.composite(f, 820, 580, triton_tex(), 0.2 + t * 0.02)
        return camera(f, 1.0 + 0.05 * p)

    def hud(self, t, p):
        return "Triton (artist's view)"


class TritonGeysers:
    """On Triton's icy plain: dark plumes rise ~8 km, then drift sideways in the thin wind; Neptune in the sky."""

    def __init__(self, dur, **_):
        self.n = Neptune(150, incl=0.35, light=(-0.6, 0.2, 0.77), ring_k=0.8)
        tex = ramp(fbm(H, W, 1.8, 960, ax=1.0, ay=3.0), [(0, (170, 160, 160)), (1, (235, 220, 215))])
        self.ground = np.clip(tex, 0, 255).astype(np.uint8)[..., ::-1].copy()
        self.horizon = (760 + 25 * fbm(1, W, 2.0, 961)[0]).astype(np.float32)
        r = np.random.default_rng(962)
        self.parts = [(r.uniform(0, 1), r.uniform(-1, 1), r.uniform(3, 9)) for _ in range(260)]
        self.vents = [(560, 1.0), (1180, 0.7)]

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        self.n.draw(f, 1480, 220, 0.3 + t * 0.01, t=t)
        ys = np.arange(H, dtype=np.float32)[:, None]
        gnd = ys >= self.horizon[None, :]
        f = np.where(gnd[..., None], self.ground, f)
        ov = np.zeros((H, W), np.float32)
        for vx, k in self.vents:
            base = 780
            for u, s, sz in self.parts:
                q = (u + t * 0.08) % 1.0
                rise = 420 * k * math.sin(min(q / 0.7, 1) * math.pi / 2)
                drift = 700 * k * max(0.0, q - 0.25) ** 2
                x = vx + s * (12 + 110 * q) + drift
                y = base - rise
                cv2.circle(ov, (int(x), int(y)), int(sz + 6 * q), 0.5 * (1 - 0.6 * q), -1, cv2.LINE_AA)
        a = np.clip(cv2.GaussianBlur(ov, (0, 0), 14) * 1.3, 0, 0.85)[..., None]
        f = (f.astype(np.float32) * (1 - a) + np.array([175, 168, 172], np.float32) * a).astype(np.uint8)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Plumes on Triton (artist's view)"


class VoyagerNeptune:
    def __init__(self, dur, **_):
        self.n = Neptune(320, incl=0.3, light=(-0.4, 0.25, 0.88))

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.n.draw(f, 1200, 620, 0.2 + t * 0.01, t=t)
        draw_probe(f, -150 + 1300 * p, 200 + 120 * p, 0.8, t)
        return f

    def hud(self, t, p):
        return "Voyager 2, August 25, 1989"


class NeptuneFuture:
    """A concept orbiter swings past Neptune, with Triton in the distance."""

    def __init__(self, dur, **_):
        self.n = Neptune(320, incl=0.35, light=(-0.5, 0.3, 0.81))
        self.tr = Sphere(45, light=(-0.5, 0.3, 0.81), atm_k=0.0, halo=0.02)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.tr.composite(f, 380, 820, triton_tex(), t * 0.03)
        self.n.draw(f, 1250, 540, 0.4 + t * 0.01, t=t)
        draw_probe(f, 380 + 420 * ease(p), 260 + 60 * p, 0.6, t)
        return camera(f, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "Proposed Neptune orbiter (concept)"


TABLE = {
    "neptune_scale": NeptuneScale, "neptune_orbits": NeptuneOrbits, "neptune_discovery": NeptuneDiscovery,
    "neptune_winds": NeptuneWinds, "neptune_dark_spot": NeptuneDarkSpot, "neptune_interior": NeptuneInterior,
    "neptune_diamond_rain": NeptuneDiamondRain, "neptune_rings": NeptuneRings, "neptune_moons": NeptuneMoons,
    "triton_closeup": TritonCloseup, "triton_geysers": TritonGeysers, "voyager_neptune": VoyagerNeptune,
    "neptune_future": NeptuneFuture,
}
VARIANT = {"neptune_closeup": NeptuneCloseup}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual in VARIANT:
        return VARIANT[visual](dur, variant=min(occurrence, 4))
    return TABLE[visual](dur)
