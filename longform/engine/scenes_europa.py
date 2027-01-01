"""Scene library for the Europa long-form video. Every visual is generated in code (no downloaded footage or images).
Other visuals used by the script (jupiter_telescope, jupiter_moons, jupiter_magneto, europa_ocean) come from scenes_jupiter."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, space_bg, glow, smoothstep, fbm, ramp
from scenes import ease, camera, TAU
from scenes_jupiter import jup_tex, JUP_ATM

LIGHT = (-0.6, 0.3, 0.74)
EUR_ATM = (200, 225, 255)
_tex = {}


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def europa_tex():
    """Bright water ice with long reddish-brown cracks (often doubled, like ridges), a few mottled 'chaos' patches
    and a darker, redder trailing side. Layout is made up."""
    if "eur" in _tex:
        return _tex["eur"]
    th, tw = 1024, 2048
    a = fbm(th, tw, 2.0, 8101)
    b = fbm(th, tw, 1.5, 8102)
    u = np.linspace(0, 1, tw, dtype=np.float32)[None, :]
    trail = 0.5 + 0.5 * np.cos((u - 0.75) * TAU)          # darker hemisphere
    base = ramp(0.55 * a + 0.45 * b, [(0, (214, 206, 192)), (0.5, (236, 232, 222)), (1, (252, 251, 247))])
    tint = np.array([190, 150, 115], np.float32)
    k = (0.22 * trail ** 2)[..., None]
    img = base * (1 - k) + tint * k
    # chaos terrain: blotchy brown patches
    c = fbm(th, tw, 2.4, 8103)
    chaos = smoothstep(0.68, 0.76, c)[..., None]
    img = img * (1 - 0.45 * chaos) + np.array([165, 120, 88], np.float32) * 0.45 * chaos
    img = img.astype(np.float32).copy()
    r = np.random.default_rng(8104)
    for i in range(110):
        x0, y0 = r.uniform(0, tw), r.uniform(100, th - 100)
        ang = r.uniform(-0.5, 0.5) if r.random() < 0.65 else r.uniform(0, math.pi)
        L = r.uniform(250, 1100)
        bend = r.uniform(-0.35, 0.35)
        pts = []
        for s_ in np.linspace(0, 1, 50):
            q = ang + bend * s_
            pts.append((x0 + math.cos(q) * L * s_, y0 + math.sin(q) * L * s_ * 0.4))
        pts = np.array(pts, np.float32)
        col = (165 + r.uniform(-15, 15), 112 + r.uniform(-12, 12), 80)
        wdt = int(r.integers(1, 3))
        for off in (-tw, 0, tw):
            q = (pts + np.array([off, 0], np.float32)).astype(np.int32)
            cv2.polylines(img, [q], False, col, wdt + 1, cv2.LINE_AA)
            if wdt > 1:   # bright centre line of a double ridge
                cv2.polylines(img, [q], False, (236, 230, 220), 1, cv2.LINE_AA)
    pad = 16
    img = np.concatenate([img[:, -pad:], img, img[:, :pad]], 1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)[:, pad:-pad]
    return _store("eur", img)


def europa_sphere(R, incl=0.15, light=LIGHT):
    return Sphere(R, light=light, incl=incl, atm=EUR_ATM, atm_k=0.35, halo=0.05)


def jupiter_sphere(R, light=LIGHT):
    return Sphere(R, light=light, incl=0.1, atm=JUP_ATM, atm_k=0.5)


def _vgrad(top, bot, h=H, w=W):
    k = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    g = np.array(top, np.float32) * (1 - k) + np.array(bot, np.float32) * k
    return np.broadcast_to(g, (h, w, 3)).copy()


def draw_clipper(f, x, y, s, ang=0.0):
    """Simplified Europa Clipper: a tall body with a big dish and two very long solar-array wings (illustration)."""
    x, y = int(x), int(y)
    ca, sa = math.cos(ang), math.sin(ang)

    def P(px, py):
        return [int(x + (px * ca - py * sa) * s), int(y + (px * sa + py * ca) * s)]

    for side in (-1, 1):
        for seg in range(5):
            x0 = side * (50 + seg * 64)
            x1 = side * (50 + seg * 64 + 60)
            quad = np.array([P(x0, -26), P(x1, -26), P(x1, 26), P(x0, 26)], np.int32)
            cv2.fillPoly(f, [quad], (95, 50, 30), cv2.LINE_AA)
            cv2.polylines(f, [quad], True, (175, 150, 130), 1, cv2.LINE_AA)
        cv2.line(f, tuple(P(side * 30, 0)), tuple(P(side * 50, 0)), (200, 200, 200), 2, cv2.LINE_AA)
    body = np.array([P(-30, -60), P(30, -60), P(30, 60), P(-30, 60)], np.int32)
    cv2.fillPoly(f, [body], (170, 175, 180), cv2.LINE_AA)
    cv2.fillPoly(f, [np.array([P(-30, -60), P(0, -60), P(0, 60), P(-30, 60)], np.int32)], (205, 210, 215), cv2.LINE_AA)
    dish = P(0, -78)
    cv2.ellipse(f, tuple(dish), (int(58 * s), int(16 * s)), math.degrees(ang), 0, 360, (235, 235, 238), -1, cv2.LINE_AA)
    cv2.line(f, tuple(P(0, 60)), tuple(P(0, 100)), (190, 190, 190), 2, cv2.LINE_AA)


def _crack_sea(seed=8201):
    """Flat texture for low flights: ice plains cut by long parallel ridges and cracks."""
    sea = gfx.CloudSea(seed=seed)
    n = fbm(1024, 1024, 2.0, seed + 1)
    m = fbm(1024, 1024, 1.5, seed + 2)
    xs = np.linspace(0, 1, 1024, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, 1024, dtype=np.float32)[:, None]
    r1 = np.abs(np.sin((xs * 9 + 0.8 * n) * math.pi)) ** 0.15
    r2 = np.abs(np.sin((xs * 5 + ys * 3 + 0.6 * m) * math.pi)) ** 0.12
    crack = np.minimum(r1, r2)
    x = 0.55 * (0.6 * n + 0.4 * m) + 0.45
    tex = ramp(x, [(0, (190, 178, 160)), (0.6, (230, 224, 212)), (1, (250, 248, 244))])
    dark = (1 - crack)[..., None]
    tex = tex * (1 - 0.75 * dark) + np.array([120, 75, 50], np.float32) * 0.75 * dark
    sea.tex = tex[..., ::-1].astype(np.float32).copy()
    return sea


# ------------------------------------------------------------------ scenes
class EuropaGlobe:
    """Variants: 0 intro approach, 1 slow drift, 2 outro with Jupiter behind."""

    def __init__(self, dur, variant=0, **_):
        self.v = min(variant, 2)
        if self.v == 2:
            self.jup = jupiter_sphere(330)
            self.sph = europa_sphere(260)
        else:
            self.sph = europa_sphere(380)

    def frame(self, t, p):
        f = space_bg(t, (3, 1))
        if self.v == 0:
            sc = 0.3 + 0.7 * ease(min(1, p * 1.3))
            self.sph.composite(f, 960, 540, europa_tex(), 0.2 + t * 0.004, scale=sc)
            return camera(f, 1.0 + 0.03 * p)
        if self.v == 1:
            self.sph.composite(f, 960, 540, europa_tex(), 0.9 + t * 0.004)
            return camera(f, 1.0 + 0.06 * p, -20 * p, 0)
        self.jup.composite(f, 1480, 360, jup_tex(), 0.3 + t * 0.004)
        self.sph.composite(f, 720, 640, europa_tex(), 0.5 + t * 0.004)
        return camera(f, 1.1 - 0.1 * ease(p))


class EuropaScale:
    """Europa, our Moon and part of Earth, to scale."""

    def __init__(self, dur, **_):
        from scenes_moon import moon_sphere, moon_tex
        self.R = 200
        lt = (-0.5, 0.25, 0.83)
        self.eu = europa_sphere(self.R, light=lt)
        self.mr = int(self.R * 3474 / 3122)
        self.mo = moon_sphere(self.mr, light=lt)
        self.mtex = moon_tex()
        self.er = int(self.R * 12742 / 3122)
        self.ea = Sphere(self.er, light=lt, atm=(130, 180, 255), atm_k=1.2, halo=0.04)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.eu.composite(f, 280, 560, europa_tex(), 0.1 + t * 0.003)
        self.mo.composite(f, 800, 560, self.mtex, 0.2 + t * 0.003)
        self.ea.composite(f, 1300 + self.er, 560, gfx.texture("earth"), 0.2 + t * 0.003)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [("Europa", 280, 560 - self.R - 50), ("Moon", 800, 560 - self.mr - 50), ("Earth", 1600, 150)]


class EuropaFlyover:
    """Low flight over bright ice crossed by long dark ridges, under a black sky."""

    def __init__(self, dur, **_):
        self.sea = _crack_sea()

    def frame(self, t, p):
        img = self.sea.render(t, horizon=0.34, speed=6.0, sky_top=(4, 3, 3), sky_hor=(40, 32, 28))
        glow(img, 1560, 120, 90, (120, 170, 220), 0.35)
        return camera(img, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "Cracked ice surface (artist's view)"


class EuropaTides:
    """Europa on a slightly oval orbit: stretched more when close to Jupiter, less when far.
    Io and Ganymede dots show the 4:2:1 rhythm. Stretch is hugely exaggerated."""

    def __init__(self, dur, **_):
        self.j = jupiter_sphere(150)
        self.dur = max(dur, 1)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy = 760, 540
        e = 0.25
        a, b = 520, 300
        ov = np.zeros_like(f)
        cv2.ellipse(ov, (cx + int(a * e), cy), (a, b), 0, 0, 360, (150, 150, 160), 1, cv2.LINE_AA)
        cv2.ellipse(ov, (cx, cy), (260, 160), 0, 0, 360, (110, 110, 120), 1, cv2.LINE_AA)
        cv2.ellipse(ov, (cx, cy), (880, 480), 0, 0, 360, (110, 110, 120), 1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.5, 0)
        self.j.composite(f, cx, cy, jup_tex(), t * 0.02)
        orbits = 2.0 * p + 0.1          # Europa orbits twice across the scene
        q = orbits * TAU
        ex, ey = cx + int(a * e + a * math.cos(q)), cy + int(b * math.sin(q))
        dist = math.hypot(ex - cx, ey - cy)
        stretch = 1.0 + 0.55 * (1 - (dist - a * (1 - e)) / (2 * a * e))
        ang = math.degrees(math.atan2(ey - cy, ex - cx))
        R = 46
        cv2.ellipse(f, (ex, ey), (int(R * stretch), int(R / stretch ** 0.5)), ang, 0, 360, (225, 232, 240), -1, cv2.LINE_AA)
        cv2.ellipse(f, (ex, ey), (int(R * stretch), int(R / stretch ** 0.5)), ang, 0, 360, (140, 160, 190), 2, cv2.LINE_AA)
        qi, qg = q * 2 + 0.6, q / 2 + 2.0
        io = (cx + int(260 * math.cos(qi)), cy + int(160 * math.sin(qi)))
        ga = (cx + int(880 * math.cos(qg)), cy + int(480 * math.sin(qg)))
        cv2.circle(f, io, 16, (90, 200, 235), -1, cv2.LINE_AA)
        cv2.circle(f, ga, 24, (150, 165, 180), -1, cv2.LINE_AA)
        self._pos = [("Europa", ex, ey - 80), ("Io", io[0], io[1] - 45), ("Ganymede", ga[0], ga[1] - 55)]
        return f

    def labels(self, t):
        return getattr(self, "_pos", [])

    def hud(self, t, p):
        return "Tidal stretching (hugely exaggerated)"


class EuropaSurface:
    """Standing on the ice: blocky ridges, a black sky and a giant Jupiter low over the horizon."""

    def __init__(self, dur, **_):
        bw, bh = W + 240, H
        hy = int(bh * 0.58)
        img = space_bg(0, (0, 0))
        img = cv2.resize(img, (bw, bh)).astype(np.float32)
        Jr = 330
        j = jupiter_sphere(Jr, light=(-0.7, 0.35, 0.62))
        tmp = img.astype(np.uint8)
        j.composite(tmp, int(bw * 0.62), hy - 90, jup_tex(), 0.4)
        img = tmp.astype(np.float32)
        n = fbm(512, 1024, 2.0, 8301)
        gr = _vgrad((200, 205, 215), (150, 150, 160), bh - hy, bw)
        tex = cv2.resize(n, (bw, bh - hy))[..., None]
        gr = gr * (0.75 + 0.4 * tex)
        img[hy:] = gr
        img = np.clip(img, 0, 255).astype(np.uint8)
        r = np.random.default_rng(8302)
        # ridge line across the middle distance
        pts = [(x, hy - 6 - int(14 * abs(math.sin(x * 0.01)) + r.uniform(0, 8))) for x in range(0, bw + 20, 20)]
        poly = np.array(pts + [(bw, hy + 30), (0, hy + 30)], np.int32)
        cv2.fillPoly(img, [poly], (190, 190, 200), cv2.LINE_AA)
        for _ in range(60):
            yy = r.uniform(0, 1) ** 1.5
            y = hy + 20 + yy * (bh - hy - 20)
            s = 10 + yy * 110 * r.uniform(0.4, 1.0)
            x = r.uniform(0, bw)
            h = s * r.uniform(0.5, 1.1)
            blk = np.array([[x - s, y], [x - s * 0.6, y - h], [x + s * 0.5, y - h * 0.9], [x + s, y]], np.int32)
            cv2.fillPoly(img, [blk], (215, 220, 230), cv2.LINE_AA)
            side = np.array([[x + s * 0.5, y - h * 0.9], [x + s, y], [x + s * 0.1, y]], np.int32)
            cv2.fillPoly(img, [side], (140, 140, 155), cv2.LINE_AA)
            cv2.line(img, (int(x - s * 1.2), int(y + 2)), (int(x + s * 1.2), int(y + 2)), (120, 125, 135), 2, cv2.LINE_AA)
        self.bg = cv2.GaussianBlur(img, (0, 0), 0.7)

    def frame(self, t, p):
        ox = int(240 * p)
        return camera(self.bg[:, ox:ox + W].copy(), 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Europa's surface (artist's view)"


class EuropaPlume:
    """Europa's limb fills the bottom of the frame; a faint spray of water vapour rises and falls back."""

    def __init__(self, dur, **_):
        self.sph = europa_sphere(900, incl=-0.6, light=(-0.3, 0.6, 0.74))
        r = np.random.default_rng(8401)
        self.parts = [(r.normal(0, 0.18), r.uniform(0, 1), r.uniform(0.7, 1.2)) for _ in range(700)]

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy = 960, 1350
        self.sph.composite(f, cx, cy, europa_tex(), 0.2 + t * 0.002)
        ov = np.zeros_like(f)
        top = cy - 900
        for ang, ph, sp in self.parts:
            k = (ph + t * 0.08 * sp) % 1
            h = 4 * k * (1 - k) * 420 * sp
            x = cx + ang * 600 * k
            y = top - h
            c = int(200 * (1 - k * 0.6))
            cv2.circle(ov, (int(x), int(y)), 2, (c, c, int(c * 0.95)), -1, cv2.LINE_AA)
        ov = cv2.GaussianBlur(ov, (0, 0), 1.5)
        f = cv2.add(f, ov)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Possible water plume (illustration, not confirmed)"


class EuropaRadiation:
    """Charged particles from Jupiter rain onto Europa and split water ice; oxygen drifts up."""

    def __init__(self, dur, **_):
        self.sph = europa_sphere(330)
        r = np.random.default_rng(8501)
        self.rays = [(r.uniform(0, 1), r.uniform(-1, 1), r.uniform(0.6, 1.4)) for _ in range(160)]
        self.o2 = [(r.uniform(-1, 1), r.uniform(0, 1), r.uniform(0.5, 1.0)) for _ in range(60)]

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy, R = 1100, 560, 330
        glow(f, -200, 540, 500, (120, 180, 240), 0.5)
        self.sph.composite(f, cx, cy, europa_tex(), 0.3 + t * 0.004)
        ov = np.zeros_like(f)
        for ph, yy, sp in self.rays:
            k = (ph + t * 0.35 * sp) % 1
            y = cy + yy * R * 0.95
            xend = cx - math.sqrt(max(0.0, R * R - (yy * R * 0.95) ** 2))
            x = -100 + (xend + 100) * k
            cv2.line(ov, (int(x - 40), int(y)), (int(x), int(y)), (255, 200, 120), 2, cv2.LINE_AA)
            if k > 0.93:
                cv2.circle(ov, (int(xend), int(y)), 6, (255, 240, 200), -1, cv2.LINE_AA)
        for ang, ph, sp in self.o2:
            k = (ph + t * 0.06 * sp) % 1
            a = math.pi + ang * 1.2
            rr = R + 10 + 160 * k
            x, y = cx + rr * math.cos(a), cy + rr * math.sin(a)
            cv2.circle(ov, (int(x), int(y)), 4, (120, 200, 255), -1, cv2.LINE_AA)
        f = cv2.add(f, ov)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [("Charged particles", 420, 170), ("Oxygen", 700, 250)]

    def hud(self, t, p):
        return "Illustration"


class EuropaVents:
    """Dark seafloor with rocky chimneys giving off shimmering warm water (an idea, not an observation)."""

    def __init__(self, dur, **_):
        img = _vgrad((40, 18, 6), (8, 4, 2))
        r = np.random.default_rng(8601)
        gy = 820
        n = fbm(256, 1024, 2.0, 8602)
        ground = _vgrad((45, 50, 55), (20, 22, 25), H - gy, W) * (0.7 + 0.5 * cv2.resize(n, (W, H - gy))[..., None])
        img[gy:] = ground
        img = np.clip(img, 0, 255).astype(np.uint8)
        self.stacks = []
        for x, h in [(520, 360), (760, 240), (1350, 420), (1600, 200)]:
            pts = [(x - 70, gy + 10), (x - 30, gy - h), (x + 30, gy - h), (x + 70, gy + 10)]
            cv2.fillPoly(img, [np.array(pts, np.int32)], (50, 55, 62), cv2.LINE_AA)
            cv2.fillPoly(img, [np.array([(x, gy + 10), (x + 30, gy - h), (x + 70, gy + 10)], np.int32)], (32, 36, 42), cv2.LINE_AA)
            self.stacks.append((x, gy - h))
        self.bg = img
        self.parts = [(r.uniform(0, 1), r.normal(0, 1), r.uniform(0.6, 1.3), int(r.integers(0, 4))) for _ in range(500)]
        self.snow = [(r.uniform(0, W), r.uniform(0, H), r.uniform(0.3, 1)) for _ in range(200)]

    def frame(self, t, p):
        f = self.bg.copy()
        ov = np.zeros_like(f)
        for ph, dx, sp, si in self.parts:
            x0, y0 = self.stacks[si]
            k = (ph + t * 0.12 * sp) % 1
            x = x0 + dx * (10 + 90 * k) + 20 * math.sin(t + ph * 9)
            y = y0 - k * 420
            c = int(140 * (1 - k))
            cv2.circle(ov, (int(x), int(y)), int(3 + 6 * k), (c, c, c), -1, cv2.LINE_AA)
        for x, y, z in self.snow:
            yy = (y + t * 12 * z) % H
            cv2.circle(ov, (int(x), int(yy)), 1, (150, 170, 180), -1, cv2.LINE_AA)
        ov = cv2.GaussianBlur(ov, (0, 0), 2.0)
        f = cv2.add(f, ov)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Seafloor vents: an idea scientists are testing (illustration)"


class EuropaGalileoEnd:
    """A spacecraft falls toward Jupiter and vanishes, keeping Europa safe."""

    def __init__(self, dur, **_):
        self.j = jupiter_sphere(520)
        self.e = europa_sphere(70)

    def frame(self, t, p):
        from scenes import draw_probe
        f = space_bg(t, (1, 0))
        self.j.composite(f, 1380, 680, jup_tex(), 0.5 + t * 0.004)
        self.e.composite(f, 330, 230, europa_tex(), 0.4 + t * 0.004)
        k = ease(min(1, p / 0.8))
        x, y = 300 + 880 * k, 760 - 180 * k
        if p < 0.8:
            draw_probe(f, x, y, 0.45 * (1 - 0.6 * k), t)
        else:
            glow(f, 1180, 580, 40 + 200 * (p - 0.8), (200, 230, 255), max(0.0, 1 - (p - 0.8) * 5))
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [("Europa", 330, 120)]

    def hud(self, t, p):
        return "Galileo's final plunge, 2003 (illustration)"


class EuropaJourney:
    """Europa Clipper's path: Earth, a swing past Mars, back past Earth, then out to Jupiter (not to scale)."""

    def __init__(self, dur, **_):
        self.rad = {"Earth": 170, "Mars": 260, "Jupiter": 470}

    def frame(self, t, p):
        f = space_bg(t, (0.5, 0))
        cx, cy = 760, 540
        glow(f, cx, cy, 60, (120, 210, 255), 1.0)
        cv2.circle(f, (cx, cy), 26, (170, 235, 255), -1, cv2.LINE_AA)
        ov = np.zeros_like(f)
        for r in self.rad.values():
            cv2.ellipse(ov, (cx, cy), (r, int(r * 0.9)), 0, 0, 360, (140, 140, 150), 1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.6, 0)

        def pos(name, ang):
            r = self.rad[name]
            return (cx + r * math.cos(ang), cy + r * 0.9 * math.sin(ang))

        # waypoints: launch (Earth) -> Mars flyby -> Earth flyby -> Jupiter
        wp = [pos("Earth", 2.6), pos("Mars", 0.9), pos("Earth", -1.2), pos("Jupiter", -0.3)]
        path = []
        for i in range(3):
            (x0, y0), (x1, y1) = wp[i], wp[i + 1]
            dx, dy = x1 - x0, y1 - y0
            L = math.hypot(dx, dy) or 1
            nx, ny = -dy / L, dx / L
            mx, my = (x0 + x1) / 2 - cx, (y0 + y1) / 2 - cy
            sgn = 1 if nx * mx + ny * my > 0 else -1      # bow away from the Sun
            for s in np.linspace(0, 1, 60):
                bulge = 110 * math.sin(s * math.pi) * sgn
                path.append((x0 + dx * s + nx * bulge, y0 + dy * s + ny * bulge))
        n = int(len(path) * ease(min(1, p / 0.9)))
        if n > 1:
            cv2.polylines(f, [np.array(path[:n], np.int32)], False, (120, 220, 255), 3, cv2.LINE_AA)
            x, y = path[n - 1]
            cv2.circle(f, (int(x), int(y)), 9, (255, 255, 255), -1, cv2.LINE_AA)
        cols = {"Earth": (230, 160, 60), "Mars": (60, 90, 210), "Jupiter": (120, 180, 220)}
        self._lab = []
        for name, (x, y) in zip(["Earth", "Mars", "Earth", "Jupiter"], wp):
            cv2.circle(f, (int(x), int(y)), 14 if name != "Jupiter" else 30, cols[name], -1, cv2.LINE_AA)
        for name, (x, y), when in zip(["Launch", "Mars", "Earth", "Jupiter"], wp, ["Oct 2024", "Mar 2025", "Dec 2026", "2030"]):
            dx, dy = x - cx, y - cy
            L = math.hypot(dx, dy) or 1
            self._lab.append((f"{name}  {when}", int(x + dx / L * 110), int(y + dy / L * 70)))
        return f

    def labels(self, t):
        return getattr(self, "_lab", [])

    def hud(self, t, p):
        return "Europa Clipper's route (not to scale)"


class EuropaClipper:
    """Europa Clipper swoops low over Europa with Jupiter in the background."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant
        self.j = jupiter_sphere(300)
        self.e = europa_sphere(420)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        self.j.composite(f, 1600, 230, jup_tex(), 0.4 + t * 0.004)
        self.e.composite(f, 760, 760, europa_tex(), 0.6 + t * 0.005)
        if self.v == 0:
            x, y = -250 + 2400 * p, 330 - 60 * math.sin(p * math.pi)
            draw_clipper(f, x, y, 0.75, ang=-0.08)
        else:
            x, y = 1300 - 200 * p, 560 + 20 * math.sin(t * 0.3)
            draw_clipper(f, x, y, 1.0 + 0.1 * p, ang=0.1)
        return camera(f, 1.0 + 0.03 * p)

    def hud(self, t, p):
        return "Europa Clipper (illustration)"


TABLE = {
    "europa_scale": EuropaScale, "europa_flyover": EuropaFlyover, "europa_tides": EuropaTides,
    "europa_surface": EuropaSurface, "europa_plume": EuropaPlume, "europa_radiation": EuropaRadiation,
    "europa_vents": EuropaVents, "europa_galileo_end": EuropaGalileoEnd, "europa_journey": EuropaJourney,
}
VARIANT = {"europa_globe": EuropaGlobe, "europa_clipper": EuropaClipper}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual in VARIANT:
        return VARIANT[visual](dur, variant=occurrence)
    return TABLE[visual](dur)
