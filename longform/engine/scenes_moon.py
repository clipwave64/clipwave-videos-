"""Scene library for the Moon long-form video. Every visual is generated in code (no downloaded footage or images)."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, texture, space_bg, glow, smoothstep, fbm, ramp
from scenes import ease, camera, TAU, draw_probe

SUN_BGR = (150, 225, 255)
EARTH_ATM = (150, 200, 255)
_tex = {}
NEAR = 0.5     # lon_off that shows the near side (maria) facing us
FAR = 0.0      # lon_off that shows the far side


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def _craters(img, rng, n, rmax, lo=0.0, hi=1.0, k_floor=0.86, rays=False):
    th, tw = img.shape[:2]
    for _ in range(n):
        rad = int(min(rmax, rng.pareto(2.2) * 3 + 2))
        x0 = int(rng.uniform(lo, hi) * tw)
        y0 = int(rng.uniform(rad + 20, th - rad - 20))
        bc = img[y0, x0 % tw].copy()
        sx = max(1, int(rad / max(0.25, math.cos((y0 / th - 0.5) * math.pi))))   # widen toward the poles (equirect)
        cv2.ellipse(img, (x0, y0), (sx, rad), 0, 0, 360, tuple(float(c) * k_floor for c in bc), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x0, y0), (sx, rad), 0, 190, 350, tuple(min(255.0, float(c) * 1.22) for c in bc), max(1, rad // 5), cv2.LINE_AA)
        cv2.ellipse(img, (x0, y0), (sx, rad), 0, 10, 170, tuple(float(c) * 0.7 for c in bc), max(1, rad // 6), cv2.LINE_AA)


def moon_tex(maria=True):
    """Equirectangular Moon map (BGR). Near side centred on u=0.5 (dark lava plains), far side on u=0 (craters)."""
    key = "moon" if maria else "moon_nomaria"
    if key in _tex:
        return _tex[key]
    th, tw = 1024, 2048
    a = fbm(th, tw, 2.0, 3101)
    b = fbm(th, tw, 1.4, 3102)
    img = ramp(0.65 * a + 0.35 * b, [(0, (118, 116, 112)), (0.5, (158, 155, 150)), (1, (196, 193, 188))]).astype(np.float32)
    rng = np.random.default_rng(3103)
    _craters(img, rng, 900, 26)
    _craters(img, rng, 500, 14, 0.85, 1.15)          # extra-cratered far side (wraps around u=0)
    _craters(img, rng, 350, 14, -0.15, 0.15)
    if maria:
        ys, xs = np.mgrid[0:th, 0:tw].astype(np.float32)
        U, V = xs / tw, ys / th
        warp = fbm(th, tw, 2.2, 3104) - 0.5
        m = np.zeros((th, tw), np.float32)
        # original arrangement of overlapping basins on the near side
        for cu, cv_, ru, rv in ((0.43, 0.36, 0.07, 0.10), (0.50, 0.40, 0.05, 0.07), (0.56, 0.38, 0.045, 0.08),
                                (0.60, 0.47, 0.045, 0.06), (0.40, 0.50, 0.09, 0.12), (0.47, 0.55, 0.04, 0.06),
                                (0.55, 0.57, 0.035, 0.05), (0.36, 0.42, 0.05, 0.09), (0.64, 0.40, 0.025, 0.04)):
            d = ((U - cu) / ru) ** 2 + ((V - cv_) / rv) ** 2
            m = np.maximum(m, smoothstep(1.15, 0.75, d + warp * 0.9))
        m = cv2.GaussianBlur(m, (0, 0), 2.0)
        far_spot = smoothstep(1.0, 0.6, ((U - 0.04) / 0.03) ** 2 + ((V - 0.38) / 0.05) ** 2 + warp * 0.6)
        m = np.maximum(m, far_spot * 0.9)
        sea = ramp(fbm(th, tw, 1.8, 3105), [(0, (62, 62, 64)), (1, (92, 91, 90))])
        img = img * (1 - m[..., None]) + sea * m[..., None]
        _craters(img, np.random.default_rng(3106), 120, 6, 0.32, 0.68, k_floor=0.9)
        # a bright young rayed crater in the southern highlands
        cx, cy, rr = int(0.47 * tw), int(0.74 * th), 10
        ray = np.zeros((th, tw), np.float32)
        r2 = np.random.default_rng(3107)
        for q in r2.uniform(0, TAU, 26):
            L = r2.uniform(40, 170)
            cv2.line(ray, (cx, cy), (int(cx + L * math.cos(q) * 1.4), int(cy + L * math.sin(q))), 1.0, int(r2.uniform(2, 4)), cv2.LINE_AA)
        ray = cv2.GaussianBlur(ray, (0, 0), 4) * 0.3
        img = img * (1 - ray[..., None]) + 225 * ray[..., None]
        cv2.circle(img, (cx, cy), rr, (215, 214, 210), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), rr // 2, (120, 118, 115), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return _store(key, img)


def moon_sphere(R, light=(-0.55, 0.25, 0.8), incl=0.08):
    return Sphere(R, light=light, incl=incl, atm_k=0.0, halo=0.015, ambient=0.01, terminator=0.05)


def earth_sphere(R, light=(-0.55, 0.25, 0.8)):
    return Sphere(R, light=light, incl=0.4, atm=EARTH_ATM, atm_k=0.9, halo=0.12)


def dim_bg(t, k=0.7):
    return (space_bg(t, (1, 0)) * k).astype(np.uint8)


# ---------------------------------------------------------------- terrain
_terr = {}


def moon_terrain():
    if "t" in _terr:
        return _terr["t"]
    tr = gfx.Terrain(seed=3201, kind="hills")
    s = tr.size
    tr.h = tr.h * 0.45
    ys, xs = np.mgrid[0:s, 0:s].astype(np.float32)
    rng = np.random.default_rng(3202)
    for _ in range(70):
        x0, y0, rad = rng.uniform(0, s), rng.uniform(0, s), min(120, rng.pareto(2.0) * 10 + 6)
        dx = (xs - x0 + s / 2) % s - s / 2
        dy = (ys - y0 + s / 2) % s - s / 2
        d = np.sqrt(dx * dx + dy * dy) / rad
        bowl = -np.clip(1 - d * d, 0, 1) * rad * 0.22
        rim = np.exp(-((d - 1) / 0.18) ** 2) * rad * 0.12
        tr.h += bowl + rim
    gy, gx = np.gradient(tr.h)
    n = np.dstack([-gx, -gy, np.ones_like(gx) * 1.2]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    sun = np.array([0.6, -0.2, 0.6]); sun /= np.linalg.norm(sun)
    lam = np.clip((n * sun).sum(2), 0, 1)
    tone = fbm(s, s, 1.6, 3203)
    col = ramp(tone, [(0, (95, 94, 92)), (1, (165, 163, 160))])
    col *= (0.4 + 0.75 * lam)[..., None]
    tr.col = np.clip(col, 0, 255).astype(np.float32)[..., ::-1].copy()
    _terr["t"] = tr
    return tr


BLACK = (0, 0, 0)


def lunar_view(t, camx, camy, yaw, alt=4.0, pitch=-0.06, earth=(0.72, 0.17, 46)):
    img = moon_terrain().render(camx, camy, yaw, cam_alt=alt, pitch=pitch, fog_col=(20, 20, 22), fog_dist=2600,
                                sky_top=BLACK, sky_hor=BLACK)
    if earth:
        ex, ey, er = earth
        sky = (img.astype(np.int32).sum(2) < 4).astype(np.float32)
        lay = np.zeros_like(img)
        earth_sphere(er, light=(0.6, 0.2, 0.77)).composite(lay, ex * W, ey * H, texture("earth"), 0.3 + t * 0.003)
        img = np.clip(img.astype(np.float32) + lay.astype(np.float32) * sky[..., None], 0, 255).astype(np.uint8)
    return img


# ---------------------------------------------------------------- scenes
class MoonCloseup:
    """Variants: 0 intro approach, 1 side drift, 2 outro pull-back with Earth."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant % 3
        self.s = moon_sphere(410 if self.v != 1 else 450, light=(-0.6, 0.25, 0.76) if self.v != 1 else (0.75, 0.2, 0.63))
        self.e = earth_sphere(120, light=(-0.6, 0.25, 0.76))

    def frame(self, t, p):
        f = space_bg(t, (4, 1.5))
        if self.v == 0:
            sc = 0.3 + 0.7 * ease(min(1, p * 1.2))
            self.s.composite(f, 1060, 560, moon_tex(), NEAR + 0.06 - t * 0.0015, scale=sc)
            return camera(f, 1 + 0.03 * p)
        if self.v == 1:
            self.s.composite(f, 820, 560, moon_tex(), NEAR - 0.05 + t * 0.002)
            return camera(f, 1.0 + 0.08 * p, -30 * p, 0)
        self.e.composite(f, 1640, 250, texture("earth"), 0.2 + t * 0.01)
        self.s.composite(f, 820, 600, moon_tex(), NEAR + 0.03 + t * 0.001)
        return camera(f, 1.12 - 0.12 * ease(p))


class MoonImpact:
    """A Mars-sized body hits the young molten Earth; debris forms a ring that gathers into the Moon."""

    def __init__(self, dur, **_):
        self.earth = Sphere(260, light=(-0.6, 0.3, 0.75), atm=(255, 140, 60), atm_k=0.8)
        self.theia = Sphere(130, light=(0.3, 0.3, 0.9), atm=(255, 160, 90), atm_k=0.3, halo=0.03)
        self.moon = moon_sphere(46, light=(-0.7, 0.2, 0.68))
        r = np.random.default_rng(3301)
        self.n = 420
        self.ang = r.normal(-2.3, 0.5, self.n)
        self.spd = r.uniform(120, 520, self.n)
        self.orb = r.uniform(0, TAU, self.n)
        self.rad = r.normal(520, 40, self.n)
        self.sz = r.uniform(1.5, 4.5, self.n)
        self.hit = 0.25

    def frame(self, t, p):
        f = space_bg(t, (2, 1))
        cx, cy = 1000, 560
        hx, hy = cx - 260 * 0.75, cy - 260 * 0.6
        self.earth.composite(f, cx, cy, texture("molten"), 0.05 * t)
        if p < self.hit:
            q = ease(p / self.hit)
            x = -200 + (hx - 60 + 200) * q
            y = -160 + (hy - 40 + 160) * q
            self.theia.composite(f, x, y, texture("rock_small"), t * 0.05)
            self.lab = [("Theia (artist's idea)", int(x), int(y + 170))] if x > 120 else []
            return camera(f, 1.0 + 0.03 * p)
        self.lab = []
        dt = (p - self.hit) / (1 - self.hit)          # 0..1 after impact
        k = math.exp(-dt * 8)
        glow(f, hx, hy, 200 + 300 * dt, (180, 230, 255), 2.0 * k)
        glow(f, hx, hy, 90, (40, 120, 255), 0.8 * math.exp(-dt * 3))
        ov = np.zeros_like(f)
        m = smoothstep(0.1, 0.55, np.float32(dt)).item()        # morph from explosion to ring
        for a, s, o, rr, z in zip(self.ang, self.spd, self.orb, self.rad, self.sz):
            ex = hx + math.cos(a) * s * min(dt, 0.3) * 4
            ey = hy + math.sin(a) * s * min(dt, 0.3) * 4
            q = o + t * 0.25
            rx, ry = cx + rr * math.cos(q), cy + rr * 0.3 * math.sin(q)
            x, y = ex * (1 - m) + rx * m, ey * (1 - m) + ry * m
            cv2.circle(ov, (int(x), int(y)), int(z), (80, 170, 255), -1, cv2.LINE_AA)
        fade_ring = 1 - smoothstep(0.65, 0.95, np.float32(dt)).item()
        f = cv2.addWeighted(f, 1, ov, 0.9 * fade_ring + 0.1, 0)
        g = smoothstep(0.55, 0.9, np.float32(dt)).item()
        if g > 0:
            q = 0.4 + t * 0.25
            self.moon.composite(f, cx + 520 * math.cos(q), cy + 520 * 0.3 * math.sin(q), moon_tex(False), 0.2, scale=max(0.05, g))
        shake = 12 * math.exp(-dt * 30) * math.sin(t * 60)
        return camera(f, 1.0 + 0.04 * p, shake, shake * 0.6)

    def labels(self, t):
        return getattr(self, "lab", [])

    def hud(self, t, p):
        return "Giant impact (artist's view)"


class MoonScale:
    def __init__(self, dur, **_):
        self.e = earth_sphere(400, light=(-0.4, 0.3, 0.87))
        self.m = moon_sphere(109, light=(-0.4, 0.3, 0.87))

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        self.e.composite(f, 620, 540, texture("earth"), t * 0.01)
        self.m.composite(f, 1500, 540, moon_tex(), NEAR)
        k = smoothstep(0.35, 0.7, np.float32(p)).item()
        if k > 0:
            ov = np.zeros_like(f)
            for i in range(4):
                x = 620 - 400 + 100 + i * 200 * 0.92
                cv2.circle(ov, (int(x + 18), 540), 92, (255, 255, 255), 3, cv2.LINE_AA)
            f = cv2.addWeighted(f, 1, ov, 0.8 * k, 0)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [("Earth", 620, 100), ("Moon", 1500, 700)]

    def hud(self, t, p):
        return "To scale: about 4 Moons fit across Earth" if p > 0.35 else "Earth and Moon to scale"


class MoonDistance:
    """Earth on the left, the Moon on the right, and 30 Earths lined up in the gap (to scale)."""

    def __init__(self, dur, **_):
        self.r = 27                                       # Earth radius px; distance 384,400 km = 30.2 diameters
        self.e = earth_sphere(self.r, light=(-0.4, 0.3, 0.87))
        self.m = moon_sphere(max(4, int(self.r * 0.273)), light=(-0.4, 0.3, 0.87))

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        d = 2 * self.r
        x0 = (W - 31.2 * d) / 2 + self.r
        y = 560
        self.e.composite(f, x0, y, texture("earth"), t * 0.02)
        mx = x0 + 30.2 * d
        self.m.composite(f, mx, y, moon_tex(), NEAR)
        n = int(30 * smoothstep(0.15, 0.8, np.float32(p)).item())
        ov = np.zeros_like(f)
        for i in range(1, n + 1):
            cv2.circle(ov, (int(x0 + i * d), y), self.r - 2, (255, 200, 120), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.75, 0)
        self._n = n
        self._mx, self._x0 = mx, x0
        return f

    def labels(self, t):
        return [("Earth", int(self._x0), 640), ("Moon", int(self._mx), 640)]

    def hud(self, t, p):
        return f"Earths in the gap: {getattr(self, '_n', 0)}"


class MoonTidal:
    """Top view: the Moon orbits Earth; a marker shows the same face always points at Earth."""

    def __init__(self, dur, **_):
        self.dur = dur
        self.e = Sphere(90, light=(-0.9, 0.0, 0.45), incl=0.4, atm=EARTH_ATM, atm_k=0.8, halo=0.12)

    def frame(self, t, p):
        f = dim_bg(t)
        cx, cy, a = 960, 560, 400
        ov = np.zeros_like(f)
        cv2.ellipse(ov, (cx, cy), (a, int(a * 0.8)), 0, 0, 360, (160, 160, 170), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.6, 0)
        self.e.composite(f, cx, cy, texture("earth"), t * 0.15)
        days = 27.3 * 1.3 * p
        q = TAU * days / 27.3 + 0.5
        mx, my = cx + a * math.cos(q), cy + a * 0.8 * math.sin(q)
        R = 48
        cv2.circle(f, (int(mx), int(my)), R, (150, 152, 155), -1, cv2.LINE_AA)
        # sunlit half (Sun to the left)
        cv2.ellipse(f, (int(mx), int(my)), (R, R), 0, 90, 270, (205, 205, 208), -1, cv2.LINE_AA)
        ang = math.atan2(cy - my, cx - mx)
        px, py = mx + R * 0.7 * math.cos(ang), my + R * 0.7 * math.sin(ang)
        cv2.circle(f, (int(px), int(py)), 11, (60, 90, 255), -1, cv2.LINE_AA)
        cv2.line(f, (int(px), int(py)), (int(mx + (R + 30) * math.cos(ang)), int(my + (R + 30) * math.sin(ang))), (60, 90, 255), 3, cv2.LINE_AA)
        glow(f, 60, 560, 70, SUN_BGR, 0.5)
        self._days = days
        self._m = (mx, my)
        return f

    def labels(self, t):
        return [("Sunlight", 170, 470), ("Near side marker", int(self._m[0]), int(self._m[1] + 86))]

    def hud(self, t, p):
        return f"Day {self._days:.0f} (diagram, not to scale)"


class MoonFarside:
    def __init__(self, dur, **_):
        self.s = moon_sphere(430, light=(0.05, 0.25, 0.97))

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        q = ease(min(1, p / 0.6))
        self.s.composite(f, 960, 560, moon_tex(), NEAR - 0.5 * q)
        self._q = q
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "The far side, fully lit" if self._q > 0.95 else "Turning to the far side"


class MoonLuna3:
    def __init__(self, dur, **_):
        self.s = moon_sphere(300, light=(0.1, 0.2, 0.97))
        self.small = moon_sphere(70, light=(0.1, 0.2, 0.97))

    def frame(self, t, p):
        f = space_bg(t, (3, 0))
        self.s.composite(f, 620, 560, moon_tex(), FAR + 0.02)
        x = 1100 - 1500 * ease(min(1, p / 0.45)) if p < 0.45 else -400
        if p < 0.45:
            draw_probe(f, x, 300 + 60 * math.sin(t * 0.5), 0.55, t)
        k = smoothstep(0.35, 0.6, np.float32(p)).item()
        if k > 0:
            # strip of three film frames, revealed one by one
            for i in range(3):
                ki = smoothstep(0.35 + i * 0.12, 0.47 + i * 0.12, np.float32(p)).item()
                if ki <= 0:
                    continue
                fx, fy = 1180 + i * 240, 560
                cv2.rectangle(f, (fx - 105, fy - 140), (fx + 105, fy + 140), (25, 25, 28), -1)
                for hy in range(fy - 130, fy + 131, 26):
                    cv2.rectangle(f, (fx - 98, hy), (fx - 88, hy + 12), (200, 200, 200), -1)
                    cv2.rectangle(f, (fx + 88, hy), (fx + 98, hy + 12), (200, 200, 200), -1)
                lay = np.zeros((280, 170, 3), np.uint8)
                self.small.composite(lay, 85 + i * 8, 140, moon_tex(), FAR + 0.02 + i * 0.03)
                g = cv2.cvtColor(lay, cv2.COLOR_BGR2GRAY).astype(np.float32)
                noise = np.random.default_rng(i * 97 + int(t * 6)).normal(0, 22, g.shape)
                g = np.clip(cv2.GaussianBlur(g, (0, 0), 1.6) * 0.9 + noise + 12, 0, 255)
                sub = f[fy - 140:fy + 140, fx - 85:fx + 85].astype(np.float32)
                f[fy - 140:fy + 140, fx - 85:fx + 85] = (sub * (1 - ki) + np.repeat(g[..., None], 3, 2) * ki).astype(np.uint8)
        return f

    def hud(self, t, p):
        return "Luna 3 photographs the far side (artist's view)"


class MoonMaria:
    """Basins flood with dark lava: the map blends from bare highlands to the maria."""

    def __init__(self, dur, **_):
        self.s = moon_sphere(440, light=(-0.2, 0.2, 0.96))

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        mix = smoothstep(0.25, 0.75, np.float32(p)).item()
        self.s.composite(f, 960, 560, moon_tex(False), NEAR + 0.02 * math.sin(t * 0.05), tex2=moon_tex(True), mix=mix)
        self._m = mix
        return camera(f, 1.0 + 0.05 * p)

    def hud(self, t, p):
        return "Lava floods the basins (artist's view)" if 0.02 < self._m < 0.98 else ("Maria: plains of hardened lava" if self._m >= 0.98 else "Before the lava")


class MoonCraters:
    def __init__(self, dur, **_):
        r = np.random.default_rng(3401)
        self.ev = [(r.uniform(0.5, dur - 2), r.uniform(200, 1700), r.uniform(560, 780)) for _ in range(max(3, int(dur / 3)))]

    def frame(self, t, p):
        img = lunar_view(t, 300 + t * 1.0, 420, 0.4, alt=7, earth=(0.2, 0.18, 40))
        for t0, x, y in self.ev:
            dt = t - t0
            if -0.5 < dt < 0:
                q = 1 + dt / 0.5
                sx, sy = x + 500 * (1 - q), y - 600 * (1 - q)
                cv2.line(img, (int(sx), int(sy)), (int(sx + 60), int(sy - 70)), (220, 240, 255), 3, cv2.LINE_AA)
            elif 0 <= dt < 1.6:
                glow(img, x, y, 30 + 60 * dt, (200, 235, 255), 1.4 * math.exp(-dt * 3))
                rr = np.random.default_rng(int(t0 * 100))
                for _ in range(26):
                    a = rr.uniform(math.pi, TAU)
                    v = rr.uniform(60, 260)
                    px = x + math.cos(a) * v * dt
                    py = y + math.sin(a) * v * dt + 120 * dt * dt
                    cv2.circle(img, (int(px), int(py)), 2, (190, 190, 195), -1, cv2.LINE_AA)
        return img

    def hud(self, t, p):
        return "No air to stop space rocks (artist's view)"


class MoonSurface:
    def __init__(self, dur, variant=0, **_):
        self.v = variant % 3

    def frame(self, t, p):
        yaw = [0.3, 0.9, 5.7][self.v]
        return lunar_view(t, 100 + 300 * self.v + t * 0.5, 100 + t * 0.2, yaw + 0.04 * math.sin(t * 0.1))


class MoonQuake:
    def __init__(self, dur, **_):
        self.dur = dur
        r = np.random.default_rng(3501)
        self.sig = r.normal(0, 1, 4000)

    def amp(self, t):
        q = t / max(self.dur, 1)
        return 0.08 + 1.0 * math.exp(-((q - 0.35) / 0.12) ** 2) + 0.6 * math.exp(-((q - 0.75) / 0.08) ** 2)

    def frame(self, t, p):
        a = self.amp(t)
        img = lunar_view(t, 700 + t * 0.6, 300, 1.2, alt=5)
        sh = 10 * a
        img = camera(img, 1.03, sh * math.sin(t * 37), sh * 0.6 * math.cos(t * 29))
        # seismograph panel
        x0, y0, w, h = 120, 230, 760, 200
        ov = img.copy()
        cv2.rectangle(ov, (x0, y0), (x0 + w, y0 + h), (14, 14, 18), -1)
        img = cv2.addWeighted(img, 0.35, ov, 0.65, 0)
        pts = []
        for i in range(w):
            tt = t - (w - i) / 90.0
            if tt < 0:
                v = 0
            else:
                v = self.sig[int(tt * 90) % 4000] * self.amp(tt) * 38
            pts.append((x0 + i, int(y0 + h / 2 + max(-h / 2 + 6, min(h / 2 - 6, v)))))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (90, 220, 120), 2, cv2.LINE_AA)
        return img

    def labels(self, t):
        return [("Seismometer (illustration)", 500, 465)]


class MoonTides:
    """Top view: Earth's oceans pulled into two bulges, one toward the Moon and one opposite."""

    def __init__(self, dur, **_):
        self.e = Sphere(160, light=(-0.3, 0.2, 0.93), incl=0.4, atm=EARTH_ATM, atm_k=0.6, halo=0.05)
        self.m = moon_sphere(46, light=(-0.3, 0.2, 0.93))
        self.dur = dur

    def frame(self, t, p):
        f = dim_bg(t)
        cx, cy = 820, 560
        q = 0.3 + TAU * 0.25 * p
        mx, my = cx + 620 * math.cos(q), cy + 620 * 0.55 * math.sin(q)
        ang = math.degrees(math.atan2(my - cy, mx - cx))
        ov = f.copy()
        k = 0.9 + 0.1 * math.sin(t)
        cv2.ellipse(ov, (cx, cy), (int(225 * k), 172), ang, 0, 360, (210, 130, 40), -1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 0.45, ov, 0.55, 0)
        self.e.composite(f, cx, cy, texture("earth"), t * 0.08)
        self.m.composite(f, mx, my, moon_tex(), NEAR)
        cv2.line(f, (int(cx + 200 * math.cos(math.radians(ang))), int(cy + 200 * math.sin(math.radians(ang)))),
                 (int(mx - 70 * math.cos(math.radians(ang))), int(my - 70 * math.sin(math.radians(ang)))), (120, 200, 255), 2, cv2.LINE_AA)
        self._m = (mx, my)
        return f

    def labels(self, t):
        return [("Moon", int(self._m[0]), int(self._m[1] + 80)), ("Earth", 820, 800)]

    def hud(self, t, p):
        return "Tidal bulges (diagram, exaggerated)"


class MoonRecede:
    def __init__(self, dur, **_):
        self.e = earth_sphere(80, light=(-0.4, 0.3, 0.87))
        self.m = moon_sphere(24, light=(-0.4, 0.3, 0.87))

    def frame(self, t, p):
        f = dim_bg(t)
        ex, y = 260, 560
        q = ease(p)
        d = 320 + 1200 * q
        self.e.composite(f, ex, y, texture("earth"), t * (0.3 - 0.25 * q))
        mx = ex + d
        self.m.composite(f, mx, y, moon_tex(), NEAR)
        cv2.arrowedLine(f, (int(mx + 50), y), (int(mx + 140), y), (120, 200, 255), 3, cv2.LINE_AA, tipLength=0.3)
        self._mx = mx
        self._q = q
        return f

    def labels(self, t):
        return [("Earth", 260, 690), ("Moon", int(self._mx), 640)]

    def hud(self, t, p):
        return "Long ago: closer Moon, faster Earth" if self._q < 0.5 else "Today: about 3.8 cm farther each year"


def draw_lander(img, x, y, s):
    x, y = int(x), int(y)
    gold, dark, grey = (40, 160, 215), (40, 40, 45), (190, 192, 196)
    for side in (-1, 1):
        cv2.line(img, (x + side * int(40 * s), y - int(30 * s)), (x + side * int(95 * s), y + int(45 * s)), grey, max(2, int(5 * s)), cv2.LINE_AA)
        cv2.ellipse(img, (x + side * int(95 * s), y + int(48 * s)), (int(16 * s), int(5 * s)), 0, 0, 360, grey, -1, cv2.LINE_AA)
    base = np.array([[x - int(60 * s), y - int(70 * s)], [x + int(60 * s), y - int(70 * s)], [x + int(70 * s), y - int(20 * s)],
                     [x - int(70 * s), y - int(20 * s)]], np.int32)
    cv2.fillPoly(img, [base], gold, cv2.LINE_AA)
    cv2.polylines(img, [base], True, (90, 200, 240), 2, cv2.LINE_AA)
    top = np.array([[x - int(45 * s), y - int(70 * s)], [x + int(45 * s), y - int(70 * s)], [x + int(38 * s), y - int(140 * s)],
                    [x - int(10 * s), y - int(150 * s)], [x - int(48 * s), y - int(120 * s)]], np.int32)
    cv2.fillPoly(img, [top], grey, cv2.LINE_AA)
    cv2.polylines(img, [top], True, (120, 120, 125), 2, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[x - int(30 * s), y - int(110 * s)], [x - int(14 * s), y - int(110 * s)], [x - int(18 * s), y - int(96 * s)],
                                 [x - int(32 * s), y - int(98 * s)]], np.int32)], dark, cv2.LINE_AA)
    cv2.line(img, (x + int(20 * s), y - int(150 * s)), (x + int(28 * s), y - int(175 * s)), grey, 2, cv2.LINE_AA)


def draw_astronaut(img, x, y, s, t, phase=0.0):
    x, y = int(x), int(y)
    w = (245, 245, 245)
    sw = math.sin(t * 2.2 + phase)
    for side in (-1, 1):
        cv2.line(img, (x + side * int(8 * s), y - int(30 * s)), (x + side * int(10 * s) + int(side * sw * 10 * s), y), w, max(3, int(9 * s)), cv2.LINE_AA)
    cv2.rectangle(img, (x - int(16 * s), y - int(75 * s)), (x + int(16 * s), y - int(28 * s)), w, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x - int(24 * s), y - int(72 * s)), (x - int(14 * s), y - int(38 * s)), (210, 210, 212), -1, cv2.LINE_AA)
    for side in (-1, 1):
        cv2.line(img, (x + side * int(15 * s), y - int(68 * s)), (x + side * int(22 * s) - int(side * sw * 6 * s), y - int(40 * s)), w, max(3, int(7 * s)), cv2.LINE_AA)
    cv2.circle(img, (x + int(2 * s), y - int(88 * s)), int(15 * s), w, -1, cv2.LINE_AA)
    cv2.ellipse(img, (x + int(6 * s), y - int(88 * s)), (int(9 * s), int(8 * s)), 0, 0, 360, (40, 150, 210), -1, cv2.LINE_AA)


class MoonDescent:
    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        q = ease(p)
        img = lunar_view(t, 600, 600 + t * 0.5, 0.5, alt=60 - 55 * q, pitch=-0.18 + 0.12 * q, earth=None)
        x = 960 + 20 * math.sin(t * 0.6)
        y = 330 + 510 * q
        ov = img.copy()
        cv2.ellipse(ov, (int(x), 905), (int(60 + 80 * q), int(10 + 8 * q)), 0, 0, 360, (10, 10, 10), -1, cv2.LINE_AA)
        img = cv2.addWeighted(img, 1 - 0.5 * q, ov, 0.5 * q, 0)
        if p < 0.95:
            glow(img, x, y + 10, 30, (150, 200, 255), 0.5)
            rr = np.random.default_rng(int(t * 12))
            for _ in range(int(40 * q)):
                a = rr.uniform(0, TAU)
                cv2.circle(img, (int(x + math.cos(a) * rr.uniform(60, 260)), int(905 + math.sin(a) * rr.uniform(4, 30))), 2, (170, 170, 172), -1)
        draw_lander(img, x, y, 1.3)
        self._alt = int(2000 * (1 - q) ** 2)
        return img

    def hud(self, t, p):
        return f"Altitude {self._alt} m (artist's view)"


class MoonApollo:
    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        img = lunar_view(t, 820, 240, 2.4, alt=3.5, earth=(0.25, 0.16, 44))
        ov = img.copy()
        cv2.ellipse(ov, (1430, 840), (170, 22), 0, 0, 360, (10, 10, 10), -1, cv2.LINE_AA)
        img = cv2.addWeighted(img, 0.5, ov, 0.5, 0)
        draw_lander(img, 1400, 800, 1.9)
        # flag
        cv2.line(img, (760, 860), (760, 640), (200, 200, 205), 4, cv2.LINE_AA)
        cv2.rectangle(img, (760, 645), (900, 730), (235, 235, 240), -1, cv2.LINE_AA)
        cv2.rectangle(img, (760, 645), (820, 690), (150, 70, 40), -1, cv2.LINE_AA)
        for k in range(3):
            yy = 702 + k * 10
            cv2.line(img, (760, yy), (900, yy), (50, 50, 190), 4)
        draw_astronaut(img, 560 + 160 * p, 880, 2.0, t)
        draw_astronaut(img, 1080 - 60 * p, 850, 1.7, t, 1.5)
        return img

    def hud(self, t, p):
        return "Apollo landing site (artist's view)"


class MoonFootprints:
    """Top-down regolith with a trail of bootprints and rover tracks (slow pan)."""

    def __init__(self, dur, **_):
        s = 1400
        a = fbm(s, s * 2, 1.6, 3601)
        b = fbm(s, s * 2, 2.4, 3602)
        g = 105 + 60 * (0.6 * a + 0.4 * b)
        img = np.repeat(g[..., None], 3, 2).astype(np.float32)
        r = np.random.default_rng(3603)
        for _ in range(500):
            x, y, rr = int(r.uniform(0, s * 2)), int(r.uniform(0, s)), int(r.uniform(1, 5))
            cv2.circle(img, (x, y), rr, (float(g[y, x]) * 1.25,) * 3, -1, cv2.LINE_AA)
        # rover tracks
        for off in (-80, 80):
            pts = np.array([(x, int(300 + off + 60 * math.sin(x / 400))) for x in range(0, s * 2, 8)], np.int32)
            cv2.polylines(img, [pts], False, (80, 80, 80), 40, cv2.LINE_AA)
            for x in range(0, s * 2, 22):
                yy = int(300 + off + 60 * math.sin(x / 400))
                cv2.line(img, (x, yy - 18), (x + 6, yy + 18), (60, 60, 60), 4, cv2.LINE_AA)
        # bootprints
        for i, x in enumerate(range(80, s * 2, 130)):
            y = int(860 + (35 if i % 2 else -35) + 40 * math.sin(x / 500))
            cv2.ellipse(img, (x, y), (52, 22), -8, 0, 360, (72, 72, 72), -1, cv2.LINE_AA)
            for k in range(-40, 44, 11):
                cv2.line(img, (x + k, y - 18), (x + k, y + 18), (52, 52, 52), 4, cv2.LINE_AA)
        light = np.linspace(1.08, 0.9, s, dtype=np.float32)[:, None, None]
        self.img = np.clip(img * light, 0, 255).astype(np.uint8)

    def frame(self, t, p):
        x = int(80 + 900 * ease(p))
        crop = self.img[100:100 + 1080 * 1300 // 1080, x:x + 1920 * 1300 // 1080]
        return cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)

    def hud(self, t, p):
        return "Bootprints and rover tracks (artist's view)"


class MoonShadow:
    """Cross-section of a polar crater: low sunlight skims the rim, the floor stays in permanent shadow."""

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = dim_bg(t, 0.5)
        xs = np.arange(W)
        ground = 640 + 30 * np.sin(xs / 300.0)
        d = (xs - 1000) / 520.0
        crater = np.where(np.abs(d) < 1, 330 * (1 - d * d), 0) - 60 * np.exp(-((np.abs(d) - 1) / 0.12) ** 2)
        surf = (ground + crater).astype(np.int32)
        poly = np.vstack([np.stack([xs, surf], 1), [[W - 1, H], [0, H]]]).astype(np.int32)
        cv2.fillPoly(f, [poly], (120, 120, 124), cv2.LINE_AA)
        # sun on the horizon (left) and grazing rays
        glow(f, 40, 560, 70, SUN_BGR, 0.9)
        ov = np.zeros_like(f)
        for k in range(6):
            yy = 520 + k * 22
            cv2.line(ov, (60, yy), (1900, yy - 120 + k * 6), (120, 220, 255), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.35, 0)
        # shadowed floor
        floor = np.zeros(f.shape[:2], np.uint8)
        lo, hi = 480 + int(np.argmin(surf[480:1000])), 1000 + int(np.argmin(surf[1000:1520]))
        rim = int(max(surf[lo], surf[hi]))
        fpoly = np.vstack([np.stack([xs[lo:hi], surf[lo:hi]], 1)[::-1], [[lo, rim], [hi, rim]]]).astype(np.int32)
        fpoly = np.vstack([[[lo, rim]], np.stack([xs[lo:hi], surf[lo:hi]], 1), [[hi, rim]]]).astype(np.int32)
        cv2.fillPoly(floor, [fpoly], 1)
        dark = f.copy()
        dark[:] = (70, 36, 20)
        m = floor.astype(np.float32)[..., None]
        f = (f * (1 - m * 0.85) + dark * m * 0.85).astype(np.uint8)
        r = np.random.default_rng(3701)
        k = smoothstep(0.35, 0.65, np.float32(p)).item()
        for _ in range(70):
            x = int(r.uniform(700, 1300))
            y = int(surf[x] + r.uniform(4, 40))
            tw = 0.5 + 0.5 * math.sin(t * 3 + x)
            cv2.circle(f, (x, y), 2, (255, 240, 200), -1, cv2.LINE_AA)
            if tw > 0.8 and k > 0:
                glow(f, x, y, 5, (255, 230, 180), 0.6 * k)
        return f

    def labels(self, t):
        return [("Sunlight skims the rim", 520, 430), ("Permanent shadow", 1000, 760)]

    def hud(self, t, p):
        return "Polar crater (diagram)"


class MoonInterior:
    LAYERS = [(1.00, (185, 182, 176), "Crust"), (0.96, (150, 105, 80), "Rocky mantle"),
              (0.21, (230, 140, 60), "Liquid iron shell"), (0.14, (250, 210, 120), "Solid inner core")]

    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        cx, cy, R = 700, 540, 420
        for fr, col, name in self.LAYERS:
            cv2.circle(f, (cx, cy), int(R * fr), col[::-1], -1, cv2.LINE_AA)
        cv2.circle(f, (cx, cy), R, (250, 245, 240), 2, cv2.LINE_AA)
        for (fr, _, _), y in zip(self.LAYERS, [300, 480, 640, 780]):
            r = R * fr
            ex = cx + int(r * 0.7) if fr > 0.5 else cx + int(r * 0.8)
            cv2.line(f, (ex, cy if fr < 0.5 else int(cy - r * 0.7)), (1260, y), (230, 230, 230), 2, cv2.LINE_AA)
        return camera(f, 1.0 + 0.03 * p)

    def labels(self, t):
        return [(n, 1480, y) for (_, _, n), y in zip(self.LAYERS, [300, 480, 640, 780])]

    def hud(self, t, p):
        return "Inside the Moon (diagram, not to scale)"


def draw_orion(f, x, y, s, ang):
    ca, sa = math.cos(ang), math.sin(ang)

    def P(px, py):
        return (int(x + (px * ca - py * sa) * s), int(y + (px * sa + py * ca) * s))
    cone = np.array([P(-30, -22), P(-30, 22), P(-60, 10), P(-60, -10)], np.int32)
    cv2.fillPoly(f, [cone], (210, 210, 215), cv2.LINE_AA)
    cv2.rectangle(f, (0, 0), (0, 0), (0, 0, 0))
    body = np.array([P(-30, -20), P(30, -20), P(30, 20), P(-30, 20)], np.int32)
    cv2.fillPoly(f, [body], (225, 225, 230), cv2.LINE_AA)
    for side in (-1, 1):
        for k in (0.5, -0.5):
            px, py = P(10, side * 22)
            ex, ey = P(10 + k * 80, side * 95)
            cv2.line(f, (px, py), (ex, ey), (150, 90, 40), max(2, int(10 * s)), cv2.LINE_AA)


class MoonArtemis:
    """Free-return loop: Earth on the left, the path swings around the far side of the Moon (not to scale)."""

    def __init__(self, dur, **_):
        self.e = earth_sphere(110, light=(0.3, 0.3, 0.9))
        self.m = moon_sphere(80, light=(-0.3, 0.3, 0.9))
        pts = []
        for s in np.linspace(0, 1, 400):
            q = TAU * s
            # figure-eight-like free return: big lobe around the Moon
            x = 960 + 620 * math.sin(q) * (0.9 if math.sin(q) > 0 else 0.5) + 0 * q
            y = 540 + 190 * math.sin(2 * q)
            pts.append((x - 120 + 560, y))
        self.pts = pts

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        ex, ey = 420, 540
        mx, my = 1500, 540
        path = []
        for s in np.linspace(0, 1, 300):
            q = TAU * s
            if s < 0.5:
                # outbound: Earth -> around behind the Moon (upper arc out, lower arc back)
                pass
            x = ex + 125 + (mx + 150 - ex - 125) * 0.5 * (1 - math.cos(q))
            y = ey - 170 * math.sin(q) * (1 if s < 0.5 else 1)
            path.append((x, y))
        ov = np.zeros_like(f)
        cv2.polylines(ov, [np.array(path, np.int32)], False, (150, 150, 160), 2, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.6, 0)
        self.e.composite(f, ex, ey, texture("earth"), t * 0.02)
        k = min(0.999, ease(p * 1.05))
        i = int(k * (len(path) - 1))
        x, y = path[i]
        x2, y2 = path[min(len(path) - 1, i + 1)]
        behind = 0.42 < k < 0.58 and abs(x - mx) < 150
        if not behind:
            self.m.composite(f, mx, my, moon_tex(), NEAR)
        trail = np.array(path[:i + 1], np.int32)
        if len(trail) > 1:
            cv2.polylines(f, [trail], False, (120, 230, 255), 3, cv2.LINE_AA)
        draw_orion(f, x, y, 0.45, math.atan2(y2 - y, x2 - x))
        if behind:
            self.m.composite(f, mx, my, moon_tex(), NEAR)
        self._d = k * 10
        return f

    def labels(self, t):
        return [("Earth", 420, 700), ("Moon", 1500, 660)]

    def hud(self, t, p):
        return f"Artemis II path (diagram) · day {min(10, int(self._d) + 1)}"


TABLE = {
    "moon_impact": MoonImpact, "moon_scale": MoonScale, "moon_distance": MoonDistance, "moon_tidal": MoonTidal,
    "moon_farside": MoonFarside, "moon_luna3": MoonLuna3, "moon_maria": MoonMaria, "moon_craters": MoonCraters,
    "moon_quake": MoonQuake, "moon_tides": MoonTides, "moon_recede": MoonRecede, "moon_descent": MoonDescent,
    "moon_apollo": MoonApollo, "moon_footprints": MoonFootprints, "moon_shadow": MoonShadow,
    "moon_interior": MoonInterior, "moon_artemis": MoonArtemis,
}
VARIANT = {"moon_closeup": MoonCloseup, "moon_surface": MoonSurface}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual == "moon_closeup":
        return MoonCloseup(dur, variant=[0, 1, 2][min(occurrence, 2)])
    if visual in VARIANT:
        return VARIANT[visual](dur, variant=occurrence)
    return TABLE[visual](dur)
