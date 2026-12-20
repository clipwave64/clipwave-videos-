"""Scene library for the Sun long-form video. Every visual is generated in code (no downloaded footage or images)."""
import math
import numpy as np
import cv2
import gfx
from gfx import W, H, Sphere, texture, space_bg, smoothstep, fbm, ramp
from scenes import ease, camera, draw_probe, TAU


def glow(frame, cx, cy, radius, color, strength=1.0):
    """Additive radial glow computed only over the visible part of the frame (safe for huge radii)."""
    r = radius * 3
    x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
    x1, y1 = min(frame.shape[1], int(cx + r)), min(frame.shape[0], int(cy + r))
    if x1 <= x0 or y1 <= y0:
        return
    st = 2 if (x1 - x0) * (y1 - y0) > 400000 else 1
    ys, xs = np.mgrid[y0:y1:st, x0:x1:st].astype(np.float32)
    d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) / radius
    g = (np.exp(-d * d * 1.2) + 0.25 * np.exp(-d * 1.2)) * strength
    lay = g[..., None] * np.array(color, np.float32)
    if st > 1:
        lay = cv2.resize(lay, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    frame[y0:y1, x0:x1] = np.clip(frame[y0:y1, x0:x1].astype(np.float32) + lay, 0, 255).astype(np.uint8)


_tex = {}
SUN_PAL = [(0, (120, 30, 0)), (0.35, (200, 70, 5)), (0.6, (245, 140, 30)), (0.82, (255, 205, 90)), (1, (255, 245, 200))]


def _store(name, t):
    t = np.clip(t, 0, 255).astype(np.uint8)[..., ::-1].copy()
    _tex[name] = t
    return t


def sun_tex(k=0, spots=False):
    """Sun photosphere map (BGR): fine granulation + larger mottling; optional sunspot groups."""
    key = f"sun{k}{spots}"
    if key in _tex:
        return _tex[key]
    th, tw = 1024, 2048
    g = fbm(th, tw, 0.9, 1401 + k)           # fine granulation
    m = fbm(th, tw, 2.2, 1411 + k)           # large-scale mottling
    x = 0.55 * g + 0.45 * m
    x = (x - x.min()) / (x.max() - x.min())
    img = ramp(x, SUN_PAL).astype(np.float32)
    if spots:
        r = np.random.default_rng(1421)
        for _ in range(7):
            x0 = int(r.uniform(150, tw - 150)); y0 = int(th / 2 + r.choice([-1, 1]) * r.uniform(90, 230))
            for _ in range(int(r.integers(2, 5))):
                xx, yy = x0 + int(r.normal(0, 40)), y0 + int(r.normal(0, 14))
                rad = int(r.uniform(8, 22))
                cv2.circle(img, (xx, yy), int(rad * 1.8), (150, 60, 10), -1, cv2.LINE_AA)   # penumbra
                cv2.circle(img, (xx, yy), rad, (40, 10, 0), -1, cv2.LINE_AA)               # umbra
        img = cv2.GaussianBlur(img, (0, 0), 1.6)
    return _store(key, img)


def sun_sphere(R):
    return Sphere(R, light=(0, 0, 1), incl=0.12, atm=(255, 170, 60), atm_k=0.9, halo=0.10, terminator=2.0, ambient=0.15)


def draw_sun(f, s, cx, cy, t, scale=1.0, spots=False, k=1.0):
    """Glowing animated Sun: two granulation maps cross-fade so the surface seems to boil."""
    mix = 0.5 + 0.5 * math.sin(t * 0.7)
    glow(f, cx, cy, s.R * 1.6 * scale, (20, 90, 255), 0.55 * k)
    s.composite(f, cx, cy, sun_tex(0, spots), t * 0.004, scale=scale, tex2=sun_tex(1, spots), mix=mix, shade_mul=1.25)
    glow(f, cx, cy, s.R * 1.05 * scale, (60, 170, 255), 0.25 * k)


def dot_sun(f, x, y, r, k=1.0):
    glow(f, x, y, r * 2.2, (30, 120, 255), 0.6 * k)
    glow(f, x, y, r * 1.1, (120, 215, 255), 0.9 * k)
    cv2.circle(f, (int(x), int(y)), int(r), (210, 245, 255), -1, cv2.LINE_AA)


def earth_dot(f, x, y, r):
    cv2.circle(f, (int(x), int(y)), int(r), (200, 120, 40), -1, cv2.LINE_AA)
    cv2.circle(f, (int(x - r * 0.3), int(y - r * 0.2)), max(1, int(r * 0.45)), (90, 170, 80), -1, cv2.LINE_AA)
    glow(f, x, y, r * 1.6, (255, 170, 90), 0.25)


def dark_bg(t, k=0.7):
    return (space_bg(t, (1, 0)) * k).astype(np.uint8)


# ------------------------------------------------------------------ scenes
class SunCloseup:
    """Variants: 0 intro approach, 1 drift with sunspots, 2 outro pull-back."""

    def __init__(self, dur, variant=0, **_):
        self.v = variant % 3
        self.s = sun_sphere(400 if self.v != 1 else 470)

    def frame(self, t, p):
        f = space_bg(t, (3, 1))
        if self.v == 0:
            draw_sun(f, self.s, 980, 540, t, scale=0.3 + 0.7 * ease(min(1, p * 1.3)))
            return camera(f, 1 + 0.03 * p)
        if self.v == 1:
            draw_sun(f, self.s, 900, 560, t, spots=True)
            return camera(f, 1.0 + 0.06 * p, -30 * p, 0)
        draw_sun(f, self.s, 960, 540, t)
        return camera(f, 1.12 - 0.12 * ease(p))


class SunFormation:
    """A dusty cloud collapses and flattens into a spinning disk; the centre ignites."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(1431)
        n = 2600
        self.rad = r.uniform(0.05, 1.0, n) ** 0.7
        self.ang = r.uniform(0, TAU, n)
        self.z = r.normal(0, 0.55, n)
        self.col = r.uniform(0.5, 1.0, n)

    def frame(self, t, p):
        f = dark_bg(t, 0.6)
        c = ease(min(1, p * 1.4))              # collapse progress
        rad = self.rad * (1.0 - 0.45 * c)
        ang = self.ang + t * (0.05 + 0.6 * c) / (rad + 0.15)
        z = self.z * (1 - 0.92 * c)
        S = 620
        xs = 960 + rad * np.cos(ang) * S
        ys = 540 + (rad * np.sin(ang) * 0.35 + z * 0.6) * S
        ov = np.zeros_like(f)
        for x, y, cc in zip(xs.astype(int), ys.astype(int), self.col):
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(ov, (x, y), 2, (int(90 * cc), int(140 * cc), int(200 * cc)), -1)
        ov = cv2.GaussianBlur(ov, (0, 0), 2.2)
        f = cv2.add(f, ov)
        ign = smoothstep(0.55, 0.9, p)
        glow(f, 960, 540, 60 + 120 * c, (40, 120, 255), 0.25 + 0.6 * c)
        if ign > 0:
            dot_sun(f, 960, 540, 30 * ign + 2, k=ign)
        return camera(f, 1.0 + 0.05 * p)


class SunScale:
    """Earth and Jupiter beside the limb of the Sun (radius ratio ~109 : 11 : 1)."""

    def __init__(self, dur, **_):
        self.s = sun_sphere(500)
        self.e = Sphere(14, light=(-1, 0.2, 0.6), atm=(130, 180, 255), atm_k=1.0)
        self.j = Sphere(150, light=(-1, 0.2, 0.6), atm_k=0.2)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        draw_sun(f, self.s, -900, 540, t, scale=3.0, k=0.6)
        self.j.composite(f, 1100, 560, texture("venus_clouds"), t * 0.01)
        self.e.composite(f, 1540, 560, texture("earth"), t * 0.02)
        return camera(f, 1.0 + 0.04 * p)

    def labels(self, t):
        return [("SUN", 330, 200), ("JUPITER", 1100, 360), ("EARTH", 1540, 610)]


class SunLightTravel:
    """A pulse of light crossing from the Sun to Earth with a running clock (8 min 20 s, sped up)."""

    def __init__(self, dur, **_):
        self.dur = dur
        self.s = sun_sphere(170)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        draw_sun(f, self.s, 230, 540, t)
        earth_dot(f, 1720, 540, 16)
        cv2.line(f, (420, 540), (1700, 540), (90, 90, 90), 1, cv2.LINE_AA)
        cyc = (t % 9.0) / 7.5
        q = min(1, cyc)
        x = 420 + q * 1280
        if cyc < 1:
            cv2.line(f, (int(max(420, x - 160)), 540), (int(x), 540), (180, 240, 255), 4, cv2.LINE_AA)
            glow(f, x, 540, 18, (140, 220, 255), 0.8)
        self._sec = q * 500
        return f

    def labels(self, t):
        return [("Earth", 1720, 600)]

    def hud(self, t, p):
        s = getattr(self, "_sec", 0)
        return f"Light travel time  {int(s // 60)}:{int(s % 60):02d}"


class SunFusion:
    """Four protons (red) merge step by step into a helium nucleus; flashes of energy escape."""

    def __init__(self, dur, **_):
        self.r = np.random.default_rng(1441)

    def frame(self, t, p):
        f = dark_bg(t, 0.35)
        glow(f, 960, 540, 520, (20, 80, 230), 0.55)
        cyc = (t % 6.0) / 6.0
        cx, cy = 960, 540
        pts = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        d = 260 * (1 - ease(min(1, cyc / 0.6)))
        for i, (a, b) in enumerate(pts):
            ang = t * 0.8 + i * TAU / 4
            x = cx + d * math.cos(ang) + (1 - d / 260) * a * 26
            y = cy + d * math.sin(ang) + (1 - d / 260) * b * 26
            col = (60, 60, 230) if i < 2 or cyc > 0.6 else (60, 60, 230)
            if cyc > 0.6 and i >= 2:
                col = (200, 200, 200)   # two protons become neutrons inside helium
            cv2.circle(f, (int(x), int(y)), 30, col, -1, cv2.LINE_AA)
            cv2.circle(f, (int(x), int(y)), 30, (255, 255, 255), 2, cv2.LINE_AA)
        if 0.6 < cyc < 0.85:
            k = 1 - (cyc - 0.6) / 0.25
            glow(f, cx, cy, 160 * (1.5 - k), (180, 240, 255), 1.2 * k)
            for j in range(10):
                q = j * TAU / 10 + 0.3
                L = 120 + 600 * (1 - k)
                cv2.line(f, (int(cx + 80 * math.cos(q)), int(cy + 80 * math.sin(q))),
                         (int(cx + L * math.cos(q)), int(cy + L * math.sin(q))), (150, 230, 255), 3, cv2.LINE_AA)
        return f

    def labels(self, t):
        cyc = (t % 6.0) / 6.0
        return [("4 hydrogen nuclei" if cyc < 0.6 else "1 helium nucleus + energy", 960, 920)]


LAYERS = [("Core", 0.25, (255, 255, 230)), ("Radiative zone", 0.70, (255, 190, 90)),
          ("Convection zone", 1.0, (245, 120, 30))]


class SunLayers:
    """Cut-away Sun: core, radiative zone, convection zone, photosphere, chromosphere and corona."""

    def __init__(self, dur, **_):
        self.s = sun_sphere(380)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy, R = 760, 560, 380
        glow(f, cx, cy, R * 1.9, (40, 110, 255), 0.35)             # corona
        draw_sun(f, self.s, cx, cy, t, k=0.4)
        open_k = ease(min(1, p * 2.0))
        ov = f.copy()
        ang = 90 * open_k
        for name, fr, col in reversed(LAYERS):
            cv2.ellipse(ov, (cx, cy), (int(R * fr), int(R * fr)), 0, -ang, 0, col[::-1], -1, cv2.LINE_AA)
        cv2.ellipse(ov, (cx, cy), (R, R), 0, -ang, 0, (40, 170, 255), 6, cv2.LINE_AA)   # photosphere rim
        cv2.ellipse(ov, (cx, cy), (R + 14, R + 14), 0, -ang, 0, (90, 80, 255), 6, cv2.LINE_AA)  # chromosphere
        f = cv2.addWeighted(f, 0.0, ov, 1.0, 0)
        self._lab = []
        if open_k > 0.95:
            ys = [300, 390, 480, 570, 660, 750]
            names = ["Core", "Radiative zone", "Convection zone", "Photosphere", "Chromosphere", "Corona"]
            anchors = [(cx + 50, cy - 50), (cx + 170, cy - 170), (cx + 240, cy - 250), (cx + 268, cy - 268),
                       (cx + 280, cy - 280), (cx + 330, cy - 330)]
            for y, n, (ax, ay) in zip(ys, names, anchors):
                cv2.line(f, (ax, ay), (1320, y), (230, 230, 230), 2, cv2.LINE_AA)
                cv2.circle(f, (ax, ay), 6, (255, 255, 255), -1, cv2.LINE_AA)
                self._lab.append((n, 1500, y))
        return f

    def labels(self, t):
        return getattr(self, "_lab", [])


class SunPhoton:
    """A light packet zig-zags through the dense radiative zone (random walk), then rides convection out."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(1451)
        steps = r.normal(0, 1, (3000, 2)) * 5
        drift = np.array([0.26, -0.15])
        self.path = np.cumsum(steps + drift, axis=0)
        self.dur = dur

    def frame(self, t, p):
        f = dark_bg(t, 0.3)
        cx, cy = 300, 900
        for rr, col in ((1500, (20, 70, 200)), (1150, (40, 120, 240)), (300, (180, 240, 255))):
            cv2.circle(f, (cx, cy), rr, col, -1, cv2.LINE_AA)
        f = cv2.GaussianBlur(f, (0, 0), 25)
        n = int(len(self.path) * min(1, p * 1.05))
        pts = (self.path[:max(2, n)] + [cx + 260, cy - 150]).astype(np.int32)
        cv2.polylines(f, [pts], False, (230, 250, 255), 2, cv2.LINE_AA)
        x, y = pts[-1]
        glow(f, x, y, 14, (200, 245, 255), 1.0)
        self._yrs = 170000 * min(1, p * 1.05)
        return f

    def labels(self, t):
        return [("CORE", 200, 700), ("RADIATIVE ZONE", 900, 300)]

    def hud(self, t, p):
        return f"Years: {int(getattr(self, '_yrs', 0)):,}"


def granule_frame(t, w, h, seed=1461):
    """Animated granulation: Voronoi-like bright cells with dark lanes, drifting and re-forming."""
    r = np.random.default_rng(seed)
    n = 140
    base = r.uniform(0, 1, (n, 2)) * [w, h]
    ph = r.uniform(0, TAU, n)
    pts = base + np.stack([np.sin(t * 0.25 + ph), np.cos(t * 0.21 + ph * 1.3)], 1) * 25
    sw, sh = w // 4, h // 4
    ys, xs = np.mgrid[0:sh, 0:sw].astype(np.float32) * 4
    d1 = np.full((sh, sw), 1e9, np.float32); d2 = d1.copy()
    for (px, py) in pts:
        d = (xs - px) ** 2 + (ys - py) ** 2
        m = d < d1
        d2 = np.where(m, d1, np.minimum(d2, d))
        d1 = np.where(m, d, d1)
    edge = np.sqrt(d2) - np.sqrt(d1)
    cellb = smoothstep(0, 60, edge)
    centre = 1 - smoothstep(0, 9000, d1)
    v = 0.25 + 0.55 * cellb + 0.25 * centre
    v = cv2.resize(v.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    v = np.clip(v, 0, 1)
    return ramp(v, SUN_PAL)[..., ::-1].astype(np.uint8)


class SunGranules:
    def __init__(self, dur, **_):
        pass

    def frame(self, t, p):
        f = granule_frame(t, W, H)
        f = cv2.GaussianBlur(f, (0, 0), 2)
        return camera(f, 1.05 + 0.05 * p)

    def labels(self, t):
        return [("Each cell: about the size of Texas", 960, 130)]


class SunSpots:
    """Rotating Sun with sunspot groups; equator turns faster than the poles (marker lines)."""

    def __init__(self, dur, **_):
        self.s = sun_sphere(430)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        cx, cy = 960, 540
        draw_sun(f, self.s, cx, cy, t * 6, spots=True)
        # differential rotation markers: equator 25 d, high latitude 36 d (shown as a bending meridian)
        if p > 0.55:
            k = ease(min(1, (p - 0.55) / 0.3))
            pts = []
            for lat in np.linspace(-1.2, 1.2, 40):
                period = 25 + 11 * (math.sin(lat) ** 2)
                lon = k * 1.3 * (25 / period) - 0.65 * k
                x = cx + 430 * math.cos(lat) * math.sin(lon)
                y = cy - 430 * math.sin(lat)
                pts.append((int(x), int(y)))
            cv2.polylines(f, [np.array(pts, np.int32)], False, (255, 255, 255), 3, cv2.LINE_AA)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Equator: ~25 days | Poles: ~36 days" if p > 0.55 else "Sunspots"


class SunCorona:
    """Total eclipse: black Moon disk, pearly corona streamers and red prominences at the edge."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(1471)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        dx, dy = xs - 960, ys - 540
        d = np.sqrt(dx * dx + dy * dy) / 230
        a = np.arctan2(dy, dx)
        streak = np.zeros_like(d)
        for _ in range(16):
            q = r.uniform(0, TAU); w = r.uniform(0.08, 0.3); s = r.uniform(0.4, 1.0)
            streak += s * np.exp(-((np.angle(np.exp(1j * (a - q)))) / w) ** 2)
        streak += 0.9 * np.exp(-(np.abs(np.sin(a)) / 0.35) ** 2)     # equatorial streamers
        self.cor = np.clip((streak * 0.5 + 0.5) * np.exp(-(d - 1) * 1.6) * (d > 1), 0, 2.5)

    def frame(self, t, p):
        f = (space_bg(t, (0.5, 0)) * 0.5).astype(np.uint8)
        k = 0.85 + 0.15 * math.sin(t * 0.5)
        lay = (self.cor[..., None] * np.array([255, 245, 235], np.float32) * 0.55 * k)
        f = np.clip(f.astype(np.float32) + lay, 0, 255).astype(np.uint8)
        for q in (0.6, 2.4, 4.1):
            x, y = 960 + 232 * math.cos(q), 540 + 232 * math.sin(q)
            glow(f, x, y, 10, (80, 60, 255), 0.9)
        cv2.circle(f, (960, 540), 230, (5, 5, 5), -1, cv2.LINE_AA)
        return camera(f, 1.0 + 0.05 * p)


class SunEclipse2027:
    """The Moon's shadow track sweeps across a stylised globe; the Sun is eaten away in a corner inset."""

    def __init__(self, dur, **_):
        self.e = Sphere(380, light=(-0.4, 0.3, 0.86), atm=(130, 180, 255), atm_k=1.1, incl=0.55)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        self.e.composite(f, 860, 560, texture("earth"), 0.47)
        # shadow track (approximate band, west to east)
        q = ease(min(1, p * 1.2))
        x0, y0, x1, y1 = 600, 420, 1110, 640
        x, y = x0 + (x1 - x0) * q, y0 + (y1 - y0) * q
        ov = f.copy()
        cv2.line(ov, (x0, y0), (int(x), int(y)), (0, 0, 0), 26, cv2.LINE_AA)
        f = cv2.addWeighted(f, 0.45, ov, 0.55, 0)
        cv2.circle(f, (int(x), int(y)), 22, (0, 0, 0), -1, cv2.LINE_AA)
        # inset: partial -> total
        ix, iy = 1620, 300
        dot_sun(f, ix, iy, 80)
        mo = 160 * (1 - q)
        cv2.circle(f, (int(ix - mo), iy), 82, (8, 8, 8), -1, cv2.LINE_AA)
        return f

    def labels(self, t):
        return [("Path of totality", 860, 140)]


class SunFlare:
    """Limb of the Sun with magnetic loops; a flare flashes and a CME bubble balloons away."""

    def __init__(self, dur, **_):
        self.s = sun_sphere(450)
        self.dur = dur

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        draw_sun(f, self.s, 960, 1500, t, scale=2.0, k=0.8)
        cx, cy = 960, 1500
        ov = np.zeros_like(f)
        for i, (q, h) in enumerate(((-0.45, 160), (-0.1, 230), (0.3, 190))):
            a0, a1 = q - 0.06, q + 0.06
            p0 = (cx + 900 * math.sin(a0), cy - 900 * math.cos(a0))
            p1 = (cx + 900 * math.sin(a1), cy - 900 * math.cos(a1))
            sway = 1 + 0.06 * math.sin(t * 0.8 + i)
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 - h * sway
            pts = [(int((1 - s) ** 2 * p0[0] + 2 * (1 - s) * s * mx + s * s * p1[0]),
                    int((1 - s) ** 2 * p0[1] + 2 * (1 - s) * s * my + s * s * p1[1])) for s in np.linspace(0, 1, 40)]
            cv2.polylines(ov, [np.array(pts, np.int32)], False, (60, 120, 255), 10, cv2.LINE_AA)
        ov = cv2.GaussianBlur(ov, (0, 0), 6)
        f = cv2.add(f, ov)
        fl = smoothstep(0.25, 0.32, p) * (1 - smoothstep(0.32, 0.5, p))
        if fl > 0:
            glow(f, 860, 610, 160, (230, 250, 255), 1.6 * fl)
        c = smoothstep(0.45, 1.0, p)
        if c > 0:
            r = int(80 + 650 * c)
            ov = np.zeros_like(f)
            cv2.ellipse(ov, (880, int(620 - 520 * c)), (r, int(r * 0.8)), 0, 180, 360, (160, 200, 255), 14, cv2.LINE_AA)
            ov = cv2.GaussianBlur(ov, (0, 0), 12)
            f = cv2.addWeighted(f, 1, ov, 0.9 * (1.2 - c), 0)
        return f

    def labels(self, t):
        return [("Solar flare", 860, 420)] if 6 < t < 12 else []


class SunWindEarth:
    """Solar wind particles stream from the Sun and bend around Earth's magnetic field lines."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(1481)
        self.y0 = r.uniform(100, 980, 500)
        self.ph = r.uniform(0, 1, 500)
        self.sp = r.uniform(0.8, 1.3, 500)
        self.s = sun_sphere(260)

    def frame(self, t, p):
        f = space_bg(t, (1, 0))
        draw_sun(f, self.s, -60, 540, t)
        ex, ey = 1450, 540
        ov = np.zeros_like(f)
        for k in range(1, 6):   # dipole-ish field lines, squashed on the day side
            a, b = 70 * k, 50 * k
            cv2.ellipse(ov, (ex - int(a * 0.55), ey), (int(a * 0.9), b), 0, 0, 360, (255, 160, 90), 2, cv2.LINE_AA)
            cv2.ellipse(ov, (ex + int(a * 1.2), ey), (int(a * 1.8), b), 0, 0, 360, (255, 160, 90), 1, cv2.LINE_AA)
        f = cv2.addWeighted(f, 1, ov, 0.45, 0)
        u = (self.ph + t * 0.12 * self.sp) % 1
        xs = 200 + u * 1700
        ys = self.y0.copy()
        dy = ys - ey
        near = np.clip(1 - (xs - (ex - 380)) / 380, 0, 1) * (xs > ex - 760)
        push = np.sign(dy + 1e-3) * np.clip(420 - np.abs(dy), 0, None) * np.clip((xs - (ex - 760)) / 400, 0, 1)
        ys = ys + push * 0.9
        for x, y in zip(xs.astype(int), ys.astype(int)):
            cv2.circle(f, (x, y), 2, (170, 230, 255), -1, cv2.LINE_AA)
        earth_dot(f, ex, ey, 40)
        return f

    def labels(self, t):
        return [("Earth's magnetic field", 1450, 300)]


class SunAurora:
    """Night sky with rippling green-and-red aurora curtains over a dark ridge."""

    def __init__(self, dur, **_):
        self.ridge = (fbm(1, 2048, 1.6, 1491)[0] * 160 + 820).astype(np.float32)
        ys, xs = np.mgrid[0:H // 2, 0:W // 2].astype(np.float32)
        self.xs, self.ys = xs * 2, ys * 2

    def frame(self, t, p):
        f = (space_bg(t, (0.5, 0)) * 0.8).astype(np.uint8)
        xs, ys = self.xs, self.ys
        curve = 360 + 90 * np.sin(xs / 300 + t * 0.15) + 40 * np.sin(xs / 97 - t * 0.3)
        dy = ys - curve
        ray = 0.6 + 0.4 * np.sin(xs / 13 + t * 0.9 + np.sin(xs / 70) * 3)
        green = np.exp(-np.clip(dy, 0, None) / 90) * (dy > -260) * np.exp(-np.clip(-dy, 0, None) / 160) * ray
        red = np.exp(-np.clip(-dy - 120, 0, None) / 120) * (dy < -40) * 0.5 * ray
        lay = green[..., None] * np.array([120, 255, 80], np.float32) + red[..., None] * np.array([90, 40, 230], np.float32)
        lay = cv2.resize(lay, (W, H))
        f = np.clip(f.astype(np.float32) + lay * 0.75, 0, 255).astype(np.uint8)
        xi = np.linspace(0, 2047, W).astype(int)
        for x in range(0, W, 4):
            y = int(self.ridge[xi[x]])
            cv2.rectangle(f, (x, y), (x + 4, H), (12, 10, 8), -1)
        return camera(f, 1.0 + 0.04 * p)


class SunCycle:
    """Sunspot number rising and falling over several ~11-year cycles; a small Sun shows spot coverage."""

    def __init__(self, dur, **_):
        self.s0 = sun_sphere(120)

    def frame(self, t, p):
        f = dark_bg(t, 0.5)
        x0, x1, yb, yt = 180, 1400, 760, 220
        cv2.line(f, (x0, yb), (x1, yb), (200, 200, 200), 2, cv2.LINE_AA)
        cv2.line(f, (x0, yb), (x0, yt - 40), (200, 200, 200), 2, cv2.LINE_AA)
        years = np.linspace(1986, 2030, 400)
        amp = {1989: 1.0, 2001: 0.95, 2014: 0.6, 2025: 0.8}
        def ssn(y):
            v = 0
            for pk, a in amp.items():
                v += a * math.exp(-((y - pk) / 3.2) ** 2)
            return v
        n = int(len(years) * min(1, p * 1.2))
        pts = [(int(x0 + (y - 1986) / 44 * (x1 - x0)), int(yb - ssn(y) * (yb - yt))) for y in years[:max(2, n)]]
        cv2.polylines(f, [np.array(pts, np.int32)], False, (80, 180, 255), 4, cv2.LINE_AA)
        self._ticks = [(str(y), int(x0 + (y - 1986) / 44 * (x1 - x0)), 800) for y in (1990, 2000, 2010, 2020, 2030)]
        yr = years[max(1, n) - 1]
        draw_sun(f, self.s0, 1680, 560, t, spots=ssn(yr) > 0.45)
        return f

    def labels(self, t):
        return getattr(self, "_ticks", []) + [("Sunspots", 300, 180)]


class ParkerFlyby:
    """Parker Solar Probe skims the corona behind its heat shield (simplified, not to scale)."""

    def __init__(self, dur, **_):
        self.s = sun_sphere(350)

    def frame(self, t, p):
        f = space_bg(t, (2, 0))
        glow(f, 260, 540, 700, (40, 120, 255), 0.5)
        draw_sun(f, self.s, -250, 540, t, scale=2.0)
        x = 1500 - 700 * ease(p)
        y = 300 + 260 * math.sin(p * math.pi)
        # heat shield faces the Sun
        cv2.ellipse(f, (int(x - 60), int(y)), (16, 70), 0, 0, 360, (210, 220, 230), -1, cv2.LINE_AA)
        glow(f, x - 70, y, 40, (60, 160, 255), 0.6)
        draw_probe(f, x + 20, y, 0.45, t)
        return camera(f, 1.0 + 0.04 * p)

    def hud(self, t, p):
        return "Top speed: ~690,000 km/h"


class SunGalaxy:
    """Spiral galaxy seen from above; a marker for the Sun circles the centre."""

    def __init__(self, dur, **_):
        r = np.random.default_rng(14101)
        n = 9000
        arm = r.integers(0, 2, n)
        rad = r.uniform(0.05, 1, n) ** 0.8
        self.rad = rad
        self.ang = arm * math.pi + rad * 5.2 + r.normal(0, 0.28, n)
        self.b = r.uniform(0.3, 1, n)

    def frame(self, t, p):
        f = dark_bg(t, 0.3)
        S = 470
        rot = t * 0.02
        xs = 960 + self.rad * np.cos(self.ang + rot) * S
        ys = 540 + self.rad * np.sin(self.ang + rot) * S * 0.62
        ov = np.zeros_like(f)
        for x, y, b in zip(xs.astype(int), ys.astype(int), self.b):
            if 0 <= x < W and 0 <= y < H:
                ov[y, x] = (int(200 * b), int(210 * b), int(255 * b))
        ov = cv2.GaussianBlur(ov, (0, 0), 1.5) * 3
        f = cv2.add(f, np.clip(ov, 0, 255).astype(np.uint8))
        glow(f, 960, 540, 90, (150, 210, 255), 0.9)
        q = 2.4 + rot + p * 0.8
        sx, sy = 960 + 0.55 * S * math.cos(q), 540 + 0.55 * S * 0.62 * math.sin(q)
        cv2.ellipse(f, (960, 540), (int(0.55 * S), int(0.55 * S * 0.62)), 0, 0, 360, (90, 200, 255), 1, cv2.LINE_AA)
        dot_sun(f, sx, sy, 7)
        self._pos = [("Sun", int(sx), int(sy + 36))]
        return camera(f, 1.0 + 0.05 * p)

    def labels(self, t):
        return getattr(self, "_pos", [])


class SunFuture:
    """The Sun swells into a red giant past the inner orbits, then shrinks to a white dwarf."""

    def __init__(self, dur, **_):
        self.s = sun_sphere(80)

    def frame(self, t, p):
        f = dark_bg(t, 0.6)
        cx, cy = 960, 540
        for a, n in ((140, "Mercury"), (260, "Venus"), (360, "Earth")):
            cv2.ellipse(f, (cx, cy), (a * 2, int(a * 2 * 0.3)), 0, 0, 360, (120, 120, 120), 1, cv2.LINE_AA)
        g = smoothstep(0.15, 0.6, p) * (1 - smoothstep(0.75, 0.9, p))
        if p < 0.75:
            R = 40 + 700 * g
            col_k = g
            glow(f, cx, cy, R * 1.2, (int(60 - 40 * col_k), int(140 - 90 * col_k), 255), 0.8)
            cv2.circle(f, (cx, cy), int(R), (int(150 - 130 * col_k), int(230 - 160 * col_k), 255), -1, cv2.LINE_AA)
        else:
            k = smoothstep(0.75, 0.9, p)
            shell = int(200 + 500 * k)
            ov = np.zeros_like(f)
            cv2.circle(ov, (cx, cy), shell, (120, 80, 200), 40, cv2.LINE_AA)
            ov = cv2.GaussianBlur(ov, (0, 0), 30)
            f = cv2.addWeighted(f, 1, ov, 0.8 * (1.2 - k), 0)
            glow(f, cx, cy, 30, (255, 240, 230), 1.0)
            cv2.circle(f, (cx, cy), 9, (255, 250, 245), -1, cv2.LINE_AA)
        self._stage = "Yellow dwarf (today)" if p < 0.15 else ("Red giant" if p < 0.75 else "White dwarf")
        return f

    def hud(self, t, p):
        return getattr(self, "_stage", "")


TABLE = {
    "sun_formation": SunFormation, "sun_scale": SunScale, "sun_light_travel": SunLightTravel,
    "sun_fusion": SunFusion, "sun_layers": SunLayers, "sun_photon": SunPhoton, "sun_granules": SunGranules,
    "sun_spots": SunSpots, "sun_corona": SunCorona, "sun_eclipse_2027": SunEclipse2027, "sun_flare": SunFlare,
    "sun_wind_earth": SunWindEarth, "sun_aurora": SunAurora, "sun_cycle": SunCycle, "parker_flyby": ParkerFlyby,
    "sun_galaxy": SunGalaxy, "sun_future": SunFuture,
}
VARIANT = {"sun_closeup": SunCloseup}
VISUALS = set(TABLE) | set(VARIANT)


def make(visual, dur, occurrence):
    if visual in VARIANT:
        return VARIANT[visual](dur, variant=0 if occurrence == 0 else 2)
    return TABLE[visual](dur)
