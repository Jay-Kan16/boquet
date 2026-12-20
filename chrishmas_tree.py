"""
3D ASCII Christmas Tree  (opens in its own window)

Install once:   pip install pygame numpy
Run:            python christmas_tree_3d.py

Keys:  R = replay the build-up   SPACE = pause rotation   ESC / Q = quit
"""
import math
import sys

import numpy as np
import pygame

# ------------------------------------------------------------------ settings
FONT_SIZE = 14       # bigger = clearer letters, smaller = denser picture (try 11 .. 18)
ROT_SPEED = 0.40     # rotation speed in radians per second
TILT = 0.30          # how much we look down on the tree
FPS = 30

rng = np.random.default_rng(5)

NEEDLE = "0123456789/\\|[]{}#%&@$*+"
RAMP = ".:-=+*#%@"
BLOCK = "#%@&8$"
SNOWCH = ".*+"
CHARSET = " " + "".join(sorted(set(NEEDLE + RAMP + BLOCK + SNOWCH)))
CI = {c: i for i, c in enumerate(CHARSET)}
NEEDLE_IDX = np.array([CI[c] for c in NEEDLE])
BLOCK_IDX = np.array([CI[c] for c in BLOCK])
SNOW_IDX = np.array([CI[c] for c in SNOWCH])
RAMP_IDX = np.array([CI[c] for c in RAMP])

K_NEEDLE, K_SHINY, K_BLOCK, K_SNOW = 0, 1, 2, 3


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def ease_cubic(u):
    return 1 - (1 - u) ** 3


def ease_back(u):
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (u - 1) ** 3 + c1 * (u - 1) ** 2


def rand_dirs(n):
    return unit(rng.standard_normal((n, 3)))


# ------------------------------------------------------------------ scene
class Scene:
    def __init__(self):
        self.parts = []
        self.build_base()
        self.build_tree()
        self.build_garland()
        self.build_gifts()
        self.build_ornaments()
        self.build_star()
        self.build_snow()
        cat = lambda k: np.concatenate([p[k] for p in self.parts])
        self.C = cat("C")
        self.O = cat("O")
        self.N = cat("N")
        self.COL = cat("COL")
        self.T0 = cat("T0")
        self.DUR = cat("DUR")
        self.KIND = cat("KIND")
        self.BOUNCE = cat("BOUNCE")
        self.BB = cat("BB")
        self.GLY = cat("GLY")
        self.snow_slice = self.snow_range

    # ---- helper to register a group of points
    def add(self, center, offset, normal, color, t0, dur, kind, bounce=False, bb=False):
        n = len(offset)
        center = np.broadcast_to(np.asarray(center, float), (n, 3)).copy()
        color = np.broadcast_to(np.asarray(color, float), (n, 3)).copy()
        t0 = np.broadcast_to(np.asarray(t0, float), (n,)).copy()
        if kind == K_NEEDLE:
            gly = rng.choice(NEEDLE_IDX, n)
        elif kind == K_BLOCK:
            gly = rng.choice(BLOCK_IDX, n)
        elif kind == K_SNOW:
            gly = rng.choice(SNOW_IDX, n)
        else:
            gly = np.zeros(n, int)
        start = sum(len(p["C"]) for p in self.parts)
        self.parts.append(dict(
            C=center, O=np.asarray(offset, float), N=np.asarray(normal, float), COL=color,
            T0=t0, DUR=np.full(n, float(dur)), KIND=np.full(n, kind),
            BOUNCE=np.full(n, bounce), BB=np.full(n, bb), GLY=gly))
        return start, start + n

    # ---- snowy round base
    def build_base(self):
        n = 11000
        r = 17.0 * np.sqrt(rng.random(n))
        th = rng.random(n) * 2 * np.pi
        y = -15.0 + 0.9 * (1 - (r / 17.0) ** 2)
        off = np.stack([r * np.cos(th), np.zeros(n), r * np.sin(th)], 1)
        nrm = unit(np.stack([rng.normal(0, .12, n), np.ones(n), rng.normal(0, .12, n)], 1))
        col = np.array([0.90, 0.94, 1.0]) * rng.uniform(0.75, 1.05, (n, 1))
        self.add(np.stack([np.zeros(n), y, np.zeros(n)], 1), off, nrm, col, 0.0, 1.0, K_NEEDLE)
        # rim
        m = 2600
        th = rng.random(m) * 2 * np.pi
        yy = rng.uniform(-16.8, -15.0, m)
        off = np.stack([17 * np.cos(th), np.zeros(m), 17 * np.sin(th)], 1)
        nrm = unit(np.stack([np.cos(th), np.zeros(m) + .1, np.sin(th)], 1))
        col = np.array([0.62, 0.74, 0.95]) * rng.uniform(0.7, 1.0, (m, 1))
        self.add(np.stack([np.zeros(m), yy, np.zeros(m)], 1), off, nrm, col, 0.0, 1.0, K_NEEDLE)

    # ---- the tree itself (7 fluffy cone tiers + trunk)
    def build_tree(self):
        self.tiers = []
        for i in range(7):
            yb = -13 + i * 4.3
            h = 7.4 - i * 0.40
            rb = 13.5 - i * 1.85
            self.tiers.append((yb, h, rb))
            n = int(5200 - i * 520)
            v = 1 - np.sqrt(rng.random(n))
            th = rng.random(n) * 2 * np.pi
            scallop = 1 + 0.10 * np.sin(th * 9 + i * 1.3) + 0.04 * rng.standard_normal(n)
            inner = 1 - 0.14 * rng.random(n) ** 2
            r = rb * (1 - v) * scallop * inner
            y = yb + h * v - 0.9 * (1 - v) ** 2 * rng.random(n)
            off = np.stack([r * np.cos(th), np.zeros(n), r * np.sin(th)], 1)
            nrm = unit(np.stack([h * np.cos(th), np.full(n, rb), h * np.sin(th)], 1)
                       + rng.normal(0, 0.22, (n, 3)))
            g = rng.uniform(0.65, 1.15, (n, 1))
            tint = 0.92 + 0.02 * i
            col = np.array([0.10 * tint, 0.58 * tint, 0.20 * tint]) * g
            col[:, 0] += rng.random(n) * 0.05          # a few warmer needles
            sh = np.clip((v - 0.25) / 0.35, 0, 1)
            col *= (1 - 0.5 * sh * sh * (3 - 2 * sh))[:, None]   # shadow under the tier above
            t0 = 0.8 + (y + 15) / 34 * 3.4
            self.add(np.stack([np.zeros(n), y, np.zeros(n)], 1), off, nrm, col, t0, 0.9, K_NEEDLE)
        # trunk
        n = 500
        th = rng.random(n) * 2 * np.pi
        y = rng.uniform(-15, -12.3, n)
        off = np.stack([1.6 * np.cos(th), np.zeros(n), 1.6 * np.sin(th)], 1)
        nrm = np.stack([np.cos(th), np.zeros(n), np.sin(th)], 1)
        col = np.array([0.45, 0.25, 0.10]) * rng.uniform(0.7, 1.1, (n, 1))
        self.add(np.stack([np.zeros(n), y, np.zeros(n)], 1), off, nrm, col, 0.5, 0.6, K_NEEDLE)

    def surface_point(self, tier, v, th):
        yb, h, rb = self.tiers[tier]
        r = rb * (1 - v)
        pos = np.array([r * math.cos(th), yb + h * v, r * math.sin(th)])
        nrm = np.array([h * math.cos(th), rb, h * math.sin(th)])
        return pos, nrm / np.linalg.norm(nrm)

    # ---- red spiral garland
    def build_garland(self):
        m = 1900
        u = np.sort(rng.uniform(0.02, 0.97, m))
        y = -11.5 + u * 29.0
        r = np.zeros(m)
        for (yb, h, rb) in self.tiers:
            sel = y >= yb
            r[sel] = rb * (1 - (y[sel] - yb) / h) + 0.9
        r = np.maximum(r, 1.0)
        a = u * 2 * np.pi * 5.5
        cen = np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
        d = rand_dirs(m)
        off = d * 0.55
        col = np.array([0.95, 0.20, 0.12]) * rng.uniform(0.8, 1.1, (m, 1))
        gold = (np.arange(m) // 40) % 5 == 4
        col[gold] = np.array([1.0, 0.75, 0.2]) * rng.uniform(0.8, 1.1, (gold.sum(), 1))
        self.add(cen, off, d, col, 4.8 + 2.6 * u, 0.4, K_SHINY, bounce=True)

    # ---- gift boxes around the trunk
    def build_gifts(self):
        palette = [(0.55, 0.20, 0.85), (0.10, 0.70, 0.28), (0.15, 0.40, 0.98), (0.90, 0.12, 0.12),
                   (1.0, 0.55, 0.12), (0.10, 0.75, 0.80), (0.95, 0.40, 0.70)]
        k = len(palette)
        for i in range(k):
            ang = 2 * math.pi * i / k + rng.uniform(-0.25, 0.25)
            dist = rng.uniform(12.5, 15.0)
            w, d, h = rng.uniform(2.6, 4.0), rng.uniform(2.6, 4.0), rng.uniform(2.2, 3.8)
            yaw = rng.uniform(0, math.pi)
            cx, cz = dist * math.cos(ang), dist * math.sin(ang)
            cy = -14.6 + h / 2
            faces = []
            for sx, sz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                pass
            pts, nrms = [], []

            def face(n_pts, fixed, ranges, normal):
                p = np.zeros((n_pts, 3))
                for axis in range(3):
                    if axis == fixed[0]:
                        p[:, axis] = fixed[1]
                    else:
                        lo, hi = ranges[axis]
                        p[:, axis] = rng.uniform(lo, hi, n_pts)
                pts.append(p)
                nrms.append(np.tile(normal, (n_pts, 1)))

            dens = 15
            rg = {0: (-w / 2, w / 2), 1: (-h / 2, h / 2), 2: (-d / 2, d / 2)}
            face(int(w * d * dens), (1, h / 2), rg, (0, 1, 0))
            face(int(h * d * dens), (0, w / 2), rg, (1, 0, 0))
            face(int(h * d * dens), (0, -w / 2), rg, (-1, 0, 0))
            face(int(w * h * dens), (2, d / 2), rg, (0, 0, 1))
            face(int(w * h * dens), (2, -d / 2), rg, (0, 0, -1))
            p = np.concatenate(pts)
            nn = np.concatenate(nrms).astype(float)
            n = len(p)
            rw = 0.32
            ribbon = (np.abs(p[:, 0]) < rw) | (np.abs(p[:, 2]) < rw)
            base = np.array(palette[i])
            col = np.where(ribbon[:, None], np.array([1.0, 0.85, 0.30]), base) * rng.uniform(0.8, 1.1, (n, 1))
            cy_, sy_ = math.cos(yaw), math.sin(yaw)
            rot = lambda a: np.stack([a[:, 0] * cy_ + a[:, 2] * sy_, a[:, 1], -a[:, 0] * sy_ + a[:, 2] * cy_], 1)
            t0 = 6.0 + i * 0.28
            self.add([cx, cy, cz], rot(p), rot(nn), col, t0, 0.5, K_BLOCK, bounce=True)
            # bow
            nb = 110
            dd = rand_dirs(nb)
            self.add([cx, cy + h / 2 + 0.45, cz], dd * 0.8, dd,
                     np.array([1.0, 0.82, 0.25]) * rng.uniform(0.85, 1.1, (nb, 1)), t0 + 0.1, 0.5,
                     K_SHINY, bounce=True)

    # ---- glass baubles
    def build_ornaments(self):
        palette = [(0.95, 0.10, 0.10), (1.0, 0.72, 0.12), (0.15, 0.38, 1.0), (0.98, 0.45, 0.72),
                   (0.80, 0.88, 0.95), (0.10, 0.80, 0.70), (0.95, 0.30, 0.10)]
        areas = np.array([t[2] * math.hypot(t[1], t[2]) for t in self.tiers])
        areas /= areas.sum()
        centers = []
        tries = 0
        while len(centers) < 52 and tries < 4000:
            tries += 1
            ti = rng.choice(len(self.tiers), p=areas)
            v = rng.uniform(0.12, 0.62)
            th = rng.uniform(0, 2 * math.pi)
            pos, nrm = self.surface_point(ti, v, th)
            rad = rng.uniform(1.0, 1.55)
            c = pos + nrm * (rad * 0.7)
            if all(np.linalg.norm(c - o[0]) > o[1] + rad + 0.25 for o in centers):
                centers.append((c, rad))
        order = np.argsort([c[0][1] for c in centers])
        for k, idx in enumerate(order):
            c, rad = centers[idx]
            n = 230
            d = rand_dirs(n)
            col = np.array(palette[rng.integers(len(palette))])
            self.add(c, d * rad, d, np.tile(col, (n, 1)) * rng.uniform(0.9, 1.05, (n, 1)),
                     8.0 + k * 0.10 + rng.uniform(0, 0.1), 0.45, K_SHINY, bounce=True)
            # little gold cap
            nc = 22
            dc = rand_dirs(nc)
            dc[:, 1] = np.abs(dc[:, 1]) * 0.3
            self.add(c + [0, rad * 1.02, 0], dc * 0.32, dc, np.tile([1.0, 0.85, 0.3], (nc, 1)),
                     8.1 + k * 0.10, 0.45, K_SHINY, bounce=True)

    # ---- golden star (always faces the camera)
    def build_star(self):
        R, r = 2.7, 1.15
        verts = []
        for i in range(10):
            a = math.pi / 2 + i * math.pi / 5
            rr = R if i % 2 == 0 else r
            verts.append((rr * math.cos(a), rr * math.sin(a)))
        n = 900
        tri = rng.integers(0, 10, n)
        a = np.array([verts[i] for i in tri])
        b = np.array([verts[(i + 1) % 10] for i in tri])
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        p = a * u[:, None] + b * v[:, None]
        off = np.stack([p[:, 0], p[:, 1], rng.uniform(-0.2, 0.2, n)], 1)
        nrm = unit(np.stack([p[:, 0] * 0.25, p[:, 1] * 0.25, np.ones(n)], 1))
        col = np.array([1.0, 0.82, 0.22]) * rng.uniform(0.85, 1.1, (n, 1))
        self.add([0, 19.4, 0], off, nrm, col, 4.4, 0.7, K_SHINY, bounce=True, bb=True)

    # ---- falling snow
    def build_snow(self):
        n = 230
        self.flake_pos = np.stack([rng.uniform(-30, 30, n), rng.uniform(-17, 27, n),
                                   rng.uniform(-30, 30, n)], 1)
        self.flake_speed = rng.uniform(2.5, 6.0, n)
        self.flake_phase = rng.uniform(0, 6.28, n)
        col = np.array([0.95, 0.97, 1.0]) * rng.uniform(0.4, 0.85, (n, 1))
        s, e = self.add(self.flake_pos.copy(), np.zeros((n, 3)), np.tile([0, 0, 1.0], (n, 1)), col,
                        0.0, 0.01, K_SNOW)
        self.snow_range = slice(s, e)

    def step(self, dt, t):
        self.flake_pos[:, 1] -= self.flake_speed * dt
        self.flake_pos[:, 0] += np.sin(t * 1.3 + self.flake_phase) * 0.7 * dt
        low = self.flake_pos[:, 1] < -17
        self.flake_pos[low, 1] = 27
        self.C[self.snow_range] = self.flake_pos

    # ---------------------------------------------------------------- render
    def render(self, t, ang, grid):
        C, R, cw, ch, ppu = grid
        u = np.clip((t - self.T0) / self.DUR, 0, 1)
        ids = np.nonzero(u > 0)[0]
        uu = u[ids]
        e = np.where(self.BOUNCE[ids], ease_back(uu), ease_cubic(uu))
        pos = self.C[ids] + self.O[ids] * e[:, None]
        nrm = self.N[ids]
        bb = self.BB[ids]
        a = np.where(bb, 0.0, ang)
        ca, sa = np.cos(a), np.sin(a)
        x = pos[:, 0] * ca + pos[:, 2] * sa
        z = -pos[:, 0] * sa + pos[:, 2] * ca
        y = pos[:, 1]
        nx = nrm[:, 0] * ca + nrm[:, 2] * sa
        nz = -nrm[:, 0] * sa + nrm[:, 2] * ca
        ny = nrm[:, 1]
        ct, st = math.cos(TILT), math.sin(TILT)
        y2 = y * ct - z * st
        z2 = y * st + z * ct
        ny2 = ny * ct - nz * st
        nz2 = ny * st + nz * ct

        kind = self.KIND[ids]
        vis = (nz2 > -0.08) | (kind == K_SNOW)
        f = 75.0 / (75.0 - z2)
        sx = (C / 2 + x * f * ppu / cw).astype(int)
        sy = (R / 2 - (y2 - 0.3) * f * ppu / ch).astype(int)
        ok = vis & (sx >= 0) & (sx < C) & (sy >= 0) & (sy < R)
        loc = np.nonzero(ok)[0]
        loc = loc[np.argsort(z2[loc])]                 # far -> near
        flat = sy[loc] * C + sx[loc]
        win = np.full(R * C, -1)
        win[flat] = loc                                # nearest point wins each cell
        cells = np.nonzero(win >= 0)[0]
        w = win[cells]

        n_cam = np.stack([nx[w], ny2[w], nz2[w]], 1)
        L = np.array([-0.45, 0.55, 0.70])
        L /= np.linalg.norm(L)
        Hv = L + np.array([0, 0, 1.0])
        Hv /= np.linalg.norm(Hv)
        diff = np.clip(n_cam @ L, 0, 1)
        spec = np.clip(n_cam @ Hv, 0, 1) ** 28
        b = 0.50 + 0.50 * diff
        depth = 0.72 + 0.28 * np.clip((z2[w] + 20) / 40, 0, 1)
        b = b * depth
        kw = kind[w]
        pulse = np.where(bb[w], 0.92 + 0.16 * math.sin(t * 5), 1.0)
        col = self.COL[ids][w] * (b * pulse)[:, None]
        shiny = kw == K_SHINY
        col[shiny] += (spec[shiny] * 0.75)[:, None]
        snow = kw == K_SNOW
        col[snow] = self.COL[ids][w][snow]
        col = np.clip(col, 0, 1) ** 0.72          # brighten the glyph colors

        gly = self.GLY[ids][w].copy()
        bright = np.clip(b + spec * 0.9, 0, 0.999)
        gly[shiny] = RAMP_IDX[(bright[shiny] * len(RAMP)).astype(int)]

        gidx = np.zeros(R * C, int)
        cgrid = np.zeros((R * C, 3))
        gidx[cells] = gly
        cgrid[cells] = col
        return gidx.reshape(R, C), cgrid.reshape(R, C, 3)


# ------------------------------------------------------------------ glyph atlas
def make_atlas(font, cw, ch):
    masks = np.zeros((len(CHARSET), cw, ch), np.float32)
    for i, c in enumerate(CHARSET):
        if c == " ":
            continue
        surf = font.render(c, True, (255, 255, 255))
        arr = pygame.surfarray.array_alpha(surf).astype(np.float32) / 255.0
        w, h = min(cw, arr.shape[0]), min(ch, arr.shape[1])
        masks[i, :w, :h] = arr[:w, :h]
    return np.clip(masks * 1.6, 0, 1)


def compose(masks, gidx, cgrid, cw, ch):
    R, C = gidx.shape
    m = masks[gidx]                                          # (R, C, cw, ch)
    img = m[..., None] * cgrid[:, :, None, None, :]          # (R, C, cw, ch, 3)
    img = img.transpose(1, 2, 0, 3, 4).reshape(C * cw, R * ch, 3)
    return (img * 255).astype(np.uint8)


def load_mono_font(size):
    """Find a real monospace font so every character is a clear, separate glyph."""
    for name in ("consolas", "lucidaconsole", "couriernew", "dejavusansmono", "liberationmono",
                 "menlo", "monaco", "freemono", "ubuntumono"):
        path = pygame.font.match_font(name)
        if path:
            f = pygame.font.Font(path, size)
            f.set_bold(True)
            return f
    return pygame.font.SysFont("monospace", size, bold=True)


def setup(height=None):
    pygame.init()
    pygame.font.init()
    info = pygame.display.Info()
    H = height or max(500, min(960, info.current_h - 110))
    W = int(H * 0.88)
    font = load_mono_font(FONT_SIZE)
    cw, ch = font.size("M")[0], font.get_height()
    C, R = W // cw, H // ch
    screen = pygame.display.set_mode((C * cw, R * ch))
    masks = make_atlas(font, cw, ch)
    ppu = (R * ch) * 0.84 / 46.0
    return screen, masks, (C, R, cw, ch, ppu)


def main():
    screen, masks, grid = setup()
    pygame.display.set_caption("Christmas Tree")
    print("Building the tree ...")
    scene = Scene()
    clock = pygame.time.Clock()
    t, ang, paused = 0.0, 0.0, False
    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif ev.key == pygame.K_r:
                    t = 0.0
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
        t += dt
        if not paused:
            ang += dt * ROT_SPEED
        scene.step(dt, t)
        gidx, cgrid = scene.render(t, ang, grid)
        pygame.surfarray.blit_array(screen, compose(masks, gidx, cgrid, grid[2], grid[3]))
        pygame.display.flip()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()