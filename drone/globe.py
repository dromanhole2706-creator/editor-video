"""Abertura "vindo do espaço": a Terra inteira gira e a câmera desce até a cidade, atravessa as nuvens e
entrega para o voo de drone (flyover.py) exatamente na câmera do primeiro quadro dele.

Textura: NASA Blue Marble Next Generation (domínio público, assets/bluemarble_5400.jpg). Perto do alvo, o
globo usa o próprio mosaico Sentinel-2 do projeto (tex_far), com a mesma correção de cor do voo, para a
passagem para o 3D não ter emenda. Nuvens procedurais (sem dado real), atmosfera e estrelas.

Como módulo:  g = Globe(fly, cfg["globe"]); rgb = g.frame(t)    (t de 0 a g.T; em g.T começa o voo)
Como script:  python3 globe.py projects/x.json --stills 0 1 2 3 3.6     (PNG em <projeto>/build/)

Config (bloco "globe" do projeto, todos opcionais):
  T 4.2          duração da abertura (s)
  start [lat, lon]  ponto da Terra no centro do primeiro quadro (padrão: 14° ao norte e 22° a oeste do alvo)
  d_start 4.2    distância inicial da câmera ao centro da Terra, em raios terrestres
  fov_start 50   campo de visão vertical inicial (graus)
  xfade 0.35     duração da fusão com o voo, que começa em T - xfade
  seed 7         semente das nuvens e estrelas
"""
import json, math, os, sys
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1080, 1920
R_E = 6371000.0
BM_PATH = os.path.join(HERE, "assets", "bluemarble_5400.jpg")


def unit(v): return v / np.linalg.norm(v)
def smoothstep(a, b, x): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def ease_in_out(u): u = min(max(u, 0.0), 1.0); return 0.5 - 0.5 * math.cos(math.pi * u)


def ll2vec(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def enu(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    E = np.array([-math.sin(lo), math.cos(lo), 0.0])
    N = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
    U = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    return E, N, U


def slerp(a, b, u):
    a, b = unit(a), unit(b)
    om = math.acos(float(np.clip(a @ b, -1, 1)))
    if om < 1e-6: return a
    return (math.sin((1 - u) * om) * a + math.sin(u * om) * b) / math.sin(om)


def pyramid(img, n):
    out = [img]
    for _ in range(n - 1): out.append(cv2.pyrDown(out[-1]))
    return out


def fbm(shape, seed, octaves=7, base=4, gain=0.55):
    """Fractal noise in [0, 1] on an equirectangular grid, wrapped in longitude."""
    rng = np.random.RandomState(seed)
    h, w = shape; acc = np.zeros(shape, np.float32); amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh, gw = base * 2 ** o, base * 2 ** o * 2
        g = rng.normal(0, 1, (gh, gw)).astype(np.float32)
        g = np.concatenate([g, g[:, :2]], 1)                      # wrap
        up = cv2.resize(g, (int(w * (gw + 2) / gw), h), interpolation=cv2.INTER_CUBIC)[:, :w]
        acc += amp * up; tot += amp; amp *= gain
    acc /= tot
    return (acc - acc.min()) / (acc.max() - acc.min())


def periodic_noise(n, seed, beta=1.8):
    """Cloud-like 1/f noise in [0, 1] that tiles seamlessly in both directions (built in the FFT domain)."""
    rng = np.random.RandomState(seed)
    f = np.fft.rfft2(rng.normal(0, 1, (n, n)))
    ky = np.fft.fftfreq(n)[:, None]; kx = np.fft.rfftfreq(n)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2); k[0, 0] = 1
    f *= (np.maximum(k, 2.0 / n) ** -beta) * np.exp(-(k / 0.25) ** 2)
    f[0, 0] = 0
    x = np.fft.irfft2(f, (n, n)).astype(np.float32)
    return (x - x.min()) / (x.max() - x.min())


class Globe:
    def __init__(self, fly, gcfg=None):
        g = gcfg or {}
        self.fly = fly
        self.T = g.get("T", 4.2)
        self.xfade = g.get("xfade", 0.35)
        self.wisp_amount = g.get("wisps", 0.4)
        seed = g.get("seed", 7)
        from pyproj import Transformer
        grid = fly.grid
        cx, cy = grid["center_utm"]
        tx, ty = fly.target_xy
        to_ll = Transformer.from_crs(grid["epsg"], 4326, always_xy=True)
        lon, lat = to_ll.transform(cx + tx, cy + ty)
        self.lat, self.lon = lat, lon
        self.E, self.N, self.U = enu(lat, lon)
        # grid (UTM) axes expressed in true east/north at the target, measured numerically
        lo1, la1 = to_ll.transform(cx + tx + 1000, cy + ty); lo2, la2 = to_ll.transform(cx + tx, cy + ty + 1000)
        def en(la_, lo_):
            v = ll2vec(la_, lo_) * R_E - ll2vec(lat, lon) * R_E
            return np.array([v @ self.E, v @ self.N]) / 1000
        self.G = np.stack([en(la1, lo1), en(la2, lo2)], 1)          # grid (dx, dy) -> (de, dn)
        self.Ginv = np.linalg.inv(self.G)
        self.Rg = R_E + fly.base                                     # sphere through the target's ground
        self.T0 = self.U * self.Rg                                   # target, ECEF
        self.half_far = grid["tex"]["far"]["half"]
        # textures (float RGB, pyramids)
        bm = np.asarray(Image.open(BM_PATH).convert("RGB")).astype(np.float32) / 255
        sf = np.asarray(Image.open(f"{fly.data}/tex_far.png").convert("RGB")).astype(np.float32) / 255
        sf = self._flyover_look(sf)
        # match Blue Marble's colour to the Sentinel look around the target (per-channel gain/offset)
        bh, bw = bm.shape[:2]
        r = 1.0                                                     # degrees around the target
        ys = slice(int((90 - lat - r) / 180 * bh), int((90 - lat + r) / 180 * bh))
        xs = slice(int((lon + 180 - r) / 360 * bw), int((lon + 180 + r) / 360 * bw))
        a = bm[ys, xs].reshape(-1, 3); b = cv2.resize(sf, (64, 64), interpolation=cv2.INTER_AREA).reshape(-1, 3)
        gain = np.clip(b.std(0) / (a.std(0) + 1e-4), 0.6, 2.2); off = b.mean(0) - a.mean(0) * gain
        self.bm_gain, self.bm_off = gain.astype(np.float32), off.astype(np.float32)
        self.bm = pyramid(bm, 5)
        self.sf = pyramid(sf, 7)
        # optional regional mosaic (fetch_region.py): a few degrees around the target at ~330 m
        self.reg = None
        rj = f"{fly.data}/region.json"
        if os.path.exists(rj):
            self.reg_info = json.load(open(rj))
            rg = np.asarray(Image.open(f"{fly.data}/tex_region.png").convert("RGB")).astype(np.float32) / 255
            valid = (rg.max(-1) > 0.004).astype(np.float32)
            rg = self._flyover_look(rg)
            self.reg = pyramid(np.dstack([rg, valid]), 6)
            # colour-match the Blue Marble to the regional mosaic instead (wider area, better statistics)
            ri = self.reg_info
            ys = slice(int((90 - ri["lat1"]) / 180 * bh), int((90 - ri["lat0"]) / 180 * bh))
            xs = slice(int((ri["lon0"] + 180) / 360 * bw), int((ri["lon1"] + 180) / 360 * bw))
            a = bm[ys, xs].reshape(-1, 3)
            small = cv2.resize(np.dstack([rg, valid]), (a.shape[0] and int(round(math.sqrt(a.shape[0]))),) * 2, interpolation=cv2.INTER_AREA)
            b = small[..., :3][small[..., 3] > 0.9].reshape(-1, 3)
            gain = np.clip(b.std(0) / (a.std(0) + 1e-4), 0.6, 2.2); off = b.mean(0) - a.mean(0) * gain
            self.bm_gain, self.bm_off = gain.astype(np.float32), off.astype(np.float32)
        # clouds: fractal noise, sparse, cleared around the target
        ch, cw = 1024, 2048
        n = fbm((ch, cw), seed)
        latg = np.linspace(90, -90, ch)[:, None]
        band = 0.10 * np.exp(-((latg - 4) / 9) ** 2) - 0.06 * np.exp(-((np.abs(latg) - 25) / 8) ** 2)
        cl = smoothstep(0.56, 0.78, n + band)
        lon_g = np.linspace(-180, 180, cw)[None, :]
        dist = np.degrees(np.arccos(np.clip(ll2vec(latg + 0 * lon_g, lon_g + 0 * latg) @ self.U, -1, 1)))
        cl *= smoothstep(4.0, 11.0, dist)                             # a clear sky over the region
        self.clouds = pyramid(cl.astype(np.float32), 4)
        cd = periodic_noise(2048, seed + 1, beta=1.75)
        m = smoothstep(0.56, 0.63, cd)
        shade = 1 - 0.30 * cv2.GaussianBlur(np.roll(m, 16, axis=0), (0, 0), 10) * (1 - m * 0.5)
        self.deck = np.dstack([m, shade]).astype(np.float32)          # alpha, shading
        # stars
        rng = np.random.RandomState(seed + 2)
        st = np.zeros((H, W), np.float32)
        n_st = 1400
        xs_, ys_ = rng.randint(0, W, n_st), rng.randint(0, H, n_st)
        st[ys_, xs_] = rng.exponential(0.25, n_st).clip(0, 1.6)
        self.stars = cv2.GaussianBlur(st, (0, 0), 0.8)[..., None] * np.array([0.9, 0.95, 1.0], np.float32) * 3
        # sun: lights South America from the north-east, mid-morning
        self.sun = unit(ll2vec(lat + 8, lon + 30))
        # camera end = first frame of the flyover
        self.cam_end = self.fly_cam(0.0)
        st_ll = g.get("start", [lat + 14, lon - 22])
        self.n_start = ll2vec(*st_ll)
        self.d_start = g.get("d_start", 4.2) * R_E
        self.fov_start = g.get("fov_start", 50)
        # pixel grid
        self.px = ((np.arange(W) + 0.5) / W * 2 - 1).astype(np.float32)[None, :]
        self.py = (1 - (np.arange(H) + 0.5) / H * 2).astype(np.float32)[:, None]

    @staticmethod
    def _flyover_look(c):
        """Same colour treatment the flyover shader applies to Sentinel-2 (without hill shading)."""
        c = np.power(np.maximum(c, 0), 1.10) * 1.18
        l = c @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        return np.clip(l[..., None] + (c - l[..., None]) * 1.22, 0, 1).astype(np.float32)

    # ------------------------------------------------------------ cameras
    def local_to_ecef(self, p, direction=False):
        """Flyover local coords (grid x, grid y, z up; z relative to the target's ground with the
        flyover's curvature drop) -> ECEF."""
        de, dn = self.G @ np.asarray(p[:2], float)
        if direction:
            return unit(de * self.E + dn * self.N + p[2] * self.U)
        h = p[2] + (p[0] ** 2 + p[1] ** 2) / (2 * R_E)
        q = self.T0 + de * self.E + dn * self.N
        return unit(q) * (self.Rg + h)

    def fly_cam(self, t):
        eye, f, r, up, fov = self.fly.camera(t)
        return dict(eye=self.local_to_ecef(eye), f=self.local_to_ecef(f, True), up=self.local_to_ecef(up, True), fov=fov)

    def camera(self, t):
        if t >= self.T - self.xfade:
            return self.fly_cam(t - (self.T - self.xfade)) if t > self.T - self.xfade else self.cam_end
        ce = self.cam_end
        u = t / (self.T - self.xfade)
        # altitude: log-interpolated, slow at the start (the globe turns), fast in the middle, settling at the end
        h0 = self.d_start - self.Rg; h1 = np.linalg.norm(ce["eye"]) - self.Rg
        k = ease_in_out(u) ** 1.35 * 0.92 + 0.08 * u
        h = math.exp(math.log(h0) + (math.log(h1) - math.log(h0)) * k)
        # ground point under the camera: from the start point to the flyover's eye
        n = slerp(self.n_start, ce["eye"], ease_in_out(float(smoothstep(0.0, 0.62, u))))
        eye = n * (self.Rg + h)
        # aim: the Earth's centre at first, the target (then the flyover's aim) as we get close
        w = float(smoothstep(0.12, 0.62, u))
        aim_far = np.zeros(3)
        aim_near = ce["eye"] + ce["f"] * np.linalg.norm(ce["eye"] - self.T0)
        aim = aim_far * (1 - w) + aim_near * w
        f = unit(aim - eye)
        # up: celestial north at first, the flyover's up at the end
        up_hint = unit(slerp(np.array([0, 0, 1.0]), ce["up"], float(smoothstep(0.30, 0.95, u))))
        r = unit(np.cross(f, up_hint)); up = np.cross(r, f)
        fov = self.fov_start + (ce["fov"] - self.fov_start) * smoothstep(0.2, 1.0, u)
        return dict(eye=eye, f=f, up=up, fov=fov)

    # ------------------------------------------------------------ render
    def _sample_equirect(self, pyr, lat, lon, level):
        lv = int(np.clip(level, 0, len(pyr) - 1))
        img = pyr[lv]; h, w = img.shape[:2]
        mx = ((lon + 180) / 360 * w - 0.5).astype(np.float32)
        my = ((90 - lat) / 180 * h - 0.5).astype(np.float32)
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def _draw(self, t):
        cam = self.camera(t)
        eye, f, up, fov = cam["eye"], cam["f"], cam["up"], cam["fov"]
        r = unit(np.cross(f, up))
        ty_ = math.tan(math.radians(fov) / 2); tx_ = ty_ * W / H
        d = (f[None, None, :] + (self.px * tx_)[..., None] * r[None, None, :] + (self.py * ty_)[..., None] * up[None, None, :])
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        d = d.astype(np.float32)
        C = eye.astype(np.float64); Rg = self.Rg
        b = d.astype(np.float64) @ C                                   # (H, W), float64: big numbers cancel
        c = float(C @ C - Rg * Rg)
        disc = b * b - c
        hit = disc > 0
        s = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), 0)
        P = (C[None, None, :] + d * s[..., None]).astype(np.float32)
        nrm = P / Rg
        lat = np.degrees(np.arcsin(np.clip(nrm[..., 2], -1, 1)))
        lon = np.degrees(np.arctan2(nrm[..., 1], nrm[..., 0]))
        alt = float(np.linalg.norm(C) - Rg)
        gsd = alt * 2 * ty_ / H                                        # metres per pixel under the camera
        # Blue Marble (colour-matched to the Sentinel look, more so near the target)
        lv = math.log2(max(gsd, 1) / (2 * math.pi * R_E / self.bm[0].shape[1]))
        col = self._sample_equirect(self.bm, lat, lon, lv)
        cosd = np.clip(nrm @ self.U.astype(np.float32), -1, 1)
        ang = np.arccos(cosd) * R_E                                    # ground distance to the target (m)
        wm = smoothstep(2.5e6, 4e5, ang)[..., None]
        col = col * (1 - wm) + np.clip(col * self.bm_gain + self.bm_off, 0, 1) * wm
        # regional Sentinel-2 mosaic
        if self.reg is not None:
            ri = self.reg_info
            lvr = math.log2(max(gsd, 1) / (ri["res_deg"] * 111320)) + 0.3
            pyr = self.reg[int(np.clip(lvr, 0, len(self.reg) - 1))]
            n_px = pyr.shape[0]; res = (ri["lon1"] - ri["lon0"]) / n_px
            mx = ((lon - ri["lon0"]) / res - 0.5).astype(np.float32)
            my = ((ri["lat1"] - lat) / res - 0.5).astype(np.float32)
            rs = cv2.remap(pyr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ed = np.minimum.reduce([lon - ri["lon0"], ri["lon1"] - lon, lat - ri["lat0"], ri["lat1"] - lat])
            wr = (smoothstep(0.05, 0.9, ed) * np.clip(rs[..., 3] * 1.05 - 0.02, 0, 1))[..., None]
            col = col * (1 - wr) + rs[..., :3] / np.maximum(rs[..., 3:], 0.05) * wr
        # Sentinel-2 patch around the target
        near = ang < self.half_far * 1.45
        if near.any():
            v = P[near].astype(np.float64) - self.T0
            e_, n_ = v @ self.E, v @ self.N
            gx, gy = self.Ginv @ np.stack([e_, n_])
            lvs = math.log2(max(gsd, 1) / 40.0) + 0.3
            pyr = self.sf[int(np.clip(lvs, 0, len(self.sf) - 1))]
            n_px = pyr.shape[0]; res = 2 * self.half_far / n_px
            mx = ((gx + self.half_far) / res - 0.5).astype(np.float32)
            my = ((self.half_far - gy) / res - 0.5).astype(np.float32)
            m = len(mx); k = -(-m // 1024) * 1024                     # remap wants < 32767 rows: fold to 2-D
            mx2 = np.pad(mx, (0, k - m)).reshape(-1, 1024); my2 = np.pad(my, (0, k - m)).reshape(-1, 1024)
            sc = cv2.remap(pyr, mx2, my2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:m]
            edge = np.maximum(np.abs(gx), np.abs(gy))
            ws = smoothstep(self.half_far * 0.97, self.half_far * 0.72, edge)[:, None].astype(np.float32)
            col[near] = col[near] * (1 - ws) + sc * ws
        # clouds on the globe (fade out as we get low, the screen-space layer takes over)
        lvc = math.log2(max(gsd, 1) / (2 * math.pi * R_E / self.clouds[0].shape[1]))
        cl = self._sample_equirect(self.clouds, lat, lon, lvc)[..., None] if self.clouds[0].ndim == 2 else None
        cl = cl * float(smoothstep(6e5, 2.5e6, alt))
        # lighting
        mu_s = nrm @ self.sun.astype(np.float32)
        light = (0.30 + 0.85 * np.clip(mu_s, 0, 1) ** 0.75)[..., None]
        light = np.maximum(light, 0.30)
        lit_far = float(smoothstep(4e5, 3e6, alt))                       # no visible shading change up close
        light = light * lit_far + 1.0 * (1 - lit_far)
        col = col * light
        col = col * (1 - cl * 0.92) + cl * 0.97 * light
        # atmosphere: fresnel haze on the disk, rim glow off it
        mu_v = np.clip(-(d * nrm).sum(-1), 0, 1)
        sky = np.array([0.42, 0.62, 1.0], np.float32)
        hz = ((1 - mu_v) ** 4 * 0.5)[..., None] * float(smoothstep(2e5, 2.5e6, alt))
        col = col * (1 - hz) + sky * hz * np.clip(light, 0.4, 1.2)
        # limb anti-aliasing and glow
        Dmin = np.sqrt(np.maximum(float(C @ C) - b * b, 0)).astype(np.float32)   # closest approach of each ray
        pix = max(float(np.linalg.norm(C)) * 2 * ty_ / H * 0.6, 1.0)
        cov = np.clip((Rg - Dmin) / pix + 0.5, 0, 1) * (b < 0)
        cov = cov[..., None].astype(np.float32)
        glow = np.exp(-np.maximum(Dmin - Rg, 0) / (0.018 * R_E))[..., None] * (b < 0)[..., None]
        sun_side = np.clip(0.35 + 0.65 * ((d @ self.sun.astype(np.float32)) * 0.5 + 0.5), 0, 1)[..., None]
        b = b.astype(np.float32)
        space = self.stars * (1 - np.clip(glow * 3, 0, 1)) + sky * glow * 0.85 * sun_side
        img = col * cov + space * (1 - cov)
        return img.astype(np.float32), alt

    def _wisps(self, img, t, alt):
        """Cloud deck we fall through: an endless zoom of three octave layers around a widening hole that
        keeps the target (the sharp Sentinel-2 patch) in view and hides the blurry globe texture around it."""
        a = float(smoothstep(3.0e6, 1.2e6, alt) * smoothstep(1.4e5, 3.5e5, alt)) * self.wisp_amount
        if a <= 0.01: return img
        z = math.log2(3e6 / max(alt, 1e4)) * 1.5
        p = z % 1.0
        ar = W / H
        rr = np.sqrt((self.px * ar) ** 2 + self.py ** 2)
        r_h = 0.5625 * 0.80 * self.half_far / (0.325 * max(alt, 1e4))   # screen radius of the sharp patch
        hole = smoothstep(0.18, 0.62, rr)[..., None]
        out = img
        base = np.zeros((H, W, 1), np.float32); col = np.zeros((H, W, 3), np.float32)
        for j in range(3):
            q = (p + j) / 3
            sc = 0.5 * 2 ** (p + j)
            wgt = math.sin(math.pi * q) ** 1.5
            ang = 0.6 * (j - 1) + 0.04 * t
            c_, s_ = math.cos(ang) * sc, math.sin(ang) * sc
            M = np.array([[c_, -s_, W / 2 - (c_ * 1024 - s_ * 1024) + 300 * j], [s_, c_, H / 2 - (s_ * 1024 + c_ * 1024) - 170 * j]], np.float32)
            L = cv2.warpAffine(self.deck, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            m = L[..., :1] * wgt
            col = col * (1 - m) + np.array([0.98, 0.985, 1.0], np.float32) * L[..., 1:2] * m
            base = base + m * (1 - base)
        # outside the hole the deck is thick (a soft white floor under the puffs), inside it thins out
        floor = 0.0 * hole
        m = np.clip(base * 0.95 + floor * (1 - base), 0, 1) * hole * a
        c = col + np.array([0.90, 0.92, 0.96], np.float32) * (1 - base) * 1.0
        return out * (1 - m) + np.clip(c, 0, 1) * m

    def frame(self, t, subs=1, shutter=0.0):
        acc = None
        for k in range(subs):
            tt = t - shutter * k / max(subs - 1, 1)
            img, alt = self._draw(max(tt, 0.0))
            img = self._wisps(img, tt, alt)
            acc = img if acc is None else acc + img
        return np.clip(acc / subs, 0, 1)


if __name__ == "__main__":
    from flyover import Flyover
    cfgp = sys.argv[1]
    cfg = json.load(open(cfgp))
    fly = Flyover(cfgp)
    g = Globe(fly, cfg.get("globe"))
    out = os.path.join(os.path.dirname(os.path.abspath(cfgp)), cfg["name"], "build"); os.makedirs(out, exist_ok=True)
    ts = [float(x) for x in sys.argv[sys.argv.index("--stills") + 1:]] if "--stills" in sys.argv else [0, 1, 2, 3, 3.8]
    import time
    for t in ts:
        t0 = time.time()
        img = g.frame(t)
        if t >= g.T - g.xfade:
            fa = fly.frame(t - (g.T - g.xfade))
            u = (t - (g.T - g.xfade)) / g.xfade
            img = img * (1 - u) + fa * u
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(f"{out}/globe_{t:05.2f}.png")
        alt = np.linalg.norm(g.camera(t)["eye"]) - g.Rg
        print(f"t={t:.2f} alt={alt / 1000:.0f} km ({time.time() - t0:.1f}s)", flush=True)
