#!/usr/bin/env python3
"""Mesas grandes - "Ultima chamada" 9:16 ad, ~22 s.

Real store footage (2 phone videos + photos), no generative imagery.
- In-store "20%" hang tags are removed (tracked clone fill) so they do not
  contradict the 25% offer.
- Shots are reframed with slow camera moves, colour-matched, and the offer is
  laid out as animated typography synced to the narration.

Usage:
  python3 render.py                 # full render -> build/video.mp4 (no audio)
  python3 render.py --stills 1 3 5  # PNG stills at those times -> build/stills/
"""
import os, sys, math, subprocess, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC, BUILD = f"{ROOT}/src", f"{ROOT}/build"
W, H, FPS = 1080, 1920, 30
DUR = 22.0
NF = int(round(DUR * FPS))
cv2.setNumThreads(4)

# ----------------------------------------------------------------- helpers
def clamp01(x): return np.clip(x, 0.0, 1.0)
def smooth(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def ease_out_cubic(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def ease_in_out(x): x = min(max(x, 0.0), 1.0); return 0.5 - 0.5 * math.cos(math.pi * x)
def ease_out_back(x, k=1.70158):
    x = min(max(x, 0.0), 1.0); x -= 1; return 1 + (k + 1) * x ** 3 + k * x ** 2
def lerp(a, b, t): return a + (b - a) * t

# ----------------------------------------------------------- narration map
# (source_start, source_end, output_start) for each narration chunk; the same
# table is used by audio.py so text and voice stay locked together.
VO_CHUNKS = json.load(open(f"{ROOT}/vo_chunks.json"))["chunks"]
WORDS = json.load(open(f"{ROOT}/vo/words.json"))          # [s, e, word] in source time

def vo_out(s):
    for s0, s1, o in VO_CHUNKS:
        if s0 - 1e-6 <= s < s1: return o + (s - s0)
    s0, s1, o = min(VO_CHUNKS, key=lambda c: min(abs(s - c[0]), abs(s - c[1])))
    return o + (min(max(s, s0), s1) - s0)

def word_time(word, nth=0, offset=0.0):
    """Output time of the nth occurrence of a narration word (prefix match)."""
    k = 0
    for s, e, w in WORDS:
        if w.lower().strip(".,!?:%") == word.lower():
            if k == nth:
                # pick the chunk by the word's midpoint (whisper starts can fall in the
                # pause before a chunk), then clamp the start into that chunk
                mid = 0.5 * (s + e)
                for s0, s1, o in VO_CHUNKS:
                    if s0 <= mid < s1: return o + max(s, s0, 0.17) - s0 + offset
                return vo_out(max(s, 0.17)) + offset
            k += 1
    raise KeyError(word)

# --------------------------------------------------------------- footage
def load_video(name):
    path = f"{SRC}/video_{name}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 1280, 720, 3)

VIDEOS = {}
def video(name):
    if name not in VIDEOS: VIDEOS[name] = load_video(name)
    return VIDEOS[name]

# ------------------------------------------------- "20%" hang-tag removal
def track_shift(g0, g1, box):
    """Median motion of the area around box between two grey frames."""
    x0, y0, x1, y1 = box
    h, w = g0.shape
    rx0, ry0 = max(0, int(x0) - 90), max(0, int(y0) - 90)
    rx1, ry1 = min(w, int(x1) + 90), min(h, int(y1) + 90)
    if rx1 - rx0 < 40 or ry1 - ry0 < 40: return 0.0, 0.0
    mask = np.zeros_like(g0); mask[ry0:ry1, rx0:rx1] = 255
    pts = cv2.goodFeaturesToTrack(g0, 80, 0.01, 6, mask=mask)
    if pts is None or len(pts) < 6:
        (dx, dy), _ = cv2.phaseCorrelate(g0[ry0:ry1, rx0:rx1].astype(np.float32),
                                         g1[ry0:ry1, rx0:rx1].astype(np.float32))
        return dx, dy
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 4: return 0.0, 0.0
    d = (nxt - pts).reshape(-1, 2)[ok]
    return float(np.median(d[:, 0])), float(np.median(d[:, 1]))

def clone_fill(img, box, dx, dy, pad=6, feather=5, ymax=None):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    if ymax is not None: y1 = min(y1, ymax)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if X1 <= X0 or Y1 <= Y0: return
    sx0, sy0 = X0 + dx, Y0 + dy
    sx1, sy1 = X1 + dx, Y1 + dy
    if sx0 < 0 or sy0 < 0 or sx1 > w or sy1 > h:
        m = np.zeros(img.shape[:2], np.uint8); m[Y0:Y1, X0:X1] = 255
        img[:] = cv2.inpaint(img, m, 7, cv2.INPAINT_TELEA); return
    m = np.zeros((Y1 - Y0 + 2 * feather, X1 - X0 + 2 * feather), np.float32)
    m[feather:-feather, feather:-feather] = 1
    m = cv2.GaussianBlur(m, (0, 0), feather / 2)[feather:-feather, feather:-feather]
    # keep the fill fully opaque over the tag itself
    core = np.zeros_like(m); core[pad - 1:m.shape[0] - pad + 1, pad - 1:m.shape[1] - pad + 1] = 1
    m = np.maximum(m, core)[..., None]
    patch = img[sy0:sy1, sx0:sx1].astype(np.float32)
    reg = img[Y0:Y1, X0:X1].astype(np.float32)
    img[Y0:Y1, X0:X1] = np.clip(reg * (1 - m) + patch * m, 0, 255).astype(np.uint8)

def remove_tags(frames, t_first, tags):
    """frames: list of BGR frames starting at source time t_first.
    tags: list of dict(t=ref_time, box=(x0,y0,x1,y1), d=(dx,dy))."""
    if not tags: return frames
    frames = [f.copy() for f in frames]
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    n = len(frames)
    for tg in tags:
        ref = int(round((tg["t"] - t_first) * FPS)); ref = min(max(ref, 0), n - 1)
        boxes = [None] * n
        boxes[ref] = np.array(tg["box"], np.float64)
        for i in range(ref, n - 1):
            dx, dy = track_shift(grey[i], grey[i + 1], boxes[i]); boxes[i + 1] = boxes[i] + [dx, dy, dx, dy]
        for i in range(ref, 0, -1):
            dx, dy = track_shift(grey[i], grey[i - 1], boxes[i]); boxes[i - 1] = boxes[i] + [dx, dy, dx, dy]
        for i in range(n):
            clone_fill(frames[i], boxes[i], *tg["d"], pad=tg.get("pad", 6))
    return frames

# ----------------------------------------------------------- shot list
# video shots: src = (name, s0, s1); cam = zoom (z0,z1) and centre in source px
SHOTS = [
    dict(t0=0.00, t1=2.50, kind="video", src=("a", 0.00, 2.15), z=(1.04, 1.12), c0=(360, 640), c1=(360, 650)),
    dict(t0=2.50, t1=4.00, kind="video", src=("b", 12.70, 14.20), z=(1.13, 1.05), c0=(360, 700), c1=(360, 680),
         tags=[dict(t=12.75, box=(232, 335, 266, 381), d=(0, 50))]),
    dict(t0=4.00, t1=5.00, kind="video", src=("a", 2.25, 3.25), z=(1.05, 1.11), c0=(360, 660), c1=(360, 660),
         tags=[dict(t=2.25, box=(279, 64, 324, 130), d=(0, 76))]),
    dict(t0=5.00, t1=6.00, kind="video", src=("a", 5.10, 6.10), z=(1.11, 1.15), c0=(328, 660), c1=(322, 660)),
    dict(t0=6.00, t1=7.50, kind="video", src=("a", 7.20, 8.70), z=(1.03, 1.09), c0=(360, 640), c1=(360, 640)),
    dict(t0=7.50, t1=9.00, kind="photo", img="img11", hv=(2000, 1840), c0=(760, 1000), c1=(740, 1010)),
    dict(t0=9.00, t1=11.50, kind="video", src=("b", 0.00, 2.20), z=(1.09, 1.15), c0=(392, 660), c1=(388, 650),
         tags=[dict(t=0.05, box=(0, 133, 63, 205), d=(64, 0))]),
    dict(t0=11.50, t1=13.50, kind="photo", img="img7", hv=(2000, 1860), c0=(750, 1000), c1=(760, 1010)),
    dict(t0=13.50, t1=15.20, kind="video", src=("b", 2.30, 4.00), z=(1.04, 1.10), c0=(360, 660), c1=(360, 650)),
    dict(t0=15.20, t1=17.00, kind="video", src=("a", 9.20, 11.00), z=(1.04, 1.10), c0=(360, 660), c1=(360, 660)),
    dict(t0=17.00, t1=18.10, kind="video", src=("a", 12.80, 13.88), z=(1.03, 1.08), c0=(360, 640), c1=(360, 640)),
    dict(t0=18.10, t1=22.00, kind="photo", img="img12_clean", hv=(1770, 2000), c0=(770, 1070), c1=(790, 1000)),
]

# ------------------------------------------------------------- photos
def clean_img12():
    im = cv2.imread(f"{SRC}/img12.jpg")
    clone_fill(im, (1252, 394, 1339, 485), 0, -110, pad=8, feather=7)
    clone_fill(im, (1556, 330, 1598, 418), 0, -92, pad=8, feather=7)
    clone_fill(im, (1437, 472, 1509, 520), 0, -62, pad=7, feather=6, ymax=509)
    m = np.zeros(im.shape[:2], np.uint8); m[505:524, 1430:1516] = 255
    # only the remaining tag pixels (bright, low-saturation) over the throw
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    tagpx = ((hsv[..., 2] > 200) & (hsv[..., 1] < 25)).astype(np.uint8) * 255
    m = cv2.dilate(cv2.bitwise_and(m, tagpx), np.ones((5, 5), np.uint8))
    if m.any(): im = cv2.inpaint(im, m, 5, cv2.INPAINT_TELEA)
    return im

PHOTOS = {}
def photo(name):
    if name not in PHOTOS:
        PHOTOS[name] = clean_img12() if name == "img12_clean" else cv2.imread(f"{SRC}/{name}.jpg")
    return PHOTOS[name]

# --------------------------------------------------- shot preparation
def prepare(shot):
    if shot.get("_ready"): return shot
    if shot["kind"] == "video":
        name, s0, s1 = shot["src"]
        v = video(name)
        i0 = max(0, int(math.floor(s0 * FPS)) - 1)
        i1 = min(len(v) - 1, int(math.ceil(s1 * FPS)) + 2)
        frames = list(v[i0:i1 + 1])
        frames = remove_tags(frames, i0 / FPS, shot.get("tags", []))
        shot["frames"], shot["i0"] = frames, i0
        shot["speed"] = (s1 - s0) / (shot["t1"] - shot["t0"])
        shot["flows"] = {}
        mid = frames[len(frames) // 2]
    else:
        mid = photo(shot["img"])
    shot["wb"] = wb_gains(mid)
    shot["_ready"] = True
    return shot

DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def src_frame(shot, s):
    fr = shot["frames"]
    f = s * FPS - shot["i0"]
    f = min(max(f, 0), len(fr) - 1.001)
    i = int(math.floor(f)); a = f - i
    if abs(shot["speed"] - 1) < 0.05 or a < 0.04: return fr[int(round(f))]
    if a > 0.96: return fr[i + 1]
    if i not in shot["flows"]:
        g0 = cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY); g1 = cv2.cvtColor(fr[i + 1], cv2.COLOR_BGR2GRAY)
        shot["flows"][i] = (DIS.calc(g0, g1, None), DIS.calc(g1, g0, None))
    f01, f10 = shot["flows"][i]
    h, w = fr[i].shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    w0 = cv2.remap(fr[i], gx - a * f01[..., 0], gy - a * f01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w1 = cv2.remap(fr[i + 1], gx - (1 - a) * f10[..., 0], gy - (1 - a) * f10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(w0, 1 - a, w1, a, 0)

def wb_gains(bgr):
    x = bgr.astype(np.float32) / 255
    lum = x.mean(axis=2)
    m = (lum > 0.08) & (lum < 0.92)
    mean = np.array([x[..., c][m].mean() for c in range(3)])  # B,G,R
    target = np.array([0.94, 1.0, 1.035])                      # slightly warm neutral
    g = (target * mean.mean() / mean) ** 0.45
    g = np.clip(g, 0.92, 1.08)
    L = (x @ np.array([0.114, 0.587, 0.299]))[m].mean()
    e = np.clip((0.52 / L) ** 0.35, 0.9, 1.1)
    return (g * e).astype(np.float32)

def render_base(shot, t, punch=True):
    """Shot frame at output time t, as float32 RGB 0..1 at W x H."""
    u = (t - shot["t0"]) / (shot["t1"] - shot["t0"])
    e = ease_in_out(u) * 0.75 + u * 0.25
    if shot["kind"] == "video":
        name, s0, s1 = shot["src"]
        img = src_frame(shot, s0 + (s1 - s0) * u)
        z = lerp(*shot["z"], e)
        cx, cy = lerp(shot["c0"][0], shot["c1"][0], e), lerp(shot["c0"][1], shot["c1"][1], e)
        hv = 1280 / z
    else:
        img = photo(shot["img"])
        hv = lerp(*shot["hv"], e)
        cx, cy = lerp(shot["c0"][0], shot["c1"][0], e), lerp(shot["c0"][1], shot["c1"][1], e)
    # punch-in at the cut
    if punch:
        p = min(1.0, (t - shot["t0"]) / 0.32)
        hv /= 1 + 0.045 * (1 - ease_out_cubic(p))
    ih, iw = img.shape[:2]
    wv = hv * W / H
    cx = min(max(cx, wv / 2), iw - wv / 2); cy = min(max(cy, hv / 2), ih - hv / 2)
    s = H / hv
    M = np.array([[s, 0, W / 2 - s * cx], [0, s, H / 2 - s * cy]], np.float32)
    interp = cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA
    if s < 1:  # pre-shrink photos for clean downsampling
        f = s * 1.25
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        M[:, :2] /= f
        interp = cv2.INTER_LANCZOS4
    out = cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT)
    out = out.astype(np.float32) / 255 * shot["wb"]
    if shot["kind"] == "video":  # recover detail after the 1.5x+ upscale
        bl = cv2.GaussianBlur(out, (0, 0), 1.3)
        out = out + 0.45 * (out - bl)
    return cv2.cvtColor(clamp01(out), cv2.COLOR_BGR2RGB)

# ---------------------------------------------------------------- grade
YY = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
XX = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
VIGN = 1 - 0.20 * clamp01(((XX - 0.5) ** 2 * 1.4 + (YY - 0.5) ** 2) * 2.2) ** 1.6
def grade(rgb):
    x = rgb
    x = x - 0.028 * np.sin(2 * np.pi * x)                     # gentle S-curve
    lum = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    x = lum[..., None] + (x - lum[..., None]) * 1.08            # saturation
    x = x * np.array([1.012, 1.0, 0.975], np.float32)          # warmth
    return clamp01(x * VIGN)

# ---------------------------------------------------------- typography
FD = "/usr/share/fonts/opentype/inter"
FONTS = {
    "black": f"{FD}/InterDisplay-Black.otf", "xbold": f"{FD}/InterDisplay-ExtraBold.otf",
    "bold": f"{FD}/InterDisplay-Bold.otf", "semi": f"{FD}/InterDisplay-SemiBold.otf",
    "med": f"{FD}/InterDisplay-Medium.otf",
    "serif_it": f"{ROOT}/fonts/PlayfairDisplay-600-italic.ttf",
    "serif_it4": f"{ROOT}/fonts/PlayfairDisplay-400-italic.ttf",
}
WHITE = (255, 255, 255); RED = (226, 45, 38); GOLD = (236, 206, 150); INK = (24, 20, 18)
SS = 2  # supersampling for crisp edges

def _font(name, size): return ImageFont.truetype(FONTS[name], size * SS)

def text_size(text, font, size, tracking=0):
    f = _font(font, size)
    if tracking == 0:
        l, t, r, b = f.getbbox(text); return (r - l) / SS
    return sum(f.getlength(ch) for ch in text) / SS + tracking * (len(text) - 1)

def sprite_text(text, font, size, color=WHITE, tracking=0, shadow=0.55, maxw=None, box=None):
    """Returns premultiplied RGBA float32 sprite (with baked soft shadow) and its anchor offset.
    box: dict(fill=(r,g,b), padx, pady, radius) draws a pill/bar behind the text."""
    if maxw:
        while text_size(text, font, size, tracking) > maxw and size > 10: size -= 2
    f = _font(font, size)
    asc, desc = f.getmetrics()
    tw = text_size(text, font, size, tracking) * SS
    padx = (box["padx"] if box else 0) * SS; pady = (box["pady"] if box else 0) * SS
    margin = int(size * SS * 0.35) + 8
    cw = int(tw + 2 * padx + 2 * margin); ch = int(asc + desc + 2 * pady + 2 * margin)
    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ox, oy = margin + padx, margin + pady
    if box:
        # optical vertical centring on cap height
        d.rounded_rectangle([margin, margin, cw - margin, ch - margin], radius=box["radius"] * SS, fill=box["fill"] + (255,))
    if tracking == 0:
        l = f.getbbox(text)[0]
        d.text((ox - l, oy), text, font=f, fill=color + (255,))
    else:
        x = ox
        for chh in text:
            d.text((x, oy), chh, font=f, fill=color + (255,)); x += f.getlength(chh) + tracking * SS
    a = np.asarray(layer).astype(np.float32) / 255
    a = cv2.resize(a, (cw // SS, ch // SS), interpolation=cv2.INTER_AREA)
    rgb, al = a[..., :3], a[..., 3:]
    pm = np.concatenate([rgb * al, al], axis=2)
    if shadow:
        sh = cv2.GaussianBlur(al[..., 0], (0, 0), max(2.0, size * 0.07))
        sh = np.roll(sh, int(size * 0.035) + 1, axis=0) * shadow
        sa = sh[..., None]
        out_a = pm[..., 3:] + sa * (1 - pm[..., 3:])
        out_rgb = pm[..., :3]  # shadow colour is black
        pm = np.concatenate([out_rgb, out_a], axis=2)
    return pm.astype(np.float32)

def blit(canvas, spr, cx, cy, scale=1.0, alpha=1.0):
    if alpha <= 0.003 or scale <= 0.01: return
    sh, sw = spr.shape[:2]
    dw, dh = sw * scale, sh * scale
    x0, y0 = int(math.floor(cx - dw / 2)) - 2, int(math.floor(cy - dh / 2)) - 2
    x1, y1 = int(math.ceil(cx + dw / 2)) + 2, int(math.ceil(cy + dh / 2)) + 2
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if X1 <= X0 or Y1 <= Y0: return
    M = np.array([[scale, 0, cx - dw / 2 - X0], [0, scale, cy - dh / 2 - Y0]], np.float32)
    s = cv2.warpAffine(spr, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    reg = canvas[Y0:Y1, X0:X1]
    a = s[..., 3:] * alpha
    canvas[Y0:Y1, X0:X1] = reg * (1 - a) + s[..., :3] * alpha

class El:
    """A timed sprite with in/out animation."""
    def __init__(self, spr, cx, cy, t_in, t_out, anim="rise", dur_in=0.22, out="fade", dur_out=0.14):
        self.spr, self.cx, self.cy = spr, cx, cy
        self.t_in, self.t_out, self.anim, self.dur_in, self.out, self.dur_out = t_in, t_out, anim, dur_in, out, dur_out
    def draw(self, canvas, t, extra_scale=1.0, dy=0.0):
        if t < self.t_in or t >= self.t_out: return
        p = (t - self.t_in) / self.dur_in
        q = (self.t_out - t) / self.dur_out if self.out == "fade" else 1.0
        alpha = min(1.0, q)
        y, sc = self.cy, 1.0
        if self.anim == "rise":
            k = ease_out_cubic(p); alpha *= smooth(p * 1.4); y += (1 - k) * 34
        elif self.anim == "pop":
            k = ease_out_back(p, 2.2); alpha *= smooth(p * 2.5); sc = 0.55 + 0.45 * k
        elif self.anim == "slam":
            k = ease_out_cubic(p); alpha *= smooth(p * 3); sc = 1.0 + 0.55 * (1 - k)
        elif self.anim == "fade":
            alpha *= smooth(p)
        elif self.anim == "cut":
            pass
        blit(canvas, self.spr, self.cx, y + dy, sc * extra_scale, alpha)

def words_line(words, font, size, cx, cy, times, t_out, color=WHITE, anim="pop", gap=None, tracking=0, colors=None, **kw):
    """Lay out words on one centred line; each word pops in at its own time."""
    gap = gap if gap is not None else size * 0.26
    sprs = [sprite_text(w, font, size, (colors[i] if colors else color), tracking) for i, w in enumerate(words)]
    widths = [text_size(w, font, size, tracking) for w in words]
    total = sum(widths) + gap * (len(words) - 1)
    x = cx - total / 2
    els = []
    for w, spr, wd, tt in zip(words, sprs, widths, times):
        els.append(El(spr, x + wd / 2, cy, tt, t_out, anim, **kw)); x += wd + gap
    return els

def pill(text, size, fill=RED, color=WHITE, font="black", padx=None, pady=None, tracking=0, radius=None):
    padx = padx if padx is not None else size * 0.55
    pady = pady if pady is not None else size * 0.22
    return sprite_text(text, font, size, color, tracking, shadow=0.35,
                       box=dict(fill=fill, padx=padx, pady=pady, radius=radius or (size * 0.5 + pady)))

def build_elements():
    E = []
    T = word_time
    # persistent "ultima chamada" badge (hidden while the big slam is on screen and on the end card)
    badge = pill("ÚLTIMA CHAMADA", 37, tracking=3, font="bold", padx=28, pady=13)
    E.append(El(badge, W / 2, 268, 0.20, 2.50, "pop", 0.3, out="fade", dur_out=0.08))
    E.append(El(badge, W / 2, 268, 4.05, 18.07, "pop", 0.3))
    # 0-2.5 hook
    t_out = 2.50
    E += words_line(["Sua", "família", "não", "cabe"], "xbold", 100, W / 2, 470,
                    [T("Sua"), T("família"), T("não"), T("cabe")], t_out, anim="pop", dur_in=0.2, dur_out=0.08)
    E += words_line(["mais", "na", "mesa?"], "xbold", 100, W / 2, 590,
                    [T("mais"), T("na"), T("mesa")], t_out, anim="pop", dur_in=0.2, dur_out=0.08)
    # 2.5-4.0 slam
    E.append(El(sprite_text("ÚLTIMA", "black", 205), W / 2, 560, 2.50, 3.97, "slam", 0.2, dur_out=0.1))
    E.append(El(pill("CHAMADA", 150, padx=46, pady=14, radius=26), W / 2, 760, T("chamada"), 3.97, "slam", 0.2, dur_out=0.1))
    # 4.0-6.0 seats
    so = 6.0
    E.append(El(sprite_text("MESAS DE", "bold", 58, tracking=10), W / 2, 400, 4.0, so, "rise", 0.25))
    E += words_line(["8", "a", "10+"], "black", 230, W / 2, 560, [T("8"), T("8") + 0.12, T("10")], so,
                    anim="pop", dur_in=0.22, gap=40, colors=[WHITE, WHITE, WHITE])
    E.append(El(sprite_text("LUGARES", "black", 112, tracking=6), W / 2, 735, T("lugares"), so, "rise", 0.22))
    # 6.0-7.5 premium / 7.5-9.0 receber
    E.append(El(sprite_text("Acabamento", "serif_it", 126), W / 2, 470, 6.03, 7.47, "rise", 0.35))
    E.append(El(sprite_text("PREMIUM", "semi", 62, GOLD, tracking=22), W / 2, 600, 6.18, 7.47, "rise", 0.35))
    E.append(El(sprite_text("pra receber", "serif_it", 104), W / 2, 450, T("receber") - 0.08, 8.97, "rise", 0.32))
    E.append(El(sprite_text("todo mundo", "serif_it", 132, GOLD), W / 2, 580, T("todo"), 8.97, "rise", 0.32))
    # 9.0-11.5 last week of the year
    wo = 11.42
    E.append(El(sprite_text("SÓ NESTA", "bold", 60, tracking=10), W / 2, 410, max(T("Só"), 9.0), wo, "rise", 0.22, dur_out=0.1))
    E.append(El(pill("ÚLTIMA SEMANA", 104, padx=34, pady=12, radius=20), W / 2, 545, T("última", 1), wo, "pop", 0.24, dur_out=0.1))
    E.append(El(sprite_text("DO ANO", "black", 128), W / 2, 690, T("ano"), wo, "pop", 0.24, dur_out=0.1))
    # 11.5-13.5 25% (count-up handled in draw_dynamic)
    E.append(El(sprite_text("DE DESCONTO", "bold", 64, tracking=10), W / 2, 790, 11.62, 13.47, "rise", 0.25, dur_out=0.1))
    E.append(El(pill("À VISTA", 104, padx=40, pady=12, radius=22), W / 2, 935, T("vista"), 13.47, "pop", 0.24, dur_out=0.1))
    # 13.5-17.0 10% / 18x
    to = 16.95
    E.append(El(sprite_text("OU", "bold", 60, tracking=10), W / 2, 355, T("ou", 1), to, "rise", 0.2))
    E.append(El(sprite_text("DE DESCONTO", "bold", 60, tracking=10), W / 2, 705, T("10", 1) + 0.25, to, "rise", 0.25))
    E += words_line(["em", "até", "18x"], "black", 118, W / 2, 840, [T("em"), T("até"), T("18")], to, anim="pop", dur_in=0.2, gap=30)
    E.append(El(pill("SEM JUROS", 92, padx=36, pady=12, radius=20), W / 2, 985, T("sem"), to, "pop", 0.24))
    # 17.0-18.75 reta final
    E.append(El(sprite_text("É A", "bold", 70, tracking=8), W / 2, 450, max(T("É"), 17.0), 18.07, "rise", 0.2, dur_out=0.1))
    E.append(El(sprite_text("RETA", "black", 200), W / 2, 600, max(T("reta"), 17.08), 18.07, "slam", 0.2, dur_out=0.1))
    E.append(El(pill("FINAL", 170, padx=50, pady=10, radius=26), W / 2, 800, T("final"), 18.07, "slam", 0.2, dur_out=0.1))
    # end card 18.75-22
    E.append(El(badge, W / 2, 268, 18.20, DUR + 1, "pop", 0.3))
    E.append(El(sprite_text("GARANTA A SUA", "black", 118, maxw=960), W / 2, 430, T("Garanta"), DUR + 1, "rise", 0.3))
    E.append(El(sprite_text("antes que acabe!", "serif_it", 88, GOLD), W / 2, 555, T("antes"), DUR + 1, "rise", 0.3))
    return E

# end-card offer panel (drawn with a frosted backdrop)
PANEL = (110, 950, 970, 1390)
def build_panel_sprites():
    return dict(
        r1=sprite_text("25% OFF", "black", 118, shadow=0.25), r1b=sprite_text("pagando à vista", "semi", 46, GOLD, shadow=0.25),
        r2=sprite_text("10% OFF", "black", 118, shadow=0.25), r2b=sprite_text("em até 18x sem juros no cartão", "semi", 46, GOLD, shadow=0.25, maxw=800),
        foot=sprite_text("Mesas de 8 a 10+ lugares  •  só na última semana do ano", "med", 37, (235, 228, 218), shadow=0.5, maxw=900),
    )

NUM_CACHE = {}
def num_sprite(n, size=400):
    k = (n, size)
    if k not in NUM_CACHE: NUM_CACHE[k] = sprite_text(f"{n}%", "black", size)
    return NUM_CACHE[k]

def rounded_mask(w, h, r):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1); cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    for cx, cy in [(r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)]:
        cv2.circle(m, (cx, cy), r, 255, -1, lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 0.8)[..., None]

PANEL_MASK = None
def draw_panel(canvas, t, P):
    global PANEL_MASK
    t_in = 18.50
    if t < t_in: return
    p = ease_out_cubic((t - t_in) / 0.45)
    x0, y0, x1, y1 = PANEL
    dy = int((1 - p) * 60)
    y0d, y1d = y0 + dy, y1 + dy
    if PANEL_MASK is None: PANEL_MASK = rounded_mask(x1 - x0, y1 - y0, 40)
    reg = canvas[y0d:y1d, x0:x1]
    blur = cv2.GaussianBlur(reg, (0, 0), 22)
    frosted = blur * 0.42 + np.array([0.05, 0.04, 0.035], np.float32)
    a = PANEL_MASK * p
    canvas[y0d:y1d, x0:x1] = reg * (1 - a) + frosted * a
    # hairline border
    edge = cv2.morphologyEx((PANEL_MASK[..., 0] > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    canvas[y0d:y1d, x0:x1] += edge[..., None] * 0.18 * p
    # divider
    yd = (y0d + y1d) // 2 - 6
    canvas[yd:yd + 2, x0 + 120:x1 - 120] = canvas[yd:yd + 2, x0 + 120:x1 - 120] * (1 - 0.3 * p) + 0.3 * p
    rows = [(P["r1"], y0d + 95, 0.0), (P["r1b"], y0d + 175, 0.08), (P["r2"], yd + 92, 0.16), (P["r2b"], yd + 172, 0.24)]
    for spr, yy, dl in rows:
        q = (t - t_in - 0.12 - dl) / 0.3
        if q > 0: blit(canvas, spr, W / 2, yy + (1 - ease_out_cubic(q)) * 24, 1.0, smooth(q * 1.3))
    q = (t - t_in - 0.5) / 0.35
    if q > 0: blit(canvas, P["foot"], W / 2, y1d + 58, 1.0, smooth(q))

# ------------------------------------------------- shot-level overlays
TOP_G = clamp01(1 - YY * 1920 / 1250) ** 1.35   # (H,1,1) top gradient
def scrim_strength(t):
    """(top gradient strength, full-frame dim)"""
    keys = [  # time, top, dim
        (0.0, 0.55, 0.0), (2.45, 0.55, 0.0), (2.52, 0.55, 0.30), (3.95, 0.55, 0.30), (4.02, 0.60, 0.0),
        (5.95, 0.60, 0.0), (6.02, 0.55, 0.0), (8.95, 0.55, 0.0), (9.02, 0.60, 0.0), (10.85, 0.60, 0.05),
        (11.45, 0.70, 0.45), (11.52, 0.62, 0.36), (13.45, 0.62, 0.36), (13.52, 0.62, 0.28),
        (16.95, 0.62, 0.28), (17.02, 0.55, 0.22), (18.05, 0.55, 0.22), (18.12, 0.62, 0.05), (22.0, 0.62, 0.10)]
    for (ta, a0, d0), (tb, a1, d1) in zip(keys, keys[1:]):
        if ta <= t <= tb:
            u = (t - ta) / (tb - ta); return lerp(a0, a1, u), lerp(d0, d1, u)
    return keys[-1][1], keys[-1][2]

HITS = [2.50, 11.50, 17.00]    # flash + shake moments
def hit_fx(t):
    flash, shake = 0.0, (0.0, 0.0)
    for th in HITS:
        d = t - th
        if 0 <= d < 0.35:
            flash = max(flash, (0.55 if th == 11.50 else 0.35) * math.exp(-d / 0.07))
        if 0 <= d < 0.2:
            amp = 14 * (1 - d / 0.2)
            k = int(d * FPS)
            rng = np.random.RandomState(int(th * 100) + k)
            shake = (rng.uniform(-amp, amp), rng.uniform(-amp, amp))
    return flash, shake

# ---------------------------------------------------------------- frame
ELS = None; PSPR = None
def frame_at(t):
    global ELS, PSPR
    if ELS is None: ELS = build_elements(); PSPR = build_panel_sprites()
    shot = next(s for s in SHOTS if s["t0"] <= t < s["t1"] + 1e-9)
    prepare(shot)
    img = grade(render_base(shot, t))
    top, dim = scrim_strength(t)
    img = img * (1 - top * TOP_G) * (1 - dim)
    flash, (sx, sy) = hit_fx(t)
    if sx or sy:
        M = np.array([[1.03, 0, -W * 0.015 + sx], [0, 1.03, -H * 0.015 + sy]], np.float32)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    canvas = np.ascontiguousarray(img, dtype=np.float32)
    # count-up numbers
    if 11.50 <= t < 13.47:
        p = (t - 11.50) / 0.42
        n = 25 if p >= 1 else int(round(25 * ease_out_cubic(p)))
        sc = 1.0 + 0.35 * (1 - ease_out_cubic(min(1, (t - 11.5) / 0.25)))
        a = min(1.0, (13.47 - t) / 0.1)
        blit(canvas, num_sprite(n, 410), W / 2, 560, sc, a)
    t10 = word_time("10", 1)
    if t10 <= t < 16.95:
        p = (t - t10) / 0.32
        n = 10 if p >= 1 else int(round(10 * ease_out_cubic(p)))
        sc = 1.0 + 0.3 * (1 - ease_out_cubic(min(1, (t - t10) / 0.22)))
        blit(canvas, num_sprite(n, 360), W / 2, 535, sc, smooth((t - t10) / 0.08))
    draw_panel(canvas, t, PSPR)
    for el in ELS: el.draw(canvas, t)
    if flash: canvas = canvas + flash * (1 - canvas) * 0.9
    # grain
    rng = np.random.RandomState(int(t * FPS) + 7)
    g = rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    canvas = canvas + g * 0.008
    return clamp01(canvas)

def to8(x): return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)

def main():
    if "--stills" in sys.argv:
        os.makedirs(f"{BUILD}/stills", exist_ok=True)
        for ts in sys.argv[sys.argv.index("--stills") + 1:]:
            t = float(ts)
            Image.fromarray(to8(frame_at(t))).save(f"{BUILD}/stills/t{t:05.2f}.png")
            print("still", t, flush=True)
        return
    out = f"{BUILD}/video.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                           "-tune", "film", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for i in range(NF):
        t = i / FPS
        ff.stdin.write(to8(frame_at(t)).tobytes())
        if i % 30 == 0: print(f"frame {i}/{NF}", flush=True)
        # free memory of finished shots
        for s in SHOTS:
            if s.get("_ready") and s["t1"] < t - 0.1 and s["kind"] == "video":
                s.pop("frames", None); s.pop("flows", None); s["_ready"] = "done"
    ff.stdin.close(); ff.wait()
    print("wrote", out)

if __name__ == "__main__":
    main()
