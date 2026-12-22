#!/usr/bin/env python3
"""Mesas grandes - "Ultima chamada" 9:16 ad (v2), 23 s.

Real store footage (2 phone videos + photos), no generative imagery.
- In-store "20%" hang tags are removed (tracked clone fill) so they do not
  contradict the 25% offer.
- Hook: two black/yellow caution tapes crossed over the table on frame 0; one
  flies off and the other becomes the fixed scrolling tape at the top
  ("ULTIMA CHAMADA / ATE 25% OFF / 18X SEM JUROS") for the whole video.
- A 5-table collage ("varios modelos") and animated offer typography synced
  to the narration. Brand accents in yellow/black.

Usage:
  python3 render.py                 # full render -> build/video.mp4 (no audio)
  python3 render.py --stills 1 3 5  # PNG stills at those times -> build/stills/
"""
import os, sys, math, subprocess, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC, BUILD = f"{ROOT}/src", f"{ROOT}/build"
CFG = json.load(open(os.path.join(ROOT, os.environ.get("MESAS_VO", "vo_chunks.json"))))   # MESAS_VO: alternative narration map
W, H, FPS = 1080, 1920, 30
DUR = CFG["dur"]
NF = int(round(DUR * FPS))
cv2.setNumThreads(4)

# ----------------------------------------------------------------- helpers
def clamp01(x): return np.clip(x, 0.0, 1.0)
def smooth(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def ease_out_cubic(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def ease_in_out(x): x = min(max(x, 0.0), 1.0); return 0.5 - 0.5 * math.cos(math.pi * x)
def ease_in_out_cubic(x):
    x = min(max(x, 0.0), 1.0); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def ease_out_back(x, k=1.70158):
    x = min(max(x, 0.0), 1.0); x -= 1; return 1 + (k + 1) * x ** 3 + k * x ** 2
def lerp(a, b, t): return a + (b - a) * t

# ----------------------------------------------------------- narration map
# (source_start, source_end, output_start) for each narration chunk; the same
# table is used by audio.py so text and voice stay locked together.
VO_CHUNKS = CFG["chunks"]
WORDS = json.load(open(f"{ROOT}/{CFG['words']}"))          # [s, e, word] in source time

def vo_out(s):
    for s0, s1, o in VO_CHUNKS:
        if s0 - 1e-6 <= s < s1: return o + (s - s0)
    s0, s1, o = min(VO_CHUNKS, key=lambda c: min(abs(s - c[0]), abs(s - c[1])))
    return o + (min(max(s, s0), s1) - s0)

def word_time(word, nth=0, offset=0.0):
    """Output time of the nth occurrence of a narration word (exact match)."""
    k = 0
    for s, e, w in WORDS:
        if w.lower().strip(".,!?:%") == word.lower():
            if k == nth:
                # pick the chunk by the word's midpoint (whisper starts can fall in the
                # pause before a chunk), then clamp the start into that chunk
                mid = 0.5 * (s + e)
                for s0, s1, o in VO_CHUNKS:
                    if s0 <= mid < s1: return o + max(s, s0) - s0 + offset
                return vo_out(s) + offset
            k += 1
    raise KeyError(word)

# --------------------------------------------------------------- footage
def load_video(name):
    cmd = ["ffmpeg", "-v", "error", "-i", f"{SRC}/video_{name}.mp4", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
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
    sx0, sy0, sx1, sy1 = X0 + dx, Y0 + dy, X1 + dx, Y1 + dy
    if sx0 < 0 or sy0 < 0 or sx1 > w or sy1 > h:
        m = np.zeros(img.shape[:2], np.uint8); m[Y0:Y1, X0:X1] = 255
        img[:] = cv2.inpaint(img, m, 7, cv2.INPAINT_TELEA); return
    m = np.zeros((Y1 - Y0 + 2 * feather, X1 - X0 + 2 * feather), np.float32)
    m[feather:-feather, feather:-feather] = 1
    m = cv2.GaussianBlur(m, (0, 0), feather / 2)[feather:-feather, feather:-feather]
    core = np.zeros_like(m); core[pad - 1:m.shape[0] - pad + 1, pad - 1:m.shape[1] - pad + 1] = 1
    m = np.maximum(m, core)[..., None]
    patch = img[sy0:sy1, sx0:sx1].astype(np.float32)
    reg = img[Y0:Y1, X0:X1].astype(np.float32)
    img[Y0:Y1, X0:X1] = np.clip(reg * (1 - m) + patch * m, 0, 255).astype(np.uint8)

def remove_tags(frames, t_first, tags):
    """frames: list of BGR frames starting at source time t_first.
    tags: list of dict(t=ref_time, box=(x0,y0,x1,y1), d=(dx,dy)) measured at t."""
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

# Known tag positions per source video (measured on full-res frames)
TAGS_B6 = [dict(t=12.75, box=(232, 335, 266, 381), d=(0, 50))]
TAGS_A2 = [dict(t=2.25, box=(279, 64, 324, 130), d=(0, 76))]
TAGS_B1 = [dict(t=0.05, box=(0, 133, 63, 205), d=(64, 0))]

# ----------------------------------------------------------- shot list
# video: src=(name, s0, s1); z=zoom (start,end); c0/c1 = centre in source px
# photo: hv=visible source height (start,end); c0/c1 = centre in source px
# collage: tiles laid out in COLLAGE
SHOTS = [
    dict(t0=0.00, t1=0.89, kind="video", src=("a", 1.20, 2.09), z=(1.10, 1.16), c0=(360, 650), c1=(360, 655), punch=False),
    dict(t0=0.89, t1=2.30, kind="video", src=("b", 12.70, 14.11), z=(1.14, 1.06), c0=(360, 700), c1=(360, 680), tags=TAGS_B6),
    dict(t0=2.30, t1=3.80, kind="video", src=("a", 2.25, 3.75), z=(1.05, 1.11), c0=(360, 660), c1=(360, 660), tags=TAGS_A2),
    dict(t0=3.80, t1=6.20, kind="video", src=("a", 5.10, 7.00), z=(1.11, 1.17), c0=(328, 660), c1=(318, 660)),
    dict(t0=6.20, t1=8.39, kind="photo", img="img7", hv=(2000, 1840), c0=(750, 1000), c1=(760, 1010)),
    dict(t0=8.39, t1=10.85, kind="collage"),
    dict(t0=10.85, t1=12.55, kind="photo", img="img11", hv=(2000, 1840), c0=(760, 1000), c1=(740, 1010)),
    dict(t0=12.55, t1=14.80, kind="video", src=("b", 0.00, 2.20), z=(1.09, 1.15), c0=(392, 660), c1=(388, 650), tags=TAGS_B1),
    dict(t0=14.80, t1=16.30, kind="video", src=("a", 7.20, 8.70), z=(1.03, 1.09), c0=(360, 640), c1=(360, 640)),
    dict(t0=16.30, t1=17.86, kind="video", src=("a", 9.25, 10.81), z=(1.04, 1.10), c0=(360, 660), c1=(360, 660)),
    dict(t0=17.86, t1=18.95, kind="video", src=("a", 12.80, 13.88), z=(1.03, 1.08), c0=(360, 640), c1=(360, 640)),
    dict(t0=18.95, t1=20.21, kind="video", src=("b", 14.11, 15.00), z=(1.06, 1.12), c0=(360, 690), c1=(360, 680), tags=TAGS_B6),
    dict(t0=20.21, t1=DUR, kind="photo", img="img12_clean", hv=(1770, 2000), c0=(770, 1070), c1=(790, 1000)),
]

# collage: 2 tiles / 1 wide tile / 2 tiles, black gutters
G = 10
RH = (H - 2 * G) // 3
COLLAGE = [
    dict(rect=(0, 0, (W - G) // 2, RH), kind="video", src=("a", 0.00, 2.10), z=(1.00, 1.07), c0=(360, 700), c1=(360, 690)),
    dict(rect=((W + G) // 2, 0, W, RH), kind="video", src=("a", 5.10, 7.00), z=(1.08, 1.14), c0=(330, 760), c1=(322, 760)),
    dict(rect=(0, RH + G, W, 2 * RH + G), kind="photo", img="img12_clean", hv=(940, 880), c0=(800, 1110), c1=(790, 1100)),
    dict(rect=(0, 2 * (RH + G), (W - G) // 2, H), kind="video", src=("b", 2.30, 4.10), z=(1.00, 1.06), c0=(360, 760), c1=(360, 740)),
    dict(rect=((W + G) // 2, 2 * (RH + G), W, H), kind="video", src=("a", 9.20, 11.00), z=(1.00, 1.06), c0=(360, 720), c1=(360, 710)),
]
COLLAGE_T0, COLLAGE_T1, TILE_STAGGER = 8.39, 10.85, 0.09

# ------------------------------------------------------------- photos
def clean_img12():
    im = cv2.imread(f"{SRC}/img12.jpg")
    clone_fill(im, (1252, 394, 1339, 485), 0, -110, pad=8, feather=7)
    clone_fill(im, (1556, 330, 1598, 418), 0, -92, pad=8, feather=7)
    clone_fill(im, (1437, 472, 1509, 520), 0, -62, pad=7, feather=6, ymax=509)
    m = np.zeros(im.shape[:2], np.uint8); m[505:524, 1430:1516] = 255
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
def prepare(shot, t0=None, t1=None):
    if shot.get("_ready"): return shot
    t0 = shot["t0"] if t0 is None else t0; t1 = shot["t1"] if t1 is None else t1
    shot["_t0"], shot["_t1"] = t0, t1
    if shot["kind"] == "video":
        name, s0, s1 = shot["src"]
        v = video(name)
        i0 = max(0, int(math.floor(s0 * FPS)) - 1)
        i1 = min(len(v) - 1, int(math.ceil(s1 * FPS)) + 2)
        frames = remove_tags(list(v[i0:i1 + 1]), i0 / FPS, shot.get("tags", []))
        shot["frames"], shot["i0"] = frames, i0
        shot["speed"] = (s1 - s0) / (t1 - t0)
        shot["flows"] = {}
        mid = frames[len(frames) // 2]
    else:
        mid = photo(shot["img"])
    shot["wb"] = wb_gains(mid)
    shot["_ready"] = True
    return shot

DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
GRID = {}
def src_frame(shot, s):
    """Source frame at source time s; optical-flow interpolation when slowed down."""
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
    if (h, w) not in GRID:
        GRID[(h, w)] = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    gx, gy = GRID[(h, w)]
    w0 = cv2.remap(fr[i], gx - a * f01[..., 0], gy - a * f01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w1 = cv2.remap(fr[i + 1], gx - (1 - a) * f10[..., 0], gy - (1 - a) * f10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(w0, 1 - a, w1, a, 0)

def wb_gains(bgr):
    x = bgr.astype(np.float32) / 255
    lum = x.mean(axis=2)
    m = (lum > 0.08) & (lum < 0.92)
    mean = np.array([x[..., c][m].mean() for c in range(3)])  # B,G,R
    target = np.array([0.94, 1.0, 1.035])                      # slightly warm neutral
    g = np.clip((target * mean.mean() / mean) ** 0.45, 0.92, 1.08)
    L = (x @ np.array([0.114, 0.587, 0.299]))[m].mean()
    e = np.clip((0.52 / L) ** 0.35, 0.9, 1.1)
    return (g * e).astype(np.float32)

def render_view(shot, t, ow, oh, punch=True):
    """Shot content at output time t, as graded float32 RGB 0..1 of size ow x oh."""
    u = (t - shot["_t0"]) / (shot["_t1"] - shot["_t0"])
    u = min(max(u, 0.0), 1.0)
    e = ease_in_out(u) * 0.75 + u * 0.25
    asp = ow / oh
    cx, cy = lerp(shot["c0"][0], shot["c1"][0], e), lerp(shot["c0"][1], shot["c1"][1], e)
    if shot["kind"] == "video":
        name, s0, s1 = shot["src"]
        img = src_frame(shot, s0 + (s1 - s0) * u)
        z = lerp(*shot["z"], e)
        wv = 720 / z; hv = wv / asp
    else:
        img = photo(shot["img"])
        hv = lerp(*shot["hv"], e); wv = hv * asp
    if punch and shot.get("punch", True):
        p = min(1.0, (t - shot["_t0"]) / 0.32)
        k = 1 + 0.045 * (1 - ease_out_cubic(p)); hv /= k; wv /= k
    ih, iw = img.shape[:2]
    if wv > iw: wv = iw; hv = wv / asp
    if hv > ih: hv = ih; wv = hv * asp
    cx = min(max(cx, wv / 2), iw - wv / 2); cy = min(max(cy, hv / 2), ih - hv / 2)
    s = oh / hv
    M = np.array([[s, 0, ow / 2 - s * cx], [0, s, oh / 2 - s * cy]], np.float32)
    interp = cv2.INTER_LANCZOS4
    if s < 1:  # pre-shrink for clean downsampling
        f = min(1.0, s * 1.25)
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        M[:, :2] /= f
    out = cv2.warpAffine(img, M, (ow, oh), flags=interp, borderMode=cv2.BORDER_REFLECT)
    out = out.astype(np.float32) / 255 * shot["wb"]
    if shot["kind"] == "video" and s > 1:  # recover detail after the upscale
        bl = cv2.GaussianBlur(out, (0, 0), 1.3)
        out = out + 0.45 * (out - bl)
    return grade(cv2.cvtColor(clamp01(out), cv2.COLOR_BGR2RGB))

# ---------------------------------------------------------------- grade
YY = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
XX = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
VIGN = 1 - 0.20 * clamp01(((XX - 0.5) ** 2 * 1.4 + (YY - 0.5) ** 2) * 2.2) ** 1.6
def grade(x):
    x = x - 0.028 * np.sin(2 * np.pi * x)                     # gentle S-curve
    lum = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    x = lum[..., None] + (x - lum[..., None]) * 1.08            # saturation
    return clamp01(x * np.array([1.012, 1.0, 0.975], np.float32))

# ---------------------------------------------------------- typography
FD = "/usr/share/fonts/opentype/inter"
FONTS = {
    "black": f"{FD}/InterDisplay-Black.otf", "xbold": f"{FD}/InterDisplay-ExtraBold.otf",
    "bold": f"{FD}/InterDisplay-Bold.otf", "semi": f"{FD}/InterDisplay-SemiBold.otf",
    "med": f"{FD}/InterDisplay-Medium.otf",
    "serif_it": f"{ROOT}/fonts/PlayfairDisplay-600-italic.ttf",
}
WHITE = (255, 255, 255); YEL = (255, 206, 0); BLK = (14, 13, 12)
SS = 2  # supersampling for crisp edges

def _font(name, size): return ImageFont.truetype(FONTS[name], size * SS)

def text_size(text, font, size, tracking=0):
    f = _font(font, size)
    if tracking == 0:
        l, t, r, b = f.getbbox(text); return (r - l) / SS
    return sum(f.getlength(ch) for ch in text) / SS + tracking * (len(text) - 1)

def sprite_text(text, font, size, color=WHITE, tracking=0, shadow=0.55, maxw=None, box=None):
    """Premultiplied RGBA float32 sprite with baked soft shadow, centred on cap height.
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
        d.rounded_rectangle([margin, margin, cw - margin, ch - margin], radius=box["radius"] * SS, fill=box["fill"] + (255,))
    if tracking == 0:
        d.text((ox - f.getbbox(text)[0], oy), text, font=f, fill=color + (255,))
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
        sh = np.roll(sh, int(size * 0.035) + 1, axis=0)[..., None] * shadow
        pm = np.concatenate([pm[..., :3], pm[..., 3:] + sh * (1 - pm[..., 3:])], axis=2)
    return pm.astype(np.float32)

def blit(canvas, spr, cx, cy, scale=1.0, alpha=1.0, angle=0.0):
    """Composite a premultiplied sprite centred at (cx, cy); angle in degrees (clockwise)."""
    if alpha <= 0.003 or scale <= 0.01: return
    sh, sw = spr.shape[:2]
    a = math.radians(angle)
    c, s = math.cos(a) * scale, math.sin(a) * scale
    hx, hy = sw / 2, sh / 2
    ex = abs(c) * hx + abs(s) * hy; ey = abs(s) * hx + abs(c) * hy
    X0, Y0 = max(0, int(math.floor(cx - ex)) - 2), max(0, int(math.floor(cy - ey)) - 2)
    X1, Y1 = min(W, int(math.ceil(cx + ex)) + 2), min(H, int(math.ceil(cy + ey)) + 2)
    if X1 <= X0 or Y1 <= Y0: return
    M = np.array([[c, -s, cx - X0 - (c * hx - s * hy)], [s, c, cy - Y0 - (s * hx + c * hy)]], np.float32)
    o = cv2.warpAffine(spr, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    reg = canvas[Y0:Y1, X0:X1]
    canvas[Y0:Y1, X0:X1] = reg * (1 - o[..., 3:] * alpha) + o[..., :3] * alpha

class El:
    """A timed sprite with in/out animation."""
    def __init__(self, spr, cx, cy, t_in, t_out, anim="rise", dur_in=0.22, out="fade", dur_out=0.12):
        self.spr, self.cx, self.cy = spr, cx, cy
        self.t_in, self.t_out, self.anim, self.dur_in, self.out, self.dur_out = t_in, t_out, anim, dur_in, out, dur_out
    def draw(self, canvas, t):
        if t < self.t_in or t >= self.t_out: return
        p = (t - self.t_in) / self.dur_in
        alpha = min(1.0, (self.t_out - t) / self.dur_out) if self.out == "fade" else 1.0
        y, sc = self.cy, 1.0
        if self.anim == "rise":
            k = ease_out_cubic(p); alpha *= smooth(p * 1.4); y += (1 - k) * 34
        elif self.anim == "pop":
            k = ease_out_back(p, 2.2); alpha *= smooth(p * 2.5); sc = 0.55 + 0.45 * k
        elif self.anim == "slam":
            k = ease_out_cubic(p); alpha *= smooth(p * 3); sc = 1.0 + 0.55 * (1 - k)
        elif self.anim == "slam0":   # fully visible from its first frame (frame-0 hook)
            sc = 1.0 + 0.22 * (1 - ease_out_cubic(p))
        elif self.anim == "fade":
            alpha *= smooth(p)
        blit(canvas, self.spr, self.cx, y, sc, alpha)

def words_line(words, font, size, cx, cy, times, t_out, color=WHITE, anim="pop", gap=None, tracking=0, **kw):
    """Lay out words on one centred line; each word pops in at its own time."""
    gap = gap if gap is not None else size * 0.26
    sprs = [sprite_text(w, font, size, color, tracking) for w in words]
    widths = [text_size(w, font, size, tracking) for w in words]
    x = cx - (sum(widths) + gap * (len(words) - 1)) / 2
    els = []
    for spr, wd, tt in zip(sprs, widths, times):
        els.append(El(spr, x + wd / 2, cy, tt, t_out, anim, **kw)); x += wd + gap
    return els

def pill(text, size, fill=YEL, color=BLK, font="black", padx=None, pady=None, tracking=0, radius=None):
    padx = padx if padx is not None else size * 0.5
    pady = pady if pady is not None else size * 0.16
    return sprite_text(text, font, size, color, tracking, shadow=0.45,
                       box=dict(fill=fill, padx=padx, pady=pady, radius=radius if radius is not None else size * 0.16))

# ------------------------------------------------------- caution tapes
TAPE_H = 96
STRIPE = 32  # hazard stripe period (px)
def tape_texture(unit_text, font_size=46, reps=None):
    """Long yellow/black caution-tape strip; returns (premult RGBA texture, period)."""
    f = _font("black", font_size)
    unit_w = (sum(f.getlength(ch) for ch in unit_text) + 2 * SS * (len(unit_text) - 1)) / SS
    P = int(math.ceil(unit_w / STRIPE) * STRIPE)
    reps = reps or int(math.ceil(2600 / P)) + 1
    L = P * reps
    m = 22  # margin for the shadow
    Wt, Ht = L * SS, (TAPE_H + 2 * m) * SS
    im = Image.new("RGBA", (Wt, Ht), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    y0, y1 = m * SS, (m + TAPE_H) * SS
    d.rectangle([0, y0, Wt, y1], fill=YEL + (255,))
    eb = 13 * SS  # hazard edge band height
    for yb in (y0, y1 - eb):
        for x in range(-2 * STRIPE * SS, Wt + STRIPE * SS, STRIPE * SS):
            d.polygon([(x, yb + eb), (x + STRIPE * SS // 2, yb + eb), (x + STRIPE * SS, yb), (x + STRIPE * SS // 2, yb)], fill=BLK + (255,))
    d.rectangle([0, y0, Wt, y0 + 2 * SS], fill=BLK + (255,)); d.rectangle([0, y1 - 2 * SS, Wt, y1], fill=BLK + (255,))
    asc, desc = f.getmetrics()
    ty = (y0 + y1) / 2 - asc + 0.364 * font_size * SS   # centre the cap height in the band
    for r in range(reps):
        x = r * P * SS + 10 * SS
        for chh in unit_text:
            d.text((x, ty), chh, font=f, fill=BLK + (255,)); x += f.getlength(chh) + 2 * SS
    a = np.asarray(im).astype(np.float32) / 255
    a = cv2.resize(a, (L, TAPE_H + 2 * m), interpolation=cv2.INTER_AREA)
    al = a[..., 3:]
    pm = np.concatenate([a[..., :3] * al, al], axis=2)
    sh = cv2.GaussianBlur(al[..., 0], (0, 0), 7)
    sh = np.roll(sh, 7, axis=0)[..., None] * 0.55
    pm = np.concatenate([pm[..., :3], pm[..., 3:] + sh * (1 - pm[..., 3:])], axis=2)
    return pm.astype(np.float32), P

TAPE_LEN = 1500
TEX_MAIN = TEX_COL = None
def tape_window(tex, P, offset):
    o = int(offset) % P
    return tex[:, o:o + TAPE_LEN]

def draw_tapes(canvas, t):
    global TEX_MAIN, TEX_COL
    if TEX_MAIN is None:
        TEX_MAIN = tape_texture("ÚLTIMA CHAMADA   ■   ATÉ 25% OFF   ■   18X SEM JUROS   ■   ")
        TEX_COL = tape_texture("VÁRIOS MODELOS   ■   ACABAMENTO PREMIUM   ■   ")
    tex, P = TEX_MAIN
    speed = 150
    A_ANG, B_ANG, CROSS = 14.0, -14.0, (540, 1010)
    FIX_ANG, FIX_Y = -3.0, 250
    T_SPLIT, T_DONE = 0.80, 1.20
    # tape A: crossed on frame 0, flies off along its axis at T_SPLIT
    if t < T_DONE:
        u = ease_in_out_cubic((t - T_SPLIT) / (T_DONE - T_SPLIT)) if t > T_SPLIT else 0.0
        d = 1900 * u
        ang = math.radians(A_ANG)
        cx, cy = CROSS[0] + d * math.cos(ang), CROSS[1] + d * math.sin(ang)
        intro = 1 - ease_out_cubic(t / 0.16)          # tiny slam-in on frame 0..5
        blit(canvas, tape_window(tex, P, t * speed + 300), cx - 90 * intro, cy, 1.0 + 0.06 * intro, 1.0, A_ANG)
    # tape B: crossed, then rotates/moves up to become the fixed top tape
    u = ease_in_out_cubic((t - T_SPLIT) / (T_DONE - T_SPLIT)) if t > T_SPLIT else 0.0
    ang = lerp(B_ANG, FIX_ANG, u)
    cx, cy = CROSS[0], lerp(CROSS[1], FIX_Y, u)
    intro = 1 - ease_out_cubic(t / 0.16)
    blit(canvas, tape_window(tex, P, -t * speed + 700), cx + 90 * intro, cy, 1.0 + 0.06 * intro, 1.0, ang)
    # collage tape
    if COLLAGE_T0 + 0.25 <= t < COLLAGE_T1:
        tex2, P2 = TEX_COL
        p = ease_out_cubic((t - COLLAGE_T0 - 0.25) / 0.3)
        q = min(1.0, (COLLAGE_T1 - t) / 0.12)
        blit(canvas, tape_window(tex2, P2, t * speed), 540 - (1 - p) * 1400, RH * 2 + G * 1.5, 1.0, q, 6.0)

# --------------------------------------------------------- elements
def build_elements():
    E = []
    T = word_time
    # 0-0.89 hook: "PARA TUDO!" over the crossed tapes, visible on frame 0
    E.append(El(sprite_text("PARA", "black", 230), W / 2, 500, 0.0, 0.86, "slam0", 0.14, dur_out=0.06))
    E.append(El(sprite_text("TUDO!", "black", 230), W / 2, 730, 0.0, 0.86, "slam0", 0.14, dur_out=0.06))
    # 0.89-2.30 ultima chamada do ano
    o = 2.27
    E.append(El(sprite_text("ÚLTIMA", "black", 200), W / 2, 520, T("Última"), o, "slam", 0.18, dur_out=0.08))
    E.append(El(pill("CHAMADA", 150), W / 2, 715, T("chamada"), o, "slam", 0.18, dur_out=0.08))
    E.append(El(sprite_text("DO ANO", "black", 104, tracking=4), W / 2, 885, T("ano"), o, "pop", 0.2, dur_out=0.08))
    # 2.30-3.80 pra quem quer mesa grande
    o = 3.77
    E.append(El(sprite_text("PRA QUEM QUER", "bold", 58, tracking=10), W / 2, 420, 2.32, o, "rise", 0.2))
    E.append(El(sprite_text("MESA", "black", 220), W / 2, 590, T("mesa"), o, "slam", 0.18))
    E.append(El(pill("GRANDE", 165), W / 2, 800, T("grande"), o, "slam", 0.18))
    # 3.80-6.20 mesas de 8 a 10+ lugares
    o = 6.17
    E.append(El(sprite_text("MESAS DE", "bold", 58, tracking=10), W / 2, 420, 3.82, o, "rise", 0.22))
    E += words_line(["8", "a", "10+"], "black", 240, W / 2, 590, [T("8"), T("8") + 0.12, T("10")], o,
                    anim="pop", dur_in=0.22, gap=40)
    E.append(El(sprite_text("LUGARES", "black", 116, tracking=6), W / 2, 770, T("lugares"), o, "rise", 0.22))
    E.append(El(sprite_text("OU MAIS", "bold", 58, YEL, tracking=10), W / 2, 880, T("mais"), o, "rise", 0.22))
    # 6.20-8.39 com ate 25% (count-up drawn in frame_at)
    o = 8.36
    E.append(El(sprite_text("COM ATÉ", "bold", 62, tracking=10), W / 2, 395, 6.22, o, "rise", 0.2))
    E.append(El(pill("DE DESCONTO", 84, padx=34), W / 2, 850, T("desconto"), o, "pop", 0.22))
    # 10.85-12.55 pra receber a familia inteira
    o = 12.52
    E.append(El(sprite_text("pra receber", "serif_it", 104), W / 2, 450, 10.87, o, "rise", 0.3))
    E.append(El(sprite_text("a família inteira", "serif_it", 116, YEL, maxw=980), W / 2, 585, T("família"), o, "rise", 0.3))
    # 12.55-14.80 25% a vista
    o = 14.77
    E.append(El(sprite_text("DE DESCONTO", "bold", 64, tracking=10), W / 2, 790, 12.70, o, "rise", 0.25))
    E.append(El(pill("À VISTA", 108), W / 2, 935, T("vista"), o, "pop", 0.24))
    # 14.80-17.86 ou 10% em ate 18x sem juros no cartao
    o = 17.83
    E.append(El(sprite_text("OU", "bold", 60, tracking=10), W / 2, 355, max(T("ou", 1), 14.80), o, "rise", 0.2))
    E.append(El(sprite_text("DE DESCONTO", "bold", 60, tracking=10), W / 2, 705, T("10", 1) + 0.25, o, "rise", 0.25))
    E += words_line(["em", "até", "18x"], "black", 118, W / 2, 840, [T("em"), T("até", 1), T("18")], o, anim="pop", dur_in=0.2, gap=30)
    E.append(El(pill("SEM JUROS", 96), W / 2, 985, T("sem"), o, "pop", 0.24))
    E.append(El(sprite_text("no cartão", "semi", 50), W / 2, 1100, T("cartão"), o, "rise", 0.22))
    # 17.86-18.95 mas corre!
    o = 18.92
    E.append(El(sprite_text("MAS", "black", 110, tracking=6), W / 2, 470, max(T("Mas"), 17.87), o, "pop", 0.18))
    E.append(El(pill("CORRE!", 200), W / 2, 680, T("corre"), o, "slam", 0.18))
    # 18.95-20.21 so ate o fim do ano
    o = 20.18
    E.append(El(sprite_text("SÓ ATÉ O", "bold", 66, tracking=10), W / 2, 430, max(T("só"), 18.97), o, "rise", 0.2))
    E.append(El(sprite_text("FIM DO ANO", "black", 158, maxw=1000), W / 2, 600, T("fim"), o, "slam", 0.2))
    # end card
    E.append(El(sprite_text("GARANTA A SUA", "black", 118, maxw=960), W / 2, 445, T("Garanta"), DUR + 1, "slam", 0.2))
    E.append(El(sprite_text("antes que acabe!", "serif_it", 88, YEL), W / 2, 570, T("Garanta") + 0.45, DUR + 1, "rise", 0.3))
    return E

PANEL = (110, 950, 970, 1390)
def build_panel_sprites():
    return dict(
        r1=sprite_text("25% OFF", "black", 118, shadow=0.25), r1b=sprite_text("pagando à vista", "semi", 46, YEL, shadow=0.25),
        r2=sprite_text("10% OFF", "black", 118, shadow=0.25), r2b=sprite_text("em até 18x sem juros no cartão", "semi", 46, YEL, shadow=0.25, maxw=800),
        foot=sprite_text("Mesas de 8 a 10+ lugares  •  só até o fim do ano", "med", 38, (235, 228, 218), shadow=0.5, maxw=900),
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
    t_in = word_time("Garanta") + 0.25
    if t < t_in: return
    p = ease_out_cubic((t - t_in) / 0.45)
    x0, y0, x1, y1 = PANEL
    dy = int((1 - p) * 60)
    y0d, y1d = y0 + dy, y1 + dy
    if PANEL_MASK is None: PANEL_MASK = rounded_mask(x1 - x0, y1 - y0, 34)
    reg = canvas[y0d:y1d, x0:x1]
    frosted = cv2.GaussianBlur(reg, (0, 0), 22) * 0.40 + np.array([0.04, 0.035, 0.03], np.float32)
    a = PANEL_MASK * p
    canvas[y0d:y1d, x0:x1] = reg * (1 - a) + frosted * a
    edge = cv2.morphologyEx((PANEL_MASK[..., 0] > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    ycol = np.array(YEL, np.float32) / 255
    canvas[y0d:y1d, x0:x1] = canvas[y0d:y1d, x0:x1] * (1 - edge[..., None] * 0.8 * p) + edge[..., None] * ycol * 0.8 * p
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
        (0.0, 0.55, 0.22), (0.86, 0.55, 0.22), (0.90, 0.55, 0.28), (2.27, 0.55, 0.28), (2.31, 0.58, 0.10),
        (3.77, 0.58, 0.10), (3.81, 0.60, 0.0), (6.17, 0.60, 0.0), (6.21, 0.62, 0.30), (8.36, 0.62, 0.30),
        (8.40, 0.20, 0.0), (10.84, 0.20, 0.0), (10.86, 0.55, 0.0), (12.52, 0.55, 0.0),
        (12.56, 0.62, 0.36), (14.77, 0.62, 0.36), (14.81, 0.62, 0.30), (17.83, 0.62, 0.30),
        (17.87, 0.55, 0.22), (20.18, 0.55, 0.22), (20.22, 0.62, 0.05), (DUR, 0.62, 0.10)]
    for (ta, a0, d0), (tb, a1, d1) in zip(keys, keys[1:]):
        if ta <= t <= tb:
            u = (t - ta) / (tb - ta); return lerp(a0, a1, u), lerp(d0, d1, u)
    return keys[-1][1], keys[-1][2]

HITS = {0.89: 0.30, 6.20: 0.25, 12.55: 0.55, 17.86: 0.35, 20.21: 0.25}   # flash strength
SHAKES = (0.0, 0.89, 12.55, 17.86)
def hit_fx(t):
    flash, shake = 0.0, (0.0, 0.0)
    for th, st in HITS.items():
        d = t - th
        if 0 <= d < 0.35: flash = max(flash, st * math.exp(-d / 0.07))
    for th in SHAKES:
        d = t - th
        if 0 <= d < 0.2:
            amp = 14 * (1 - d / 0.2)
            rng = np.random.RandomState(int(th * 100) + int(d * FPS))
            shake = (rng.uniform(-amp, amp), rng.uniform(-amp, amp))
    return flash, shake

# ---------------------------------------------------------------- collage
TILE_SPR = {}
def render_collage(t):
    canvas = np.zeros((H, W, 3), np.float32) + np.array([0.02, 0.018, 0.016], np.float32)
    zoom = 1.0 + 0.035 * ease_in_out((t - COLLAGE_T0) / (COLLAGE_T1 - COLLAGE_T0))
    for k, tile in enumerate(COLLAGE):
        te = COLLAGE_T0 + k * TILE_STAGGER
        if t < te: continue
        prepare(tile, te, COLLAGE_T1)
        x0, y0, x1, y1 = tile["rect"]
        img = render_view(tile, t, x1 - x0, y1 - y0, punch=False)
        spr = np.concatenate([img, np.ones(img.shape[:2] + (1,), np.float32)], axis=2)
        p = (t - te) / 0.22
        sc = 1.0 + 0.18 * (1 - ease_out_cubic(p))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cx, cy = W / 2 + (cx - W / 2) * zoom, H / 2 + (cy - H / 2) * zoom
        blit(canvas, spr, cx, cy, sc * zoom, smooth(p * 2.2))
    return canvas

# ---------------------------------------------------------------- frame
ELS = None; PSPR = None
def frame_at(t):
    global ELS, PSPR
    if ELS is None: ELS = build_elements(); PSPR = build_panel_sprites()
    shot = next(s for s in SHOTS if s["t0"] <= t < s["t1"] + 1e-9)
    if shot["kind"] == "collage":
        img = render_collage(t)
    else:
        prepare(shot)
        img = render_view(shot, t, W, H)
    top, dim = scrim_strength(t)
    img = img * VIGN * (1 - top * TOP_G) * (1 - dim)
    flash, (sx, sy) = hit_fx(t)
    if sx or sy:
        M = np.array([[1.03, 0, -W * 0.015 + sx], [0, 1.03, -H * 0.015 + sy]], np.float32)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    canvas = np.ascontiguousarray(img, dtype=np.float32)
    # count-up / slam numbers
    t25 = word_time("25")
    if t25 <= t < 8.36:
        p = (t - t25) / 0.42
        n = 25 if p >= 1 else int(round(25 * ease_out_cubic(p)))
        sc = 1.0 + 0.3 * (1 - ease_out_cubic(min(1, (t - t25) / 0.25)))
        blit(canvas, num_sprite(n, 420), W / 2, 610, sc, smooth((t - t25) / 0.06) * min(1.0, (8.36 - t) / 0.08))
    if 12.55 <= t < 14.77:
        sc = 1.0 + 0.45 * (1 - ease_out_cubic(min(1, (t - 12.55) / 0.22)))
        blit(canvas, num_sprite(25, 410), W / 2, 560, sc, min(1.0, (14.77 - t) / 0.1))
    t10 = max(word_time("10", 1), 14.82)   # never before the 14.80 cut (25% shot ends 14.77)
    if t10 <= t < 17.83:
        p = (t - t10) / 0.32
        n = 10 if p >= 1 else int(round(10 * ease_out_cubic(p)))
        sc = 1.0 + 0.3 * (1 - ease_out_cubic(min(1, (t - t10) / 0.22)))
        blit(canvas, num_sprite(n, 360), W / 2, 535, sc, smooth((t - t10) / 0.08) * min(1.0, (17.83 - t) / 0.1))
    draw_panel(canvas, t, PSPR)
    for el in ELS: el.draw(canvas, t)
    draw_tapes(canvas, t)
    if flash: canvas = canvas + flash * (1 - canvas) * 0.9
    rng = np.random.RandomState(int(t * FPS) + 7)
    g = cv2.resize(rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return clamp01(canvas + g * 0.008)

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
        for s in SHOTS + COLLAGE:   # free memory of finished shots
            end = s.get("_t1", s.get("t1", 0))
            if s.get("_ready") is True and end < t - 0.1 and s.get("kind") == "video":
                s.pop("frames", None); s.pop("flows", None); s["_ready"] = "done"
    ff.stdin.close(); ff.wait()
    print("wrote", out)

if __name__ == "__main__":
    main()
