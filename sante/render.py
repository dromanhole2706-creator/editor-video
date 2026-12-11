import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
PREVIEW_TIMES = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None

WO, HO = 1080, 1920
FPS = 30
DUR = 10.0
SUBSAMPLES = 4
SHUTTER = 0.5
TOP, BOT = 640, 200
HFOV = np.deg2rad(38)
rng = np.random.default_rng(11)

src = cv2.imread(str(SRC)).astype(np.float32) / 255.0
H0, W0 = src.shape[:2]
src_u8 = (src * 255).astype(np.uint8)
hsv = cv2.cvtColor(src_u8, cv2.COLOR_BGR2HSV)
hh, ss_, vv = [hsv[..., i].astype(np.int32) for i in range(3)]

# Wall grain statistics from a plain, lit patch of the real wall
patch = src[250:700, 40:140]
hp = patch - cv2.GaussianBlur(patch, (0, 0), 2.5)
grain_std = hp.reshape(-1, 3).std(axis=0) / patch.reshape(-1, 3).mean(axis=0)


def grain(h, w):
    fine = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.8)
    blot = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 2.4)
    n = fine / (fine.std() + 1e-6) + 0.8 * blot / (blot.std() + 1e-6)
    n /= n.std() + 1e-6
    return n[..., None] * grain_std[None, None, :]


# The ceiling corner at the top right becomes wall so the frame can extend upward
ceil = ((vv > 140) & (ss_ < 110)).astype(np.uint8)
ceil[95:, :] = 0
ceil[:, :940] = 0
ceil = cv2.dilate(ceil, np.ones((9, 9), np.uint8))
base = cv2.inpaint(src_u8, ceil * 255, 25, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
cm = cv2.GaussianBlur(ceil.astype(np.float32), (0, 0), 3)[..., None]
base = base * (1 + cm * grain(H0, W0))

canvas = np.zeros((TOP + H0 + BOT, W0, 3), np.float32)
canvas[TOP:TOP + H0] = base

# Top: continue the wall's light profile, falling off into shadow
prof = cv2.GaussianBlur(base[6:50].mean(axis=0)[None], (0, 0), sigmaX=35)[0]
d = (TOP - np.arange(TOP)).astype(np.float32)
fall = 0.40 + 0.60 * np.exp(-d / 300.0)
lf = cv2.GaussianBlur(rng.standard_normal((TOP, W0)).astype(np.float32), (0, 0), 70)
lf = 1 + lf / (lf.std() + 1e-6) * 0.03
top = prof[None] * fall[:, None, None] * lf[..., None]
top *= 1 + grain(TOP, W0)
canvas[:TOP] = top
seam = 90
a = np.clip((np.arange(seam) - 8) / (seam - 8), 0, 1)
a = (a * a * (3 - 2 * a))[:, None, None]
synth = prof[None] * (1 + grain(seam, W0))
canvas[TOP:TOP + seam] = synth * (1 - a) + base[:seam] * a

# Bottom: shear-continue the last rows so the LED curve keeps its diagonal
slope = 1.94
last = base[H0 - 8:H0].mean(axis=0)
xs = np.arange(W0, dtype=np.float32)
bot = np.zeros((BOT, W0, 3), np.float32)
for i in range(BOT):
    sx = np.clip(xs + slope * (i + 1), 0, W0 - 1)
    for c in range(3):
        bot[i, :, c] = np.interp(sx, xs, last[:, c])
blur = cv2.GaussianBlur(bot, (0, 0), 7)
k = (np.arange(BOT) / BOT)[:, None, None]
bot = bot * (1 - k) + blur * k
bot *= (1 - 0.35 * k) * (1 + grain(BOT, W0))
canvas[TOP + H0:] = bot
canvas = np.clip(canvas, 0, 1)

# Mirror-gold letter mask (only inside the sign's bounding box)
gold = ((hh >= 8) & (hh <= 34) & (ss_ >= 55) & (vv >= 60)) | ((vv > 200) & (ss_ < 70))
box = np.zeros_like(gold)
box[176:766, 148:1046] = True
gold = (gold & box).astype(np.uint8)
gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
gmask = cv2.GaussianBlur(gold.astype(np.float32), (0, 0), 0.8)
BY0, BY1, BX0, BX1 = 176 + TOP, 766 + TOP, 148, 1046
gmask_c = gmask[176:766, 148:1046][..., None]
yy, xx = np.mgrid[176:766, 148:1046].astype(np.float32)
proj = xx - 0.45 * yy
hl_color = np.array([0.80, 0.93, 1.0], np.float32)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def sweep(t, t0, t1, p0, p1, core, glow):
    if t < t0 - 0.3 or t > t1 + 0.3:
        return None
    c = p0 + (p1 - p0) * ease((t - t0) / (t1 - t0))
    fade = ease((t - (t0 - 0.3)) / 0.6) * ease(((t1 + 0.3) - t) / 0.6)
    i = core * np.exp(-0.5 * ((proj - c) / 11) ** 2) + glow * np.exp(-0.5 * ((proj - c) / 70) ** 2)
    return i * fade


def lit_canvas(t):
    inten = np.zeros_like(proj)
    for s in (sweep(t, 2.9, 6.2, -260, 1040, 0.62, 0.16), sweep(t, 6.6, 9.4, 1000, -220, 0.26, 0.06)):
        if s is not None:
            inten += s
    if not inten.any():
        return canvas
    out = canvas.copy()
    region = out[BY0:BY1, BX0:BX1]
    h = (inten[..., None] * gmask_c) * hl_color
    out[BY0:BY1, BX0:BX1] = 1 - (1 - region) * (1 - h)
    return out


# Camera keyframes in source-pixel units: centre x/y, frame width, yaw, pitch (deg)
KT = np.array([0.0, 3.0, 6.0, 10.0])
KCX = np.array([560, 480, 745, 600], np.float64)
KCY = np.array([470, 490, 470, 400], np.float64)
KLW = np.log(np.array([980, 660, 600, 1080], np.float64))
KYAW = np.array([3.0, 1.2, -2.2, 0.0])
KPIT = np.array([-1.5, -0.5, 0.0, 0.0])


def spline(vals):
    v0 = 0.6 * (vals[1] - vals[0]) / (KT[1] - KT[0])
    return CubicSpline(KT, vals, bc_type=((1, v0), (1, 0.0)))


SP = [spline(v) for v in (KCX, KCY, KLW, KYAW, KPIT)]

f = WO / (2 * np.tan(HFOV / 2))
K = np.array([[f, 0, WO / 2], [0, f, HO / 2], [0, 0, 1]])
Kinv = np.linalg.inv(K)


def homography(t):
    cx, cy, lw, yaw, pit = (s(t) for s in SP)
    w = np.exp(lw)
    sc = w / WO
    a, b = np.deg2rad(yaw), np.deg2rad(pit)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Hr = K @ Ry @ Rx @ Kinv
    c = Hr @ np.array([WO / 2, HO / 2, 1.0])
    c = c[:2] / c[2]
    T = np.array([[1, 0, WO / 2 - c[0]], [0, 1, HO / 2 - c[1]], [0, 0, 1]])
    A = np.array([[sc, 0, cx - WO / 2 * sc], [0, sc, cy + TOP - HO / 2 * sc], [0, 0, 1]])
    return A @ T @ Hr


corners = np.array([[0, 0, 1], [WO, 0, 1], [0, HO, 1], [WO, HO, 1]], np.float64).T
for t in np.linspace(0, DUR, 601):
    p = homography(t) @ corners
    p = p[:2] / p[2]
    if p[0].min() < 0 or p[0].max() > W0 - 1 or p[1].min() < 0 or p[1].max() > canvas.shape[0] - 1:
        sys.exit(f"frame leaves canvas at t={t:.2f}: x {p[0].min():.0f}..{p[0].max():.0f} y {p[1].min():.0f}..{p[1].max():.0f}")

yv, xv = np.mgrid[0:HO, 0:WO].astype(np.float32)
r = np.sqrt(((xv - WO / 2) / (WO / 2)) ** 2 + ((yv - HO / 2) / (HO / 2)) ** 2)
vignette = (1 - 0.16 * np.clip(r - 0.35, 0, None) ** 1.6)[..., None]


def frame(t):
    acc = np.zeros((HO, WO, 3), np.float32)
    for k in range(SUBSAMPLES):
        ts = t + (k - (SUBSAMPLES - 1) / 2) * (SHUTTER / FPS) / SUBSAMPLES
        ts = min(max(ts, 0.0), DUR)
        acc += cv2.warpPerspective(lit_canvas(ts), homography(ts), (WO, HO),
                                   flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT)
    img = acc / SUBSAMPLES
    soft = cv2.GaussianBlur(img, (0, 0), 1.1)
    img = img + 0.22 * (img - soft)
    img *= vignette
    img += rng.standard_normal((HO, WO, 1)).astype(np.float32) * 0.006
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


if PREVIEW_TIMES:
    OUT.mkdir(parents=True, exist_ok=True)
    for t in PREVIEW_TIMES:
        cv2.imwrite(str(OUT / f"t{t:05.2f}.jpg"), frame(t), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(OUT / "canvas.jpg"), (canvas * 255).astype(np.uint8))
    sys.exit(0)

enc = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WO}x{HO}", "-r", str(FPS),
     "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-tune", "film", "-pix_fmt", "yuv420p",
     "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(OUT)],
    stdin=subprocess.PIPE)
n = int(round(DUR * FPS))
for i in range(n):
    enc.stdin.write(frame(i / FPS).tobytes())
    if i % 30 == 0:
        print(f"frame {i}/{n}", flush=True)
enc.stdin.close()
enc.wait()
print("done", OUT)
