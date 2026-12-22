"""Small synth kit for the fly-in soundtrack (same sound palette as mesas/audio.py)."""
import numpy as np
import scipy.signal as ss

SR = 48000
rng = np.random.default_rng(23)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def sos(kind, f, order=2): return ss.butter(order, f, kind, fs=SR, output="sos")


def place(buf, sig, at, gain=1.0):
    i = int(round(at * SR)); j = min(len(buf), i + len(sig))
    if i < 0: sig = sig[-i:]; i = 0
    if j > i: buf[i:j] += gain * sig[: j - i]


def kick(level=1.0):
    n = int(0.45 * SR); tt = np.arange(n) / SR
    f = 46 + 90 * np.exp(-tt * 28)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 7.5)
    click = ss.sosfilt(sos("highpass", 2500), rng.standard_normal(n)) * np.exp(-tt * 300) * 0.25
    return level * (body + click)


def clap(level=1.0):
    n = int(0.3 * SR); tt = np.arange(n) / SR
    env = np.zeros(n)
    for d in (0.0, 0.011, 0.022):
        env += np.where(tt >= d, np.exp(-(tt - d) * (180 if d < 0.02 else 22)), 0)
    x = ss.sosfilt(sos("bandpass", [900, 3200]), rng.standard_normal(n)) * env
    return level * x / np.max(np.abs(x))


def hat(open_=False, level=1.0):
    n = int((0.22 if open_ else 0.06) * SR); tt = np.arange(n) / SR
    x = ss.sosfilt(sos("highpass", 7500), rng.standard_normal(n)) * np.exp(-tt * (16 if open_ else 75))
    return level * x / np.max(np.abs(x))


def saw(f, n, harm=10):
    tt = np.arange(n) / SR; ph0 = rng.uniform(0, 6.28)
    return sum(((-1) ** (k + 1)) * np.sin(2 * np.pi * k * f * tt + ph0 * k) / k for k in range(1, harm + 1) if k * f < 12000)


def bass_note(m, dur, level=1.0):
    n = int(dur * SR); tt = np.arange(n) / SR
    x = saw(hz(m), n, 8) * 0.6 + np.sin(2 * np.pi * hz(m) * tt) * 0.8
    env = np.minimum(1, tt / 0.004) * np.exp(-tt * 3.0) * np.clip((dur - tt) / 0.02, 0, 1)
    return level * x * env


def pluck(m, dur, level=1.0):
    n = int(dur * SR); tt = np.arange(n) / SR
    f = hz(m); out = np.zeros(n)
    for k in range(1, 9):
        out += np.sin(2 * np.pi * k * f * tt + rng.uniform(0, 6)) / k ** 1.3 * np.exp(-tt * (9 + 4 * k))
    return level * out * np.minimum(1, tt / 0.002)


def pad_note(m, dur, att=0.6, rel=0.9):
    n = int(dur * SR); tt = np.arange(n) / SR; out = np.zeros(n)
    for c in (-8, 0, 8):
        f = hz(m) * 2 ** (c / 1200); ph = rng.uniform(0, 6.28)
        out += np.sin(2 * np.pi * f * tt + ph) + 0.3 * np.sin(4 * np.pi * f * tt + ph) + 0.12 * np.sin(6 * np.pi * f * tt + ph)
    env = np.minimum(1, tt / att) * np.clip((dur - tt) / rel, 0, 1)
    return out * env / 3


def band_sweep(dur, f0, f1, q=0.5, curve=1.0):
    """Noise through a band-pass whose centre glides from f0 to f1."""
    n = int(dur * SR); u = (np.arange(n) / n) ** curve
    noise = rng.standard_normal(n); out = np.zeros(n); blk = 1024
    for i in range(0, n, blk):
        fc = f0 * (f1 / f0) ** u[i]
        lo, hi = max(fc * (1 - q), 30), min(fc * (1 + q), 20000)
        out[i:i + blk] = ss.sosfilt(ss.butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), noise[i:i + blk])
    return out / (np.max(np.abs(out)) + 1e-9)


def riser(dur, level=1.0):
    n = int(dur * SR); u = np.arange(n) / n
    tone = np.sin(2 * np.pi * np.cumsum(220 * 2 ** (2 * u)) / SR) * 0.25
    return level * (band_sweep(dur, 300, 6500) + tone) * u ** 2.2


def whoosh(dur, level=1.0):
    """Air rushing past: rising band of noise that swells, then cuts."""
    n = int(dur * SR); u = np.arange(n) / n
    x = band_sweep(dur, 180, 5200, q=0.6, curve=1.6)
    env = u ** 1.8 * np.clip((1 - u) / 0.04, 0, 1)
    return level * x * env


def wind(dur, level=1.0):
    """Steady high-altitude air bed with slow gusts."""
    n = int(dur * SR); tt = np.arange(n) / SR
    x = ss.sosfilt(sos("bandpass", [250, 1800]), rng.standard_normal(n))
    x /= np.max(np.abs(x)) + 1e-9
    gust = 0.65 + 0.35 * np.sin(2 * np.pi * 0.37 * tt + 1.0) * np.sin(2 * np.pi * 0.11 * tt)
    return level * x * gust


def impact(level=1.0, tail=1.6):
    n = int(tail * SR); tt = np.arange(n) / SR
    boom = np.sin(2 * np.pi * np.cumsum(38 + 60 * np.exp(-tt * 18)) / SR) * np.exp(-tt * 2.6)
    crash = ss.sosfilt(sos("bandpass", [3000, 9000]), rng.standard_normal(n)) * np.exp(-tt * 2.8) * 0.30
    return level * (boom + crash)


def tick(hi=True, level=1.0):
    n = int(0.05 * SR); tt = np.arange(n) / SR
    return level * np.sin(2 * np.pi * (2400 if hi else 1800) * tt) * np.exp(-tt * 140)


def pop(level=1.0):
    """Pin-drop 'blip': short pitched-down sine with a click."""
    n = int(0.18 * SR); tt = np.arange(n) / SR
    x = np.sin(2 * np.pi * np.cumsum(1400 * np.exp(-tt * 18) + 300) / SR) * np.exp(-tt * 22)
    return level * x


def reverb_ir(rt60=1.6, length=2.0, predelay=0.018):
    n = int(length * SR); tt = np.arange(n) / SR
    irs = []
    for _ in range(2):
        x = rng.standard_normal(n) * np.exp(-6.91 * tt / rt60)
        x = ss.sosfilt(sos("lowpass", 6000, 1), x)
        x = np.concatenate([np.zeros(int(predelay * SR)), x])
        irs.append(x / np.sqrt(np.sum(x ** 2)))
    return irs
