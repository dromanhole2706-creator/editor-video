#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sintetiza sininhos de Natal (sons originais, gerados por matemática: sem direitos autorais).

  python scripts/sinos.py            # grava os .wav em audio/sinos/

Sons: sino de mão, sino de igreja distante, guizos de trenó, brilho mágico (celesta)
e carrilhão de três notas. A montagem usa esses arquivos na virada de cada capítulo.
Requer numpy.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48_000
OUT = Path(__file__).resolve().parents[1] / "audio" / "sinos"


def t_axis(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR)) / SR


def partial(freq: float, amp: float, t60: float, dur: float, phase: float = 0.0,
            beat: float = 0.0) -> np.ndarray:
    """Senoide com decaimento exponencial (t60 = tempo para cair 60 dB) e batimento opcional."""
    t = t_axis(dur)
    env = np.exp(-6.9078 * t / max(t60, 1e-3))
    sig = np.sin(2 * np.pi * freq * t + phase)
    if beat:
        sig = 0.5 * (sig + np.sin(2 * np.pi * (freq + beat) * t + phase * 1.7))
    return amp * env * sig


def strike(dur: float, rng: np.random.Generator, length: float = 0.004, bright: float = 0.6) -> np.ndarray:
    """Ruído curto do impacto do badalo."""
    t = t_axis(dur)
    noise = rng.standard_normal(t.size)
    noise = np.diff(noise, prepend=0.0) * bright + noise * (1 - bright)  # mais agudo
    return 0.08 * noise * np.exp(-t / length)


def soft_attack(sig: np.ndarray, ms: float = 2.0) -> np.ndarray:
    n = max(1, int(SR * ms / 1000))
    sig = sig.copy()
    sig[:n] *= np.linspace(0, 1, n)
    return sig


def reverb(stereo: np.ndarray, rng: np.random.Generator, rt60: float = 2.2, wet: float = 0.28,
           predelay: float = 0.018) -> np.ndarray:
    """Reverb de sala: resposta ao impulso sintética (ruído com decaimento), convolução por FFT."""
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    out = np.zeros((stereo.shape[0] + n + int(predelay * SR), 2))
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60)
        k = 8  # suaviza o topo (ar absorve agudos)
        ir = np.convolve(ir, np.ones(k) / k, mode="same")
        ir[: int(0.002 * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-12
        size = 1 << int(np.ceil(np.log2(stereo.shape[0] + n)))
        conv = np.fft.irfft(np.fft.rfft(stereo[:, ch], size) * np.fft.rfft(ir, size), size)
        conv = conv[: stereo.shape[0] + n]
        d = int(predelay * SR)
        out[d: d + conv.size, ch] += wet * conv
        out[: stereo.shape[0], ch] += (1 - wet) * stereo[:, ch]
    return out


def pan(mono: np.ndarray, p: float) -> np.ndarray:
    """p de -1 (esquerda) a 1 (direita), pan de potência constante."""
    a = (p + 1) * np.pi / 4
    return np.stack([mono * np.cos(a), mono * np.sin(a)], axis=1)


def place(buf: np.ndarray, sig: np.ndarray, at: float) -> None:
    i = int(at * SR)
    end = min(buf.shape[0], i + sig.shape[0])
    if end > i:
        buf[i:end] += sig[: end - i]


def finish(stereo: np.ndarray, peak_db: float = -3.0, fade_s: float = 0.25) -> np.ndarray:
    stereo = stereo - stereo.mean(axis=0)
    n = int(fade_s * SR)
    if stereo.shape[0] > n:
        stereo[-n:] *= np.linspace(1, 0, n)[:, None] ** 2
    peak = np.max(np.abs(stereo)) + 1e-12
    return stereo * (10 ** (peak_db / 20) / peak)


def write_wav(name: str, stereo: np.ndarray) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    data = np.clip(stereo, -1, 1)
    pcm = (data * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


# --------------------------------------------------------------------------- sons

def sino_mao(rng: np.random.Generator) -> np.ndarray:
    """Sino de mão (handbell) em Sol5, duas batidas suaves."""
    f0, dur = 783.99, 4.5
    parts = [(1.0, 1.0, 3.2), (3.0, 0.42, 1.5), (2.43, 0.12, 0.7), (4.18, 0.09, 0.5),
             (5.62, 0.05, 0.35), (6.94, 0.03, 0.25)]

    def hit(gain: float) -> np.ndarray:
        s = sum(partial(f0 * r, a, t60, dur, rng.uniform(0, 6.28), beat=rng.uniform(0.6, 1.6))
                for r, a, t60 in parts)
        return soft_attack(s + strike(dur, rng, 0.003)) * gain

    mono = np.zeros(int(5.5 * SR))
    place(mono, hit(1.0), 0.0)
    place(mono, hit(0.55), 0.62)
    return reverb(pan(mono, -0.1), rng, rt60=2.0, wet=0.3)


def sino_igreja(rng: np.random.Generator) -> np.ndarray:
    """Sino de igreja pequeno, distante e suave (parciais típicos de sino: hum, prime, tierce...)."""
    prime, dur = 392.0, 7.0
    parts = [(0.5, 0.55, 6.5), (1.0, 0.45, 4.5), (1.195, 0.42, 3.5), (1.5, 0.18, 2.4),
             (2.0, 0.75, 3.0), (2.51, 0.22, 1.6), (2.66, 0.17, 1.4), (3.01, 0.13, 1.1),
             (4.0, 0.08, 0.8), (5.2, 0.04, 0.5)]

    def hit(gain: float) -> np.ndarray:
        s = sum(partial(prime * r, a, t60, dur, rng.uniform(0, 6.28), beat=rng.uniform(0.3, 0.9))
                for r, a, t60 in parts)
        return soft_attack(s + 0.6 * strike(dur, rng, 0.005, bright=0.3), 4) * gain

    mono = np.zeros(int(9.5 * SR))
    place(mono, hit(1.0), 0.0)
    place(mono, hit(0.7), 1.9)
    # som de longe: corta um pouco dos agudos
    k = 6
    mono = np.convolve(mono, np.ones(k) / k, mode="same")
    return reverb(pan(mono, 0.15), rng, rt60=3.2, wet=0.42, predelay=0.04)


def guizos(rng: np.random.Generator) -> np.ndarray:
    """Guizos de trenó (sleigh bells) sacudidos em ritmo, por ~2,5 s."""
    total = 3.6
    buf = np.zeros((int(total * SR), 2))
    jingle_dur = 0.35
    # sacudidas em colcheias (120 bpm), com acento no tempo forte
    shakes = np.arange(0.0, 2.5, 0.25)
    for n, ts in enumerate(shakes):
        accent = 1.0 if n % 2 == 0 else 0.62
        env = min(1.0, 0.45 + n * 0.18) * (1.0 if ts < 1.9 else 0.7)
        for _ in range(rng.integers(10, 17)):
            f = rng.uniform(2600, 6400)
            sig = sum(partial(f * r, a, rng.uniform(0.07, 0.16), jingle_dur, rng.uniform(0, 6.28))
                      for r, a in ((1.0, 1.0), (1.47, 0.5), (2.09, 0.28)))
            sig = soft_attack(sig + 0.25 * strike(jingle_dur, rng, 0.0015, 0.9), 0.6)
            place(buf, pan(sig * rng.uniform(0.35, 1.0) * accent * env * 0.16, rng.uniform(-0.6, 0.6)),
                  ts + rng.normal(0, 0.012) + 0.02)
    # chacoalhada final mais longa
    for _ in range(26):
        f = rng.uniform(2400, 6200)
        sig = sum(partial(f * r, a, rng.uniform(0.15, 0.4), 0.8, rng.uniform(0, 6.28))
                  for r, a in ((1.0, 1.0), (1.51, 0.45), (2.13, 0.2)))
        place(buf, pan(soft_attack(sig, 0.6) * rng.uniform(0.3, 0.9) * 0.12, rng.uniform(-0.7, 0.7)),
              2.55 + abs(rng.normal(0, 0.06)))
    return reverb(buf, rng, rt60=1.4, wet=0.2)


def brilho(rng: np.random.Generator) -> np.ndarray:
    """Brilho mágico: arpejo de celesta/glockenspiel subindo (Mi maior pentatônico)."""
    notes = [1318.5, 1480.0, 1661.2, 1975.5, 2217.5, 2637.0, 2960.0]
    buf = np.zeros(int(4.0 * SR))
    bar = [(1.0, 1.0, 1.6), (2.756, 0.3, 0.55), (5.404, 0.1, 0.22), (8.933, 0.04, 0.1)]
    for i, f in enumerate(notes):
        dur = 2.4
        sig = sum(partial(f * r, a, t60, dur, rng.uniform(0, 6.28)) for r, a, t60 in bar)
        sig = soft_attack(sig + 0.4 * strike(dur, rng, 0.0012, 0.95), 0.8)
        place(buf, sig * (0.75 + 0.05 * i), 0.075 * i + rng.uniform(0, 0.01))
    stereo = np.stack([buf, np.roll(buf, int(0.004 * SR))], axis=1)  # leve abertura estéreo
    return reverb(stereo, rng, rt60=2.6, wet=0.38)


def carrilhao(rng: np.random.Generator) -> np.ndarray:
    """Carrilhão de três notas descendo (Sol5, Mi5, Dó5)."""
    buf = np.zeros(int(6.0 * SR))
    parts = [(1.0, 1.0, 3.8), (2.0, 0.35, 2.4), (3.0, 0.2, 1.4), (4.17, 0.1, 0.8), (5.43, 0.05, 0.5)]
    for i, f in enumerate((783.99, 659.25, 523.25)):
        dur = 4.5
        sig = sum(partial(f * r, a, t60, dur, rng.uniform(0, 6.28), beat=rng.uniform(0.4, 1.2))
                  for r, a, t60 in parts)
        place(buf, soft_attack(sig + strike(dur, rng, 0.003, 0.5)) * (1.0 - 0.1 * i), 0.55 * i)
    return reverb(pan(buf, 0.05), rng, rt60=2.4, wet=0.32)


SOUNDS = {
    "sino_mao.wav": sino_mao,
    "sino_igreja.wav": sino_igreja,
    "guizos.wav": guizos,
    "brilho.wav": brilho,
    "carrilhao.wav": carrilhao,
}


def main() -> None:
    for i, (name, fn) in enumerate(SOUNDS.items()):
        rng = np.random.default_rng(2026 + i)
        path = write_wav(name, finish(fn(rng)))
        print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
