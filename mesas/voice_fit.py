"""Synthesize the narration phrase by phrase so each one fits its slot in the edit.

The edit (render.py / audio.py) places narration chunks at fixed output times. To try
another voice without re-cutting the video, each phrase is generated on its own and its
speaking rate is raised just enough for it to fit the slot it has to fill.

usage: python3 voice_fit.py NAME VOICE [base_rate%] [pitch_Hz] [max_rate%]
writes build/fit/NAME.wav (phrases joined with short gaps) and build/fit/NAME.json
(chunk table: source_start, source_end, output_start).
"""
import json, os, subprocess, sys, numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = f"{ROOT}/build/fit"
SR = 24000
GAP = 0.35

PHRASES = [
    "Para tudo!",
    "Última chamada do ano, pra quem quer mesa grande!",
    "Mesas de oito, dez lugares ou mais, com até vinte e cinco por cento de desconto!",
    "São vários modelos, com acabamento premium, pra receber a família inteira.",
    "Vinte e cinco por cento de desconto à vista, ou dez por cento em até dezoito vezes sem juros no cartão!",
    "Mas corre, que é só até o fim do ano.",
    "Garanta a sua!",
]
# output start of each phrase (the cut points of the edit) and the end of its slot
SLOTS = [0.05, 0.89, 3.80, 8.39, 12.55, 17.86, 20.21]
ENDS = SLOTS[1:] + [21.70]
MARGIN = 0.07


def synth(text, voice, rate, pitch, path):
    for _ in range(4):
        r = subprocess.run(["edge-tts", "--proxy", os.environ.get("HTTPS_PROXY", ""), "--voice", voice,
                            f"--rate={rate:+d}%", f"--pitch={pitch:+d}Hz", "--text", text,
                            "--write-media", path], capture_output=True)
        if r.returncode == 0 and os.path.getsize(path) > 0:
            break
    a = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, check=True).stdout
    return np.frombuffer(a, np.float32).astype(np.float64)


def trim(a):
    k = int(0.01 * SR)
    env = np.sqrt(np.convolve(a ** 2, np.ones(k) / k, mode="same"))
    on = np.where(env > np.max(env) * 10 ** (-38 / 20))[0]
    s = max(on[0] - int(0.02 * SR), 0); e = min(on[-1] + int(0.05 * SR), len(a))
    return a[s:e]


def main():
    name, voice = sys.argv[1], sys.argv[2]
    base = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    pitch = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    cap = int(sys.argv[5]) if len(sys.argv) > 5 else 32
    os.makedirs(OUT, exist_ok=True)
    parts, chunks, rates, pos = [], [], [], 0.25
    for i, text in enumerate(PHRASES):
        room = ENDS[i] - SLOTS[i] - MARGIN
        rate, tmp = base, f"{OUT}/{name}_{i}.mp3"
        a = trim(synth(text, voice, rate, pitch, tmp))
        for _ in range(3):
            d = len(a) / SR
            if d <= room or rate >= cap:
                break
            rate = min(cap, int(np.ceil((100 + rate) * d / (0.97 * room) - 100)))
            a = trim(synth(text, voice, rate, pitch, tmp))
        d = len(a) / SR
        if d > room:   # still long at the cap: stretch the remainder, pitch kept
            st = f"{OUT}/{name}_{i}_st.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f64le", "-ar", str(SR), "-ac", "1", "-i", "-",
                            "-af", f"rubberband=tempo={d / (0.98 * room):.4f}:formant=preserved", st],
                           input=a.astype(np.float64).tobytes(), check=True)
            a = trim(synth_file(st))
        parts += [np.zeros(int(GAP * SR)) if parts else np.zeros(int(0.25 * SR)), a]
        chunks.append([round(pos, 3), round(pos + len(a) / SR, 3), SLOTS[i]])
        rates.append(rate)
        pos += len(a) / SR + GAP
        print(f"  {i}: rate {rate:+d}%  {len(a) / SR:.2f}s / slot {room:.2f}s  {text}")
    parts.append(np.zeros(int(0.3 * SR)))
    full = np.concatenate(parts)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f64le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-c:a", "pcm_s16le", f"{OUT}/{name}.wav"], input=full.tobytes(), check=True)
    json.dump({"voice": voice, "pitch": pitch, "rates": rates, "chunks": chunks},
              open(f"{OUT}/{name}.json", "w"), indent=1)
    print(f"wrote {OUT}/{name}.wav ({len(full) / SR:.2f}s)")


def synth_file(path):
    a = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, check=True).stdout
    return np.frombuffer(a, np.float32).astype(np.float64)


if __name__ == "__main__":
    main()
