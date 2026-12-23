"""Gera várias tomadas da locução inteira com Qwen3-TTS VoiceDesign, carregando o modelo uma vez só.
  python3 gen_takes.py roteiro.txt pasta_saida seed1 seed2 ...
A descrição da voz é a mesma do teste de Catanduva (drone/voice.py)."""
import sys, time, os
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

INSTRUCT = ("男声，三十多岁的巴西男人，圣保罗州内陆口音，声音低沉温暖。像兴奋地给朋友发语音分享好消息：口语化、轻松、亲切、"
            "面带微笑，语速快，句子之间只有很短的自然停顿和换气，语调有起伏，非常真实自然，完全不像播音员或机器人。")
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
text = open(sys.argv[1]).read().strip()
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
m = Qwen3TTSModel.from_pretrained(os.environ.get("QWEN_VD", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"), device_map="cpu", dtype=torch.float32)
for s in map(int, sys.argv[3:]):
    torch.manual_seed(s); t = time.time()
    wavs, sr = m.generate_voice_design(text=text, instruct=INSTRUCT, language="Portuguese",
                                       do_sample=True, temperature=0.9, top_p=0.9)
    sf.write(f"{out}/take_s{s}.wav", wavs[0], sr)
    print(f"seed {s}: {len(wavs[0]) / sr:.2f}s ({time.time() - t:.0f}s)", flush=True)
