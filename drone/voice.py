"""Locução com voz aberta (Qwen3-TTS, Apache 2.0: pode ir em anúncio pago), rodando na CPU.

  python3 voice.py design "<descrição da voz>" "<texto>" saida.wav [seed]
      cria uma voz nova a partir de uma descrição e lê o texto todo de uma vez
  python3 voice.py clone ref.wav "<texto do ref.wav>" "<texto>" saida.wav [seed]
      lê outra fala na MESMA voz de ref.wav (use um trecho de 5-6 s de uma tomada do 'design')

Fluxo usado no teste de Catanduva:
1. 'design' com o roteiro inteiro e a descrição abaixo. Gere algumas sementes e fique com a mais clara.
2. Recorte os primeiros ~5,7 s dessa tomada como referência e use 'clone' para as frases curtas que
   precisam de respiro próprio ("Já tá sabendo?" etc.). Assim todas as falas ficam com o mesmo locutor.

Descrição usada (em chinês, que o modelo segue melhor):
  男声。一位三十五岁左右的巴西男性广告配音员，男中音，声音低沉、温暖、浑厚有磁性。语速偏快，热情洋溢，
  带着促销的紧迫感，面带微笑地说，像真实的电台零售广告，非常自然、真实，不机械。
Escreva números por extenso ("vinte e cinco por cento") e siglas como se falam ("Eme Dê").
Cerca de 2 min por tomada longa e 15 s por frase curta, com 4 núcleos.
"""
import sys, time
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

torch.set_num_threads(4)
mode = sys.argv[1]
if mode == "design":
    instruct, text, out = sys.argv[2:5]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
    torch.manual_seed(seed); t = time.time()
    wavs, sr = m.generate_voice_design(text=text, instruct=instruct, language="Portuguese",
                                       do_sample=True, temperature=0.9, top_p=0.9)
elif mode == "clone":
    ref, ref_text, text, out = sys.argv[2:6]
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
    torch.manual_seed(seed); t = time.time()
    wavs, sr = m.generate_voice_clone(text=text, language="Portuguese", ref_audio=ref, ref_text=ref_text,
                                      do_sample=True, temperature=0.9, top_p=0.9)
else:
    sys.exit(__doc__)
sf.write(out, wavs[0], sr)
print(f"{out}: {len(wavs[0]) / sr:.2f}s de áudio em {time.time() - t:.0f}s")
