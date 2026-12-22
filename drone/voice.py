"""Locução com voz aberta (Qwen3-TTS, Apache 2.0: pode ir em anúncio pago), rodando na CPU.

  python3 voice.py design "<descrição da voz>" "<texto>" saida.wav [seed]
      cria uma voz nova a partir de uma descrição e lê o texto todo de uma vez
  python3 voice.py clone ref.wav "<texto do ref.wav>" "<texto>" saida.wav [seed]
      lê outra fala na MESMA voz de ref.wav (use um trecho de 5-6 s de uma tomada do 'design')

Fluxo usado no teste de Catanduva: 'design' com o roteiro inteiro e a descrição abaixo, várias sementes.
Fique com a tomada que cabe no tempo e corte-a com assemble_voice.py. Use 'clone' só para refazer uma fala
isolada na mesma voz.

Descrição que soou mais humana (em chinês, que o modelo segue melhor). Ela pede tom de áudio animado para
um amigo, não de locutor:
  男声，三十多岁的巴西男人，圣保罗州内陆口音，声音低沉温暖。像兴奋地给朋友发语音分享好消息：口语化、轻松、亲切、
  面带微笑，语速快，句子之间只有很短的自然停顿和换气，语调有起伏，非常真实自然，完全不像播音员或机器人。
Comece o roteiro com uma interjeição ("Ô, você que é de...") para soar falado.
Gere de 4 a 8 sementes e fique com a que cabe no tempo, sobretudo a frase do 25%, que precisa caber em uns 5,2 s.
Depois corte essa tomada única com assemble_voice.py. Ela fica mais natural que colar frases geradas separadas.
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
