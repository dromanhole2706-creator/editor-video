# Campanha — Mesas grandes "Última chamada"

**Oferta (arquivada):** mesas de 8 cadeiras pra mais (8, 10 lugares ou mais)
- 25% de desconto à vista
- 10% de desconto parcelando em até 18x sem juros no cartão
- Só na reta final: última semana do ano

**Tom:** última chamada, escassez e urgência; acabamento premium, "mesas pra receber a família"; vídeo ultra-realista (só imagens reais da loja).

## Roteiro da narração (pt-BR, voz feminina)
> Sua família não cabe mais na mesa? Última chamada: mesas de oito, dez lugares ou mais, com acabamento premium, pra receber todo mundo. Só nesta última semana do ano: vinte e cinco por cento de desconto à vista, ou dez por cento em até dezoito vezes sem juros. É a reta final. Garanta a sua, antes que acabe!

## Estrutura (22 s, 9:16)
| tempo | imagem | texto na tela |
|---|---|---|
| 0–2,5 | mesa oval posta (vídeo A) | Sua família não cabe mais na mesa? |
| 2,5–4 | mesa de vidro, 8 lugares (vídeo B) | ÚLTIMA CHAMADA |
| 4–6 | mesa oval de madeira / mesa de vidro | Mesas de 8 a 10+ lugares |
| 6–9 | detalhe do acabamento / cadeira na mesa posta | Acabamento premium · pra receber todo mundo |
| 9–11,5 | mesa de vidro (vídeo B) | Só nesta última semana do ano |
| 11,5–13,5 | mesa posta (foto) | 25% de desconto à vista |
| 13,5–17 | mesa de vidro / mesa off-white | ou 10% em até 18x sem juros |
| 17–18,1 | cadeira bouclê | É a reta final |
| 18,1–22 | mesa oval de madeira, 10 lugares (foto) | Garanta a sua — resumo da oferta |

As plaquinhas de "20%" que aparecem na loja foram removidas das imagens para não conflitar com a oferta de 25%.

## Gerar de novo
```
python3 render.py            # vídeo sem áudio -> build/video.mp4
python3 audio.py build/mix.wav
# mux + loudnorm -14 LUFS -> out/mesas_ultima_chamada_9x16.mp4
```

---

## v2 — ajustes pedidos (áudios de 21/12, 11h12)
- Faixa fixa no vídeo todo, estilo **fita de isolamento preta e amarela** (cores da MD), rolando "ÚLTIMA CHAMADA ■ ATÉ 25% OFF ■ 18X SEM JUROS".
- **Colagem** com 5 mesas diferentes juntas ("São vários modelos").
- **Gancho mais forte**: abre no 1º quadro com duas fitas cruzadas em X + "PARA TUDO!" + alarme.
- **Voz mais impactante**: locutor masculino, mais rápido e com mais pegada.
- Destaques em amarelo/preto no lugar do vermelho.

### Roteiro v2
> Para tudo! Última chamada do ano, pra quem quer mesa grande! Mesas de oito, dez lugares ou mais, com até vinte e cinco por cento de desconto! São vários modelos, com acabamento premium, pra receber a família inteira. Vinte e cinco por cento de desconto à vista, ou dez por cento em até dezoito vezes sem juros no cartão! Mas corre, que é só até o fim do ano. Garanta a sua!

Saída: `out/mesas_ultima_chamada_v2_9x16.mp4` (23 s). A v1 está no histórico do git.

### Copy do anúncio (v2)
> 🚨 PARA TUDO! Última chamada do ano pra quem quer mesa grande!
>
> Mesas de 8, 10 lugares ou mais, com acabamento premium, pra receber a família inteira. São vários modelos com até 25% de desconto:
> ✅ 25% de desconto à vista
> ✅ 10% de desconto em até 18x sem juros no cartão
>
> ⏳ Só até o fim do ano. Garanta a sua antes que acabe!
> 👉 Clique em "Enviar mensagem" e fale com a gente agora.

## v3: teste de outra voz (pedido "Testar outra voz", 21/12)
- Mesma edição, mesmo roteiro e mesmos textos da v2. Só a narração muda.
- Teste comparativo: `out/mesas_teste_de_vozes.mp4`. Cada voz lê o começo do anúncio já mixada com a trilha:
  - VOZ 1: masculina grave, firme e expressiva (en-US-AndrewMultilingualNeural falando pt-BR). **É a usada na v3.**
  - VOZ 2: masculina, a mais grave (en-AU-WilliamMultilingualNeural).
  - VOZ 3: masculina, mais leve (en-US-BrianMultilingualNeural).
  - VOZ 4: feminina, enérgica (pt-BR-FranciscaNeural).
  - V2: a voz atual (pt-BR-AntonioNeural).
- `voice_fit.py` gera cada frase separada e acelera só o necessário para ela caber no trecho dela na edição. Com isso, trocar a voz não exige remontar o vídeo.
- Para trocar a voz:
  1. `python3 voice_fit.py NOME VOZ`.
  2. Transcrever o resultado para tirar os tempos das palavras.
  3. Atualizar `vo_chunks.json`.
  4. Rodar `render.py` e `audio.py`.
- Saída: `out/mesas_ultima_chamada_v3_9x16.mp4` (23 s).

## Teste "drone em Catanduva" (áudio de 21/12, 15h09)
- Pedido: um vídeo como se fosse um drone entrando em Catanduva, mostrando o relevo, e indo direto na MD. A fala é "você que é de Catanduva e região… é a última semana, última chamada…".
- O objetivo é testar o formato e, se der certo, repetir com outros clientes.
- Feito em `drone/` (veja `drone/README.md`). A saída é `drone/out/catanduva_md_drone_9x16.mp4`, com 20 s.
- Estrutura:
  1. Voo 3D sobre imagem de satélite e relevo reais, com "VOCÊ DE CATANDUVA E REGIÃO" e "JÁ TÁ SABENDO?".
  2. Pin "MD" pousa sobre a loja, seguido de mergulho e flash.
  3. Entrada na loja com as fitas: "É A ÚLTIMA SEMANA!" e "ÚLTIMA CHAMADA PROS MÓVEIS DO MD".
  4. Emenda com a v3 a partir do "25%".
- Narração nova com a VOZ 1: "Você que é de Catanduva e região... Já tá sabendo? É a última semana! Última chamada pros móveis do MD!"
- **Pendente:** a posição exata da loja. O pin está provisoriamente no centro da cidade. Num diretório (Telelistas) aparece "MD Móveis Store, Parque das Américas, 142, Centro", mas isso não foi confirmado.

### Ajuste de 22/12, 14h39
O cliente achou a fala "muito computadorizada" e pediu o nome certo da loja: **MD Móveis Store**.
- A voz mudou para um locutor masculino com voz aberta (Qwen3-TTS, Apache 2.0). Ele lê o roteiro todo numa tomada só. As frases curtas foram clonadas da mesma voz.
- O final do vídeo também ganhou essa voz, por `vo_chunks_drone.json` e `build/mix_drone.wav`. O `render.py` aceita `MESAS_VO=<mapa>`.
- A fala virou "Última chamada pros móveis da MD Móveis Store!".
- Na tela, entra "PROS MÓVEIS DA / MD MÓVEIS STORE" e, no cartão final, "MD MÓVEIS STORE / CATANDUVA • SP".

### Ajuste de 22/12, 2ª tentativa ("voz mais humanizada, menos robótica")
- Nova tomada única (Qwen3-TTS, semente 31) em tom de conversa animada, como um áudio para um amigo, começando com "Ô, você que é de Catanduva...".
- Ela foi cortada só nas pausas naturais, sem colar frases geradas separadas.
- A frase do 25% foi acelerada 6% para caber no tempo da cena.
- Também foi testado o modelo Chatterbox multilíngue. Ele trocou palavras ("Até a última semana", "AM The Móvel Store") e foi descartado.
