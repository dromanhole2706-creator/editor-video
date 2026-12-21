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
