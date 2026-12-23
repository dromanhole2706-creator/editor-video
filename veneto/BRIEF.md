# Villaggio Veneto (SUBI Incorporadora), Pindorama-SP

Pedido (áudios de 23/12): vídeo igual ao do MD, só que vindo "lá do planeta". Mensagem: "você que é de
Pindorama e região… condição/oferta especial… negócio arrasador… até o final do ano". Puxa a localização do
Villaggio Veneto e mostra o condomínio. A campanha roda só em Pindorama. Referência: Instagram @subi.incorporadora.

Os 4 vídeos enviados (`src/v1..v4.mp4`) servem só de referência e de trechos de imagem. Não usar as falas
nem os vídeos inteiros.

## O que os vídeos deles dizem (transcrição em `transcricoes_referencia.txt`)
- Loteamento fechado de alto padrão. Slogan: "a tranquilidade da Itália em Pindorama". Fica a 5 km de Catanduva.
- Área da frente: mercado 24 h, academia, vestiário, playground, pista de caminhada, pista de patins,
  espaço mulher, espaço pet, portaria 24 h, muralha paulista integrada com a Polícia Militar.
- Área do fundo: quadra poliesportiva, quadra de tênis, beach tennis, vôlei de areia, área gourmet,
  academia ao ar livre, bocha, 1 km de pista de caminhada, vestiário, arborismo.
- Ofertas antigas, já vencidas: "preços promocionais de relançamento" com plantão todos os dias até 20/12;
  na rádio Nativa, R$ 2.500 de desconto e escritura grátis até 20/12.
- Obra: asfalto pronto, rotatórias e áreas comuns em acabamento. Ainda não tem casas. As quadras só
  aparecem na maquete.

## Versão 1 (este vídeo)
- Projeto: `drone/projects/pindorama_vv.json`. Render: `python3 drone/compose2.py drone/projects/pindorama_vv.json`.
- Locução: Qwen3-TTS, tomada única (semente 12, voz masculina grave, 122 Hz). Roteiro em `vo/roteiro.txt`.
- Oferta falada de forma genérica ("condição especial de fim de ano"), sem número, até o cliente confirmar.
- Pino no loteamento: PROVISÓRIO. É a área de terraplenagem nova junto à estrada de Catanduva, na saída
  NO de Pindorama (-21.17775, -48.91374), achada na imagem Sentinel-2 de 04/11/2026. Confirmar com o link
  do Google Maps.
- Trechos usados: drone da portaria e da estrada (v3), maquete com as quadras (v2, com selo "MAQUETE"),
  Rua Itália (v1), plantão de vendas (v3, fundo do cartão final). O drone do v3 tem legenda queimada;
  a faixa de baixo cobre essa legenda.

## Em aberto
- Localização exata (link do Google Maps).
- Qual é a oferta de fim de ano: valor, desconto, escritura grátis?
- "sal do lar" no áudio do chefe: o que é?
- Casas construídas e gente jogando tênis só existem como imagem gerada por IA. Se usar, colocar
  "imagens meramente ilustrativas".
