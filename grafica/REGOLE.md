# Come sono fatti i file della grafica 3D

Assi: x est, y nord, z in alto. Nei file .glb l'unità è il metro, nei .json e nel programma il centimetro.
Direzioni in gradi come una bussola: 0 = verso +y, 90 = verso +x. L'origine è il centro della stanza, a terra.

## Stanze: `grafica/pronte/<stanza>.glb` + `<stanza>.json`  (soggiorno, ufficio)
- Ogni materiale ha il colore (UV 0) e la **luce già calcolata** da Blender (UV 1), messa nel posto "emissive" del glTF.
  Colore finale = colore × luce, con luce = (texture ^ 2.2) × `scala_luce`. Niente luci dentro il glb.
- json:
  - `nome`, `lato_x`, `lato_y`, `altezza`, `scala_luce`
  - `partenza`: [x, y, direzione] del drone; almeno 120 cm liberi intorno
  - `ostacoli`: [{`nome`, `x`, `y`, `largo_x`, `largo_y`, `z0`, `z1`}] scatole allineate agli assi, per gli urti
  - `zona`: [x0, x1, y0, y1] dove camminano le persone (può contenere ostacoli: li aggirano)
  - `oggetti`: {`telefono`: {x, y, base, altezza, largo}, `bottiglia`: {...}} e le loro maglie nel glb si chiamano così
  - `luci`: [{x, y, z, colore: [r, g, b], forza}] posizione approssimativa delle luci, per illuminare le persone
  - `ambiente`: [r, g, b] luce media nel centro della stanza (lineare)

## Persone: `grafica/pronte/persone/<nome>.glb` + `persone.json`
- Una maglia con scheletro, piedi a z = 0, guarda verso +y, animazioni "cammina" e "fermo" ripetibili e sul posto.
- persone.json: {`<nome>`: {`altezza`: cm, `passo`: cm/s della camminata a velocità 1, `durata_cammina`, `durata_fermo`: secondi}}

## Il motore: `tello_ia/grafica3d.py`
`Grafica3D(stanza, persone, camera)`, con le stesse funzioni del Renderer di tellosim:
- `render(x, y, z, direzione, t) -> immagine BGR 960x720` (stessa ottica, distorsione, sfocatura e rumore di tellosim)
- `invalidate()` non fa niente; `chiudi()`
- `dove(t)`: funzione data da chi lo usa, restituisce [(nome, x, y, direzione, velocità cm/s, fase in secondi)] delle persone
