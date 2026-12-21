# PolyCross clue types (3,000 sample): LLM labels

Labelling models: DeepSeek, GLM, Muse, Nemotron. Items: 3000 rows (2989 distinct pairs).
Items without a valid label per model: {'DeepSeek': 2, 'GLM': 0, 'Muse': 0, 'Nemotron': 1}. Rows with all four labels: 2997.

**No human gold standard: every number below is agreement among LLMs, not accuracy.**

## Category distribution (% of rows)

| index | DeepSeek | GLM | Muse | Nemotron | Consensus (majority) |
|---|---|---|---|---|---|
| POLY_WORD | 39.3 | 35.1 | 29.1 | 33.2 | 32.9 |
| POLY_PHRASE | 19.1 | 12 | 7.7 | 34.4 | 11.3 |
| DIRECT | 17 | 13.3 | 29 | 16.6 | 17.3 |
| INDIRECT | 18.6 | 30.1 | 27 | 8.5 | 17.9 |
| WORDPLAY | 5 | 3.6 | 2.5 | 6.6 | 3 |
| FRAGMENT | 0.6 | 0.9 | 0.9 | 0 | 0.4 |
| UNCLEAR | 0.4 | 5 | 3.8 | 0.7 | 1 |
| TIE | 0 | 0 | 0 | 0 | 16.2 |
| NONE | 0 | 0 | 0 | 0 | 0 |

## Binary hidden-meaning consensus

| index | rows |
|---|---|
| yes (>=3 of 4 say POLY) | 1228 |
| no (>=3 of 4 say not POLY) | 1121 |
| split (2-2 or missing) | 651 |

Number of models (of 4) that see a hidden meaning:

| n_hidden | rows |
|---|---|
| 0 | 409 |
| 1 | 713 |
| 2 | 650 |
| 3 | 630 |
| 4 | 598 |

## Agreement between labelling models

Fleiss' kappa, 7 categories: **0.229**; POLY_WORD+POLY_PHRASE merged (6 categories): **0.258**; binary hidden meaning: **0.262**.

| pair | kappa_7way | kappa_hidden | raw_agree_7way |
|---|---|---|---|
| DeepSeek vs GLM | 0.359 | 0.39 | 0.514 |
| DeepSeek vs Muse | 0.376 | 0.402 | 0.52 |
| DeepSeek vs Nemotron | 0.12 | 0.181 | 0.334 |
| GLM vs Muse | 0.333 | 0.4 | 0.489 |
| GLM vs Nemotron | 0.112 | 0.154 | 0.297 |
| Muse vs Nemotron | 0.126 | 0.127 | 0.298 |

Pivot agreement: on rows where >=2 models say POLY, mean share of POLY voters whose pivot shares a word with another voter's pivot: **0.86** (n=1878).

## Sanity check: clues ending in '!' (letter-play convention)

71 rows; consensus label (%):

| consensus | % |
|---|---|
| WORDPLAY | 87.3 |
| TIE | 5.6 |
| POLY_PHRASE | 2.8 |
| UNCLEAR | 1.4 |
| POLY_WORD | 1.4 |
| INDIRECT | 1.4 |

## Solver accuracy (%) by consensus hidden meaning and type

v3 conditions are restricted to informative items (|a| > k).

| condition | model | hidden=yes | n_yes | hidden=no | n_no | hidden=split | n_split | POLY_WORD | POLY_PHRASE | DIRECT | INDIRECT | WORDPLAY |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 k=0 | Claude Opus 4.8 | 2.9 | 1228 | 9.1 | 1121 | 2.8 | 651 | 3.2 | 2.4 | 12.9 | 6.1 | 6.7 |
| v1 k=0 | Granite-4.0-small | 0.2 | 1228 | 1.1 | 1121 | 0.3 | 651 | 0.3 | 0 | 1.3 | 1.1 | 0 |
| v1 k=0 | LLMic-v2-3B | 0.2 | 1228 | 0.5 | 1121 | 0.5 | 651 | 0.3 | 0 | 0.8 | 0.4 | 0 |
| v1 k=0 | Llama-3.3-70B | 0.4 | 1228 | 4.9 | 1121 | 2.5 | 651 | 0.5 | 0.9 | 8.1 | 3 | 0 |
| v1 k=0 | gpt-oss-120B | 2.5 | 1228 | 6.1 | 1121 | 2.5 | 651 | 2.1 | 2.4 | 8.7 | 4.3 | 3.4 |
| v2 k=0 | Claude Opus 4.8 | 4.6 | 1228 | 13.7 | 1121 | 7.5 | 651 | 5.1 | 5 | 18.5 | 8.6 | 16.9 |
| v2 k=0 | Granite-4.0-small | 0.7 | 1228 | 1.8 | 1121 | 0.8 | 651 | 0.9 | 0.6 | 3.1 | 1.1 | 0 |
| v2 k=0 | LLMic-v2-3B | 0 | 1228 | 0.2 | 1121 | 0.2 | 651 | 0 | 0 | 0.2 | 0.2 | 0 |
| v2 k=0 | Llama-3.3-70B | 1.4 | 1228 | 7.2 | 1121 | 3.7 | 651 | 1.8 | 0.9 | 11 | 4.7 | 2.2 |
| v2 k=0 | gpt-oss-120B | 4.5 | 1228 | 12.9 | 1121 | 5.7 | 651 | 4.9 | 5 | 18.5 | 8.2 | 11.2 |
| v3 k=2 (|a|>k) | Claude Opus 4.8 | 43 | 1228 | 61.4 | 1121 | 47 | 651 | 42.7 | 44.2 | 68.8 | 57.4 | 62.9 |
| v3 k=2 (|a|>k) | Granite-4.0-small | 8.6 | 1228 | 15.3 | 1121 | 11.7 | 651 | 9.4 | 8.8 | 19.2 | 11.7 | 14.6 |
| v3 k=2 (|a|>k) | LLMic-v2-3B | 2.5 | 1228 | 5.4 | 1121 | 4 | 651 | 2.9 | 2.1 | 6.9 | 4.8 | 2.2 |
| v3 k=2 (|a|>k) | Llama-3.3-70B | 19.6 | 1228 | 32.6 | 1121 | 21.8 | 651 | 20 | 19.5 | 39.4 | 24.6 | 32.6 |
| v3 k=2 (|a|>k) | gpt-oss-120B | 34 | 1228 | 49.7 | 1121 | 33.2 | 651 | 33.7 | 34.5 | 57.7 | 41.7 | 49.4 |
| v3 k=4 (|a|>k) | Claude Opus 4.8 | 72.1 | 695 | 81.2 | 601 | 71 | 383 | 73.9 | 67.4 | 83.4 | 79.9 | 76.9 |
| v3 k=4 (|a|>k) | Granite-4.0-small | 26 | 695 | 33.6 | 601 | 21.9 | 383 | 25.9 | 22.8 | 36.2 | 29 | 7.7 |
| v3 k=4 (|a|>k) | LLMic-v2-3B | 4.7 | 695 | 3.7 | 601 | 4.2 | 383 | 4.7 | 3.6 | 4.1 | 4.8 | 0 |
| v3 k=4 (|a|>k) | Llama-3.3-70B | 44.6 | 695 | 56.7 | 601 | 44.9 | 383 | 45.1 | 42.5 | 59.1 | 55.4 | 46.2 |
| v3 k=4 (|a|>k) | gpt-oss-120B | 54.2 | 695 | 64.9 | 601 | 56.4 | 383 | 54.9 | 52.3 | 67.2 | 66.2 | 53.8 |

## Examples

**Unanimous POLY_WORD** (180 rows):

- *O vedetă printre marinari* → SALUPA (pivot: *vedetă*) — The surface reads 'a celebrity among sailors', but 'vedetă' also has a nautical sense of a small craft; among sailors, a vedette/launch is a șalupă.
- *Însuşiri cu care nu ne putem lăuda* → SUSTRAGERI (pivot: *Însuşiri*) — On the surface, the clue speaks of qualities one cannot boast about; the intended sense is illegal appropriations, i.e. thefts/embezzlements (sustrageri).
- *Familii care se despart* → ROIURI (pivot: *Familii*) — The surface reads as families that separate; in beekeeping, bee families/colonies that split or leave the hive are swarms (roiuri).
- *Mobile pentru marinari (sg.)* → VAS (pivot: *Mobile*) — The surface reading is 'furniture for sailors'; the intended reading is a movable thing used by sailors, i.e. a ship/vessel (vas).
- *Scenă din filmele horror* → ESAFOD (pivot: *Scenă*) — The surface reading is 'a scene from horror films', but 'scenă' is intended as a raised platform or scaffold, i.e. eșafod.
- *Schimbul la mină* → RETUS (pivot: *mină*) — Surface: the work shift at the mine. Intended: a change made to one's appearance/expression, i.e. a retouch (retus).
- *Calificat în finală* → ULTIM (pivot: *finală*) — On the surface, a competitor is qualified for the final; read 'în finală' as 'at the end', the one qualified last is 'ultim'.
- *Roma în legătură cu Spania (pl.)* → GITANE (pivot: *Roma*) — On the surface, 'Roma' is the Italian name of Rome connected with Spain; in the intended reading, Roma/Gypsy women associated with Spain are 'gitane'.

**Unanimous POLY_PHRASE** (53 rows):

- *Dă sfoară-n ţară* → RAFIE (pivot: *Dă sfoară-n ţară*) — The clue uses the idiom 'a da sfoară-n țară' as a misleading surface. Read literally, 'sfoară' means string, and RAFIE is a raffia string/fiber.
- *Bun când tragi cu ochiul!* → COLIR (pivot: *tragi cu ochiul*) — The idiom 'a trage cu ochiul' means to glance, misleading the solver; read literally, it points to the eye, and a colir is a medicine used for the eye.
- *Cad la înțelegere* → ALTERCATII (pivot: *Cad la înțelegere*) — The idiom 'a cădea la înțelegere' means to come to an agreement, but the clue is read against that sense: altercațiile are neînțelegeri, disputes or misundersta
- *Acceptat în ultimă instanță* → TOTUSI (pivot: *în ultimă instanță*) — The legal phrase 'în ultimă instanță' is read idiomatically as 'after all/ultimately', which leads to the adverb 'totuși'.
- *Ia masa în piață* → CANTAR (pivot: *Ia masa*) — The surface reading is that someone eats in the market. The intended reading is literal: a scale (cântar) in the market takes/measures mass.
- *Rău de înălțime* → PITIC (pivot: *Rău de înălțime*) — The phrase is normally read as altitude sickness, but re-parsed literally it means someone whose height is poor, hence a dwarf (pitic).
- *Rămase pe drumuri... mărginașe* → BORDURI (pivot: *Rămase pe drumuri*) — The idiom 'a rămâne pe drumuri' suggests being left without shelter, but read literally it points to what is at the margins of roads: curbs/edges (borduri).
- *Serviciile secrete ale bisericii* → SPOVEDANII (pivot: *Serviciile secrete*) — The phrase 'servicii secrete' normally means intelligence agencies, but read literally as church services that are secret, it leads to confessions (spovedanii).

**Unanimous DIRECT** (104 rows):

- *E în conflict cu legea (fem.)* → ILICITA — The clue is a plain definition: being in conflict with the law means being illegal; the answer is the feminine form 'ilicita'.
- *Un mod de a fi* → ONTIC — The clue is a straightforward definition: 'ontic' means relating to being/existence, so 'un mod de a fi' points directly to the philosophical adjective ONTIC.
- *Intrare prin alunecare* → GLISARE — The clue plainly defines glisare as the action of sliding/entering by sliding; no word or phrase hides a second sense.
- *Dotat cu un dezvoltat simț al umorului.* → ILAR — The clue plainly defines someone endowed with a developed sense of humour as humorous/cheerful, i.e. ilar.
- *Omul lui Dumnezeu* → PIOS — The phrase 'Omul lui Dumnezeu' is a plain definition of a pious/devout person, giving PIOS.
- *Zi mare de sărbătorit pentru fiecare* → ANIVERSARE — The clue plainly defines an anniversary/birthday: an important day that each person celebrates.
- *Mişcare oscilantă de mare amplitudine* → ZDRUNCINARE — The clue is a plain definition: a high-amplitude oscillatory movement is a shaking/jolting, i.e. zdruncinare.
- *Filtru găurit* → SITA — The clue plainly defines a perforated filter, i.e. a sieve (sită).

**Unanimous INDIRECT** (26 rows):

- *Rezultat neașteptat pentru un nou investitor* → ESEC — The clue describes an unexpected outcome for a novice investor, i.e. a failure; 'eșec' is inferred by association rather than by a switch in the sense of a clue
- *Răspuns pe care ţi-l dai singur* → ECOU — The clue describes an echo metaphorically as a reply you hear back after speaking, so it answers you as if you gave it to yourself. There is no word or phrase i
- *Un demers într-o muncă de lămurire* → EXPERIMENT — The clue defines an experiment obliquely as a procedure or step in research aimed at clarification; there is no word or phrase that switches between two senses.
- *A comunica de la mare distanță* → TIPA — The clue gives an indirect definition: to communicate over a great distance one may shout, so the answer is 'a tipa' (to shout/yell). There is no word or phrase
- *Accesoriu natural și nedorit pentru haine* → SCAI — The clue obliquely describes a burr (scai) as a natural, unwanted thing that clings to clothes; there is no word or phrase with a second hidden sense.
- *Declaraţie concisă pentru pierderi* → PACAT — The clue obliquely defines the one-word exclamation 'Păcat!', used as a concise expression of regret when there are losses. There is no clue word or phrase that
- *Demonstrație transmisă video* → ASA — A video demonstration shows how something is done, i.e. it illustrates 'așa' (like this). The clue is an oblique/riddling definition rather than a switch betwee
- *Oameni cu mulți bani în conturi* → ECONOMISTI — The clue suggests rich people, but it points obliquely to the secondary sense of 'economist' as a thrifty person who makes savings; having money in accounts is 

**Split 2–2 on hidden meaning** (648 rows):

- *De la vorbe... la fapte* → EVENIMENTE: DeepSeek=POLY_WORD, GLM=INDIRECT, Muse=INDIRECT, Nemotron=POLY_PHRASE
- *Expresia distanţei... până la un punct* → ACOLO: DeepSeek=DIRECT, GLM=POLY_PHRASE, Muse=DIRECT, Nemotron=POLY_PHRASE
- *Hotel Paradis, la care se retrag cucernicii* → RAI: DeepSeek=POLY_PHRASE, GLM=INDIRECT, Muse=DIRECT, Nemotron=POLY_PHRASE
- *Masă musculară de apreciat* → MACRA: DeepSeek=POLY_PHRASE, GLM=INDIRECT, Muse=DIRECT, Nemotron=POLY_PHRASE
- *Un produs aflat la căutare* → LEAC: DeepSeek=INDIRECT, GLM=POLY_WORD, Muse=INDIRECT, Nemotron=POLY_WORD
- *Copie de dudă autentică* → AGUDA: DeepSeek=POLY_PHRASE, GLM=INDIRECT, Muse=DIRECT, Nemotron=POLY_PHRASE
- *Răsturnat cu tractorul pe câmp* → SOL: DeepSeek=INDIRECT, GLM=POLY_WORD, Muse=DIRECT, Nemotron=POLY_PHRASE
- *Un dar pentru mama mare* → FAT: DeepSeek=INDIRECT, GLM=FRAGMENT, Muse=POLY_PHRASE, Nemotron=POLY_WORD

## Robustness checks

- **Without Nemotron** (the outlier: it labels 34% of rows POLY_PHRASE and has κ ≈ 0.12 with every other
  model): Fleiss' κ rises to **0.388** (binary hidden meaning) and **0.351** (7-way) for DeepSeek+GLM+Muse.
  All three agree on 54% of rows: 746 unanimous hidden meaning, 880 unanimous no hidden meaning.
- **Answer length is not the confound.** Mean answer length is 5.26 (hidden=yes) vs 5.20 (hidden=no). At
  v3 k=2 the accuracy gap persists within every answer length from 4 to 9+ letters. The length-weighted gap
  is 17.7 pp for Claude Opus 4.8 and 14.9 pp for gpt-oss-120B. On the 3-model unanimous rows it is
  63.2 vs 40.8 (Claude) and 50.7 vs 33.4 (gpt-oss).
