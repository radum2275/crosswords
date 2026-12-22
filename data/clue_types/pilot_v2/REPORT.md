# Taxonomy v2 pilot: 100 PolyCross clues, 3 LLM labellers

Labellers: DeepSeek-V4.1-Flash (minimal reasoning; 13 items relabelled with reasoning off), GLM-5.3, Muse-Spark. Items with all three labels: 100/100. The sample over-represents v1 INDIRECT (30) and ties (15).

**No human labels yet: every number here is agreement among LLMs.**

## Distribution (% of items)

| label | DeepSeek | GLM | Muse | Majority |
|---|---|---|---|---|
| LEXICAL | 45.00 | 35.00 | 22.00 | 32.00 |
| CONTEXTUAL | 10.00 | 16.00 | 9.00 | 8.00 |
| DIRECT | 10.00 | 9.00 | 18.00 | 6.00 |
| OBLIQUE | 27.00 | 26.00 | 37.00 | 30.00 |
| WORDPLAY | 3.00 | 2.00 | 3.00 | 2.00 |
| FRAGMENT | 2.00 | 3.00 | 0.00 | 0.00 |
| UNCLEAR | 3.00 | 9.00 | 11.00 | 7.00 |
| TIE | 0.00 | 0.00 | 0.00 | 15.00 |

## Agreement

Fleiss' kappa: 7 labels **0.301**; 3 groups (hidden / plain / form) **0.437**; binary hidden meaning **0.355**. (v1 on the full sample, same three models: binary 0.388.)

| pair | kappa_7 | kappa_hidden | raw_agree_7 |
|---|---|---|---|
| DeepSeek vs GLM | 0.23 | 0.32 | 0.43 |
| DeepSeek vs Muse | 0.38 | 0.46 | 0.52 |
| GLM vs Muse | 0.31 | 0.33 | 0.46 |

## v1 majority -> v2 majority (counts)

| v1 \ v2 | CONTEXTUAL | DIRECT | LEXICAL | OBLIQUE | TIE | UNCLEAR | WORDPLAY |
|---|---|---|---|---|---|---|---|
| DIRECT | 0 | 6 | 1 | 6 | 2 | 0 | 0 |
| FRAGMENT | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| INDIRECT | 5 | 0 | 6 | 17 | 2 | 0 | 0 |
| POLY_PHRASE | 1 | 0 | 8 | 0 | 1 | 0 | 0 |
| POLY_WORD | 2 | 0 | 10 | 4 | 3 | 1 | 0 |
| TIE | 0 | 0 | 6 | 3 | 3 | 3 | 0 |
| UNCLEAR | 0 | 0 | 1 | 0 | 0 | 2 | 0 |
| WORDPLAY | 0 | 0 | 0 | 0 | 1 | 1 | 2 |

## Hidden-meaning share

v1 majority hidden (POLY_*): 30% of the pilot; v2 majority group hidden: 43%. Of the 30 v1-INDIRECT items, v2 majority: OBLIQUE 17, LEXICAL 6, CONTEXTUAL 5, TIE 2.

LEXICAL labels with the pivot in the answer: DeepSeek 7, GLM 12, Muse 3.

Mean misdirection (0-2) by v2 majority: CONTEXTUAL 1.58, DIRECT 0.17, LEXICAL 1.47, OBLIQUE 0.17, TIE 0.67, UNCLEAR 0.48, WORDPLAY 1.00.

## Former INDIRECT items under v2

- *Indicatoare de dezvoltare* → CRESTERI: **OBLIQUE** (OBLIQUE, OBLIQUE, OBLIQUE) — Signs/indicators of development are things that grow: 'creșteri' (increases, growths). It is a transparent periphrasis, though slightly loose since 'creșteri' is not literally an '
- *Prins la mijloc în geopolitica baltică* → LETON: **OBLIQUE** (OBLIQUE, OBLIQUE, OBLIQUE) — Among the three Baltic states (Estonia, Latvia, Lithuania), Latvia (the Latvian, leton) is the one caught in the middle; the clue is a transparent encyclopedic periphrasis.
- *Scriere greşită* → NEREGULA: **TIE** (OBLIQUE, FRAGMENT, DIRECT) — The clue describes handwriting that is irregular: 'scriere neregulată'. The answer NEREGULA is a truncated form of the feminine adjective 'neregulată', so it is not a standalone wo
- *Expresia distanţei minime* → AICI: **OBLIQUE** (CONTEXTUAL, OBLIQUE, OBLIQUE) — A transparent riddle-like periphrasis: the place at minimal distance from the speaker is 'here' (aici). Nothing in the clue misleads.
- *Prezențe imaginare în mintea unor cheflii* → ABURI: **LEXICAL** (LEXICAL, LEXICAL, CONTEXTUAL) — pivot: «ABURI» (în soluție) | suprafață: imaginary figures/hallucinations appearing in the minds of drunks | intenție: the answer in its less common sense: 'aburi' = fumes/haze (th
- *Zestrea unei întreprinderi* → UTILARE: **OBLIQUE** (LEXICAL, OBLIQUE, OBLIQUE) — 'Zestrea' (dowry) used metaphorically for a company's assets/equipment, which is 'utilare'. A transparent association with no misleading element.
- *I-au ieșit vorbe cu puțin timp în urmă* → PREOPINENT: **OBLIQUE** (OBLIQUE, LEXICAL, OBLIQUE) — pivot: «I-au ieșit vorbe» (în definiție) | suprafață: Someone who recently blurted things out (a-i ieși vorbe = to speak out of turn, blurt things out) | intenție: Read literally: 
- *A se relaxa după o cursă nautică* → PLUTI: **OBLIQUE** (OBLIQUE, LEXICAL, OBLIQUE) — pivot: «PLUTI» (în soluție) | suprafață: to float after a boat race (nautical sense suggested by 'cursă nautică') | intenție: 'a pluti' in its colloquial sense of feeling relaxed, 
- *Tip cu creştere aleasă* → URIAS: **LEXICAL** (LEXICAL, LEXICAL, OBLIQUE) — pivot: «aleasă» (în definiție) | suprafață: a guy with selected/chosen growth | intenție: a guy with excellent growth, i.e. someone grown very large
- *Cuprinși de soarele deșertului* → TORIZI: **OBLIQUE** (OBLIQUE, OBLIQUE, OBLIQUE) — A periphrastic definition: people overcome ('cuprinși') by the scorching desert sun are torpid — 'torizi', an older/less common adjective related to 'torid' and 'toropi'.
- *Un registru completat la școala de antrenori (fig.)* → TACTIC: **LEXICAL** (LEXICAL, OBLIQUE, LEXICAL) — The '(fig.)' marker signals a figurative reading: the 'register' filled in at a coaches' school is the tactical one, i.e. the tactic (registru tactic) taught to football trainers.
- *Luat de la genunchi în jos* → FLUIER: **LEXICAL** (LEXICAL, LEXICAL, LEXICAL) — pivot: «FLUIER» (în soluție) | suprafață: something taken/located from the knee downward (a body part below the knee) | intenție: the answer word in its less common sense: fluier =
- *Constatare nedorită după vizita hoților* → DAUNA: **OBLIQUE** (OBLIQUE, DIRECT, OBLIQUE) — The clue plainly describes the damage (daună) one discovers after a burglary; no hidden meaning or wordplay.
- *Victime într-un târg necinstit* → NAIVI: **OBLIQUE** (OBLIQUE, LEXICAL, OBLIQUE) — pivot: «târg» (în definiție) | suprafață: victims in a dishonest town/marketplace | intenție: victims of a dishonest deal (târg = bargain, transaction)
- *Negru pregătit cu artă* → ONIX: **OBLIQUE** (OBLIQUE, OBLIQUE, OBLIQUE) — Onyx (onix) is a typically black ornamental stone that is polished and worked artistically; the clue is a transparent periphrasis for it.
- *Circulaţia pe drumuri lăturalnice (pl.)* → ABATERI: **LEXICAL** (LEXICAL, LEXICAL, OBLIQUE) — pivot: «ABATERI» (în soluție) | suprafață: traffic on side roads, away from the main road | intenție: the answer word in its less common sense: abatere = detour, going off the main
- *A lucra încrucişat* → TESE: **OBLIQUE** (OBLIQUE, OBLIQUE, OBLIQUE) — Weaving (țese) is work done with threads crossing each other, as in cross-stitch; the clue is a transparent periphrasis for the verb 'to weave'.
- *Apreciat mod de prezentare* → PREGNANT: **LEXICAL** (LEXICAL, LEXICAL, OBLIQUE) — pivot: «PREGNANT» (în soluție) | suprafață: an appreciated/expressive manner of presenting something | intenție: the answer word in its rhetorical sense: pregnant = full of meaning
- *Ţinte astronomice* → STELE: **OBLIQUE** (OBLIQUE, DIRECT, OBLIQUE) — A plain definition: astronomical targets/objects are stars (stele).
- *Aflată în bună stare* → LENEVIE: **CONTEXTUAL** (CONTEXTUAL, CONTEXTUAL, UNCLEAR) — suprafață: something (an object, a person) that is in good condition / good health | intenție: allusion to the proverb 'lenevia e cucoana mare': laziness lives well-off, a wealthy 
- *Cerberi pentru oameni păcătoşi* → DRACI: **OBLIQUE** (OBLIQUE, OBLIQUE, OBLIQUE) — Cerber is the guardian of the underworld; 'Cerbers for sinful people' transparently evokes devils (draci), who torment the damned in hell.
- *O lume într-o carte* → ATLAS: **OBLIQUE** (OBLIQUE, DIRECT, OBLIQUE) — A plain definition: an atlas is a book containing the world (maps).
- *Suferind de spondiloză cervicală* → ATLAS: **CONTEXTUAL** (CONTEXTUAL, OBLIQUE, CONTEXTUAL) — Cervical spondylosis affects the neck vertebrae; the first cervical vertebra is called the atlas, so the 'sufferer' is this vertebra.
- *Condiție acceptată cu multă ușurință* → LEJERITATE: **TIE** (DIRECT, CONTEXTUAL, OBLIQUE) — suprafață: a condition (e.g., a term or requirement) that is readily accepted because it is lenient | intenție: the state of ease/relaxedness itself: 'ușurință' (with which it is a
- *Izvor natural cu apă rece* → NOR: **CONTEXTUAL** (LEXICAL, CONTEXTUAL, CONTEXTUAL) — suprafață: a natural spring (water source) with cold water | intenție: a cloud (nor), a natural source that 'pours' cold water as rain
- *Susținător predilect al crucii cu brațele îndoite* → NAZIST: **OBLIQUE** (OBLIQUE, OBLIQUE, OBLIQUE) — 'Crucea cu brațele îndoite' is a transparent periphrasis for the swastika, so its devoted supporter is a Nazi.
- *Nota zero la purtare* → NECUVIINTA: **OBLIQUE** (OBLIQUE, OBLIQUE, OBLIQUE) — A zero grade in conduct (purtare) signifies bad behavior, which is 'necuvii(n)ță' (impropriety). A transparent periphrasis requiring no re-reading of the clue.
- *O completare la garderobă* → PETIC: **OBLIQUE** (OBLIQUE, CONTEXTUAL, OBLIQUE) — suprafață: an item added to one's wardrobe, e.g. a new piece of clothing | intenție: a patch (petic) sewn on to complete or repair a garment
- *Albit de trudă* → MORAR: **CONTEXTUAL** (LEXICAL, CONTEXTUAL, CONTEXTUAL) — suprafață: someone whose hair turned white from hard labor/old age | intenție: a worker whitened by flour dust: the miller
- *Una cu câinele la plimbare* → LESA: **CONTEXTUAL** (CONTEXTUAL, LEXICAL, CONTEXTUAL) — pivot: «LESA» (în soluție) | suprafață: a woman (Una = a female) walking a dog | intenție: the thing accompanying the dog on the walk: the leash (lesă)
