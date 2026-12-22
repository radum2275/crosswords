# Instrucțiuni: verificarea taxonomiei definițiilor (pilot, 100 de definiții)

## Scopul

Vrem să verificăm o clasificare a definițiilor rebusiste din PolyCross. Întrebarea principală este dacă
definiția **înșală**: dacă lectura ei evidentă îl duce pe rezolvitor în altă direcție decât soluția.
Taxonomia completă, cu definiții și exemple, se află în `taxonomy.pdf` (în engleză). Pe scurt:

| Categorie | Grup | Pe scurt | Exemplu |
|---|---|---|---|
| **LEXICAL** | sens ascuns | Un cuvânt sau o expresie are două sensuri, iar soluția cere sensul mai puțin evident (polisemie, omonimie, expresie luată ad litteram, nume comun care este și nume propriu). Cuvântul-pivot este de obicei în definiție, dar poate fi chiar soluția, când definiția descrie un sens mai rar al ei. | *Timpul negativ* → GEROS |
| **CONTEXTUAL** | sens ascuns | Niciun cuvânt nu își schimbă sensul, dar definiția în ansamblu are două lecturi: lectura firească evocă altă situație decât cea vizată. | *Restanțier la proba orală* → MUT |
| **DIRECT** | fără sens ascuns | Definiție simplă sau sinonim. | *A se deplasa prin apă* → ÎNOTA |
| **OBLIQUE** | fără sens ascuns | Definiție ocolită (perifrază, metaforă transparentă, exemplu, asociere) care cere cunoștințe sau deducție, dar nu înșală. | *Accesoriu natural și nedorit pentru haine* → SCAI |
| **WORDPLAY** | formă | Joc de litere (de obicei marcat cu „!”). | *Introducere în ergonomie!* → ERG |
| **FRAGMENT** | formă | Soluția nu este un cuvânt de sine stătător. | *Praf de îndulcit* → TOS |
| **UNCLEAR** | formă | Legătura dintre definiție și soluție nu poate fi reconstituită, sau perechea pare greșită. | *Un punct central* → ORI |

**Gradul de înșelare**:
- 0 = deloc (lectura evidentă duce la soluție);
- 1 = ușor (lectura evidentă duce în altă parte, dar cea vizată este la îndemână);
- 2 = puternic (lectura evidentă este firească și duce clar în altă parte).

## Pasul 1 (fără etichetele modelelor): `expert_1_blind.csv`

Pentru fiecare dintre cele 100 de definiții, completați categoria, gradul de înșelare (0, 1 sau 2), opțional
pivotul sau lectura înșelătoare, și orice comentariu.

Vă rugăm să faceți acest pas **înainte** de a deschide al doilea fișier. Așa putem măsura cât de bine se
potrivesc modelele cu judecata unui expert, fără ca etichetele lor să vă influențeze.

## Pasul 2 (cu etichetele modelelor): `expert_2_review.csv`

Aceleași definiții, în aceeași ordine, cu eticheta majoritară dată de trei modele (DeepSeek, GLM, Muse),
etichetele fiecărui model și analizele lor (în engleză). Marcați acordul (DA / NU / PARȚIAL), eticheta
corectă atunci când nu sunteți de acord și un comentariu. Analizele modelelor pot fi greșite; ne
interesează în special greșelile.

## Trei întrebări (răspuns liber, la final)

1. Granița dintre CONTEXTUAL și OBLIQUE este clară? Unde ați ezitat?
2. Gradul de înșelare (0–2) este util, sau ar fi suficient un simplu da/nu?
3. Când sensul ascuns aparține soluției (de exemplu *Intrare cu chei potrivite* → BROASCA, unde „broască”
   înseamnă și „încuietoare”), considerați că definiția are un sens ascuns?

## Note practice

- Fișierele se deschid în Excel (separator „;”, codare UTF-8).
- Soluțiile sunt scrise fără diacritice, ca în corpus.
- Ordinea definițiilor este aleatorie.
