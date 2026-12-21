# Plan: matched direct-clue control, with prefix and random-letter hint ladders, CB models only

Status: **plan only, revision 2.** Written 2026-12-20. Changes from revision 1:
- solvers are the 7 CB models only;
- the hints are a length hint, then a prefix ladder and a random-letter ladder of 1–3 letters each;
- the cost and schedule are updated.

## Question

Same answers, same hints, only the clue changes. How much easier is the 3,000-item PolyCross sample when
each original clue is replaced by a **direct, crossword-style definition of the same answer**? Is the
gain larger for clues that hide a second meaning? Does it depend on *which* letters the hint reveals: a
prefix, or random positions (closer to the crossing letters a real solver has)?

## Design at a glance

| Factor | Levels |
|---|---|
| Items | 3,000 sample rows = 2,989 distinct (clue, answer) pairs, all of them |
| Clue set | **Original** (published) vs **Direct** (written by GLM-5.3) |
| Stratum (existing 3-model labels) | hidden meaning: 3/3 POLY (741) or 2/3 (653); no hidden meaning: 0/3 (880) or 1/3 (715); WORDPLAY/FRAGMENT/UNCLEAR (130) reported separately |
| Hint | **Len** (length only), **P1–P3** (prefix ladder), **R1–R3** (random-letter ladder): 7 conditions |
| Solver | the 7 CB models: labellers (DeepSeek, GLM, Muse) vs independent (Nemotron, Granite-5.0, Ergo, Inkling) |

**Primary estimand,** per hint condition: the difference-in-differences

DiD = (acc_Direct − acc_Original | hidden) − (acc_Direct − acc_Original | not hidden)

Any general advantage of LLM-written clues for LLM solvers appears in both terms and cancels.

**Secondary estimands:**
- the raw paired gap Direct − Original per stratum;
- prefix vs random at the same k;
- whether the letter type interacts with the clue type.

## Hint ladders

**How many letters: k = 1, 2, 3, capped at |a| − 1,** so the hint never spells out the answer. On the
sample's answer lengths:

| k | Share of the answer revealed (mean) | Hidden letters (mean) | Items where the cap applies |
|---|---:|---:|---|
| 1 | 22% | 4.2 | none |
| 2 | 44% | 3.2 | none |
| 3 | 58% | 2.5 | 21.1% (the 3-letter answers get 2 letters) |
| 4 *(not used)* | 68% | 1.9 | 43.9% |

k=4 is left out: it would be capped for 44% of items, so it adds little over k=3 and costs a full
condition. The cap removes the fully revealed items that inflated the paper's k=4 numbers (REVIEW M4).
k=3 is also reported on answers of ≥4 letters only, where the cap never applies.

**Letter positions:**
- **Prefix:** the first k letters.
- **Random:** k positions drawn uniformly without replacement from all positions, so they may include the
  first letter.
  - The seed is per item, so the **same positions are used for the Original and the Direct clue** of an
    item (paired).
  - The ladder is **nested:** R2's positions contain R1's, and R3's contain R2's. Each step adds exactly
    one letter.
  - As a check, the random-ladder results are also reported excluding draws that include position 1.

**Hint format.** Both ladders use one **mask** format, so the ladders differ *only* in which positions
are revealed:

```
HINT: Răspunsul are 6 litere: O C _ _ _ _      (prefix, k=2)
HINT: Răspunsul are 6 litere: _ C _ _ A _      (random, k=2)
```

- A new prompt `INSTRUCTION_V3_MASK` keeps v3's text and its few-shot examples (OCUPAT/ROASA/SAC). The
  examples show masks of the same type and k as the condition.
- **Len** uses the existing v2 prompt unchanged.
- This replaces the paper's v3 wording ("…și începe cu OC"). No old model is re-run here, so there is no
  comparability to lose, and masks are closer to how a solver sees a grid.
- Few-shot examples are identical across the two clue sets. They are polysemantic, which if anything
  favours the Original set, so the measured gap is conservative.

## Phase A: generate the direct clues (GLM-5.3, `reasoning_effort=low`)

Unchanged from revision 1:
- **Few-shot:** the 10 examples in `straight_clue_samples.json`. The matching example is dropped for the
  8 sample items that share its answer.
- **Input:** the answer, its length, and the original clue (only to fix the sense and the form). For
  hidden-meaning items, also the labellers' `intended_sense`.
- **Rules, enforced by `RepairTemplateStrategy`:**
  - 2–6 words;
  - the same `(pl.)`/`(sg.)`/`(fem.)`/`(masc.)`/`(N cuv.)` markers as the original;
  - no word sharing the answer's stem;
  - no content word reused from the original clue;
  - valid JSON.
- **Pilot of 50 items → you review → full run.** About 3,500 calls, about 20 min.

## Phase B: verify the direct clues

Unchanged:
- Muse and DeepSeek (reasoning off) run `classify_clues.py` on each direct clue. Neither may say
  POLY_* or UNCLEAR.
- Failures are regenerated once with feedback. Those that still fail are flagged `direct_unverified`.
- We read 100 random pairs, then **freeze `data/polycross_direct3000.json`** (commit it).
- About 6,900 calls, about 1 h.

## Phase C: solve both clue sets with the 7 CB models

- **Solvers:**
  - DeepSeek-V4.1-Flash, GLM-5.3, Muse-Spark (labellers);
  - Nemotron-3-Ultra, Granite-5.0-230b, Ergo, Inkling-2-Small (independent).
- **GLM wrote the Direct clues,** so its Direct results are reported separately and excluded from the
  pooled estimates.
- **Reasoning settings:** as for labelling (GLM low, DeepSeek/Muse minimal, Nemotron default). The three
  untested models get the lowest setting at which they reliably finish. Every setting is recorded with
  the run.
- **Output validation:** valid JSON with an `answer` field, through `RejectionSamplingStrategy` with
  loop budget 3. Length and letter compliance are **not** enforced: they are measured as error
  categories.
- **Driver:** `src/crosswords/solve_cb.py`, one process per model.
  - All 7 conditions × 2 clue sets go through one queue with a shared rate limiter.
  - Results are appended to JSONL as they arrive; it supports `--resume`; requests time out after 300 s.
  - Items are shuffled once with a fixed seed, and all 14 calls of an item are queued together. Stopping
    at any point therefore leaves a random, fully paired subsample.
  - Instructions and few-shot examples come first and the item last, so the gateway's prefix cache
    applies.
- **Smoke test first:** 7 models × 20 items × {Len, P2, R2} × 2 sets, about 840 calls. It fixes the
  reasoning settings for the 3 untested models, checks that the masks are parsed correctly, and measures
  throughput at concurrency 24 and 64.

### Call budget

| | Per model | 7 models |
|---|---:|---:|
| 7 conditions × 2 clue sets × 2,989 pairs | 41,846 | 292,922 |
| + about 15% retries | | **≈ 337,000** |

**Staging,** so the main result arrives early and the second stage can be stopped or adjusted:

| Stage | Conditions | Calls | Gives |
|---|---|---:|---|
| **1** | Len, P2, R2 | ≈ 144,000 | The DiD without letters and at k=2; prefix vs random at k=2 |
| **2** | P1, P3, R1, R3 | ≈ 193,000 | The full ladders and the shape of the curves |

**Wall time.** At the observed rates (concurrency 24), one model's 41.8k calls take:
- Nemotron (about 240/min): about 3 h;
- GLM (about 170/min): about 4 h;
- Muse (about 150/min): about 4.5 h;
- DeepSeek (about 30/min): **about 23 h.** That is the bottleneck.

DeepSeek options, decided from the smoke test:
- (a) concurrency 64, if the gateway allows it: about 9 h;
- (b) reasoning off for solving, which is fast, and is recorded as DeepSeek's setting.

Throughput for the other 3 models is unknown until the smoke test. With (a), Stage 1 is about one
overnight run and Stage 2 a second.

## Phase D: analysis (`src/crosswords/analysis/direct_control.py`, no LLM)

1. **Ladder plot:** accuracy vs hint level (Len, 1, 2, 3). Lines for Original/Direct × prefix/random,
   one panel per stratum, models pooled (excluding GLM on Direct), with per-model panels in the appendix.
2. **Main table:** accuracy for Original vs Direct per model × condition. Paired McNemar test, plus a
   **puzzle-clustered bootstrap** CI (792 puzzles).
3. **DiD per condition,** hidden vs not hidden, with the 3/3 vs 0/3 contrast as a robustness check:
   per model, pooled, and labellers vs independent. If the DiD is similar for both groups, the strata
   are not merely "what LLMs find hard".
4. **Prefix vs random at the same k,** paired on the same item and clue, broken down by clue type and
   stratum. This tests whether hidden-meaning clues gain more from letters wherever they fall.
5. **Robustness:** a logistic GLMM, correct ~ clue_type × hidden × hint + (1 | item) + (1 | model).
   Also:
   - k=3 on |a| ≥ 4 only;
   - results without the `direct_unverified` items;
   - results by answer length and by answer frequency;
   - GLM self-preference (its Direct gain vs the other models').
6. **Error categories** per condition: no answer / wrong length / letters not respected / one letter off /
   other word fits the hint. Also, how often a wrong Original prediction fits the surface reading
   (using the stored `surface_sense`).
7. **Reference point (no new calls):** the 282 short ThemCross clues as a human-written direct set. This
   is optional; it needs CB solver runs at about 282 × 7 conditions × 7 models ≈ 14k calls.

## Total cost

| Phase | Calls |
|---|---:|
| A. Generation (pilot + full) | ~3,500 |
| B. Verification + regeneration | ~6,900 |
| C. Smoke test | ~840 |
| C. Stage 1 (Len, P2, R2) | ~144,000 |
| C. Stage 2 (P1, P3, R1, R3) | ~193,000 |
| **Total** | **~348,000** |
| *Optional:* ThemCross-short reference | ~14,000 |

## Order and checkpoints

1. Phase A pilot (50) → **you review** → full generation.
2. Phase B → read 100 → **freeze and commit `polycross_direct3000.json`**.
3. Smoke test → fix the reasoning settings, DeepSeek option (a) or (b), and concurrency.
4. **Stage 1** overnight → interim analysis → **go / no-go for Stage 2**.
5. Stage 2 → full analysis and report.

## Decisions needed

1. **Hint levels:** k = 1–3 with the |a| − 1 cap (recommended), or a different range?
2. **Hint format:** one mask format for both ladders (recommended), or keep the paper's "…și începe cu"
   wording for the prefix ladder?
3. **DeepSeek:** decide after the smoke test between (a) higher concurrency and (b) reasoning off. Do you
   have a preference?
4. **ThemCross-short reference:** include it (about 14k calls) or skip it?
