# Plan: classifying the clue types in PolyCross

Status: **plan only, nothing implemented.** Written 2026-12-20.

## Why this comes first

Several fixes in `PLAN.md` assume we know what PolyCross contains:

- the within-PolyCross split by clue type (REVIEW C1, M3);
- the choice of items that can get a direct counterpart (W1, only for semantic-misdirection clues);
- the surface-reading analysis of failures (M7);
- the corrected dataset description in the paper ("no formal conventions" is false).

Every later analysis is stratified by these labels, so they have to be defined and validated before
anything else.

## What the data looks like (no LLM used)

Full corpus (`data/polycross_data.json`): 30,819 records from 810 puzzles. 26,117 have answers of ≥3
letters, which is **25,392 distinct (clue, answer) pairs** (725 exact duplicates) and 24,777 distinct
clue strings. The 3,000-item sample (`polycross_sample3000.json`) is drawn from these.

Surface markers in the ≥3-letter set, from a regex pass:

| Feature | Items | % |
|---|---:|---:|
| Any parenthetical | 1,894 | 7.3 |
| `...` / `…` in clue | 1,328 | 5.1 |
| Number marker `(sg.)`, `(pl.)`, `(sing.)` | 1,187 | 4.5 |
| Clue ends with `!` (letter-play convention) | 565 | 2.2 |
| Answer appears as a substring of the clue's letters | 549 | 2.1 |
| Answer has lowercase grid letters | 297 | 1.1 |
| Answer appears reversed in the clue | 261 | 1.0 |
| Register markers `(pop.)`, `(reg.)`, `(înv.)`, `(var.)`, … | 84 | 0.3 |
| Multi-word marker `(N cuv.)` | 82 | 0.3 |

Gender markers `(fem.)`/`(masc.)`, the `d. g.`/`d. n. p.` abbreviations and `(dim.)` also occur.

Markers cover only about 15% of items, so **most of the mechanism is not visible on the surface**, and a
model (or a person) has to read each clue. A random sample of 60 showed at least these kinds:

| Kind | Example |
|---|---|
| One word read in another sense | *Adâncit în mină* → RID (*mină* = facial expression, not a mine) |
| Idiom read literally | *Chemată în judecată* → RAȚIUNE |
| Hidden ambiguous operator | *Deosebit de văratică* → IERNATICĂ (*deosebit de* = "very" / "different from") |
| Letter play | *Unitate centralizată!* → ITA (the centre of un**ITA**te) |
| Associative / functional | *Gălbenuș de ou* → PUI |
| Named-entity pun | *Fenomen din fotbalul nostru, devenit general* → IORDĂNESCU |
| Fragment or variant answer | *Speranță pentru un trai mai luminos* → LICAR and LICĂRIRE |
| Apparently direct (no misdirection) | *Un bărbat lipsit de modestie* → AROGANT; *Cuprins de necazuri* → OPRIMAT |

The last row matters: the editors' "no monosemantic clues" rule is not absolute, and the share of direct
clues is something the paper must report.

## Draft taxonomy (to be finalized in step 1)

A label is attached to each **(clue, answer) pair**, not to the clue string. The same clue with two
answers may work differently for each.

**A. Mechanism.** One primary label, plus an optional secondary one.

| Code | Mechanism | Definition |
|---|---|---|
| `LEX` | Lexical polysemy / homonymy | One word in the clue is read in a less obvious sense (*mină*, *legat*, *culoare*) |
| `PHR` | Phrasal reinterpretation | An idiom or fixed phrase is taken literally, or a phrase is re-parsed (*chemată în judecată*) |
| `SYN` | Syntactic / role reanalysis | Same words, different grammatical role, scope or attachment (*deosebit de*) |
| `ASSOC` | Associative / metonymic | The answer is linked by function, part-whole or cause, with no single pivot word (*Gălbenuș de ou* → PUI) |
| `ENT` | Named-entity / cultural pun | Requires recognising a person, place or brand behind a common word (IORDĂNESCU) |
| `ORTH` | Letter play | The answer is built from clue letters: hidden, reversed, half, ends, centre. Usually marked `!` |
| `FRAG` | Fragment / partial answer | The answer is not a full word: a truncation, prefix or grid-forced piece (ATOT, TRIA, LICAR) |
| `DIRECT` | Direct definition | No misdirection: the obvious reading gives the answer |
| `UNCLEAR` | Cannot determine | The link cannot be reconstructed, or the record looks erroneous or mis-extracted |

**B. Answer properties.** Mostly computed by rules, with an LLM only where needed:

- **multi-word:** the clue has `(N cuv.)` or the LLM says so;
- **answer form:** lemma, inflected form, abbreviation/symbol, proper name or fragment;
- **crosswordese:** frequency in the corpus (≥5 = frequent); computed, no LLM;
- **grid letters:** the answer has lowercase intersection letters; computed.

**C. Clue properties.** All by rule: marker flags (`!`, `…`, number, gender, register, `N cuv.`) and
clue length in words.

**D. Free-text fields, for later work packages.** The LLM returns these; they are not labels:

- `surface_reading`: the misleading obvious reading;
- `intended_reading`: the reading that leads to the answer;
- `pivot`: the word(s) carrying the ambiguity (for `LEX`, `PHR`, `SYN`);
- `confidence`: 1–3.

The `pivot` and `intended_reading` fields are what W1 (direct clues for the same sense) and the
sense-identification probe (M7) need, so collecting them now avoids a second pass.

## Method

The labels will be used to explain *LLM failures*, so they cannot rest on LLM judgement alone:

- LLMs explain PolyCross clues poorly. In the ICLR study, about half of the correct-answer rationales
  were good.
- A classifier that does not understand a clue tends to call it `DIRECT` or `UNCLEAR`, so its errors are
  correlated with item difficulty. That would bias exactly the analysis we want.

The design is therefore **expert gold first, LLMs second, with agreement measured**.

| Step | What | Who | LLM calls |
|---|---|---|---:|
| 0 | **Smoke test** of the 7 CB gateway models: availability, JSON compliance, one Romanian clue each, latency | script | 14 |
| 1 | **Codebook.** Authors and expert read about 200 stratified items (oversampling every marker, 1/3 unmarked), finalize the taxonomy, and write the guidelines with 2–3 anchor examples per code. In parallel, one strong model does *open* coding of the same 200 (free-text mechanism) to surface categories we missed | expert + 1 model | 200 |
| 2 | **Gold set.** The expert labels 300 items: 200 from the 3,000 sample and 100 extra rare-marker items. A second native annotator labels 100 of them blind. Report Cohen's κ on the primary mechanism and on `DIRECT` vs not. Items from step 1 are excluded, so the codebook is not tuned on its own test set | humans | 0 |
| 3 | **Model and prompt selection.** All 7 CB models on the 300 gold items, one item per call, temperature 0. Score accuracy and κ vs the expert, per-class F1 (especially `DIRECT` and `ORTH`), and JSON validity. One prompt revision on the top 3. Also test batching 10 items per call on the top 3, to see whether it hurts agreement | script | ~3,400 |
| 4 | **Label the 3,000 sample** with the selected configuration (see options below) | script | 3,000–9,900 |
| 5 | **Arbitration.** Where the ensemble disagrees, the best model sees the clue, answer and the votes and decides. The expert reviews 150 of these items plus 100 random agreed items as a spot check (agreement reported) | 1 model + expert | ~1,000 |
| 6 | *(Optional)* **Full corpus**, the remaining ~22.4k distinct pairs, so the dataset statistics in the paper cover the released data | script | 2,300–22,400 |

Rule-based features (B, C) are computed in a separate script with no LLM, and are needed in step 1
anyway to stratify the sample.

### Step 4 options

- **(a) Single best model, one item per call: 3,000 calls.** Choose this if the best model reaches about
  human-human κ on the gold set. Low-confidence items (`confidence` = 1, or `UNCLEAR`) go to the expert.
- **(b) Ensemble of the 3 best models from different families, with majority vote: about 9,900 calls**
  including about 10% format retries. Recommended if no single model reaches the human κ. Agreement
  between the models then gives a per-item reliability score that we can report.

The choice is made from the step-3 numbers, not in advance.

## Call and token estimate

| Scenario | Calls |
|---|---:|
| Core path, single model (steps 0–5, 4a) | **about 7,600** |
| Core path, 3-model ensemble (steps 0–5, 4b) | **about 14,500** |
| Plus full corpus, best model, 10 items per call | +2,300 |
| Plus full corpus, best model, one item per call | +22,400 |

**Tokens per single-item call:**
- about 2,000 input: the codebook with anchors is about 1,200, plus 6 few-shot examples and the item;
- about 300 output for the JSON;
- reasoning models (e.g. DeepSeek-V4.1, Nemotron-3-Ultra, GLM-5.3, if they think by default) add
  500–2,000 hidden tokens.

The core ensemble path is therefore **about 29M input tokens and 4–30M output tokens**, depending on how
many reasoning models are selected. Batching 10 items per call cuts the input about 6×, since the
codebook is sent once per batch. Step 3 measures whether that costs agreement.

**Budget limits unknown:** the CB gateway's rate limits and quota are not known yet. Step 0 should
measure throughput.

## Models

The CB gateway (`CB_BASE_URL`, `/v1/models`) currently serves:

- `rits/Amazon-FMR/Ergo`
- `rits/deepseek-ai/DeepSeek-V4.1-Flash-1017`
- `rits/ibm-research/granite-5.0-230b-preview-r261008a`
- `rits/meta-models/Muse-Spark-Open-816B-A42B-NVFP4`
- `rits/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`
- `rits/thinkingmachines/Inkling-2-Small`
- `rits/zai-org/glm-5-3`

None of them is among the five evaluated models, which keeps the labeller separate from the models being
analysed. Granite-5.0 is the closest relative (the same family as Granite-4.0-small); note it if it is
selected. We have no prior on their Romanian ability, so step 3 is the selection, not a formality.

## Implementation notes (for when this is approved)

- **Config.** Add `configs/cb_models.json` with litellm records (`model_id: "openai/rits/..."`).
  `backends.py` hardcodes `ANTHROPIC_BASE_URL`/`ANTHROPIC_AUTH_TOKEN` for the litellm path, so add
  optional per-record `base_url_env`/`token_env` fields (defaulting to the current ones) and set them to
  `CB_BASE_URL`/`CB_AUTH_TOKEN`. Register the new file in `available_models()`.
- **Scripts.**
  - `src/crosswords/clue_features.py` computes the rule-based features for the full corpus. No LLM;
    output `data/clue_types/features.jsonl`.
  - `src/crosswords/classify_clues.py` does the LLM labelling. It reuses `runner.py`
    (`run_throttled`, `throttle_backend`) and `RepairTemplateStrategy` with a validator for the JSON
    schema and the allowed codes. It supports `--resume`, `--batch_items`, and `--items` (gold / sample
    / full).
  - `src/crosswords/analysis/clue_types.py` computes κ, per-class F1, the confusion matrix, label
    distributions, and accuracy of the existing LLM runs by type (joined to
    `data/results/analysis/predictions.csv`).
- **Gold annotation.** Use a spreadsheet exported from the stratified sample: clue, answer, code,
  secondary code, pivot, comment. The model never sees the expert's labels, and the gold items are never
  used as few-shot examples.
- **Prompt language.** Romanian clue, English instructions and codebook. Ask for the Romanian
  `surface_reading`/`intended_reading` (with an English gloss) so the expert can check them.
- **Outputs.** `data/clue_types/{gold,sample3000,full}_labels.jsonl`, each record keyed by
  (`filePath`, clue, answer).

## Analyses this enables (after labelling)

1. **Composition of PolyCross:** the share of each mechanism, the `DIRECT` rate, and markers by
   mechanism. This replaces the "no formal conventions" claim.
2. **Accuracy of the existing runs by mechanism** (5 models × v1–v5). No new solving calls: the
   predictions are already in `predictions.csv`. The key result is `DIRECT` vs `LEX`/`PHR`/`SYN`, the
   first within-dataset evidence on C1.
3. **Candidate pool for W1:** `LEX`/`PHR`/`SYN`/`ASSOC` items with a pivot, ready for direct-clue
   writing.
4. **Benchmark subsets:** a "semantic misdirection" core subset, with `ORTH`/`FRAG` reported
   separately.

## Decisions needed before implementing

1. **Expert time.** Steps 1–2 need about 4–6 h for the codebook and about 5 h for 300 gold labels. Is
   that available? Who is the second annotator?
2. **Scope.** Label only the 3,000 sample (the core path), or the full corpus too (step 6)? Recommended:
   sample first. Do the full corpus with the batched best model only if step 3 shows batching is safe.
3. **Taxonomy granularity.** Keep `LEX`/`PHR`/`SYN` separate (more informative, lower κ) or merge them
   into one `SEM` class? Recommended: keep them separate in the codebook and report both the fine and the
   merged κ, merging if fine-grained κ < 0.6.
