# Plan: filtering the full PolyCross corpus to polysemantic clues

Status: **plan only.** Written 2026-12-20. Builds on the 3,000-sample labelling in `data/clue_types/`
(see `data/clue_types/analysis/REPORT.md`).

## Goal

Label every (clue, answer) pair of the full PolyCross corpus with **DeepSeek-V4.1-Flash, GLM-5.3 and
Muse-Spark**. The new main PolyCross dataset keeps only the pairs labelled **POLY_WORD or POLY_PHRASE**:
clues with a hidden meaning. Nemotron is dropped because it was the outlier on the sample (κ ≈ 0.12 with
each other model).

## Scope and numbers

| | Count |
|---|---:|
| Records in `data/polycross_data.json` | 30,819 |
| … with answers of ≥3 letters (as in the paper) | 26,117 |
| … distinct (clue, answer) pairs | **25,392** (810 puzzles) |
| Already labelled by all three models (the 3,000 sample) | 2,989 |
| **Left to label** | **22,403** |

Two-letter answers stay out, as before. Labels attach to **distinct pairs**: duplicate records share one
label, and the same clue with two different answers gets two labels.

## The keep rule (the main decision)

Estimated from the three models' votes on the 2,989 sample pairs:

| Rule | Share of pairs | Est. full-corpus size | Claude v2 acc. | Claude v3 k=2 acc. |
|---|---:|---:|---:|---:|
| 0 of 3 say POLY (excluded under any rule) | 29.4% | ~7,500 | 14.5 | 63.2 |
| ≥1 of 3 | 70.6% | ~17,900 | | |
| **≥2 of 3 (majority)** | **46.6%** | **~11,800** | 5.3 (2 votes) | 47.4 (2 votes) |
| 3 of 3 (unanimous) | 24.8% | ~6,300 | 4.6 | 40.8 |

(v3 k=2 is on informative items only. The gpt-oss pattern is the same: 13.3 → 4.6 at v2 and
50.7 → 33.4 at v3 k=2.)

**Recommendation: majority (≥2 of 3) defines the main dataset, and unanimity is kept as a flag**
(`poly_core`). The two rules have similar difficulty (47.4 vs 40.8 for Claude at k=2), but majority keeps
almost twice as many items. Unanimity is the natural "high-confidence" subset for robustness checks and
for any human validation.

**Keep the rest, labelled, as a control.** The ~13.5k pairs that fail the rule are the
**within-corpus control** the reviewers asked for (REVIEW C1). They come from the same puzzles, the same
editors and the same answer distribution, but have no hidden meaning by the same labelling. Release them
as `polycross_other` with their labels. Do not delete them.

**Category of a kept pair.** The majority between POLY_WORD and POLY_PHRASE among the POLY voters; ties
go to POLY_WORD. Also store the **pivot**: the pivot named by most POLY voters, using token overlap; on
the sample, 86% of POLY voters' pivots overlap with another voter's.

## Method

1. **Reproducibility check first** (~900 calls, ~15 min). Re-label 300 sample pairs with each of the three
   models and measure test–retest agreement. No temperature was set in the sample run, so the providers'
   defaults applied. If the gateway accepts it, set temperature 0 for the full run and re-label the
   sample under the same settings. Otherwise report the test–retest κ as the ceiling on agreement.
2. **Full run:** 22,403 pairs × 3 models with the unchanged prompt and settings, so the sample and full
   labels are comparable:
   - GLM `reasoning_effort=low`, DeepSeek `minimal`, Muse `minimal`;
   - 300 s request timeout, results appended as they arrive, resumable;
   - DeepSeek pairs where reasoning hits the token cap are re-run with reasoning off, as on the sample,
     and flagged `fallback`.
3. **Retry pass:** one `--resume` per model for leftover failures. Pairs still missing a vote are decided
   on the two remaining votes only if those agree, and are flagged `two_votes`.
4. **Build the datasets** (`src/crosswords/build_polycross_poly.py`, no LLM).
5. **Checks before adopting it** (no LLM):
   - label distribution on the full corpus vs the sample (they should match within about 1–2 pp);
   - '!' clues → WORDPLAY rate (87% on the sample);
   - composition of the kept set by answer length, answer frequency, puzzle and markers, against the
     dropped set;
   - a reading pass over 100 random kept and 100 random dropped pairs (by you or me) to catch systematic
     errors before the files are frozen.

## Cost and time

| Model | Calls | Observed rate (concurrency 24) | Wall time |
|---|---:|---:|---:|
| GLM-5.3 | ~22,600 (1% retries) | ~170/min | ~2.2 h |
| Muse-Spark | ~22,400 | ~150/min | ~2.5 h |
| DeepSeek-V4.1-Flash | ~29,600 (32% retries) + ~1,100 fallback | ~30/min | **~12 h** |
| Reproducibility check | ~900 | | ~15 min |
| **Total** | **~76,600 calls** | | |

- **Tokens, rough:** ~120M input (about 1.6k per call) and ~120M output. DeepSeek accounts for about
  two-thirds of the output, at 2–4k reasoning tokens per call.
- **DeepSeek is the bottleneck.** Options:
  - (a) raise its concurrency to 48–64 after a 5-minute test, if the gateway allows it: about 5–6 h;
  - (b) run it with reasoning off throughout. That is about 2 s per call, so under 1 h, but the sample
    labels were made with reasoning on, so the sample would need re-labelling for consistency;
  - (c) accept about 12 h overnight.

  Recommended: (a), falling back to (c).
- All three models run in parallel; the whole job is one overnight run.

## Outputs

- `data/clue_types/labels_full_{model}.jsonl` — raw labels; the sample labels are reused, not re-requested.
- `data/polycross_poly.json` — **the main dataset**: one record per distinct kept pair.
- `data/polycross_other.json` — the non-polysemantic control, same schema.
- `data/clue_types/analysis/full_REPORT.md` — distribution, agreement, the checks above, and the sizes of
  `poly` / `poly_core` / `other`.

Record schema:

| Field | Meaning |
|---|---|
| `clue`, `answer` | `answer` keeps the original casing; lowercase letters are grid intersection cells |
| `answer_norm` | Diacritic-free uppercase answer |
| `filePaths`, `n_records` | All source puzzles, and the number of duplicate records |
| `poly_votes` | 0–3 |
| `category` | POLY_WORD / POLY_PHRASE, or the majority non-POLY label in `other` |
| `poly_core` | True if all three models say POLY |
| `pivot`, `surface_sense`, `intended_sense` | From the majority POLY voter |
| `votes` | Each model's category, pivot and confidence |
| `flags` | `fallback`, `two_votes`, `multi_gold` (the clue string has other gold answers) |

## Consequences for the rest of the work

- **Existing results stay usable without new solver calls.** Define the evaluation sample as the 3,000
  sample restricted to kept pairs: about 1,400 poly items and about 1,600 other items. All 5 models ×
  11 conditions are rescored from `predictions.csv`. This gives the paired Poly-vs-Other comparison
  immediately.
- *(Optional, later)* Draw a fresh 3,000-item sample from `polycross_poly.json`. This needs new solver runs:
  5 models × 11 conditions × the ~1,600 new items, about 88k solver calls. Only worth doing if about
  1,400 items turn out to be too few.
- **Circularity must be stated in the paper.** The filter is LLM-defined. Clues that LLM labellers see as
  polysemous are also harder for LLM solvers, so part of the Poly–Other gap may come from the selection
  itself. Mitigations:
  - (i) report both the majority and the unanimous definitions;
  - (ii) keep the labellers out of the evaluated solver set, or report them separately;
  - (iii) validate on a human-labelled subset before the camera-ready.
- Accepted-answer sets (PLAN.md W2) still apply: some kept clue strings have more than one gold answer
  (`multi_gold`).

## Decisions needed

1. **Keep rule:** majority (≥2/3, ~11.8k) with a unanimous flag (recommended), or unanimous only (~6.3k)?
2. **Control:** release the non-poly pairs as `polycross_other` (recommended) or drop them?
3. **DeepSeek speed:** option (a) higher concurrency (recommended), (b) reasoning off throughout, or (c)
   12 h as is?
4. **Evaluation set:** restrict the existing 3,000 sample to poly items (recommended, no solver calls), or
   draw a new 3,000 poly sample (about 88k solver calls)?
