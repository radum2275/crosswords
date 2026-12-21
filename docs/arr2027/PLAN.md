# Fixing plan for the critical weaknesses (ARR 2027)

Source: `REVIEW.md` (weaknesses C1–C4, M1–M8) and `FIXES.md` (fixes F1–F12). This plan narrows FIXES.md
to the issues that would sink the paper on their own, turns them into concrete work packages, and records
what a check of the repo (2026-12-20) changed about the FIXES.md assumptions.

## 1. Scope: what counts as critical

The paper currently makes four claims. Each one maps to a review issue:

| Claim | Blocking issue | Work package |
|---|---|---|
| LLMs fail *because* the clues are polysemantic | C1 control does not isolate polysemy; M1 metric under-counts; M2 no human reference | **W1**, **W2**, **W5** |
| Failures are about missing the hidden meaning (the title) | M7 never tested | **W3** (add-on) |
| Rationales are much worse on PolyCross | C2 single annotator, biased sample | **W3** |
| LLMs translate polysemantic clues poorly | C3 never measured; Table 1 contradicts it | **W4** |
| (submission is admissible) | C4 venue, ethics, licensing | **W6** |

M1, M2 and M7 are majors in the review, but the headline claim cannot be defended without them, so
they are in scope. M6 (statistics) is in scope because every comparison below needs it. Everything else
in FIXES.md (F8 crossing-letter hints, the full F9 prompt clean-up, F11 release infrastructure, F12 new
models and related work) is Tier 2: do it after this plan, or as time allows.

**Already done:** the ACL template (`main.tex`), the typo fixes, the real v3 prompt in the appendix, and
UȘI. Still open from the transfer: two wrong model citations, and a body that runs about 0.7 pages over
the 8-page limit.

## 2. What the repo check changed

- **ThemCross cannot supply a matched control.** 380 of the 3,000 sample answers do occur in ThemCross,
  but ThemCross clues average 21.3 words (PolyCross 4.4). So the direct clues have to be written
  (FIXES F1, source 3, does not give length-matched clues).
- **A short ThemCross subset exists:** 282 of 1,148 items have ≤6 words, no parenthetical and no
  digits (e.g. *"Cântec executat pe mai multe voci"* → COR). This gives a cheap secondary check of C1
  with no annotation.
- **The existing `v4_0` runs are not a length-only CoT control.** With `prefix_len=0` the v4 prompt
  renders `HINT: Raspunsul are N litere si incepe cu ` with an empty prefix (`clues_ro.py:444`), and
  `rescore.py` already excludes these runs. F5-A needs a new prompt variant, not a rescore.
- **PolyCross is clustered too.** The 3,000 sample comes from 792 puzzles (about 3.8 items each), so
  the cluster bootstrap applies to both datasets, not only to ThemCross.
- **Multiple gold answers:** 129 sample items have a clue string with more than one gold answer in the
  corpus. Accepted-answer sets will move the numbers slightly, and that can be done automatically.
- **Crosswordese:** 1,351 of the 3,000 sample items have an answer that occurs ≥5 times in the corpus,
  and 767 occur once. Answer frequency should be a reported covariate.
- **The old rationale study is worse than FIXES.md says.** `data/out_*_v3_4_output_annotated.csv` also
  contains 2-letter answers (e.g. TA), which the paper says were excluded. Replace the study; do not
  repair it.
- **Usable assets:** `gen_rationales_ro.py` (gold-given explanations with `surface_reading` /
  `intended_sense`), `user-study/` (samplers, instructions), `analysis/rescore.py` (`normalize`, run
  alignment), and RITS configs for deepseek-v3.2 and qwen-3-6-35b.

## 3. Work packages

### W1. PolyCross-Direct, a matched control (fixes C1; also feeds M1, M3 and W5). Critical path.

**Design.** Take a fixed subset of the 3,000 sample. For each item, write a **direct, crossword-style
definition of the same answer, in the same sense the polysemantic clue intends**, at 2–6 words. The two
clues then differ only in misdirection: same answer, same sense, same length budget, same hints. The
paired difference is the **misdirection penalty**, and it becomes the headline result.

**Subset.** 600 items: a dev split of 100 for piloting the writing guidelines, and a test split of 500.
Split by puzzle, stratified by answer length and answer frequency to match the sample. 500 paired items
easily detect a 5 pp difference with McNemar's test.

**One expert pass, three outputs per item.** This saves annotation time, so do it in a single sitting
per item:
1. **Type label:** *semantic polysemy* / *letter-play or fragment* / *convention marker*
   ("(sg.)", "(3 cuv.)", "!", "…") / *direct* (no misdirection). This answers M3 and gives the
   within-PolyCross split (FIXES F1, secondary).
2. **Accepted answers:** is the gold answer correct for the clue alone, and which other answers would
   the expert accept? This feeds W2.
3. **The direct clue**, only for *semantic polysemy* items. Letter-play items have no "direct" version
   and are reported separately.

**Who writes the direct clues (decision).** Recommended: the expert writes them, starting from the
DEXonline definition of the intended sense. Do **not** use LLM drafts: an LLM-worded definition is
likely to be easier for LLMs, and that would inflate the control. Fallback if expert time is short: use
drafts from a model that is *not* evaluated, have the expert edit every one, and disclose this.
Effort: about 1.5 min per item, so about 15 h for 600 items.

**Validation.**
- A second native annotator labels the type of 150 items; report Cohen's κ.
- Fairness check: the same annotator solves 100 direct clues with only the length hint. A direct clue
  that a human cannot solve is rewritten. Without this, reviewers can argue the direct clues are simply
  easier, or harder.
- Report clue-length and word-frequency statistics for both clue sets to show they are matched.

**Runs.** All five models on Direct × {v1, v2, v3 k=1, k=2, k=4}. These are the same prompts and code as
the existing runs (`clues_ro.py`, `solve_base_ro.py`) with a new `--dataset_file`. About 15k calls; the
cost is small.

**Analysis.** Paired accuracy (Poly vs Direct) per model and hint level, McNemar's test, and a
puzzle-clustered bootstrap CI on the difference. Break the gap down by type label and answer frequency.
Run the short ThemCross subset (282 items) as a secondary check using only existing outputs.

**Decision point.** If the paired gap is small (say <10 pp at v2 for the strong models), the paper's
thesis changes. It becomes a Romanian crossword resource paper, with misdirection as one of several
factors. Agree on this before seeing the numbers.

### W2. Accepted answers, headline metric and statistics (fixes M1, M6). Start now: scripting only.

- **Accepted-answer sets A(c):** merge the gold answers of identical clue strings across the corpus
  (automatic), then add the expert's accepted alternatives from W1. Score a prediction as correct if
  `normalize(pred)` ∈ A(c). Report strict and accepted-answer accuracy side by side.
- **Adjudicate errors:** the expert labels 300 wrong predictions, stratified by error category and hint
  level and weighted towards *other word, fits hint* and *one letter off*, as acceptable or not.
  Extrapolate the share of valid "errors" with a CI.
- **Headline metric:** accuracy on informative items (|a| > k) everywhere, including the abstract. At
  k=4 that is 58.5 / 75.1 for gpt-oss / Claude, not 77 / 86. Fully revealed items move to a
  hint-following diagnostic.
- **Statistics:** a puzzle-level cluster bootstrap 95% CI on every reported number (both datasets), and
  paired McNemar tests for v3 vs v4, v2 vs v5 vs v4L (W4), Poly vs Direct (W1) and model-vs-model
  claims. Delete claims that do not survive, e.g. "CoT improves slightly".
- Implement as `src/crosswords/analysis/stats.py`, plus an `accepted` column in `rescore.py`.
- *Optional:* recall@5 at v1/v2 to get off the floor. This needs new runs, so it is lower priority.

### W3. Redo the rationale study (fixes C2; adds M7 evidence)

- **Decouple explaining from solving.** Each model gets the clue *and* the gold answer and must explain
  it (`gen_rationales_ro.py`). Every model is scored on the same items, which removes the selection bias
  and the hint-copying problem.
- **Items:** 100 W1 test items (semantic polysemy) plus their 100 Direct versions. These replace the
  ThemCross comparison, which is confounded.
- **Models:** the four instruction models (LLMic is excluded, and the paper says why). Outputs for
  gpt-oss-120b and Claude already exist for the `user-study` sample; regenerate them on the W1 items.
- **Annotators:** 3 (the expert plus 2 native speakers), blind to the model, with item and model order
  randomized per annotator. Use one 0–5 rubric with anchored examples per level, and also a binary *does
  the rationale name the intended sense?* question.
- **Report:** mean score with bootstrap CI per model × clue type, the % that name the intended sense,
  and Krippendorff's α (ordinal). Histograms go to the appendix.
- **M7 add-on (cheap, high value):** the same annotators label 200 *wrong* PolyCross predictions
  (v2 and v3 k=2) as *follows the surface reading* or *not*. A high surface-capture rate is the direct
  evidence the title needs.
- Effort: 800 rationales (4 models × 200 items) plus 200 surface labels, so about 1,000 judgements per
  annotator, about 8–10 h each.

### W4. Remove the translation claim (fixes C3, option A of FIXES F5). Start now.

- Rename v5 to **English-pivot reasoning**. Remove "translation" from the title, abstract, contributions,
  problem formulation (the third paragraph of §2) and conclusion.
- Add the missing control **v4L: Romanian CoT with a length-only hint**. That is v4's text with the hint
  line `Raspunsul are N litere`. Implement it as a new version in `clues_ro.py` (update both dispatch
  points). Run four models × {PolyCross 3,000, ThemCross 1,148}, about 16.6k calls.
- Report v2 vs v4L vs v5 with McNemar's test. Expected finding, per the review: the pivot helps on
  ThemCross (Claude 65.1 → 73.5) and is neutral on PolyCross. Report what the data shows.
- While re-running, **record and disclose decoding settings:** reasoning effort or thinking budget for
  gpt-oss and Claude, max tokens, model versions and access dates, and how often the
  `RejectionSamplingStrategy(loop_budget=5)` retries fired. Reviewers flagged these, and they are cheap
  to log now and hard to recover later.
- Suggested title: *"PolyCross: Romanian Misdirection Crossword Clues as a Benchmark for Sense Selection
  in LLMs"*.

### W5. Human baseline (fixes M2). Depends on W1's Direct clues.

- **Items:** 200 W1 test items, each in both versions (Poly and Direct). **A participant sees only one
  version of an answer**, otherwise the first exposure gives away the second. Use two counterbalanced
  lists, with hint level (v2, v3 k=2) crossed in a Latin square.
- **Participants:** 4–6 experienced solvers and 4–6 non-expert native speakers. **The expert is excluded
  as a solver** because they wrote the Direct clues and know the corpus.
- **Protocol:** an online form with no grid, no lookup, and a time cap per item. Record the answer, the
  time, and "I know this clue already" (a contamination signal for humans). About 100 items per person,
  30–45 min, paid.
- Result: "LLMs are X pp below experienced humans on Poly and Y pp on Direct". The human Poly–Direct gap
  also calibrates what size of misdirection penalty is "natural".
- Adapt `user-study/select_random.py` and `instructiuni.md`. Check whether the institution needs an IRB
  exemption; this has lead time, so ask in week 1.

### W6. Admissibility (fixes C4). Start now: no data work.

- **Venue status:** confirm the ICLR 2027 submission is withdrawn or rejected before the ARR deadline.
  ARR forbids concurrent submission.
- **Data licensing:** write to the *Rebus* publisher for permission. If there is no answer by the
  deadline, release clue IDs plus a reconstruction script, or release under a research-only licence, and
  say so. This also decides what goes in the supplementary material.
- **Ethics statement:** cover the data source and licence; who the expert and annotators are and how they
  relate to the authors; recruitment and pay; intended use; and contamination (rebusonline.com is
  public).
- **Limitations:** no grid context, prefix hints, one language, annotator pool, possible contamination,
  drift of proprietary models, letter-play items.
- **Responsible NLP checklist:** fill it in at the end, consistent with the above.
- **Supplementary data:** make sure released files and code links are anonymized (e.g. anonymous GitHub).

## 4. Schedule and dependencies

The critical path is **expert time** (W1 → W5, and part of W3), so W1 starts first. Everything that is
pure scripting runs in parallel with it.

| Week | Expert / annotators | Scripting / runs | Writing |
|---|---|---|---|
| 1 | W1 guideline pilot on 100 dev items | W2 accepted-answer sets, stats, informative headline; W4 add v4L and run it | W6 publisher letter, IRB query, ICLR status |
| 2 | W1 test pass (500 items) | W1 short-ThemCross check; W3 gold-given rationales on W1 items | — |
| 3 | W1 validation (κ, fairness solve); W2 error adjudication | W1 model runs on Direct; paired analysis | Draft §4 (data) and §5.1 (paired result) |
| 4 | W3 rationale and surface-capture annotation | W3 α and CIs | Draft §5.2–5.3 |
| 4–5 | W5 human baseline sessions | W5 analysis | Rewrite intro and abstract around the paired result |
| 6 | — | Final tables and figures | Limitations, ethics, checklist; fit to 8 pages |

## 5. The paper after the fixes (8-page budget)

1. Intro (0.9 p): misdirection clues and the claim, now stated as a paired result.
2. Related work (0.6 p): add the crossword, sense-selection (WiC/XL-WiC) and Romanian work (F12).
3. Data (1.2 p): PolyCross with the type taxonomy and statistics, PolyCross-Direct, ThemCross as a
   general-knowledge reference.
4. Setup (0.6 p): the hint ladder, accepted-answer metric, decoding disclosure, statistics.
5. Results (3.5 p): **paired Poly vs Direct vs humans** (main table); hint strata on informative items;
   English pivot vs Romanian CoT; error analysis with surface capture; rationales (same items, 3
   annotators).
6. Conclusion (0.3 p).

Prompts, the full v1–v5 tables, the length heatmap, per-type breakdowns and the datasheet go to the
appendix. Cutting the translation framing and infrastructure detail frees the space.

## 6. Open questions for the authors

1. Which ARR 2027 cycle is the target? That sets how much of weeks 4–6 is feasible. W5 is the first thing
   to cut if time is short. The paired W1 result is not cuttable.
2. How many hours can the expert give in weeks 1–3? W1 needs about 15 h plus adjudication.
3. Is the ICLR submission still active?
4. Is a budget available for paying 8–12 solvers and 2 annotators?
