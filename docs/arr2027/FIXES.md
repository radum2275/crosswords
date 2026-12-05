# Fix plan for the PolyCross paper (from ICLR27 draft to ARR resubmission)

This plan maps each weakness in `REVIEW.md` to a concrete fix, in priority order. **Tier 1** fixes
remove the reasons for rejection. **Tier 2** fixes are what a positive meta-review will expect. **Tier 3**
items are polish. Where the repo already contains something useful, that is noted with a path.

---

## Tier 0 — Before anything else (submission blockers)

1. **Fix the venue and template.** Move to the ACL template, with an 8-page long-paper body plus
   unlimited references and appendix. Remove the "Under review … ICLR 2027" header. If the paper is still
   under review at ICLR, withdraw it there first: ARR does not allow concurrent submission.
2. **Add a real Limitations section** (mandatory, does not count toward the page limit) and an **Ethics
   Statement** covering:
   - the data license and publisher permission for the *Rebus* periodicals and rebusonline.com content.
     Get written permission if possible. Otherwise release clue IDs plus a scraping script, or release
     under a research-only license;
   - who the annotator(s) are and how they relate to the authors; recruitment and compensation;
   - intended use of the data.
3. **Fill in the Responsible NLP checklist** consistently with the points above.

---

## Tier 1 — Must fix (addresses C1–C3, M1, M2)

### F1. Build a control that isolates polysemy (fixes C1, the most important item)

The reviewers' main objection: ThemCross clues average 21 words against 4.4 for PolyCross, 46% have
parentheticals and 31% have dates, and the answers are mostly named entities. The gap can be explained
without polysemy. Fix it with a design that **holds the answer fixed and changes only the clue type**:

- **Primary: "PolyCross-Direct" matched control.** For a random subset of the 3,000-item sample
  (≥500 items, ≥1,000 preferred), pair each PolyCross answer with a **direct, monosemantic,
  crossword-style definition of the same answer** that is length-matched to PolyCross (2–6 words).
  Possible sources:
  1. dictionary definitions (DEX/DEXonline), trimmed to crossword style by the expert;
  2. direct clues the expert writes for the same answers;
  3. direct clues for the same answer found elsewhere in the corpora. The answer overlap is real: 40% of
     ThemCross answers also occur as PolyCross answers.

  Run the full hint ladder on both clue types for the same answers. The paired difference
  (same answer, same length, same hint; only the clue type changes) is the clean "polysemy penalty" and
  should become the headline result. Use McNemar or a paired bootstrap.
- **Secondary: a within-PolyCross split.** Have the expert, plus a second annotator, label a sample of
  about 500 PolyCross items as *semantic polysemy*, *letter-play / fragment / abbreviation convention*,
  or *direct* (some exist despite editorial control). Report accuracy by label. This also answers M3.
- **Keep ThemCross, but reframe it** as "a general-knowledge reference point", not "the control". If a
  length-matched ThemCross subset exists (short clues without parenthetical names or dates), report
  results on it too.
- Drop or soften every sentence that attributes the ThemCross gap to polysemy unless F1 supports it.

### F2. Accepted-answer adjudication and a well-posed metric (fixes M1)

- **Accepted-answer sets.** Merge duplicate clues. The full corpus has 500 clue strings with two or more
  different gold answers, and Table 3 shows "Rezultatul adunării" → ATOT and NOIAN. Score a prediction as
  correct if it matches *any* gold for that clue string. This is cheap and should be done first.
- **Expert adjudication of errors.** Have the expert (and a second annotator, see F4) review a stratified
  sample of wrong predictions, about 300 split across error categories and hint levels, focusing on
  *other word, fits hint* and *one letter off*. Label each prediction *acceptable* or *not acceptable*.
  Report:
  - strict accuracy as now;
  - adjudicated accuracy, extrapolated from the sample with CIs;
  - the share of "errors" that are actually valid.
- **Primary metric = accuracy on informative items (|a| > k).** Fully revealed items (44% at k=4) become a
  separate instruction-following diagnostic. Update the abstract: the headline numbers become
  58.5% / 75.1% (gpt-oss / Claude), not 77% / 86%.
- **Floor effect.** At v1/v2, also report **top-k / recall@5**, asking each model for 5 candidates, so the
  no-grid settings are not stuck at 0–9%.

### F3. A human baseline (fixes M2)

- Use the same protocol (no grid, the same hint ladder) on about 200 PolyCross items and about 200
  PolyCross-Direct items (F1), with:
  1. the expert;
  2. 3–5 experienced Romanian solvers;
  3. 3–5 non-expert native speakers.

  Give each person only one hint level per item, using a Latin-square design to avoid learning effects.
  Pay participants, and get ethics/IRB exemption if needed.
- `user-study/instructiuni.md` and `user-study/select_random.py` already exist and can be adapted.
- This turns "LLMs are low" into "LLMs are X points below expert humans". Reviewers will accept that
  claim.

### F4. Redo the rationale study (fixes C2)

The current study, based on the repo files `data/out_{gpt-oss,llama,granite}_v3_4_output_annotated.csv`:

- covers **PolyCross only**, using the **first ~200 rows** of the old full-corpus runs rather than a
  random sample;
- uses **v3 with a 4-letter prefix**, so about 44% of answers were handed to the model;
- has **different N per model** (gpt-oss 164 scored, llama 116, granite 92);
- includes 5 gpt-oss items that are *not* correct, although the paper says only correct ones were
  scored.

Replace it with this design:

1. **Decouple explaining from solving.** Give the model the clue *and the gold answer* and ask it to
   explain, naming the surface reading and the intended sense. Every model is then scored on the
   **same items**, which removes the selection bias. `src/crosswords/gen_rationales_ro.py` already does
   this with `surface_reading`/`intended_sense`/`wordplay_type`. Outputs for gpt-oss-120b and Claude
   exist in `data/results/user-study/{roco,base}/`. Extend this to all five models (LLMic via a
   completion prompt, or excluded with a stated reason).
2. **Sample:** 100–150 random PolyCross items, the matched PolyCross-Direct versions (F1), and
   optionally 100 ThemCross items. The files `user-study/{roco,base}-sample-100.json` can serve as a
   starting point.
3. **Annotators:** at least 3, including the expert. Blind to the model, with item and model order
   randomized per annotator. Use a written rubric with anchored examples for each score (0–5 as now, or a
   simpler 3-level scale; use one scale consistently throughout the paper). Report **Krippendorff's α**
   (ordinal) and resolve disagreements by discussion.
4. **Report** mean score with bootstrap CIs per model and dataset, and the % of rationales that identify
   the intended sense. Keep the histograms in the appendix.
5. *(Optional, for scale)* An LLM-as-judge validated against the human scores (report agreement), then
   applied to all items.
6. *(Optional)* Keep the solve-then-explain setting as a secondary analysis, but only at hint levels
   where the answer is not revealed, and on a common item set (items all models solved).

### F5. Rebuild or remove the translation contribution (fixes C3)

Option A, recommended because it is cheap and honest:

- Rename v5 to **"English-pivot reasoning"** and drop "translation" from the title, abstract,
  contributions and conclusion.
- Add the missing control: **Romanian CoT with length-only hint** (v4 at k=0). The repo already has
  `data/results/baseline_*_v4_0.json` for the older models; check that these match the v4 prompt and run
  them for PolyCross and for Claude.
- Report v5 against v2 and v4(k=0). State the actual finding: on ThemCross the pivot *helps* most models
  (Claude 65.1 → 73.5), and on PolyCross it is roughly neutral.

Option B, if the translation contribution is to be kept:

- Ask each model to translate 100 PolyCross and 100 direct clues into English while preserving both
  readings.
- Have bilingual annotators rate whether (i) the surface reading and (ii) the intended reading survive,
  and whether an English solver can recover the (translated) answer.
- Include a human-translator reference on a subset. Only then make claims about "translation that
  preserves meaning".

### F6. Statistics (fixes M6)

- Add 95% CIs to every table cell. Use a bootstrap for PolyCross and a **puzzle-level cluster bootstrap**
  for ThemCross, which has only 34 puzzles.
- Run paired McNemar tests for v3 vs v4 (CoT), v2 vs v5, and model-vs-model claims.
- Delete or soften claims that do not survive, e.g. "CoT improves slightly", where 0.0–1.5 pp
  differences are within noise.

---

## Tier 2 — Should fix (M3–M5, M7, M8, moderate issues)

### F7. Dataset documentation and cleaning (M3)

- **Datasheet section/appendix** covering:
  - source, number of puzzles and years;
  - parsing pipeline (`src/gen-clue-sol-datasets/`) and QC;
  - deduplication;
  - statistics: clue length, answer length, POS where feasible, multi-word answers, the share of clues
    with "(sg.)/(pl.)", "(N cuv.)", "…" and "!" markers, the share of answers outside a standard
    dictionary, and answer reuse (45% of sampled answers occur five or more times).
- **Reconcile the counts:**
  - 897 puzzles and 30,829 records (paper) vs 810 source paths and 30,819 records
    (`data/polycross_data.json`);
  - ThemCross 1,172 vs 1,148: the file has 1,172 records, 24 of them under 3 letters, so the paper's
    "excluding two-letter" sentence is wrong;
  - 45.40% (full corpus) vs 44.0% (sample) ≤4 letters. Say which population each number refers to.
- **Remove exact duplicate pairs** (about 950 in the full corpus).
- **Correct the characterization.** Stop claiming polysemantic clues have "no predefined structure or
  formal conventions". Instead describe the conventions honestly: "!" for letter play, "…" for
  continuation, grammatical markers, multi-word answers. Use the F1 taxonomy to report their prevalence.
  Optionally release a "semantic-only" subset.
- Note that lowercase letters in `answer` mark intersection cells (343 records). Explain this or
  normalize it.

### F8. Realistic hints (M4)

- Besides prefixes, add **crossing-letter patterns**: k revealed letters at *random* positions, or better,
  the real crossing positions recovered from the source grids where the `.rbs`/HTML files allow it. This
  matches how the puzzles are actually solved and avoids the prefix artifact. It also gives a principled
  "with-grid" setting.
- Replace Table 2's mixed stratification with a **length × hidden-letters** grid (or condition on
  length), which removes the Claude k=3 → k=4 drop artifact.

### F9. Clean prompt design and decoding disclosure (M5)

- Make v4 differ from v3 **only** in "reason before answering". Keep the same few-shot examples and the
  same output format, or add a v3-zero-shot control.
- Use **dataset-appropriate few-shot examples**: direct examples for ThemCross and PolyCross-Direct,
  polysemantic examples for PolyCross. Alternatively, report a cross-condition ablation.
- For gpt-oss-120B and Claude, report the reasoning effort or extended-thinking setting, the thinking
  budget, max tokens, the exact model version and the access date. If thinking was on, explain what
  "temperature 0" means. Better, add a **reasoning-budget sweep**, which is far more informative than the
  current "CoT" variant for reasoning models.
- **Disclose the retry and validation procedure.** The code (`clues_ro.py`) uses mellea
  `RejectionSamplingStrategy(loop_budget=5)` with per-version format validators. The paper says only
  "greedy decoding". Report how often retries fired and what happens after 5 failures.
- Fix Figure 6 to show the real v3 prompt with the prefix hint. Show the prompts exactly as sent (Romanian
  with or without diacritics), and fix the typos in them.
- Either support the "overthinking" explanation with trace statistics (reasoning length vs. correctness)
  or remove it.

### F10. Show that failures are about hidden meanings (M7)

This is what justifies the title. Two analyses, both cheap with the existing outputs:

1. **Surface-capture rate.** For wrong predictions, have annotators (or an LLM judge validated on a
   subset) label whether the prediction fits the *surface* reading. Example: an answer about history for
   "exponent of the industrial revolution". A high surface-capture rate is direct evidence for the
   polysemy hypothesis.
2. **Sense-identification probe.** Give the clue plus the gold answer and ask "which sense of word W does
   the clue rely on?", either as forced choice between the surface and intended sense or as an open
   answer judged by humans. This is a clean, gradable test of "identifying hidden meanings", independent
   of vocabulary recall. The `surface_reading`/`intended_sense` fields already produced by
   `gen_rationales_ro.py` are a natural basis for building the choices.

### F11. Benchmark protocol and release (M8)

- **Official splits by puzzle** (dev/test, e.g. 500 / 2,500 from the existing 3,000 sample), so items
  from the same grid never straddle splits. Also release the full corpus as "train/extra".
- **Canonical settings:** report at least (a) length-only and (b) informative-item accuracy at k=2, with
  accepted-answer sets. Release a scoring script that applies the paper's normalization
  (`crosswords.analysis.rescore.normalize`).
- **Contamination:** add a canary string, and probe memorization, e.g. clue-completion or
  answer-given-puzzle-title tests on a sample. Discuss the public availability on rebusonline.com.
- Release the code (prompts, runners, analysis) with the camera-ready, and say so in the paper.

### F12. Models and related work (moderate issues)

- **Fix the citations:**
  - Granite 4.0: its model card or tech report, not *Granite Code*;
  - gpt-oss-120b: the OpenAI gpt-oss model card (2025), not GPT-4;
  - Llama 3.3: *The Llama 3 Herd of Models* (Grattafiori et al., 2024), not LLaMA 1;
  - Claude: a model card or system card.
- **Fix the LLMic claim.** Cite OpenLLM-Ro (Masala et al., 2024) and evaluate at least one
  Romanian-adapted instruction model (e.g. RoLlama3.1 or RoGemma2).
- **Add 2–3 widely used open models** (Qwen3, DeepSeek-V3.x, Gemma 3; `configs/rits_models.json`
  already lists deepseek-v3.2 and qwen-3-6-35b as verified working) and one more frontier model. This
  shows the benchmark ranks models consistently.
- **Related work to add:**
  - crossword solving: Ginsberg 2011 (Dr.Fill); Wallace et al. 2022 (Berkeley Crossword Solver);
    Kulshreshtha et al. 2022 (*Down and Across*); Efrat et al. 2021 (Cryptonite); the Italian WebCrow
    line; Zugarini et al. 2024 (*Clue-Instruct*);
  - sense selection: WiC (Pilehvar & Camacho-Collados 2019); XL-WiC (Raganato et al. 2020);
  - lateral thinking: BrainTeaser (Jiang et al. 2023); RiddleSense (Lin et al. 2021); NYT Connections
    benchmarks;
  - Romanian NLP: LiRo (Dumitrescu et al. 2021); OpenLLM-Ro.

  Position PolyCross explicitly as **adversarial sense selection under misdirection**, in a non-English
  language.
- Remove the infrastructure detail (8×A100, 1,500 requests/min) and replace it with the decoding details
  from F9.

---

## Tier 3 — Polish

- **Consistent metrics in the text.** Do not compare "score 5" on one dataset with "score 4–5" on the
  other, as the intro currently does. Report the mean rationale quality defined in §2.
- **Fix the typos:** "requirering", "rather then", "datatset", "Lllama", "an POLYCROSS", "carefuly",
  "a different of the solution prefix", "evaluated" → "evaluate", and the "US, I" formatting (→ UȘI).
- **Shorten §2** or formalize it: define hint functions h_k and accepted-answer sets A(c).
- **Make §6 a real Limitations section** covering: no grid context, single language, prefix hints,
  annotator pool, possible contamination, licensing, proprietary model drift.
- **Back or remove the §6 idea** that solver accuracy could be a proxy for clue quality. It could be
  backed with the clue-generation experiments in `gen_clues_ro.py` and `gen_clues_en.py`, but those would
  fit a separate paper better. Mention them only as future work.

---

## Revised claims after the fixes

| Current claim | Status now | What makes it defensible |
|---|---|---|
| LLMs do much worse on polysemantic than monosemantic clues | Confounded (C1) | F1 paired PolyCross vs PolyCross-Direct + F3 human baseline + F6 stats |
| Failures stem from missing the hidden meaning | Not tested (M7) | F10 surface-capture rate + sense-identification probe |
| Rationales are much worse on PolyCross | Single annotator, biased sample (C2) | F4 multi-annotator, blind, same items, gold-given explanations |
| LLMs translate polysemantic clues poorly | Not measured; Table 1 contradicts it (C3) | F5: drop it (A) or run a real translation evaluation (B) |
| 77% / 86% accuracy at the strongest hint | Inflated by fully revealed items (M4) | F2: headline informative-item accuracy with CIs and accepted-answer sets |
| PolyCross is a benchmark for future progress | No protocol (M8) | F11 splits, canonical settings, scorer, license, contamination check |

## Suggested order of work (about 4–6 weeks)

1. **Week 1:**
   - Tier 0 items.
   - Accepted-answer sets and deduplication (F2, F7).
   - Informative-item headline numbers.
   - Bootstrap CIs and McNemar tests (F6).
   - Fix the citations and typos.
   - Run v4(k=0) and reframe v5 (F5-A).

   All of this is scripting on existing outputs.
2. **Weeks 1–2:**
   - Build PolyCross-Direct with the expert (F1).
   - Start recruiting annotators and solvers (F3, F4).
3. **Weeks 2–3:**
   - Run all models on PolyCross-Direct and on crossing-letter hints (F8).
   - Re-run v4 with matched few-shot and disclosed reasoning settings (F9).
   - Add new models (F12).
4. **Weeks 3–4:**
   - Human baseline (F3).
   - Rationale study with α (F4).
   - Surface-capture annotation and sense probe (F10).
5. **Weeks 5–6:**
   - Rewrite in the ACL format around the paired result.
   - Datasheet, limitations and ethics.
   - Splits, scorer and release (F11).
