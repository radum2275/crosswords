# ARR Review — "PolyCross: A Benchmark for Identifying Hidden Meanings in Short Phrases with LLMs"

*(Submission file: `docs/arr2027/Crosswords_ICLR27.pdf`, 16 pages incl. appendix. I also inspected the
supplementary datasets the paper says it releases. Statements marked "(supp. data)" come from that
inspection, not from the paper.)*

---

## Paper Summary

The paper introduces **PolyCross**, about 26k clue/solution pairs from Romanian "polysemantic" crosswords
(*rebus* puzzles from the *Rebus* periodicals). In these clues the obvious reading is meant to mislead and
the solution follows from a less obvious sense. The control set is **ThemCross**, about 1.1k clues from
34 Romanian *thematic* (general-knowledge) puzzles. Five LLMs (Granite-4.0-small, Llama-3.3-70B,
gpt-oss-120B, Claude Opus 4.8, and the Romanian base model LLMic-v2-3B) are evaluated on a 3,000-item
PolyCross sample and all of ThemCross, under a ladder of hints:

- no hint (v1);
- answer length (v2);
- length plus a 1–4 letter prefix (v3);
- a CoT variant of v3 (v4);
- an "English-pivot" CoT prompt (v5), presented as the translation task.

A domain expert scores the rationales of three models on a 0–5 scale. Main findings:

- Accuracy on PolyCross is far below ThemCross, e.g. Claude reaches 8.7% vs 65.1% with only a length
  hint.
- Prefix hints drive most of the gains. The paper stratifies by the number of hidden letters to show
  this.
- Rationales for correct PolyCross answers are rated far lower than for ThemCross.
- The English-pivot prompt performs poorly on PolyCross.

---

## Summary of Strengths

1. **An interesting, under-studied phenomenon in a lower-resource language.** Professional
   misdirection clues that rely on lexical ambiguity are a natural testbed for sense selection under
   adversarial framing. They are also distinct from English cryptics and puns. A Romanian resource of
   this size (about 26k items from roughly 800–900 professionally edited puzzles) is valuable in itself.
2. **Scale and provenance.** Clues come from published, editor-checked puzzles rather than synthetic
   generation, and both datasets are released.
3. **Hint ladder plus a careful sanity analysis.** Table 2 stratifies by the number of letters left
   hidden (|a| − k). It shows openly that about 44% of items are fully revealed at k=4 and that much of
   the headline gain is hint-copying. Many benchmark papers skip this kind of self-critical analysis.
   Figure 1 (accuracy by length) and Figure 2 (error taxonomy: wrong length, wrong prefix, one letter
   off, …) also help to separate failure to follow instructions from failure to reason.
4. **A diverse model set.** It covers open models of different sizes, a frontier model, and a native
   Romanian base model with a suitable completion-style protocol. Scoring is diacritic-insensitive and
   applied uniformly.
5. **A real domain expert** with decades of experience composing Romanian crosswords is involved in the
   evaluation.

---

## Summary of Weaknesses

I group the issues by severity. **Critical** issues alone would justify rejection in the current form.
**Major** issues each need substantial work.

### Critical

**C1. The control does not isolate polysemy, so the headline claim is not supported.**
The central claim is that LLMs do much worse *because* PolyCross clues are polysemantic, but ThemCross
differs from PolyCross in nearly every other respect:

- **Clue informativeness.** In the supplementary data, ThemCross clues average **21.3 words** (median
  17, 90th percentile 49). PolyCross clues average **4.4 words** (median 4). 46% of ThemCross clues
  contain a parenthetical, often a first name, and 31% contain digits, often birth/death years. A typical
  example: *"Actor american prezent în filmul „Aprilie la Paris" alături de Doris Day … (Ray; 1904-1987)"*
  → BOLGER. These are long encyclopedic descriptions with near-unique referents, not crossword
  definitions of comparable difficulty.
- **Answer type.** ThemCross answers are dominated by named entities (actors, directors, biblical
  names); PolyCross answers are common words, inflected forms, fragments and multi-word strings.
- **Size and dependence.** ThemCross has only 34 puzzles, each organized around a single theme, so its
  1,148 items are strongly clustered. PolyCross comes from more than 800 puzzles.

Any of these explains the 8.7% vs 65.1% gap without involving polysemy. The paper offers no control that
holds the answer distribution fixed and varies only the clue type. Examples would be direct (dictionary)
definitions of the *same* PolyCross answers, or a within-PolyCross split by annotated polysemy. As a
result, the main conclusion ("this highlights an important gap in LLMs' ability to identify hidden
meanings") does not follow from the evidence. The same problem undermines the rationale comparison
(C2) and the translation comparison (C3).

**C2. The rationale evaluation is too weak to support any conclusion.**

- A **single** annotator, described in §6 as "self-selected". There is no inter-annotator agreement, no
  second annotator, and no statement of whether the expert is an author.
- **No blinding or randomization.** §6 admits the expert scored in a fixed order "with no consideration
  of priming effects". It is not stated whether model identity was hidden.
- **Sample size, sampling procedure and hint level are not reported.** If rationales were produced at
  the strongest hint (v3, k=4), the "rationale" for about 44% of items is a post-hoc justification of a
  copied hint, not evidence of finding the hidden meaning.
- **Conditioning on correct answers creates selection bias.** Each model is scored on a different,
  self-selected subset: weaker models are scored on the items they happened to solve. Histograms over
  different item sets are not comparable across models, and the PolyCross vs ThemCross comparison
  inherits C1.
- **Only three of the five models** have rationale scores (no Claude, no LLMic). Yet the abstract and
  conclusion present rationale quality as a general finding.
- **The scale is defined inconsistently.** The intro says the expert sorted rationales into three
  classes; §5.3 uses 0–5. The problem formulation defines a *mean* quality that is never reported. The
  intro compares "about half" (score = 5 on PolyCross) with "86–98%" (score 4–5 on ThemCross), which
  mixes metrics.
- The statement that the true rationale is "quite obvious to a human expert in most cases" is asserted,
  not measured.

**C3. The "translation" task is not evaluated, and Table 1 contradicts the stated finding.**
The abstract, intro and conclusion claim that the paper evaluates LLMs' ability to "translate phrases
with multiple meanings … while preserving the multiple meanings". No translation is ever assessed. v5
is a CoT prompt that asks the model to reason in English, and only the final Romanian answer is scored.
Also, the paper says v5 "yields inferior performance". The fair comparison is v2, which gives the same
length-only hint:

| | Granite | Llama | gpt-oss | Claude |
|---|---|---|---|---|
| PolyCross v2 → v5 | 1.1 → 0.7 | 4.1 → 4.6 | 7.9 → 8.0 | 8.7 → 8.8 |
| ThemCross v2 → v5 | 13.6 → 9.8 | 35.2 → 39.4 | 46.6 → 47.6 | 65.1 → 73.5 |

For 3 of the 4 models, v5 matches or beats v2 on both datasets. v5 also adds CoT, so translation is
confounded with reasoning: there is no length-only Romanian-CoT control. The "order of magnitude"
PolyCross/ThemCross gap under v5 is the same gap already visible at v2, so it says nothing specific
about translation. As written, the translation contribution is unsupported and should be removed or
rebuilt.

**C4. Venue and policy compliance.**
The PDF carries the header *"Under review as a conference paper at ICLR 2027"* and uses the ICLR
template. For ARR this is a template violation. If the paper is concurrently under review at ICLR, it may
also breach ARR's multiple-submission policy. There is no mandatory *Limitations* section (§6 is three
sentences), no ethics/licensing statement for redistributing about 26k clues from commercial periodicals,
and no Responsible NLP checklist content (annotator recruitment and compensation, data license, intended
use). These need to be resolved before the paper can be considered.

### Major

**M1. The task as posed is ill-defined, and single-reference exact match is a biased metric.**
Crossword clues are meant to be solved *together with crossing letters*. Without them, a short
polysemantic clue often admits several valid answers. The supplementary data shows this directly:

- In the full corpus, **500 clue strings have two or more different gold answers**, e.g. *"făcut cu
  ochiul"* → LAT / RAS and *"obligație de serviciu"* → DEONTOLOGIE / ORDIN / RASPUNDERE.
- Table 3 lists *"Rezultatul adunării"* twice, with gold ATOT and gold NOIAN.

Exact match against one reference therefore counts valid answers as errors. This is worst at no-hint and
length-only, the conditions that carry the "below 10%" claim. The "other word, fits hint" error category
probably contains many acceptable answers, and there is no adjudication. The no-hint setting also sits at
a floor (0.4–5.2%), where differences between models are barely informative.

**M2. No human baseline.**
Without the accuracy of Romanian solvers (expert and non-expert) under the same no-grid, hint-ladder
protocol, "low" accuracy cannot be interpreted. It may reflect a gap in LLM capability or a property of
the task: under-determination without crossings, crosswordese, or regional and archaic vocabulary.

**M3. The dataset contradicts its own characterization and is under-documented.**
The paper says polysemantic clues "do not rely on any predefined structure or formal conventions" and
removes 2-letter answers because they rely on letter-level conventions. Yet the ≥3-letter set still has
many convention-driven items:

- letter manipulation, e.g. *"Document provizoriu ce atestă înjumătățirea carbonului!"* → BON (half of
  CARBON);
- word fragments (ATOT, TRIA);
- grammatical markers such as "(sg.)" and "(3 cuv.)", and "…" or "!" signalling wordplay;
- multi-word answers written without spaces (VINCUSIFON, INELDEAUR).

The paper does not report what fraction of items is genuinely semantic polysemy versus letter-play,
abbreviation or other conventions. Other missing documentation:

- **Answer reuse.** 45% of sampled answers occur five or more times in the corpus (crosswordese such as
  ATA, ATU, ERA), which favours memorized priors over sense disambiguation.
- **Duplicates.** There are about 950 exact duplicate clue/answer pairs in the full corpus.
- **Parsing and quality control.** The extraction pipeline and checks are not described.
- **Counts that do not match.** The paper gives 897 puzzles and 30,829 records; the supplementary file
  has 810 source paths and 30,819 records. It says ThemCross has 1,172 items "excluding two-letter
  solutions", but 1,148 are later used; the released file has 1,172 records, 24 of them under 3 letters.
  It reports 45.40% (≤4 letters) in the text but 44.0% in Table 2.

**M4. Prefix hints are artificial, and the headline numbers are inflated.**
Real solvers get crossing letters at grid-determined positions, not a contiguous prefix. The abstract and
intro headline "77% / 86% with the most detailed hint" includes the 44% of items where the hint *is* the
answer. Table 2's informative-item numbers (58.5% / 75.1%) should be the headline. Table 2 also mixes
answer length with hidden-letter count: Claude's accuracy *drops* from 55.2 to 52.9 when going from k=3
to k=4 in the "≥3 hidden" stratum, because that stratum then contains only answers of 7+ letters. A
length × k breakdown would be the cleaner analysis.

**M5. The experimental design confounds the prompt variables.**

- v3 is few-shot with JSON output. v4 is zero-shot, CoT, with bracketed output and different parsing.
  The CoT effect is therefore confounded with dropping the examples and changing the output format.
- gpt-oss-120B and Claude Opus 4.8 are reasoning models. The paper does not say whether internal
  reasoning or extended thinking was on, what the reasoning effort or token budget was, or how
  "temperature 0" applies to them. For these models, "CoT helps only slightly" may simply mean they
  already reason.
- The same three polysemantic few-shot examples (OCUPAT, ROASA, SAC) are used for ThemCross, whose clues
  are direct and encyclopedic. Prompt fit therefore differs between the datasets.
- Figure 6, which should show the v3 prompt, is identical to Figure 5 (v2). The prefix-hint wording is
  never shown.
- The claim that CoT failures are due to "overthinking" (citing Sui et al.) is not backed by any analysis
  of the traces.

**M6. No statistical analysis.**
The paper reports no confidence intervals and no significance tests. Several claims rest on differences
of 0.1–1.5 points, such as CoT "improves slightly", v5 vs others, and the Claude/gpt-oss length-violation
contrast. At n=3,000 the 95% CI half-width near 50% accuracy is about ±1.8 pp. ThemCross is drawn from
only 34 puzzles, so it needs a cluster (puzzle-level) bootstrap.

**M7. No evidence about *why* models fail, which is what the title promises.**
The title and framing promise to measure "identifying hidden meanings". Yet no experiment checks whether
wrong predictions follow the *surface* reading, the hypothesized mechanism. Nor is there a direct probe,
such as giving the clue and gold answer and asking the model to name the intended sense, or a forced
choice between surface and intended sense. Without one, the benchmark measures Romanian crossword-solving
ability in general. That ability depends on vocabulary, crosswordese and morphology, not only on sense
selection.

**M8. Benchmark infrastructure is missing.**
A benchmark paper needs a defined evaluation protocol: official splits (preferably by puzzle), a canonical
setting, accepted-answer sets, and a scoring script. It also needs a data license and a contamination
discussion, since the puzzles are publicly available on rebusonline.com and may be in pretraining data.
None of these is provided.

### Moderate

- **Factual and citation errors:**
  - LLMic is called "the only publicly available Romanian-trained LLM". OpenLLM-Ro (Masala et al., 2024)
    released several Romanian-adapted models (RoLlama, RoMistral, RoGemma).
  - Granite-4.0-small is cited with the *Granite Code Models* paper.
  - gpt-oss-120b is cited with the *GPT-4 Technical Report*.
  - Llama-3.3-70B is cited with *LLaMA (v1)* (Touvron et al., 2023).
  - The "30 to 120B" scale range ignores the 3B LLMic and the fact that two of the models are MoE with
    far fewer active parameters.
- **Missing related work:**
  - crossword solving: Wallace et al. 2022; Kulshreshtha et al. 2022; Ginsberg 2011; Italian WebCrow;
    Zugarini et al. 2024; Cryptonite, Efrat et al. 2021;
  - lexical ambiguity and sense selection: WiC, Pilehvar & Camacho-Collados 2019; XL-WiC;
  - lateral thinking and riddles: BrainTeaser, RiddleSense, NYT Connections;
  - Romanian NLP benchmarks: LiRo; OpenLLM-Ro.
- **Model coverage:** no Qwen, DeepSeek, Gemma or Mistral-family model, and no Romanian-adapted
  instruction model, all of which would be natural choices for a multilingual benchmark in 2026/27.
- **Infrastructure details** (8×A100, 1,500 requests/min) are irrelevant to the results. Undisclosed
  details that do matter include max tokens, retries/validation, model versions and access dates.

---

## Comments, Suggestions and Typos

- Report results on the informative items (|a| > k) as the primary metric everywhere, including the
  abstract.
- Report rationale results as means with CIs on a *common* item set across models, not as histograms
  over model-specific subsets.
- The "Deschise la culoare" example gives the solution as "US, I". This looks like a formatting error
  for UȘI.
- Typos: "requirering", "rather then", "datatset", "Lllama", "an POLYCROSS", "carefuly" (in the prompts),
  "a different of the solution prefix" (§5.1), "evaluated" → "evaluate" (§5 opening).
- §2 "Problem formulation" is very thin. Either formalize the hint function and the accepted-answer set,
  or fold the section into §5.
- Show the prompts in the language the models actually saw. Clarify whether the Romanian examples in the
  prompts were shown without diacritics (they appear stripped).
- The claim in §6 that low LLM accuracy could serve as "a proxy of polysemantic quality" for clue
  generation is interesting but needs either evidence or removal.

---

## Scores

| Criterion | Score | Note |
|---|---|---|
| **Soundness** | **2 / 5** | Core claims (polysemy causes the gap; rationale quality; translation) are not supported by the design (C1–C3, M1, M2). |
| **Excitement** | **3 / 5** | The resource and phenomenon are genuinely interesting; the current analysis does not yet deliver insight beyond "Romanian rebus clues are hard". |
| **Overall Assessment** | **2 / 5 — Resubmit next cycle** | Needs a matched control, a human baseline, answer adjudication, a redone rationale study and removal or rebuild of the translation claim. |
| **Reviewer Confidence** | **4 / 5** | I checked the tables and the released data carefully. I am a reader of Romanian crossword conventions, not a native composer. |
| **Reproducibility** | **2 / 5** | Data released; no code, no decoding details for the reasoning models, retry/validation procedure not described, v3 prompt not shown. |
| **Datasets** | **3 / 5** | Potentially useful to others once documented, licensed and split. |
| **Software** | **1 / 5** | No code release mentioned. |

## Ethical Concerns

Yes, minor but they must be addressed:

1. Copyright and licensing for redistributing about 26k clues from commercial periodicals (*Rebus*,
   *Rebus Elixir*, *Rebus Ideal*, rebusonline.com). The authors need publisher permission or a clear
   legal basis, and a stated license.
2. Annotator disclosure: who the expert is relative to the authors, how they were recruited, and whether
   and how they were compensated.
3. Possible dual submission (ICLR header).
