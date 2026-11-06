# Generate polysemantic English crossword clues from known English answers.
#
# English counterpart of gen_clues_ro.py (prototype). Given a list of answers,
# an LLM writes several SHORT misdirection clues per answer. There is no
# reference clue to compare against, so instead of BERTScore the clues are
# scored by (1) rule compliance and (2) a blind solve: a solver model (ideally
# a different one) gets each clue plus the answer length and must find the
# answer.

import argparse
import json
import os
import re
from typing import Any

import mellea.stdlib.functional as mfuncs
import numpy as np
from dotenv import load_dotenv
from mellea.backends import Backend
from mellea.core import MelleaLogger
from mellea.stdlib.context import SimpleContext
from mellea.stdlib.requirements import check, simple_validate
from mellea.stdlib.sampling import RejectionSamplingStrategy, RepairTemplateStrategy

MelleaLogger.get_logger().setLevel(MelleaLogger.ERROR)

from crosswords.backends import build_backend, load_json_utf8_relaxed, print_models
from crosswords.gen_clues_ro import parse_clues_response, validate_clues_response
from crosswords.runner import RateLimiter, run_throttled, throttle_backend

load_dotenv()

# Few-shot examples are classic misdirection clues for answers NOT in the
# prototype set, so the model is never shown a clue for an answer it must clue.
INSTRUCTION_GEN_EN = """
You are an expert crossword setter for a major English-language newspaper.
Given the answer to a crossword entry (an English word), you will compose
{{num_candidates}} distinct candidate clues for it.

Important: each clue must be a POLYSEMANTIC (misdirection) clue. The obvious,
literal surface reading of the clue should point somewhere else, and only a
second, less obvious meaning of its words leads to the given answer. Typical
devices: exploiting a word with several senses, reading a word in an unusual
way (e.g. "flower" as "something that flows"), or a misleading part of speech.
Solving the clue should require lateral thinking, but once solved it must be
fair: every word of the clue must be accurate for the answer.

Rules:
- Every clue must be in English.
- Every clue must be SHORT: at most {{max_clue_words}} words. Most good clues have
  2 to 5 words. A clue is a phrase, not a sentence or an explanation.
- A clue must NOT contain the answer, a word derived from it, or a plain
  dictionary synonym. It must be an indirect definition.
- If a clue relies on a pun or an unusual reading, end it with "?", following
  the American convention.
- The {{num_candidates}} clues must be distinct from one another and should play
  on different meanings of the answer where possible.
- Output the final response as a JSON object inside a markdown code block, with
  exactly the following structure:

```json
{
  "answer": "<the input answer here>",
  "clues": ["<clue 1>", "<clue 2>", "<clue 3>"]
}
```

The "clues" array must contain exactly {{num_candidates}} clues.

Examples of the kind of clue wanted:

ANSWER: RIVER
CLUE: It has a bank but no money

ANSWER: SUBPOENA
CLUE: Bar order?

ANSWER: EEL
CLUE: Shocking swimmer

ANSWER: TEETH
CLUE: They're often brushed off

ANSWER: SHOE
CLUE: It has a tongue but can't talk

ANSWER: {{answer_text}}
"""

INSTRUCTION_SOLVE_EN = """
You are an expert crossword solver. Solve the following English crossword clue.
The clue may be deliberately misleading: its obvious reading is often wrong,
and the answer may rely on a second meaning of its words. A clue ending in "?"
signals a pun or an unusual reading.

CLUE: {{clue_text}}
LENGTH: {{answer_length}} letters

Output only a JSON object inside a markdown code block:

```json
{"answer": "<your answer in uppercase>"}
```
"""


def letters(s: str) -> str:
    """Uppercase letters only, for comparing answers."""
    return re.sub(r"[^A-Z]", "", s.upper())


def leaks_answer(clue: str, answer: str) -> bool:
    """
    True if a clue word contains the answer or an inflected form of it
    (CRANE -> craned, cranes; DATE -> dated). Matching whole-answer substrings
    per word keeps 4-letter answers from over-matching on stems.
    """
    ans = answer.lower()
    stems = {ans}
    if ans.endswith("e"):
        stems.add(ans[:-1])  # DATE -> "dat" catches dating/dated
    for word in re.findall(r"[a-z]+", clue.lower()):
        if ans in word:
            return True
        if any(word.startswith(s) and word[len(s):] in {"s", "es", "ed", "ing", "er", "ers"}
               for s in stems):
            return True
    return False


def clue_problems(clues: Any, answer: str, num_candidates: int, max_words: int) -> list[str]:
    """Hard-rule violations in a list of generated clues; empty means valid."""
    if not isinstance(clues, list) or not all(isinstance(c, str) for c in clues):
        return ["'clues' must be a list of strings"]
    problems = []
    if len(clues) != num_candidates:
        problems.append(f"expected {num_candidates} clues, got {len(clues)}")
    if len({c.strip().lower() for c in clues}) != len(clues):
        problems.append("clues must be distinct")
    for clue in clues:
        if len(clue.split()) > max_words:
            problems.append(f"over {max_words} words: {clue!r}")
        if leaks_answer(clue, answer):
            problems.append(f"contains the answer: {clue!r}")
    return problems


def generate(
        data: list[dict[str, Any]],
        backend: Backend,
        num_candidates: int,
        max_clue_words: int,
        loop_budget: int,
        batch_size: int,
) -> list[dict[str, Any]]:
    """Generate num_candidates clues per answer, enforcing the hard rules."""

    async def acall_one(item):
        answer = item["answer"]

        def check_rules(s: str) -> tuple[bool, str]:
            if not validate_clues_response(s, ["answer", "clues"]):
                return False, "The output must contain a valid JSON code block with 'answer' and 'clues'."
            problems = clue_problems(parse_clues_response(s).get("clues"), answer,
                                     num_candidates, max_clue_words)
            return not problems, "; ".join(problems)

        requirements = [check(
            f"A JSON code block with exactly {num_candidates} distinct clues, each at most "
            f"{max_clue_words} words, none containing the answer.",
            validation_fn=simple_validate(check_rules),
        )]
        # Repair (not plain rejection) so the failure reason reaches the retry.
        return await mfuncs.ainstruct(
            INSTRUCTION_GEN_EN,
            context=SimpleContext(),
            backend=backend,
            requirements=requirements,
            user_variables={"answer_text": answer, "num_candidates": num_candidates,
                            "max_clue_words": max_clue_words},
            icl_examples=[],
            strategy=RepairTemplateStrategy(loop_budget=loop_budget),
            return_sampling_results=True,
        )

    results = []
    for i, (output, item, error) in enumerate(run_throttled(data, acall_one, batch_size)):
        answer = item["answer"]
        clues, status = [], "FAIL"
        if error is not None:
            print(f"  [{i + 1}/{len(data)}] [ERROR] {answer} ({type(error).__name__}: {error})")
        elif output.success:
            status = "OK"
        if error is None:
            # Keep the clues even if the last attempt still broke a rule; the
            # summary reports compliance separately.
            try:
                clues = parse_clues_response(str(output)).get("clues", [])
            except (json.JSONDecodeError, TypeError, AttributeError):
                pass
        if not isinstance(clues, list):
            clues = [str(clues)]
        print(f"  [{i + 1}/{len(data)}] [{status}] {answer}")
        for c in clues:
            print(f"    clue: {c}")
        results.append({"answer": answer, "senses": item.get("senses", []),
                        "status": status, "clues": clues})
    return results


def solve(results: list[dict[str, Any]], backend: Backend, batch_size: int) -> None:
    """Blind-solve every generated clue (clue + length only), in place."""
    jobs = [(r["answer"], c) for r in results for c in r["clues"]]

    async def acall_one(job):
        answer, clue = job
        return await mfuncs.ainstruct(
            INSTRUCTION_SOLVE_EN,
            context=SimpleContext(),
            backend=backend,
            requirements=[check(
                "A JSON code block with an 'answer' key.",
                validation_fn=simple_validate(
                    lambda s: validate_clues_response(s, required_keys=["answer"])),
            )],
            user_variables={"clue_text": clue, "answer_length": len(letters(answer))},
            icl_examples=[],
            strategy=RejectionSamplingStrategy(loop_budget=3),
            return_sampling_results=True,
        )

    solved: dict[tuple[str, str], str] = {}
    for output, job, error in run_throttled(jobs, acall_one, batch_size):
        pred = ""
        if error is None and output.success:
            try:
                pred = str(parse_clues_response(str(output)).get("answer", ""))
            except (json.JSONDecodeError, TypeError, AttributeError):
                pass
        solved[job] = pred

    for r in results:
        r["solutions"] = []
        for c in r["clues"]:
            pred = solved.get((r["answer"], c), "")
            r["solutions"].append({"clue": c, "prediction": pred,
                                   "correct": letters(pred) == letters(r["answer"])})


def summarize(results: list[dict[str, Any]], num_candidates: int, max_clue_words: int,
              generator: str, solver: str | None) -> dict[str, Any]:
    clues = [(r["answer"], c) for r in results for c in r["clues"]]
    lengths = [len(c.split()) for _, c in clues]
    summary: dict[str, Any] = {
        "generator": generator,
        "num_answers": len(results),
        "num_ok": sum(r["status"] == "OK" for r in results),
        "num_clues": len(clues),
        "clue_words_mean": float(np.mean(lengths)) if lengths else 0.0,
        "max_clue_words": max_clue_words,
        "within_word_limit": float(np.mean([n <= max_clue_words for n in lengths])) if lengths else 0.0,
        "answer_leaks": sum(leaks_answer(c, a) for a, c in clues),
        "complete_sets": sum(len(r["clues"]) == num_candidates for r in results),
    }
    if solver is not None:
        flags = [s["correct"] for r in results for s in r.get("solutions", [])]
        summary["solver"] = solver
        summary["solve_rate"] = float(np.mean(flags)) if flags else 0.0
        summary["answers_solved_by_any_clue"] = sum(
            any(s["correct"] for s in r.get("solutions", [])) for r in results)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="claude-opus-5-5",
                        help="Generator model (see --list_models)")
    parser.add_argument("--solver_model_id", type=str, default=None,
                        help="Model that blind-solves the generated clues; pass a "
                             "different model than --model_id for a cross-model solve. "
                             "Omit to skip solving.")
    parser.add_argument("--dataset_file", type=str, default="data/gen_clues/en_prototype_10.json")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--max_clue_words", type=int, default=6)
    parser.add_argument("--loop_budget", type=int, default=5)
    parser.add_argument("--output_name", type=str, default="gen_clues_en")
    parser.add_argument("--output_dir", type=str, default="data/results/gen_clues_en")
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--rate_limit", type=int, default=300, help="Max requests per minute")
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--solve_only", action="store_true",
                        help="Reuse the existing output file's clues; only (re)run the solve")
    parser.add_argument("--list_models", action="store_true")
    args = parser.parse_args()

    if args.list_models:
        print_models()
        raise SystemExit(0)

    safe_model = args.model_id.replace("/", "_")
    os.makedirs(args.output_dir, exist_ok=True)
    output_filename = os.path.join(args.output_dir, f"{args.output_name}_{safe_model}.json")

    def make_backend(model_id: str) -> Backend:
        try:
            return throttle_backend(build_backend(model_id, max_tokens=args.max_tokens),
                                    RateLimiter(args.rate_limit, per=60.0))
        except (RuntimeError, ValueError) as e:
            raise SystemExit(f"Configuration error: {e}")

    if args.solve_only:
        results = load_json_utf8_relaxed(output_filename)
        if results and "generator" in results[-1]:
            results = results[:-1]  # drop the old summary
    else:
        data = load_json_utf8_relaxed(args.dataset_file)
        if args.num_samples is not None:
            data = data[:args.num_samples]
        print(f"Generating {args.num_candidates} clues for {len(data)} answers with {args.model_id}")
        results = generate(data, make_backend(args.model_id), args.num_candidates,
                           args.max_clue_words, args.loop_budget, args.batch_size)

    if args.solver_model_id:
        print(f"Blind-solving with {args.solver_model_id} ...")
        solve(results, make_backend(args.solver_model_id), args.batch_size)
        for r in results:
            for s in r["solutions"]:
                mark = "+" if s["correct"] else "-"
                print(f"  {mark} {r['answer']:<8} {s['clue']!r} -> {s['prediction']}")

    summary = summarize(results, args.num_candidates, args.max_clue_words,
                        args.model_id, args.solver_model_id)
    print(f"Summary: {summary}")
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(results + [summary], f, indent=4, ensure_ascii=False)
    print(f"Saved {output_filename}")
