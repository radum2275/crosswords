# Verify generated direct clues (Phase B of docs/arr2027/DIRECT_CONTROL_PLAN.md).
#
# A verifier model (not the generator) sees the answer, the published clue, the
# labellers' notes on how the published clue works, and the new direct clue,
# and judges five properties. A clue passes only if every verifier says all
# five are true; failures get a one-line reason that is fed back to the
# generator for one regeneration round.
#
#   PYTHONPATH=src python -m crosswords.verify_direct_clues --model_id cb-muse-spark \
#       --input data/direct_clues/direct_sample3000_cb-glm-5.3.jsonl

import argparse
import asyncio
import json
import os
import re
import time

import mellea.stdlib.functional as mfuncs
from dotenv import load_dotenv
from mellea.core import MelleaLogger
from mellea.stdlib.context import SimpleContext
from mellea.stdlib.requirements import check, simple_validate
from mellea.stdlib.sampling import RejectionSamplingStrategy

MelleaLogger.get_logger().setLevel(MelleaLogger.ERROR)

from crosswords.backends import build_backend
from crosswords.gen_direct_clues import build_items, parse
from crosswords.runner import RateLimiter, throttle_backend

load_dotenv()

CHECKS = ["direct", "same_sense", "same_form", "correct_romanian", "fits_answer"]

INSTRUCTION_VERIFY = """
You review Romanian crossword clues. A "direct clue" must be a plain, dictionary-like definition of the
answer: no wordplay, no misdirection, no hidden second meaning. It was written to replace a published,
often polysemantic clue for the SAME answer, in the SAME sense and grammatical form.

ANSWER: {{answer_text}} ({{num_letters}} letters)
PUBLISHED CLUE: {{orig_clue}}
NOTES ON HOW THE PUBLISHED CLUE LEADS TO THE ANSWER (from annotators; may be imperfect):
{{notes}}
DIRECT CLUE TO REVIEW: {{direct_clue}}

Judge the direct clue (true/false for each):
- direct: its obvious reading leads to the answer; no pun, wordplay or ambiguous wording.
- same_sense: it defines the answer in the same sense as the published clue intends.
- same_form: it matches the answer's grammatical form (number, gender, verb form/person; an infinitive
  answer is clued with "A ...").
- correct_romanian: it is grammatical, correctly spelled Romanian.
- fits_answer: a solver who knows the word would accept the answer for this clue.
Then give "problem": empty if all are true, otherwise one short sentence saying what is wrong.

Answer with a single JSON code block and nothing else:
```json
{"direct": true, "same_sense": true, "same_form": true, "correct_romanian": true, "fits_answer": true, "problem": ""}
```
"""


def check_verdict(text: str) -> tuple[bool, str]:
    try:
        d = parse(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False, "the response must be a single valid JSON code block"
    if not isinstance(d, dict) or any(not isinstance(d.get(c), bool) for c in CHECKS):
        return False, "each of " + ", ".join(CHECKS) + " must be true or false"
    return True, ""


async def verify_all(items, backend, model_name, out_path, concurrency):
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    counts = {"PASS": 0, "REJECT": 0, "FAIL": 0, "ERROR": 0}
    t0 = time.time()

    async def one(it):
        rec = {"clue": it["clue"], "answer": it["answer"], "direct_clue": it["direct_clue"],
               "verifier": model_name, "status": "FAIL"}
        async with sem:
            try:
                out = await mfuncs.ainstruct(
                    INSTRUCTION_VERIFY, context=SimpleContext(), backend=backend,
                    requirements=[check("Valid JSON verdict.", validation_fn=simple_validate(check_verdict))],
                    user_variables={"answer_text": it["letters"], "num_letters": str(len(it["letters"])),
                                    "orig_clue": it["clue"], "notes": it["notes"],
                                    "direct_clue": it["direct_clue"]},
                    strategy=RejectionSamplingStrategy(loop_budget=3), return_sampling_results=True,
                )
                text = str(out.result.value if out.result is not None else "")
                if out.success:
                    d = parse(text)
                    rec.update({c: d[c] for c in CHECKS})
                    rec["problem"] = str(d.get("problem", "")).strip()
                    rec["status"] = "PASS" if all(d[c] for c in CHECKS) else "REJECT"
            except Exception as e:  # noqa: BLE001
                rec["status"] = "ERROR"
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        async with lock:
            counts[rec["status"]] += 1
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n = sum(counts.values())
            if n % 200 == 0 or n == len(items):
                print(f"  [{model_name}] {n}/{len(items)} {counts} {n / max(time.time() - t0, 1e-9) * 60:.0f}/min",
                      flush=True)

    await asyncio.gather(*(one(it) for it in items))
    return counts


def main():
    ap = argparse.ArgumentParser(description="Verify generated direct clues with another model.")
    ap.add_argument("--model_id", default="cb-muse-spark")
    ap.add_argument("--input", required=True, help="generator output (.jsonl)")
    ap.add_argument("--dataset_file", default="data/polycross_sample3000.json")
    ap.add_argument("--output", default=None)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--rate_limit", type=int, default=300)
    ap.add_argument("--max_tokens", type=int, default=8192)
    args = ap.parse_args()

    base = {(i["clue"], i["answer"]): i for i in build_items(args.dataset_file)}
    gen = {}
    for line in open(args.input, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "OK":
            gen[(r["clue"], r["answer"])] = r  # the last OK record wins (regenerations are appended)
    items = [{**base[k], "direct_clue": r["direct_clue"]} for k, r in gen.items() if k in base]
    out_path = args.output or re.sub(r"\.jsonl$", f"_verify_{args.model_id}.jsonl", args.input)
    done = set()
    if os.path.exists(out_path):
        done = {(r["clue"], r["answer"], r["direct_clue"]) for r in map(json.loads, open(out_path, encoding="utf-8"))
                if r["status"] in ("PASS", "REJECT")}
    todo = [it for it in items if (it["clue"], it["answer"], it["direct_clue"]) not in done]
    print(f"{args.model_id}: {len(items)} direct clues, {len(todo)} to verify -> {out_path}")
    if not todo:
        return
    backend = throttle_backend(build_backend(args.model_id, max_tokens=args.max_tokens),
                               RateLimiter(args.rate_limit))
    print(asyncio.run(verify_all(todo, backend, args.model_id, out_path, args.concurrency)))


if __name__ == "__main__":
    main()
