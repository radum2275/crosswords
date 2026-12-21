# Solve the Original / Direct / ThemCross-short clue sets under the hint ladders of
# docs/arr2027/DIRECT_CONTROL_PLAN.md (Phase C), one process per model.
#
# Conditions:
#   LEN          length only: the paper's v2 prompt, unchanged
#   P1, P2, P3   length + the first k letters, shown as a mask   (O C _ _ _ _)
#   R1, R2, R3   length + k letters at random positions, as a mask (_ C _ _ A _)
# k is capped at |a| - 1, so the hint never spells out the answer. Random
# positions are seeded per item (original clue + answer), so the Original and
# Direct versions of an item get the same positions, and the ladder is nested
# (R2's positions contain R1's).
#
# Items are shuffled once (fixed seed) and every call of an item is queued
# together, so a run stopped at any point leaves a random, fully paired subset.
# Results are appended to JSONL as they arrive; re-running resumes.
#
#   PYTHONPATH=src python -m crosswords.solve_cb --model_id cb-glm-5.3 --sets original,direct \
#       --conditions LEN,P2,R2

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import time
from typing import Any

import mellea.stdlib.functional as mfuncs
from dotenv import load_dotenv
from mellea.core import MelleaLogger
from mellea.stdlib.context import SimpleContext
from mellea.stdlib.requirements import check, simple_validate
from mellea.stdlib.sampling import RejectionSamplingStrategy

MelleaLogger.get_logger().setLevel(MelleaLogger.ERROR)

from crosswords.analysis.rescore import normalize
from crosswords.backends import build_backend, load_json_utf8_relaxed
from crosswords.runner import RateLimiter, throttle_backend
from crosswords.utils import extract_first_code_block

load_dotenv()

ALL_CONDITIONS = ["LEN", "P1", "P2", "P3", "R1", "R2", "R3"]
SET_FILES = {
    "original": "data/polycross_sample3000.json",
    "direct": "data/polycross_direct3000.json",
    "themshort": "data/themcross_short282.json",
}

# The paper's v2 prompt, verbatim (length hint only). Copied rather than imported
# from clues_ro.py, which pulls in bert_score at import time.
INSTRUCTION_LEN = """
You are an expert at solving crossword puzzles. Given a clue in Romanian (i.e., a short definition) you will provide the answer to that clue.
As a hint, you are given the number of letters that the answer must have.

Rules:
- The answer to the given clue must be in Romanian.
- The length of your answer must match the number given as hint.
- Do not use abbreviations.
- The clue definition may have multiple meanings and you must select the most likely answer.
- Do not translate verbatim the clue definition in English.
- You must analyze carefuly the clue to determine the most likely meaning for your answer.
- Provide the rationale behind your answer.
- Format the response as a JSON object with the following structure.

```json
{
  "answer": "<your answer here>",
  "rationale": "<your rationale here>"
}
```

Use the following examples to learn your task better.

Example 1:
CLUE: Prins asupra faptului
HINT: 6
ANSWER:
```json
{
  "answer": "OCUPAT",
  "rationale": "Prins asupra faptului inseamna ca persoana respectiva era ocupata cu o anumita activitate la momentul respectiv. Deci, OCUPAT este raspunsul corect pentru ca are 6 litere."
}
```

Example 2:
CLUE: Marcată de o purtare abuzivă
HINT: 5
ANSWER:
```json
{
  "answer": "ROASA",
  "rationale": "De exemplu, purtarea abuziva a unei perechi de pantofi implica a uzura pronuntata a pantofilor. ROASA inseamna uzat sau uzura. Mai mult, ROASA este raspunsul corect pentru ca are 5 litere."
}
```

Example 3:
CLUE: Unitate de morărit
HINT: 3
ANSWER:
```json
{
  "answer": "SAC",
  "rationale": "Activitatea de morărit implica macinarea graului in faina. De obicei, faina rezultata este pusa intr-un SAC iar cuvantul SAC are 3 litere."
}
```

CLUE: {{clue_text}}
HINT: {{num_letters}}
ANSWER:
"""

# The paper's v3 prompt with the prefix wording replaced by a letter mask. The
# few-shot hints are filled in per condition (same kind and k as the item).
INSTRUCTION_MASK = """
You are an expert at solving crossword puzzles. Given a clue in Romanian (i.e., a short definition) you will provide the answer to that clue.
As a hint, you are given the number of letters that the answer must have and some of its letters at their positions; an underscore _ marks an unknown letter.

Rules:
- The answer to the given clue must be in Romanian.
- The answer must have the number of letters given as hint and must have the given letters at the given positions.
- Do not use abbreviations.
- The clue definition may have multiple meanings and you must select the most likely answer.
- Do not translate verbatim the clue definition in English.
- You must analyze carefuly the clue to determine the most likely meaning for your answer.
- Provide the rationale behind your answer.
- Format the response as a JSON object with the following structure.

```json
{
  "answer": "<your answer here>",
  "rationale": "<your rationale here>"
}
```

Use the following examples to learn your task better.

Example 1:
CLUE: Prins asupra faptului
HINT: Raspunsul are 6 litere: __EX1__
ANSWER:
```json
{
  "answer": "OCUPAT",
  "rationale": "Prins asupra faptului inseamna ca persoana respectiva era ocupata cu o anumita activitate la momentul respectiv. Deci, OCUPAT este raspunsul corect pentru ca are 6 litere si se potriveste cu __EX1__."
}
```

Example 2:
CLUE: Marcată de o purtare abuzivă
HINT: Raspunsul are 5 litere: __EX2__
ANSWER:
```json
{
  "answer": "ROASA",
  "rationale": "De exemplu, purtarea abuziva a unei perechi de pantofi implica a uzura pronuntata a pantofilor. ROASA inseamna uzat sau uzura. Mai mult, ROASA este raspunsul corect pentru ca are 5 litere si se potriveste cu __EX2__."
}
```

Example 3:
CLUE: Unitate de morărit
HINT: Raspunsul are 3 litere: __EX3__
ANSWER:
```json
{
  "answer": "SAC",
  "rationale": "Activitatea de morărit implica macinarea graului in faina. De obicei, faina rezultata este pusa intr-un SAC iar cuvantul SAC are 3 litere si se potriveste cu __EX3__."
}
```

CLUE: {{clue_text}}
HINT: Raspunsul are {{num_letters}} litere: {{mask}}
ANSWER:
"""


def letters(answer: str) -> str:
    return re.sub(r"[^A-Z]", "", normalize(answer))


def positions(word: str, kind: str, k: int, seed_key: str) -> list[int]:
    """Revealed positions: the first k (prefix) or a nested random draw, capped at |a| - 1."""
    n = len(word)
    k = min(k, n - 1)
    if kind == "P":
        return list(range(k))
    order = list(range(n))
    random.Random(int(hashlib.sha256(seed_key.encode()).hexdigest()[:16], 16)).shuffle(order)
    return sorted(order[:k])


def mask(word: str, pos: list[int]) -> str:
    return " ".join(c if i in pos else "_" for i, c in enumerate(word))


def mask_prompt(kind: str, k: int) -> str:
    """INSTRUCTION_MASK with the few-shot masks of the same kind and k."""
    p = INSTRUCTION_MASK
    for tag, ex in (("__EX1__", "OCUPAT"), ("__EX2__", "ROASA"), ("__EX3__", "SAC")):
        p = p.replace(tag, mask(ex, positions(ex, kind, k, f"example|{ex}")))
    return p


def load_set(name: str) -> list[dict[str, Any]]:
    """Distinct items of a clue set. item_key ties an item to its original (clue, answer)."""
    data = load_json_utf8_relaxed(SET_FILES[name])
    seen, out = set(), []
    for r in data:
        if not str(r.get("clue", "")).strip():  # e.g. a pair whose direct clue could not be generated
            continue
        answer = r.get("answer", r.get("solution", ""))
        orig = r.get("orig_clue", r["clue"])
        key = f"{orig.strip()}|{answer.upper()}"
        if key in seen:
            continue
        seen.add(key)
        out.append({"set": name, "item_key": key, "clue": r["clue"].strip(), "answer": answer,
                    "word": letters(answer), "puzzle": r.get("filePath", r.get("path", ""))})
    return [it for it in out if len(it["word"]) >= 3]


def parse_answer(text: str) -> dict[str, Any]:
    block = extract_first_code_block(text, ignore_language=True)
    if not block:
        m = re.search(r"\{.*\}", text, re.S)
        block = m.group(0) if m else ""
    return json.loads(block)


def valid_answer(text: str) -> tuple[bool, str]:
    try:
        d = parse_answer(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False, "the response must be a JSON code block with 'answer' and 'rationale'"
    if not isinstance(d, dict) or not str(d.get("answer") or "").strip():
        return False, "the JSON must contain a non-empty 'answer'"
    return True, ""


def build_jobs(sets, conditions, seed, limit):
    by_key: dict[str, list[dict[str, Any]]] = {}
    for s in sets:
        for it in load_set(s):
            by_key.setdefault(it["item_key"], []).append(it)
    keys = sorted(by_key)
    random.Random(seed).shuffle(keys)
    if limit:
        keys = keys[:limit]
    jobs = []
    for key in keys:  # all calls of an item are adjacent -> paired at any stopping point
        for cond in conditions:
            for it in by_key[key]:
                job = {**it, "cond": cond}
                if cond == "LEN":
                    job.update(k_eff=0, mask="")
                else:
                    pos = positions(it["word"], cond[0], int(cond[1]), it["item_key"])
                    job.update(k_eff=len(pos), mask=mask(it["word"], pos), positions=pos)
                jobs.append(job)
    return jobs


BACKOFF = (20, 60, 180)          # seconds between retries of a call that raised (gateway errors)
MAX_CONSECUTIVE_ERRORS = 100     # across all in-flight calls; then the run stops (resume later)


async def solve_all(jobs, backend, model_name, out_path, concurrency, loop_budget):
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    state = {"consecutive_errors": 0, "abort": False}
    counts = {"OK": 0, "FAIL": 0, "ERROR": 0}
    t0 = time.time()
    prompts = {c: (INSTRUCTION_LEN if c == "LEN" else mask_prompt(c[0], int(c[1]))) for c in ALL_CONDITIONS}

    async def attempt(job, rec, variables):
        rec.update(status="FAIL", prediction="", correct=False)
        rec.pop("error", None)
        try:
            out = await mfuncs.ainstruct(
                prompts[job["cond"]], context=SimpleContext(), backend=backend,
                requirements=[check("JSON with a non-empty answer.", validation_fn=simple_validate(valid_answer))],
                user_variables=variables,
                strategy=RejectionSamplingStrategy(loop_budget=loop_budget), return_sampling_results=True,
            )
            text = str(out.result.value if out.result is not None else "")
            rec["attempts"] = len(out.sample_generations)
            if out.success:
                d = parse_answer(text)
                pred = str(d.get("answer", "")).strip()
                rec.update(prediction=pred, rationale=str(d.get("rationale", ""))[:600], status="OK")
                p = letters(pred)
                rec["correct"] = p == job["word"]
                rec["len_ok"] = len(p) == len(job["word"])
                if job["cond"] != "LEN":
                    rec["mask_ok"] = rec["len_ok"] and all(p[i] == job["word"][i] for i in job["positions"])
            else:
                rec["raw"] = text[:800]
        except Exception as e:  # noqa: BLE001
            rec.update(status="ERROR", error=f"{type(e).__name__}: {str(e)[:300]}")

    async def one(job):
        rec = {k: job[k] for k in ("set", "item_key", "clue", "answer", "puzzle", "cond", "k_eff", "mask")}
        rec.update(model=model_name)
        variables = {"clue_text": job["clue"], "num_letters": str(len(job["word"]))}
        if job["cond"] != "LEN":
            variables["mask"] = job["mask"]
        async with sem:
            t = time.time()
            for i in range(len(BACKOFF) + 1):
                if state["abort"]:
                    return
                await attempt(job, rec, variables)
                if rec["status"] != "ERROR":
                    state["consecutive_errors"] = 0
                    break
                state["consecutive_errors"] += 1
                if state["consecutive_errors"] >= MAX_CONSECUTIVE_ERRORS:
                    state["abort"] = True  # gateway down or blocking us: stop rather than burn the queue
                    print(f"  [{model_name}] aborting after {MAX_CONSECUTIVE_ERRORS} consecutive errors: "
                          f"{rec['error'][:200]}", flush=True)
                    return
                if i < len(BACKOFF):
                    await asyncio.sleep(BACKOFF[i])  # holds the slot, so load drops during an outage
            rec["seconds"] = round(time.time() - t, 1)
        async with lock:
            counts[rec["status"]] += 1
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n = sum(counts.values())
            if n % 500 == 0 or n == len(jobs):
                print(f"  [{model_name}] {n}/{len(jobs)} {counts} {n / max(time.time() - t0, 1e-9) * 60:.0f}/min",
                      flush=True)

    await asyncio.gather(*(one(j) for j in jobs))
    if state["abort"]:
        counts["ABORTED"] = True
    return counts


def main():
    ap = argparse.ArgumentParser(description="Solve clue sets under prefix / random-letter hint ladders.")
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--sets", default="original,direct")
    ap.add_argument("--conditions", default="LEN,P2,R2")
    ap.add_argument("--limit_items", type=int, default=0, help="first N shuffled items (smoke tests)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--output_dir", default="data/direct_control")
    ap.add_argument("--tag", default="")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--rate_limit", type=int, default=300)
    ap.add_argument("--loop_budget", type=int, default=3)
    ap.add_argument("--max_tokens", type=int, default=8192)
    args = ap.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",")]
    assert all(c in ALL_CONDITIONS for c in conditions), f"conditions must be among {ALL_CONDITIONS}"
    sets = [s.strip() for s in args.sets.split(",")]
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"solve{('_' + args.tag) if args.tag else ''}_{args.model_id}.jsonl")
    jobs = build_jobs(sets, conditions, args.seed, args.limit_items)
    done = set()
    if os.path.exists(out_path):
        done = {(r["set"], r["item_key"], r["cond"]) for r in map(json.loads, open(out_path, encoding="utf-8"))
                if r["status"] == "OK"}
    todo = [j for j in jobs if (j["set"], j["item_key"], j["cond"]) not in done]
    print(f"{args.model_id}: {len(jobs)} calls planned, {len(jobs) - len(todo)} done, {len(todo)} to do -> {out_path}")
    if not todo:
        return
    backend = throttle_backend(build_backend(args.model_id, max_tokens=args.max_tokens),
                               RateLimiter(args.rate_limit))
    print(f"{args.model_id}: finished", asyncio.run(solve_all(todo, backend, args.model_id, out_path,
                                                             args.concurrency, args.loop_budget)))


if __name__ == "__main__":
    main()
