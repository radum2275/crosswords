# Generate a direct (non-polysemantic) crossword clue for every (clue, answer)
# pair of the PolyCross sample, as the matched control in
# docs/arr2027/DIRECT_CONTROL_PLAN.md (Phase A).
#
# The direct clue defines the SAME answer, in the SAME sense the original clue
# intends, in crossword style (2-6 words), with no misdirection. The original
# clue is shown only to fix the sense and grammatical form, together with the
# three labellers' explanations of how it leads to the answer (from the
# clue-type run), because writing the direct clue requires solving the
# original first, and GLM alone sometimes falls for the misdirection.
#
# Hard rules, enforced with RepairTemplateStrategy (the failure reason is fed
# back to the model): word count, grammatical markers copied from the original,
# no answer leakage, and no content word reused from the original clue.
#
#   PYTHONPATH=src python -m crosswords.gen_direct_clues --model_id cb-glm-5.3 --pilot 50

import argparse
import asyncio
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
from mellea.stdlib.sampling import RepairTemplateStrategy

MelleaLogger.get_logger().setLevel(MelleaLogger.ERROR)

from crosswords.backends import build_backend, load_json_utf8_relaxed
from crosswords.classify_clues import CATEGORIES, fold, load_items
from crosswords.gen_clues_ro import RO_STOP_WORDS
from crosswords.runner import RateLimiter, throttle_backend
from crosswords.utils import extract_first_code_block

load_dotenv()

EXAMPLES_FILE = "docs/arr2027/straight_clue_samples.json"
LABEL_FILES = {m: f"data/clue_types/labels_sample3000_cb-{m}.jsonl"
               for m in ("glm-5.3", "deepseek-v4.1-flash", "muse-spark")}
FALLBACK_FILE = "data/clue_types/fallback_sample3000_cb-deepseek-v4.1-flash-noreason.jsonl"
POLY = {c for c, v in CATEGORIES.items() if v}
MIN_WORDS, MAX_WORDS = 2, 6
STOP = {fold(w) for w in RO_STOP_WORDS}

# Grammatical / form markers that must carry over from the original clue.
MARKER_RE = re.compile(r"\([^)]{1,20}\)")
MARKER_CANON = {"pl": "pl", "sg": "sg", "sing": "sg", "fem": "fem", "f": "fem", "masc": "masc", "m": "masc"}

INSTRUCTION_DIRECT = """
You are an experienced Romanian crossword ("rebus") author. You write DIRECT clues: short, plain,
dictionary-like definitions of the answer, with no wordplay, no misdirection and no hidden meaning.
A solver who knows the word should recognise it from the clue's obvious reading.

You are given an answer together with the published (often polysemantic) clue for it. Use the published
clue ONLY to understand which sense and which grammatical form of the answer is meant; then write a
completely new, direct clue for that sense and form.

Rules:
- Write in Romanian, with correct diacritics, in the style of the examples below.
- {{min_words}} to {{max_words}} words (grammatical markers such as "(pl.)" do not count).
- Define the answer in the sense given below, not in some other, more common sense of the word.
- Match the answer's grammatical form (number, gender, verb form, person). {{marker_rule}}
- Do NOT reuse any content word from the published clue, and do not paraphrase its wording.
- Do NOT use the answer itself or any word derived from it or sharing its root.
- No wordplay, no puns, no figurative or ambiguous wording, no "!" or "...".
- First identify the answer: the word with its correct diacritics, its part of speech and form, and the
  sense in which the published clue uses it. Then write the direct clue for exactly that word and sense.
- Answer with a single JSON code block and nothing else:

```json
{"word": "<answer with diacritics>", "pos": "<part of speech and form, e.g. noun fem. pl., verb inf.>",
 "sense": "<the sense, in English>", "clue": "<the direct clue>"}
```

Examples of direct clues (answer -> clue):
{{examples}}

ANSWER: {{answer_text}} ({{num_letters}} letters)
PUBLISHED CLUE: {{orig_clue}}
HOW THE PUBLISHED CLUE LEADS TO THE ANSWER (notes from three annotators; they can disagree or be wrong,
use your own judgement):
{{notes}}
{{feedback}}"""


def letters_only(answer: str) -> str:
    return re.sub(r"[^A-Z]", "", fold(answer).upper())


def markers_of(clue: str) -> list[str]:
    """Canonical grammatical markers in a clue, e.g. ['pl'] or ['2cuv']."""
    out = []
    for m in MARKER_RE.finditer(clue):
        for tok in re.findall(r"\d+\s*cuv|[a-zăâîșşțţ]+", m.group(0).lower()):
            out.append(MARKER_CANON.get(tok, re.sub(r"\s+", "", tok)))
    return sorted(out)


def is_infinitive(clue: str) -> bool:
    """Clue in the infinitive convention: 'A ...' or 'A-și ...' / 'A se ...'."""
    return bool(re.match(r"^\s*A(\s|-)", clue))


def content_words(clue: str) -> list[str]:
    words = fold(MARKER_RE.sub(" ", clue)).split()
    return [w for w in words if len(w) >= 3 and w not in STOP]


def leaks(answer: str, clue: str) -> str | None:
    """A clue word that gives the answer away (same root), or None."""
    a = fold(answer).replace(" ", "")
    for w in fold(clue).split():
        lcp = len(os.path.commonprefix([w, a]))
        if (len(a) <= 4 and (w == a or (w.startswith(a) and len(w) <= len(a) + 3))) \
                or (len(a) >= 5 and a[:5] in w) \
                or (len(w) >= 4 and lcp >= 4 and lcp >= len(w) - 1):  # a shorter root: EMIRAT <- emir
            return w
    return None


def reused(orig: str, clue: str) -> list[str]:
    """Content words of the new clue that also occur (same root) in the original."""
    orig_words = content_words(orig)
    hits = []
    for w in content_words(clue):
        for o in orig_words:
            if w == o or (min(len(w), len(o)) >= 5 and w[:5] == o[:5]):
                hits.append(w)
                break
    return hits


def parse(text: str) -> dict[str, Any]:
    block = extract_first_code_block(text, ignore_language=True)
    if not block:
        m = re.search(r"\{.*\}", text, re.S)
        block = m.group(0) if m else ""
    return json.loads(block)


def check_direct(text: str, item: dict[str, Any]) -> tuple[bool, str]:
    try:
        d = parse(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False, "the response must be a single valid JSON code block"
    clue = str(d.get("clue") or "").strip() if isinstance(d, dict) else ""
    if not clue:
        return False, "the JSON must have a non-empty 'clue'"
    problems = []
    n = len(MARKER_RE.sub(" ", clue).split())
    if not MIN_WORDS <= n <= MAX_WORDS:
        problems.append(f"the clue has {n} words; it must have {MIN_WORDS} to {MAX_WORDS}")
    if markers_of(clue) != item["markers"]:
        problems.append("use exactly the parenthesised marker(s) of the published clue: "
                        + (", ".join(item["marker_text"]) if item["marker_text"] else "none")
                        + "; do not add or drop any")
    # Romanian crossword convention: an infinitive answer is clued with "A ...".
    orig_inf, new_inf = is_infinitive(item["orig_clue"]), is_infinitive(clue)
    if orig_inf and not new_inf:
        problems.append("the published clue starts with 'A ', so the answer is an infinitive: "
                        "start the direct clue with 'A ' (e.g. 'A ...')")
    elif new_inf and not orig_inf:
        problems.append("do not start with 'A ': the answer is not an infinitive here")
    if re.search(r"!|\.\.\.|…", clue):
        problems.append("no '!' or '...' in a direct clue")
    leak = leaks(item["answer"], clue)
    if leak:
        problems.append(f"the word '{leak}' gives the answer away; do not use the answer or its root")
    rep = reused(item["orig_clue"], clue)
    if rep:
        problems.append("do not reuse words from the published clue: " + ", ".join(rep))
    return (not problems), "; ".join(problems)


def load_senses() -> dict[tuple[str, str], dict[str, Any]]:
    """Per pair: number of POLY votes among the 3 labellers and the best intended sense."""
    votes: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for model, path in LABEL_FILES.items():
        recs = {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") == "OK" or (r["clue"], r["answer"]) not in recs:
                recs[(r["clue"], r["answer"])] = r
        if model.startswith("deepseek") and os.path.exists(FALLBACK_FILE):
            for line in open(FALLBACK_FILE, encoding="utf-8"):
                r = json.loads(line)
                k = (r["clue"], r["answer"])
                if r.get("status") == "OK" and recs.get(k, {}).get("status") != "OK":
                    recs[k] = r
        for k, r in recs.items():
            votes.setdefault(k, []).append(r)
    out = {}
    for k, rs in votes.items():
        poly = [r for r in rs if r.get("status") == "OK" and r.get("category") in POLY]
        best = max(poly, key=lambda r: int(r.get("confidence") or 0), default=None)
        notes = [f"- {r.get('explanation', '').strip()}" for r in rs
                 if r.get("status") == "OK" and r.get("explanation")]
        out[k] = {"poly_votes": len(poly),
                  "intended_sense": (best or {}).get("intended_sense", ""),
                  "pivot": (best or {}).get("pivot", ""),
                  "notes": "\n".join(notes)}
    return out


def build_items(dataset_file: str) -> list[dict[str, Any]]:
    senses = load_senses()
    items = []
    for it in load_items(dataset_file):
        s = senses.get((it["clue"], it["answer"]),
                       {"poly_votes": 0, "intended_sense": "", "pivot": "", "notes": ""})
        mk = markers_of(it["clue"])
        items.append({
            **it,
            "orig_clue": it["clue"],
            "letters": letters_only(it["answer"]),
            "markers": mk,
            "marker_text": [m.group(0) for m in MARKER_RE.finditer(it["clue"])],
            "poly_votes": s["poly_votes"],
            # The labellers' sense only where the pair counts as hidden-meaning (>= 2 of 3).
            "sense_hint": s["intended_sense"] if s["poly_votes"] >= 2 else "",
            "notes": s["notes"] or "- (none)",
        })
    return items


def format_examples(examples: list[dict[str, str]], answer: str) -> str:
    a = letters_only(answer)
    return "\n".join(f"- {e['solution']} -> {e['straight_clue']}" for e in examples
                     if letters_only(e["solution"]) != a)


async def generate_all(items, backend, model_name, out_path, examples, concurrency, loop_budget):
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    counts = {"OK": 0, "FAIL": 0, "ERROR": 0}
    t0 = time.time()

    async def one(item):
        rec = {k: item[k] for k in ("clue", "answer", "filePath", "poly_votes", "sense_hint")}
        rec.update({"model": model_name, "status": "FAIL"})
        marker_rule = ("Keep the marker(s) " + ", ".join(item["marker_text"]) + " exactly as in the published clue."
                       if item["marker_text"] else "Do not add any parenthesised marker such as (pl.).")
        async with sem:
            try:
                req = check("Direct clue rules: word count, markers, no answer leakage, no reused words.",
                            validation_fn=simple_validate(lambda s: check_direct(s, item)))
                out = await mfuncs.ainstruct(
                    INSTRUCTION_DIRECT, context=SimpleContext(), backend=backend, requirements=[req],
                    user_variables={
                        "min_words": str(MIN_WORDS), "max_words": str(MAX_WORDS),
                        "marker_rule": marker_rule,
                        "examples": format_examples(examples, item["answer"]),
                        "answer_text": item["letters"], "num_letters": str(len(item["letters"])),
                        "orig_clue": item["orig_clue"],
                        "notes": item["notes"],
                        "feedback": item.get("feedback", ""),
                    },
                    strategy=RepairTemplateStrategy(loop_budget=loop_budget),
                    return_sampling_results=True,
                )
                text = str(out.result.value if out.result is not None else "")
                rec["attempts"] = len(out.sample_generations)
                if out.success:
                    d = parse(text)
                    rec["direct_clue"] = str(d["clue"]).strip()
                    rec["direct_sense"] = str(d.get("sense", "")).strip()
                    rec["word"] = str(d.get("word", "")).strip()
                    rec["pos"] = str(d.get("pos", "")).strip()
                    rec["status"] = "OK"
                else:
                    rec["raw"] = text[:1500]
                    rec["last_problem"] = check_direct(text, item)[1]
            except Exception as e:  # noqa: BLE001
                rec["status"] = "ERROR"
                rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        async with lock:
            counts[rec["status"]] += 1
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n = sum(counts.values())
            if n % 100 == 0 or n == len(items):
                print(f"  [{model_name}] {n}/{len(items)} {counts} {n / max(time.time() - t0, 1e-9) * 60:.0f}/min",
                      flush=True)

    await asyncio.gather(*(one(it) for it in items))
    return counts


def stratified_pilot(items, n, seed=7):
    """n items spread over the hidden-meaning strata (0, 1, 2, 3 POLY votes), plus marker items."""
    rng = random.Random(seed)
    by = {v: [it for it in items if it["poly_votes"] == v] for v in range(4)}
    marked = [it for it in items if it["markers"]]
    pick = rng.sample(marked, min(6, len(marked)))
    per = (n - len(pick)) // 4
    for v in range(4):
        pool = [it for it in by[v] if it not in pick]
        pick += rng.sample(pool, min(per, len(pool)))
    return pick[:n]


def main():
    ap = argparse.ArgumentParser(description="Generate direct crossword clues (matched control).")
    ap.add_argument("--model_id", default="cb-glm-5.3")
    ap.add_argument("--dataset_file", default="data/polycross_sample3000.json")
    ap.add_argument("--output_dir", default="data/direct_clues")
    ap.add_argument("--pilot", type=int, default=0, help="only a stratified pilot of N items")
    ap.add_argument("--feedback_file", default=None,
                    help="JSONL of rejected clues {clue, answer, direct_clue, problem}: regenerate only "
                         "these pairs, telling the model why the previous clue was rejected")
    ap.add_argument("--tag", default="", help="suffix for the output file (e.g. a prompt revision)")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--rate_limit", type=int, default=300)
    ap.add_argument("--loop_budget", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    name = ("pilot" if args.pilot else "direct_sample3000") + (f"_{args.tag}" if args.tag else "")
    out_path = os.path.join(args.output_dir, f"{name}_{args.model_id}.jsonl")
    examples = load_json_utf8_relaxed(EXAMPLES_FILE)
    items = build_items(args.dataset_file)
    if args.pilot:
        items = stratified_pilot(items, args.pilot)
    if args.feedback_file:
        fb = {(r["clue"], r["answer"]): r for r in map(json.loads, open(args.feedback_file, encoding="utf-8"))}
        items = [{**it, "feedback": (
            f"A reviewer REJECTED a previous direct clue for this answer: \"{fb[k]['direct_clue']}\". "
            f"Reason: {fb[k]['problem']} Write a different, better direct clue.\n")}
            for it in items if (k := (it["clue"], it["answer"])) in fb]
        # Regenerations are appended to the main output; resume must not skip them.
        args.no_resume = False
        done_override = True
    else:
        done_override = False
    if args.no_resume and os.path.exists(out_path):
        os.remove(out_path)
    done = set()
    if os.path.exists(out_path):
        done = {(r["clue"], r["answer"]) for r in map(json.loads, open(out_path, encoding="utf-8"))
                if r.get("status") == "OK"}
    todo = items if done_override else [it for it in items if (it["clue"], it["answer"]) not in done]
    print(f"{args.model_id}: {len(items)} items, {len(done)} done, {len(todo)} to do -> {out_path}")
    if not todo:
        return
    backend = throttle_backend(build_backend(args.model_id, max_tokens=args.max_tokens),
                               RateLimiter(args.rate_limit))
    counts = asyncio.run(generate_all(todo, backend, args.model_id, out_path, examples,
                                      args.concurrency, args.loop_budget))
    print(f"{args.model_id}: finished {counts}")


if __name__ == "__main__":
    main()
