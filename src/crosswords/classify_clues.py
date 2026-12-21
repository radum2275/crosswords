# Classify PolyCross clues by whether, and how, they hide a second meaning.
#
# The benchmark's premise is that a clue's obvious reading misleads and a less
# obvious sense of a word or phrase leads to the answer. This script asks an LLM,
# which is shown the clue AND its answer, to say whether that is so for each
# (clue, answer) pair and to name the word(s) carrying the hidden sense.
#
# Categories (see CATEGORIES): two polysemy classes (POLY_WORD, POLY_PHRASE) and
# four non-polysemy classes (DIRECT, INDIRECT, WORDPLAY, FRAGMENT) plus UNCLEAR.
# hidden_meaning is True exactly for the POLY_* classes.
#
# Labels are produced per *distinct* (clue, answer) pair; the sample file can
# repeat a pair, and every row gets its pair's label at analysis time.
# Results are appended to a JSONL file as they arrive, so a run can be stopped
# and resumed (--resume is on by default).
#
#   PYTHONPATH=src python -m crosswords.classify_clues --model_id cb-glm-5.3 \
#       --dataset_file data/polycross_sample3000.json --output_dir data/clue_types

import argparse
import asyncio
import json
import os
import re
import time
import unicodedata
from typing import Any

import mellea.stdlib.functional as mfuncs
from dotenv import load_dotenv
from mellea.core import MelleaLogger
from mellea.stdlib.context import SimpleContext
from mellea.stdlib.requirements import check, simple_validate
from mellea.stdlib.sampling import RepairTemplateStrategy

MelleaLogger.get_logger().setLevel(MelleaLogger.ERROR)

from crosswords.backends import build_backend, load_json_utf8_relaxed, print_models
from crosswords.runner import RateLimiter, throttle_backend
from crosswords.utils import extract_first_code_block

load_dotenv()

CATEGORIES = {
    "POLY_WORD": True,
    "POLY_PHRASE": True,
    "DIRECT": False,
    "INDIRECT": False,
    "WORDPLAY": False,
    "FRAGMENT": False,
    "UNCLEAR": False,
}
ANSWER_FORMS = {"lemma", "inflected", "proper_name", "abbreviation", "multiword", "fragment", "other"}

INSTRUCTION_CLASSIFY = """
You are an expert in Romanian crosswords ("rebus") and Romanian lexical semantics.
You are given a Romanian crossword clue together with its correct answer. Your task is NOT to solve it,
but to analyse HOW the clue leads to the answer, and in particular whether the clue hides a second meaning.

Many Romanian crossword clues are deliberately polysemantic: their obvious (surface) reading points the
solver in a wrong direction, and a less obvious sense of a word or phrase in the clue leads to the answer.

Classify the (clue, answer) pair into exactly one category:

HIDDEN MEANING (polysemy) -- the clue has a misleading surface reading AND an intended reading, and the
switch is caused by a word or phrase that has two senses:
- POLY_WORD: one or more individual words in the clue are used in a less obvious sense (polysemy,
  homonymy, a common word that is also a name, a word re-analysed by derivation). Example: "mină" read as
  "mine" on the surface but meaning "facial expression".
- POLY_PHRASE: the second meaning lives in a multi-word unit: an idiom or fixed expression read literally
  (or a literal phrase read as an idiom), or the phrase structure allows a second parse (different
  attachment, scope, or role of the words).

NO HIDDEN MEANING:
- DIRECT: a plain definition; the obvious reading of the clue already leads to the answer.
- INDIRECT: oblique (periphrasis, metaphor, example, association, riddle), but no word or phrase in the
  clue switches between two senses. The difficulty is vagueness, not double meaning.
- WORDPLAY: the answer is obtained by manipulating letters or word forms of the clue (hidden word,
  reversal, first/last/middle letters, half of a word, letters removed). Often marked by "!".
- FRAGMENT: the answer is not a standalone word (a piece of a word or phrase, a prefix, a truncated form)
  and the clue defines the larger unit or only part of it.
- UNCLEAR: you cannot reconstruct how the clue leads to the answer, or the pair looks erroneous.

Rules:
- Judge the clue as written. Markers like "(pl.)", "(sg.)", "(fem.)", "(2 cuv.)" are grammatical hints,
  not wordplay.
- Choose POLY_* only if you can name the pivot: the exact word(s) from the clue that carry the hidden
  sense, copied verbatim from the clue. If you cannot, the pair is not POLY_*.
- Prefer POLY_WORD when a single word carries the switch; POLY_PHRASE when it needs a multi-word unit.
- surface_sense / intended_sense describe the pivot's two senses in English (empty for non-POLY).
- answer_form: lemma | inflected | proper_name | abbreviation | multiword | fragment | other.
- confidence: 3 = certain, 2 = probable, 1 = guess.
- Answer with a single JSON code block and nothing else:

```json
{
  "category": "<one category>",
  "pivot": "<word(s) copied from the clue, or empty>",
  "surface_sense": "<obvious sense of the pivot, English, or empty>",
  "intended_sense": "<sense that leads to the answer, English, or empty>",
  "explanation": "<at most two sentences, English: how the clue leads to the answer>",
  "answer_form": "<answer form>",
  "confidence": <1, 2 or 3>
}
```

Examples (clue -> answer: analysis):

1. "Adâncit în mină" -> RID
{"category": "POLY_WORD", "pivot": "mină", "surface_sense": "mine (a pit for extracting ore)", "intended_sense": "facial expression", "explanation": "On the surface something dug deep in a mine; in fact a wrinkle (rid) deepened in one's facial expression.", "answer_form": "lemma", "confidence": 3}

2. "Omul care se bucură când este legat" -> EREDE
{"category": "POLY_WORD", "pivot": "legat", "surface_sense": "tied up", "intended_sense": "bequest, legacy (noun 'legat')", "explanation": "One would not expect joy at being tied up, but an heir (erede) rejoices when there is a legacy.", "answer_form": "lemma", "confidence": 3}

3. "Fenomen din fotbalul nostru, devenit general" -> IORDANESCU
{"category": "POLY_WORD", "pivot": "general", "surface_sense": "widespread, common", "intended_sense": "army general (rank)", "explanation": "Surface: a football phenomenon that became widespread; intended: Anghel Iordănescu, a football figure who became an army general.", "answer_form": "proper_name", "confidence": 3}

4. "Chemată în judecată" -> RATIUNE
{"category": "POLY_PHRASE", "pivot": "Chemată în judecată", "surface_sense": "summoned to court (idiom: sued)", "intended_sense": "called upon in judgement / reasoning", "explanation": "The legal idiom is read literally: reason (rațiune) is what one calls on when judging.", "answer_form": "lemma", "confidence": 2}

5. "Deosebit de bună" -> REA
{"category": "POLY_PHRASE", "pivot": "Deosebit de", "surface_sense": "extremely (intensifier)", "intended_sense": "different from", "explanation": "Read as 'different from good' rather than 'extremely good', giving the opposite: rea (bad).", "answer_form": "inflected", "confidence": 3}

6. "Responsabil cu mersul lumii" -> PICIOR
{"category": "POLY_PHRASE", "pivot": "mersul lumii", "surface_sense": "the way the world goes", "intended_sense": "people's walking", "explanation": "The idiom about the course of the world is read literally as people walking, which the leg (picior) is responsible for.", "answer_form": "lemma", "confidence": 3}

7. "Unitate centralizată!" -> ITA
{"category": "WORDPLAY", "pivot": "", "surface_sense": "", "intended_sense": "", "explanation": "The '!' signals letter play: the central letters of 'unITAte'.", "answer_form": "fragment", "confidence": 3}

8. "Un bărbat lipsit de modestie" -> AROGANT
{"category": "DIRECT", "pivot": "", "surface_sense": "", "intended_sense": "", "explanation": "A plain definition: a man lacking modesty is arrogant.", "answer_form": "lemma", "confidence": 3}

Now analyse this pair.
CLUE: {{clue_text}}
ANSWER: {{answer_text}} ({{num_letters}} letters)
"""


def fold(s: str) -> str:
    """Lowercase, strip diacritics and punctuation, collapse spaces (for pivot matching)."""
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def parse_response(text: str) -> dict[str, Any]:
    """Pull the JSON object out of a response (fenced block anywhere, or the first {...})."""
    block = extract_first_code_block(text, ignore_language=True)
    if not block:
        m = re.search(r"\{.*\}", text, re.S)
        block = m.group(0) if m else ""
    return json.loads(block)


def check_label(text: str, clue: str) -> tuple[bool, str]:
    """Validate one response; return (ok, reason). The reason is fed back on repair."""
    try:
        d = parse_response(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False, "the response must be a single valid JSON code block"
    if not isinstance(d, dict):
        return False, "the JSON must be an object"
    cat = d.get("category")
    if cat not in CATEGORIES:
        return False, f"category must be one of {', '.join(CATEGORIES)}"
    if d.get("answer_form") not in ANSWER_FORMS:
        return False, f"answer_form must be one of {', '.join(sorted(ANSWER_FORMS))}"
    if d.get("confidence") not in (1, 2, 3, "1", "2", "3"):
        return False, "confidence must be 1, 2 or 3"
    pivot = str(d.get("pivot") or "").strip()
    if CATEGORIES[cat]:
        if not pivot:
            return False, f"{cat} requires a pivot copied from the clue"
        if fold(pivot) not in fold(clue):
            return False, f"the pivot '{pivot}' does not occur in the clue; copy it verbatim"
    return True, ""


def load_items(path: str) -> list[dict[str, Any]]:
    """Distinct (clue, answer) pairs from a dataset file, in first-seen order."""
    data = load_json_utf8_relaxed(path)
    seen, items = set(), []
    for r in data:
        if not isinstance(r, dict) or "clue" not in r:
            continue
        answer = r.get("answer", r.get("solution", ""))
        key = (r["clue"].strip(), answer.upper())
        if key in seen:
            continue
        seen.add(key)
        items.append({"clue": key[0], "answer": key[1], "filePath": r.get("filePath", r.get("path", ""))})
    return items


def load_done(path: str) -> dict[tuple[str, str], dict[str, Any]]:
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("status") == "OK":
                        done[(r["clue"], r["answer"])] = r
    return done


async def classify_all(items, backend, model_name, out_path, concurrency, loop_budget):
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    counts = {"OK": 0, "FAIL": 0, "ERROR": 0}
    t0 = time.time()

    async def one(item):
        clue, answer = item["clue"], item["answer"]
        letters = re.sub(r"[^A-Za-z]", "", unicodedata.normalize("NFD", answer))
        record = {"clue": clue, "answer": answer, "filePath": item["filePath"], "model": model_name,
                  "status": "FAIL"}
        async with sem:
            try:
                req = check(
                    "The response must be one JSON block with a valid category, answer_form, "
                    "confidence, and for POLY_* a pivot copied verbatim from the clue.",
                    validation_fn=simple_validate(lambda s: check_label(s, clue)),
                )
                out = await mfuncs.ainstruct(
                    INSTRUCTION_CLASSIFY,
                    context=SimpleContext(),
                    backend=backend,
                    requirements=[req],
                    user_variables={"clue_text": clue, "answer_text": answer,
                                    "num_letters": str(len(letters))},
                    strategy=RepairTemplateStrategy(loop_budget=loop_budget),
                    return_sampling_results=True,
                )
                text = str(out.result.value if out.result is not None else "")
                record["attempts"] = len(out.sample_generations)
                if out.success:
                    d = parse_response(text)
                    d["confidence"] = int(d["confidence"])
                    d["hidden_meaning"] = CATEGORIES[d["category"]]
                    record.update(d)
                    record["status"] = "OK"
                else:
                    record["raw"] = text[:2000]
            except Exception as e:  # noqa: BLE001 -- one bad item must not stop the run
                record["status"] = "ERROR"
                record["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        async with lock:
            counts[record["status"]] += 1
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n = sum(counts.values())
            if n % 100 == 0 or n == len(items):
                rate = n / max(time.time() - t0, 1e-9) * 60
                print(f"  [{model_name}] {n}/{len(items)} done  {counts}  {rate:.0f}/min", flush=True)

    await asyncio.gather(*(one(it) for it in items))
    return counts


def main():
    ap = argparse.ArgumentParser(description="Classify crossword clues by hidden meaning (polysemy).")
    ap.add_argument("--model_id", type=str, default="cb-glm-5.3")
    ap.add_argument("--dataset_file", type=str, default="data/polycross_sample3000.json")
    ap.add_argument("--output_dir", type=str, default="data/clue_types")
    ap.add_argument("--output_name", type=str, default="labels_sample3000")
    ap.add_argument("--num_samples", type=int, default=None, help="first N distinct pairs only")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--rate_limit", type=int, default=300, help="LLM calls per minute, retries included")
    ap.add_argument("--loop_budget", type=int, default=3)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--retry_failed_of", type=str, default=None,
                    help="a labels .jsonl: only classify the pairs that have no OK record in it "
                         "(e.g. to re-run one model's failures with a different config)")
    ap.add_argument("--list_models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        print_models()
        return

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.output_name}_{args.model_id}.jsonl")
    items = load_items(args.dataset_file)
    if args.num_samples:
        items = items[: args.num_samples]
    if args.retry_failed_of:
        ok = load_done(args.retry_failed_of)
        items = [it for it in items if (it["clue"], it["answer"]) not in ok]
    if args.no_resume and os.path.exists(out_path):
        os.remove(out_path)
    done = load_done(out_path)
    todo = [it for it in items if (it["clue"], it["answer"]) not in done]
    print(f"{args.model_id}: {len(items)} distinct pairs, {len(done)} already labelled, {len(todo)} to do")
    if not todo:
        return

    backend = throttle_backend(build_backend(args.model_id, max_tokens=args.max_tokens),
                               RateLimiter(args.rate_limit))
    counts = asyncio.run(classify_all(todo, backend, args.model_id, out_path,
                                      args.concurrency, args.loop_budget))
    print(f"{args.model_id}: finished {counts} -> {out_path}")


if __name__ == "__main__":
    main()
