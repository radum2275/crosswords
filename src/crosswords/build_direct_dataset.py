# Assemble data/polycross_direct3000.json from the generator and verifier outputs
# (Phase B of docs/arr2027/DIRECT_CONTROL_PLAN.md).
#
# For each (clue, answer) pair the LAST successful generation is used (feedback
# regenerations are appended to the same file). A direct clue is "verified" if
# every verifier passed that exact clue. The output is row-aligned with
# data/polycross_sample3000.json (3,000 rows; duplicate pairs share a clue).
#
# --feedback_out writes the pairs that need another generation round: clues a
# verifier rejected (with its reason) and pairs whose generation failed.
#
#   PYTHONPATH=src python -m crosswords.build_direct_dataset --feedback_out data/direct_clues/feedback.jsonl

import argparse
import collections
import glob
import json
import re

from crosswords.backends import load_json_utf8_relaxed

GEN = "data/direct_clues/direct_sample3000_cb-glm-5.3.jsonl"
SAMPLE = "data/polycross_sample3000.json"
OUT = "data/polycross_direct3000.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=GEN)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--feedback_out", default=None)
    args = ap.parse_args()

    gen, failed = {}, {}
    for r in map(json.loads, open(args.gen, encoding="utf-8")):
        k = (r["clue"], r["answer"])
        if r["status"] == "OK":
            gen[k] = r
            failed.pop(k, None)
        elif k not in gen:
            failed[k] = r

    verdicts = collections.defaultdict(dict)  # (clue, answer, direct_clue) -> {verifier: record}
    verifiers = []
    for f in sorted(glob.glob(re.sub(r"\.jsonl$", "_verify_*.jsonl", args.gen))):
        v = re.search(r"_verify_(.+)\.jsonl$", f).group(1)
        verifiers.append(v)
        for r in map(json.loads, open(f, encoding="utf-8")):
            if r["status"] in ("PASS", "REJECT"):
                verdicts[(r["clue"], r["answer"], r["direct_clue"])][v] = r

    rows, feedback = [], []
    stats = collections.Counter()
    for i, s in enumerate(load_json_utf8_relaxed(SAMPLE)):
        k = (s["clue"].strip(), s["answer"].upper())
        g = gen.get(k)
        row = {"idx": i, "orig_clue": s["clue"], "answer": s["answer"], "filePath": s["filePath"]}
        if g is None:
            row.update(clue="", direct_missing=True, verified=False)
            stats["missing"] += 1
        else:
            vs = verdicts.get((k[0], k[1], g["direct_clue"]), {})
            verified = len(vs) == len(verifiers) and all(v["status"] == "PASS" for v in vs.values())
            row.update(clue=g["direct_clue"], word=g.get("word", ""), pos=g.get("pos", ""),
                       sense=g.get("direct_sense", ""), poly_votes=g.get("poly_votes"),
                       verified=verified, n_verdicts=len(vs),
                       problems={m: v.get("problem", "") for m, v in vs.items() if v["status"] != "PASS"})
            stats["verified" if verified else ("unverified" if len(vs) == len(verifiers) else "verdict_missing")] += 1
        rows.append(row)

    json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"verifiers: {verifiers}")
    print(f"rows: {len(rows)}  {dict(stats)} -> {args.out}")

    if args.feedback_out:
        seen = set()
        for row in rows:
            k = (row["orig_clue"].strip(), row["answer"].upper())
            if k in seen or row.get("verified"):
                continue
            seen.add(k)
            if row.get("direct_missing"):
                f = failed.get(k, {})
                feedback.append({"clue": k[0], "answer": k[1], "direct_clue": f.get("raw", "")[:200] or "(none)",
                                 "problem": "The previous attempt broke the rules: " + f.get("last_problem", "unknown")})
            elif row["problems"]:
                feedback.append({"clue": k[0], "answer": k[1], "direct_clue": row["clue"],
                                 "problem": " ".join(sorted(set(row["problems"].values())))})
        with open(args.feedback_out, "w", encoding="utf-8") as fh:
            for r in feedback:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"feedback for regeneration: {len(feedback)} pairs -> {args.feedback_out}")


if __name__ == "__main__":
    main()
