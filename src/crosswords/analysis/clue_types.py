# Analyse the LLM clue-type labels produced by crosswords.classify_clues.
#
#   PYTHONPATH=src python -m crosswords.analysis.clue_types
#
# Reads data/clue_types/labels_sample3000_<model>.jsonl (one file per labelling
# model), maps the per-pair labels back onto the 3,000 sample rows, and writes:
#   data/clue_types/analysis/labels_wide.csv     one row per sample item, every model's label + consensus
#   data/clue_types/analysis/distribution.csv    category share per labelling model and for the consensus
#   data/clue_types/analysis/agreement.csv       pairwise Cohen's kappa (7-way and binary hidden meaning)
#   data/clue_types/analysis/accuracy_by_type.csv accuracy of the evaluated solvers by consensus type
#   data/clue_types/analysis/REPORT.md           a readable summary of all of the above
#
# There is no human gold standard yet: "consensus" means agreement among the
# labelling models, and all numbers are reliability among LLMs, not accuracy.

import collections
import glob
import itertools
import json
import os
import re

import pandas as pd

from crosswords.classify_clues import CATEGORIES, fold

LABEL_DIR = "data/clue_types"
OUT_DIR = os.path.join(LABEL_DIR, "analysis")
SAMPLE = "data/polycross_sample3000.json"
PREDICTIONS = "data/results/analysis/predictions.csv"
CATS = list(CATEGORIES)
POLY = [c for c in CATS if CATEGORIES[c]]
SHORT = {"cb-deepseek-v4.1-flash": "DeepSeek", "cb-glm-5.3": "GLM",
         "cb-nemotron-3-ultra": "Nemotron", "cb-muse-spark": "Muse"}


def md(df, index=True):
    """Minimal DataFrame -> GitHub markdown table (avoids the tabulate dependency)."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    fmt = lambda v: "" if v is None or (isinstance(v, float) and v != v) else (f"{v:.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(out)


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fleiss_kappa(rows):
    """rows: list of label lists (same number of raters per row)."""
    cats = sorted({x for r in rows for x in r})
    n = len(rows[0])
    counts = [[r.count(c) for c in cats] for r in rows]
    N = len(rows)
    p = [sum(col[j] for col in counts) / (N * n) for j in range(len(cats))]
    P = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in counts]
    Pbar, Pe = sum(P) / N, sum(x * x for x in p)
    return (Pbar - Pe) / (1 - Pe)


def load_labels():
    labels = {}
    for f in sorted(glob.glob(os.path.join(LABEL_DIR, "labels_sample3000_*.jsonl"))):
        model = re.sub(r"^labels_sample3000_|\.jsonl$", "", os.path.basename(f))
        recs = {}
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                key = (r["clue"], r["answer"])
                # Keep an OK record over a failed one if a pair was retried on resume.
                if r.get("status") == "OK" or key not in recs:
                    recs[key] = r
        # Fallback labels (same model, other settings) fill in pairs the main run failed on.
        fb = os.path.join(LABEL_DIR, f"fallback_sample3000_{model}-noreason.jsonl")
        if os.path.exists(fb):
            with open(fb, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    key = (r["clue"], r["answer"])
                    if r.get("status") == "OK" and recs.get(key, {}).get("status") != "OK":
                        r["fallback"] = True
                        recs[key] = r
        labels[SHORT.get(model, model)] = recs
    return labels


def consensus(votes):
    """Majority category among the available votes; ties are 'TIE'."""
    c = collections.Counter(v for v in votes if v)
    if not c:
        return "NONE", 0
    (top, k), *rest = c.most_common()
    if rest and rest[0][1] == k:
        return "TIE", k
    return top, k


def pivot_overlap(pivots):
    """Share of POLY voters whose pivot shares a word with at least one other POLY voter's pivot."""
    toks = [set(fold(p).split()) for p in pivots if p]
    if len(toks) < 2:
        return None
    hits = sum(any(t & u for j, u in enumerate(toks) if j != i) for i, t in enumerate(toks))
    return hits / len(toks)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    labels = load_labels()
    models = list(labels)
    sample = json.load(open(SAMPLE, encoding="utf-8-sig"))

    rows = []
    for i, r in enumerate(sample):
        key = (r["clue"].strip(), r["answer"].upper())
        row = {"item_id": i, "clue": r["clue"], "answer": r["answer"].upper(), "filePath": r["filePath"]}
        cats, hm, pivots = [], [], []
        for m in models:
            rec = labels[m].get(key, {})
            ok = rec.get("status") == "OK"
            cat = rec.get("category") if ok else None
            row[f"{m}_cat"] = cat
            row[f"{m}_pivot"] = rec.get("pivot", "") if ok else ""
            row[f"{m}_conf"] = rec.get("confidence") if ok else None
            row[f"{m}_expl"] = rec.get("explanation", "") if ok else ""
            cats.append(cat)
            hm.append(None if cat is None else CATEGORIES[cat])
            if cat in POLY:
                pivots.append(rec.get("pivot", ""))
        row["consensus"], row["consensus_votes"] = consensus(cats)
        n_valid = sum(c is not None for c in cats)
        n_hidden = sum(bool(h) for h in hm if h is not None)
        row["n_valid"], row["n_hidden"] = n_valid, n_hidden
        # Binary hidden-meaning consensus: >=3 of 4 agree either way, else 'split'.
        row["hidden"] = ("yes" if n_hidden >= 3 else "no" if n_valid - n_hidden >= 3 else "split")
        row["pivot_overlap"] = pivot_overlap(pivots)
        rows.append(row)
    wide = pd.DataFrame(rows)
    wide.to_csv(os.path.join(OUT_DIR, "labels_wide.csv"), index=False)

    # --- distributions ------------------------------------------------------
    dist = {m: wide[f"{m}_cat"].value_counts(normalize=True) for m in models}
    full = wide.dropna(subset=[f"{m}_cat" for m in models])
    dist["Consensus (majority)"] = wide["consensus"].value_counts(normalize=True)
    dist_df = (pd.DataFrame(dist).reindex(CATS + ["TIE", "NONE"]).fillna(0) * 100).round(1)
    dist_df.to_csv(os.path.join(OUT_DIR, "distribution.csv"))

    # --- agreement ------------------------------------------------------------
    agr = []
    for a, b in itertools.combinations(models, 2):
        sub = full
        agr.append({"pair": f"{a} vs {b}",
                    "kappa_7way": cohen_kappa(list(sub[f"{a}_cat"]), list(sub[f"{b}_cat"])),
                    "kappa_hidden": cohen_kappa([c in POLY for c in sub[f"{a}_cat"]],
                                                [c in POLY for c in sub[f"{b}_cat"]]),
                    "raw_agree_7way": (sub[f"{a}_cat"] == sub[f"{b}_cat"]).mean()})
    agr_df = pd.DataFrame(agr).round(3)
    agr_df.to_csv(os.path.join(OUT_DIR, "agreement.csv"), index=False)
    fk7 = fleiss_kappa([list(r) for r in full[[f"{m}_cat" for m in models]].itertuples(index=False)])
    fkh = fleiss_kappa([[c in POLY for c in r] for r in full[[f"{m}_cat" for m in models]].itertuples(index=False)])
    merged = {**{c: "POLY" for c in POLY}}
    fkm = fleiss_kappa([[merged.get(c, c) for c in r] for r in full[[f"{m}_cat" for m in models]].itertuples(index=False)])

    # --- markers vs labels (sanity) ---------------------------------------------
    wide["ends_bang"] = wide["clue"].str.rstrip().str.endswith("!")
    bang = wide[wide["ends_bang"]]["consensus"].value_counts(normalize=True).mul(100).round(1)

    # --- solver accuracy by type -------------------------------------------------
    acc_df = None
    if os.path.exists(PREDICTIONS):
        pred = pd.read_csv(PREDICTIONS)
        pred = pred[pred["dataset"] == "polycross"]
        check = pred.drop_duplicates("item_id").set_index("item_id")["answer"]
        mism = sum(check.get(i, "") != str(a) and str(check.get(i, "")).upper() != a
                   for i, a in zip(wide["item_id"], wide["answer"]))
        if mism:
            print(f"WARNING: {mism} sample items do not match predictions.csv answers by item_id")
        pred = pred.merge(wide[["item_id", "consensus", "hidden"]], on="item_id")
        pred["informative"] = pred["length"] > pred["k"]
        conds = [("v1", 0), ("v2", 0), ("v3", 2), ("v3", 4)]
        out = []
        for (v, k) in conds:
            sub = pred[(pred["version"] == v) & (pred["k"] == k)]
            if k:
                sub = sub[sub["informative"]]
            for model, g in sub.groupby("model"):
                rec = {"condition": f"{v} k={k}" + (" (|a|>k)" if k else ""), "model": model}
                for h in ("yes", "no", "split"):
                    gg = g[g["hidden"] == h]
                    rec[f"hidden={h}"] = round(100 * gg["correct"].mean(), 1) if len(gg) else None
                    rec[f"n_{h}"] = len(gg)
                for c in ("POLY_WORD", "POLY_PHRASE", "DIRECT", "INDIRECT", "WORDPLAY"):
                    gg = g[g["consensus"] == c]
                    rec[c] = round(100 * gg["correct"].mean(), 1) if len(gg) else None
                out.append(rec)
        acc_df = pd.DataFrame(out)
        acc_df.to_csv(os.path.join(OUT_DIR, "accuracy_by_type.csv"), index=False)

    # --- report -----------------------------------------------------------------------
    n = len(wide)
    fails = {m: int(wide[f"{m}_cat"].isna().sum()) for m in models}
    lines = ["# PolyCross clue types (3,000 sample): LLM labels", "",
             f"Labelling models: {', '.join(models)}. Items: {n} rows ({wide[['clue','answer']].drop_duplicates().shape[0]} distinct pairs).",
             f"Items without a valid label per model: {fails}. Rows with all four labels: {len(full)}.", "",
             "**No human gold standard: every number below is agreement among LLMs, not accuracy.**", "",
             "## Category distribution (% of rows)", "", md(dist_df), "",
             "## Binary hidden-meaning consensus", "",
             md(pd.Series({"yes (>=3 of 4 say POLY)": (wide.hidden == "yes").sum(),
                           "no (>=3 of 4 say not POLY)": (wide.hidden == "no").sum(),
                           "split (2-2 or missing)": (wide.hidden == "split").sum()}).to_frame("rows")), "",
             "Number of models (of 4) that see a hidden meaning:", "",
             md(wide["n_hidden"].value_counts().sort_index().to_frame("rows")), "",
             "## Agreement between labelling models", "",
             f"Fleiss' kappa, 7 categories: **{fk7:.3f}**; POLY_WORD+POLY_PHRASE merged (6 categories): **{fkm:.3f}**; "
             f"binary hidden meaning: **{fkh:.3f}**.", "", md(agr_df, index=False), "",
             f"Pivot agreement: on rows where >=2 models say POLY, mean share of POLY voters whose pivot shares a word "
             f"with another voter's pivot: **{wide['pivot_overlap'].dropna().mean():.2f}** "
             f"(n={wide['pivot_overlap'].notna().sum()}).", "",
             "## Sanity check: clues ending in '!' (letter-play convention)", "",
             f"{int(wide['ends_bang'].sum())} rows; consensus label (%):", "", md(bang.to_frame("%")), ""]
    if acc_df is not None:
        lines += ["## Solver accuracy (%) by consensus hidden meaning and type", "",
                  "v3 conditions are restricted to informative items (|a| > k).", "",
                  md(acc_df, index=False), ""]
    # Examples: unanimous POLY_WORD / POLY_PHRASE / DIRECT, and some splits.
    lines += ["## Examples", ""]
    for c in ("POLY_WORD", "POLY_PHRASE", "DIRECT", "INDIRECT"):
        ex = wide[(wide.consensus == c) & (wide.consensus_votes == len(models))].drop_duplicates(["clue", "answer"])
        lines += [f"**Unanimous {c}** ({len(ex)} rows):", ""]
        for _, r in ex.sample(min(8, len(ex)), random_state=0).iterrows():
            piv = r[f"{models[0]}_pivot"]
            lines.append(f"- *{r.clue}* → {r.answer}" + (f" (pivot: *{piv}*)" if piv else "")
                         + f" — {r[f'{models[0]}_expl'][:160]}")
        lines.append("")
    ex = wide[wide.hidden == "split"].drop_duplicates(["clue", "answer"])
    lines += [f"**Split 2–2 on hidden meaning** ({len(ex)} rows):", ""]
    for _, r in ex.sample(min(8, len(ex)), random_state=0).iterrows():
        lines.append(f"- *{r.clue}* → {r.answer}: " + ", ".join(f"{m}={r[f'{m}_cat']}" for m in models))
    open(os.path.join(OUT_DIR, "REPORT.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
