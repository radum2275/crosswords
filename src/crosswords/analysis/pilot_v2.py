# Pilot of the v2 clue taxonomy (docs/arr2027/taxonomy.tex) on 100 PolyCross clues, and the package for
# the expert check. No LLM calls.
#
#   PYTHONPATH=src python -m crosswords.analysis.pilot_v2
#
# Inputs (data/clue_types/pilot_v2/): pilot100.json and labels_v2_<model>.jsonl for the three labellers,
# plus fallback_v2_cb-deepseek-v4.1-flash-noreason.jsonl (DeepSeek items that failed with minimal reasoning).
# Outputs (same directory):
#   expert_1_blind.csv   -- step 1 for the expert: clue + answer only, empty columns to fill in
#   expert_2_review.csv  -- step 2: the models' labels and readings, columns to agree/disagree
#   labels_v2_wide.csv   -- all labels side by side (for us)
#   REPORT.md            -- distribution, agreement, v1 -> v2 transitions

import collections
import csv
import json
import os

import numpy as np
import pandas as pd

D = "data/clue_types/pilot_v2"
MODELS = {"DeepSeek": "cb-deepseek-v4.1-flash", "GLM": "cb-glm-5.3", "Muse": "cb-muse-spark"}
FALLBACK = {"DeepSeek": "fallback_v2_cb-deepseek-v4.1-flash-noreason.jsonl"}
CATS = ["LEXICAL", "CONTEXTUAL", "DIRECT", "OBLIQUE", "WORDPLAY", "FRAGMENT", "UNCLEAR"]
GROUP = {"LEXICAL": "hidden", "CONTEXTUAL": "hidden", "DIRECT": "plain", "OBLIQUE": "plain",
         "WORDPLAY": "form", "FRAGMENT": "form", "UNCLEAR": "form"}
RO = {"LEXICAL": "LEXICAL (sens dublu al unui cuvânt/expresii)", "CONTEXTUAL": "CONTEXTUAL (dublă lectură a întregii definiții)",
      "DIRECT": "DIRECT", "OBLIQUE": "OBLIQUE (ocolită, dar transparentă)", "WORDPLAY": "WORDPLAY", "FRAGMENT": "FRAGMENT",
      "UNCLEAR": "UNCLEAR"}


def load(model, fname):
    out = {}
    path = os.path.join(D, fname)
    if os.path.exists(path):
        for r in map(json.loads, open(path, encoding="utf-8")):
            if r.get("status") == "OK":
                out[(r["clue"], r["answer"])] = r
    return out


def fleiss(counts):
    m = np.asarray(counts, float)
    n = m.sum(1)[0]
    p = m.sum(0) / m.sum()
    P = ((m * (m - 1)).sum(1)) / (n * (n - 1))
    return (P.mean() - (p ** 2).sum()) / (1 - (p ** 2).sum())


def cohen(a, b):
    cats = sorted(set(a) | set(b))
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def reading(r):
    if not r:
        return ""
    if r["category"] == "LEXICAL":
        where = "în soluție" if r.get("pivot_location") == "answer" else "în definiție"
        return f"pivot: «{r.get('pivot', '')}» ({where}) | suprafață: {r.get('surface_reading', '')} | intenție: {r.get('intended_reading', '')}"
    if r["category"] == "CONTEXTUAL":
        return f"suprafață: {r.get('surface_reading', '')} | intenție: {r.get('intended_reading', '')}"
    return r.get("explanation", "")


def write_csv(path, rows, header):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel reads the diacritics
        w = csv.writer(f, delimiter=";", quoting=csv.QUOTE_MINIMAL)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path)


def md(df):
    cols = [str(c) for c in df.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
                     + ["| " + " | ".join("" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v))
                                          for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    items = json.load(open(os.path.join(D, "pilot100.json"), encoding="utf-8"))
    labels = {}
    for name, mid in MODELS.items():
        lab = load(name, f"labels_v2_{mid}.jsonl")
        if name in FALLBACK:
            for k, v in load(name, FALLBACK[name]).items():
                lab.setdefault(k, v)
        labels[name] = lab

    rows = []
    for it in items:
        k = (it["clue"], it["answer"])
        rec = {"pilot_id": it["pilot_id"], "clue": it["clue"], "answer": it["answer"], "v1": it["v1_consensus"]}
        cats = []
        for name in MODELS:
            r = labels[name].get(k)
            rec[f"{name}_cat"] = r["category"] if r else None
            rec[f"{name}_mis"] = r.get("misdirection") if r else None
            rec[f"{name}_loc"] = r.get("pivot_location", "") if r else ""
            rec[f"{name}_reading"] = reading(r)
            rec[f"{name}_expl"] = r.get("explanation", "") if r else ""
            if r:
                cats.append(r["category"])
        c = collections.Counter(cats).most_common()
        rec["majority"] = c[0][0] if c and c[0][1] >= 2 else "TIE"
        g = collections.Counter(GROUP[x] for x in cats).most_common()
        rec["majority_group"] = g[0][0] if g and g[0][1] >= 2 else "TIE"
        rec["n_hidden"] = sum(GROUP[x] == "hidden" for x in cats)
        rec["n_labels"] = len(cats)
        mis = [rec[f"{n}_mis"] for n in MODELS if rec[f"{n}_mis"] is not None]
        rec["mis_mean"] = float(np.mean(mis)) if mis else np.nan
        rows.append(rec)
    w = pd.DataFrame(rows)
    w.to_csv(os.path.join(D, "labels_v2_wide.csv"), index=False)

    # ---- expert files -------------------------------------------------------------------------------
    write_csv(os.path.join(D, "expert_1_blind.csv"),
              [[r.pilot_id, r.clue, r.answer, "", "", "", ""] for r in w.itertuples()],
              ["nr", "definiție", "soluție", "categorie (LEXICAL / CONTEXTUAL / DIRECT / OBLIQUE / WORDPLAY / FRAGMENT / UNCLEAR)",
               "înșelare (0 / 1 / 2)", "pivot sau lectura înșelătoare (opțional)", "comentariu"])
    rev = []
    for r in w.itertuples():
        per = " || ".join(f"{n}: {getattr(r, n + '_cat')} ({getattr(r, n + '_mis')})" for n in MODELS)
        rev.append([r.pilot_id, r.clue, r.answer, RO.get(r.majority, "fără majoritate"), per,
                    r.GLM_reading or r.Muse_reading or r.DeepSeek_reading,
                    r.Muse_reading if r.GLM_reading else "", "", "", ""])
    write_csv(os.path.join(D, "expert_2_review.csv"), rev,
              ["nr", "definiție", "soluție", "eticheta majoritară a modelelor", "etichete pe model (înșelare 0-2)",
               "analiza GLM", "analiza Muse", "acord (DA / NU / PARȚIAL)", "eticheta corectă (dacă NU)", "comentariu"])

    # ---- report for us ----------------------------------------------------------------------------
    full = w[w.n_labels == 3]
    L = ["# Taxonomy v2 pilot: 100 PolyCross clues, 3 LLM labellers", "",
         f"Labellers: DeepSeek-V4.1-Flash (minimal reasoning; {len(load('x', FALLBACK['DeepSeek']))} items relabelled "
         "with reasoning off), GLM-5.3, Muse-Spark. Items with all three labels: "
         f"{len(full)}/100. The sample over-represents v1 INDIRECT (30) and ties (15).", "",
         "**No human labels yet: every number here is agreement among LLMs.**", "",
         "## Distribution (% of items)", ""]
    dist = pd.DataFrame({n: w[f"{n}_cat"].value_counts(normalize=True).reindex(CATS).fillna(0) * 100 for n in MODELS})
    dist["Majority"] = w.majority.value_counts(normalize=True).reindex(CATS).fillna(0) * 100
    dist.loc["TIE"] = [0, 0, 0, (w.majority == "TIE").mean() * 100]
    L += [md(dist.round(1).reset_index().rename(columns={"index": "label"})), ""]
    cat_counts = np.array([[sum(getattr(r, f"{n}_cat") == c for n in MODELS) for c in CATS] for r in full.itertuples()])
    grp_counts = np.array([[sum(GROUP[getattr(r, f"{n}_cat")] == g for n in MODELS) for g in ("hidden", "plain", "form")]
                           for r in full.itertuples()])
    hid = np.c_[grp_counts[:, 0], 3 - grp_counts[:, 0]]
    L += ["## Agreement", "",
          f"Fleiss' kappa: 7 labels **{fleiss(cat_counts):.3f}**; 3 groups (hidden / plain / form) "
          f"**{fleiss(grp_counts):.3f}**; binary hidden meaning **{fleiss(hid):.3f}**. "
          "(v1 on the full sample, same three models: binary 0.388.)", ""]
    pairs = []
    names = list(MODELS)
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = list(full[f"{names[i]}_cat"]), list(full[f"{names[j]}_cat"])
            ga, gb = [GROUP[x] == "hidden" for x in a], [GROUP[x] == "hidden" for x in b]
            pairs.append({"pair": f"{names[i]} vs {names[j]}", "kappa_7": cohen(a, b), "kappa_hidden": cohen(ga, gb),
                          "raw_agree_7": np.mean([x == y for x, y in zip(a, b)])})
    L += [md(pd.DataFrame(pairs)), ""]
    L += ["## v1 majority -> v2 majority (counts)", "",
          md(pd.crosstab(w.v1, w.majority).reset_index().rename(columns={"v1": "v1 \\ v2"})), ""]
    hidden_v1 = w.v1.isin(["POLY_WORD", "POLY_PHRASE"])
    L += ["## Hidden-meaning share", "",
          f"v1 majority hidden (POLY_*): {hidden_v1.mean() * 100:.0f}% of the pilot; v2 majority group hidden: "
          f"{(w.majority_group == 'hidden').mean() * 100:.0f}%. Of the 30 v1-INDIRECT items, v2 majority: "
          + ", ".join(f"{k} {v}" for k, v in w[w.v1 == "INDIRECT"].majority.value_counts().items()) + ".", "",
          "LEXICAL labels with the pivot in the answer: "
          + ", ".join(f"{n} {int((w[f'{n}_cat'].eq('LEXICAL') & w[f'{n}_loc'].eq('answer')).sum())}" for n in MODELS)
          + ".", "",
          "Mean misdirection (0-2) by v2 majority: "
          + ", ".join(f"{k} {v:.2f}" for k, v in w.groupby("majority").mis_mean.mean().items()) + ".", ""]
    L += ["## Former INDIRECT items under v2", ""]
    for r in w[w.v1 == "INDIRECT"].itertuples():
        L.append(f"- *{r.clue}* → {r.answer}: **{r.majority}** "
                 f"({', '.join(str(getattr(r, n + '_cat')) for n in MODELS)}) — {r.GLM_reading[:180]}")
    open(os.path.join(D, "REPORT.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
