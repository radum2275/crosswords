# LaTeX tables and figures for the ARR paper's clue-type audit and direct-clue control.
# Reads the outputs of crosswords.analysis.direct_control (run it first) and of the clue-type labelling.
#
#   PYTHONPATH=src python -m crosswords.analysis.paper_direct_control
#
# Writes docs/arr2027/tables/{dc_models,dc_did,dc_prior,dc_clue_types,dc_examples}.tex and copies the
# two figures to docs/arr2027/figures/dc_{ladder,did}.pdf. Prints the numbers quoted in the text.

import json
import os
import shutil

import numpy as np
import pandas as pd

from crosswords.analysis.direct_control import GENERATOR, LABELLERS, load_strata

AN = "data/direct_control/analysis"
PAPER = "docs/arr2027"
CONDS = ["LEN", "P1", "P2", "P3", "R1", "R2", "R3"]
COND_TEX = {"LEN": "Len", "P1": "P1", "P2": "P2", "P3": "P3", "R1": "R1", "R2": "R2", "R3": "R3"}
ORDER = ["DeepSeek-V4.1-Flash", "Muse-Spark", "GLM-5.3", "Nemotron-3-Ultra", "Granite-5.0-230B", "Ergo",
         "Inkling-2-Small"]
POOLED = "pooled (6 non-generator)"
CATS = ["POLY_WORD", "POLY_PHRASE", "DIRECT", "INDIRECT", "WORDPLAY", "FRAGMENT", "UNCLEAR"]
EXAMPLES = [  # (original clue, answer), hand-picked verified pairs; all three labellers agree on the stratum
    ("Are trei perechi de fete", "CUB"), ("Regele fiarelor din pădure", "GATER"),
    ("Nesuferita de la recepție", "OTITA"), ("Centru de colectare a plumbului", "TINTA"),
    ("Nota finală la corectarea lucrărilor", "ERATA"), ("Superioară față de palton", "STOFA"),
    ("A finaliza un atac nimicitor", "OMORI"), ("Ultimul produs scos din cramă", "OTET"),
    ("Ieșire nesportivă în văzul întregului stadion", "ELIMINARE"),
]


def f1(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}"


def write(name, body):
    path = os.path.join(PAPER, "tables", name)
    open(path, "w", encoding="utf-8").write(body.strip() + "\n")
    print("wrote", path)


def fleiss(matrix):
    """Fleiss' kappa from an items x categories count matrix (equal raters per item)."""
    m = np.asarray(matrix, float)
    n = m.sum(1)[0]
    p = m.sum(0) / m.sum()
    P = ((m * (m - 1)).sum(1)) / (n * (n - 1))
    return (P.mean() - (p ** 2).sum()) / (1 - (p ** 2).sum())


def models_table(acc, did, them):
    a = acc[acc.stratum == "all"].set_index(["model", "cond"])
    d = did[(did.subset == "main") & (did.cond == "LEN")].set_index("who")
    rows = []
    groups = [("\\textit{Labellers}", ORDER[:3]), ("\\textit{Independent}", ORDER[3:])]
    for title, ms in groups:
        rows.append(f"\\multicolumn{{11}}{{l}}{{{title}}} \\\\")
        for m in ms:
            cells = []
            for c in ("LEN", "P2", "R2"):
                cells += [f1(a.loc[(m, c), "acc_original"]), f1(a.loc[(m, c), "acc_direct"]), f1(them.loc[m, c])]
            r = d.loc[m]
            name = m + ("$^\\dagger$" if m == GENERATOR else "")
            rows.append(f"\\quad {name} & " + " & ".join(cells)
                        + f" & {r.did:.1f} [{r.lo:.1f}, {r.hi:.1f}] \\\\")
    pm = [m for m in ORDER if m != GENERATOR]
    cells = []
    for c in ("LEN", "P2", "R2"):
        cells += [f1(np.mean([a.loc[(m, c), "acc_original"] for m in pm])),
                  f1(np.mean([a.loc[(m, c), "acc_direct"] for m in pm])), f1(them.loc[pm, c].mean())]
    r = d.loc[POOLED]
    rows.append("\\midrule")
    rows.append("Mean of 6 (excl.\\ GLM) & " + " & ".join(cells) + f" & {r.did:.1f} [{r.lo:.1f}, {r.hi:.1f}] \\\\")
    body = r"""
\begin{tabular}{lrrrrrrrrrc}
\toprule
 & \multicolumn{3}{c}{Len} & \multicolumn{3}{c}{P2} & \multicolumn{3}{c}{R2} & DiD, Len \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-11}
Model & Orig. & Dir. & Them. & Orig. & Dir. & Them. & Orig. & Dir. & Them. & pp [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}"""
    write("dc_models.tex", body)


def did_table(did):
    d = did[did.who == POOLED].set_index(["subset", "cond"])
    rows = []
    for c in CONDS:
        m = d.loc[("main", c)]
        rows.append(f"{COND_TEX[c]} & {m.gap_hidden:.1f} & {m.gap_not_hidden:.1f} & \\textbf{{{m.did:.1f}}} & "
                    f"[{m.lo:.1f}, {m.hi:.1f}] & {d.loc[('verified', c)].did:.1f} & "
                    f"{d.loc[('votes3v0', c)].did:.1f} \\\\")
    body = r"""
\begin{tabular}{lrrrcrr}
\toprule
 & \multicolumn{2}{c}{Gain} & & & \multicolumn{2}{c}{Robustness} \\
\cmidrule(lr){2-3}\cmidrule(lr){6-7}
Hint & Hid. & Not & DiD & 95\% CI & Verif. & 3 vs 0 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}"""
    write("dc_did.tex", body)


def prior_table(strata):
    p = pd.read_csv("data/results/analysis/predictions.csv")
    p = p[p.dataset == "polycross"].copy()
    p["key"] = p.clue.str.strip() + "|" + p.answer.str.upper()
    p["stratum"] = p.key.map(lambda k: strata.get(k, {}).get("stratum"))
    p = p[p.stratum.isin(["hidden", "not_hidden"])]
    conds = [("v2", 0, "Len"), ("v3", 2, "Len + 2 prefix letters"), ("v3", 4, "Len + 4 prefix letters$^*$")]
    models = ["LLMic-v2-3B", "Granite-4.0-small", "Llama-3.3-70B", "gpt-oss-120B", "Claude Opus 4.8"]
    rows, out = [], {}
    for m in models:
        cells = []
        for v, k, _ in conds:
            s = p[(p.model == m) & (p.version == v) & (p.k == k)]
            if k == 4:
                s = s[s.length > k]  # informative hints only
            acc = s.groupby("stratum").correct.mean() * 100
            out[(m, v, k)] = acc
            cells += [f1(acc.get("hidden")), f1(acc.get("not_hidden"))]
        rows.append(f"{m} & " + " & ".join(cells) + " \\\\")
    n = p[(p.model == models[0]) & (p.version == "v2")].stratum.value_counts()
    body = r"""
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{2}{c}{Len} & \multicolumn{2}{c}{$k{=}2$} & \multicolumn{2}{c}{$k{=}4^*$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Model & Hid. & Not & Hid. & Not & Hid. & Not \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}"""
    write("dc_prior.tex", body)
    print("prior strata n:", n.to_dict())
    return out


def clue_types_table():
    w = pd.read_csv("data/clue_types/analysis/labels_wide.csv")
    labs = ["DeepSeek", "GLM", "Muse", "Nemotron"]
    dist = {lab: w[f"{lab}_cat"].value_counts(normalize=True) * 100 for lab in labs}
    cons = w.consensus.value_counts(normalize=True) * 100
    rows = []
    for c in CATS + ["TIE"]:
        name = "Tie" if c == "TIE" else "\\textsf{" + c.replace("_", "\\_") + "}"
        rows.append(name + " & " + " & ".join(f1(dist[lab].get(c, 0.0)) if c != "TIE" else "" for lab in labs)
                    + f" & {f1(cons.get(c, 0.0))} \\\\")
        if c == "POLY_PHRASE":
            rows.append("\\midrule")
    # agreement on the binary hidden-meaning question
    hidden = {lab: w[f"{lab}_cat"].isin(["POLY_WORD", "POLY_PHRASE"]).astype(int) for lab in labs}
    ok = w[[f"{lab}_cat" for lab in labs]].notna().all(1)
    k4 = fleiss(np.c_[sum(hidden[lab][ok] for lab in labs), 4 - sum(hidden[lab][ok] for lab in labs)])
    k3 = fleiss(np.c_[sum(hidden[lab][ok] for lab in labs[:3]), 3 - sum(hidden[lab][ok] for lab in labs[:3])])
    body = r"""
\begin{tabular}{lrrrrr}
\toprule
Label & DS & GLM & Muse & Nem. & Maj. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}"""
    write("dc_clue_types.tex", body)
    print(f"Fleiss kappa (binary hidden): 4 labellers {k4:.3f}, 3 labellers (no Nemotron) {k3:.3f}")


def examples_table(strata):
    d = {(r["orig_clue"].strip(), r["answer"].upper()): r
         for r in json.load(open("data/polycross_direct3000.json", encoding="utf-8"))}
    rows = []
    for clue, ans in EXAMPLES:
        r = d[(clue, ans)]
        s = strata[f"{clue}|{ans}"]
        tag = "hidden" if s["stratum"] == "hidden" else "not hidden"
        rows.append(f"\\textit{{{clue}}} & \\textsc{{{ans.lower()}}} & \\textit{{{r['clue']}}} & {s['votes']}/3 ({tag}) \\\\")
    body = r"""
\begin{tabular}{p{4.6cm}lp{5.2cm}l}
\toprule
Original clue & Answer & Direct clue (GLM-5.3) & Hidden-meaning votes \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}"""
    write("dc_examples.tex", body)


def main():
    acc = pd.read_csv(os.path.join(AN, "accuracy.csv"))
    did = pd.read_csv(os.path.join(AN, "did.csv"))
    them = pd.read_csv(os.path.join(AN, "themshort.csv"), index_col=0)
    strata = load_strata()
    models_table(acc, did, them)
    did_table(did)
    prior = prior_table(strata)
    clue_types_table()
    examples_table(strata)
    for f in ("ladder", "did"):
        shutil.copy(os.path.join(AN, "figures", f"{f}.pdf"), os.path.join(PAPER, "figures", f"dc_{f}.pdf"))
    # numbers quoted in the text
    pm = [m for m in ORDER if m != GENERATOR]
    a = acc[(acc.stratum == "all") & acc.model.isin(pm)].groupby("cond")[["acc_original", "acc_direct"]].mean()
    print("pooled all-items accuracy:\n", a.round(1).T)
    print("themshort pooled:", them.loc[pm].mean().round(1).to_dict())
    print("prior Claude v3k2:", prior[("Claude Opus 4.8", "v3", 2)].round(1).to_dict())
    pvr = pd.read_csv(os.path.join(AN, "prefix_vs_random.csv"))
    print(pvr.groupby("set").random_minus_prefix.agg(["min", "max"]).round(1))
    err = pd.read_csv(os.path.join(AN, "errors.csv"))
    print(err[err.cond == "LEN"].round(1).to_string(index=False))
    for g in ("labellers (DeepSeek, Muse)", "independent (other 4)"):
        x = did[(did.subset == "main") & (did.who == g)]
        print(g, x[["cond", "did", "lo", "hi"]].round(1).values.tolist())
    x = did[(did.subset == "len>=4") & (did.who == POOLED)]
    print("len>=4:", x[["cond", "did"]].round(1).values.tolist())
    print("labeller models:", sorted(LABELLERS))


if __name__ == "__main__":
    main()
