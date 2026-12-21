# Analysis of the direct-clue control experiment (Phase D of
# docs/arr2027/DIRECT_CONTROL_PLAN.md). No LLM calls.
#
#   PYTHONPATH=src python -m crosswords.analysis.direct_control
#
# Inputs:  data/direct_control/solve_<model>.jsonl     (crosswords.solve_cb)
#          data/polycross_direct3000.json              (crosswords.build_direct_dataset)
#          data/clue_types/analysis/labels_wide.csv    (hidden-meaning votes)
# Outputs: data/direct_control/analysis/{accuracy,did,prefix_vs_random,themshort,errors}.csv,
#          REPORT.md and figures/{ladder,did}.{pdf,png}
#
# Strata use the 3 labellers (DeepSeek, GLM, Muse): hidden = >=2 of 3 say POLY_*,
# not hidden = <=1, excluding pairs whose 3-model majority is WORDPLAY/FRAGMENT/
# UNCLEAR ("other", reported separately). CIs are a puzzle-clustered bootstrap
# (resampling the source puzzles), shared across models so pooled estimates are
# consistent. Pooled = mean of per-model estimates over the non-generator models.

import collections
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

SOLVE_GLOB = "data/direct_control/solve_cb-*.jsonl"
DIRECT = "data/polycross_direct3000.json"
LABELS = "data/clue_types/analysis/labels_wide.csv"
OUT = "data/direct_control/analysis"
B = 2000
SEED = 11
CONDS = ["LEN", "P1", "P2", "P3", "R1", "R2", "R3"]
GENERATOR = "GLM-5.3"
NAMES = {
    "cb-deepseek-v4.1-flash-noreason": "DeepSeek-V4.1-Flash", "cb-glm-5.3": "GLM-5.3", "cb-muse-spark": "Muse-Spark",
    "cb-nemotron-3-ultra": "Nemotron-3-Ultra", "cb-granite-5.0-230b": "Granite-5.0-230B", "cb-ergo": "Ergo",
    "cb-inkling-2-small": "Inkling-2-Small",
}
LABELLERS = {"DeepSeek-V4.1-Flash", "GLM-5.3", "Muse-Spark"}
POLY = {"POLY_WORD", "POLY_PHRASE"}
BLUE, ORANGE = "#257de0", "#f47230"   # validated default categorical slots 1-2 (light surface)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def md(df, index=False):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    f = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.1f}" if isinstance(v, float) else str(v))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)])


def edit1(a, b):
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def load_strata():
    w = pd.read_csv(LABELS)
    cols = ["DeepSeek_cat", "GLM_cat", "Muse_cat"]
    rows = {}
    for r in w.itertuples(index=False):
        cats = [getattr(r, c) for c in cols]
        votes = sum(c in POLY for c in cats)
        maj = collections.Counter(c for c in cats if isinstance(c, str)).most_common(1)
        maj = maj[0][0] if maj and maj[0][1] >= 2 else None
        if maj in ("WORDPLAY", "FRAGMENT", "UNCLEAR"):
            stratum = "other"
        else:
            stratum = "hidden" if votes >= 2 else "not_hidden"
        rows[f"{r.clue.strip()}|{r.answer.upper()}"] = {"votes": votes, "stratum": stratum, "puzzle": r.filePath}
    return rows


def load_solves():
    recs = []
    for f in sorted(glob.glob(SOLVE_GLOB)):
        m = re.search(r"(cb-[^/]+)\.jsonl$", f).group(1)
        if m not in NAMES:
            continue
        last = {}
        for r in map(json.loads, open(f, encoding="utf-8")):
            k = (r["set"], r["item_key"], r["cond"])
            if r["status"] == "OK" or k not in last or last[k]["status"] != "OK":
                last[k] = r
        for r in last.values():
            r["model"] = NAMES[m]
            recs.append(r)
    df = pd.DataFrame(recs)
    df["correct"] = df["correct"].fillna(False).astype(bool)
    return df


def error_type(r):
    if r["status"] != "OK" or not str(r["prediction"]).strip():
        return "no answer"
    if r.get("correct"):
        return "correct"
    if r.get("len_ok") is False:
        return "wrong length"
    if r["cond"] != "LEN" and r.get("mask_ok") is False:
        return "letters not kept"
    word = re.sub(r"[^A-Z]", "", r["item_key"].split("|")[-1])
    pred = re.sub(r"[^A-Z]", "", str(r["prediction"]).upper())
    if len(word) - int(r.get("k_eff") or 0) >= 2 and edit1(pred, word):
        return "one letter off"
    return "other word, fits hint"


class Boot:
    """Puzzle-clustered bootstrap weights, shared by all estimates."""

    def __init__(self, puzzles):
        self.idx = {p: i for i, p in enumerate(sorted(set(puzzles)))}
        rng = np.random.default_rng(SEED)
        P = len(self.idx)
        self.W = rng.multinomial(P, np.full(P, 1 / P), size=B).astype(np.float32)  # B x P

    def weights(self, puzzles):
        return self.W[:, [self.idx[p] for p in puzzles]]  # B x N


def ci(x):
    return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)


@np.errstate(invalid="ignore", divide="ignore")
def main():
    global SOLVE_GLOB, DIRECT, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--solve_glob", default=SOLVE_GLOB)
    ap.add_argument("--direct", default=DIRECT)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    SOLVE_GLOB, DIRECT, OUT = a.solve_glob, a.direct, a.out
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    strata = load_strata()
    direct = {f"{r['orig_clue'].strip()}|{r['answer'].upper()}": r for r in json.load(open(DIRECT, encoding="utf-8"))}
    df = load_solves()
    df["error"] = df.apply(error_type, axis=1)
    poly = df[df.set.isin(["original", "direct"])].copy()
    poly["stratum"] = poly.item_key.map(lambda k: strata.get(k, {}).get("stratum", "other"))
    poly["votes"] = poly.item_key.map(lambda k: strata.get(k, {}).get("votes"))
    poly["puzzle"] = poly.item_key.map(lambda k: strata.get(k, {}).get("puzzle", ""))
    poly["verified"] = poly.item_key.map(lambda k: bool(direct.get(k, {}).get("verified")))
    poly["length"] = poly.item_key.map(lambda k: len(re.sub(r"[^A-Z]", "", k.split("|")[-1])))

    # Paired table: one row per (model, cond, item) with both clue sets.
    wide = poly.pivot_table(index=["model", "cond", "item_key"], columns="set", values="correct",
                            aggfunc="first").dropna().reset_index()
    meta = poly.drop_duplicates("item_key").set_index("item_key")[["stratum", "votes", "puzzle", "verified", "length"]]
    wide = wide.join(meta, on="item_key")
    wide["original"] = wide["original"].astype(float)
    wide["direct"] = wide["direct"].astype(float)
    boot = Boot(meta.puzzle)
    models = [m for m in NAMES.values() if m in set(wide.model)]
    pooled_models = [m for m in models if m != GENERATOR]

    # --- per model x cond: accuracy, gaps, DiD with bootstrap replicates ----------------
    reps = {}  # (model, cond, subset) -> dict of bootstrap arrays
    rows = []

    def estimate(sub, model, cond, label):
        Wt = boot.weights(sub.puzzle)
        out = {}
        for s in ("hidden", "not_hidden", "other", "all"):
            m = np.ones(len(sub), bool) if s == "all" else (sub.stratum == s).values
            if m.sum() == 0:
                continue
            w = Wt[:, m]
            o, d = sub.original.values[m], sub.direct.values[m]
            n = w.sum(1)
            out[s] = {"orig": 100 * (w @ o) / n, "direct": 100 * (w @ d) / n,
                      "orig_hat": 100 * o.mean(), "direct_hat": 100 * d.mean(), "n": int(m.sum()),
                      "b": int(((o == 0) & (d == 1)).sum()), "c": int(((o == 1) & (d == 0)).sum())}
            out[s]["gap"] = out[s]["direct"] - out[s]["orig"]
            out[s]["gap_hat"] = out[s]["direct_hat"] - out[s]["orig_hat"]
        if "hidden" in out and "not_hidden" in out:
            out["did"] = out["hidden"]["gap"] - out["not_hidden"]["gap"]
            out["did_hat"] = out["hidden"]["gap_hat"] - out["not_hidden"]["gap_hat"]
        reps[(model, cond, label)] = out
        return out

    for label, filt in [("main", lambda x: x), ("verified", lambda x: x[x.verified]),
                        ("votes3v0", lambda x: x[x.votes.isin([0, 3]) & (x.stratum != "other")]),
                        ("len>=4", lambda x: x[x.length >= 4])]:
        for (model, cond), sub in wide.groupby(["model", "cond"]):
            sub = filt(sub)
            if len(sub) < 50:
                continue
            out = estimate(sub, model, cond, label)
            if label != "main":
                continue
            for s in ("hidden", "not_hidden", "other", "all"):
                if s not in out:
                    continue
                e = out[s]
                p = binomtest(e["b"], e["b"] + e["c"]).pvalue if e["b"] + e["c"] else np.nan
                lo, hi = ci(e["gap"])
                rows.append({"model": model, "cond": cond, "stratum": s, "n": e["n"],
                             "acc_original": e["orig_hat"], "acc_direct": e["direct_hat"],
                             "gap": e["gap_hat"], "gap_lo": lo, "gap_hi": hi, "mcnemar_p": p})
    acc = pd.DataFrame(rows)
    acc.to_csv(os.path.join(OUT, "accuracy.csv"), index=False)

    # --- DiD: per model and pooled groups ---------------------------------------------------
    did_rows = []
    POOLED = "pooled (6 non-generator)"
    groups = {POOLED: pooled_models,
              "labellers (DeepSeek, Muse)": [m for m in pooled_models if m in LABELLERS],
              "independent (other 4)": [m for m in pooled_models if m not in LABELLERS]}
    for label in ("main", "verified", "votes3v0", "len>=4"):
        for cond in CONDS:
            for model in models:
                r = reps.get((model, cond, label))
                if r and "did" in r:
                    lo, hi = ci(r["did"])
                    did_rows.append({"subset": label, "cond": cond, "who": model, "did": r["did_hat"],
                                     "lo": lo, "hi": hi,
                                     "gap_hidden": r["hidden"]["gap_hat"], "gap_not_hidden": r["not_hidden"]["gap_hat"]})
            for g, ms in groups.items():
                rs = [reps[(m, cond, label)] for m in ms if (m, cond, label) in reps and "did" in reps[(m, cond, label)]]
                if len(rs) != len(ms) or not rs:
                    continue
                d = np.mean([r["did"] for r in rs], axis=0)
                lo, hi = ci(d)
                did_rows.append({"subset": label, "cond": cond, "who": g,
                                 "did": float(np.mean([r["did_hat"] for r in rs])), "lo": lo, "hi": hi,
                                 "gap_hidden": float(np.mean([r["hidden"]["gap_hat"] for r in rs])),
                                 "gap_not_hidden": float(np.mean([r["not_hidden"]["gap_hat"] for r in rs]))})
    did = pd.DataFrame(did_rows)
    did.to_csv(os.path.join(OUT, "did.csv"), index=False)

    # --- pooled accuracy ladder (for the figure and the report) -----------------------------
    lad = []
    for cond in CONDS:
        for s in ("hidden", "not_hidden", "other"):
            rs = [reps[(m, cond, "main")][s] for m in pooled_models
                  if (m, cond, "main") in reps and s in reps[(m, cond, "main")]]
            if len(rs) != len(pooled_models):
                continue
            for setname in ("orig", "direct"):
                arr = np.mean([r[setname] for r in rs], axis=0)
                lo, hi = ci(arr)
                lad.append({"cond": cond, "stratum": s, "set": "Original" if setname == "orig" else "Direct",
                            "acc": float(np.mean([r[setname + "_hat"] for r in rs])), "lo": lo, "hi": hi})
    ladder = pd.DataFrame(lad)
    ladder.to_csv(os.path.join(OUT, "ladder_pooled.csv"), index=False)

    # --- prefix vs random at the same k -------------------------------------------------------
    pvr = []
    for setname in ("original", "direct"):
        for s in ("hidden", "not_hidden"):
            for k in (1, 2, 3):
                vals = []
                for m in pooled_models:
                    a = poly[(poly.model == m) & (poly.set == setname) & (poly.stratum == s)]
                    pa = a[a.cond == f"P{k}"].set_index("item_key").correct
                    ra = a[a.cond == f"R{k}"].set_index("item_key").correct
                    both = pa.index.intersection(ra.index)
                    if len(both):
                        vals.append((100 * pa[both].mean(), 100 * ra[both].mean(), len(both)))
                if len(vals) == len(pooled_models):
                    p, r_, n = np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals]), vals[0][2]
                    pvr.append({"set": setname, "stratum": s, "k": k, "prefix": p, "random": r_,
                                "random_minus_prefix": r_ - p, "n_items": n})
    pvr = pd.DataFrame(pvr)
    pvr.to_csv(os.path.join(OUT, "prefix_vs_random.csv"), index=False)

    # --- ThemCross-short reference and error categories ---------------------------------------
    them = df[df.set == "themshort"]
    them_tab = (them.groupby(["model", "cond"]).correct.mean().mul(100).unstack().reindex(columns=CONDS))
    them_tab.to_csv(os.path.join(OUT, "themshort.csv"))
    err = (poly[poly.model.isin(pooled_models) & (poly.stratum != "other")]
           .groupby(["set", "stratum", "cond"]).error.value_counts(normalize=True).mul(100).unstack().fillna(0))
    err.to_csv(os.path.join(OUT, "errors.csv"))

    # --- figures ------------------------------------------------------------------------------
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    if not ladder.empty:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
        xs = {"LEN": 0, "1": 1, "2": 2, "3": 3}
        for ax, s, title in zip(axes, ("hidden", "not_hidden"), ("Hidden meaning (≥2/3 labellers)", "No hidden meaning (≤1/3)")):
            for setname, color in (("Original", BLUE), ("Direct", ORANGE)):
                for kind, ls in (("P", "-"), ("R", "--")):
                    pts = [("LEN", 0)] + [(f"{kind}{k}", k) for k in (1, 2, 3)]
                    sub = ladder[(ladder.stratum == s) & (ladder.set == setname)].set_index("cond")
                    pts = [(c, x) for c, x in pts if c in sub.index]
                    xv = [x for _, x in pts]
                    yv = [sub.loc[c, "acc"] for c, _ in pts]
                    ax.fill_between(xv, [sub.loc[c, "lo"] for c, _ in pts], [sub.loc[c, "hi"] for c, _ in pts],
                                    color=color, alpha=0.12, linewidth=0)
                    ax.plot(xv, yv, ls, color=color, linewidth=2, marker="o", markersize=4,
                            markeredgecolor="white", markeredgewidth=1,
                            label=f"{setname}, {'prefix' if kind == 'P' else 'random letters'}")
                    if kind == "P":
                        ax.annotate(setname, (xv[-1], yv[-1]), xytext=(6, 0), textcoords="offset points",
                                    va="center", fontsize=8, color=INK)
            ax.set_xticks(range(4), ["length", "+1", "+2", "+3"])
            ax.set_xlabel("hint: answer length, then revealed letters")
            ax.set_title(title, fontsize=9, color=INK)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_xlim(-0.2, 3.8)
        axes[0].set_ylabel("accuracy (%)")
        axes[0].set_ylim(0, 100)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, frameon=False, fontsize=7.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT, "figures", f"ladder.{ext}"), dpi=200)
        plt.close(fig)

    dm = did[(did.subset == "main") & did.cond.isin(["LEN", "P2", "R2"])]
    if not dm.empty:
        order = models + list(groups)
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.2), sharey=True, sharex=True)
        for ax, cond in zip(axes, ["LEN", "P2", "R2"]):
            sub = dm[dm.cond == cond].set_index("who").reindex(order).dropna(subset=["did"])
            y = np.arange(len(sub))[::-1]
            pooled = sub.index.isin(list(groups))
            ax.errorbar(sub.did, y, xerr=[sub.did - sub.lo, sub.hi - sub.did], fmt="none", ecolor=INK2, elinewidth=1)
            ax.scatter(sub.did[~pooled], y[~pooled], s=22, color=BLUE, zorder=3)
            ax.scatter(sub.did[pooled], y[pooled], s=34, color=INK, marker="D", zorder=3)
            ax.axvline(0, color=INK2, linewidth=0.8)
            ax.set_yticks(y, [w + " (generator)" if w == GENERATOR else w for w in sub.index], fontsize=7)
            ax.axhline(y[pooled].max() + 0.5, color=GRID, linewidth=1)
            ax.set_title({"LEN": "length only", "P2": "+2 letters, prefix", "R2": "+2 letters, random"}[cond], fontsize=9)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[1].set_xlabel("DiD (pp): direct-clue gain on hidden-meaning items minus gain on the rest")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT, "figures", f"did.{ext}"), dpi=200)
        plt.close(fig)

    # --- report -----------------------------------------------------------------------------------
    nd = json.load(open(DIRECT, encoding="utf-8"))
    nver = sum(r.get("verified", False) for r in nd)
    nmiss = sum(r.get("direct_missing", False) for r in nd)
    L = ["# Direct-clue control: results", "",
         f"Solvers: {', '.join(models)}. GLM-5.3 generated the direct clues; it is excluded from pooled estimates.",
         f"Direct clues: {len(nd)} rows, {nver} verified by both verifiers, {len(nd) - nver - nmiss} unverified, "
         f"{nmiss} missing (no valid clue).",
         "Strata (3 labellers): " + ", ".join(f"{k}={v}" for k, v in meta.stratum.value_counts().items()) + ".",
         "CIs: 95% puzzle-clustered bootstrap (B=2000).", "",
         "## Pooled accuracy (%), 6 non-generator models", "",
         md(ladder.pivot_table(index=["stratum", "set"], columns="cond", values="acc").reindex(columns=CONDS).round(1),
            index=True), "",
         "## Difference-in-differences (pp), main analysis", "",
         md(did[(did.subset == "main") & did.who.isin(list(groups))][["cond", "who", "gap_hidden", "gap_not_hidden",
                                                                        "did", "lo", "hi"]].round(1)), "",
         "## DiD per model (pp)", "",
         md(did[(did.subset == "main") & ~did.who.isin(list(groups))].pivot_table(
             index="who", columns="cond", values="did").reindex(columns=CONDS).round(1), index=True), "",
         "## Robustness: pooled DiD (pp) under other definitions", "",
         md(did[(did.who == POOLED)].pivot_table(
             index="subset", columns="cond", values="did").reindex(columns=CONDS).round(1), index=True), "",
         "## Prefix vs random letters (pooled accuracy, %)", "", md(pvr.round(1)), "",
         "## ThemCross-short (282 human-written direct clues), accuracy (%)", "", md(them_tab.round(1), index=True), "",
         "## Error categories, pooled (% of items)", "", md(err.round(1), index=True), ""]
    open(os.path.join(OUT, "REPORT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
