"""Compare Part 2A benchmark variants (e.g. flatten_naive vs flatten_fixed).

Usage: python src/part2a_compare.py flatten_naive flatten_fixed [--group half2]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from data_utils import RESULTS
from part1_data import CHANCE


def load(group: str, run: str) -> pd.DataFrame:
    """Per-ROI results of one 2A run, tagged with its name."""
    return pd.read_csv(RESULTS / "part2a" / group / run / "results.csv").assign(run=run)


def summary_table(df: pd.DataFrame, runs: list[str]) -> pd.DataFrame:
    """Per model: mean accuracy and failures per run, and last-vs-first gain with a Wilcoxon test."""
    piv = df.pivot_table(index=["model", "roi"], columns="run", values="mean")[runs]
    rows = []
    for model, d in piv.groupby(level="model", sort=False):
        row = {"model": model}
        for r in runs:
            row[f"{r}_mean"] = d[r].mean()
            row[f"{r}_failed"] = int(d[r].isna().sum())
        a, b = d[runs[0]], d[runs[-1]]
        # compare only ROIs where both runs fitted
        ok = a.notna() & b.notna()
        row["delta_mean"] = (b[ok] - a[ok]).mean() if ok.any() else np.nan
        row["rois_improved"] = int((b[ok] > a[ok]).sum())
        diff = (b[ok] - a[ok]).values
        row["wilcoxon_p"] = wilcoxon(diff).pvalue if ok.sum() > 5 and np.any(diff != 0) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, runs: list[str], out):
    """Mean over ROIs per run, and a per-ROI scatter of the first vs last run."""
    models = list(df["model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    w = 0.8 / len(runs)
    for i, r in enumerate(runs):
        d = df[df["run"] == r].groupby("model", sort=False)["mean"]
        m, s = d.mean().reindex(models), d.sem().reindex(models)
        x = np.arange(len(models)) + (i - (len(runs) - 1) / 2) * w
        ax.bar(x, m * 100, w, yerr=s * 100, capsize=3, label=r)
        for xi, (mi, n_fail) in enumerate(zip(m, d.apply(lambda v: v.isna().sum()).reindex(models))):
            # mark models that failed in every ROI
            if n_fail == d.size().reindex(models).iloc[xi]:
                ax.text(x[xi], 1.5, "failed", rotation=90, ha="center", fontsize=8, color="tab:red")
    ax.axhline(CHANCE * 100, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(models)), models)
    ax.set(ylabel="mean accuracy over 52 ROIs (%) ± SEM across ROIs", title="Mean over ROIs")
    ax.legend()

    ax = axes[1]
    piv = df.pivot_table(index=["model", "roi"], columns="run", values="mean")
    lim = [0, np.nanmax(piv.values) * 100 + 5]
    for model in models:
        d = piv.loc[model]
        # failed fits are drawn at x = 0
        a = d[runs[0]].fillna(0) * 100
        ax.scatter(a, d[runs[-1]] * 100, s=14, label=model + (" (x=0: failed)" if d[runs[0]].isna().all() else ""))
    ax.plot(lim, lim, "k-", lw=0.5)
    ax.axhline(CHANCE * 100, color="gray", ls="--", lw=0.8)
    ax.axvline(CHANCE * 100, color="gray", ls="--", lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel=f"{runs[0]} accuracy (%)", ylabel=f"{runs[-1]} accuracy (%)",
           title="Per ROI (above diagonal = improved)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main():
    """Compare 2A runs and save a table and a figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--group", default="half2")
    args = ap.parse_args()
    df = pd.concat([load(args.group, r) for r in args.runs])
    name = "compare_" + "_vs_".join(args.runs)
    out_dir = RESULTS / "part2a" / args.group
    table = summary_table(df, args.runs)
    table.to_csv(out_dir / f"{name}.csv", index=False)
    plot(df, args.runs, out_dir / f"{name}.png")
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(f"\nSaved {out_dir / name}.png/.csv")


if __name__ == "__main__":
    main()
