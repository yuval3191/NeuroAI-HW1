"""Part 2, Task B: hyperalignment (Haxby et al., 2011) and re-evaluation.

Per ROI, per LOSO fold (held-out subject s), per half-split h:
  align half  = TRs used only to estimate the transformations (no labels)
  decode half = the other 7 segments, classified in the common space (chance 1/7)
  h=0: align TRs 1-140, decode segments 8-14;  h=1: align TRs 141-280, decode segments 1-7.

Common model space (built from the 17 training subjects' align half only, T x V each):
  (i)   template = subject 1; align each next subject to it with orthogonal Procrustes
        (min ||XR - Y||, R'R = I, no scaling) and fold it into the template as a running mean
  (ii)  re-align every subject to that template
  (iii) final template = mean of the re-aligned matrices; each subject's final R = Procrustes
        to the final template.
  The held-out subject gets its R from its own align half against the final template.
Then the decode half of every subject is multiplied by its R and the Part 2A classifiers
(both variants) are trained on the 17 training subjects and tested on the held-out one.

Fair anatomical baseline: the identical split-half, 7-class problems with R = I.
Optional reduced common space (--ks): project the hyperaligned data onto the top-k right singular
vectors of the final template (computed from training subjects only), space "hyper_k<k>".
Fold accuracy = mean over the two half-splits.

Usage: python src/part2b_hyperalign.py [--group half2] [--mode flatten] [--ks 10,20,50]
                                       [--models best|all] [--rois A1_L,PREC_L]
"""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import orthogonal_procrustes
from scipy.stats import ttest_1samp, wilcoxon

from data_utils import RESULTS
from part1_data import SAMPLE_MODES, loso_splits, make_samples, segment_tensor
from part2a_classifiers import BEST_VARIANT, MODELS
from roi_cache import load_cache

HALF = 140  # TRs per story half
# align on one half, decode the other half's 7 segments
SPLITS = ({"align": slice(0, HALF), "segments": np.arange(7, 14)},
          {"align": slice(HALF, 2 * HALF), "segments": np.arange(0, 7)})
CHANCE7 = 1 / 7
SPACES = ("anatomical", "hyperaligned")  # plus "hyper_k<k>" when --ks is given


def procrustes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Orthogonal R (V x V) minimising ||x R - y||_F."""
    return orthogonal_procrustes(x, y)[0]


def build_template(aligns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """aligns: (n, T, V) align-half data of the training subjects -> (template, R (n, V, V))."""
    template = aligns[0].copy()
    for i in range(1, len(aligns)):  # (i) evolving template
        template = (template * i + aligns[i] @ procrustes(aligns[i], template)) / (i + 1)
    template = np.mean([x @ procrustes(x, template) for x in aligns], axis=0)  # (ii) + (iii)
    return template, np.stack([procrustes(x, template) for x in aligns])


def evaluate_roi(label: str, roi_ts: np.ndarray, mode: str, ks: tuple[int, ...] = (),
                 models_sel: str = "all") -> list[dict]:
    """Anatomical, hyperaligned and top-k LOSO accuracies for one ROI, both half-splits.
    Rotations use only the align half; the held-out subject never shapes the template.
    """
    roi_ts = roi_ts.astype(np.float64)
    n_subj, _, n_vox = roi_ts.shape
    models = [(v, m, f) for v in MODELS for m, f in MODELS[v].items()
              if models_sel == "all" or BEST_VARIANT[m] == v]
    spaces = list(SPACES) + [f"hyper_k{k}" for k in ks]
    acc = {(sp, v, m): np.full((n_subj, len(SPLITS)), np.nan) for sp in spaces for v, m, _ in models}
    errors = {}
    for test, train in loso_splits(n_subj):
        for h, split in enumerate(SPLITS):
            # template and rotations from the training subjects' align half only
            template, r_train = build_template(roi_ts[train][:, split["align"]])
            rot = np.empty((n_subj, n_vox, n_vox))
            rot[train] = r_train
            # held-out subject: rotation from its own align half
            rot[test] = procrustes(roi_ts[test, split["align"]], template)
            # map every subject (all TRs) into the common space
            aligned = roi_ts @ rot
            basis = np.linalg.svd(template, full_matrices=False)[2].T  # (V, rank) template PCs
            for space in spaces:
                # anatomical = R is the identity
                if space == "anatomical":
                    ts = roi_ts
                elif space == "hyperaligned":
                    ts = aligned
                else:
                    # top-k: project onto the first k template components
                    ts = aligned @ basis[:, :min(int(space[7:]), basis.shape[1])]
                X, y = make_samples(segment_tensor(ts), mode, split["segments"])
                n_train = len(train) * len(y)
                for variant, name, make_clf in models:
                    key = (space, variant, name)
                    # skip models that already failed in this space
                    if key in errors:
                        continue
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            clf = make_clf(X.shape[2], n_train - 1)
                            # train on 17 subjects' decode half, test on the held-out one
                            clf.fit(X[train].reshape(-1, X.shape[2]), np.tile(y, len(train)))
                            acc[key][test, h] = np.mean(clf.predict(X[test]) == y)
                    except (np.linalg.LinAlgError, ValueError) as e:
                        errors[key] = str(e).split(".")[0][:120]
    rows = []
    for (space, variant, name), a in acc.items():
        err = errors.get((space, variant, name), "")
        # fold accuracy = mean over the two half-splits
        fold = np.full(n_subj, np.nan) if err else a.mean(axis=1)
        rows.append({"roi": label, "n_voxels": n_vox, "space": space, "variant": variant, "model": name,
                     "mean": fold.mean(), "sem": fold.std(ddof=1) / np.sqrt(n_subj),
                     "split1_mean": np.nan if err else a[:, 0].mean(),
                     "split2_mean": np.nan if err else a[:, 1].mean(),
                     "p_vs_chance": np.nan if err else ttest_1samp(fold, CHANCE7, alternative="greater").pvalue,
                     "failed": bool(err), "error": err,
                     **{f"fold_{i:02d}": f for i, f in enumerate(fold)}})
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (variant, model, hyper space): hyper vs anatomical over ROIs."""
    rows = []
    for (variant, model), d in df.groupby(["variant", "model"], sort=False):
        piv = d.pivot_table(index="roi", columns="space", values="mean", dropna=False)
        for space in [c for c in piv.columns if c != "anatomical"]:
            # each hyper space vs the anatomical baseline
            rows.append(compare(piv["anatomical"], piv[space]) | {"variant": variant, "model": model,
                                                                  "space": space})
    cols = ["variant", "model", "space"]
    return pd.DataFrame(rows)[cols + [c for c in rows[0] if c not in cols]]


def compare(a: pd.Series, b: pd.Series) -> dict:
    """Hyperaligned vs anatomical over ROIs: means, gain, Wilcoxon test and best ROI."""
    ok = a.notna() & b.notna()
    diff = (b[ok] - a[ok]).values
    return {"anatomical_mean": a.mean(), "hyper_mean": b.mean(),
            "delta_mean": diff.mean() if ok.any() else np.nan,
            "rois_improved": int((diff > 0).sum()), "rois_compared": int(ok.sum()),
            "wilcoxon_p": wilcoxon(diff).pvalue if ok.sum() > 5 and np.any(diff != 0) else np.nan,
            "best_roi_hyper": b.idxmax() if b.notna().any() else "—", "best_acc_hyper": b.max(),
            "failed_anat": int(a.isna().sum()), "failed_hyper": int(b.isna().sum())}


def best_config(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the best 2A variant for each model."""
    return df[df["variant"] == df["model"].map(BEST_VARIANT)]


def plot_overview(df: pd.DataFrame, out, title: str):
    """Mean over ROIs and a per-ROI scatter, anatomical vs hyperaligned."""
    d = best_config(df[df["space"].isin(SPACES)])
    models = [m for m in BEST_VARIANT if m in set(d["model"])]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    for i, (space, color) in enumerate(zip(SPACES, ("tab:gray", "tab:green"))):
        g = d[d["space"] == space].groupby("model")["mean"]
        x = np.arange(len(models)) + (i - 0.5) * 0.4
        ax.bar(x, g.mean().reindex(models) * 100, 0.4, yerr=g.sem().reindex(models) * 100,
               capsize=3, color=color, label=space)
    ax.axhline(CHANCE7 * 100, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(models)), [f"{m}\n({BEST_VARIANT[m]})" for m in models], fontsize=8)
    ax.set(ylabel="mean accuracy over 52 ROIs (%) ± SEM across ROIs", title="Mean over ROIs (best variant per model)")
    ax.legend()

    ax = axes[1]
    piv = d.pivot_table(index=["model", "roi"], columns="space", values="mean")
    lim = [0, np.nanmax(piv.values) * 100 + 5]
    for m in models:
        if m in piv.index.get_level_values(0):
            p = piv.loc[m]
            ax.scatter(p["anatomical"] * 100, p["hyperaligned"] * 100, s=14, label=m)
    ax.plot(lim, lim, "k-", lw=0.5)
    ax.axhline(CHANCE7 * 100, color="gray", ls="--", lw=0.8)
    ax.axvline(CHANCE7 * 100, color="gray", ls="--", lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel="anatomical accuracy (%)", ylabel="hyperaligned accuracy (%)",
           title="Per ROI (above diagonal = hyperalignment helps)")
    ax.legend(fontsize=7, ncol=2)
    fig.suptitle(f"{title} — split-half, 7 classes, chance 14.29%")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_rois(df: pd.DataFrame, model: str, out, title: str):
    """Per-ROI accuracy ± SEM for one model, anatomical vs hyperaligned."""
    d = df[(df["model"] == model) & (df["variant"] == BEST_VARIANT[model]) & df["space"].isin(SPACES)]
    rois = list(dict.fromkeys(df["roi"]))
    fig, ax = plt.subplots(figsize=(16, 4.5))
    for i, (space, color) in enumerate(zip(SPACES, ("tab:gray", "tab:green"))):
        s = d[d["space"] == space].set_index("roi").loc[rois]
        ax.bar(np.arange(len(rois)) + (i - 0.5) * 0.4, s["mean"] * 100, 0.4, yerr=s["sem"] * 100,
               color=color, capsize=1.5, error_kw={"lw": 0.7}, label=space)
    ax.axhline(CHANCE7 * 100, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(rois)), rois, rotation=90, fontsize=7)
    ax.set(ylabel="accuracy (%)", title=f"{title} — {model} ({BEST_VARIANT[model]}) LOSO accuracy ± SEM; dashed = chance 14.29%")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_gain_heatmap(df: pd.DataFrame, out, title: str):
    """ROI x model heatmap of hyperaligned minus anatomical accuracy."""
    d = best_config(df[df["space"].isin(SPACES)])
    piv = d.pivot_table(index="roi", columns=["model", "space"], values="mean", dropna=False)
    gain = (piv.xs("hyperaligned", axis=1, level="space") - piv.xs("anatomical", axis=1, level="space")) * 100
    gain = gain.loc[list(dict.fromkeys(df["roi"]))][[m for m in BEST_VARIANT if m in gain.columns]]
    v = np.nanmax(np.abs(gain.values))
    fig, ax = plt.subplots(figsize=(6, 13))
    im = ax.imshow(gain.values, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
    ax.set_xticks(range(gain.shape[1]), gain.columns)
    ax.set_yticks(range(gain.shape[0]), gain.index, fontsize=7)
    fig.colorbar(im, ax=ax, label="hyperaligned − anatomical (points)", shrink=0.5)
    ax.set_title(f"{title}\ngain per ROI")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    """Run 2B over the selected ROIs and save results, summaries and figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="half2", choices=["half1", "half2"])
    ap.add_argument("--mode", default="flatten", choices=SAMPLE_MODES)
    ap.add_argument("--rois", default="", help="comma-separated label suffixes for a pilot run")
    ap.add_argument("--ks", default="", help="comma-separated k values for the reduced common space")
    ap.add_argument("--models", default="all", choices=["all", "best"],
                    help="all = both 2A variants of every model; best = best variant per model")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    ks = tuple(int(k) for k in args.ks.split(",") if k)
    labels, rois, _ = load_cache(args.group)
    pick = [i for i, l in enumerate(labels)
            if not args.rois or any(l.endswith(q) for q in args.rois.split(","))]
    out_dir = RESULTS / "part2b" / args.group / (args.mode + ("_pilot" if args.rois else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(evaluate_roi)(labels[i], rois[i], args.mode, ks, args.models) for i in pick)
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(out_dir / "results.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out_dir / "summary_by_model.csv", index=False)

    title = f"{args.group} · {args.mode}"
    plot_overview(df, out_dir / "overview.png", title)
    plot_rois(df, "LDA", out_dir / "rois_LDA.png", title)
    plot_rois(df, "SVM", out_dir / "rois_SVM.png", title)
    plot_gain_heatmap(df, out_dir / "gain_heatmap.png", title)

    pd.set_option("display.width", 220)
    print("\n", summary.round(3).to_string(index=False))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
