"""Part 2, Task A: classifier benchmark in the original (anatomical) feature space.

For each of the 52 ROIs and each classifier, LOSO accuracy (18 folds), mean and SEM.

Variants
  naive   sklearn defaults, no dimensionality reduction (baseline)
  fixed   PCA inside every fold (fit on the 17 training subjects only) to
          min(F, 237) components, which is lossless for 238 training samples, then:
            LDA  pooled covariance shrunk with Ledoit-Wolf (amount estimated from training data)
            QDA  each class covariance shrunk with Ledoit-Wolf (solver='eigen')
          Ledoit-Wolf is applied to the PCA scores without per-component standardisation.
          sklearn's shrinkage='auto' standardises first, which inflates the weak trailing
          components and left LDA at chance in small ROIs and QDA still singular (pilot on 5 ROIs).
          Nothing is tuned on the LOSO test folds.
          For KNN and linear SVM a full-rank PCA cannot change predictions (distances to
          training points shift by a constant; SVM weights lie in the data span), so they
          double as a correctness check.

Usage: python src/part2a_classifiers.py [--group half2] [--mode flatten] [--variant naive]
"""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_1samp
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from data_utils import RESULTS
from part1_data import CHANCE, SAMPLE_MODES, loso_evaluate, make_samples, segment_tensor
from roi_cache import load_cache

MAX_PCS = 237  # 17 subjects x 14 segments - 1: rank of the centred training data


def with_pca(n_features: int, clf, max_pcs: int = MAX_PCS):
    """Pipeline: in-fold PCA to min(F, max_pcs) components, then the classifier."""
    return make_pipeline(PCA(n_components=min(n_features, max_pcs)), clf)


# Each entry: (n_features, max_pcs) -> fresh estimator, called once per fold.
# max_pcs = n_train - 1: 237 here, 118 in the Part 2B split-half problems.
MODELS = {
    "naive": {
        "KNN1": lambda F, k=MAX_PCS: KNeighborsClassifier(n_neighbors=1),
        "KNN2": lambda F, k=MAX_PCS: KNeighborsClassifier(n_neighbors=2),
        "KNN3": lambda F, k=MAX_PCS: KNeighborsClassifier(n_neighbors=3),
        "SVM": lambda F, k=MAX_PCS: SVC(kernel="linear"),  # multi-class via One-vs-One
        "NB": lambda F, k=MAX_PCS: GaussianNB(),
        "LDA": lambda F, k=MAX_PCS: LinearDiscriminantAnalysis(),  # default solver='svd'
        "QDA": lambda F, k=MAX_PCS: QuadraticDiscriminantAnalysis(),  # default reg_param=0
    },
    "fixed": {
        "KNN1": lambda F, k=MAX_PCS: with_pca(F, KNeighborsClassifier(n_neighbors=1), k),
        "KNN2": lambda F, k=MAX_PCS: with_pca(F, KNeighborsClassifier(n_neighbors=2), k),
        "KNN3": lambda F, k=MAX_PCS: with_pca(F, KNeighborsClassifier(n_neighbors=3), k),
        "SVM": lambda F, k=MAX_PCS: with_pca(F, SVC(kernel="linear"), k),
        "NB": lambda F, k=MAX_PCS: with_pca(F, GaussianNB(), k),
        "LDA": lambda F, k=MAX_PCS: with_pca(F, LinearDiscriminantAnalysis(
            solver="lsqr", covariance_estimator=LedoitWolf()), k),
        "QDA": lambda F, k=MAX_PCS: with_pca(F, QuadraticDiscriminantAnalysis(
            solver="eigen", covariance_estimator=LedoitWolf()), k),
    },
}
# Best variant per model from Part 2A (used for the main 2B figures).
BEST_VARIANT = {"KNN1": "naive", "KNN2": "naive", "KNN3": "naive", "SVM": "naive",
                "NB": "naive", "LDA": "fixed", "QDA": "fixed"}


def run_one(label: str, roi_ts: np.ndarray, mode: str, variant: str) -> list[dict]:
    """LOSO results of every model of one variant on one ROI.
    Failed fits are recorded as NaN with the error message.
    """
    X, y = make_samples(segment_tensor(roi_ts), mode)
    rows = []
    for name, make_clf in MODELS[variant].items():
        error = ""
        # record warnings (e.g. collinear variables) per model
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                res = loso_evaluate(X, y, lambda: make_clf(X.shape[2]))
            except (np.linalg.LinAlgError, ValueError) as e:  # e.g. QDA with singular covariance
                error = str(e).split(".")[0][:120]
                res = {"acc": np.full(X.shape[0], np.nan), "mean": np.nan, "sem": np.nan}
        msgs = sorted({str(w.message).split("\n")[0][:80] for w in caught})
        # one-sided t-test of the 18 fold accuracies vs chance
        p = np.nan if error else ttest_1samp(res["acc"], CHANCE, alternative="greater").pvalue
        rows.append({"roi": label, "n_voxels": roi_ts.shape[2], "n_features": X.shape[2],
                     "model": name, "mean": res["mean"], "sem": res["sem"], "p_vs_chance": p,
                     "failed": bool(error), "error": error,
                     "n_warnings": len(caught), "warning": "; ".join(msgs),
                     **{f"fold_{i:02d}": a for i, a in enumerate(res["acc"])}})
    return rows


def plot_bars(df: pd.DataFrame, out, title: str):
    """Accuracy ± SEM over the 52 ROIs, one panel per model, with the chance line."""
    models = list(df["model"].unique())
    rois = list(dict.fromkeys(df["roi"]))
    fig, axes = plt.subplots(len(models), 1, figsize=(16, 2.6 * len(models)), sharex=True, sharey=True)
    for ax, m in zip(axes, models):
        d = df[df["model"] == m].set_index("roi").loc[rois]
        ax.bar(range(len(rois)), d["mean"] * 100, yerr=d["sem"] * 100, color="tab:blue",
               alpha=0.8, capsize=1.5, error_kw={"lw": 0.7})
        ax.axhline(CHANCE * 100, color="k", ls="--", lw=1)
        for i in np.flatnonzero(d["mean"].isna().values):
            ax.text(i, 2, "×", color="tab:red", ha="center", fontsize=9)
        ax.set_ylabel(f"{m}\nacc (%)")
    axes[-1].set_xticks(range(len(rois)), rois, rotation=90, fontsize=7)
    axes[0].set_title(f"{title} — LOSO accuracy ± SEM (18 folds); dashed = chance 7.14%; × = failed to fit")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_heatmap(df: pd.DataFrame, out, title: str):
    """ROI x model accuracy heatmap."""
    piv = df.pivot(index="roi", columns="model", values="mean").loc[list(dict.fromkeys(df["roi"]))]
    piv = piv[list(df["model"].unique())] * 100
    fig, ax = plt.subplots(figsize=(6, 13))
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis", vmin=0)
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=7)
    fig.colorbar(im, ax=ax, label="accuracy (%)", shrink=0.5)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    """Run the 2A benchmark over all ROIs and save results, figures and summaries."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="half2", choices=["half1", "half2"])
    ap.add_argument("--mode", default="flatten", choices=SAMPLE_MODES)
    ap.add_argument("--variant", default="naive", choices=list(MODELS))
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    out_dir = RESULTS / "part2a" / args.group / f"{args.mode}_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels, rois, _ = load_cache(args.group)
    # one job per ROI
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(l, r, args.mode, args.variant) for l, r in zip(labels, rois))
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(out_dir / "results.csv", index=False)

    title = f"{args.group} · {args.mode} · {args.variant}"
    plot_bars(df, out_dir / "accuracy_bars.png", title)
    plot_heatmap(df, out_dir / "accuracy_heatmap.png", title)

    summary = df.groupby("model", sort=False).agg(
        mean_acc=("mean", "mean"), max_acc=("mean", "max"),
        best_roi=("mean", lambda s: df.loc[s.idxmax(), "roi"] if s.notna().any() else "—"),
        rois_above_chance=("p_vs_chance", lambda p: int((p < 0.05).sum())),
        rois_failed=("failed", "sum"),
        rois_with_warnings=("n_warnings", lambda n: int((n > 0).sum())))
    summary.to_csv(out_dir / "summary_by_model.csv")
    # ROI ranking by mean over models (Part 3 seeds come from here)
    top = (df.pivot(index="roi", columns="model", values="mean")
             .assign(mean_over_models=lambda d: d.mean(axis=1))
             .sort_values("mean_over_models", ascending=False))
    top.to_csv(out_dir / "roi_ranking.csv")

    pd.set_option("display.width", 200)
    print("\nBy model:\n", summary.round(3).to_string())
    print("\nTop 10 ROIs (accuracy):\n", (top.head(10) * 100).round(1).to_string())
    for col, flag in (("error", df["failed"]), ("warning", df["n_warnings"] > 0)):
        msgs = df[flag].groupby("model")[col].first()
        if len(msgs):
            print(f"\n{col}s (first per model):\n", msgs.to_string())
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
