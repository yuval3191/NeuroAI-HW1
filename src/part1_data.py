"""Part 1: data architecture for segment decoding.

  1. Temporal segmentation: 280 TRs -> 14 non-overlapping segments x 20 TRs (classes 0..13).
  2. Matrix reshape: per subject 280 x V -> 14 x 20 x V.
  3. Group tensor: 14 x 20 x V x 18 (assignment layout). Internally we keep
     subjects first, (18, 14, 20, V), which is what LOSO indexes.
  4. LOSO: train on 17 subjects x all segments, test on the held-out subject; 18 folds.

Sample definitions (what one 20 x V segment becomes for the classifier):
  "flatten" (main)       one vector of length 20*V   (literal "20 x V test sample")
  "mean"    (comparison) mean over the 20 TRs -> V   (standard MVPA pattern)

Usage (pipeline sanity check only, not the Part 2 benchmark):
  python src/part1_data.py [--group half2]
"""
import argparse
from typing import Callable

import numpy as np

N_SEGMENTS = 14  # classes
SEG_LEN = 20  # TRs per segment (30 s)
CHANCE = 1 / N_SEGMENTS
SAMPLE_MODES = ("flatten", "mean")


# ---------- 1-3. Segmentation and tensors ----------
def segment_tensor(roi_ts: np.ndarray) -> np.ndarray:
    """(S, 280, V) -> (S, 14, 20, V)."""
    s, t, v = roi_ts.shape
    if t != N_SEGMENTS * SEG_LEN:
        raise ValueError(f"expected {N_SEGMENTS * SEG_LEN} TRs, got {t}")
    return roi_ts.reshape(s, N_SEGMENTS, SEG_LEN, v)


def to_assignment_layout(tensor: np.ndarray) -> np.ndarray:
    """(S, 14, 20, V) -> (14, 20, V, S), the 4-D layout described in the assignment."""
    return tensor.transpose(1, 2, 3, 0)


def make_samples(tensor: np.ndarray, mode: str = "flatten",
                 segments: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(S, 14, 20, V) -> X (S, n_seg, F), y (n_seg,).
    `segments` selects a subset (split-half in 2B); labels keep the original indices.
    """
    if segments is None:
        segments = np.arange(tensor.shape[1])
    blocks = tensor[:, segments]
    if mode == "flatten":
        # one 20*V vector per segment
        X = blocks.reshape(blocks.shape[0], blocks.shape[1], -1)
    elif mode == "mean":
        # average over the 20 TRs
        X = blocks.mean(axis=2)
    else:
        raise ValueError(f"mode must be one of {SAMPLE_MODES}")
    return X, np.asarray(segments)


# ---------- 4. LOSO ----------
def loso_splits(n_subjects: int):
    """Yields (test_subject, train_subjects)."""
    for test in range(n_subjects):
        yield test, np.array([s for s in range(n_subjects) if s != test])


def loso_evaluate(X: np.ndarray, y: np.ndarray, make_clf: Callable) -> dict:
    """LOSO accuracy with a fresh estimator per fold: X (S, n_seg, F), y (n_seg,).
    Scaling or PCA must sit inside the estimator so it is fit on training subjects only.
    """
    n_subj, n_seg, _ = X.shape
    acc = np.empty(n_subj)
    pred = np.empty((n_subj, n_seg), dtype=y.dtype)
    for test, train in loso_splits(n_subj):
        clf = make_clf()
        # train on all segments of the 17 training subjects
        clf.fit(X[train].reshape(-1, X.shape[-1]), np.tile(y, len(train)))
        # predict each segment of the held-out subject
        pred[test] = clf.predict(X[test])
        acc[test] = np.mean(pred[test] == y)
    return {"acc": acc, "mean": acc.mean(), "sem": acc.std(ddof=1) / np.sqrt(n_subj), "pred": pred}


# ---------- Sanity check ----------
def sanity_check(group: str, roi_query: str = "A1_L"):
    """Pipeline check on one ROI with 1-NN plus a shuffled-segment control.
    Not part of the Part 2 benchmark.
    """
    from sklearn.neighbors import KNeighborsClassifier

    from roi_cache import load_cache

    labels, rois, subjects = load_cache(group)
    k = next(i for i, l in enumerate(labels) if l.endswith(roi_query))
    tensor = segment_tensor(rois[k])
    print(f"ROI {labels[k]}: cache {rois[k].shape} -> tensor {tensor.shape} "
          f"-> assignment layout {to_assignment_layout(tensor).shape}")

    # TRs must map to the right segment and row
    seg0_tr1 = rois[k][0, 0]
    assert np.array_equal(tensor[0, 0, 0], seg0_tr1), "TR 1 must map to segment 1, row 1"
    assert np.array_equal(tensor[0, 13, 19], rois[k][0, 279]), "TR 280 must map to segment 14, row 20"
    # every fold must hold out exactly one subject
    for test, train in loso_splits(len(subjects)):
        assert test not in train and len(train) == len(subjects) - 1

    rng = np.random.default_rng(0)
    for mode in SAMPLE_MODES:
        X, y = make_samples(tensor, mode)
        res = loso_evaluate(X, y, lambda: KNeighborsClassifier(1))
        # control: shuffle segments per subject, breaking cross-subject correspondence
        X_shuf = np.stack([x[rng.permutation(len(y))] for x in X])
        shuffled = loso_evaluate(X_shuf, y, lambda: KNeighborsClassifier(1))
        print(f"  {mode:8s} X={X.shape}  1-NN LOSO acc = {res['mean']:.3f} ± {res['sem']:.3f} (SEM)"
              f" | shuffled labels = {shuffled['mean']:.3f} | chance = {CHANCE:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="half2", choices=["half1", "half2"])
    sanity_check(ap.parse_args().group)
