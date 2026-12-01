"""Extract all 52 ROI voxel time series once per group and cache them.

Each ROI keeps only voxels that are in-brain (mean > SIGNAL_THRESHOLD) and non-constant in
every subject, so V is identical across subjects (required for between-subject decoding).
Each voxel is z-scored over time within each subject.

Cache: results/cache/<group>_rois.npz
  roi_XX   (n_subjects, 280, V_XX) float32
  names    ROI names (not unique; use the index)
  subjects subject file stems

Usage: python src/roi_cache.py [--group half2]
"""
import argparse

import numpy as np

from data_utils import RESULTS, SIGNAL_THRESHOLD, load_rois, load_subject, subject_files, zscore


def cache_path(group: str):
    """Path of the cached ROI arrays for a group."""
    return RESULTS / "cache" / f"{group}_rois.npz"


def roi_label(idx: int, name: str) -> str:
    """Unique ROI label 'XX_name', since names alone repeat."""
    return f"{idx:02d}_{name}"


def build_cache(group: str):
    """Load each subject once and save every ROI's voxel time series.
    Keeps voxels valid in all subjects, z-scored over time.
    """
    rois = load_rois()
    files = subject_files(group)
    raw = [[] for _ in rois]  # raw[k][s] = (V_k_all, 280)
    for f in files:
        print(f"  loading {f.name}")
        data = load_subject(f)
        for k, (_, idx) in enumerate(rois):
            raw[k].append(data[idx].astype(np.float32))

    out = {"names": np.array([n for n, _ in rois]), "subjects": np.array([f.stem for f in files])}
    for k, (name, idx) in enumerate(rois):
        ts = np.stack(raw[k])  # (S, V_all, T)
        # in-brain and non-constant in every subject
        keep = np.all((ts.mean(axis=2) > SIGNAL_THRESHOLD) & (ts.std(axis=2) > 0), axis=0)
        if not keep.any():
            raise ValueError(f"ROI {roi_label(k, name)} has no voxels valid in all subjects")
        # z-score each voxel over time, store as (S, T, V)
        out[f"roi_{k:02d}"] = zscore(ts[:, keep, :], axis=2).transpose(0, 2, 1).astype(np.float32)
        print(f"  {roi_label(k, name):28s} {idx.size:4d} voxels -> {keep.sum():4d} kept")
    path = cache_path(group)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return path


def load_cache(group: str) -> tuple[list[str], list[np.ndarray], list[str]]:
    """Returns (ROI labels 'XX_name', list of (S, 280, V) arrays, subject names)."""
    path = cache_path(group)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python src/roi_cache.py --group {group}")
    z = np.load(path)
    names = list(z["names"])
    return ([roi_label(k, n) for k, n in enumerate(names)],
            [z[f"roi_{k:02d}"] for k in range(len(names))],
            list(z["subjects"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="half2", choices=["half1", "half2"])
    print(f"Saved {build_cache(ap.parse_args().group)}")
