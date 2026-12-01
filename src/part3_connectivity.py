"""Part 3: whole-brain FC vs ISFC maps for the top decoding ROIs.

Seeds: the top 3 ROIs of Part 2A (LDA, flatten, fixed: the best single model; ties broken by the mean
over models), plus 38_PREC_L as a fourth, higher-order comparison seed (rank 1 with mean samples).

Per subject i (same steps as the course helper isfc_p2m_nifti.m):
  seed_i  = mean of the z-scored in-brain seed voxels, z-scored again (voxels with mean > 6000)
  FC_i    = Pearson r between seed_i and every voxel of subject i            (within=1)
  ISFC_i  = Pearson r between seed_i and every voxel of the mean of the other 17 subjects (within=0)
Group map = mean over the 18 subjects (as nanmean in the helper). Voxels must be in-brain and
non-constant in all 18 subjects. The leave-one-out means are computed here from the subject files,
not taken from avg/ (whose pairing with subjects is not documented).

Check (done once): these leave-one-out means equal the course's avg/*.mat files exactly (r = 1.000
for all 18 subjects; A0..A9, B0..B7 pair with the subject files in alphabetical order).

Significance: each subject's seed is phase-randomised independently (1000 surrogates, keeping its
power spectrum), the group map is recomputed and its maximum |r| over voxels is recorded. The 95th
percentile of that maximum is a family-wise (whole-brain) p < .05 threshold, computed separately
for FC and ISFC.

Usage: python src/part3_connectivity.py [--group half2] [--n-null 1000]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import plotting

from data_utils import (RESULTS, SIGNAL_THRESHOLD, TEMPLATE, VOL_SHAPE, load_rois, load_subject,
                        roi_timecourse, subject_files, zscore)
from roi_cache import roi_label

EXTRA_SEED = "38_PREC_L"  # higher-order (DMN) comparison seed
N_TOP = 3


def select_seeds(group: str) -> list[str]:
    """Top 3 ROIs by LDA (ties broken by the mean over models) plus the PREC_L comparison seed."""
    ranking = pd.read_csv(RESULTS / "part2a" / group / "flatten_fixed" / "roi_ranking.csv")
    top = ranking.sort_values(["LDA", "mean_over_models"], ascending=False)["roi"].head(N_TOP).tolist()
    return top + ([EXTRA_SEED] if EXTRA_SEED not in top else [])


def load_group(group: str, seed_labels: list[str]):
    """Returns z-scored brain voxels Z (S, T, Vb), seeds (S, n_seeds, T), mask (V,), subject names."""
    rois = {roi_label(k, n): idx for k, (n, idx) in enumerate(load_rois())}
    files = subject_files(group)
    datas = [load_subject(f) for f in files]
    # voxels in-brain and non-constant in all subjects
    mask = np.all([(d.mean(1) > SIGNAL_THRESHOLD) & (d.std(1) > 0) for d in datas], axis=0)
    seeds = np.stack([[roi_timecourse(d, rois[s]) for s in seed_labels] for d in datas])
    Z = np.stack([zscore(d[mask], axis=1).T.astype(np.float32) for d in datas])
    return Z, seeds.astype(np.float32), mask, [f.stem for f in files]


def leave_one_out_means(Z: np.ndarray) -> np.ndarray:
    """(S, T, V) -> z-scored mean of the other S-1 subjects for every subject."""
    total = Z.sum(axis=0)
    # subtract each subject from the total to get the others' mean
    return np.stack([zscore((total - z) / (len(Z) - 1), axis=0).astype(np.float32) for z in Z])


def corr_maps(targets: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """targets (S, T, V) z-scored, seeds (S, T, n) z-scored -> per-subject r (S, n, V)."""
    # mean product of z-scores = Pearson r
    return np.einsum("stv,stn->snv", targets, seeds) / targets.shape[1]


def phase_randomize(x: np.ndarray, rng, n: int) -> np.ndarray:
    """x (T,) -> (T, n) surrogates with the same amplitude spectrum, z-scored."""
    f = np.fft.rfft(x)
    phases = rng.uniform(0, 2 * np.pi, (n, len(f)))
    # keep the DC term (and Nyquist below) real
    phases[:, 0] = 0
    if len(x) % 2 == 0:
        phases[:, -1] = 0
    sur = np.fft.irfft(np.abs(f) * np.exp(1j * phases), n=len(x), axis=1)
    return zscore(sur, axis=1).T.astype(np.float32)


def null_threshold(targets: np.ndarray, seeds: np.ndarray, rng, n_null: int, batch: int = 100) -> np.ndarray:
    """Max-|r| (whole-brain FWE) 95th percentile per seed for the group-mean map."""
    S, T, _ = targets.shape
    thr = []
    for k in range(seeds.shape[1]):
        maxima = []
        for b in range(0, n_null, batch):
            nb = min(batch, n_null - b)
            # group map for a batch of surrogate seeds
            group = sum(targets[s].T @ phase_randomize(seeds[s, k], rng, nb) for s in range(S)) / (S * T)
            # FWE statistic: max |r| over voxels
            maxima.append(np.abs(group).max(axis=0))
        thr.append(np.percentile(np.concatenate(maxima), 95))
    return np.array(thr)


def to_volume(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Brain-voxel values -> 61x73x61 volume (Fortran order, zeros outside the mask)."""
    flat = np.zeros(mask.size, dtype=np.float32)
    flat[mask] = values
    return flat.reshape(VOL_SHAPE, order="F")


def roi_profile(maps: dict, mask: np.ndarray) -> pd.DataFrame:
    """Mean r of each map inside each of the 52 ROIs (brain voxels only)."""
    pos = np.full(mask.size, -1)
    pos[mask] = np.arange(mask.sum())
    rows = []
    for k, (name, idx) in enumerate(load_rois()):
        inside = pos[idx][pos[idx] >= 0]
        rows.append({"roi": roi_label(k, name), **{key: m[inside].mean() for key, m in maps.items()}})
    return pd.DataFrame(rows)


def seed_centroid(seed: str, affine) -> tuple:
    """Seed ROI centre in MNI mm, used for the orthogonal view."""
    idx = next(i for k, (n, i) in enumerate(load_rois()) if roi_label(k, n) == seed)
    ijk = np.array(np.unravel_index(idx, VOL_SHAPE, order="F"))
    return tuple(nib.affines.apply_affine(affine, ijk.mean(axis=1)))


AXIAL_CUTS = (-24, -12, 0, 12, 24, 36, 48, 60)


def plot_seed(seed: str, vols: dict, thr: dict, affine, out):
    """Rows: FC, ISFC. Left: orthogonal view at the seed centroid; right: 8 axial slices."""
    bg = nib.load(TEMPLATE)
    center = seed_centroid(seed, affine)
    fig = plt.figure(figsize=(18, 7))
    for row, kind in enumerate(("FC", "ISFC")):
        img = nib.Nifti1Image(vols[kind], affine)
        # colour scale: 99.9th percentile, at least just above the threshold
        vmax = max(float(np.percentile(np.abs(vols[kind][vols[kind] != 0]), 99.9)), thr[kind] * 1.01)
        y0 = 0.52 - row * 0.5
        kw = dict(bg_img=bg, threshold=thr[kind], vmax=vmax, cmap="cold_hot", figure=fig, black_bg=False)
        plotting.plot_stat_map(img, display_mode="ortho", cut_coords=center, axes=fig.add_axes([0, y0, 0.34, 0.44]),
                               colorbar=False, title=f"{kind} · seed {seed}", **kw)
        plotting.plot_stat_map(img, display_mode="z", cut_coords=AXIAL_CUTS, axes=fig.add_axes([0.35, y0, 0.65, 0.44]),
                               colorbar=True, title=f"|r| > {thr[kind]:.3f} (whole-brain FWE p<.05)", **kw)
    fig.savefig(out, dpi=110)
    plt.close(fig)


# first matching pattern wins; "." catches the rest
ROI_GROUPS = (("auditory (A1/AUB)", r"A1|AUB", "tab:blue"),
              ("language (STG/STS/TPJ/MTG/TP)", r"STG|STS|TPJ|MTG|miTG|TP_", "tab:green"),
              ("DMN posterior (PREC/IPL/PG)", r"PREC|IPL|PG", "tab:red"),
              ("frontal / other", r".", "tab:gray"))


def roi_group(label: str) -> tuple[str, str]:
    """Functional group name and colour for an ROI label."""
    import re
    return next((g, c) for g, pat, c in ROI_GROUPS if re.search(pat, label))


def plot_roi_profiles(profile: pd.DataFrame, seeds: list[str], out):
    """Per seed: mean FC vs mean ISFC inside each of the 52 target ROIs."""
    fig, axes = plt.subplots(1, len(seeds), figsize=(5 * len(seeds), 4.8), sharex=True, sharey=True)
    groups = profile["roi"].map(roi_group)
    for ax, seed in zip(axes, seeds):
        for (g, c) in dict.fromkeys(groups):
            m = groups == (g, c)
            other = m & (profile["roi"] != seed)
            ax.scatter(profile.loc[other, f"FC_{seed}"], profile.loc[other, f"ISFC_{seed}"], s=18, color=c, label=g)
        me = profile["roi"] == seed
        ax.scatter(profile.loc[me, f"FC_{seed}"], profile.loc[me, f"ISFC_{seed}"], s=80, marker="*", color="k", label="seed itself")
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set(title=f"seed {seed}", xlabel="FC: mean r in target ROI")
    axes[0].set_ylabel("ISFC: mean r in target ROI")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Connectivity of each seed with the 52 ROIs (group mean r)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    """Compute FC and ISFC maps, FWE thresholds, NIfTIs, figures and summaries for each seed."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="half2", choices=["half1", "half2"])
    ap.add_argument("--n-null", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = RESULTS / "part3" / args.group
    (out_dir / "nifti").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    seed_labels = select_seeds(args.group)
    print("Seeds:", seed_labels)
    Z, seeds, mask, _ = load_group(args.group, seed_labels)
    print(f"{Z.shape[0]} subjects, {Z.shape[2]} brain voxels valid in all subjects")
    seeds_t = seeds.transpose(0, 2, 1)  # (S, T, n)
    loo = leave_one_out_means(Z)

    # FC uses the subject's own data, ISFC the mean of the others
    targets = {"FC": Z, "ISFC": loo}
    group_maps, thresholds, summary = {}, {}, []
    for kind, tgt in targets.items():
        per_subject = corr_maps(tgt, seeds_t)          # (S, n, Vb)
        group_maps[kind] = per_subject.mean(axis=0)    # (n, Vb)
        thresholds[kind] = null_threshold(tgt, seeds, rng, args.n_null)

    affine = nib.load(TEMPLATE).affine
    maps_for_profile = {}
    for k, seed in enumerate(seed_labels):
        vols = {kind: to_volume(group_maps[kind][k], mask) for kind in targets}
        thr = {kind: thresholds[kind][k] for kind in targets}
        for kind in targets:
            nib.save(nib.Nifti1Image(vols[kind], affine), out_dir / "nifti" / f"{kind}_{seed}.nii.gz")
            maps_for_profile[f"{kind}_{seed}"] = group_maps[kind][k]
        plot_seed(seed, vols, thr, affine, out_dir / f"maps_{seed}.png")
        fc, isfc = group_maps["FC"][k], group_maps["ISFC"][k]
        summary.append({"seed": seed,
                        "fc_threshold": thr["FC"], "isfc_threshold": thr["ISFC"],
                        "fc_pct_brain_sig": 100 * np.mean(np.abs(fc) > thr["FC"]),
                        "isfc_pct_brain_sig": 100 * np.mean(np.abs(isfc) > thr["ISFC"]),
                        "fc_median_abs_r": np.median(np.abs(fc)), "isfc_median_abs_r": np.median(np.abs(isfc)),
                        "fc_max_r": fc.max(), "isfc_max_r": isfc.max(),
                        "fc_isfc_spatial_r": np.corrcoef(fc, isfc)[0, 1]})
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "summary.csv", index=False)
    profile = roi_profile(maps_for_profile, mask)
    profile.to_csv(out_dir / "roi_profile.csv", index=False)
    plot_roi_profiles(profile, seed_labels, out_dir / "roi_profiles.png")
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string(index=False))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
