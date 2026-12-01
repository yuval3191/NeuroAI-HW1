"""Task 0: stimulus-brain alignment in primary auditory cortex (A1).

Pipeline
  1. A1 BOLD: mean of z-scored A1 voxels (A1_L + A1_R) per subject, z-scored; group mean.
  2. Audio envelope: |hilbert(x)| -> low-pass -> mean per 1.5 s TR bin -> crop to 280 TRs.
  3. Lagged Pearson correlation, lags -10..+10 TRs (positive lag = BOLD follows audio).
  4. Null: 1000 circular-shift and 1000 phase-randomized envelopes; statistic = max r over lags.
  5. Repeat with the envelope convolved with a canonical (SPM double-gamma) HRF.

Usage: python src/task0_a1_alignment.py [--group half2] [--audio-offset 9]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import next_fast_len
from scipy.stats import gamma

from data_utils import (AUDIO_FILE, N_TR, RESULTS, TR, load_rois, load_subject,
                        roi_timecourse, subject_files, zscore)

LAGS = np.arange(-10, 11)
N_SURROGATES = 1000
A1_NAMES = ("A1_L", "A1_R")
ENV_RATE = 100  # Hz, intermediate envelope rate before TR binning
LOWPASS_HZ = 1 / (2 * TR)  # Nyquist of the fMRI sampling (0.33 Hz)


# ---------- 1. A1 BOLD ----------
def a1_timecourses(group: str, out_dir) -> tuple[list[str], np.ndarray]:
    """Bilateral A1 time course per subject (S, 280), cached to disk.
    Returns subject names and time courses.
    """
    cache = out_dir / f"a1_timecourses_{group}.npz"
    # reuse cached time courses if present
    if cache.exists():
        z = np.load(cache)
        return list(z["names"]), z["ts"]
    rois = load_rois()
    # A1_L + A1_R voxels
    idx = np.unique(np.concatenate([i for n, i in rois if n in A1_NAMES]))
    names, ts = [], []
    for f in subject_files(group):
        print(f"  loading {f.name}")
        names.append(f.stem)
        ts.append(roi_timecourse(load_subject(f), idx))
    ts = np.array(ts)
    np.savez(cache, names=names, ts=ts)
    return names, ts


# ---------- 2. Audio envelope ----------
def audio_envelope_tr() -> np.ndarray:
    """Envelope at one value per TR, for the whole audio file (~292 TRs)."""
    fs, x = wavfile.read(AUDIO_FILE)
    # stereo -> mono
    x = x.astype(float).mean(axis=1) if x.ndim == 2 else x.astype(float)
    # amplitude envelope (padded FFT length for speed)
    env = np.abs(hilbert(x, N=next_fast_len(len(x)))[: len(x)])
    step = fs // ENV_RATE
    # average down to ENV_RATE Hz
    env = env[: len(env) // step * step].reshape(-1, step).mean(axis=1)
    # zero-phase low-pass at the fMRI Nyquist
    b, a = butter(4, LOWPASS_HZ / (ENV_RATE / 2))
    env = filtfilt(b, a, env)
    # mean per 1.5 s TR bin
    per_tr = int(TR * ENV_RATE)
    return env[: len(env) // per_tr * per_tr].reshape(-1, per_tr).mean(axis=1)


def crop_envelope(env_full: np.ndarray, offset: int) -> np.ndarray:
    """Drop `offset` TRs from the audio start, keep 280 TRs and z-score."""
    if offset + N_TR > len(env_full):
        raise ValueError(f"offset {offset} too large for envelope of {len(env_full)} TRs")
    return zscore(env_full[offset: offset + N_TR])


def canonical_hrf(tr: float = TR, length_s: float = 32) -> np.ndarray:
    """SPM-style double-gamma HRF sampled at the TR, normalised to sum 1."""
    t = np.arange(0, length_s, tr)
    # peak ~5 s, undershoot ~15 s
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6
    return h / h.sum()


def convolve_hrf(env: np.ndarray) -> np.ndarray:
    """Envelope convolved with the canonical HRF (causal), z-scored."""
    return zscore(np.convolve(env, canonical_hrf())[: len(env)])


# ---------- 3. Lagged correlation ----------
def lagged_corr(x: np.ndarray, y: np.ndarray, lags=LAGS) -> np.ndarray:
    """Pearson r between x[t] and y[t+lag] on the overlapping samples.
    x: (..., T) stimulus series, y: (T,) BOLD; returns (..., n_lags).
    """
    T = x.shape[-1]
    out = []
    for lag in lags:
        # overlapping parts of x and of y shifted by lag
        xs = x[..., max(0, -lag): T - max(0, lag)]
        ys = y[max(0, lag): T - max(0, -lag)]
        xz, yz = zscore(xs), zscore(ys)
        out.append((xz * yz).mean(axis=-1))
    return np.stack(out, axis=-1)


def peak(r: np.ndarray) -> tuple[int, float]:
    """Lag and r of the maximum correlation."""
    i = int(np.argmax(r))
    return int(LAGS[i]), float(r[i])


# ---------- 4. Null distributions ----------
def circular_shift_surrogates(env, min_shift=len(LAGS)):
    """Every circular shift beyond the lag window (exact test, ~240 shifts).
    Random draws of 1000 would only repeat these.
    """
    return np.stack([np.roll(env, s) for s in range(min_shift, len(env) - min_shift + 1)])


def phase_randomized_surrogates(env, rng, n=N_SURROGATES):
    """Surrogates with the envelope's amplitude spectrum and random phases."""
    f = np.fft.rfft(env)
    phases = rng.uniform(0, 2 * np.pi, size=(n, len(f)))
    # keep the DC term (and Nyquist below) real
    phases[:, 0] = 0
    if len(env) % 2 == 0:
        phases[:, -1] = 0
    return np.fft.irfft(np.abs(f) * np.exp(1j * phases), n=len(env))


def p_value(observed: float, null: np.ndarray) -> float:
    """One-sided permutation p-value with the +1 correction."""
    return (np.sum(null >= observed) + 1) / (len(null) + 1)


# ---------- 5. Analysis + figures ----------
def analyse(env, ts_subj, ts_group, rng, label):
    """Lagged correlations, peaks and null p-values for one envelope, group and per subject.
    Returns (summary, per-subject table, r_group, r_subj, nulls).
    """
    phase_surr = phase_randomized_surrogates(env, rng)
    # null statistic = max r over lags, corrects for the lag search
    nulls = {
        "circular": lagged_corr(circular_shift_surrogates(env), ts_group).max(axis=1),
        "phase": lagged_corr(phase_surr, ts_group).max(axis=1),
    }
    r_group = lagged_corr(env, ts_group)
    r_subj = np.stack([lagged_corr(env, s) for s in ts_subj])
    rows = [peak(r) for r in r_subj]
    p_subj = [p_value(rmax, lagged_corr(phase_surr, s).max(axis=1))
              for (_, rmax), s in zip(rows, ts_subj)]
    lag_g, r_g = peak(r_group)
    summary = {
        "envelope": label, "group_peak_lag_TR": lag_g, "group_peak_lag_s": lag_g * TR,
        "group_peak_r": r_g,
        "p_circular": p_value(r_g, nulls["circular"]), "n_circular": len(nulls["circular"]),
        "p_phase": p_value(r_g, nulls["phase"]),
        "null95_phase": np.percentile(nulls["phase"], 95),
    }
    per_subj = pd.DataFrame(rows, columns=["peak_lag_TR", "peak_r"]).assign(p_phase=p_subj)
    return summary, per_subj, r_group, r_subj, nulls


def plot_xcorr(ax, r_group, r_subj, null95, title):
    """Per-subject and group cross-correlation with the null 95% line."""
    for r in r_subj:
        ax.plot(LAGS, r, color="tab:blue", alpha=0.25, lw=0.8)
    ax.plot(LAGS, r_group, color="tab:blue", lw=2.5, label="group mean A1")
    ax.axhline(null95, color="gray", ls="--", lw=1, label="null 95% (max over lags)")
    lag, r = peak(r_group)
    ax.plot(lag, r, "o", color="tab:orange", ms=9, zorder=5)
    ax.annotate(f"peak {lag:+d} TR ({lag * TR:+.1f} s)\nr = {r:.2f}", (lag, r),
                xytext=(10, -30), textcoords="offset points")
    ax.axvline(0, color="k", lw=0.5)
    ax.set(xlabel="lag (TR); positive = BOLD follows audio", ylabel="Pearson r", title=title)
    ax.legend(loc="lower left", fontsize=8)


def make_figures(out_dir, env, env_hrf, ts_group, res_raw, res_hrf):
    """Save the cross-correlation, time-course and null-distribution figures."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    plot_xcorr(axes[0], res_raw[2], res_raw[3], res_raw[0]["null95_phase"], "Raw envelope")
    plot_xcorr(axes[1], res_hrf[2], res_hrf[3], res_hrf[0]["null95_phase"], "HRF-convolved envelope")
    fig.tight_layout()
    fig.savefig(out_dir / "xcorr.png", dpi=150)

    lag = res_raw[0]["group_peak_lag_TR"]
    t = np.arange(N_TR) * TR
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(t, env, color="tab:orange", lw=1.2, label="audio envelope")
    ax.plot(t, env_hrf, color="tab:red", lw=1.2, ls="--", label="envelope * HRF")
    ax.plot(t, ts_group, color="tab:blue", lw=1.2, label="group A1 BOLD")
    ax.set(xlabel="time (s)", ylabel="z", title=f"A1 vs. audio (raw-envelope peak lag {lag:+d} TR)")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(out_dir / "timecourses.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for ax, (name, null) in zip(axes, res_raw[4].items()):
        ax.hist(null, bins=40, color="gray", alpha=0.7)
        ax.axvline(res_raw[0]["group_peak_r"], color="tab:orange", lw=2.5, label="observed")
        ax.set(xlabel="max r over lags", title=f"{name} null ({len(null)} surrogates)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "null.png", dpi=150)
    plt.close("all")


def offset_scan(env_full, ts_group) -> pd.DataFrame:
    """Peak lag and r for every possible audio crop offset."""
    rows = []
    for off in range(len(env_full) - N_TR + 1):
        lag, r = peak(lagged_corr(crop_envelope(env_full, off), ts_group))
        rows.append((off, lag, r))
    return pd.DataFrame(rows, columns=["audio_offset_TR", "peak_lag_TR", "peak_r"])


def main():
    """Run Task 0 end to end and save the CSVs and figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="half2", choices=["half1", "half2"])
    ap.add_argument("--audio-offset", type=int, default=9,
                    help="TRs dropped from the start of the audio (Tutorial 2 uses 9)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = RESULTS / "task0" / args.group
    out_dir.mkdir(parents=True, exist_ok=True)

    print("A1 time courses...")
    names, ts_subj = a1_timecourses(args.group, out_dir)
    # group A1 = mean over subjects
    ts_group = zscore(ts_subj.mean(axis=0))
    print("Audio envelope...")
    env_full = audio_envelope_tr()
    print(f"  audio = {len(env_full)} TRs, BOLD = {N_TR} TRs, offset = {args.audio_offset}")
    env = crop_envelope(env_full, args.audio_offset)
    env_hrf = convolve_hrf(env)

    res_raw = analyse(env, ts_subj, ts_group, rng, "raw")
    res_hrf = analyse(env_hrf, ts_subj, ts_group, rng, "hrf")
    summary = pd.DataFrame([res_raw[0], res_hrf[0]])
    per_subj = pd.concat({"raw": res_raw[1].set_index(pd.Index(names, name="subject")),
                          "hrf": res_hrf[1].set_index(pd.Index(names, name="subject"))}, axis=1)
    summary.to_csv(out_dir / "summary.csv", index=False)
    per_subj.to_csv(out_dir / "per_subject.csv")
    offset_scan(env_full, ts_group).to_csv(out_dir / "offset_scan.csv", index=False)
    make_figures(out_dir, env, env_hrf, ts_group, res_raw, res_hrf)

    pd.set_option("display.width", 160)
    print("\nGroup:\n", summary.round(4).to_string(index=False))
    print("\nPer subject:\n", per_subj.round(3).to_string())
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
