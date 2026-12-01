# NeuroAI Homework 1: Brain State Decoding and FC / ISFC

Code for Homework 1 of NeuroAI (course 2700759, Fall 2026): decoding story segments from fMRI, hyperalignment, and FC vs ISFC maps.
Dataset: 18 subjects listening to the 7-minute "Pieman" story (TR = 1.5 s, 280 TRs).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download the course data and place it in `data/` like this:

```
data/
├── story_selected_reg_wm_csf_hsd_last_half2/   18 subject .mat files (variable data_crop); avg/ is not used
├── Story_Original_MRI.wav                      story audio (Task 0 only)
├── MNI152_T1_3mm_brain.nii                     3 mm MNI template
└── group2_all_52rois.voi                       52 ROIs
```

All analyses use the subject group in `..._half2`, the group that the course's example subject and helper scripts point to.
Every script takes `--group half1|half2` (default `half2`).

## Running

Run from the repository root, in this order. Run times are approximate, on a laptop.

| Step | Command | What it does | Time |
|---|---|---|---|
| Task 0 | `.venv/bin/python src/task0_a1_alignment.py` | A1 BOLD vs audio envelope: lagged correlation, null tests, HRF version | ~1 min |
| Part 1 | `.venv/bin/python src/roi_cache.py` | Extracts the 52 ROI time series once; all later steps read this cache | ~1 min |
| Part 1 check | `.venv/bin/python src/part1_data.py` | Optional: tensor layout and LOSO sanity check (1-NN on A1_L) | seconds |
| Part 2A | `.venv/bin/python src/part2a_classifiers.py --mode flatten --variant naive` | Benchmark of all classifiers over 52 ROIs | ~30 s |
| | `... --mode flatten --variant fixed` | Same with in-fold PCA and Ledoit-Wolf LDA/QDA | ~30 s |
| | `... --mode mean --variant naive` and `... --mode mean --variant fixed` | Comparison with time-averaged samples | ~30 s each |
| | `.venv/bin/python src/part2a_compare.py flatten_naive flatten_fixed` | Comparison figure and table for any runs | seconds |
| Part 2B | `OMP_NUM_THREADS=1 .venv/bin/python src/part2b_hyperalign.py --mode flatten --ks 10,20,50,100` | Hyperalignment vs anatomical baseline, plus top-k common space | tens of minutes |
| | `... --mode mean --ks 10,20,50,100` | Same with time-averaged samples | tens of minutes |
| Part 3 | `.venv/bin/python src/part3_connectivity.py` | FC and ISFC maps for the top 3 ROIs + PREC_L | ~1–2 min |

Part 3 reads the ROI ranking written by the Part 2A `flatten fixed` run, so run that first.
`OMP_NUM_THREADS=1` stops numpy from competing with the ROI-level parallelism in Part 2B.

## Outputs

Everything is written to `results/<part>/<group>/`:

| Folder | Main files |
|---|---|
| `results/task0/half2/` | `xcorr.png`, `timecourses.png`, `null.png`, `summary.csv`, `per_subject.csv`, `offset_scan.csv` |
| `results/part2a/half2/<mode>_<variant>/` | `accuracy_bars.png` (52 ROIs ± SEM, chance line), `accuracy_heatmap.png`, `results.csv` (per-fold accuracies), `summary_by_model.csv`, `roi_ranking.csv` |
| `results/part2b/half2/<mode>/` | `overview.png`, `rois_LDA.png`, `rois_SVM.png`, `gain_heatmap.png`, `results.csv`, `summary_by_model.csv` |
| `results/part3/half2/` | `maps_<seed>.png` (FC top, ISFC bottom), `roi_profiles.png`, `summary.csv`, `roi_profile.csv`, `nifti/{FC,ISFC}_<seed>.nii.gz` |
| `results/cache/` | Intermediate arrays (`*.npz`), rebuilt by the scripts |

## Code

| File | Contents |
|---|---|
| `src/data_utils.py` | Paths, constants, subject and ROI loaders, z-score, ROI time course |
| `src/task0_a1_alignment.py` | Task 0: stimulus–brain alignment in A1 |
| `src/roi_cache.py` | Extracts and caches the voxel time series of the 52 ROIs |
| `src/part1_data.py` | Part 1: 14 segments × 20 TRs, group tensor, sample definitions, LOSO |
| `src/part2a_classifiers.py` | Part 2A: KNN (k = 1, 2, 3), linear SVM, Gaussian NB, LDA, QDA over 52 ROIs |
| `src/part2a_compare.py` | Part 2A: comparison of benchmark variants |
| `src/part2b_hyperalign.py` | Part 2B: Procrustes hyperalignment with split-half, LOSO and an anatomical baseline |
| `src/part3_connectivity.py` | Part 3: whole-brain FC and ISFC maps with a whole-brain FWE threshold |

Each script starts with a short description of its method.

## Key choices

- **Classes:** 14 non-overlapping segments of 20 TRs (30 s). Chance is 1/14 = 7.14% in Part 2A and 1/7 = 14.29% in the split-half problems of Part 2B.
- **Samples:** main analysis uses each 20 × V segment flattened into one vector (`--mode flatten`); `--mode mean` averages the 20 TRs.
- **LOSO:** train on 17 subjects, test on the held-out subject, 18 folds. Accuracy is the mean over folds, ± SEM.
- **No leakage:** any PCA or scaling is fit inside each fold on training subjects only. In Part 2B the rotations are estimated on one half of the story and the other half is decoded, then the halves are swapped.
- **Voxels:** only voxels in-brain (mean signal > 6000) and non-constant in all subjects are used, each z-scored over time.
- **Task 0 audio offset:** the first 9 TRs of the audio are dropped (`--audio-offset 9`, as in the course tutorial).
- **Randomness:** null surrogates and the shuffle control use fixed random seeds, so results are reproducible.
