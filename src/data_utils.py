"""Shared loaders for the Pieman fMRI dataset (Homework 1)."""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TEMPLATE = DATA / "MNI152_T1_3mm_brain.nii"
VOI_FILE = DATA / "group2_all_52rois.voi"
AUDIO_FILE = DATA / "Story_Original_MRI.wav"

TR = 1.5  # seconds per volume
N_TR = 280  # volumes per subject
VOL_SHAPE = (61, 73, 61)  # 3 mm MNI grid
SIGNAL_THRESHOLD = 6000  # mean raw signal below this = out-of-brain voxel (course convention)


def group_dir(group: str) -> Path:
    """Folder that holds one subject group's .mat files."""
    return DATA / f"story_selected_reg_wm_csf_hsd_last_{group}"


def subject_files(group: str) -> list[Path]:
    """Sorted subject .mat files of a group. Raises if the folder is empty."""
    files = sorted(group_dir(group).glob("*.mat"))
    if not files:
        raise FileNotFoundError(f"No subject files in {group_dir(group)}")
    return files


def load_subject(path: Path) -> np.ndarray:
    """Return data_crop as (voxels=271633, time=280) float32."""
    data = loadmat(path, variable_names=["data_crop"])["data_crop"]
    if data.shape != (np.prod(VOL_SHAPE), N_TR):
        raise ValueError(f"{path.name}: unexpected shape {data.shape}")
    return data


def read_voi(path: Path = VOI_FILE) -> list[tuple[str, np.ndarray]]:
    """Parse the BrainVoyager .voi file into [(name, (n, 3) MNI mm coords)].
    Names repeat, so the list index identifies an ROI.
    """
    lines = [l.strip() for l in path.read_text(errors="replace").splitlines() if l.strip()]
    rois, i = [], 0
    while i < len(lines):
        # skip lines until the next ROI header
        if not lines[i].startswith("NameOfVOI:"):
            i += 1
            continue
        name = lines[i].split(":", 1)[1].strip()
        # header: name, color, voxel count, then one coordinate line per voxel
        n = int(lines[i + 2].split(":", 1)[1])
        coords = np.array([lines[i + 3 + k].split() for k in range(n)], dtype=float)
        rois.append((name, coords))
        i += 3 + n
    return rois


def world_to_flat_index(coords: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """MNI mm coords -> row indices into data_crop (Fortran-order flattening, as in MATLAB)."""
    hom = np.c_[coords, np.ones(len(coords))]
    # mm -> voxel indices via the inverse affine
    vox = np.rint(hom @ np.linalg.inv(affine).T)[:, :3].astype(int)
    # drop coordinates that fall outside the volume
    inside = np.all((vox >= 0) & (vox < VOL_SHAPE), axis=1)
    flat = np.ravel_multi_index(vox[inside].T, VOL_SHAPE, order="F")
    return np.unique(flat)


def load_rois() -> list[tuple[str, np.ndarray]]:
    """All 52 ROIs as [(name, flat voxel indices)], in file order."""
    affine = nib.load(TEMPLATE).affine
    return [(name, world_to_flat_index(c, affine)) for name, c in read_voi()]


def zscore(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Z-score along an axis. Constant series become NaN instead of dividing by zero."""
    x = np.asarray(x, dtype=float)
    sd = x.std(axis=axis, keepdims=True)
    return (x - x.mean(axis=axis, keepdims=True)) / np.where(sd == 0, np.nan, sd)


def roi_timecourse(data: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean of z-scored in-brain voxels of one ROI, z-scored again -> (280,)."""
    ts = data[idx].astype(float)
    # keep in-brain voxels only
    ts = ts[ts.mean(axis=1) > SIGNAL_THRESHOLD]
    if len(ts) == 0:
        raise ValueError("ROI has no voxels above the signal threshold")
    return zscore(np.nanmean(zscore(ts, axis=1), axis=0))
