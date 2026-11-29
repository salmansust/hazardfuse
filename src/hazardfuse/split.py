"""Spatial block split with a buffer (notebook section 3).

The grid is cut into square blocks. Whole blocks are assigned to training, validation and test so that the shares of
valid pixels and the class-1 fraction of each part are close to their targets (best of `n_trials` random orders).
Training pixels closer than `buffer_px` to a validation or test block, and validation pixels closer than `buffer_px` to
a test block, are moved to the buffer and used for nothing."""
import numpy as np
from scipy.ndimage import distance_transform_edt

from .config import DEFAULT_SPLIT


def block_split(Y, valid, block_size=None, frac=None, buffer_px=None, n_trials=None, seed=None):
    """Masks of the split. Returns a dict with boolean (H, W) masks "train", "val", "test", "buffer", the block id of
    every pixel ("block_id") and the block assignment ("block_split": -1 empty, 0 training, 1 validation, 2 test)."""
    p = DEFAULT_SPLIT
    block_size = p["block_size"] if block_size is None else block_size
    frac = p["frac"] if frac is None else frac
    buffer_px = p["buffer_px"] if buffer_px is None else buffer_px
    n_trials = p["n_trials"] if n_trials is None else n_trials
    seed = p["seed"] if seed is None else seed

    Y, valid = np.asarray(Y), np.asarray(valid, dtype=bool)
    rows, cols = valid.shape
    n_block_rows, n_block_cols = int(np.ceil(rows / block_size)), int(np.ceil(cols / block_size))
    rr, cc = np.indices((rows, cols))
    block_id = (rr // block_size) * n_block_cols + (cc // block_size)
    n_blocks = n_block_rows * n_block_cols
    blk_n = np.bincount(block_id[valid], minlength=n_blocks).astype(float)
    blk_pos = np.bincount(block_id[valid], weights=Y[valid], minlength=n_blocks)
    candidates = np.flatnonzero(blk_n > 0)
    n_valid, p_all = valid.sum(), Y[valid].mean()
    f_train, f_val, f_test = frac

    def propose(rng):
        order = rng.permutation(candidates)
        share = blk_n[order] / n_valid
        mid = np.cumsum(share) - share / 2
        assign = np.full(n_blocks, -1, dtype=int)
        assign[order] = np.where(mid < f_test, 2, np.where(mid < f_test + f_val, 1, 0))
        return assign

    def score(assign):
        s = 0.0
        for code, target in ((2, f_test), (1, f_val), (0, f_train)):
            sel = assign == code
            n, pos = blk_n[sel].sum(), blk_pos[sel].sum()
            if n == 0 or pos == 0 or pos == n:
                return np.inf
            s += abs(n / n_valid - target) + abs(pos / n - p_all)
        return s

    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    for _ in range(n_trials):
        cand = propose(rng)
        s = score(cand)
        if s < best_score:
            best, best_score = cand, s
    if best is None:
        raise ValueError("no split with both classes in every part was found; use smaller blocks or more trials")
    split = best[block_id]
    dist_to_eval = distance_transform_edt(~np.isin(split, [1, 2]))
    dist_to_test = distance_transform_edt(split != 2)
    train = valid & (split == 0) & (dist_to_eval > buffer_px)
    val = valid & (split == 1) & (dist_to_test > buffer_px)
    test = valid & (split == 2)
    return {"train": train, "val": val, "test": test, "buffer": valid & ~(train | val | test),
            "block_id": block_id, "block_split": split,
            "settings": dict(block_size=block_size, frac=tuple(frac), buffer_px=buffer_px, n_trials=n_trials, seed=seed)}


def split_summary(Y, masks):
    """Pixels, share of the valid pixels and class-1 fraction of every part."""
    import pandas as pd
    n_valid = sum(int(masks[k].sum()) for k in ("train", "buffer", "val", "test"))
    return pd.DataFrame({name: {"Pixels": int(masks[k].sum()), "Share (%)": 100 * masks[k].sum() / max(n_valid, 1),
                                "Class-1 fraction": float(np.asarray(Y)[masks[k]].mean()) if masks[k].any() else np.nan}
                         for name, k in (("Train", "train"), ("Buffer", "buffer"), ("Validation", "val"),
                                         ("Test", "test"))}).T
