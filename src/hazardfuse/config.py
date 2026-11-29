"""Default settings. They reproduce the HazardFuse model of the paper notebook (section 0: `HAZARDFUSE`, the band
cleaning and the split settings). Override any of them through the keyword arguments of :class:`hazardfuse.HazardFuse`
and :class:`hazardfuse.Site`, or through a YAML configuration file of the command-line interface."""
from copy import deepcopy

# ---- model: architecture and training protocol (notebook HAZARDFUSE)
DEFAULT_MODEL = dict(
    # architecture
    patch=21,                 # patch size (pixels); the class is predicted for the center pixel
    dropout=0.30,             # dropout of the center, spatial and joint embeddings
    band_attention=True,      # sigmoid band-attention weights on the center-pixel spectrum
    fusion_gate=True,         # gated fusion of the center and spatial embeddings
    center_branch=True,       # ablation switches: remove one branch
    spatial_branch=True,
    drop_bands=["QA60"],      # bands left out of the model input (after the band cleaning)
    # training
    epochs=100, batch=256, lr=1e-3,
    patience=20,              # early stopping on the validation loss; learning rate halved after max(patience // 3, 2)
    early_stop_on="val",      # "val": early stopping on the validation blocks; "none": fixed `epochs`
    predict_batch=2048,
    # calibration of the class-1 score: "prevalence" (cut rank = 1 - class-1 share of the training labels),
    # "balanced_acc" (cut that maximises balanced accuracy on the training pixels) or "fixed" (0.5)
    threshold_rule="prevalence",
)

# ---- input data: band cleaning (notebook section 0 and section 2)
DEFAULT_DATA = dict(
    feature_cleaning=True,
    drop_bands=["QA60", "DW_LandCover"],     # QA band and the land-cover class code (the class probabilities stay)
    circular_bands=["Aspect_deg"],           # replaced by sine and cosine
    near_constant_share=0.99,                # bands where one value covers this share of the valid pixels are removed
)

# ---- spatial block split with buffer (notebook section 3)
DEFAULT_SPLIT = dict(block_size=32, frac=(0.70, 0.15, 0.15), buffer_px=8, n_trials=500, seed=42)

THRESHOLD = 0.5


def merged(defaults, overrides=None):
    """Copy of `defaults` updated with `overrides` (nested dictionaries are merged one level deep)."""
    out = deepcopy(defaults)
    for k, v in (overrides or {}).items():
        if k not in out:
            raise KeyError(f"unknown setting {k!r}; valid settings: {sorted(out)}")
        out[k] = {**out[k], **v} if isinstance(out[k], dict) and isinstance(v, dict) else v
    return out
