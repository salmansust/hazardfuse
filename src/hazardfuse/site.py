"""A site: static feature stack, optional 0/1 labels and optional continuous hazard index (HI), on one grid.

A site is built in one of two modes:

* **training site** (no `reference`): the bands are cleaned as in the paper notebook (section 2): `drop_bands` removed,
  near-constant bands removed, circular bands (aspect) replaced by sine and cosine.
* **new site** (`reference` = the band schema of a fitted model, ``model.schema``): the bands are aligned by name to the
  bands the model was trained on; absent bands are NaN and become the standardised mean (0).

:meth:`Site.prepare` standardises the stack with the statistics of a mask of this site, or with statistics given by a
fitted model (notebook section 4)."""
from pathlib import Path
import warnings

import numpy as np

from .config import DEFAULT_DATA, merged
from .io import align_bands, clean_bands, find_tif, read_raster


def _stats(a):
    """Band mean and SD over the first axis (NaN ignored); non-finite means -> 0, SD <= 1e-12 -> 1."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        m, s = np.nanmean(a, axis=0), np.nanstd(a, axis=0)
    return np.where(np.isfinite(m), m, 0.0), np.where(np.isfinite(s) & (s > 1e-12), s, 1.0)


class Site:
    """Inputs of one site. Build it with :meth:`from_folder` (GeoTIFFs) or :meth:`from_arrays`.

    Attributes: name, profile (rasterio profile or None), X_raw (H, W, B) cleaned or aligned bands, band_names,
    valid (H, W) bool, Y (H, W) uint8 labels or None, hi (H, W) HI scaled to 0-1 on the valid pixels or None,
    data (band-cleaning settings), log (what the cleaning or the alignment did)."""

    def __init__(self, name, profile, X_raw, band_names, valid, Y=None, hi=None, data=None, log=None):
        self.name, self.profile = name, profile
        self.X_raw, self.band_names = X_raw, list(band_names)
        self.valid, self.Y, self.hi = valid, Y, hi
        self.data = data or merged(DEFAULT_DATA)
        self.log = log or {}

    # ------------------------------------------------------------------------------------------------ constructors
    @classmethod
    def from_arrays(cls, static, band_names, labels=None, hi=None, profile=None, name="site", reference=None, **data):
        """Site from arrays.

        static: (H, W, B) array; band_names: B names. labels: (H, W) 0/1 raster (any other value = no label) or None.
        hi: continuous hazard-index raster or None. profile: rasterio profile (needed to write GeoTIFFs).
        reference: band schema of a fitted model (``model.schema``) for a new site.
        data: overrides of :data:`hazardfuse.config.DEFAULT_DATA`."""
        cfg = merged(DEFAULT_DATA, data)
        X_raw = np.asarray(static, dtype=np.float32)
        band_names = list(band_names)
        if X_raw.ndim != 3 or X_raw.shape[-1] != len(band_names):
            raise ValueError(f"static must be (H, W, {len(band_names)}), got {X_raw.shape}")
        H, W = X_raw.shape[:2]
        valid = np.isfinite(X_raw).any(axis=-1)
        Y = None
        if labels is not None:
            Y_raw = np.asarray(labels)
            if Y_raw.shape != (H, W):
                raise ValueError("feature and label grids differ")
            valid &= np.isin(Y_raw, [0, 1])
            Y = np.where(valid, Y_raw, 0).astype(np.uint8)
        if reference is None:
            log = {"feature_cleaning": cfg["feature_cleaning"]}
            if cfg["feature_cleaning"]:
                (X_raw,), band_names, log["static"] = clean_bands([X_raw], band_names, valid, cfg["drop_bands"],
                                                                  cfg["circular_bands"], cfg["near_constant_share"])
        else:
            X_raw, missing = align_bands(X_raw, band_names, reference["band_names"])
            band_names = list(reference["band_names"])
            needed = set(reference.get("input_bands", band_names))
            if missing:
                warnings.warn(f"{name}: bands absent at this site (set to the standardised mean): {missing}")
            log = {"aligned_to": "model schema", "missing": missing,
                   "missing_model_inputs": [b for b in missing if b in needed]}
        hi_n = None
        if hi is not None:
            hi = np.asarray(hi, dtype=np.float32)
            if hi.shape != (H, W):
                raise ValueError("feature and HI grids differ")
            lo, up = np.nanmin(hi[valid]), np.nanmax(hi[valid])
            hi_n = np.nan_to_num((hi - lo) / max(up - lo, 1e-12), nan=0.0).astype(np.float32)
        return cls(name, profile, X_raw, band_names, valid, Y, hi_n, cfg, log)

    @classmethod
    def from_folder(cls, folder, features, labels=None, hi=None, name=None, reference=None, **data):
        """Site from GeoTIFFs in `folder` (file stems without extension; missing optional files are skipped).

        features: static stack whose band descriptions are the band names. labels: 0/1 label raster. hi: continuous
        HI raster. reference: ``model.schema`` of a fitted model, for a new site."""
        folder = Path(folder)
        Xs, profile, names = read_raster(find_tif(folder, features))
        X_raw = np.transpose(Xs, (1, 2, 0))
        if not all(names):
            raise ValueError(f"{features}: the GeoTIFF has no band descriptions; bands are matched by name")
        H, W = X_raw.shape[:2]

        def optional(stem):
            if not stem:
                return None
            try:
                a = read_raster(find_tif(folder, stem))[0][0]
            except FileNotFoundError:
                return None
            if a.shape != (H, W):
                raise ValueError(f"{stem}: grid {a.shape} differs from the static stack {(H, W)}")
            return a

        return cls.from_arrays(X_raw, names, optional(labels), optional(hi), profile, name or features, reference,
                               **data)

    # ------------------------------------------------------------------------------------------------ preparation
    @property
    def shape(self):
        return self.valid.shape

    def compute_stats(self, mask=None):
        """Band mean and SD over the pixels of `mask` (default: every valid pixel)."""
        m = self.valid if mask is None else (np.asarray(mask, dtype=bool) & self.valid)
        bm, bs = _stats(self.X_raw[m])
        return {"band_mean": bm, "band_std": bs}

    def prepare(self, stats=None, mask=None):
        """Standardised (H, W, B) float32 stack, 0 outside the valid pixels and for missing values. stats: from
        :meth:`compute_stats` (e.g. those stored in a fitted model); default: computed from `mask` of this site."""
        st = self.compute_stats(mask) if stats is None else stats
        mean, std = (np.asarray(st[k], dtype=np.float64) for k in ("band_mean", "band_std"))
        X = np.nan_to_num((self.X_raw - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X[~self.valid] = 0.0
        return X

    def schema(self):
        """Band schema that new sites are aligned to."""
        return {"band_names": list(self.band_names)}

    def __repr__(self):
        H, W = self.shape
        extra = ""
        if self.Y is not None:
            extra = f", class-1 fraction {self.Y[self.valid].mean():.3f}"
        return (f"Site({self.name!r}: {H} x {W}, {int(self.valid.sum()):,} valid pixels, {len(self.band_names)} bands, "
                f"labels: {self.Y is not None}{extra}, HI: {self.hi is not None})")
