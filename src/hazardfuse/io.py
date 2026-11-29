"""Raster input and output, band cleaning and band alignment."""
from pathlib import Path

import numpy as np


def find_tif(folder, stem):
    """Path of `<stem>.tif` (or .tiff) in `folder`."""
    for ext in (".tif", ".tiff", ".TIF", ".TIFF"):
        p = Path(folder) / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"No {stem}.tif/.tiff in {folder}")


def read_raster(path):
    """(bands, rows, cols) float32 array with nodata as NaN, the raster profile and the band descriptions."""
    import rasterio
    with rasterio.open(path) as src:
        return src.read(masked=True).astype("float32").filled(np.nan), src.profile.copy(), list(src.descriptions)


def write_geotiff(path, arr, profile, dtype="float32", nodata=np.nan):
    """Single-band GeoTIFF on the grid of `profile` (LZW compressed)."""
    import rasterio
    meta = {"driver": "GTiff", "height": arr.shape[0], "width": arr.shape[1], "count": 1, "dtype": dtype,
            "crs": profile.get("crs"), "transform": profile.get("transform"), "nodata": nodata, "compress": "lzw"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(np.asarray(arr).astype(dtype), 1)
    return Path(path)


def clean_bands(arrays, names, valid, drop_bands, circular_bands, near_constant_share):
    """The same cleaning for a list of (H, W, B) arrays with common band names: drop `drop_bands`, drop bands where one
    value covers >= `near_constant_share` of the valid pixels (pooled over the arrays), replace `circular_bands` (degrees)
    by their sine and cosine. Returns (arrays, names, log)."""
    log = {"bands_in": len(names), "dropped": [], "near_constant": [], "circular": []}
    low = [str(n).lower() for n in names]
    keep = np.ones(len(names), dtype=bool)
    for n in drop_bands:
        if n.lower() in low:
            keep[low.index(n.lower())] = False
            log["dropped"].append(names[low.index(n.lower())])
    for i in np.flatnonzero(keep):
        v = np.concatenate([a[..., i][valid] for a in arrays])
        v = v[np.isfinite(v)]
        if v.size == 0 or np.unique(v, return_counts=True)[1].max() / v.size >= near_constant_share:
            keep[i] = False
            log["near_constant"].append(names[i])
    out_names = [names[i] for i in np.flatnonzero(keep)]
    out, nm = [], list(out_names)
    for a in arrays:
        cols = [a[..., i] for i in np.flatnonzero(keep)]
        nm = list(out_names)
        for n in circular_bands:
            if n in nm:
                j = nm.index(n)
                rad = np.deg2rad(cols.pop(j)); nm.pop(j)
                cols += [np.sin(rad), np.cos(rad)]; nm += [f"{n}_sin", f"{n}_cos"]
        out.append(np.stack(cols, axis=-1).astype("float32"))
    log["circular"] = [n for n in circular_bands if n in out_names]
    return out, nm, log


def align_bands(arr, names, wanted):
    """(H, W, B) bands of `arr` in the order `wanted` (matched by name, case-insensitive); `<band>_sin` / `<band>_cos`
    are derived from `<band>` in degrees; absent bands are NaN. Returns (array, missing names)."""
    low = {str(n).lower(): i for i, n in enumerate(names)}
    out, missing = [], []
    for w in wanted:
        wl = str(w).lower()
        if wl in low:
            out.append(arr[..., low[wl]])
        elif wl.endswith(("_sin", "_cos")) and wl[:-4] in low:
            rad = np.deg2rad(arr[..., low[wl[:-4]]])
            out.append(np.sin(rad) if wl.endswith("_sin") else np.cos(rad))
        else:
            out.append(np.full(arr.shape[:2], np.nan, dtype=np.float32)); missing.append(w)
    return np.stack(out, axis=-1).astype(np.float32), missing
