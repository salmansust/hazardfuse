"""Small synthetic site (a hazard plume down-gradient of a source) for examples and tests."""
import numpy as np

STATIC = ["B4", "B8", "NDVI", "CIRE", "CSTV_NDVI_Diff", "NDVI_Rate", "DEM", "Slope_deg", "Aspect_deg", "TWI", "pH",
          "Temperature", "Humidity", "DW_Trees", "DW_LandCover", "QA60", "Constant"]


def make_site_arrays(H=48, W=64, seed=0):
    """Arrays for :meth:`hazardfuse.Site.from_arrays`: static (H, W, 17), band_names, labels (0/1, NaN in the two
    top rows) and hi. The plume lowers NDVI and raises B4 east of a source near (12, 14)."""
    rng = np.random.default_rng(seed)
    rr, cc = np.indices((H, W))
    n = lambda s: rng.normal(0, s, (H, W))
    dem = 300.0 - 0.8 * cc - 0.3 * rr + n(0.5)
    plume = np.exp(-((rr - 14) ** 2) / 120.0 - np.clip(cc - 14, 0, None) / 25.0) * (cc >= 10)
    hi = plume + 0.05 * rng.normal(size=(H, W))
    labels = (hi > np.quantile(hi, 0.6)).astype(np.float32)
    labels[:2, :] = np.nan                                                   # unlabelled rows
    static = np.stack([
        0.1 + 0.05 * plume + n(.01), 0.3 - 0.1 * plume + n(.01), 0.6 - 0.3 * plume + n(.02), 2.0 - plume + n(.05),
        -0.2 * plume + n(.02), -0.05 * plume + n(.01), dem, rng.uniform(0, 5, (H, W)), rng.uniform(0, 360, (H, W)),
        8 + n(1), 6 + n(.3), 20 + n(.2), 70 + n(1), rng.uniform(0, 1, (H, W)),
        rng.integers(0, 9, (H, W)).astype(float), rng.integers(0, 2, (H, W)).astype(float), np.ones((H, W))], -1)
    return dict(static=static.astype(np.float32), band_names=list(STATIC), labels=labels, hi=hi.astype(np.float32))
