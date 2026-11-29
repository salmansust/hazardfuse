"""Tests that need no TensorFlow: band cleaning, alignment, standardisation, split, calibration, metrics, groups."""
import numpy as np
import pytest

from hazardfuse import Site, block_split, group_of
from hazardfuse.calibration import apply_calibration, calibrate
from hazardfuse.config import DEFAULT_MODEL, merged
from hazardfuse.io import align_bands
from hazardfuse.metrics import block_bootstrap, evaluate


def test_settings_merge():
    cfg = merged(DEFAULT_MODEL, {"epochs": 3, "fusion_gate": False})
    assert cfg["epochs"] == 3 and not cfg["fusion_gate"] and cfg["patch"] == 21 and cfg["patience"] == 20
    with pytest.raises(KeyError):
        merged(DEFAULT_MODEL, {"no_such_setting": 1})


def test_training_site(arrays):
    site = Site.from_arrays(**arrays, name="synthetic")
    assert "QA60" not in site.band_names and "DW_LandCover" not in site.band_names    # dropped
    assert "Constant" not in site.band_names                                            # near-constant
    assert "Aspect_deg_sin" in site.band_names and "Aspect_deg" not in site.band_names  # circular
    assert site.Y is not None and not site.valid[:2].any() and site.hi is not None
    assert np.isclose(site.hi[site.valid].min(), 0) and np.isclose(site.hi[site.valid].max(), 1)
    X = site.prepare(mask=site.valid)
    assert X.shape == site.shape + (len(site.band_names),) and X.dtype == np.float32
    assert np.allclose(X[site.valid].mean(0), 0, atol=2e-3) and np.all(X[~site.valid] == 0)


def test_new_site_alignment(arrays):
    src = Site.from_arrays(**arrays)
    other = dict(arrays)
    keep = [i for i, n in enumerate(arrays["band_names"]) if n != "TWI"][::-1]          # reordered, TWI missing
    other["static"] = arrays["static"][..., keep]
    other["band_names"] = [arrays["band_names"][i] for i in keep]
    other.pop("labels")
    with pytest.warns(UserWarning, match="TWI"):
        new = Site.from_arrays(**other, reference=src.schema())
    assert new.band_names == src.band_names and new.log["missing"] == ["TWI"]
    j = src.band_names.index("B4")
    assert np.allclose(new.X_raw[..., j], src.X_raw[..., j], equal_nan=True)
    X = new.prepare(stats=src.compute_stats())
    assert np.all(X[..., src.band_names.index("TWI")] == 0)


def test_align_bands_derives_sin_cos():
    a = np.zeros((2, 2, 1), np.float32) + 90.0
    out, missing = align_bands(a, ["Aspect_deg"], ["Aspect_deg_sin", "Aspect_deg_cos", "X"])
    assert np.allclose(out[..., 0], 1.0) and np.allclose(out[..., 1], 0.0, atol=1e-6) and missing == ["X"]


def test_split_is_reproducible(arrays):
    site = Site.from_arrays(**arrays)
    m1 = block_split(site.Y, site.valid, block_size=16, buffer_px=2, n_trials=50)
    m2 = block_split(site.Y, site.valid, block_size=16, buffer_px=2, n_trials=50)
    assert all(np.array_equal(m1[k], m2[k]) for k in ("train", "val", "test"))
    assert not (m1["train"] & m1["test"]).any() and m1["test"].any() and m1["train"].any()
    assert m1["settings"]["block_size"] == 16


def test_calibration_and_metrics(arrays):
    site = Site.from_arrays(**arrays)
    score = np.where(site.valid, site.hi, np.nan)
    prob, info = calibrate(score, site.Y, site.valid, site.valid, "prevalence")
    assert not info["flipped"] and np.nanmin(prob) >= 0 and np.nanmax(prob) <= 1
    assert abs((prob[site.valid] >= 0.5).mean() - site.Y[site.valid].mean()) < 0.02     # cut at the prevalence
    e = evaluate(site.Y[site.valid], prob[site.valid])
    assert e["Kappa"] > 0.8 and {"Accuracy", "F1_0", "F1_1", "Precision_1", "Recall_0", "TN", "TP"} <= set(e)
    assert e["TN"] + e["FP"] + e["FN"] + e["TP"] == site.valid.sum()
    rr, cc = np.indices(site.shape)
    lo, hi = block_bootstrap(site.Y[site.valid], prob[site.valid], (rr // 16 * 4 + cc // 16)[site.valid], 200)["Kappa"]
    assert lo <= e["Kappa"] <= hi
    flipped, info2 = calibrate(-score, site.Y, site.valid, site.valid, "prevalence")
    assert info2["flipped"] and np.allclose(flipped[site.valid], prob[site.valid], atol=1e-6)
    p2 = apply_calibration(score[site.valid], site.valid, info, "source_cut")
    assert np.allclose(p2[site.valid], prob[site.valid], atol=1e-6)


def test_feature_groups():
    assert group_of(["B4", "ndvi", "CSTV_LAI_Diff", "TWI", "Aspect_deg_sin", "DW_Trees", "xyz"]) == [
        "Sentinel-2 bands", "Vegetation indices", "CSTV", "Hydrologic", "Topographic", "Land cover", "Other"]
