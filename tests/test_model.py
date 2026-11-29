"""Tests of the network and the model (need TensorFlow; skipped without it)."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from hazardfuse import HazardFuse, Site, build_hazardfuse          # noqa: E402
from hazardfuse.synthetic import make_site_arrays                  # noqa: E402

SPLIT = dict(block_size=16, buffer_px=2, n_trials=50)
FAST = dict(epochs=3, patience=2, batch=128)


def test_architecture_of_the_paper():
    net = build_hazardfuse((21, 21, 63))
    assert net.count_params() == 97_121
    assert sum(int(np.prod(w.shape)) for w in net.trainable_weights) == 96_929
    names = {l.name for l in net.layers}
    assert {"band_attention", "spatial_embedding", "fusion_gate", "p_higher_hi"} <= names


@pytest.mark.parametrize("switch", ["band_attention", "fusion_gate", "center_branch", "spatial_branch"])
def test_ablation_switches(switch):
    net = build_hazardfuse((9, 9, 10), **{switch: False})
    assert net.output_shape == (None, 1)


def test_fit_predict_save_load(arrays, tmp_path):
    site = Site.from_arrays(**arrays, name="synthetic")
    model = HazardFuse(seed=1, verbose=False, **FAST).fit(site, split=SPLIT)
    p = model.predict_proba()
    assert np.all((p[site.valid] >= 0) & (p[site.valid] <= 1)) and np.all(np.isnan(p[~site.valid]))
    e = model.evaluate(split="test", n_boot=100)
    assert {"Accuracy", "Kappa", "Kappa_lo", "Kappa_hi", "F1_0", "F1_1"} <= set(e)
    assert model.report().shape == (3, 8)
    cm = model.confusion_matrix()
    assert cm.values.sum() == model.masks_["test"].sum()
    att = model.band_attention()
    assert len(att) == len(model.schema["input_bands"]) and att["Weight"].between(0, 1).all()
    assert "Feature group" in att and len(model.layer_table()) == len(model.keras_model.layers)

    model.save(tmp_path / "m")
    other = make_site_arrays(seed=5)
    new = Site.from_arrays(**other, reference=model.schema, name="new")
    a = model.predict_scores(new)
    loaded = HazardFuse.load(tmp_path / "m", verbose=False)
    b = loaded.predict_scores(new)
    assert np.allclose(a[new.valid], b[new.valid], atol=1e-5)
    assert np.array_equal(model.predict(new), loaded.predict(new))
    assert loaded.summary()["parameters"] == model.n_params_
    assert loaded.evaluate(site=new, n_boot=50)["N"] == new.valid.sum()

