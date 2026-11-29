"""HazardFuse on a small synthetic site (a hazard plume down-gradient of a source); runs on a CPU in about a minute.

    python examples/quickstart_synthetic.py
"""
from hazardfuse import HazardFuse, Site
from hazardfuse.synthetic import make_site_arrays

site = Site.from_arrays(**make_site_arrays(H=64, W=96), name="synthetic")
print(site)

model = HazardFuse(seed=42, epochs=20, patience=5)
model.fit(site, split=dict(block_size=16, buffer_px=2))
print(model.split_summary().round(3))
print(model.report().round(3))                               # accuracy, kappa, class-wise precision, recall and F1
print(model.confusion_matrix(split="test"))
print(model.band_attention().head(8).round(3))               # mean band-attention weight on the test blocks

# a second synthetic site, mapped with the fitted model (bands aligned to the training site by name)
new = Site.from_arrays(**make_site_arrays(H=64, W=96, seed=5), reference=model.schema, name="new site")
print(model.report(site=new).round(3))
model.save("hazardfuse_synthetic")
print("reloaded:", HazardFuse.load("hazardfuse_synthetic", verbose=False).summary()["parameters"], "parameters")
