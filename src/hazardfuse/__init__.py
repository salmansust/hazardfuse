"""HazardFuse: hazard-index-guided band attention and spatial embedding fusion for mapping leached-metal-associated
hazard from satellite and geospatial data.

Quick start::

    from hazardfuse import HazardFuse, Site

    site = Site.from_folder("data/glen_lyn", features="glen_lyn_Features", labels="glen_lyn_Label",
                            hi="glen_lyn_HI", name="Glen Lyn")
    model = HazardFuse(seed=42).fit(site)
    print(model.report())                      # accuracy, kappa, class-wise precision, recall and F1
    print(model.confusion_matrix(split="test"))
    print(model.band_attention().head(15))
    model.to_geotiffs("results/glen_lyn")
    model.save("results/glen_lyn/HazardFuse")

    new = Site.from_folder("data/bremo", features="bremo_Features", reference=model.schema, name="Bremo")
    model.to_geotiffs("results/bremo", site=new)
"""
__version__ = "0.1.0"

from .config import DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_SPLIT          # noqa: E402
from .groups import FEATURE_GROUPS, group_of                            # noqa: E402
from .metrics import evaluate                                           # noqa: E402
from .site import Site                                                  # noqa: E402
from .split import block_split                                          # noqa: E402

__all__ = ["HazardFuse", "build_hazardfuse", "Site", "block_split", "evaluate", "FEATURE_GROUPS", "group_of",
           "DEFAULT_MODEL", "DEFAULT_DATA", "DEFAULT_SPLIT", "__version__"]


def __getattr__(name):            # TensorFlow is imported only when the model is used
    if name == "HazardFuse":
        from .model import HazardFuse
        return HazardFuse
    if name == "build_hazardfuse":
        from .nn import build_hazardfuse
        return build_hazardfuse
    raise AttributeError(f"module 'hazardfuse' has no attribute {name!r}")
