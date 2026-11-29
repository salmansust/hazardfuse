"""Feature groups of the static stack (notebook section 11: band attention and feature-group ablation)."""
_INDICES = ("NDVI", "MTCI", "SAVI", "CIRE", "NDRE1", "NDRE2", "LAI", "LCC", "CCC")

FEATURE_GROUPS = {
    "Sentinel-2 bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"],
    "Vegetation indices": list(_INDICES),
    "CSTV": [f"CSTV_{v}_Diff" for v in _INDICES],
    "Rate of change": [f"{v}_Rate" for v in _INDICES],
    "Topographic": ["DEM", "Slope_deg", "Aspect_deg", "Aspect_deg_sin", "Aspect_deg_cos", "Curvature"],
    "Soil": ["Moisture", "pH", "Sand_pct_0_5cm", "Silt_pct_0_5cm", "Clay_pct_0_5cm"],
    "Climate": ["Temperature", "Humidity"],
    "Hydrologic": ["PrecipJJA_mm_mean", "UpstreamArea_km2", "HAND_m", "TWI"],
    "Land cover": ["DW_Vegetation", "DW_LandCover", "DW_Snow", "DW_Built", "DW_Shrubs", "DW_Bare", "DW_Crops",
                   "DW_FloodedVeg", "DW_Grass", "DW_Trees", "DW_Water"],
}


def group_of(names, groups=None, other="Other"):
    """Feature group of every band name (case-insensitive); bands of no group get `other`."""
    low = {b.lower(): g for g, bs in (groups or FEATURE_GROUPS).items() for b in bs}
    return [low.get(str(n).lower(), other) for n in names]
