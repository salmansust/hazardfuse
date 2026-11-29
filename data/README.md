# Input data


## Dataset

Karim, S. (2026). *Multisource remote sensing dataset for leached metal hazard mapping at four coal combustion
residual sites in Virginia, USA (2019–2025)* (Version 1.0) [Dataset]. Zenodo.
https://doi.org/10.5281/zenodo.23823223


Data are not stored in this repository. Put one folder per site here (or anywhere, and give its path), for example:

```
data/
├── glen_lyn/
│   ├── glen_lyn_Features.tif      # static stack (band descriptions = band names)
│   ├── glen_lyn_Label.tif         # 0/1 labels (training site)
│   └── glen_lyn_HI.tif            # optional: continuous Hazard Index
└── bremo/
    └── bremo_Features.tif
```

All rasters of a site must share one grid (size, transform and CRS). Bands are matched **by name** (the GeoTIFF band
descriptions), so the order of the bands does not matter, and a new site may lack some bands (they are set to the
standardised mean, 0, and reported).

## Bands used in the paper

The static stack of the paper:

| Group | Bands |
|---|---|
| Sentinel-2 summer medians | B1–B12, B8A |
| Vegetation indices and biophysical parameters | NDVI, MTCI, SAVI, CIRE, NDRE1, NDRE2, LAI, LCC, CCC |
| Spatio-temporal change (CSTV) | `CSTV_<index>_Diff` for the nine indices |
| Rate of change (Sen's slope) | `<index>_Rate` for the nine indices |
| Topographic | DEM, Slope_deg, Aspect_deg, Curvature |
| Soil | Moisture, pH, Sand_pct_0_5cm, Silt_pct_0_5cm, Clay_pct_0_5cm |
| Climatic | Temperature, Humidity |
| Hydrologic | PrecipJJA_mm_mean, UpstreamArea_km2, HAND_m, TWI |
| Land cover (Dynamic World) | DW_LandCover (class code, dropped) and the class probabilities DW_* |
| Quality | QA60 (dropped) |

Cleaning (on by default): `QA60` and `DW_LandCover` are removed, bands where one value covers ≥ 99% of the valid pixels
are removed, and `Aspect_deg` is replaced by its sine and cosine. These groups are also the feature groups of the band
attention summary (`hazardfuse.FEATURE_GROUPS`).

## Labels

`<site>_Label.tif`: 1 = higher HI, 0 = lower HI. Any other value (e.g. nodata) means "no label", and those pixels are
not used. In the paper, the labels are the kriged, normalised well Hazard Index split at its 25th percentile.
