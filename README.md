# HazardFuse

**Hazard-index-guided band attention and spatial embedding fusion for mapping leached-metal-associated hazard**

[![tests](https://github.com/salmansust/hazardfuse/actions/workflows/tests.yml/badge.svg)](https://github.com/salmansust/hazardfuse/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/hazardfuse.svg)](https://pypi.org/project/hazardfuse/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dataset DOI](https://img.shields.io/badge/dataset-10.5281%2Fzenodo.23823223-blue)](https://doi.org/10.5281/zenodo.23823223)

HazardFuse maps where groundwater hazard from leached metals is likely to be higher. It uses public satellite and
geospatial data together with the Hazard Index (HI) of a small number of monitoring wells. This repository contains
the model of the HazardFuse paper [1] as a Python package, so that it can be applied at other sites, and the notebook
that reproduces the paper.

```bash
pip install hazardfuse                                             # from PyPI
pip install git+https://github.com/salmansust/hazardfuse.git      # latest version from GitHub
```

## Overview

**Problem.** Metal(oid)s leached from coal combustion residual (CCR) landfills and impoundments can reach groundwater,
but monitoring wells observe the resulting hazard only at discrete points [2], [3]. Between the wells, the extent of
the hazard is unknown. Multisource remote sensing covers the whole site and has been related to metal-induced
vegetation stress [4], [5]. Its bands are, however, heterogeneous (reflectance, vegetation indices, temporal metrics,
soil, climate, hydrology, terrain, land cover), and their relevance changes from place to place.

**Hazard reference.** Constituent concentrations in the wells are standardized against reference thresholds as
Hazard Quotients (HQ) and summed into a composite HI at each well [6]. The well HI is kriged, normalized and divided
into a lower-HI class (0) and a higher-HI class (1), which supervise the model.

![Workflow for the hazard reference](https://raw.githubusercontent.com/salmansust/hazardfuse/main/docs/figures/workflow.jpg)

*Hazard reference at the former Glen Lyn Power Station (Virginia, USA): groundwater monitoring wells → metal(oid)
concentrations → hazard quotients → kriged composite HI → normalized HI → reference labels.*

**Approach.** For every pixel, a 21 × 21-pixel patch of the standardised static bands enters two branches:

1. **Center-pixel band attention.** The band vector of the target pixel is weighted by sigmoid attention weights,
   following the channel-recalibration principle of squeeze-and-excitation [7], but applied to the original bands.
   The raw and the weighted vectors are embedded together.
2. **Spatial embedding.** Two 3 × 3 convolutions with batch normalisation, max pooling, a depthwise-separable
   convolution [8] and global average pooling encode the neighbourhood of the pixel.
3. **Gated fusion.** A learned sigmoid gate combines the two embeddings, and a sigmoid unit gives the probability of
   class 1.

![HazardFuse architecture](https://raw.githubusercontent.com/salmansust/hazardfuse/main/docs/figures/architecture.jpg)

*Architecture of HazardFuse: center-pixel band-attention branch (top), patch spatial-embedding branch (bottom) and
gated fusion module (right).*

Training uses class-weighted binary cross-entropy, rotation and flip augmentation, Adam [9], and early stopping on the
validation blocks. The class-1 score is calibrated on the training pixels, so a pixel is "higher hazard" where the
calibrated score is ≥ 0.5. Evaluation uses a spatial block split with a buffer, which limits the optimistic bias of
random validation under spatial autocorrelation [10].

## Results in the paper

HazardFuse was compared at Glen Lyn with ten benchmarks under one split, one calibration rule and the same metrics:
random forest [11], XGBoost [12], a patch CNN [13], U-Net [14], U-Net++ [15], ResU-Net [16], SE-ResU-Net [17],
Attention U-Net [18], DeepLabv3+ [19] and SegFormer [20]. Each model was trained three times (seeds 42, 43 and 44).
Test-block scores, as mean ± SD over the three runs (κ: Cohen's kappa [21]):

| Model | Accuracy | κ | F1, class 0 (lower HI) | F1, class 1 (higher HI) |
|---|---|---|---|---|
| **HazardFuse** | **0.973 ± 0.002** | **0.929 ± 0.005** | **0.947 ± 0.004** | **0.982 ± 0.001** |
| SegFormer | 0.953 ± 0.010 | 0.874 ± 0.025 | 0.905 ± 0.018 | 0.969 ± 0.007 |
| Patch CNN | 0.952 ± 0.009 | 0.874 ± 0.023 | 0.906 ± 0.017 | 0.967 ± 0.007 |
| DeepLabv3+ | 0.950 ± 0.020 | 0.867 ± 0.053 | 0.900 ± 0.039 | 0.967 ± 0.013 |
| SE-ResU-Net | 0.942 ± 0.030 | 0.850 ± 0.073 | 0.889 ± 0.052 | 0.961 ± 0.021 |
| ResU-Net | 0.943 ± 0.012 | 0.848 ± 0.036 | 0.886 ± 0.028 | 0.962 ± 0.008 |
| XGBoost | 0.934 ± 0.003 | 0.823 ± 0.007 | 0.867 ± 0.005 | 0.956 ± 0.002 |
| Random forest | 0.931 ± 0.001 | 0.819 ± 0.004 | 0.866 ± 0.003 | 0.953 ± 0.001 |
| U-Net++ | 0.929 ± 0.033 | 0.814 ± 0.079 | 0.861 ± 0.056 | 0.952 ± 0.023 |
| U-Net | 0.924 ± 0.019 | 0.795 ± 0.052 | 0.846 ± 0.041 | 0.949 ± 0.012 |
| Attention U-Net | 0.916 ± 0.023 | 0.781 ± 0.053 | 0.838 ± 0.038 | 0.943 ± 0.017 |

HazardFuse ranked first in each run and made 22–39% fewer test errors than the best benchmark of each run. Its κ
varied least between runs among the deep-learning models. Ablation ranked its components as spatial branch > band
attention > center-pixel branch > fusion gate.

![Spatial predictions of HazardFuse and the benchmarks](https://raw.githubusercontent.com/salmansust/hazardfuse/main/docs/figures/benchmark_maps.jpg)

*Spatial predictions (run with seed 42). Reference row: (a) hazard index with the monitoring wells, (b) reference
labels, (c) spatial split. One row per model: class-1 score, classification, error within the held-out blocks and
error over the whole site.*

<p align="center"><img src="https://raw.githubusercontent.com/salmansust/hazardfuse/main/docs/figures/band_attention.png" alt="Band-attention weights" width="620"></p>

*Mean band-attention weight of the 63 input bands over the test pixels, by feature group (number of bands in
parentheses). Vertical bars mark the group means.*

**Contribution.** HazardFuse is an open, reproducible way to extend sparse well monitoring to continuous hazard maps.
Its band attention shows which inputs drive the map, and a fitted model can be saved, shared and applied at other
sites. The maps describe spatial associations with a study-specific composite HI; they are not a direct detection of
leachate or dissolved metal(oid)s.

## Installation

Python ≥ 3.9. TensorFlow is installed as a dependency; for a GPU, follow the TensorFlow instructions
([tensorflow.org/install](https://www.tensorflow.org/install/pip)).

```bash
pip install hazardfuse
```

For development:

```bash
git clone https://github.com/salmansust/hazardfuse.git
cd hazardfuse
pip install -e ".[dev]"
pytest
```

## Quick start (Python)

```python
from hazardfuse import HazardFuse, Site

# training site: static stack, 0/1 labels and (optional) the continuous HI raster
site = Site.from_folder("data/glen_lyn", name="Glen Lyn",
                        features="glen_lyn_Features", labels="glen_lyn_Label", hi="glen_lyn_HI")
print(site)

model = HazardFuse(seed=42).fit(site)            # split, standardisation, training, calibration
print(model.split_summary())
print(model.report())                            # accuracy, kappa, class-wise precision, recall and F1 per split
print(model.evaluate(split="test"))              # every score, with a 95% block-bootstrap interval for kappa
print(model.confusion_matrix(split="test"))
print(model.band_attention(split="test").head(15))   # mean band-attention weight per band (and feature group)
print(model.group_attention())
model.to_geotiffs("results/glen_lyn")            # HazardFuse_score.tif, HazardFuse_class.tif
model.save("results/glen_lyn/HazardFuse")        # folder: hazardfuse.weights.h5 + hazardfuse.json

# a new site: bands are aligned by name to the training site
model = HazardFuse.load("results/glen_lyn/HazardFuse")
bremo = Site.from_folder("data/bremo", name="Bremo", features="bremo_Features", reference=model.schema)
model.to_geotiffs("results/bremo", site=bremo)
```

Every setting of the model is a keyword argument, e.g. `HazardFuse(epochs=50, fusion_gate=False)` (see
[`src/hazardfuse/config.py`](src/hazardfuse/config.py)). The network alone is `hazardfuse.build_hazardfuse`. A
synthetic site for trying the package is in [`examples/quickstart_synthetic.py`](examples/quickstart_synthetic.py).

## Command line

```bash
hazardfuse fit configs/glen_lyn.yaml --out results/glen_lyn          # add --smoke for a quick check
hazardfuse predict results/glen_lyn/HazardFuse configs/new_site.yaml --out results/bremo
hazardfuse info results/glen_lyn/HazardFuse
```

`fit` writes:
- `HazardFuse/`: the model;
- `HazardFuse_score.tif` and `HazardFuse_class.tif`;
- `metrics.json` (every score of the training, validation and test blocks) and `metrics.csv` (accuracy, κ and
  class-wise precision, recall and F1);
- `confusion_matrix_test.csv`, `band_attention.csv`, `split_summary.csv` and `history.csv`.

`predict` writes the maps of the new site, and `metrics.json` if the site has labels.

## Input data

One folder per site, GeoTIFFs on one grid (see [`data/README.md`](data/README.md)):

| File | Required | Content |
|---|---|---|
| `<site>_Features.tif` | yes | static predictor stack; **band descriptions = band names** |
| `<site>_Label.tif` | training site | 1 = higher HI, 0 = lower HI, anything else = no label |
| `<site>_HI.tif` | optional | continuous Hazard Index (kept with the site, scaled to 0–1) |

The band names of the paper are listed in [`data/README.md`](data/README.md). The inputs were exported with the
Earth Engine scripts of [hazard_rs_ml](https://github.com/salmansust/hazard_rs_ml) [6]; the multisource dataset of
the four sites is on Zenodo [22].

## Main settings

| Setting | Default | Meaning |
|---|---|---|
| `patch` | 21 | patch side (pixels); the class is predicted for the center pixel |
| `dropout` | 0.30 | dropout of the center, spatial and joint embeddings |
| `band_attention`, `fusion_gate` | True, True | components of the network (False = ablated) |
| `center_branch`, `spatial_branch` | True, True | the two branches (False = ablated) |
| `drop_bands` | `["QA60"]` | bands left out of the model input |
| `epochs`, `batch`, `lr` | 100, 256, 1e-3 | Adam |
| `patience` | 20 | early stopping on the validation loss; learning rate halved after 6 epochs without improvement |
| `threshold_rule` | `"prevalence"` | calibration cut: `"prevalence"`, `"balanced_acc"` or `"fixed"` |
| split | 32-px blocks, 70/15/15 %, 8-px buffer | `fit(site, split=dict(block_size=..., buffer_px=...))` |

Band cleaning (`Site`, [`DEFAULT_DATA`](src/hazardfuse/config.py)): `QA60` and `DW_LandCover` are removed, bands where
one value covers ≥ 99% of the valid pixels are removed, and `Aspect_deg` is replaced by its sine and cosine. After the
cleaning, the stack of the paper has 63 input bands, and the network has 97,121 parameters.

## Reproducing the paper

[`notebooks/HazardFuse_paper.ipynb`](notebooks/HazardFuse_paper.ipynb) is the complete analysis of the paper (outputs
removed). It contains:
- HazardFuse and the ten benchmarks under one split, one calibration rule and the same metrics;
- three seeds, the paired block bootstrap, the band attention, and the architecture and feature-group ablations;
- every figure and table of the paper;
- section 12, which exports the fitted HazardFuse in the format of this package.

The package contains the HazardFuse part of the notebook with the same defaults: same band cleaning, standardisation,
split, network, training protocol and calibration. Results can still differ slightly across hardware because of
non-deterministic GPU kernels. The model exported by the notebook is loaded directly:

```python
model = HazardFuse.load("HazardFuse_study/exported_models/HazardFuse")
```

## Citation

If you use HazardFuse, please cite the paper and, for the data, the Zenodo dataset (see also
[`CITATION.cff`](CITATION.cff)):

```bibtex
@article{karim_hazardfuse,
  author  = {Karim, Salman and Nojabaei, Bahareh},
  title   = {{HazardFuse}: Hazard-Index-Guided Band Attention and Spatial Embedding Fusion Network for
             Leached-Metal-Associated Hazard Mapping},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  note    = {Submitted}
}

@dataset{karim_2026_zenodo,
  author    = {Karim, Salman},
  title     = {Multisource remote sensing dataset for leached metal hazard mapping at four coal combustion
               residual sites in Virginia, USA (2019--2025)},
  year      = {2026},
  version   = {1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23823223}
}
```

## References

1. S. Karim and B. Nojabaei, "HazardFuse: Hazard-index-guided band attention and spatial embedding fusion network for
   leached-metal-associated hazard mapping," *IEEE Trans. Geosci. Remote Sens.*, submitted.
2. M. Izquierdo and X. Querol, "Leaching behaviour of elements from coal combustion fly ash: An overview," *Int. J.
   Coal Geol.*, vol. 94, pp. 54–66, 2012, doi: [10.1016/j.coal.2011.10.006](https://doi.org/10.1016/j.coal.2011.10.006).
3. J. S. Harkness, B. Sulkin, and A. Vengosh, "Evidence for coal ash ponds leaking in the southeastern United States,"
   *Environ. Sci. Technol.*, vol. 50, no. 12, pp. 6583–6592, 2016,
   doi: [10.1021/acs.est.6b01727](https://doi.org/10.1021/acs.est.6b01727).
4. M. Liu, T. Wang, A. K. Skidmore, and X. Liu, "Heavy metal-induced stress in rice crops detected using multi-temporal
   Sentinel-2 satellite images," *Sci. Total Environ.*, vol. 637–638, pp. 18–29, 2018,
   doi: [10.1016/j.scitotenv.2018.04.415](https://doi.org/10.1016/j.scitotenv.2018.04.415).
5. S. Karim, B. Nojabaei, and H. Foroutan, "Phyto-identification of leached metal contamination using satellite remote
   sensing: A case study on a coal-fired power plant," *Environ. Monit. Assess.*, vol. 198, Art. no. 263, 2026,
   doi: [10.1007/s10661-026-15123-5](https://doi.org/10.1007/s10661-026-15123-5).
6. S. Karim, B. Nojabaei, and H. Foroutan, "An integrated remote sensing and machine learning framework for mapping
   hazard associated with leached metals," to be published. Code:
   [github.com/salmansust/hazard_rs_ml](https://github.com/salmansust/hazard_rs_ml).
7. J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in *Proc. IEEE/CVF CVPR*, 2018, pp. 7132–7141,
   doi: [10.1109/CVPR.2018.00745](https://doi.org/10.1109/CVPR.2018.00745).
8. F. Chollet, "Xception: Deep learning with depthwise separable convolutions," in *Proc. IEEE CVPR*, 2017,
   pp. 1251–1258.
9. D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. ICLR*, 2015, arXiv:1412.6980.
10. D. R. Roberts *et al.*, "Cross-validation strategies for data with temporal, spatial, hierarchical, or
    phylogenetic structure," *Ecography*, vol. 40, no. 8, pp. 913–929, 2017,
    doi: [10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).
11. L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001,
    doi: [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).
12. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD*, 2016,
    pp. 785–794.
13. A. Sharma, X. Liu, X. Yang, and D. Shi, "A patch-based convolutional neural network for remote sensing image
    classification," *Neural Netw.*, vol. 95, pp. 19–28, 2017,
    doi: [10.1016/j.neunet.2017.07.017](https://doi.org/10.1016/j.neunet.2017.07.017).
14. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in
    *Proc. MICCAI*, 2015, pp. 234–241.
15. Z. Zhou, M. M. Rahman Siddiquee, N. Tajbakhsh, and J. Liang, "UNet++: A nested U-Net architecture for medical
    image segmentation," in *Proc. DLMIA*, 2018, pp. 3–11.
16. Z. Zhang, Q. Liu, and Y. Wang, "Road extraction by deep residual U-Net," *IEEE Geosci. Remote Sens. Lett.*,
    vol. 15, no. 5, pp. 749–753, 2018, doi: [10.1109/LGRS.2018.2802944](https://doi.org/10.1109/LGRS.2018.2802944).
17. L. Rundo *et al.*, "USE-Net: Incorporating squeeze-and-excitation blocks into U-Net for prostate zonal segmentation
    of multi-institutional MRI datasets," *Neurocomputing*, vol. 365, pp. 31–43, 2019,
    doi: [10.1016/j.neucom.2019.07.006](https://doi.org/10.1016/j.neucom.2019.07.006).
18. O. Oktay *et al.*, "Attention U-Net: Learning where to look for the pancreas," in *Proc. MIDL*, 2018,
    arXiv:1804.03999.
19. L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff, and H. Adam, "Encoder-decoder with atrous separable convolution for
    semantic image segmentation," in *Proc. ECCV*, 2018, pp. 833–851.
20. E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, and P. Luo, "SegFormer: Simple and efficient design for
    semantic segmentation with transformers," in *Proc. NeurIPS*, vol. 34, 2021, pp. 12077–12090.
21. J. Cohen, "A coefficient of agreement for nominal scales," *Educ. Psychol. Meas.*, vol. 20, no. 1, pp. 37–46,
    1960, doi: [10.1177/001316446002000104](https://doi.org/10.1177/001316446002000104).
22. S. Karim, "Multisource remote sensing dataset for leached metal hazard mapping at four coal combustion residual
    sites in Virginia, USA (2019–2025)," Zenodo, v1.0, 2026,
    doi: [10.5281/zenodo.23823223](https://doi.org/10.5281/zenodo.23823223).

## Acknowledgements

This work was supported by the U.S. Department of Energy, National Energy Technology Laboratory, under Award Number
DE-FE0032184.

## License

MIT ([`LICENSE`](LICENSE)).
