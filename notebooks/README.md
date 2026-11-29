# Paper notebook

`HazardFuse_paper.ipynb` is the complete analysis of the paper (outputs removed). It was run on Google Colab with the
data in Google Drive (`DATA_DIR` in section 0). It contains:

- the data, the spatial block split with buffer and the standardisation (sections 0–4);
- HazardFuse and the ten benchmarks: random forest, XGBoost, patch CNN, U-Net, U-Net++, ResU-Net, SE-ResU-Net,
  Attention U-Net, DeepLabv3+ and SegFormer (sections 5–9, three seeds);
- the tables and figures of the paper: model comparison, confusion matrices, training/validation/test scores, benchmark
  maps, paired block bootstrap, band attention, architecture and feature-group ablations, and the architecture figure
  (sections 10–11);
- the export of the fitted HazardFuse in the format of the `hazardfuse` package (section 12).

Every fit is stored in `CHECKPOINT_DIR` and reloaded by later runs, so the reported values are reproduced without
refitting (section 7b). Run once with `SMOKE_TEST = True` (minutes) to check the pipeline.

To use the model exported in section 12 with the package:

```python
from hazardfuse import HazardFuse
model = HazardFuse.load("HazardFuse_study/exported_models/HazardFuse")
```
