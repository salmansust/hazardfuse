"""The HazardFuse model: fit on a labelled site, map hazard at that site or at new sites, save and load."""
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from . import __version__
from .calibration import apply_calibration, calibrate
from .config import DEFAULT_DATA, DEFAULT_MODEL, THRESHOLD, merged
from .groups import group_of
from .io import write_geotiff
from .metrics import MAIN_METRICS, block_bootstrap, evaluate
from .nn import Patches, network_from_cfg
from .split import block_split, split_summary

FORMAT = "hazardfuse-model"
META, WEIGHTS = "hazardfuse.json", "hazardfuse.weights.h5"


def _to_map(values, valid):
    m = np.full(valid.shape, np.nan, dtype=np.float32)
    m[valid] = np.asarray(values, dtype=np.float32)
    return m


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


class HazardFuse:
    """Hazard-index-guided band attention and spatial embedding fusion.

    For every pixel, a 21 x 21 patch of the standardised static bands enters two branches:
    a center-pixel branch that weights the spectrum of the center pixel with sigmoid band-attention weights, and a
    spatial branch (two 3 x 3 convolutions with batch normalisation, max pooling, a separable convolution and global
    average pooling). A gated fusion joins the two embeddings, and a sigmoid unit gives the class-1 (higher-HI)
    probability. Training: Adam, class-weighted binary cross-entropy, rotation and flip augmentation, early stopping
    and learning-rate reduction on the validation blocks, best weights restored. The class-1 score is calibrated on
    the training pixels (decision threshold 0.5).

    Parameters: seed; verbose; any setting of :data:`hazardfuse.config.DEFAULT_MODEL` as a keyword argument
    (e.g. ``epochs=50, fusion_gate=False``)."""

    def __init__(self, seed=42, verbose=True, **settings):
        self.cfg = merged(DEFAULT_MODEL, settings)
        self.seed = int(seed)
        self.verbose = verbose
        self.net_ = None
        self.site_ = None

    def _log(self, msg):
        if self.verbose:
            print(msg)

    # ------------------------------------------------------------------------------------------------ fitting
    def fit(self, site, masks=None, label_mask=None, split=None):
        """Fit on `site` (a :class:`hazardfuse.Site` with labels).

        masks: split masks (dict with "train", "val", "test"); default: spatial block split with buffer of the site
        (settings `split`, see :data:`hazardfuse.config.DEFAULT_SPLIT`). label_mask: labelled pixels used for
        training and calibration (default: the training blocks). Early stopping uses the validation blocks."""
        cfg = self.cfg
        if site.Y is None:
            raise ValueError("the site has no labels; build it with labels=... to fit a model")
        masks = masks or block_split(site.Y, site.valid, **(split or {}))
        lm = masks["train"] if label_mask is None else np.asarray(label_mask, dtype=bool)
        if cfg["early_stop_on"] == "val" and not masks["val"].any():
            raise ValueError("early_stop_on='val' needs validation pixels; use early_stop_on='none'")
        random.seed(self.seed)
        np.random.seed(self.seed)
        stats = site.compute_stats(masks["train"])                     # statistics of the training blocks
        X = site.prepare(stats)
        keep = [i for i, n in enumerate(site.band_names) if n not in cfg["drop_bands"]]
        p, nb = cfg["patch"], len(keep)
        if p % 2 == 0:
            raise ValueError("the patch size must be odd")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.seed)
        patches = Patches(X[..., keep], p)
        y_l = site.Y[lm]
        w_pos, w_neg = len(y_l) / (2 * max(y_l.sum(), 1)), len(y_l) / (2 * max(len(y_l) - y_l.sum(), 1))
        net = network_from_cfg(cfg, nb)
        net.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["lr"]), loss="binary_crossentropy",
                    metrics=["accuracy"])
        self._log(f"{site.name}: {nb} input bands, patch {p} x {p}, {int(lm.sum()):,} training pixels "
                  f"(class-1 fraction {y_l.mean():.3f}), {net.count_params():,} parameters")
        train_ds = lambda: patches.train_dataset(lm, site.Y, (w_neg, w_pos), cfg["batch"], True, self.seed)
        if cfg["early_stop_on"] == "val":
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = str(Path(tmp) / "best.weights.h5")
                cb = [EarlyStopping(monitor="val_loss", patience=cfg["patience"], restore_best_weights=True),
                      ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(cfg["patience"] // 3, 2),
                                        min_lr=1e-6),
                      ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True, save_weights_only=True)]
                h = net.fit(train_ds(),
                            validation_data=patches.train_dataset(masks["val"], site.Y, (w_neg, w_pos), cfg["batch"],
                                                                  False, self.seed),
                            epochs=cfg["epochs"], callbacks=cb, verbose=0)
                net.load_weights(ckpt)
        else:
            h = net.fit(train_ds(), epochs=cfg["epochs"], verbose=0)
        self.net_, self.keep_ = net, keep
        self.schema_ = {"band_names": list(site.band_names), "input_bands": [site.band_names[i] for i in keep]}
        self.stats_, self.data_ = stats, site.data
        self.split_settings_ = masks.get("settings", {})
        self.history_ = pd.DataFrame({"epoch": np.arange(1, len(h.history["loss"]) + 1),
                                      **{k: [float(v) for v in vals] for k, vals in h.history.items()}})
        self.n_params_ = int(net.count_params())
        self.score_map_ = _to_map(self._raw_scores(X, site.valid), site.valid)
        self.prob_map_, self.calibration_ = calibrate(self.score_map_, site.Y, site.valid, lm, cfg["threshold_rule"])
        self.site_, self.masks_, self.label_mask_ = site, masks, lm
        self.metrics_ = {k: evaluate(site.Y[masks[k]], self.prob_map_[masks[k]]) for k in ("train", "val", "test")
                         if masks[k].any()}
        best = int(np.argmin(h.history["val_loss"])) + 1 if "val_loss" in h.history else len(h.history["loss"])
        self._log(f"trained {len(h.history['loss'])} epochs (best epoch {best})")
        if "test" in self.metrics_:
            e = self.metrics_["test"]
            self._log(f"test blocks: accuracy {e['Accuracy']:.4f} | kappa {e['Kappa']:.4f} | "
                      f"F1 class 0 {e['F1_0']:.4f} | F1 class 1 {e['F1_1']:.4f}")
        return self

    def _raw_scores(self, X, valid):
        patches = Patches(X[..., self.keep_], self.cfg["patch"])
        ds = patches.predict_dataset(valid, self.cfg["predict_batch"])
        return self.net_.predict(ds, verbose=0).ravel().astype(np.float64)

    def _check(self):
        if self.net_ is None:
            raise RuntimeError("the model is not fitted; call fit() or HazardFuse.load()")

    def _own(self, site):
        if site is None or site is self.site_:
            if self.site_ is None:
                raise ValueError("this model was loaded from a file: give the site to map")
            return True
        return False

    @property
    def schema(self):
        """Band names of the training site: build new sites with ``Site.from_folder(..., reference=model.schema)``."""
        self._check()
        return self.schema_

    @property
    def keras_model(self):
        """The fitted Keras network."""
        self._check()
        return self.net_

    # ------------------------------------------------------------------------------------------------ prediction
    def _prepare(self, site, normalisation):
        if list(site.band_names) != list(self.schema_["band_names"]):
            raise ValueError("the site bands differ from the model; build the site with "
                             "Site.from_folder(..., reference=model.schema)")
        return site.prepare(stats=self.stats_ if normalisation == "source" else None)

    def predict_scores(self, site=None, normalisation="source"):
        """Network class-1 probability at every valid pixel of `site` (map, NaN outside the site). At the training
        site (site=None): the scores of the fit. At a new site (built with ``reference=model.schema``):
        normalisation "source" (statistics of the training blocks) or "target" (statistics of the new site)."""
        self._check()
        if self._own(site):
            return self.score_map_
        return _to_map(self._raw_scores(self._prepare(site, normalisation), site.valid), site.valid)

    def predict_proba(self, site=None, rule="source_cut", prevalence=None, normalisation="source"):
        """Calibrated class-1 (higher-hazard) map; class 1 where >= 0.5.

        At the training site: the calibration of the training pixels. At a new site, `rule`: "source_cut" (ranks at
        the new site cut at the training cut rank), "prevalence" (cut at 1 - `prevalence`, the expected class-1 share)
        or "raw" (the network probability)."""
        self._check()
        if self._own(site):
            return self.prob_map_
        s = self.predict_scores(site, normalisation)
        return apply_calibration(s[site.valid], site.valid, self.calibration_, rule, prevalence)

    def predict(self, site=None, **kwargs):
        """Class map: 1 = higher hazard, 0 = lower hazard, 255 = no data."""
        p = self.predict_proba(site, **kwargs)
        return np.where(np.isfinite(p), (p >= THRESHOLD).astype(np.uint8), 255).astype(np.uint8)

    # ------------------------------------------------------------------------------------------------ evaluation
    def _eval_inputs(self, site, split, predict_kwargs):
        own = self._own(site)
        site = self.site_ if own else site
        if site.Y is None:
            raise ValueError("the site has no labels")
        prob = self.predict_proba(None if own else site, **predict_kwargs)
        if not own:
            return site, prob, site.valid
        if split == "heldout":
            return site, prob, self.masks_["val"] | self.masks_["test"]
        return site, prob, self.masks_[split]

    def evaluate(self, site=None, split="test", n_boot=2000, block_size=None, **predict_kwargs):
        """Accuracy, Cohen's kappa, class-wise precision, recall and F1, ROC-AUC, PR-AUC and the confusion counts
        (TN, FP, FN, TP), with a 95% block-bootstrap interval for kappa. At the training site: the pixels of `split`
        ("train", "val", "test" or "heldout" = val + test); at a new site with labels: every labelled pixel."""
        self._check()
        site, prob, mask = self._eval_inputs(site, split, predict_kwargs)
        bs = block_size or self.split_settings_.get("block_size", 32)
        rr, cc = np.indices(site.shape)
        blocks = (rr // bs) * int(np.ceil(site.shape[1] / bs)) + (cc // bs)
        out = evaluate(site.Y[mask], prob[mask])
        if n_boot:
            lo, hi = block_bootstrap(site.Y[mask], prob[mask], blocks[mask], n_boot, self.seed)["Kappa"]
            out.update(Kappa_lo=lo, Kappa_hi=hi)
        return out

    def report(self, site=None, splits=("train", "val", "test"), **kwargs):
        """Table of accuracy, kappa and class-wise precision, recall and F1 (rows = splits, or the new site)."""
        if site is not None and site is not self.site_:
            return pd.DataFrame({site.name: self.evaluate(site, **kwargs)}).T[MAIN_METRICS]
        return pd.DataFrame({s: self.evaluate(split=s, **kwargs) for s in splits}).T[MAIN_METRICS]

    def confusion_matrix(self, site=None, split="test", **predict_kwargs):
        """2 x 2 confusion matrix (rows = reference class, columns = predicted class)."""
        e = self.evaluate(site, split, n_boot=0, **predict_kwargs)
        idx = ["Reference 0 (lower HI)", "Reference 1 (higher HI)"]
        return pd.DataFrame([[e["TN"], e["FP"]], [e["FN"], e["TP"]]], index=idx,
                            columns=["Predicted 0", "Predicted 1"])

    def split_summary(self):
        self._check()
        if self.site_ is None:
            raise ValueError("this model was loaded from a file: the split is not stored")
        return split_summary(self.site_.Y, self.masks_)

    # ------------------------------------------------------------------------------------------------ interpretation
    def band_attention(self, site=None, mask=None, split="test", normalisation="source"):
        """Mean band-attention weight of every input band over the patches centred on the pixels of `mask`
        (default: the pixels of `split` at the training site, or every valid pixel of a new site), with its feature
        group, sorted from the highest weight."""
        self._check()
        if "band_attention" not in [l.name for l in self.net_.layers]:
            raise ValueError("this model has no band attention")
        if self._own(site):
            site, X = self.site_, self.site_.prepare(self.stats_)
            mask = mask if mask is not None else (self.masks_["val"] | self.masks_["test"] if split == "heldout"
                                                  else self.masks_[split])
        else:
            X = self._prepare(site, normalisation)
            mask = site.valid if mask is None else mask
        mask = np.asarray(mask, dtype=bool) & site.valid
        sub = Model(self.net_.input, self.net_.get_layer("band_attention").output)
        ds = Patches(X[..., self.keep_], self.cfg["patch"]).predict_dataset(mask, self.cfg["predict_batch"])
        w = sub.predict(ds, verbose=0).mean(axis=0)
        names = self.schema_["input_bands"]
        df = pd.DataFrame({"Band": names, "Feature group": group_of(names), "Weight": w.astype(float)})
        return df.sort_values("Weight", ascending=False).reset_index(drop=True)

    def group_attention(self, **kwargs):
        """Mean band-attention weight of every feature group."""
        a = self.band_attention(**kwargs)
        return a.groupby("Feature group")["Weight"].agg(["mean", "count"]).sort_values("mean", ascending=False)

    def layer_table(self):
        """Every layer of the network: type, output shape, activation and parameters."""
        self._check()
        rows = []
        for l in self.net_.layers:
            c = l.get_config()
            act = c.get("activation")
            rows.append({"Layer": l.name, "Type": type(l).__name__,
                         "Output shape": " x ".join(str(int(v)) for v in l.output.shape[1:]),
                         "Activation": act if isinstance(act, str) and act != "linear" else "",
                         "Parameters": int(sum(np.prod(w.shape) for w in l.trainable_weights)),
                         "Non-trainable": int(sum(np.prod(w.shape) for w in l.non_trainable_weights))})
        return pd.DataFrame(rows).set_index("Layer")

    # ------------------------------------------------------------------------------------------------ output
    def to_geotiffs(self, out_dir, site=None, prefix="HazardFuse", **predict_kwargs):
        """Write <prefix>_score.tif (calibrated class-1 score) and <prefix>_class.tif (0/1, 255 = no data) on the
        grid of the site. Returns the paths."""
        own = site is None or site is self.site_
        site = self.site_ if own else site
        if site is None:
            raise ValueError("this model was loaded from a file: give the site to map")
        if site.profile is None:
            raise ValueError("the site has no raster profile (build it with from_folder or give profile=...)")
        p = self.predict_proba(None if own else site, **predict_kwargs)
        return [write_geotiff(Path(out_dir) / f"{prefix}_score.tif", p, site.profile, "float32", np.nan),
                write_geotiff(Path(out_dir) / f"{prefix}_class.tif",
                              np.where(np.isfinite(p), p >= THRESHOLD, 255), site.profile, "uint8", 255)]

    # ------------------------------------------------------------------------------------------------ save / load
    def save(self, folder):
        """Save the fitted model to `folder`: hazardfuse.weights.h5 (Keras weights) and hazardfuse.json (settings,
        band schema, standardisation, calibration, split settings, scores and training history)."""
        self._check()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.net_.save_weights(str(folder / WEIGHTS))
        hist = getattr(self, "history_", None)
        meta = {"format": FORMAT, "version": __version__, "seed": self.seed, "cfg": self.cfg,
                "schema": self.schema_, "stats": self.stats_,
                "calibration": {k: (bool(v) if k == "flipped" else v) for k, v in self.calibration_.items()},
                "data": self.data_, "split": dict(self.split_settings_),
                "metrics": getattr(self, "metrics_", {}), "n_params": self.n_params_,
                "history": {} if hist is None or not len(hist) else {c: list(hist[c]) for c in hist.columns}}
        (folder / META).write_text(json.dumps(_jsonable(meta), indent=1))
        return folder

    @classmethod
    def load(cls, folder, verbose=True):
        """Load a model saved with :meth:`save` (or exported by section 12 of the paper notebook)."""
        folder = Path(folder)
        d = json.loads((folder / META).read_text())
        if d.get("format") != FORMAT:
            raise ValueError(f"{folder} does not hold a hazardfuse model")
        m = cls(seed=d["seed"], verbose=verbose, **{k: v for k, v in d["cfg"].items() if k in DEFAULT_MODEL})
        m.schema_ = d["schema"]
        m.keep_ = [m.schema_["band_names"].index(b) for b in m.schema_["input_bands"]]
        m.stats_ = {k: np.asarray(v, dtype=np.float64) for k, v in d["stats"].items()}
        m.calibration_ = d["calibration"]
        m.data_ = merged(DEFAULT_DATA, {k: v for k, v in d.get("data", {}).items() if k in DEFAULT_DATA})
        m.split_settings_ = d.get("split", {})
        m.metrics_ = d.get("metrics", {})
        m.history_ = pd.DataFrame(d.get("history", {}))
        tf.keras.backend.clear_session()
        m.net_ = network_from_cfg(m.cfg, len(m.keep_))
        m.net_.load_weights(str(folder / WEIGHTS))
        m.n_params_ = int(m.net_.count_params())
        return m

    def summary(self):
        """Settings, size, band schema, calibration and scores (JSON-serialisable dict)."""
        self._check()
        return _jsonable({"version": __version__, "seed": self.seed, "parameters": self.n_params_,
                          "input_bands": len(self.schema_["input_bands"]), "calibration": self.calibration_,
                          "split": self.split_settings_,
                          "metrics": {k: {m: v.get(m) for m in MAIN_METRICS} for k, v in getattr(self, "metrics_", {}).items()},
                          "settings": self.cfg})
