"""Command-line interface.

    hazardfuse fit CONFIG.yaml [--out DIR] [--seed N] [--smoke]
    hazardfuse predict MODEL_DIR SITE.yaml [--out DIR] [--rule source_cut|prevalence|raw] [--prevalence P]
                       [--normalisation source|target]
    hazardfuse info MODEL_DIR

CONFIG.yaml (fit) has the section `site` (arguments of Site.from_folder) and optionally `data`, `split`, `model`, `seed`
and `output`. SITE.yaml (predict) has the section `site` and optionally `output`. See configs/ in the repository."""
import argparse
import json
import sys
from pathlib import Path

SMOKE = dict(epochs=2, patience=2)


def _yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _site(cfg, reference=None, base=None):
    from .site import Site
    s = dict(cfg["site"])
    folder = Path(s.pop("folder"))
    if not folder.is_absolute() and base is not None:
        folder = (base / folder).resolve()
    data = {} if reference is not None else (cfg.get("data") or {})
    return Site.from_folder(folder, reference=reference, **s, **data)


def _out(a, cfg, base):
    if a.out:
        return Path(a.out)
    o = Path(cfg.get("output") or "results")
    return o if o.is_absolute() else (base / o).resolve()


def _json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _line(name, e):
    s = (f"{name}: accuracy {e['Accuracy']:.4f} | kappa {e['Kappa']:.4f}")
    if "Kappa_lo" in e:
        s += f" [{e['Kappa_lo']:.3f}, {e['Kappa_hi']:.3f}]"
    return s + f" | F1 class 0 {e['F1_0']:.4f} | F1 class 1 {e['F1_1']:.4f}"


def cmd_fit(a):
    from .model import HazardFuse
    cfg = _yaml(a.config)
    base = Path(a.config).resolve().parent
    out = _out(a, cfg, base)
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(cfg.get("model") or {})
    if a.smoke:
        settings.update(SMOKE)
    split = dict(cfg.get("split") or {})
    if "frac" in split:
        split["frac"] = tuple(split["frac"])
    site = _site(cfg, base=base)
    print(site)
    model = HazardFuse(seed=a.seed if a.seed is not None else cfg.get("seed", 42), **settings)
    model.fit(site, split=split)
    model.save(out / "HazardFuse")
    model.to_geotiffs(out)
    model.split_summary().to_csv(out / "split_summary.csv")
    model.history_.to_csv(out / "history.csv", index=False)
    scores = {s: model.evaluate(split=s) for s in ("train", "val", "test") if model.masks_[s].any()}
    _json(scores, out / "metrics.json")
    model.report().to_csv(out / "metrics.csv")
    model.confusion_matrix(split="test").to_csv(out / "confusion_matrix_test.csv")
    if model.cfg["band_attention"] and model.cfg["center_branch"]:
        model.band_attention(split="test").to_csv(out / "band_attention.csv", index=False)
    print(f"Saved to {out}: HazardFuse/, HazardFuse_score.tif, HazardFuse_class.tif, metrics.json, metrics.csv")
    if "test" in scores:
        print(_line("test", scores["test"]))


def cmd_predict(a):
    from .model import HazardFuse
    model = HazardFuse.load(a.model)
    cfg = _yaml(a.site)
    base = Path(a.site).resolve().parent
    site = _site(cfg, reference=model.schema, base=base)
    print(site)
    out = _out(a, cfg, base)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(rule=a.rule, prevalence=a.prevalence, normalisation=a.normalisation)
    paths = model.to_geotiffs(out, site=site, **kw)
    print("Written:", ", ".join(str(p) for p in paths))
    if site.Y is not None:
        e = model.evaluate(site=site, **kw)
        _json(e, out / "metrics.json")
        print(_line(site.name, e))


def cmd_info(a):
    from .model import HazardFuse
    print(json.dumps(HazardFuse.load(a.model, verbose=False).summary(), indent=2, default=str))


def main(argv=None):
    p = argparse.ArgumentParser(prog="hazardfuse", description="HazardFuse: band attention and spatial embedding "
                                "fusion for hazard mapping")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit on a labelled site and write the model, maps and scores")
    f.add_argument("config"); f.add_argument("--out"); f.add_argument("--seed", type=int)
    f.add_argument("--smoke", action="store_true", help="two epochs: checks the pipeline in minutes")
    f.set_defaults(func=cmd_fit)
    q = sub.add_parser("predict", help="map hazard at a site with a fitted model")
    q.add_argument("model", help="folder written by `hazardfuse fit` (or HazardFuse.save)")
    q.add_argument("site"); q.add_argument("--out")
    q.add_argument("--rule", default="source_cut", choices=["source_cut", "prevalence", "raw"])
    q.add_argument("--prevalence", type=float, help="expected class-1 share at the site (rule prevalence)")
    q.add_argument("--normalisation", default="source", choices=["source", "target"])
    q.set_defaults(func=cmd_predict)
    i = sub.add_parser("info", help="settings, size and scores of a saved model")
    i.add_argument("model")
    i.set_defaults(func=cmd_info)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
