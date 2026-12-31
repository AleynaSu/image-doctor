"""Yarım-yarım çapraz doğrulama: eşikler ve reçete kuralları yalnızca eğitim yarısından çıkarılır, diğer yarıda test edilir.

Yayındaki THRESHOLDS ve RULES kullanılmaz ve değiştirilmez; bu yalnızca bir değerlendirmedir.
Görüntüler sabit seed ile görüntü bazında ikiye bölünür (12/12). A'dan öğren -> B'de test, B'den öğren -> A'da test.
Girdi: results/features.csv (teşhis özellikleri) ve results/experiment_results.csv (her yapılandırmanın PSNR'ı).
Bir görüntüye reçete uygulamak = deneydeki o (yöntem, parametre) satırının PSNR'ını okumaktır; deney her adayı
aynı görüntü ve aynı seed ile zaten hesapladı (src.compare aynı sayıları canlı hesapla doğrular).

Çalıştırma:  python -m src.crossval
Çıktılar:    results/crossval.csv (ölçüler), results/crossval_fits.csv (öğrenilen eşikler, kurallar, bölme)
"""
import numpy as np
import pandas as pd

from src import degradations, diagnosis, experiments, recipe

SPLIT_SEED = 0
N_REPEATS = 100  # ek sağlamlık kontrolü: farklı rastgele bölmeler (seed 0..99; seed 0 resmî bölmedir)
STRATEGIES = ("none", "fixed_median3", "recipe", "oracle")
RES = experiments.ROOT / "results"
CROSSVAL_CSV = RES / "crossval.csv"
FITS_CSV = RES / "crossval_fits.csv"
FEATURES_CSV = RES / "features.csv"


def split_images(images, seed=SPLIT_SEED):
    """Görüntü adlarını sabit seed ile iki eşit yarıya böler (tek sayıda ise B bir fazla). (A, B), her biri sıralı."""
    names = sorted(set(images))
    perm = np.random.default_rng(seed).permutation(len(names))
    half = len(names) // 2
    return sorted(names[i] for i in perm[:half]), sorted(names[i] for i in perm[half:])


def fit(features, results, images):
    """Yalnızca `images` üzerinden eşik ve kural öğrenir. (eşikler, kurallar, bu yarıdaki en iyi sabit yapılandırma)."""
    f = features[features["image"].isin(images)]
    r = results[results["image"].isin(images)]
    thresholds = diagnosis.fit_thresholds(f)
    rules, _ = recipe.derive_rules(r)
    _, fixed_cfg = experiments.summarize(r)
    return thresholds, rules, fixed_cfg


def evaluate(features, results, images, thresholds, rules):
    """`images` üzerinde: öğrenilmiş eşiklerle teşhis, öğrenilmiş kurallarla reçete, PSNR'lar. Satır = görüntü x koşul."""
    key = ["image", "degradation", "level"]
    by_cfg = results.set_index(key + ["method", "param"])["psnr"]
    none = results[results["method"] == "none"].set_index(key)["psnr"]
    fixed = results[(results["method"] == "Medyan") & (results["param"] == "ksize=3")].set_index(key)["psnr"]
    oracle = results.groupby(key)["psnr"].max()  # her görüntü ve koşul için en iyi aday (hiçbir şey dahil)
    rows = []
    for r in features[features["image"].isin(images)].to_dict("records"):
        pred_kind, pred_level = diagnosis.diagnose_features(r, thresholds)
        rule = recipe.prescribe(pred_kind, pred_level, rules)
        row = {"image": r["image"], "degradation": r["degradation"], "level": r["level"],
               "pred_kind": pred_kind, "pred_level": pred_level, "config": recipe.rule_text(rule) or "-"}
        if r["degradation"] != "clean":  # temiz görüntü deneyde yok: PSNR yalnızca bozulmuş koşullarda
            k = (r["image"], r["degradation"], r["level"])
            row["psnr_none"], row["psnr_fixed_median3"], row["psnr_oracle"] = none[k], fixed[k], oracle[k]
            row["psnr_recipe"] = none[k] if rule is None else by_cfg[k + (rule.method, f"{rule.param}={rule.value:g}")]
        rows.append(row)
    return pd.DataFrame(rows)


def metric_rows(scheme, ev):
    """Değerlendirme tablosundan (scheme, group, metric, value, n) satırları."""
    rows = []

    def add(group, metric, value, n):
        rows.append({"scheme": scheme, "group": group, "metric": metric, "value": float(value), "n": int(n)})

    kind_ok = ev["degradation"] == ev["pred_kind"]
    add("all", "type_accuracy", kind_ok.mean(), len(ev))
    add("all", "type_level_accuracy", (kind_ok & (ev["level"] == ev["pred_level"])).mean(), len(ev))
    deg = ev[ev["degradation"] != "clean"]
    typed = deg[deg["degradation"] == deg["pred_kind"]]
    add("all", "level_accuracy_given_type", (typed["level"] == typed["pred_level"]).mean(), len(typed))
    for kind in diagnosis.KINDS:
        sub = ev[ev["degradation"] == kind]
        add(kind, "type_recall", (sub["pred_kind"] == kind).mean(), len(sub))
    for group, sub in [("all", deg)] + [(k, deg[deg["degradation"] == k]) for k in degradations.SEVERITIES]:
        m = {s: sub[f"psnr_{s}"].mean() for s in STRATEGIES}
        for s in STRATEGIES:
            add(group, f"psnr_{s}", m[s], len(sub))
        add(group, "gain_recipe_vs_fixed", m["recipe"] - m["fixed_median3"], len(sub))
        add(group, "gain_recipe_vs_none", m["recipe"] - m["none"], len(sub))
        add(group, "gap_oracle_vs_recipe", m["oracle"] - m["recipe"], len(sub))
    return rows


def fit_rows(fit_on, thresholds, rules, fixed_cfg, images=None):
    rows = []
    for key, vals in thresholds.items():
        for i, v in enumerate(vals):
            rows.append({"fit_on": fit_on, "kind": "threshold", "name": f"{key}[{i}]", "value": f"{v:.6g}"})
    for r in sorted(rules, key=lambda r: (r.kind, r.levels)):
        rows.append({"fit_on": fit_on, "kind": "rule", "name": f"{r.kind} L{recipe._levels_text(r.levels)}",
                     "value": recipe.rule_text(r)})
    rows.append({"fit_on": fit_on, "kind": "fixed_config", "name": "best_single_config", "value": fixed_cfg})
    if images is not None:
        rows.append({"fit_on": fit_on, "kind": "split", "name": "images", "value": " ".join(images)})
    return rows


def cross_validate(features, results, seed=SPLIT_SEED):
    """Tek bölme için: (ölçü satırları, öğrenme satırları, birleşik değerlendirme tablosu)."""
    names = sorted(features["image"].unique())
    a, b = split_images(names, seed)
    metrics, fits, evs = [], [], []
    for tag, train, test in (("A_to_B", a, b), ("B_to_A", b, a)):
        thr, rules, fixed_cfg = fit(features, results, train)
        ev = evaluate(features, results, test, thr, rules)
        evs.append(ev)
        metrics += metric_rows(tag, ev)
        fits += fit_rows(f"train_{tag[0]}", thr, rules, fixed_cfg, train)
    pooled = pd.concat(evs, ignore_index=True)
    metrics += metric_rows("crossval", pooled)
    return metrics, fits, pooled


def in_sample(features, results):
    """Karşılaştırma için: aynı yöntemle 24 görüntünün tamamından öğren, aynı 24 görüntüde test et (iyimser)."""
    names = sorted(features["image"].unique())
    thr, rules, fixed_cfg = fit(features, results, names)
    ev = evaluate(features, results, names, thr, rules)
    return metric_rows("in_sample", ev), fit_rows("train_all", thr, rules, fixed_cfg), ev


def repeated(features, results, n=N_REPEATS):
    """Ek sağlamlık: n farklı rastgele bölmenin her biri için birleşik ölçüler; ortalama, std, min, maks ve kazanma payı."""
    keep = ("type_accuracy", "type_level_accuracy", "psnr_fixed_median3", "psnr_recipe", "psnr_oracle", "gain_recipe_vs_fixed")
    per_split = []
    for seed in range(n):
        m, _, _ = cross_validate(features, results, seed)
        per_split.append({r["metric"]: r["value"] for r in m if r["scheme"] == "crossval" and r["group"] == "all"})
    df = pd.DataFrame(per_split)
    rows = []
    for metric in keep:
        for stat, v in (("mean", df[metric].mean()), ("sd", df[metric].std(ddof=1)), ("min", df[metric].min()), ("max", df[metric].max())):
            rows.append({"scheme": "repeat", "group": "all", "metric": f"{metric}_{stat}", "value": float(v), "n": n})
    rows.append({"scheme": "repeat", "group": "all", "metric": "recipe_beats_fixed_share",
                 "value": float((df["gain_recipe_vs_fixed"] > 0).mean()), "n": n})
    return rows


def published_fit_rows():
    """Yayındaki (24 görüntüden çıkmış, elle yuvarlanmış) eşikler ve kurallar; karşılaştırma için."""
    return fit_rows("published", diagnosis.THRESHOLDS, recipe.RULES, "Medyan ksize=3")


def main():
    features = pd.read_csv(FEATURES_CSV)
    results = pd.read_csv(experiments.RESULTS_CSV)
    m_in, f_in, _ = in_sample(features, results)
    m_cv, f_cv, pooled = cross_validate(features, results)
    m_rep = repeated(features, results)
    metrics = pd.DataFrame(m_in + m_cv + m_rep)
    fits = pd.DataFrame(published_fit_rows() + f_in + f_cv)
    metrics.to_csv(CROSSVAL_CSV, index=False, float_format="%.6f")
    fits.to_csv(FITS_CSV, index=False)

    pd.set_option("display.width", 200)
    sel = ["type_accuracy", "type_level_accuracy", "level_accuracy_given_type",
           "psnr_none", "psnr_fixed_median3", "psnr_recipe", "psnr_oracle", "gain_recipe_vs_fixed"]
    t = metrics[(metrics["group"] == "all") & metrics["metric"].isin(sel) & (metrics["scheme"] != "repeat")]
    piv = t.pivot(index="metric", columns="scheme", values="value").loc[sel][["in_sample", "A_to_B", "B_to_A", "crossval"]]
    print(f"Bölme (seed {SPLIT_SEED}): A={len(split_images(features['image'])[0])} görüntü, B={len(split_images(features['image'])[1])}\n")
    print(piv.round(4).to_string())
    rep = metrics[metrics["scheme"] == "repeat"].set_index("metric")["value"]
    print(f"\n{N_REPEATS} rastgele bölme: reçete sabit yöntemden iyi olan bölme payı = {rep['recipe_beats_fixed_share']:.2f}")
    for k in ("type_accuracy", "type_level_accuracy", "psnr_recipe", "gain_recipe_vs_fixed"):
        print(f"  {k}: ort. {rep[k + '_mean']:.4f}, std {rep[k + '_sd']:.4f}, aralık [{rep[k + '_min']:.4f}, {rep[k + '_max']:.4f}]")
    print(f"\n-> {CROSSVAL_CSV}, {FITS_CSV}")


if __name__ == "__main__":
    main()
