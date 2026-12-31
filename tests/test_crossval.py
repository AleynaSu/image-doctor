import pandas as pd
import pytest

from src import crossval as cv
from src import diagnosis as dg
from src import experiments as ex
from src import recipe
from src.recipe import Rule

KINDS4 = ("gaussian_noise", "salt_pepper", "gaussian_blur", "low_contrast")
BASE = {"impulse_ext_ratio": 0.0, "blur_ratio": 0.03, "noise_sigma": 3.0, "dyn_range": 200.0}  # temiz-benzeri
TYPICAL = {  # (tür, şiddet) -> bu sınıfı tipik kılan özellik değeri
    ("clean", 0): {},
    ("salt_pepper", 1): {"impulse_ext_ratio": 0.012}, ("salt_pepper", 2): {"impulse_ext_ratio": 0.030},
    ("salt_pepper", 3): {"impulse_ext_ratio": 0.060},
    ("gaussian_blur", 1): {"blur_ratio": 0.2}, ("gaussian_blur", 2): {"blur_ratio": 0.5}, ("gaussian_blur", 3): {"blur_ratio": 0.85},
    ("gaussian_noise", 1): {"noise_sigma": 7.0}, ("gaussian_noise", 2): {"noise_sigma": 16.0}, ("gaussian_noise", 3): {"noise_sigma": 30.0},
    ("low_contrast", 1): {"dyn_range": 150.0}, ("low_contrast", 2): {"dyn_range": 100.0}, ("low_contrast", 3): {"dyn_range": 50.0},
}
# Bu tipik değerlerden elle hesaplanan beklenen eşikler (ardışık sınıf değerlerinin orta noktaları)
EXPECTED = {
    "impulse_ext_ratio": (0.006, 0.021, 0.045),  # (0+0.012)/2, (0.012+0.030)/2, (0.030+0.060)/2
    "blur_ratio": (0.115, 0.35, 0.675),  # (0.03+0.2)/2, (0.2+0.5)/2, (0.5+0.85)/2
    "noise_sigma": (5.0, 11.5, 23.0),  # (3+7)/2, (7+16)/2, (16+30)/2
    "dyn_range": (175.0, 125.0, 75.0),  # (150+200)/2, (100+150)/2, (50+100)/2
}


def f_table(images, overrides=None):
    rows = []
    for img in images:
        for (kind, lvl), over in TYPICAL.items():
            r = {**BASE, **over, **(overrides or {}).get((img, kind, lvl), {})}
            rows.append({"image": img, "degradation": kind, "level": lvl, **r})
    return pd.DataFrame(rows)


def r_table(images, offsets=None):
    """Gerçek ızgara gibi her yapılandırma her koşulda var. Her bozulmanın bir 'şampiyonu' (M_<tür> p=1) kendi
    türünde 30 dB, başka türlerde 15 dB; hiçbir şey 10, Medyan k=3 12, Other 20. En iyi tek yapılandırma: Other (20)."""
    rows = []
    for img in images:
        off = (offsets or {}).get(img, 0.0)
        for kind in KINDS4:
            for lvl in (1, 2, 3):
                cfgs = [("none", "-", 10), ("Medyan", "ksize=3", 12), ("Other", "q=1", 20)]
                cfgs += [(f"M_{k}", "p=1", 30 if k == kind else 15) for k in KINDS4]
                for method, param, v in cfgs:
                    rows.append(dict(image=img, degradation=kind, level=lvl, method=method, param=param, psnr=v + off, ssim=0.5))
    return pd.DataFrame(rows)


# ---- eşik çıkarma ----
def test_best_threshold_hand_computed():
    assert dg.best_threshold([1, 2, 3], [4, 5]) == 3.5  # ayrışıyor: boşluğun orta noktası
    # çakışma: adaylar 2, 4, 5.5 -> hatalar 1, 2, 1. Eşitlikte en az hatalı adaylar [2, 5.5]'in ortadaki (len//2) elemanı
    assert dg.best_threshold([1, 5], [3, 6]) == 5.5
    assert dg.best_threshold([5, 1], [6, 3]) == 5.5  # sıra önemsiz
    # eşik değerinin kendisi üst gruba aittir (>=)
    assert dg.best_threshold([1, 2], [2.0, 3.0]) in (1.5, 2.5)


def test_best_threshold_rejects_degenerate_input():
    with pytest.raises(ValueError):
        dg.best_threshold([], [1.0])
    with pytest.raises(ValueError):
        dg.best_threshold([2.0, 2.0], [2.0])


def test_fit_thresholds_hand_computed_midpoints():
    got = dg.fit_thresholds(f_table(["a1", "a2"]))
    for key, expected in EXPECTED.items():
        assert got[key] == pytest.approx(expected), key


def test_fitted_thresholds_classify_their_own_training_classes():
    thr = dg.fit_thresholds(f_table(["a1"]))
    for (kind, lvl), over in TYPICAL.items():
        assert dg.diagnose_features({**BASE, **over}, thr) == (kind, lvl)


def test_fit_thresholds_reproduces_published_ones_on_all_24_images():
    """Çıkarılan yöntem, yayındaki eşikleri üreten yöntemle aynı mı? (yayındaki hassasiyette yuvarlayınca)"""
    if not cv.FEATURES_CSV.exists():
        pytest.skip("results/features.csv yok")
    fit = dg.fit_thresholds(pd.read_csv(cv.FEATURES_CSV))
    decimals = {"impulse_ext_ratio": 4, "blur_ratio": 3, "noise_sigma": 2, "dyn_range": 1}
    for key, pub in dg.THRESHOLDS.items():
        assert tuple(round(v, decimals[key]) for v in fit[key]) == pytest.approx(pub), key


def test_diagnose_features_default_thresholds_unchanged_and_custom_ones_respected():
    f = {**BASE, "noise_sigma": 7.0}
    assert dg.diagnose_features(f) == dg.diagnose_features(f, dg.THRESHOLDS) == ("gaussian_noise", 1)
    custom = {**dg.THRESHOLDS, "noise_sigma": (8.0, 12.5, 22.14)}
    assert dg.diagnose_features(f, custom) == ("clean", 0)


def test_prescribe_with_custom_rules():
    rules = [Rule("salt_pepper", (1, 2, 3), "Gauss", "sigma", 2.0)]
    assert recipe.prescribe("salt_pepper", 2, rules).method == "Gauss"
    assert recipe.prescribe("gaussian_noise", 1, rules) is None  # özel kümede kural yok
    assert recipe.prescribe("salt_pepper", 2).method == "Medyan"  # varsayılan: yayındaki kurallar


# ---- bölme ----
def test_split_is_deterministic_balanced_disjoint_and_seed_dependent():
    names = [f"kodim{i:02d}" for i in range(1, 25)]
    a, b = cv.split_images(names)
    assert (len(a), len(b)) == (12, 12) and not set(a) & set(b) and set(a) | set(b) == set(names)
    assert (a, b) == cv.split_images(list(reversed(names)))  # girdi sırasından bağımsız
    assert (a, b) == cv.split_images(names, seed=cv.SPLIT_SEED)
    assert cv.split_images(names, seed=1) != (a, b)
    assert a == sorted(a) and b == sorted(b)


def test_documented_split_matches_committed_fits_csv():
    """Bölme CSV'ye de yazılır: numpy sürümü değişse bile belgelenen bölme ile kodun ürettiği aynı olmalı."""
    if not cv.FITS_CSV.exists():
        pytest.skip("crossval_fits.csv yok")
    fits = pd.read_csv(cv.FITS_CSV)
    split = fits[fits["kind"] == "split"].set_index("fit_on")["value"].str.split()
    a, b = cv.split_images([f"kodim{i:02d}" for i in range(1, 25)])
    assert list(split["train_A"]) == a and list(split["train_B"]) == b


# ---- değerlendirme: elle hesaplanmış senaryo ----
def test_fit_and_evaluate_use_only_training_half_and_match_hand_computation():
    # b1 (test): temiz görüntüde gürültü 5.5 -> A'dan öğrenilen eşik 5.0 ile 'gürültülü' sanılır (yayındaki 6.16 ile temiz bulunurdu);
    #            tuz-biber şiddet 1'de dürtü 0.0058 -> öğrenilen eşik 0.006'nın altında: 'temiz' sanılır (yayındaki 0.0053 ile bulunurdu).
    over = {("b1", "clean", 0): {"noise_sigma": 5.5}, ("b1", "salt_pepper", 1): {"impulse_ext_ratio": 0.0058}}
    feats, res = f_table(["a1", "a2", "b1"], over), r_table(["a1", "a2", "b1"], offsets={"b1": 1.0})
    thr, rules, fixed_cfg = cv.fit(feats, res, ["a1", "a2"])
    for key, expected in EXPECTED.items():  # b1'in değerleri eğitime sızsaydı eşikler kayardı
        assert thr[key] == pytest.approx(expected), key
    assert {(r.kind, r.levels, r.method) for r in rules} == {(k, (1, 2, 3), f"M_{k}") for k in KINDS4}
    assert fixed_cfg == "Other q=1"  # tüm koşullarda ortalaması en yüksek tek yapılandırma (20 > 18.75 > 12)

    ev = cv.evaluate(feats, res, ["b1"], thr, rules)
    assert len(ev) == 13 and set(ev["image"]) == {"b1"}
    sp1 = ev[(ev.degradation == "salt_pepper") & (ev.level == 1)].iloc[0]
    assert (sp1.pred_kind, sp1.pred_level, sp1.config) == ("clean", 0, "-")
    assert sp1.psnr_recipe == 11 == sp1.psnr_none  # temiz sanıldı: görüntüye dokunulmaz -> 'hiçbir şey' PSNR'ı (10 + b1 farkı 1)
    clean = ev[ev.degradation == "clean"].iloc[0]
    assert (clean.pred_kind, clean.pred_level) == ("gaussian_noise", 1)
    assert clean[["psnr_none", "psnr_recipe", "psnr_oracle"]].isna().all()  # temiz görüntü deneyde yok

    m = {(r["group"], r["metric"]): (r["value"], r["n"]) for r in cv.metric_rows("t", ev)}
    assert m[("all", "type_accuracy")] == (pytest.approx(11 / 13), 13)  # SP1 ve temiz yanlış
    assert m[("all", "type_level_accuracy")][0] == pytest.approx(11 / 13)
    assert m[("all", "level_accuracy_given_type")] == (pytest.approx(1.0), 11)  # türü doğru bulunan 11 bozulmuşta şiddet hep doğru
    assert m[("clean", "type_recall")][0] == 0.0 and m[("salt_pepper", "type_recall")][0] == pytest.approx(2 / 3)
    assert m[("all", "psnr_none")] == (pytest.approx(11.0), 12)
    assert m[("all", "psnr_fixed_median3")][0] == pytest.approx(13.0)
    assert m[("all", "psnr_oracle")][0] == pytest.approx(31.0)
    assert m[("all", "psnr_recipe")][0] == pytest.approx((11 * 31 + 11) / 12)  # 28.333.. + 1 = b1 farkıyla 29.333..
    assert m[("all", "gain_recipe_vs_fixed")][0] == pytest.approx((11 * 31 + 11) / 12 - 13)
    assert m[("salt_pepper", "psnr_recipe")][0] == pytest.approx((11 + 31 + 31) / 3)


def test_published_thresholds_would_have_given_different_answers_in_that_scenario():
    """Senaryonun ayırt edici olduğunu gösterir: yayındaki eşiklerle b1'in iki satırı doğru teşhis edilirdi."""
    assert dg.diagnose_features({**BASE, "noise_sigma": 5.5}) == ("clean", 0)
    assert dg.diagnose_features({**BASE, "impulse_ext_ratio": 0.0058})[0] == "salt_pepper"


def test_cross_validate_pools_both_directions_on_synthetic_data():
    images = [f"i{k}" for k in range(6)]
    feats, res = f_table(images), r_table(images)
    metrics, fits, pooled = cv.cross_validate(feats, res)
    assert len(pooled) == 6 * 13 and set(pooled["image"]) == set(images)  # her görüntü, onu görmemiş modelle bir kez test edildi
    a, b = cv.split_images(images)
    ev_a = pooled[pooled["image"].isin(a)]
    assert len(ev_a) == 3 * 13
    vals = {(r["scheme"], r["metric"]): r["value"] for r in metrics if r["group"] == "all"}
    assert vals[("crossval", "type_accuracy")] == 1.0 and vals[("crossval", "psnr_recipe")] == 30.0
    assert {r["kind"] for r in fits} == {"threshold", "rule", "fixed_config", "split"}


# ---- gerçek veride tutarlılık ----
def _real():
    if not (cv.FEATURES_CSV.exists() and ex.RESULTS_CSV.exists() and cv.CROSSVAL_CSV.exists()):
        pytest.skip("results CSV'leri yok")
    return pd.read_csv(cv.FEATURES_CSV), pd.read_csv(ex.RESULTS_CSV), pd.read_csv(cv.CROSSVAL_CSV)


def test_in_sample_row_reproduces_published_diagnosis_and_comparison_numbers():
    feats, res, csv = _real()
    row = lambda s, m, g="all": csv[(csv.scheme == s) & (csv.metric == m) & (csv.group == g)].value.iloc[0]
    _, _, summary = dg.confusion_matrices(feats)  # yayındaki eşiklerle
    assert row("in_sample", "type_accuracy") == pytest.approx(summary["tür_doğruluğu"], abs=1e-6)  # CSV 6 ondalık
    assert row("in_sample", "type_level_accuracy") == pytest.approx(summary["tür_ve_şiddet_doğruluğu"], abs=1e-6)
    comp = pd.read_csv(ex.ROOT / "results" / "compare.csv")
    comp = comp[(comp.degradation == "ALL_DEGRADED") & (comp.level.astype(str) == "all")].set_index("strategy").psnr
    for ours, theirs in (("none", "none"), ("fixed_median3", "fixed_median3"), ("recipe", "recipe"), ("oracle", "oracle")):
        assert row("in_sample", f"psnr_{ours}") == pytest.approx(comp[theirs], abs=1e-3)


def test_committed_crossval_csv_is_reproducible_and_internally_consistent():
    feats, res, csv = _real()
    m_cv, _, _ = cv.cross_validate(feats, res)
    got = {(r["scheme"], r["group"], r["metric"]): r["value"] for r in m_cv}
    want = csv[csv.scheme.isin(["A_to_B", "B_to_A", "crossval"])].set_index(["scheme", "group", "metric"])["value"]
    assert len(want) == len(got)
    for k, v in want.items():
        assert got[k] == pytest.approx(v, abs=1e-5), k
    # eşit boyutlu yarılar: birleşik doğruluk ve ortalama PSNR, iki yönün ortalamasıdır
    for metric in ("type_accuracy", "type_level_accuracy", "psnr_recipe", "psnr_oracle"):
        a, b, pooled = (want[(s, "all", metric)] for s in ("A_to_B", "B_to_A", "crossval"))
        assert pooled == pytest.approx((a + b) / 2, abs=1e-5), metric
    # değerlendirilmeyen ölçüler eğitimden bağımsız: hiçbir şey ve oracle, aynı görüntülerde aynı
    for metric in ("psnr_none", "psnr_oracle"):
        assert want[("crossval", "all", metric)] == pytest.approx(csv[(csv.scheme == "in_sample") & (csv.metric == metric) & (csv.group == "all")].value.iloc[0], abs=1e-5)


def test_cross_validation_is_not_better_than_in_sample_on_diagnosis():
    _, _, csv = _real()
    g = lambda s, m: csv[(csv.scheme == s) & (csv.metric == m) & (csv.group == "all")].value.iloc[0]
    assert g("crossval", "type_accuracy") <= g("in_sample", "type_accuracy") + 1e-9
    assert g("crossval", "type_level_accuracy") <= g("in_sample", "type_level_accuracy") + 1e-9
    assert g("crossval", "psnr_recipe") <= g("in_sample", "psnr_recipe") + 1e-9


def test_repeated_splits_summary_structure_small():
    feats, res = f_table([f"i{k}" for k in range(6)]), r_table([f"i{k}" for k in range(6)])
    rows = cv.repeated(feats, res, n=3)
    names = {r["metric"] for r in rows}
    assert "recipe_beats_fixed_share" in names and "psnr_recipe_mean" in names and "gain_recipe_vs_fixed_sd" in names
    assert all(r["n"] == 3 and r["scheme"] == "repeat" for r in rows)
    share = next(r["value"] for r in rows if r["metric"] == "recipe_beats_fixed_share")
    assert share == 1.0  # sentetik veride reçete her bölmede sabit yöntemden (30 > 12) iyi
