import numpy as np
import pandas as pd
import pytest
from skimage import data

from src import degradations as d
from src import diagnosis as dg
from src import experiments as ex


def feat(**over):
    """Temiz-benzeri özellik sözlüğü; istenenler değiştirilir."""
    f = {"impulse_ext_ratio": 0.0, "blur_ratio": 0.03, "noise_sigma": 3.0, "dyn_range": 200.0}
    f.update(over)
    return f


def test_clean_like_features_are_clean():
    assert dg.diagnose_features(feat()) == ("clean", 0)


@pytest.mark.parametrize("key, values, kind", [
    ("impulse_ext_ratio", (0.0053, 0.0205, 0.0450), "salt_pepper"),
    ("blur_ratio", (0.078, 0.338, 0.717), "gaussian_blur"),
    ("noise_sigma", (6.16, 12.50, 22.14), "gaussian_noise"),
])
def test_threshold_edges_for_increasing_features(key, values, kind):
    """Eşik değerinin kendisi üst sınıfa girer (>=); hemen altı alt sınıfa."""
    lo = {"impulse_ext_ratio": 0.0, "blur_ratio": 0.03, "noise_sigma": 3.0}[key]
    eps = 1e-9
    assert dg.diagnose_features(feat(**{key: values[0] - eps}))[0] != kind
    assert dg.diagnose_features(feat(**{key: values[0]})) == (kind, 1)
    assert dg.diagnose_features(feat(**{key: values[1] - eps})) == (kind, 1)
    assert dg.diagnose_features(feat(**{key: values[1]})) == (kind, 2)
    assert dg.diagnose_features(feat(**{key: values[2] - eps})) == (kind, 2)
    assert dg.diagnose_features(feat(**{key: values[2]})) == (kind, 3)
    assert dg.diagnose_features(feat(**{key: lo})) == ("clean", 0)


def test_low_contrast_edges_are_strict_less_than():
    # dyn_range küçüldükçe şiddet artar; eşiğin kendisi üst (daha hafif) sınıfta kalır
    assert dg.diagnose_features(feat(dyn_range=175.5)) == ("clean", 0)
    assert dg.diagnose_features(feat(dyn_range=175.4)) == ("low_contrast", 1)
    assert dg.diagnose_features(feat(dyn_range=122.5)) == ("low_contrast", 1)
    assert dg.diagnose_features(feat(dyn_range=122.4)) == ("low_contrast", 2)
    assert dg.diagnose_features(feat(dyn_range=77.0)) == ("low_contrast", 2)
    assert dg.diagnose_features(feat(dyn_range=76.9)) == ("low_contrast", 3)


def test_decision_order():
    # dürtü her şeyden önce; bulanıklık gürültüden önce; gürültü düşük kontrastan önce
    assert dg.diagnose_features(feat(impulse_ext_ratio=0.03, blur_ratio=0.9, noise_sigma=30, dyn_range=50))[0] == "salt_pepper"
    assert dg.diagnose_features(feat(blur_ratio=0.5, noise_sigma=30, dyn_range=50))[0] == "gaussian_blur"
    assert dg.diagnose_features(feat(noise_sigma=30, dyn_range=50))[0] == "gaussian_noise"


# ---- açıklama (Neden) ----
def test_explain_clean():
    assert dg.explain(feat()) == "hiçbir özellik eşiği aşmadı."


@pytest.mark.parametrize("over, expected", [
    (dict(impulse_ext_ratio=0.0100), "dürtü oranı %1.00, tuz-biber eşiğini (%0.53) aştı; %0.53–%2.05 aralığında olduğu için şiddet 1."),
    (dict(impulse_ext_ratio=0.0304), "dürtü oranı %3.04, tuz-biber eşiğini (%0.53) aştı; %2.05–%4.50 aralığında olduğu için şiddet 2."),
    (dict(impulse_ext_ratio=0.0600), "dürtü oranı %6.00, tuz-biber eşiğini (%0.53) aştı; %4.50 ve üzerinde olduğu için şiddet 3."),
    (dict(blur_ratio=0.566), "bulanıklık oranı 0.566, bulanıklık eşiğini (0.078) aştı; 0.338–0.717 aralığında olduğu için şiddet 2."),
    (dict(noise_sigma=7.0), "gürültü tahmini 7.0, gürültü eşiğini (6.16) aştı; 6.16–12.5 aralığında olduğu için şiddet 1."),
    (dict(noise_sigma=28.4), "gürültü tahmini 28.4, gürültü eşiğini (6.16) aştı; 22.14 ve üzerinde olduğu için şiddet 3."),
    (dict(dyn_range=174.0), "kontrast aralığı 174, düşük kontrast eşiğinin (175.5) altında kaldı; 122.5–175.5 aralığında olduğu için şiddet 1."),
    (dict(dyn_range=100.0), "kontrast aralığı 100, düşük kontrast eşiğinin (175.5) altında kaldı; 77–122.5 aralığında olduğu için şiddet 2."),
    (dict(dyn_range=50.0), "kontrast aralığı 50, düşük kontrast eşiğinin (175.5) altında kaldı; 77'nin altında olduğu için şiddet 3."),
])
def test_explain_sentences_hand_written(over, expected):
    assert dg.explain(feat(**over)) == expected


def test_explain_always_agrees_with_diagnosis_over_a_sweep():
    """Açıklamadaki şiddet ve temiz/değil bilgisi, her değerde kural ağacının çıktısıyla aynı olmalı."""
    sweeps = {"impulse_ext_ratio": np.linspace(0, 0.09, 91), "blur_ratio": np.linspace(0, 1, 101),
              "noise_sigma": np.linspace(0, 40, 161), "dyn_range": np.linspace(255, 0, 256)}
    for key, values in sweeps.items():
        for v in values:
            f = feat(**{key: float(v)})
            kind, level = dg.diagnose_features(f)
            text = dg.explain(f)
            if kind == "clean":
                assert text == "hiçbir özellik eşiği aşmadı.", (key, v)
            else:
                assert text.endswith(f"şiddet {level}."), (key, v, text)


# ---- eşiğe yakınlık ----
def test_near_thresholds_empty_when_far():
    assert dg.near_thresholds(feat()) == []
    assert dg.near_thresholds(feat(noise_sigma=10.0)) == []  # 6.16'dan %62, 12.5'ten %20 uzak


def test_near_thresholds_reports_deciding_feature_with_values():
    near = dg.near_thresholds(feat(noise_sigma=6.5))  # gürültü şiddet 1, alt sınır 6.16: %5.5
    assert [(n, v, t) for n, v, t, _ in near] == [("gürültü tahmini", "6.5", "6.16")]
    assert near[0][3] == pytest.approx(abs(6.5 - 6.16) / 6.16)


def test_near_thresholds_margin_is_ten_percent_exclusive_side():
    assert dg.near_thresholds(feat(noise_sigma=6.16 * 1.099))
    assert not dg.near_thresholds(feat(noise_sigma=6.16 * 1.101))


def test_near_thresholds_uses_both_bounds_of_the_chosen_level():
    # şiddet 2 aralığı 12.5–22.14: üst sınıra %2.9 yakın
    near = dg.near_thresholds(feat(noise_sigma=21.5))
    assert [(n, t) for n, _, t, _ in near] == [("gürültü tahmini", "22.14")]
    # şiddet 3'ün üst sınırı yok: yalnızca alt sınır (22.14) sayılır
    assert [t for _, _, t, _ in dg.near_thresholds(feat(noise_sigma=23.0))] == ["22.14"]
    assert dg.near_thresholds(feat(noise_sigma=100.0)) == []


def test_near_thresholds_ignores_non_deciding_features():
    # gürültü şiddet 1 teşhisi; dürtü oranı eşiğe %5.7 yakın ama karar vermedi
    assert dg.near_thresholds(feat(noise_sigma=10.0, impulse_ext_ratio=0.0050)) == []


def test_near_thresholds_clean_checks_all_four_detection_thresholds():
    near = dg.near_thresholds(feat(noise_sigma=6.0, dyn_range=180.0))  # temiz; ikisi de %2.6 ve %2.5 yakın
    assert dg.diagnose_features(feat(noise_sigma=6.0, dyn_range=180.0)) == ("clean", 0)
    assert sorted(n for n, *_ in near) == ["gürültü tahmini", "kontrast aralığı"]


def test_near_thresholds_low_contrast_value_text():
    near = dg.near_thresholds(feat(dyn_range=124.0))  # şiddet 1, alt sınır 122.5
    assert [(n, v, t) for n, v, t, _ in near] == [("kontrast aralığı", "124", "122.5")]


def test_threshold_tables_are_ordered():
    for key in ("impulse_ext_ratio", "blur_ratio", "noise_sigma"):
        a, b, c = dg.THRESHOLDS[key]
        assert a < b < c
    a, b, c = dg.THRESHOLDS["dyn_range"]
    assert a > b > c


def test_confusion_matrices_hand_computed():
    df = pd.DataFrame({
        "degradation": ["clean", "clean", "gaussian_noise", "gaussian_noise", "gaussian_blur"],
        "level": [0, 0, 1, 2, 3],
        "pred_kind": ["clean", "low_contrast", "gaussian_noise", "gaussian_noise", "gaussian_noise"],
        "pred_level": [0, 1, 1, 3, 1],
    })
    ct, cl, s = dg.confusion_matrices(df)
    assert ct.loc["clean", "clean"] == 1 and ct.loc["clean", "low_contrast"] == 1
    assert ct.loc["gaussian_noise", "gaussian_noise"] == 2 and ct.loc["gaussian_blur", "gaussian_noise"] == 1
    assert ct.values.sum() == 5
    # şiddet matrisi: yalnızca türü doğru bulunan bozulmuşlar (iki gürültü satırı)
    assert cl.loc[1, 1] == 1 and cl.loc[2, 3] == 1 and cl.values.sum() == 2
    assert s["tür_doğruluğu"] == pytest.approx(3 / 5)
    assert s["tür_ve_şiddet_doğruluğu"] == pytest.approx(2 / 5)
    assert s["şiddet_doğruluğu_tür_doğruyken"] == pytest.approx(1 / 2)


@pytest.mark.parametrize("kind", ["gaussian_noise", "salt_pepper", "gaussian_blur", "low_contrast"])
def test_diagnose_type_on_unseen_image(kind):
    """Eşikler Kodak24'ten çıkarıldı; skimage örnekleri bağımsızdır (şiddet 2: türü doğru bulmalı)."""
    for name in ("astronaut", "coffee", "chelsea"):
        img = getattr(data, name)()
        got = dg.diagnose(d.degrade(img, kind, 2, seed=0))
        print(f"\n  [{name}/{kind} L2] teşhis={got}")
        assert got[0] == kind


def test_diagnose_matches_feature_pipeline():
    img = d.degrade(data.astronaut(), "gaussian_noise", 3, seed=0)
    assert dg.diagnose(img) == dg.diagnose_features(dg.features(img))


def test_regression_on_committed_kodak_features():
    """Eşik değişirse haberdar olmak için (iyimser ölçüm; bağımsız doğruluk değil)."""
    path = ex.ROOT / "results" / "features.csv"
    if not path.exists():
        pytest.skip("results/features.csv yok")
    ct, cl, s = dg.confusion_matrices(pd.read_csv(path))
    print(f"\n  [Kodak24] {s}")
    # bozulmuş 288 görüntünün hepsinde tür doğru bulunuyor (ölçülen); hatalar yalnızca temiz sınıfta
    degraded_correct = sum(ct.loc[k, k] for k in dg.KINDS if k != "clean")
    assert degraded_correct == 288
    assert s["tür_doğruluğu"] >= 0.98
    assert s["tür_ve_şiddet_doğruluğu"] >= 0.96


# ---- renk gürültüsü yolu ----
def test_chroma_noise_threshold_edge_and_decision_order():
    thr = dg.CHROMA_NOISE_THRESHOLD
    eps = 1e-9
    quiet = {"noise_sigma": 3.0, "dyn_range": 50.0}  # parlaklık gürültüsü düşük, kontrast düşük
    assert dg.diagnose_features(feat(chroma_noise=thr - eps, **quiet))[0] == "low_contrast"
    assert dg.diagnose_features(feat(chroma_noise=thr, **quiet)) == ("gaussian_noise", 1)  # eşik dahil
    # dürtü ve bulanıklık yine önce gelir, renk gürültüsü düşük kontrastın önüne geçer
    assert dg.diagnose_features(feat(chroma_noise=9, impulse_ext_ratio=0.03))[0] == "salt_pepper"
    assert dg.diagnose_features(feat(chroma_noise=9, blur_ratio=0.5))[0] == "gaussian_blur"
    # özellik yoksa (eski sözlük) davranış değişmez
    assert dg.diagnose_features(feat(**quiet))[0] == "low_contrast"


def test_chroma_path_does_not_change_luma_noise_levels():
    # parlaklık yolu şiddeti belirler; renk gürültüsü yüksek olsa da şiddet 6,16/12,5/22,14 sınırlarından gelir
    assert dg.diagnose_features(feat(noise_sigma=15.0, chroma_noise=14.0)) == ("gaussian_noise", 2)
    assert dg.diagnose_features(feat(noise_sigma=2.0, chroma_noise=14.0)) == ("gaussian_noise", 1)


def test_explain_for_chroma_only_detection_does_not_claim_luma_threshold_exceeded():
    f = feat(noise_sigma=1.6, chroma_noise=2.5, dyn_range=60.0)
    text = dg.explain(f)
    assert text.startswith("renk gürültüsü 2.50, renk gürültüsü eşiğini (1.55) aştı")
    assert "aştı; 6.16" not in text and text.endswith("şiddet 1.")
    assert "gerçek kamera gürültüsünün belirtisi" in text


def test_near_thresholds_reports_chroma_feature():
    near = dg.near_thresholds(feat(noise_sigma=1.6, chroma_noise=1.60))  # eşiğe %3,2 uzak
    assert [n[0] for n in near] == ["renk gürültüsü"] and near[0][1:3] == ("1.60", "1.55")
    assert dg.near_thresholds(feat(noise_sigma=1.6, chroma_noise=3.0)) == []  # kararı veren özellik uzak
    # temiz teşhiste renk gürültüsü de bir tespit eşiği
    assert [n[0] for n in dg.near_thresholds(feat(chroma_noise=1.50))] == ["renk gürültüsü"]
