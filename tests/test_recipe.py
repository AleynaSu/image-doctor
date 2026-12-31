import cv2
import numpy as np
import pandas as pd
import pytest
from skimage import data

from src import degradations as d
from src import experiments as ex
from src import metrics as m
from src import methods, recipe
from src.recipe import Rule


def table(rows):
    """(kind, level, method, param, psnr) listesinden tek görüntülük sonuç tablosu."""
    return pd.DataFrame([dict(image="A", degradation=k, level=lv, method=me, param=p, psnr=v, ssim=0.5)
                         for k, lv, me, p, v in rows])


def test_rule_budget_and_validity():
    assert len(recipe.RULES) <= 6
    for r in recipe.RULES:
        assert r.method in methods.METHODS
        assert methods.METHODS[r.method]["param"] == r.param
        assert r.kind in d.SEVERITIES and set(r.levels) <= {1, 2, 3}
    # her (tür, şiddet) en çok bir kurala bağlı
    seen = [(r.kind, lv) for r in recipe.RULES for lv in r.levels]
    assert len(seen) == len(set(seen))


def test_constant_rules_match_derivation_from_experiment_csv():
    if not ex.RESULTS_CSV.exists():
        pytest.skip("deney sonuçları yok")
    rules, _ = recipe.derive_rules(pd.read_csv(ex.RESULTS_CSV))
    assert set(rules) == set(recipe.RULES)


def test_parse_config_handles_types_and_two_word_methods():
    assert recipe.parse_config("Medyan", "ksize=3") == ("Medyan", "ksize", 3)
    assert isinstance(recipe.parse_config("Medyan", "ksize=3")[2], int)
    assert recipe.parse_config("Bilateral", "sigma_color=150") == ("Bilateral", "sigma_color", 150.0)


def test_derive_rules_hand_computed_merging():
    # a: M x=1 her şiddette en iyi -> tek kural. b: x=2 (L1,L2), x=3 (L3) -> bölünürse kayıp 0
    rows = []
    for lv in (1, 2, 3):
        rows += [("a", lv, "none", "-", 10), ("a", lv, "M", "x=1", 20), ("a", lv, "M", "x=2", 15)]
    for lv, best in ((1, "x=2"), (2, "x=2"), (3, "x=3")):
        rows += [("b", lv, "none", "-", 10), ("b", lv, "M", "x=1", 10)]
        rows += [("b", lv, "M", p, 40 if p == best else 10) for p in ("x=2", "x=3")]
    df = table(rows)

    rules, regret = recipe.derive_rules(df, max_rules=3)
    assert regret == pytest.approx(0.0)
    assert set(rules) == {Rule("a", (1, 2, 3), "M", "x", 1.0), Rule("b", (1, 2), "M", "x", 2.0), Rule("b", (3,), "M", "x", 3.0)}

    # bütçe 2: b tek kurala zorlanır; en iyi birleşik: x=2 (kayıp: L3'te 40-10 = 30)
    rules2, regret2 = recipe.derive_rules(df, max_rules=2)
    assert regret2 == pytest.approx(30.0)
    assert set(rules2) == {Rule("a", (1, 2, 3), "M", "x", 1.0), Rule("b", (1, 2, 3), "M", "x", 2.0)}


def test_derive_rules_skips_kind_where_doing_nothing_is_best():
    rows = []
    for lv in (1, 2, 3):
        rows += [("a", lv, "none", "-", 50), ("a", lv, "M", "x=1", 10)]
        rows += [("b", lv, "none", "-", 10), ("b", lv, "M", "x=1", 30)]
    rules, _ = recipe.derive_rules(table(rows), max_rules=1)
    assert rules == [Rule("b", (1, 2, 3), "M", "x", 1.0)]  # 'a' için kural yok ve bütçeden sayılmaz


def test_prescribe():
    assert recipe.prescribe("clean", 0) is None
    r = recipe.prescribe("salt_pepper", 2)
    assert (r.method, r.param, r.value) == ("Medyan", "ksize", 3)
    assert recipe.prescribe("gaussian_noise", 1).value != recipe.prescribe("gaussian_noise", 3).value
    assert recipe.prescribe("bilinmeyen", 1) is None


def test_apply_recipe_leaves_clean_diagnosed_image_untouched():
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    img[:, 32:] = 60
    img[:, :8] = 250  # geniş dinamik aralık, düz bölgeler: temiz teşhis
    out, diag, rule = recipe.apply_recipe(img)
    if diag == ("clean", 0):
        assert rule is None and np.array_equal(out, img) and out is not img


def test_rule_text_format():
    assert recipe.rule_text(None) is None
    assert recipe.rule_text(recipe.prescribe("salt_pepper", 1)) == "Medyan ksize=3"
    assert recipe.rule_text(recipe.prescribe("gaussian_noise", 3)) == "Bilateral sigma_color=150"


def test_analyze_with_reference_scores_match_independent_metrics():
    clean = data.astronaut()
    bad = d.degrade(clean, "gaussian_noise", 2, seed=0)
    res = recipe.analyze(bad, reference=clean)
    out = recipe.apply_recipe(bad)[0]
    assert res["kind"] == "gaussian_noise" and res["config"] == recipe.rule_text(res["rule"])
    assert np.array_equal(res["output"], out)
    assert res["scores"]["recipe"][0] == pytest.approx(m.psnr(clean, out))
    assert res["scores"]["none"][1] == pytest.approx(m.ssim(clean, bad))
    assert res["scores"]["fixed_median3"][0] == pytest.approx(m.psnr(clean, methods.median(bad, ksize=3)))
    assert "noref" not in res


def test_analyze_without_reference_gives_only_reference_free_metrics():
    bad = d.degrade(data.astronaut(), "salt_pepper", 2, seed=0)
    res = recipe.analyze(bad)
    assert "scores" not in res and set(res["noref"]) == {"before", "after"}
    assert set(res["noref"]["before"]) == {"sharpness", "contrast", "entropy"}
    assert res["noref"]["after"]["sharpness"] < res["noref"]["before"]["sharpness"]  # dürtüler keskinliği şişirir


def test_analyze_untouched_returns_equal_copy():
    img = data.astronaut()
    res = recipe.analyze(img, reference=img)
    assert res["untouched"] and res["config"] is None
    assert np.array_equal(res["output"], img) and res["output"] is not img
    assert res["scores"]["recipe"][0] == float("inf") and res["scores"]["recipe"][1] == pytest.approx(1.0)


def _gain_table():
    rows = []
    for img, none, med, sp_med, bil in (("A", 10, 12, 30, 30), ("B", 20, 14, 40, 40)):
        rows += [dict(image=img, degradation="salt_pepper", level=2, method="none", param="-", psnr=none, ssim=0.5),
                 dict(image=img, degradation="salt_pepper", level=2, method="Medyan", param="ksize=3", psnr=sp_med, ssim=0.5),
                 dict(image=img, degradation="gaussian_noise", level=1, method="none", param="-", psnr=none, ssim=0.5),
                 dict(image=img, degradation="gaussian_noise", level=1, method="Medyan", param="ksize=3", psnr=med, ssim=0.5),
                 dict(image=img, degradation="gaussian_noise", level=1, method="Bilateral", param="sigma_color=50", psnr=bil, ssim=0.5)]
    return pd.DataFrame(rows)


def test_expected_gain_hand_computed():
    df = _gain_table()
    sp = recipe.expected_gain(df, "salt_pepper", 2)  # kural Medyan k=3 = sabit yöntem: kazanç farkı 0
    assert sp["n"] == 2 and sp["none_psnr"] == 15 and sp["recipe_psnr"] == 35 and sp["fixed_psnr"] == 35
    assert sp["gain_none"] == 20 and sp["gain_fixed"] == 0
    gn = recipe.expected_gain(df, "gaussian_noise", 1)  # kural Bilateral σc=50
    assert (gn["none_psnr"], gn["fixed_psnr"], gn["recipe_psnr"]) == (15, 13, 35)
    assert gn["gain_none"] == 20 and gn["gain_fixed"] == 22


def test_expected_gain_none_for_clean_unknown_or_missing_rows():
    df = _gain_table()
    assert recipe.expected_gain(df, "clean", 0) is None
    assert recipe.expected_gain(df, "gaussian_blur", 1) is None  # tabloda yok
    assert recipe.expected_gain(df[df.method != "Bilateral"], "gaussian_noise", 1) is None  # reçete satırı yok


def test_expected_gain_matches_independent_computation_and_compare_csv():
    if not (ex.RESULTS_CSV.exists() and (ex.ROOT / "results" / "compare.csv").exists()):
        pytest.skip("results CSV'leri yok")
    res = pd.read_csv(ex.RESULTS_CSV)
    comp = pd.read_csv(ex.ROOT / "results" / "compare.csv")
    comp = comp[comp.level.astype(str) != "all"]
    for r in recipe.RULES:
        for lv in r.levels:
            got = recipe.expected_gain(res, r.kind, lv)
            piv = res[(res.degradation == r.kind) & (res.level == lv)].groupby(["method", "param"]).psnr.mean()
            cfg = (r.method, f"{r.param}={r.value:g}")
            assert got["recipe_psnr"] == pytest.approx(piv[cfg]) and got["none_psnr"] == pytest.approx(piv[("none", "-")])
            assert got["gain_fixed"] == pytest.approx(piv[cfg] - piv[("Medyan", "ksize=3")])
            # compare.csv'deki "gerçek etiketli reçete" ve "hiçbir şey" ortalamalarıyla da aynı
            c = comp[(comp.degradation == r.kind) & (comp.level.astype(str) == str(lv))].set_index("strategy").psnr
            assert got["recipe_psnr"] == pytest.approx(c["recipe_true_label"], abs=1e-3)
            assert got["none_psnr"] == pytest.approx(c["none"], abs=1e-3)
            assert got["fixed_psnr"] == pytest.approx(c["fixed_median3"], abs=1e-3)


def _selection_table():
    """Kurallara karşılık gelen küçük elle tablo: 2 görüntü (A, B), farklı yapılandırmalar.

    salt_pepper (kural: Medyan ksize=3, şiddet 1-3): 5 yapılandırma, 2 yöntem; Medyan 3 her şiddette en iyi.
    gaussian_noise L1 (kural: Bilateral σc=50, yalnız L1): 3 yapılandırma, 2 yöntem.
    gaussian_noise L2-L3 (kural: Bilateral σc=150): L2'de tek başına en iyisi Gauss σ=2 (35 dB), kural 30 dB;
        L3'te kural en iyi. Ortalamada Bilateral 150: (30+40)/2=35; Gauss 2: (35+20)/2=27,5 -> kural seçilir.
    """
    rows = []

    def add(kind, level, method, param, a, b):
        for img, v in (("A", a), ("B", b)):
            rows.append(dict(image=img, degradation=kind, level=level, method=method, param=param, psnr=v, ssim=0.5))

    for lv in (1, 2, 3):
        add("salt_pepper", lv, "none", "-", 10, 12)
        for meth, p, a, b in (("Medyan", "ksize=3", 30, 32), ("Medyan", "ksize=5", 28, 30), ("Medyan", "ksize=7", 26, 28),
                              ("Gauss", "sigma=1", 20, 22), ("Gauss", "sigma=2", 18, 20)):
            add("salt_pepper", lv, meth, p, a, b)
    add("gaussian_noise", 1, "none", "-", 10, 10)
    add("gaussian_noise", 1, "Bilateral", "sigma_color=50", 33, 35)
    add("gaussian_noise", 1, "Bilateral", "sigma_color=100", 30, 32)
    add("gaussian_noise", 1, "Gauss", "sigma=1", 28, 30)
    for lv, bil150, gauss2 in ((2, 30, 35), (3, 40, 20)):
        add("gaussian_noise", lv, "none", "-", 10, 10)
        add("gaussian_noise", lv, "Bilateral", "sigma_color=150", bil150, bil150)
        add("gaussian_noise", lv, "Gauss", "sigma=2", gauss2, gauss2)
        add("gaussian_noise", lv, "Medyan", "ksize=3", 15, 15)
    return pd.DataFrame(rows)


def test_selection_summary_hand_computed():
    df = _selection_table()
    sp = recipe.selection_summary(df, "salt_pepper", 2)
    assert (sp["n_configs"], sp["n_methods"], sp["n_images"]) == (5, 2, 2)
    assert sp["merged"] and sp["rule_levels"] == (1, 2, 3) and sp["config"] == "Medyan ksize=3"
    assert sp["chosen_psnr"] == 31 and sp["best_over_rule_levels"] and sp["best_here_is_chosen"]
    n2 = recipe.selection_summary(df, "gaussian_noise", 2)
    assert (n2["n_configs"], n2["n_methods"]) == (3, 3)  # Bilateral150, Gauss2, Medyan3 (hiçbir şey sayılmaz)
    assert n2["config"] == "Bilateral sigma_color=150" and n2["chosen_psnr"] == 30
    assert n2["best_over_rule_levels"]  # L2-L3 ortalaması: Bilateral 35, Gauss 27.5, Medyan 15
    assert n2["best_here_config"] == "Gauss sigma=2" and n2["best_here_psnr"] == 35 and not n2["best_here_is_chosen"]


def test_explain_selection_sentences_hand_written():
    df = _selection_table()
    # tek şiddetlik kural
    assert recipe.explain_selection(df, "gaussian_noise", 1) == (
        "Kodak24 deneyinde bu bozulma ve şiddet için 3 yöntem/parametre yapılandırması (2 yöntem) 2 görüntüde denendi; "
        "ortalama PSNR'ı en yüksek olan seçildi: Bilateral sigma_color=50 (34.00 dB).")
    # birleşik kural, bu şiddette tek başına daha iyi bir yapılandırma var: söylenmeli
    assert recipe.explain_selection(df, "gaussian_noise", 2) == (
        "Kodak24 deneyinde bu bozulma için 3 yapılandırma (3 yöntem) 2 görüntüde denendi. Şiddet 2–3 tek kuralda birleştirildi "
        "(en çok 6 kural); bu şiddetlerin ortalama PSNR'ında en yüksek olan seçildi: Bilateral sigma_color=150. "
        "Bu şiddette tek başına en iyisi Gauss sigma=2 (35.00 dB); seçilen 30.00 dB verir.")
    # birleşik kural ve bu şiddette de en iyisi: ek cümle yok
    assert recipe.explain_selection(df, "gaussian_noise", 3) == (
        "Kodak24 deneyinde bu bozulma için 3 yapılandırma (3 yöntem) 2 görüntüde denendi. Şiddet 2–3 tek kuralda birleştirildi "
        "(en çok 6 kural); bu şiddetlerin ortalama PSNR'ında en yüksek olan seçildi: Bilateral sigma_color=150.")


def test_explain_selection_clean_and_missing_table():
    assert recipe.explain_selection(None, "clean", 0) == "Bozulma bulunamadığı için reçete yok."  # tablo gerekmez
    assert recipe.explain_selection(_selection_table(), "clean", 0) == "Bozulma bulunamadığı için reçete yok."
    assert recipe.explain_selection(None, "salt_pepper", 2) is None  # tablo yok: sayı uydurulmaz
    assert recipe.explain_selection(_selection_table(), "gaussian_blur", 1) is None  # tabloda bu bozulma yok


def test_selection_claims_hold_on_real_experiment_csv():
    """Metinde 'ortalama PSNR'ında en yüksek olan seçildi' diyoruz: her kural ve şiddet için gerçekten doğru mu?"""
    if not ex.RESULTS_CSV.exists():
        pytest.skip("deney sonuçları yok")
    res = pd.read_csv(ex.RESULTS_CSV)
    grid_size = sum(len(v) for v in ex.GRID.values())
    for r in recipe.RULES:
        for lv in r.levels:
            s = recipe.selection_summary(res, r.kind, lv)
            assert (s["n_configs"], s["n_methods"], s["n_images"]) == (grid_size, len(ex.GRID), 24)
            assert s["best_over_rule_levels"], (r, lv)  # iddia veriyle doğrulanır
            assert s["best_here_psnr"] >= s["chosen_psnr"] - 1e-9
            assert s["chosen_psnr"] == pytest.approx(recipe.expected_gain(res, r.kind, lv)["recipe_psnr"])
            text = recipe.explain_selection(res, r.kind, lv)
            assert f"{s['n_configs']} " in text and s["config"] in text
            assert ("Bu şiddette tek başına en iyisi" in text) == (s["merged"] and not s["best_here_is_chosen"])


def test_to_png_roundtrip_is_lossless_and_keeps_rgb_order():
    img = np.zeros((4, 6, 3), dtype=np.uint8)
    img[..., 0] = 255  # saf kırmızı (RGB)
    img[0, 0] = (10, 20, 30)
    data_ = recipe.to_png(img)
    assert data_[:8] == b"\x89PNG\r\n\x1a\n"
    back = cv2.cvtColor(cv2.imdecode(np.frombuffer(data_, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert np.array_equal(back, img)
    rnd = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    assert np.array_equal(cv2.cvtColor(cv2.imdecode(np.frombuffer(recipe.to_png(rnd), np.uint8), cv2.IMREAD_COLOR),
                                       cv2.COLOR_BGR2RGB), rnd)


def test_apply_recipe_improves_salt_pepper_and_reports_diagnosis():
    clean = data.astronaut()
    bad = d.degrade(clean, "salt_pepper", 2, seed=0)
    out, diag, rule = recipe.apply_recipe(bad)
    gain = m.psnr(clean, out) - m.psnr(clean, bad)
    print(f"\n  [reçete/tuz-biber L2] teşhis={diag}, kural={rule}, kazanç={gain:.2f} dB")
    assert diag[0] == "salt_pepper" and rule.method == "Medyan"
    assert gain >= 8.0  # medyan testindeki marjla aynı
