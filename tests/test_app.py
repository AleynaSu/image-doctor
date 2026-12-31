"""Streamlit arayüzü testleri (AppTest): teşhis modu, yükleme yolu ve manuel modun v0 davranışı."""
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from skimage import data
from streamlit.testing.v1 import AppTest

from src import degradations as d
from src import diagnosis, experiments, methods, recipe
from src import metrics as m

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
ASTRONAUT = data.astronaut()
CLEAN_LABEL = "Temiz (bozulma yok)"
TR = {"clean": "Temiz", "gaussian_noise": "Gauss gürültüsü", "salt_pepper": "Tuz-biber",
      "gaussian_blur": "Gauss bulanıklığı", "low_contrast": "Düşük kontrast / karanlık"}


def run():
    return AppTest.from_file(APP, default_timeout=90).run()


def mds(at):
    return [x.value for x in at.markdown]


def caps(at):
    return [c.value for c in at.caption]


def chart_frame(at):
    """Strateji çubuk grafiğinin verisi (Vega-Lite elemanının Arrow veri kümesi)."""
    charts = at.get("vega_lite_chart")
    assert len(charts) == 1
    raw = charts[0].proto.datasets[0].data.data
    return pa.ipc.open_stream(io.BytesIO(raw)).read_all().to_pandas().set_index("Strateji")


def gain_text(kind, level):
    """Beklenen kazanç cümlesi: CSV'den bağımsız (groupby) hesapla."""
    res = pd.read_csv(experiments.RESULTS_CSV)
    rule = recipe.prescribe(kind, level)
    g = res[(res.degradation == kind) & (res.level == level)].groupby(["method", "param"]).psnr.mean()
    r = g[(rule.method, f"{rule.param}={rule.value:g}")]
    return (f"Beklenen kazanç (Kodak24 ortalaması, 24 görüntü): hiçbir şeye göre {r - g[('none', '-')]:+.2f} dB, "
            f"sabit medyan k=3'e göre {r - g[('Medyan', 'ksize=3')]:+.2f} dB.")


def png(img):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def db(x):
    return "∞ (özdeş)" if np.isinf(x) else f"{x:.2f}"


def test_default_mode_is_diagnosis_and_shows_warning():
    at = run()
    assert not at.exception
    assert at.radio[0].label == "Mod" and at.radio[0].value == "Teşhis ve reçete"
    assert any(v.startswith("**Teşhis:**") for v in mds(at))
    foot = [c.value for c in at.caption if c.value.startswith("Not: Teşhis eşikleri")]
    assert foot == ["Not: Teşhis eşikleri sentetik bozulmalarla ayarlandı. Gerçek fotoğraflarda, özellikle gerçek kamera "
                    "gürültüsünde ve çok karanlık sahnelerde, teşhis yanılabilir."]  # dipnot tek ve sayfanın en altında
    # manuel modda dipnot yok
    assert not [c for c in run().radio[0].set_value("Manuel").run().caption if c.value.startswith("Not: Teşhis eşikleri")]


@pytest.mark.parametrize("kind", ["gaussian_noise", "salt_pepper", "gaussian_blur", "low_contrast"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_sample_path_degradation_by_level(kind, level):
    at = run()
    at.selectbox(key="d_kind").set_value(TR[kind])
    at.select_slider(key="d_level").set_value(level)
    at.run()
    assert not at.exception

    img = d.degrade(ASTRONAUT, kind, level, seed=0)
    exp_kind, exp_level = diagnosis.diagnose(img)
    rule = recipe.prescribe(exp_kind, exp_level)
    assert exp_kind == kind  # eşikler bu görüntüde türü doğru buluyor (ölçülen)

    text = mds(at)
    teshis = next(v for v in text if v.startswith("**Teşhis:**"))
    assert teshis == f"**Teşhis:** {TR[exp_kind]} · şiddet {exp_level}"  # kısa başlık
    # gerçek etiketle karşılaştırma notu başlığın altında ayrı, küçük bir satır
    same = "(gerçekle uyumlu)"
    differs = f"(tür uyumlu, şiddet farklı: gerçek {level})"
    want, other = (same, differs) if exp_level == level else (differs, same)
    assert want in caps(at) and other not in caps(at)
    assert f"**Reçete:** {recipe.rule_text(rule)}" in text

    # Neden cümlesi, eşiğe yakınlık notu ve beklenen kazanç (CSV'den bağımsız hesapla)
    f = diagnosis.features(img)
    assert f"**Neden:** {diagnosis.explain(f)}" in caps(at)
    note = [c for c in caps(at) if c.startswith("⚠ Teşhis eşiğe yakın, güvenilirliği düşük olabilir.")]
    assert bool(note) == bool(diagnosis.near_thresholds(f))
    assert gain_text(exp_kind, exp_level) in caps(at)
    # "Reçete nasıl seçildi?": başlık + tek açıklama; birleşik kuralsa bunu söylemeli
    assert "**Reçete nasıl seçildi?**" in mds(at)
    how = [c for c in caps(at) if c.startswith("Kodak24 deneyinde")]
    assert len(how) == 1 and recipe.rule_text(rule) in how[0]
    assert ("tek kuralda birleştirildi" in how[0]) == (len(rule.levels) > 1)

    # metrik kutuları (giriş → reçete, delta ile) ve strateji grafiği: bağımsız hesapla karşılaştır
    out = recipe.apply_recipe(img)[0]
    p_in, p_out = m.psnr(ASTRONAUT, img), m.psnr(ASTRONAUT, out)
    s_in, s_out = m.ssim(ASTRONAUT, img), m.ssim(ASTRONAUT, out)
    mt = {x.label: x for x in at.metric}
    assert mt["PSNR (giriş → reçete)"].value == f"{p_in:.2f} → {p_out:.2f} dB"
    assert mt["PSNR (giriş → reçete)"].delta == f"{p_out - p_in:+.2f} dB"
    assert mt["SSIM (giriş → reçete)"].value == f"{s_in:.3f} → {s_out:.3f}"
    assert mt["SSIM (giriş → reçete)"].delta == f"{s_out - s_in:+.3f}"
    cf = chart_frame(at)
    assert list(cf.index) == ["Hiçbir şey", "Sabit medyan k=3", "Reçete"]
    assert cf.loc["Hiçbir şey", "PSNR"] == pytest.approx(p_in)
    assert cf.loc["Sabit medyan k=3", "PSNR"] == pytest.approx(m.psnr(ASTRONAUT, methods.median(img, ksize=3)))
    assert cf.loc["Reçete", "PSNR"] == pytest.approx(p_out)
    assert cf.loc["Reçete", "Etiket"] == f"{p_out:.2f}"
    # reçete uygulandı: temiz teşhis edilmediği için "dokunulmadı" mesajı yok
    assert not at.info


def test_label_says_severity_differs_when_kind_matches_but_level_does_not():
    """astronaut + düşük kontrast şiddet 2 -> teşhis şiddet 1 (bilinen şiddet hatası, NOTLAR.md)."""
    at = run()
    at.selectbox(key="d_kind").set_value(TR["low_contrast"])
    at.select_slider(key="d_level").set_value(2)
    at.run()
    assert not at.exception
    assert diagnosis.diagnose(d.degrade(ASTRONAUT, "low_contrast", 2, seed=0)) == ("low_contrast", 1)
    teshis = next(v for v in mds(at) if v.startswith("**Teşhis:**"))
    assert teshis == "**Teşhis:** Düşük kontrast / karanlık · şiddet 1"  # başlık kısa kalır
    assert "(tür uyumlu, şiddet farklı: gerçek 2)" in caps(at)  # not ayrı satırda
    assert "(gerçekle uyumlu)" not in caps(at)


def test_label_says_match_only_when_kind_and_level_both_match():
    at = run()  # varsayılan: astronaut, Gauss gürültüsü, şiddet 2 -> teşhis aynı
    teshis = next(v for v in mds(at) if v.startswith("**Teşhis:**"))
    assert teshis == "**Teşhis:** Gauss gürültüsü · şiddet 2"
    assert "(gerçekle uyumlu)" in caps(at)
    # temiz seçilip temiz bulunursa (tür ve şiddet 0) uyumlu
    at.selectbox(key="d_kind").set_value(CLEAN_LABEL).run()
    teshis = next(v for v in mds(at) if v.startswith("**Teşhis:**"))
    assert teshis == "**Teşhis:** Temiz"
    assert "(gerçekle uyumlu)" in caps(at)


def test_near_threshold_note_shown_only_when_decisive_feature_is_within_ten_percent():
    # astronaut + düşük kontrast şiddet 2: kontrast aralığı 124, eşik 122.5 (%1.2) -> not var
    at = run()
    at.selectbox(key="d_kind").set_value(TR["low_contrast"])
    at.select_slider(key="d_level").set_value(2)
    at.run()
    notes = [c for c in caps(at) if c.startswith("⚠")]
    assert notes == ["⚠ Teşhis eşiğe yakın, güvenilirliği düşük olabilir. (kontrast aralığı: 124, eşik 122.5)"]
    # varsayılan (gürültü şiddet 2, σ̂=15.5; sınırlar 12.5 ve 22.14) -> not yok
    assert not [c for c in caps(run()) if c.startswith("⚠")]


def test_recipe_how_numbers_match_independent_pandas_computation():
    # varsayılan görünüm: gürültü şiddet 2 -> birleşik kural (2-3): Bilateral σc=150; bu şiddette tek başına en iyisi başka
    at = run()
    res = pd.read_csv(experiments.RESULTS_CSV)
    g = res[(res.degradation == "gaussian_noise") & (res.level == 2) & (res.method != "none")]
    per = g.groupby(["method", "param"]).psnr.mean()
    best = per.idxmax()
    chosen = per[("Bilateral", "sigma_color=150")]
    assert best != ("Bilateral", "sigma_color=150")
    how = [c for c in caps(at) if c.startswith("Kodak24 deneyinde")]
    assert how == [
        f"Kodak24 deneyinde bu bozulma için {len(per)} yapılandırma ({g.method.nunique()} yöntem) {g.image.nunique()} görüntüde "
        f"denendi. Şiddet 2–3 tek kuralda birleştirildi (en çok 6 kural); bu şiddetlerin ortalama PSNR'ında en yüksek olan "
        f"seçildi: Bilateral sigma_color=150. Bu şiddette tek başına en iyisi {best[0]} {best[1]} ({per[best]:.2f} dB); "
        f"seçilen {chosen:.2f} dB verir."]
    # tek şiddetlik kural (gürültü 1): "ortalama PSNR'ı en yüksek olan seçildi", ek cümle yok
    at.select_slider(key="d_level").set_value(1).run()
    g1 = res[(res.degradation == "gaussian_noise") & (res.level == 1) & (res.method != "none")]
    per1 = g1.groupby(["method", "param"]).psnr.mean()
    assert per1.idxmax() == ("Bilateral", "sigma_color=50")
    how1 = [c for c in caps(at) if c.startswith("Kodak24 deneyinde")]
    assert how1 == [
        f"Kodak24 deneyinde bu bozulma ve şiddet için {len(per1)} yöntem/parametre yapılandırması "
        f"({g1.method.nunique()} yöntem) {g1.image.nunique()} görüntüde denendi; ortalama PSNR'ı en yüksek olan seçildi: "
        f"Bilateral sigma_color=50 ({per1[('Bilateral', 'sigma_color=50')]:.2f} dB)."]


def test_recipe_how_for_clean_says_no_recipe():
    at = run()
    at.selectbox(key="d_kind").set_value(CLEAN_LABEL).run()
    assert "**Reçete nasıl seçildi?**" in mds(at)
    assert "Bozulma bulunamadığı için reçete yok." in caps(at)
    assert not any(c.startswith("Kodak24 deneyinde") for c in caps(at))


def _spy_download(monkeypatch):
    calls = []
    original = st.download_button

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(st, "download_button", spy)
    return calls


def _decode(png_bytes):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def test_download_button_serves_the_recipe_output_as_png(monkeypatch):
    calls = _spy_download(monkeypatch)
    at = run()  # varsayılan: astronaut + Gauss gürültüsü şiddet 2
    assert not at.exception
    (args, kwargs) = calls[-1]
    assert args[0] == "İyileştirilmiş görüntüyü indir (PNG)"
    assert kwargs["file_name"] == "iyilestirilmis.png" and kwargs["mime"] == "image/png"
    bad = d.degrade(ASTRONAUT, "gaussian_noise", 2, seed=0)
    expected = recipe.apply_recipe(bad)[0]
    assert np.array_equal(_decode(kwargs["data"]), expected)  # kayıpsız, doğru kanal sırası
    assert not np.array_equal(expected, bad)


def test_download_button_for_untouched_clean_output_is_labelled_accordingly(monkeypatch):
    calls = _spy_download(monkeypatch)
    at = run()
    at.selectbox(key="d_kind").set_value(CLEAN_LABEL).run()
    (args, kwargs) = calls[-1]
    assert args[0] == "Çıktıyı indir (PNG, dokunulmadı)"
    assert np.array_equal(_decode(kwargs["data"]), ASTRONAUT)


def test_missing_experiment_csv_hides_expected_gain_but_app_still_works(monkeypatch, tmp_path):
    st.cache_data.clear()
    try:
        monkeypatch.setattr(experiments, "RESULTS_CSV", tmp_path / "yok.csv")
        at = run()
        assert not at.exception
        assert not any(c.startswith("Beklenen kazanç") for c in caps(at))
        assert "**Reçete nasıl seçildi?**" not in mds(at)  # tablo yok: sayı uydurulmaz
        assert not any(c.startswith("Kodak24 deneyinde") for c in caps(at))
        assert any(v.startswith("**Reçete:**") for v in mds(at))
        at.selectbox(key="d_kind").set_value(CLEAN_LABEL).run()  # temiz: tablo gerekmeyen mesaj yine görünür
        assert "Bozulma bulunamadığı için reçete yok." in caps(at)
    finally:
        monkeypatch.undo()
        st.cache_data.clear()  # None sonucu önbellekte kalmasın


def test_feature_table_marks_triggered_threshold():
    at = run()
    at.selectbox(key="d_kind").set_value(TR["salt_pepper"])
    at.run()
    ft = at.table[0].value
    assert list(ft.index) == ["Gürültü (Immerkær σ)", "Dürtü oranı", "Bulanıklık (yeniden-bulandırma)",
                              "Kontrast (1–99. yüzdelik aralığı)", "Renk gürültüsü (Cr/Cb Immerkær)"]
    assert ft.loc["Renk gürültüsü (Cr/Cb Immerkær)", "Eşik"].startswith("≥ 1.55")
    assert ft.loc["Dürtü oranı", "Eşik"].endswith("✓")
    assert not ft.loc["Bulanıklık (yeniden-bulandırma)", "Eşik"].endswith("✓")


def test_clean_sample_is_left_untouched():
    at = run()
    at.selectbox(key="d_kind").set_value(CLEAN_LABEL)
    at.run()
    assert not at.exception
    assert at.select_slider(key="d_level").disabled
    text = mds(at)
    assert any(v.startswith("**Teşhis:** Temiz") for v in text)
    assert "**Reçete:** yok" in text
    assert "**Neden:** hiçbir özellik eşiği aşmadı." in caps(at)
    assert not any(c.startswith("Beklenen kazanç") for c in caps(at))  # temiz teşhiste kazanç satırı yok
    assert not any(c.startswith("⚠") for c in caps(at))  # astronaut temiz: eşiklere uzak
    assert [i.value for i in at.info] == ["Bozulma bulunamadı, görüntüye dokunulmadı."]
    mt = {x.label: x for x in at.metric}
    assert mt["PSNR (giriş → reçete)"].value == "∞ (özdeş)" and not mt["PSNR (giriş → reçete)"].delta
    assert mt["SSIM (giriş → reçete)"].value == "1.000 → 1.000"
    cf = chart_frame(at)  # özdeş: çubuk yok (0), etiket "∞ (özdeş)"; sabit medyan temiz görüntüyü bozar (sonlu)
    assert list(cf.loc[["Hiçbir şey", "Reçete"], "Etiket"]) == ["∞ (özdeş)", "∞ (özdeş)"]
    assert list(cf.loc[["Hiçbir şey", "Reçete"], "PSNR"]) == [0.0, 0.0]
    assert cf.loc["Sabit medyan k=3", "PSNR"] == pytest.approx(m.psnr(ASTRONAUT, methods.median(ASTRONAUT, ksize=3)))


def test_misdiagnosed_clean_sample_is_reported_honestly():
    """chelsea (temiz) düşük kontrast sanılıyor; arayüz yanlış teşhisi 'gerçek: Temiz' notuyla gösterir."""
    at = run()
    at.selectbox(key="d_sample").set_value("chelsea")
    at.selectbox(key="d_kind").set_value(CLEAN_LABEL)
    at.run()
    assert not at.exception
    teshis = next(v for v in mds(at) if v.startswith("**Teşhis:**"))
    exp = diagnosis.diagnose(data.chelsea())
    assert exp[0] == "low_contrast"  # bilinen sınırlılık (NOTLAR.md)
    assert teshis == "**Teşhis:** Düşük kontrast / karanlık · şiddet 1"
    assert "(gerçek: Temiz)" in caps(at) and "(gerçekle uyumlu)" not in caps(at)
    # temiz referans yanlışlıkla işlendi: giriş özdeş (∞), çıktı sonlu -> delta tanımsız, kutu bunu açıkça yazar
    chelsea = data.chelsea()
    out = recipe.apply_recipe(chelsea)[0]
    mt = {x.label: x for x in at.metric}
    assert mt["PSNR (giriş → reçete)"].value == f"∞ → {m.psnr(chelsea, out):.2f} dB"
    assert not mt["PSNR (giriş → reçete)"].delta
    assert mt["SSIM (giriş → reçete)"].delta == f"{m.ssim(chelsea, out) - 1.0:+.3f}"
    assert chart_frame(at).loc["Hiçbir şey", "Etiket"] == "∞ (özdeş)"


# ---- yüklenen fotoğraf ----
def _upload(at, content, name="foto.png"):
    at.selectbox(key="d_source").set_value("Fotoğraf yükle").run()
    at.file_uploader(key="d_upload").upload(name, content, "image/png")
    return at.run()


def test_upload_without_file_shows_hint():
    at = run()
    at.selectbox(key="d_source").set_value("Fotoğraf yükle").run()
    assert not at.exception
    assert [i.value for i in at.info] == ["Bir fotoğraf yükle ya da kaynağı 'Örnek görüntü' yap."]


def test_upload_diagnoses_without_reference_and_uses_no_reference_metrics():
    bad = d.degrade(ASTRONAUT, "salt_pepper", 2, seed=0)
    at = _upload(run(), png(bad))
    assert not at.exception
    text = mds(at)
    teshis = next(v for v in text if v.startswith("**Teşhis:**"))
    assert teshis == "**Teşhis:** Tuz-biber · şiddet 2"
    assert not any(c.startswith("(") for c in caps(at))  # gerçek etiket bilinmiyor: karşılaştırma notu yok
    assert "**Reçete:** Medyan ksize=3" in text
    assert any("hesaplanamaz" in v for v in text)
    f = diagnosis.features(bad)
    assert f"**Neden:** {diagnosis.explain(f)}" in caps(at)
    assert gain_text("salt_pepper", 2) in caps(at)  # yüklenen fotoğrafta da Kodak24 ortalaması (etiketli)
    assert "**Reçete nasıl seçildi?**" in mds(at)
    assert any(c.startswith("Kodak24 deneyinde bu bozulma için 19 yapılandırma (6 yöntem)") for c in caps(at))
    tab = at.table[1].value
    assert list(tab.columns) == ["Önce", "Sonra"]
    assert list(tab.index) == ["Keskinlik (Laplacian var.)", "Kontrast (gri std)", "Entropi (bit)"]
    # PSNR/SSIM tablosu, metrik kutuları ve strateji grafiği yok (temiz referans yok)
    assert all("PSNR (dB)" not in list(t.value.columns) for t in at.table)
    assert not at.metric and not at.get("vega_lite_chart")
    # değerler bağımsız hesapla aynı
    out = recipe.apply_recipe(bad)[0]
    assert tab.loc["Keskinlik (Laplacian var.)", "Önce"] == f"{m.sharpness(bad):.1f}"
    assert tab.loc["Keskinlik (Laplacian var.)", "Sonra"] == f"{m.sharpness(out):.1f}"
    assert tab.loc["Entropi (bit)", "Sonra"] == f"{m.entropy(out):.2f}"


def test_upload_clean_photo_is_untouched():
    at = _upload(run(), png(ASTRONAUT))
    assert not at.exception
    assert [i.value for i in at.info] == ["Bozulma bulunamadı, görüntüye dokunulmadı."]
    tab = at.table[1].value
    assert (tab["Önce"] == tab["Sonra"]).all()


def test_upload_invalid_file_shows_error():
    at = _upload(run(), b"bu bir resim degil")
    assert not at.exception
    assert [e.value for e in at.error] == ["Dosya okunamadı."]


# ---- manuel mod (v0, değişmemeli) ----
def _manual():
    at = run()
    at.radio[0].set_value("Manuel").run()
    return at


def test_manual_mode_keeps_v0_behavior():
    at = _manual()
    assert not at.exception
    assert [s.label for s in at.selectbox] == ["Örnek", "Bozulma türü", "İyileştirme yöntemi"]
    at.selectbox[1].set_value("Tuz-biber")
    at.selectbox[2].set_value("Medyan").run()
    next(s for s in at.slider if s.label == "ksize").set_value(7).run()
    got = [(x.label, x.value, x.delta) for x in at.metric]
    # v0'ın kaydedilmiş referans değerleri (astronaut, tuz-biber şiddet 2, medyan ksize=7)
    assert got[0][:2] == ("PSNR (bozulmuş)", "17.55 dB")
    assert got[1] == ("PSNR (iyileştirilmiş)", "25.89 dB", "+8.35 dB")
    assert got[2] == ("SSIM bozulmuş → iyileştirilmiş", "0.415 → 0.849", "+0.434")


def test_manual_mode_all_kind_method_combinations():
    at = _manual()
    for k in at.selectbox[1].options:
        for meth in at.selectbox[2].options:
            at.selectbox[1].set_value(k)
            at.selectbox[2].set_value(meth).run()
            assert not at.exception, (k, meth)
