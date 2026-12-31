"""Image Doctor: iki mod. "Teşhis ve reçete" (varsayılan) ve "Manuel" (v0)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from skimage import data

from src import degradations, diagnosis, experiments, methods, metrics, recipe

SAMPLES = ["astronaut", "camera", "coffee", "chelsea"]
KINDS = {
    "Gauss gürültüsü": "gaussian_noise",
    "Tuz-biber": "salt_pepper",
    "Gauss bulanıklığı": "gaussian_blur",
    "Düşük kontrast / karanlık": "low_contrast",
}
KIND_TR = {"clean": "Temiz", **{v: k for k, v in KINDS.items()}}
MAX_SIDE = 512  # manuel mod
MAX_SIDE_DIAG = 768  # teşhis modu: eşikler 768x512 Kodak görüntüleriyle ayarlı
CLEAN_LABEL = "Temiz (bozulma yok)"
SEED = 0
MODES = ["Teşhis ve reçete", "Manuel"]
FOOTNOTE = ("Not: Teşhis eşikleri sentetik bozulmalarla ayarlandı. "
            "Gerçek fotoğraflarda, özellikle gerçek kamera gürültüsünde ve çok karanlık sahnelerde, teşhis yanılabilir.")
# Strateji renkleri results/compare.png ile aynı (doğrulanmış kategorik palet, ilk üç yuva)
STRATEGY_COLORS = {"Hiçbir şey": "#257de0", "Sabit medyan k=3": "#f47230", "Reçete": "#00b894"}


def _resize(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


@st.cache_data
def load_sample(name, max_side=MAX_SIDE):
    img = getattr(data, name)()
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return _resize(np.ascontiguousarray(img[..., :3]).astype(np.uint8), max_side)


@st.cache_data
def decode_upload(raw, max_side=MAX_SIDE):
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return _resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_side)


@st.cache_data
def load_results():
    """Kodak24 deney sonuçları (beklenen kazanç için); dosya yoksa None."""
    path = experiments.RESULTS_CSV
    return pd.read_csv(path) if path.exists() else None


def manual_mode():
    """v0: bozulma uygula, iyileştirme yöntemini elle seç, kazancı ölç."""
    st.caption("v0: bozulma uygula, iyileştirme yöntemini seç, kazancı ölç.")

    # ---- Kaynak ----
    source = st.radio("Görüntü kaynağı", ["Örnek görüntü", "Fotoğraf yükle"], horizontal=True)
    if source == "Örnek görüntü":
        clean = load_sample(st.selectbox("Örnek", SAMPLES))
    else:
        up = st.file_uploader("JPG / PNG", type=["jpg", "jpeg", "png"])
        if up is None:
            st.info("Bir fotoğraf yükle ya da örnek görüntü seç.")
            st.stop()
        clean = decode_upload(up.getvalue())
        if clean is None:
            st.error("Dosya okunamadı.")
            st.stop()
        st.caption("Yüklenen görüntü referans (temiz) kabul edilir; bozulmayı biz uygularız. "
                   f"Uzun kenar en fazla {MAX_SIDE} px'e küçültülür.")

    # ---- Kontroller ----
    c1, c2, c3, c4 = st.columns(4)
    kind_label = c1.selectbox("Bozulma türü", list(KINDS))
    level = c2.select_slider("Bozulma şiddeti", options=[1, 2, 3], value=2)
    method_name = c3.selectbox("İyileştirme yöntemi", list(methods.METHODS))
    spec = methods.METHODS[method_name]
    value = c4.slider(spec["param"], spec["min"], spec["max"], spec["default"], spec["step"])

    # ---- Hesap ----
    degraded = degradations.degrade(clean, KINDS[kind_label], level, seed=SEED)
    restored = spec["fn"](degraded, **{spec["param"]: value})

    p_deg, p_res = metrics.psnr(clean, degraded), metrics.psnr(clean, restored)
    s_deg, s_res = metrics.ssim(clean, degraded), metrics.ssim(clean, restored)

    # ---- Gösterim ----
    i1, i2, i3 = st.columns(3)
    i1.image(clean, caption="Orijinal", width="stretch")
    i2.image(degraded, caption=f"Bozulmuş ({kind_label}, şiddet {level})", width="stretch")
    i3.image(restored, caption=f"İyileştirilmiş ({method_name}, {spec['param']}={value})", width="stretch")

    m1, m2, m3 = st.columns(3)
    m1.metric("PSNR (bozulmuş)", f"{p_deg:.2f} dB")
    m2.metric("PSNR (iyileştirilmiş)", f"{p_res:.2f} dB", f"{p_res - p_deg:+.2f} dB")
    m3.metric("SSIM bozulmuş → iyileştirilmiş", f"{s_deg:.3f} → {s_res:.3f}", f"{s_res - s_deg:+.3f}")


# ---------------------------------------------------------------- teşhis ve reçete
def _tag(text):
    st.markdown(f'<div class="tag">{text}</div>', unsafe_allow_html=True)


def _img_title(title, sub):
    st.markdown(f'<div class="imgtitle"><b>{title}</b><span>{sub}</span></div>', unsafe_allow_html=True)


def _feature_table(f):
    T = diagnosis.THRESHOLDS
    rows = [
        ("Gürültü (Immerkær σ)", f"{f['noise_sigma']:.1f}", f"≥ {T['noise_sigma'][0]:g}", f["noise_sigma"] >= T["noise_sigma"][0]),
        ("Dürtü oranı", f"%{f['impulse_ext_ratio'] * 100:.2f}", f"≥ %{T['impulse_ext_ratio'][0] * 100:.2f}",
         f["impulse_ext_ratio"] >= T["impulse_ext_ratio"][0]),
        ("Bulanıklık (yeniden-bulandırma)", f"{f['blur_ratio']:.3f}", f"≥ {T['blur_ratio'][0]:g}", f["blur_ratio"] >= T["blur_ratio"][0]),
        ("Kontrast (1–99. yüzdelik aralığı)", f"{f['dyn_range']:.0f}", f"< {T['dyn_range'][0]:g}", f["dyn_range"] < T["dyn_range"][0]),
        ("Renk gürültüsü (Cr/Cb Immerkær)", f"{f['chroma_noise']:.2f}", f"≥ {diagnosis.CHROMA_NOISE_THRESHOLD:g}",
         f["chroma_noise"] >= diagnosis.CHROMA_NOISE_THRESHOLD),
    ]
    df = pd.DataFrame([(n, v, t + ("  ✓" if hit else "")) for n, v, t, hit in rows], columns=["Özellik", "Değer", "Eşik"])
    return df.set_index("Özellik")


def _db(x):
    return "∞ (özdeş)" if np.isinf(x) else f"{x:.2f}"


def _strategy_chart(scores):
    """Üç stratejinin PSNR'ı: hiçbir şey, sabit medyan k=3, reçete (değer etiketli çubuk grafik)."""
    order = list(STRATEGY_COLORS)
    vals = [scores["none"][0], scores["fixed_median3"][0], scores["recipe"][0]]
    finite = [v for v in vals if np.isfinite(v)]
    df = pd.DataFrame({"Strateji": order,
                       "PSNR": [v if np.isfinite(v) else 0.0 for v in vals],  # ∞ (özdeş): çubuk yok, etiket var
                       "Etiket": [f"{v:.2f}" if np.isfinite(v) else "∞ (özdeş)" for v in vals]})
    base = alt.Chart(df).encode(
        x=alt.X("Strateji:N", sort=order, axis=alt.Axis(title=None, labelAngle=0, labelFontSize=12)),
        y=alt.Y("PSNR:Q", axis=alt.Axis(title="PSNR (dB)", grid=True),
                scale=alt.Scale(domain=[0, max(10.0, (max(finite) if finite else 10.0) * 1.2)])))
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=46).encode(
        color=alt.Color("Strateji:N", scale=alt.Scale(domain=order, range=list(STRATEGY_COLORS.values())), legend=None))
    labels = base.mark_text(dy=-8, fontWeight="bold", fontSize=13).encode(text="Etiket:N")
    return (bars + labels).properties(height=210)


def diagnosis_mode():
    """Teşhis → reçete → uygula; örnek görüntüde PSNR/SSIM, yüklenen fotoğrafta referanssız ölçüler."""
    status = None
    reference = None
    with st.container(key="card_controls"):
        _tag("Girdi")
        c = st.columns([1.1, 1.3, 1.5, 1.1], gap="large")
        source = c[0].selectbox("Kaynak", ["Örnek görüntü", "Fotoğraf yükle"], key="d_source")
        if source == "Örnek görüntü":
            name = c[1].selectbox("Örnek", SAMPLES, key="d_sample")
            kind_label = c[2].selectbox("Bozulma", [CLEAN_LABEL] + list(KINDS), index=1, key="d_kind")
            is_clean = kind_label == CLEAN_LABEL
            level = c[3].select_slider("Şiddet", options=[1, 2, 3], value=2, disabled=is_clean, key="d_level")
            reference = load_sample(name, MAX_SIDE_DIAG)
            img = reference if is_clean else degradations.degrade(reference, KINDS[kind_label], level, seed=SEED)
            truth = "clean" if is_clean else KINDS[kind_label]
            truth_level = 0 if is_clean else level
            in_sub = "temiz görüntü" if is_clean else f"bozulmuş: {kind_label}, şiddet {level}"
        else:
            up = c[1].file_uploader("JPG / PNG", type=["jpg", "jpeg", "png"], key="d_upload", label_visibility="collapsed")
            c[2].caption("Yüklenen fotoğraf zaten bozuk kabul edilir; bozulma uygulanmaz. "
                         f"Uzun kenar en fazla {MAX_SIDE_DIAG} px'e küçültülür.")
            img = None
            if up is None:
                status = ("info", "Bir fotoğraf yükle ya da kaynağı 'Örnek görüntü' yap.")
            else:
                img = decode_upload(up.getvalue(), MAX_SIDE_DIAG)
                if img is None:
                    status = ("error", "Dosya okunamadı.")
            truth, truth_level, in_sub = None, None, "yüklenen fotoğraf"
    if status is not None:
        getattr(st, status[0])(status[1])
        return

    res = recipe.analyze(img, reference)
    kind, level_p = res["kind"], res["level"]
    diag_text = KIND_TR[kind] + ("" if kind == "clean" else f" · şiddet {level_p}")

    # ---- Üç görüntü: eşit kolonlar, net başlıklar ----
    i1, i2, i3 = st.columns(3, gap="large")
    with i1:
        _img_title("Giriş", in_sub)
        st.image(img, width="content")
    with i2:
        _img_title("İyileştirilmiş", "reçete uygulandı" if not res["untouched"] else "dokunulmadı")
        st.image(res["output"], width="content")
    with i3:
        if reference is not None:
            _img_title("Temiz referans", "ölçüm için orijinal")
            st.image(reference, width="content")
        else:
            _img_title("Temiz referans", "yok")
            st.markdown('<div class="noref">Yüklenen fotoğraf için temiz referans yoktur.</div>', unsafe_allow_html=True)

    # ---- Kartlar: teşhis, reçete, sonuç ----
    d1, d2, d3 = st.columns(3, gap="large")
    with d1, st.container(key="card_diag"):
        _tag("Adım 1 · Teşhis")
        if truth is None:  # yüklenen fotoğraf: gerçek etiket bilinmiyor
            match = ""
        elif truth != kind:
            match = f"(gerçek: {KIND_TR[truth]})"
        elif truth_level == level_p:
            match = "(gerçekle uyumlu)"
        else:
            match = f"(tür uyumlu, şiddet farklı: gerçek {truth_level})"
        with st.container(key="diag_headline"):
            st.markdown(f"**Teşhis:** {diag_text}")  # kısa başlık: tür · şiddet
        if match:
            with st.container(key="diag_match"):
                st.caption(match)  # gerçek etiketle karşılaştırma: başlığın altında küçük not
        st.caption(f"**Neden:** {diagnosis.explain(res['features'])}")
        near = diagnosis.near_thresholds(res["features"])
        if near:
            detail = "; ".join(f"{n}: {v}, eşik {t}" for n, v, t, _ in near)
            st.caption(f"⚠ Teşhis eşiğe yakın, güvenilirliği düşük olabilir. ({detail})")
        st.table(_feature_table(res["features"]))

    with d2, st.container(key="card_recipe"):
        _tag("Adım 2 · Reçete")
        results = load_results()
        with st.container(key="recipe_headline"):
            st.markdown("**Reçete:** yok" if res["untouched"] else f"**Reçete:** {res['config']}")
        if res["untouched"]:
            st.info("Bozulma bulunamadı, görüntüye dokunulmadı.")
        else:
            gain = recipe.expected_gain(results, kind, level_p) if results is not None else None
            if gain is not None:
                st.caption(f"Beklenen kazanç (Kodak24 ortalaması, {gain['n']} görüntü): "
                           f"hiçbir şeye göre {gain['gain_none']:+.2f} dB, sabit medyan k=3'e göre {gain['gain_fixed']:+.2f} dB.")
        st.download_button("İyileştirilmiş görüntüyü indir (PNG)" if not res["untouched"] else "Çıktıyı indir (PNG, dokunulmadı)",
                           data=recipe.to_png(res["output"]), file_name="iyilestirilmis.png", mime="image/png",
                           key="d_download", type="primary", width="stretch")
        how = recipe.explain_selection(results, kind, level_p)  # sayılar results/experiment_results.csv'den
        if how:
            with st.container(key="recipe_how"):
                with st.container(key="recipe_how_title"):
                    st.markdown("**Reçete nasıl seçildi?**")
                st.caption(how)

    with d3, st.container(key="card_metrics"):
        _tag("Adım 3 · Uygula: sonuç")
        if reference is not None:
            s = res["scores"]
            (p_in, s_in), (p_out, s_out) = s["none"], s["recipe"]
            m1, m2 = st.columns([1.35, 1])  # PSNR iki değer içerir: daha geniş kutu
            if np.isinf(p_in) and np.isinf(p_out):
                m1.metric("PSNR (giriş → reçete)", "∞ (özdeş)")
            else:
                delta = None if np.isinf(p_in) or np.isinf(p_out) else f"{p_out - p_in:+.2f} dB"
                m1.metric("PSNR (giriş → reçete)", f"{'∞' if np.isinf(p_in) else f'{p_in:.2f}'} → {_db(p_out)} dB", delta)
            m2.metric("SSIM (giriş → reçete)", f"{s_in:.3f} → {s_out:.3f}", f"{s_out - s_in:+.3f}")
            st.altair_chart(_strategy_chart(s), width="stretch")
        else:
            st.markdown("PSNR/SSIM bu fotoğraf için **hesaplanamaz** (temiz referans yok). Referanssız ölçüler:")
            nr = res["noref"]
            tab = pd.DataFrame(
                [(n, f"{nr['before'][k]:.1f}" if k != "entropy" else f"{nr['before'][k]:.2f}",
                  f"{nr['after'][k]:.1f}" if k != "entropy" else f"{nr['after'][k]:.2f}")
                 for n, k in (("Keskinlik (Laplacian var.)", "sharpness"), ("Kontrast (gri std)", "contrast"),
                              ("Entropi (bit)", "entropy"))],
                columns=["Ölçü", "Önce", "Sonra"]).set_index("Ölçü")
            st.table(tab)


# ---------------------------------------------------------------- sayfa
CSS = """
<style>
[data-testid=stHeader]{display:none}
.stApp{background:#f4f9fa}
.block-container{max-width:1760px;padding:1.6rem 2.4rem 1rem 2.4rem}
[data-testid=stVerticalBlock]{gap:.9rem}
.hero h1{margin:0;padding:0;font-size:2.4rem;font-weight:800;letter-spacing:-.5px;color:#0b4f58;line-height:1.1}
.hero p{margin:.25rem 0 0;font-size:1.12rem;color:#4a6a72}
.steps{display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .2rem}
.step{display:inline-flex;align-items:center;gap:.5rem;background:#fff;border:1px solid #cfe3e6;border-radius:999px;
      padding:.3rem .95rem .3rem .35rem;font-weight:600;color:#0b4f58}
.step b{display:inline-flex;align-items:center;justify-content:center;width:1.6rem;height:1.6rem;border-radius:50%;
        background:#0e7c86;color:#fff;font-size:.85rem}
.arrow{color:#7aa9b0;font-size:1.3rem}
.tag{font-size:.72rem;letter-spacing:.09em;font-weight:700;color:#0e7c86;text-transform:uppercase}
.st-key-card_controls,.st-key-card_diag,.st-key-card_recipe,.st-key-card_metrics{
  background:#fff;border:1px solid #cfe3e6;border-radius:16px;padding:1rem 1.3rem 1.1rem;box-shadow:0 1px 4px rgba(11,79,88,.07)}
.st-key-card_diag{border-top:5px solid #0e7c86}
.st-key-card_recipe{border-top:5px solid #00b894}
.st-key-card_metrics{border-top:5px solid #257de0}
/* büyük "Teşhis:" / "Reçete:" satırı: yalnızca kendi anahtarlı kapsayıcısı (caption, tablo ve düğme etkilenmez) */
.st-key-diag_headline p,.st-key-recipe_headline p{
  font-size:1.5rem;font-weight:700;color:#0b4f58;line-height:1.25;margin:0}
/* "Teşhis:" / "Reçete:" etiketi kart başlığındaki "Adım N" etiketiyle tekrar eder: görsel olarak gizle (metin DOM'da kalır) */
.st-key-diag_headline p strong:first-child,.st-key-recipe_headline p strong:first-child{display:none}
.st-key-card_diag [data-testid=stCaptionContainer],.st-key-card_recipe [data-testid=stCaptionContainer],
.st-key-card_diag [data-testid=stCaptionContainer] p,.st-key-card_recipe [data-testid=stCaptionContainer] p{
  opacity:1 !important;color:#2f525b !important;font-size:.98rem}
.imgtitle{margin:.1rem 0 .1rem}
.imgtitle b{font-size:1.3rem;color:#0b4f58}
.imgtitle span{display:block;color:#5b7a82;font-size:.92rem}
/* görüntüler: en çok 360 px yüksek, en-boy oranı korunur, kolonda ortalanır */
[data-testid=stImage]{display:flex;justify-content:center}
[data-testid=stFullScreenFrame]>div{margin:0 auto !important}
/* üç kart eşit yükseklikte: kart satırındaki kolon -> sarmalayıcı -> kart zinciri esnek ve dolduran */
[data-testid=stHorizontalBlock]:has(.st-key-card_diag)>[data-testid=stColumn]{display:flex}
[data-testid=stHorizontalBlock]:has(.st-key-card_diag)>[data-testid=stColumn]>[data-testid=stVerticalBlock]{flex:1 1 auto;width:100%}
[data-testid=stHorizontalBlock]:has(.st-key-card_diag)>[data-testid=stColumn]>[data-testid=stVerticalBlock]>[data-testid=stLayoutWrapper]{flex:1 1 auto}
[data-testid=stHorizontalBlock]:has(.st-key-card_diag) [data-testid=stLayoutWrapper]>[class*=st-key-card_]{flex:1 1 auto}
[data-testid=stImage] img{border-radius:14px;box-shadow:0 2px 10px rgba(11,79,88,.2);
  width:auto !important;height:auto !important;max-width:100%;max-height:360px;object-fit:contain}
.noref{display:flex;align-items:center;justify-content:center;min-height:340px;border:2px dashed #b5d3d8;border-radius:14px;
  color:#5b7a82;text-align:center;padding:1rem;background:#fff}
.st-key-recipe_how{border-top:1px dashed #b5d3d8;padding-top:.8rem;margin-top:.2rem}
.st-key-recipe_how_title p{font-size:1rem;font-weight:700;color:#0b4f58;margin:0}
.st-key-diag_match [data-testid=stCaptionContainer]{font-size:.92rem;font-weight:600;color:#0e7c86 !important}
[data-testid=stMetric]{background:#f4f9fa;border:1px solid #d9ebee;border-radius:12px;padding:.7rem .9rem}
/* metrik değeri kesilmesin: ekran genişliğine göre ölçeklenen yazı, '…' yok, gerekirse satıra sarar */
[data-testid=stMetricValue],[data-testid=stMetricValue] *{
  font-size:clamp(1rem,1.15vw,1.5rem) !important;font-weight:700;color:#0b4f58;
  overflow:visible !important;text-overflow:clip !important;white-space:normal !important}
[data-testid=stTable] th,[data-testid=stTable] td{padding:.3rem .6rem !important;font-size:.88rem}
.stDownloadButton button{font-weight:700;padding:.55rem 1rem}
</style>
"""

st.set_page_config(page_title="Image Doctor", page_icon="🩺", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
head = st.columns([3.2, 3.4, 1.7], vertical_alignment="center")
head[0].markdown('<div class="hero"><h1>Image Doctor</h1>'
                 '<p>Görüntü bozulmalarının teşhisi ve iyileştirme reçetesi</p></div>', unsafe_allow_html=True)
mode = head[2].radio("Mod", MODES, horizontal=True, label_visibility="collapsed")
if mode == MODES[0]:
    head[1].markdown('<div class="steps"><span class="step"><b>1</b>Teşhis</span><span class="arrow">→</span>'
                     '<span class="step"><b>2</b>Reçete</span><span class="arrow">→</span>'
                     '<span class="step"><b>3</b>Uygula</span></div>', unsafe_allow_html=True)
    diagnosis_mode()
    st.divider()
    st.caption(FOOTNOTE)
else:
    manual_mode()
