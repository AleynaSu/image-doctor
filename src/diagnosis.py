"""Teşhis özellikleri (referanssız): gürültü, dürtü, bulanıklık, kontrast, parlaklık.

Tüm özellikler RGB uint8 görüntüden, gri düzey üzerinden hesaplanır.
Çalıştırma (özellik dağılımları):  python -m src.diagnosis
"""
import cv2
import numpy as np
import pandas as pd

from src import degradations

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
IMPULSE_DIFF = 100  # gri düzeyde 3x3 medyandan sapma eşiği
BLUR_SIGMA = 1.5  # yeniden-bulandırma σ'sı (0,7 / 1,0 / 1,5 denendi; ölçüm NOTLAR.md'de)


def _gray(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Görüntü (H, W, 3) uint8 RGB olmalı")
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def noise_sigma(img):
    """Immerkær (1996) gürültü std tahmini, gri düzeyde. Doku olan görüntüde yukarı yanlıdır."""
    g = _gray(img)
    h, w = g.shape
    resp = cv2.filter2D(g.astype(np.float64), -1, _IMMERKAER, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(resp).sum() / (6.0 * (w - 2) * (h - 2)))


def impulse_ratio(img, threshold=IMPULSE_DIFF):
    """Gri düzeyde 3x3 medyandan > threshold sapan piksellerin oranı."""
    g = _gray(img)
    diff = np.abs(g.astype(np.int16) - cv2.medianBlur(g, 3).astype(np.int16))
    return float((diff > threshold).mean())


def impulse_extreme_ratio(img, threshold=IMPULSE_DIFF):
    """impulse_ratio ile aynı, ek olarak pikselin üç kanalı da uçta (0 veya 255) olmalı."""
    g = _gray(img)
    diff = np.abs(g.astype(np.int16) - cv2.medianBlur(g, 3).astype(np.int16))
    extreme = (img == 0).all(axis=2) | (img == 255).all(axis=2)
    return float(((diff > threshold) & extreme).mean())


def chroma_noise(img):
    """Renk (Cr/Cb) kanallarında Immerkær gürültü tahmini ortalaması (YCrCb).

    Gerçek kamera gürültüsü uzamsal ilişkilidir; Immerkær'in parlaklık (gri) tahmini onu çok küçük bulur,
    ama renk kanallarına yayılan bileşen belirgin kalır. Doğal temiz görüntülerde renk kanalları pürüzsüzdür.
    """
    _gray(img)  # girdi denetimi
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    est = []
    for c in (1, 2):
        resp = cv2.filter2D(ycc[..., c], -1, _IMMERKAER.astype(np.float32), borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
        est.append(np.sqrt(np.pi / 2) * np.abs(resp).mean() / 6.0)
    return float(np.mean(est))


def _lap_var(g):
    return cv2.Laplacian(g, cv2.CV_64F).var()


def blur_ratio(img, sigma=BLUR_SIGMA):
    """Yeniden-bulandırma oranı: Lap.var(Gauss(g, sigma)) / Lap.var(g).

    Keskin görüntüde ikinci bulandırma keskinliği çok düşürür (oran ~0); zaten bulanıksa az düşürür (oran ~1).
    Düz görüntüde (Laplacian varyansı 0) bilgi yoktur; 1.0 döndürülür.
    """
    g = _gray(img)
    v = _lap_var(g)
    if v < 1e-9:
        return 1.0
    return float(_lap_var(cv2.GaussianBlur(g, (0, 0), sigma)) / v)


def features(img):
    """Tüm teşhis özelliklerini sözlük olarak döndürür."""
    g = _gray(img)
    p1, p99 = np.percentile(g, [1, 99])
    return {
        "noise_sigma": noise_sigma(img),
        "chroma_noise": chroma_noise(img),
        "impulse_ratio": impulse_ratio(img),
        "impulse_ext_ratio": impulse_extreme_ratio(img),
        "blur_ratio": blur_ratio(img),
        "blur_ratio_s1": blur_ratio(img, 1.0),  # karşılaştırma için
        "sharpness": float(_lap_var(g)),  # ham Laplacian varyansı, karşılaştırma için
        "contrast_std": float(g.std()),
        "dyn_range": float(p99 - p1),  # 1.-99. yüzdelik aralığı
        "brightness": float(g.mean()),
    }


# ---- Teşhis: kural ağacı ----
# Eşikler Kodak24 özellik dağılımlarından (results/features.csv) çıkarıldı; bkz. NOTLAR.md.
# Her satır (tespit eşiği, şiddet 1|2 sınırı, şiddet 2|3 sınırı).
THRESHOLDS = {
    "impulse_ext_ratio": (0.0053, 0.0205, 0.0450),  # >= tespit; büyük = daha şiddetli
    "blur_ratio": (0.078, 0.338, 0.717),  # >= tespit; büyük = daha şiddetli
    "noise_sigma": (6.16, 12.50, 22.14),  # >= tespit; büyük = daha şiddetli
    "dyn_range": (175.5, 122.5, 77.0),  # < tespit; küçük = daha şiddetli
}
# Renk gürültüsü eşiği (gerçek kamera gürültüsü için ek tespit yolu). Kodak24'te temiz en çok 0,71, düşük kontrast
# en çok 0,58; Gauss gürültüsü (sentetik) en az 5,4. Gerçek veride AYAR çiftlerinden (SIDD-CC) ve LOL'dan seçildi.
CHROMA_NOISE_THRESHOLD = 1.55
KINDS = ("clean", "gaussian_noise", "salt_pepper", "gaussian_blur", "low_contrast")


def _level_up(value, cuts):
    return 1 + int(value >= cuts[1]) + int(value >= cuts[2])


def diagnose_features(f, thresholds=None):
    """Özellik sözlüğünden (tür, şiddet). Sıra: dürtü, bulanıklık, gürültü, düşük kontrast, aksi halde temiz.

    Temiz için şiddet 0. Sıra önemlidir: tuz-biber hem gürültü hem kontrast ölçüsünü bozar,
    gürültü ise bulanıklık oranını düşürür.
    `thresholds` verilmezse yayındaki THRESHOLDS kullanılır (çapraz doğrulama kendi eşiklerini verir).
    """
    T = THRESHOLDS if thresholds is None else thresholds
    t = T["impulse_ext_ratio"]
    if f["impulse_ext_ratio"] >= t[0]:
        return "salt_pepper", _level_up(f["impulse_ext_ratio"], t)
    t = T["blur_ratio"]
    if f["blur_ratio"] >= t[0]:
        return "gaussian_blur", _level_up(f["blur_ratio"], t)
    t = T["noise_sigma"]
    if f["noise_sigma"] >= t[0] or f.get("chroma_noise", 0.0) >= CHROMA_NOISE_THRESHOLD:
        return "gaussian_noise", _level_up(f["noise_sigma"], t)
    t = T["dyn_range"]
    if f["dyn_range"] < t[0]:
        return "low_contrast", 1 + int(f["dyn_range"] < t[1]) + int(f["dyn_range"] < t[2])
    return "clean", 0


# ---- Eşik çıkarma (yayındaki THRESHOLDS'u üreten yöntem; çapraz doğrulama aynı yöntemi alt kümede çalıştırır) ----
def best_threshold(lower, upper):
    """`lower` grubunun değerleri eşiğin altında, `upper` grubununki eşikte ya da üstünde olmalı (>=).

    Adaylar, birleşik değerlerin ardışık orta noktalarıdır. Yanlış sınıflanan örnek sayısını en aza indiren aday
    seçilir; eşitlikte, en az hatalı adaylar arasından ortadaki (sıralı listenin len//2. elemanı) alınır.
    """
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if lower.size == 0 or upper.size == 0:
        raise ValueError("Eşik çıkarmak için iki grupta da örnek olmalı")
    v = np.unique(np.concatenate([lower, upper]))
    if v.size < 2:
        raise ValueError("Gruplar tek ve aynı değerden oluşuyor: eşik tanımsız")
    cands = (v[:-1] + v[1:]) / 2
    err = np.array([(lower >= t).sum() + (upper < t).sum() for t in cands])
    best = cands[err == err.min()]
    return float(best[len(best) // 2])


def fit_thresholds(df):
    """Özellik tablosundan (image, degradation, level + özellikler) THRESHOLDS biçiminde eşikler çıkarır.

    Karar ağacının her düğümü, kendisinden önceki düğümlerde yakalanmayan sınıflar arasında ayrım yapar:
    - dürtü: tuz-biber dışındaki her şey | tuz-biber; şiddet 1|2, 2|3
    - bulanıklık: (temiz, gürültü, düşük kontrast) | bulanık; şiddet 1|2, 2|3
    - gürültü: (temiz, düşük kontrast) | gürültü; şiddet 1|2, 2|3
    - kontrast: düşük kontrast | temiz (dyn_range küçüldükçe şiddet artar); şiddet 1|2, 2|3
    """
    def vals(key, *kinds, level=None):
        m = df["degradation"].isin(kinds)
        if level is not None:
            m &= df["level"] == level
        return df.loc[m, key].to_numpy()

    def increasing(key, rest, kind):
        return (best_threshold(vals(key, *rest), vals(key, kind)),
                best_threshold(vals(key, kind, level=1), vals(key, kind, level=2)),
                best_threshold(vals(key, kind, level=2), vals(key, kind, level=3)))

    lc = "low_contrast"
    out = {
        "impulse_ext_ratio": increasing("impulse_ext_ratio", ("clean", "gaussian_noise", "gaussian_blur", lc), "salt_pepper"),
        "blur_ratio": increasing("blur_ratio", ("clean", "gaussian_noise", lc), "gaussian_blur"),
        "noise_sigma": increasing("noise_sigma", ("clean", lc), "gaussian_noise"),
        "dyn_range": (best_threshold(vals("dyn_range", lc), vals("dyn_range", "clean")),
                      best_threshold(vals("dyn_range", lc, level=2), vals("dyn_range", lc, level=1)),
                      best_threshold(vals("dyn_range", lc, level=3), vals("dyn_range", lc, level=2))),
    }
    return out


# ---- Açıklama: hangi özellik hangi eşiği aştı, neden bu şiddet ----
# tür -> (özellik anahtarı, görünen ad, tür adı eki, değer biçimleyici)
_PCT = lambda v: f"%{v * 100:.2f}"
EXPLAIN = {
    "salt_pepper": ("impulse_ext_ratio", "dürtü oranı", "tuz-biber", _PCT),
    "gaussian_blur": ("blur_ratio", "bulanıklık oranı", "bulanıklık", lambda v: f"{v:.3f}"),
    "gaussian_noise": ("noise_sigma", "gürültü tahmini", "gürültü", lambda v: f"{v:.1f}"),
    "low_contrast": ("dyn_range", "kontrast aralığı", "düşük kontrast", lambda v: f"{v:.0f}"),
}
# eşik değerlerini özellikle aynı biçimde göstermek için: yüzde ya da %g
_THR_FMT = {"impulse_ext_ratio": _PCT, "blur_ratio": lambda v: f"{v:g}", "noise_sigma": lambda v: f"{v:g}",
            "dyn_range": lambda v: f"{v:g}",
            "chroma_noise": lambda v: f"{v:g}"}


def explain(f):
    """Teşhisin tek cümlelik gerekçesi (kural ağacıyla aynı eşikleri kullanır)."""
    kind, level = diagnose_features(f)
    if kind == "clean":
        return "hiçbir özellik eşiği aşmadı."
    key, name, kind_name, fmt = EXPLAIN[kind]
    t0, t1, t2 = THRESHOLDS[key]
    tf, v = _THR_FMT[key], f[key]
    if kind == "gaussian_noise" and f[key] < t0:  # yalnızca renk gürültüsü yoluyla tespit edildi
        return (f"renk gürültüsü {f['chroma_noise']:.2f}, renk gürültüsü eşiğini ({CHROMA_NOISE_THRESHOLD:g}) aştı "
                f"(parlaklık tabanlı gürültü tahmini {fmt(v)}, {tf(t0)} eşiğinin altında; gerçek kamera gürültüsünün belirtisi); "
                f"şiddet {level}.")
    if kind == "low_contrast":  # küçük değer = daha şiddetli
        head = f"{name} {fmt(v)}, {kind_name} eşiğinin ({tf(t0)}) altında kaldı; "
        rng = {1: f"{tf(t1)}–{tf(t0)} aralığında", 2: f"{tf(t2)}–{tf(t1)} aralığında", 3: f"{tf(t2)}'nin altında"}[level]
    else:
        head = f"{name} {fmt(v)}, {kind_name} eşiğini ({tf(t0)}) aştı; "
        rng = {1: f"{tf(t0)}–{tf(t1)} aralığında", 2: f"{tf(t1)}–{tf(t2)} aralığında", 3: f"{tf(t2)} ve üzerinde"}[level]
    return f"{head}{rng} olduğu için şiddet {level}."


def near_thresholds(f, margin=0.10):
    """Kararı veren eşiklerden göreli uzaklığı < margin olanlar: [(ad, değer metni, eşik metni, uzaklık)].

    Temiz teşhiste dört tespit eşiğinin hepsi karar vericidir. Bozulma teşhisinde, kararı veren özelliğin
    seçilen şiddet aralığını sınırlayan eşikleri (alt sınır; şiddet 3 değilse üst sınır) bakılır.
    """
    kind, level = diagnose_features(f)
    if kind == "clean":
        checks = [(v[0], THRESHOLDS[v[0]][0]) for v in EXPLAIN.values()] + [("chroma_noise", CHROMA_NOISE_THRESHOLD)]
        names = {v[0]: v[1] for v in EXPLAIN.values()} | {"chroma_noise": "renk gürültüsü"}
        fmts = {v[0]: v[3] for v in EXPLAIN.values()} | {"chroma_noise": lambda v: f"{v:.2f}"}
    elif kind == "gaussian_noise" and f["noise_sigma"] < THRESHOLDS["noise_sigma"][0]:  # renk gürültüsü yoluyla tespit
        checks = [("chroma_noise", CHROMA_NOISE_THRESHOLD)]
        names, fmts = {"chroma_noise": "renk gürültüsü"}, {"chroma_noise": lambda v: f"{v:.2f}"}
    else:
        key, name, _kn, fmt = EXPLAIN[kind]
        cuts = THRESHOLDS[key]
        checks = [(key, cuts[level - 1])] + ([(key, cuts[level])] if level < 3 else [])
        names, fmts = {key: name}, {key: fmt}
    out = []
    for key, thr in checks:
        if key not in f:
            continue
        rel = abs(f[key] - thr) / abs(thr)
        if rel < margin:
            out.append((names[key], fmts[key](f[key]), _THR_FMT[key](thr), rel))
    return out


def diagnose(img):
    """Görüntüden (tür, şiddet); referans görüntü kullanılmaz."""
    return diagnose_features(features(img))


def diagnose_table(df):
    """Özellik tablosuna `pred_kind`, `pred_level` sütunlarını ekler."""
    out = df.copy()
    preds = [diagnose_features(r) for r in out.to_dict("records")]
    out["pred_kind"] = [p[0] for p in preds]
    out["pred_level"] = [p[1] for p in preds]
    return out


def confusion_matrices(df):
    """(tür karışıklık matrisi, şiddet karışıklık matrisi, özet sözlüğü).

    Şiddet matrisi yalnızca türü doğru bulunan bozulmuş görüntüleri sayar (satır: gerçek, sütun: tahmin).
    """
    d = diagnose_table(df) if "pred_kind" not in df else df
    kinds = list(KINDS)
    ct = pd.crosstab(d["degradation"], d["pred_kind"]).reindex(index=kinds, columns=kinds, fill_value=0)
    ct.index.name, ct.columns.name = "gerçek", "tahmin"
    deg = d[(d["degradation"] != "clean") & (d["degradation"] == d["pred_kind"])]
    cl = pd.crosstab(deg["level"], deg["pred_level"]).reindex(index=[1, 2, 3], columns=[1, 2, 3], fill_value=0)
    cl.index.name, cl.columns.name = "gerçek şiddet", "tahmin şiddet"
    exact = ((d["degradation"] == d["pred_kind"]) & (d["level"] == d["pred_level"]))
    summary = {
        "n": len(d),
        "tür_doğruluğu": float((d["degradation"] == d["pred_kind"]).mean()),
        "tür_ve_şiddet_doğruluğu": float(exact.mean()),
        "şiddet_doğruluğu_tür_doğruyken": float((deg["level"] == deg["pred_level"]).mean()),
    }
    return ct, cl, summary


CONDITIONS = [("clean", 0)] + [(k, lv) for k in degradations.SEVERITIES for lv in (1, 2, 3)]


def feature_table(clean_dir=None):
    """Kodak24: temiz + 4 bozulma x 3 şiddet için özellik tablosu (seed = görüntü sırası)."""
    from src import experiments as ex

    paths = ex.load_clean_images(clean_dir or ex.CLEAN_DIR)
    rows = []
    for i, p in enumerate(paths):
        clean = ex.read_rgb(p)
        for kind, level in CONDITIONS:
            img = clean if kind == "clean" else degradations.degrade(clean, kind, level, seed=i)
            rows.append({"image": p.stem, "degradation": kind, "level": level, **features(img)})
    return pd.DataFrame(rows)


SAMPLE_IMAGES = ("astronaut", "camera", "coffee", "chelsea", "rocket", "coins", "moon")


def sample_feature_table():
    """Bağımsız kontrol: eşiklerin çıkarıldığı Kodak24 dışındaki skimage örnek görüntüleri."""
    from skimage import data

    rows = []
    for i, name in enumerate(SAMPLE_IMAGES):
        im = getattr(data, name)()
        if im.ndim == 2:
            im = np.stack([im] * 3, axis=-1)
        clean = np.ascontiguousarray(im[..., :3]).astype(np.uint8)
        for kind, level in CONDITIONS:
            img = clean if kind == "clean" else degradations.degrade(clean, kind, level, seed=i)
            rows.append({"image": name, "degradation": kind, "level": level, **features(img)})
    return pd.DataFrame(rows)


def _report(title, df):
    ct, cl, s = confusion_matrices(df)
    print(f"\n=== {title} (n={s['n']}) ===")
    print("Tür karışıklık matrisi:\n" + ct.to_string())
    print("\nŞiddet karışıklık matrisi (türü doğru bulunanlar):\n" + cl.to_string())
    for k, v in s.items():
        if k != "n":
            print(f"{k}: {v:.3f}")
    return ct, cl


def main():
    from src import experiments as ex

    df = feature_table()
    res = ex.ROOT / "results"
    df.to_csv(res / "features.csv", index=False, float_format="%.5f")
    ct, cl = _report("Kodak24 (eşiklerin çıkarıldığı görüntüler: iyimser)", df)
    ct.to_csv(res / "diagnosis_confusion_type.csv")
    cl.to_csv(res / "diagnosis_confusion_level.csv")
    diagnose_table(df).to_csv(res / "diagnosis_per_image.csv", index=False, float_format="%.5f")
    _report("Bağımsız kontrol: skimage örnek görüntüleri (eşik ayarında kullanılmadı)", sample_feature_table())


if __name__ == "__main__":
    main()
