"""Bağımsız gerçek veri setlerinde (LOL, GoPro, SIDD-CC) teşhis + reçete testi. Eşik ve kurallar bu veriye göre AYARLANMAZ.

Her eşleşmiş çift (bozuk, referans) için:
- birincil protokol ("resize"): iki görüntü de aynı oranla, uzun kenar en çok 768 px olacak şekilde küçültülür (INTER_AREA);
- ek analiz ("crop"): yalnızca uzun kenarı 768'den büyük çiftlerde, ölçeklemeden orta kırpım (en çok 768x768).
  Küçültme gürültüyü ve bulanıklığı değiştirir; kırpım bunun ölçümü ne kadar etkilediğini ayırt etmek içindir.
- diagnose + reçete (yayındaki eşikler ve kurallar), beklenen tür (veri setinden) ile karşılaştırma;
- referansa göre PSNR/SSIM: bozuk, reçete, sabit medyan k=3. Hatalar gizlenmez: açılamayan çift satır olarak `status`ta görünür.

Beklenen tür eşlemesi (kaba, aşağıdaki sınırlılıklara bakın): lol -> low_contrast, blur -> gaussian_blur, noise -> gaussian_noise.

Çalıştırma:  python -m src.real_datasets          (önce: python -m src.download_real_datasets)
Çıktılar:    results/real_datasets.csv, results/real_datasets_summary.csv, results/real_datasets/<veri seti>/<çift>.png (git'e girmez)
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import diagnosis, methods, metrics, recipe
from src.download_real_datasets import DEST

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_CSV = RES / "real_datasets.csv"
SUMMARY_CSV = RES / "real_datasets_summary.csv"
PNG_DIR = RES / "real_datasets"
MAX_SIDE = 768
DATASETS = {"lol": "low_contrast", "blur": "gaussian_blur", "noise": "gaussian_noise"}
MODES = ("resize", "crop")
KIND_TR = {"clean": "temiz", "gaussian_noise": "Gauss gürültüsü", "salt_pepper": "tuz-biber",
           "gaussian_blur": "Gauss bulanıklığı", "low_contrast": "düşük kontrast"}


def find_pairs(folder):
    """<id>_degraded.png / <id>_reference.png çiftleri (id'ye göre sıralı). Eşi olmayan dosya da çift olarak döner (hata satırı olur)."""
    folder = Path(folder)
    ids = sorted({p.name.rsplit("_", 1)[0] for p in folder.glob("*_degraded.png")} | {p.name.rsplit("_", 1)[0] for p in folder.glob("*_reference.png")})
    return [(i, folder / f"{i}_degraded.png", folder / f"{i}_reference.png") for i in ids]


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"okunamadı: {Path(path).name}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def prepare(deg, ref, mode, max_side=MAX_SIDE):
    """İki görüntüyü aynı biçimde hazırlar. 'resize': uzun kenar <= max_side (aynı hedef boyut). 'crop': orta kırpım <= max_side."""
    if deg.shape != ref.shape:
        raise ValueError(f"çift boyutları farklı {deg.shape} / {ref.shape}")
    h, w = deg.shape[:2]
    if mode == "resize":
        s = max_side / max(h, w)
        if s < 1:
            size = (round(w * s), round(h * s))
            deg, ref = (cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in (deg, ref))
        return deg, ref
    if mode == "crop":
        ch, cw = min(h, max_side), min(w, max_side)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        return deg[y0:y0 + ch, x0:x0 + cw], ref[y0:y0 + ch, x0:x0 + cw]
    raise ValueError(f"bilinmeyen mod: {mode}")


def evaluate_pair(deg, ref):
    """Hazırlanmış (bozuk, referans) için teşhis, reçete ve ölçüler. (satır sözlüğü, reçete çıktısı)."""
    f = diagnosis.features(deg)
    kind, level = diagnosis.diagnose_features(f)
    rule = recipe.prescribe(kind, level)
    out = recipe.apply_rule(deg, rule)
    fixed = methods.median(deg, ksize=3)
    rk, rl = diagnosis.diagnose(ref)  # ek bilgi: referans (normal/net/gürültüsüz) görüntü temiz bulunuyor mu?
    row = {"pred_kind": kind, "pred_level": level, "config": recipe.rule_text(rule) or "-",
           "ref_pred_kind": rk, "ref_pred_level": rl,
           **{k: f[k] for k in ("noise_sigma", "impulse_ext_ratio", "blur_ratio", "dyn_range", "brightness")}}
    for name, img in (("degraded", deg), ("recipe", out), ("fixed_median3", fixed)):
        row[f"psnr_{name}"], row[f"ssim_{name}"] = metrics.psnr(ref, img), metrics.ssim(ref, img)
    row["gain_recipe"] = row["psnr_recipe"] - row["psnr_degraded"]
    row["gain_fixed_median3"] = row["psnr_fixed_median3"] - row["psnr_degraded"]
    return row, out


def save_montage(path, deg, out, ref, row, expected):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    ok = "✓" if row["pred_kind"] == expected else "✗"
    titles = [f"Giriş (bozuk): PSNR {row['psnr_degraded']:.2f} dB",
              f"Reçete: {row['config'] if row['config'] != '-' else 'yok (temiz bulundu)'}\nPSNR {row['psnr_recipe']:.2f} dB ({row['gain_recipe']:+.2f})",
              "Referans"]
    for ax, img, t in zip(axes, (deg, out, ref), titles):
        ax.imshow(img)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    lvl = "" if row["pred_kind"] == "clean" else f", şiddet {row['pred_level']}"
    fig.suptitle(f"Teşhis: {KIND_TR[row['pred_kind']]}{lvl}  (beklenen: {KIND_TR[expected]}) {ok}", fontsize=11)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def run(data_dir=DEST, datasets=None, modes=MODES, png_dir=PNG_DIR, max_side=MAX_SIDE):
    """Tüm çiftleri değerlendirir; satır = (veri seti, çift, mod). png_dir=None ise PNG yazılmaz (yalnızca 'resize' için yazılır)."""
    rows = []
    for ds in datasets or DATASETS:
        expected = DATASETS[ds]
        for pid, dpath, rpath in find_pairs(Path(data_dir) / ds):
            try:  # okuma ve boyut kontrolü çift başına bir kez: hatalı çift tek satır (birincil modda) olarak görünür
                deg0, ref0 = read_rgb(dpath), read_rgb(rpath)
                if deg0.shape != ref0.shape:
                    raise ValueError(f"çift boyutları farklı {deg0.shape} / {ref0.shape}")
            except Exception as e:  # noqa: BLE001 - hatayı gizleme, satır olarak kaydet
                rows.append({"dataset": ds, "pair_id": pid, "mode": modes[0], "expected_kind": expected,
                             "status": f"HATA: {type(e).__name__}: {e}"})
                continue
            for mode in modes:
                base = {"dataset": ds, "pair_id": pid, "mode": mode, "expected_kind": expected}
                try:
                    if mode == "crop" and max(deg0.shape[:2]) <= max_side:
                        continue  # kırpım ile küçültme aynı görüntüyü verir: yinelenen satır yazma
                    deg, ref = prepare(deg0, ref0, mode, max_side)
                    row, out = evaluate_pair(deg, ref)
                    row.update(base, orig_h=deg0.shape[0], orig_w=deg0.shape[1], h=deg.shape[0], w=deg.shape[1], status="ok",
                               kind_correct=row["pred_kind"] == expected)
                    if png_dir is not None and mode == "resize":
                        save_montage(Path(png_dir) / ds / f"{pid}.png", deg, out, ref, row, expected)
                except Exception as e:  # noqa: BLE001 - hatayı gizleme, satır olarak kaydet
                    row = {**base, "status": f"HATA: {type(e).__name__}: {e}"}
                rows.append(row)
    cols = ["dataset", "pair_id", "mode", "expected_kind", "status", "orig_h", "orig_w", "h", "w", "pred_kind", "pred_level",
            "kind_correct", "config", "noise_sigma", "impulse_ext_ratio", "blur_ratio", "dyn_range", "brightness",
            "psnr_degraded", "psnr_recipe", "psnr_fixed_median3", "ssim_degraded", "ssim_recipe", "ssim_fixed_median3",
            "gain_recipe", "gain_fixed_median3", "ref_pred_kind", "ref_pred_level"]
    return pd.DataFrame(rows).reindex(columns=cols)


def wilson_interval(k, n, z=1.96):
    """Başarı oranı için %95 Wilson güven aralığı (küçük n'de normal yaklaşıktan güvenilir). (alt, üst)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize(df, tol=0.005):
    """(mod, veri seti) başına özet + her mod için tümü. 'improved'/'worse': reçete PSNR'ı bozuğa göre > +tol / < -tol."""
    out = []
    for mode, gm in df.groupby("mode", sort=False):
        groups = [(ds, g) for ds, g in gm.groupby("dataset", sort=False)] + [("ALL", gm)]
        for ds, g in groups:
            ok = g[g["status"] == "ok"]
            row = {"mode": mode, "dataset": ds, "n_pairs": len(g), "n_ok": len(ok), "n_error": len(g) - len(ok)}
            if len(ok):
                lo, hi = wilson_interval(int(ok["kind_correct"].astype(bool).sum()), len(ok))
                row.update(
                    type_accuracy=float(ok["kind_correct"].astype(float).mean()), type_accuracy_ci_low=lo, type_accuracy_ci_high=hi,
                    predicted=" ".join(f"{k}:{v}" for k, v in ok["pred_kind"].value_counts().items()),
                    mean_psnr_degraded=ok["psnr_degraded"].mean(), mean_psnr_recipe=ok["psnr_recipe"].mean(),
                    mean_psnr_fixed_median3=ok["psnr_fixed_median3"].mean(),
                    mean_gain_recipe=ok["gain_recipe"].mean(), mean_gain_fixed_median3=ok["gain_fixed_median3"].mean(),
                    mean_ssim_degraded=ok["ssim_degraded"].mean(), mean_ssim_recipe=ok["ssim_recipe"].mean(),
                    mean_ssim_fixed_median3=ok["ssim_fixed_median3"].mean(),
                    share_recipe_improved=float((ok["gain_recipe"] > tol).mean()), share_recipe_worse=float((ok["gain_recipe"] < -tol).mean()),
                    share_recipe_untouched=float((ok["config"] == "-").mean()),
                    reference_diagnosed_clean=float((ok["ref_pred_kind"] == "clean").mean()))
            out.append(row)
    return pd.DataFrame(out)


def main():
    df = run()
    RES.mkdir(exist_ok=True)
    df.to_csv(OUT_CSV, index=False, float_format="%.5f")
    s = summarize(df)
    s.to_csv(SUMMARY_CSV, index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    cols = ["mode", "dataset", "n_pairs", "n_error", "type_accuracy", "type_accuracy_ci_low", "type_accuracy_ci_high", "predicted", "mean_psnr_degraded", "mean_psnr_recipe",
            "mean_psnr_fixed_median3", "mean_gain_recipe", "mean_gain_fixed_median3", "share_recipe_improved", "share_recipe_worse",
            "reference_diagnosed_clean"]
    print(s[cols].round(3).to_string(index=False))
    ok = df[df["status"] == "ok"]
    print(f"\n{len(df)} satır ({(df['status'] != 'ok').sum()} hata) -> {OUT_CSV}")
    wrong = ok[(ok["mode"] == "resize") & (~ok["kind_correct"].astype(bool))]
    print(f"\nBirincil protokolde yanlış teşhisler: {len(wrong)}/{(ok['mode'] == 'resize').sum()}")
    print(wrong[["dataset", "pair_id", "expected_kind", "pred_kind", "pred_level", "gain_recipe"]].round(2).to_string(index=False))
    worst = ok[ok["mode"] == "resize"].nsmallest(6, "gain_recipe")[["dataset", "pair_id", "pred_kind", "pred_level", "config", "gain_recipe"]]
    print("\nReçetenin PSNR'ı en çok düşürdüğü çiftler (birincil):")
    print(worst.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
